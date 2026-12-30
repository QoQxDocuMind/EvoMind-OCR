"""Run a single authenticated TLS listener around the on-demand Paddle worker."""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import re
import secrets
import ssl
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Literal

import uvicorn
from pydantic import BaseModel
from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response
from starlette.types import Receive, Scope, Send

from services.paddle.capabilities import ProfileInfo, discover
from services.paddle.config import PredictionSettings, load_config
from services.paddle.http_body import read_body
from services.paddle.kaggle_api import PREFIX, SESSION, KaggleAPI
from services.paddle.kaggle_payloads import Record, SlotError
from services.paddle.kaggle_slot import KaggleSlot
from services.paddle.lifecycle import Engine
from services.paddle.worker import (
    FROZEN,
    MAX_IMAGE_BYTES,
    ManagedPagePipeline,
    PaddleFactory,
    RequestDeadline,
    WorkerReply,
    get_response,
    page_response,
)

LOGGER = logging.getLogger(__name__)


def read_verifier(path: Path) -> bytes:
    """Load only the hex SHA-256 verifier, never the team key."""
    value = path.read_bytes().strip()
    if not re.fullmatch(rb"[0-9a-fA-F]{64}", value):
        raise ValueError("Expected a 64-digit SHA-256 OCR key verifier")
    return bytes.fromhex(value.decode("ascii"))


RESERVATION = "X-OCR-Reservation"
QUEUE = "X-OCR-Queue"
TICKET = "X-OCR-Ticket"
SETTINGS = "X-OCR-Preview-Settings"


class PreviewRequest(Record):
    """Only a Local reservation may select temporary prediction settings."""

    backend: Literal["local"]
    ocr_settings: dict[str, object]


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def _preview_response(
    response: Response, settings: PredictionSettings | None
) -> Response:
    if settings is not None:
        response.headers[SETTINGS] = settings.model_dump_json()
        response.headers["X-OCR-Labeling-Eligible"] = "false"
        response.headers["Cache-Control"] = "no-store"
    return response


@dataclass
class WaitingDocument:
    """Transient metadata only. The team key and the private ticket are both required."""

    budget: float
    expires: float
    preview: PredictionSettings | None


class QueuePosition(BaseModel):
    """A one-based position among waiting documents, excluding the active one."""

    position: int
    paused: bool


class SlotStatus(BaseModel):
    """Public admission state. Never include the reservation handle."""

    status: Literal["ready", "busy", "paused"]
    accepting_jobs: bool
    active_job: bool
    worker_loaded: bool
    remaining_seconds: int | None


class PaddleHTTPS:
    """Authenticate before reading image bytes or inspecting the worker."""

    def __init__(
        self,
        pipeline: ManagedPagePipeline,
        verifier: bytes,
        *,
        pause_file: Path | None = None,
        kaggle_slot: KaggleSlot | None = None,
        queue_capacity: int = 6,
        queue_lease_seconds: int = 30,
    ) -> None:
        if len(verifier) != 32:
            raise ValueError("Invalid OCR key verifier")
        self.pipeline = pipeline
        factory = pipeline.factory
        config = factory.config if isinstance(factory, PaddleFactory) else load_config()
        self.baseline = ProfileInfo.baseline(config.resolve())
        self.defaults = config.resolve().settings.prediction_settings()
        self.verifier = verifier
        self.kaggle = KaggleAPI(kaggle_slot, verifier) if kaggle_slot else None
        self.failures: OrderedDict[str, tuple[float, int]] = OrderedDict()
        self.busy = False
        self.pause_file = pause_file
        self.owner: str | None = None
        self.preview: PredictionSettings | None = None
        self.deadline = 0.0
        self.waiting: OrderedDict[str, WaitingDocument] = OrderedDict()
        self.queue_capacity = queue_capacity
        self.queue_lease_seconds = queue_lease_seconds

    def _authenticate(
        self, request: Request, verifier: bytes | None, *, role: str = "local"
    ) -> Response | None:
        peer = role + "/" + (request.client.host if request.client else "unknown")
        now = monotonic()
        until, count = self.failures.get(peer, (now + 60, 0))
        if until <= now:
            until, count = now + 60, 0
        if count >= 10:
            return Response(
                status_code=429,
                headers={
                    "Retry-After": str(int(until - now) + 1),
                    "Connection": "close",
                },
            )
        values = request.headers.getlist("authorization")
        scheme, _, token = (values[0] if len(values) == 1 else "").partition(" ")
        if (
            scheme.lower() == "bearer"
            and token
            and token.isascii()
            and verifier is not None
            and secrets.compare_digest(
                hashlib.sha256(token.encode("ascii")).digest(), verifier
            )
        ):
            return None
        if count == 0:
            LOGGER.warning("OCR authentication failed")
        self.failures[peer] = until, count + 1
        self.failures.move_to_end(peer)
        if len(self.failures) > 1024:
            self.failures.popitem(last=False)
        return Response(
            status_code=401,
            headers={"WWW-Authenticate": "Bearer", "Connection": "close"},
        )

    def _json(self, status: int, payload: bytes) -> Response:
        model = self.pipeline.identity
        headers = {"X-Model-Digest": model.digest} if model else {}
        return Response(payload, status, headers=headers, media_type="application/json")

    def _release(self) -> None:
        self.owner = None
        self.preview = None
        self.deadline = 0.0

    def _status(self) -> SlotStatus:
        now = monotonic()
        if self.owner is not None and now >= self.deadline:
            self._release()
        for ticket in tuple(self.waiting):
            if self.waiting[ticket].expires <= now:
                del self.waiting[ticket]
        active = self.busy or self.owner is not None
        paused = self.pause_file is not None and self.pause_file.exists()
        state: Literal["ready", "busy", "paused"] = (
            "paused" if paused else "busy" if active or self.waiting else "ready"
        )
        return SlotStatus(
            status=state,
            accepting_jobs=state == "ready",
            active_job=active,
            worker_loaded=self.pipeline.loaded(),
            remaining_seconds=math.ceil(self.deadline - now) if self.owner else None,
        )

    def _conflict(self, message: str, code: int = 409) -> Response:
        reply = WorkerReply(
            kind="error", exception_type="ReaderServiceError", message=message
        )
        # Let the HTTP server finish the response while an upload is still arriving.
        # Forcing a TLS close here can truncate the conflict body on Windows.
        return self._json(code, reply.model_dump_json().encode())

    def _can_preview(self) -> bool:
        return self.pipeline.available() and self.pipeline.identity == FROZEN

    def _claim(
        self, handle: str, budget: float, preview: PredictionSettings | None
    ) -> Response:
        self.owner = handle
        self.preview = preview
        self.deadline = monotonic() + budget
        return self._granted(handle)

    def _granted(self, handle: str) -> Response:
        response = self._json(201, self._status().model_dump_json().encode())
        response.headers[RESERVATION] = handle
        response.headers["Cache-Control"] = "no-store"
        return _preview_response(response, self.preview)

    def _queued(self, ticket: str, state: SlotStatus) -> Response:
        position = list(self.waiting).index(ticket) + 1
        entry = self.waiting[ticket]
        if entry.preview is not None and not self._can_preview():
            del self.waiting[ticket]
            return self._conflict("preview unavailable")
        now = monotonic()
        if position == 1 and not state.active_job and state.status != "paused":
            # Only the live head can claim. A lost PUT response is replayable.
            del self.waiting[ticket]
            return self._claim(ticket, entry.budget, entry.preview)
        entry.expires = now + self.queue_lease_seconds
        body = QueuePosition(position=position, paused=state.status == "paused")
        response = self._json(202, body.model_dump_json().encode())
        response.headers.update(
            {TICKET: ticket, "Cache-Control": "no-store", "Retry-After": "2"}
        )
        return _preview_response(response, entry.preview)

    def _admit(
        self, request: Request, preview: PredictionSettings | None = None
    ) -> Response | None:
        """Decide and claim on one event loop without yielding between them."""
        path = request.scope["path"]
        state = self._status()
        if request.method == "GET" and path == "/capabilities":
            slot = None
            if self.kaggle:
                self.kaggle.pool.refresh()
                slot = self.kaggle.pool.representative()
            snapshot = discover(
                self.baseline,
                self.pipeline.identity,
                state,
                available=self.pipeline.available(),
                depth=len(self.waiting),
                capacity=self.queue_capacity,
                defaults=self.defaults,
                kaggle=slot,
            )
            headers = {"Cache-Control": "no-store"}
            if snapshot.model_digest:
                headers["X-Model-Digest"] = snapshot.model_digest
            return Response(
                snapshot.model_dump_json(),
                headers=headers,
                media_type="application/json",
            )
        if request.method == "GET" and path == "/status":
            response = self._json(200, state.model_dump_json().encode())
            response.headers["Cache-Control"] = "no-store"
            # Older Core versions validate the JSON shape strictly.
            response.headers[QUEUE] = "fifo-v1"
            response.headers["X-OCR-Queue-Depth"] = str(len(self.waiting))
            response.headers["X-OCR-Queue-Capacity"] = str(self.queue_capacity)
            return response
        handles = request.headers.getlist(RESERVATION)
        tickets = request.headers.getlist(TICKET)
        if path == "/reservations/queue" and request.method in ("PUT", "DELETE"):
            if (
                handles
                or len(tickets) != 1
                or not re.fullmatch(r"[A-Za-z0-9_-]{43}", tickets[0])
            ):
                return self._conflict("queue ticket required")
            ticket = tickets[0]
            if self.owner is not None and secrets.compare_digest(ticket, self.owner):
                if request.method == "PUT":
                    if self.preview is not None and not self._can_preview():
                        return self._conflict("preview unavailable")
                    return self._granted(ticket)
                self._release()
                return Response(status_code=204)
            if ticket not in self.waiting:
                return self._conflict("invalid or expired queue ticket")
            if request.method == "DELETE":
                del self.waiting[ticket]
                return Response(status_code=204)
            return self._queued(ticket, state)
        if tickets:
            return self._conflict("unexpected queue ticket")
        if handles and (
            len(handles) != 1
            or self.owner is None
            or not handles[0].isascii()
            or not secrets.compare_digest(handles[0], self.owner)
        ):
            return self._conflict("invalid or expired document reservation")
        if request.method == "POST" and path == "/reservations":
            if handles:
                return self._conflict("unexpected reservation handle")
            if preview is not None and not self._can_preview():
                return self._conflict("preview unavailable")
            fifo = request.headers.getlist(QUEUE) == ["fifo-v1"]
            if state.status == "paused" or (not state.accepting_jobs and not fifo):
                return self._conflict("worker " + state.status)
            try:
                budget = RequestDeadline(
                    seconds=float(
                        request.headers.get("X-Request-Timeout-Seconds", "600")
                    )
                ).seconds
            except ValueError:
                return self._conflict("invalid document timeout", 422)
            budget = min(budget, 600)
            if not state.accepting_jobs:
                if len(self.waiting) >= self.queue_capacity:
                    return self._conflict("local queue full", 429)
                ticket = secrets.token_urlsafe(32)
                self.waiting[ticket] = WaitingDocument(budget, 0, preview)
                return self._queued(ticket, state)
            return self._claim(secrets.token_urlsafe(32), budget, preview)
        if request.method == "DELETE" and path == "/reservations/current":
            if not handles:
                return self._conflict("document reservation required")
            self._release()
            return Response(status_code=204)
        if request.method == "GET":
            return self._json(
                *get_response(path, self.pipeline, self.pipeline.identity)
            )
        if request.method != "POST" or path != "/layout-parsing":
            return Response(status_code=404, headers={"Connection": "close"})
        if self.busy or (not handles and not state.accepting_jobs):
            return self._conflict(
                "worker " + state.status + "; cannot accept a page", 503
            )
        if self.preview is not None and not self._can_preview():
            return self._conflict("preview unavailable")
        return None

    async def _reservation(self, request: Request) -> PredictionSettings | Response:
        """Fully validate before inspecting occupancy or creating a ticket."""
        try:
            data = await read_body(request, "application/json", 4096, 5)
            payload = PreviewRequest.model_validate(
                json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
            )
            if not payload.ocr_settings:
                raise ValueError("Missing settings")
            return PredictionSettings.model_validate(
                self.defaults.model_dump() | payload.ocr_settings
            )
        except SlotError as exc:
            return Response(status_code=exc.code, headers={"Connection": "close"})
        except (ValueError, RecursionError, OverflowError):
            return self._conflict("invalid Local OCR settings", 422)
        except (TimeoutError, ClientDisconnect):
            return Response(status_code=408, headers={"Connection": "close"})

    async def _handle(self, request: Request) -> Response:
        path: str = request.scope["path"]
        if self.kaggle and path.startswith(PREFIX):
            route = path.removeprefix(PREFIX)
            worker = route.startswith("worker/")
            pool = self.kaggle.pool
            pool.refresh()
            credential = None
            if route == "worker/exchange":
                key = pool.primary.worker_key(request.headers.get("authorization", ""))
                verifier = bytes.fromhex(key.verifier) if key else None
                denied = self._authenticate(
                    request,
                    verifier if verifier != self.verifier else None,
                    role="worker-key",
                )
                if denied is not None:
                    return denied
                assert key is not None
                return self.kaggle.exchange(request, key, self.pipeline.identity)
            if worker:
                registration = SESSION.fullmatch(route)
                bootstrap = (
                    route == "worker/preflight" and request.method == "GET"
                ) or (registration and not registration[2] and request.method == "PUT")
                token = request.headers.get("authorization", "").partition(" ")[2]
                if token.isascii():
                    digest = hashlib.sha256(token.encode("ascii")).digest()
                    if pool.authorized(digest, bool(bootstrap)):
                        credential = digest
            denied = self._authenticate(
                request,
                credential if worker else self.verifier,
                role="notebook" if worker else "kaggle",
            )
            if denied is not None:
                return denied
            return await self.kaggle.handle(
                request, route, self.pipeline.identity, credential
            )
        denied = self._authenticate(request, self.verifier)
        if denied is not None:
            return denied
        preview = None
        if SETTINGS in request.headers:
            return self._conflict("settings are selected in the reservation body", 422)
        if path in ("/reservations", "/reservations/queue", "/reservations/current"):
            has_body = (
                request.headers.getlist("content-length") not in ([], ["0"])
                or "transfer-encoding" in request.headers
            )
            if has_body:
                if path != "/reservations" or request.method != "POST":
                    return self._conflict("reservation settings cannot change", 422)
                requested = await self._reservation(request)
                if isinstance(requested, Response):
                    return requested
                preview = requested
        decision = self._admit(request, preview)
        if decision is not None:
            return decision
        lengths = request.headers.getlist("content-length")
        if (
            len(lengths) != 1
            or not re.fullmatch(r"[0-9]{1,10}", lengths[0])
            or "transfer-encoding" in request.headers
            or not 0 < int(lengths[0]) <= MAX_IMAGE_BYTES
        ):
            return Response(status_code=413, headers={"Connection": "close"})
        self.busy = True
        # Capture before yielding. Release or expiry cannot change an in-flight page.
        selected = self.preview
        deadline = self.deadline if self.owner else monotonic() + 600
        try:
            size = int(lengths[0])
            data = bytearray()
            async with asyncio.timeout(min(60, deadline - monotonic())):
                async for chunk in request.stream():
                    if len(data) + len(chunk) > size:
                        return Response(
                            status_code=413, headers={"Connection": "close"}
                        )
                    data.extend(chunk)
            if len(data) != size:
                return Response(status_code=400, headers={"Connection": "close"})
            if monotonic() >= deadline:
                return self._conflict("document deadline expired", 504)
            task = asyncio.create_task(
                asyncio.to_thread(
                    page_response,
                    self.pipeline,
                    bytes(data),
                    request.headers.get("X-Request-Timeout-Seconds"),
                    deadline=deadline,
                    preview=selected,
                )
            )
            try:
                result = await asyncio.shield(task)
            except asyncio.CancelledError:
                # A disconnected client cannot free the GPU while inference continues.
                await task
                raise
            response = self._json(*result)
            return (
                _preview_response(response, selected) if result[0] == 200 else response
            )
        except (TimeoutError, ClientDisconnect):
            if monotonic() >= deadline:
                return self._conflict("document deadline expired", 504)
            return Response(status_code=408, headers={"Connection": "close"})
        finally:
            self.busy = False

    async def _lifespan(self, receive: Receive, send: Send) -> None:
        await receive()
        await send({"type": "lifespan.startup.complete"})
        while True:
            try:
                async with asyncio.timeout(1):
                    await receive()
                break
            except TimeoutError:
                if self.kaggle and any(
                    slot.needs_refresh for slot in self.kaggle.pool.slots
                ):
                    self.kaggle.pool.refresh()
                    self.kaggle.pool.publish_status()
                status = self._status()
                if (
                    status.status == "paused"
                    and not status.active_job
                    and status.worker_loaded
                ):
                    await asyncio.to_thread(self.pipeline.unload_idle)
        await send({"type": "lifespan.shutdown.complete"})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Serve HTTPS requests only. The Uvicorn listener disables WebSockets."""
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
            return
        if scope["scheme"] != "https":
            response = Response(status_code=400)
        else:
            response = await self._handle(Request(scope, receive))
        await response(scope, receive, send)


def build_server(
    directory: Path,
    pipeline: ManagedPagePipeline,
    host: str,
    port: int,
    *,
    queue_capacity: int = 6,
    queue_lease_seconds: int = 30,
    session_seconds: int = 3600,
) -> uvicorn.Server:
    """Require the host's private TLS material and verifier before binding."""
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(directory / "tls/server.crt", directory / "tls/server.key")
    app = PaddleHTTPS(
        pipeline,
        read_verifier(directory / "auth/api-key.sha256"),
        pause_file=directory / "paused",
        kaggle_slot=KaggleSlot(directory, session_seconds),
        queue_capacity=queue_capacity,
        queue_lease_seconds=queue_lease_seconds,
    )
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        loop="asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto",
        ssl_context_factory=lambda _config, _factory: tls,
        access_log=False,
        proxy_headers=False,
        server_header=False,
        ws="none",
        lifespan="on",
        limit_concurrency=32,
        timeout_keep_alive=5,
    )
    return uvicorn.Server(config)


def main() -> None:
    """Start the shared worker locally unless an explicit bind address is given."""
    parser = argparse.ArgumentParser(description=__doc__)
    config = load_config()
    parser.add_argument("--host", default=config.server.host)
    parser.add_argument("--port", type=int, default=config.server.port)
    parser.add_argument("--device", default=config.local.device)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root: Path = args.root.resolve()
    log_file = root / "logs" / "ocr-https.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    factory = PaddleFactory(
        device=args.device,
        cache=root / "cache",
        cpu_threads=config.local.cpu_threads,
        config=config,
    )
    pipeline = ManagedPagePipeline(
        factory,
        request_timeout=config.limits.request_seconds,
        startup_timeout=config.local.startup_seconds,
        idle_timeout=config.local.idle_unload_seconds,
        log_file=log_file,
        identity=factory.cached_identity(),
    )
    try:
        pipeline.start_engine(
            Engine(config.local), monotonic() + config.local.startup_seconds
        )
        build_server(
            root / "security",
            pipeline,
            args.host,
            args.port,
            queue_capacity=config.local.queue_capacity,
            queue_lease_seconds=config.local.queue_lease_seconds,
            session_seconds=config.kaggle.session_seconds,
        ).run()
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
