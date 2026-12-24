"""Versioned HTTP controls and page transfers for the Kaggle worker pool."""

import asyncio
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import monotonic

from pydantic import BaseModel
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response

from services.paddle.http_body import read_body
from services.paddle.http_body import single_header as _single
from services.paddle.kaggle_pages import Page
from services.paddle.kaggle_payloads import (
    MAX_RESULT_BYTES,
    Ack,
    ClaimRequest,
    Failure,
    ImageInfo,
    ResultInfo,
    SlotError,
    validate_result,
)
from services.paddle.kaggle_pool import KagglePool
from services.paddle.kaggle_slot import (
    DOCUMENT_SECONDS,
    HEARTBEAT_SECONDS,
    STALE_SECONDS,
    Heartbeat,
    KaggleSlot,
    Manifest,
    Registration,
)
from services.paddle.worker import (
    FROZEN,
    MAX_IMAGE_BYTES,
    ModelIdentity,
    RequestDeadline,
)
from services.paddle.worker_keys import WorkerKey

PREFIX = "/kaggle/v1/"
SESSION = re.compile(r"worker/sessions/([0-9a-f]{32})(/heartbeat)?")
JOB = re.compile(
    r"jobs/([0-9a-f]{32})(?:/(complete|pages/(0|[1-9][0-9]{0,2})(?:/(result|ack))?))?"
)
CLAIM = re.compile(r"worker/claims/([0-9a-f]{32})(?:/(input|result|error))?")
MAX_CONTROL_BYTES = 16_384


def _error(code: int, reason: str) -> Response:
    return JSONResponse({"error": reason}, code, headers={"Connection": "close"})


def _integer(request: Request, name: str) -> int:
    value = _single(request, name)
    if not re.fullmatch(r"[0-9]{1,9}", value):
        raise SlotError(400, "invalid_header")
    return int(value)


class KaggleAPI:
    """Authenticate ownership and recheck deadlines after asynchronous transfers."""

    def __init__(self, slot: KaggleSlot, team_verifier: bytes) -> None:
        self.pool = KagglePool(slot, team_verifier)

    async def _read[T: BaseModel](
        self, request: Request, schema: type[T], credential: bytes | None
    ) -> T:
        data = await read_body(request, "application/json", MAX_CONTROL_BYTES, 5)
        result = schema.model_validate_json(data)
        self._refresh(credential)
        return result

    def _refresh(self, credential: bytes | None) -> None:
        self.pool.refresh()
        if credential is not None and not self.pool.authorized(
            credential, bootstrap=True
        ):
            raise SlotError(409, "session_changed")

    def exchange(
        self, request: Request, worker: WorkerKey, model: ModelIdentity | None
    ) -> Response:
        """A check is read-only; only POST mints a session bearer."""
        if request.method not in ("GET", "POST"):
            return _error(405, "method_not_allowed")
        if model is None:
            return _error(503, "model_unavailable")
        try:
            token, expiry = self.pool.exchange(worker, issue=request.method == "POST")
            body = self._profile(model, expiry, True)
            if token:
                body["session_token"] = token
        except SlotError as exc:
            return _error(exc.code, exc.reason)
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    def _profile(
        self, model: ModelIdentity, expires: int, preview: bool
    ) -> dict[str, object]:
        return {
            **({"preview_version": 1} if preview else {}),
            "protocol": 1,
            "gateway_instance": self.pool.primary.instance,
            "expires_at": expires,
            "model": model.model_dump(),
            "use_chart_recognition": False,
        }

    async def handle(
        self,
        request: Request,
        path: str,
        model: ModelIdentity | None,
        credential: bytes | None,
    ) -> Response:
        """Map failures to bounded messages without echoing worker or owner data."""
        try:
            response = await self._route(request, path, model, credential)
        except SlotError as exc:
            response = _error(exc.code, exc.reason)
        except (ValueError, OverflowError):
            response = _error(422, "invalid_control_message")
        except (TimeoutError, ClientDisconnect):
            response = _error(408, "request_interrupted")
        response.headers["Cache-Control"] = "no-store"
        self.pool.publish_status()
        return response

    async def _route(
        self,
        request: Request,
        path: str,
        model: ModelIdentity | None,
        credential: bytes | None,
    ) -> Response:
        method = request.method
        if path == "status" and method == "GET":
            slot = self.pool.representative()
            status = slot.status()
            return JSONResponse(
                {**status.model_dump(), "gateway_instance": slot.instance},
                headers=self.pool.headers(),
            )
        if model is None:
            raise SlotError(503, "model_unavailable")
        if path == "identity" and method == "GET":
            if not self.pool.representative().status().worker_loaded:
                raise SlotError(503, "worker_unavailable")
            return JSONResponse(
                {"models": [model.model_dump()]},
                headers={"X-Model-Digest": model.digest},
            )
        if path == "worker/preflight" and method == "GET" and credential:
            lease = self.pool.primary.verified_pending(credential)
            grant = lease.grant if lease else self.pool.worker(credential).grant
            if not grant:
                raise SlotError(401, "worker_unauthorized")
            return JSONResponse(
                self._profile(
                    model,
                    grant.expires_at,
                    request.headers.getlist("X-OCR-Preview-Version") == ["1"],
                )
            )
        session = SESSION.fullmatch(path)
        if session:
            sid = session[1]
            if method == "PUT" and not session[2]:
                report = await self._read(request, Registration, credential)
                if not credential:
                    raise SlotError(401, "worker_unauthorized")
                slot, accepted, created = self.pool.register(
                    credential, sid, report, model
                )
                return JSONResponse(
                    {
                        "generation": accepted.generation,
                        "gpu_count": len(report.devices),
                        "heartbeat_seconds": HEARTBEAT_SECONDS,
                        "stale_seconds": STALE_SECONDS,
                        "remaining_seconds": max(0, int(slot.expires - monotonic())),
                    },
                    201 if created else 200,
                )
            slot = self.pool.worker(credential)
            if method == "PUT" and session[2]:
                pulse = await self._read(request, Heartbeat, credential)
                slot.heartbeat(sid, pulse)
                current = slot.current(sid, pulse.generation)
                active = slot.reservation
                valid = (
                    {k for k, item in active.batch.claims.items() if not item.outcome}
                    if active
                    else set()
                )
                return JSONResponse(
                    {
                        "status": slot.status().status,
                        "stop_claims": sorted(
                            current.stopping | (set(pulse.active_claims) - valid)
                        ),
                    }
                )
            if method == "DELETE" and not session[2]:
                slot.unregister(sid, _single(request, "X-OCR-Generation"))
                return Response(status_code=204)
        match = CLAIM.fullmatch(path)
        if match:
            return await self._worker(request, match[1], match[2], credential, model)
        job = JOB.fullmatch(path)
        if not job:
            raise SlotError(404, "unknown_endpoint")
        raw = _single(request, "X-OCR-Reservation")
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", raw):
            raise SlotError(400, "invalid_reservation")
        handle = raw.encode("ascii")
        key = job[1]
        if job[2] is None and method == "PUT":
            timeout = RequestDeadline(
                seconds=float(_single(request, "X-Request-Timeout-Seconds"))
            )
            start = monotonic()
            manifest = await self._read(request, Manifest, credential)
            seconds = min(timeout.seconds, DOCUMENT_SECONDS) - (monotonic() - start)
            if seconds <= 0:
                raise SlotError(410, "attempt_expired")
            slot, created = self.pool.reserve(key, handle, manifest, seconds, model)
            return JSONResponse(slot.progress(key, handle), 201 if created else 200)
        owner_slot = self.pool.find(key)
        if owner_slot is None:
            raise SlotError(404, "job_unavailable")
        slot = owner_slot
        if job[3] is not None:
            return await self._page(
                slot, request, key, handle, int(job[3]), job[4], credential
            )
        if job[2] == "complete" and method == "PUT":
            slot.complete(key, handle)
        elif job[2] is None and method == "DELETE":
            slot.cancel(key, handle)
            return Response(status_code=204)
        elif job[2] is not None or method != "GET":
            raise SlotError(404, "unknown_endpoint")
        return JSONResponse(slot.progress(key, handle))

    async def _page(
        self,
        slot: KaggleSlot,
        request: Request,
        job: str,
        handle: bytes,
        index: int,
        action: str | None,
        credential: bytes | None,
    ) -> Response:
        batch = slot.owned(job, handle)
        if action == "result" and request.method == "GET":
            return Response(batch.result(index), media_type="application/json")
        if action == "ack" and request.method == "PUT":
            ack = await self._read(request, Ack, credential)
            batch = slot.owned(job, handle)
            batch.ack(index, ack.result_sha256)
            slot.finish_failed(batch)
            return Response(status_code=204)
        if action is not None or request.method != "PUT":
            raise SlotError(404, "unknown_endpoint")
        info = ImageInfo(
            png_sha256=_single(request, "X-PNG-SHA256"),
            width=_integer(request, "X-Page-Width"),
            height=_integer(request, "X-Page-Height"),
        )
        # Take the credit before the first await, including concurrent uploads.
        created = batch.check_upload(index, info)
        if created:
            batch.uploading.add(index)
        try:
            async with self._transfer(
                slot, request, "image/png", MAX_IMAGE_BYTES
            ) as data:
                await asyncio.to_thread(info.verify, data)
                self._refresh(credential)
                batch.require_active()
                if created:
                    batch.pages[index] = Page(info, data)
        finally:
            batch.uploading.discard(index)
        return JSONResponse({"upload_credits": batch.credits}, 201 if created else 200)

    @asynccontextmanager
    async def _transfer(
        self, slot: KaggleSlot, request: Request, media: str, limit: int
    ) -> AsyncIterator[bytes]:
        # Limit concurrent reads, including retries. Never queue large request bodies.
        active = slot.reservation
        if not active:
            raise SlotError(410, "attempt_closed")
        if slot.transfers >= 2:
            raise SlotError(429, "transfer_limit")
        slot.transfers += 1
        try:
            seconds = min(60.0, active.deadline - monotonic())
            if seconds <= 0:
                raise SlotError(410, "attempt_closed")
            yield await read_body(request, media, limit, seconds)
        finally:
            slot.transfers -= 1

    async def _worker(
        self,
        request: Request,
        claim: str,
        action: str | None,
        credential: bytes | None,
        model: ModelIdentity,
    ) -> Response:
        slot = self.pool.worker(credential)
        session = slot.current(
            _single(request, "X-OCR-Session"), _single(request, "X-OCR-Generation")
        )
        active = slot.reservation
        preview = active.batch.preview if active else None
        if preview is not None and (
            session.registration.preview_version != 1
            or model != FROZEN
            or not session.registration.matches(FROZEN)
        ):
            raise SlotError(409, "preview_unavailable")
        if action is None and request.method == "PUT":
            poll = await self._read(request, ClaimRequest, credential)
            if (
                session is not slot.session
                or not session.heartbeat
                or not session.heartbeat.healthy
                or session.needs_health_check
            ):
                raise SlotError(409, "worker_unavailable")
            if poll.slot >= len(session.registration.devices):
                raise SlotError(422, "invalid_slot")
            if not active or active is not slot.reservation or session.stopping:
                return Response(status_code=204)
            assignment = active.batch.claim(claim, poll.slot, session.used)
            if not assignment:
                return Response(status_code=204)
            page = active.batch.pages[assignment.index]
            return JSONResponse(
                dict(
                    job_id=active.job,
                    **({"ocr_settings": preview.model_dump()} if preview else {}),
                    claim_id=claim,
                    slot=poll.slot,
                    page_index=assignment.index,
                    model_digest=active.batch.model,
                    remaining_ms=max(0, int(1000 * (active.deadline - monotonic()))),
                    **page.image.model_dump(),
                )
            )
        if not active:
            raise SlotError(410, "attempt_closed")
        batch = active.batch
        item, page = batch.lookup(claim)
        if action == "input" and request.method == "GET":
            if item.outcome or page.png is None:
                raise SlotError(410, "claim_closed")
            return Response(
                page.png,
                media_type="image/png",
                headers={"X-PNG-SHA256": page.image.png_sha256},
            )
        if action == "error" and request.method == "PUT":
            failure = await self._read(request, Failure, credential)
            if batch.error(claim, failure) and not failure.healthy:
                session.needs_health_check = True
            slot.finish_failed(batch)
            return Response(status_code=204)
        if action == "result" and request.method == "PUT":
            reported = request.headers.getlist("X-OCR-Preview-Settings")
            if reported != ([preview.model_dump_json()] if preview else []):
                raise SlotError(409, "settings_conflict")
            info = ResultInfo(
                ocr_settings=preview,
                png_sha256=_single(request, "X-PNG-SHA256"),
                model_digest=_single(request, "X-Model-Digest"),
                result_sha256=_single(request, "X-Result-SHA256"),
                slot=_integer(request, "X-GPU-Slot"),
                inference_ms=_integer(request, "X-Inference-Ms"),
            )
            image = batch.check_result(claim, info)
            async with self._transfer(
                slot, request, "application/json", MAX_RESULT_BYTES
            ) as data:
                await asyncio.to_thread(validate_result, data, info, image)
                self._refresh(credential)
                batch.accept(active.job, claim, info, data)
                return Response(status_code=204)
        raise SlotError(404, "unknown_endpoint")
