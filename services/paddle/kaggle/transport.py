"""Bounded outbound HTTPS calls for the Kaggle worker role only."""

import asyncio
import ssl
from pathlib import Path
from time import monotonic
from typing import Literal

import httpx
from pydantic import Field

from services.paddle.config import PredictionSettings
from services.paddle.kaggle_payloads import Identifier, ImageInfo, Record
from services.paddle.kaggle_slot import HEARTBEAT_SECONDS, STALE_SECONDS, ReportedModel
from services.paddle.worker import FROZEN as FROZEN
from services.paddle.worker import MAX_IMAGE_BYTES

ORIGIN = "https://ocr.kitsuracloud.com:9443"
PREFIX = "/kaggle/v1/worker/"


class Preflight(Record):
    """Expected identity and time-limited authorization before model load."""

    protocol: int = Field(ge=1, le=1)
    gateway_instance: Identifier
    expires_at: int
    model: ReportedModel
    use_chart_recognition: bool
    preview_version: int = Field(default=0, ge=0, le=1)


class Exchanged(Preflight):
    """The session bearer travels only in the private exchange response."""

    session_token: str = Field(
        pattern=r"^evss_[A-Za-z0-9_-]{43}$", repr=False, exclude=True
    )


class Registered(Record):
    """Lease parameters confirmed by the gateway."""

    generation: Identifier
    gpu_count: int = Field(ge=1, le=2)
    heartbeat_seconds: int = Field(ge=HEARTBEAT_SECONDS, le=HEARTBEAT_SECONDS)
    stale_seconds: int = Field(ge=STALE_SECONDS, le=STALE_SECONDS)
    remaining_seconds: int = Field(ge=0, le=3600)


class Instructions(Record):
    """Explicit stop requests run independently of GPU inference."""

    status: Literal["ready", "busy", "paused", "unknown"]
    stop_claims: tuple[Identifier, ...] = Field(max_length=4)


class Assignment(ImageInfo):
    """Bounded lease on a single original PNG with dimensions in pixels."""

    job_id: Identifier
    claim_id: Identifier
    slot: int = Field(ge=0, le=1)
    page_index: int = Field(ge=0, lt=200)
    model_digest: str
    remaining_ms: int = Field(ge=0, le=600_000)
    ocr_settings: PredictionSettings | None = None


class RejectedError(RuntimeError):
    """Only the response code crosses the notebook logging boundary."""

    def __init__(self, code: int) -> None:
        super().__init__(f"Gateway refused the worker operation (HTTP {code})")
        self.code = code


def client(
    certificate: Path, token: str, *, exchange_only: bool = False
) -> httpx.AsyncClient:
    """Trust only the bundled certificate and never forward the bearer."""

    async def authorize(request: httpx.Request) -> None:
        url = request.url
        if (
            url.scheme != "https"
            or url.host != "ocr.kitsuracloud.com"
            or url.port != 9443
            or not url.path.startswith(PREFIX)
            or (url.path == PREFIX + "exchange") != exchange_only
            or url.userinfo
            or url.query
        ):
            raise ValueError("Unexpected worker destination")
        request.headers["Authorization"] = f"Bearer {token}"

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_verify_locations(cafile=str(certificate))
    return httpx.AsyncClient(
        base_url=ORIGIN,
        verify=context,
        headers={"Accept-Encoding": "identity"},
        event_hooks={"request": [authorize]},
        trust_env=False,
        follow_redirects=False,
        timeout=httpx.Timeout(20, connect=5),
    )


async def request(
    c: httpx.AsyncClient,
    method: str,
    route: str,
    *,
    deadline: float,
    record: Record | None = None,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    png: str | None = None,
) -> bytes:
    """Repeat only identical requests with a finite retry count and time budget."""
    limit = MAX_IMAGE_BYTES if png else 16_384
    if record is not None:
        data = record.model_dump_json().encode()
    if data is not None:
        headers = (headers or {}) | {"Content-Type": "application/json"}
    for attempt in range(3):
        if monotonic() >= deadline:
            raise TimeoutError
        delay = 0.3 * (2**attempt)
        try:
            async with asyncio.timeout_at(
                asyncio.get_running_loop().time()
                + min(
                    deadline - monotonic(),
                    55 if png or (data and len(data) > 16_384) else 6,
                )
            ):
                async with c.stream(
                    method,
                    PREFIX + route,
                    headers=headers,
                    content=data,
                    follow_redirects=False,
                ) as response:
                    code = response.status_code
                    if code in (200, 201, 204):
                        if png and (
                            response.headers.get("X-PNG-SHA256") != png
                            or response.headers.get("content-type") != "image/png"
                        ):
                            raise ValueError("Invalid input binding")
                        if (
                            response.headers.get("content-encoding", "identity")
                            != "identity"
                        ):
                            raise ValueError("Unexpected encoding")
                        body = bytearray()
                        async for chunk in response.aiter_bytes():
                            if len(body) + len(chunk) > limit:
                                raise ValueError("Oversized reply")
                            body.extend(chunk)
                        return bytes(body)
                    if code not in (408, 429, 500, 502, 503, 504):
                        raise RejectedError(code)
                    retry = response.headers.get("retry-after", "")
                    if retry.isdecimal() and len(retry) < 6:
                        delay = max(delay, float(retry))
        except (httpx.TransportError, TimeoutError):
            pass
        if attempt == 2 or monotonic() + delay >= deadline:
            break
        await asyncio.sleep(delay)
    raise TimeoutError("Gateway unavailable within the request budget")
