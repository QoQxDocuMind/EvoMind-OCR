"""Bounded reads for authenticated gateway messages."""

import asyncio
import re

from starlette.requests import Request

from services.paddle.kaggle_payloads import SlotError


def single_header(request: Request, name: str) -> str:
    values = request.headers.getlist(name)
    if len(values) != 1:
        raise SlotError(400, "invalid_header")
    return values[0]


async def read_body(request: Request, media: str, limit: int, seconds: float) -> bytes:
    if (
        single_header(request, "content-type").split(";", 1)[0].strip().lower() != media
        or "content-encoding" in request.headers
    ):
        raise SlotError(415, "invalid_media_type")
    length = single_header(request, "content-length")
    if (
        not re.fullmatch("[0-9]{1,10}", length)
        or "transfer-encoding" in request.headers
    ):
        raise SlotError(400, "invalid_length")
    size = int(length)
    if not 0 < size <= limit:
        raise SlotError(413, "invalid_size")
    data = bytearray()
    async with asyncio.timeout(seconds):
        async for chunk in request.stream():
            if len(data) + len(chunk) > size:
                raise SlotError(413, "invalid_size")
            data.extend(chunk)
    if len(data) != size:
        raise SlotError(400, "incomplete_request")
    return bytes(data)
