"""Concurrent admission, expiry, owner fencing and operator pause."""

import asyncio
import hashlib
from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path

import httpx
import pytest

from services.paddle.https_service import PaddleHTTPS
from services.paddle.worker import ManagedPagePipeline
from tests.fixtures import recording_pipeline

KITSURA_ORIGIN = "https://ocr.kitsuracloud.com:9443"
AUTH = {"Authorization": "Bearer fixture"}
HEADER = "X-OCR-Reservation"


def test_expiry_during_upload_and_abandoned_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1.0
    monkeypatch.setattr("services.paddle.https_service.monotonic", lambda: now)

    async def slow() -> AsyncIterator[bytes]:
        nonlocal now
        now += 601
        yield b'{"file":"YWJj"}'

    async def exercise() -> None:
        nonlocal now
        factory = partial(recording_pipeline, tmp_path / "input.png")
        pipeline = ManagedPagePipeline(factory, log_file=tmp_path / "worker.log")
        app = PaddleHTTPS(pipeline, hashlib.sha256(b"fixture").digest())
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app),
                base_url=KITSURA_ORIGIN,
                headers=AUTH,
            ) as client:
                first = (
                    await client.post(
                        "/reservations", headers={"X-Request-Timeout-Seconds": "900"}
                    )
                ).headers[HEADER]
                now += 600
                second = (await client.post("/reservations")).headers[HEADER]
                assert first != second
                assert (
                    await client.delete(
                        "/reservations/current", headers={HEADER: first}
                    )
                ).status_code == 409
                result = await client.post(
                    "/layout-parsing",
                    headers={HEADER: second, "Content-Length": "15"},
                    content=slow(),
                )
                assert result.status_code == 504
                assert not (tmp_path / "input.png").exists()
                assert (await client.get("/status")).json()["status"] == "ready"
        finally:
            pipeline.close()

    asyncio.run(exercise())


def test_document_owner_and_local_pause(tmp_path: Path) -> None:
    async def exercise() -> None:
        pause = tmp_path / "paused"
        factory = partial(recording_pipeline, tmp_path / "input.png")
        _, identity = factory()
        pipeline = ManagedPagePipeline(
            factory, identity=identity, log_file=tmp_path / "worker.log"
        )
        app = PaddleHTTPS(
            pipeline, hashlib.sha256(b"fixture").digest(), pause_file=pause
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url=KITSURA_ORIGIN
            ) as client:
                for path in ("/status", "/reservations"):
                    assert (await client.get(path)).status_code == 401
                client.headers.update(AUTH)
                status = await client.get("/status")
                assert status.json()["status"] == "ready"
                assert not status.json()["worker_loaded"]
                assert status.headers["X-Model-Digest"] == identity.digest
                claims = await asyncio.gather(
                    *(client.post("/reservations") for _ in range(7))
                )
                assert sorted(r.status_code for r in claims) == [201] + [409] * 6
                owner = next(r.headers[HEADER] for r in claims if r.status_code == 201)
                status = await client.get("/status")
                assert status.json()["status"] == "busy"
                assert 599 <= status.json()["remaining_seconds"] <= 600
                assert owner not in status.text
                assert (await client.get("/health")).json()["status"] == "ready"
                page = "/layout-parsing"
                rejected = await client.post(page, content=b"bad")
                assert rejected.status_code == 503
                assert rejected.headers.get("Connection") != "close"
                assert "busy" in rejected.json()["message"]
                assert (
                    await client.post(page, headers={HEADER: "wrong"}, content=b"bad")
                ).status_code == 409
                assert (
                    await client.delete(
                        "/reservations/current", headers={HEADER: "wrong"}
                    )
                ).status_code == 409
                pause.touch()
                assert (await client.post("/reservations")).status_code == 409
                assert (await client.get("/status")).json()["active_job"]
                for _ in range(2):
                    assert (
                        await client.post(
                            page, headers={HEADER: owner}, json={"file": "YWJj"}
                        )
                    ).status_code == 200
                assert (
                    await client.delete(
                        "/reservations/current", headers={HEADER: owner}
                    )
                ).status_code == 204
                assert (await client.get("/status")).json()["status"] == "paused"
                assert (await client.post(page, content=b"bad")).status_code == 503
                pause.unlink()
                assert (await client.get("/status")).json()["accepting_jobs"]
                assert (
                    await client.post(page, headers={HEADER: owner}, content=b"bad")
                ).status_code == 409
        finally:
            pipeline.close()

    asyncio.run(exercise())
