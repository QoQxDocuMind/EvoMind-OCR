"""Authentication and inference on the in-process ASGI gateway."""

import asyncio
import hashlib
from functools import partial
from pathlib import Path

import httpx
import pytest

from services.paddle.https_service import PaddleHTTPS, build_server, read_verifier
from services.paddle.worker import ManagedPagePipeline
from tests.fixtures import recording_pipeline

KITSURA_ORIGIN = "https://ocr.kitsuracloud.com:9443"
_TOKEN = "fixture-test-https"


def test_https_requires_server_key_before_bind(tmp_path: Path) -> None:
    factory = partial(recording_pipeline, tmp_path / "image.png")
    pipeline = ManagedPagePipeline(factory)
    try:
        with pytest.raises(FileNotFoundError):
            build_server(tmp_path, pipeline, "127.0.0.1", 0)
    finally:
        pipeline.close()


def test_https_service_enforces_auth_before_inference(tmp_path: Path) -> None:
    predicted = tmp_path / "predicted.png"
    verifier = tmp_path / "key.sha256"
    verifier.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="verifier"):
        read_verifier(verifier)
    verifier.write_text(hashlib.sha256(_TOKEN.encode()).hexdigest(), encoding="ascii")
    factory = partial(recording_pipeline, predicted)
    _, identity = factory()
    pipeline = ManagedPagePipeline(
        factory, identity=identity, log_file=tmp_path / "test.log"
    )
    app = PaddleHTTPS(pipeline, read_verifier(verifier))

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url=KITSURA_ORIGIN
        ) as client:
            auth = {"Authorization": "Bearer " + _TOKEN}
            assert (await client.get("/health")).status_code == 401
            assert (
                await client.get("/identity", headers={"Authorization": "Bearer wrong"})
            ).status_code == 401
            assert (
                await client.post("/layout-parsing", json={"file": "YWJj"})
            ).status_code == 401
            assert (
                await client.get(
                    "/health", headers=[("Authorization", "Bearer " + _TOKEN)] * 2
                )
            ).status_code == 401
            assert (
                await client.get("http://localhost/health", headers=auth)
            ).status_code == 400
            ready = await client.get("/health", headers=auth)
            assert ready.json() == {"status": "ready", "mode": "vl"}
            assert ready.headers["X-Model-Digest"] == identity.digest
            assert (await client.get("/identity", headers=auth)).json() == {
                "models": [identity.model_dump()]
            }
            assert (
                await client.post(
                    "/layout-parsing",
                    content=b"x",
                    headers={**auth, "content-length": "50000001"},
                )
            ).status_code == 413
            assert (
                await client.post(
                    "/layout-parsing",
                    json={"file": "YWJj", "useLayoutDetection": False},
                    headers=auth,
                )
            ).status_code == 422
            app.busy = True
            busy = await client.post(
                "/layout-parsing", json={"file": "YWJj"}, headers=auth
            )
            assert busy.status_code == 503
            assert busy.headers["X-Model-Digest"] == identity.digest
            assert (await client.get("/health", headers=auth)).status_code == 200
            app.busy = False
            assert not predicted.exists()
            ok = await client.post(
                "/layout-parsing", json={"file": "YWJj"}, headers=auth
            )
            assert ok.status_code == 200
            assert ok.headers["X-Model-Digest"] == identity.digest
            assert ok.json()["result"]["layoutParsingResults"][0]["prunedResult"][
                "parsing_res_list"
            ]
            assert predicted.read_bytes() == b"abc"
            for _ in range(6):
                assert (await client.get("/health")).status_code == 401
            assert (
                await client.get("/health", headers={"X-Forwarded-For": "1.2.3.4"})
            ).status_code == 429

    try:
        asyncio.run(exercise())
    finally:
        pipeline.close()
