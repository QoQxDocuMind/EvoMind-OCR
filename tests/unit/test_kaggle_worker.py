"""Offline notebook acceptance using the real ASGI gateway and simulated GPUs."""

import asyncio
import hashlib
import json
import subprocess
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import httpx
import pytest

from services.paddle.config import ConfigError, PredictionSettings, load_config
from services.paddle.kaggle import gpu, notebook, transport
from services.paddle.kaggle.coordinator import Coordinator, preflight
from services.paddle.kaggle.gpu import GPU, Engine, ProcessEngine
from services.paddle.kaggle.transport import FROZEN, RejectedError
from services.paddle.worker import ManagedPagePipeline, ModelIdentity, PaddleFactory
from tests.gateway import JOB, NOTEBOOK, OWNER, STATUS, TEAM, Rig
from tests.pages import PNG, _headers, _result


class FakeGPU:
    """Delay one device without blocking the real coordinator heartbeat."""

    def __init__(self, slot: int) -> None:
        self.device = GPU(
            uuid=f"GPU-00000000-0000-0000-0000-{slot:012d}", name="Tesla T4"
        )
        self.starts = 0
        self.calls = 0
        self.running = False
        self.hold = asyncio.Event()
        self.hold.set()
        self.measured = FROZEN
        self.fail = False
        self.seen: list[PredictionSettings | None] = []

    async def load(self) -> ModelIdentity:
        self.starts += 1
        self.running = True
        return self.measured

    def alive(self) -> bool:
        return self.running

    async def infer(
        self, png: bytes, preview: PredictionSettings | None = None
    ) -> bytes:
        assert png == PNG
        self.seen.append(preview)
        self.calls += 1
        await self.hold.wait()
        if self.fail:
            self.fail = False
            raise ValueError("private native failure")
        if preview:
            return _result(
                self.device.uuid,
                model_settings={
                    "use_layout_detection": True,
                    "merge_layout_blocks": preview.merge_layout_blocks,
                    "use_layout_deform": preview.use_layout_deform,
                },
            )
        return _result(self.device.uuid)

    async def close(self) -> None:
        self.running = False


async def _wait(check: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not check():
            await asyncio.sleep(0.01)


@asynccontextmanager
async def _gateway(root: Path) -> AsyncIterator[tuple[Rig, httpx.AsyncClient]]:
    rig = Rig(root)
    rig.now = int(time.time())
    rig.issue()
    rig.pipeline.identity = FROZEN
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=rig.app),
            base_url="https://testserver",
            headers=NOTEBOOK,
        ) as c:
            yield rig, c
    finally:
        rig.pipeline.close()
        assert not (root / "fake.png").exists()


@asynccontextmanager
async def _session(
    root: Path, engines: list[Engine]
) -> AsyncIterator[tuple[Rig, httpx.AsyncClient, Coordinator]]:
    async with _gateway(root) as (rig, c):
        manager = Coordinator(c, engines)
        worker = asyncio.create_task(manager.run(await preflight(c)))
        try:
            await _wait(lambda: worker.done() or rig.slot.status().accepting_jobs)
            if worker.done():
                await worker
            yield rig, c, manager
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
            assert not any(engine.alive() for engine in engines)
            assert rig.slot.session is None


async def _submit(
    c: httpx.AsyncClient, r: Rig, count: int, seconds: float = 60
) -> None:
    manifest = r.manifest() | {
        "requested_indices": list(range(count)),
        "expected_model_digest": FROZEN.digest,
    }
    reply = await c.put(
        JOB, headers=OWNER | {"X-Request-Timeout-Seconds": str(seconds)}, json=manifest
    )
    assert reply.status_code == 201
    for i in range(count):
        response = await c.put(f"{JOB}/pages/{i}", headers=_headers(), content=PNG)
        assert response.status_code == 201


def test_preview_retry_and_next_default_job(tmp_path: Path) -> None:
    async def work() -> None:
        engine = FakeGPU(0)
        engine.fail = True
        async with _session(tmp_path, [engine]) as (r, c, _):
            defaults = (await c.get("/capabilities", headers=TEAM)).json()["kaggle"][
                "preview_defaults"
            ]
            configured = PredictionSettings.model_validate(
                defaults
                | {
                    "layout_threshold": 0.45,
                    "use_layout_deform": True,
                    "merge_layout_blocks": True,
                }
            )
            for key, preview in ((JOB, configured), (JOB[:-1] + "c", None)):
                manifest = r.manifest() | {"requested_indices": [0]}
                if preview:
                    manifest["ocr_settings"] = preview.model_dump()
                admission = await c.put(key, headers=OWNER, json=manifest)
                assert admission.status_code == 201
                assert admission.json().get("ocr_settings") == manifest.get(
                    "ocr_settings"
                )
                page = key + "/pages/0"
                assert (
                    await c.put(page, headers=_headers(), content=PNG)
                ).status_code == 201
                async with asyncio.timeout(6):
                    while not (await c.get(key, headers=OWNER)).json()[
                        "available_result_indices"
                    ]:
                        await asyncio.sleep(0.02)
                result = (await c.get(page + "/result", headers=OWNER)).json()
                if preview:
                    assert result["ocr_settings"] == preview.model_dump()
                    assert result["labeling_eligible"] is False
                else:
                    assert (
                        "ocr_settings" not in result
                        and "labeling_eligible" not in result
                    )
                assert (
                    await c.put(
                        page + "/ack",
                        headers=OWNER,
                        json={"result_sha256": result["result_sha256"]},
                    )
                ).status_code == 204
                assert (
                    await c.put(key + "/complete", headers=OWNER)
                ).status_code == 200
            assert engine.seen == [configured, configured, None]
            assert engine.starts == 1

    asyncio.run(work())


def test_restart_one_to_two_gpus_with_same_key(tmp_path: Path) -> None:
    async def work() -> None:
        async with _gateway(tmp_path) as (rig, client):
            rig.issue(reusable=True)
            first = Coordinator(client, [FakeGPU(0)])
            initial = await preflight(client)
            worker = asyncio.create_task(first.run(initial))
            await _wait(lambda: rig.slot.status().accepting_jobs)
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
            assert rig.slot.status().status == "offline"
            second = Coordinator(client, [FakeGPU(0), FakeGPU(1)])
            again = await preflight(client)
            assert again.expires_at == initial.expires_at
            worker = asyncio.create_task(second.run(again))
            try:
                await _wait(lambda: rig.slot.status().accepting_jobs)
                assert first.sid != second.sid and first.generation != second.generation
                assert rig.slot.status().gpu_count == 2
                await _submit(client, rig, 2)
                async with asyncio.timeout(5):
                    while True:
                        snapshot = (await client.get(JOB, headers=OWNER)).json()
                        if len(snapshot["available_result_indices"]) == 2:
                            break
                        await asyncio.sleep(0.01)
                stale = NOTEBOOK | first.headers
                claim = "/kaggle/v1/worker/claims/" + "a" * 32
                late = await client.put(claim, headers=stale, json={"slot": 0})
                assert late.status_code == 409
                assert not rig.pipeline.loaded()
            finally:
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker

    asyncio.run(work())


def test_dual_workers_heartbeat_out_of_order_and_completion(tmp_path: Path) -> None:
    async def work() -> None:
        a, b = FakeGPU(0), FakeGPU(1)
        a.hold.clear()
        b.hold.clear()
        async with _session(tmp_path, [a, b]) as (r, c, manager):
            await _submit(c, r, 2)
            await _wait(lambda: a.calls == 1 and b.calls == 1)
            manager.changed.set()
            await _wait(lambda: manager.sequence >= 2)
            b.hold.set()
            async with asyncio.timeout(3):
                while not (snap := (await c.get(JOB, headers=OWNER)).json())[
                    "available_result_indices"
                ]:
                    await asyncio.sleep(0.01)
            assert len(snap["in_flight_indices"]) == 1
            a.hold.set()
            await _wait(lambda: not manager.active)
            for i in range(2):
                url = f"{JOB}/pages/{i}"
                result = (await c.get(url + "/result", headers=OWNER)).json()
                assert (
                    result["model_digest"] == FROZEN.digest
                    and result["page_index"] == i
                )
                assert result["page"]["parsing_res_list"][0]["group_id"] == 8
                assert (
                    await c.put(
                        url + "/ack",
                        headers=OWNER,
                        json={"result_sha256": result["result_sha256"]},
                    )
                ).status_code == 204
            assert (await c.put(JOB + "/complete", headers=OWNER)).json()[
                "state"
            ] == "complete"
            assert (await c.get("/status", headers=TEAM)).json()["status"] == "ready"

    asyncio.run(work())


@pytest.mark.parametrize("cancel", [True, False])
def test_stop_hung_inference_and_reverify_before_ready(
    tmp_path: Path, cancel: bool
) -> None:
    async def work() -> None:
        engine = FakeGPU(0)
        engine.hold.clear()
        async with _session(tmp_path, [engine]) as (r, c, manager):
            await _submit(c, r, 1, 60 if cancel else 1.2)
            await _wait(lambda: engine.calls == 1)
            if cancel:
                assert (await c.delete(JOB, headers=OWNER)).status_code == 204
                manager.changed.set()
            await _wait(lambda: engine.starts == 2 and r.slot.status().accepting_jobs)
            assert engine.alive() and not manager.active
            snap = (await c.get(JOB, headers=OWNER)).json()
            assert snap["state"] in ("cancelled", "expired", "failed")
            assert (
                snap["missing_indices"] == [0] and not snap["available_result_indices"]
            )

    asyncio.run(work())


def test_one_reassignment_and_revocation(tmp_path: Path) -> None:
    async def work() -> None:
        engine = FakeGPU(0)
        engine.fail = True
        async with _gateway(tmp_path) as (r, c):
            manager = Coordinator(c, [engine])
            task = asyncio.create_task(manager.run(await preflight(c)))
            await _wait(lambda: r.slot.status().accepting_jobs)
            await _submit(c, r, 1)
            await _wait(lambda: engine.calls == 2 and not manager.active)
            r.grant.unlink()
            manager.changed.set()
            with pytest.raises(ExceptionGroup) as failure:
                await asyncio.wait_for(task, 3)
            assert failure.value.subgroup(RejectedError)
            assert not engine.alive()
            assert (await c.get(STATUS, headers=TEAM)).json()["status"] == "offline"
            assert (
                await c.get(JOB + "/pages/0/result", headers=OWNER)
            ).status_code == 200

    asyncio.run(work())


def test_worker_rejects_mismatched_gateway_or_second_child(tmp_path: Path) -> None:
    async def work() -> None:
        async with _gateway(tmp_path) as (r, c):
            info = await preflight(c)
            assert r.slot.session is None
            first, second = FakeGPU(0), FakeGPU(1)
            second.measured = FROZEN.model_copy(update={"digest": "a" * 64})
            with pytest.raises(ValueError, match="identity"):
                await Coordinator(c, [first, second]).run(info)
            assert not first.running and not second.running and r.slot.session is None
            r.pipeline.identity = second.measured
            with pytest.raises(ValueError, match="profile"):
                await preflight(c)

    asyncio.run(work())


def test_ambiguous_reply_replays_same_claim_and_redirect_fails() -> None:
    requests: list[tuple[str, bytes]] = []

    async def respond(req: httpx.Request) -> httpx.Response:
        requests.append((req.url.path, req.content))
        if len(requests) == 1:
            raise httpx.ReadError("lost reply")
        if len(requests) == 2:
            return httpx.Response(204)
        return httpx.Response(307, headers={"Location": "https://elsewhere.invalid/"})

    async def work() -> None:
        async with httpx.AsyncClient(
            base_url="https://testserver", transport=httpx.MockTransport(respond)
        ) as c:
            await transport.request(
                c, "PUT", "claims/test", data=b"{}", deadline=time.monotonic() + 3
            )
            assert requests[0] == requests[1]
            with pytest.raises(RejectedError):
                await transport.request(
                    c, "GET", "preflight", deadline=time.monotonic() + 3
                )
            assert len(requests) == 3
        async with transport.client(
            notebook.ROOT / "certs/kitsura-ocr.crt", "fixture"
        ) as secure:
            with pytest.raises(ValueError, match="destination"):
                await secure.get("https://elsewhere.invalid/")

    asyncio.run(work())


def test_capacity_and_session_limits_before_load(tmp_path: Path) -> None:
    async def work() -> None:
        async with _gateway(tmp_path) as (_, client):
            settings = load_config().kaggle.model_copy(
                update={"max_gpus": 1, "session_seconds": 1300}
            )
            first = FakeGPU(0)
            with pytest.raises(ConfigError, match="capacity"):
                Coordinator(client, [first, FakeGPU(1)], settings)
            manager = Coordinator(client, [first], settings)
            info = await preflight(client)
            with pytest.raises(ValueError, match="grant exceeds"):
                await manager.run(
                    info.model_copy(update={"expires_at": int(time.time()) + 1500})
                )
            assert first.starts == 0

    asyncio.run(work())


def test_discovery_and_isolated_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = FakeGPU(0).device
    other = FakeGPU(1).device

    def listing(*args: object, **kwargs: object) -> str:
        return f"0, {device.uuid}, Tesla T4\n1, {other.uuid}, Tesla T4"

    monkeypatch.setattr(subprocess, "check_output", listing)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    assert gpu.discover(2) == [other, device]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,1")
    with pytest.raises(RuntimeError):
        gpu.discover(2)
    # Stand-ins are confined to the spawned interpreter in this temporary folder.
    (tmp_path / "paddle.py").write_text("""
class cuda:
    device_count=staticmethod(lambda: 1)
    get_device_name=staticmethod(lambda i: "Tesla T4")
class device:
    get_device=staticmethod(lambda: "gpu:0")
    cuda=cuda
""")
    (tmp_path / "paddleocr.py").write_text("""
from pathlib import Path
import os
class PaddleOCRVL:
    def __init__(self, **kwargs):
        if os.environ["EXPECTED_GPU"] != "local":
            assert os.environ["CUDA_VISIBLE_DEVICES"]==os.environ["EXPECTED_GPU"]
        assert kwargs["device"]=="gpu:0" and kwargs["pipeline_version"]=="v1.8"
        assert kwargs["use_layout_detection"] and not kwargs["merge_layout_blocks"]
        expected = 3 if os.environ["EXPECTED_GPU"] == "local" else 2
        assert kwargs["cpu_threads"] == expected and kwargs["layout_threshold"]==0.30
        assert int(os.environ["OMP_NUM_THREADS"]) == expected
    def predict(self,path,*,use_layout_deform,merge_layout_blocks,min_pixels,max_pixels,
                layout_threshold,layout_nms,layout_deform_conf_thresh,layout_deform_min_roll,
                layout_deform_min_shear,layout_deform_min_keystone,max_new_tokens,**kwargs):
        assert use_layout_deform == (layout_threshold==0.4) and not merge_layout_blocks
        assert (min_pixels,max_pixels)==(112896,1003520)
        assert Path(path).read_bytes().startswith(b"\\x89PNG")
        assert kwargs["temperature"]==0 and max_new_tokens==4096
        assert layout_threshold in (0.3,0.4) and layout_nms and layout_deform_conf_thresh==0.9
        assert layout_deform_min_roll==layout_deform_min_shear==layout_deform_min_keystone==2
        assert not kwargs["use_doc_unwarping"] and not kwargs["use_doc_orientation_classify"]
        settings=dict(use_layout_detection=True, use_doc_preprocessor=False,
                      use_layout_deform=use_layout_deform, merge_layout_blocks=False, use_chart_recognition=False,
                      use_seal_recognition=False, use_ocr_for_image_block=False, format_block_content=False)
        self.json={"res":{"width":64,"height":40,"model_settings":settings,
                         "parsing_res_list":[],"extra_native":42}}
        return [self]
""")
    for name, version in (
        ("paddleocr", "3.8.0"),
        ("paddlex", "3.8.0"),
        ("paddlepaddle_gpu", "3.2.2"),
    ):
        metadata = tmp_path / f"{name}-{version}.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
    for model, weights in (
        ("PP-DocLayoutV4", "inference.pdiparams"),
        ("PaddleOCR-VL-1.8", "model.safetensors"),
    ):
        folder = tmp_path / "official_models" / model
        folder.mkdir(parents=True)
        (folder / weights).write_bytes(b"test")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("EXPECTED_GPU", device.uuid)

    async def work() -> None:
        engine = ProcessEngine(device, tmp_path, tmp_path)
        try:
            async with asyncio.timeout(15):
                identity = await engine.load()
                assert (
                    identity.runtime == FROZEN.runtime
                    and identity.digest != FROZEN.digest
                )
                assert json.loads(await engine.infer(PNG))["extra_native"] == 42
                preview = (
                    load_config()
                    .resolve()
                    .settings.prediction_settings()
                    .model_copy(
                        update={"layout_threshold": 0.4, "use_layout_deform": True}
                    )
                )
                assert json.loads(await engine.infer(PNG, preview))["model_settings"][
                    "use_layout_deform"
                ]
                assert not json.loads(await engine.infer(PNG))["model_settings"][
                    "use_layout_deform"
                ]
                assert not engine.path.exists()
        finally:
            await engine.close()
        assert not engine.alive()

    asyncio.run(work())

    # Windows spawn carries the reviewed config into a fresh Local child.
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("EXPECTED_GPU", "local")
    source = tmp_path / "local.png"
    source.write_bytes(PNG)
    factory = PaddleFactory(device="gpu:0", cache=tmp_path, cpu_threads=3)
    local = ManagedPagePipeline(
        factory, startup_timeout=15, request_timeout=20, log_file=tmp_path / "local.log"
    )
    try:
        for _ in range(2):
            page = local.read_page(str(source)).res
            assert (
                page.model_settings
                and page.model_settings["merge_layout_blocks"] is False
            )
            assert page.width == 64 and page.height == 40
        assert local.identity is not None and local.identity.digest != FROZEN.digest
    finally:
        local.close()
    assert (tmp_path / "local.log").read_text().count("Worker ready pid=") == 1


def test_notebook_offline_defaults_and_contents(tmp_path: Path) -> None:
    dest = tmp_path / "worker.ipynb"
    notebook.build(dest)
    original = dest.read_bytes()
    notebook.build(dest)
    assert dest.read_bytes() == original
    nb = json.loads(dest.read_bytes())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
    code = [
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    ]
    for src in code:
        compile(src, "cell", "exec")
    assert len(code) == len(nb["cells"]) == 4
    assert len(original) < 8192 and b"ARCHIVE =" not in original
    assert "CHECK_GATEWAY = False" in code[0] and "START_WORKER = False" in code[0]
    assert f"{notebook.RELEASES}/{notebook.RELEASE}/{notebook.ASSET}" in code[0]
    bundle = (tmp_path / notebook.ASSET).read_bytes()
    assert hashlib.sha256(bundle).hexdigest() in code[0]
    with ZipFile(BytesIO(bundle)) as archive:
        config = load_config()
        assert "services/paddle/kaggle/checkpoints.py" in archive.namelist()
        assert set(archive.namelist()) == set(notebook.SOURCES) | {
            "kitsura-ocr.crt"
        } | set(notebook._settings(config))
        archive.extractall(tmp_path / "unpacked")
        assert load_config(tmp_path / "unpacked" / "config") == config
        assert b"BEGIN CERTIFICATE" in archive.read("kitsura-ocr.crt")
        assert not any(
            b"PRIVATE KEY-----" in archive.read(name) for name in archive.namelist()
        )


def test_notebook_rejects_modified_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "worker.ipynb"
    with pytest.raises(ValueError):
        notebook.build(dest, release="main")
    notebook.build(dest, run_all=True)
    code = ["".join(cell["source"]) for cell in json.loads(dest.read_bytes())["cells"]]
    scope: dict[str, object] = {"worker": object(), "prepared": True}
    exec(code[0], scope)
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *args, **kwargs: BytesIO(b"bad")
    )
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        exec(code[1], scope)
    assert scope["worker"] is None and not scope["prepared"]


def test_notebook_verifies_before_reading_secret(tmp_path: Path) -> None:
    dest = tmp_path / "worker.ipynb"
    notebook.build(dest, run_all=True)
    code = ["".join(cell["source"]) for cell in json.loads(dest.read_bytes())["cells"]]

    def reject(timeout: int) -> None:
        assert timeout == load_config().kaggle.model_load_seconds
        raise RuntimeError("checkpoint verification failed")

    scope: dict[str, object] = {
        "worker": {"install": lambda: None, "prepare_checkpoints": reject}
    }
    exec(code[0], scope)
    with pytest.raises(RuntimeError, match="checkpoint verification failed"):
        exec(code[2], scope)
    with pytest.raises(RuntimeError, match="setup cell"):
        exec(code[3], scope)
