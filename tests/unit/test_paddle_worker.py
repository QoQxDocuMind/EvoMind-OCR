"""Check isolated worker deadlines and diagnostics without loading model weights."""

import base64
import io
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from services.paddle import worker as paddle_service
from services.paddle.worker import (
    ManagedPagePipeline,
    ModelIdentity,
    PaddleFactory,
    PagePipeline,
    ReaderServiceError,
    configure_cpu_threads,
    handler_type,
)


def test_cpu_threads_configure_dynamic_and_static_math_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dynamic VLM inference must not inherit Paddle's single thread default."""
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(variable, "1")
    configure_cpu_threads(4)
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert os.environ["MKL_NUM_THREADS"] == "4"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "4"
    with pytest.raises(ValueError, match="positive"):
        configure_cpu_threads(0)


class FakeResult:
    """Supply a native page envelope with pixel coordinates."""

    @property
    def json(self) -> dict[str, object]:
        """Return a minimal valid page in image pixels."""
        return {"res": {"parsing_res_list": []}}


_IMAGE_MODES = {b"ok": 0, b"slow": 10, b"crash": 20, b"error": 30, b"brief": 40}


def page_bytes(mode: bytes) -> bytes:
    """Encode a fake predictor fixture as a PNG with a dark corner marker."""
    output = io.BytesIO()
    with Image.new("L", (32, 32), 255) as page:
        page.putpixel((0, 0), _IMAGE_MODES[mode])
        page.save(output, format="PNG")
    return output.getvalue()


class FakePipeline:
    """Simulate success, slow generation, native errors, and native process death."""

    def predict(self, path: str) -> dict[str, object]:
        """Select fake behavior from the image marker and return an empty result."""
        with Image.open(path) as image, image.convert("L") as gray:
            mode = gray.getpixel((0, 0))
        if mode == _IMAGE_MODES[b"slow"]:
            time.sleep(30)
        if mode == _IMAGE_MODES[b"brief"]:
            time.sleep(1)
        if mode == _IMAGE_MODES[b"crash"]:
            os._exit(17)
        if mode == _IMAGE_MODES[b"error"]:
            raise ValueError("native predictor detail")
        return FakeResult().json


def test_v18_loads_full_pipeline_with_both_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the upgraded factory and model identity without loading Paddle."""
    models = tmp_path / "official_models"
    recognizer = models / "PaddleOCR-VL-1.8" / "model.safetensors"
    recognizer.parent.mkdir(parents=True)
    recognizer.write_bytes(b"recognizer weights")
    layout = models / "PP-DocLayoutV4" / "inference.pdiparams"
    layout.parent.mkdir()
    layout.write_bytes(b"layout weights")

    class Native:
        from unittest.mock import Mock

        paddlex_pipeline = Mock()

        def predict(
            self,
            path: str,
            *,
            use_layout_deform: bool,
            merge_layout_blocks: bool,
            min_pixels: int,
            max_pixels: int,
            max_new_tokens: int,
            layout_threshold: float,
            layout_nms: bool,
            layout_deform_conf_thresh: float,
            layout_deform_min_roll: float,
            layout_deform_min_shear: float,
            layout_deform_min_keystone: float,
            **options: object,
        ) -> None:
            raise AssertionError("Unexpected inference during construction")

    def constructor(**options: object) -> Native:
        assert options["pipeline_version"] == "v1.8"
        assert options["use_layout_detection"] is True
        assert options["use_layout_deform"] is False
        assert options["merge_layout_blocks"] is False
        assert options["use_doc_orientation_classify"] is False
        assert options["use_doc_unwarping"] is False
        assert options["use_ocr_for_image_block"] is False
        return Native()

    monkeypatch.setitem(
        sys.modules, "paddleocr", SimpleNamespace(PaddleOCRVL=constructor)
    )
    monkeypatch.setattr(
        paddle_service, "_paddle_distribution", lambda: "paddlepaddle==3.3.1"
    )
    monkeypatch.setattr(
        paddle_service,
        "version",
        dict.fromkeys(("paddleocr", "paddlex"), "3.8.0").__getitem__,
    )
    for key in (
        "PADDLE_PDX_CACHE_HOME",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        monkeypatch.setenv(key, "")

    factory = PaddleFactory(device="cpu", cache=tmp_path)
    _, identity = factory()
    assert factory.cached_identity() == identity
    assert identity.revision == "PaddleOCR-VL-1.8"
    assert identity.preprocessing.startswith(
        "PaddleOCR-VL-1.8;layout=true;layout_model=PP-DocLayoutV4;"
    )
    assert "merge_layout_blocks=false;" in identity.preprocessing
    assert "orientation=false;unwarping=false;" in identity.preprocessing
    unrelated = models / "unrelated-model" / "weights.bin"
    unrelated.parent.mkdir()
    unrelated.write_bytes(b"unrelated weights")
    metadata = layout.parent / ".cache" / "download.json"
    metadata.parent.mkdir()
    metadata.write_bytes(b"local download metadata")
    assert factory()[1].digest == identity.digest
    layout.write_bytes(b"changed layout weights")
    assert factory()[1].digest != identity.digest
    layout.write_bytes(b"layout weights")
    recognizer.write_bytes(b"changed recognition weights")
    assert factory()[1].digest != identity.digest
    layout.unlink()
    assert factory.cached_identity() is None
    with pytest.raises(ValueError, match="missing PP-DocLayoutV4"):
        factory()


def fake_factory() -> tuple[PagePipeline, ModelIdentity]:
    """Construct a small pickleable substitute in the spawned process."""
    return FakePipeline(), ModelIdentity(
        revision="fake", digest="a" * 64, runtime="fake"
    )


def failing_factory() -> tuple[PagePipeline, ModelIdentity]:
    """Expose the original startup exception to the parent."""
    raise RuntimeError("checkpoint missing")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows console handles")
def test_worker_console_redirection(tmp_path: Path) -> None:
    """Exercise WindowsConsoleIO even when pytest itself uses capture pipes."""
    probe = tmp_path / "probe.py"
    probe.write_text(
        """import sys
from pathlib import Path
from services.paddle.worker import ManagedPagePipeline
from tests.unit.test_paddle_worker import fake_factory, page_bytes

def factory():
    print("stdout probe", flush=True)
    print("stderr probe", file=sys.stderr, flush=True)
    return fake_factory()

if __name__ == "__main__":
    assert sys.stderr.isatty()
    image = Path(__file__).with_suffix(".png")
    image.write_bytes(page_bytes(b"ok"))
    pipeline = ManagedPagePipeline(factory, log_file=image.with_suffix(".log"))
    try:
        pipeline.read_page(str(image))
    finally:
        pipeline.close()
""",
        encoding="utf-8",
    )
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    subprocess.run(
        [sys.executable, "-B", str(probe)],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        creationflags=subprocess.CREATE_NEW_CONSOLE,
        startupinfo=startup,
        timeout=30,
        check=True,
    )
    log = probe.with_suffix(".log").read_text(encoding="utf-8")
    assert "stdout probe" in log and "stderr probe" in log
    assert "Worker ready" in log and "lost sys.stderr" not in log


def slow_factory() -> tuple[PagePipeline, ModelIdentity]:
    """Simulate model initialization that exceeds the request deadline."""
    time.sleep(30)
    return fake_factory()


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), 0, -1])
def test_worker_deadline_must_be_finite_and_positive(timeout: float) -> None:
    """Invalid service budgets must fail before starting native model processes."""
    with pytest.raises(ValueError, match="finite and positive"):
        ManagedPagePipeline(fake_factory, request_timeout=timeout)
    with pytest.raises(ValueError, match="finite and positive"):
        ManagedPagePipeline(fake_factory, startup_timeout=timeout)
    with pytest.raises(ValueError, match="finite and positive"):
        ManagedPagePipeline(fake_factory, idle_timeout=timeout)


@pytest.fixture
def worker(tmp_path: Path) -> Iterator[ManagedPagePipeline]:
    """Start and always reap an isolated fake worker."""
    pipeline = ManagedPagePipeline(
        fake_factory,
        request_timeout=8,
        startup_timeout=10,
        log_file=tmp_path / "worker.log",
    )
    source = tmp_path / "warm.png"
    source.write_bytes(page_bytes(b"ok"))
    try:
        pipeline.read_page(str(source), timeout=8)
        yield pipeline
    finally:
        pipeline.close()


def predict(worker: ManagedPagePipeline, path: Path) -> None:
    """Call the public frozen page protocol with production settings."""
    worker.predict(str(path))


def test_native_error_preserves_detail_and_worker_survives(
    worker: ManagedPagePipeline,
    tmp_path: Path,
) -> None:
    """Recoverable native exceptions retain their class and precise message."""
    source = tmp_path / "source.png"
    source.write_bytes(page_bytes(b"error"))
    with pytest.raises(
        ReaderServiceError, match="ValueError: native predictor detail"
    ) as caught:
        predict(worker, source)
    assert caught.value.status == 422
    assert worker.available()
    source.write_bytes(page_bytes(b"ok"))
    predict(worker, source)
    assert "native predictor detail" in (tmp_path / "worker.log").read_text()


def test_dead_worker_is_replaced_only_on_the_next_request(
    worker: ManagedPagePipeline, tmp_path: Path
) -> None:
    """Health remains reachable while the next page replaces a dead worker."""
    process = worker._process
    assert process is not None
    process.terminate()
    process.join(timeout=5)
    assert worker.available()
    assert worker._process is process
    source = tmp_path / "source.png"
    source.write_bytes(page_bytes(b"ok"))
    predict(worker, source)
    assert worker._process is not process


@pytest.mark.parametrize(
    "mode,status,detail", [(b"slow", 504, "deadline"), (b"crash", 503, "exit_code=17")]
)
def test_failed_worker_is_reaped_and_replaced(
    worker: ManagedPagePipeline,
    tmp_path: Path,
    mode: bytes,
    status: int,
    detail: str,
) -> None:
    """Deadlines and process death never leave obsolete work in the next worker."""
    source = tmp_path / "source.png"
    source.write_bytes(page_bytes(mode))
    previous = worker._process
    assert previous is not None
    with pytest.raises(ReaderServiceError, match=detail) as caught:
        worker.read_page(str(source), timeout=1)
    assert caught.value.status == status
    assert not previous.is_alive()
    assert worker._process is None
    source.write_bytes(page_bytes(b"ok"))
    predict(worker, source)
    replacement = worker._process
    assert replacement is not None and replacement.pid != previous.pid


def test_startup_error_is_logged_and_reported(tmp_path: Path) -> None:
    """Startup failures reach the waiting request and clean up the child."""
    log = tmp_path / "failure.log"
    worker = ManagedPagePipeline(failing_factory, startup_timeout=15, log_file=log)
    try:
        assert not log.exists()
        with pytest.raises(
            ReaderServiceError, match="RuntimeError: checkpoint missing"
        ):
            predict(worker, tmp_path / "source.png")
        assert worker.available()
        assert worker._process is None
        assert "checkpoint missing" in log.read_text()
    finally:
        worker.close()


@pytest.mark.parametrize(("startup_timeout", "request_timeout"), [(5, 0.1), (0.1, 5)])
def test_cold_start_obeys_startup_and_request_deadlines(
    tmp_path: Path, startup_timeout: float, request_timeout: float
) -> None:
    """Model loading consumes the request budget and has its own cap."""
    worker = ManagedPagePipeline(
        slow_factory, startup_timeout=startup_timeout, log_file=tmp_path / "slow.log"
    )
    try:
        with pytest.raises(ReaderServiceError, match=r"0\.1s deadline") as caught:
            worker.read_page(
                str(tmp_path / "source.png"),
                timeout=request_timeout,
            )
        assert caught.value.status == 504
        assert worker.available()
        assert worker._process is None
    finally:
        worker.close()


def test_worker_rejects_a_checkpoint_identity_change(tmp_path: Path) -> None:
    """A freshly spawned worker must match the pinned service identity."""
    expected = ModelIdentity(revision="fake", digest="b" * 64, runtime="fake")
    worker = ManagedPagePipeline(
        fake_factory, identity=expected, log_file=tmp_path / "mismatch.log"
    )
    try:
        with pytest.raises(ReaderServiceError, match="model identity changed"):
            predict(worker, tmp_path / "source.png")
        assert worker.identity == expected
        assert worker._process is None
    finally:
        worker.close()


def test_http_stays_available_through_idle_unload_and_cold_restart(
    tmp_path: Path,
) -> None:
    """A long page keeps its worker, which exits only after the idle interval."""
    worker = ManagedPagePipeline(
        fake_factory, idle_timeout=0.5, log_file=tmp_path / "idle.log"
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_type(worker))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{server.server_port}", timeout=10
        ) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/identity").status_code == 503
            assert worker._process is None
            prompt = {"file": base64.b64encode(page_bytes(b"ok")).decode()}
            response = client.post("/layout-parsing", json=prompt)
            assert response.status_code == 200
            assert response.headers["X-Model-Digest"] == "a" * 64
            process = worker._process
            assert process is not None and process.is_alive()

            # This warm request outlasts the previous idle timer.
            warm = {"file": base64.b64encode(page_bytes(b"brief")).decode()}
            assert client.post("/layout-parsing", json=warm).status_code == 200
            assert worker._process is process
            # The idle timer owns process.join(). Concurrent waitpid calls race.
            timer = worker._idle_timer
            assert timer is not None
            timer.join(timeout=5)
            assert not timer.is_alive()
            assert not process.is_alive()
            assert client.get("/health").status_code == 200
            assert client.get("/identity").headers["X-Model-Digest"] == "a" * 64
            assert worker._process is None

            assert client.post("/layout-parsing", json=prompt).status_code == 200
            replacement = worker._process
            assert replacement is not None and replacement.pid != process.pid
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        worker.close()


def test_http_health_and_busy_response_during_generation(
    worker: ManagedPagePipeline,
) -> None:
    """Health stays responsive and a second page receives 503 while generation runs."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_type(worker))
    server_thread = Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    address = f"http://127.0.0.1:{server.server_port}"
    responses: list[httpx.Response] = []

    def send_slow_page() -> None:
        responses.append(
            httpx.post(
                address + "/layout-parsing",
                json={"file": base64.b64encode(page_bytes(b"slow")).decode()},
                headers={"X-Request-Timeout-Seconds": "1"},
                timeout=5,
            )
        )

    request_thread = Thread(target=send_slow_page)
    request_thread.start()
    try:
        deadline = time.monotonic() + 3
        while not worker._request_lock.locked() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert worker._request_lock.locked()
        assert httpx.get(address + "/health", timeout=0.5).status_code == 200
        busy = httpx.post(
            address + "/layout-parsing",
            json={"file": base64.b64encode(page_bytes(b"ok")).decode()},
            timeout=0.5,
        )
        assert busy.status_code == 503
        assert "busy" in busy.text
        request_thread.join(timeout=5)
        assert responses[0].status_code == 504
    finally:
        request_thread.join(timeout=5)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


def test_http_caller_deadline_bounds_native_work(
    worker: ManagedPagePipeline,
) -> None:
    """A caller's smaller budget terminates native work before transport grace."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_type(worker))
    server_thread = Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    address = f"http://127.0.0.1:{server.server_port}"
    try:
        response = httpx.post(
            address + "/layout-parsing",
            json={"file": base64.b64encode(page_bytes(b"slow")).decode()},
            headers={"X-Request-Timeout-Seconds": "0.05"},
            timeout=5,
        )
        assert response.status_code == 504
        assert "0.05s deadline" in response.text
        assert worker._process is None
        invalid = httpx.post(
            address + "/layout-parsing",
            json={"file": base64.b64encode(page_bytes(b"ok")).decode()},
            headers={"X-Request-Timeout-Seconds": "nan"},
            timeout=2,
        )
        assert invalid.status_code == 422
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)
