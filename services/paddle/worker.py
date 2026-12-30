"""Serve PaddleOCR-VL page recognition in its locked uv environment."""

import argparse
import base64
import hashlib
import logging
import math
import multiprocessing
import os
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
from multiprocessing.process import BaseProcess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Timer, current_thread
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from services.paddle.lifecycle import Engine, MODEL
from services.paddle.config import (
    ConfigError,
    Configuration,
    PredictionSettings,
    load_config,
)

if TYPE_CHECKING:
    from paddleocr import PaddleOCRVL

LOGGER = logging.getLogger(__name__)
DEFAULT_IDLE_TIMEOUT = 300


class PageResult(BaseModel):
    """Keep ordered source blocks and preprocessing settings as JSON evidence."""

    model_config = ConfigDict(extra="ignore")
    parsing_res_list: tuple[JsonValue, ...]
    model_settings: dict[str, JsonValue] | None = None
    width: int | None = None
    height: int | None = None


class NativeResult(BaseModel):
    """Paddle's JSON property wraps its page output under res."""

    model_config = ConfigDict(extra="ignore")
    res: PageResult


class PageRequest(BaseModel):
    """Accept only bounded image bytes and the configured deterministic pipeline."""

    model_config = ConfigDict(extra="forbid")
    file: str
    file_type: Literal[1] = Field(default=1, alias="fileType")
    layout: Literal[True] = Field(default=True, alias="useLayoutDetection")
    orientation: Literal[False] = Field(
        default=False, alias="useDocOrientationClassify"
    )
    unwarping: Literal[False] = Field(default=False, alias="useDocUnwarping")
    temperature: Literal[0] = 0


class RequestDeadline(BaseModel):
    """Validate a caller's maximum native inference time in seconds."""

    seconds: float = Field(gt=0, allow_inf_nan=False)


class ServiceHealth(BaseModel):
    """Declare whether the HTTP service can accept OCR requests."""

    status: Literal["ready", "unavailable"]
    mode: Literal["vl"] = "vl"


class ModelIdentity(BaseModel):
    """An actual startup checkpoint and runtime identity for experiment manifests."""

    name: str = "paddle"
    revision: str
    digest: str
    preprocessing: str = (
        "PaddleOCR-VL-1.8;layout=true;layout_model=PP-DocLayoutV4;layout_deform=false;"
        "merge_layout_blocks=false;orientation=false;unwarping=false;"
        "ocr_for_image_block=false;restructuring=false;"
        "generation=vllm-0.19.0-greedy-selective-v1;max_new_tokens=4096"
    )
    runtime: str
    quantization: str = "native"
    tokenizer_digest: str = ""


FROZEN = ModelIdentity(
    revision="PaddleOCR-VL-1.8",
    digest="1bebc763e16b2a90695e2b2bac0896f42c7047e4d82f983b097e40b5586ba74f",
    runtime="paddleocr==3.8.0;paddlex==3.8.0;paddlepaddle-gpu==3.3.1",
)


class MissingCheckpointError(ValueError):
    """A checkpoint still needs to be downloaded by the model worker."""


def checkpoint_digest(directory: Path) -> str:
    """Hash both checkpoints along with their configs and tokenizer assets."""
    digest = hashlib.sha256()
    for model, weights in (
        ("PP-DocLayoutV4", "inference.pdiparams"),
        ("PaddleOCR-VL-1.8", "model.safetensors"),
    ):
        model_dir = directory / model
        if not (model_dir / weights).is_file():
            raise MissingCheckpointError(
                f"Paddle model cache is missing {model}/{weights}"
            )
        for relative in sorted(
            path.relative_to(directory).as_posix()
            for path in model_dir.rglob("*")
            if path.is_file()
            and {".cache", "__pycache__"}.isdisjoint(path.relative_to(model_dir).parts)
            and not path.name.endswith(".lock")
        ):
            digest.update(relative.encode() + b"\0")
            with (directory / relative).open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


class PagePipeline(Protocol):
    """The worker owns the settings. Callers supply only the source page."""

    def predict(self, path: str) -> dict[str, object]:
        """Return one native page envelope."""
        ...


class ConfiguredPipeline:
    """One loaded model, with explicit options on every native call."""

    def __init__(self, native: "PaddleOCRVL", config: Configuration) -> None:
        self.deadline = 0.0
        self._native = native
        self._config = config
        self._baseline = config.resolve().settings
        self._defaults = self._baseline.prediction_settings()
        # Fail before a child can report ready if the runtime lacks page controls.
        parameters = signature(native.predict).parameters
        required = set(PredictionSettings.model_fields)
        if not required.issubset(parameters):
            raise ConfigError("Paddle lacks required per-page controls")

    def predict(self, path: str) -> dict[str, object]:
        """Ordinary requests always execute the reviewed baseline."""
        return self._run(path, self._defaults)

    def preview(self, path: str, settings: PredictionSettings) -> dict[str, object]:
        """Apply a complete snapshot for this prediction only."""
        return self._run(path, settings)

    def compare_offline(self, path: str, profile_id: str) -> dict[str, object]:
        """Compare A-D in isolation without changing defaults or loading more weights."""
        settings = self._config.resolve(profile_id, preview=True).settings
        allowed = self._baseline.model_copy(
            update={
                "use_layout_deform": settings.use_layout_deform,
                "merge_layout_blocks": settings.merge_layout_blocks,
            }
        )
        if settings != allowed:
            raise ConfigError("Profile requires different model initialization")
        return self.preview(path, settings.prediction_settings())

    def _run(self, path: str, settings: PredictionSettings) -> dict[str, object]:
        model = self._baseline
        results = self._native.predict(
            path,
            use_layout_detection=model.use_layout_detection,
            use_doc_orientation_classify=model.use_doc_orientation_classify,
            use_doc_unwarping=model.use_doc_unwarping,
            use_layout_deform=settings.use_layout_deform,
            merge_layout_blocks=settings.merge_layout_blocks,
            layout_threshold=settings.layout_threshold,
            layout_nms=settings.layout_nms,
            layout_deform_conf_thresh=settings.layout_deform_conf_thresh,
            layout_deform_min_roll=settings.layout_deform_min_roll,
            layout_deform_min_shear=settings.layout_deform_min_shear,
            layout_deform_min_keystone=settings.layout_deform_min_keystone,
            use_ocr_for_image_block=model.use_ocr_for_image_block,
            use_seal_recognition=model.use_seal_recognition,
            use_chart_recognition=model.use_chart_recognition,
            format_block_content=model.format_block_content,
            temperature=model.temperature,
            max_new_tokens=settings.max_new_tokens,
            min_pixels=settings.min_pixels,
            max_pixels=settings.max_pixels,
        )
        if len(results) != 1:
            raise ValueError("expected exactly one parsed page")
        envelope = results[0].json
        page = envelope.get("res")
        reported = page.get("model_settings") if isinstance(page, dict) else None
        expected = {
            "use_layout_detection": model.use_layout_detection,
            "use_layout_deform": settings.use_layout_deform,
            "merge_layout_blocks": settings.merge_layout_blocks,
            "use_doc_preprocessor": False,
            "use_chart_recognition": model.use_chart_recognition,
            "use_seal_recognition": model.use_seal_recognition,
            "use_ocr_for_image_block": model.use_ocr_for_image_block,
            "format_block_content": model.format_block_content,
        }
        if (
            not isinstance(reported, dict)
            or any(reported.get(key) is not value for key, value in expected.items())
            or reported.get("use_doc_orientation_classify", False) is not False
            or reported.get("use_doc_unwarping", False) is not False
        ):
            raise ValueError("Native page settings differ from requested profile")
        return envelope


class WorkerRequest(BaseModel):
    """Carry one source image path across the isolated process boundary."""

    model_config = ConfigDict(extra="forbid")
    path: str
    deadline: float
    preview: PredictionSettings | None = None


class WorkerReply(BaseModel):
    """Validate worker startup, page output, and native failure diagnostics."""

    kind: Literal["ready", "result", "error"]
    identity: ModelIdentity | None = None
    result: NativeResult | None = None
    exception_type: str = ""
    message: str = ""


class ReaderServiceError(RuntimeError):
    """Preserve a reader failure and its HTTP status."""

    def __init__(self, message: str, status: int = 503) -> None:
        super().__init__(message)
        self.status = status


type PipelineFactory = Callable[[], tuple[PagePipeline, ModelIdentity]]


class WorkerConnection(Protocol):
    """Common byte-pipe boundary for Windows and POSIX multiprocessing."""

    def send_bytes(self, data: bytes, /) -> None:
        """Send a serialized worker message."""
        ...

    def recv_bytes(self, /) -> bytes:
        """Read one complete serialized worker message."""
        ...

    def poll(self, timeout: float, /) -> bool:
        """Wait up to timeout seconds for a message."""
        ...

    def close(self) -> None:
        """Release this end of the pipe."""
        ...


def _paddle_distribution() -> str:
    installed = []
    for name in ("paddlepaddle", "paddlepaddle-gpu"):
        try:
            installed.append(f"{name}=={version(name)}")
        except PackageNotFoundError:
            continue
    if len(installed) != 1:
        raise RuntimeError(
            "Install exactly one Paddle runtime: use the cpu group or the gpu group."
        )
    return installed[0]


def configure_cpu_threads(threads: int) -> None:
    """Set native math thread counts before importing Paddle in its worker."""
    if threads <= 0:
        raise ValueError("CPU thread count must be positive")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = str(threads)


class PaddleFactory(BaseModel):
    """Configure model initialization inside the spawned child only."""

    device: str
    cache: Path
    cpu_threads: int = Field(default=4, gt=0)
    config: Configuration = Field(default_factory=load_config)
    server_slot: int = Field(default=0, ge=0, le=1)

    def __call__(self) -> tuple[ConfiguredPipeline, ModelIdentity]:
        """Load layout weights, configure the vLLM client and verify local assets."""
        os.environ["PADDLE_PDX_CACHE_HOME"] = str(self.cache.resolve())
        configure_cpu_threads(self.cpu_threads)
        from paddleocr import PaddleOCRVL

        model = self.config.resolve().settings
        pipeline = PaddleOCRVL(
            pipeline_version=model.pipeline_version,
            device=self.device,
            layout_detection_model_name=model.layout_detection_model_name,
            vl_rec_model_name=model.vl_rec_model_name,
            vl_rec_backend=model.vl_rec_backend,
            vl_rec_server_url=f"http://127.0.0.1:{self.config.local.recognition_port + self.server_slot}/v1",
            vl_rec_api_model_name=MODEL,
            vl_rec_max_concurrency=self.config.local.recognition_concurrency,
            layout_threshold=model.layout_threshold,
            layout_nms=model.layout_nms,
            layout_deform_conf_thresh=model.layout_deform_conf_thresh,
            layout_deform_min_roll=model.layout_deform_min_roll,
            layout_deform_min_shear=model.layout_deform_min_shear,
            layout_deform_min_keystone=model.layout_deform_min_keystone,
            use_doc_orientation_classify=model.use_doc_orientation_classify,
            use_doc_unwarping=model.use_doc_unwarping,
            use_layout_detection=model.use_layout_detection,
            use_layout_deform=model.use_layout_deform,
            merge_layout_blocks=model.merge_layout_blocks,
            cpu_threads=self.cpu_threads,
            use_ocr_for_image_block=model.use_ocr_for_image_block,
            use_chart_recognition=model.use_chart_recognition,
            use_seal_recognition=model.use_seal_recognition,
            format_block_content=model.format_block_content,
        )
        from services.paddle.recognition import install_recovery

        configured = ConfiguredPipeline(pipeline, self.config)
        install_recovery(pipeline, configured, self.config.local.repetition_count)
        return configured, self._identity()

    def cached_identity(self) -> ModelIdentity | None:
        """Identify installed checkpoints without importing Paddle or loading the GPU."""
        with suppress(MissingCheckpointError):
            return self._identity()
        return None

    def _identity(self) -> ModelIdentity:
        digest = checkpoint_digest(self.cache.resolve() / "official_models")
        engine = _paddle_distribution()
        return ModelIdentity(
            revision="PaddleOCR-VL-1.8",
            digest=digest,
            runtime=f"paddleocr=={version('paddleocr')};paddlex=={version('paddlex')};{engine}",
        )


def _worker_main(
    connection: WorkerConnection, factory: PipelineFactory, log_file: Path
) -> None:
    """Load and run one model, sending validated JSON messages over a pipe."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", buffering=1, encoding="utf-8") as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        if os.name == "nt":
            # WindowsConsoleIO cannot write to a file after dup2. Reopen the
            # child streams without taking ownership of the native descriptors.
            sys.stdout = open(1, "w", buffering=1, encoding="utf-8", closefd=False)
            sys.stderr = open(2, "w", buffering=1, encoding="utf-8", closefd=False)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            force=True,
        )
        started = time.monotonic()
        try:
            pipeline, identity = factory()
            connection.send_bytes(
                WorkerReply(kind="ready", identity=identity).model_dump_json().encode()
            )
            LOGGER.info(
                "Worker ready pid=%s startup_seconds=%.3f",
                os.getpid(),
                time.monotonic() - started,
            )
            while True:
                try:
                    request = WorkerRequest.model_validate_json(connection.recv_bytes())
                except EOFError:
                    return
                started = time.monotonic()
                try:
                    LOGGER.info(
                        "Worker request started pid=%s image_bytes=%s",
                        os.getpid(),
                        Path(request.path).stat().st_size,
                    )
                    if isinstance(pipeline, ConfiguredPipeline):
                        pipeline.deadline = request.deadline
                    if request.preview is None:
                        native = pipeline.predict(request.path)
                    elif (
                        isinstance(pipeline, ConfiguredPipeline) and identity == FROZEN
                    ):
                        native = pipeline.preview(request.path, request.preview)
                    else:
                        raise ConfigError("Worker cannot run a settings preview")
                    output = NativeResult.model_validate(native)
                    reply = WorkerReply(kind="result", result=output)
                    LOGGER.info(
                        "Worker page parsed regions=%s",
                        len(output.res.parsing_res_list),
                    )
                except Exception as exc:
                    LOGGER.exception("Native reader failed")
                    reply = WorkerReply(
                        kind="error",
                        exception_type=type(exc).__name__,
                        message=str(exc),
                    )
                LOGGER.info(
                    "Worker request pid=%s seconds=%.3f result=%s",
                    os.getpid(),
                    time.monotonic() - started,
                    reply.kind,
                )
                connection.send_bytes(
                    reply.model_dump_json(exclude_unset=True).encode()
                )
        except Exception as exc:
            LOGGER.exception("Worker initialization or transport failed")
            with suppress(OSError, EOFError):
                connection.send_bytes(
                    WorkerReply(
                        kind="error",
                        exception_type=type(exc).__name__,
                        message=str(exc),
                    )
                    .model_dump_json()
                    .encode()
                )
            raise
        finally:
            connection.close()


class ManagedPagePipeline:
    """Load one isolated model worker on demand and release it when idle."""

    def __init__(
        self,
        factory: PipelineFactory,
        *,
        request_timeout: float = 180,
        startup_timeout: float = 600,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
        log_file: Path = Path(".workspace/artifacts/paddle-service.log"),
        identity: ModelIdentity | None = None,
    ) -> None:
        if any(
            not math.isfinite(timeout) or timeout <= 0
            for timeout in (request_timeout, startup_timeout, idle_timeout)
        ):
            raise ValueError("worker timeouts must be finite and positive")
        self.engine: Engine | None = None
        self.factory = factory
        self.request_timeout = request_timeout
        self.startup_timeout = startup_timeout
        self.idle_timeout = idle_timeout
        self.log_file = log_file
        self.identity = identity
        self._context = multiprocessing.get_context("spawn")
        self._process: BaseProcess | None = None
        self._connection: WorkerConnection | None = None
        self._state_lock = Lock()
        self._request_lock = Lock()
        self._closed = False
        self._ready = False
        self._idle_timer: Timer | None = None

    def start_engine(self, engine: Engine, deadline: float) -> None:
        """Verify the recognizer before exposing the gateway."""
        engine.start(deadline)
        self.engine = engine

    def _start(self) -> None:
        """Spawn the worker with the state lock held."""
        parent, child = self._context.Pipe()
        process = self._context.Process(
            target=_worker_main, args=(child, self.factory, self.log_file), daemon=True
        )
        self._connection = parent
        self._process = process
        try:
            process.start()
        finally:
            child.close()

    @staticmethod
    def _receive(
        connection: WorkerConnection, process: BaseProcess, deadline: float
    ) -> WorkerReply:
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                if connection.poll(min(0.1, remaining)):
                    return WorkerReply.model_validate_json(connection.recv_bytes())
            except (EOFError, OSError) as exc:
                process.join(timeout=0.2)
                raise ReaderServiceError(
                    f"worker exited: exit_code={process.exitcode}; {type(exc).__name__}: {exc}"
                ) from exc
            if not process.is_alive():
                process.join(timeout=0.2)
                raise ReaderServiceError(f"worker exited: exit_code={process.exitcode}")
        raise ReaderServiceError("worker deadline expired", 504)

    def _cancel_idle_timer(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _stop(self) -> None:
        """Close and reap the current process with the state lock held."""
        self._cancel_idle_timer()
        self._ready = False
        process, self._process = self._process, None
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()
        if process is not None and process.pid is not None:
            process.join(timeout=0.2)
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
            LOGGER.info(
                "Worker stopped pid=%s exit_code=%s", process.pid, process.exitcode
            )

    def _expire_idle_worker(self) -> None:
        with self._state_lock:
            if self._idle_timer is current_thread():
                LOGGER.info("Unloading Paddle worker after %gs idle", self.idle_timeout)
                self._stop()

    def unload_idle(self) -> None:
        """Reap a paused worker once its accepted request has finished."""
        if self._request_lock.acquire(blocking=False):
            try:
                with self._state_lock:
                    self._stop()
            finally:
                self._request_lock.release()

    def loaded(self) -> bool:
        """Report a resident child without waiting on a long inference."""
        process = self._process
        return self._ready and process is not None and process.is_alive()

    def available(self) -> bool:
        """Report whether HTTP accepts requests without starting a worker."""
        return not self._closed

    def close(self) -> None:
        """Cancel idle shutdown and reap any worker currently owned by the service."""
        with self._state_lock:
            self._closed = True
            self._stop()
        if self.engine is not None:
            self.engine.close()

    def predict(self, path: str) -> dict[str, object]:
        """Read a single page with the worker's configured defaults."""
        return self.read_page(path).model_dump(exclude_unset=True)

    def read_page(
        self,
        input: str,
        *,
        timeout: float | None = None,
        document_deadline: float | None = None,
        preview: PredictionSettings | None = None,
    ) -> NativeResult:
        """Read a page with a caller deadline in seconds capped by service policy."""
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("request timeout must be finite and positive")
        budget = min(self.request_timeout, timeout or self.request_timeout)
        deadline = time.monotonic() + budget
        if document_deadline is not None:
            deadline = min(deadline, document_deadline)
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise ReaderServiceError("document deadline expired", 504)
        if not self._request_lock.acquire(blocking=False):
            raise ReaderServiceError("worker busy; another page is running")
        startup = False
        leased = False
        try:
            if self.engine is not None:
                self.engine.begin(deadline)
                leased = True
            with self._state_lock:
                if self._closed:
                    raise ReaderServiceError("worker unavailable")
                self._cancel_idle_timer()
                startup = self._process is None or not self._process.is_alive()
                if startup:
                    self._stop()
                    startup_deadline = min(
                        deadline, time.monotonic() + self.startup_timeout
                    )
                    if time.monotonic() >= startup_deadline:
                        raise ReaderServiceError("worker deadline expired", 504)
                    self._start()
                process, connection = self._process, self._connection
            assert process is not None and connection is not None
            if startup:
                reply = self._receive(connection, process, startup_deadline)
                if reply.kind != "ready" or reply.identity is None:
                    raise ReaderServiceError(f"{reply.exception_type}: {reply.message}")
                with self._state_lock:
                    if self._closed:
                        raise ReaderServiceError("worker unavailable")
                    if self.identity is not None and self.identity != reply.identity:
                        raise ReaderServiceError(
                            "worker model identity changed during reload; restart the service before accepting the new model"
                        )
                    self.identity = reply.identity
                    self._ready = True
                startup = False
            if time.monotonic() >= deadline:
                raise ReaderServiceError("worker deadline expired", 504)
            request = WorkerRequest(path=input, preview=preview, deadline=deadline)
            connection.send_bytes(request.model_dump_json().encode())
            reply = self._receive(connection, process, deadline)
        except (ReaderServiceError, OSError, ValueError) as exc:
            with self._state_lock:
                self._stop()
            LOGGER.error(
                "Worker %s failed: %s", "startup" if startup else "request", exc
            )
            if isinstance(exc, ReaderServiceError):
                if exc.status == 504:
                    limit = min(budget, self.startup_timeout) if startup else budget
                    raise ReaderServiceError(
                        f"worker exceeded {limit:g}s deadline", 504
                    ) from exc
                raise
            raise ReaderServiceError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            if leased and self.engine is not None:
                self.engine.end()
            with self._state_lock:
                keep_layout = (
                    self.engine is not None
                    and self.engine.cfg.lifecycle == "always_warm"
                )
                if not self._closed and self._process is not None and not keep_layout:
                    timer = Timer(self.idle_timeout, self._expire_idle_worker)
                    timer.daemon = True
                    self._idle_timer = timer
                    timer.start()
                self._request_lock.release()
        if reply.kind == "error":
            raise ReaderServiceError(f"{reply.exception_type}: {reply.message}", 422)
        if reply.result is None:
            raise ReaderServiceError("worker returned no page result", 422)
        return reply.result


MAX_IMAGE_BYTES = 50_000_000


def get_response(
    path: str, pipeline: PagePipeline, model: ModelIdentity | None
) -> tuple[int, bytes]:
    """Read health and immutable identity without starting a worker."""
    if path == "/health":
        available = (
            not isinstance(pipeline, ManagedPagePipeline) or pipeline.available()
        )
        return (
            200 if available else 503,
            ServiceHealth(status="ready" if available else "unavailable")
            .model_dump_json()
            .encode(),
        )
    if path == "/identity":
        if model is None:
            return (
                503,
                b'{"error":"checkpoint identity unavailable until the first OCR request loads the models"}',
            )
        return 200, b'{"models":[' + model.model_dump_json().encode() + b"]}"
    return 404, b'{"error":"unknown endpoint"}'


def page_response(
    pipeline: PagePipeline,
    body: bytes,
    timeout_header: str | None,
    *,
    deadline: float | None = None,
    preview: PredictionSettings | None = None,
) -> tuple[int, bytes]:
    """Run the same full-page request and response contract on both transports."""
    try:
        request = PageRequest.model_validate_json(body)
        timeout = (
            RequestDeadline.model_validate({"seconds": timeout_header}).seconds
            if timeout_header is not None
            else None
        )
        image = base64.b64decode(request.file, validate=True)
        with TemporaryDirectory(prefix="evomind-paddle-") as directory:
            path = Path(directory) / "source.png"
            path.write_bytes(image)
            if isinstance(pipeline, ManagedPagePipeline):
                output = pipeline.read_page(
                    str(path),
                    timeout=timeout,
                    document_deadline=deadline,
                    preview=preview,
                )
            elif preview is not None:
                raise ValueError("Preview requires a managed worker")
            else:
                output = NativeResult.model_validate(pipeline.predict(str(path)))
        page = output.res.model_dump_json(exclude_unset=True).encode()
        return (
            200,
            b'{"errorCode":0,"errorMsg":"Success","result":{"layoutParsingResults":[{"prunedResult":'
            + page
            + b"}]}}",
        )
    except ReaderServiceError as exc:
        LOGGER.error("Reader service failure: %s", exc)
        error = WorkerReply(
            kind="error", exception_type=type(exc).__name__, message=str(exc)
        )
        return (exc.status, error.model_dump_json().encode())
    except (ValueError, OSError, RuntimeError) as exc:
        LOGGER.warning("Reader request failed (%s)", type(exc).__name__)
        return (
            422,
            b'{"errorCode":422,"errorMsg":"Reader failed; inspect service log"}',
        )


def handler_type(
    pipeline: PagePipeline,
    identity: ModelIdentity | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Bind the OCR pipeline to a local HTTP service."""

    class Handler(BaseHTTPRequestHandler):
        """Expose official page response shape plus readiness and immutable identity."""

        def _identity(self) -> ModelIdentity | None:
            return (
                pipeline.identity
                if isinstance(pipeline, ManagedPagePipeline)
                else identity
            )

        def _send(self, status: int, payload: bytes) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                model = self._identity()
                if model is not None:
                    self.send_header("X-Model-Digest", model.digest)
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                LOGGER.info(
                    "Client disconnected before reader response status=%s", status
                )

        def get(self) -> None:
            """Report HTTP availability and model identity without loading the worker."""
            self._send(*get_response(self.path, pipeline, self._identity()))

        def post(self) -> None:
            """Handle bounded input on the legacy private endpoint."""
            if self.path != "/layout-parsing":
                self._send(404, b'{"error":"unknown endpoint"}')
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_IMAGE_BYTES:
                    raise ValueError("request exceeds image byte budget")
                body = self.rfile.read(size)
            except (ValueError, OSError):
                self._send(
                    422,
                    b'{"errorCode":422,"errorMsg":"Reader failed; inspect service log"}',
                )
                return
            self._send(
                *page_response(
                    pipeline, body, self.headers.get("X-Request-Timeout-Seconds")
                )
            )

        def log_message(self, format: str, *args: object) -> None:
            """Use logging for request diagnostics."""
            LOGGER.info(format, *args)

    for method, callback in (("GET", Handler.get), ("POST", Handler.post)):
        setattr(Handler, f"do_{method}", callback)
    return Handler


def main() -> None:
    """Serve local page requests with a load-on-demand model worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument(
        "--mode",
        choices=("vl",),
        default="vl",
        help="Use PaddleOCR-VL page recognition.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Native OCR math threads per worker (default: up to four).",
    )
    parser.add_argument("--cache", type=Path, default=Path(".workspace/cache/paddle"))
    parser.add_argument("--request-timeout", type=float, default=180)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=DEFAULT_IDLE_TIMEOUT,
        help="Seconds without an OCR request before unloading the worker (default: 300).",
    )
    parser.add_argument(
        "--log-file", type=Path, default=Path(".workspace/artifacts/paddle-service.log")
    )
    args = parser.parse_args()
    if any(
        not math.isfinite(timeout) or timeout <= 0
        for timeout in (args.request_timeout, args.startup_timeout, args.idle_timeout)
    ):
        parser.error("timeouts must be finite and positive")
    if args.cpu_threads <= 0:
        parser.error("CPU thread count must be positive")
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.log_file)],
    )
    factory = PaddleFactory(
        device=args.device, cache=args.cache, cpu_threads=args.cpu_threads
    )
    pipeline = ManagedPagePipeline(
        factory,
        request_timeout=args.request_timeout,
        startup_timeout=args.startup_timeout,
        idle_timeout=args.idle_timeout,
        log_file=args.log_file,
        identity=factory.cached_identity(),
    )
    try:
        pipeline.start_engine(
            Engine(factory.config.local), time.monotonic() + args.startup_timeout
        )
        LOGGER.info("PaddleOCR-VL service ready at http://%s:%s", args.host, args.port)
        with ThreadingHTTPServer(
            (args.host, args.port),
            handler_type(pipeline),
        ) as server:
            server.serve_forever()
    finally:
        pipeline.close()
