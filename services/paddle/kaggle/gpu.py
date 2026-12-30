"""Load one isolated, killable Paddle pipeline per selected NVIDIA GPU."""

import asyncio
import os
import subprocess
import sys
from contextlib import suppress
from importlib import import_module
from pathlib import Path
from typing import Protocol

from pydantic import Field

from services.paddle.config import PredictionSettings, load_config
from services.paddle.kaggle_payloads import MAX_RESULT_BYTES, Record, encode_page
from services.paddle.worker import (
    ConfiguredPipeline,
    ModelIdentity,
    PaddleFactory,
    PagePipeline,
)


class GPU(Record):
    """An accelerator visible to this notebook, identified by physical UUID."""

    uuid: str = Field(pattern=r"^GPU-[a-fA-F0-9-]{36}$")
    name: str = Field(min_length=1, max_length=96)


def inventory() -> dict[str, GPU]:
    """Map physical NVIDIA indices to UUIDs before applying notebook masks."""
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
        timeout=10,
        text=True,
        stderr=subprocess.DEVNULL,
    )
    devices: dict[str, GPU] = {}
    for line in output.splitlines():
        index, uuid, name = (value.strip() for value in line.split(",", 2))
        devices[index] = GPU(uuid=uuid, name=name)
    return devices


def discover(count: int) -> list[GPU]:
    """Honor the notebook visibility mask and never silently downgrade capacity."""
    devices = inventory()
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = list(devices.values())
    if mask is not None:
        lookup = devices | {device.uuid: device for device in visible}
        visible = [lookup[key.strip()] for key in mask.split(",") if key.strip()]
    chosen = visible[:count]
    if count not in (1, 2) or len({device.uuid for device in chosen}) != count:
        raise RuntimeError("Requested distinct GPUs are unavailable")
    return chosen


class Engine(Protocol):
    """One loaded accelerator with at most one page in flight."""

    device: GPU

    async def load(self) -> ModelIdentity:
        """Return the identity measured after loading both models."""
        ...

    def alive(self) -> bool:
        """Report whether the model process is still running."""
        ...

    async def infer(
        self, png: bytes, preview: PredictionSettings | None = None
    ) -> bytes:
        """Produce one canonical native page from an already validated PNG."""
        ...

    async def close(self) -> None:
        """Stop the model process before confirming cancellation."""
        ...


def predict(
    pipeline: PagePipeline, path: Path, preview: PredictionSettings | None = None
) -> bytes:
    """Preserve native blocks, settings and coordinates in original PNG pixels."""
    if preview is None:
        page = pipeline.predict(str(path))["res"]
    elif isinstance(pipeline, ConfiguredPipeline):
        page = pipeline.preview(str(path), preview)["res"]
    else:
        raise ValueError("Preview unavailable")
    if not isinstance(page, dict):
        raise ValueError("Missing native page")
    # No notebook paths or redundant per-image indices in the client evidence.
    return encode_page(
        {k: v for k, v in page.items() if k not in ("input_path", "page_index")}
    )


def _child(cache: Path, path: Path, gpu: GPU, slot: int) -> None:
    # Reserve the original stdout for framed data. Suppress native output,
    # including arbitrary errors which might contain OCR text or local paths.
    pipe = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    config = load_config()
    pipeline, identity = PaddleFactory(
        device="gpu:0",
        cache=cache,
        server_slot=slot,
        cpu_threads=config.kaggle.cpu_threads_per_gpu,
        config=config,
    )()
    paddle = import_module("paddle")
    if (
        os.environ["CUDA_VISIBLE_DEVICES"] != gpu.uuid
        or paddle.device.cuda.device_count() != 1
        or paddle.device.cuda.get_device_name(0) != gpu.name
        or not paddle.device.get_device().startswith("gpu:")
    ):
        raise RuntimeError("Unverified GPU")
    pipe.write(identity.model_dump_json().encode() + b"\n")
    pipe.flush()
    while command := sys.stdin.buffer.readline(4097):
        if len(command) > 4096 or not command.endswith(b"\n"):
            raise ValueError("Invalid command length")
        try:
            preview = (
                None
                if command == b"1\n"
                else PredictionSettings.model_validate_json(command)
            )
            data = predict(pipeline, path, preview)
            if not 0 < len(data) <= config.kaggle.max_result_bytes:
                raise ValueError("Invalid result length")
        except Exception:
            data = b""
        pipe.write(len(data).to_bytes(4, "big"))
        pipe.write(data)
        pipe.flush()


class ProcessEngine:
    """Use a fresh interpreter so the GPU mask precedes all Paddle imports."""

    def __init__(self, device: GPU, cache: Path, scratch: Path, slot: int = 0) -> None:
        self.slot = slot
        self.device = device
        self.cache = cache
        self.path = scratch / f"{device.uuid}.png"
        self.process: asyncio.subprocess.Process | None = None

    async def load(self) -> ModelIdentity:
        """Launch an isolated model and wait for the measured checkpoint digest."""
        if self.process is not None:
            raise RuntimeError("Child already exists")
        env = os.environ | {
            "CUDA_VISIBLE_DEVICES": self.device.uuid,
            "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
        }
        child = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            __name__,
            str(self.cache),
            str(self.path),
            self.device.model_dump_json(),
            str(self.slot),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self.process = child
        assert child.stdout is not None
        return ModelIdentity.model_validate_json(await child.stdout.readline())

    def alive(self) -> bool:
        """Check for an unexpected child exit between heartbeats."""
        return self.process is not None and self.process.returncode is None

    async def infer(
        self, png: bytes, preview: PredictionSettings | None = None
    ) -> bytes:
        """Transfer pixels through a private temporary file and read a bounded reply."""
        child = self.process
        if not child or not child.stdin or not child.stdout or not self.alive():
            raise RuntimeError("GPU unavailable")
        try:
            self.path.write_bytes(png)
            command = preview.model_dump_json().encode() if preview else b"1"
            child.stdin.write(command + b"\n")
            await child.stdin.drain()
            size = int.from_bytes(await child.stdout.readexactly(4), "big")
            if not 0 < size <= MAX_RESULT_BYTES:
                raise ValueError("Inference failed")
            return await child.stdout.readexactly(size)
        finally:
            self.path.unlink(missing_ok=True)

    async def close(self) -> None:
        """Terminate even a hung native call and reap its process."""
        child = self.process
        if child is not None:
            if child.returncode is None:
                with suppress(ProcessLookupError):
                    child.kill()
            await child.communicate()
            self.process = None
        self.path.unlink(missing_ok=True)


if __name__ == "__main__":
    _child(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        GPU.model_validate_json(sys.argv[3]),
        int(sys.argv[4]),
    )
