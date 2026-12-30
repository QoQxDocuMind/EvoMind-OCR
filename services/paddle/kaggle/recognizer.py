"""Own a loopback PaddleX vLLM server for each selected notebook GPU."""

import asyncio
import json
import logging
import os
import signal
import socket
from contextlib import suppress
from pathlib import Path

import httpx

from services.paddle.config import load_config
from services.paddle.kaggle.gpu import GPU, ProcessEngine, inventory
from services.paddle.lifecycle import MODEL
from services.paddle.worker import ModelIdentity

LOG = logging.getLogger(__name__)


class NotebookEngine(ProcessEngine):
    """Keep recognition warm while registered and reap both engines on stop."""

    def __init__(self, device: GPU, cache: Path, scratch: Path, slot: int):
        super().__init__(device, cache, scratch, slot)
        self.port = load_config().local.recognition_port + slot
        self.server: asyncio.subprocess.Process | None = None

    async def _wait_ready(self) -> None:
        assert self.server is not None
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{self.port}", trust_env=False, timeout=4
        ) as client:
            while self.server.returncode is None:
                try:
                    health = await client.get("/health")
                    if health.status_code == 200:
                        models = (await client.get("/v1/models")).raise_for_status()
                        if [m["id"] for m in models.json()["data"]] != [MODEL]:
                            raise ValueError("Unexpected recognition model")
                        return
                except httpx.TransportError:
                    pass
                await asyncio.sleep(1)
        raise RuntimeError("vLLM stopped before readiness")

    async def load(self) -> ModelIdentity:
        if self.server is not None:
            raise RuntimeError("Recognition server already exists")
        with socket.socket() as check:
            check.bind(("127.0.0.1", self.port))
        root = self.cache.parent
        python = root / "server-env/bin/python"
        model = self.cache / "official_models/PaddleOCR-VL-1.8"
        settings = self.path.with_suffix(".yaml")
        # A T4 has no native bfloat16. Keep generation settings in PaddleFactory.
        settings.write_text(
            json.dumps(
                {
                    "dtype": "float16",
                    "gpu-memory-utilization": 0.60,
                    "max-num-seqs": 16,
                    "mm-processor-cache-gb": 0,
                }
            ),
            encoding="utf-8",
        )
        LOG.info("Starting vLLM on GPU %d (%s)", self.slot, self.device.name)
        # vLLM 0.19 converts the visible-device mask to integers for NVML.
        indices = [
            idx for idx, gpu in inventory().items() if gpu.uuid == self.device.uuid
        ]
        if len(indices) != 1 or not indices[0].isdecimal():
            raise RuntimeError("Cannot map the assigned GPU to an NVIDIA index")
        env = os.environ | {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": indices[0],
            "HF_HUB_OFFLINE": "1",
            "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_SERVER_DEV_MODE": "0",
            "PATH": str(python.parent) + os.pathsep + os.environ["PATH"],
        }
        log = root / f"vllm-{self.slot}.log"
        with log.open("wb") as stream:
            self.server = await asyncio.create_subprocess_exec(
                str(python),
                "-m",
                "paddlex.inference.genai.server",
                "--model_name",
                MODEL,
                "--model_dir",
                str(model),
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--backend",
                "vllm",
                "--backend_config",
                str(settings),
                cwd=root,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=stream,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            await self._wait_ready()
            return await super().load()
        except BaseException:
            LOG.error(
                "GPU %d startup interrupted or failed. Private diagnostic log: %s",
                self.slot,
                log,
            )
            await self.close()
            raise

    def alive(self) -> bool:
        return (
            self.server is not None
            and self.server.returncode is None
            and super().alive()
        )

    async def close(self) -> None:
        try:
            await super().close()
        finally:
            server, self.server = self.server, None
            if server is not None:
                # The server spawns its own GPU executor. Signal only our group.
                with suppress(ProcessLookupError):
                    os.killpg(server.pid, signal.SIGTERM)
                with suppress(TimeoutError):
                    await asyncio.wait_for(server.wait(), timeout=6)
                with suppress(ProcessLookupError):
                    os.killpg(server.pid, signal.SIGKILL)
                await server.wait()
            self.path.with_suffix(".yaml").unlink(missing_ok=True)
