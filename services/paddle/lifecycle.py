"""Control a dedicated, loopback-only vLLM instance for the Local gateway."""

import ctypes
import json
import logging
import os
import subprocess
import time
from pathlib import Path
from threading import Event, Lock, Thread
from urllib.request import Request, build_opener, ProxyHandler

from services.paddle.config import Local

LOG = logging.getLogger(__name__)
MODEL = "PaddleOCR-VL-1.8-0.9B"


def available_ram_mib() -> int:
    if os.name == "nt":
        # MEMORYSTATUSEX begins with two DWORDs followed by seven DWORDLONGs.
        status = (ctypes.c_uint64 * 8)()
        status[0] = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("Cannot query host memory")
        return status[2] // (1024 * 1024)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise OSError("Cannot query host memory")


def gpu_sample(device: str) -> tuple[int, int, int]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            device.split(":")[-1],
            "--query-gpu=memory.free,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=4,
    )
    free, used, busy = map(int, output.strip().split(","))
    return free, used, busy


def should_sleep(cfg: Local, idle: float, free_vram: int, free_ram: int) -> bool:
    if cfg.lifecycle == "always_warm" or free_ram < cfg.ram_reserve_mib:
        return False
    if idle >= cfg.sleep_after_seconds:
        return True
    return (
        cfg.lifecycle == "adaptive"
        and idle >= cfg.adaptive_min_seconds
        and free_vram < cfg.low_vram_mib
    )


class Engine:
    """Serialize sleep and wake with page admission. Never expose control routes."""

    def __init__(self, cfg: Local):
        self.cfg = cfg
        self.url = f"http://127.0.0.1:{cfg.recognition_port}"
        self.http = build_opener(ProxyHandler({}))
        self.lock = Lock()
        self.closed = Event()
        self.sleeping = False
        self.last_use = time.monotonic()
        self.last_wake = 0.0
        self.monitor = Thread(target=self._monitor, daemon=True)

    def _call(self, path: str, deadline: float, method: str = "GET") -> bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("vLLM deadline expired")
        request = Request(self.url + path, method=method)
        with self.http.open(request, timeout=min(remaining, 60)) as response:
            return response.read()

    def _asleep(self, deadline: float) -> bool:
        value = json.loads(self._call("/is_sleeping", deadline))["is_sleeping"]
        if not isinstance(value, bool):
            raise ValueError("Invalid vLLM sleep response")
        return value

    def _ready(self, deadline: float) -> None:
        self.last_wake = 0.0
        # Dedicated always-warm servers run without vLLM developer endpoints.
        if (self.cfg.lifecycle != "always_warm" or self.sleeping) and self._asleep(
            deadline
        ):
            start = time.monotonic()
            self._call("/wake_up", deadline, "POST")
            if self._asleep(deadline):
                raise OSError("vLLM failed to wake")
            self.last_wake = time.monotonic() - start
            LOG.info("vLLM awake in %.3fs", self.last_wake)
        self.sleeping = False
        models = json.loads(self._call("/v1/models", deadline))["data"]
        if [m["id"] for m in models] != [MODEL]:
            raise ValueError("Unexpected vLLM model")
        self._call("/health", deadline)

    def start(self, deadline: float) -> None:
        while True:
            try:
                self._ready(deadline)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError("vLLM did not become ready") from exc
                time.sleep(0.5)
        self.last_use = time.monotonic()
        self.monitor.start()

    def begin(self, deadline: float) -> None:
        if not self.lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise TimeoutError("vLLM transition deadline expired")
        try:
            if self.closed.is_set():
                raise OSError("vLLM controller closed")
            self._ready(deadline)
        except BaseException:
            self.lock.release()
            raise

    def end(self) -> None:
        self.last_use = time.monotonic()
        self.lock.release()

    def check_idle(self) -> None:
        if self.cfg.lifecycle == "always_warm" or not self.lock.acquire(blocking=False):
            return
        try:
            idle = time.monotonic() - self.last_use
            if self.closed.is_set() or self.sleeping:
                return
            if idle < min(self.cfg.sleep_after_seconds, self.cfg.adaptive_min_seconds):
                return
            free = (
                gpu_sample(self.cfg.device)[0]
                if self.cfg.lifecycle == "adaptive"
                else 0
            )
            if not should_sleep(self.cfg, idle, free, available_ram_mib()):
                return
            deadline = time.monotonic() + 60
            metrics = self._call("/metrics", deadline).decode()
            for name in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
                values = [
                    float(line.split()[-1])
                    for line in metrics.splitlines()
                    if line.startswith((name + "{", name + " "))
                ]
                if not values or any(value != 0 for value in values):
                    return
            if not self._asleep(deadline):
                self._call("/sleep?level=1", deadline, "POST")
            self.sleeping = self._asleep(deadline)
            if not self.sleeping:
                raise OSError("vLLM did not enter sleep")
            LOG.info("vLLM level 1 sleep after %.1fs idle", idle)
        finally:
            self.lock.release()

    def _monitor(self) -> None:
        while not self.closed.wait(2):
            try:
                self.check_idle()
            except Exception:
                LOG.exception("vLLM idle check failed")

    def close(self) -> None:
        self.closed.set()
        if self.monitor.is_alive():
            self.monitor.join(timeout=65)
