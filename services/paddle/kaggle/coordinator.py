"""Coordinate a single bounded notebook session using only outbound requests."""

import asyncio
import hashlib
import logging
import secrets
from contextlib import suppress
from time import monotonic, time

import httpx

from services.paddle.config import Kaggle, load_config
from services.paddle.kaggle.gpu import Engine
from services.paddle.kaggle.transport import (
    FROZEN,
    Assignment,
    Exchanged,
    Instructions,
    Preflight,
    Registered,
    RejectedError,
    request,
)
from services.paddle.kaggle_payloads import (
    ClaimRequest,
    Failure,
    ImageInfo,
    ResultInfo,
    SlotError,
    validate_result,
)
from services.paddle.kaggle_slot import (
    DOCUMENT_SECONDS,
    Device,
    Heartbeat,
    Registration,
)

LOG = logging.getLogger(__name__)


async def preflight(c: httpx.AsyncClient, *, worker_key: bool = False) -> Preflight:
    """Reject incompatible gateways before any checkpoint loading."""
    raw = await request(
        c,
        "GET",
        "exchange" if worker_key else "preflight",
        deadline=monotonic() + 18,
        headers={"X-OCR-Preview-Version": "1"},
    )
    return _verified(Preflight.model_validate_json(raw))


async def exchange(c: httpx.AsyncClient) -> Exchanged:
    """Trade an individual key for one session before starting native inference."""
    raw = await request(c, "POST", "exchange", deadline=monotonic() + 18)
    result = Exchanged.model_validate_json(raw)
    _verified(result)
    return result


def _verified(info: Preflight) -> Preflight:
    if info.model.model_dump() != FROZEN.model_dump() or info.use_chart_recognition:
        raise ValueError("Gateway profile differs from the frozen model")
    if info.expires_at - time() <= DOCUMENT_SECONDS:
        raise ValueError("Insufficient session time")
    return info


class Coordinator:
    """Maintain one notebook session, with one sequential poll loop per GPU."""

    def __init__(
        self,
        c: httpx.AsyncClient,
        engines: list[Engine],
        settings: Kaggle | None = None,
    ) -> None:
        self.settings = settings or load_config().kaggle
        self.settings.check_capacity(len(engines), DOCUMENT_SECONDS)
        self.c = c
        self.engines = engines
        self.sid = secrets.token_hex(16)
        self.route = f"sessions/{self.sid}"
        self.generation = ""
        self.preview_version = 0
        self.deadline = 0.0
        self.sequence = 0
        self.active: dict[str, asyncio.Task[None]] = {}
        self.stopped: set[str] = set()
        self.reloading: set[int] = set()
        self.changed = asyncio.Event()
        self.healthy = asyncio.Event()

    @property
    def headers(self) -> dict[str, str]:
        """Fence claims by session and gateway-issued generation."""
        return {"X-OCR-Generation": self.generation, "X-OCR-Session": self.sid}

    async def _load(self, slot: int) -> Device:
        engine = self.engines[slot]
        start = monotonic()
        async with asyncio.timeout(
            min(self.settings.model_load_seconds, self.deadline - start)
        ):
            measured = await engine.load()
        if measured != FROZEN or not engine.alive():
            raise ValueError("GPU failed frozen identity check")
        LOG.info("GPU %d verified in %.2f seconds", slot, monotonic() - start)
        return Device(
            slot=slot,
            device_id=engine.device.uuid,
            name=engine.device.name,
            loaded=True,
            model_digest=measured.digest,
        )

    async def _register(self, info: Preflight) -> None:
        remaining = info.expires_at - time()
        if remaining > self.settings.session_seconds:
            # v1 admission is tied to the grant expiry. Never leave the gateway
            # advertising a full attempt after this worker has to shut down.
            raise ValueError("Gateway grant exceeds configured session duration")
        if remaining <= DOCUMENT_SECONDS:
            raise TimeoutError("Too little grant time before model loading")
        self.deadline = monotonic() + remaining
        # Serial loading lets both models share a new cache without download races.
        devices = [await self._load(i) for i in range(len(self.engines))]
        report = Registration(
            protocol=self.settings.protocol,
            preview_version=info.preview_version,
            gateway_instance=info.gateway_instance,
            session_id=self.sid,
            devices=tuple(devices),
            model=info.model,
            use_chart_recognition=False,
        )
        if not report.matches(FROZEN) or not all(e.alive() for e in self.engines):
            raise ValueError("Incomplete GPU report")
        start = monotonic()
        if self.deadline - start <= DOCUMENT_SECONDS:
            raise TimeoutError("Too little grant time after model loading")
        accepted = Registered.model_validate_json(
            await request(
                self.c,
                "PUT",
                self.route,
                deadline=min(self.deadline, start + self.settings.registration_seconds),
                record=report,
            )
        )
        self.generation = accepted.generation
        self.preview_version = report.preview_version
        self.deadline = min(self.deadline, start + accepted.remaining_seconds)
        if self.deadline - monotonic() <= DOCUMENT_SECONDS:
            raise TimeoutError("Too little grant time after registration")
        if accepted.gpu_count != len(devices):
            raise ValueError("Unexpected registered capacity")

    async def _pulse(self) -> None:
        self.sequence += 1
        if any(
            not e.alive() for i, e in enumerate(self.engines) if i not in self.reloading
        ):
            raise RuntimeError("A GPU process exited")
        stopped = tuple(sorted(self.stopped))
        active = tuple(self.active)
        record = Heartbeat(
            generation=self.generation,
            sequence=self.sequence,
            active_claims=active,
            stopped_claims=stopped,
            healthy=not self.reloading,
            available_slots=0 if self.reloading else len(self.engines) - len(active),
        )
        raw = await request(
            self.c,
            "PUT",
            self.route + "/heartbeat",
            record=record,
            deadline=min(self.deadline, monotonic() + 18),
        )
        instructions = Instructions.model_validate_json(raw)
        if record.healthy and not self.reloading and instructions.status != "unknown":
            self.healthy.set()
        self.stopped.difference_update(stopped)
        for key in instructions.stop_claims:
            if task := self.active.get(key):
                task.cancel()
            else:
                self.stopped.add(key)
                self.changed.set()

    async def _heartbeats(self) -> None:
        while True:
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self.changed.wait(), self.settings.heartbeat_seconds
                )
            self.changed.clear()
            await self._pulse()

    async def _failure(self, job: Assignment, report: Failure, deadline: float) -> None:
        await request(
            self.c,
            "PUT",
            f"claims/{job.claim_id}/error",
            headers=self.headers,
            record=report,
            deadline=deadline,
        )

    async def _page(self, job: Assignment, deadline: float) -> None:
        route = f"claims/{job.claim_id}/"
        engine = self.engines[job.slot]
        image = ImageInfo(width=job.width, height=job.height, png_sha256=job.png_sha256)
        try:
            if image.width * image.height > self.settings.max_pixels:
                raise ValueError("Image exceeds worker pixel limit")
            png = await request(
                self.c,
                "GET",
                route + "input",
                deadline=deadline,
                headers=self.headers,
                png=job.png_sha256,
            )
            await asyncio.to_thread(image.verify, png)
        except (SlotError, ValueError):
            await self._failure(
                job,
                Failure(code="invalid_input", healthy=True, retryable=False),
                deadline,
            )
            return
        start = monotonic()
        try:
            try:
                data = await engine.infer(png, job.ocr_settings)
                if len(data) > self.settings.max_result_bytes:
                    raise ValueError("Result exceeds worker byte limit")
            except asyncio.CancelledError:
                self.healthy.clear()
                self.reloading.add(job.slot)
                await engine.close()
                raise
            meta = ResultInfo(
                ocr_settings=job.ocr_settings,
                slot=job.slot,
                inference_ms=int((monotonic() - start) * 1000),
                png_sha256=job.png_sha256,
                model_digest=FROZEN.digest,
                result_sha256=hashlib.sha256(data).hexdigest(),
            )
            await asyncio.to_thread(validate_result, data, meta, image)
        except (
            SlotError,
            ValueError,
            OSError,
            asyncio.IncompleteReadError,
            RuntimeError,
        ):
            healthy = engine.alive()
            await self._failure(
                job,
                Failure(code="inference_failed", healthy=healthy, retryable=True),
                deadline,
            )
            if not healthy:
                raise RuntimeError("Model process lost") from None
            return
        headers = self.headers | {
            "X-PNG-SHA256": meta.png_sha256,
            "X-Model-Digest": meta.model_digest,
            "X-GPU-Slot": str(job.slot),
            "X-Result-SHA256": meta.result_sha256,
            "X-Inference-Ms": str(meta.inference_ms),
        }
        if job.ocr_settings is not None:
            headers["X-OCR-Preview-Settings"] = job.ocr_settings.model_dump_json()
        await request(
            self.c,
            "PUT",
            route + "result",
            deadline=deadline,
            headers=headers,
            data=data,
        )
        LOG.info(
            "GPU %d delivered a page in %d ms of inference", job.slot, meta.inference_ms
        )

    async def _execute(self, job: Assignment, deadline: float) -> None:
        # Only this small task is cancelled by a stop instruction. Heartbeats
        # continue while reaping and revalidating a replacement child.
        async with asyncio.timeout(max(0, deadline - monotonic())):
            await self._page(job, deadline)

    async def _poll(self, slot: int) -> None:
        idle = 0.25
        while True:
            await self.healthy.wait()
            if self.reloading or self.stopped:
                await asyncio.sleep(0.25)
                continue
            key = secrets.token_hex(16)
            start = monotonic()
            raw = await request(
                self.c,
                "PUT",
                "claims/" + key,
                record=ClaimRequest(slot=slot),
                headers=self.headers,
                deadline=min(self.deadline, start + 18),
            )
            if not raw:
                await asyncio.sleep(idle)
                idle = min(2, idle * 2)
                continue
            idle = 0.25
            job = Assignment.model_validate_json(raw)
            if (
                job.claim_id != key
                or job.slot != slot
                or job.model_digest != FROZEN.digest
                or (job.ocr_settings is not None and self.preview_version != 1)
            ):
                raise ValueError("Invalid assignment")
            deadline = min(self.deadline, start + job.remaining_ms / 1000)
            task = asyncio.create_task(self._execute(job, deadline))
            self.active[key] = task
            try:
                await task
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is None or current.cancelling():
                    raise
                self.stopped.add(key)
                self.changed.set()
            except TimeoutError:
                if monotonic() < deadline:
                    raise
                # A local deadline can precede the gateway by one network trip.
                # Explicitly retire a still-open claim before polling again.
                try:
                    await self._failure(
                        job,
                        Failure(code="timeout", healthy=False, retryable=False),
                        min(self.deadline, monotonic() + 5),
                    )
                except RejectedError as exc:
                    if exc.code not in (404, 409, 410):
                        raise
                self.stopped.add(key)
                self.changed.set()
            except RejectedError as exc:
                if exc.code not in (404, 410):
                    raise
                self.stopped.add(key)
                self.changed.set()
            finally:
                self.active.pop(key, None)
            if slot in self.reloading:
                await self._load(slot)
                self.reloading.remove(slot)
                self.changed.set()

    async def run(self, info: Preflight) -> None:
        """Run until grant expiry, operator interrupt or a fail-closed error."""
        try:
            await self._register(info)
            await self._pulse()
            LOG.info("Registered %d verified GPU(s)", len(self.engines))
            async with asyncio.timeout(self.deadline - monotonic()):
                async with asyncio.TaskGroup() as tasks:
                    tasks.create_task(self._heartbeats())
                    for i in range(len(self.engines)):
                        tasks.create_task(self._poll(i))
        except TimeoutError:
            if not self.generation or monotonic() < self.deadline:
                raise
            LOG.info("Worker authorization period ended")
        finally:
            await asyncio.gather(*(engine.close() for engine in self.engines))
            if self.generation:
                with suppress(TimeoutError, RejectedError):
                    await request(
                        self.c,
                        "DELETE",
                        self.route,
                        deadline=monotonic() + 5,
                        headers=self.headers,
                    )
