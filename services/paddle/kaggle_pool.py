"""Single-loop routing for independent notebook sessions, without a wait list."""

from services.paddle.kaggle_payloads import SlotError
from services.paddle.kaggle_slot import (
    KaggleSlot,
    Manifest,
    Registration,
    Session,
    WorkerLease,
)
from services.paddle.worker import ModelIdentity
from services.paddle.worker_keys import WorkerKey, write_json

POOL_SIZE = 6


class KagglePool:
    """Use one gateway instance and six independent session and receipt stores."""

    def __init__(self, primary: KaggleSlot, verifier: bytes) -> None:
        self.primary = primary
        self.verifier = verifier
        self.slots = [primary]
        for _ in range(POOL_SIZE - 1):
            slot = KaggleSlot(primary.directory, primary.session_seconds)
            slot.instance = primary.instance
            slot.legacy = False
            self.slots.append(slot)
        self.cursor = 0
        self._authorized: dict[bytes, KaggleSlot] = {}
        self._published: list[dict[str, object]] | None = None

    def refresh(self) -> None:
        """Authenticate each session independently, including after asynchronous reads."""
        self._authorized.clear()
        for slot in self.slots:
            digest = slot.refresh(self.verifier)
            if digest is not None:
                self._authorized[digest] = slot
        if any(slot.worker_id for slot in self.slots) and not self.primary.worker_id:
            self._authorized = {
                digest: slot
                for digest, slot in self._authorized.items()
                if slot is not self.primary
            }

    def authorized(self, digest: bytes, bootstrap: bool = False) -> bool:
        return digest in self._authorized or (
            bootstrap and self.primary.verified_pending(digest) is not None
        )

    def worker(self, digest: bytes | None) -> KaggleSlot:
        if digest is None or digest not in self._authorized:
            raise SlotError(409, "session_changed")
        return self._authorized[digest]

    def _vacancy(self, worker: WorkerKey) -> KaggleSlot:
        if any(slot.worker_id == worker.worker_id for slot in self.slots):
            raise SlotError(409, "session_in_use")
        if self.primary.session and not self.primary.worker_id:
            raise SlotError(409, "session_in_use")
        for slot in self.slots:
            if not slot.session:
                return slot
        raise SlotError(409, "pool_full")

    def exchange(self, worker: WorkerKey, *, issue: bool) -> tuple[str | None, int]:
        self._vacancy(worker)
        if issue:
            return self.primary.exchange(worker)
        return None, self.primary.key_expiry(worker)

    def register(
        self, digest: bytes, sid: str, report: Registration, model: ModelIdentity
    ) -> tuple[KaggleSlot, Session, bool]:
        """Recheck vacancy and bind a unique key/session without yielding."""
        lease: WorkerLease | None = self.primary.verified_pending(digest)
        slot = self._vacancy(lease.worker) if lease else self.worker(digest)
        if any(
            other is not slot
            and other.session
            and other.session.registration.session_id == sid
            for other in self.slots
        ):
            raise SlotError(409, "session_in_use")
        created = slot.session is None
        session = slot.register(sid, report, model, lease)
        if lease:
            self.primary.consume(lease)
        return slot, session, created

    def representative(self) -> KaggleSlot:
        """Expose one available slot to strict v1 clients, never a sum of GPUs."""
        priority = {
            "ready": 0,
            "busy": 1,
            "paused": 2,
            "unknown": 3,
            "waiting": 4,
            "offline": 5,
        }

        def rank(slot: KaggleSlot) -> tuple[int, bool]:
            session = slot.session
            return priority[slot.status().status], not (
                session and session.registration.preview_version == 1
            )

        connected = [slot for slot in self.slots if slot.session]
        return min(connected or self.slots, key=rank)

    def headers(self) -> dict[str, str]:
        return {
            "X-Kaggle-Capacity": str(POOL_SIZE),
            "X-Kaggle-Connected": str(
                sum(slot.session is not None for slot in self.slots)
            ),
            "X-Kaggle-Available": str(
                sum(slot.status().accepting_jobs for slot in self.slots)
            ),
        }

    def find(self, job: str) -> KaggleSlot | None:
        return next((slot for slot in self.slots if slot.tracks(job)), None)

    def reserve(
        self,
        job: str,
        handle: bytes,
        manifest: Manifest,
        seconds: float,
        model: ModelIdentity,
    ) -> tuple[KaggleSlot, bool]:
        """Pin a whole attempt; never move a replay to another idle worker."""
        previous = self.find(job)
        if previous:
            return previous, previous.reserve(job, handle, manifest, seconds, model)
        for offset in range(POOL_SIZE):
            index = (self.cursor + offset) % POOL_SIZE
            slot = self.slots[index]
            session = slot.session
            if not session or not slot.status().accepting_jobs:
                continue
            if manifest.ocr_settings and session.registration.preview_version != 1:
                continue
            created = slot.reserve(job, handle, manifest, seconds, model)
            self.cursor = (index + 1) % POOL_SIZE
            return slot, created
        state = self.representative().status()
        if state.accepting_jobs:
            raise SlotError(422, "preview_unavailable")
        raise SlotError(
            409 if state.status in {"busy", "paused"} else 503, "slot_" + state.status
        )

    def publish_status(self) -> None:
        """Write a host-only snapshot; no session credentials or document identifiers."""
        path = self.primary.directory / "kaggle-worker-status.json"
        rows: list[dict[str, object]] = []
        for slot in self.slots:
            if slot.worker_id and slot.session and slot.grant:
                state = slot.status()
                rows.append(
                    {
                        "worker_id": slot.worker_id,
                        "status": state.status,
                        "gpu_count": state.gpu_count,
                        "expires_at": slot.grant.expires_at,
                        "heartbeat": slot.session.heartbeat_timestamp,
                    }
                )
        if rows == self._published:
            return
        try:
            if rows:
                write_json(path, {"workers": rows})
            else:
                path.unlink(missing_ok=True)
            self._published = rows
        except OSError:
            return
