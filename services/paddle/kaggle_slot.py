"""Single-event-loop admission for one independently authorized Kaggle session."""

import hashlib
import math
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic, time
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from services.paddle.config import PredictionSettings
from services.paddle.kaggle_pages import PageBatch, Phase
from services.paddle.kaggle_payloads import Digest, Identifier, Record, SlotError
from services.paddle.worker import FROZEN, ModelIdentity
from services.paddle.worker_keys import WorkerKey, read_key, worker_for, write_json

HEARTBEAT_SECONDS = 15
STALE_SECONDS = 45
DOCUMENT_SECONDS = 600
SESSION_SECONDS = 3600
GRACE_SECONDS = 60
RECEIPT_SECONDS = 900


class Grant(Record):
    """Operator approval for one worker at a time, in UTC Unix seconds."""

    token_sha256: Digest
    issued_at: int
    expires_at: int
    reusable: bool = Field(default=False, exclude_if=lambda value: not value)

    def valid(self, now: float) -> bool:
        """Reject future, expired or overlong grants."""
        return (
            self.issued_at <= now < self.expires_at <= self.issued_at + SESSION_SECONDS
        )


@dataclass(frozen=True)
class WorkerLease:
    """One in-memory session verifier bound to an individual worker key."""

    worker: WorkerKey
    grant: Grant
    deadline: float


class Device(Record):
    """One loaded child process on a physical GPU."""

    slot: int = Field(ge=0, le=1)
    device_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,96}$")
    name: str = Field(min_length=1, max_length=96)
    loaded: bool
    model_digest: Digest


class ReportedModel(ModelIdentity):
    """Require the complete frozen identity, including normally defaulted fields."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    digest: Digest

    @model_validator(mode="after")
    def complete(self) -> "ReportedModel":
        """Missing settings must never silently inherit the Local defaults."""
        if self.model_fields_set != set(type(self).model_fields):
            raise ValueError("Incomplete identity")
        return self


class Registration(Record):
    """Model and GPU reports bound to the current gateway preflight."""

    protocol: int = Field(ge=1, le=1)
    gateway_instance: Identifier
    session_id: Identifier
    model: ReportedModel
    devices: tuple[Device, ...] = Field(min_length=1, max_length=2)
    use_chart_recognition: bool
    preview_version: int = Field(default=0, ge=0, le=1, exclude_if=lambda v: v == 0)

    def matches(self, expected: ModelIdentity) -> bool:
        """Require distinct devices with the same checkpoint and inference settings."""
        return (
            self.model.model_dump() == expected.model_dump()
            and not self.use_chart_recognition
            and {d.slot for d in self.devices} == set(range(len(self.devices)))
            and len({d.device_id.casefold() for d in self.devices}) == len(self.devices)
            and all(
                d.loaded and d.model_digest == expected.digest for d in self.devices
            )
        )


class Heartbeat(Record):
    """Monotonically numbered health reports prevent replay extending a lease."""

    generation: Identifier
    sequence: int = Field(ge=1)
    available_slots: int = Field(ge=0, le=2)
    healthy: bool
    active_claims: tuple[Identifier, ...] = Field(default=(), max_length=2)
    stopped_claims: tuple[Identifier, ...] = Field(default=(), max_length=2)


class Manifest(Record):
    """Bind one reservation to the exact sparse set of requested source pages."""

    gateway_instance: Identifier
    document_sha256: Digest
    effective_source_sha256: Digest
    render_profile_sha256: Digest
    expected_model_digest: Digest
    source_page_count: int = Field(ge=1, le=200)
    requested_indices: tuple[int, ...] = Field(min_length=1, max_length=200)
    ocr_settings: PredictionSettings | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @model_validator(mode="after")
    def check_indices(self) -> "Manifest":
        """Reject duplicate or out-of-bounds zero-based source indices."""
        indices = self.requested_indices
        if "ocr_settings" in self.model_fields_set and self.ocr_settings is None:
            raise ValueError("Invalid preview settings")
        if (
            len(set(indices)) != len(indices)
            or min(indices) < 0
            or max(indices) >= self.source_page_count
        ):
            raise ValueError("Invalid page set")
        return self


class Status(Record):
    """Only aggregate state is visible to the team."""

    status: Literal["offline", "waiting", "unknown", "busy", "paused", "ready"]
    accepting_jobs: bool = False
    active_job: bool = False
    worker_loaded: bool = False
    gpu_count: int = 0
    heartbeat_age_seconds: int | None = None
    remaining_seconds: int | None = None
    pages_completed: int = 0
    pages_total: int = 0


@dataclass
class Session:
    """A registration is provisional until its first valid heartbeat."""

    registration: Registration
    generation: str
    last_seen: float
    heartbeat: Heartbeat | None = None
    stopping: set[str] = field(default_factory=set)
    used: set[str] = field(default_factory=set)
    needs_health_check: bool = False


@dataclass(frozen=True)
class Reservation:
    """Only the handle verifier is retained."""

    job: str
    owner: bytes
    manifest: Manifest
    deadline: float
    batch: PageBatch


@dataclass(frozen=True)
class Receipt:
    """Keep only owner verification and bounded progress after retirement."""

    until: float
    owner: bytes
    batch: PageBatch


class KaggleSlot:
    """Manage independent GPU capacity. Call transitions on one event loop."""

    def __init__(self, directory: Path, session_seconds: int = SESSION_SECONDS) -> None:
        self.directory = directory
        self.session_seconds = min(SESSION_SECONDS, session_seconds)
        self._pending: dict[bytes, WorkerLease] = {}
        self._active: WorkerLease | None = None
        self._published: tuple[str, str, int, float] | None = None
        self.instance = secrets.token_hex(16)
        self.grant: Grant | None = None
        self.expires = 0.0
        self.session: Session | None = None
        self.reservation: Reservation | None = None
        self._retired: dict[str, Receipt] = {}
        self._grace: tuple[float, PageBatch] | None = None
        self._receipt_pages = 0
        self._stale = False
        self._spent = False
        self._retired_sessions: set[str] = set()
        self._marker = directory / "auth/kaggle-used.sha256"

    @property
    def needs_refresh(self) -> bool:
        """Keep cleanup running after revocation while receipts are retained."""
        return bool(self.grant or self._retired or self._pending)

    def worker_key(self, authorization: str) -> WorkerKey | None:
        return worker_for(self.directory, authorization, time())

    def key_expiry(self, worker: WorkerKey) -> int:
        if self.session:
            raise SlotError(409, "session_in_use")
        wall = time()
        end = min(int(wall) + self.session_seconds, worker.expires_at)
        if end - wall <= DOCUMENT_SECONDS:
            raise SlotError(409, "key_near_expiry")
        return end

    def exchange(self, worker: WorkerKey) -> tuple[str, int]:
        """Issue a temporary bearer without reserving the slot during GPU setup."""
        end = self.key_expiry(worker)
        wall = time()
        issued = int(wall)
        token = "evss_" + secrets.token_urlsafe(32)
        digest = hashlib.sha256(token.encode("ascii")).digest()
        grant = Grant(token_sha256=digest.hex(), issued_at=issued, expires_at=end)
        for verifier, lease in list(self._pending.items()):
            if lease.worker.worker_id == worker.worker_id:
                del self._pending[verifier]
        self._pending[digest] = WorkerLease(worker, grant, monotonic() + end - wall)
        return token, end

    def _valid_lease(self, lease: WorkerLease, wall: float, now: float) -> bool:
        return (
            now < lease.deadline
            and lease.grant.valid(wall)
            and lease.worker.valid(wall)
            and read_key(self.directory, lease.worker.worker_id) == lease.worker
        )

    def publish_status(self) -> None:
        """Only local operators see which worker owns the shared slot."""
        path = self.directory / "kaggle-worker-status.json"
        try:
            if not self.session or not self._active:
                if self._published:
                    path.unlink(missing_ok=True)
                    self._published = None
                return
            status = self.status()
            worker_id = self._active.worker.worker_id
            snapshot = (
                worker_id,
                status.status,
                status.gpu_count,
                self.session.last_seen,
            )
            if snapshot != self._published:
                write_json(
                    path,
                    {
                        "worker_id": worker_id,
                        "status": status.status,
                        "gpu_count": status.gpu_count,
                        "expires_at": self._active.grant.expires_at,
                        "heartbeat": int(
                            time() - (monotonic() - self.session.last_seen)
                        ),
                    },
                )
                self._published = snapshot
        except OSError:
            return

    def _close(self, *, stale: bool = False) -> None:
        if self.session:
            self._retired_sessions.add(self.session.registration.session_id)
        self.session = None
        self._release("interrupted")
        self._spent = not (self.grant and self.grant.reusable)
        self._stale = stale
        if self._active:
            self._active = None
            self.grant = None
            self._retired_sessions.clear()
            self.publish_status()

    def _release(self, state: Phase) -> None:
        active = self.reservation
        if not active:
            return
        batch = active.batch
        stopping = batch.close(state)
        if self.session:
            self.session.stopping.update(stopping)
        now = monotonic()
        if any(p.result is not None for p in batch.pages.values()):
            if self._grace:
                self._grace[1].discard_results()
            start = min(active.deadline, now)
            self._grace = (start + GRACE_SECONDS, batch)
        self._retired[active.job] = Receipt(now + RECEIPT_SECONDS, active.owner, batch)
        self._receipt_pages += len(batch.requested)
        self.reservation = None

    def _expire_receipts(self, now: float) -> None:
        if self._grace and self._grace[0] <= now:
            self._grace[1].discard_results()
            self._grace = None
        while self._retired:
            oldest = next(iter(self._retired))
            receipt = self._retired[oldest]
            if receipt.until > now:
                break
            self._receipt_pages -= len(receipt.batch.requested)
            del self._retired[oldest]

    def refresh(self, team_verifier: bytes) -> bytes | None:
        """Fail closed on absent or rotated authorization, expiry and lost workers."""
        now = monotonic()
        wall = time()
        if self.reservation and now >= self.reservation.deadline:
            self._release("expired")
        self._expire_receipts(now)
        for digest, lease in list(self._pending.items()):
            if now >= lease.deadline or not lease.grant.valid(wall):
                del self._pending[digest]
        if self._active:
            lease = self._active
            if now >= self.expires or not self._valid_lease(lease, wall, now):
                self._close()
                return None
            if self.session and now - self.session.last_seen >= STALE_SECONDS:
                self._close(stale=True)
                return None
            self.expires = min(self.expires, now + (lease.grant.expires_at - wall))
            return bytes.fromhex(lease.grant.token_sha256)
        path = self.directory / "auth/kaggle-session.json"
        grant: Grant | None
        try:
            grant = Grant.model_validate_json(path.read_bytes())
            if not grant.valid(wall) or secrets.compare_digest(
                bytes.fromhex(grant.token_sha256), team_verifier
            ):
                grant = None
        except (ValueError, OSError):
            grant = None
        if grant != self.grant:
            self._close()
            self._retired_sessions.clear()
            self.grant = grant
            if grant:
                self.expires = now + (grant.expires_at - wall)
                try:
                    used = self._marker.read_text(encoding="ascii").strip()
                    self._spent = used == grant.token_sha256
                except FileNotFoundError:
                    self._spent = False
                except (ValueError, OSError):
                    self._spent = True
        if not grant:
            return None
        self.expires = min(self.expires, now + (grant.expires_at - wall))
        if now >= self.expires:
            self._close()
            return None
        if self.session and now - self.session.last_seen >= STALE_SECONDS:
            self._close(stale=True)
        return None if self._spent else bytes.fromhex(grant.token_sha256)

    def verified_pending(self, digest: bytes) -> WorkerLease | None:
        """Recheck the parent key before each use, including after body reads."""
        lease = self._pending.get(digest)
        if lease and self._valid_lease(lease, time(), monotonic()):
            return lease
        self._pending.pop(digest, None)
        return None

    def status(self) -> Status:
        """Report health independently of the Local worker and its pause control."""
        now = monotonic()
        session = self.session
        if self._stale:
            return Status(status="unknown")
        if not session:
            try:
                waiting_since = (self.directory / "kaggle.waiting").stat().st_mtime
                if 0 <= time() - waiting_since < SESSION_SECONDS:
                    return Status(status="waiting")
            except OSError:
                pass
            return Status(status="offline")
        pulse = session.heartbeat
        if not pulse:
            return Status(status="unknown")
        count = len(session.registration.devices)
        active = self.reservation
        state: Literal["ready", "paused", "busy", "unknown"] = "ready"
        if not pulse.healthy or session.needs_health_check:
            state = "unknown"
        elif (
            self.directory / "kaggle.paused"
        ).exists() or self.expires - now < DOCUMENT_SECONDS:
            state = "paused"
        elif active or session.stopping or pulse.available_slots < count:
            state = "busy"
        return Status(
            status=state,
            accepting_jobs=state == "ready",
            active_job=bool(active),
            worker_loaded=pulse.healthy and not session.needs_health_check,
            pages_completed=len(active.batch.acknowledged) if active else 0,
            pages_total=len(active.batch.requested) if active else 0,
            gpu_count=count,
            heartbeat_age_seconds=int(now - session.last_seen),
            remaining_seconds=max(0, math.ceil(active.deadline - now))
            if active
            else None,
        )

    def register(
        self,
        session_id: str,
        report: Registration,
        expected: ModelIdentity,
        lease: WorkerLease | None = None,
    ) -> Session:
        """Bind a fresh session without extending the grant or replacing a worker."""
        grant = lease.grant if lease else self.grant
        if not grant or (not lease and (self._spent or monotonic() >= self.expires)):
            raise SlotError(401, "worker_unauthorized")
        if lease and lease.deadline - monotonic() <= DOCUMENT_SECONDS:
            raise SlotError(409, "insufficient_session_time")
        if report.gateway_instance != self.instance or session_id != report.session_id:
            raise SlotError(409, "registration_mismatch")
        if not report.matches(expected):
            raise SlotError(409, "incompatible_worker")
        if self.session:
            if lease or self.session.registration != report:
                raise SlotError(409, "session_in_use")
            return self.session
        if not lease and session_id in self._retired_sessions:
            raise SlotError(409, "stale_session")
        if not lease and len(self._retired_sessions) >= 256:
            raise SlotError(429, "session_limit")
        try:
            if not lease and not grant.reusable:
                pending = self._marker.with_suffix(".tmp")
                pending.write_text(grant.token_sha256, encoding="ascii")
                pending.replace(self._marker)
            (self.directory / "kaggle.waiting").unlink(missing_ok=True)
        except OSError as exc:
            self._close()
            raise SlotError(503, "session_storage_unavailable") from exc
        if lease:
            self._pending.pop(bytes.fromhex(grant.token_sha256))
            self._active = lease
            self.grant = grant
            self._spent = False
            self.expires = min(
                lease.deadline, monotonic() + (grant.expires_at - time())
            )
            self._retired_sessions.clear()
        self._stale = False
        self.session = Session(report, secrets.token_hex(16), monotonic())
        return self.session

    def current(self, session_id: str, generation: str) -> Session:
        """Validate the notebook generation on every assignment operation."""
        if (
            not self.session
            or self.session.registration.session_id != session_id
            or self.session.generation != generation
        ):
            raise SlotError(409, "stale_session")
        return self.session

    def heartbeat(self, session_id: str, pulse: Heartbeat) -> None:
        """A duplicate confirmation never refreshes the liveness deadline."""
        session = self.current(session_id, pulse.generation)
        if pulse.available_slots > len(session.registration.devices):
            raise SlotError(422, "invalid_capacity")
        if pulse == session.heartbeat:
            return
        if session.heartbeat and pulse.sequence <= session.heartbeat.sequence:
            raise SlotError(409, "stale_heartbeat")
        if (
            set(pulse.active_claims).intersection(pulse.stopped_claims)
            or len(pulse.active_claims) + pulse.available_slots
            > len(session.registration.devices)
            or not set(pulse.stopped_claims).issubset(session.used)
        ):
            raise SlotError(422, "invalid_claim_report")
        session.stopping.difference_update(pulse.stopped_claims)
        if pulse.healthy:
            session.needs_health_check = False
        session.heartbeat = pulse
        session.last_seen = monotonic()

    def unregister(self, session_id: str, generation: str) -> None:
        """Fence late messages and release the slot without extending authorization."""
        self.current(session_id, generation)
        self._close()

    def reserve(
        self,
        job: str,
        handle: bytes,
        manifest: Manifest,
        seconds: float,
        expected: ModelIdentity,
    ) -> bool:
        """Claim one document atomically. Return False on identical replay."""
        if (
            manifest.gateway_instance != self.instance
            or manifest.expected_model_digest != expected.digest
        ):
            raise SlotError(409, "incompatible_manifest")
        active = self.reservation
        owner = hashlib.sha256(handle).digest()
        if manifest.ocr_settings is not None:
            session = self.session
            if (
                expected != FROZEN
                or session is None
                or session.registration.preview_version != 1
                or not session.registration.matches(FROZEN)
            ):
                raise SlotError(422, "preview_unavailable")
        if active and active.job == job:
            if active.manifest != manifest or not secrets.compare_digest(
                active.owner, owner
            ):
                raise SlotError(409, "job_conflict")
            return False
        now = monotonic()
        if job in self._retired:
            raise SlotError(410, "attempt_closed")
        state = self.status()
        if len(self._retired) >= 4096 or self._receipt_pages >= 8192:
            raise SlotError(429, "too_many_attempts")
        if not state.accepting_jobs:
            raise SlotError(
                409 if state.status in {"busy", "paused"} else 503,
                "slot_" + state.status,
            )
        self.reservation = Reservation(
            job,
            owner,
            manifest,
            now + min(seconds, DOCUMENT_SECONDS, self.expires - now),
            PageBatch(
                manifest.requested_indices,
                state.gpu_count,
                expected.digest,
                manifest.ocr_settings,
            ),
        )
        return True

    def owned(self, job: str, handle: bytes) -> PageBatch:
        """Return active or retained state only to the original Core."""
        active = self.reservation
        entry = active if active and active.job == job else self._retired.get(job)
        if entry is None or not secrets.compare_digest(
            entry.owner, hashlib.sha256(handle).digest()
        ):
            raise SlotError(404, "job_unavailable")
        return entry.batch

    def progress(self, job: str, handle: bytes) -> dict[str, object]:
        """Return the private snapshot with no time added by polling."""
        batch = self.owned(job, handle)
        return dict(
            job_id=job,
            **batch.snapshot(),
            remaining_seconds=self.status().remaining_seconds
            if batch.state == "active"
            else 0,
        )

    def cancel(self, job: str, handle: bytes) -> None:
        """Release only the caller's reservation."""
        if self.owned(job, handle).state == "active":
            self._release("cancelled")

    def complete(self, job: str, handle: bytes) -> None:
        """Repeat a completed receipt or close a fully acknowledged attempt."""
        batch = self.owned(job, handle)
        if batch.state == "complete":
            return
        batch.require_active()
        if len(batch.acknowledged) != len(batch.requested):
            raise SlotError(409, "incomplete_job")
        self._release("complete")

    def finish_failed(self, batch: PageBatch) -> None:
        """Release after every requested page has been acknowledged or failed."""
        if (
            batch.state == "active"
            and len(batch.pages) == len(batch.requested)
            and any(p.failed for p in batch.pages.values())
            and all(p.failed or p.acknowledged for p in batch.pages.values())
        ):
            self._release("failed")
