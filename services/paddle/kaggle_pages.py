"""Single-loop page transitions for one bounded, sparse OCR attempt."""

from dataclasses import dataclass, field
from typing import Literal

from services.paddle.config import PredictionSettings
from services.paddle.kaggle_payloads import (
    Failure,
    ImageInfo,
    ResultInfo,
    SlotError,
    encode_page,
)

type Phase = Literal[
    "active", "complete", "expired", "cancelled", "failed", "interrupted"
]


@dataclass(slots=True)
class Page:
    """Only outstanding pages carry an input or an unacknowledged result."""

    image: ImageInfo
    png: bytes | None
    attempts: int = 0
    claim: str | None = None
    result: bytes | None = None
    digest: str | None = None
    acknowledged: bool = False
    failure: Failure | None = None

    @property
    def failed(self) -> bool:
        """A terminal failure also releases the upload credit."""
        return self.failure is not None and self.png is None and self.digest is None


@dataclass(slots=True)
class Assignment:
    """Immutable binding, with a receipt for retrying a lost worker reply."""

    index: int
    slot: int
    outcome: ResultInfo | Failure | None = None


@dataclass
class PageBatch:
    """Store a maximum of one outstanding page per registered GPU."""

    requested: tuple[int, ...]
    capacity: int
    model: str
    preview: PredictionSettings | None = None
    pages: dict[int, Page] = field(default_factory=dict)
    claims: dict[str, Assignment] = field(default_factory=dict)
    uploading: set[int] = field(default_factory=set)
    state: Phase = "active"

    @property
    def acknowledged(self) -> list[int]:
        """Indices confirmed by the owner in source order."""
        return sorted(i for i, p in self.pages.items() if p.acknowledged)

    @property
    def credits(self) -> int:
        """An upload occupies a credit through retries and result delivery."""
        if self.state != "active":
            return 0
        used = sum(not p.acknowledged and not p.failed for p in self.pages.values())
        return min(self.capacity - used, len(self.requested) - len(self.pages)) - len(
            self.uploading
        )

    def snapshot(self) -> dict[str, object]:
        """Return private progress without exposing OCR content."""
        done = self.acknowledged
        return dict(
            **(
                {"ocr_settings": self.preview.model_dump(), "labeling_eligible": False}
                if self.preview
                else {}
            ),
            state=self.state,
            requested_indices=self.requested,
            upload_credits=self.credits,
            in_flight_indices=sorted(i for i, p in self.pages.items() if p.claim),
            uploaded_indices=sorted(self.pages),
            acknowledged_indices=done,
            available_result_indices=sorted(
                i for i, p in self.pages.items() if p.result is not None
            ),
            failed_indices=sorted(i for i, p in self.pages.items() if p.failed),
            missing_indices=sorted(set(self.requested).difference(done)),
            errors={i: p.failure.code for i, p in self.pages.items() if p.failure},
        )

    def require_active(self) -> None:
        """Terminal attempts allow retrieval and acknowledgment only."""
        if self.state != "active":
            raise SlotError(410, "attempt_closed")

    def check_upload(self, index: int, image: ImageInfo) -> bool:
        """Check before reading and again after validation on the event loop."""
        self.require_active()
        if index not in self.requested:
            raise SlotError(422, "unexpected_index")
        if page := self.pages.get(index):
            if page.image != image:
                raise SlotError(409, "input_conflict")
            return False
        if index in self.uploading or not self.credits:
            raise SlotError(429, "no_upload_credit")
        return True

    def claim(self, claim: str, slot: int, used: set[str]) -> Assignment | None:
        """Replay an active poll or atomically bind a queued page to one GPU."""
        self.require_active()
        if claim in self.claims:
            assignment = self.claims[claim]
            if assignment.slot != slot or assignment.outcome:
                raise SlotError(409, "claim_conflict")
            return assignment
        if claim in used:
            raise SlotError(410, "claim_closed")
        if any(a.slot == slot and not a.outcome for a in self.claims.values()):
            raise SlotError(409, "gpu_occupied")
        for index in sorted(self.pages):
            page = self.pages[index]
            if page.png is not None and not page.claim:
                if len(used) >= 32768:
                    raise SlotError(429, "session_claim_limit")
                used.add(claim)
                page.claim = claim
                page.attempts += 1
                assignment = Assignment(index, slot)
                self.claims[claim] = assignment
                return assignment
        return None

    def lookup(self, claim: str) -> tuple[Assignment, Page]:
        """Only assignments in the current attempt may be addressed."""
        self.require_active()
        if claim not in self.claims:
            raise SlotError(404, "claim_unavailable")
        item = self.claims[claim]
        return item, self.pages[item.index]

    def check_result(self, claim: str, info: ResultInfo) -> ImageInfo:
        """Check the reported GPU, checkpoint and immutable input."""
        item, page = self.lookup(claim)
        if (
            info.png_sha256 != page.image.png_sha256
            or info.slot != item.slot
            or info.model_digest != self.model
            or info.ocr_settings != self.preview
            or (item.outcome and item.outcome != info)
        ):
            raise SlotError(409, "result_conflict")
        return page.image

    def accept(self, job: str, claim: str, info: ResultInfo, data: bytes) -> None:
        """Store the envelope once. Identical replays never resurrect an ACK."""
        self.check_result(claim, info)
        item, page = self.lookup(claim)
        if item.outcome:
            return
        meta = encode_page(
            dict(
                job_id=job,
                page_index=item.index,
                **({"labeling_eligible": False} if self.preview else {}),
                **info.model_dump(),
            )
        )
        page.result = b"".join((meta[:-1], b',"page":', data, b"}"))
        page.digest = info.result_sha256
        page.png = page.claim = page.failure = None
        item.outcome = info

    def error(self, claim: str, failure: Failure) -> bool:
        """Permit one new assignment for a transient failure in the same attempt."""
        item, page = self.lookup(claim)
        if item.outcome:
            if item.outcome != failure:
                raise SlotError(409, "claim_conflict")
            return False
        item.outcome = page.failure = failure
        page.claim = None
        if (
            not failure.retryable
            or page.attempts >= 2
            or failure.code == "invalid_input"
        ):
            page.png = None
        return True

    def result(self, index: int) -> bytes:
        """A read never consumes a result."""
        page = self.pages.get(index)
        if not page or page.result is None:
            self.require_active()
            raise SlotError(409, "result_unavailable")
        return page.result

    def ack(self, index: int, digest: str) -> None:
        """Free the result once the owner confirms the exact payload digest."""
        page = self.pages.get(index)
        if not page or not page.digest or page.digest != digest:
            raise SlotError(409, "ack_conflict")
        if not page.acknowledged:
            self.result(index)
            page.result = None
            page.acknowledged = True

    def close(self, state: Phase) -> set[str]:
        """Drop all inputs and fence claims. The slot bounds result retention."""
        self.state = state
        outstanding = {key for key, claim in self.claims.items() if not claim.outcome}
        self.claims.clear()
        self.uploading.clear()
        for page in self.pages.values():
            page.claim = page.png = None
        return outstanding

    def discard_results(self) -> None:
        """End read-only grace without destroying receipt metadata."""
        for page in self.pages.values():
            page.result = None
