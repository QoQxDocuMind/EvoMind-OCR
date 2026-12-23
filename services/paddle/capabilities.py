"""Team discovery for the implicit baseline. No claims or model startup."""

from typing import TYPE_CHECKING, Literal

from services.paddle.config import PredictionSettings, Profile
from services.paddle.kaggle_payloads import Digest, Record
from services.paddle.kaggle_slot import KaggleSlot
from services.paddle.worker import FROZEN, ModelIdentity

if TYPE_CHECKING:
    from services.paddle.https_service import SlotStatus


class ProfileInfo(Record):
    """Gateway expectations, independent of the worker's evidence."""

    id: str
    settings_fingerprint: Digest
    labeling_eligible: bool
    use_layout_deform: bool
    merge_layout_blocks: bool
    use_doc_unwarping: bool

    @classmethod
    def baseline(cls, profile: Profile) -> "ProfileInfo":
        if profile.access != "baseline":
            raise ValueError("Expected the approved baseline")
        settings = profile.settings
        return cls(
            id=profile.id,
            settings_fingerprint=settings.fingerprint,
            labeling_eligible=profile.labeling_eligible,
            use_layout_deform=settings.use_layout_deform,
            merge_layout_blocks=settings.merge_layout_blocks,
            use_doc_unwarping=settings.use_doc_unwarping,
        )


BackendStatus = Literal["offline", "waiting", "unknown", "busy", "paused", "ready"]


class Backend(Record):
    status: BackendStatus
    worker_loaded: bool = False
    supported_profiles: tuple[str, ...] = ()
    evidence: Literal["local_config", "legacy_v1", "unavailable"] = "unavailable"
    admission: Literal["immediate", "queue", "unavailable"] = "unavailable"


class KaggleBackend(Backend):
    preview_defaults: PredictionSettings | None = None


class LocalBackend(Backend):
    queue_depth: int
    queue_capacity: int
    preview_defaults: PredictionSettings | None


class Capabilities(Record):
    schema_version: Literal[1] = 1
    default_profile: str
    explicit_profile_selection: Literal[False] = False
    model_digest: Digest | None
    profiles: tuple[ProfileInfo, ...]
    local: LocalBackend
    kaggle: KaggleBackend


def _kaggle(
    slot: KaggleSlot | None,
    verified: bool,
    profile_id: str,
    defaults: PredictionSettings,
) -> KaggleBackend:
    if slot is None:
        return KaggleBackend(status="offline")
    state = slot.status()
    session = slot.session
    if not state.worker_loaded or session is None:
        return KaggleBackend(status=state.status)
    registration = session.registration
    if not verified or registration.protocol != 1 or not registration.matches(FROZEN):
        return KaggleBackend(status="unknown", worker_loaded=True)
    return KaggleBackend(
        preview_defaults=defaults if registration.preview_version == 1 else None,
        status=state.status,
        worker_loaded=True,
        supported_profiles=(profile_id,),
        evidence="legacy_v1",
        admission="immediate" if state.accepting_jobs else "unavailable",
    )


def discover(
    profile: ProfileInfo,
    identity: ModelIdentity | None,
    local: "SlotStatus",
    *,
    available: bool,
    depth: int,
    capacity: int,
    defaults: PredictionSettings,
    kaggle: KaggleSlot | None,
) -> Capabilities:
    """Read both slots after normal expiration checks on the gateway event loop."""
    verified = identity is not None and identity.model_dump() == FROZEN.model_dump()
    supported = verified and available
    status: BackendStatus = local.status if verified else "unknown"
    admission: Literal["immediate", "queue", "unavailable"] = "unavailable"
    if supported and local.accepting_jobs:
        admission = "immediate"
    elif supported and local.status == "busy" and depth < capacity:
        admission = "queue"
    return Capabilities(
        default_profile=profile.id,
        model_digest=FROZEN.digest if verified else None,
        profiles=(profile,),
        local=LocalBackend(
            status=status if available else "offline",
            worker_loaded=local.worker_loaded,
            supported_profiles=(profile.id,) if supported else (),
            evidence="local_config" if supported else "unavailable",
            admission=admission,
            queue_depth=depth,
            queue_capacity=capacity,
            preview_defaults=defaults if supported else None,
        ),
        kaggle=_kaggle(kaggle, verified, profile.id, defaults),
    )
