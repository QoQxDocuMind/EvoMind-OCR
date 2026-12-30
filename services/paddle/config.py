"""Validate reviewed TOML settings without initializing a listener or loading Paddle."""

import hashlib
import json
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
# Bind the approved profile to its full effective settings, independent of the
# model checkpoint digest. Changes to this pin require compatibility review.
BASELINE_FINGERPRINT = (
    "0156589ca5f43feada3ab4b84faccf3f85018f572c0b179399878c725642784a"
)


class ConfigError(ValueError):
    """Configuration failure safe to show without exposing input values."""


class _Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )


class Server(_Settings):
    """Loopback development defaults. Production binds and secrets are host inputs."""

    host: Literal["127.0.0.1"]
    port: int = Field(ge=1, le=65535)
    limit_concurrency: int = Field(ge=1, le=32)
    keep_alive_seconds: int = Field(ge=1, le=60)
    auth_failure_limit: int = Field(ge=1, le=10)
    auth_window_seconds: int = Field(ge=60, le=3600)


class Local(_Settings):
    """One on-demand process using the host's visible CUDA devices."""

    device: str = Field(pattern=r"^gpu:(0|[1-9][0-9]?)$")
    recognition_port: int = Field(ge=1024, le=65534)
    recognition_concurrency: int = Field(ge=1, le=16)
    lifecycle: Literal["always_warm", "sleep", "adaptive"]
    sleep_after_seconds: int = Field(ge=1, le=86400)
    adaptive_min_seconds: int = Field(ge=1, le=86400)
    low_vram_mib: int = Field(gt=0)
    ram_reserve_mib: int = Field(gt=0)
    repetition_count: int = Field(ge=16, le=4096)
    workers: int = Field(ge=1, le=1)
    cpu_threads: int = Field(ge=1, le=64)
    startup_seconds: int = Field(ge=1, le=300)
    idle_unload_seconds: int = Field(ge=1, le=300)
    queue_capacity: int = Field(ge=1, le=32)
    queue_lease_seconds: int = Field(ge=15, le=120)


class Kaggle(_Settings):
    """Session, registration and transfer bounds for the v1 page protocol."""

    protocol: int = Field(ge=1, le=1)
    default_gpus: int = Field(ge=1, le=2)
    max_gpus: int = Field(ge=1, le=2)
    cpu_threads_per_gpu: int = Field(ge=1, le=64)
    model_load_seconds: int = Field(ge=1, le=600)
    session_seconds: int = Field(ge=1, le=3600)
    registration_seconds: int = Field(ge=1, le=20)
    heartbeat_seconds: int = Field(ge=1, le=15)
    stale_seconds: int = Field(ge=1, le=45)
    result_grace_seconds: int = Field(ge=1, le=60)
    receipt_seconds: int = Field(ge=1, le=900)
    max_transfers: int = Field(ge=1, le=2)
    max_source_pages: int = Field(ge=1, le=200)
    max_control_bytes: int = Field(ge=1, le=16_384)
    control_upload_seconds: int = Field(ge=1, le=5)
    max_result_bytes: int = Field(ge=1, le=20_000_000)
    max_pixels: int = Field(ge=1, le=40_000_000)

    def check_capacity(self, count: int, document_seconds: int) -> None:
        """Require room for serial GPU loads, registration and one full attempt."""
        if not 1 <= count <= self.max_gpus:
            raise ConfigError("GPU count exceeds available capacity")
        startup = self.model_load_seconds * count
        if (
            self.session_seconds
            <= startup + self.registration_seconds + document_seconds
        ):
            raise ConfigError("Session cannot cover selected GPU loads and one attempt")


class Limits(_Settings):
    """Shared absolute attempt, page and upload bounds."""

    document_seconds: int = Field(ge=1, le=600)
    request_seconds: int = Field(ge=1, le=600)
    upload_seconds: int = Field(ge=1, le=60)
    max_image_bytes: int = Field(ge=1, le=50_000_000)
    page_retries: int = Field(ge=0, le=1)


type Probability = Annotated[float, Field(gt=0, le=1)]
type Degrees = Annotated[float, Field(gt=0, le=90)]


class Switches(_Settings):
    """The only fields a named profile can override."""

    use_layout_deform: bool = False
    merge_layout_blocks: bool = False
    use_doc_unwarping: bool = False


class PredictionSettings(_Settings):
    """Complete, immutable allowlist of controls that can vary per document."""

    use_layout_deform: bool
    merge_layout_blocks: bool
    layout_threshold: Probability
    layout_nms: bool
    layout_deform_conf_thresh: Probability
    layout_deform_min_roll: Degrees
    layout_deform_min_shear: Degrees
    layout_deform_min_keystone: Degrees
    max_new_tokens: int = Field(ge=1, le=4096)
    min_pixels: int = Field(gt=0, le=1_003_520)
    max_pixels: int = Field(gt=0, le=1_003_520)

    @model_validator(mode="after")
    def check_pixels(self) -> Self:
        """Keep recognition crop pixel bounds ordered."""
        if self.min_pixels > self.max_pixels:
            raise ValueError("Invalid crop pixel range")
        return self


class Parsing(PredictionSettings):
    """Effective full-page parsing settings, excluding runtime and input identity."""

    pipeline_version: Literal["v1.8"]
    layout_detection_model_name: Literal["PP-DocLayoutV4"]
    vl_rec_model_name: Literal["PaddleOCR-VL-1.8-0.9B"]
    vl_rec_backend: Literal["vllm-server"]
    use_doc_orientation_classify: bool
    use_doc_unwarping: bool
    use_layout_detection: bool
    use_chart_recognition: bool
    use_seal_recognition: bool
    use_ocr_for_image_block: bool
    format_block_content: bool
    restructuring: bool
    temperature: int = Field(ge=0, le=0)

    def prediction_settings(self) -> PredictionSettings:
        """Project the startup configuration onto the document controls."""
        return PredictionSettings.model_validate(
            self.model_dump(include=set(PredictionSettings.model_fields))
        )

    @property
    def fingerprint(self) -> str:
        """Hash canonical JSON independently of TOML ordering and host settings."""
        data = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


# (layout deformation, block merging, document unwarping)
_SWITCHES = {
    "A": (False, False, False),
    "B": (True, False, False),
    "C": (False, True, False),
    "D": (True, True, False),
    "E": (False, False, True),
    "F": (True, False, True),
    "G": (False, True, True),
    "H": (True, True, True),
}


class _Definition(_Settings):
    id: str = Field(pattern=r"^[A-H]$")
    overrides: Switches


@dataclass(frozen=True)
class Profile:
    """A resolved review entry. Previewing a profile never authorizes inference."""

    id: str
    settings: Parsing

    @property
    def labeling_eligible(self) -> bool:
        """Only the reviewed baseline has verified source geometry and grouping."""
        return self.id == "A" and self.settings.fingerprint == BASELINE_FINGERPRINT

    @property
    def access(self) -> Literal["baseline", "preview", "disabled"]:
        """Report the same policy used by the resolver and the offline report."""
        if self.labeling_eligible:
            return "baseline"
        return "preview" if self.id in ("B", "C", "D") else "disabled"


@dataclass(frozen=True)
class Configuration:
    """Validated, immutable service configuration and review catalog."""

    server: Server
    local: Local
    kaggle: Kaggle
    limits: Limits
    profiles: tuple[Profile, ...]

    def resolve(
        self, profile_id: str | None = None, *, preview: bool = False
    ) -> Profile:
        """Select A when omitted. Preview permits offline comparison of A through D."""
        selected = "A" if profile_id is None else profile_id
        for profile in self.profiles:
            if profile.id == selected:
                if profile.access == "baseline" or (
                    preview is True and profile.access == "preview"
                ):
                    return profile
                raise ConfigError("Profile unavailable")
        raise ConfigError("Unknown profile")


def _read[T: _Settings](path: Path, schema: type[T]) -> T:
    # Only known filenames and schema fields are safe to include in errors.
    label = "profile" if schema is _Definition else path.name
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        return schema.model_validate(data)
    except ValidationError as exc:
        first = exc.errors(include_input=False, include_context=False)[0]
        location = first["loc"]
        key = location[0] if location else None
        field = f" ({key})" if key in schema.model_fields else ""
        reason = f"Invalid {label}{field}"
    except (OSError, ValueError, RecursionError):
        reason = f"Cannot read {label} as TOML"
    # Keep raw exception contexts (which may include supplied secrets) private.
    raise ConfigError(reason)


def _profiles(directory: Path, base: Parsing) -> tuple[Profile, ...]:
    if base.fingerprint != BASELINE_FINGERPRINT:
        raise ConfigError("model.toml differs from the reviewed baseline")
    found: dict[str, Profile] = {}
    for path in sorted(directory.glob("*.toml")):
        definition = _read(path, _Definition)
        name = definition.id
        if name in found:
            raise ConfigError("Duplicate profile ID")
        overrides = definition.overrides.model_dump(exclude_unset=True)
        settings = Parsing.model_validate(base.model_dump() | overrides)
        if (
            settings.use_layout_deform,
            settings.merge_layout_blocks,
            settings.use_doc_unwarping,
        ) != _SWITCHES[name]:
            raise ConfigError(f"Unexpected parsing switches for profile {name}")
        found[name] = Profile(name, settings)
    if found.keys() != _SWITCHES.keys():
        raise ConfigError("Expected one definition for each profile A through H")
    return tuple(found[name] for name in _SWITCHES)


def load_config(directory: Path = CONFIG_DIR) -> Configuration:
    """Load a local configuration directory. Requests may select an ID only."""
    modules = {"server.toml", "local.toml", "kaggle.toml", "limits.toml", "model.toml"}
    if any(path.name not in modules for path in directory.glob("*.toml")):
        raise ConfigError("Unexpected configuration module")
    server = _read(directory / "server.toml", Server)
    local = _read(directory / "local.toml", Local)
    kaggle = _read(directory / "kaggle.toml", Kaggle)
    limits = _read(directory / "limits.toml", Limits)
    model = _read(directory / "model.toml", Parsing)
    if not local.startup_seconds <= limits.request_seconds <= limits.document_seconds:
        raise ConfigError("Expected startup <= request <= document deadline")
    if (
        not kaggle.control_upload_seconds
        <= limits.upload_seconds
        <= limits.request_seconds
    ):
        raise ConfigError("Expected control upload <= upload <= request deadline")
    kaggle.check_capacity(kaggle.default_gpus, limits.document_seconds)
    if not kaggle.heartbeat_seconds < kaggle.stale_seconds < kaggle.session_seconds:
        raise ConfigError("Expected heartbeat < stale threshold < session")
    if kaggle.result_grace_seconds > kaggle.receipt_seconds:
        raise ConfigError("Result grace exceeds receipt lifetime")
    return Configuration(
        server, local, kaggle, limits, _profiles(directory / "profiles", model)
    )


def main() -> int:
    """Check the local files and print a comparison without importing a worker."""
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"Configuration rejected: {exc}", file=sys.stderr)
        return 1
    print("ID  deform  merge  unwarp  access    settings SHA-256")
    for profile in config.profiles:
        settings = profile.settings
        print(
            f"{profile.id}   {settings.use_layout_deform!s:<7} "
            f"{settings.merge_layout_blocks!s:<6} {settings.use_doc_unwarping!s:<7} "
            f"{profile.access:<9} {settings.fingerprint}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
