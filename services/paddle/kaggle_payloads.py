"""Bounded Kaggle wire records and validation of rendered PNGs and native pages."""

import hashlib
import json
import struct
import zlib
from io import BytesIO
from typing import Annotated, Literal

from PIL import Image, PngImagePlugin
from pydantic import BaseModel, ConfigDict, Field

from services.paddle.config import PredictionSettings

MAX_RESULT_BYTES = 20_000_000
MAX_PIXELS = 40_000_000
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class SlotError(Exception):
    """Safe HTTP status and machine-readable reason."""

    def __init__(self, code: int, reason: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


class Record(BaseModel):
    """Reject unknown control fields and implicit type conversions."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class ImageInfo(Record):
    """The immutable input digest and dimensions in pixels."""

    png_sha256: Digest
    width: int = Field(gt=0, le=65535)
    height: int = Field(gt=0, le=65535)

    def verify(self, data: bytes) -> None:
        """Check PNG structure, CRCs and decodability off the gateway event loop."""
        if self.width * self.height > MAX_PIXELS:
            raise SlotError(413, "pixel_limit")
        if hashlib.sha256(data).hexdigest() != self.png_sha256:
            raise SlotError(422, "png_digest_mismatch")
        if not data.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82"):
            raise SlotError(422, "invalid_png")
        try:
            with Image.open(BytesIO(data), formats=["PNG"]) as image:
                if (
                    not isinstance(image, PngImagePlugin.PngImageFile)
                    or image.size != (self.width, self.height)
                    or image.is_animated
                ):
                    raise SlotError(422, "invalid_dimensions")
                image.verify()
            with Image.open(BytesIO(data), formats=["PNG"]) as image:
                image.load()
        except (
            OSError,
            ValueError,
            SyntaxError,
            EOFError,
            struct.error,
            zlib.error,
            Image.DecompressionBombError,
        ) as exc:
            raise SlotError(422, "invalid_png") from exc


class ClaimRequest(Record):
    """One poll by a free registered GPU."""

    slot: int = Field(ge=0, le=1)


class Failure(Record):
    """Only known error categories may cross the worker boundary."""

    code: Literal[
        "invalid_input", "inference_failed", "out_of_memory", "worker_lost", "timeout"
    ]
    healthy: bool
    retryable: bool


class Ack(Record):
    """Owner confirmation of durable receipt of the exact native payload."""

    result_sha256: Digest


class ResultInfo(Ack):
    """Worker metadata checked against the assignment before accepting a body."""

    png_sha256: Digest
    model_digest: Digest
    slot: int = Field(ge=0, le=1)
    inference_ms: int = Field(ge=0, le=600_000)
    ocr_settings: PredictionSettings | None = Field(
        default=None, exclude_if=lambda v: v is None
    )


class _Block(BaseModel):
    """Validate native block rectangles in source pixels without pruning extras."""

    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    block_label: str = Field(min_length=1)
    block_content: str = ""
    block_bbox: tuple[float, float, float, float]


class _Page(BaseModel):
    """Check the required Paddle evidence while preserving wire bytes separately."""

    model_config = ConfigDict(strict=True)
    width: int
    height: int
    model_settings: dict[str, object]
    parsing_res_list: tuple[_Block, ...]


def validate_result(data: bytes, info: ResultInfo, image: ImageInfo) -> None:
    """Verify the native JSON object, digest and geometry in source pixels."""
    if hashlib.sha256(data).hexdigest() != info.result_sha256:
        raise SlotError(422, "result_digest_mismatch")
    try:
        page = _Page.model_validate_json(data)
        settings = page.model_settings
        disabled: tuple[str, ...] = (
            "use_doc_preprocessor",
            "use_doc_orientation_classify",
            "use_doc_unwarping",
            "use_chart_recognition",
            "use_ocr_for_image_block",
        )
        preview = info.ocr_settings
        if preview is not None:
            disabled += ("use_seal_recognition", "format_block_content")
            if (
                settings.get("merge_layout_blocks") is not preview.merge_layout_blocks
                or settings.get("use_layout_deform") is not preview.use_layout_deform
            ):
                raise ValueError("Mismatched prediction settings")
        else:
            disabled += ("merge_layout_blocks", "use_layout_deform")
        if (
            (page.width, page.height) != (image.width, image.height)
            or settings.get("use_layout_detection") is not True
            or any(settings.get(flag, False) is not False for flag in disabled)
        ):
            raise ValueError("incompatible page")
        for block in page.parsing_res_list:
            x0, y0, x1, y1 = block.block_bbox
            if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                raise ValueError("invalid block")
        # Pydantic also accepts NaN/Infinity. Require a single deterministic JSON
        # representation for optional fields, duplicate keys and redelivery.
        if encode_page(json.loads(data)) != data:
            raise ValueError("noncanonical JSON")
    except (ValueError, RecursionError, OverflowError) as exc:
        raise SlotError(422, "invalid_native_page") from exc


def encode_page(page: object) -> bytes:
    """Canonical bytes hashed by the notebook and verified by the receiving Core."""
    return json.dumps(
        page, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
