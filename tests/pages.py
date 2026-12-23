"""Shared synthetic PNGs and native OCR results."""

import hashlib
from io import BytesIO

from PIL import Image

from services.paddle.kaggle_payloads import encode_page
from tests.gateway import OWNER


def _png(color: str) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (64, 40), color).save(buffer, "PNG")
    return buffer.getvalue()


PNG = _png("white")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _headers(png: bytes = PNG) -> dict[str, str]:
    return OWNER | {
        "Content-Type": "image/png",
        "X-Page-Width": "64",
        "X-Page-Height": "40",
        "X-PNG-SHA256": _sha(png),
    }


def _result(text: str = "Hóa đơn 7429", **changes: object) -> bytes:
    return encode_page(
        {
            "width": 64,
            "height": 40,
            "model_settings": {
                "use_layout_detection": True,
                "merge_layout_blocks": False,
            },
            "parsing_res_list": [
                {
                    "block_label": "text",
                    "block_content": text,
                    "block_bbox": [0, 0, 60, 39],
                    "block_id": 3,
                    "block_order": None,
                    "group_id": 8,
                    "block_quad": [0, 0, 60, 0, 60, 39, 0, 39],
                }
            ],
        }
        | changes
    )
