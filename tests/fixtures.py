"""Deterministic native pipeline for gateway tests and spawned worker processes."""

from pathlib import Path

from services.paddle.worker import ModelIdentity, PagePipeline

_NATIVE_BLOCKS = [
    {
        "block_label": "text",
        "block_content": "Left column",
        "block_id": 4,
        "block_bbox": [80, 200, 350, 400],
        "block_order": 1,
        "group_id": 3,
    },
    {"block_label": "text", "block_content": "Broken box", "block_bbox": [80, 90]},
    {
        "block_label": "table",
        "block_content": "<table><tr><td>A</td></tr></table>",
        "block_id": 7,
        "block_bbox": [80, 480, 350, 760],
        "block_order": 2,
    },
    {
        "block_label": "formula",
        "block_content": r"$a^2+b^2=c^2$",
        "block_id": 3,
        "block_bbox": [550, 200, 820, 400],
        "block_order": 3,
    },
    {
        "block_label": "image",
        "block_content": "",
        "block_id": 9,
        "block_bbox": [550, 480, 820, 760],
        "block_order": None,
    },
]
_SETTINGS = {"use_layout_detection": True, "use_doc_unwarping": False}


class RecordingPipeline:
    """Record each input PNG to inspect both direct and spawned inference."""

    def __init__(self, predicted: Path) -> None:
        self.predicted = predicted

    def predict(self, path: str) -> dict[str, object]:
        """Record source pixels and return a deterministic native page result."""
        with self.predicted.open("ab") as stream:
            stream.write(Path(path).read_bytes())
        return {
            "res": {"parsing_res_list": _NATIVE_BLOCKS, "model_settings": _SETTINGS}
        }


def recording_pipeline(predicted: Path) -> tuple[PagePipeline, ModelIdentity]:
    """Build a fake pipeline with an identity that can be spawned on Windows."""
    return RecordingPipeline(predicted), ModelIdentity(
        revision="test-checkpoint", digest="a" * 64, runtime="test"
    )
