"""Prepare the notebook's frozen PaddleX cache without loading a GPU."""

from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from services.paddle.worker import FROZEN, PaddleFactory

REVISIONS = {
    "PP-DocLayoutV4": "d77d29861881a39d6ca2585a586c34d8e0caffb1",
    "PaddleOCR-VL-1.8": "ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f",
}


def _verify(cache: Path) -> None:
    if PaddleFactory(device="gpu:0", cache=cache).cached_identity() != FROZEN:
        raise RuntimeError(
            "Checkpoint or runtime differs from the frozen model. "
            "Rerun notebook setup in a fresh temporary environment."
        )


def prepare(cache: Path) -> None:
    """Publish both snapshots together only after verifying the full identity."""
    models = cache / "official_models"
    if models.exists():
        _verify(cache)
        return

    cache.mkdir(parents=True, exist_ok=True)
    hub = import_module("huggingface_hub")
    with TemporaryDirectory(dir=cache) as temporary:
        staging = Path(temporary)
        for model, revision in REVISIONS.items():
            hub.snapshot_download(
                repo_id=f"PaddlePaddle/{model}",
                revision=revision,
                local_dir=staging / "official_models" / model,
                token=False,
            )
        _verify(staging)
        (staging / "official_models").rename(models)


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parents[3] / "cache")
