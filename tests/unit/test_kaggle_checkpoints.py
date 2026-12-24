"""Exercise pinned downloads and full identity checks without network or CUDA."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from services.paddle import worker
from services.paddle.kaggle import checkpoints


@pytest.fixture
def snapshots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    source = tmp_path / "snapshots"
    for model, weights in (
        ("PP-DocLayoutV4", "inference.pdiparams"),
        ("PaddleOCR-VL-1.8", "model.safetensors"),
    ):
        folder = source / model
        folder.mkdir(parents=True)
        (folder / weights).write_bytes(b"weights")
        (folder / "config.json").write_bytes(b"{}")

    calls: list[tuple[str, str]] = []

    def download(*, repo_id: str, revision: str, local_dir: Path, token: bool) -> None:
        assert token is False
        assert repo_id == f"PaddlePaddle/{local_dir.name}"
        calls.append((repo_id, revision))
        local_dir.mkdir(parents=True)
        for asset in (source / local_dir.name).iterdir():
            (local_dir / asset.name).write_bytes(asset.read_bytes())

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download)
    )
    monkeypatch.setattr(
        worker, "_paddle_distribution", lambda: "paddlepaddle-gpu==3.2.2"
    )
    monkeypatch.setattr(worker, "version", lambda name: "3.8.0")
    monkeypatch.setattr(
        checkpoints,
        "FROZEN",
        worker.FROZEN.model_copy(update={"digest": worker.checkpoint_digest(source)}),
    )
    return calls


def test_pinned_cold_start_and_verified_reuse(
    tmp_path: Path, snapshots: list[tuple[str, str]]
) -> None:
    cache = tmp_path / "cache"
    checkpoints.prepare(cache)
    checkpoints.prepare(cache)
    assert snapshots == [
        ("PaddlePaddle/PP-DocLayoutV4", "d77d29861881a39d6ca2585a586c34d8e0caffb1"),
        ("PaddlePaddle/PaddleOCR-VL-1.8", "ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f"),
    ]
    model = cache / "official_models" / "PaddleOCR-VL-1.8"
    extra = model / ".eval_results" / "mdpbench.yaml"
    extra.parent.mkdir()
    extra.write_bytes(b"unexpected")
    with pytest.raises(RuntimeError, match="frozen model"):
        checkpoints.prepare(cache)
    assert extra.is_file() and len(snapshots) == 2


def test_interrupted_download_can_retry(
    tmp_path: Path, snapshots: list[tuple[str, str]]
) -> None:
    cache = tmp_path / "cache"
    source = tmp_path / "snapshots" / "PaddleOCR-VL-1.8"
    unavailable = source.with_name("unavailable")
    source.rename(unavailable)
    with pytest.raises(FileNotFoundError):
        checkpoints.prepare(cache)
    assert not list(cache.iterdir())
    unavailable.rename(source)
    checkpoints.prepare(cache)
    assert len(snapshots) == 4
    assert (cache / "official_models" / source.name / "model.safetensors").is_file()


@pytest.mark.parametrize("fault", ["missing", "config", "runtime"])
def test_bad_snapshot_never_published(
    tmp_path: Path,
    snapshots: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    model = tmp_path / "snapshots" / "PaddleOCR-VL-1.8"
    if fault == "missing":
        (model / "model.safetensors").unlink()
    elif fault == "config":
        (model / "config.json").write_bytes(b"changed")
    else:
        monkeypatch.setattr(worker, "version", lambda name: "3.8.1")
    cache = tmp_path / "cache"
    with pytest.raises(RuntimeError, match="frozen model"):
        checkpoints.prepare(cache)
    assert len(snapshots) == 2
    assert not list(cache.iterdir())
