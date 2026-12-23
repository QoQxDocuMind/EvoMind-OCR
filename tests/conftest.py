"""Provide a simulated gateway with independent clocks and storage per test."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from services.paddle import kaggle_api, kaggle_slot
from tests.gateway import Rig


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Rig]:
    r = Rig(tmp_path)
    monkeypatch.setattr(kaggle_slot, "time", lambda: r.now)
    monkeypatch.setattr(kaggle_slot, "monotonic", lambda: r.now)
    monkeypatch.setattr(kaggle_api, "monotonic", lambda: r.now)
    try:
        with r.client:
            yield r
    finally:
        r.pipeline.close()
    assert not (tmp_path / "fake.png").exists()
    assert not (tmp_path / "unused.log").exists()
