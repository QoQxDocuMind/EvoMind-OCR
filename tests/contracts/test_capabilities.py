"""Client-facing discovery against the isolated gateway and simulated Kaggle worker."""

import os

import pytest

from services.paddle import https_service
from services.paddle.capabilities import Capabilities, ProfileInfo
from services.paddle.config import BASELINE_FINGERPRINT, load_config
from services.paddle.kaggle_slot import STALE_SECONDS
from tests.gateway import JOB, MODEL, NOTEBOOK, OWNER, TEAM, Rig


def read(rig: Rig) -> Capabilities:
    response = rig.client.get("/capabilities", headers=TEAM)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    snapshot = Capabilities.model_validate_json(response.content)
    assert response.headers.get("x-model-digest") == snapshot.model_digest
    assert "x-ocr-reservation" not in response.headers
    assert "x-ocr-ticket" not in response.headers
    assert snapshot.model_dump(mode="json") == response.json()
    return snapshot


def test_team_only_and_no_warmup_or_legacy_wire_changes(rig: Rig) -> None:
    rig.issue()
    for headers in ({}, NOTEBOOK):
        assert rig.client.get("/capabilities", headers=headers).status_code == 401
    paths = ("/identity", "/health", "/status", "/kaggle/v1/status")
    before = [rig.client.get(path, headers=TEAM) for path in paths]
    snapshot = read(rig)
    assert snapshot.schema_version == 1
    assert snapshot.default_profile == "A" and not snapshot.explicit_profile_selection
    assert snapshot.model_digest == MODEL.digest
    assert [p.model_dump() for p in snapshot.profiles] == [
        dict(
            id="A",
            settings_fingerprint=BASELINE_FINGERPRINT,
            labeling_eligible=True,
            use_layout_deform=False,
            merge_layout_blocks=False,
            use_doc_unwarping=False,
        )
    ]
    assert snapshot.local.supported_profiles == ("A",)
    assert snapshot.local.status == "ready"
    assert snapshot.local.evidence == "local_config"
    assert snapshot.local.admission == "immediate"
    assert not snapshot.local.worker_loaded
    assert snapshot.kaggle.status == "offline"
    assert not snapshot.kaggle.supported_profiles
    assert snapshot.kaggle.admission == "unavailable"
    assert rig.app.owner is None and not rig.app.waiting
    for path, expected in zip(paths, before, strict=True):
        after = rig.client.get(path, headers=TEAM)
        assert after.status_code == expected.status_code == 200
        assert after.content == expected.content
        assert after.headers == expected.headers


@pytest.mark.parametrize("name", list("BCD"))
def test_preview_cannot_be_published_as_baseline(name: str) -> None:
    with pytest.raises(ValueError, match="approved baseline"):
        ProfileInfo.baseline(load_config().resolve(name, preview=True))


def test_discovery_never_claims_or_renews_fifo(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(https_service, "monotonic", lambda: rig.now)
    rig.app.queue_capacity = 1
    owner = rig.client.post("/reservations", headers=TEAM).headers["x-ocr-reservation"]
    deadline = rig.app.deadline
    assert read(rig).local.admission == "queue"
    ticket = rig.client.post(
        "/reservations", headers=TEAM | {"X-OCR-Queue": "fifo-v1"}
    ).headers["x-ocr-ticket"]
    rig.now += 10
    snapshot = read(rig)
    assert snapshot.local.status == "busy"
    assert snapshot.local.queue_depth == snapshot.local.queue_capacity == 1
    assert snapshot.local.admission == "unavailable"
    assert (
        ticket not in snapshot.model_dump_json()
        and owner not in snapshot.model_dump_json()
    )
    assert rig.app.deadline == deadline
    assert (
        rig.client.delete(
            "/reservations/current", headers=TEAM | {"X-OCR-Reservation": owner}
        ).status_code
        == 204
    )
    assert read(rig).local.status == "busy" and rig.app.owner is None
    rig.now += rig.app.queue_lease_seconds - 10
    assert read(rig).local.admission == "immediate"
    assert not rig.app.waiting


def test_independent_slots_without_leaking_credentials(rig: Rig) -> None:
    rig.issue()
    generation = rig.register()
    provisional = read(rig).kaggle
    assert provisional.status == "unknown" and not provisional.supported_profiles
    assert rig.pulse(generation) == 200
    assert rig.client.post("/reservations", headers=TEAM).status_code == 201
    snapshot = read(rig)
    assert snapshot.local.admission == "queue"
    assert snapshot.kaggle.status == "ready"
    assert snapshot.kaggle.admission == "immediate"
    assert snapshot.kaggle.supported_profiles == ("A",)
    assert snapshot.kaggle.evidence == "legacy_v1"
    assert snapshot.kaggle.worker_loaded
    assert rig.client.put(JOB, headers=OWNER, json=rig.manifest()).status_code == 201
    (rig.root / "paused").touch()
    active = read(rig)
    assert active.local.status == "paused"
    assert active.kaggle.status == "busy"
    assert active.local.admission == active.kaggle.admission == "unavailable"
    assert active.local.supported_profiles == active.kaggle.supported_profiles == ("A",)
    for value in (
        generation,
        rig.slot.instance,
        OWNER["X-OCR-Reservation"],
        "fixture-",
        "GPU-",
        "Tesla",
    ):
        assert value not in active.model_dump_json()
    (rig.root / "kaggle.paused").touch()
    rig.pipeline.close()
    snapshot = read(rig)
    assert snapshot.local.status == "offline" and not snapshot.local.supported_profiles
    assert (
        snapshot.kaggle.status == "paused"
        and snapshot.kaggle.supported_profiles == ("A",)
    )
    assert snapshot.kaggle.admission == "unavailable"


def test_waiting_is_explicit_and_does_not_imply_support(rig: Rig) -> None:
    marker = rig.root / "kaggle.waiting"
    marker.touch()
    os.utime(marker, (rig.now, rig.now))
    remote = read(rig).kaggle
    assert remote.status == "waiting" and not remote.supported_profiles
    assert remote.admission == "unavailable"
    rig.app.kaggle = None
    assert read(rig).kaggle.status == "offline"


@pytest.mark.parametrize("failure", ["stale", "revoked", "unhealthy", "drift"])
def test_loss_of_remote_evidence(rig: Rig, failure: str) -> None:
    rig.issue()
    generation = rig.register()
    assert rig.pulse(generation) == 200
    rig.now += 10
    assert read(rig).kaggle.status == "ready"
    if failure == "stale":
        rig.now += STALE_SECONDS - 10
    elif failure == "revoked":
        rig.grant.unlink()
    elif failure == "unhealthy":
        assert rig.pulse(generation, seq=2, free=0, healthy=False) == 200
    else:
        session = rig.slot.session
        assert session is not None
        session.registration = session.registration.model_copy(
            update={"use_chart_recognition": True}
        )
    result = read(rig)
    assert result.local.admission == "immediate"
    assert result.kaggle.status == ("offline" if failure == "revoked" else "unknown")
    assert result.kaggle.evidence == result.kaggle.admission == "unavailable"
    assert not result.kaggle.supported_profiles


@pytest.mark.parametrize("drift", [None, "digest", "runtime", "preprocessing"])
def test_frozen_identity_is_required(rig: Rig, drift: str | None) -> None:
    rig.issue()
    assert rig.pulse(rig.register()) == 200
    rig.pipeline.identity = (
        MODEL.model_copy(update={drift: "unexpected"}) if drift else None
    )
    result = read(rig)
    assert result.model_digest is None
    for backend in (result.local, result.kaggle):
        assert backend.status == "unknown"
        assert backend.admission == backend.evidence == "unavailable"
        assert not backend.supported_profiles
