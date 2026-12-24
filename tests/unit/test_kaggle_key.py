"""Exercise the host key tool against an isolated gateway."""

import hashlib
import json

import pytest

from scripts import kaggle_key
from services.paddle.kaggle_slot import Grant
from tests.gateway import PREFLIGHT, SESSION, TEAM, Rig


@pytest.mark.parametrize("reusable", [True, False])
def test_host_issues_rotates_and_revokes_worker_only(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, reusable: bool
) -> None:
    monkeypatch.setattr(kaggle_key, "time", lambda: rig.now)
    assert kaggle_key.read_grant(rig.grant) is None
    key = kaggle_key.issue(rig.grant, None, reusable)
    data = rig.grant.read_bytes()
    record = Grant.model_validate_json(data)
    assert record.token_sha256 == hashlib.sha256(key.encode()).hexdigest()
    assert record.reusable is reusable
    assert record.expires_at == rig.now + 3600
    assert ("reusable" in json.loads(data)) is reusable
    assert key not in kaggle_key.describe(data)
    assert record.token_sha256 not in kaggle_key.describe(data)
    headers = {"Authorization": f"Bearer {key}"}
    assert rig.client.get(PREFLIGHT, headers=headers).status_code == 200
    assert rig.client.get("/status", headers=headers).status_code == 401
    assert (
        rig.client.put(SESSION, headers=headers, json=rig.report()).status_code == 201
    )
    new = kaggle_key.issue(rig.grant, data, reusable)
    assert new != key and rig.client.get(PREFLIGHT, headers=headers).status_code == 401
    assert rig.status() == "offline"
    with pytest.raises(OSError, match="changed"):
        kaggle_key.issue(rig.grant, data, reusable)
    with pytest.raises(OSError, match="changed"):
        kaggle_key.revoke(rig.grant, data)
    assert not list(rig.grant.parent.glob("*.tmp"))
    assert all(
        key.encode() not in path.read_bytes() and new.encode() not in path.read_bytes()
        for path in rig.grant.parent.iterdir()
    )
    updated = {"Authorization": f"Bearer {new}"}
    assert rig.client.get(PREFLIGHT, headers=updated).status_code == 200
    kaggle_key.revoke(rig.grant, rig.grant.read_bytes())
    assert rig.client.get(PREFLIGHT, headers=updated).status_code == 401
    assert rig.client.get("/status", headers=TEAM).json()["status"] == "ready"
