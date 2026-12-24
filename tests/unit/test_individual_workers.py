"""Offline operator, bootstrap, registration and revocation contracts."""

import asyncio
import json
import sys
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from scripts import kaggle_key
from services.paddle import worker_keys
from services.paddle.kaggle import notebook, transport
from services.paddle.kaggle.coordinator import Coordinator, exchange, preflight
from services.paddle.kaggle_slot import KaggleSlot
from services.paddle.worker_keys import KEY_SECONDS, issue_key, list_keys, revoke_key
from tests.gateway import (
    JOB,
    NOTEBOOK,
    OWNER,
    PREFLIGHT,
    PULSE,
    SESSION,
    STATUS,
    TEAM,
    WORKER,
    Rig,
)
from tests.unit.test_kaggle_worker import FakeGPU, _submit, _wait

EXCHANGE = WORKER + "/exchange"


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": "Bearer " + token}


@pytest.fixture
def host(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> Rig:
    monkeypatch.setattr(worker_keys, "time", lambda: rig.now)
    monkeypatch.setattr(kaggle_key, "time", lambda: rig.now)
    return rig


def mint(host: Rig, key: str) -> str:
    reply = host.client.post(EXCHANGE, headers=bearer(key))
    assert reply.status_code == 200 and reply.headers["cache-control"] == "no-store"
    return transport.Exchanged.model_validate_json(reply.content).session_token


def test_individual_registry_and_role_boundaries(host: Rig) -> None:
    client = host.client
    host.issue()
    owner, key = issue_key(host.root, "Alice")
    assert owner.expires_at - owner.issued_at == 90 * 86400
    assert list_keys(host.root) == [owner]
    assert key not in repr(owner) and owner.verifier not in repr(owner)
    for name in ("", " ALICE ", "a\nb", "x" * 49):
        with pytest.raises(ValueError):
            issue_key(host.root, name)
    for invalid in (
        TEAM,
        NOTEBOOK,
        bearer(key[:-1] + ("b" if key[-1] == "a" else "a")),
    ):
        assert client.post(EXCHANGE, headers=invalid).status_code == 401
    auth = bearer(key)
    assert client.get(PREFLIGHT, headers=auth).status_code == 401
    assert client.get("/status", headers=auth).status_code == 401
    assert client.put(SESSION, headers=auth, json=host.report()).status_code == 401
    check = client.get(EXCHANGE, headers=auth)
    assert check.status_code == 200 and "session_token" not in check.json()
    assert host.status() == "offline" and host.slot.session is None
    first = mint(host, key)
    second = mint(host, key)
    assert first != second
    assert client.get(PREFLIGHT, headers=bearer(first)).status_code == 401
    assert client.post(EXCHANGE, headers=bearer(second)).status_code == 401
    assert client.get(STATUS, headers=bearer(second)).status_code == 401
    assert (
        client.get(PREFLIGHT, headers=bearer(second)).json()["expires_at"]
        == host.now + 3600
    )
    assert client.get(EXCHANGE, headers=auth).status_code == 200
    assert (
        client.put(SESSION, headers=bearer(second), json=host.report()).status_code
        == 201
    )
    assert client.get(PREFLIGHT, headers=NOTEBOOK).status_code == 401
    assert not (host.root / "auth/kaggle-used.sha256").exists()
    for path in host.root.rglob("*"):
        if path.is_file():
            contents = path.read_bytes()
            assert all(value.encode() not in contents for value in (key, first, second))
    assert owner.name not in client.get(STATUS, headers=TEAM).text


def test_two_operators_one_slot_and_isolated_revocation(host: Rig) -> None:
    client = host.client
    alice, key = issue_key(host.root, "Alice")
    bob, other = issue_key(host.root, "Bob")
    active = bearer(mint(host, key))
    pending = bearer(mint(host, other))
    reg = client.put(SESSION, headers=active, json=host.report())
    assert reg.status_code == 201
    generation = reg.json()["generation"]
    assert client.put(SESSION, headers=pending, json=host.report()).status_code == 409
    assert client.post(EXCHANGE, headers=bearer(other)).status_code == 409
    assert (
        client.delete(
            SESSION, headers=pending | {"X-OCR-Generation": generation}
        ).status_code
        == 401
    )
    pulse = dict(generation=generation, sequence=1, available_slots=2, healthy=True)
    assert client.put(PULSE, headers=active, json=pulse).status_code == 200
    assert host.status() == "ready"
    rows = kaggle_key.worker_rows(host.root)
    assert rows[0][:3] == (alice, "Ready", "2") and rows[1][1] == "Offline"
    assert client.put(JOB, headers=OWNER, json=host.manifest()).status_code == 201
    assert kaggle_key.worker_rows(host.root)[0][1] == "Busy"
    revoke_key(host.root, bob)
    assert host.status() == "busy"
    assert client.get(PREFLIGHT, headers=pending).status_code == 401
    rotated, replacement = issue_key(host.root, "Alice", alice)
    assert rotated.worker_id == alice.worker_id
    assert client.get(PREFLIGHT, headers=active).status_code == 401
    assert client.get(JOB, headers=OWNER).json()["state"] == "interrupted"
    assert client.post(EXCHANGE, headers=bearer(key)).status_code == 401
    assert host.status() == "offline"
    assert not (host.root / "kaggle-worker-status.json").exists()
    with pytest.raises(OSError):
        revoke_key(host.root, alice)
    new = bearer(mint(host, replacement))
    assert client.put(SESSION, headers=new, json=host.report(1)).status_code == 201
    revoke_key(host.root, rotated)
    assert client.get(PREFLIGHT, headers=new).status_code == 401
    assert host.status() == "offline" and not host.pipeline.loaded()


def test_expiry_stale_heartbeat_and_restart(host: Rig) -> None:
    _, key = issue_key(host.root, "Alice")
    client = host.client
    initial = bearer(mint(host, key))
    assert client.put(SESSION, headers=initial, json=host.report()).status_code == 201
    host.now += 45
    assert host.status() == "unknown"
    assert client.get(PREFLIGHT, headers=initial).status_code == 401
    restarted = bearer(mint(host, key))
    assert host.app.kaggle
    host.app.kaggle.slot = host.slot = KaggleSlot(host.root)
    assert client.get(PREFLIGHT, headers=restarted).status_code == 401
    pending = bearer(mint(host, key))
    host.now += 3600
    assert client.get(PREFLIGHT, headers=pending).status_code == 401
    host.now += KEY_SECONDS - 3645 - 620
    short = bearer(mint(host, key))
    assert client.get(PREFLIGHT, headers=short).json()["expires_at"] == host.now + 620
    host.now += 20
    assert client.post(EXCHANGE, headers=bearer(key)).status_code == 409
    assert client.put(SESSION, headers=short, json=host.report()).status_code == 409
    host.now += 600
    assert client.post(EXCHANGE, headers=bearer(key)).status_code == 401
    assert client.get(PREFLIGHT, headers=short).status_code == 401


def test_revoked_while_registering(host: Rig) -> None:
    record, key = issue_key(host.root, "Worker")
    auth = bearer(mint(host, key))
    content = httpx.Request(
        "PUT", "https://testserver" + SESSION, json=host.report()
    ).content

    async def work() -> None:
        async def payload() -> AsyncIterator[bytes]:
            revoke_key(host.root, record)
            yield content

        async with httpx.AsyncClient(
            base_url="https://testserver", transport=httpx.ASGITransport(app=host.app)
        ) as client:
            reply = await client.put(
                SESSION,
                headers=auth
                | {
                    "content-type": "application/json",
                    "content-length": str(len(content)),
                },
                content=payload(),
            )
            assert reply.status_code == 409

    asyncio.run(work())
    assert host.status() == "offline"


def test_run_all_uses_secret_only_via_stdin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "auto.ipynb"
    notebook.build(dest, run_all=True)
    cells = json.loads(dest.read_bytes())["cells"]
    code = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    assert "START_WORKER = True" in code[0]
    assert "EVOMIND_KAGGLE_SESSION" not in dest.read_text(encoding="utf-8")
    key = "evwk_" + "a" * 32 + "_" + "b" * 43
    secret = MagicMock(return_value=key)
    monkeypatch.setitem(
        sys.modules,
        "kaggle_secrets",
        SimpleNamespace(UserSecretsClient=lambda: SimpleNamespace(get_secret=secret)),
    )
    process = MagicMock()
    child = process.Popen.return_value.__enter__.return_value
    child.returncode = 0
    scope: dict[str, object] = {}
    exec(code[0], scope)
    payload = (tmp_path / notebook.ASSET).read_bytes()
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *args, **kwargs: BytesIO(payload)
    )
    monkeypatch.setattr("tempfile.mkdtemp", lambda **kwargs: str(tmp_path))
    exec(code[1], scope)
    worker = scope["worker"]
    assert isinstance(worker, dict) and worker["root"] == tmp_path
    worker["install"] = MagicMock()
    worker["run_worker"].__globals__["subprocess"] = process
    for cell in code[2:]:
        exec(cell, scope)
    process.run.assert_called_once()
    assert process.run.call_args.args[0][-1] == "services.paddle.kaggle.checkpoints"
    secret.assert_called_once_with("EVOMIND_KAGGLE_WORKER_KEY")
    child.communicate.assert_called_once_with(input=key.encode())
    assert process.Popen.call_args.args[0][-3:] == ["run", "--gpus", "1"]
    assert key not in str(process.Popen.call_args)
    assert key not in dest.read_text(encoding="utf-8")
    assert "credential" not in scope
    scope["GPU_COUNT"] = 2
    exec(code[-1], scope)
    assert process.Popen.call_args.args[0][-3:] == ["run", "--gpus", "2"]
    assert secret.call_count == 2
    process.run.assert_called_once()


def test_worker_reconnects_and_delivers_pages(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    _, key = issue_key(rig.root, "Worker")
    certificate = notebook.ROOT / "certs/kitsura-ocr.crt"

    async def work() -> None:
        async with transport.client(certificate, key, exchange_only=True) as private:
            with pytest.raises(ValueError, match="destination"):
                await private.get(PREFLIGHT)
        async with httpx.AsyncClient(
            base_url="https://testserver", transport=httpx.ASGITransport(app=rig.app)
        ) as client:
            for count in (1, 2):
                client.headers.update(bearer(key))
                info = await preflight(client, worker_key=True)
                grant = await exchange(client)
                assert grant.gateway_instance == info.gateway_instance
                assert grant.session_token not in repr(grant)
                assert grant.session_token not in grant.model_dump_json()
                client.headers.update(bearer(grant.session_token))
                devices = [FakeGPU(index) for index in range(count)]
                manager = Coordinator(client, list(devices))
                task = asyncio.create_task(manager.run(grant))
                try:
                    await _wait(lambda: rig.slot.status().accepting_jobs or task.done())
                    if task.done():
                        await task
                    assert rig.slot.status().gpu_count == count
                    if count == 2:
                        await _submit(client, rig, 2)
                        async with asyncio.timeout(5):
                            while True:
                                snapshot = (await client.get(JOB, headers=OWNER)).json()
                                if len(snapshot["available_result_indices"]) == 2:
                                    break
                                await asyncio.sleep(0.01)
                        for index in (0, 1):
                            path = f"{JOB}/pages/{index}"
                            result = (
                                await client.get(path + "/result", headers=OWNER)
                            ).json()
                            assert result["page_index"] == index
                            reply = await client.put(
                                path + "/ack",
                                headers=OWNER,
                                json={"result_sha256": result["result_sha256"]},
                            )
                            assert reply.status_code == 204
                        assert (
                            await client.put(JOB + "/complete", headers=OWNER)
                        ).status_code == 200
                        assert (
                            rig.slot.session is not None and not rig.pipeline.loaded()
                        )
                        manager.changed.set()
                        await _wait(lambda: rig.slot.status().accepting_jobs)
                        next_job = JOB[:-1] + "d"
                        another = await client.put(
                            next_job, headers=OWNER, json=rig.manifest()
                        )
                        assert another.status_code == 201
                        assert (
                            await client.delete(next_job, headers=OWNER)
                        ).status_code == 204
                finally:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                assert rig.slot.session is None
                assert (await client.get(PREFLIGHT)).status_code == 401
                assert grant.expires_at > time.time()

    try:
        asyncio.run(work())
    finally:
        rig.pipeline.close()
