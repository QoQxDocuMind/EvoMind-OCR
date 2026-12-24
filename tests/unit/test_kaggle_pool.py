"""Exercise concurrent documents through the real in-process HTTPS application."""

import asyncio

import httpx
import pytest

from services.paddle import worker_keys
from services.paddle.worker_keys import issue_key, revoke_key
from tests.gateway import BASE, JOB, OWNER, STATUS, TEAM, WORKER, Rig
from tests.pages import PNG, _headers, _png, _result, _sha
from tests.unit.test_individual_workers import EXCHANGE, bearer, mint
from tests.unit.test_kaggle_pages import _metadata


@pytest.fixture
def pool(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> Rig:
    monkeypatch.setattr(worker_keys, "time", lambda: rig.now)
    return rig


def _session(number: int) -> str:
    return WORKER + f"/sessions/{number:032x}"


def _connect(rig: Rig, number: int, key: str, preview: int = 1) -> dict[str, str]:
    auth = bearer(mint(rig, key))
    sid = f"{number:032x}"
    report = rig.report(1) | {"session_id": sid, "preview_version": preview}
    reply = rig.client.put(_session(number), headers=auth, json=report)
    assert reply.status_code == 201
    generation = reply.json()["generation"]
    assert (
        rig.client.put(_session(number), headers=auth, json=report).status_code == 200
    )
    pulse = dict(generation=generation, sequence=1, available_slots=1, healthy=True)
    assert (
        rig.client.put(
            _session(number) + "/heartbeat", headers=auth, json=pulse
        ).status_code
        == 200
    )
    return auth | {"X-OCR-Generation": generation, "X-OCR-Session": sid}


def _capacity(rig: Rig, available: int, connected: int) -> None:
    response = rig.client.get(STATUS, headers=TEAM)
    assert response.headers["X-Kaggle-Capacity"] == "6"
    assert int(response.headers["X-Kaggle-Connected"]) == connected
    assert int(response.headers["X-Kaggle-Available"]) == available
    assert response.json()["accepting_jobs"] == bool(available)
    assert "operator-" not in response.text
    assert "X-OCR-Queue" not in response.headers


def test_six_sessions_race_seven_documents_without_queue(pool: Rig) -> None:
    client = pool.client
    keys = [issue_key(pool.root, f"operator-{number}")[1] for number in range(7)]
    pending = bearer(mint(pool, keys[-1]))
    workers = [_connect(pool, number, keys[number]) for number in range(6)]
    _capacity(pool, 6, 6)
    extra = pool.report(1) | {"session_id": f"{6:032x}"}
    assert client.put(_session(6), headers=pending, json=extra).status_code == 409
    assert client.post(EXCHANGE, headers=bearer(keys[-1])).status_code == 409
    jobs = [BASE + f"/jobs/{number:032x}" for number in range(7)]
    owners = [OWNER | {"X-OCR-Reservation": str(number) * 43} for number in range(7)]

    async def race() -> list[int]:
        async with httpx.AsyncClient(
            base_url="https://testserver", transport=httpx.ASGITransport(app=pool.app)
        ) as api:
            results = await asyncio.gather(
                *(
                    api.put(job, headers=owner, json=pool.manifest())
                    for job, owner in zip(jobs, owners, strict=True)
                )
            )
            return [reply.status_code for reply in results]

    assert client.post("/reservations", headers=TEAM).status_code == 201
    codes = asyncio.run(race())
    assert sorted(codes) == [201] * 6 + [409]
    _capacity(pool, 0, 6)
    assert pool.status() == "busy"
    snapshot = pool.worker_status()
    assert len(snapshot) == 6
    assert all(row["status"] == "busy" for row in snapshot.values())
    winner, loser = codes.index(201), codes.index(409)
    assert (
        client.put(
            jobs[winner], headers=owners[winner], json=pool.manifest()
        ).status_code
        == 200
    )
    assert client.delete(jobs[winner], headers=owners[loser]).status_code == 404
    assert client.delete(jobs[winner], headers=owners[winner]).status_code == 204
    _capacity(pool, 1, 6)
    assert client.get(jobs[loser], headers=owners[loser]).status_code == 404
    assert (
        client.put(jobs[loser], headers=owners[loser], json=pool.manifest()).status_code
        == 201
    )
    assert client.get("/status", headers=TEAM).json()["active_job"]
    assert client.delete(_session(0), headers=workers[0]).status_code == 204
    _capacity(pool, 0, 5)
    _connect(pool, 6, keys[-1])
    _capacity(pool, 1, 6)


def test_idle_workers_rotate_after_each_document(pool: Rig) -> None:
    alice, first = issue_key(pool.root, "Alice")
    bob, second = issue_key(pool.root, "Bob")
    _connect(pool, 1, first)
    _connect(pool, 2, second)
    for number in range(4):
        job = BASE + f"/jobs/{number:032x}"
        response = pool.client.put(job, headers=OWNER, json=pool.manifest())
        assert response.status_code == 201
        snapshot = pool.worker_status()
        busy, ready = (alice, bob) if number % 2 == 0 else (bob, alice)
        assert snapshot[busy.worker_id]["status"] == "busy"
        assert snapshot[ready.worker_id]["status"] == "ready"
        assert pool.client.delete(job, headers=OWNER).status_code == 204
        _capacity(pool, 2, 2)


def test_worker_isolation_replay_and_revocation(pool: Rig) -> None:
    alice, key = issue_key(pool.root, "Alice")
    _, other = issue_key(pool.root, "Bob")
    first = _connect(pool, 1, key)
    second = _connect(pool, 2, other)
    client = pool.client
    manifest = pool.manifest() | {"requested_indices": [13]}
    another = JOB[:-1] + "c"
    alternate = OWNER | {"X-OCR-Reservation": "y" * 43}
    assert client.put(JOB, headers=OWNER, json=manifest).status_code == 201
    assert client.put(JOB, headers=OWNER, json=manifest).status_code == 200
    assert client.put(JOB, headers=alternate, json=manifest).status_code == 409
    _capacity(pool, 1, 2)
    assert client.put(another, headers=alternate, json=manifest).status_code == 201
    page = "/pages/13"
    black = _png("black")
    assert client.put(JOB + page, headers=_headers(), content=PNG).status_code == 201
    assert (
        client.put(
            another + page, headers=_headers(black) | alternate, content=black
        ).status_code
        == 201
    )
    claim = WORKER + "/claims/" + "d" * 32
    assert (
        client.put(claim, headers=first, json={"slot": 0}).json()["job_id"]
        == JOB.split("/")[-1]
    )
    assert client.get(claim + "/input", headers=second).status_code == 404
    forged = first | {"Authorization": second["Authorization"]}
    assert client.get(claim + "/input", headers=forged).status_code == 409
    assert (
        client.put(claim, headers=second, json={"slot": 0}).json()["job_id"]
        == another.split("/")[-1]
    )
    assert client.get(claim + "/input", headers=second).content == black
    assert client.get(claim + "/input", headers=first).content == PNG
    revoke_key(pool.root, alice)
    assert client.get(claim + "/input", headers=first).status_code == 401
    assert client.get(JOB, headers=OWNER).json()["state"] == "interrupted"
    _capacity(pool, 0, 1)
    data = _result()
    metadata = _metadata(second, data) | {"X-PNG-SHA256": _sha(black)}
    assert (
        client.put(claim + "/result", headers=metadata, content=data).status_code == 204
    )
    assert client.get(another + page + "/result", headers=OWNER).status_code == 404
    assert client.get(another + page + "/result", headers=alternate).status_code == 200
    assert (
        client.put(
            another + page + "/ack",
            headers=alternate,
            json={"result_sha256": _sha(data)},
        ).status_code
        == 204
    )
    assert client.put(another + "/complete", headers=alternate).status_code == 200
    _capacity(pool, 1, 1)
    assert client.put(JOB, headers=OWNER, json=manifest).status_code == 410


def test_preview_routing_pause_and_independent_heartbeat_expiry(pool: Rig) -> None:
    client = pool.client
    basic, first_key = issue_key(pool.root, "First")
    preview, second_key = issue_key(pool.root, "Second")
    _connect(pool, 1, first_key, preview=0)
    pool.now += 15
    second = _connect(pool, 2, second_key)
    manifest = pool.manifest() | {"ocr_settings": pool.app.defaults.model_dump()}
    assert client.get("/capabilities", headers=TEAM).json()["kaggle"][
        "preview_defaults"
    ]
    assert client.put(JOB, headers=OWNER, json=manifest).status_code == 201
    snapshot = pool.worker_status()
    assert snapshot[basic.worker_id]["status"] == "ready"
    assert snapshot[preview.worker_id]["status"] == "busy"
    pause = pool.root / "kaggle.paused"
    pause.touch()
    assert pool.status() == "paused"
    _capacity(pool, 0, 2)
    pause.unlink()
    pool.now += 30
    _capacity(pool, 0, 1)
    assert client.get(JOB, headers=OWNER).json()["state"] == "active"
    pool.now += 15
    _capacity(pool, 0, 0)
    assert client.get(JOB, headers=OWNER).json()["state"] == "interrupted"
    assert client.delete(_session(2), headers=second).status_code == 401
    assert client.get("/status", headers=TEAM).json()["status"] == "ready"
