"""Exercise registration and admission without an external worker."""

import asyncio
import os
from collections.abc import AsyncIterator

import httpx
import pytest

from services.paddle.kaggle_slot import KaggleSlot
from tests.gateway import (
    BASE,
    IDENTITY,
    JOB,
    MODEL,
    NOTEBOOK,
    OWNER,
    PREFLIGHT,
    SESSION,
    STATUS,
    TEAM,
    TEAM_HASH,
    WORKER,
    Rig,
)


def test_default_closed_role_separation_and_local_compatibility(rig: Rig) -> None:
    c = rig.client
    assert rig.status() == "offline"
    assert c.get(PREFLIGHT, headers=NOTEBOOK).status_code == 401
    assert c.get(IDENTITY, headers=TEAM).status_code == 503
    rig.issue()
    for path in ("/status", "/identity", "/health", STATUS, IDENTITY):
        assert c.get(path, headers=NOTEBOOK).status_code == 401
    for path in ("/reservations", "/layout-parsing"):
        assert c.post(path, headers=NOTEBOOK).status_code == 401
    assert c.get(PREFLIGHT, headers=TEAM).status_code == 401
    assert c.put(SESSION, headers=TEAM, json=rig.report()).status_code == 401
    assert c.get("http://testserver" + PREFLIGHT, headers=NOTEBOOK).status_code == 400
    assert (
        c.get(
            PREFLIGHT, headers=[("Authorization", NOTEBOOK["Authorization"])] * 2
        ).status_code
        == 401
    )
    assert c.get("/identity", headers=TEAM).json() == {"models": [MODEL.model_dump()]}
    assert c.get("/status", headers=TEAM).json()["status"] == "ready"
    assert c.post(BASE + "/parse", headers=TEAM, content=b"%PDF").status_code == 404
    assert c.put(JOB + "/pages/0", headers=OWNER, content=b"bytes").status_code == 404


def test_worker_throttle_does_not_lock_out_local(rig: Rig) -> None:
    rig.issue()
    for _ in range(10):
        assert rig.client.get(PREFLIGHT, headers=TEAM).status_code == 401
    assert rig.client.get(PREFLIGHT, headers=NOTEBOOK).status_code == 429
    assert rig.client.get("/status", headers=TEAM).status_code == 200
    assert rig.status() == "offline"


@pytest.mark.parametrize("count", [1, 2])
def test_registration_requires_fresh_healthy_heartbeat(rig: Rig, count: int) -> None:
    c = rig.client
    (rig.root / "kaggle.waiting").touch()
    os.utime(rig.root / "kaggle.waiting", (rig.now, rig.now))
    assert rig.status() == "waiting"
    rig.issue()
    preflight = c.get(PREFLIGHT, headers=NOTEBOOK)
    assert preflight.json()["model"] == MODEL.model_dump()
    assert preflight.json()["gateway_instance"] == rig.slot.instance
    generation = rig.register(count)
    assert rig.status() == "unknown" and not (rig.root / "kaggle.waiting").exists()
    assert c.get(IDENTITY, headers=TEAM).status_code == 503
    retry = c.put(SESSION, headers=NOTEBOOK, json=rig.report(count))
    assert retry.status_code == 200 and retry.json()["generation"] == generation
    other = rig.report(count) | {"session_id": "f" * 32}
    assert (
        c.put(
            WORKER + "/sessions/" + "f" * 32, headers=NOTEBOOK, json=other
        ).status_code
        == 409
    )
    assert rig.pulse("e" * 32, free=count) == 409
    assert rig.pulse(generation, free=count) == 200 and rig.status() == "ready"
    identity = c.get(IDENTITY, headers=TEAM)
    assert identity.headers["X-Model-Digest"] == MODEL.digest
    assert identity.json() == {"models": [MODEL.model_dump()]}
    status = c.get(STATUS, headers=TEAM)
    assert status.json()["gpu_count"] == count and generation not in status.text
    assert rig.pulse(generation, 2, 0) == 200 and rig.status() == "busy"
    assert rig.pulse(generation, 3, count, False) == 200 and rig.status() == "unknown"
    assert rig.pulse(generation, 4, count) == 200 and rig.status() == "ready"
    assert rig.pulse(generation, 1, count) == 409
    assert rig.pulse(generation, 5, count + 1) == 422
    assert not rig.pipeline.loaded()


def test_registration_checks_full_identity_capacity_and_bounded_input(rig: Rig) -> None:
    rig.issue()
    c = rig.client
    device = {
        "slot": 0,
        "device_id": "gpu-0",
        "name": "T4",
        "loaded": True,
        "model_digest": MODEL.digest,
    }
    expected = MODEL.model_dump()
    invalid: tuple[dict[str, object], ...] = (
        {"protocol": 2},
        {"gateway_instance": "f" * 32},
        {"session_id": "e" * 32},
        {"use_chart_recognition": True},
        {"devices": []},
        {"devices": [device] * 3},
        {"devices": [device, device | {"slot": 1, "device_id": "GPU-0"}]},
        {"devices": [device | {"loaded": False}]},
        {"devices": [device | {"model_digest": "0" * 64}]},
        {"model": expected | {"runtime": "wrong"}},
        {"model": expected | {"preprocessing": "layout=false"}},
        {"model": {k: v for k, v in expected.items() if k != "quantization"}},
    )
    for update in invalid:
        reply = c.put(SESSION, headers=NOTEBOOK, json=rig.report() | update)
        assert reply.status_code in (409, 422)
    assert c.put(SESSION, headers=NOTEBOOK, json={"x": "z" * 17000}).status_code == 413
    assert (
        c.put(
            SESSION,
            headers=NOTEBOOK | {"content-type": "application/json"},
            content=b"{",
        ).status_code
        == 422
    )
    assert (
        c.put(
            SESSION, headers=NOTEBOOK | {"content-type": "text/plain"}, content=b"{}"
        ).status_code
        == 415
    )
    assert rig.status() == "offline"
    rig.register()


def test_duplicate_heartbeat_does_not_extend_lease(rig: Rig) -> None:
    rig.issue()
    generation = rig.register()
    assert rig.pulse(generation) == 200
    assert rig.client.put(JOB, headers=OWNER, json=rig.manifest()).status_code == 201
    rig.now += 44
    assert rig.pulse(generation) == 200 and rig.status() == "busy"
    rig.now += 1
    assert rig.status() == "unknown" and rig.slot.reservation is None
    assert rig.pulse(generation, 2) == 401
    assert (
        rig.client.put(SESSION, headers=NOTEBOOK, json=rig.report()).status_code == 401
    )
    assert rig.client.get("/status", headers=TEAM).json()["status"] == "ready"


def test_expiry_rotation_pause_and_logout(rig: Rig) -> None:
    c = rig.client
    for duration in (-1, 0, 3601):
        rig.issue(duration=duration)
        assert c.get(PREFLIGHT, headers=NOTEBOOK).status_code == 401
    rig.grant.write_text("invalid", encoding="ascii")
    assert c.get(PREFLIGHT, headers=NOTEBOOK).status_code == 401
    rig.issue(token="fixture-team")
    assert c.get(PREFLIGHT, headers=TEAM).status_code == 401
    rig.issue(duration=601)
    generation = rig.register()
    assert rig.pulse(generation) == 200 and rig.status() == "ready"
    rig.now += 2
    assert rig.status() == "paused"
    assert c.put(JOB, headers=OWNER, json=rig.manifest()).status_code == 409
    rig.now += 600
    assert rig.status() == "offline"
    assert rig.pulse(generation, 2) == 401
    rig.issue("new-secret")
    new = {"Authorization": "Bearer new-secret"}
    response = c.put(SESSION, headers=new, json=rig.report())
    assert response.status_code == 201
    assert (
        c.delete(SESSION, headers=new | {"X-OCR-Generation": generation}).status_code
        == 409
    )
    assert (
        c.delete(
            SESSION, headers=new | {"X-OCR-Generation": response.json()["generation"]}
        ).status_code
        == 204
    )
    assert rig.status() == "offline"
    assert c.get(PREFLIGHT, headers=new).status_code == 401
    assert KaggleSlot(rig.root).refresh(TEAM_HASH) is None


@pytest.mark.parametrize("lost", [False, True])
def test_reusable_key_switches_devices_without_reviving_old_worker(
    rig: Rig, lost: bool
) -> None:
    rig.issue(reusable=True)
    client = rig.client
    first = rig.register(1)
    assert rig.pulse(first, free=1) == 200
    assert client.put(JOB, headers=OWNER, json=rig.manifest()).status_code == 201
    second = "c" * 32
    endpoint = f"{WORKER}/sessions/{second}"
    report = rig.report(2) | {"session_id": second}
    assert client.put(endpoint, headers=NOTEBOOK, json=report).status_code == 409
    old = NOTEBOOK | {"X-OCR-Generation": first}
    rig.now += 44
    assert rig.status() == "busy"
    if lost:
        rig.now += 1
        assert rig.status() == "unknown"
    else:
        assert client.delete(SESSION, headers=old).status_code == 204
        assert rig.status() == "offline"
    assert client.get(JOB, headers=OWNER).json()["state"] == "interrupted"
    assert client.get(PREFLIGHT, headers=NOTEBOOK).status_code == 200
    assert client.put(SESSION, headers=NOTEBOOK, json=rig.report(1)).status_code == 409
    reply = client.put(endpoint, headers=NOTEBOOK, json=report)
    assert reply.status_code == 201
    generation = reply.json()["generation"]
    assert generation != first and reply.json()["gpu_count"] == 2
    assert reply.json()["remaining_seconds"] == 3600 - (45 if lost else 44)
    assert rig.status() == "unknown"
    pulse = {
        "generation": generation,
        "sequence": 1,
        "available_slots": 2,
        "healthy": True,
    }
    assert (
        client.put(endpoint + "/heartbeat", headers=NOTEBOOK, json=pulse).status_code
        == 200
    )
    assert rig.pulse(first, 2, free=1) == 409
    assert client.delete(SESSION, headers=old).status_code == 409
    assert rig.status() == "ready"
    assert client.put(JOB, headers=OWNER, json=rig.manifest()).status_code == 410
    assert not rig.pipeline.loaded()


def test_reusable_key_restart_expiry_and_rotation(rig: Rig) -> None:
    rig.issue(reusable=True)
    original = rig.register()
    restarted = KaggleSlot(rig.root)
    assert restarted.refresh(TEAM_HASH) is not None
    assert restarted.instance != rig.slot.instance
    assert rig.app.kaggle
    rig.app.kaggle.slot = restarted
    assert (
        rig.client.put(SESSION, headers=NOTEBOOK, json=rig.report()).status_code == 409
    )
    rig.slot = restarted
    assert rig.register() != original
    assert rig.pulse(original) == 409
    rig.issue("rotated", duration=650, reusable=True)
    assert rig.client.get(PREFLIGHT, headers=NOTEBOOK).status_code == 401
    assert rig.status() == "offline"
    rotated = {"Authorization": "Bearer rotated"}
    assert rig.client.get(PREFLIGHT, headers=rotated).status_code == 200
    rig.now += 650
    assert rig.client.get(PREFLIGHT, headers=rotated).status_code == 401
    assert KaggleSlot(rig.root).refresh(TEAM_HASH) is None


def test_revocation_during_registration(rig: Rig) -> None:
    rig.issue()
    request = httpx.Request("PUT", "https://testserver" + SESSION, json=rig.report())

    async def payload() -> AsyncIterator[bytes]:
        rig.grant.unlink()
        yield request.content

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=rig.app), base_url="https://testserver"
        ) as c:
            reply = await c.put(
                SESSION,
                headers=NOTEBOOK
                | {
                    "content-length": str(len(request.content)),
                    "content-type": "application/json",
                },
                content=payload(),
            )
            assert reply.status_code == 409

    asyncio.run(exercise())
    assert rig.status() == "offline"


def test_seven_contenders_and_independent_local_slot(rig: Rig) -> None:
    rig.issue()
    generation = rig.register()
    assert rig.pulse(generation) == 200

    async def race() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=rig.app), base_url="https://testserver"
        ) as c:
            local = await c.post("/reservations", headers=TEAM)
            assert local.status_code == 201
            assert (await c.get(STATUS, headers=TEAM)).json()["status"] == "ready"
            jobs = [BASE + "/jobs/" + f"{i:032x}" for i in range(7)]
            owners = [OWNER | {"X-OCR-Reservation": str(i) * 43} for i in range(7)]
            results = await asyncio.gather(
                *(
                    c.put(job, headers=owner, json=rig.manifest())
                    for job, owner in zip(jobs, owners, strict=True)
                )
            )
            codes = [r.status_code for r in results]
            assert codes.count(201) == 1 and codes.count(409) == 6
            i = codes.index(201)
            job, owner = jobs[i], owners[i]
            status = await c.get(STATUS, headers=TEAM)
            assert (
                status.json()["active_job"]
                and owner["X-OCR-Reservation"] not in status.text
            )
            assert (await c.delete(job, headers=OWNER)).status_code == 404
            assert (
                await c.put(
                    job,
                    headers=owner,
                    json=rig.manifest() | {"requested_indices": [10]},
                )
            ).status_code == 409
            (rig.root / "kaggle.paused").touch()
            rig.now += 10
            retry = await c.put(job, headers=owner, json=rig.manifest())
            assert retry.status_code == 200 and retry.json()["remaining_seconds"] == 590
            assert (await c.get(STATUS, headers=TEAM)).json()["status"] == "paused"
            assert (await c.get("/status", headers=TEAM)).json()["status"] == "busy"
            assert (await c.delete(job, headers=owner)).status_code == 204
            assert (await c.delete(job, headers=owner)).status_code == 204
            assert (
                await c.put(job, headers=owner, json=rig.manifest())
            ).status_code == 410
            assert (await c.get("/status", headers=TEAM)).json()["active_job"]
            release = await c.delete(
                "/reservations/current",
                headers=TEAM
                | {"X-OCR-Reservation": local.headers["X-OCR-Reservation"]},
            )
            assert release.status_code == 204
            assert (await c.get("/status", headers=TEAM)).json()["status"] == "ready"

    asyncio.run(race())
    (rig.root / "kaggle.paused").unlink()
    (rig.root / "paused").touch()
    assert rig.status() == "ready"
    assert rig.client.get("/status", headers=TEAM).json()["status"] == "paused"


def test_deadline_and_invalid_indices(rig: Rig) -> None:
    rig.issue()
    generation = rig.register()
    assert rig.pulse(generation) == 200
    c = rig.client
    for indices in ([], [0, 0], [-1], [0, 15]):
        assert (
            c.put(
                JOB, headers=OWNER, json=rig.manifest() | {"requested_indices": indices}
            ).status_code
            == 422
        )
    for timeout in ("nan", "-3", "inf", "0"):
        assert (
            c.put(
                JOB,
                headers=OWNER | {"X-Request-Timeout-Seconds": timeout},
                json=rig.manifest(),
            ).status_code
            == 422
        )
    result = c.put(
        JOB, headers=OWNER | {"X-Request-Timeout-Seconds": "1200"}, json=rig.manifest()
    )
    assert result.status_code == 201 and result.json()["remaining_seconds"] == 600
    for i in range(40):
        rig.now += 15
        assert rig.pulse(generation, i + 2) == 200
    assert (
        rig.status() == "ready"
        and c.put(JOB, headers=OWNER, json=rig.manifest()).status_code == 410
    )
