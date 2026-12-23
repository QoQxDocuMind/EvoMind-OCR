"""Local FIFO admission, independent of Kaggle and model execution."""

import asyncio

import httpx
import pytest

from services.paddle.https_service import QUEUE, RESERVATION, TICKET
from tests.gateway import JOB, OWNER, TEAM, Rig

JOIN = TEAM | {QUEUE: "fifo-v1"}
POLL = "/reservations/queue"
RELEASE = "/reservations/current"


def test_seven_simultaneous_documents_and_no_barging(rig: Rig) -> None:
    async def race() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(rig.app), base_url="https://testserver"
        ) as c:
            claims = await asyncio.gather(
                *(c.post("/reservations", headers=JOIN) for _ in range(7))
            )
            assert [r.status_code for r in claims] == [201] + [202] * 6
            tickets = [r.headers[TICKET] for r in claims[1:]]
            assert len(set(tickets)) == 6
            assert [r.json()["position"] for r in claims[1:]] == list(range(1, 7))
            assert all(
                RESERVATION not in r.headers
                and r.headers["cache-control"] == "no-store"
                for r in claims[1:]
            )
            assert (await c.post("/reservations", headers=JOIN)).status_code == 429
            status = await c.get("/status", headers=TEAM)
            assert status.headers["X-OCR-Queue-Depth"] == "6"
            assert not any(
                t in status.text or t in str(status.headers) for t in tickets
            )
            assert (await c.put(POLL, headers={TICKET: tickets[0]})).status_code == 401
            assert (
                await c.put(POLL, headers=TEAM | {TICKET: "x" * 43})
            ).status_code == 409
            assert (
                await c.post(
                    "/layout-parsing", headers=TEAM | {RESERVATION: tickets[0]}
                )
            ).status_code == 409
            handle = claims[0].headers[RESERVATION]
            for index, ticket in enumerate(tickets):
                h = TEAM | {TICKET: ticket}
                assert (await c.put(POLL, headers=h)).status_code == 202
                assert (
                    await c.delete(RELEASE, headers=TEAM | {RESERVATION: handle})
                ).status_code == 204
                assert (await c.post("/reservations", headers=TEAM)).status_code == 409
                assert (
                    await c.post("/layout-parsing", headers=TEAM, content=b"bad")
                ).status_code == 503
                if index < 5:
                    later = await c.put(
                        POLL, headers=TEAM | {TICKET: tickets[index + 1]}
                    )
                    assert later.status_code == 202 and later.json()["position"] == 2
                granted = await c.put(POLL, headers=h)
                assert granted.status_code == 201
                handle = granted.headers[RESERVATION]
                assert handle == ticket
            assert (
                await c.delete(RELEASE, headers=TEAM | {RESERVATION: handle})
            ).status_code == 204
            assert (await c.get("/status", headers=TEAM)).json()["status"] == "ready"

    asyncio.run(race())


def test_pause_cancellation_expiry_and_replayed_promotion(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = rig.client
    now = 0.0
    monkeypatch.setattr("services.paddle.https_service.monotonic", lambda: now)
    owner = c.post(
        "/reservations", headers=JOIN | {"X-Request-Timeout-Seconds": "40"}
    ).headers[RESERVATION]
    abandoned, cancelled, kept = [
        TEAM | {TICKET: c.post("/reservations", headers=JOIN).headers[TICKET]}
        for _ in range(3)
    ]
    assert c.delete(POLL, headers=cancelled).status_code == 204
    assert c.put(POLL, headers=cancelled).status_code == 409
    pause = rig.root / "paused"
    pause.touch()
    assert c.post("/reservations", headers=JOIN).status_code == 409
    now = 20
    assert c.put(POLL, headers=kept).json() == {"position": 2, "paused": True}
    now = 41
    assert c.put(POLL, headers=abandoned).status_code == 409
    assert c.put(POLL, headers=kept).json() == {"position": 1, "paused": True}
    assert c.delete(RELEASE, headers=TEAM | {RESERVATION: owner}).status_code == 409
    pause.unlink()
    assert c.put(POLL, headers=kept).json()["remaining_seconds"] == 600
    now += 100
    assert c.put(POLL, headers=kept).json()["remaining_seconds"] == 500
    now += 500
    assert c.put(POLL, headers=kept).status_code == 409
    assert c.get("/status", headers=TEAM).json()["status"] == "ready"


def test_kaggle_and_in_flight_local_page(rig: Rig) -> None:
    c = rig.client
    owner = c.post("/reservations", headers=JOIN).headers[RESERVATION]
    queued = TEAM | {TICKET: c.post("/reservations", headers=JOIN).headers[TICKET]}
    rig.issue()
    assert rig.pulse(rig.register()) == 200
    assert c.put(JOB, headers=OWNER, json=rig.manifest()).status_code == 201
    assert rig.status() == "busy"
    rig.app.busy = True
    assert c.delete(RELEASE, headers=TEAM | {RESERVATION: owner}).status_code == 204
    assert c.put(POLL, headers=queued).status_code == 202
    rig.app.busy = False
    assert c.put(POLL, headers=queued).status_code == 201
    assert rig.status() == "busy"
