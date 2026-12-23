"""Gateway contract tests with simulated notebook requests and genuine PNG bytes."""

import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest

from services.paddle.kaggle_payloads import encode_page
from tests.gateway import (
    JOB,
    MODEL,
    NOTEBOOK,
    OWNER,
    PULSE,
    SESSION,
    STATUS,
    TEAM,
    WORKER,
    Rig,
)
from tests.pages import PNG, _headers, _png, _result, _sha

OTHER = OWNER | {"X-OCR-Reservation": "y" * 43}
NEXT = JOB[:-1] + "c"
CLAIMS = WORKER + "/claims/"
FIRST = CLAIMS + "1" * 32
SECOND = CLAIMS + "2" * 32
THIRD = CLAIMS + "3" * 32


def _page(index: int, job: str = JOB) -> str:
    return f"{job}/pages/{index}"


def _metadata(worker: dict[str, str], data: bytes, slot: int = 0) -> dict[str, str]:
    return worker | {
        "Content-Type": "application/json",
        "X-Model-Digest": MODEL.digest,
        "X-PNG-SHA256": _sha(PNG),
        "X-Result-SHA256": _sha(data),
        "X-Inference-Ms": "130",
        "X-GPU-Slot": str(slot),
    }


def _start(
    r: Rig, count: int = 2, indices: tuple[int, ...] = (13, 14), timeout: int = 600
) -> dict[str, str]:
    r.issue()
    gen = r.register(count)
    assert r.pulse(gen, free=count) == 200
    response = r.client.put(
        JOB,
        headers=OWNER | {"X-Request-Timeout-Seconds": str(timeout)},
        json=r.manifest() | {"requested_indices": indices},
    )
    assert response.status_code == 201
    assert response.json()["upload_credits"] == min(count, len(indices))
    return NOTEBOOK | {"X-OCR-Generation": gen, "X-OCR-Session": SESSION.split("/")[-1]}


def _upload(r: Rig, index: int, job: str = JOB) -> None:
    assert (
        r.client.put(_page(index, job), headers=_headers(), content=PNG).status_code
        == 201
    )


def _claim(
    r: Rig, worker: dict[str, str], claim: str, index: int, slot: int = 0
) -> None:
    reply = r.client.put(claim, headers=worker, json={"slot": slot})
    assert reply.status_code == 200 and reply.json()["page_index"] == index
    assert reply.json()["png_sha256"] == _sha(PNG)
    assert r.client.get(claim + "/input", headers=worker).content == PNG


def _deliver(
    r: Rig, worker: dict[str, str], claim: str, index: int, slot: int = 0
) -> bytes:
    data = _result(str(index))
    for _ in range(2):
        assert (
            r.client.put(
                claim + "/result", headers=_metadata(worker, data, slot), content=data
            ).status_code
            == 204
        )
    return data


def test_preview_fences_settings_and_preserves_retired_result(rig: Rig) -> None:
    rig.issue()
    c = rig.client
    reg = c.put(SESSION, headers=NOTEBOOK, json=rig.report() | {"preview_version": 1})
    generation = reg.json()["generation"]
    assert rig.pulse(generation) == 200
    worker = NOTEBOOK | {
        "X-OCR-Generation": generation,
        "X-OCR-Session": SESSION.split("/")[-1],
    }
    selected = rig.app.defaults.model_copy(
        update={"use_layout_deform": True, "layout_threshold": 0.4}
    )
    manifest = rig.manifest() | {"ocr_settings": selected.model_dump()}
    for wrong in (
        None,
        {"layout_threshold": 0.4},
        selected.model_dump() | {"max_pixels": 2000000},
    ):
        assert (
            c.put(
                JOB, headers=OWNER, json=manifest | {"ocr_settings": wrong}
            ).status_code
            == 422
        )
    assert c.put(JOB, headers=OWNER, json=manifest).status_code == 201
    assert c.put(JOB, headers=OWNER, json=manifest).status_code == 200
    assert c.put(JOB, headers=OWNER, json=rig.manifest()).status_code == 409
    assert (
        c.put(
            JOB,
            headers=OWNER,
            json=manifest | {"ocr_settings": rig.app.defaults.model_dump()},
        ).status_code
        == 409
    )
    _upload(rig, 13)
    _claim(rig, worker, FIRST, 13)
    assert (
        c.put(FIRST, headers=worker, json={"slot": 0}).json()["ocr_settings"]
        == selected.model_dump()
    )
    result_url = FIRST + "/result"
    data = _result(
        model_settings={
            "use_layout_detection": True,
            "use_layout_deform": True,
            "merge_layout_blocks": False,
        }
    )
    meta = _metadata(worker, data)
    assert c.put(result_url, headers=meta, content=data).status_code == 409
    wrong_header = {"X-OCR-Preview-Settings": rig.app.defaults.model_dump_json()}
    assert (
        c.put(result_url, headers=meta | wrong_header, content=data).status_code == 409
    )
    correct = {"X-OCR-Preview-Settings": selected.model_dump_json()}
    assert (
        c.put(
            result_url,
            headers=_metadata(worker, _result()) | correct,
            content=_result(),
        ).status_code
        == 422
    )
    for _ in range(2):
        assert (
            c.put(result_url, headers=meta | correct, content=data).status_code == 204
        )
    saved = c.get(_page(13) + "/result", headers=OWNER)
    assert saved.json()["ocr_settings"] == selected.model_dump()
    assert c.get(_page(13) + "/result", headers=OTHER).status_code == 404
    assert c.delete(JOB, headers=OWNER).status_code == 204
    assert c.get(_page(13) + "/result", headers=OWNER).content == saved.content
    _collect(rig, 13, data)


def _collect(r: Rig, index: int, data: bytes) -> None:
    page = _page(index)
    result = r.client.get(page + "/result", headers=OWNER)
    assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
    assert r.client.get(page + "/result", headers=OWNER).content == result.content
    body = result.json()
    assert body["page_index"] == index and body["job_id"] == JOB.split("/")[-1]
    assert body["png_sha256"] == _sha(PNG) and body["model_digest"] == MODEL.digest
    assert encode_page(body["page"]) == data and body["result_sha256"] == _sha(data)
    for _ in range(2):
        assert (
            r.client.put(
                page + "/ack", headers=OWNER, json={"result_sha256": _sha(data)}
            ).status_code
            == 204
        )
    assert r.client.get(page + "/result", headers=OWNER).status_code in (409, 410)


def test_out_of_order_delivery_and_lost_replies(rig: Rig) -> None:
    c = rig.client
    w = _start(rig, indices=(0, 2, 5))
    assert c.put(FIRST, headers=w, json={"slot": 0}).status_code == 204
    _upload(rig, 0)
    _upload(rig, 2)
    assert c.put(_page(0), headers=_headers(), content=PNG).status_code == 200
    assert c.put(_page(5), headers=_headers(), content=PNG).status_code == 429
    for _ in range(2):
        _claim(rig, w, FIRST, 0)
    assert c.put(SECOND, headers=w, json={"slot": 0}).status_code == 409
    assert c.put(FIRST, headers=w, json={"slot": 1}).status_code == 409
    _claim(rig, w, SECOND, 2, 1)
    (rig.root / "kaggle.paused").touch()
    assert rig.status() == "paused"
    data = _deliver(rig, w, SECOND, 2, 1)
    snap = c.get(JOB, headers=OWNER).json()
    assert snap["in_flight_indices"] == [0] and snap["available_result_indices"] == [2]
    assert snap["upload_credits"] == 0
    assert c.put(JOB + "/complete", headers=OWNER).status_code == 409
    assert (
        c.put(
            _page(2) + "/ack", headers=OWNER, json={"result_sha256": "a" * 64}
        ).status_code
        == 409
    )
    _collect(rig, 2, data)
    assert c.get(JOB, headers=OWNER).json()["upload_credits"] == 1
    assert c.get(STATUS, headers=TEAM).json()["pages_completed"] == 1
    _deliver(rig, w, SECOND, 2, 1)
    assert c.get(_page(2) + "/result", headers=OWNER).status_code == 409
    _upload(rig, 5)
    _claim(rig, w, THIRD, 5, 1)
    _collect(rig, 5, _deliver(rig, w, THIRD, 5, 1))
    _collect(rig, 0, _deliver(rig, w, FIRST, 0))
    for _ in range(2):
        receipt = c.put(JOB + "/complete", headers=OWNER).json()
        assert receipt["state"] == "complete" and receipt["acknowledged_indices"] == [
            0,
            2,
            5,
        ]
    assert rig.status() == "paused" and not rig.pipeline.loaded()
    rig.now += 901
    assert c.get(JOB, headers=OWNER).status_code == 404


def test_input_validation_ownership_and_credit(rig: Rig) -> None:
    c = rig.client
    w = _start(rig, 1)
    path = _page(13)
    headers = _headers()
    for data, h, code in [
        (PNG, headers | OTHER, 404),
        (PNG, headers | {"content-type": "image/jpeg"}, 400),
        (PNG, headers | {"Content-Type": "image/jpeg"}, 415),
        (PNG, headers | {"Content-Length": "50000001"}, 413),
        (PNG, headers | {"X-Page-Width": "63"}, 422),
        (PNG, headers | {"X-Page-Width": "10000", "X-Page-Height": "10000"}, 413),
        (PNG, headers | {"X-PNG-SHA256": "a" * 64}, 422),
        (PNG[:30], _headers(PNG[:30]), 422),
        (b"%PDF", _headers(b"%PDF"), 422),
        (PNG[:8], headers | {"Content-Length": str(len(PNG))}, 400),
    ]:
        assert c.put(path, headers=h, content=data).status_code == code
    assert c.put(_page(0), headers=headers, content=PNG).status_code == 422
    assert c.get(JOB, headers=OWNER).json()["uploaded_indices"] == []
    _upload(rig, 13)
    other = _png("black")
    assert c.put(path, headers=_headers(other), content=other).status_code == 409
    assert c.put(_page(14), headers=headers, content=PNG).status_code == 429
    assert c.put(FIRST, headers=w, json={"slot": 1}).status_code == 422
    _claim(rig, w, FIRST, 13)
    assert c.get(FIRST + "/input", headers=TEAM).status_code == 401
    assert (
        c.get(FIRST + "/input", headers=w | {"X-OCR-Generation": "b" * 32}).status_code
        == 409
    )
    assert (
        c.get(FIRST + "/input", headers=w | {"X-OCR-Session": "c" * 32}).status_code
        == 409
    )
    _deliver(rig, w, FIRST, 13)
    assert c.get(FIRST + "/input", headers=w).status_code == 410
    assert c.get(JOB, headers=OTHER).status_code == 404
    assert c.get(path + "/result", headers=OTHER).status_code == 404
    assert c.put(path + "/ack", headers=OTHER, json={}).status_code == 404
    assert "available_result_indices" not in c.get(STATUS, headers=TEAM).text


def test_invalid_native_result_cannot_become_blank_or_overwrite(rig: Rig) -> None:
    c = rig.client
    w = _start(rig)
    _upload(rig, 13)
    _claim(rig, w, FIRST, 13)
    path = FIRST + "/result"
    for data in (
        b"{}",
        b"null",
        _result(width=10),
        _result(parsing_res_list=None),
        _result(model_settings={"use_layout_detection": False}),
        _result(
            model_settings={"use_layout_detection": True, "merge_layout_blocks": True}
        ),
        _result(
            parsing_res_list=[{"block_bbox": [0, 0, 70, 1], "block_label": "title"}]
        ),
    ):
        response = c.put(path, headers=_metadata(w, data), content=data)
        assert response.status_code == 422 and "7429" not in response.text
    data = _result()
    for key, value, code in (
        ("X-Result-SHA256", "0" * 64, 422),
        ("X-PNG-SHA256", "0" * 64, 409),
        ("X-Model-Digest", "0" * 64, 409),
        ("X-GPU-Slot", "1", 409),
        ("Content-Length", "20000001", 413),
    ):
        assert (
            c.put(
                path, headers=_metadata(w, data) | {key: value}, content=data
            ).status_code
            == code
        )
    assert c.put(path, headers=_metadata(w, data), content=data).status_code == 204
    changed = _result("other")
    assert (
        c.put(path, headers=_metadata(w, changed), content=changed).status_code == 409
    )
    _collect(rig, 13, data)


def test_failure_requeued_once_then_sparse_resume(rig: Rig) -> None:
    c = rig.client
    w = _start(rig, 1)
    _upload(rig, 13)
    _claim(rig, w, FIRST, 13)
    error = {"code": "inference_failed", "healthy": False, "retryable": True}
    for _ in range(2):
        assert c.put(FIRST + "/error", headers=w, json=error).status_code == 204
    assert rig.status() == "unknown"
    assert c.put(SECOND, headers=w, json={"slot": 0}).status_code == 409
    assert rig.pulse(w["X-OCR-Generation"], 2, 1) == 200
    _claim(rig, w, SECOND, 13)
    assert c.get(FIRST + "/input", headers=w).status_code == 410
    assert (
        c.put(SECOND + "/error", headers=w, json=error | {"healthy": True}).status_code
        == 204
    )
    assert c.put(THIRD, headers=w, json={"slot": 0}).status_code == 204
    _upload(rig, 14)
    _claim(rig, w, THIRD, 14)
    _collect(rig, 14, _deliver(rig, w, THIRD, 14))
    receipt = c.get(JOB, headers=OWNER).json()
    assert receipt["state"] == "failed" and receipt["missing_indices"] == receipt[
        "failed_indices"
    ] == [13]
    assert receipt["errors"] == {"13": "inference_failed"} and rig.status() == "ready"
    assert (
        c.put(
            NEXT, headers=OTHER, json=rig.manifest() | {"requested_indices": [13]}
        ).status_code
        == 201
    )
    assert (
        c.put(_page(14, NEXT), headers=_headers() | OTHER, content=PNG).status_code
        == 422
    )
    assert (
        c.put(_page(13, NEXT), headers=_headers() | OTHER, content=PNG).status_code
        == 201
    )
    assert c.put(FIRST, headers=w, json={"slot": 0}).status_code == 410
    _claim(rig, w, CLAIMS + "4" * 32, 13)


@pytest.mark.parametrize("event", ["cancelled", "expired", "interrupted"])
def test_release_grace_fencing_and_idle_confirmation(rig: Rig, event: str) -> None:
    c = rig.client
    w = _start(rig, timeout=10 if event == "expired" else 600)
    _upload(rig, 13)
    _upload(rig, 14)
    _claim(rig, w, FIRST, 13)
    _claim(rig, w, SECOND, 14, 1)
    data = _deliver(rig, w, FIRST, 13)
    if event == "cancelled":
        assert c.delete(JOB, headers=OWNER).status_code == 204
    else:
        rig.now += 10 if event == "expired" else 45
    assert c.get(JOB, headers=OWNER).json()["state"] == event
    late = c.put(SECOND + "/result", headers=_metadata(w, data, 1), content=data)
    assert late.status_code == (401 if event == "interrupted" else 410)
    assert c.put(_page(14), headers=_headers(), content=PNG).status_code == 410
    if event == "interrupted":
        assert rig.status() == "unknown"
    else:
        assert rig.status() == "busy"
        assert c.put(NEXT, headers=OTHER, json=rig.manifest()).status_code == 409
        pulse = {
            "generation": w["X-OCR-Generation"],
            "sequence": 2,
            "available_slots": 2,
            "healthy": True,
        }
        stopping = c.put(PULSE, headers=w, json=pulse).json()
        assert stopping["stop_claims"] == ["2" * 32] and rig.status() == "busy"
        assert (
            c.put(
                PULSE,
                headers=w,
                json=pulse | {"sequence": 3, "stopped_claims": ["2" * 32]},
            ).status_code
            == 200
        )
        assert rig.status() == "ready"
    rig.now += 59
    _collect(rig, 13, data)
    assert c.get(JOB, headers=OWNER).json()["missing_indices"] == [14]


def test_one_grace_batch_only_and_no_deadline_extension(rig: Rig) -> None:
    c = rig.client
    w = _start(rig, timeout=10)
    _upload(rig, 13)
    _claim(rig, w, FIRST, 13)
    _deliver(rig, w, FIRST, 13)
    rig.now += 9
    retry = c.put(JOB, headers=OWNER, json=rig.manifest())
    assert retry.json()["remaining_seconds"] == 1
    rig.now += 1
    assert c.get(_page(13) + "/result", headers=OWNER).status_code == 200
    assert c.put(NEXT, headers=OWNER, json=rig.manifest()).status_code == 201
    _upload(rig, 13, NEXT)
    _claim(rig, w, SECOND, 13)
    _deliver(rig, w, SECOND, 13)
    assert c.delete(NEXT, headers=OWNER).status_code == 204
    assert c.get(_page(13) + "/result", headers=OWNER).status_code == 410
    assert c.get(_page(13, NEXT) + "/result", headers=OWNER).status_code == 200
    rig.now += 60
    assert c.get(_page(13, NEXT) + "/result", headers=OWNER).status_code == 410


def test_concurrent_uploads_and_expiry_during_result(rig: Rig) -> None:
    w = _start(rig, 1, timeout=10)

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=rig.app), base_url="https://testserver"
        ) as c:
            responses = await asyncio.gather(
                *(c.put(_page(i), headers=_headers(), content=PNG) for i in (13, 14))
            )
            assert sorted(r.status_code for r in responses) == [201, 429]
            assignment = await c.put(FIRST, headers=w, json={"slot": 0})
            assert assignment.status_code == 200
            data = _result()

            async def delayed() -> AsyncIterator[bytes]:
                yield data[:20]
                rig.now += 10
                yield data[20:]

            result = await c.put(
                FIRST + "/result",
                headers=_metadata(w, data) | {"content-length": str(len(data))},
                content=delayed(),
            )
            assert result.status_code == 410
            snapshot = (await c.get(JOB, headers=OWNER)).json()
            assert (
                snapshot["state"] == "expired"
                and not snapshot["available_result_indices"]
            )

    asyncio.run(exercise())
