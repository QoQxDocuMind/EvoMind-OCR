"""Local document previews, including real process and queue boundaries."""

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import pytest
from starlette.testclient import TestClient

from services.paddle.config import PredictionSettings, load_config
from services.paddle.https_service import (
    QUEUE,
    RESERVATION,
    SETTINGS,
    TICKET,
    PaddleHTTPS,
)
from services.paddle.worker import (
    FROZEN,
    ConfiguredPipeline,
    ManagedPagePipeline,
    ModelIdentity,
)
from tests.contracts.test_config import _native_page
from tests.gateway import JOB, OWNER, TEAM, TEAM_HASH, Rig

JOIN = TEAM | {QUEUE: "fifo-v1"}
POLL = "/reservations/queue"
RELEASE = "/reservations/current"
PAGE = {"file": "YWJj"}
CUSTOM: dict[str, object] = {
    "layout_threshold": 0.4,
    "layout_nms": False,
    "use_layout_deform": True,
    "merge_layout_blocks": True,
    "layout_deform_conf_thresh": 0.85,
    "layout_deform_min_roll": 3.0,
    "layout_deform_min_shear": 4.0,
    "layout_deform_min_keystone": 5.0,
    "max_new_tokens": 1024,
    "min_pixels": 150528,
    "max_pixels": 501760,
}


def body(settings: object) -> dict[str, object]:
    return {"backend": "local", "ocr_settings": settings}


def _instrumented_worker() -> tuple[ConfiguredPipeline, ModelIdentity]:
    """Report what reached native predict in the spawned child."""

    def observe(path: str, **options: Any) -> list[Any]:
        assert Path(path).read_bytes() == b"abc"
        result = _native_page(path, **options)
        result[0].json["res"]["parsing_res_list"] = [
            {"pid": os.getpid(), "options": options}
        ]
        return result

    native = create_autospec(
        type("Native", (), {"predict": staticmethod(_native_page)})
    )
    native.predict.side_effect = observe
    return ConfiguredPipeline(native, load_config()), FROZEN


def test_two_previews_then_baseline_same_spawned_child(tmp_path: Path) -> None:
    pipeline = ManagedPagePipeline(
        _instrumented_worker, identity=FROZEN, log_file=tmp_path / "child.log"
    )
    gateway = PaddleHTTPS(pipeline, TEAM_HASH)
    defaults = gateway.defaults.model_dump()
    assert set(defaults) == set(CUSTOM)
    seen = set()
    try:
        with TestClient(gateway, base_url="https://testserver") as c:

            def predict(
                headers: dict[str, str], expected: dict[str, object] | None
            ) -> None:
                page = c.post("/layout-parsing", headers=headers, json=PAGE)
                assert page.status_code == 200, page.text
                assert page.headers["X-Model-Digest"] == FROZEN.digest
                if expected is None:
                    assert SETTINGS not in page.headers
                    assert "X-OCR-Labeling-Eligible" not in page.headers
                else:
                    assert json.loads(page.headers[SETTINGS]) == expected
                    assert page.headers["X-OCR-Labeling-Eligible"] == "false"
                output = page.json()["result"]["layoutParsingResults"][0][
                    "prunedResult"
                ]
                (block,) = output["parsing_res_list"]
                seen.add(block["pid"])
                actual = block["options"]
                assert {k: actual[k] for k in defaults} == (expected or defaults)
                assert (
                    actual["use_layout_detection"] and not actual["use_doc_unwarping"]
                )

            active = c.post("/reservations", headers=JOIN, json=body(CUSTOM))
            assert (
                active.status_code == 201
                and json.loads(active.headers[SETTINGS]) == CUSTOM
            )
            first = TEAM | {RESERVATION: active.headers[RESERVATION]}
            changed = {"layout_threshold": 0.2}
            waiting = c.post("/reservations", headers=JOIN, json=body(changed))
            assert waiting.status_code == 202 and waiting.json()["position"] == 1
            ticket = TEAM | {TICKET: waiting.headers[TICKET]}
            expected = defaults | changed
            assert json.loads(waiting.headers[SETTINGS]) == expected
            assert c.put(POLL, headers=ticket, json=body(CUSTOM)).status_code == 422
            assert (
                c.post(
                    "/layout-parsing", headers=first, json=PAGE | body(changed)
                ).status_code
                == 422
            )
            assert not pipeline.loaded()
            predict(first, CUSTOM)
            predict(first, CUSTOM)
            assert c.delete(RELEASE, headers=first).status_code == 204
            for _ in range(2):
                granted = c.put(POLL, headers=ticket)
                assert granted.status_code == 201
                assert json.loads(granted.headers[SETTINGS]) == expected
            second = TEAM | {RESERVATION: ticket[TICKET]}
            assert (
                c.post("/layout-parsing", headers=first, json=PAGE).status_code == 409
            )
            predict(second, expected)
            assert c.delete(RELEASE, headers=second).status_code == 204
            predict(TEAM, None)
            assert len(seen) == 1 and os.getpid() not in seen
    finally:
        pipeline.close()


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        None,
        [],
        {"layout_threshold": 0},
        {"layout_threshold": 1.1},
        {"layout_nms": "false"},
        {"use_layout_deform": 1},
        {"merge_layout_blocks": None},
        {"min_pixels": 200000, "max_pixels": 199999},
        {"max_pixels": 1_003_521},
        {"layout_deform_min_roll": 91},
        {"max_new_tokens": 4097},
        {"use_doc_unwarping": True},
        {"use_layout_detection": False},
        {"temperature": 1},
        {"device": "gpu:1"},
        {"profile": "B"},
        {"document_seconds": 601},
        {"dpi": 300},
        {"settings_fingerprint": "secret-canary"},
    ],
)
def test_invalid_settings_never_occupy_queue(rig: Rig, invalid: object) -> None:
    reply = rig.client.post("/reservations", headers=JOIN, json=body(invalid))
    assert reply.status_code == 422
    assert "secret-canary" not in reply.text
    assert not rig.app.waiting and rig.app.owner is None and rig.app.preview is None


def test_strict_message_and_authentication(rig: Rig) -> None:
    c = rig.client
    assert c.post("/reservations", json=body(CUSTOM)).status_code == 401
    assert (
        c.post(
            "/reservations", headers=JOIN, json=body(CUSTOM) | {"backend": "kaggle"}
        ).status_code
        == 422
    )
    assert (
        c.post(
            "/reservations", headers=JOIN, json=body(CUSTOM) | {"extra": 1}
        ).status_code
        == 422
    )
    headers = JOIN | {"content-type": "application/json"}
    assert (
        c.post("/reservations", headers=headers, content=b"x" * 4097).status_code == 413
    )
    assert (
        c.post(
            "/reservations",
            headers=JOIN | {"content-type": "text/plain"},
            content=b"{}",
        ).status_code
        == 415
    )
    for raw in (
        b'{"layout_threshold":NaN}',
        b'{"layout_threshold":0.3,"layout_threshold":0.4}',
        b'{"max_new_tokens":1e999}',
        b"!",
    ):
        assert (
            c.post(
                "/reservations",
                headers=headers,
                content=b'{"backend":"local","ocr_settings":' + raw + b"}",
            ).status_code
            == 422
        )
    assert not rig.app.waiting and rig.app.owner is None


def test_discovery_pause_abandonment_and_identity_drift(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("services.paddle.https_service.monotonic", lambda: rig.now)
    c = rig.client
    defaults = rig.app.defaults.model_dump()

    def discover() -> dict[str, Any]:
        result = c.get("/capabilities", headers=TEAM)
        assert SETTINGS not in result.headers
        assert result.json()["kaggle"]["preview_defaults"] is None
        return dict(result.json()["local"])

    assert discover()["preview_defaults"] == defaults
    rig.issue()
    assert rig.pulse(rig.register()) == 200
    assert (
        c.put(
            JOB, headers=OWNER, json=rig.manifest() | {"ocr_settings": CUSTOM}
        ).status_code
        == 422
    )
    assert c.put(JOB, headers=OWNER, json=rig.manifest()).status_code == 201
    owner = c.post(
        "/reservations",
        headers=JOIN | {"X-Request-Timeout-Seconds": "10"},
        json=body(CUSTOM),
    )
    assert owner.status_code == 201
    assert discover()["preview_defaults"] == defaults
    assert SETTINGS not in c.get("/status", headers=TEAM).headers
    waiting = c.post("/reservations", headers=JOIN, json=body({"max_new_tokens": 512}))
    ticket = TEAM | {TICKET: waiting.headers[TICKET]}
    (rig.root / "paused").touch()
    rig.now += 10
    assert c.put(POLL, headers=ticket).json()["paused"]
    assert rig.app.preview is None
    assert c.post("/reservations", headers=JOIN, json=body(CUSTOM)).status_code == 409
    (rig.root / "paused").unlink()
    rig.pipeline.identity = FROZEN.model_copy(update={"runtime": "unexpected"})
    assert discover()["preview_defaults"] is None
    assert c.put(POLL, headers=ticket).status_code == 409
    assert c.post("/reservations", headers=JOIN, json=body(CUSTOM)).status_code == 409
    assert not rig.app.waiting and rig.app.owner is None
    rig.pipeline.identity = FROZEN
    resumed = c.post("/reservations", headers=TEAM, json=body(CUSTOM))
    assert resumed.status_code == 201
    rig.pipeline.identity = None
    h = TEAM | {RESERVATION: resumed.headers[RESERVATION]}
    assert c.post("/layout-parsing", headers=h, json=PAGE).status_code == 409
    assert c.delete(RELEASE, headers=h).status_code == 204
    assert rig.app.preview is None


def test_custom_settings_cannot_change_service_defaults(rig: Rig) -> None:
    defaults = rig.app.defaults
    parsed = PredictionSettings.model_validate(CUSTOM)
    assert parsed != defaults
    with pytest.raises(ValueError):
        parsed.layout_threshold = 0.7
    assert rig.app.defaults == load_config().resolve().settings.prediction_settings()
