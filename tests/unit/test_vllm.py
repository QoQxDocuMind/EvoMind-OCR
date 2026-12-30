"""Loopback control and selective recognition contracts."""

import time
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from services.paddle.config import load_config
from services.paddle.lifecycle import Engine, should_sleep, MODEL
from services.paddle.recognition import install_recovery


def test_idle_rules():
    cfg = load_config().local
    assert not should_sleep(cfg, 29, 0, 8192)
    assert should_sleep(cfg, 30, 4095, 8192)
    assert not should_sleep(cfg, 30, 4096, 8192)
    assert not should_sleep(cfg, 600, 0, 4095)
    assert should_sleep(cfg, 300, 8192, 8192)
    assert not should_sleep(cfg.model_copy(update={"lifecycle": "sleep"}), 30, 0, 8192)
    assert not should_sleep(
        cfg.model_copy(update={"lifecycle": "always_warm"}), 600, 0, 8192
    )


def test_always_warm_without_developer_routes(monkeypatch):
    engine = Engine(load_config().local.model_copy(update={"lifecycle": "always_warm"}))
    calls = []

    def request(path, deadline, method="GET"):
        calls.append(path)
        return ('{"data":[{"id":"%s"}]}' % MODEL).encode()

    monkeypatch.setattr(engine, "_call", request)
    engine.begin(time.monotonic() + 1)
    engine.end()
    engine.check_idle()
    engine.close()
    assert calls == ["/v1/models", "/health"]


def test_sleep_serializes_with_recognition(monkeypatch):
    engine = Engine(load_config().local.model_copy(update={"lifecycle": "sleep"}))
    monkeypatch.setattr("services.paddle.lifecycle.available_ram_mib", lambda: 8192)
    asleep = False
    busy = True

    def request(path, deadline, method="GET"):
        nonlocal asleep
        if path == "/metrics":
            return (
                b"vllm:num_requests_running{} %d\nvllm:num_requests_waiting{} 0" % busy
            )
        if path == "/is_sleeping":
            return b'{"is_sleeping":true}' if asleep else b'{"is_sleeping":false}'
        if path == "/v1/models":
            return ('{"data":[{"id":"%s"}]}' % MODEL).encode()
        if path == "/health":
            return b""
        assert method == "POST"
        assert path in ("/sleep?level=1", "/wake_up")
        asleep = path.startswith("/sleep")
        return b""

    monkeypatch.setattr(engine, "_call", request)
    engine.last_use -= 400
    engine.check_idle()
    assert not asleep
    busy = False
    with engine.lock:
        engine.check_idle()
        assert not asleep
    engine.check_idle()
    assert asleep
    engine.begin(time.monotonic() + 1)
    assert not asleep
    engine.end()
    engine.close()


def test_selective_retry():
    pipeline = Mock()
    rec = pipeline.paddlex_pipeline._pipeline.vl_rec_model
    encodings = []

    def build(client, items, encoding, **kwargs):
        encodings.append(encoding)
        return [([], {"extra_body": {}})]

    rec._doc_vlm_genai_build_request_specs.side_effect = build
    answers = iter(
        [
            ("stop", "one"),
            ("repetition", "..."),
            ("stop", "two"),
            ("length", "truncated"),
        ]
    )

    def submit(messages, **kwargs):
        assert kwargs["extra_body"]["repetition_detection"]["min_count"] == 128
        reason, text = next(answers)
        future = Future()
        future.set_result(
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason=reason, message=SimpleNamespace(content=text)
                    )
                ]
            )
        )
        return future

    rec.genai_client.create_chat_completion.side_effect = submit
    install_recovery(pipeline, SimpleNamespace(deadline=time.monotonic() + 10), 128)
    item = {"query": "OCR:"}
    assert rec._genai_client_process([item, item]) == ["one", "two"]
    assert encodings == ["JPEG", "JPEG", "PNG"]
    with pytest.raises(ValueError, match="Incomplete"):
        rec._genai_client_process([item])


def test_single_line_recovery_preserves_trailing_number(monkeypatch):
    from services.paddle import recognition

    pipeline = Mock()
    rec = pipeline.paddlex_pipeline._pipeline.vl_rec_model
    monkeypatch.setattr(recognition, "bands", lambda image: [])
    monkeypatch.setattr(
        recognition, "separate_leader", lambda row: ("left", 4, "right")
    )

    def build(client, items, encoding, **kwargs):
        return [((items[0]["image"], encoding), {"extra_body": {}})]

    rec._doc_vlm_genai_build_request_specs.side_effect = build

    def submit(messages, **kwargs):
        image, encoding = messages
        future = Future()
        reason, text = {
            "line": ("repetition", "..."),
            "left": ("stop", "Section"),
            "right": ("stop", "92"),
        }[image]
        if image != "line":
            assert encoding == "PNG"
        future.set_result(
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason=reason, message=SimpleNamespace(content=text)
                    )
                ]
            )
        )
        return future

    rec.genai_client.create_chat_completion.side_effect = submit
    install_recovery(pipeline, SimpleNamespace(deadline=time.monotonic() + 10), 128)
    assert rec._genai_client_process([{"query": "OCR:", "image": "line"}]) == [
        "Section . . . . 92"
    ]
