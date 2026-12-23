"""Offline checks of profile resolution, baseline parity and safe diagnostics."""

import json
import shutil
import sys
import traceback
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest
from pydantic import ValidationError

from services.paddle import (
    https_service,
    kaggle_api,
    kaggle_payloads,
    kaggle_slot,
    worker,
)
from services.paddle.config import (
    BASELINE_FINGERPRINT,
    CONFIG_DIR,
    ConfigError,
    Parsing,
    load_config,
)
from services.paddle.kaggle import gpu, notebook
from services.paddle.kaggle.transport import FROZEN


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    return shutil.copytree(CONFIG_DIR, tmp_path / "config")


def _replace(file: Path, old: str, new: str) -> None:
    text = file.read_text(encoding="utf-8")
    assert text.count(old) == 1
    file.write_text(text.replace(old, new), encoding="utf-8")


def _native_page(
    path: str,
    *,
    use_layout_deform: bool,
    merge_layout_blocks: bool,
    min_pixels: int,
    max_pixels: int,
    max_new_tokens: int = 4096,
    layout_threshold: float = 0.30,
    layout_nms: bool = True,
    layout_deform_conf_thresh: float = 0.9,
    layout_deform_min_roll: float = 2,
    layout_deform_min_shear: float = 2,
    layout_deform_min_keystone: float = 2,
    **kwargs: object,
) -> list[SimpleNamespace]:
    flags = {
        "use_layout_detection": True,
        "use_layout_deform": use_layout_deform,
        "merge_layout_blocks": merge_layout_blocks,
        "use_doc_preprocessor": False,
        "use_chart_recognition": False,
        "use_seal_recognition": False,
        "use_ocr_for_image_block": False,
        "format_block_content": False,
    }
    return [
        SimpleNamespace(json={"res": {"parsing_res_list": [], "model_settings": flags}})
    ]


@pytest.fixture
def constructor(monkeypatch: pytest.MonkeyPatch) -> Mock:
    native = Mock()
    native.return_value.predict = create_autospec(
        _native_page, side_effect=_native_page
    )
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCRVL=native))
    monkeypatch.setattr(worker.PaddleFactory, "_identity", lambda self: FROZEN)
    monkeypatch.setattr(worker, "configure_cpu_threads", lambda count: None)
    monkeypatch.setenv("PADDLE_PDX_CACHE_HOME", "")
    return native


def test_baseline_matches_both_page_paths(tmp_path: Path, constructor: Mock) -> None:
    config = load_config()
    assert config.resolve() == config.resolve("A")
    model = config.resolve().settings
    assert model.fingerprint == BASELINE_FINGERPRINT
    assert model.fingerprint != FROZEN.digest
    assert model.layout_detection_model_name == "PP-DocLayoutV4"
    assert model.layout_threshold == 0.3
    assert model.layout_deform_conf_thresh == 0.9
    assert not any(
        (
            model.use_chart_recognition,
            model.use_seal_recognition,
            model.format_block_content,
            model.restructuring,
        )
    )

    # Capture the options actually sent to Paddle, without importing its runtime.
    pipeline = constructor.return_value
    factory = worker.PaddleFactory(device=config.local.device, cache=tmp_path)
    built, identity = factory()
    accepted = json.loads(Path(__file__).with_name("expected-model.json").read_bytes())
    assert identity.model_dump() == accepted["models"][0]
    constructor.assert_called_once_with(
        device="gpu:0",
        cpu_threads=config.local.cpu_threads,
        **model.model_dump(
            exclude={
                "restructuring",
                "min_pixels",
                "max_pixels",
                "temperature",
                "max_new_tokens",
            }
        ),
    )
    assert worker.page_response(built, b'{"file":"YWJj"}', None)[0] == 200
    assert (
        json.loads(gpu.predict(built, tmp_path / "sample.png"))["parsing_res_list"]
        == []
    )
    assert pipeline.predict.call_count == 2
    for call in pipeline.predict.call_args_list:
        assert call.kwargs == {
            "layout_threshold": model.layout_threshold,
            "layout_nms": model.layout_nms,
            "layout_deform_conf_thresh": model.layout_deform_conf_thresh,
            "layout_deform_min_roll": model.layout_deform_min_roll,
            "layout_deform_min_shear": model.layout_deform_min_shear,
            "layout_deform_min_keystone": model.layout_deform_min_keystone,
            "use_layout_detection": model.use_layout_detection,
            "use_doc_orientation_classify": model.use_doc_orientation_classify,
            "use_doc_unwarping": model.use_doc_unwarping,
            "use_layout_deform": model.use_layout_deform,
            "merge_layout_blocks": model.merge_layout_blocks,
            "use_chart_recognition": model.use_chart_recognition,
            "use_seal_recognition": model.use_seal_recognition,
            "use_ocr_for_image_block": model.use_ocr_for_image_block,
            "format_block_content": model.format_block_content,
            "min_pixels": model.min_pixels,
            "max_pixels": model.max_pixels,
            "temperature": model.temperature,
            "max_new_tokens": model.max_new_tokens,
        }


def test_offline_switches_never_leak_to_next_page(
    tmp_path: Path, constructor: Mock
) -> None:
    built, _ = worker.PaddleFactory(device="gpu:0", cache=tmp_path)()
    for name in "ABCDA":
        built.compare_offline("sample.png", name)
        flags = constructor.return_value.predict.call_args.kwargs
        assert flags["use_layout_deform"] is (name in "BD")
        assert flags["merge_layout_blocks"] is (name in "CD")
    built.compare_offline("sample.png", "D")
    assert worker.page_response(built, b'{"file":"YWJj"}', None)[0] == 200
    assert not constructor.return_value.predict.call_args.kwargs["use_layout_deform"]
    assert not constructor.return_value.predict.call_args.kwargs["merge_layout_blocks"]
    built.compare_offline("sample.png", "B")
    assert not json.loads(gpu.predict(built, tmp_path / "page"))["model_settings"][
        "use_layout_deform"
    ]
    for invalid in ("E", "F", "G", "H", "unknown"):
        with pytest.raises(ConfigError):
            built.compare_offline("sample.png", invalid)
    assert worker.page_response(built, b'{"file":"YWJj","profile":"D"}', None)[0] == 422
    assert constructor.return_value.predict.call_count == 9
    constructor.assert_called_once()


def test_missing_controls_rejected_before_ready(
    tmp_path: Path, constructor: Mock
) -> None:
    constructor.return_value.predict = lambda path, **kwargs: []
    with pytest.raises(ConfigError, match="per-page controls"):
        worker.PaddleFactory(device="gpu:0", cache=tmp_path)()


def test_missing_or_ignored_flags_fail_closed(
    tmp_path: Path, constructor: Mock
) -> None:
    built, _ = worker.PaddleFactory(device="gpu:0", cache=tmp_path)()
    predict = constructor.return_value.predict
    predict.side_effect = None
    predict.return_value = _native_page(
        "page",
        use_layout_deform=False,
        merge_layout_blocks=False,
        min_pixels=1,
        max_pixels=2,
    )
    for name in "BCD":
        with pytest.raises(ValueError, match="settings"):
            built.compare_offline("sample.png", name)
    del predict.return_value[0].json["res"]["model_settings"]["merge_layout_blocks"]
    with pytest.raises(ValueError, match="settings"):
        gpu.predict(built, tmp_path / "sample.png")
    assert worker.page_response(built, b'{"file":"YWJj"}', None)[0] == 422


def test_protocol_limits_match_gateway() -> None:
    config = load_config()
    assert (config.server.host, config.server.port) == ("127.0.0.1", 9443)
    assert (config.local.workers, config.local.startup_seconds) == (1, 120)
    assert config.local.idle_unload_seconds == worker.DEFAULT_IDLE_TIMEOUT
    assert (
        config.limits.document_seconds
        == config.limits.request_seconds
        == kaggle_slot.DOCUMENT_SECONDS
    )
    assert config.limits.max_image_bytes == worker.MAX_IMAGE_BYTES
    assert (config.limits.page_retries, config.limits.upload_seconds) == (1, 60)
    kg = config.kaggle
    assert kg.heartbeat_seconds == kaggle_slot.HEARTBEAT_SECONDS
    assert kg.stale_seconds == kaggle_slot.STALE_SECONDS
    assert kg.session_seconds == kaggle_slot.SESSION_SECONDS
    assert kg.receipt_seconds == kaggle_slot.RECEIPT_SECONDS
    assert kg.result_grace_seconds == kaggle_slot.GRACE_SECONDS
    assert kg.max_pixels == kaggle_payloads.MAX_PIXELS
    assert kg.max_result_bytes == kaggle_payloads.MAX_RESULT_BYTES
    assert kg.max_control_bytes == kaggle_api.MAX_CONTROL_BYTES
    assert (kg.default_gpus, kg.max_gpus, kg.cpu_threads_per_gpu) == (1, 2, 2)


@pytest.mark.parametrize("custom", [False, True])
def test_https_entry_point_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom: bool
) -> None:
    """Compare the configured defaults with the HTTPS launcher without binding a port."""
    config = load_config()
    if custom:
        config = replace(
            config,
            local=config.local.model_copy(
                update={
                    "cpu_threads": 3,
                    "device": "gpu:1",
                    "startup_seconds": 90,
                    "idle_unload_seconds": 40,
                }
            ),
            limits=config.limits.model_copy(update={"request_seconds": 480}),
        )
    monkeypatch.setattr(https_service, "load_config", lambda: config)
    factory, pipeline, server = Mock(), Mock(), Mock()
    monkeypatch.setattr(sys, "argv", ["https_service", "--root", str(tmp_path)])
    monkeypatch.setattr(https_service, "PaddleFactory", factory)
    monkeypatch.setattr(https_service, "ManagedPagePipeline", pipeline)
    monkeypatch.setattr(https_service, "build_server", server)
    monkeypatch.setattr(https_service, "logging", Mock())
    https_service.main()
    assert factory.call_args.kwargs["device"] == config.local.device
    assert factory.call_args.kwargs["cpu_threads"] == config.local.cpu_threads
    assert factory.call_args.kwargs["config"] is config
    assert pipeline.call_args.kwargs["request_timeout"] == config.limits.request_seconds
    assert pipeline.call_args.kwargs["startup_timeout"] == config.local.startup_seconds
    assert pipeline.call_args.kwargs["idle_timeout"] == config.local.idle_unload_seconds
    assert server.call_args.args[2:] == (config.server.host, config.server.port)


def test_review_catalog_and_production_gate() -> None:
    config = load_config()
    assert [p.id for p in config.profiles] == list("ABCDEFGH")
    assert len({p.settings.fingerprint for p in config.profiles}) == 8
    for p in config.profiles:
        assert p.settings.use_layout_deform == (p.id in "BDFH")
        assert p.settings.merge_layout_blocks == (p.id in "CDGH")
        assert p.settings.use_doc_unwarping == (p.id in "EFGH")
        assert p.labeling_eligible == (p.id == "A")
        if p.id != "A":
            with pytest.raises(ConfigError, match="unavailable"):
                config.resolve(p.id)
        if p.id in "ABCD":
            assert config.resolve(p.id, preview=True) == p
        else:
            with pytest.raises(ConfigError, match="unavailable"):
                config.resolve(p.id, preview=True)
    for bad in ("", "a", "A ", "../A", "I"):
        with pytest.raises(ConfigError, match="Unknown"):
            config.resolve(bad, preview=True)
    with pytest.raises(ValidationError):
        config.resolve().settings.merge_layout_blocks = True


def test_equivalent_settings_have_stable_fingerprints(directory: Path) -> None:
    original = load_config()
    path = directory / "model.toml"
    text = path.read_text().replace("0.30", "3e-1").replace("2.0", "2")
    path.write_text("\n".join(reversed(text.splitlines())))
    _replace(
        directory / "profiles/A.toml",
        "[overrides]",
        "[overrides]\nmerge_layout_blocks = false",
    )
    _replace(directory / "local.toml", "cpu_threads = 4", "cpu_threads = 3")
    _replace(
        directory / "limits.toml", "request_seconds = 600", "request_seconds = 480"
    )
    edited = load_config(directory)
    assert edited.local != original.local
    assert edited.limits != original.limits
    assert [p.settings.fingerprint for p in edited.profiles] == [
        p.settings.fingerprint for p in original.profiles
    ]


def test_each_parsing_field_participates_in_fingerprint() -> None:
    baseline = load_config().resolve().settings
    for name, value in baseline.model_dump().items():
        # Mutate a copy solely to exercise hashing, including fields pinned in v1.
        replacement: object
        if isinstance(value, bool):
            replacement = not value
        elif isinstance(value, str):
            replacement = value + "-other"
        else:
            replacement = value + 1
        changed = baseline.model_copy(update={name: replacement})
        assert changed.fingerprint != baseline.fingerprint, name
    assert set(Parsing.model_fields) == set(baseline.model_dump())


@pytest.mark.parametrize(
    ("file", "old", "new"),
    [
        ("server", "127.0.0.1", "0.0.0.0"),
        ("server", "9443", "65536"),
        ("local", "workers = 1", "workers = true"),
        ("local", "workers = 1", "workers = 2"),
        ("local", "gpu:0", "cpu"),
        ("local", "120", "121"),
        ("local", "300", "0"),
        ("limits", "document_seconds = 600", "document_seconds = 601"),
        ("limits", "document_seconds = 600", "document_seconds = 599"),
        ("limits", "request_seconds = 600", "request_seconds = 100"),
        ("limits", "upload_seconds = 60", "upload_seconds = 4"),
        ("limits", "50_000_000", "50_000_001"),
        ("limits", "page_retries = 1", "page_retries = 2"),
        ("kaggle", "stale_seconds = 45", "stale_seconds = 15"),
        ("kaggle", "session_seconds = 3600", "session_seconds = 600"),
        ("kaggle", "default_gpus = 1", "default_gpus = 3"),
        ("kaggle", "receipt_seconds = 900", "receipt_seconds = 59"),
        ("model", "0.30", "nan"),
        ("model", "0.30", "0.40"),
        ("model", "layout_nms = true", 'layout_nms = "true"'),
        ("model", "merge_layout_blocks = false", "merge_layout_blocks = true"),
        ("model", "1_003_520", "100"),
        ("profiles/A", "[overrides]", "[overrides]\nuse_doc_unwarping = true"),
        ("profiles/B", "true", "false"),
        ("profiles/C", 'id = "C"', 'id = "B"'),
        ("profiles/D", 'id = "D"', 'id = "Z"'),
        ("profiles/E", "[overrides]", "enabled = true\n[overrides]"),
        ("profiles/F", "[overrides]", "[overrides]\ndocument_seconds = 900"),
    ],
)
def test_reject_invalid_configuration(
    directory: Path, file: str, old: str, new: str
) -> None:
    _replace(directory / f"{file}.toml", old, new)
    with pytest.raises(ConfigError):
        load_config(directory)


@pytest.mark.parametrize(
    "filename", ["profiles/A.toml", "profiles/H.toml", "model.toml", "server.toml"]
)
def test_missing_files_fail_closed(directory: Path, filename: str) -> None:
    (directory / filename).unlink()
    with pytest.raises(ConfigError):
        load_config(directory)


@pytest.mark.parametrize(
    "injected",
    [
        'token = "DO_NOT_ECHO"',
        'private_key_path = "DO_NOT_ECHO"',
        "DO_NOT_ECHO = true",
        'layout_threshold = "DO_NOT_ECHO"',
        'use_layout_deform = "DO_NOT_ECHO"',
        'password = "DO_NOT_ECHO',
    ],
)
def test_error_messages_never_echo_untrusted_data(
    directory: Path, injected: str
) -> None:
    with (directory / "profiles/A.toml").open("a") as stream:
        stream.write("\n" + injected + "\n")
    with pytest.raises(ConfigError) as error:
        load_config(directory)
    assert "DO_NOT_ECHO" not in "".join(traceback.format_exception(error.value))
    assert error.value.__context__ is None


def test_unrecognized_module_fails_without_echoing_filename(directory: Path) -> None:
    (directory / "DO_NOT_ECHO.toml").write_text("debug = true")
    with pytest.raises(ConfigError, match=r"^Unexpected configuration module$"):
        load_config(directory)


def test_two_gpu_registration_must_fit_session(directory: Path) -> None:
    path = directory / "kaggle.toml"
    _replace(path, "session_seconds = 3600", "session_seconds = 1500")
    assert load_config(directory).kaggle.default_gpus == 1
    with pytest.raises(ConfigError, match="Session"):
        load_config(directory).kaggle.check_capacity(2, 600)
    _replace(path, "default_gpus = 1", "default_gpus = 2")
    with pytest.raises(ConfigError, match="Session"):
        load_config(directory)


def test_notebook_tracks_settings_only(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(directory)
    original = notebook.bundle(config)
    path = directory / "kaggle.toml"
    with path.open("a") as stream:
        stream.write("\n# local note excluded from archive\n")
    assert notebook.bundle(load_config(directory)) == original
    _replace(path, "default_gpus = 1", "default_gpus = 2")
    updated = load_config(directory)
    assert notebook.bundle(updated) != original
    monkeypatch.setattr(notebook, "load_config", lambda root: updated)
    dest = directory.parent / "rebuilt.ipynb"
    notebook.build(dest)
    assert "GPU_COUNT = 2" in dest.read_text(encoding="utf-8")
    assert BASELINE_FINGERPRINT in dest.read_text(encoding="utf-8")
