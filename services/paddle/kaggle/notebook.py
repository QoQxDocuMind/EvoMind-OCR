"""Generate a four-cell operator notebook and its pinned GitHub release asset."""

import argparse
import hashlib
import json
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from services.paddle.config import Configuration, load_config

ROOT = Path(__file__).resolve().parents[3]
RELEASE = "kaggle-v1.0.0"
RELEASES = "https://github.com/QoQxDocuMind/EvoMind-OCR/releases/download"
ASSET = "evomind-kaggle-worker.zip"
SOURCES = (
    "services/__init__.py",
    "services/paddle/kaggle/bootstrap.py",
    "services/paddle/__init__.py",
    "services/paddle/config.py",
    "services/paddle/worker.py",
    "services/paddle/worker_keys.py",
    "services/paddle/kaggle_pages.py",
    "services/paddle/kaggle_payloads.py",
    "services/paddle/kaggle_slot.py",
    "services/paddle/pyproject.toml",
    "services/paddle/uv.lock",
    "services/paddle/kaggle/__init__.py",
    "services/paddle/kaggle/__main__.py",
    "services/paddle/kaggle/checkpoints.py",
    "services/paddle/kaggle/coordinator.py",
    "services/paddle/kaggle/gpu.py",
    "services/paddle/kaggle/transport.py",
)

DOWNLOAD = """import hashlib, io, runpy, tempfile, urllib.request, zipfile
from pathlib import Path

worker = None
prepared = False
with urllib.request.urlopen(RELEASE_URL, timeout=90) as response:
    payload = response.read(8 * 1024 * 1024)
if hashlib.sha256(payload).hexdigest() != WORKER_SHA256:
    raise RuntimeError("Worker checksum mismatch. Reimport the official notebook.")
root = Path(tempfile.mkdtemp(prefix="evomind-ocr-"))
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(root)
worker = runpy.run_path(str(root / "services/paddle/kaggle/bootstrap.py"))
print("Verified worker downloaded.")
"""


def _settings(config: Configuration) -> dict[str, bytes]:
    """Serialize validated scalar values only. Never copy comments or host files."""

    def table(values: dict[str, object]) -> str:
        return "".join(f"{k} = {json.dumps(v)}\n" for k, v in values.items())

    baseline = config.resolve().settings
    files = {
        f"config/{name}.toml": table(module.model_dump()).encode()
        for name, module in (
            ("local", config.local),
            ("kaggle", config.kaggle),
            ("server", config.server),
            ("limits", config.limits),
            ("model", baseline),
        )
    }
    for profile in config.profiles:
        overrides = {
            key: value
            for key, value in profile.settings.model_dump().items()
            if value != getattr(baseline, key)
        }
        files[f"config/profiles/{profile.id}.toml"] = (
            f'id = "{profile.id}"\n[overrides]\n' + table(overrides)
        ).encode()
    return files


def bundle(config: Configuration | None = None) -> bytes:
    """Package only the allowlisted code, pinned dependencies and public trust anchor."""
    config = config or load_config(ROOT / "config")
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in (*SOURCES, "kitsura-ocr.crt"):
            path = ROOT / (
                "certs/kitsura-ocr.crt" if name == "kitsura-ocr.crt" else name
            )
            content = path.read_bytes().replace(b"\r\n", b"\n")
            if b"PRIVATE KEY-----" in content:
                raise ValueError("Unexpected private key in bundle")
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
        for name, content in _settings(config).items():
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    return buffer.getvalue()


def build(output: Path, *, run_all: bool = False, release: str = RELEASE) -> None:
    """Write the release asset beside its notebook; only the notebook is imported."""
    if not re.fullmatch(r"kaggle-v[0-9]+\.[0-9]+\.[0-9]+", release):
        raise ValueError("Use a versioned release tag such as kaggle-v1.0.0")
    if output.suffix != ".ipynb":
        raise ValueError("Choose an .ipynb output path")
    config = load_config(ROOT / "config")
    data = bundle(config)
    output.with_name(ASSET).write_bytes(data)
    settings = f"""GPU_COUNT = {config.kaggle.default_gpus}
START_WORKER = {run_all}
CHECK_GATEWAY = False
RELEASE_URL = "{RELEASES}/{release}/{ASSET}"
WORKER_SHA256 = "{hashlib.sha256(data).hexdigest()}"
print("EvoMind OCR · https://ocr.kitsuracloud.com:9443 ·", GPU_COUNT, "GPU(s)")
print("Attach EVOMIND_KAGGLE_WORKER_KEY in Kaggle Secrets. Never paste the key here.")
"""
    setup = f"""prepared = False
print("Installing the isolated environment and preparing OCR models...")
worker["install"]()
if CHECK_GATEWAY:
    worker["run_worker"]("preflight", GPU_COUNT)
if START_WORKER:
    worker["prepare_checkpoints"]({config.kaggle.model_load_seconds})
    prepared = True
"""
    start = """if START_WORKER:
    if not prepared:
        raise RuntimeError("Run the setup cell successfully before starting.")
    print("Starting worker. Keep this cell running. Interrupt to stop.")
    worker["run_worker"]("run", GPU_COUNT)
"""
    cells: list[dict[str, object]] = [
        dict(
            id=f"evomind-{index}",
            cell_type="code",
            source=source.splitlines(keepends=True),
            metadata={},
            outputs=[],
            execution_count=None,
        )
        for index, source in enumerate((settings, DOWNLOAD, setup, start), start=1)
    ]
    output.write_text(
        json.dumps(
            dict(
                nbformat=4,
                nbformat_minor=5,
                cells=cells,
                metadata=dict(
                    evomind=dict(
                        release=release,
                        profile=config.resolve().settings.fingerprint,
                    ),
                    kernelspec=dict(
                        display_name="Python 3", language="python", name="python3"
                    ),
                ),
            ),
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--run-all", action="store_true", help="Enable worker startup on Run All."
    )
    parser.add_argument("--release", default=RELEASE)
    args = parser.parse_args()
    build(args.output, run_all=args.run_all, release=args.release)
