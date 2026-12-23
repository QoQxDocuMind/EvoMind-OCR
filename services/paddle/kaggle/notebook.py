"""Generate a self-contained, output-free operator notebook from reviewed files."""

import argparse
import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from services.paddle.config import Configuration, load_config

ROOT = Path(__file__).resolve().parents[3]
SOURCES = (
    "services/paddle/__init__.py",
    "services/paddle/config.py",
    "services/paddle/worker.py",
    "services/paddle/kaggle_pages.py",
    "services/paddle/kaggle_payloads.py",
    "services/paddle/kaggle_slot.py",
    "services/paddle/pyproject.toml",
    "services/paddle/uv.lock",
    "services/paddle/kaggle/__init__.py",
    "services/paddle/kaggle/__main__.py",
    "services/paddle/kaggle/coordinator.py",
    "services/paddle/kaggle/gpu.py",
    "services/paddle/kaggle/transport.py",
)

SETUP = """import base64, hashlib, io, os, platform, subprocess, tempfile, urllib.request, zipfile
from pathlib import Path

if platform.system() != "Linux" or platform.machine() != "x86_64":
    raise RuntimeError("This environment requires Linux x86-64.")
root = Path(tempfile.mkdtemp(prefix="evomind-ocr-"))
payload = base64.b64decode(ARCHIVE, validate=True)
if hashlib.sha256(payload).hexdigest() != BUNDLE_SHA256:
    raise RuntimeError("Notebook bundle damaged. Re-import the original file.")
with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
    bundle.extractall(root)

# Bootstrap a verified standalone uv without changing the notebook kernel.
url = "https://files.pythonhosted.org/packages/15/19/b35928e55307beb69b60b88446df3cb8d7ff3ba0993fc2214a43266c17d1/uv-0.9.27-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
with urllib.request.urlopen(url, timeout=90) as response:
    wheel = response.read()
if hashlib.sha256(wheel).hexdigest() != "79939f7e92d707fb84933509df747d1b88b00d94ebe41f3a1e30916cc33c7307":
    raise RuntimeError("uv checksum mismatch")
uv = root / "uv"
with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
    uv.write_bytes(archive.read("uv-0.9.27.data/scripts/uv"))
uv.chmod(0o700)
del wheel, payload
env = {key: os.environ[key] for key in (
    "HOME", "PATH", "LANG", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES", "CUDA_HOME", "CUDA_PATH", "TMPDIR"
) if key in os.environ}
env.update(PYTHONNOUSERSITE="1", PYTHONUTF8="1", UV_CACHE_DIR=str(root / "uv-cache"),
           UV_PYTHON_INSTALL_DIR=str(root / "python"), UV_HTTP_TIMEOUT="180")
project = root / "services" / "paddle"
subprocess.run([str(uv), "sync", "--locked", "--project", str(project),
                "--python", "3.12", "--no-default-groups", "--group", "gpu",
                "--group", "kaggle"], cwd=root, env=env, check=True)
python = project / ".venv" / "bin" / "python"
subprocess.run([str(python), "-c",
                "from services.paddle.kaggle import coordinator; import PIL, httpx; "
                "from services.paddle.config import load_config; load_config().resolve()"],
               cwd=root, env=env, check=True)
print("Environment ready. No gateway connection has been made.")
"""

RUNNER = """def run_worker(mode, gpu_count=None):
    from kaggle_secrets import UserSecretsClient
    if mode not in ("preflight", "run") or gpu_count not in (None, 1, 2):
        raise ValueError("Choose preflight or run and one or two devices")
    try:
        credential = UserSecretsClient().get_secret("EVOMIND_KAGGLE_SESSION")
    except Exception:
        raise RuntimeError("Attach the dedicated EVOMIND_KAGGLE_SESSION secret.") from None
    command = [str(python), "-m", "services.paddle.kaggle", mode]
    if gpu_count is not None:
        command.extend(["--gpus", str(gpu_count)])
    with subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.PIPE,
                          start_new_session=True) as process:
        try:
            process.communicate(input=credential.encode("ascii"))
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
        finally:
            del credential
        if process.returncode:
            raise RuntimeError("Worker stopped. Check the sanitized message above.")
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


def build(output: Path) -> None:
    """Build a private notebook with explicit opt-in for all gateway calls."""
    config = load_config(ROOT / "config")
    data = bundle(config)
    cells: list[dict[str, object]] = []

    def add(text: str, code: bool = False) -> None:
        cell: dict[str, object] = dict(
            id=f"evomind-{len(cells)}",
            cell_type="code" if code else "markdown",
            source=text.splitlines(keepends=True),
            metadata={},
        )
        if code:
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add("""# EvoMind · Private PaddleOCR worker
Use a private, authorized Linux GPU notebook with Internet access. Check GPU_COUNT before starting.
Use only approved documents. No PDF dataset, tunnel, public listener or team API key is needed.
Running all cells with the defaults only prepares the temporary environment.
The next cell contains worker source, validated settings, dependency lock and public certificate.
""")
    add(
        f'BUNDLE_SHA256 = "{hashlib.sha256(data).hexdigest()}"\nARCHIVE = "{base64.b64encode(data).decode()}"',
        True,
    )
    add(
        "## 1. Install the isolated Python 3.12 GPU environment\nThis downloads the locked dependencies. Model weights are fetched on first worker startup."
    )
    cells[1]["metadata"] = {"jupyter": {"source_hidden": True}, "collapsed": True}
    add(SETUP, True)
    add(
        f"Profile A by default. Bounded document previews require gateway support. Baseline SHA-256 `{config.resolve().settings.fingerprint}`. "
        f"Default GPU count {config.kaggle.default_gpus}, maximum {config.kaggle.max_gpus}."
    )
    add(RUNNER, True)
    add("""## 2. Optional gateway preflight
Wait until the gateway supports Kaggle and the operator has issued a fresh grant.
Attach the session credential through Kaggle Secrets as `EVOMIND_KAGGLE_SESSION`.
Enable the next cell to check TLS, worker authorization and the frozen model profile without registering or loading models.""")
    add('CHECK_GATEWAY = False\nif CHECK_GATEWAY:\n    run_worker("preflight")', True)
    add("""## 3. Optional worker session
Set START_WORKER only for an approved session. The worker checks the gateway again,
loads the model on each GPU and verifies its identity before registration.
Select two only after the one-GPU trial. Keep this cell running for the session.
Interrupt it to stop. Re-registration requires a new operator grant.""")
    add(
        f'START_WORKER = False\nGPU_COUNT = {config.kaggle.default_gpus}\nif START_WORKER:\n    run_worker("run", GPU_COUNT)',
        True,
    )
    output.write_text(
        json.dumps(
            dict(
                nbformat=4,
                nbformat_minor=5,
                cells=cells,
                metadata=dict(
                    kernelspec=dict(
                        display_name="Python 3", language="python", name="python3"
                    )
                ),
            ),
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
