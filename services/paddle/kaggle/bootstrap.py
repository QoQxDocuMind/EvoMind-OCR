"""Linux setup and launch helpers for a verified worker snapshot."""

import hashlib
import io
import os
import platform
import re
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[3]
project = root / "services" / "paddle"
python = project / ".venv" / "bin" / "python"
env = {
    key: os.environ[key]
    for key in (
        "HOME",
        "PATH",
        "LANG",
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "CUDA_HOME",
        "CUDA_PATH",
        "TMPDIR",
    )
    if key in os.environ
}
env.update(
    PYTHONNOUSERSITE="1",
    PYTHONUTF8="1",
    UV_CACHE_DIR=str(root / "uv-cache"),
    UV_PYTHON_INSTALL_DIR=str(root / "python"),
    UV_HTTP_TIMEOUT="180",
)


def install() -> None:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("This environment requires Linux x86-64.")
    url = "https://files.pythonhosted.org/packages/15/19/b35928e55307beb69b60b88446df3cb8d7ff3ba0993fc2214a43266c17d1/uv-0.9.27-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    with urllib.request.urlopen(url, timeout=90) as response:
        wheel = response.read()
    if (
        hashlib.sha256(wheel).hexdigest()
        != "79939f7e92d707fb84933509df747d1b88b00d94ebe41f3a1e30916cc33c7307"
    ):
        raise RuntimeError("uv checksum mismatch")
    uv = root / "uv"
    with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
        uv.write_bytes(archive.read("uv-0.9.27.data/scripts/uv"))
    uv.chmod(0o700)
    del wheel
    subprocess.run(
        [
            str(uv),
            "sync",
            "--locked",
            "--project",
            str(project),
            "--python",
            "3.12",
            "--no-default-groups",
            "--group",
            "gpu",
            "--group",
            "kaggle",
        ],
        cwd=root,
        env=env,
        check=True,
    )
    subprocess.run(
        [
            str(python),
            "-c",
            "from services.paddle.kaggle import coordinator; import PIL, httpx; "
            "from services.paddle.config import load_config; load_config().resolve()",
        ],
        cwd=root,
        env=env,
        check=True,
    )
    print("Python environment ready.")


def install_server() -> None:
    """Keep vLLM's PyTorch and CUDA libraries separate from Paddle's."""
    uv = str(root / "uv")
    server = root / "server-env"
    exe = str(server / "bin/python")
    if not Path(exe).exists():
        subprocess.run(
            [uv, "venv", "--python", str(python), str(server)],
            cwd=root,
            env=env,
            check=True,
        )
    subprocess.run(
        [
            uv,
            "pip",
            "sync",
            "--python",
            exe,
            "--require-hashes",
            "--no-build",
            "--strict",
            str(project / "kaggle/server.txt"),
        ],
        cwd=root,
        env=env,
        check=True,
    )
    subprocess.run(
        [
            exe,
            "-c",
            "from importlib.metadata import version; "
            "assert version('vllm') == '0.19.0' and version('paddlex') == '3.8.0'; "
            "from paddlex.inference.genai.server import main; import torch; "
            "assert torch.cuda.is_available(), 'Enable a GPU accelerator in Kaggle'",
        ],
        cwd=root,
        env=env,
        check=True,
    )
    print("PaddleX and vLLM server environment ready.")


def prepare_checkpoints(timeout: int) -> None:
    subprocess.run(
        [str(python), "-m", "services.paddle.kaggle.checkpoints"],
        cwd=root,
        env=env,
        check=True,
        timeout=timeout,
    )
    print("Both checkpoints and runtime match the frozen identity.")


def run_worker(mode: str, gpu_count: int) -> None:
    if mode not in ("preflight", "run") or gpu_count not in (1, 2):
        raise ValueError("Choose preflight or run and one or two devices")
    from importlib import import_module

    try:
        credential = (
            import_module("kaggle_secrets")
            .UserSecretsClient()
            .get_secret("EVOMIND_KAGGLE_WORKER_KEY")
        )
    except Exception:
        raise RuntimeError(
            "Attach EVOMIND_KAGGLE_WORKER_KEY in Kaggle Secrets."
        ) from None
    if not isinstance(credential, str) or not re.fullmatch(
        r"evwk_[a-f0-9]{32}_[A-Za-z0-9_-]{43}", credential
    ):
        raise RuntimeError("Use the individual worker key, not a team or session key.")
    command = [str(python), "-m", "services.paddle.kaggle", mode]
    if mode == "run":
        command.extend(["--gpus", str(gpu_count)])
    with subprocess.Popen(
        command, cwd=root, env=env, stdin=subprocess.PIPE, start_new_session=True
    ) as process:
        try:
            process.communicate(input=credential.encode("ascii"))
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                import signal

                if sys.platform == "win32":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
        finally:
            del credential
        if process.returncode:
            raise RuntimeError("Worker stopped. Check the sanitized message above.")
