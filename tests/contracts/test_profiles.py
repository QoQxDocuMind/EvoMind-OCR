"""Resolve each locked target without installing the CUDA environments."""

import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from services.paddle.kaggle.transport import FROZEN

ROOT = Path(__file__).resolve().parents[2]


def _packages(project: str, target: str, python: str, *groups: str) -> dict[str, str]:
    output = subprocess.run(
        [
            "uv",
            "tree",
            "--locked",
            "--offline",
            "--color",
            "never",
            "--project",
            project,
            "--python-platform",
            target,
            "--python-version",
            python,
            *groups,
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    ).stdout
    packages = dict(re.findall(r"([\w.-]+)(?:\[[^\]]+\])? v([\w.+-]+)", output))
    assert "pydantic" in packages, "Expected a resolved dependency tree"
    return packages


@pytest.mark.parametrize(
    ("project", "target", "python", "groups", "cuda", "cublas", "cudnn", "wheel"),
    [
        (
            "environments/windows-gpu",
            "x86_64-pc-windows-msvc",
            "3.13",
            (),
            "12.9.37",
            "12.9.0.13",
            "9.9.0.52",
            "cp313-cp313-win_amd64.whl",
        ),
        (
            "services/paddle",
            "x86_64-unknown-linux-gnu",
            "3.12",
            ("--no-default-groups", "--group", "gpu", "--group", "kaggle"),
            "12.6.77",
            "12.6.4.1",
            "9.5.1.17",
            "cp312-cp312-linux_x86_64.whl",
        ),
    ],
)
def test_gpu_profile(
    project: str,
    target: str,
    python: str,
    groups: tuple[str, ...],
    cuda: str,
    cublas: str,
    cudnn: str,
    wheel: str,
) -> None:
    versions = _packages(project, target, python, *groups)
    assert "paddlepaddle" not in versions
    assert versions["nvidia-cuda-runtime-cu12"] == cuda
    assert versions["nvidia-cublas-cu12"] == cublas
    assert versions["nvidia-cudnn-cu12"] == cudnn
    if "kaggle" in groups:
        assert versions["httpx"] == "0.28.1"
        assert versions["huggingface-hub"] == "2.4.0"
    for pin in FROZEN.runtime.split(";"):
        name, version = pin.split("==")
        assert versions[name] == version

    lock = tomllib.loads((ROOT / project / "uv.lock").read_text(encoding="utf-8"))
    (engine,) = (pkg for pkg in lock["package"] if pkg["name"] == "paddlepaddle-gpu")
    channel = "cu" + "".join(cuda.split(".")[:2])
    assert engine["source"]["registry"].endswith(f"/stable/{channel}/")
    assert any(
        f"/{channel}/" in asset["url"] and asset["url"].endswith(wheel)
        for asset in engine["wheels"]
    )


def test_test_profile_excludes_gpu_and_inference_packages() -> None:
    lock = tomllib.loads(
        (ROOT / "environments/test/uv.lock").read_text(encoding="utf-8")
    )
    names = {package["name"] for package in lock["package"]}
    assert "pytest" in names
    assert not any(name.startswith(("nvidia-", "paddle")) for name in names)
