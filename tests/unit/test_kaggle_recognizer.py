"""Exercise the private notebook launch path without a GPU or operator key."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest

from services.paddle.config import load_config
from services.paddle.kaggle import recognizer
from services.paddle.kaggle.gpu import GPU, ProcessEngine
from services.paddle.lifecycle import MODEL
from services.paddle.worker import FROZEN


@pytest.mark.parametrize("count", [1, 2])
def test_notebook_gpu_routing(monkeypatch, tmp_path, count):
    devices = [
        GPU(uuid=f"GPU-00000000-0000-0000-0000-{i:012d}", name="Tesla T4")
        for i in range(2)
    ]
    monkeypatch.setattr(
        recognizer, "inventory", lambda: {"0": devices[1], "1": devices[0]}
    )
    monkeypatch.setattr(recognizer, "socket", MagicMock())
    monkeypatch.setattr(recognizer.os, "killpg", Mock(), raising=False)
    monkeypatch.setattr(recognizer.signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(ProcessEngine, "load", AsyncMock(return_value=FROZEN))
    monkeypatch.setattr(ProcessEngine, "alive", lambda self: True)
    servers = [
        Mock(pid=i + 1, returncode=None, wait=AsyncMock(return_value=0))
        for i in range(count)
    ]
    launch = AsyncMock(side_effect=servers)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    client = httpx.AsyncClient

    def respond(request):
        assert request.url.host == "127.0.0.1"
        assert request.url.path in ("/health", "/v1/models")
        return httpx.Response(200, json={"data": [{"id": MODEL}]})

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
    )

    async def run():
        engines = []
        for i in range(count):
            engine = recognizer.NotebookEngine(
                devices[i], tmp_path / "cache", tmp_path, i
            )
            engines.append(engine)
            assert await engine.load() == FROZEN
            assert engine.alive()
            args, kwargs = launch.call_args_list[i]
            assert args[args.index("--port") + 1] == str(
                load_config().local.recognition_port + i
            )
            assert args[args.index("--host") + 1] == "127.0.0.1"
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == str(1 - i)
            assert kwargs["start_new_session"]
            assert (
                json.loads(engine.path.with_suffix(".yaml").read_text())["dtype"]
                == "float16"
            )
        for engine in engines:
            await engine.close()
            assert not engine.alive()
            assert not engine.path.with_suffix(".yaml").exists()

    asyncio.run(run())
    assert launch.await_count == count
    assert all(s.wait.await_count for s in servers)


def test_reject_wrong_server_model(monkeypatch, tmp_path):
    device = GPU(uuid="GPU-00000000-0000-0000-0000-000000000000", name="Tesla T4")
    engine = recognizer.NotebookEngine(device, tmp_path / "cache", tmp_path, 0)
    engine.server = Mock(returncode=None)
    client = httpx.AsyncClient

    def respond(request):
        return httpx.Response(200, json={"data": [{"id": "other"}]})

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
    )
    with pytest.raises(ValueError, match="Unexpected recognition model"):
        asyncio.run(engine._wait_ready())
