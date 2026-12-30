"""Private operator entry point. Receive the individual worker key on stdin."""

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from services.paddle.config import load_config
from services.paddle.kaggle.coordinator import Coordinator, exchange, preflight
from services.paddle.kaggle.gpu import Engine, discover
from services.paddle.kaggle.recognizer import NotebookEngine
from services.paddle.kaggle.transport import RejectedError, client
from services.paddle.worker_keys import KEY_PATTERN

LOG = logging.getLogger(__name__)


async def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "run"))
    config = load_config()
    settings = config.kaggle
    parser.add_argument(
        "--gpus",
        type=int,
        choices=range(1, settings.max_gpus + 1),
        default=settings.default_gpus,
    )
    args = parser.parse_args()
    settings.check_capacity(args.gpus, config.limits.document_seconds)
    task = asyncio.current_task()
    if task and sys.platform == "linux":
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    token = sys.stdin.readline(1025).strip()
    if not KEY_PATTERN.fullmatch(token):
        raise ValueError("Invalid individual worker key")
    root = Path(__file__).resolve().parents[3]
    certificate = root / "kitsura-ocr.crt"
    async with client(certificate, token, exchange_only=True) as bootstrap:
        if args.mode == "preflight":
            await preflight(bootstrap, worker_key=True)
            LOG.info("Verified worker key and model profile. No session started.")
            return
        devices = discover(args.gpus)
        info = await exchange(bootstrap)
    del token, bootstrap
    async with client(certificate, info.session_token) as session:
        LOG.info("Temporary session authorized. Verifying GPU(s).")
        with TemporaryDirectory(prefix="evomind-pages-") as scratch:
            engines: list[Engine] = [
                NotebookEngine(device, root / "cache", Path(scratch), slot)
                for slot, device in enumerate(devices)
            ]
            await Coordinator(session, engines, settings).run(info)


def main() -> None:
    """Exit without emitting HTTP bodies, tokens or native exceptions."""
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("services.paddle.kaggle").setLevel(logging.INFO)
    LOG.setLevel(logging.INFO)
    try:
        asyncio.run(_main())
    except (KeyboardInterrupt, asyncio.CancelledError):
        LOG.info("Worker stopped")
    except RejectedError as exc:
        hint = {
            401: "Check EVOMIND_KAGGLE_WORKER_KEY, expiry and revocation.",
            409: "Check key lifetime and worker identity, or wait for the prior worker to stop.",
        }.get(exc.code, "Check gateway status and worker configuration.")
        LOG.error("Worker stopped (HTTP %d). %s", exc.code, hint)
        raise SystemExit(1) from None
    except Exception as exc:
        LOG.error(
            "Worker stopped (%s). Check the grant, certificate, GPU and locked model profile.",
            type(exc).__name__,
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
