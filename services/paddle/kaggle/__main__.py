"""Private operator entry point. Receive a short-lived secret on stdin only."""

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from services.paddle.config import load_config
from services.paddle.kaggle.coordinator import Coordinator, preflight
from services.paddle.kaggle.gpu import Engine, ProcessEngine, discover
from services.paddle.kaggle.transport import client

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
    if (
        not token.isascii()
        or not token.isprintable()
        or " " in token
        or not 32 <= len(token) <= 1024
    ):
        raise ValueError("Invalid session credential")
    root = Path(__file__).resolve().parents[3]
    async with client(root / "kitsura-ocr.crt", token) as session:
        info = await preflight(session)
        LOG.info("Verified worker access and gateway model profile")
        if args.mode == "preflight":
            return
        devices = discover(args.gpus)
        with TemporaryDirectory(prefix="evomind-pages-") as scratch:
            engines: list[Engine] = [
                ProcessEngine(device, root / "cache", Path(scratch))
                for device in devices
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
    except Exception as exc:
        LOG.error(
            "Worker stopped (%s). Check the grant, certificate, GPU and locked model profile.",
            type(exc).__name__,
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
