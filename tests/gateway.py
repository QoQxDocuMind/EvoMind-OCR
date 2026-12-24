"""In-process Kaggle gateway shared by protocol and worker tests."""

import hashlib
import json
from functools import partial
from pathlib import Path

from starlette.testclient import TestClient

from services.paddle.https_service import PaddleHTTPS
from services.paddle.kaggle.transport import FROZEN
from services.paddle.kaggle_api import KaggleAPI
from services.paddle.kaggle_slot import Grant, KaggleSlot
from services.paddle.worker import ManagedPagePipeline
from tests.fixtures import recording_pipeline

BASE = "/kaggle/v1"
WORKER = BASE + "/worker"
PREFLIGHT = WORKER + "/preflight"
SESSION = WORKER + "/sessions/" + "a" * 32
PULSE = SESSION + "/heartbeat"
STATUS = BASE + "/status"
IDENTITY = BASE + "/identity"
JOB = BASE + "/jobs/" + "b" * 32
TEAM = {"Authorization": "Bearer fixture-team"}
NOTEBOOK = {"Authorization": "Bearer fixture-notebook"}
OWNER = {**TEAM, "X-OCR-Reservation": "x" * 43, "X-Request-Timeout-Seconds": "600"}
MODEL = FROZEN
TEAM_HASH = hashlib.sha256(b"fixture-team").digest()


class Rig:
    """Keep all client state, grant files and simulated clocks local to a test."""

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "auth").mkdir()
        self.grant = root / "auth/kaggle-session.json"
        self.now = 1_800_000_000.0
        self.slot = KaggleSlot(root)
        self.pipeline = ManagedPagePipeline(
            partial(recording_pipeline, root / "fake.png"),
            identity=MODEL,
            log_file=root / "unused.log",
        )
        self.app = PaddleHTTPS(
            self.pipeline, TEAM_HASH, pause_file=root / "paused", kaggle_slot=self.slot
        )
        self.client = TestClient(self.app, base_url="https://testserver")

    def worker_status(self) -> dict[str, dict[str, object]]:
        """Read the host snapshot directly, without a desktop installation."""
        data = json.loads((self.root / "kaggle-worker-status.json").read_bytes())
        return {row["worker_id"]: row for row in data["workers"]}

    def restart(self) -> None:
        self.slot = KaggleSlot(self.root)
        self.app.kaggle = KaggleAPI(self.slot, TEAM_HASH)

    def issue(
        self,
        token: str = "fixture-notebook",
        duration: int = 3600,
        *,
        reusable: bool = False,
    ) -> None:
        self.grant.write_bytes(
            Grant(
                token_sha256=hashlib.sha256(token.encode()).hexdigest(),
                issued_at=int(self.now),
                expires_at=int(self.now) + duration,
                reusable=reusable,
            )
            .model_dump_json()
            .encode()
        )

    def status(self) -> str:
        response = self.client.get(STATUS, headers=TEAM)
        assert (
            response.status_code == 200
            and response.headers["cache-control"] == "no-store"
        )
        assert response.json()["accepting_jobs"] == (
            response.json()["status"] == "ready"
        )
        return str(response.json()["status"])

    def report(self, count: int = 2) -> dict[str, object]:
        return {
            "protocol": 1,
            "gateway_instance": self.slot.instance,
            "session_id": "a" * 32,
            "devices": [
                {
                    "slot": i,
                    "device_id": f"GPU-{i}",
                    "name": "Tesla T4",
                    "loaded": True,
                    "model_digest": MODEL.digest,
                }
                for i in range(count)
            ],
            "model": MODEL.model_dump(),
            "use_chart_recognition": False,
        }

    def manifest(self) -> dict[str, object]:
        return {
            "gateway_instance": self.slot.instance,
            "document_sha256": "2" * 64,
            "effective_source_sha256": "3" * 64,
            "render_profile_sha256": "4" * 64,
            "expected_model_digest": MODEL.digest,
            "source_page_count": 15,
            "requested_indices": [13, 14],
        }

    def register(self, count: int = 2) -> str:
        result = self.client.put(SESSION, headers=NOTEBOOK, json=self.report(count))
        assert result.status_code == 201
        assert result.json()["gpu_count"] == count
        return str(result.json()["generation"])

    def pulse(
        self, generation: str, seq: int = 1, free: int = 2, healthy: bool = True
    ) -> int:
        return self.client.put(
            PULSE,
            headers=NOTEBOOK,
            json={
                "generation": generation,
                "sequence": seq,
                "available_slots": free,
                "healthy": healthy,
            },
        ).status_code
