"""Public expectations from the accepted Local deployment and Core's Kaggle client."""

import base64
import hashlib
import io
import json
import ssl
from pathlib import Path
from zipfile import ZipFile

from services.paddle.kaggle import notebook, transport
from services.paddle.worker import page_response
from tests.fixtures import _NATIVE_BLOCKS, _SETTINGS, recording_pipeline
from tests.gateway import IDENTITY, JOB, NOTEBOOK, OWNER, SESSION, TEAM, WORKER, Rig
from tests.pages import PNG, _headers, _result, _sha


def test_notebook_uses_the_reviewed_public_certificate() -> None:
    assert transport.ORIGIN == "https://ocr.kitsuracloud.com:9443"
    with ZipFile(io.BytesIO(notebook.bundle())) as bundle:
        pem = bundle.read("kitsura-ocr.crt").decode("ascii")
    assert pem.count("-----BEGIN") == 1
    der = ssl.PEM_cert_to_DER_cert(pem)
    assert hashlib.sha256(der).hexdigest() == (
        "b33392fab02ee56440fe74148f96eb7c00d3e4103953d3734e27f2c91c807181"
    )


def test_both_identity_endpoints_match_the_frozen_manifest(rig: Rig) -> None:
    expected = json.loads(Path(__file__).with_name("expected-model.json").read_bytes())
    rig.issue()
    assert rig.pulse(rig.register(1), free=1) == 200
    for endpoint in ("/identity", IDENTITY):
        response = rig.client.get(endpoint, headers=TEAM)
        assert response.status_code == 200
        assert response.json() == expected
        assert response.headers["X-Model-Digest"] == expected["models"][0]["digest"]


def test_local_preserves_native_page_and_predicts_once(tmp_path: Path) -> None:
    recorded = tmp_path / "page.png"
    pipeline, _ = recording_pipeline(recorded)
    body = {
        "file": base64.b64encode(PNG).decode("ascii"),
        "fileType": 1,
        "useLayoutDetection": True,
        "useDocOrientationClassify": False,
        "useDocUnwarping": False,
        "temperature": 0,
    }
    code, raw = page_response(pipeline, json.dumps(body).encode(), "5")
    assert code == 200
    assert recorded.read_bytes() == PNG
    page = {"parsing_res_list": _NATIVE_BLOCKS, "model_settings": _SETTINGS}
    assert json.loads(raw) == {
        "errorCode": 0,
        "errorMsg": "Success",
        "result": {"layoutParsingResults": [{"prunedResult": page}]},
    }


def test_sparse_kaggle_result_is_bound_and_replayable_until_ack(rig: Rig) -> None:
    """Resume only page 15 and verify the complete result as Core sees it."""
    c = rig.client
    rig.issue()
    generation = rig.register(1)
    assert rig.pulse(generation, free=1) == 200
    worker = NOTEBOOK | {
        "X-OCR-Generation": generation,
        "X-OCR-Session": SESSION.split("/")[-1],
    }
    manifest = rig.manifest() | {"requested_indices": [14]}
    response = c.put(JOB, headers=OWNER, json=manifest)
    assert response.status_code == 201
    assert response.json()["requested_indices"] == [14]
    page = JOB + "/pages/14"
    assert c.put(page, headers=_headers(), content=PNG).status_code == 201
    claim = WORKER + "/claims/" + "a" * 32
    assert c.put(claim, headers=worker, json={"slot": 0}).json()["page_index"] == 14
    assert c.get(claim + "/input", headers=worker).content == PNG
    data = _result()
    metadata = worker | {
        "Content-Type": "application/json",
        "X-GPU-Slot": "0",
        "X-Model-Digest": transport.FROZEN.digest,
        "X-Inference-Ms": "13",
        "X-PNG-SHA256": _sha(PNG),
        "X-Result-SHA256": _sha(data),
    }
    assert c.put(claim + "/result", headers=metadata, content=data).status_code == 204
    for _ in range(2):
        result = c.get(page + "/result", headers=OWNER)
        assert result.status_code == 200
        assert result.json() == {
            "job_id": JOB.split("/")[-1],
            "page_index": 14,
            "model_digest": transport.FROZEN.digest,
            "png_sha256": _sha(PNG),
            "result_sha256": _sha(data),
            "inference_ms": 13,
            "slot": 0,
            "page": json.loads(data),
        }
    ack = {"result_sha256": _sha(data)}
    assert c.put(page + "/ack", headers=OWNER, json=ack).status_code == 204
    receipt = c.put(JOB + "/complete", headers=OWNER).json()
    assert receipt["state"] == "complete"
    assert receipt["acknowledged_indices"] == [14]
    assert receipt["missing_indices"] == []
