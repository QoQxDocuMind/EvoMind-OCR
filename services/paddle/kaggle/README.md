# Private Kaggle worker

The notebook is an outbound client of the existing shared PaddleOCR service.
Each selected GPU has a private vLLM listener bound to 127.0.0.1. No public tunnel or inbound gateway access is needed. Each teammate's Core still owns the original PDF,
rendering, durable results and resume decisions. The worker sees assigned page
images and may run one page per GPU. Treat those images as sensitive.

## Run on Kaggle

1. Request the four-cell notebook privately from your operator. Import it into
   a **private** Kaggle notebook. Enable Internet and select a GPU. Check the
   provider's terms and your team's document policy first.
2. Ask the host operator for your [individual key](../HTTPS.md#operator-controls).
   In **Add-ons â†’ Secrets**, save it as `EVOMIND_KAGGLE_WORKER_KEY` and enable
   it for the notebook. Never paste keys into cells or use the team's Core API key.
3. Click **Run All**. No dataset, tunnel, ZIP upload or GitHub login is needed.
   Keep the final cell running. Wait for **Ready** in the host manager before
   submitting an approved document with Kaggle selected.

| Cell | What it does |
| --- | --- |
| 1 | Sets `GPU_COUNT = 1` by default and identifies the pinned commit and gateway. |
| 2 | Downloads the worker, configuration, public certificate and locks from the pinned commit. Verifies their combined SHA-256 before running any downloaded code. |
| 3 | Installs a verified uv bootstrap, Python 3.12 and locked GPU packages in separate Paddle and vLLM environments. Verifies the two pinned model snapshots. |
| 4 | Reads the Kaggle secret, exchanges it for a session and starts one always-warm vLLM 0.19.0 server and layout process per selected GPU. Registration waits for model and health checks. |

For a connection check without loading models, set `START_WORKER = False`
and `CHECK_GATEWAY = True` in cell 1 and run cells 1â€“3. This still installs
the isolated environment. It checks the key, availability and profile without
issuing a session or reserving a slot. For a normal run, restore the defaults
and run cells 1, 3 and 4. Cell 2 creates a new temporary installation each time.

Allow up to 600 seconds for checkpoint preparation and 600 seconds per GPU
load. Each GPU must match the frozen identity. A single-page job uses one GPU.
The pool supports six concurrent notebooks, one per individual key. Each
worker runs one document at a time. Never reuse another operator's secret.
Use the matching gateway identity. The older native notebook cannot join this release.
Interrupt cell 4 after the current document finishes to stop. Wait up to 45 seconds after an abrupt disconnect.
End the Kaggle session to release its temporary environment and model cache.

With two visible GPUs, set `GPU_COUNT = 2` and rerun **cells 1 and 4** after
stopping the old worker. To restart without changing GPU count, rerun cell 4
alone. A personal key lasts 90 days unless rotated or revoked. Each launch
receives a fresh session lasting at most one hour. No background renewal runs.

## Worker updates

Each private notebook pins a full commit ID and the combined SHA-256 of its allowlisted files.
Enable Internet access to `raw.githubusercontent.com`, package indexes, model downloads and the gateway.
Later pushes do not change an existing notebook. If a download fails, rerun cell 2.
If checksum verification fails, request a fresh private copy.
The SHA-256 check detects accidental changes. Import only a trusted operator copy.
Rebuild the private notebook after changing the worker, settings, certificate or
dependency locks. Never publish notebooks, private logs or operator tools.

The layout environment uses the GPU and Kaggle groups of the Paddle lock.
The server environment uses `server.txt` with hashes. Regenerate it from the
repository root after reviewing changes to `server.in`.

```sh
uv pip compile services/paddle/kaggle/server.in --python-version 3.12 --python-platform x86_64-manylinux_2_35 --generate-hashes --only-binary :all: --no-header -o services/paddle/kaggle/server.txt
```

The T4 configuration uses FP16, a 60% vLLM memory target, and loopback ports
starting at `local.recognition_port`. Check the private per-slot startup log
if a server fails. Do not share raw logs or upload the temporary directory.

Profile A is the baseline; [document previews](../HTTPS.md#kaggle-previews)
can override supported settings without a new pin.

## Execution and verification

- The GPU child uses the same PaddleFactory as Local. PP-DocLayoutV4 stays
  enabled, layout merging disabled and generation capped at 4,096 tokens.
  The native page keeps optional block data. The child drops its temporary
  input path and per-image page index. The gateway supplies the original index.
- GPU claims, downloads and result writes use bounded retries with stable IDs.
  Heartbeats are independent of inference. A stop instruction or deadline can
  kill the native process. The replacement must verify the model again before
  polling. Terminal assignment errors are handled by the gateway's one-retry rule.
- The individual worker key goes to the coordinator via stdin. GPU children do
  not need a credential. Do not print notebook secrets, OCR pages or raw errors.
- The production launcher accepts no alternate destination. Run the offline
  tests using the [repository test command](../../../README.md#check-the-extraction).
  They use simulated GPUs. A T4 trial must still confirm egress, dependency
  installation, checkpoint equality and actual inference on approved data.
