# Private Kaggle worker

The notebook is an outbound client of the existing shared PaddleOCR service.
It never opens a listener. Each teammate's Core still owns the original PDF,
rendering, durable results and resume decisions. The worker sees assigned page
images and may run one page per GPU. Treat those images as sensitive.

## Run on Kaggle

1. Request the four-cell notebook privately from your operator. Import it into
   a **private** Kaggle notebook. Enable Internet and select a GPU. Check the
   provider's terms and your team's document policy first.
2. Ask the host operator for your [individual key](../HTTPS.md#operator-controls).
   In **Add-ons → Secrets**, save it as `EVOMIND_KAGGLE_WORKER_KEY` and enable
   it for the notebook. Never paste keys into cells or use the team's Core API key.
3. Click **Run All**. No dataset, tunnel, ZIP upload or GitHub login is needed.
   Keep the final cell running. Wait for **Ready** in the host manager before
   submitting an approved document with Kaggle selected.

| Cell | What it does |
| --- | --- |
| 1 | Sets `GPU_COUNT = 1` by default and identifies the pinned commit and gateway. |
| 2 | Fetches only required files from that commit over HTTPS and verifies their combined SHA-256 before running the bootstrap. |
| 3 | Installs a verified uv bootstrap, Python 3.12 and locked GPU packages in an isolated directory. Verifies the two pinned model snapshots. |
| 4 | Reads the Kaggle secret, exchanges it for a session and runs one worker. |

For a connection check without loading models, set `START_WORKER = False`
and `CHECK_GATEWAY = True` in cell 1 and run cells 1–3. This still installs
the isolated environment. It checks the key, availability and profile without
issuing a session or reserving a slot. For a normal run, restore the defaults
and run cells 1, 3 and 4. Cell 2 creates a new temporary installation each time.

Allow up to 600 seconds for checkpoint preparation and 600 seconds per GPU
load. Each GPU must match the frozen identity. A single-page job uses one GPU.
The pool supports six concurrent notebooks, one per individual key. Each
worker runs one document at a time. Never reuse another operator's secret.
The same notebook also works with older single-worker gateways.
Interrupt cell 4 after the current
document finishes to stop. Wait up to 45 seconds after an abrupt disconnect.
End the Kaggle session to release its temporary environment and model cache.

With two visible GPUs, set `GPU_COUNT = 2` and rerun **cells 1 and 4** after
stopping the old worker. To restart without changing GPU count, rerun cell 4
alone. A personal key lasts 90 days unless rotated or revoked. Each launch
receives a fresh session lasting at most one hour. No background renewal runs.

## Worker updates

The launcher pins a full commit of this repository, not a moving branch or a
release ZIP. Internet access to `raw.githubusercontent.com` is required.
The verified files include worker code, TOML settings, dependency lock and
the public gateway certificate. Local edits and subsequent pushes do not
change a running or reimported notebook.

After reviewing worker, settings, certificate or lock changes, the operator
must generate and privately distribute a new launcher for the intended commit.
Do not publish notebooks or desktop tools in Git or GitHub Releases. If a
download fails, check Internet access and retry cell 2. If verification fails,
stop and ask for a fresh launcher; never disable the check.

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
