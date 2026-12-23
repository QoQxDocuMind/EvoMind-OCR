# Private Kaggle worker

The notebook is an outbound client of the existing shared PaddleOCR service.
It never opens a listener. Each teammate's Core still owns the original PDF,
rendering, durable results and resume decisions. The worker sees assigned page
images and may run one page per GPU. Treat those images as sensitive.

## Build and review

Run the following command from the repository root. Keep the generated
notebook outside the repository.

```powershell
uv run --locked --project environments/test python -m services.paddle.kaggle.notebook "$env:TEMP\EvoMind-Kaggle.ipynb"
```

The generated notebook embeds a compressed allowlist of worker code, service
contracts, validated settings, the Paddle project lock and the public certificate.
Rebuild and reimport after a settings, code, lockfile or certificate change.
Profile A is the baseline. This notebook also negotiates optional
[document previews](../HTTPS.md#kaggle-previews). Once both ends support
them, changing prediction arguments on a document needs no notebook rebuild.
The generator serializes typed values and drops TOML comments. There are no model weights, private keys,
sample documents or notebook outputs in the bundle. Review the source files
before importing a notebook. The bundled checksum detects accidental corruption.

## Private session

1. Use a private notebook in an environment authorized for this workload.
   Check the provider's terms and your team's document policy before enabling
   shared processing. Select Linux x86-64, Internet access and one GPU initially.
   Import the generated notebook. No dataset or tunnel is required.
2. Keep both switches false on the first run. The setup cell verifies a pinned
   uv bootstrap, installs Python 3.12 and the locked GPU and Kaggle groups
   into a temporary project, and checks imports. The kernel environment stays
   separate. Reuse the same setup for the current session. Running the setup cell
   again allocates another installation.
3. **Stop here until the matching gateway has been reviewed and enabled.**
   The existing Step 6 service cannot accept these worker routes. An operator
   must create an expiring grant as described in [the service guide](../HTTPS.md).
   Use a fresh, random URL-safe worker token with at least 32 bytes of entropy.
   Only the verifier and issue/expiry times go in the gateway grant. Never send
   the team API key or a certificate private key to the notebook.
4. Attach the matching secret under `EVOMIND_KAGGLE_SESSION` through
   [Kaggle Secrets](https://raw.githubusercontent.com/Kaggle/docker-python/main/patches/kaggle_secrets.py).
   Set `CHECK_GATEWAY = True` and run that cell only. This checks outbound
   HTTPS to `https://ocr.kitsuracloud.com:9443/kaggle/v1/worker/preflight`,
   worker authorization, grant lifetime and model identity. It cannot claim a
   job. If it fails, check the issuer, expiry, certificate and network access.
   Keep verification on and the hostname and port unchanged.
5. For an approved session, set `START_WORKER = True` with `GPU_COUNT = 1`
   and run the last cell. Startup repeats preflight and downloads checkpoints
   through the existing Paddle loader into the temporary cache. Allow time
   for these downloads. One device can spend up to 600 seconds loading.
   The grant must fit within the configured session cap. Allow more than
   600 seconds remaining after model loading for registration and one attempt.
6. Every child selects one NVIDIA UUID before Paddle import, verifies CUDA
   visibility and reports the actual checkpoint and runtime identity. The
   first successful heartbeat permits admission. Two GPUs are opt-in only
   after the one-device trial. Selecting two requires both devices to pass.
   A single-page job uses one GPU.
7. Keep the session cell running only for approved work. Interrupt it to stop.
   The coordinator reaps children and attempts to unregister. If connectivity
   disappears, the gateway fences the old generation after 45 seconds of
   heartbeat silence. Revoke the grant on the PC when finished. A new session
   requires a fresh grant. End the notebook session to release its temporary
   environment and model cache.

## Execution and verification

- The GPU child uses the same PaddleFactory as Local. PP-DocLayoutV4 stays
  enabled, layout merging disabled and generation capped at 4,096 tokens.
  The native page keeps optional block data. The child drops its temporary
  input path and per-image page index. The gateway supplies the original index.
- GPU claims, downloads and result writes use bounded retries with stable IDs.
  Heartbeats are independent of inference. A stop instruction or deadline can
  kill the native process. The replacement must verify the model again before
  polling. Terminal assignment errors are handled by the gateway's one-retry rule.
- A session credential goes to the coordinator via stdin. Child processes do
  not need a credential. Do not print notebook secrets, OCR pages or raw errors.
- The production launcher accepts no alternate destination. Run the offline
  tests using the [repository test command](../../../README.md#check-the-extraction).
  They use simulated GPUs. A T4 trial must still confirm egress, dependency
  installation, checkpoint equality and actual inference on approved data.
