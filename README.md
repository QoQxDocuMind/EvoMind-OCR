# EvoMind-PaddleOCR

This repository owns the PaddleOCR HTTPS gateway, Local GPU worker and outbound Kaggle notebook worker. Each teammate runs EvoMind-Core separately. Core renders PDF pages, selects the backend, validates responses and keeps durable results.

The gateway exposes independent Local and Kaggle reservations. [Local FIFO admission](services/paddle/HTTPS.md#local-document-queue) allows one active document and six waiting by default. Kaggle keeps immediate admission. Both use PaddleOCR-VL 1.8 with PP-DocLayoutV4 enabled and `merge_layout_blocks=false`. The document limit is 600 seconds excluding Local queue wait. The Local worker unloads after five idle minutes.

## Service settings

[Review the TOML configuration](docs/configuration.md) and compare parsing profiles offline.
The HTTPS worker reads a snapshot at startup. The Kaggle notebook embeds validated settings at build time. Profile A remains the default. [Local](services/paddle/HTTPS.md#document-previews) and [Kaggle](services/paddle/HTTPS.md#kaggle-previews) previews accept bounded prediction settings for a single reservation without changing startup settings.

Use authenticated [`GET /capabilities`](services/paddle/HTTPS.md#backend-and-profile-discovery) to check profile support, Local queue space and Kaggle availability before reserving a document.

```powershell
uv run --locked --project environments/test python -m services.paddle.config
```

## Dependency profiles

Run commands from this repository root. Use uv 0.9.27 and Python 3.13 for local tests. The test project replaces the old requirements file and locks transitive dependencies too.

| Target | Project | Python | Selection |
| --- | --- | --- | --- |
| Windows x64, RTX 5060 Ti | [Windows GPU](environments/windows-gpu/pyproject.toml) | 3.13 | Default GPU group, CUDA 12.9, cuDNN 9.9.0.52 |
| Kaggle Linux x86-64 | [Notebook bundle](services/paddle/pyproject.toml) | 3.12 | GPU and Kaggle groups, CUDA 12.6, cuDNN 9.5.1.17 |
| Offline inference simulation and CI | [Tests](environments/test/pyproject.toml) | 3.13 | No Paddle, CUDA, GPU, host secrets or Core checkout |

The GPU profiles share PaddleOCR 3.8.0, PaddleX 3.8.0 and PaddlePaddle GPU 3.2.2. The notebook generator already bundles the Linux-compatible lock. Its setup disables the default CPU group. Do not sync that project into the Windows host environment.

## Check the extraction

```powershell
uv run --locked --project environments/test python -m pytest -q tests
```

The first run may download test packages. Tests use temporary credentials, loopback and in-process transports. They also invoke uv offline to check the selected dependencies for both GPU targets without installing either. The test project pins HTTPX for the actual worker transport and HTTPX2 for Starlette's test client.

[Contract tests](tests/contracts) cover the public certificate fingerprint, frozen model, authentication, native Local response, atomic reservations, sparse Kaggle results and acknowledgments. The [expected manifest](tests/contracts/expected-model.json) is the reviewed deployment identity. Update it only with a matching client and model review. Core owns its parsing, caching, recovery and client transport tests.

Inspect the selected package versions separately with these read-only commands.

```powershell
uv tree --locked --project environments/windows-gpu --python-platform x86_64-pc-windows-msvc --python-version 3.13
uv tree --locked --project services/paddle --python-platform x86_64-unknown-linux-gnu --python-version 3.12 --no-default-groups --group gpu --group kaggle
```

For Kaggle, [download the four-cell notebook](https://github.com/QoQxDocuMind/EvoMind-OCR/releases/download/kaggle-v1.0.0/EvoMind-Kaggle-v1.0.0.ipynb) and follow the [Kaggle guide](services/paddle/kaggle/README.md). It downloads and verifies the matching worker release automatically. Never paste a worker key into a cell.

## Host operation

On the home PC, double-click [Kaggle Keys.pyw](scripts/Kaggle%20Keys.pyw).
**Individual workers** issues 90-day keys for the updated gateway. The private
notebook exchanges a key for a session lasting up to one hour. Keep using
**Legacy session** with single-use keys on older gateways until rollout.
See [operator controls](services/paddle/HTTPS.md#operator-controls).

Read the [HTTPS and reservation guide](services/paddle/HTTPS.md) before starting a listener. The Windows scripts require an explicit `-Root` pointing to a separately provisioned host directory. Use a disposable root for development. Keep private TLS material, credentials, logs and caches outside Git. The certificate in `certs/` is public and is bundled under the worker's expected filename.

The Windows lock reproduces the reviewed host package versions. A deployment must stage a fresh environment and verify actual inference before switching. The existing launcher still uses the separately provisioned host root.

## Source and scope

Extracted from EvoMind-Core review tree `f8b583575418d39986d9ad247687792401a9d814` (Step 7E.1). The source includes pending work beyond the deployed Step 6 gateway. The package paths remain under `services.paddle` for spawned workers and notebook packaging.

The Windows production launcher and automated deployment remain outside this step. The HTTP development launcher in `services/paddle/service.py` has no authentication. Keep it on loopback.
