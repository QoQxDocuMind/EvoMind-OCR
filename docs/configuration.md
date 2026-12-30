# Reviewing PaddleOCR settings

Run these commands from the standalone repository root with Python 3.13 and uv. They validate the checkout and use simulated inference. They do not contact the home gateway, start a GPU worker or change live settings.

```powershell
uv run --locked --project environments/test python -m services.paddle.config
uv run --locked --project environments/test python -m pytest -q tests
```

The first command lists the settings fingerprints or exits with an error. The HTTPS entry point validates configuration once at startup. Kaggle uses the settings from the Git commit pinned in its private notebook. Ask the operator for an updated [private launcher](../services/paddle/kaggle/README.md) to pick up reviewed worker or settings changes. Neither process watches the checkout for edits.

## Worker settings

| When | What takes effect |
| --- | --- |
| HTTPS startup | Host and port defaults, visible device, CPU threads per child, request timeout, startup and idle unload. Explicit launcher arguments take precedence. The Windows loopback script exposes only device 0. |
| Kaggle startup | Default and maximum GPU counts, serial load budget, CPU threads per masked GPU, session cap, registration timeout and heartbeat interval. The grant must expire within the configured session cap. Each child sees its assigned GPU as `gpu:0`. |
| Model construction | Pipeline version, layout and recognition models, backend, threshold, NMS, deformation cutoffs and baseline switches. Each child initializes one model. |
| Every page | Explicit layout, preprocessing, recognition, formatting, deformation and merging flags, token budget, temperature and recognition crop pixel range. Kaggle also checks source image pixels and result bytes. |

The worker checks for per-page controls before reporting its loaded identity. It rejects a result if the native settings omit or contradict the required flags. A matching deformation flag shows the mode was enabled. It cannot prove a particular crop was corrected. [Document previews](../services/paddle/HTTPS.md#document-previews) pass a validated snapshot of the eleven prediction arguments with the source path. Each prediction supplies threshold, NMS and deformation cutoffs explicitly. The shared baseline stays fixed.

Gateway admission, authentication, transport limits, receipt lifetime and stale-session policy remain governed by the existing v1 code. Their corresponding TOML fields document and validate defaults for later integration. Changing those fields alone cannot reconfigure the gateway. The developer HTTP command retains its separate CPU and timeout defaults.

## File ownership

| File | Settings |
| --- | --- |
| [server.toml](../config/server.toml) | Loopback development listener, concurrency, keep-alive, authentication limits |
| [local.toml](../config/local.toml) | One visible GPU, one Local process, four CPU threads, 300-second startup, 300-second idle unload, six waiting documents and a 30-second renewable ticket |
| [kaggle.toml](../config/kaggle.toml) | One GPU by default, two maximum, two CPU threads per device, session and transfer limits |
| [limits.toml](../config/limits.toml) | 600-second attempt and request caps, 60-second upload cap and one bounded page retry |
| [model.toml](../config/model.toml) | Shared frozen full-page settings for both executors |
| [profiles](../config/profiles) | Eight named combinations of three parsing switches |

A deployment supplies the production bind address and host root. Keep private keys, verifiers, worker grants and documents out of these files. Only an ID can select a profile. The loader never treats an ID as a path. A missing selection uses A. Empty, unknown, disabled and duplicate IDs fail validation or selection.

An upload and page must fit within the remaining document budget. The [Local queue](../services/paddle/HTTPS.md#local-document-queue) accepts 1â€“32 waiters and ticket leases of 15â€“120 seconds. The seven-person default is six waiting plus one running. Core caps its own wait at 70 minutes. Preparing Kaggle devices happens before admission. The loader budgets 600 seconds per serial model load, 20 seconds for registration and one document within the one-hour grant. A 15-second heartbeat and 45-second stale threshold keep session health separate from inference. The 60-second grace permits retrieval only. The 900-second receipt lifetime never extends inference.

## Parsing comparison

| ID | Layout deformation | Merge blocks | Unwarp | Allowed use |
| --- | --- | --- | --- | --- |
| A | Off | Off | Off | Reviewed default |
| B | On | Off | Off | Preview only |
| C | Off | On | Off | Preview only |
| D | On | On | Off | Preview only |
| Eâ€“H | Same combinations as Aâ€“D | Same combinations as Aâ€“D | On | Reserved, disabled |

For example, [D.toml](../config/profiles/D.toml) inherits the baseline and changes only the two indicated fields.

```toml
id = "D"

[overrides]
use_layout_deform = true
merge_layout_blocks = true
```

```python
from services.paddle.config import load_config

config = load_config()
baseline = config.resolve()
candidate = config.resolve("D", preview=True)
assert baseline.labeling_eligible and not candidate.labeling_eligible
```

Preview inspects settings without granting permission to run the profile. The current policy recognizes only the A fingerprint for labeling. Model identity and worker health still require runtime verification. Before approving other profiles, check original coordinates after deformation, preserve source boxes and attribution for merged blocks, and require a reversible source mapping for unwarping. TOML cannot grant these capabilities.

## Baseline evidence

See [vLLM setup and idle policy](vllm.md) before starting either backend. Both workers share [PaddleFactory](../services/paddle/worker.py). It selects v1.8 and overrides PaddleX's default block merging to false. Layout detection stays on. Orientation, unwarping, deformation and OCR of image blocks stay off. Both Local and [Kaggle](../services/paddle/kaggle/gpu.py) request temperature zero and at most 4,096 tokens. No multi-page restructuring runs.

The reviewed PaddleX 3.8.0 v1.8 pipeline specifies PP-DocLayoutV4, score threshold 0.30, layout NMS, deformation confidence 0.90 and three minimum angles of 2 degrees. Chart and seal recognition and content formatting are off. The vLLM client uses 112,896 to 1,003,520 pixels per crop by default. These crop limits are separate from the 40-million-pixel Kaggle page limit. Other model internals remain bound to the locked runtime and checkpoint.

The fingerprint is SHA-256 over all validated parsing fields as compact, sorted UTF-8 JSON. Operational settings, profile ID, document rendering and checkpoint identity are separate. The [legacy manifest](../tests/contracts/expected-model.json), headers and cache keys stay unchanged. Changing the reviewed baseline requires a matching code and compatibility review. Never update the pin just to silence a failed check.

For isolated comparisons, call `pipeline.compare_offline(path, profile_id)` on the same pipeline returned by `PaddleFactory`. Use a separate test environment with approved images. Aâ€“D may differ only in deformation and merging. The method returns the original native envelope and leaves the next `predict(path)` on A. Keep these outputs outside the service, caches and labeling pipeline. Profile negotiation and binding to reservations remain separate work.
