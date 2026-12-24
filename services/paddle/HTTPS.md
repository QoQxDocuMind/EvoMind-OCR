# Shared PaddleOCR over HTTPS

Run the authenticated service from the repository root. The existing service.py
entry point remains for private development and has no API key protection.

## Windows host

Choose a dedicated host root for this instance. Keep this directory
outside the checkout. Restrict access to the operator, service identity and
system administrators. Provision these files before starting the server.

| Path relative to the root | Contents |
| --- | --- |
| `security/tls/server.crt` | Self-signed server certificate for ocr.kitsuracloud.com in PEM format |
| `security/tls/server.key` | Corresponding private key in PEM format |
| `security/auth/api-key.sha256` | Hex SHA-256 digest of the exact UTF-8 bearer token, excluding its header prefix and any newline |
| `cache/official_models` | PaddleOCR-VL-1.8 and PP-DocLayoutV4 assets |
| `runtime/python.exe` | Dedicated Python 3.13 installation for this Windows host |
| `environment/.venv` | GPU virtual environment based on the dedicated interpreter |

The [Windows GPU project](../../environments/windows-gpu/pyproject.toml) locks
the reviewed CUDA 12.9 environment. On a Windows development machine, first
provision the separate runtime, certificate, verifier and caches. Copy only
the Windows project's `pyproject.toml` and `uv.lock` to a fresh development
root's `environment` directory. Install with the dedicated interpreter.

```powershell
uv sync --locked --project D:\OCR-Dev\environment --python D:\OCR-Dev\runtime\python.exe
```

The following scripts expect that pre-provisioned directory. Keep development
and live service roots separate. The Kaggle setup uses its own CUDA 12.6 lock.

Use PowerShell from the repository root. Replace `D:\OCR-Dev` with your provisioned development root in these examples.

```powershell
.\scripts\Start-Local.ps1 -Root D:\OCR-Dev
```

The launcher runs in the foreground on 127.0.0.1:9443. Stop with Ctrl+C.
It does not start a Windows task or modify the firewall. Other environments
can use the module entry point with their own provisioned root and GPU libraries.

On Windows the HTTPS gateway uses the selector loop. The Python 3.13
proactor can close the listening socket after an aborted accept (WinError 64)
while the process stays alive. The selector keeps listening. Check authenticated
`GET /status` over verified TLS rather than relying on task state alone.
The GPU worker uses multiprocessing, not asyncio subprocesses.

```shell
uv run --locked --project services/paddle --no-default-groups --group gpu python -m services.paddle.https_service --root /path/to/ocr
```

The server caps inference at 600 seconds, startup at 120 seconds and idle
residency at 300 seconds. Client page and remaining document deadlines still
apply. Uploads require Content-Length and are limited to 50,000,000 bytes and
60 seconds. One upload or inference can occupy the page slot. Concurrent
submissions get HTTP 503. The service throttles after 10 failed credentials
per peer in a 60-second window. Clients behind the same NAT share the limit.
Health reports service availability and can succeed while a page runs.

## Status and operator controls

Use a single Uvicorn process per GPU. One event loop decides all page and
document admissions before awaiting any upload. Running independent listeners
or multiple server processes for the same GPU would create independent slots.

The authenticated `GET /status` reports `status` (ready, busy or paused),
`accepting_jobs`, `active_job`, `worker_loaded` and `remaining_seconds`.
A cold worker can be ready. A reservation is busy even between pages. During
a pause an accepted job can still be active. Health and identity keep their
existing semantics and never claim a slot.

From PowerShell in the checkout on the host, run one of these commands.

```powershell
.\scripts\Set-OCRState.ps1 -Root D:\OCR-Dev -Action Pause
.\scripts\Set-OCRState.ps1 -Root D:\OCR-Dev -Action Status
.\scripts\Set-OCRState.ps1 -Root D:\OCR-Dev -Action Resume
```

Status here reads the local pause setting only. The marker `security/paused`
survives a restart. Only local operators with access to the protected host
directory can change it. Pause closes admission immediately. After the
accepted attempt finishes or expires, the service checks once a second to
unload the idle worker. Resume opens admission and leaves loading on demand.
Without pause, the five-minute idle timer applies.

## Document attempts

1. Core calls `POST /reservations` before rendering its first uncached page.
   The optional `X-Request-Timeout-Seconds` header can shorten the 600-second
   limit to the remaining document budget. A successful claim returns HTTP 201
   and a private `X-OCR-Reservation` header. Legacy clients receive HTTP 409
   when busy or paused. Queue-aware Core jobs follow the FIFO flow below.
   Treat a timeout as ambiguous. Do not automatically re-submit a claim.
2. Include that header with the team credential on every `POST /layout-parsing`
   for this attempt. Each page, gap and retry consumes the same monotonic
   deadline. Invalid or expired handles return HTTP 409. Simultaneous pages
   and unreserved legacy requests during a reservation or pause get HTTP 503.
   A legacy single page can run while ready.
3. Core sends `DELETE /reservations/current` with the same headers on completion
   or failure. Only the owner can release. HTTP 204 means released. A running
   page still blocks new work until it stops. A disconnected client cannot
   extend the deadline. A lost release expires on the host automatically.
4. A service restart invalidates all in-memory handles. Start a new bounded
   attempt after checking availability. Valid cached pages remain on the client.

Core exposes `GET /api/v1/system/ocr-status` without secrets. EvoMind-UI polls
every two seconds in shared mode. Offline, unknown and access errors disable
new PDF submissions. Office jobs and upload-only actions remain available.
The API checks capacity before enqueuing a PDF. This check is advisory.
Never pass a reservation handle or queue ticket to a browser or store one in a job record.

## Local document queue

One gateway process owns the queue. Six documents can wait behind one active
document by default. Adjust `queue_capacity` and `queue_lease_seconds` in
[`local.toml`](../../config/local.toml) before starting the service.
Only the first uncached page joins the shared line. An entirely cached document
does not need a slot. The order is gateway admission order, independent of
browser upload timing and each teammate's separate workspace job queue.

1. Read `GET /status` with the team credential. The existing JSON stays
   compatible. Headers `X-OCR-Queue: fifo-v1`, `X-OCR-Queue-Depth` and
   `X-OCR-Queue-Capacity` advertise queue support and waiting counts. When
   busy, `accepting_jobs` stays false for clients expecting immediate service.
2. Send `X-OCR-Queue: fifo-v1` with the reservation POST. The gateway either
   grants HTTP 201 immediately or returns HTTP 202 with a private
   `X-OCR-Ticket`, one-based `position`, `paused` and `Retry-After: 2`.
   No page or document data travels in queue requests. The full queue returns
   429. Pause refuses new submissions with 409 and preserves renewing waiters.
3. Core sends `PUT /reservations/queue` with the ticket and team credential
   every two seconds. A 202 renews the ticket for 30 seconds by default.
   The first live ticket gets 201 on its next poll after release or expiry,
   once inference has stopped and the operator has resumed. No one may skip
   the line. The ticket becomes the reservation handle. Repeating this PUT
   after a lost reply recovers the handle without extending its deadline.
4. The gateway starts the reserved processing budget at promotion. The
   client excludes waiting time and keeps the pre-queue work charged.
   Core releases after receiving the OCR results, including required rereads.
   With table recovery disabled, Local can serve the next document during
   downstream labeling. Failure releases the slot or leaves it to expire.
5. Core can withdraw with `DELETE /reservations/queue` and the ticket,
   including after an ambiguous promotion. A stopped Core withdraws while
   waiting. A crashed waiter expires automatically. Core waits at most 70
   minutes including operator pauses. HTTP 409 for a stale ticket requires
   an explicit retry. Restart loses the queue. Kaggle admission is unchanged.

The browser tracks the existing job. During a wait, Core publishes
`progress.stage = waiting_for_ocr` and `queue_position`. This position
excludes the running document. Keep Core running even if the browser closes.

## Backend and profile discovery

Core can request `GET /capabilities` with the team bearer credential over
the same verified HTTPS connection. A notebook credential cannot read this
route. The response has `Cache-Control: no-store`. It does not start the GPU,
claim a slot, renew a ticket or extend a heartbeat. Normal expiry still applies.

In schema version 1, `profiles` lists the gateway's approved settings for A.
`settings_fingerprint` identifies the effective parsing settings.
`model_digest` identifies the checkpoints. The gateway returns a null digest
and omits `X-Model-Digest` if the full frozen identity is missing or mismatched.
In that case neither backend advertises support. A cached matching identity is
sufficient for a cold Local worker.

Read the selected backend's `supported_profiles` and `admission` together.
The profile catalog alone does not indicate availability. The reservation
response always takes precedence if another teammate claims a slot first.

| Admission | What Core can do |
| --- | --- |
| `immediate` | Request a reservation on the selected backend. |
| `queue` | Opt into Local FIFO. The waiting count excludes the active document. |
| `unavailable` | Wait for a later snapshot. A full queue or a pause can block a supported profile. |

Local reports `evidence=local_config` for the validated startup configuration.
Kaggle reports `legacy_v1` only after a matching registration and a fresh,
healthy heartbeat. Its v1 report verifies model and device metadata and the
chart setting. It does not attest the full settings fingerprint. Waiting,
offline, stale and unhealthy sessions advertise no supported profiles.
Only an operator marker can place an unregistered session in `waiting`.

`explicit_profile_selection=false` means clients must continue omitting the
profile when submitting a document. The default is A. Discovery alone cannot
bind a document or prove that a result is safe to label. Continue validating
the frozen identity, response and source geometry. The existing status and
identity routes retain their wire formats.

## Document previews

An ordinary Local claim still uses an empty body. To run an experiment, first
check that `GET /capabilities` returns an object in `local.preview_defaults`.
A missing or null value disables the option. A preset is a client shortcut
for values. No named profile is sent. Send a nonempty subset of the defaults
in a UTF-8 JSON body to `POST /reservations`. Keep the team credential, optional
FIFO and timeout headers. Use `Content-Type: application/json` with a known
length up to 4096 bytes. The gateway allows five seconds to receive it.

```json
{
  "backend": "local",
  "ocr_settings": {
    "layout_threshold": 0.4,
    "layout_nms": true,
    "use_layout_deform": true,
    "merge_layout_blocks": false
  }
}
```

| Fields | Accepted values |
| --- | --- |
| `layout_nms`, `use_layout_deform`, `merge_layout_blocks` | JSON booleans |
| `layout_threshold`, `layout_deform_conf_thresh` | Greater than 0 through 1 |
| `layout_deform_min_roll`, `layout_deform_min_shear`, `layout_deform_min_keystone` | Greater than 0 through 90 degrees |
| `max_new_tokens` | Integer from 1 through 4096 |
| `min_pixels`, `max_pixels` | Integers from 1 through 1,003,520 with minimum at most maximum |

These are prediction arguments. Deformation cutoffs apply only when enabled.
PaddleX may use category-specific crop limits. Render DPI belongs to Core.
Model, device, unwarping, temperature, layout detection and budgets stay fixed.
Unknown fields, duplicate JSON keys and invalid values return 422 before admission.

The gateway fills omitted values from A. Save and check the full resolved JSON
in `X-OCR-Preview-Settings` on 202, 201 and successful page responses, including
polls and replayed promotions. Verify `X-OCR-Labeling-Eligible: false`.
If either header is missing or changed, cancel the ticket or release the
reservation and discard the preview. A legacy gateway might ignore a body.
The headers describe the arguments supplied to the worker. They cannot prove
that any particular region was corrected. The frozen model digest stays the same.

Settings travel with the ticket through promotion and on each inference call.
Polls and releases take no body. Keep the original page request unchanged.
To try new values, start a new document. Bypass the production cache, keep
experiments out of automatic labeling and retain the resolved settings with
the client-side results. Never send the ticket or private handle to the UI.

### Kaggle previews

The updated notebook requests `X-OCR-Preview-Version: 1` at preflight.
The gateway includes `preview_version: 1` only in that negotiated response.
The notebook advertises that version on registration only when supported.
Older workers and gateways continue using their existing baseline messages.
The team sees `kaggle.preview_defaults` only as a populated object after
compatible registration and a healthy heartbeat. Check admission separately.

Merge changes into those defaults on the client and send the **complete**
`ocr_settings` object in the existing Kaggle job manifest. Omit the field
entirely for ordinary jobs. Null, partial or unsupported settings fail before
admission. Reusing a job ID with different settings conflicts. Every claim
and retry gets the same resolved values. The child receives those values for
one prediction and the notebook echoes the compact JSON from
`PredictionSettings.model_dump_json()` in `X-OCR-Preview-Settings` on delivery.
The gateway checks that echo, model and image identity, geometry and the native
deformation and merge flags before accepting a result. The private progress
and result envelopes include `ocr_settings` and `labeling_eligible: false`
only on previews. Acknowledgment still covers the canonical native page.
Check the settings separately before caching or acknowledging. Never reuse
an experimental page as a baseline observation.

## Client compatibility

Core authenticates against `https://ocr.kitsuracloud.com:9443` using its own
public certificate bundle and team credential. Keep the Core and notebook
trust anchors synchronized. The model digest check is independent of TLS.
Client configuration and durable page recovery belong to EvoMind-Core.

## Kaggle slot and worker registration (Step 7C.1)

The same HTTPS process serves a separate slot under `/kaggle/v1`. No new port,
database, task or GPU process is required. The slot starts offline. The gateway
handles registration, reservations and temporary page transfers. Core and the
UI remain on each teammate's device. Keep the selector and actual notebook
disabled until their separate rollout. The [Step 7D notebook guide](kaggle/README.md)
covers building the private notebook and enabling its optional preflight.

### Operator controls

On the home PC, double-click [Kaggle Keys.pyw](../../scripts/Kaggle%20Keys.pyw)
with Python 3.11+ and Tk installed. The launcher targets `D:\Services\EvoMind-OCR`.
Only a Windows operator with access to the host's security directory should use
it. Opening the window only reads status. No network admin endpoint is exposed.

1. After deploying worker-key support, select **Individual workers → Add & copy**
   and enter a unique teammate name. Deliver the key privately once. The operator
   attaches it as `EVOMIND_KAGGLE_WORKER_KEY` in their private notebook session.
   Do not put it in a notebook cell or Core's environment. Clear the clipboard.
2. The list refreshes every five seconds. GPU count and session expiry reflect
   the latest local snapshot, not a permanent allocation. The host stops
   accepting new documents in the last ten minutes. A session can handle
   multiple documents. Restart the worker cell after the hour, not after each PDF.
3. **Rotate & copy** replaces only the selected key for another 90 days.
   **Revoke** removes it. Both actions interrupt that operator's active work.
   Revocation takes effect on the next authorization check or lifecycle tick.
   The registry cannot recover plaintext. Restrict the host folder to the
   service and trusted operators. Do not reuse a key between teammates.

**Migration:** deploy the updated gateway first, then import the matching
notebook. For an older gateway or rollback, use the old notebook with
**Legacy session → Generate & copy** and `EVOMIND_KAGGLE_SESSION`. Leave
**Allow reconnects** unchecked on the original gateway. Legacy controls
change only the legacy grant. Do not restore expired or revoked files.

Use a private test root for local verification. The service reads these paths
relative to its existing security directory.

| File | Function |
|---|---|
| `auth/kaggle-workers/<id>.json` | Per-person name, opaque ID, SHA-256 verifier and issue/expiry timestamps. No plaintext key. |
| `kaggle-worker-status.json` | Operator-only snapshot with worker ID, last heartbeat, state, GPU count and session expiry. Never used for authorization. |
| `auth/kaggle-session.json` | One grant with `token_sha256` (64 lowercase hex digits), `issued_at` and `expires_at` (integer Unix seconds UTC), and optional boolean `reusable` (default false). Maximum lifetime is 3,600 seconds. |
| `auth/kaggle-used.sha256` | Service-written marker for the last consumed single-use verifier. Preserve this marker across restarts. |
| `kaggle.waiting` | Optional operator confirmation of a queue. Expires after one hour by modification time and clears at registration. |
| `kaggle.paused` | Blocks new Kaggle reservations and lets the current reservation finish or expire. Independent of Local's `paused` marker. |

Each legacy issuance uses a new random secret. The host stores only a SHA-256
verifier, dates and mode. Missing, invalid, expired or team-key grants fail closed.
The service rechecks authorization on requests, after receiving control
messages and in its one-second lifecycle loop. A single-use grant is consumed
on registration, not preflight. A reusable grant survives disconnection and
gateway restart, not rotation or expiry. Anyone holding it may claim the next
free worker slot; do not share it with clients. Each reconnect needs a fresh
session ID and model verification. Retired IDs are rejected for the current
grant and gateway instance (up to 256 sessions). An interrupted attempt is
not transferred. Resume missing pages from Core after the new worker is ready.

### Worker wire format

An individual key authorizes only `GET` and `POST /kaggle/v1/worker/exchange`.
GET checks the key, model and slot without minting anything. POST also
returns a private `session_token` in a no-store response. Its deadline is
the earlier of key expiry and the configured session cap (at most one hour).
The gateway retains a verifier in memory only. Exchanging again supersedes
that worker's unregistered token. No exchange reserves the GPU slot.
The first valid registration wins; an active worker cannot be displaced.
Use the temporary bearer for registration and all subsequent worker traffic.
Logout, lost heartbeat, gateway restart, rotation or revocation invalidates
the session; restart the worker cell with a valid individual key.

Use the distinct worker bearer on `/kaggle/v1/worker/` only. A path ID is 32
lowercase hex digits. PUT bodies are JSON with Content-Length, at most 16 KiB.
Use the normal certificate and host checks. Each worker must independently
verify the model it actually loaded. The gateway compares the reports with
the cached Local identity without invoking Local inference. These checks
assume a trusted operator.

1. `GET /worker/preflight` returns protocol 1, gateway_instance, the expiry and
   the expected model profile. A missing host identity returns 503.
2. `PUT /worker/sessions/{session_id}` sends protocol, gateway_instance,
   session_id, model, use_chart_recognition (false) and devices. The model
   contains every field of the existing ModelIdentity. Each of one or two
   devices reports slot (zero-based), device_id (unique), name, loaded (true)
   and model_digest. Every digest must match the common full identity. A
   matching retry returns the current generation. A different report or
   coordinator cannot replace it.
3. `PUT /worker/sessions/{session_id}/heartbeat` sends generation, sequence
   (positive and increasing), available_slots and healthy. Send immediately,
   then every 15 seconds. Replays do not extend the deadline. After 45 seconds
   of silence the generation is invalidated and the slot reports unknown.
4. `DELETE /worker/sessions/{session_id}` requires the generation in the
   X-OCR-Generation header. It retires the session and interrupts any reservation.

### Core wire format

Use the team bearer on the following routes under the same prefix. The
worker and team credentials are scoped separately. Missing or wrong bearer
credentials return 401. Throttling is independent for Local, Kaggle client
and notebook requests.

- `GET /status` returns aggregate availability, remaining seconds, GPU count,
  heartbeat age and gateway_instance. The first healthy heartbeat with all
  GPUs available enables admission. Less than 600 seconds of remaining grant
  time closes new admissions. Waiting requires an explicit operator marker.
- `GET /identity` returns the Local-compatible models envelope and
  X-Model-Digest after verification and a healthy heartbeat.
- `PUT /jobs/{job_id}` is the only reservation operation. Send the gateway
  instance, document_sha256, effective_source_sha256, render_profile_sha256,
  expected_model_digest, source_page_count (1 to 200) and requested_indices
  (distinct, zero-based, in range). Use the JSON key `gateway_instance`.
  Send a fresh private 32-byte random unpadded base64url handle in
  X-OCR-Reservation and a positive X-Request-Timeout-Seconds. The deadline
  includes the control upload and is capped at 600 seconds. An identical
  owner and manifest retry returns 200 without extending the original 201
  admission. Other contenders receive 409 while the slot is busy.
- `DELETE /jobs/{job_id}` requires the owner handle. Identical cancellations
  are safe. Closed attempt IDs are fenced for 15 minutes in memory. After a
  gateway restart, use a new instance ID and a new attempt.

## Kaggle page transfers and recovery (Step 7C.2)

All paths below are relative to `/kaggle/v1`. Use the same verified HTTPS origin
for every request. Use 32 lowercase hex digits for job, claim and session IDs.
JSON and PNG uploads require a single Content-Length, no transfer or content
encoding, and the matching Content-Type. Hash fields use lowercase SHA-256 hex.
Control JSON is limited to 16,384 bytes and five seconds. A page upload has
at most 60 seconds and is always bounded by the existing document deadline.

### Owning Core

Send the team bearer and private `X-OCR-Reservation` on each call. Start with
the admission response's `upload_credits`. One outstanding page per verified GPU
is allowed, capped at two. Original page indices are zero-based even on resume.

1. `PUT /jobs/{job}/pages/{i}` uploads a single `image/png` with `X-PNG-SHA256`,
   `X-Page-Width` and `X-Page-Height` in pixels. Send only requested indices.
   The gateway verifies the bytes, dimensions and image before publication.
   Expect 201 for a new input, 200 for an identical retry, 409 for changed
   input and 429 when out of credit. Retry after polling. Never send the PDF.
2. Poll `GET /jobs/{job}` about every two seconds. It returns remaining time,
   credits, requested, uploaded, in-flight, available result, acknowledged,
   failed and missing indices and per-index error codes. Missing means still
   unacknowledged. The team status route exposes only aggregate counts.
3. Fetch each ready `GET /jobs/{job}/pages/{i}/result` independently. The JSON
   contains job_id, page_index, slot, png_sha256, model_digest, result_sha256,
   inference_ms and the native page object under `page`. Verify the binding and
   hash, validate the page, then persist locally by source index. Reads are
   repeatable. Results can arrive out of order.
4. Only after local persistence send `PUT /jobs/{job}/pages/{i}/ack` with
   `{"result_sha256":"<digest>"}`. A matching ACK returns 204 and drops the
   result. Retry the same ACK if the reply was lost. Use fresh credit for the
   next requested page.
5. `PUT /jobs/{job}/complete` with an empty body returns the final snapshot
   once all pages are acknowledged. An incomplete attempt returns 409.
   Repeating a successful close returns the receipt. A fully settled attempt
   with permanent failures closes automatically as `failed`.

### Outbound notebook polling

Every claim route requires the notebook bearer, `X-OCR-Session` and
`X-OCR-Generation`. Keep heartbeats independent of transfers and inference.

1. A free GPU polls `PUT /worker/claims/{claim}` with `{"slot":0}` or slot 1.
   Back off on 204. Use a fresh claim ID per new poll and replay an ambiguous
   claim with the same ID and slot. A 200 response binds job_id, claim_id,
   page_index, slot, width, height, png_sha256, model_digest and remaining_ms.
   Never run past the remaining budget. Each GPU can own one active claim.
2. Fetch `GET /worker/claims/{claim}/input` and check the PNG digest against
   the claim and `X-PNG-SHA256`. An interrupted read can be repeated.
3. `PUT /worker/claims/{claim}/result` sends the native page object itself as
   `application/json` with `X-PNG-SHA256`, `X-Model-Digest`, `X-GPU-Slot`,
   `X-Inference-Ms` and `X-Result-SHA256`. Use the exact bytes below for the
   body and digest. Core uses the same encoding of the returned `page`.

   ```python
   payload = json.dumps(
       page, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
   ).encode("utf-8")
   digest = hashlib.sha256(payload).hexdigest()
   ```

   Include width, height, model_settings and parsing_res_list. Preserve all
   optional fields. Layout detection must be true. Block merging and deformation
   must match the preview or stay off for ordinary jobs. Keep chart OCR
   and frame-changing preprocessing disabled. Repeat the identical
   result and headers on a lost 204 while the attempt remains active.
4. If inference stopped unsuccessfully, `PUT /worker/claims/{claim}/error`
   sends `code`, `healthy` and `retryable` as a string and two booleans.
   Codes are `invalid_input`, `inference_failed`, `out_of_memory`, `worker_lost`
   and `timeout`. A retryable error permits one more assignment with a new
   claim ID, except invalid input. An unhealthy worker must confirm recovery
   on a fresh healthy heartbeat before another assignment.
5. Report `active_claims` and `stopped_claims` as arrays of IDs on heartbeats.
   Stop any `stop_claims` returned, kill the inference process if required and
   confirm each stopped ID only after the GPU is idle. Until that confirmation
   the slot blocks new attempts even if the worker reports free capacity.

### Retention and recovery

The provisional input limits are 50,000,000 bytes, 40 million pixels and
65,535 pixels per side. Each result is limited to 20,000,000 native JSON bytes.
Two active pages plus one previous batch of up to two grace results bound
retained raw payloads to 140,000,000 bytes plus metadata. Two inbound page
transfers may run concurrently. TLS buffers, validation copies, decoded images
and JSON allocations increase peak memory beyond the retained payload limit.

Cancellation, timeout and lost authorization fence worker writes and discard
inputs. Already delivered results can be fetched and acknowledged for up to
60 seconds. A newer grace batch displaces the previous one. Terminal metadata
expires after 15 minutes. A restart loses all in-memory state. Reconnect using
the same owner handle for a live attempt. After interruption or expiry, save
any remaining valid results, then require explicit resume with a new attempt,
new handle and only the missing indices after local cache validation. Never
extend the deadline or silently move work to Local.

For local regression checks use
[the repository test command](../../README.md#check-the-extraction).
The tests use temporary credentials and simulated devices.

## Rotation

The public certificate at `certs/kitsura-ocr.crt` expires on
2028-12-22. Before expiry distribute a Core build and rebuilt notebook containing both the current
and replacement public PEM certificates in this bundle. Switch the server
certificate and private key together after clients update. Remove the old
certificate from a subsequent build. Never bundle the private key.

To rotate the shared credential, coordinate a brief pause, replace the
verifier and restart the service, then update each client secret. Check that
the old credential fails. All teammates have the same access level.
