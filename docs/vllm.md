# Local vLLM staging

Core supplies 150 DPI pages. PaddlePaddle GPU 3.3.1 runs PP-DocLayoutV4. PaddleX 3.8 sends region crops over loopback to PaddleOCR-VL-1.8 on vLLM 0.19.0, then assembles the page. The recognizer has no native fallback. A repeated OCR response triggers a lossless PNG retry. If necessary the worker splits at blank lines and reads both sides of geometrically detected leaders. Incomplete retries fail the page. Keep the 4,096 token generation limit. Review this adapter on every PaddleX update because it uses internal client methods.

## Lifecycle

Set lifecycle in [local.toml](../config/local.toml). The default recognition endpoint uses loopback port 18118. Keep control routes private to a trusted host. The pinned server requires developer mode for sleep. Never expose this port through the gateway or to the LAN.

* always_warm keeps vLLM resident and retains layout after its first use.
* sleep requests [level 1 sleep](https://docs.vllm.ai/en/v0.19.0/features/sleep_mode/) after 300 idle seconds. The engine offloads weights to host RAM and releases the KV cache. The next page wakes it.
* adaptive also permits early sleep after 30 idle seconds when free VRAM drops below 4,096 MiB.

Both sleep policies require at least 4,096 MiB of available host RAM before attempting offload. This is a precheck, not a guarantee of memory inside Docker. The independent layout timer is 300 seconds.

## Cutover dependencies

The reviewed identity changed. Keep the current team manifest and live release together until rollout. Validate a matching Core manifest before switching. The [private notebook](../services/paddle/kaggle/README.md) starts its own loopback servers. Confirm a real T4 session before relying on Kaggle. The Local controller manages only its dedicated engine.
