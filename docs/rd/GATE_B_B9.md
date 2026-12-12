# Gate B acquisition and verification handover | 12 December 2026

This report supersedes the pending transfer status in B4 through B8. Work remained on rd/jarvistrace-fine-grained-retrieval. The production branch, retrieval settings and sealed evaluation are unchanged.

## Acquisition and offline inference

During connectivity loss the four active transfers stalled at 5,964,905,114 total weight bytes. Existing workers resumed without erasing partial files. Four successive 15-second samples after reconnection measured 10.181, 11.220, 10.626 and 11.989 MB/s of added weight data. This measures file growth, not network link capacity.

Run python -m tools.gate_b_cache_status from the checkout with the B6 environment. All eight revisions matched the locally saved pinned download receipts. Weight bytes totaled 13,216,464,218. The acquisition tool checks size and upstream LFS SHA-256 or Git object hash. The offline recheck hashes local files against the receipts. See outputs/B6/cache-final.json and MODEL_REGISTRY.json for revisions and individual results.

For each of the four IDs below, run python -m tools.gate_b_multimodal_smoke MODEL_ID outputs/gateB/8f59989019/frame.png with HF_HUB_OFFLINE=1 in .venv-vision. All four passed on CPU with the same authorized development frame. No remote model code was enabled.

| Model ID | Actual finite output |
| --- | --- |
| siglip2-base-patch16-384 | 1 x 2 image-text logits |
| siglip2-base-patch16-512 | 1 x 2 image-text logits |
| qwen3-vl-embedding-2b | 1 x 2048 final token hidden state |
| qwen3-vl-reranker-2b | 1 x 151936 next token logits |

SAM 2.1 Tiny, Florence-2-base, OmDet-Turbo and OWLv2 passed earlier CPU checks described in B6 and B7. Florence missed the backpack in its caption. The four new checks exercise input processing and model forward passes only. In particular, raw Qwen outputs do not validate embedding pooling, ranking prompts, decision thresholds or improved search accuracy. No candidate was promoted. The GPU comparison in B4 used Qwen3-VL-2B-Instruct, a separate model.

## Review evidence and limits

Use B4 for GPU policy, B6 for Windows recovery, B7 for Linux Compose acceptance and B8 for the full backend and browser regression rerun. The standard Compose test verified a short simulated recording with reranking disabled. The native run included reranking. Avoid comparing those latencies as equivalent workloads. The archive contains authorized development frames and is intended for local review. It excludes model binaries and private credentials.

Next compare candidate quality and resource costs on reviewed development footage before any stack change. The six-session kit requires 21 original recordings with two independent reviews. No physical or held-out test ran. The historical blockers document covers additional licensing and sustained operation limits. Unconditional Level 5 remains open.
