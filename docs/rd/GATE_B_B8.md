# Gate B verification checkpoint, 12 December 2026

Read GATE_B_B7.md for the standard Compose acceptance, GATE_B_B6.md for Windows recovery, and GATE_B_B4.md for the controlled GPU comparison. Separate runs used different reranker settings. The first request in the first 768 MiB run was slow. Reversing order did not reproduce a consistent reserve advantage. No change to production policy.

On a fresh disposable PostgreSQL 17 container with vector enabled and GROUP8_TEST_POSTGRES=1, python -m pytest -q -rs tests/test_gate_b_acquire.py tests/test_gate_b_wheels.py tests/test_fine_grained_retrieval.py tests/test_gate_b_admission.py passed 36 tests in 18.71 seconds with no skips. Container removed. This targeted replay does not replace full deployment validation.

The registry records four verified offline CPU runs on a development frame. Two SigLIP 2 and two Qwen3 VL candidates are transferring. A partial file is rejected before loading any weights. Use python -m tools.gate_b_cache_status to rehash the pinned receipts and python -m tools.gate_b_multimodal_smoke MODEL_ID FRAME to check the remaining models once complete. The smoke test checks visual and text inputs and finite nonzero outputs. It does not certify the scoring prompt, accuracy or GPU latency.

The review archive includes the native and container evidence, decoded hits, offline checks, selected test tools and physical recording kit. No production change, new candidate promotion or sealed evaluation. Use the shoot sheet for the 21 original takes. Independent annotations and an authorized evaluation remain required before any Level 5 decision.
