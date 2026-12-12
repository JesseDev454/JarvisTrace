# Gate B verification checkpoint, 12 December 2026

Read GATE_B_B7.md for the standard Compose acceptance, GATE_B_B6.md for Windows recovery, and GATE_B_B4.md for the controlled GPU comparison. Separate runs used different reranker settings. The first request in the first 768 MiB run was slow. Reversing order did not reproduce a consistent reserve advantage. No change to production policy.

On a fresh disposable PostgreSQL 17 container with vector enabled and GROUP8_TEST_POSTGRES=1, python -m pytest -q -rs tests/test_gate_b_acquire.py tests/test_gate_b_wheels.py tests/test_fine_grained_retrieval.py tests/test_gate_b_admission.py passed 36 tests in 18.71 seconds with no skips. Container removed. This targeted replay does not replace full deployment validation.

The registry records four verified offline CPU runs on a development frame. Two SigLIP 2 and two Qwen3 VL candidates are transferring. A partial file is rejected before loading any weights. Use python -m tools.gate_b_cache_status to rehash the pinned receipts and python -m tools.gate_b_multimodal_smoke MODEL_ID FRAME to check the remaining models once complete. The smoke test checks visual and text inputs and finite nonzero outputs. It does not certify the scoring prompt, accuracy or GPU latency.

The review archive includes the native and container evidence, decoded hits, offline checks, selected test tools and physical recording kit. No production change, new candidate promotion or sealed evaluation. Use the shoot sheet for the 21 original takes. Independent annotations and an authorized evaluation remain required before any Level 5 decision.

## Full regression replay at b48d088

Bootstrapped a new disposable PostgreSQL 17 pgvector 0.8.7 database using deploy/bootstrap.sql and ran python -m src.stage10 migrate twice. Set GROUP8_TEST_POSTGRES=1 and GROUP8_TEST_MEDIAMTX to the installed Windows MediaMTX 1.21.3 executable. With the B6 Python environment, python -m pytest tests --import-mode=importlib -q -rs passed 303 tests and 93 subtests in 123.63 s. Three legacy checks skipped for missing sightings.db, Chroma or laptop_test.mp4. Removed the temporary database container. The shared database was outside the test scope.

In frontend, npm run build passed with the existing chunk size warning. The initial npm test gave 30 Chromium launch failures because Playwright expected missing shell 1243. Firefox had 34 passes and two Chromium-only skips. Set PLAYWRIGHT_CHROMIUM_EXECUTABLE to the installed chromium_headless_shell-1255/chrome-headless-shell-win64/chrome-headless-shell.exe under the local ms-playwright directory and reran npm test. The complete fixture suite passed 64 with two Firefox skips in 1.9 minutes. Skips cover phone layout and screen accessibility captures. Browser fixtures are separate from the real API and playback evidence. No code or dependency changes were needed for this replay.

Local logs live in outputs/B6/{full-backend,build-recheck,browser-recheck,browser-installed}.log. No final-set evaluation.
