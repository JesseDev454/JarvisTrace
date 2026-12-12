# Gate D independent verification and recovery

The isolated checkout started at f025b26. Re-read the Gate C evidence, reference images, model registry and collection protocol. Rechecked the original 123-entry Gate C archive, its CRC, entry digests and checkpoint. No production API, frontend, weights, migration or deployment configuration changed.

## Results

- Separate standard-library scoring pass checked 3,146 ranked candidate entries in 36 arms. It independently rebuilt source/time validity, unique IoU matches, target IDs and joint flags from saved rows and fixture annotations. For the verifier it also reconstructed the returned order from reverse-run scores. This audit shares the labels and archived outputs. It is not an external human replication.
- All 95 query/observation pairs produced identical tight and masked scores in a fresh process in reverse order. This includes duplicate prompts across scoped tasks. The first process took 32.89 seconds and allocated a peak 4,253 MiB. The replay took 41.42 seconds. Verifier pairs were deduplicated across encoders for fair comparison. These batch costs are not interactive latency.
- The expanded candidate stage took 22.84 seconds for proposals and 32.48 for isolation. CPU OCR plus feature processing took 234.09 seconds. The expanded SigLIP 384 process took 67.31 seconds including load and encoding. Background CPU work overlapped. GPU jobs ran serially in the isolated vision environment on the RTX 4060 Laptop. PyTorch memory does not measure total board usage. No throughput, Windows service, Compose deployment, physical capture or browser workflow certification is implied.
- The existing model adapters emitted warnings for SigLIP BOS/EOS configuration, OmDet backbone configuration and SAM video-to-image loading. Native output checks, existing model pins and finite scores support an adapter comparison only. See Gate C for revision and license limits.
- 28 focused checks passed. The broader run passed 64 with no skips using a disposable loopback PostgreSQL 17 pgvector 0.8.7 container, removed afterward. Unit fixtures are strictly separate from benchmark data. Tests cover cross-source contamination, ambiguous overlap, exclusive boundaries, neighboring pixels, event timing, missing samples, extra claims, absent and uncertain states, session counts, item leakage, discontinuities, and motion without a personal identity claim.

## Reproduce from the extracted archive

    python -I tools/gate_d_audit.py raw raw/fixture.json > audit-repeat.json

Compare the parsed output with raw/audit.json. The archive contains the reduced fixture manifest without camera file paths and the full numerical traces. index.html opens local comparison images. The archive omits model binaries, private databases and original CCTV. The score audit needs only Python 3.11 or later. Full inference requires the pinned research checkout and cached assets.

## Reproduce in an isolated research copy

Use a fresh outputs/GateD directory. Preserve existing evidence. The scripts use the development fixture and previously verified G507 paths and require the existing Gate C caches. Run the GPU steps one at a time. No command here reads an external physical evaluation kit.

    $py = ".\.venv-vision\Scripts\python.exe"
    $env:PYTHONPATH = "$PWD/outputs/GateC/deps;$PWD;$PWD/scene-search-prototype;$PWD/outputs/gateB/deps"
    $env:HF_HUB_OFFLINE = "1"
    $env:YOLO_AUTOINSTALL = "false"
    $env:OMP_NUM_THREADS = "3"
    foreach ($p in 'openclip','384','512') { & $py -m tools.gate_d_pipeline $p }
    foreach ($p in 'propose','regions','openclip','384','512') { & $py -m tools.gate_d_regions $p }
    & $py -m tools.gate_d_motion
    foreach ($p in 'propose','regions','openclip','384','512') { & $py -m tools.gate_d_regions $p --expanded }
    & $py -m tools.gate_d_features ocr --expanded
    & $py -m tools.gate_d_features reference --expanded
    & $py -m tools.gate_d_verify
    & $py -m tools.gate_d_verify --replay
    & $py -m tools.gate_d_benchmark
    & $py -m tools.gate_d_audit > outputs/GateD/audit.json
    & $py -m pytest -q -rs tests/test_gate_d.py tests/test_gate_c.py

With DB_HOST, DB_PORT, DB_NAME, DB_USER and DB_PASSWORD pointing exclusively to an empty temporary database with vector installed, run the regression suite.

    $env:GROUP8_TEST_POSTGRES = "1"
    & $py -m pytest -q -rs tests/test_gate_d.py tests/test_gate_c.py tests/test_gate_b_acquire.py tests/test_gate_b_admission.py tests/test_gate_b_wheels.py tests/test_fine_grained_retrieval.py

The research scripts, tests and four Gate D documents are the implementation delta. Production is unchanged. The checkpoint in the review archive records the exact commit.
