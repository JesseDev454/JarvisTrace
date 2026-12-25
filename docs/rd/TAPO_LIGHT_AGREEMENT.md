# Tapo lightweight agreement benchmark

Local research on c47e5da. No production integration, deployment, sealed evaluation or new model downloads. Four previously inspected one-minute C210 working files, 2304 × 1296, 25 and 50/3 fps. Same ID mapping and hashes as outputs/tapo_dev01/idx*.json. ID 13 and 12 are CAM-01, 35 and 34 are CAM-02. Counts describe this small development panel only. Reference boxes are approximate. Negative controls reflect sampled visual review, without independent human confirmation.

## Result

Selective indexing was 3.22× faster on this replay. No new false accepts or lost positives relative to dense verification or the earlier saved agreement decisions. This includes the previous error on upholstery. Do not deploy based on this result.

| Recording | Dense seconds | Selective seconds | DINO calls dense → selective |
|---|---:|---:|---:|
| CAM-01 13 | 36.72 | 11.22 | 60 → 4 |
| CAM-01 12 | 34.29 | 11.68 | 60 → 5 |
| CAM-02 35 | 34.49 | 11.25 | 59 → 4 |
| CAM-02 34 | 33.99 | 9.12 | 59 → 4 |
| Total | 139.49 | 43.27 | 238 → 17 |

Both arms decoded and source-hashed each clip separately, alternating order, with loaded detectors on the same RTX 4060 Laptop GPU. Live camera processing was active. Detector initialization was 15.73 s combined, Qwen initialization 8.56 s, separate from timings. Peak PyTorch allocation for both arms combined in each phase was 2,408 MiB indexing and 4,284 MiB verifying. No simultaneous Qwen and detector residency. Full model startup, unloading, browser and network costs are outside query timings.

Both arms sample every round(fps) frames on CFR recordings, use the same seven fixed prompts and 0.18 floor, keep the strongest OmDet proposal per exact category per file, and require same-frame DINO box IoU ≥0.50 plus Qwen yes score >0.50 for the tight crop. No threshold changes. Dense checks every frame and verifies all available winners. Selective checks only distinct winning frames and only verifies agreed boxes. Both retain original RGB crops in RAM to isolate selectivity. Selective retained 14.04 MiB of crops vs 19.89 MiB dense across four clips. Frame references and crop bytes each have a 128 MiB per-clip guard. This is a finite batch harness, not a persistent service. The 256-entry score cache checks scope before lookup and keys on source, model, camera, video, prompts, query, box, frame and crop hash.

24 per-file checks, including synonyms and exploratory prompts. Dense 17 Qwen calls in 3.010 s vs selective 10 in 2.120 s total. First-pass p95 across all 24 was slower for selective (435 vs 285 ms). Warm crop-only verification across two additional sweeps took 3.760 s, median 182 ms for 20 actual calls. Enabling score reuse took 16.37 ms total over 48 checks with 20 hits, 28 immediate skips and zero Qwen calls. Median actual cache hit 0.614 ms. These are local function timings. Gains come from avoiding calls, not faster inference.

## Accuracy and limitations

Three joint hits require a matching time sample and reference IoU ≥0.50. CAM-01 bottle 48.00 s (0.818), CAM-02 bottle 1.02 s (0.886), CAM-02 stationary chair 37.74 s (0.921). Both bottle phrasings agreed. Neither detector policy returned a result on the ten original negative controls (guitar and red suitcase on all four recordings plus water bottle on 12 and 34). Both accepted the additional black plastic chair challenge at 28.56 s on 35, where the selected seat was upholstered. Including it gives 1/11 false returns. Laptop identity is unresolved and excluded. Do not treat identical decisions as proof of generalization. A strongest-only budget can miss multiple appearances. Cameras were filtered per recording. This does not measure unrestricted text search, sustained two-camera capacity, or deployed API latency.

Next test: independently reviewed new objects and material distractors with the policy frozen. Keep attribute-uncertain cases for review.

## Reproduction

Use the offline R&D .venv-vision with PYTHONPATH containing outputs/GateC/deps, repo root, scene-search-prototype, outputs/gateB/deps and HF_HUB_OFFLINE=1, OMP_NUM_THREADS=3. Local inputs and outputs remain ignored. Manifest clips carry k, camera, video, path and sha. Queries are text/category pairs. Use a new output path for a new run.

~~~powershell
$py = '.\.venv-vision\Scripts\python.exe'
& $py -m tools.tapo_light_benchmark outputs/tapo_light01/manifest.json outputs/tapo_light01/run2
& $py -m tools.tapo_light_audit outputs/tapo_light01/run2
& $py -m pytest tests/test_tapo_light_agreement.py tests/test_gate_d2.py -q -rs --tb=short
~~~

Actual run1 saved timings.json and analysis.json. Three focused tests passed. Combined test during benchmark: 9 passed, one skipped (PostgreSQL off), one failure in existing QA02 stub GPU co-residency assertion under VRAM contention. After unload with GROUP8_TEST_POSTGRES=1 and DB settings scoped to the test process, pytest.main with the same test paths and flags passed 11/11 including a disposable PostgreSQL schema in 9.50 s. No concurrent co-residency guarantee. Both live cameras had 77 ready segments each at final check.
