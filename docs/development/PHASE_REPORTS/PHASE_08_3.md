# Stage 8.3 — Protected media and preview optimization

**Decision: CONDITIONAL PASS for controlled functionality. The 300 ms protected-derivative target is open.** Stage 8.2 was approved at `f1a407a`. This candidate remains subject to review. Normal startup still uses the existing disabled continuous-processing default.

## Changes and preflight

The audit identified a source hash and snapshot for each protected recording range request, a second materialization for each on-demand crop, repeated JPEG poster encoding from indexed PNGs, and a private timeline cache that deduplicates demand decoding. The new [protected derivative lifecycle](PHASE_08_3_LIFECYCLE.md) adds atomic WebP publication to the finalized-segment worker and a read-only current-authorization path. Search thumbnails reuse the stored indexed image and its hash. The authorized original recording and its verified range serving remain available. Migration `0010_protected_derivatives` was applied to the isolated PostgreSQL lab. An explicit disposable-lab backfill identified one existing sample for equivalent-load testing.

The frontend now accepts verified WebP previews and offers a compact selection disclosure only when actual boxes intersect. Two overlapping backpack observations were selected independently by pointer and keyboard at 0.000 seconds in the real production workspace. The representative crop opened successfully. The approved investigation layout, Balanced motion, detector configuration, retrieval rankings and timing guards carry forward.

Modified code covers the migration, protected derivative storage and rendering, finalized worker, presentation-time decode stream, retention, protected API and scope, appearance overlap control, preview client and focused regressions. The review archive includes the complete implementation patch and exact checkpoint.

## Repeated like-for-like media requests

The lab served the same recorded 24 FPS source to the same scoped investigator from both versions. For each arm and route, two API restarts yielded 2 cold and 24 warm requests. Twelve requests per restart also used four concurrent clients. Values are milliseconds using nearest-rank p95. The raw evidence retains earlier trials, including an evidence-root configuration error and browser pointer trials that timed out.

| Same-source request | Baseline median / p95 / max | Stage 8.3 median / p95 / max |
| --- | ---: | ---: |
| Warm timeline preview | 501 / 1685 / 1707 | 126 / 336 / 393 |
| Warm preview, four concurrent clients | 365 / 688 / 697 | 143 / 159 / 175 |
| Warm uncovered-time fallback | 292 / 845 / 4029 | 110 / 141 / 148 |
| Warm representative crop | 555 / 951 / 1045 | 227 / 367 / 618 |
| Warm recording poster | 182 / 662 / 680 | 158 / 800 / 829 |
| Cold timeline preview | 803 / 908 / 908 | 227 / 337 / 337 |
| Cold representative crop | 520 / 697 / 697 | 228 / 267 / 267 |
| Cold recording poster | 386 / 553 / 553 | 252 / 361 / 361 |

## Image and crop evidence

Across 37 hash-verified indexed PNGs, median bytes dropped from 318,896 to 33,316. Median paired reduction was 90.5%. One matched search response served 297,512 bytes on Stage 8.2 and 31,548 bytes on Stage 8.3. The side-by-side comparison retained visible backpack and bottle detail at display size. The smaller conveyable cues in distant footage remain limited by source resolution. Original authorized footage supports close inspection. This was a technical visual comparison without a blind human recognizability study.

Offline thumbnail encoding measured 141 ms median, 395 ms p95 and 401 ms maximum under concurrent local activity. Chromium `createImageBitmap` tests measured decode only, separately from transfer and base64 conversion. PNG decode took 5.8 / 35.7 / 47.9 ms and WebP took 4.8 / 7.9 / 8.0 ms, with 37 images per arm.

Independent FFprobe identified actual PTS 0.000 for the demonstrated backpack crop. An independent full-frame PNG extraction and geometry crop had a mean absolute RGB difference of 1.58 / 1.47 / 1.99 on an 8-bit scale against the optimized crop. Automated CFR and VFR cases validated accurate frame selection, a small boundary crop and rejection of incorrect timestamps. The bench does not generalize recognizability to every kind of occlusion, distance or source resolution.

## Active ingest and resource results

A corrected paired trial used identical target-length authorized source bytes, plus two short loopback MediaMTX publishers per arm and the same YOLO and OpenCLIP models. All three recordings in each arm reached Ready. With processing in progress, 13 warm searches per arm measured 620 / 1055 / 1055 ms before and 302 / 451 / 451 ms after. Concurrent timeline requests on the known recording measured 293 / 897 / 897 ms before and 131 / 151 / 151 ms after. The samples share one workstation and other verification activity varied across trials. The benchmark establishes the observed latencies without attributing every change to derivative code.

| Measured peak | Stage 8.2 | Stage 8.3 |
| --- | ---: | ---: |
| GPU memory | 1580 MiB | 1588 MiB |
| GPU utilization | 100% | 98% |
| Global CPU | 81.5% | 95.5% |
| Global RAM used | 22.90 GiB | 24.87 GiB |
| API process tree RSS | 1.37 GiB | 1.36 GiB |
| Worker process tree RSS | 1.66 GiB | 1.79 GiB |

The matched 60-second candidate job spent 2.17 s generating 47 derivatives and committed 330,414 payload bytes. It spent 16.42 s processing, versus 26.38 s for the selected baseline. Earlier candidate trials included an 8.45 s generation and a 99.24 s complete processing duration under contention. The two final short recordings added 0.37 s and 0.75 s of generation and 54,242 and 45,760 bytes respectively. At measurement the lab had 227 derivative rows across 10 recordings, 1,621,662 payload bytes, and 2,015,232 bytes of PostgreSQL table and index storage, excluding WAL. The tests did not establish sustained throughput.

## Authorization and integrity

Every warmed route in the live revocation test returned 200 for the assigned investigator, 401 anonymously and 403 after revocation or camera disabling. Invalid preview IDs returned 404 with an authenticated session. A tested search thumbnail also stopped serving after access removal or source disappearance. PostgreSQL regression cases verify lease-expired rollback, idempotent replacement, database cascade, and retention holds and cleanup. Image hash mismatch and mismatched crop metadata are explicitly exercised. Browser recordings show verified playback and visible controls with real footage.

## Verification and decision

- With `GROUP8_TEST_POSTGRES=1`, MediaMTX configured, and the legacy prototype on `PYTHONPATH`, `python -m pytest --import-mode=importlib -q` passed 282 tests and 93 subtests with three legacy fixture skips. The archived Stage 8.2 baseline passed 278 tests and 93 subtests with the same skips. An initial candidate run caught a missing-thumbnail 404 regression and a test/worker collision in the same database. The final backend suite used its own isolated database and included the correction.
- `npm run build` passed the production build and typecheck. The known HLS chunk size warning remains. `npm test` passed 56 tests with two Chromium-only cases skipped in Firefox. The new pointer and keyboard regression then passed separately in Chromium and Firefox using its own output directory. The earlier browser attempts and failures are retained as separate logs.
- Production Chromium captures cover 1920, 1440, 1280, 768 and 390 px workspace widths. The recorded run captured three in-view pointer previews with 307–396 ms decode-complete latency, and another run captured 1920 px at 317 ms. Some pointer trials missed the timeline target in the harness. At 768 px, eight keyboard previews per browser completed in Chromium and Firefox in 295–430 ms. Chromium sought the requested 5.600 seconds and reported a presented frame at 5.583 seconds, an error of 17 ms. Firefox showed an early presentation on both the Stage 8.2 baseline and the candidate after requesting 5.600 seconds. The paired diagnostic captured 3.042 and 2.042 seconds respectively after 1.6 seconds. This seek path remains an existing browser limitation. The timeline labels each actual preview frame separately from requested and presented times. Preview measurements stop at image decode and do not measure a physical display.
- The 80% median thumbnail reduction, 2 s active warm-search and 6.5 GiB sampled GPU gates passed within the lab. No unauthorized image response, duplicate committed image row or wrong crop was observed in the bounded tests. The 300 ms warm API p95 gate failed for posters, representative crops and the fixed-recording timeline. The one-second browser target was met for the successful candidate samples. Harness timeouts prevent an unconditional interaction pass.
- The existing demand path keeps a private full-source snapshot for arbitrary timeline times, and original file Range delivery still creates verified snapshots. Paired Firefox seek divergence, retention cleanup with intentional repeated process kills, GPU contention across a sustained workload, physical mobile performance and corpus-wide recognizability remain open.

Recommend reviewing the measurements and the workspace recording before approving another stage. Stage 8.4 remains paused.
