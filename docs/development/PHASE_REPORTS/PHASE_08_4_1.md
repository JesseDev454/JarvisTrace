# Stage 8.4.1 — Throughput diagnosis

## Baseline and method

The 20-minute ambient trial stays intact. This short diagnostic used two distinct finalized files from the sustained run, each 1,440 frames at 1920 × 1080 and 24 fps. A disposable database and benchmark worker repeated the existing receipt, source validation, detection, PTS verification, embedding, derivative and fenced commit paths. Static checks, recorded source hashes and per-file lengths are in the review evidence. The model, coverage, detector sampling and retrieval settings were unchanged. Warmup used the original YOLO11n and OpenCLIP model construction. The in-process timers wrap original functions and use CUDA synchronization around inference. The YOLO timing includes its existing image preprocessing and postprocessing. Time spent inside nested rows is part of inclusive parent timings.

Warmup took 12.63 s, including 0.055 s for the YOLO object and 12.57 s for OpenCLIP initialization. First YOLO prediction additionally took 2.08 s. These startup costs are separate from steady-state budget calculations. The original successful claims for these two diagnostic recordings waited 0.182 and 0.145 seconds after queue creation. The sustained trial recorded median claim wait 613.5 seconds across 17 observed claims, including one still processing at shutdown.

| Operation, seconds | Camera A | Camera B | Repeat A |
| --- | ---: | ---: | ---: |
| Discovery, verification, staging and queue insert | 1.369 | 1.458 | 1.192 |
| Inbound SHA-256 pass before copy | 0.117 | 0.088 | 0.094 |
| FFprobe metadata plus full CFR decode | 0.905 | 1.067 | 0.868 |
| Staging copy, inline digest, fsync and publish excluding probe | 0.187 | 0.143 | 0.145 |
| Queue claim statement and connection | 0.142 | 0.065 | 0.101 |
| All worker source SHA-256 reads | 0.388 | 0.396 | 0.327 |
| Create temporary directories | 0.002 | 0.001 | 0.003 |
| Materialize observation-verification source copy | 0.052 | 0.000 | 0.057 |
| OpenCV decode and selected pixel retrieval | 7.295 | 8.377 | 7.067 |
| Tracking sample cadence decisions | 0.012 | 0.011 | 0.013 |
| YOLO predictions including GPU synchronization | 21.101 | 19.029 | 18.616 |
| ByteTrack updates | 0.701 | 0.731 | 0.670 |
| BoT-SORT updates | 12.585 | 11.913 | 11.740 |
| Presentation timestamp verification, all work | 0.831 | 0.000 | 0.928 |
| Indexed PNG encoding and publication | 8.393 | 10.033 | 8.214 |
| OpenCLIP CPU preprocessing | 1.775 | 1.952 | 1.717 |
| OpenCLIP synchronized GPU image forward | 0.725 | 0.782 | 0.747 |
| Whole OpenCLIP batch path, includes transfer and normalization | 2.854 | 3.044 | 2.794 |
| Derivative generation, excluding surrounding source digest | 12.593 | 10.161 | 12.039 |
| Derivative FFmpeg decode, selection and PNG spool | 6.551 | 5.519 | 6.346 |
| Embedding DB batches | 0.297 | 0.618 | 0.409 |
| Derivative database replacement | 0.028 | 0.053 | 0.039 |
| Fenced job completion and observations | 0.018 | 0.022 | 0.024 |
| Transaction through commit, includes full embedding workflow | 19.013 | 23.163 | 18.639 |
| Worker end to end, models already loaded | 71.984 | 69.982 | 67.479 |

The first timing harness wrapped the OpenCLIP transform instance, which changed the serialized preprocessing label in the disposable database. Its calls, transforms and vectors still used the original computation. The repeat harness instruments the transform class and preserves the instance identity and representation. No production index was written by either trial.

## Repeat work and material bottlenecks

One standard job performs four complete source decoding traversals from receipt through publication: FFmpeg CFR verification, tracking via OpenCV, derivative generation via FFmpeg, and full-frame indexing via OpenCV. The standard job can additionally run one FFmpeg observation verification traversal. It checks from the beginning through the last required observation plus its neighbor, so its length varies with observations and may be near full. If there are no verified candidates it skips this traversal. There is one FFprobe metadata query in addition to these traversals. The optional crop-search branch was disabled in both runs and would add a separate index traversal. OpenCV instrumentation confirmed 1,440 grabs per complete tracking and frame-index traversal and 300/60 selected pixel retrieves respectively.

The raw worker trace shows six full SHA-256 reads of a successful source file after registration: three directly in the worker, one during tracking report generation and two around frame indexing. An inbound hash and the copy-time hash precede these. The independent verification materializes another full source copy whenever that check is needed. The copied file was 34 MB class media and the observed copy took only a fraction of a second with the measured disk and caches. Preserve before/after provenance even if copy and hash consolidation later saves work.

A 5-call binary startup control measured median Popen/through-exit 5.0/65.7 ms for FFmpeg and 6.9/72.3 ms for FFprobe. This is a startup control rather than an attribution of codec work. Read the FFmpeg spans for useful wall time attributable to invocation plus decode, filtering or PNG spooling. Temporary-directory allocation and verification materialization were instrumented. Derivative scratch stream open time remains inside the derivative workflow. Indexed PNG encoding, writes and later rereads contribute much more than launch or file creation overhead.

Front-end/outbound access is also affected by per-request snapshot and authentication work under contention. Moving the expensive pre-publication index work outside the transaction is a valid design question if a future transactional handoff preserves fencing and publication atomicity. The database statements themselves occupy little of the measured transaction.

## Throughput budget

| Quantity | Observed or required |
| --- | ---: |
| Incoming recording seconds per wall second | 2.000 |
| Required 60-second completion rate | approximately 2 segments/min |
| Sustainable mean single-slot service time | at most 30 seconds per 60-second segment |
| Actual committed recording seconds per wall second during capture | 0.496 |
| Actual committed 60-second segments per minute during capture | 0.496 |
| Waiting queue growth including the final two segments | about 1.54 jobs/min across the run |
| Required improvement over capture-window output | about 4.03× |
| Diagnostic warmed service time | 70.0–72.0 seconds/segment in the initial pair |

The active production-like benchmark committed 600 recording seconds during capture and 960 by drain cutoff. The capture-window ratio includes the first recorder-minute before a full segment could be claimed. The short worker profile still needs at least 2.3× faster service to reach 30 s. After removing the first-minute release delay, the original run remains capacity-limited. A single worker stayed busy about 93.5% of the capture window. Keep the single production slot while optimizing serial and duplicated work. Additional slots with current worker cost would require a throughput and resource experiment and cannot be inferred from headroom alone.

## Resource attribution and comparison boundary

Before the first short job the board read 0 MiB and 0% GPU utilization, with system CPU 46.5% at the point sample. Across short-profile resource snapshots, board memory readings in MiB were 0/809/809. These are point measurements, not peak telemetry. The first camera's Python working set was about 1.62 GiB. The ambient run contains the actual multi-process distribution and sampled global board peak. The short run had one worker with no competing JarvisTrace API, browser or recorder, but the workstation still had agent and MCP processes. Treat it as worker-only topology on a shared host, with a no-JarvisTrace-job resource snapshot. A genuinely isolated workstation benchmark and an explicitly authorized active Blender or YouTube workload comparison remain pending.

## Optimization order and verification

| Priority | Candidate | Benefit and risk | Acceptance test before adoption |
| --- | --- | --- | --- |
| 1 | A / D / E. Decode once in a bounded pipeline and reuse verified source metadata, presentation map and sampled pixels | High combined opportunity. Removes repeated full scans, PNG transport and duplicate source copies. Medium to high integration risk. Never hold a minute of decoded 1080p frames in RAM. | Same source digests, selected frame ordinals, verified PTS and independently compared crops. Same results for supported CFR/VFR and identical fail-closed handling for incorrect clocks. Compare interruption, invalidation and bounded scratch/RAM. |
| 2 | B. Batch detector inference, feed trackers in original sample order | High potential because YOLO is a major measured cost. Memory grows with batch size and batching can alter model preprocessing or threshold-edge results. | Prove unchanged 5 fps samples, detector resolution, decoder timestamps, class and score agreement, and recording-local tracker inputs. Compare end-to-end latency and RAM/VRAM at each proposed batch size. |
| 3 | F. Overlap decoder/CPU tasks with GPU inference and shorten fenced commit | Medium opportunity after dependency audit. Tracking updates stay chronological. Transaction must atomically expose all derivatives and embeddings. | Measure occupancy and completed segments while testing lease expiry, invalidation, failure after partial output, low-memory behavior and search access during processing. |
| 4 | G. Hardware-accelerated video decoding | Potentially useful after eliminating avoidable decodes. Local FFmpeg advertises CUDA and D3D11VA. Effective speed, conversion cost and evidence parity remain unmeasured. | Compare decoded pixel content, exact PTS, unsupported profile fallback and 6.5 GiB aggregate GPU budget under realistic contention. |
| 5 | C. Adjust OpenCLIP batching only if the profile changes | Current embedding path already batches eight input images. GPU forward and preprocessing account for much less than the dominant phases. | Compare vector equivalence, retrieval hit ordering, coverage, memory and whole-job latency. Preserve the existing preprocessing configuration. |
| 6 | H. Controlled worker concurrency after the single-slot improvements | Adds possible throughput and duplicates model and scratch state. Existing workload is already queue-bound and all concurrent work shares API/storage/decoder resources. | Measure one versus two slots in a separate sustained test. Check fencing, authorization, queue drain, clock correctness, 6.5 GiB VRAM and every existing latency gate. |

For each change, rerun the two-source parity fixture with the original independent regression cases. Then rerun the full two-camera sustained gate with the established sources, sample rates, protected paths and thresholds. Start with a bounded lifecycle prototype after explicit review. Stage 8.4.1 makes no production pipeline architecture or model-setting changes.
