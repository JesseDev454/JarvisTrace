# Phase 4.1 — Held-out retrieval and mixed workload

**Decision: keep the current workspace default.** Context crops improved positive ranking on this test set. Every profile returned candidates for both verified absent descriptions.

## Frozen comparison

Used the seven 40-second G507 clips in the existing human-reviewed interval manifest. This set is held out from the Phase 4 controlled test01 implementation pilot. It was used in older Stage 13 work and is not a new external validation set. Four verified positive queries and two verified negatives were eligible. Excluded unfinished query reviews and the unreviewed frame annotation pack. The manifest SHA-256 was 0e178d74b660d0e6a49b4cb8099097591f91c305f0c253f4b7664060c910848f.

Kept YOLO11n at 640 and ByteTrack at 5 FPS. Indexed every two seconds with recording-local four-second result windows, up to 100 candidates per channel, no class gate and no acceptance threshold. This compares raw ranking and does not re-evaluate the separately calibrated legacy crop cutoff. Legacy frame is an implementation reference for the full-frame channel. The full workspace default can also use reviewed text and scoped crop settings.

A returned window counts as a positive hit when it overlaps a reviewed interval on the same recording. Recall@5 uses the number of four-second windows overlapping reviewed intervals. These estimates depend on prior interval labels and do not establish frame-level or external accuracy.

| Profile | Hit@5 | Mean P@5 | Mean R@5 | MRR | Absent windows q07 / q08 | Median warm search |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy frame | 2/4 | .30 | .040 | .324 | 58 / 59 | 57 ms |
| Phase 4 frame | 2/4 | .30 | .040 | .324 | 58 / 59 | 71 ms |
| Object crop | 3/4 | .70 | .113 | .781 | 57 / 60 | 61 ms |
| Context crop | 4/4 | .75 | .206 | .875 | 56 / 60 | 64 ms |
| Frame + object + context | 3/4 | .70 | .113 | .778 | 68 / 68 | 122 ms |
| Frame + object + context + track | 3/4 | .70 | .113 | .786 | 68 / 69 | 168 ms |

Q07 is red wheeled suitcase and q08 is laptop placed on a bench. All profiles returned five false candidate windows in their top five for each query. Those are verified negatives for this reviewed corpus. Similarity scores provide no absence guarantee. Track evidence moved q04 from rank 9 to 7 without improving Hit@5. The context profile is a candidate for independent threshold calibration and validation before promotion.

## Isolated operational check

Real OpenCLIP and PostgreSQL produced 2,192 vectors across the seven clips, including 140 frame, 980 object, 980 context and 92 track vectors. The seven semantic indexing passes took 93.94 seconds after encoder initialization. The evaluation ran in a disposable PostgreSQL schema. No application defaults, live jobs or shared services were changed.

While a bounded reindex ran for 10.36 seconds, 32 authenticated search / playback range pairs succeeded. Search median/max was 322/549 ms. Media range median/max was 130/227 ms with HTTP 206 and verified length. These are local in-process API timings.

## Reproduction

From the repository root with the existing Python environment:

```powershell
python -m tools.phase41_evaluate
python -m tools.phase41_evaluate --workload-only
```

The seven-clip raw comparison is outputs/phase41/results.json. The workload-only path uses a separate disposable schema with two of the clips and writes outputs/phase41/workload.json. The diagnostic uses the installed production frontend bundle and Chrome. No sustained capture, mixed-workload soak or default changes were part of this evaluation.

The separate browser workload completed on two clips. Authenticated search returned in 315 ms. Chrome rendered at 0.233333 s for a requested seek at 0.250 s, an error of 0.017 s. Loading and rendering the requested frame took 156 ms. The indexing task was still active when the browser exited and completed after about 71 seconds in total. This single seek is a functional smoke check. It does not establish playback tail latency or a sustained workload target.

Nineteen focused semantic, scorer and workspace API tests passed via python -m pytest --import-mode=importlib -q tests/test_phase4_semantic.py tests/test_phase3_evaluation.py tests/test_stage12_workspace_api.py.
