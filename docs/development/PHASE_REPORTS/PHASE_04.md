# Phase 4 — Offline semantic indexing and retrieval

## Decision

**CONDITIONAL PASS for bounded offline use.** The existing workspace profile remains the default. No shared service was restarted and no continuous tracking was enabled. This phase does not establish general retrieval quality or readiness for continuous indexing with tracking.

## Implementation

- src/phase4_semantic.py generates separately keyed OpenCLIP full-frame, object, context and representative track embeddings using the existing pgvector index and source provenance. Full frames are sampled independently of detections. Detection crops include proposals without tracks. Tracks stay recording-scoped and use one highest-confidence observed image per selected ByteTrack ID. Context crops expand the object box by 20% of its longer side on each edge and clip to the frame.
- Every batch uses the existing normalized vector store and immutable source checks. Offline runs require a registered recording. If supplied, the completed Phase 3 analysis must match its camera, recording and file checksum. Standard indexing settings, YOLO11n at 640, ByteTrack at 5 FPS and 60-second segments are unchanged.
- src/stage12_worker.py supports explicitly building the new full-frame profile for one durable queued job with --once --semantic-frames. The existing queue still handles claiming, lease recovery, retry and job-level coverage. Run only one GPU worker. The offline command handles crop profiles from a previously generated analysis. Separate semantic-job cancellation, durable per-channel progress and concurrent resource limits remain open. Repeating the same frozen input inserts no duplicates, though inference is repeated.
- src/stage12.py adds optional semantic_sources, category and offset fields to POST /api/search. The new branch reuses authenticated camera scope, evidence thumbnails and playback authorization. It groups each profile into four-second recording-local windows before reciprocal rank fusion. Cosine evidence and fusion contributions are returned independently. Category filters apply only to crop-derived channels, so requested full-frame fallback remains eligible. Results are paged over bounded candidates, up to 100 per source. An offset is not a persistent cursor.
- frontend/src/App.tsx adds a collapsed Search profiles control. Workspace default follows the existing retrieval path. New profiles become useful once recordings are explicitly indexed with the new profile keys. No schema migration or storage-system switch was needed. Existing pgvector on this workstation was measured. NumPy and ChromaDB were not rebenchmarked.

## Reproduction

From the repository root using the existing virtual environment:

```powershell
python -m src.phase4_semantic RECORDING_ID --analysis PATH_TO_COMPLETED_ANALYSIS_JSON --every 2 --max-frames 120 --batch-size 8
python -m tools.phase4_smoke
```

Omit --analysis for full-frame indexing. An example request to the authenticated search API is:

```json
{"query":"black backpack","semantic_sources":["frame","object","context","track"],"category":"backpack","limit":10,"offset":0}
```

## Measured smoke results

The real OpenCLIP/pgvector smoke used a disposable schema and the controlled test01 clip. The 86 vectors comprised 5 full frames, 39 object crops, 39 context crops and 3 track representatives. The first job took 1.83 seconds with a loaded encoder. The repeat inserted zero rows. The relation occupied 480 KiB including its database indexes, excluding thumbnails and media. Sampled process RSS was about 1.09 GiB and peak PyTorch GPU allocation about 610 MiB. A second recording indexed without detections or tracks remained searchable. The authenticated app returned HTTP 200 for the search page and its evidence, and HTTP 206 for a playback range. Camera filtering excluded the out-of-scope query.

| Profile | Warm search | Rank of reviewed 4–8 s window |
| --- | ---: | ---: |
| Full frame | 55 ms | 1 |
| Object crops | 39 ms | 3 |
| Context crops | 32 ms | 3 |
| Frame, object and context | 68 ms | 2 |
| Frame, object, context and track | 116 ms | 2 |

This single query checks a known window using existing reviewed backpack observations. Other returned windows were not exhaustively adjudicated. The test does not establish corpus precision or recall, absence rejection, spatial reasoning or superiority of hybrid ranking. The unreviewed 180-frame pack was not used as ground truth. Raw results are in outputs/phase4/smoke-api.json.

## Regression and remaining gates

- Backend with PostgreSQL and real MediaMTX opt-ins in a disposable database passed 260 tests and 93 subtests, with zero skips. The command was python -m pytest --import-mode=importlib -q -rs with GROUP8_TEST_POSTGRES=1, GROUP8_TEST_MEDIAMTX set to the installed binary and PYTHONPATH set to the absolute scene-search-prototype directory.
- Production typecheck and build passed. Playwright passed 26 tests with two expected Chromium-only checks skipped in Firefox.
- Users can opt in to the new source profiles after loading a bounded offline index. Complete the reviewed benchmark and absent-object checks before recommending any new default. Playback retention for saved derivatives and sustained concurrent operation remain unverified.
