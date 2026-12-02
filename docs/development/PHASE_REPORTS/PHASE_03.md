# Phase 3 — Detection and anonymous tracking

## Conditional pass for isolated use

The offline runner processed an authorized real G507 clip and the existing controlled test01 clip with the local YOLO11n weights. It verifies that the checkpoint exposes person, backpack, handbag, suitcase, bottle, laptop and cell phone labels. The observed detections are model proposals. The review did not establish recall, precision, duplicate rates or identity errors. No phone proposal appeared in these runs and one laptop proposal appeared on G507. Those samples do not establish coverage for either category.

## Comparison and resource measurements

The first 24 seconds of the same G507 file were processed at each rate. Within each rate, ByteTrack and BoT-SORT received identical YOLO detections and frame images. Both used the installed Ultralytics defaults. The frame-count buffer therefore spans different elapsed times at different sampling rates. Measurements use the RTX 4060 Laptop GPU for detection, with tracker timings measured separately. GPU memory is peak PyTorch allocation, while RAM is sampled process RSS.

| Case | Sampled frames | ByteTrack tracks / gaps / time | BoT-SORT tracks / gaps / time | Wall / CPU | Peak RAM / GPU |
| --- | ---: | --- | --- | --- | --- |
| G507, 5 FPS | 120 | 16 / 17 / 0.39 s | 13 / 21 / 4.87 s | 21.20 / 26.72 s | 1.46 GiB / 65.5 MiB |
| G507, 10 FPS | 240 | 17 / 19 / 1.01 s | 15 / 19 / 11.81 s | 39.96 / 38.77 s | 1.47 GiB / 65.5 MiB |
| Test01, 5 FPS | 50 | 6 / 0 / 0.09 s | 6 / 0 / 0.82 s | 11.10 / 11.06 s | 1.35 GiB / 65.5 MiB |

A gap is an observed track ID missing at one or more intervening sampling points. It does not establish an ID switch, a specific occlusion, or a resumed physical identity. At 5 FPS the G507 trackers assigned 790 and 796 observations respectively. ByteTrack at 5 FPS is the provisional offline choice for its lower tracker cost with similar observation coverage. No accuracy winner was established.

## Implementation and use

- src/phase3_tracking.py streams through one input in a dedicated process, caps duration at 300 seconds and caps detections per sample. It writes versioned, camera- and recording-scoped JSON and representative crops. Each run starts a fresh anonymous ID namespace. The trajectory contains observed sample timestamps only, and interrupted observations and uncertain endings are explicit.
- tools/phase3-diagnostics.html opens a local video, its analysis.json and optional crop files. Use the tracker and track controls to display boxes, confidence and trajectory. Only pair a report with its matching source. Timing requires CFR input.
- tests/test_phase3_tracking.py checks sampling at both rates and avoids duplicate frame selection when the requested rate exceeds source FPS.

From the repository root with the existing virtual environment:

```powershell
python -m src.phase3_tracking VIDEO NEW_OUTPUT_FOLDER --camera CAMERA_ID --recording RECORDING_ID --rate 5 --seconds 24 --device 0
```

The output folder must be new. CPU mode is available with --device cpu. Evidence is under outputs/phase3/g507-cuda-5, g507-cuda-10 and test01-cuda.

## Open integration gate

Two adjacent closed 1080p segments from the Phase 2 MediaMTX soak were processed offline at 5 FPS. Each yielded 300 samples, 27 ByteTrack tracks and 29 BoT-SORT tracks in 12.70 and 13.86 seconds respectively. This verified independent segment processing. Long uploads, cross-segment identity continuity, live simulated tracking and the combined workload remain unverified. No live tracking, PostgreSQL write path, multi-job queue or automatic carryover between segments was introduced. The Stage 2 segment default remains 60 seconds. The next verification step is frame-labeled review of portable objects and track IDs, followed by an isolated combined-workload run with one bounded worker. Phase 4 is premature until those gaps are addressed.
