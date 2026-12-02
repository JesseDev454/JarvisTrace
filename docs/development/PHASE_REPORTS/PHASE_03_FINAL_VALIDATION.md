# Phase 3.2 final validation

| Decision | Result | Basis |
| --- | --- | --- |
| Offline detection and tracking | CONDITIONAL PASS | Reproducible on bounded recordings. Representative detection and identity accuracy are still open. |
| Phase 4 semantic indexing readiness | CONDITIONAL PASS | Bounded offline development can consume source-bound frames and crops with optional track metadata. Production persistence, access and retention integration remain gates. |
| Continuous tracking deployment | FAIL | The required sustained recording, tracking, CLIP, search and browser playback workload has not been verified. Keep continuous tracking disabled. |

## Evaluation dataset and review

[Manifest](../phase3-final/evaluation-manifest.json) freezes 12 existing clips and 180 frame tasks. Six clips are calibration and six are evaluation. Original G507 source hashes are disjoint between the splits. Some clips were used in earlier retrieval experiments, so this is a frozen split for this detector evaluation and its results would not be an external validation. Frame timestamps and clip hashes are recorded. All 180 review tasks remain pending. [Existing manually confirmed boxes](../phase3-validation/control-labels.json) are the three-frame calibration pilot.

Open tools/phase3-annotate.html in Chrome, then choose the outputs/phase3-final/annotation-pack directory. Review clip-01 through clip-12 and all 15 images per clip. Box visible persons, backpacks, handbags, suitcases, bottles, laptops and phones. Use the same class and anonymous ID on confident repeats within a clip. Mark occlusion or uncertainty, and avoid assigning continuity across an ambiguous gap. Confirm empty frames using Frame reviewed. Export the review JSON after a clip or at the end. To resume, select the pack and then the exported file. A browser smoke test loaded the directory, drew a test box, marked a frame reviewed and downloaded JSON. The test box is not included in the annotation dataset.

The sparse frames support detection evaluation and sampled identity checks. For IDF1, occlusion recovery and true fragmentation, add dense labels at the tracking rate to short subsets with visually similar subjects, occlusions and stationary objects. The pack includes test01 and laptop_test as calibration. The held-out split still needs verified small phone and laptop examples if review does not establish those classes. Record a separate 75–90 second example with a known target visible from 55–65 seconds for the segment boundary check.

## Detector and tracker

The current YOLO11n checkpoint was run at 640 and 960 on the same 50 sampled test01 frames using the RTX 4060. The three reviewed frames scored the same at confidence 0.25 and IoU 0.50. Person F1 was 1.00, backpack and bottle F1 were 0.80 each, with one miss per portable class and zero false positives across these three evaluated classes. Peak PyTorch allocation was 65.5 MiB at 640 and 91.6 MiB at 960. The single inference runs took 3.42 s and 3.24 s respectively, which do not establish a speed ranking. Keep 640 as the default. Larger weights and tiling were not evaluated. [640 scores](../phase3-final/control-640.json) and [960 scores](../phase3-final/control-960.json).

Retain ByteTrack at 5 FPS. Phase 3.1 measured lower association cost and no difference on the sparse labeled pilot. The expanded pack does not yet provide verified IDF1 or an accuracy basis to replace it. Leave independent segment namespaces intact. [Tracker comparison](../phase3-validation/tracker-comparison.md).

## Persistence and Phase 4 contract

The read-only audit validated the controlled source checksum, 50 monotonically timestamped frames, box validity, track references, observed intervals, trajectory observations and 12 local crop hashes. It found 25 detections with no assigned track. [Audit output](../phase3-final/control-audit.json).

For the bounded offline workflow, keep file-backed persistence. The writer atomically publishes analysis.json and requires a new output directory. An interrupted run can leave orphan crops but has no completed report. Retry in a new directory and consume only validated complete reports. This does not establish source-wide duplicate prevention, automatic crop retention or transactional database integration. No SQL migration was added.

A local contract smoke test decoded the original frame from an untracked observation and produced nonempty full-frame, object and contextual crops, all tied to the source recording and timestamp. Representative track-image access was separately checked by hashing the existing crop files. This verifies usable inputs. It does not verify a Phase 4 indexer or production retention integration. [Contract smoke output](../phase3-final/contract-smoke.json).

## Workload gate and regressions

The latest measured recording-plus-tracking evidence is the Phase 3.1 isolated two-feed 125-second run. The earlier Phase 2 soak measured recording, indexing and playback without continuous tracking. Neither establishes sustained combined performance. A new 20-minute run with tracking, recording, CLIP indexing, search and browser playback was not completed in this phase. Until that test passes, run bounded offline jobs independently of the shared workload. [Workload measurements](../phase3-validation/combined-workload-report.md).

Five focused sampling and scoring tests passed via python -m pytest -q tests/test_phase3_tracking.py tests/test_phase3_evaluation.py. The annotation browser smoke passed using installed Chrome. No Phase 4 implementation or shared-demo tracking changes were made.
