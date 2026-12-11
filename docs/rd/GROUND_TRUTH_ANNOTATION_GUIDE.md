# JARVIS Trace — Ground Truth Annotation Guide (Milestone R2)

## 1. Core Integrity Rules
1. **Model-Independent Annotation:** Annotators must review original video playback BEFORE viewing any detector, OCR, VLM, or retrieval predictions. Never promote model output to ground truth.
2. **Full-Scope Verification for Negatives:** A query may only be labeled `present: false` after full continuous playback of EVERY video in its declared `scope_video_ids`. Sparse keyframe checks do not prove absence.
3. **Explicit Visibility & Legibility Tagging:** Every positive observation must carry a visibility tag so unresolvable distant objects are evaluated honestly rather than silently dropped:
   - `clearly_visible`: object ≥ 64 px, unobstructed, attributes/markings clearly recognizable by a human viewer.
   - `partially_visible`: 25–75% occluded, distant (32–64 px), motion-blurred, or dim.
   - `unresolvable_detail`: object category is visible, but requested fine detail (e.g., sticker text or course code) is NOT legible to a human viewing original-resolution frames.
4. **No Inferred Identity Across Occlusion:** Only link two track segments to the same `physical_object_id` when human continuous playback confirms physical continuity or unambiguous distinctive markings. Mark ambiguous reappearances `uncertain`.

## 2. Standard Annotation JSON Schema (`jarvistrace-gt-v2`)

```json
{
  "format": "jarvistrace-gt-v2",
  "dataset_type": "real_authorized_cctv",
  "split": "held_out_eval",
  "reviewer": "Full Name",
  "independent_of_predictions": true,
  "clips": [
    {
      "video_id": "S01-CAM01-01",
      "camera_id": "LAB-CAM-01",
      "clip_path": "relative/path/to/clip.mp4",
      "source_sha256": "<64-char-hex>",
      "fps": 30.0,
      "duration_seconds": 60.0,
      "resolution": [1920, 1080],
      "lighting": "standard_indoor | low_light | backlit",
      "distance_zone_m": 2.5
    }
  ],
  "queries": [
    {
      "query_id": "q_laptop_red_sticker",
      "query": "Find a black laptop with a red circular sticker",
      "capability": "distinctive_feature",
      "scope_video_ids": ["S01-CAM01-01", "S05-CAM01-01"],
      "present": true,
      "visibility": "clearly_visible",
      "relevant_intervals": [
        {"video_id": "S01-CAM01-01", "start_seconds": 0.0, "end_seconds": 21.5}
      ],
      "expected_ocr_text": "",
      "spatial_relation": null,
      "temporal_event": null
    }
  ]
}
```

## 3. CVAT & FiftyOne Workflow
- **Spatial Bounding Boxes / Masks:** Import clips at native resolution into CVAT (or local annotation tool `tools/phase3-annotate.html`). Label sampled keyframes at 1 FPS + event boundary frames with tight `xyxy` bounding boxes, `track_id`, `category`, `color`, `markings`, `ocr_text`, and `visibility`.
- **Failure Inspection:** Load benchmark prediction outputs alongside ground truth in FiftyOne (or generated HTML side-by-side contact sheets under `outputs/rd_benchmarks/visual_audit/`) to audit false positives, missed small objects, ID switches, and OCR errors.
