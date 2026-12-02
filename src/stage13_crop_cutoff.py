"""Select a crop-similarity floor on calibration labels and check it once on held-out clips."""
from __future__ import annotations

import math
import argparse
import hashlib
import json
from pathlib import Path

from src.stage13_evaluate import score_query, validate_manifest


CATEGORY_CLASSES = {
    'backpack': [24],
    'bag': [24, 26],
    'shoulder bag': [26],
    'luggage/case': [28],
    'suitcase': [28],
    'laptop': [63],
}
FROZEN_CROP_CUTOFF = 0.232011125563912


def verify_source_disjoint(calibration_manifest, heldout_manifest):
    """Require disjoint original source recordings, not merely excerpt hashes."""
    calibration_clips = validate_manifest(calibration_manifest)
    heldout_clips = validate_manifest(heldout_manifest)

    def source_hashes(clips):
        hashes = set()
        for clip in clips.values():
            digest = clip.get('original_source_sha256')
            if not isinstance(digest, str) or len(digest) != 64 or any(
                    char not in '0123456789abcdef' for char in digest):
                raise ValueError('Each clip requires an original_source_sha256 for source-disjoint validation')
            hashes.add(digest)
        return hashes

    calibration = source_hashes(calibration_clips)
    heldout = source_hashes(heldout_clips)
    shared = sorted(calibration & heldout)
    if shared:
        raise ValueError('Calibration and held-out source recordings overlap')
    return {
        'calibration_clip_count': len(calibration_clips),
        'heldout_clip_count': len(heldout_clips),
        'calibration_source_count': len(calibration),
        'heldout_source_count': len(heldout),
        'shared_source_hashes': shared,
        'passed': True,
    }


def target_crop_coverage(manifest, detections_document):
    """Describe target-class crop proposal coverage inside verified positive intervals.

    Coverage means a sampled frame produced a crop proposal for a likely COCO
    target class. It does not establish that the target object was actually
    detected or that an object identity was correct.
    """
    clips = validate_manifest(manifest)
    frames = detections_document.get('frames')
    crops = detections_document.get('crops')
    if not isinstance(frames, list) or not isinstance(crops, list):
        raise ValueError('Crop detector report must contain frames and crops arrays')

    frame_by_number = {}
    for number, frame in enumerate(frames):
        video_id = frame.get('video_id')
        clip = clips.get(video_id)
        timestamp = frame.get('timestamp_seconds')
        if (clip is None or frame.get('source_sha256') != clip['source_sha256']
                or isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp) or not 0 <= timestamp <= clip['duration_seconds']):
            raise ValueError('Detector frame does not match a validated source clip and timestamp')
        frame_by_number[number] = frame

    crop_by_frame = {}
    for crop in crops:
        frame_number = crop.get('frame_number')
        if (isinstance(frame_number, bool) or not isinstance(frame_number, int)
                or frame_number not in frame_by_number):
            raise ValueError('Crop refers to a missing detector frame')
        class_id = crop.get('class_id')
        if isinstance(class_id, bool) or not isinstance(class_id, int):
            raise ValueError('Crop class ID must be an integer')
        crop_by_frame.setdefault(frame_number, set()).add(class_id)

    coverage = []
    for query in manifest.get('queries', []):
        if query.get('review_status') != 'verified' or not query.get('present'):
            continue
        target_ids = CATEGORY_CLASSES.get(query.get('target_category', '').strip().lower())
        if target_ids is None:
            raise ValueError('No detector class mapping for target category: ' + str(query.get('target_category')))
        for interval in query['relevant_intervals']:
            selected_frames = [
                (number, frame) for number, frame in frame_by_number.items()
                if frame['video_id'] == interval['video_id']
                and interval['start_seconds'] <= frame['timestamp_seconds'] < interval['end_seconds']
            ]
            matched = [
                (number, frame) for number, frame in selected_frames
                if crop_by_frame.get(number, set()) & set(target_ids)
            ]
            coverage.append({
                'query_id': query['query_id'],
                'target_category': query['target_category'],
                'video_id': interval['video_id'],
                'start_seconds': interval['start_seconds'],
                'end_seconds': interval['end_seconds'],
                'target_class_ids': target_ids,
                'sampled_frames_in_interval': len(selected_frames),
                'target_class_crop_frames': [
                    {'frame_number': number, 'timestamp_seconds': frame['timestamp_seconds']}
                    for number, frame in matched
                ],
                'has_target_class_crop': bool(matched),
            })
    return {
        'method': 'Crop proposal class IDs from the fixed two-second detector samples; coverage is not object-level verification.',
        'positive_intervals': coverage,
        'positive_interval_count': len(coverage),
        'intervals_with_target_class_crop': sum(row['has_target_class_crop'] for row in coverage),
        'intervals_without_target_class_crop': [
            row['query_id'] for row in coverage if not row['has_target_class_crop']
        ],
    }


def filter_crop_windows(results, threshold):
    """Rank by each window's strongest crop score, then apply an inclusive floor."""
    if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                                  or not math.isfinite(threshold) or not -1 <= threshold <= 1):
        raise ValueError('Crop similarity cutoff must be finite and between -1 and 1')

    scored = []
    for result in results:
        score = result.get('channels', {}).get('visual', {}).get('best_similarity')
        if (isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(score) or not -1 <= score <= 1):
            raise ValueError('Crop result is missing a finite visual similarity')
        scored.append((float(score), result))
    ranked = [result for _, result in sorted(scored, key=lambda item: item[0], reverse=True)]
    if threshold is None:
        return ranked
    return [result for result in ranked
            if result['channels']['visual']['best_similarity'] >= threshold]


def _verified_queries(manifest, crop_report, baseline_report):
    clips = validate_manifest(manifest)
    digest = crop_report.get('annotations_sha256')
    if not isinstance(digest, str) or baseline_report.get('annotations_sha256') != digest:
        raise ValueError('Crop and full-frame annotation SHA256 values must match')

    queries = {query['query_id']: query for query in manifest.get('queries', [])
               if query['review_status'] == 'verified'}
    crop_queries = {query['query_id']: query for query in crop_report.get('queries', [])}
    baseline_queries = {query['query_id']: query for query in baseline_report.get('queries', [])}
    if not queries or set(crop_queries) != set(queries) or set(baseline_queries) != set(queries):
        raise ValueError('Crop and baseline reports must cover every verified query exactly once')

    for query_id, query in queries.items():
        for report_query in (crop_queries[query_id], baseline_queries[query_id]):
            if report_query.get('query') != query['query'] or report_query.get('present') is not query['present']:
                raise ValueError('Reported query differs from the verified manifest')
        if crop_queries[query_id].get('modes', {}).get('crop_only', {}).get('status') != 'evaluated':
            raise ValueError('Crop-only query was not evaluated')
        baseline_visual = baseline_queries[query_id].get('modes', {}).get('visual', {})
        if baseline_visual.get('status') != 'evaluated':
            raise ValueError('Full-frame baseline visual query was not evaluated')
        for result in crop_queries[query_id]['modes']['crop_only'].get('results', []):
            clip = clips.get(result.get('video_id'))
            if (clip is None or result.get('end_seconds', math.inf) > clip['duration_seconds']
                    or result.get('source_sha256', clip['source_sha256']) != clip['source_sha256']):
                raise ValueError('Crop prediction is outside the verified source collection')
    return clips, queries, crop_queries, baseline_queries


def _evaluate_cutoff(queries, crop_queries, baseline_queries, threshold):
    per_query = {}
    positives = []
    negatives = []
    for query_id, query in queries.items():
        crop_results = crop_queries[query_id]['modes']['crop_only']['results']
        selected_results = filter_crop_windows(crop_results, threshold)
        metrics = score_query(query, selected_results)
        baseline_hit_at_5 = int(bool(baseline_queries[query_id]['modes']['visual']['metrics'].get('hit_at_5', 0)))
        per_query[query_id] = dict(
            metrics,
            crop_candidates_before_cutoff=len(crop_results),
            candidates_removed_by_cutoff=len(crop_results) - len(selected_results),
            baseline_hit_at_5=baseline_hit_at_5,
            newly_found_top5_positive=bool(query['present'] and not baseline_hit_at_5 and metrics['hit_at_5']),
        )
        (positives if query['present'] else negatives).append((query_id, metrics))

    preserved = [query_id for query_id, metrics in positives
                 if baseline_queries[query_id]['modes']['visual']['metrics'].get('hit_at_5', 0)
                 and metrics['hit_at_5']]
    required = [query_id for query_id, _ in positives
                if baseline_queries[query_id]['modes']['visual']['metrics'].get('hit_at_5', 0)]
    lost = [query_id for query_id in required if query_id not in preserved]
    result = {
        'threshold': threshold,
        'eligible': not lost,
        'preserved_baseline_top5_positives': preserved,
        'lost_baseline_top5_positives': lost,
        'required_baseline_top5_positives': required,
        'positive_queries': len(positives),
        'negative_queries': len(negatives),
        'per_query': per_query,
    }
    if positives:
        result['positive_hit_at_1'] = sum(metrics['hit_at_1'] for _, metrics in positives) / len(positives)
        result['positive_hit_at_5'] = sum(metrics['hit_at_5'] for _, metrics in positives) / len(positives)
    if negatives:
        result['negative_return_rate'] = sum(metrics['return_rate'] for _, metrics in negatives) / len(negatives)
        result['negative_returned_candidates'] = [metrics['returned_candidates'] for _, metrics in negatives]
        result['negative_queries_returning_candidates'] = [
            query_id for query_id, metrics in negatives if metrics['returned_candidates']
        ]
    else:
        result['negative_return_rate'] = None
        result['negative_returned_candidates'] = []
        result['negative_queries_returning_candidates'] = []
    result['newly_found_top5_positives'] = [
        query_id for query_id, query in queries.items()
        if query['present'] and per_query[query_id]['newly_found_top5_positive']
    ]
    return result


def sweep_crop_cutoffs(manifest, crop_report, baseline_report):
    """Sweep every distinct calibration window score and retain the no-floor run."""
    _, queries, crop_queries, baseline_queries = _verified_queries(
        manifest, crop_report, baseline_report)
    scores = set()
    for query in crop_queries.values():
        for result in query['modes']['crop_only'].get('results', []):
            score = result.get('channels', {}).get('visual', {}).get('best_similarity')
            if (isinstance(score, bool) or not isinstance(score, (int, float))
                    or not math.isfinite(score) or not -1 <= score <= 1):
                raise ValueError('Crop result is missing a finite visual similarity')
            scores.add(float(score))

    thresholds = [None, *sorted(scores)]
    trials = [_evaluate_cutoff(queries, crop_queries, baseline_queries, threshold)
              for threshold in thresholds]
    eligible = [trial for trial in trials if trial['eligible']]
    if not eligible:
        selected = None
    else:
        # Treat no floor as the lowest possible cutoff for the deterministic tie-break.
        selected = min(eligible, key=lambda trial: (
            trial['negative_return_rate'] if trial['negative_return_rate'] is not None else 0,
            -trial.get('positive_hit_at_1', 0),
            -math.inf if trial['threshold'] is None else trial['threshold'],
        ))
    return {
        'threshold_candidate_count': len(scores),
        'candidate_source': 'Distinct best crop similarities in the calibration crop-only top-100 window lists, plus no cutoff.',
        'selection_rule': {
            'preserve_every_positive_with_full_frame_hit_at_5': True,
            'minimize_negative_return_rate': True,
            'tie_break': 'Higher positive Hit@1, then lower cutoff. No cutoff sorts below numeric floors.',
        },
        'selected': selected,
        'trials': trials,
    }


def evaluate_fixed_crop_cutoff(manifest, crop_report, baseline_report, threshold):
    """Apply a frozen floor and enforce the minimum held-out validation sample."""
    clips, queries, crop_queries, baseline_queries = _verified_queries(
        manifest, crop_report, baseline_report)
    result = _evaluate_cutoff(queries, crop_queries, baseline_queries, threshold)
    original_sources = {
        clip.get('original_source_sha256') for clip in clips.values()
        if isinstance(clip.get('original_source_sha256'), str)
        and len(clip['original_source_sha256']) == 64
        and all(char in '0123456789abcdef' for char in clip['original_source_sha256'])
    }
    negative_queries_returning = len(result['negative_queries_returning_candidates'])
    requirements = [
        ('at_least_two_positive_queries', result['positive_queries'] >= 2),
        ('at_least_two_negative_queries', result['negative_queries'] >= 2),
        ('at_least_two_original_source_recordings', len(original_sources) >= 2),
        ('fewer_than_two_negative_queries_return_candidates', negative_queries_returning < 2),
        ('preserve_all_baseline_top5_positives', not result['lost_baseline_top5_positives']),
    ]
    failed_requirements = [name for name, passed in requirements if not passed]
    result['heldout_gate'] = {
        'positive_query_count': result['positive_queries'],
        'negative_queries_returning_candidates': negative_queries_returning,
        'negative_query_count': result['negative_queries'],
        'original_source_count': len(original_sources),
        'minimum_positive_queries': 2,
        'minimum_negative_queries': 2,
        'minimum_original_source_recordings': 2,
        'requires_fewer_than_two_negative_queries_returning_candidates': True,
        'lost_baseline_top5_positives': result['lost_baseline_top5_positives'],
        'failed_requirements': failed_requirements,
        'passed': not failed_requirements,
    }
    result['heldout_gate_passed'] = result['heldout_gate']['passed']
    return result


def _sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _latency_summary(report, mode):
    values = [query['modes'][mode].get('latency_seconds') for query in report.get('queries', [])
              if query.get('modes', {}).get(mode, {}).get('latency_seconds') is not None]
    values.sort()
    if not values:
        return {'query_count': 0, 'mean_seconds': None, 'median_seconds': None}
    middle = len(values) // 2
    median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
    return {
        'query_count': len(values),
        'mean_seconds': sum(values) / len(values),
        'median_seconds': median,
    }


def _sampling_summary(detections_document):
    by_video = {}
    for frame in detections_document.get('frames', []):
        by_video.setdefault(frame['video_id'], []).append(frame)
    return {
        video_id: {
            'sample_count': len(frames),
            'timestamp_step_seconds': sorted({
                round(float(right['timestamp_seconds']) - float(left['timestamp_seconds']), 9)
                for left, right in zip(frames, frames[1:])
            }),
            'source_fps': sorted({float(frame['source_fps']) for frame in frames
                                  if frame.get('source_fps') is not None}),
            'source_frame_index_step': sorted({
                int(right['frame_index']) - int(left['frame_index'])
                for left, right in zip(frames, frames[1:])
            }),
        }
        for video_id, frames in sorted(by_video.items())
    }


def build_validation_report(*, calibration_annotations, calibration_crop_report,
                            calibration_baseline_report, calibration_detections,
                            heldout_annotations, heldout_crop_report,
                            heldout_baseline_report, heldout_detections):
    """Build an immutable, file-hash-bound calibration and fixed-test report."""
    paths = {
        'calibration_annotations': Path(calibration_annotations),
        'calibration_crop_report': Path(calibration_crop_report),
        'calibration_baseline_report': Path(calibration_baseline_report),
        'calibration_detections': Path(calibration_detections),
        'heldout_annotations': Path(heldout_annotations),
        'heldout_crop_report': Path(heldout_crop_report),
        'heldout_baseline_report': Path(heldout_baseline_report),
        'heldout_detections': Path(heldout_detections),
    }
    raw = {name: path.read_bytes() for name, path in paths.items()}
    docs = {name: json.loads(payload) for name, payload in raw.items()}
    digest = {name: hashlib.sha256(payload).hexdigest() for name, payload in raw.items()}
    manifests = {
        'calibration': docs['calibration_annotations'],
        'heldout': docs['heldout_annotations'],
    }
    for name, key in (('calibration', 'calibration'), ('heldout', 'heldout')):
        validate_manifest(manifests[name])
        for report_key in (f'{key}_crop_report', f'{key}_baseline_report'):
            if docs[report_key].get('annotations_sha256') != digest[f'{key}_annotations']:
                raise ValueError(f'{report_key} annotation SHA256 does not match the loaded manifest')

    for key in ('calibration', 'heldout'):
        if docs[f'{key}_crop_report'].get('baseline_reproduction', {}).get('passed') is not True:
            raise ValueError(f'{key} crop report did not reproduce its full-frame baseline')
    calibration_retrieval = dict(docs['calibration_crop_report'].get('settings', {}))
    heldout_retrieval = dict(docs['heldout_crop_report'].get('settings', {}))
    calibration_retrieval.pop('schema', None)
    heldout_retrieval.pop('schema', None)
    if calibration_retrieval != heldout_retrieval:
        raise ValueError('Calibration and held-out retrieval settings differ')
    for field in ('weights_sha256', 'settings', 'ultralytics_version'):
        if docs['calibration_detections'].get(field) != docs['heldout_detections'].get(field):
            raise ValueError('Calibration and held-out crop detector settings differ: ' + field)
    calibration_models = {
        (frame.get('embedding_model'), frame.get('encoder_key'))
        for frame in docs['calibration_detections'].get('frames', [])
    }
    heldout_models = {
        (frame.get('embedding_model'), frame.get('encoder_key'))
        for frame in docs['heldout_detections'].get('frames', [])
    }
    if not calibration_models or calibration_models != heldout_models:
        raise ValueError('Calibration and held-out visual embedding models differ')

    disjoint = verify_source_disjoint(manifests['calibration'], manifests['heldout'])
    calibration = sweep_crop_cutoffs(
        manifests['calibration'], docs['calibration_crop_report'], docs['calibration_baseline_report'])
    if calibration['selected'] is None:
        raise ValueError('No calibration cutoff preserves all required positive Hit@5 queries')
    threshold = calibration['selected']['threshold']
    if (threshold is None or not math.isclose(
            threshold, FROZEN_CROP_CUTOFF, rel_tol=0.0, abs_tol=1e-12)):
        raise ValueError(
            'Calibration sweep no longer reproduces the frozen crop cutoff; '
            'do not use fresh held-out data to retune it')
    heldout = evaluate_fixed_crop_cutoff(
        manifests['heldout'], docs['heldout_crop_report'], docs['heldout_baseline_report'], threshold)

    calibration_source_frames = docs['calibration_detections'].get('frames', [])
    heldout_source_frames = docs['heldout_detections'].get('frames', [])
    for key, detection_doc, manifest in (
        ('calibration', docs['calibration_detections'], manifests['calibration']),
        ('heldout', docs['heldout_detections'], manifests['heldout']),
    ):
        if detection_doc.get('status') not in ('detected', 'indexed', 'complete'):
            raise ValueError(f'{key} crop detector artifact is not complete')
        coverage = target_crop_coverage(manifest, detection_doc)
        if key == 'calibration':
            calibration_coverage = coverage
        else:
            heldout_coverage = coverage

    def comparison_summary(report, full_frame_key='full_frame', crop_key='crop_only'):
        return {
            'full_frame': report.get('aggregates', {}).get(full_frame_key),
            'crop_only': report.get('aggregates', {}).get(crop_key),
            'warm_latency_seconds': {
                full_frame_key: _latency_summary(report, full_frame_key),
                crop_key: _latency_summary(report, crop_key),
            },
            'per_query': [{
                'query_id': query['query_id'],
                'present': query['present'],
                'full_frame': {
                    'metrics': query['modes'][full_frame_key].get('metrics'),
                    'first_relevant_rank': query['modes'][full_frame_key].get('first_relevant_rank'),
                    'warm_latency_seconds': query['modes'][full_frame_key].get('latency_seconds'),
                },
                'crop_only': {
                    'metrics': query['modes'][crop_key].get('metrics'),
                    'first_relevant_rank': query['modes'][crop_key].get('first_relevant_rank'),
                    'warm_latency_seconds': query['modes'][crop_key].get('latency_seconds'),
                },
            } for query in report.get('queries', [])],
        }

    # The calibration baseline is a Stage 13 evaluator report whose visual mode
    # must exactly equal the crop comparator's full-frame arm.
    if docs['calibration_baseline_report'].get('aggregates', {}).get('visual') != docs['calibration_crop_report'].get('aggregates', {}).get('full_frame'):
        raise ValueError('Calibration full-frame aggregate metrics differ between reports')
    if docs['heldout_baseline_report'].get('aggregates', {}).get('visual') != docs['heldout_crop_report'].get('aggregates', {}).get('full_frame'):
        raise ValueError('Held-out full-frame aggregate metrics differ between reports')

    return {
        'report_format': 'group8-stage13-crop-cutoff-validation-v1',
        'status': 'evaluated',
        'created_utc': __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        'input_files': {
            name: {'path': path.as_posix(), 'sha256': digest[name]}
            for name, path in paths.items()
        },
        'split': disjoint,
        'frozen_settings': {
            'visual_model': next((frame.get('embedding_model') for frame in calibration_source_frames if frame.get('embedding_model')), None),
            'encoder_key': next((frame.get('encoder_key') for frame in calibration_source_frames if frame.get('encoder_key')), None),
            'crop_detector': {
                'weights_sha256': docs['calibration_detections'].get('weights_sha256'),
                'ultralytics_version': docs['calibration_detections'].get('ultralytics_version'),
                'torch_version': docs['calibration_detections'].get('torch_version'),
                'settings': docs['calibration_detections'].get('settings'),
            },
            'retrieval': docs['calibration_crop_report'].get('settings'),
            'crop_similarity_cutoff': FROZEN_CROP_CUTOFF,
            'crop_window_ranking': 'Descending strongest crop visual similarity per four-second window; timestamps remain the original window bounds.',
            'frame_sampling_by_video': {
                'calibration': _sampling_summary(docs['calibration_detections']),
                'heldout': _sampling_summary(docs['heldout_detections']),
            },
            'window_seconds': 4,
            'candidate_limit': 100,
            'limit': 100,
            'temporal_relevance': 'overlap coefficient >= 0.5; timestamp windows preserved from existing reports',
            'caption_drafts_used': False,
        },
        'calibration_comparison': comparison_summary(docs['calibration_crop_report']),
        'calibration_cutoff_sweep': calibration,
        'selected_cutoff': threshold,
        'calibration_detector_coverage': calibration_coverage,
        'heldout_comparison': comparison_summary(docs['heldout_crop_report']),
        'heldout_fixed_cutoff': heldout,
        'heldout_detector_coverage': heldout_coverage,
        'product_decision': {
            'crop_ranking_default_enabled': False,
            'crop_cutoff_default_enabled': False,
            'reason': 'Fresh-source cutoff gate failed one or more minimum sample, negative-return, or positive-preservation requirements; keep application behavior unchanged.'
            if not heldout['heldout_gate_passed'] else 'Fresh-source cutoff gate passed; opt-in integration and production acceptance checks are still required.',
            'minimum_verified_positive_queries': 2,
            'minimum_verified_negative_queries': 2,
            'minimum_distinct_original_sources': 2,
            'production_acceptance_required_before_enablement': True,
            'physical_cctv_commissioning_in_scope': False,
        },
        'interpretation': (
            'The held-out set is a fixed source-disjoint validation collection and is not a representative population benchmark. '
            'The cutoff is fixed from the prior calibration set and is not retuned on these labels. '
            'A missing target-class crop means detector proposal coverage was absent at sampled frames; '
            'it is not proof the object was absent.'
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration-annotations', type=Path,
                        default=Path('datasets/mevid/G507/evaluation/validation_round2/annotations.confirmed.json'))
    parser.add_argument('--calibration-crop-report', type=Path,
                        default=Path('outputs/stage13/validation_round2/comparison.json'))
    parser.add_argument('--calibration-baseline-report', type=Path,
                        default=Path('outputs/stage13/validation_round2/full_frame_evaluation.json'))
    parser.add_argument('--calibration-detections', type=Path,
                        default=Path('outputs/stage13/validation_round2/crops/detections.json'))
    parser.add_argument('--heldout-annotations', type=Path,
                        default=Path('datasets/mevid/G507/evaluation/frame_aligned/interval_review_v1/annotations.verified.json'))
    parser.add_argument('--heldout-crop-report', type=Path,
                        default=Path('outputs/stage13/heldout_crop_comparison_20261120.json'))
    parser.add_argument('--heldout-baseline-report', type=Path,
                        default=Path('outputs/stage13/human_confirmed_positive_and_negative_evaluation_20261120.json'))
    parser.add_argument('--heldout-detections', type=Path,
                        default=Path('outputs/stage13/object_crops/full/detections.json'))
    parser.add_argument('--output', type=Path, default=Path('outputs/stage13/crop_cutoff_validation_20261120.json'))
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    report = build_validation_report(
        calibration_annotations=args.calibration_annotations,
        calibration_crop_report=args.calibration_crop_report,
        calibration_baseline_report=args.calibration_baseline_report,
        calibration_detections=args.calibration_detections,
        heldout_annotations=args.heldout_annotations,
        heldout_crop_report=args.heldout_crop_report,
        heldout_baseline_report=args.heldout_baseline_report,
        heldout_detections=args.heldout_detections,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({
        'status': report['status'],
        'selected_cutoff': report['selected_cutoff'],
        'heldout_gate_passed': report['heldout_fixed_cutoff']['heldout_gate_passed'],
        'output': str(args.output.resolve()),
    }))
    return report


if __name__ == '__main__':
    main()
