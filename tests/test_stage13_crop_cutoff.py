import copy
import unittest

from src.stage13_crop_cutoff import (
    evaluate_fixed_crop_cutoff,
    filter_crop_windows,
    sweep_crop_cutoffs,
    verify_source_disjoint,
)


def interval(video_id, start, end, similarity=None):
    row = {
        'video_id': video_id,
        'start_seconds': start,
        'end_seconds': end,
        'channels': {'visual': {'best_similarity': similarity}},
    }
    return row


def inputs():
    manifest = {
        'format': 'group8-stage13-annotations-v1',
        'clips': [{
            'video_id': 'clip-a',
            'duration_seconds': 12,
            'source_sha256': 'a' * 64,
            'clip_path': 'clip-a.mp4',
            'source_filename': 'source-a.mp4',
            'source_offset_seconds': 0,
            'camera_id': 'G507',
            'original_source_sha256': 'b' * 64,
        }],
        'queries': [
            {
                'query_id': 'positive',
                'query': 'a person carrying a backpack',
                'target_category': 'backpack',
                'present': True,
                'review_status': 'verified',
                'reviewer': 'Goodluck Kassa',
                'independent_of_predictions': True,
                'scope_video_ids': ['clip-a'],
                'scope_review_complete': True,
                'relevant_intervals': [
                    {'video_id': 'clip-a', 'start_seconds': 4, 'end_seconds': 8},
                ],
            },
            {
                'query_id': 'negative',
                'query': 'a red suitcase',
                'target_category': 'suitcase',
                'present': False,
                'review_status': 'verified',
                'reviewer': 'Goodluck Kassa',
                'independent_of_predictions': True,
                'scope_video_ids': ['clip-a'],
                'scope_review_complete': True,
                'relevant_intervals': [],
            },
        ],
    }
    crop_report = {
        'annotations_sha256': 'digest',
        'queries': [
            {
                'query_id': 'positive',
                'query': 'a person carrying a backpack',
                'present': True,
                'modes': {'crop_only': {'status': 'evaluated', 'results': [
                    interval('clip-a', 0, 4, 0.32),
                    interval('clip-a', 4, 8, 0.30),
                    interval('clip-a', 8, 12, 0.24),
                ]}},
            },
            {
                'query_id': 'negative',
                'query': 'a red suitcase',
                'present': False,
                'modes': {'crop_only': {'status': 'evaluated', 'results': [
                    interval('clip-a', 0, 4, 0.26),
                    interval('clip-a', 4, 8, 0.22),
                ]}},
            },
        ],
    }
    baseline_report = {
        'annotations_sha256': 'digest',
        'queries': [
            {
                'query_id': 'positive',
                'query': 'a person carrying a backpack',
                'present': True,
                'modes': {'visual': {'status': 'evaluated', 'metrics': {'hit_at_5': 1}}},
            },
            {
                'query_id': 'negative',
                'query': 'a red suitcase',
                'present': False,
                'modes': {'visual': {'status': 'evaluated', 'metrics': {'return_rate': 1}}},
            },
        ],
    }
    return manifest, crop_report, baseline_report


def adequately_sized_inputs():
    manifest, crop_report, baseline_report = inputs()
    manifest['clips'].append({
        'video_id': 'clip-b',
        'duration_seconds': 12,
        'source_sha256': 'c' * 64,
        'clip_path': 'clip-b.mp4',
        'source_filename': 'source-b.avi',
        'source_offset_seconds': 0,
        'camera_id': 'G507',
        'original_source_sha256': 'd' * 64,
    })
    for query in manifest['queries']:
        query['scope_video_ids'] = ['clip-a', 'clip-b']

    second_positive = copy.deepcopy(manifest['queries'][0])
    second_positive.update({
        'query_id': 'positive-2',
        'query': 'a person carrying a bag',
        'target_category': 'bag',
        'relevant_intervals': [
            {'video_id': 'clip-b', 'start_seconds': 4, 'end_seconds': 8},
        ],
    })
    second_negative = copy.deepcopy(manifest['queries'][1])
    second_negative.update({
        'query_id': 'negative-2',
        'query': 'a laptop on a bench',
    })
    manifest['queries'].extend([second_positive, second_negative])

    crop_report['queries'].extend([
        {
            'query_id': 'positive-2',
            'query': 'a person carrying a bag',
            'present': True,
            'modes': {'crop_only': {'status': 'evaluated', 'results': [
                interval('clip-b', 0, 4, 0.31),
                interval('clip-b', 4, 8, 0.32),
                interval('clip-b', 8, 12, 0.20),
            ]}},
        },
        {
            'query_id': 'negative-2',
            'query': 'a laptop on a bench',
            'present': False,
            'modes': {'crop_only': {'status': 'evaluated', 'results': [
                interval('clip-b', 0, 4, 0.20),
                interval('clip-b', 4, 8, 0.19),
            ]}},
        },
    ])
    baseline_report['queries'].extend([
        {
            'query_id': 'positive-2',
            'query': 'a person carrying a bag',
            'present': True,
            'modes': {'visual': {'status': 'evaluated', 'metrics': {'hit_at_5': 1}}},
        },
        {
            'query_id': 'negative-2',
            'query': 'a laptop on a bench',
            'present': False,
            'modes': {'visual': {'status': 'evaluated', 'metrics': {'return_rate': 1}}},
        },
    ])
    return manifest, crop_report, baseline_report


class CropCutoffTests(unittest.TestCase):
    def test_cutoff_includes_a_window_exactly_on_the_boundary(self):
        rows = [interval('clip-a', 0, 4, 0.30), interval('clip-a', 4, 8, 0.29)]

        self.assertEqual(filter_crop_windows(rows, 0.30), rows[:1])

    def test_crop_windows_are_ranked_by_strongest_similarity(self):
        low = interval('clip-a', 0, 4, 0.28)
        high = interval('clip-a', 4, 8, 0.36)

        self.assertEqual(filter_crop_windows([low, high], None), [high, low])

    def test_sweep_selects_cutoff_that_rejects_negative_and_preserves_baseline_hit(self):
        manifest, crop_report, baseline_report = inputs()

        result = sweep_crop_cutoffs(
            manifest,
            crop_report,
            baseline_report,
        )

        self.assertEqual(result['selected']['threshold'], 0.30)
        self.assertEqual(result['selected']['negative_return_rate'], 0.0)
        self.assertEqual(result['selected']['preserved_baseline_top5_positives'], ['positive'])
        self.assertEqual(result['selected']['per_query']['positive']['hit_at_5'], 1)
        self.assertEqual(result['selected']['per_query']['negative']['returned_candidates'], 0)
        self.assertEqual(result['selected']['per_query']['negative']['crop_candidates_before_cutoff'], 2)
        self.assertEqual(result['selected']['per_query']['negative']['candidates_removed_by_cutoff'], 2)

    def test_sweep_rejects_a_candidate_that_loses_a_baseline_top5_positive(self):
        manifest, crop_report, baseline_report = inputs()
        positive = crop_report['queries'][0]
        positive['modes']['crop_only']['results'].append(interval('clip-a', 0, 4, 0.34))
        positive['modes']['crop_only']['results'].sort(
            key=lambda row: row['channels']['visual']['best_similarity'],
            reverse=True,
        )

        result = sweep_crop_cutoffs(manifest, crop_report, baseline_report)

        too_high = next(trial for trial in result['trials'] if trial['threshold'] == 0.32)
        self.assertFalse(too_high['eligible'])
        self.assertEqual(too_high['lost_baseline_top5_positives'], ['positive'])

    def test_sweep_rejects_manifest_hash_mismatch_before_scoring(self):
        manifest, crop_report, baseline_report = inputs()
        changed = copy.deepcopy(baseline_report)
        changed['annotations_sha256'] = 'different'

        with self.assertRaisesRegex(ValueError, 'SHA256'):
            sweep_crop_cutoffs(manifest, crop_report, changed)

    def test_validation_report_binds_each_report_to_exact_annotation_file(self):
        import json
        import tempfile
        from pathlib import Path
        from src.stage13_crop_cutoff import build_validation_report

        manifest, _, _ = inputs()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            documents = {
                'calibration_annotations': manifest,
                'calibration_crop_report': {'annotations_sha256': 'wrong-digest'},
                'calibration_baseline_report': {'annotations_sha256': 'wrong-digest'},
                'calibration_detections': {},
                'heldout_annotations': manifest,
                'heldout_crop_report': {},
                'heldout_baseline_report': {},
                'heldout_detections': {},
            }
            paths = {}
            for name, document in documents.items():
                path = root / (name + '.json')
                path.write_text(json.dumps(document), encoding='utf-8')
                paths[name] = path

            with self.assertRaisesRegex(ValueError, 'does not match the loaded manifest'):
                build_validation_report(**paths)

    def test_calibration_and_heldout_sets_must_be_source_disjoint(self):
        calibration, _, _ = inputs()
        heldout = copy.deepcopy(calibration)
        heldout['clips'][0]['original_source_sha256'] = 'c' * 64

        split = verify_source_disjoint(calibration, heldout)

        self.assertEqual(split['calibration_source_count'], 1)
        self.assertEqual(split['heldout_source_count'], 1)
        self.assertEqual(split['shared_source_hashes'], [])
        heldout['clips'][0]['original_source_sha256'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'overlap'):
            verify_source_disjoint(calibration, heldout)

    def test_heldout_cutoff_reports_each_negative_return_and_baseline_positive_loss(self):
        manifest, crop_report, baseline_report = inputs()

        result = evaluate_fixed_crop_cutoff(manifest, crop_report, baseline_report, 0.22)

        self.assertEqual(result['negative_queries_returning_candidates'], ['negative'])
        self.assertEqual(result['lost_baseline_top5_positives'], [])
        self.assertEqual(result['per_query']['negative']['crop_candidates_before_cutoff'], 2)
        self.assertEqual(result['per_query']['negative']['candidates_removed_by_cutoff'], 0)
        self.assertFalse(result['heldout_gate_passed'])
        self.assertEqual(result['heldout_gate']['positive_query_count'], 1)
        self.assertEqual(result['heldout_gate']['negative_query_count'], 1)
        self.assertEqual(result['heldout_gate']['original_source_count'], 1)
        self.assertEqual(result['heldout_gate']['failed_requirements'], [
            'at_least_two_positive_queries',
            'at_least_two_negative_queries',
            'at_least_two_original_source_recordings',
        ])

    def test_fresh_gate_passes_only_with_two_positives_negatives_and_sources(self):
        manifest, crop_report, baseline_report = adequately_sized_inputs()

        result = evaluate_fixed_crop_cutoff(manifest, crop_report, baseline_report, 0.30)

        self.assertTrue(result['heldout_gate_passed'])
        self.assertEqual(result['heldout_gate']['positive_query_count'], 2)
        self.assertEqual(result['heldout_gate']['negative_query_count'], 2)
        self.assertEqual(result['heldout_gate']['original_source_count'], 2)
        self.assertEqual(result['negative_queries_returning_candidates'], [])
        self.assertEqual(result['lost_baseline_top5_positives'], [])

    def test_detector_coverage_lists_intervals_without_a_target_class_crop(self):
        from src.stage13_crop_cutoff import target_crop_coverage

        manifest, _, _ = inputs()
        detections = {
            'frames': [
                {'video_id': 'clip-a', 'source_sha256': 'a' * 64, 'timestamp_seconds': 2},
                {'video_id': 'clip-a', 'source_sha256': 'a' * 64, 'timestamp_seconds': 6},
            ],
            'crops': [
                {'frame_number': 0, 'class_id': 26},
                {'frame_number': 1, 'class_id': 26},
            ],
        }

        coverage = target_crop_coverage(manifest, detections)

        self.assertEqual(len(coverage['positive_intervals']), 1)
        self.assertFalse(coverage['positive_intervals'][0]['has_target_class_crop'])
        self.assertEqual(coverage['positive_intervals'][0]['query_id'], 'positive')


if __name__ == '__main__':
    unittest.main()
