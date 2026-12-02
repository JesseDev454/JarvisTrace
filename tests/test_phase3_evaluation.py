from tools.phase3_evaluate import evaluate, iou


def test_iou_handles_disjoint_and_equal_boxes():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert iou([0, 0, 10, 10], [10, 10, 12, 12]) == 0


def test_duplicate_detection_is_false_positive_and_sampled_id_change_is_counted():
    box = [0, 0, 10, 10]
    labels = {'classes': ['bottle'], 'frames': [
        {'seconds': t, 'objects': [['subject', 'bottle', box, 'stationary']]}
        for t in [1, 2]
    ]}

    def candidate(score, track):
        return {'category': 'bottle', 'box': box, 'confidence': score, 'tracks': {'bytetrack': track}}

    report = {'tracks': {'bytetrack': {}}, 'frames': [
        {'seconds': 1, 'detections': [candidate(.9, '1'), candidate(.4, 'extra')]},
        {'seconds': 2, 'detections': [candidate(.8, '2')]},
    ]}
    metrics = evaluate(labels, report, .25)['bottle']
    assert (metrics['tp'], metrics['fp'], metrics['fn']) == (2, 1, 0)
    assert metrics['trackers']['bytetrack'] == {'assigned': 2, 'sampled_id_changes': 1}
