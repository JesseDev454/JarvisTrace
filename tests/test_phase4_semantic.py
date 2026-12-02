from src.phase4_semantic import clipped_box, evidence_rows, profile_key, search


def test_context_and_track_sampling_keeps_untracked_evidence():
    untracked = dict(confidence=.8, tracks={})
    tracked = dict(confidence=.7, tracks={'bytetrack':'one'})
    better = dict(confidence=.9, tracks={'bytetrack':'one'})
    frames, reps = evidence_rows({'frames': [
        {'frame': 1, 'detections': [untracked, tracked]},
        {'frame': 2, 'detections': [better]},
    ]})
    assert frames[1]['detections'][0] is untracked
    assert reps == {'one': (2, better)}
    assert clipped_box([0, 2, 10, 15], 20, 20, .2) == (0, 0, 13, 18)
    assert profile_key('encoder', 'frame') != profile_key('encoder', 'track')


def test_scoped_fusion_and_pagination(monkeypatch):
    import src.phase4_semantic as semantic
    monkeypatch.setattr(semantic, '_identity', lambda _: 'encoder')
    encoder = type('Encoder', (), {'encode_text': lambda self, query: [1]})()
    calls = []

    class Index:
        def search(self, vector, key, **options):
            calls.append(options)
            return [dict(video_id='one', camera_id='cam', source_sha256='sha',
                         source_video_path='video.mp4', duration_seconds=12,
                         timestamp_seconds=t, similarity=score) for t, score in [(1,.8),(5,.7)]]

    output = search('bag', sources=['frame','object'], offset=1, limit=1,
                    category='backpack', camera_ids=['cam'], encoder=encoder, index=Index())
    assert output['total'] == 2
    assert output['results'][0]['start_seconds'] == 4
    assert all(call['camera_ids'] == ['cam'] for call in calls)
    assert 'crop_class_ids' not in calls[0]
    assert calls[1]['crop_class_ids'] == [24]
    accepted = search('bag', sources=['frame','object'], limit=5,
                      channel_minimums={'frame':.8,'object':.9}, encoder=encoder, index=Index())
    assert accepted['raw_total'] == 2
    assert accepted['total'] == 1
    assert set(accepted['results'][0]['channels']) == {'frame'}
