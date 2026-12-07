import json

import pytest

from src.segment_reconciliation import queue_finalized_segment


def test_durable_reconciliation_requires_finalization_and_scopes_source(tmp_path):
    recordings, spool = tmp_path/'recordings', tmp_path/'spool'
    camera = recordings/'camera-a'
    camera.mkdir(parents=True)
    clip = camera/'1796634010-087706.mp4'
    clip.write_bytes(b'fixture')
    with pytest.raises(ValueError, match='confirmed'):
        queue_finalized_segment(clip, recordings, spool, confirmed=False)
    with pytest.raises(ValueError, match='recording root'):
        queue_finalized_segment(clip, spool, spool, confirmed=True)
    marker = queue_finalized_segment(clip, recordings, spool, confirmed=True)
    assert marker.name.endswith('.pending.json')
    assert list(spool.iterdir()) == [marker]
    data = json.loads(marker.read_text())
    assert data['path'] == 'camera-a' and data['segment_path'] == str(clip.resolve())
