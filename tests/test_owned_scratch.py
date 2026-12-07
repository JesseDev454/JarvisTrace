import os

from src import owned_scratch


def test_recovery_owns_instance_and_resumes_without_touching_unknown_files(tmp_path, monkeypatch):
    root = tmp_path / 'jarvistrace-scratch-v1'
    first = owned_scratch.allocate('timeline', root=root)
    old = owned_scratch.allocate('worker', root=root)
    unrelated = root / 'unrelated'
    unrelated.mkdir()
    (unrelated / 'recording.mp4').write_bytes(b'keep')
    (first / 'source.mp4').write_bytes(b'active')
    (old / 'lost.bin').write_bytes(b'lost')
    assert owned_scratch.reconcile(root=root)['owners'] == 0

    meta = owned_scratch.read_owner(old)
    meta['started'] -= 20
    owned_scratch.write_owner(old, meta)
    original = owned_scratch.shutil.rmtree

    def interrupted(path):
        (path / 'lost.bin').unlink()
        raise OSError('simulated interruption')

    (old / 'ffmpeg').mkdir()
    (old / 'lost.bin').replace(old / 'ffmpeg' / 'lost.bin')
    monkeypatch.setattr(owned_scratch.shutil, 'rmtree', interrupted)
    assert owned_scratch.reconcile(root=root)['deferred'] == 1
    assert owned_scratch.read_owner(old) == meta
    monkeypatch.setattr(owned_scratch.shutil, 'rmtree', original)
    assert owned_scratch.reconcile(root=root)['owners'] == 1
    assert not old.exists()
    assert (first / 'source.mp4').read_bytes() == b'active'
    assert (unrelated / 'recording.mp4').read_bytes() == b'keep'


def test_browser_scratch_does_not_reclaim_while_consumer_is_live(tmp_path):
    root = tmp_path / 'jarvistrace-scratch-v1'
    path = owned_scratch.allocate('browser', root=root)
    meta = owned_scratch.read_owner(path)
    meta['started'] -= 20
    meta['consumer'] = owned_scratch.identity(os.getpid())
    owned_scratch.write_owner(path, meta)
    assert owned_scratch.reconcile(root=root)['owners'] == 0
    assert path.exists()


def test_unrecognized_and_malformed_owners_are_preserved(tmp_path):
    root = tmp_path / 'jarvistrace-scratch-v1'
    path = owned_scratch.allocate('ffmpeg', root=root)
    protected = path / 'original.mp4'
    protected.write_bytes(b'keep')
    (path / owned_scratch.OWNER_FILE).write_text('{}', encoding='utf8')
    assert owned_scratch.reconcile(root=root)['deferred'] == 1
    assert protected.read_bytes() == b'keep'
