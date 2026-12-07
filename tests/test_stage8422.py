import asyncio
import json
import shutil
import subprocess

import pytest


def test_admission_bounds_queue_and_drops_abandoned_waiters():
    from src.search_admission import SearchAdmission

    async def scenario():
        admission = SearchAdmission(waiters=1, timeout=.1)

        async def connected():
            return False

        async def disconnected():
            return True

        assert await admission.acquire(connected) == 'immediate'
        second = asyncio.create_task(admission.acquire(connected))
        await asyncio.sleep(.01)
        assert await admission.acquire(connected) == 'queue_full'
        admission.release()
        assert await second == 'queued'
        assert await admission.acquire(disconnected) == 'disconnected'
        assert await admission.acquire(connected) == 'deadline'
        admission.release()
        assert await admission.acquire(connected) == 'immediate'
        admission.release()

    asyncio.run(scenario())


def test_closed_notice_is_durable_deduplicated_and_outside_open_inputs(tmp_path):
    from src.ts_finalization import note_closed

    root = tmp_path/'ts'
    source = root/'camera'/'1796631200-125000.ts'
    source.parent.mkdir(parents=True)
    source.write_bytes(b'test')
    journal = tmp_path/'journal'
    with pytest.raises(ValueError, match='closure'):
        note_closed(root, journal, source, 'camera', '2026-12-07T13:01:00Z', confirmed=False)
    assert not journal.exists()
    notice = note_closed(root, journal, source, 'camera', '2026-12-07T13:01:00Z', confirmed=True)
    duplicate = note_closed(root, journal, source, 'camera', '2026-12-07T13:01:08Z', confirmed=True)
    assert duplicate == notice
    payload = json.loads(notice.read_text())
    assert payload['relative'] == 'camera/1796631200-125000.ts'
    assert payload['closed_at'].startswith('2026-12-07T13:01:00')
    with pytest.raises(ValueError):
        note_closed(root, journal, source, 'other-camera', '2026-12-07T13:01:00Z', confirmed=True)


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='requires FFmpeg tools')
def test_interrupted_conversion_recovers_and_preserves_decoded_video(tmp_path, monkeypatch):
    from src import ts_finalization

    root = tmp_path/'ts'
    source = root/'camera'/'1796631200-125000.ts'
    output = tmp_path/'mp4'
    source.parent.mkdir(parents=True)
    output.mkdir()
    actual_run = subprocess.run
    actual_run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=64x64:rate=24',
                '-frames:v','54','-c:v','libx264','-g','24','-threads','1','-f','mpegts',str(source)], check=True)
    notice = ts_finalization.note_closed(root,tmp_path/'journal',source,'camera',
                                         '2026-12-07T13:01:00Z',confirmed=True)

    def run_then_interrupt(*args, **kwargs):
        result = actual_run(*args, **kwargs)
        if args[0][-1].endswith('.remux'):
            raise OSError('forced stop before publication')
        return result

    monkeypatch.setattr(ts_finalization.subprocess,'run',run_then_interrupt)
    with pytest.raises(OSError,match='forced stop'):
        ts_finalization.convert(notice,root,output)
    assert not list(output.rglob('*.mp4'))
    assert len(list(output.rglob('*.remux'))) == 1
    monkeypatch.setattr(ts_finalization.subprocess,'run',actual_run)
    target, metadata = ts_finalization.convert(notice,root,output)
    assert metadata['video_packets'] == 54
    assert metadata['capture_start'] == '2026-12-07T08:13:20.125000+00:00'
    assert ts_finalization.convert(notice,root,output) == (target,metadata)

    def proof(path):
        output = subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(path),
                                          '-an','-pix_fmt','yuv420p','-f','framemd5','-'], text=True)
        return [line.split(',')[-1].strip() for line in output.splitlines() if line and not line.startswith('#')]

    assert proof(source) == proof(target)
    assert not list(output.rglob('*.remux'))
