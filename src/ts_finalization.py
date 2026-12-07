"""Durable, opt-in MediaMTX MPEG-TS to MP4 finalization."""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from src.owned_scratch import _recovery_lock
from src.playback_timing import media_executable
from src.stage12_ingest import MAX_UPLOAD_BYTES, segment_start_from_record_path, sha256_file


REVISION = 'mpegts-video-copy-v1'
COMMAND = ('-map', '0:v:0', '-an', '-c:v', 'copy', '-movflags', '+faststart', '-f', 'mp4')
MAX_PACKETS = 14400


def utc():
    return datetime.now(timezone.utc)


def _timestamp(value):
    stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if stamp.tzinfo is None:
        raise ValueError('Closure time needs an explicit timezone')
    return stamp.astimezone(timezone.utc)


def _write(path, payload, *, first=False):
    temporary = path.with_name('.'+uuid4().hex+'.tmp')
    try:
        with temporary.open('x', encoding='utf8') as out:
            json.dump(payload, out, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        if first:
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _bounded_path(root, relative, kind):
    if relative.is_absolute() or '..' in relative.parts or relative.suffix.lower() != kind:
        raise ValueError('Invalid segment name')
    path = root.joinpath(*relative.parts)
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError('Segment must remain under its private root')
    return path


def note_closed(root, journal, segment, camera, closed_at, *, confirmed):
    if not confirmed:
        raise ValueError('Trusted recorder closure or operator confirmation is required')
    root = root.resolve(strict=True)
    source = segment.resolve(strict=True)
    relative = PurePosixPath(source.relative_to(root).as_posix())
    captured = segment_start_from_record_path(source.name)
    stamp = _timestamp(closed_at)
    if (relative.parent.as_posix() != camera or _bounded_path(root, relative, '.ts') != source
            or not source.is_file() or captured is None or stamp < captured):
        raise ValueError('Invalid closed MediaMTX segment')
    key = sha256(relative.as_posix().encode()).hexdigest()
    journal.mkdir(parents=True, exist_ok=True)
    path = journal / (key + '.closed.json')
    _write(path, dict(relative=relative.as_posix(), camera=camera, closed_at=stamp.isoformat(),
                      capture_start=captured.isoformat()), first=True)
    return path


def _clock(path):
    args = [media_executable('ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-show_packets',
            '-show_streams', '-show_entries', 'stream=codec_name,width,height,time_base:packet=pts,dts,flags',
            '-of', 'json', str(path)]
    report = json.loads(subprocess.check_output(args, stderr=subprocess.PIPE, timeout=20))
    stream = report['streams'][0]
    clock = Fraction(stream['time_base'])
    if not 0 < len(report['packets']) <= MAX_PACKETS:
        raise ValueError('Unsupported segment packet count')
    pts = [int(packet['pts']) for packet in report['packets']]
    epoch = min(pts)
    samples = [((time-epoch)*clock, (int(packet['dts'])-epoch)*clock, 'K' in packet['flags'])
               for time, packet in zip(pts, report['packets'])]
    return (stream['codec_name'], stream['width'], stream['height']), samples


def _equivalent(before, after):
    old_stream, old_packets = before
    new_stream, new_packets = after
    if old_stream != new_stream or len(old_packets) != len(new_packets):
        return False
    # MPEG-TS and MP4 may choose different integer time bases. Compare on the
    # relative media clock, including decode order and independent-frame flags.
    tolerance = Fraction(1, 1000)
    return all(abs(a[0]-b[0]) <= tolerance and abs(a[1]-b[1]) <= tolerance and a[2] == b[2]
               for a,b in zip(old_packets,new_packets))


def convert(notice, root, output):
    record = json.loads(notice.read_text(encoding='utf8'))
    relative = PurePosixPath(record['relative'])
    key = sha256(relative.as_posix().encode()).hexdigest()
    if notice.name != key+'.closed.json' or relative.parent.as_posix() != record['camera']:
        raise ValueError('Closure record identity differs from its source')
    source = _bounded_path(root.resolve(strict=True), relative, '.ts')
    target = _bounded_path(output.resolve(strict=True), relative.with_suffix('.mp4'), '.mp4')
    stamp = segment_start_from_record_path(source.name)
    if stamp is None or stamp != _timestamp(record['capture_start']) or _timestamp(record['closed_at']) < stamp:
        raise ValueError('Invalid recorder clock')
    size = source.stat().st_size
    if not 0 < size <= MAX_UPLOAD_BYTES or shutil.disk_usage(output).free < 2*size:
        raise OSError('Insufficient storage or unsupported recording size')
    provenance = notice.with_name(key+'.converted.json')
    if provenance.exists():
        saved = json.loads(provenance.read_text(encoding='utf8'))
        if (sha256_file(source) != saved['source_sha256'] or
                sha256_file(target) != saved['mp4_sha256'] or saved['revision'] != REVISION):
            raise ValueError('Saved conversion no longer matches its source or derived file')
        return target, saved
    started = perf_counter()
    original_digest = sha256_file(source)
    original_clock = _clock(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name('.'+key+'.remux')
    # Recover interrupted runs from the closure marker. Only this key's
    # unpublished private partial can be replaced.
    if partial.is_symlink():
        raise ValueError('Partial output redirects outside private storage')
    transcode_started = perf_counter()
    subprocess.run([media_executable('ffmpeg'), '-nostdin', '-v', 'error', '-xerror', '-y',
                    '-i', str(source), *COMMAND, str(partial)], check=True, timeout=60,
                   stderr=subprocess.PIPE)
    remux_seconds = perf_counter()-transcode_started
    if not _equivalent(original_clock, _clock(partial)) or sha256_file(source) != original_digest:
        raise ValueError('Converted stream differs in packet timing or source changed')
    output_digest = sha256_file(partial)
    if target.exists():
        if sha256_file(target) != output_digest:
            raise ValueError('Existing derived file belongs to different evidence')
        partial.unlink()
    else:
        with partial.open('r+b') as handle:
            os.fsync(handle.fileno())
        partial.replace(target)
    result = dict(**record, revision=REVISION, arguments=list(COMMAND), source_sha256=original_digest,
                  mp4_sha256=output_digest, source_bytes=size, mp4_bytes=target.stat().st_size,
                  video_packets=len(original_clock[1]), converted_at=utc().isoformat(),
                  ffmpeg_version=subprocess.check_output([media_executable('ffmpeg'), '-version'],
                                                         text=True, timeout=5).splitlines()[0],
                  remux_seconds=remux_seconds, conversion_seconds=perf_counter()-started)
    _write(provenance, result)
    return target, result


def replay(root, output, journal, port, token):
    from src.continuous_segments import LocalOnly, emit

    opener = build_opener(ProxyHandler({}), LocalOnly())
    journal.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    with _recovery_lock(journal):
        for notice in sorted(journal.glob('*.closed.json'), key=lambda path: path.stat().st_mtime_ns):
            key = notice.name.removesuffix('.closed.json')
            accepted = journal / (key+'.accepted.json')
            if accepted.exists():
                continue
            try:
                target, evidence = convert(notice, root, output)
                payload = dict(path=evidence['camera'], segment_path=str(target), notified_at=evidence['closed_at'])
                request = Request(f'http://127.0.0.1:{port}/api/mediamtx/segment',
                                  data=json.dumps(payload).encode(),
                                  headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
                with opener.open(request, timeout=40) as response:
                    if response.status != 202:
                        continue
                    receipt = json.load(response)
                _write(accepted, dict(receipt=receipt, accepted_at=utc().isoformat()))
                emit('ts_segment_accepted', closed_at=evidence['closed_at'], key=key,
                     video_id=receipt['video_id'], conversion_seconds=evidence['conversion_seconds'])
            except HTTPError as error:
                emit('ts_receipt_deferred', key=key, status=error.code)
            except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.SubprocessError) as error:
                emit('ts_conversion_deferred', key=key, error_type=type(error).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('record-closure','serve','once'))
    parser.add_argument('--segment', type=Path)
    parser.add_argument('--camera')
    parser.add_argument('--closed-at')
    parser.add_argument('--confirmed-finalized', action='store_true')
    args = parser.parse_args()
    root = Path(os.environ['JARVISTRACE_TS_SOURCE_ROOT'])
    journal = Path(os.environ['JARVISTRACE_TS_JOURNAL'])
    if args.action == 'record-closure':
        if not all([args.segment,args.camera,args.closed_at]):
            parser.error('Segment, camera, and closure time are required')
        note_closed(root, journal, args.segment, args.camera, args.closed_at, confirmed=args.confirmed_finalized)
        return
    output = Path(os.environ['JARVISTRACE_MEDIAMTX_RECORDINGS_ROOT'])
    port = int(os.environ['JARVISTRACE_MEDIAMTX_HOOK_PORT'])
    token = os.environ['JARVISTRACE_MEDIAMTX_TOKEN']
    if not 1024 <= port <= 65535 or not token:
        parser.error('A dedicated loopback port and completion token are required')
    while True:
        replay(root, output, journal, port, token)
        if args.action == 'once':
            break
        sleep(.5)


if __name__=='__main__':
    main()
