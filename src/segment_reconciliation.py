"""Queue an operator-verified finalized segment for the existing retry loop."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from uuid import uuid4

from src.stage12_ingest import segment_start_from_record_path


def queue_finalized_segment(segment, root, spool, *, confirmed):
    if not confirmed:
        raise ValueError('The recorder must have confirmed that this segment is finalized')
    root = root.resolve()
    segment = segment.resolve(strict=True)
    if not segment.is_relative_to(root):
        raise ValueError('Segment is outside the configured recording root')
    relative = segment.relative_to(root)
    if (len(relative.parts) < 2 or not segment.is_file() or segment.suffix.lower() != '.mp4'
            or segment_start_from_record_path(segment.name) is None):
        raise ValueError('Expected a finalized MediaMTX MP4 with a recording timestamp')
    payload = dict(path=relative.parent.as_posix(), segment_path=str(segment),
                   notified_at=datetime.now(timezone.utc).isoformat())
    spool.mkdir(parents=True, exist_ok=True)
    name = uuid4().hex
    temporary = spool / (name + '.tmp')
    pending = spool / (name + '.pending.json')
    try:
        with temporary.open('x', encoding='utf8') as stream:
            json.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(pending)
    finally:
        temporary.unlink(missing_ok=True)
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('segment', type=Path)
    parser.add_argument('--recording-root', type=Path, required=True)
    parser.add_argument('--spool', type=Path, required=True)
    parser.add_argument('--confirmed-finalized', action='store_true',
                        help='Use only after independently checking recorder closure')
    args = parser.parse_args()
    try:
        pending = queue_finalized_segment(args.segment, args.recording_root, args.spool,
                                          confirmed=args.confirmed_finalized)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print('Queued durable completion ' + pending.name)


if __name__ == '__main__':
    main()
