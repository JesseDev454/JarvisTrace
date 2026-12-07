"""Decoded presentation-time evidence for source-bound offline observations."""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
import math
import os
from pathlib import Path
import re
from shutil import copyfileobj
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile


# Stored reports use decimal seconds. This tolerance is smaller than a frame
# at every ingest-supported frame rate, including 120 FPS.
PTS_TOLERANCE_SECONDS = .001
DECODE_TIMEOUT_SECONDS = 20
_CLOCK = re.compile(rb'config in time_base:\s*(\d+)/(\d+)')
_FRAME = re.compile(rb'\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:')
_SHOWINFO = b'showinfo'


class PresentationTimingError(ValueError):
    """A recording or stored observation could not be bound to decoded media."""


def media_executable(name, explicit=None):
    if explicit:
        return explicit
    from dotenv import dotenv_values
    path = Path(__file__).resolve().parents[1] / 'scene-search-prototype/.env'
    return os.environ.get(name.upper()) or dotenv_values(path).get(name.upper()) or name


@contextmanager
def materialized_source(snapshot):
    from src.owned_scratch import process_area

    # Retain the seekable source layout for ordinary MP4 files with trailing metadata.
    with TemporaryDirectory(prefix='presentation-', dir=process_area('ffmpeg')) as directory:
        path = Path(directory) / 'recording.mp4'
        with path.open('wb') as stream:
            copyfileobj(snapshot, stream)
        yield path


def decoded_pts(lines):
    """Yield (display-order ordinal, normalized PTS) in seconds."""
    clock = None
    for line in lines:
        if _SHOWINFO not in line:
            continue
        header = _CLOCK.search(line)
        if header:
            numerator, denominator = map(int, header.groups())
            if numerator <= 0 or denominator <= 0:
                raise PresentationTimingError('Invalid video presentation clock')
            updated = Fraction(numerator, denominator)
            if clock is not None and clock != updated:
                raise PresentationTimingError('Video presentation clock changed within the recording')
            clock = updated
        match = _FRAME.search(line)
        if match:
            if clock is None:
                raise PresentationTimingError('Missing video presentation clock')
            frame, timestamp = map(int, match.groups())
            yield frame, float(clock * timestamp)


def _decode(path, video_filter, count, output, log, *, capture=False, sink=subprocess.DEVNULL):
    command = [media_executable('ffmpeg'), '-hide_banner', '-nostdin', '-nostats', '-xerror',
               '-i', str(path), '-map', '0:v:0', '-vf', video_filter, '-an',
               '-frames:v', str(count), '-fps_mode', 'passthrough', *output]
    try:
        return subprocess.run(command, check=True, stdout=subprocess.PIPE if capture else sink,
                              stderr=log, timeout=DECODE_TIMEOUT_SECONDS).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise PresentationTimingError('Recording presentation timing could not be verified') from error


def _observation_time(observation):
    if not isinstance(observation, dict):
        raise PresentationTimingError('Invalid stored observation')
    frame, seconds = observation.get('frame'), observation.get('seconds')
    if (type(frame) is not int or frame < 0 or type(seconds) not in (int, float)
            or not math.isfinite(seconds) or seconds < 0):
        raise PresentationTimingError('Invalid stored observation timestamp')
    return frame, seconds


def expected_observation_times(histories):
    expected = {}
    for history in histories.values():
        samples = history.get('trajectory', [])
        if not isinstance(samples, list):
            raise PresentationTimingError('Invalid stored observation series')
        boundaries = [history[key] for key in ('first_observed', 'last_observed', 'representative') if key in history]
        for observation in (*samples, *boundaries):
            frame, seconds = _observation_time(observation)
            if frame in expected and expected[frame] != seconds:
                raise PresentationTimingError('Conflicting stored timestamps for one video frame')
            expected[frame] = seconds
    return expected


def verify_decoded_observations(frames, expected):
    verified = {}
    previous = None
    for ordinal, (frame, seconds) in enumerate(frames):
        if frame != ordinal or not math.isfinite(seconds) or seconds < 0 or (previous is not None and seconds <= previous):
            raise PresentationTimingError('Recording has ambiguous frame presentation timestamps')
        previous = seconds
        if frame in expected:
            if abs(seconds - expected[frame]) > PTS_TOLERANCE_SECONDS:
                raise PresentationTimingError('Stored observation timestamps do not match the recording presentation clock')
            verified[frame] = seconds
    if verified.keys() != expected.keys():
        raise PresentationTimingError('Stored observations contain frames outside the decoded recording')
    return verified


def verify_observation_times(snapshot, expected):
    """Reconcile all exposed observations with one bounded source decode."""
    if not expected:
        return {}
    with materialized_source(snapshot) as source:
        return verify_observation_path(source, expected)


def verify_observation_path(source, expected):
    if not expected:
        return {}
    with TemporaryFile() as log:
        _decode(source, 'showinfo=checksum=0', max(expected) + 2, ['-f', 'null', '-'], log)
        log.seek(0)
        return verify_decoded_observations(decoded_pts(log), expected)


def representative_frame(snapshot, observation):
    """Return exact selected-frame PNG bytes after checking its decoded PTS."""
    frame, seconds = _observation_time(observation)
    with materialized_source(snapshot) as source, TemporaryFile() as log:
        # Place showinfo *after* selection so its timestamp describes the same
        # decoded image encoded to the pipe, without a second approximate seek.
        selector = rf'select=eq(n\,{frame}),showinfo=checksum=0'
        image = _decode(source, selector, 1, ['-c:v', 'png', '-threads', '1', '-f', 'image2pipe', '-'], log, capture=True)
        log.seek(0)
        timestamps = list(decoded_pts(log))
    if (not image or len(timestamps) != 1 or timestamps[0][1] < 0
            or abs(seconds - timestamps[0][1]) > PTS_TOLERANCE_SECONDS):
        raise PresentationTimingError('Representative timestamp does not match the decoded video frame')
    return image
