import { expect, test } from '@playwright/test';
import { constrainViewport, followingRecording, makeCameraTimeline, timelineSegmentAt } from '../../src/timeline-model';
import type { Recording } from '../../src/types';

const epoch = Date.UTC(2026, 11, 6, 14);
const absolute = (seconds: number) => epoch + seconds * 1000;

function recording(id: string, start: number | null, end: number | null, playable = true): Recording {
  return {
    camera_id: 'local', video_id: id, media_id: playable ? id : null,
    capture_start: start === null ? null : new Date(absolute(start)).toISOString(),
    capture_end: end === null ? null : new Date(absolute(end)).toISOString(),
    duration_seconds: (end ?? 1) - (start ?? 0),
    playback_url: playable ? '/media/' + id : null,
    playback_status: playable ? 'available' : 'unavailable',
  };
}

test('camera timeline separates adjacent coverage, indexed extents and missing media', () => {
  const first = recording('first', 0, 2);
  first.indexed = true;
  first.coverage = { start_seconds: .5, end_seconds: 1.5 };
  const result = makeCameraTimeline('local', [
    first, recording('adjacent', 2, 4), recording('overlap', 3, 5), recording('missing', 7, 8, false),
    recording('last', 10, 12), { ...recording('other-camera', 5, 10), camera_id: 'foreign' },
  ]);
  expect(result.recorded).toHaveLength(4);
  expect(result.indexed).toEqual([{ start: absolute(.5), end: absolute(1.5), recording: first }]);
  expect(result.gaps).toEqual([{ start: absolute(5), end: absolute(7) }, { start: absolute(8), end: absolute(10) }]);
  expect(result.unknown).toEqual([{ start: absolute(7), end: absolute(8) }]);
  expect(timelineSegmentAt(result.recorded, absolute(3), 'adjacent')?.recording.video_id).toBe('adjacent');
  expect(timelineSegmentAt(result.recorded, absolute(4), 'adjacent')?.recording.video_id).toBe('overlap');
  expect(timelineSegmentAt(result.recorded, absolute(6), 'last')).toBeUndefined();
});

test('unknown capture time prevents declaring an internal gap and view clamps to available bounds', () => {
  const result = makeCameraTimeline('local', [
    recording('first', 0, 2), recording('second', 10, 12), recording('undated', null, null),
  ]);
  expect(result.undated).toBe(1);
  expect(result.gaps).toEqual([]);
  expect(result.unknown).toEqual([{ start: absolute(2), end: absolute(10) }]);
  const bounds = { start: absolute(0), end: absolute(12) };
  expect(constrainViewport(absolute(-10), 500, bounds)).toEqual({ start: absolute(0), end: absolute(1) });
  expect(constrainViewport(absolute(14), 4000, bounds)).toEqual({ start: absolute(8), end: absolute(12) });
  expect(constrainViewport(absolute(5), 30000, bounds)).toEqual(bounds);
});

test('an exact boundary continues into adjacent or overlapping playable footage only', () => {
  const result = makeCameraTimeline('local', [
    recording('original', 0, 2), recording('earlier-overlap', 1, 3),
    recording('tie-b', 1.5, 3.5), recording('tie-a', 1.5, 3.5),
    recording('unavailable', 3.5, 5, false), recording('later', 6, 8),
  ]);
  const { recorded } = result;
  expect(timelineSegmentAt(recorded, absolute(1.75), 'original')?.recording.video_id).toBe('original');
  expect(timelineSegmentAt(recorded, absolute(2), 'original')?.recording.video_id).toBe('tie-a');
  expect(timelineSegmentAt(recorded, absolute(3.5), 'tie-a')).toBeUndefined();
  expect(followingRecording(recorded, absolute(3.5), 'tie-a')?.recording.video_id).toBe('later');
  expect(result.unavailable).toEqual([{ start: absolute(3.5), end: absolute(5) }]);
});
