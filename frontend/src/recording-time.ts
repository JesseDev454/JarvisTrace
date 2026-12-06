import type { Recording } from './types';

export interface TimeInterval {
  start: number;
  end: number;
}

export interface CoverageGap {
  cameraId: string;
  startsAt: number;
  endsAt: number;
}

export function boundPlaybackTime(seconds: number, duration: number): number | undefined {
  if (!Number.isFinite(seconds) || !Number.isFinite(duration) || duration <= 0) return;
  return Math.min(duration, Math.max(0, seconds));
}

export function localWindow(start: number, end: number, duration: number): TimeInterval | undefined {
  const first = boundPlaybackTime(start, duration);
  const last = boundPlaybackTime(end, duration);
  if (first === undefined || last === undefined || last <= first) return;
  return { start: first, end: last };
}

export function absoluteTime(value?: string | null) {
  // A wall-clock string without an offset cannot be placed on a camera timeline.
  return value && /(?:Z|[+-]\d{2}:\d{2})$/i.test(value) ? Date.parse(value) : NaN;
}

export function captureWindow(recording: Recording, kind: 'recorded' | 'indexed'): TimeInterval | undefined {
  if (recording.playback_status !== 'available' || !recording.playback_url) return;
  const start = absoluteTime(recording.capture_start);
  const end = absoluteTime(recording.capture_end);
  if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return;
  if (kind === 'recorded') return { start, end };
  if (recording.indexed === false || !recording.coverage) return;
  const covered = localWindow(recording.coverage.start_seconds, recording.coverage.end_seconds, (end - start) / 1000);
  if (covered) return { start: start + covered.start * 1000, end: start + covered.end * 1000 };
}

export function coverageGaps(recordings: Recording[], kind: 'recorded' | 'indexed', displayMinimumMs = 0): CoverageGap[] {
  const cameras = new Map<string, TimeInterval[]>();
  for (const recording of recordings) {
    const coverage = captureWindow(recording, kind);
    if (!coverage) continue;
    const intervals = cameras.get(recording.camera_id) ?? [];
    intervals.push(coverage);
    cameras.set(recording.camera_id, intervals);
  }
  const gaps: CoverageGap[] = [];
  for (const [cameraId, intervals] of cameras) {
    intervals.sort((a, b) => a.start - b.start);
    let coveredUntil = intervals[0].end;
    for (const interval of intervals.slice(1)) {
      if (interval.start - coveredUntil > displayMinimumMs) {
        gaps.push({ cameraId, startsAt: coveredUntil, endsAt: interval.start });
      }
      coveredUntil = Math.max(coveredUntil, interval.end);
    }
  }
  return gaps.sort((a, b) => a.startsAt - b.startsAt);
}
