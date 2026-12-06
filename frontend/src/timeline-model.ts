import { absoluteTime, captureWindow, type TimeInterval } from './recording-time';
import type { Recording } from './types';

export interface TimelineSegment extends TimeInterval { recording: Recording }
export interface TimelineWindow extends TimeInterval { videoId: string }

function merge(intervals: TimeInterval[]) {
  const merged: TimeInterval[] = [];
  for (const interval of [...intervals].sort((a, b) => a.start - b.start)) {
    const last = merged.at(-1);
    if (last && interval.start <= last.end) last.end = Math.max(last.end, interval.end);
    else merged.push({ ...interval });
  }
  return merged;
}

export function makeCameraTimeline(cameraId: string, recordings: Recording[]) {
  const scoped = recordings.filter(row => row.camera_id === cameraId);
  const recorded: TimelineSegment[] = [];
  const indexed: TimelineSegment[] = [];
  const dated: TimeInterval[] = [];
  const unavailable: TimeInterval[] = [];
  let undated = 0;
  for (const recording of scoped) {
    const start = absoluteTime(recording.capture_start);
    const end = absoluteTime(recording.capture_end);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
      undated++;
      continue;
    }
    dated.push({ start, end });
    const coverage = captureWindow(recording, 'recorded');
    if (coverage) recorded.push({ ...coverage, recording });
    else unavailable.push({ start, end });
    const index = captureWindow(recording, 'indexed');
    if (index) indexed.push({ ...index, recording });
  }
  const bounds = dated.length ? {
    start: dated.reduce((earliest, row) => Math.min(earliest, row.start), Infinity),
    end: dated.reduce((latest, row) => Math.max(latest, row.end), -Infinity),
  } : undefined;
  const covered = merge(recorded);
  const missing = merge(unavailable);
  const gaps: TimeInterval[] = [];
  const unknown: TimeInterval[] = [];
  for (const [i, current] of covered.entries()) {
    const previous = covered[i - 1];
    if (previous && current.start > previous.end) {
      const interval = { start: previous.end, end: current.start };
      if (undated) {
        // Unplaced footage may overlap any apparent gap.
        unknown.push(interval);
        continue;
      }
      let knownStart = interval.start;
      for (const row of missing) {
        if (row.end <= knownStart) continue;
        if (row.start >= interval.end) break;
        const start = Math.max(knownStart, row.start);
        const end = Math.min(interval.end, row.end);
        if (start > knownStart) gaps.push({ start: knownStart, end: start });
        unknown.push({ start, end });
        knownStart = end;
      }
      if (knownStart < interval.end) gaps.push({ start: knownStart, end: interval.end });
    }
  }
  if (bounds && !covered.length) unknown.push(bounds);
  if (bounds && covered.length) {
    if (bounds.start < covered[0].start) unknown.unshift({ start: bounds.start, end: covered[0].start });
    if (covered.at(-1)!.end < bounds.end) unknown.push({ start: covered.at(-1)!.end, end: bounds.end });
  }
  return { bounds, recorded, indexed, gaps, unknown, unavailable: missing, undated };
}

export function timelineSegmentAt(segments: TimelineSegment[], at: number, activeId: string) {
  const matches = segments.filter(row => row.start <= at && at < row.end);
  return matches.find(row => row.recording.video_id === activeId)
    ?? matches.sort((a, b) => b.start - a.start || a.recording.video_id.localeCompare(b.recording.video_id))[0];
}

export function constrainViewport(start: number, span: number, bounds: TimeInterval) {
  const width = Math.min(bounds.end - bounds.start, Math.max(1000, span));
  const left = Math.max(bounds.start, Math.min(bounds.end - width, start));
  return { start: left, end: left + width };
}

// A boundary may continue only if a playable interval contains the exact end.
// A later recording is offered separately and requires an explicit request.
export function followingRecording(segments: TimelineSegment[], at: number, activeId: string) {
  return segments.reduce<TimelineSegment | undefined>((next, segment) => {
    if (segment.recording.video_id === activeId || segment.start < at) return next;
    if (!next || segment.start < next.start || (segment.start === next.start
      && segment.recording.video_id < next.recording.video_id)) return segment;
    return next;
  }, undefined);
}
