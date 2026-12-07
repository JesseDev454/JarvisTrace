import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { ApiError, formatTime, requestJSON } from './api';

type Box = [number, number, number, number];
export type Observation = { frame: number; seconds: number; box: Box };
export type Track = {
  category: string; first_observed: Observation; last_observed: Observation;
  trajectory: Observation[]; representative: Observation;
  intervals: Array<{ type: string; start: number; end: number }>;
};
export type PresentedFrame = { seconds: number; width: number; height: number };
type Report = { recording_id: string; camera_id: string; sample_fps?: number; presentation_timestamps?: Record<string, number>; histories: Record<string, Track> };
type Positioned = { id: string; category: string; observation: Observation };

const valid = (value: Observation | undefined): value is Observation => Boolean(value
  && Number.isInteger(value.frame) && value.frame >= 0 && Number.isFinite(value.seconds) && value.seconds >= 0
  && Array.isArray(value.box) && value.box.length === 4 && value.box.every(Number.isFinite));
export const observationTime = (seconds: number) => {
  const milliseconds = Math.round(seconds * 1000);
  return formatTime(Math.floor(milliseconds / 1000)) + '.' + String(milliseconds % 1000).padStart(3, '0');
};
export const historyUrl = (mediaId: string) => '/api/recording-history/' + encodeURIComponent(mediaId);
const upper = (value: string) => value.slice(0, 1).toUpperCase() + value.slice(1);

export function useRecordingHistory(mediaId: string | null, recordingId: string, cameraId: string) {
  const [result, setResult] = useState<{ report?: Report; error?: string }>({});
  useEffect(() => {
    setResult({});
    if (!mediaId) return;
    const controller = new AbortController();
    void requestJSON<Report>(historyUrl(mediaId), { signal: controller.signal }).then(report => {
      if (controller.signal.aborted) return;
      if (report.recording_id !== recordingId || report.camera_id !== cameraId || !report.histories) {
        setResult({ error: 'Analysis does not belong to this recording.' });
        return;
      }
      setResult({ report });
    }).catch((error: unknown) => {
      if (controller.signal.aborted) return;
      setResult({ error: error instanceof ApiError && (error.status === 401 || error.status === 403)
        ? 'You do not have access to this analysis.'
        : error instanceof ApiError && error.status === 404
          ? 'No recorded analysis is available for this recording.'
          : error instanceof ApiError && error.status === 422
            ? 'Stored observations could not be verified against this recording’s presentation timestamps.'
            : 'Analysis could not load. Close analysis and try again.' });
    });
    return () => controller.abort();
  }, [mediaId, recordingId, cameraId]);
  const timing = useMemo(() => {
    const samples = new Map<number, number>();
    const buckets = new Map<number, Positioned[]>();
    for (const [id, track] of Object.entries(result.report?.histories ?? {})) {
      if (typeof track?.category !== 'string' || !Array.isArray(track.trajectory)) continue;
      for (const observation of track.trajectory) {
        if (!valid(observation)) continue;
        const pts = result.report?.presentation_timestamps?.[observation.frame];
        if (pts === undefined || !Number.isFinite(pts) || Math.abs(pts - observation.seconds) > .001) continue;
        samples.set(observation.seconds, pts);
        const time = Math.round(pts * 1000);
        const atTime = buckets.get(time) ?? [];
        atTime.push({ id, category: track.category, observation });
        buckets.set(time, atTime);
      }
    }
    return { frames: buckets, samples };
  }, [result.report]);
  return { ...result, ...timing };
}

function inside(box: Box, width: number, height: number) {
  const [left, top, right, bottom] = box;
  return 0 <= left && left < right && right <= width && 0 <= top && top < bottom && bottom <= height;
}

export function OpticalOverlay({ frame, region, detections, selected, revealedAt, onSelect, onHistory }: {
  frame: PresentedFrame; region: { width: number; height: number }; detections: Positioned[];
  selected: string; revealedAt: number | undefined; onSelect: (id: string) => void; onHistory?: () => void;
}) {
  if (!region.width || !region.height || !frame.width || !frame.height) return null;
  const scale = Math.min(region.width / frame.width, region.height / frame.height);
  const visible = detections.filter(row => inside(row.observation.box, frame.width, frame.height));
  const overlapping = visible.filter(row => visible.some(other => {
    if (row === other) return false;
    const [left, top, right, bottom] = row.observation.box;
    const [otherLeft, otherTop, otherRight, otherBottom] = other.observation.box;
    return Math.max(left, otherLeft) < Math.min(right, otherRight)
      && Math.max(top, otherTop) < Math.min(bottom, otherBottom);
  }));
  return <div className="jt-optical-layer" data-observation-time={frame.seconds}
    style={{ width: frame.width * scale, height: frame.height * scale }}>
    {visible.map(row => {
      const [left, top, right, bottom] = row.observation.box;
      const active = row.id === selected;
      const style: CSSProperties = {
        left: (left * scale), top: (top * scale), width: ((right - left) * scale), height: ((bottom - top) * scale),
      };
      return <div key={row.id} className="jt-optical-target" style={style}>
        <button type="button" aria-pressed={active}
          aria-label={'Select observed ' + row.category + ' at ' + observationTime(row.observation.seconds)}
          className={'jt-optical-brackets' + (active && revealedAt === frame.seconds ? ' jt-optical-reveal' : '')}
          onClick={() => onSelect(row.id)} />
      </div>;
    })}
    {visible.filter(row => row.id === selected).map(row => {
      const [left, top, right] = row.observation.box;
      const x = (left + right) / 2;
      const y = top;
      const anchor = x > frame.width * .55 ? .78 : .21;
      return <div className={'jt-optical-evidence' + (revealedAt === frame.seconds ? ' jt-optical-reveal' : '')} key={row.id}>
        <svg className="jt-optical-connector" viewBox={'0 0 ' + frame.width + ' ' + frame.height} aria-hidden="true">
          <polyline points={[x + ',' + y, frame.width * anchor + ',' + y, frame.width * anchor + ',' + frame.height * .17].join(' ')}
            pathLength="1" />
        </svg>
        <div className="jt-optical-readout" style={{ [anchor < .5 ? 'left' : 'right']: '4%' }}>
          <span>Recorded detection</span>
          <strong>{upper(row.category)}</strong>
          <time>{observationTime(row.observation.seconds)}</time>
          {onHistory && <button type="button" className="button button-secondary" onClick={onHistory}>View appearances</button>}
        </div>
      </div>;
    })}
    {overlapping.length > 0 && <details className="jt-optical-overlap">
      <summary>Overlapping detections ({overlapping.length})</summary>
      <div aria-label="Overlapping observations" role="group">
        {overlapping.map((row, index) => <button key={row.id} type="button"
          className="button button-secondary" aria-pressed={row.id === selected} onClick={() => onSelect(row.id)}>
          {upper(row.category)} · {index + 1}
        </button>)}
      </div>
    </details>}
  </div>;
}

function Representative({ mediaId, id, observation }: { mediaId: string; id: string; observation: Observation }) {
  const [failed, setFailed] = useState(false);
  return failed ? <p>Representative image unavailable</p> : <img className="jt-appearance-poster"
    src={historyUrl(mediaId) + '/thumbnail/' + encodeURIComponent(id)}
    alt={'Representative crop at ' + observationTime(observation.seconds)} onError={() => setFailed(true)} />;
}

type Interval = { start: number; end: number };

export function observationSummary(track: Track, sampleFps?: number) {
  const samples = Array.isArray(track.trajectory) ? track.trajectory.filter(valid) : [];
  const intervals: Interval[] = [];
  for (const sample of samples) {
    const previous = intervals.at(-1);
    // Follow the analysis sampling cadence, without inferring visibility between samples.
    if (previous && sampleFps && sampleFps > 0 && sample.seconds > previous.end
      && sample.seconds - previous.end <= 1.6 / sampleFps) previous.end = sample.seconds;
    else intervals.push({ start: sample.seconds, end: sample.seconds });
  }
  const gaps = Array.isArray(track.intervals) ? track.intervals.filter(row => row.type === 'temporarily_unobserved'
    && Number.isFinite(row.start) && Number.isFinite(row.end) && row.start >= 0 && row.end > row.start) : [];
  const first = samples.at(0);
  const last = samples.at(-1);
  const representative = samples.find(sample => sample.frame === track.representative?.frame);
  const keySamples = [
    { label: 'First observed', sample: first },
    { label: 'Representative sample', sample: representative },
    { label: 'Last observed', sample: last },
  ].filter((row, index, rows) => row.sample && rows.findIndex(other => other.sample?.frame === row.sample?.frame) === index);
  return { samples, intervals, gaps, keySamples };
}

export function ObservationCoverage({ summary, duration, time }: {
  summary: ReturnType<typeof observationSummary>; duration: number; time: number;
}) {
  if (duration <= 0) return null;
  const percent = (seconds: number) => Math.max(0, Math.min(100, seconds / duration * 100));
  const mark = (row: Interval, className: string, key: number) =>
    <span key={key} className={className} style={{ left: percent(row.start) + '%', width: (percent(row.end) - percent(row.start)) + '%' }} />;
  return <section className="jt-observed-coverage" aria-label="Object observation coverage">
    <div><strong>Object observations</strong><span>{observationTime(time)}</span></div>
    <div className="jt-observed-lane" aria-hidden="true">
      {summary.intervals.map((row, index) => mark(row, 'jt-observed-span', index))}
      {summary.gaps.map((row, index) => mark(row, 'jt-observed-gap', index))}
      <span className="jt-observed-cursor" style={{ left: percent(time) + '%' }} />
    </div>
    <p>Amber: recorded sample spans. Dashed: stored gaps. Blank: outside recorded sample spans. Samples do not establish continuous visibility.</p>
  </section>;
}

const SAMPLES_PER_PAGE = 12;

export function AppearanceHistory({ mediaId, id, track, frame, summary, dimensions, seek, close }: {
  mediaId: string; id: string; track: Track; frame?: PresentedFrame;
  summary: ReturnType<typeof observationSummary>;
  dimensions?: { width: number; height: number }; seek: (seconds: number) => void; close: () => void;
}) {
  const { samples, intervals, gaps, keySamples } = summary;
  const [page, setPage] = useState(0);
  const [positionsOpen, setPositionsOpen] = useState(false);
  const pages = Math.ceil(samples.length / SAMPLES_PER_PAGE);
  const start = page * SAMPLES_PER_PAGE;
  const pressed = (sample: Observation) => Boolean(frame && Math.abs(frame.seconds - sample.seconds) <= .001);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    const focus = () => {
      heading.current?.focus({ preventScroll: true });
      if (window.matchMedia('(max-width: 760px)').matches) {
        heading.current?.scrollIntoView({ block: 'start', behavior: 'instant' });
      }
    };
    const arrival = requestAnimationFrame(focus);
    return () => cancelAnimationFrame(arrival);
  }, [id]);
  return <aside className="jt-appearance-history" aria-label="Appearance history">
    <header><div><h2 ref={heading} tabIndex={-1}>Appearance history</h2><p>Recorded samples from this recording</p></div>
      <button type="button" className="button button-secondary" onClick={close}>Close appearances</button></header>
    {valid(track.representative) && <Representative key={id} id={id} mediaId={mediaId} observation={track.representative} />}
    <dl>
      <div><dt>First observed</dt><dd>{valid(track.first_observed) ? observationTime(track.first_observed.seconds) : 'Unavailable'}</dd></div>
      <div><dt>Last observed</dt><dd>{valid(track.last_observed) ? observationTime(track.last_observed.seconds) : 'Unavailable'}</dd></div>
      <div><dt>Recorded samples</dt><dd>{samples.length}</dd></div>
    </dl>
    <section><h3>Key observations</h3><div className="jt-key-observations">
      {keySamples.map(({ label, sample }) => sample && <button type="button" className="button button-secondary"
        key={sample.frame} aria-pressed={pressed(sample)} onClick={() => seek(sample.seconds)}>
        <span>{label}</span><time>{observationTime(sample.seconds)}</time>
      </button>)}
    </div></section>
    {samples.length > 0 && <details className="evidence-details">
      <summary>All recorded samples ({samples.length})</summary>
      <div className="jt-appearance-samples">
        {samples.slice(start, start + SAMPLES_PER_PAGE).map(sample => <button type="button"
          className="button button-secondary" key={sample.frame} aria-pressed={pressed(sample)}
          onClick={() => seek(sample.seconds)}>{observationTime(sample.seconds)}</button>)}
      </div>
      {pages > 1 && <nav className="jt-sample-pagination" aria-label="Recorded sample pages">
        <button className="button button-secondary" type="button" aria-disabled={page === 0}
          onClick={() => setPage(current => Math.max(0, current - 1))}>Previous</button>
        <span role="status">{page + 1} of {pages}</span>
        <button className="button button-secondary" type="button" aria-disabled={page + 1 === pages}
          onClick={() => setPage(current => Math.min(pages - 1, current + 1))}>Next</button>
      </nav>}
    </details>}
    <details className="evidence-details">
      <summary>Observation intervals and gaps</summary>
      <h3>Recorded sample spans</h3>
      <ul>{intervals.map((row, index) =>
        <li key={index}>{observationTime(row.start)}{row.end > row.start && '–' + observationTime(row.end)}</li>)}</ul>
      <h3>Gaps in observations</h3>
      {gaps.length > 0 ? <ul>{gaps.map((row, index) =>
        <li key={index}>{observationTime(row.start)}–{observationTime(row.end)}</li>)}</ul>
        : <p>No internal gap was recorded for this track.</p>}
      <p>A gap means this track had no recorded samples in that period. It cannot establish object absence.</p>
    </details>
    {dimensions?.width && dimensions.height ? <details className="evidence-details" onToggle={event => setPositionsOpen(event.currentTarget.open)}>
      <summary>Sampled positions in the image</summary>
      {positionsOpen && <svg className="jt-appearance-trajectory" viewBox={'0 0 ' + dimensions.width + ' ' + dimensions.height}
        role="img" aria-label="Sampled object centers in the recording image">
        {samples.filter(r => inside(r.box, dimensions.width, dimensions.height)).map(r =>
          <circle key={r.frame} cx={(r.box[0]+r.box[2])/2} cy={(r.box[1]+r.box[3])/2} r={Math.max(2,dimensions.width*.006)} />)}
      </svg>}
    </details> : null}
  </aside>;
}
