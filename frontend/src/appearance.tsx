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
type Report = { recording_id: string; camera_id: string; sample_fps?: number; histories: Record<string, Track> };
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
          : 'Analysis could not load. Close analysis and try again.' });
    });
    return () => controller.abort();
  }, [mediaId, recordingId, cameraId]);
  const frames = useMemo(() => {
    const buckets = new Map<number, Positioned[]>();
    for (const [id, track] of Object.entries(result.report?.histories ?? {})) {
      if (typeof track?.category !== 'string' || !Array.isArray(track.trajectory)) continue;
      for (const observation of track.trajectory) {
        if (!valid(observation)) continue;
        const time = Math.round(observation.seconds * 1000);
        const atTime = buckets.get(time) ?? [];
        atTime.push({ id, category: track.category, observation });
        buckets.set(time, atTime);
      }
    }
    return buckets;
  }, [result.report]);
  return { ...result, frames };
}

function inside(box: Box, width: number, height: number) {
  const [left, top, right, bottom] = box;
  return 0 <= left && left < right && right <= width && 0 <= top && top < bottom && bottom <= height;
}

export function OpticalOverlay({ frame, region, detections, selected, revealedAt, onSelect, onHistory }: {
  frame: PresentedFrame; region: { width: number; height: number }; detections: Positioned[];
  selected: string; revealedAt: number | undefined; onSelect: (id: string) => void; onHistory: () => void;
}) {
  if (!region.width || !region.height || !frame.width || !frame.height) return null;
  const scale = Math.min(region.width / frame.width, region.height / frame.height);
  return <div className="jt-optical-layer" data-observation-time={frame.seconds}
    style={{ width: frame.width * scale, height: frame.height * scale }}>
    {detections.filter(row => inside(row.observation.box, frame.width, frame.height)).map(row => {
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
    {detections.filter(row => row.id === selected && inside(row.observation.box, frame.width, frame.height)).map(row => {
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
          <button type="button" className="button button-secondary" onClick={onHistory}>View appearances</button>
        </div>
      </div>;
    })}
  </div>;
}

function Representative({ mediaId, id, observation }: { mediaId: string; id: string; observation: Observation }) {
  const [failed, setFailed] = useState(false);
  return failed ? <p>Representative image unavailable</p> : <img className="jt-appearance-poster"
    src={historyUrl(mediaId) + '/thumbnail/' + encodeURIComponent(id)}
    alt={'Representative crop at ' + observationTime(observation.seconds)} onError={() => setFailed(true)} />;
}

export function AppearanceHistory({ mediaId, id, track, frame, sampleFps, dimensions, seek, close }: {
  mediaId: string; id: string; track: Track; frame?: PresentedFrame;
  sampleFps?: number; dimensions?: { width: number; height: number }; seek: (seconds: number) => void; close: () => void;
}) {
  const samples = useMemo(() => Array.isArray(track.trajectory) ? track.trajectory.filter(valid) : [], [track]);
  const intervals = useMemo(() => {
    const runs: Array<{ start: number; end: number }> = [];
    for (const sample of samples) {
      const previous = runs.at(-1);
      // Match the stored analysis gap convention without assigning a motion state.
      if (previous && sampleFps && sampleFps > 0 && sample.seconds > previous.end
        && sample.seconds - previous.end <= 1.6 / sampleFps) previous.end = sample.seconds;
      else runs.push({ start: sample.seconds, end: sample.seconds });
    }
    return runs;
  }, [samples, sampleFps]);
  const gaps = Array.isArray(track.intervals) ? track.intervals.filter(row => row.type === 'temporarily_unobserved'
    && Number.isFinite(row.start) && Number.isFinite(row.end) && row.start >= 0 && row.end >= row.start) : [];
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    heading.current?.focus({ preventScroll: true });
    if (window.matchMedia('(max-width: 760px)').matches) heading.current?.scrollIntoView({ block: 'center' });
  }, [id]);
  return <aside className="jt-appearance-history" aria-label="Appearance history">
    <header><div><h2 ref={heading} tabIndex={-1}>{upper(track.category)} appearances</h2><p>Recorded observations in this recording</p></div>
      <button type="button" className="button button-secondary" onClick={close}>Close appearances</button></header>
    {valid(track.representative) && <Representative key={id} id={id} mediaId={mediaId} observation={track.representative} />}
    <dl>
      <div><dt>First observed</dt><dd>{valid(track.first_observed) ? observationTime(track.first_observed.seconds) : 'Unavailable'}</dd></div>
      <div><dt>Last observed</dt><dd>{valid(track.last_observed) ? observationTime(track.last_observed.seconds) : 'Unavailable'}</dd></div>
      <div><dt>Recorded samples</dt><dd>{samples.length}</dd></div>
    </dl>
    {intervals.length > 0 && <section>
      <h3>Observation intervals</h3><ul>{intervals.map((row,index) =>
        <li key={index}>{observationTime(row.start)}–{observationTime(row.end)}</li>)}</ul>
    </section>}
    <section><h3>Gaps in observations</h3><p>{gaps.length ? 'No samples from this track during these intervals.' : 'No internal gap was recorded for this track.'} No observation is established before the first sample or after the last. Gaps do not establish absence.</p>
      {gaps.length > 0 && <ul>{gaps.map((row,index)=><li key={index}>{observationTime(row.start)}–{observationTime(row.end)}</li>)}</ul>}
    </section>
    <section><h3>Recorded appearances</h3><div className="jt-appearance-samples">
      {samples.map(sample => <button type="button" className="button button-secondary" key={sample.frame}
        aria-pressed={frame ? Math.abs(frame.seconds-sample.seconds) <= .001 : false}
        onClick={() => seek(sample.seconds)}>{observationTime(sample.seconds)}</button>)}
    </div></section>
    {dimensions?.width && dimensions.height && <details className="evidence-details">
      <summary>Sampled positions in the image</summary>
      <svg className="jt-appearance-trajectory" viewBox={'0 0 ' + dimensions.width + ' ' + dimensions.height}
        role="img" aria-label="Sampled object centers in the recording image">
        {samples.filter(r => inside(r.box, dimensions.width, dimensions.height)).map(r =>
          <circle key={r.frame} cx={(r.box[0]+r.box[2])/2} cy={(r.box[1]+r.box[3])/2} r={Math.max(2,dimensions.width*.006)} />)}
      </svg>
    </details>}
  </aside>;
}
