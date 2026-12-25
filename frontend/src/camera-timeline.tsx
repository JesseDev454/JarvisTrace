import { useEffect, useMemo, useState, type KeyboardEvent } from 'react';
import { displayZone, SESSION_EXPIRED } from './api';
import type { TimeInterval } from './recording-time';
import { constrainViewport, followingRecording, makeCameraTimeline, timelineSegmentAt, type TimelineSegment, type TimelineWindow } from './timeline-model';
import type { Recording } from './types';

interface PreviewResult {
  key: string;
  url?: string;
  presentation?: number;
  message?: string;
}

export function usePreview(key: string | undefined, refreshedByCatalogue = false) {
  const [result, setResult] = useState<PreviewResult>();

  useEffect(() => {
    if (!key) return;
    const controller = new AbortController();
    let objectUrl: string | undefined;
    let expiry: number | undefined;
    const delay = window.setTimeout(async () => {
      try {
        const response = await fetch(key, { signal: controller.signal, cache: 'no-store' });
        if (controller.signal.aborted) return;
        if (response.status === 401) window.dispatchEvent(new Event(SESSION_EXPIRED));
        if (!response.ok) {
          setResult({ key, message: response.status === 403 ? 'Preview access unavailable.'
            : response.status === 503 ? 'Preview is busy. Select another time or try again.' : 'Verified preview unavailable.' });
          return;
        }
        const header = response.headers.get('X-Presentation-Seconds');
        const presentation = header === null ? NaN : Number(header);
        const image = await response.blob();
        if (controller.signal.aborted) return;
        if (!Number.isFinite(presentation) || presentation < 0 || !['image/jpeg', 'image/webp'].includes(image.type)) {
          setResult({ key, message: 'Verified preview unavailable.' });
          return;
        }
        objectUrl = URL.createObjectURL(image);
        setResult({ key, url: objectUrl, presentation });
        if (!refreshedByCatalogue) expiry = window.setTimeout(() => {
          if (objectUrl) URL.revokeObjectURL(objectUrl);
          setResult({ key, message: 'Select a time to refresh the preview.' });
        }, 8000);
      } catch {
        if (!controller.signal.aborted) setResult({ key, message: 'Verified preview unavailable.' });
      }
    }, 180);
    return () => {
      window.clearTimeout(delay);
      window.clearTimeout(expiry);
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      setResult(previous => previous?.key === key ? undefined : previous);
    };
  }, [key, refreshedByCatalogue]);

  return result?.key === key ? result : undefined;
}

function timelineFormat(timeZone: string) {
  const date = new Intl.DateTimeFormat('en-GB', { timeZone, dateStyle: 'medium', timeStyle: 'medium' });
  const clock = new Intl.DateTimeFormat('en-GB', {
    timeZone, hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23',
  });
  const precise = new Intl.DateTimeFormat('en-GB', {
    timeZone, hour: '2-digit', minute: '2-digit', second: '2-digit', fractionalSecondDigits: 3, hourCycle: 'h23',
  });
  const day = new Intl.DateTimeFormat('en-GB', { timeZone, dateStyle: 'medium' });
  const precisionTime = (at: number) => precise.format(Math.round(at));
  return { fullTime: (at: number) => date.format(at), precisionTime,
    exactDate: (at: number) => day.format(Math.round(at)) + ', ' + precisionTime(at),
    tick: (at: number) => clock.format(at) };
}
const belongsTo = (at: number, interval: TimeInterval) => at >= interval.start && at < interval.end;

export function CameraTimeline({ active, recordings, match, observations, presented, viewport, setViewport, requested, boundary, navigate, evidenceExpanded, setEvidenceExpanded }: {
  active: Recording;
  recordings: Recording[];
  match?: TimelineWindow;
  observations: number[];
  presented?: number;
  viewport?: TimeInterval;
  evidenceExpanded: boolean;
  setEvidenceExpanded: (expanded: boolean) => void;
  setViewport: (view: TimeInterval | undefined) => void;
  requested?: number;
  boundary?: { at: number; message: string };
  navigate: (segment: TimelineSegment, at: number) => void;
}) {
  const timeline = useMemo(() => makeCameraTimeline(active.camera_id, recordings), [active.camera_id, recordings]);
  const own = timeline.recorded.find(row => row.recording.video_id === active.video_id);
  const clock = own && presented !== undefined ? own.start + presented * 1000 : undefined;
  const bounds = timeline.bounds;
  const zone = displayZone() || Intl.DateTimeFormat().resolvedOptions().timeZone;
  const { fullTime, precisionTime, exactDate, tick } = useMemo(() => timelineFormat(zone), [zone]);
  const [blocked, setBlocked] = useState<number>();
  const [cursor, setCursor] = useState<number>();
  const [notice, setNotice] = useState('');
  const view = bounds && (viewport
    ? constrainViewport(viewport.start, viewport.end - viewport.start, bounds)
    : constrainViewport((own?.start ?? bounds.end) - (own ? 500 : 60000),
      own ? own.end - own.start + 1000 : 60000, bounds));
  const visibleCursor = cursor !== undefined && view && belongsTo(cursor, view) ? cursor : undefined;
  const anchor = visibleCursor ?? (view && clock !== undefined && belongsTo(clock, view) ? clock : view?.start);
  const target = visibleCursor === undefined ? undefined : timelineSegmentAt(timeline.recorded, visibleCursor, active.video_id);
  const mediaId = target?.recording.media_id;
  const bucket = target && visibleCursor !== undefined ? Math.floor((visibleCursor - target.start) / 500) * 500 : undefined;
  const key = mediaId && bucket !== undefined ? '/media/' + encodeURIComponent(mediaId) + '/timeline-preview?at_ms=' + bucket : undefined;
  const preview = usePreview(key);
  const nextAt = blocked ?? boundary?.at;
  const next = nextAt === undefined ? undefined : followingRecording(timeline.recorded, nextAt, active.video_id);
  const span = view ? view.end - view.start : 0;
  const pos = (time: number) => view ? (time - view.start) / span * 100 : 0;

  function browse(at: number) {
    setCursor(at);
  }
  function select(at: number) {
    setCursor(at);
    const segment = timelineSegmentAt(timeline.recorded, at, active.video_id);
    if (!segment) {
      setBlocked(at);
      setNotice(timeline.gaps.some(row => belongsTo(at, row))
        ? 'Recording gap. Playback stayed in place.' : timeline.unavailable.some(row => belongsTo(at, row))
          ? 'Recording unavailable. Playback stayed in place.' : 'Coverage unknown. Playback stayed in place.');
      return;
    }
    setBlocked(undefined);
    setNotice('');
    navigate(segment, at);
  }
  function move(factor: number, distance = 0) {
    if (!bounds || !view || anchor === undefined) return;
    const nextWidth = Math.min(bounds.end - bounds.start, Math.max(1000, span * factor));
    const nextStart = anchor - (anchor - view.start) / span * nextWidth + span * distance;
    setViewport(constrainViewport(nextStart, nextWidth, bounds));
    setCursor(undefined);
    setNotice('');
  }
  function keyboard(event: KeyboardEvent<HTMLElement>) {
    if (!view || anchor === undefined) return;
    const step = Math.max(100, span / (event.shiftKey ? 10 : 100));
    const end = Math.max(view.start, view.end - .01);
    switch (event.key) {
      case 'ArrowLeft':
      case 'ArrowDown':
      case 'ArrowRight':
      case 'ArrowUp':
        browse(Math.max(view.start, Math.min(end, anchor + (event.key === 'ArrowLeft' || event.key === 'ArrowDown' ? -step : step))));
        break;
      case 'Home': browse(view.start); break;
      case 'End': browse(end); break;
      case 'PageUp': move(1, -.5); break;
      case 'PageDown': move(1, .5); break;
      case 'Enter':
      case ' ': select(anchor); break;
      case 'Escape': setCursor(undefined); setBlocked(undefined); setNotice(''); break;
      default: return;
    }
    event.preventDefault();
  }
  function positions(event: { clientX: number; currentTarget: HTMLElement }) {
    if (!view) return 0;
    const rect = event.currentTarget.getBoundingClientRect();
    return view.start + Math.min(.999999, Math.max(0, (event.clientX - rect.left) / rect.width)) * span;
  }
  function band(interval: TimeInterval, type: string, id: string, title?: string) {
    if (!view || interval.end <= view.start || interval.start >= view.end) return null;
    const left = Math.max(0, pos(interval.start));
    return <i key={id} className={'jt-tl-band ' + type} title={title}
      style={{ left: left + '%', width: (Math.min(100, pos(interval.end)) - left) + '%' }} />;
  }
  const matchSegment = match && timeline.recorded.find(row => row.recording.video_id === match.videoId);
  const matchInterval = match && matchSegment ? {
    start: matchSegment.start + Math.max(0, match.start) * 1000,
    end: Math.min(matchSegment.end, matchSegment.start + match.end * 1000),
  } : undefined;
  const dots = useMemo(() => {
    if (!own || !view) return '';
    return observations.map(seconds => own.start + seconds * 1000)
      .filter(time => time >= view.start && time <= view.end)
      .map(time => 'M' + Math.round((time - view.start) / (view.end - view.start) * 10000) + ' 2V11').join('');
  }, [own, view?.start, view?.end, observations]);
  const label = visibleCursor === undefined ? undefined : target
    ? 'Recording starts ' + fullTime(target.start)
    : timeline.gaps.some(row => belongsTo(visibleCursor, row)) ? 'Known recording gap'
      : timeline.unavailable.some(row => belongsTo(visibleCursor, row)) ? 'Recording unavailable' : 'Coverage unknown';

  return <section className="jt-camera-timeline" aria-label="Camera timeline">
    <header className="jt-tl-head">
      <div><h2>Camera timeline <small>{zone}</small></h2><div className="jt-tl-clock" data-presentation={clock}>
        {clock !== undefined ? precisionTime(clock) : '—'}<small> Presented time</small>
      </div></div>
      {view && bounds && <div className="jt-tl-controls" role="group" aria-label="Timeline controls">
        <button type="button" className="button button-secondary" aria-label="Pan timeline earlier" disabled={view.start <= bounds.start} onClick={() => move(1, -.5)}>←</button>
        <button type="button" className="button button-secondary" aria-label="Pan timeline later" disabled={view.end >= bounds.end} onClick={() => move(1, .5)}>→</button>
        <button type="button" className="button button-secondary" aria-label="Zoom timeline in" disabled={span <= 1000} onClick={() => move(.5)}>+</button>
        <button type="button" className="button button-secondary" aria-label="Zoom timeline out" disabled={span >= bounds.end - bounds.start} onClick={() => move(2)}>−</button>
        <button type="button" className="button button-secondary" onClick={() => { setViewport(undefined); setCursor(undefined); setBlocked(undefined); setNotice(''); }}>Reset view</button>
      </div>}
    </header>
    {view && anchor !== undefined ? <>
      <div className="jt-tl-date">{fullTime(view.start)} to {fullTime(view.end)}</div>
      <div className={'jt-tl-chart' + (evidenceExpanded ? ' jt-tl-expanded' : '')}>
        <div className="jt-tl-labels" aria-hidden="true"><span>Recorded</span><span className="jt-tl-detail">Indexed</span><span className="jt-tl-detail">Search window</span><span className="jt-tl-detail">Observations</span><span>Gaps / unknown</span></div>
        <div className="jt-tl-plot" tabIndex={0} role="slider" aria-label="Browse camera timeline"
          data-start={view.start} data-end={view.end} aria-describedby="jt-tl-help" aria-valuemin={0} aria-valuemax={span / 1000}
          aria-valuenow={(anchor - view.start) / 1000} aria-valuetext={fullTime(anchor) + ' ' + zone + (label ? ', ' + label : '')}
          onKeyDown={keyboard} onPointerMove={event => { if (event.pointerType !== 'touch') browse(positions(event)); }}
          onPointerCancel={() => setCursor(undefined)} onPointerLeave={() => setCursor(undefined)} onBlur={() => setCursor(undefined)}
          onClick={event => select(positions(event))}>
          <div className="jt-tl-row" aria-hidden="true">{timeline.recorded.map(row => band(row, row.recording.video_id === active.video_id ? 'recorded current' : 'recorded', row.recording.video_id))}</div>
          <div className="jt-tl-row jt-tl-detail" aria-hidden="true">{timeline.indexed.map(row => band(row, 'indexed', row.recording.video_id))}</div>
          <div className="jt-tl-row jt-tl-detail" aria-hidden="true">{matchInterval && matchInterval.end > matchInterval.start && band(matchInterval, 'match', 'match')}</div>
          <div className="jt-tl-row jt-tl-detail" aria-hidden="true"><svg viewBox="0 0 10000 13" preserveAspectRatio="none"><path d={dots} vectorEffect="non-scaling-stroke" /></svg></div>
          <div className="jt-tl-row" aria-hidden="true">{timeline.gaps.map(row => band(row, 'gap', 'gap' + row.start, 'Known gap'))}
            {timeline.unknown.map(row => band(row, 'unknown', 'unknown' + row.start, 'Unknown coverage'))}</div>
          {clock !== undefined && belongsTo(clock, view) && <i aria-hidden="true" className="jt-tl-presented" style={{ left: pos(clock) + '%' }} />}
          {visibleCursor !== undefined && <i aria-hidden="true" className="jt-tl-cursor" style={{ left: pos(visibleCursor) + '%' }} />}
        </div>
      </div>
      <div className="jt-tl-ticks" aria-hidden="true">{[0, .25, .5, .75, 1].map(fraction =>
        <time key={fraction}>{(span < 5000 ? precisionTime : tick)(view.start + span * fraction)}</time>)}</div>
      <p id="jt-tl-help">Arrow keys browse. Enter opens the selected time. Page Up and Page Down pan.
        {' '}Hollow bands mark known gaps and dotted bands mark unknown coverage. Each observation is one recorded sample.</p>
      <button type="button" className="button button-secondary jt-tl-disclosure" aria-expanded={evidenceExpanded}
        onClick={() => setEvidenceExpanded(!evidenceExpanded)}>{evidenceExpanded ? 'Hide evidence lanes' : 'Show evidence lanes'}</button>
      {requested !== undefined && <p>Requested time · {exactDate(requested)}</p>}
      {(notice || boundary) && <div className="jt-tl-selection">
        <p role="status">{notice || boundary?.message}</p>
        {next && <button type="button" className="button button-secondary"
          onClick={() => { setBlocked(undefined); setNotice(''); navigate(next, next.start); }}>Jump to next available recording</button>}
      </div>}
      {label && <div className="jt-tl-selection">
        {label && visibleCursor !== undefined && <div><strong>{label}</strong><br />{exactDate(visibleCursor)}</div>}
        {key && <div className="jt-tl-preview">
          {preview?.url && target && preview.presentation !== undefined
            ? <figure><img src={preview.url} alt="Verified frame from the indicated recording" />
              <figcaption>{precisionTime(target.start + preview.presentation * 1000)} · Verified preview</figcaption></figure>
            : <span>{preview?.message ?? 'Loading preview…'}</span>}
        </div>}
      </div>}
    </> : <p>Absolute coverage is unavailable for this camera. Recording-relative playback remains available.</p>}
    {timeline.undated > 0 && <p>{timeline.undated} recording{timeline.undated === 1 ? ' is' : 's are'} missing usable capture times.</p>}
    {view && !own && <p>The open recording cannot be placed on the camera clock.</p>}
  </section>;
}
