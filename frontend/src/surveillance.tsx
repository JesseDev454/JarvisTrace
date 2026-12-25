import { SaveClip } from './echo/Collections';
import { echoEnabled } from './echo/Shell';
import { CameraTimeline } from './camera-timeline';
import { makeCameraTimeline, timelineSegmentAt, type TimelineSegment, type TimelineWindow } from './timeline-model';
import { AppearanceHistory, observationSummary, observationTime, OpticalOverlay, useRecordingHistory, type PresentedFrame } from './appearance';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type ComponentProps } from 'react';
import { ApiError, displayTimestamp, formatTime, recordingLabel, requestJSON } from './api';
import { Feedback, Icon } from './foundation';
import { boundPlaybackTime, type TimeInterval } from './recording-time';
import { useCameraLabelArrival } from './motion';
import { LiveCameraVideo } from './live-video';
import type { Camera, Recording } from './types';

export function cameraLink(id: string) {
  return '#/camera/' + encodeURIComponent(id);
}

export function useSurveillanceCatalog(enabled: boolean) {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [recordings, setRecordings] = useState<Recording[]>([]);
  const [cameraError, setCameraError] = useState('');
  const [recordingError, setRecordingError] = useState('');
  const [loading, setLoading] = useState(true);
  const [request, setRequest] = useState(0);
  const refresh = useCallback(() => setRequest(value => value + 1), []);

  useEffect(() => {
    if (!enabled) {
      setCameras([]);
      setRecordings([]);
      setCameraError('');
      setRecordingError('');
      setLoading(true);
      return;
    }
    const controller = new AbortController();
    let timer: number;
    async function update() {
      const options = { signal: controller.signal };
      const [cameraList, recordingList] = await Promise.allSettled([
        requestJSON<{ cameras: Camera[] }>('/api/cameras', options),
        requestJSON<{ recordings: Recording[] }>('/api/recordings', options),
      ]);
      if (controller.signal.aborted) return;
      if (cameraList.status === 'fulfilled') {
        setCameras(cameraList.value.cameras);
        setCameraError('');
      } else {
        if (cameraList.reason instanceof ApiError && [401, 403].includes(cameraList.reason.status)) setCameras([]);
        setCameraError('Could not check camera availability.');
      }
      if (recordingList.status === 'fulfilled') {
        setRecordings(recordingList.value.recordings);
        setRecordingError('');
      } else {
        if (recordingList.reason instanceof ApiError && [401, 403].includes(recordingList.reason.status)) setRecordings([]);
        setRecordingError('Could not check recording availability.');
      }
      setLoading(false);
      timer = window.setTimeout(() => void update(), 6000);
    }
    void update();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [enabled, request]);

  return { cameras, recordings, cameraError, recordingError, loading, refresh };
}

type Catalog = ReturnType<typeof useSurveillanceCatalog>;
const unassignedSite = 'Unassigned site';
const site = (camera: Camera) => camera.location?.trim() || unassignedSite;
const playable = (recording: Recording) => recording.playback_status === 'available' && Boolean(recording.playback_url);
const captureOrder = (recording: Recording) => Date.parse(recording.capture_start ?? '') || 0;
const timestamp = (value: string | null | undefined) => displayTimestamp(value) ?? '';

function CameraStatus({ camera, verified }: { camera: Camera; verified: boolean }) {
  const key = verified ? camera.connection_status : 'unknown';
  const text: Record<string, string> = { online: 'Online', offline: 'Offline', disabled: 'Disabled', 'upload only': 'Upload only', unknown: 'Status unknown' };
  return <span className="jt-camera-status" data-status={key}>{text[key] ?? text.unknown}</span>;
}

function CameraTile({ camera, recordings, cameraVerified, recordingsVerified, onOpen }: {
  camera: Camera; recordings: Recording[]; cameraVerified: boolean; recordingsVerified: boolean; onOpen: (id: string, origin: DOMRect) => void;
}) {
  const candidates = recordings.filter(row => row.indexed && row.media_id && playable(row));
  const poster = candidates[0]?.media_id;
  const [failedPoster, setFailedPoster] = useState<string>();
  const hasPoster = poster && failedPoster !== poster;
  return <a href={cameraLink(camera.camera_id)} className="jt-camera-tile" aria-label={`Open ${camera.name} camera`}
    onClick={event => {
      const title = event.currentTarget.querySelector('h3');
      if (title && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) onOpen(camera.camera_id, title.getBoundingClientRect());
    }}>
    <div className="jt-camera-tile-media">
      {hasPoster ? <>
        <img src={`/media/${encodeURIComponent(poster)}/poster`} alt="" loading="lazy"
          onError={() => setFailedPoster(poster)} />
        <span className="jt-media-tag">Recorded preview</span>
      </> : <span className="jt-camera-placeholder"><Icon name="camera" />No preview available</span>}
    </div>
    <div className="jt-camera-tile-body">
      <h3>{camera.name}</h3><CameraStatus camera={camera} verified={cameraVerified} />
      <p>{!recordingsVerified ? 'Recording status unknown' : recordings.some(playable) ? 'Recorded footage available'
        : recordings.length ? 'Recording unavailable' : 'No recorded footage'}</p>
    </div>
  </a>;
}

export function CameraDirectory({ catalog, query, setQuery, location, setLocation, onOpen }: {
  catalog: Catalog; query: string; setQuery: (value: string) => void; location: string; setLocation: (value: string) => void; onOpen: (id: string, origin: DOMRect) => void;
}) {
  const { cameras, recordings, loading, cameraError, recordingError, refresh } = catalog;
  const sites = [...new Set(cameras.map(site))].sort();
  const selectedSite = sites.includes(location) ? location : '';
  const term = query.trim().toLocaleLowerCase();
  const groups = new Map<string, Map<string, Camera[]>>();
  let visible = 0;
  for (const camera of cameras) {
    const name = site(camera);
    if ((selectedSite && name !== selectedSite) ||
      ![camera.name, camera.camera_id, name, camera.camera_group].some(value => value?.toLocaleLowerCase().includes(term))) continue;
    if (!groups.has(name)) groups.set(name, new Map());
    const siteGroups = groups.get(name)!;
    const group = camera.camera_group?.trim() || '';
    if (!siteGroups.has(group)) siteGroups.set(group, []);
    siteGroups.get(group)!.push(camera);
    visible++;
  }
  const byCamera = useMemo(() => {
    const result = new Map<string, Recording[]>();
    for (const row of [...recordings].sort((a, b) => captureOrder(b) - captureOrder(a))) {
      if (!result.has(row.camera_id)) result.set(row.camera_id, []);
      result.get(row.camera_id)!.push(row);
    }
    return result;
  }, [recordings]);

  const [inspection, inspect] = useState('');
  if (echoEnabled && !loading && !cameraError && cameras.length) {
    const filtered = [...groups.values()].flatMap(group => [...group.values()].flat());
    const current = filtered.find(item => item.camera_id === inspection) ?? filtered[0];
    const clips = current ? byCamera.get(current.camera_id) ?? [] : [];
    return <main className="page-wrap jt-surveillance">
      <header className="page-heading jt-surveillance-heading">
        <div><h1>Cameras</h1><p>Open live views or browse recorded footage.</p></div>
        <button className="button button-secondary" onClick={refresh}>Refresh cameras</button>
      </header>
      <div className="echo-counts">
        <span><Icon name="camera"/>Online cameras <strong>{cameras.some(c=>c.connection_status==='unknown') ? 'Unknown' : cameras.filter(c=>c.connection_status==='online').length}</strong></span>
        <span>Available recordings <strong>{recordingError ? '—' : recordings.filter(playable).length}</strong></span>
        <span>Indexed recordings <strong>{recordingError ? '—' : recordings.filter(r=>r.indexed).length}</strong></span>
      </div>
      {recordingError && <Feedback kind="error">{recordingError}</Feedback>}
      <div className="echo-wall">
        <form role="search" aria-label="Camera directory" className="echo-panel" onSubmit={e=>e.preventDefault()}>
          <input type="search" aria-label="Find a camera" placeholder="Search cameras…" value={query} onChange={e=>setQuery(e.target.value)}/>
          <select aria-label="Site" value={selectedSite} onChange={e=>setLocation(e.target.value)}>
            <option value="">All sites</option>{sites.map(name=><option key={name}>{name}</option>)}
          </select>
          <div className="echo-sites">{['',...sites].map(name=><button key={name} type="button" aria-pressed={selectedSite===name} onClick={()=>setLocation(name)}>
            {name || 'All cameras'}<small>{name ? cameras.filter(c=>site(c)===name).length : cameras.length}</small>
          </button>)}</div>
        </form>
        <div>
          {!current && <Feedback kind="empty" title="No matching cameras" action={<button className="button button-secondary" onClick={()=>{setQuery('');setLocation('');}}>Clear filters</button>}>Try another camera name or site.</Feedback>}
          {[...groups].map(([location, sections])=><section key={location} className="echo-site">
            {location !== unassignedSite && <h2>{location}</h2>}
            <div className="jt-camera-grid">{[...sections.values()].flat().map(c=><div className="echo-tile" key={c.camera_id} data-selected={c===current}>
            <CameraTile camera={c} recordings={byCamera.get(c.camera_id) ?? []} cameraVerified recordingsVerified={!recordingError} onOpen={onOpen}/>
            <button aria-label={'Inspect '+c.name} aria-pressed={current===c} onClick={()=>inspect(c.camera_id)}>Details</button>
          </div>)}</div>
          </section>)}
        </div>
        {current && <aside aria-label="Camera details" className="echo-panel" aria-live="polite">
          <h2>{current.name}</h2><CameraStatus camera={current} verified/>
          <dl><dt>Camera ID</dt><dd>{current.camera_id}</dd><dt>Location</dt><dd>{site(current)}</dd>
          {current.camera_group && <><dt>Group</dt><dd>{current.camera_group}</dd></>}
          <dt>Recordings available</dt><dd>{recordingError ? 'Unknown' : clips.filter(playable).length}</dd></dl>
          <a className="button button-secondary" href={cameraLink(current.camera_id)}>View camera</a>
        </aside>}
      </div>
    </main>;
  }
  return <main className="page-wrap jt-surveillance">
    <header className="page-heading jt-surveillance-heading">
      <div><p className="eyebrow">Camera directory</p><h1>Cameras</h1><p>Find a camera and open live or recorded footage.</p></div>
      <button type="button" className="button button-secondary" onClick={refresh}>Refresh cameras</button>
    </header>
    <form role="search" aria-label="Camera directory" className="jt-directory-filters" onSubmit={event => event.preventDefault()}>
      <label className="query-field"><span className="jt-sr-only">Find a camera</span><Icon name="search" />
        <input type="search" name="camera-query" placeholder="Find a camera or site" value={query} onChange={event => setQuery(event.target.value)} />
      </label>
      <label><span className="jt-sr-only">Site</span><select name="site" aria-label="Site" value={selectedSite} onChange={event => setLocation(event.target.value)}>
        <option value="">All sites</option>{sites.map(name => <option key={name}>{name}</option>)}
      </select></label>
    </form>
    {cameraError && <Feedback kind="error">{cameraError}</Feedback>}
    {recordingError && <Feedback kind="error">{recordingError}</Feedback>}
    {loading ? <Feedback kind="loading">Checking cameras…</Feedback> : <>
      <p className="jt-camera-count" role="status">{visible} {visible === 1 ? 'camera' : 'cameras'}</p>
      {!visible && !cameraError && <Feedback kind="empty" title={cameras.length ? 'No cameras match this filter' : 'No cameras available'}
        action={cameras.length > 0 && <button className="button button-secondary" onClick={() => { setQuery(''); setLocation(''); }}>Clear filters</button>}>
        {cameras.length ? 'Try another camera name or choose all sites.' : 'Ask an administrator to add a camera or grant access.'}
      </Feedback>}
      {[...groups].map(([name, siteGroups]) => <section key={name} className="jt-camera-site">
        <header><h2>{name}</h2><span>{[...siteGroups.values()].reduce((count, list) => count + list.length, 0)}</span></header>
        {[...siteGroups].map(([group, members]) => <div key={group} className="jt-camera-group">
          {group && <h3>{group}</h3>}
          <div className="jt-camera-grid">{members.map(camera => <CameraTile key={camera.camera_id}
            camera={camera} recordings={byCamera.get(camera.camera_id) ?? []}
            cameraVerified={!cameraError} recordingsVerified={!recordingError} onOpen={onOpen} />)}</div>
        </div>)}
      </section>)}
    </>}
  </main>;
}

type TimelineNavigation = Omit<ComponentProps<typeof CameraTimeline>, 'active' | 'observations' | 'presented'>;
type PlaybackLaunch = { videoId: string; seconds: number; resume: boolean };

function RecordingPlayer({ recording, timeline, initialTime = 0, resume, rate, setRate, onPosition, getPosition, onInvestigation, onBoundary }: {
  recording: Recording; timeline: TimelineNavigation; initialTime?: number; resume?: boolean;
  rate: number; setRate: (rate: number) => void;
  onPosition?: (seconds: number) => void; getPosition?: () => number | null;
  onInvestigation: (category: string | null, origin?: DOMRect) => void; onBoundary: (duration: number) => boolean;
}) {
  const player = useRef<HTMLVideoElement>(null);
  const resumeOnReady = useRef(resume);
  const boundaryEnded = useRef(false);
  const stage = useRef<HTMLDivElement>(null);
  const framePane = useRef<HTMLDivElement>(null);
  const [analysis, setAnalysis] = useState(false);
  const [presentedTime, setPresentedTime] = useState<number>();
  const [frame, setFrame] = useState<PresentedFrame & { verifiedSample?: number }>();
  const [region, setRegion] = useState({ width: 0, height: 0 });
  const [dimensions, setDimensions] = useState<{ width: number; height: number }>();
  const [trackId, setTrackId] = useState('');
  const [revealedAt, setRevealedAt] = useState<number>();
  const [historyOpen, setHistoryOpen] = useState(false);
  const historyTrigger = useRef<HTMLButtonElement>(null);
  const seekBar = useRef<HTMLInputElement>(null);
  const [frameSupported, setFrameSupported] = useState(false);
  const pendingFrame = useRef<PresentedFrame | undefined>(undefined);
  const pendingSeek = useRef<number | undefined>(undefined);
  const requiredPresentation = useRef<number | undefined>(undefined);
  const seekOnMetadata = useRef<number | undefined>(undefined);
  const displayedFrame = useRef<number | undefined>(undefined);
  const history = useRecordingHistory(analysis ? recording.media_id : null, recording.video_id, recording.camera_id);

  function hideFrame() {
    setPresentedTime(undefined);
    framePane.current?.removeAttribute('data-frame-verified');
    setFrame(undefined);
    setRevealedAt(undefined);
  }

  function invalidateFrame() {
    pendingFrame.current = undefined;
    pendingSeek.current = undefined;
    requiredPresentation.current = undefined;
    hideFrame();
  }

  function beginSeek(seconds: number, exactFrame?: number) {
    invalidateFrame();
    pendingSeek.current = seconds;
    requiredPresentation.current = exactFrame;
  }

  useEffect(() => {
    if (!analysis || !framePane.current) return;
    const observer = new ResizeObserver(([entry]) => setRegion({
      width: entry.contentRect.width, height: entry.contentRect.height,
    }));
    observer.observe(framePane.current);
    return () => observer.disconnect();
  }, [analysis]);

  const [time, setTime] = useState(0);
  const [seekPosition, setSeekPosition] = useState<number>();
  // Fragmented MP4 can initially expose only the first fragment's duration.
  // Use the finalized recording's verified bound for navigation.
  const duration = recording.duration_seconds;
  const [playing, setPlaying] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const [message, setMessage] = useState('');
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const sync = () => setFullscreen(document.fullscreenElement === stage.current);
    document.addEventListener('fullscreenchange', sync);
    return () => document.removeEventListener('fullscreenchange', sync);
  }, []);

  useLayoutEffect(() => {
    displayedFrame.current = frame?.seconds;
    if (frame) framePane.current?.setAttribute('data-frame-verified', 'true');
    else framePane.current?.removeAttribute('data-frame-verified');
  }, [frame]);

  function acceptFrame(presented: PresentedFrame, verifiedSample?: number) {
    if (displayedFrame.current !== presented.seconds) framePane.current?.removeAttribute('data-frame-verified');
    setFrame({ ...presented, verifiedSample });
  }

  useEffect(() => {
    const video = player.current;
    const supported = Boolean(video && typeof video.requestVideoFrameCallback === 'function');
    setFrameSupported(supported);
    if (!video || !supported) return;
    const present: VideoFrameRequestCallback = (_now, metadata) => {
      const dimensionsMatch = metadata.width === video.videoWidth && metadata.height === video.videoHeight;
      const presented = { seconds: metadata.mediaTime, width: metadata.width, height: metadata.height };
      const target = pendingSeek.current;
      const exact = requiredPresentation.current;
      const aligned = Number.isFinite(presented.seconds)
        && Math.abs(presented.seconds - video.currentTime) <= .05
        && (target === undefined || Math.abs(presented.seconds - target) <= .05)
        && (exact === undefined || Math.abs(presented.seconds - exact) <= .001);
      if (aligned && dimensionsMatch && target !== undefined && video.seeking) pendingFrame.current = presented;
      if (!video.seeking && aligned && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
        if (dimensionsMatch) setPresentedTime(presented.seconds);
        else setPresentedTime(undefined);
        if (analysis && dimensionsMatch) acceptFrame(presented, exact);
        if (target !== undefined) setMessage('');
        pendingSeek.current = undefined;
        requiredPresentation.current = undefined;
        pendingFrame.current = undefined;
        setTime(presented.seconds);
        setSeekPosition(undefined);
      } else if (!video.seeking && (!aligned || !dimensionsMatch)) {
        hideFrame();
      }
      callback = video.requestVideoFrameCallback(present);
    };
    let callback = video.requestVideoFrameCallback(present);
    if (analysis && video.paused && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && !video.seeking) {
      // Request a fresh presented frame at the same position.
      beginSeek(video.currentTime);
      video.currentTime = video.currentTime;
    }
    return () => video.cancelVideoFrameCallback(callback);
  }, [attempt, analysis]);

  useEffect(() => {
    const video = player.current;
    return () => {
      // Release an outgoing clip's range requests and decoder after DOM removal.
      // React development effect replay leaves the mounted video intact.
      queueMicrotask(() => {
        if (!video || video.isConnected) return;
        video.pause();
        video.removeAttribute('src');
        video.load();
      });
    };
  }, [attempt]);

  function syncFallback(video: HTMLVideoElement) {
    if (typeof video.requestVideoFrameCallback !== 'function' && !video.seeking) {
      setTime(video.currentTime);
      setSeekPosition(undefined);
    }
  }

  function seek(next: number, exactFrame?: number) {
    const video = player.current;
    if (!video || !(duration > 0)) return;
    // Decoded timestamps are decimal metadata. Seek slightly inside the
    // requested frame so browser/demux rounding cannot select its predecessor.
    // The exact presented-frame requirement below is kept independently.
    const target = boundPlaybackTime(exactFrame === undefined ? next : exactFrame + .0005, duration);
    if (target === undefined) return;
    if (video.readyState === 0) {
      seekOnMetadata.current = target;
      setSeekPosition(target);
      return;
    }
    if (Math.abs(target - video.currentTime) <= .0001 && (exactFrame === undefined
      || Math.abs((displayedFrame.current ?? Infinity) - exactFrame) <= .001)) return;
    boundaryEnded.current = false;
    setMessage('');
    beginSeek(target, exactFrame);
    video.currentTime = target;
    setSeekPosition(video.currentTime);
  }
  function resumePlayback(video: HTMLVideoElement) {
    if (!resumeOnReady.current) return;
    resumeOnReady.current = false;
    void video.play().catch(() => {
      if (player.current === video) setMessage('The next recording is open. Press Play to continue.');
    });
  }

  async function togglePlayback() {
    const video = player.current;
    if (!video) return;
    if (!video.paused) { video.pause(); return; }
    try { await video.play(); setMessage(''); }
    catch { if (player.current === video) setMessage('Playback could not start. Try Play again.'); }
  }
  async function toggleFullscreen() {
    const video = player.current as (HTMLVideoElement & { webkitEnterFullscreen?: () => void }) | null;
    try {
      if (document.fullscreenElement === stage.current) await document.exitFullscreen();
      else if (document.fullscreenEnabled && stage.current?.requestFullscreen) await stage.current.requestFullscreen();
      else if (video?.webkitEnterFullscreen) video.webkitEnterFullscreen();
      else setMessage('Fullscreen is unavailable in this browser.');
    } catch { setMessage('Fullscreen could not open.'); }
  }
  const start = timestamp(recording.capture_start);
  const end = timestamp(recording.capture_end);
  const durationLabel = formatTime(Math.round(duration));
  // A browser may report the biased seek target rather than the exact decimal
  // sample time. Use the known sample key only after the unchanged exact gate
  // accepts the callback. Keep the actual browser time for the camera playhead.
  const detections = frame ? history.frames.get(Math.round((frame.verifiedSample ?? frame.seconds) * 1000)) ?? [] : [];
  const track = history.report && trackId ? history.report.histories[trackId] : undefined;
  const timelineObservations = useMemo(() => track
    ? track.trajectory.flatMap(sample => {
      const verified = history.samples.get(sample.seconds);
      return verified === undefined ? [] : [verified];
    }) : [...new Set(history.samples.values())], [track, history.samples]);
  const summary = useMemo(() => historyOpen && track ? observationSummary(track, history.report?.sample_fps) : undefined,
    [historyOpen, track, history.report?.sample_fps]);

  function openHistory(origin?: DOMRect) {
    if (!track) return;
    setHistoryOpen(true);
    onInvestigation(track.category, origin);
  }

  function closeHistory() {
    setHistoryOpen(false);
    onInvestigation(null);
    // The trigger returns with the ordinary layout.
    requestAnimationFrame(() => historyTrigger.current?.focus());
  }

  function seekObservation(seconds: number) {
    player.current?.pause();
    const pts = history.samples.get(seconds);
    if (pts !== undefined) seek(pts, pts);
    if (historyOpen && window.matchMedia('(max-width: 760px)').matches) {
      seekBar.current?.focus({ preventScroll: true });
      framePane.current?.scrollIntoView({ block: 'start', behavior: 'instant' });
    }
  }

  return <>
    <div className={historyOpen && track ? 'jt-investigation jt-investigation-with-history' : 'jt-investigation'}>
    <div className="jt-investigation-media">
    <div className={analysis ? 'jt-recorded-stage jt-optical-active' : 'jt-recorded-stage'} ref={stage}>
      <div className="jt-optical-toolbar">
        {echoEnabled && !failed && <SaveClip source={recording} start={time} end={Math.min(time+10,recording.duration_seconds)}/>}
        <button type="button" className="button button-secondary" aria-pressed={analysis} disabled={failed}
          onClick={() => { invalidateFrame(); setAnalysis(!analysis); setTrackId(''); setHistoryOpen(false); onInvestigation(null); }}>
          {analysis ? 'Close analysis' : 'Analyze footage'}
        </button>
        {analysis && track && !historyOpen && <button type="button" className="button button-secondary"
          ref={historyTrigger} onClick={event => openHistory(event.currentTarget.getBoundingClientRect())}>View selected appearances</button>}
      </div>
      <div className="jt-recorded-frame" ref={framePane}>
        <video key={attempt} ref={player} src={recording.playback_url ?? undefined} preload="auto" playsInline
          className="jt-surveillance-video" aria-label="Recorded footage"
          onLoadedMetadata={event => {
            const video = event.currentTarget;
            setDimensions({ width: video.videoWidth, height: video.videoHeight });
            const target = boundPlaybackTime(seekOnMetadata.current ?? getPosition?.() ?? initialTime, duration);
            seekOnMetadata.current = undefined;
            if (target !== undefined && target > 0) {
              beginSeek(target);
              video.currentTime = target;
              setSeekPosition(video.currentTime);
            } else resumePlayback(video);
            video.playbackRate = rate;
          }}
          onDurationChange={event => {
            const video = event.currentTarget;
            const next = pendingSeek.current;
            if (next !== undefined && !video.seeking && video.duration >= next
              && Math.abs(next - video.currentTime) > .05) {
              video.currentTime = next;
            }
          }}
          onTimeUpdate={event => {
            const video = event.currentTarget;
            syncFallback(video);
            if (!video.seeking) {
              if (!analysis) setTime(video.currentTime);
              onPosition?.(video.currentTime);
            }
          }} onSeeked={event => {
            const video = event.currentTarget;
            syncFallback(video);
            if (video.seeking) return;
            const pending = pendingFrame.current;
            const target = pendingSeek.current;
            const exact = requiredPresentation.current;
            pendingFrame.current = undefined;
            if (target !== undefined && Math.abs(target - video.currentTime) > .05) {
              // A fragmented source may not yet be seekable at the requested
              // position. Preserve the requested clock and hide stale evidence.
              hideFrame();
              setTime(video.currentTime);
              setSeekPosition(undefined);
              setMessage('The browser did not reach the requested time. Try again after more footage loads.');
              return;
            }
            const accepted = pending && target !== undefined
              && Math.abs(target - video.currentTime) <= .001
              && Math.abs(pending.seconds - video.currentTime) <= .05
              && (exact === undefined || Math.abs(pending.seconds - exact) <= .001);
            if (accepted) {
              if (analysis) acceptFrame(pending, exact);
              setPresentedTime(pending.seconds);
            }
            if (accepted || !video.paused) {
              pendingSeek.current = undefined;
              requiredPresentation.current = undefined;
            }
            setTime(accepted ? pending.seconds : video.currentTime);
            setSeekPosition(undefined);
            onPosition?.(video.currentTime);
            resumePlayback(video);
          }} onSeeking={event => {
            const target = event.currentTarget.currentTime;
            if (pendingSeek.current === undefined) beginSeek(target);
            else hideFrame();
          }} onWaiting={event => {
            if (event.currentTarget.seeking || pendingSeek.current !== undefined) hideFrame();
            else invalidateFrame();
          }} onEmptied={invalidateFrame}
          onPlay={() => {
            boundaryEnded.current = false;
            if (!player.current?.seeking && pendingSeek.current === undefined) requiredPresentation.current = undefined;
            setPlaying(true);
          }} onPause={() => setPlaying(false)} onEnded={event => {
            setPlaying(false);
            if (!boundaryEnded.current) {
              boundaryEnded.current = true;
              if (onBoundary(event.currentTarget.duration)) invalidateFrame();
            }
          }}
          onError={() => { invalidateFrame(); setFailed(true); setPlaying(false); }} />
        {analysis && frame && <OpticalOverlay frame={frame} region={region} detections={detections}
          selected={trackId} revealedAt={revealedAt} onSelect={id => {
            setTrackId(id);
            setRevealedAt(frame.seconds);
            if (historyOpen) onInvestigation(detections.find(row => row.id === id)?.category ?? null);
          }} onHistory={historyOpen ? undefined : () => openHistory(framePane.current?.querySelector('.jt-optical-readout strong')?.getBoundingClientRect())} />}
        <span className="jt-media-tag">Recorded footage</span>
        {failed && <div className="jt-media-message" role="alert">This recording could not be played.
          <button className="button button-secondary" onClick={() => { setFailed(false); setTime(0); setSeekPosition(undefined); setAttempt(value => value + 1); }}>Retry recording</button>
        </div>}
      </div>
      <div className="jt-transport">
        <button type="button" onClick={() => seek(time - 10)} disabled={failed || time <= 0} aria-label="Back 10 seconds">−10</button>
        <button type="button" onClick={() => void togglePlayback()} disabled={failed}>{playing ? 'Pause' : 'Play'}</button>
        <button type="button" onClick={() => seek(time + 10)} disabled={failed || time >= duration} aria-label="Forward 10 seconds">+10</button>
        <span className="jt-time-readout">{analysis && frame ? observationTime(frame.verifiedSample ?? frame.seconds) : formatTime(time)} <small>/ {durationLabel}</small></span>
        <label><span className="jt-sr-only">Playback speed</span><select name="playback-speed" aria-label="Playback speed" value={rate} onChange={event => {
          const next = Number(event.target.value);
          if (player.current) player.current.playbackRate = next;
          setRate(next);
        }}><option value="0.5">0.5×</option><option value="1">1×</option><option value="1.5">1.5×</option><option value="2">2×</option></select></label>
        <button type="button" onClick={() => void toggleFullscreen()}>{fullscreen ? 'Exit fullscreen' : 'Fullscreen'}</button>
      </div>
      {message && <p role="status" className="jt-transport-message">{message}</p>}
    </div>
    <section className="jt-recording-timeline jt-connected-seek" aria-label="Recording timeline">
      <div><strong>Seek within recording</strong><span>{start && end ? 'Recording-relative time' : 'Capture time unknown'}</span></div>
      <div className="jt-seek-bar" style={{ '--played': duration > 0 ? (seekPosition ?? time) / duration * 100 + '%' : '0%' } as CSSProperties}>
        <span aria-hidden="true" /><input ref={seekBar} aria-label="Seek recording" type="range" min={0} max={Math.max(0, duration)} step="any"
          value={Math.min(seekPosition ?? time, duration)} aria-valuetext={formatTime(seekPosition ?? time)} disabled={failed || duration <= 0}
          onChange={event => seek(Number(event.target.value))} />
      </div>
      <div className="jt-time-readout"><span>00:00</span><span>{durationLabel}</span></div>
    </section>
    <CameraTimeline {...timeline} active={recording} observations={timelineObservations} presented={presentedTime}
      navigate={(segment, at) => {
        timeline.navigate(segment, at);
        if (segment.recording.video_id === recording.video_id) seek((at - segment.start) / 1000);
      }} />
    {analysis && <div className="jt-optical-status" role="status">
      {history.error || (!history.report ? 'Loading recorded observations…'
        : !history.frames.size ? 'No tracked object observations are stored for this recording.'
        : !frameSupported ? 'This browser cannot verify the displayed frame. Footage playback remains available.'
        : detections.length ? 'Select a marked observation in the footage.' : 'No stored observation for the displayed frame.')}
    </div>}
    {analysis && history.report && history.frames.size > 0 && <details className="evidence-details jt-observation-jumps">
      <summary>Jump to a recorded observation</summary>
      <div>{Object.entries(history.report.histories).filter(([, item]) =>
        Number.isFinite(item?.first_observed?.seconds)).map(([id, item]) => <button className="button button-secondary"
        key={id} type="button" onClick={() => {
          setTrackId(id);
          if (historyOpen) onInvestigation(item.category);
          seekObservation(item.first_observed.seconds);
        }}>{item.category} · {formatTime(item.first_observed.seconds)}</button>)}</div>
      <p>Only observations matching the displayed frame show boxes.</p>
    </details>}
    </div>
    {summary && track && recording.media_id && <AppearanceHistory key={trackId} mediaId={recording.media_id} id={trackId}
      track={track} frame={frame} summary={summary} dimensions={dimensions} seek={seekObservation} close={closeHistory} />}
    </div>
  </>;
}

export function CameraWorkspace({ id, catalog, onSearch, origin, match, onReturn, onLibraryReturn, initialMode = 'recorded', onPosition, getPosition }: {
  id: string; catalog: Catalog; onSearch: (cameraId: string) => void; origin?: DOMRect;
  initialMode?: 'recorded' | 'live'; onLibraryReturn?: () => void;
  match?: { videoId: string; seconds: number; start?: number; end?: number }; onReturn?: () => void; onPosition?: (seconds: number) => void; getPosition?: () => number | null;
}) {
  const { cameras, recordings, loading, cameraError, recordingError, refresh } = catalog;
  const camera = cameras.find(row => row.camera_id === id);
  const heading = useCameraLabelArrival(origin, Boolean(camera));
  const [mode, setMode] = useState<'live' | 'recorded'>(initialMode);
  const [selected, setSelected] = useState(match?.videoId ?? '');
  const [launch, setLaunch] = useState<PlaybackLaunch>();
  const [viewport, setViewport] = useState<TimeInterval>();
  const [evidenceExpanded, setEvidenceExpanded] = useState(false);
  const [rate, setRate] = useState(1);
  const [requested, setRequested] = useState<number>();
  const [boundary, setBoundary] = useState<{ at: number; message: string }>();
  const viewer = useRef<HTMLElement>(null);
  const timelineFocus = useRef(false);
  const [investigation, setInvestigation] = useState<{ recordingKey: string; category: string; origin?: DOMRect } | null>(null);
  const [controlsExpanded, setControlsExpanded] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const options = useMemo(() => recordings.filter(row => row.camera_id === id).sort((a, b) => captureOrder(b) - captureOrder(a)), [id, recordings]);
  const coverage = useMemo(() => makeCameraTimeline(id, options), [id, options]);
  const recording = selected ? options.find(row => row.video_id === selected) : options.find(playable) ?? options[0];
  const recordingId = recording?.video_id;
  const recordingKey = recording ? recording.video_id + recording.playback_url : '';
  const focused = mode === 'recorded' && recording && playable(recording) && investigation?.recordingKey === recordingKey ? investigation : null;
  const objectHeading = useCameraLabelArrival(focused?.origin, Boolean(focused), false);
  function changeInvestigation(category: string | null, position?: DOMRect) {
    setInvestigation(category ? { recordingKey, category, origin: position } : null);
    setControlsExpanded(false);
  }
  useEffect(() => { if (!selected && recordingId) setSelected(recordingId); }, [selected, recordingId]);
  useLayoutEffect(() => {
    if (!timelineFocus.current) return;
    timelineFocus.current = false;
    viewer.current?.querySelector<HTMLElement>('.jt-tl-plot')?.focus({ preventScroll: true });
  }, [recordingKey]);

  function selectRecording(videoId: string) {
    changeInvestigation(null);
    setLaunch(undefined);
    setBoundary(undefined);
    setRequested(undefined);
    setViewport(undefined);
    setSelected(videoId);
  }

  function openAt(segment: TimelineSegment, at: number, resume = false) {
    if (recordingError || cameraError) return;
    setRequested(at);
    setBoundary(undefined);
    if (segment.recording.video_id === recordingId) return;
    changeInvestigation(null);
    timelineFocus.current = !resume;
    setLaunch({ videoId: segment.recording.video_id, seconds: (at - segment.start) / 1000, resume });
    setSelected(segment.recording.video_id);
  }

  function finishRecording(duration: number) {
    if (recordingError || cameraError) return false;
    const segment = coverage.recorded.find(row => row.recording.video_id === recordingId);
    if (!segment) return false;
    const end = segment.end;
    const actualEnd = segment.start + duration * 1000;
    if (!Number.isFinite(actualEnd) || Math.abs(end - actualEnd) > 50) {
      setBoundary({ at: end, message: 'The recording ended without a verified capture boundary.' });
      return false;
    }
    const next = timelineSegmentAt(coverage.recorded, end, segment.recording.video_id);
    if (next) {
      if (viewport && (end < viewport.start || end >= viewport.end)) setViewport(undefined);
      openAt(next, end, true);
      return true;
    }
    const known = coverage.gaps.some(gap => gap.start <= end && end < gap.end);
    setBoundary({ at: end, message: known ? 'Playback stopped at a recording gap.'
      : coverage.recorded.some(row => row.start > end) ? 'Playback stopped where coverage is unknown.'
      : 'The open recording has ended.' });
    return false;
  }

  const matchWindow: TimelineWindow | undefined = match && match.start !== undefined && match.end !== undefined
    ? { videoId: match.videoId, start: match.start, end: match.end } : undefined;
  const timeline: TimelineNavigation = {
    recordings: options, match: matchWindow, viewport, setViewport, requested, boundary, navigate: openAt,
    evidenceExpanded, setEvidenceExpanded,
  };
  const opening = launch?.videoId === recordingId ? launch : undefined;

  if (!camera) return <main className="page-wrap jt-surveillance">
    <h1>Camera workspace</h1>
    {loading ? <Feedback kind="loading">Opening camera…</Feedback> : <Feedback kind="restricted" title={cameraError ? 'Camera list unavailable' : 'Camera unavailable'}
      action={cameraError ? <button className="button button-secondary" onClick={refresh}>Retry</button> : onReturn ? <button className="button button-secondary" onClick={onReturn}>Back to results</button>
        : <a href="#/cameras" className="button button-secondary">Back to cameras</a>}>
      {cameraError || 'This camera is unavailable to your account.'}
    </Feedback>}
  </main>;

  return <main ref={viewer} className={'page-wrap jt-surveillance' + (focused ? ' jt-focused-workspace' : '')}>
    <header className="page-heading jt-surveillance-heading">
      {focused && recording ? <div><p className="eyebrow">Object investigation</p><h1 ref={objectHeading}>{focused.category.slice(0, 1).toUpperCase() + focused.category.slice(1)} appearances</h1>
        <p>{camera.name} · {recordingLabel(recording)}</p></div>
        : <div><p className="eyebrow">Camera workspace</p><h1 ref={heading} tabIndex={-1}>{camera.name}</h1><p>{[site(camera), camera.camera_group].filter(Boolean).join(' · ')} · <CameraStatus camera={camera} verified={!cameraError} /></p></div>}
      <div className="jt-workspace-actions">
        {focused && <button type="button" className="button button-secondary" aria-expanded={controlsExpanded}
          aria-controls="camera-workspace-controls" onClick={() => setControlsExpanded(open => !open)}>Camera and recording controls</button>}
        {onReturn ? <button className="button button-secondary" onClick={onReturn}>Back to results</button> : onLibraryReturn ? <button className="button button-secondary" onClick={onLibraryReturn}>Back to recordings</button> : <a className="button button-secondary" href="#/cameras">Back to cameras</a>}
      </div>
    </header>
    {echoEnabled && !focused && <nav className="echo-panel echo-switch" aria-label="Switch camera">
      <a href="#/cameras">← Cameras</a>
      {cameras.map(c=><a key={c.camera_id} href={cameraLink(c.camera_id)} aria-current={id===c.camera_id?'page':undefined}>
        {c.name}<span data-status={c.connection_status} title={c.connection_status} aria-hidden="true"/>
      </a>)}
    </nav>}
    <div id="camera-workspace-controls" className="jt-camera-workbar" hidden={Boolean(focused) && !controlsExpanded}>
      <label>Camera<select name="camera" aria-label="Camera" value={id} onChange={event => { window.location.hash = cameraLink(event.target.value); }}>
        {cameras.map(row => <option key={row.camera_id} value={row.camera_id}>{row.name}</option>)}</select></label>
      <div className="jt-camera-modes" role="group" aria-label="Camera view">
        <button type="button" className="button button-secondary" aria-pressed={mode === 'live'} onClick={() => { selectRecording(selected); setMode('live'); }}>Live view</button>
        <button type="button" className="button button-secondary" aria-pressed={mode === 'recorded'} onClick={() => setMode('recorded')}>Recorded footage</button>
      </div>
      {mode === 'recorded' && options.length > 0 && <label>Recording<select name="recording" aria-label="Recording" value={recording?.video_id ?? ''} onChange={event => selectRecording(event.target.value)}>
        {!recording && <option value="">Selected recording unavailable</option>}
        {options.map(row => <option key={row.video_id} value={row.video_id}>{recordingLabel(row)}{playable(row) ? '' : ' · unavailable'}</option>)}
      </select></label>}
      <button type="button" className="button button-secondary jt-camera-search" onClick={() => onSearch(id)}><Icon name="search" />Search this camera</button>
    </div>
    {mode === 'live' ? <section aria-label="Live view">
      <div className="jt-view-heading"><h2>Live view</h2><button type="button" className="button button-secondary" onClick={() => { refresh(); setAttempt(value => value + 1); }}>Retry live</button></div>
      <div className="jt-live-stage">
        {camera.live_url && !cameraError ? <LiveCameraVideo key={camera.live_url + attempt} url={camera.live_url} name={camera.name} />
          : <p className="jt-camera-placeholder"><Icon name="camera" />{camera.connection_status === 'offline' && !cameraError ? 'Camera offline' : 'Live footage unavailable'}</p>}
      </div>
    </section> : <section aria-label="Historical footage">
      {!focused && <div className="jt-view-heading"><div><h2>Recorded footage</h2>{recording && <p>{recordingLabel(recording)} · display time when known</p>}</div></div>}
      {recordingError && <Feedback kind="error">{recordingError}</Feedback>}
      {recording?.filename && !focused && <details className="evidence-details"><summary>Recording details</summary><p>{recording.filename}</p></details>}
      {recording && playable(recording) ? <RecordingPlayer key={recordingKey} recording={recording} timeline={timeline}
          onInvestigation={changeInvestigation} onBoundary={finishRecording}
          initialTime={opening?.seconds ?? (match?.videoId === recording.video_id ? match.seconds : 0)}
          resume={opening?.resume} rate={rate} setRate={setRate}
          onPosition={match?.videoId === recording.video_id ? onPosition : undefined}
          getPosition={!opening && match?.videoId === recording.video_id ? getPosition : undefined} />
        : !recordingError && <>
          <Feedback kind="empty" title={recording || match ? 'Recording unavailable' : 'No recorded footage'}>
            {recording || match ? 'The selected recording cannot be opened.' : 'This camera has no recordings available to view.'}
          </Feedback>
          {(recording ?? options[0]) && <CameraTimeline key={recordingKey} {...timeline}
            active={recording ?? options[0]} observations={[]} />}
        </>}
    </section>}
  </main>;
}
