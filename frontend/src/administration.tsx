import { echoEnabled } from './echo/Shell';
import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { ApiError, captureDay, displayTimestamp, formatTime, requestJSON, uploadRecording, displayZones } from './api';
import { coverageGaps } from './recording-time';
import { Feedback, Icon } from './foundation';
import type { Camera, Job, Recording, Role, User } from './types';

export type AdminScreen = 'recordings' | 'import' | 'processing' | 'users' | 'camera-settings' | 'settings' | 'account';
type ListState = { loading: boolean; error: string; reload: () => void };
const sourceName: Record<string, string> = { upload: 'Uploaded footage', mediamtx: 'Simulated stream', simulation: 'Simulated stream', rtsp: 'RTSP via MediaMTX', camera: 'Camera recording', indexed: 'Saved footage' };
const jobName: Record<string, string> = { queued: 'Waiting', processing: 'Processing', ready: 'Completed', partial: 'Partially indexed', failed: 'Failed' };
const cameraName = (cameras: Camera[], id: string) => cameras.find(row => row.camera_id === id)?.name ?? id;
const roleName = (role: Role) => role === 'administrator' ? 'Administrator' : 'Investigator';
const errorMessage = (cause: unknown, fallback: string) => cause instanceof ApiError ? cause.message : fallback;
const ready = (row: Recording) => row.playback_status === 'available' && !!row.playback_url;

export function AdminLink({ to, children, primary = false }: { to: AdminScreen; children: ReactNode; primary?: boolean }) {
  return <a className={'button ' + (primary ? 'button-primary' : 'button-secondary')} href={'#/' + to}>{children}</a>;
}
export function AdminHeading({ name, label, description, children }: { name: string; label: string; description: string; children?: ReactNode }) {
  return <header className="page-heading jt-surveillance-heading jt-admin-heading">
    <div><p className="eyebrow">{label}</p><h1>{name}</h1><p>{description}</p></div>
    {children && <div className="jt-admin-actions">{children}</div>}
  </header>;
}

function ListFeedback({ state, empty, item, children }: { state: ListState; empty: string; item: string; children: ReactNode }) {
  if (state.loading) return <Feedback kind="loading">Loading {item}…</Feedback>;
  if (state.error) return <><Feedback kind="error">{state.error}</Feedback><button className="button button-secondary" onClick={state.reload}>Retry loading {item}</button></>;
  return empty ? <Feedback kind="empty" title={empty}>Results will appear here when available.</Feedback> : children;
}

function Table({ headings, label, rows }: { headings: string[]; label: string; rows: { id: string; cells: ReactNode[] }[] }) {
  return <table className="jt-admin-table" aria-label={label} role="table"><thead role="rowgroup"><tr role="row">{headings.map(heading =>
    <th scope="col" role="columnheader" key={heading}>{heading}</th>)}</tr></thead>
    <tbody role="rowgroup">{rows.map(row => <tr role="row" key={row.id}>{row.cells.map((value, index) =>
      <td key={headings[index]} role="cell" data-label={headings[index]}>{value}</td>)}</tr>)}</tbody></table>;
}

function State({ tone, children }: { tone: string; children: ReactNode }) {
  return <span className="jt-admin-state" data-tone={tone}>{children}</span>;
}

function ListHeading({ title, detail }: { title: string; detail?: string }) {
  return <div className="jt-admin-listhead"><h2>{title}</h2>{detail && <p role="status">{detail}</p>}</div>;
}

export function ZoneOptions() {
  return <>{displayZones.map(([zone, label]) => <option key={zone} value={zone}>{label}</option>)}</>;
}

function RecordingList({children}:{children:()=>ReactNode}) {
  const [open,setOpen] = useState(false);
  return echoEnabled ? <details className="jt-admin-disclosure" onToggle={event=>setOpen(event.currentTarget.open)}>
    <summary>Recording list</summary>{open && children()}
  </details> : <>{children()}</>;
}

function PreviewVideo({recording, onError}: {recording: Recording; onError: () => void}) {
  const player = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    const video = player.current;
    return () => queueMicrotask(() => {
      if (!video || video.isConnected) return;
      video.pause();
      video.removeAttribute('src');
      video.load();
    });
  }, []);
  return <video ref={player} controls playsInline preload="none" aria-label="Archive preview"
    poster={recording.indexed && recording.media_id ? '/media/'+encodeURIComponent(recording.media_id)+'/poster' : undefined}
    src={recording.playback_url ?? undefined} onError={onError}/>;
}

function ArchiveBrowser({ matches, cameras, onPlay }: {
  matches: Recording[]; cameras: Camera[]; onPlay: (recording: Recording) => void;
}) {
  const [page, setPage] = useState(0);
  const [selected, select] = useState('');
  const [failed, setFailed] = useState('');
  const pages = Math.ceil(matches.length / 6);
  const active = Math.min(page, pages - 1);
  const rows = matches.slice(active * 6, active * 6 + 6);
  const current = rows.find(r=>r.video_id===selected) ?? rows[0];
  const step = (delta:number) => {setPage(active + delta); select('');};
  if (!current) return null;
  return <div className="echo-archive">
    <div>
      <div className="echo-clips">{rows.map(row=><button key={row.video_id} aria-pressed={row===current}
        onClick={()=>select(row.video_id)}>
        <span>{ready(row) && row.indexed && row.media_id && <img alt="" loading="lazy"
          src={'/media/'+encodeURIComponent(row.media_id)+'/poster'} onError={e=>e.currentTarget.hidden=true}/>}
          <Icon name="camera"/></span>
        <strong>{cameraName(cameras,row.camera_id)}</strong>
        <small>{displayTimestamp(row.capture_start) ?? 'Capture time unknown'} · {formatTime(row.duration_seconds)}</small>
      </button>)}</div>
      <div className="echo-pages">
        <button className="button button-secondary" disabled={!active} onClick={()=>step(-1)}>Previous page</button>
        <span role="status">{active+1} / {pages}</span>
        <button className="button button-secondary" disabled={active+1>=pages} onClick={()=>step(1)}>Next page</button>
      </div>
    </div>
    <section aria-label="Recording preview">
      {ready(current) && failed !== current.video_id ?
        <PreviewVideo key={current.video_id} recording={current} onError={()=>setFailed(current.video_id)}/> :
        <p role="status">{ready(current) ? 'Preview unavailable' : 'Recording unavailable'}</p>}
      <div className="echo-panel">
        <h2>{cameraName(cameras,current.camera_id)}</h2>
        <p>{displayTimestamp(current.capture_start) ?? 'Capture time unknown'} · {formatTime(current.duration_seconds)}</p>
        <p>{jobName[current.status ?? ''] ?? (current.indexed?'Indexed':'Not processed')}</p>
        {ready(current) && <button type="button" className="button button-primary" onClick={()=>onPlay(current)}>Open in camera</button>}
      </div>
    </section>
  </div>;
}

export function RecordingsPage({ state, recordings, cameras, admin, onPlay }: {
  state: ListState; recordings: Recording[]; cameras: Camera[]; admin: boolean; onPlay: (recording: Recording) => void;
}) {
  const [camera, setCamera] = useState('');
  const [day, setDay] = useState('');
  const [location,setLocation] = useState('');
  const locations = new Map(cameras.map(c=>[c.camera_id,c.location?.trim()]));
  const matches = recordings.filter(row => (!location || locations.get(row.camera_id)===location) && (!camera || row.camera_id === camera) && (!day || captureDay(row.capture_start) === day));
  const gaps = coverageGaps(matches, 'recorded', 5000);
  return <>
    <AdminHeading name={echoEnabled ? "Archive" : "Recordings"} label="Footage library" description="Open recorded footage and check which parts are searchable.">
      {admin && <><AdminLink to="processing">Processing</AdminLink><AdminLink to="import" primary><Icon name="upload" />Import footage</AdminLink></>}
    </AdminHeading>
    <div className="jt-admin-filters" role="group" aria-label="Filter recordings">
      <label>Camera<select name="recording-camera" value={camera} onChange={e => setCamera(e.target.value)}><option value="">All cameras</option>
        {cameras.map(row => <option key={row.camera_id} value={row.camera_id}>{row.name}</option>)}</select></label>
      {echoEnabled && <label>Location<select value={location} onChange={e=>setLocation(e.target.value)}>
        <option value="">All locations</option>{[...new Set(locations.values())].sort().map(l=>l && <option key={l}>{l}</option>)}
      </select></label>}
      <label>Recording date<input name="recording-date" type="date" value={day} onChange={e => setDay(e.target.value)} /></label>
      <button type="button" className="button button-secondary" onClick={() => { setCamera(''); setDay(''); setLocation(''); }}>Clear filters</button>
    </div>
    <ListHeading title="Available recordings" detail={state.loading || state.error ? undefined : matches.length + (matches.length === 1 ? ' recording' : ' recordings')} />
    <ListFeedback state={state} empty={matches.length ? '' : 'No recordings match these filters'} item="recordings">
      {echoEnabled && <ArchiveBrowser key={JSON.stringify([camera,day,location])} matches={matches} cameras={cameras} onPlay={onPlay}/>}
      <RecordingList>{()=>
      <Table label="Recording library" headings={['Recording', 'Camera', 'Coverage', 'Indexing', 'Playback']} rows={matches.map(row => ({
        id: row.video_id, cells: [
          <><strong>{sourceName[row.source_type ?? ''] ?? 'Saved footage'}</strong><small>{displayTimestamp(row.capture_start) ?? 'Capture time unknown'}</small>
            <details className="evidence-details"><summary>Recording details</summary><p>{row.filename || row.video_id}</p><p>Recording ID {row.video_id}</p>
              <p>{row.storage_bytes == null ? 'File size unavailable' : new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 }).format(row.storage_bytes / 1048576) + ' MiB stored'}</p></details></>,
          cameraName(cameras, row.camera_id),
          <>{ready(row) && row.duration_seconds > 0 ? <><span>00:00–{formatTime(row.duration_seconds)}</span><small>Recording-relative clip extent</small></> : <><span>{formatTime(row.duration_seconds)}</span><small>Duration on record</small></>}
            {row.capture_end && <small>Capture ends {displayTimestamp(row.capture_end)}</small>}</>,
          <><State tone={row.indexed ? 'ready' : row.status || 'unavailable'}>{row.status === 'queued' || row.status === 'processing' || row.status === 'failed' || row.status === 'partial'
            ? jobName[row.status] : row.indexed ? 'Indexed' : 'Not processed'}</State>
            {row.indexed && row.coverage && <small>{formatTime(row.coverage.start_seconds)}–{formatTime(row.coverage.end_seconds)} indexed</small>}</>,
          ready(row) ? <button className="button button-secondary" type="button" onClick={() => onPlay(row)}>Play recording</button> : 'Recording unavailable',
        ],
      }))} />
      }</RecordingList>
    </ListFeedback>
    {!!matches.length && !state.error && <details className="jt-admin-disclosure">
      <summary>Recording coverage and gaps</summary>
      <p>Gaps list gaps longer than five seconds between available, dated recordings from the same camera in this view. Camera uptime outside those recordings is unknown.</p>
      {gaps.length ? <ul>{gaps.map(gap => <li key={gap.cameraId + gap.startsAt}>{cameraName(cameras, gap.cameraId)} · {displayTimestamp(new Date(gap.startsAt).toISOString())} to {displayTimestamp(new Date(gap.endsAt).toISOString())}</li>)}</ul>
        : <p>No gap established from the available recording timestamps.</p>}
    </details>}
  </>;
}

export function ImportPage({ cameras, zone, onImported }: { cameras: Camera[]; zone: string; onImported: (message: string) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [camera, setCamera] = useState('');
  const [captureZone, setCaptureZone] = useState(zone || Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC');
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState('');
  const request = useRef<AbortController | null>(null);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => () => request.current?.abort(), []);
  function choose(candidate?: File) {
    setError('');
    setFile(null);
    if (!candidate) return;
    if (!/\.mp4$/i.test(candidate.name) || candidate.type && !['video/mp4','application/octet-stream'].includes(candidate.type)) setError('Choose an H.264 MP4 recording.');
    else if (candidate.size > 1024 ** 3) setError('Choose a file smaller than 1 GiB.');
    else if (candidate.size === 0) setError('The selected recording is empty.');
    else setFile(candidate);
  }
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || !camera || busy) return;
    const data = new FormData(event.currentTarget);
    data.set('file', file);
    data.set('capture_timezone', captureZone);
    const controller = new AbortController();
    request.current = controller;
    setBusy(true); setProgress(null); setError('');
    try {
      await uploadRecording(data, setProgress, controller.signal);
      onImported('Upload accepted. Waiting for offline indexing.');
    } catch (cause) {
      if (!controller.signal.aborted) setError(errorMessage(cause, 'The upload did not complete. Try again.'));
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }
  return <>
    <AdminHeading name="Import footage" label="Footage library" description="Choose one recording and the camera it belongs to."><AdminLink to="recordings">Back to recordings</AdminLink></AdminHeading>
    <div className="jt-admin-split">
      <form className="jt-admin-panel jt-admin-form" onSubmit={submit}>
        <label className="upload-drop" onDragOver={event => event.preventDefault()} onDrop={event => {
          event.preventDefault();
          if (!busy) {
            if (input.current) input.current.value = '';
            if (event.dataTransfer.files.length > 1) { setFile(null); setError('Drop one recording at a time.'); }
            else choose(event.dataTransfer.files[0]);
          }
        }}><strong><Icon name="upload" /> Choose video file</strong><span>H.264 MP4 · up to 1 GiB · drop a file here</span>
          <input ref={input} aria-label="Choose video file" disabled={busy} type="file" accept="video/mp4,.mp4" onChange={e => choose(e.target.files?.[0])} />
        </label>
        {file && <p className="selected-file">{file.name} · {(file.size / 1048576).toFixed(2)} MiB</p>}
        <div className="form-grid">
          <label>Camera<select name="camera_id" value={camera} onChange={e => setCamera(e.target.value)} required disabled={busy}><option value="">Select a camera</option>
            {cameras.filter(item => item.enabled !== false).map(item => <option key={item.camera_id} value={item.camera_id}>{item.name}</option>)}</select></label>
          <label>Capture time zone<select name="capture_timezone" value={captureZone} onChange={e => setCaptureZone(e.target.value)} disabled={busy}>
            {!displayZones.some(([value]) => value === captureZone) && <option value={captureZone}>{captureZone}</option>}
            {displayZones.filter(([value]) => value).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label>
          <label className="jt-admin-span">Verified capture start<input name="capture_start_local" type="datetime-local" disabled={busy} /><small>Leave blank if the capture time is unknown.</small></label>
        </div>
        {busy && <div><progress aria-label="Upload progress" max={100} value={progress ?? undefined} /><p role="status">{progress === 100 ? 'Upload sent. Checking the recording…' : 'Uploading recording…'}</p></div>}
        {error && <Feedback kind="error">{error}</Feedback>}
        <div className="jt-admin-actions"><button className="button button-primary" disabled={busy || !file || !camera} type="submit">{error && file ? 'Retry import' : 'Import recording'}</button><AdminLink to="recordings">Cancel</AdminLink></div>
      </form>
      <aside className="jt-admin-side"><h2>After import</h2><p>JarvisTrace checks the format and stores the recording locally. It becomes searchable after offline indexing finishes.</p></aside>
    </div>
  </>;
}

function OfflineAnalysis({ recording }: { recording: Recording }) {
  const [status, setStatus] = useState('');
  const [busy, setBusy] = useState(false);
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);
  async function check() {
    if (!recording.media_id || busy) return;
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true); setStatus('');
    try {
      const report = await requestJSON<{ histories: Record<string, unknown> }>(
        '/api/recording-history/' + encodeURIComponent(recording.media_id), { signal: controller.signal });
      const count = Object.keys(report.histories).length;
      if (!controller.signal.aborted) setStatus(count ? 'Detection and tracking available. ' + count + (count === 1 ? ' recorded track.' : ' recorded tracks.')
        : 'Analysis completed. No tracked observations were stored.');
    } catch (cause) {
      if (!controller.signal.aborted) setStatus(cause instanceof ApiError && cause.status === 404
        ? 'No verified detection and tracking report is available.' : cause instanceof ApiError && cause.status === 422 ? 'Stored analysis does not match this recording’s presentation timestamps.'
          : 'Analysis status could not be checked. Try again.');
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }
  return <div>
    <button type="button" className="button button-secondary" onClick={() => void check()} disabled={busy}>
      {busy ? 'Checking analysis…' : 'Check optical analysis'}</button>
    {status && <p role="status">{status}</p>}
  </div>;
}

export function ProcessingPage({ jobs, cameras, recordings, state, receipt, onRetry }: {
  jobs: Job[]; cameras: Camera[]; recordings: Recording[]; state: ListState; receipt: string; onRetry: (job: Job) => Promise<void>;
}) {
  const [busy, setBusy] = useState('');
  const [feedback, setFeedback] = useState<{ text: string; error?: boolean }>();
  const byId = new Map(recordings.map(row => [row.video_id, row]));
  async function retry(job: Job) {
    setBusy(job.job_id); setFeedback(undefined);
    try { await onRetry(job); setFeedback({ text: 'Job returned to the offline queue.' }); }
    catch (cause) { setFeedback({ text: errorMessage(cause, 'The job could not be retried.'), error: true }); }
    finally { setBusy(''); }
  }
  return <>
    <AdminHeading name="Processing" label="Footage library" description="Check the status of offline recording indexing."><AdminLink to="recordings">Back to recordings</AdminLink></AdminHeading>
    {receipt && <p role="status" className="notice notice-success">{receipt}</p>}
    {feedback && (feedback.error ? <Feedback kind="error">{feedback.text}</Feedback> : <p role="status" className="notice notice-success">{feedback.text}</p>)}
    <ListHeading title="Processing jobs" detail={state.loading || state.error ? undefined : jobs.length + ' jobs'} />
    <ListFeedback state={state} empty={jobs.length ? '' : 'No processing jobs'} item="jobs">
      <Table label="Processing jobs" headings={['Recording', 'Camera', 'Status', 'Updated', 'Action']} rows={jobs.map(job => {
        const recording = job.video_id ? byId.get(job.video_id) : undefined;
        return { id: job.job_id, cells: [
          <><strong>{recording ? displayTimestamp(recording.capture_start) ?? 'Capture time unknown' : 'Recording'}</strong><small>{formatTime(job.duration_seconds)}</small>
          <details className="evidence-details"><summary>Job details</summary><p>Job ID {job.job_id}</p>{job.filename && <p>{job.filename}</p>}
            {recording?.media_id && <OfflineAnalysis recording={recording} />}</details></>,
          cameraName(cameras, job.camera_id),
          <><State tone={job.status}>{jobName[job.status] ?? 'Unknown status'}</State>{job.status === 'failed' && <small>{job.failure_reason ?? 'No reason recorded'}</small>}</>,
          displayTimestamp(job.updated_at) ?? 'Time unknown',
          job.status === 'failed' ? <button className="button button-secondary" type="button" disabled={!!busy} onClick={() => void retry(job)}>{busy === job.job_id ? 'Queuing…' : 'Retry'}</button> : null,
        ] };
      })} />
    </ListFeedback>
    <p className="muted">Recordings without indexed content are marked Not processed in the library. Optical analysis uses separately stored detection and tracking reports.</p>
  </>;
}

function Dialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const node = dialog.current;
    const trigger = document.activeElement;
    node?.showModal();
    return () => {
      node?.close();
      if (trigger instanceof HTMLElement && trigger.isConnected) requestAnimationFrame(() => trigger.focus());
    };
  }, []);
  return <dialog ref={dialog} className="jt-admin-dialog" aria-labelledby="admin-dialog-title" onCancel={event => { event.preventDefault(); onClose(); }}>
    <div className="jt-admin-dialog-head"><h2 id="admin-dialog-title">{title}</h2><button type="button" className="button button-secondary" onClick={onClose}>Close</button></div>
    {children}
  </dialog>;
}

export function UsersPage({ users, cameras, state, onCreated }: { users: User[]; cameras: Camera[]; state: ListState; onCreated: (user: User) => void }) {
  const [open, setOpen] = useState(false);
  const [role, setRole] = useState<Role>('investigator');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [note, setNote] = useState('');
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    setBusy(true); setError('');
    try {
      const result = await requestJSON<{ user: User }>('/api/users', { method: 'POST', body: JSON.stringify({
        display_name: data.get('display_name'), email: data.get('email'), password: data.get('password'), role,
        cameras: role === 'investigator' ? data.getAll('cameras') : [],
      }) });
      onCreated(result.user); setOpen(false); setNote('Account created.');
    } catch (cause) { setError(echoEnabled?'Account creation failed. Check the email, password and camera permissions.':errorMessage(cause, 'The account could not be created.')); }
    finally { setBusy(false); }
  }
  return <>
    <AdminHeading name="Users & access" label="Settings" description="Manage accounts and choose which cameras investigators can access.">
      <AdminLink to="settings">Back to settings</AdminLink><button className="button button-primary" onClick={() => { setRole('investigator'); setError(''); setNote(''); setOpen(true); }}>Add user</button>
    </AdminHeading>
    {note && <p role="status" className="notice notice-success">{note}</p>}
    <ListHeading title="Workspace accounts" detail={state.loading || state.error ? undefined : users.length + ' accounts'} />
    <ListFeedback state={state} empty={users.length ? '' : 'No workspace accounts'} item="users">
      <Table label="Workspace accounts" headings={['Name','Email','Role','Camera access']} rows={users.map(user => ({
        id: user.id, cells: [<strong>{user.display_name}</strong>, user.email ?? 'Unavailable', roleName(user.role),
          user.role === 'administrator' ? 'All workspace cameras' : user.cameras?.map(id => cameraName(cameras, id)).join(', ') || 'No cameras assigned'],
      }))} />
    </ListFeedback>
    {open && <Dialog title="Add account" onClose={() => { if (!busy) setOpen(false); }}>
      <form className="jt-admin-form" onSubmit={submit}>
        <div className="form-grid">
          <label>Name<input name="display_name" autoComplete="name" maxLength={120} required /></label>
          <label>Email<input name="email" type="email" autoComplete="email" maxLength={320} required /></label>
          <label>Password<input name="password" type="password" autoComplete="new-password" minLength={12} maxLength={256} required /><small>Use at least 12 characters.</small></label>
          <label>Role<select name="role" value={role} onChange={e => setRole(e.target.value as Role)}><option value="investigator">Investigator</option><option value="administrator">Administrator</option></select></label>
        </div>
        {role === 'investigator' && <fieldset className="jt-admin-checks"><legend>Camera access</legend>
          {cameras.filter(camera => camera.enabled !== false).map(camera => <label key={camera.camera_id}><input type="checkbox" name="cameras" value={camera.camera_id} />{camera.name}</label>)}
          {!cameras.some(camera => camera.enabled !== false) && <p>No enabled cameras are available.</p>}
        </fieldset>}
        {error && <Feedback kind="error">{error}</Feedback>}
        <button className="button button-primary" type="submit" disabled={busy}>{busy ? 'Creating…' : 'Create user'}</button>
      </form>
    </Dialog>}
  </>;
}

export function CamerasPage({ cameras, state, onSaved }: { cameras: Camera[]; state: ListState; onSaved: (camera: Camera) => void }) {
  const [edit, setEdit] = useState<Camera | null>();
  const [source, setSource] = useState('mediamtx');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [note, setNote] = useState('');
  const [confirm, setConfirm] = useState(false);
  function open(camera: Camera | null) {
    setError(''); setNote(''); setSource(camera?.source_type ?? 'mediamtx'); setEdit(camera);
  }
  async function save(values: Record<string, unknown>) {
    setBusy(true); setError('');
    try {
      const result = await requestJSON<{ camera: Camera }>(edit ? '/api/cameras/' + encodeURIComponent(edit.camera_id) : '/api/cameras', {
        method: edit ? 'PATCH' : 'POST', body: JSON.stringify(values),
      });
      onSaved(result.camera); setEdit(undefined); setConfirm(false); setNote('Camera configuration saved.');
    } catch (cause) { setError(errorMessage(cause, 'Camera settings could not be saved.')); }
    finally { setBusy(false); }
  }
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const get = (key: string) => String(data.get(key) ?? '').trim();
    const metadata = { name: get('name'), location: get('location') || null, camera_group: get('camera_group') || null };
    if (edit) { void save(metadata); return; }
    const path = source === 'upload' ? '' : get('mtx_path');
    if (path && !/^[A-Za-z0-9_-]+(?:\/[A-Za-z0-9_-]+)*$/.test(path)) {
      setError('Enter the MediaMTX path name without a URL or credentials.');
      return;
    }
    void save({ ...metadata, camera_id: get('camera_id'), source_type: source, mtx_path: path || null });
  }
  return <>
    <AdminHeading name="Camera configuration" label="Settings" description="Manage camera records and organize them by location and group.">
      <AdminLink to="settings">Back to settings</AdminLink><button className="button button-primary" onClick={() => open(null)}>Add camera</button>
    </AdminHeading>
    {note && <p role="status" className="notice notice-success">{note}</p>}
    <div className="jt-admin-split jt-admin-wide">
      <section><ListHeading title="Camera sources" detail={state.loading || state.error ? undefined : cameras.length + ' cameras'} />
        <ListFeedback state={state} empty={cameras.length ? '' : 'No camera sources yet'} item="cameras">
          <Table label="Camera sources" headings={['Camera','Source','Connection','Action']} rows={cameras.map(camera => ({
            id: camera.camera_id,
            cells: [<><strong>{camera.name}</strong><small>{[camera.location, camera.camera_group].filter(Boolean).join(' · ')}</small></>,
              sourceName[camera.source_type] ?? 'Camera source',
              <><State tone={camera.enabled === false ? 'unavailable' : camera.connection_status}>{camera.enabled === false ? 'Disabled'
                : camera.connection_status === 'upload_only' ? 'Uploads only' : camera.connection_status.replaceAll('_',' ')}</State>
                {camera.searchable_until && <small>Searchable through {displayTimestamp(camera.searchable_until) ?? 'time unknown'}</small>}</>,
              <><button type="button" className="button button-secondary" aria-label={'Edit ' + camera.name} onClick={() => open(camera)}>Edit</button>
                {camera.live_url && <a className="button button-secondary" href={'#/camera/' + encodeURIComponent(camera.camera_id) + '?view=live'}>View live</a>}</>],
          }))} />
        </ListFeedback>
      </section>
      <aside className="jt-admin-side"><h2>Connection settings</h2><p>Configure the stream address and credentials in MediaMTX. Register its path here using the path name only.</p>
        <p>Recording segments and retention are managed in the server configuration.</p></aside>
    </div>
    {edit !== undefined && <Dialog title={edit ? 'Edit camera' : 'Add camera'} onClose={() => { if (!busy) { setEdit(undefined); setConfirm(false); } }}>
      <form className="jt-admin-form" onSubmit={submit}>
        <div className="form-grid">
          <label>Camera ID<input name="camera_id" defaultValue={edit?.camera_id} readOnly={!!edit} required maxLength={80} /></label>
          <label>Display name<input name="name" defaultValue={edit?.name} required maxLength={120} /></label>
          <label>Location<input name="location" defaultValue={edit?.location ?? ''} maxLength={120} /></label>
          <label>Camera group<input name="camera_group" defaultValue={edit?.camera_group ?? ''} maxLength={120} /></label>
          {(!edit || ['mediamtx','rtsp','upload'].includes(source)) && <label>Source<select value={source} disabled={!!edit} onChange={e => setSource(e.target.value)}>
            <option value="mediamtx">Simulated stream</option><option value="rtsp">Authorized RTSP</option><option value="upload">Uploads only</option></select></label>}
          {source !== 'upload' && <label>MediaMTX path<input name="mtx_path" defaultValue={edit?.mtx_path ?? ''} readOnly={!!edit}
            maxLength={120} spellCheck={false} /><small>Use a path name, for example entrance or site/entrance.</small></label>}
        </div>
        {error && <Feedback kind="error">{error}</Feedback>}
        <div className="jt-admin-actions"><button className="button button-primary" disabled={busy || confirm} type="submit">{busy ? 'Saving…' : edit ? 'Save camera' : 'Add camera'}</button>
          {edit && !confirm && <button className="button button-secondary" disabled={busy} type="button"
            onClick={() => edit.enabled === false ? void save({ enabled: true }) : setConfirm(true)}>{edit.enabled === false ? 'Enable camera' : 'Disable camera'}</button>}</div>
        {edit && confirm && <section aria-label="Confirm camera disable" className="notice notice-error"><p>Disable {edit.name}? Investigators will lose access to this camera and its footage. Existing recordings stay in storage.</p>
          <div className="jt-admin-actions"><button className="button button-secondary" type="button" disabled={busy} onClick={() => setConfirm(false)}>Keep enabled</button>
          <button className="button button-primary" type="button" disabled={busy} onClick={() => void save({ enabled: false })}>Confirm disable</button></div>
        </section>}
      </form>
    </Dialog>}
  </>;
}

export function SettingsPage({ zone, saveZone, admin, advanced }: { zone: string; saveZone: (zone: string) => boolean; admin: boolean; advanced?: ReactNode }) {
  const [pending, setPending] = useState(zone);
  const [notice, setNotice] = useState('');
  return <>
    <AdminHeading name="Settings" label="Workspace" description="Choose how capture and processing times are presented." />
    <div className="jt-admin-split">
      <section className="jt-admin-panel jt-admin-form">
        <h2>Display preferences</h2>
        <form className="jt-admin-form" onSubmit={event => {
          event.preventDefault(); setNotice(saveZone(pending) ? 'Display time zone saved on this device.' : 'Time zone updated for this session.');
        }}>
          <label>Display time zone<select name="display-zone" value={pending} onChange={event => setPending(event.target.value)}><ZoneOptions /></select>
            <small>Capture and processing dates follow this zone. Playback timestamps stay relative to each clip.</small></label>
          <button className="button button-primary" type="submit">Save preferences</button>
          {notice && <p role="status" className="notice notice-success">{notice}</p>}
        </form>
        {advanced && <details className="jt-admin-disclosure"><summary>Advanced search settings</summary>{advanced}</details>}
      </section>
       {echoEnabled && admin && <section className="ea-storage"><h2>Recording &amp; storage</h2><p>Storage paths and retention are managed on the server. Saved clips depend on the original footage.</p><a href="#/recordings">Open archive</a></section>}
      {!echoEnabled && <aside className="jt-admin-side"><h2>{admin ? 'Administration' : 'Account'}</h2><div className="jt-admin-links">
        {admin && <><AdminLink to="camera-settings">Camera configuration</AdminLink><AdminLink to="users">Users & access</AdminLink><AdminLink to="processing">Processing queue</AdminLink></>}
        <AdminLink to="account">Your account</AdminLink>
      </div></aside>}
    </div>
  </>;
}
export function AccountPage({ user, cameras, signOut }: { user: User; cameras: Camera[]; signOut: () => void }) {
  return <>
    <AdminHeading name="Your account" label="Account access" description="Review your account and camera access."><AdminLink to="settings">Settings</AdminLink></AdminHeading>
    <div className="jt-admin-split"><section className="jt-admin-panel jt-admin-form"><h2>{user.display_name}</h2><dl className="jt-account-facts">
      <dt>Email</dt><dd>{user.email ?? 'Unavailable'}</dd><dt>Role</dt><dd>{roleName(user.role)}</dd>
      <dt>Camera access</dt><dd>{user.role === 'administrator' ? 'All workspace cameras' : cameras.map(camera => camera.name).join(', ') || 'No available cameras'}</dd></dl>
      <button className="button button-secondary" onClick={signOut}>Sign out</button>
    </section></div>
  </>;
}
