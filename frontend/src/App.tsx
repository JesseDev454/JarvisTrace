import {Access, PasswordToggle, FinishSetup, Management} from './echo/Access';
import { Collections, SaveClip } from './echo/Collections';
import { positionPreview } from './echo/preview';
import { EchoBrand, Glyph, Suggestions, echoEnabled, useTheme, type Recent } from './echo/Shell';
import { PreviewLabels, Samples } from './echo/Evidence';
import { cameraLink, CameraDirectory, CameraWorkspace, useSurveillanceCatalog } from './surveillance';
import { boundPlaybackTime, coverageGaps as recordingCoverageGaps, localWindow } from './recording-time';
import { useNavigationRail } from './motion';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { ApiError, captureDay, displayTimestamp, displayZone, SESSION_EXPIRED, setDisplayZone, formatTime, parseTime, recordingLabel, requestJSON } from './api';
import { AccountMenu, Brand, Feedback, Icon } from './foundation';
import { AccountPage, AdminHeading, CamerasPage, ImportPage, ProcessingPage, RecordingsPage, SettingsPage, UsersPage, type AdminScreen } from './administration';
import './administration.css';
import type { Camera, Candidate, EvaluationSummary, FineGrainedSearchResponse, Job, MatchOutcome, Recording, Role, SearchResponse, User } from './types';

type Screen = AdminScreen | 'collections' | 'search' | 'cameras' | 'camera' | 'about' | 'evaluation';
type AuthMode = 'loading' | 'login' | 'setup' | 'unavailable';
type SearchPhase = 'idle' | 'loading' | 'results' | 'empty' | 'error' | 'restricted';
type EmptySearchStatus = Exclude<SearchResponse['result_status'], 'matches'> | 'unindexed';
type SearchReturn = { candidate: Candidate; position: number; scroll: number; listScroll: number };

function capturesInRange(row: Recording, from: string, to: string) {
  if (!from && !to) return true;
  const day = captureDay(row.capture_start);
  return Boolean(day && (!from || day >= from) && (!to || day <= to));
}
const emptySearchCopy: Record<EmptySearchStatus, [string, string]> = {
  unindexed: ['Insufficient indexed footage', 'Search can only review recordings that have been indexed. Choose another recording or try again after processing.'],
  no_strong_match: ['No strong match found', 'The indexed footage produced candidates, but none met the configured relevance check. This does not establish that the item was absent.'],
  no_candidates: ['No indexed candidates for this search', 'No indexed candidates matched this description and these filters. This does not establish that the item was absent.'],
  footage_unavailable: ['Matching footage is unavailable', 'The source recordings for these results are missing or have expired.'],
  insufficient_visual_detail: ['Insufficient visual detail', 'Candidate objects were observed, but pixel resolution, blur, or lighting prevented verifying the requested fine-grained detail or text.'],
  no_reliable_match: ['No reliable match found', 'No indexed observations cleared the calibrated multi-channel verification checks. This does not certify physical absence.'],
};

const outcomeLabels: Record<MatchOutcome, string> = {
  strong_match: 'Strong match',
  possible_match: 'Possible match',
  partial_match: 'Partial match',
  insufficient_visual_detail: 'Insufficient visual detail',
  no_reliable_match: 'No reliable match',
};

interface SessionPayload { user: User | null; setup_required?: boolean }

const adminOnly: Screen[] = ['import', 'processing', 'users', 'camera-settings'];
const managementScreens: Screen[] = ['recordings', ...adminOnly, 'settings', 'account'];

function roleLabel(role: Role): string {
  return role === 'administrator' ? 'Administrator' : 'Investigator';
}

function initialScreen(): Screen {
  const value = window.location.hash.replace(/^#\/?/, '');
  if (echoEnabled && value==='collections') return 'collections';
  if (value.startsWith('camera/')) return 'camera';
  return managementScreens.includes(value as Screen) || value === 'cameras' || value === 'about' || value === 'evaluation'
    ? value as Screen
    : 'search';
}

function cameraFromHash(): string {
  const path = window.location.hash.replace(/^#\/?camera\//, '').split('?')[0];
  try { return decodeURIComponent(path); }
  catch { return ''; }
}

function evidenceFor(candidate: Candidate) {
  return Object.values(candidate.channels ?? {}).flatMap((channel) => channel.evidence ?? []);
}

function formatUtcTimestamp(timestamp: number): string {
  return `${new Date(timestamp).toISOString().slice(0, 19).replace('T', ' ')} UTC`;
}

function formatGapDuration(milliseconds: number): string {
  const seconds = Math.max(0, Math.round(milliseconds / 1000));
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = seconds % 60;
  return minutes ? `about ${minutes}m ${remainingSeconds}s` : `about ${seconds}s`;
}

function LoginScreen({ mode, sessionExpired, onSignedIn }: { mode: Exclude<AuthMode, 'loading'>; sessionExpired: boolean; onSignedIn: (user: User, created?:boolean) => void }) {
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [conflict,setConflict]=useState(false);
  const [visible,setVisible]=useState(false);
  const {theme}=useTheme();
  const setup = mode === 'setup' && !conflict;

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError('');
    try {
      const payload = await requestJSON<SessionPayload>(setup ? '/api/setup/admin' : '/api/login', {
        method: 'POST',
        body: JSON.stringify(setup ? { display_name: name, email, password } : { email, password }),
      });
      if (!payload.user) throw new Error('Your account could not be loaded. Try again or contact an administrator.');
      onSignedIn(payload.user,setup);
    } catch (cause) {
      if(echoEnabled){
        setPassword(''); setVisible(false);
        if(setup && cause instanceof ApiError && cause.status===409){
          setConflict(true);setError('An administrator already exists. Sign in to continue.');
        } else setError(setup?'Setup could not finish. Check your details or refresh to check account status.':
          'Sign-in failed. Check your email and password or try again later.');
      } else setError(cause instanceof Error ? cause.message : 'Sign-in did not complete. Try again.');
    } finally {
      setBusy(false);
    }
  }

  if(echoEnabled)return <Access setup={setup} theme={theme}>
    {sessionExpired && <p role="status">Your session has expired. Sign in again to continue.</p>}
    <form onSubmit={submit}>
      {setup && <label><Glyph name="person"/><input aria-label="Your name" placeholder="Your name" autoComplete="name" maxLength={120} required value={name} onChange={e=>setName(e.target.value)}/></label>}
      <label><Glyph name="mail"/><input aria-label="Email address" placeholder="Email address" type="email" autoComplete="username" maxLength={320} required value={email} onChange={e=>setEmail(e.target.value)}/></label>
      <div className="ea-password"><Glyph name="lock"/><input aria-label="Password" placeholder="Password" type={visible?'text':'password'} autoComplete={setup?'new-password':'current-password'} maxLength={256} minLength={setup?12:undefined} required value={password} onChange={e=>setPassword(e.target.value)}/>
        <PasswordToggle visible={visible} toggle={()=>setVisible(!visible)}/></div>
      {setup && <small>Use at least 12 characters.</small>}
      {error && <p role="alert">{error}</p>}
      <button className="ea-primary" type="submit" disabled={busy}>{busy?'Please wait…':setup?'Create administrator':'Sign in'}</button>
    </form>
  </Access>;
  return (
    <div className="app-shell">
      <header className="topbar"><Brand /></header>
      <main className="page-wrap jt-surveillance jt-admin jt-auth">
        <AdminHeading name={setup ? 'Set up your administrator account' : 'Sign in to JarvisTrace'} label="Account access" description="Access recordings available to your account." />
        <div className="jt-admin-split">
        <section className="jt-admin-panel">
        {sessionExpired && <p role="status" className="notice">Your session has expired. Sign in again to continue.</p>}
        <form className="stack-form" onSubmit={submit}>
          {setup && <label>Your name<input name="name" autoComplete="name" value={name} onChange={(e) => setName(e.target.value)} required /></label>}
          <label>Email address<input name="email" type="email" autoComplete="username" maxLength={320} value={email} onChange={(e) => setEmail(e.target.value)} required /></label>
          <label>Password<input name="password" type="password" maxLength={256} autoComplete={setup ? 'new-password' : 'current-password'} value={password} onChange={(e) => setPassword(e.target.value)} minLength={setup ? 12 : undefined} required /></label>
          {setup && <p className="field-hint">Use at least 12 characters. The administrator can create investigator accounts after setup.</p>}
          {error && <p role="alert" className="notice notice-error">{error}</p>}
          <button className="button button-primary button-wide" disabled={busy} type="submit">{busy ? 'Please wait…' : setup ? 'Create administrator' : 'Sign in'}</button>
        </form>
        </section>
        <aside className="jt-admin-side"><h2>{setup ? 'Workspace setup' : 'Need access?'}</h2>
          <p>{setup ? 'Create the first administrator account to set up cameras and add investigators.' : 'Ask your workspace administrator for an account or help signing in.'}</p>
        </aside>
        </div>
      </main>
    </div>
  );
}

function TopBar({ themeToggle, user, screen, navigate, signOut }: { themeToggle: React.ReactNode; user: User; screen: Screen; navigate: (target: Screen) => void; signOut: () => void }) {
  const admin = user.role === 'administrator';
  const { navigation, rail } = useNavigationRail(screen === 'camera' ? 'cameras' : screen);
  const link = (target: Screen, label: string, active: boolean, icon?: 'search' | 'camera' | 'clock', accessibleName?: string) =>
    <a href={`#/${target}`} aria-label={accessibleName} aria-current={active ? 'page' : undefined} onClick={(event) => { event.preventDefault(); navigate(target); }}>
      {icon && <Icon name={icon} />}{label}
    </a>;
  return (
    <header className="topbar">
      {echoEnabled ? <EchoBrand/> : <Brand />}
      <nav ref={navigation} className="main-nav" aria-label="Main navigation">
        <span ref={rail} className="jt-nav-rail" aria-hidden="true" />
        {echoEnabled ? <>
          {link('search','Search',screen === 'search','search','Search footage')}
          {link('cameras','Cameras',screen === 'camera' || screen === 'cameras','camera')}
          <a href="#/collections" aria-current={screen==='collections'?'page':undefined}
            onClick={e=>{e.preventDefault();navigate('collections');}}><Glyph name="layers"/>Collections</a>
          <a href="#/recordings" aria-label={admin ? 'Manage recordings' : 'Archive'} aria-current={['recordings','import','processing'].includes(screen)?'page':undefined}
            onClick={e=>{e.preventDefault();navigate('recordings');}}><Glyph name="archive"/>Archive</a>
        </> : <>
        {link('cameras', 'Cameras', screen === 'cameras' || screen === 'camera', 'camera')}
        {link('search', 'Search footage', screen === 'search', 'search')}
        {admin && link('recordings', 'Recordings', ['recordings', 'import', 'processing'].includes(screen), 'clock', 'Manage recordings')}
        </>}
      </nav>
      <AccountMenu name={user.display_name} role={roleLabel(user.role)}>
        {link('account', 'Your account', screen === 'account')}
        {echoEnabled && themeToggle}
        {link('settings', 'Settings', screen === 'settings')}
        {link('about', 'About', screen === 'about' || screen === 'evaluation')}
        <button type="button" onClick={signOut}>Sign out</button>
      </AccountMenu>
    </header>
  );
}

function momentLabel(recording:Recording, seconds:number) {
  const start=Date.parse(recording.capture_start ?? '');
  if (!Number.isFinite(start) || !Number.isFinite(seconds)) return 'Capture time unknown';
  const date=new Date(start + seconds*1000);
  return Number.isFinite(date.getTime()) ? displayTimestamp(date.toISOString()) : 'Capture time unknown';
}

function EchoWrap({className,children}:{className:string;children:React.ReactNode}) {
  return echoEnabled ? <div className={className}>{children}</div> : <>{children}</>;
}

function SearchPage({ recent, clearRecent, submitted,
  recordings, recordingsLoading, recordingsError, phase, results, selected, query, setQuery, camera, setCamera, videoId, setVideoId,
  startText, setStartText, endText, setEndText, error, setError, busy, onSearch, onClear, onSelect,
  playerError, clearPlayerError, onPlaybackError, emptyResultStatus, cameras, fromDay, toDay, setDates,
  profile, setProfile, saved, onOpenCamera, onReferenceImageSearch,
}: {
  recent:Recent[]; clearRecent:()=>void; submitted:string;
  recordings: Recording[]; recordingsLoading: boolean; recordingsError: string; phase: SearchPhase; results: Candidate[]; selected: Candidate | null;
  query: string; setQuery: (value: string) => void; camera: string; setCamera: (value: string) => void;
  videoId: string; setVideoId: (value: string) => void; startText: string; setStartText: (value: string) => void;
  endText: string; setEndText: (value: string) => void; error: string; setError: (value: string) => void;
  busy: boolean; onSearch: (event: FormEvent<HTMLFormElement>) => void; onClear: () => void;
  onSelect: (candidate: Candidate) => void; playerError: boolean; clearPlayerError: () => void; onPlaybackError: () => void;
  emptyResultStatus: EmptySearchStatus; cameras: Camera[];
  fromDay: string; toDay: string; setDates: (from: string, to: string) => void;
  profile: string; setProfile: (value: string) => void;
  saved: SearchReturn | null; onOpenCamera: (state: SearchReturn) => void;
  onReferenceImageSearch: (file: File) => void;
}) {
  const cameraIds = useMemo(() => [...new Set([...cameras.map(row => row.camera_id), ...recordings.map(row => row.camera_id), ...(camera ? [camera] : [])])].sort(), [cameras, recordings, camera]);
  const cameraName = (id: string) => cameras.find(row => row.camera_id === id)?.name ?? 'Camera ' + id;
  const recordingById = new Map(recordings.map(row => [row.video_id, row]));
  const coverageGaps = useMemo(() => recordingCoverageGaps(recordings, 'indexed', 5000), [recordings]);
  const filteredRecordings = recordings.filter(row => (!camera || row.camera_id === camera) && capturesInRange(row, fromDay, toDay));
  const [filtersOpen, setFiltersOpen] = useState(Boolean(fromDay || toDay || startText || endText || profile));
  const [labels,setLabels]=useState(false);
  const [highlight,setHighlight]=useState(true);
  const [gapsOpen,setGapsOpen]=useState(false);
  const home=phase==='idle';
  const source=selected && recordingById.get(selected.video_id);
  const bounded = useRef(true);
  const resultList = useRef<HTMLOListElement>(null);
  const restored = useRef(false);
  useLayoutEffect(() => {
    if (restored.current || !saved || saved.candidate !== selected) return;
    restored.current = true;
    window.scrollTo(0, saved.scroll);
    if (resultList.current) {
      resultList.current.scrollTop = saved.listScroll;
      resultList.current.querySelector<HTMLButtonElement>('[aria-pressed="true"]')?.focus({ preventScroll: true });
    }
  }, [saved, selected]);
  const playerRef = useRef<HTMLVideoElement>(null);
  const previewSurface = useRef<HTMLDivElement>(null);
  const [previewTime, setPreviewTime] = useState(0);
  const [previewDuration, setPreviewDuration] = useState(0);
  const [previewPlaying, setPreviewPlaying] = useState(false);
  const [previewNotice, setPreviewNotice] = useState('');
  const previewHeading = useRef<HTMLHeadingElement>(null);
  const openedResult = useRef<Candidate | null>(null);
  useEffect(() => {
    if (!selected || selected === saved?.candidate || selected === openedResult.current) return;
    if (echoEnabled && !openedResult.current && results[0]===selected) {
      openedResult.current=selected;
      return;
    }
    openedResult.current = selected;
    if (window.matchMedia('(max-width: 860px)').matches) {
      previewHeading.current?.focus({ preventScroll: true });
      previewHeading.current?.scrollIntoView({ block: 'start', behavior: 'instant' });
    }
  }, [selected, saved, results]);
  const previewWindow = selected ? localWindow(selected.start_seconds, selected.end_seconds, previewDuration) : undefined;
  const selectedEvidence = selected ? evidenceFor(selected) : [];
  const crop = selectedEvidence.find((item) => item.variant === 'crop' && item.evidence_url)
    ?? selectedEvidence.find((item) => item.evidence_url);

  useEffect(() => {
    const video = playerRef.current;
    if (!selected || !video || !selected.playback_url || playerError) return;
    bounded.current = true;
    setPreviewTime(echoEnabled ? 0 : selected.start_seconds);
    setPreviewDuration(0);
    setPreviewPlaying(false);
    setPreviewNotice(echoEnabled ? 'Loading recorded footage…' : '');
    let cancelPosition: (()=>void) | undefined;
    const seekAndPlay = () => {
      const duration = echoEnabled && source?.duration_seconds ? source.duration_seconds : video.duration;
      setPreviewDuration(Number.isFinite(duration) ? duration : 0);
      const resume = saved?.candidate === selected;
      const matchWindow = localWindow(selected.start_seconds, selected.end_seconds, duration);
      const target = resume ? boundPlaybackTime(saved.position, duration) : matchWindow?.start;
      if (echoEnabled && target !== undefined && matchWindow) {
        cancelPosition=positionPreview(video,target,!resume,setPreviewNotice);
        return;
      }
      if (target !== undefined) video.currentTime = target;
      if (matchWindow && !resume) void video.play().catch(() => undefined);
      if (!matchWindow) setPreviewNotice('The search interval is outside this recording. Surrounding footage remains available.');
    };
    if (video.readyState >= HTMLMediaElement.HAVE_METADATA) seekAndPlay();
    else video.addEventListener('loadedmetadata', seekAndPlay, { once: true });
    return () => { cancelPosition?.(); video.removeEventListener('loadedmetadata', seekAndPlay); };
  }, [selected, playerError, saved]);

  const replay = () => {
    const video = playerRef.current;
    clearPlayerError();
    if (!video || !selected || video.readyState === 0) return;
    const matchWindow = localWindow(selected.start_seconds, selected.end_seconds, echoEnabled ? previewDuration : video.duration);
    if (!matchWindow) return;
    bounded.current = true;
    video.currentTime = matchWindow.start;
    void video.play().catch(() => undefined);
  };

  const gaps = <>
      {echoEnabled && coverageGaps.length>0 && <button type="button" className="echo-gaps" aria-expanded={gapsOpen} onClick={()=>setGapsOpen(!gapsOpen)}>{gapsOpen?'Hide':'Review'} indexed coverage gaps ({coverageGaps.length})</button>}
      {coverageGaps.length > 0 && (!echoEnabled || gapsOpen) && <section className="coverage-gap-panel" role="region" aria-label="Indexed coverage gaps">
        <div className="coverage-gap-heading"><span className="coverage-gap-mark" aria-hidden="true">↗</span><div><h2>Gaps between indexed recordings</h2><p>The indexed portions of available dated recordings leave these intervals uncovered.</p></div></div>
        <ul>{coverageGaps.map((gap) => <li key={`${gap.cameraId}-${gap.startsAt}`}><strong>{cameraName(gap.cameraId)}</strong><span>{formatUtcTimestamp(gap.startsAt)} – {formatUtcTimestamp(gap.endsAt)}</span><small>{formatGapDuration(gap.endsAt - gap.startsAt)}</small></li>)}</ul>
        <p className="coverage-gap-note">Times are UTC. Indexed gaps describe search coverage. Segment timestamps do not confirm continuous capture.</p>
      </section>}

  </>;

  return (
    <main className="page-wrap search-page" data-view={echoEnabled ? (home?'home':'results') : undefined}>
      {echoEnabled && home && <EchoBrand hero/>}
      <div className={echoEnabled ? 'jt-sr-only':'page-heading search-heading'}>
        <div><p className="eyebrow">Visual search</p><h1>Find a missing object.</h1><p className="search-description">Describe an object and review possible matches in recorded footage.</p></div>
      </div>

      <form className="search-form" onSubmit={onSearch}>
        <div className="query-row">
          <label className="query-field">
            <span className="jt-sr-only">Describe what you are looking for</span>
            <Icon name="search" />
            <input value={query} onChange={(e) => { setQuery(e.target.value); setError(''); }} placeholder={echoEnabled?'Describe an object…':'For example, a dark backpack beside a bench'} required maxLength={1000} />
          </label>
          <EchoWrap className="echo-filter">{echoEnabled && <><Icon name="camera"/><span>Camera</span><Glyph name="arrow"/></>}
            <select aria-label="Camera" value={camera} onChange={(e) => { setCamera(e.target.value); setVideoId(''); }}><option value="">All cameras</option>{cameraIds.map((id) => <option key={id} value={id}>{cameraName(id)}</option>)}</select></EchoWrap>
          <EchoWrap className="echo-filter">{echoEnabled && <><Glyph name="archive"/><span>Recording</span><Glyph name="arrow"/></>}
            <select aria-label="Recording" value={videoId} onChange={(e) => setVideoId(e.target.value)}><option value="">All recordings</option>{filteredRecordings.map((row) => <option key={row.video_id} value={row.video_id}>{recordingLabel(row)}</option>)}</select></EchoWrap>
          <button className="button button-primary search-button" type="submit" disabled={!echoEnabled && busy} aria-label={echoEnabled?'Search footage':undefined}>{echoEnabled ? (home ? <><span>Enter</span> <Glyph name="enter"/></> : 'Search') : (busy ? 'Searching…' : 'Search footage')}</button>
        </div>
          {echoEnabled && !home && <button type="button" className="echo-reset" aria-label="New search" onClick={onClear}><Glyph name="close"/></button>}
        {!echoEnabled && <div className="search-suggestions" aria-label="Example searches">
          {['Black backpack', 'Water bottle', 'Bag beside a chair'].map(example => <button key={example} type="button" className="text-button"
            onClick={() => { setQuery(example); setError(''); }}>{example}</button>)}
        </div>}
        <details className="search-options" open={filtersOpen} onToggle={event => setFiltersOpen(event.currentTarget.open)}>
          <summary>{echoEnabled && <><Glyph name="date"/><span>Date range</span><b>{fromDay || toDay ? 'Custom dates':'All dates'}</b><Glyph name="arrow"/></>}<span className={echoEnabled?'echo-more':''}>Dates, clip time and search profile</span></summary>
          <div className="filters-row">
            <label>Capture date from<input type="date" value={fromDay} onChange={event => setDates(event.target.value, toDay)} /></label>
            <label>Capture date to<input type="date" value={toDay} onChange={event => setDates(fromDay, event.target.value)} /></label>
          </div>
          {(fromDay || toDay) && <p className="search-filter-note">Dates use local capture time. Choose a recording from the filtered list to search these dates.</p>}
          <p className="search-filter-note">Clip times start at 00:00 within each recording.</p>
          <div className="filters-row">
            <label>From (MM:SS)<input aria-label="From time" inputMode="numeric" placeholder="00:00" value={startText} onChange={(e) => setStartText(e.target.value)} /></label>
            <label>To (MM:SS)<input aria-label="To time" inputMode="numeric" placeholder="Any time" value={endText} onChange={(e) => setEndText(e.target.value)} /></label>
          </div>
          <label>Evidence source<select name="semanticProfile" value={profile} onChange={event => setProfile(event.target.value)}>
            <option value="">Workspace default</option>
            <option value="fine-grained">Fine-grained hybrid · attributes, OCR, spatial &amp; VLM</option>
            <option value="frame">Offline index · full frames</option>
            <option value="object">Offline index · object crops</option>
            <option value="context">Offline index · context crops</option>
            <option value="frame,object,context">Offline index · combined</option>
            <option value="frame,object,context,track">Offline index · combined with tracks</option>
          </select></label>
          <label>Reference object photo (optional visual hypothesis search)
            <input type="file" aria-label="Reference object photo" accept="image/png,image/jpeg,image/webp" disabled={busy}
              onChange={(event) => {
                const file = event.currentTarget.files?.[0];
                if (file) onReferenceImageSearch(file);
                event.currentTarget.value = '';
              }} />
          </label>
        </details>
      </form>

      {echoEnabled && home && <Suggestions recent={recent} clear={clearRecent} choose={value=>{setQuery(value);setError('');}}/>}
      {echoEnabled && !home && submitted && submitted!==query.trim() && <p className="echo-applied">Submitted search · {submitted}</p>}
      {!echoEnabled && gaps}
      {error && (phase === 'restricted' ? <Feedback kind="restricted" title="Search access restricted">{error}</Feedback>
        : <Feedback kind="error">{error}</Feedback>)}
      {phase === 'loading' && <Feedback kind="loading">Searching indexed recordings…</Feedback>}
      {phase === 'idle' && recordingsLoading && <Feedback kind="loading">Checking available recordings…</Feedback>}
      {phase === 'idle' && !recordingsLoading && recordingsError && <Feedback kind="error">{recordingsError}</Feedback>}
      {phase === 'idle' && !recordingsLoading && !recordingsError && (recordings.length === 0
        ? <Feedback kind="empty" title="No recordings available">There are no recordings in the catalogue your account can access.</Feedback>
        : recordings.some((recording) => recording.indexed)
          ? echoEnabled ? null : <Feedback kind="empty" title="Start with what you remember">Try “a person carrying a blue case”. Add a camera or time range if you know it.</Feedback>
          : <Feedback kind="empty" title="No indexed recordings available">Search looks for matches in indexed footage your account can access.</Feedback>)}
      {phase === 'empty' && <Feedback kind="empty" title={emptySearchCopy[emptyResultStatus][0]} action={<button type="button" className="button button-secondary" onClick={onClear}>Clear filters</button>}>{emptySearchCopy[emptyResultStatus][1]}</Feedback>}
      {phase === 'results' && <section className="results-layout" aria-label="Search results and playback">
        <div className="results-column">
          <div className="section-heading"><div><h2>Possible matches</h2></div><span className="result-count">{results.length} candidate{results.length === 1 ? '' : 's'}</span></div>
          <ol className="result-list" ref={resultList}>
            {results.map((candidate, index) => {
              const samples = evidenceFor(candidate);
              const evidence = samples.find(item => item.evidence_url && item.variant !== 'crop')
                ?? samples.find(item => item.evidence_url);
              const recording = recordingById.get(candidate.video_id);
              const active = selected === candidate;
              return <li key={`${candidate.video_id}-${candidate.start_seconds}-${index}`}>
                <article className={`result-card${active ? ' result-card-selected' : ''}`}>
                  <button className="result-select" onClick={() => onSelect(candidate)} aria-label={`${cameraName(candidate.camera_id)} from ${formatTime(candidate.start_seconds)} to ${formatTime(candidate.end_seconds)}, select possible match`} aria-pressed={active}>
                    {evidence?.evidence_url ? <img className="result-thumb" src={evidence.evidence_url} alt="" loading="lazy" /> : <span className="result-thumb result-thumb-placeholder" aria-hidden="true"><Icon name="camera" /></span>}
                    <span className="result-copy"><strong>{echoEnabled && <em>#{index+1}</em>}{cameraName(candidate.camera_id)}</strong><span>{formatTime(candidate.start_seconds)} – {formatTime(candidate.end_seconds)}{candidate.match_outcome ? ` · ${outcomeLabels[candidate.match_outcome]}` : ''}</span><small>{recording ? (echoEnabled ? momentLabel(recording,candidate.start_seconds) : recordingLabel(recording)) : "Capture time unknown"}</small>{echoEnabled && <small>Relevance rank {index+1}</small>}</span>
                    <span className="result-open" aria-hidden="true">↗</span>
                  </button>
                </article>
              </li>;
            })}
          </ol>
        </div>

        <section className="player-column" aria-label="Selected footage" role="region">
          {selected ? <>
            <div className="player-heading"><div><h2 ref={previewHeading} tabIndex={-1}>{cameraName(selected.camera_id)}</h2>{recordingById.get(selected.video_id) && <p className="search-filter-note">{echoEnabled && source ? momentLabel(source,selected.start_seconds) : recordingLabel(recordingById.get(selected.video_id)!)}</p>}</div><span className="clip-range">{formatTime(selected.start_seconds)} <span>to</span> {formatTime(selected.end_seconds)} <span>in recording</span></span></div>
            {selected.playback_url && !playerError ? <div className="jt-search-preview" ref={previewSurface}><EchoWrap className="echo-frame"><video
              key={selected.playback_url + ':' + selected.start_seconds + ':' + selected.end_seconds}
              ref={playerRef}
              className="recording-player"
              src={selected.playback_url}
              playsInline
              preload={echoEnabled?'auto':'metadata'}
              aria-label={`Recording from camera ${selected.camera_id}`}
              onError={onPlaybackError}
              onPlay={() => setPreviewPlaying(true)} onPause={() => setPreviewPlaying(false)}
              onEnded={() => setPreviewPlaying(false)}
              onSeeked={event => setPreviewTime(event.currentTarget.currentTime)}
              onTimeUpdate={(event) => {
                const video = event.currentTarget;
                setPreviewTime(video.currentTime);
                if (bounded.current && previewWindow && video.currentTime >= previewWindow.end && !video.paused) {
                  video.pause();
                  video.currentTime = previewWindow.end;
                }
              }}
            />
              {echoEnabled && source?.media_id && source.camera_id===selected.camera_id && source.playback_url===selected.playback_url &&
                <PreviewLabels loading={Boolean(previewNotice)} enabled={labels || highlight} query={labels ? "" : submitted} key={JSON.stringify([submitted,labels,source.media_id,selected.source_sha256])+selected.playback_url+':'+selected.start_seconds+':'+selected.end_seconds} player={playerRef} recording={source} candidate={selected}/>}
              </EchoWrap>
              <div className="jt-transport jt-preview-transport">
                <button type="button" aria-label="Previous result boundary" disabled={!previewWindow}
                  onClick={() => { if (playerRef.current && previewWindow) playerRef.current.currentTime = previewWindow.start; }}>‹</button>
                <button type="button" onClick={() => {
                  const video = playerRef.current;
                  if (!video) return;
                  if (video.paused) {
                    if (bounded.current && previewWindow && video.currentTime >= previewWindow.end) video.currentTime = previewWindow.start;
                    void video.play().then(() => setPreviewNotice(''), () => setPreviewNotice('Playback could not start.'));
                  } else video.pause();
                }}>{previewPlaying ? 'Pause' : 'Play'}</button>
                <button type="button" aria-label="Next result boundary" disabled={!previewWindow}
                  onClick={() => { if (playerRef.current && previewWindow) playerRef.current.currentTime = previewWindow.end; }}>›</button>
                <span className="jt-time-readout">{formatTime(previewTime)} <small>/ {formatTime(previewDuration)}</small></span>
                <input type="range" aria-label="Seek preview" aria-valuetext={formatTime(previewTime)} min={0}
                  max={previewDuration} step="any" disabled={!previewDuration} value={Math.min(previewTime, previewDuration)}
                  onChange={event => {
                    const video = playerRef.current;
                    if (video) {
                      bounded.current = false;
                      video.currentTime = Number(event.target.value);
                      setPreviewTime(video.currentTime);
                    }
                  }} />
                <button type="button" onClick={async () => {
                  try {
                    if (document.fullscreenElement === previewSurface.current) await document.exitFullscreen();
                    else if (previewSurface.current?.requestFullscreen) await previewSurface.current.requestFullscreen();
                    else setPreviewNotice('Fullscreen is unavailable in this browser.');
                  } catch { setPreviewNotice('Fullscreen could not open.'); }
                }}>Fullscreen preview</button>
              </div>
              {previewNotice && <p className="jt-transport-message" role="status">{previewNotice}</p>}
            </div> : <div className="player-unavailable" role="status"><span aria-hidden="true">▣</span><strong>Playback unavailable</strong><p>The candidate is still selected. Check that this recording is available, then try again.</p><button className="button button-secondary" onClick={replay}>Try again</button></div>}
            {echoEnabled && <Samples times={selectedEvidence.flatMap(item=>item.timestamp_seconds===undefined?[]:[item.timestamp_seconds])}
              duration={previewDuration} position={previewTime} seek={time=>{if(playerRef.current){bounded.current=false;playerRef.current.currentTime=time;}}}/>}
            <div className="player-actions">{echoEnabled && source?.media_id && source.camera_id===selected.camera_id && source.playback_url===selected.playback_url && selected.playback_url && !playerError &&
              <><SaveClip key={JSON.stringify([source.media_id,selected.start_seconds,selected.end_seconds])} source={source} start={selected.start_seconds} end={selected.end_seconds}/>
              <button type="button" className="button button-secondary" aria-pressed={highlight && !labels}
                onClick={()=>{setLabels(false);setHighlight(labels || !highlight);}}>{highlight && !labels?'Hide':'Show'} object box</button>
              <button type="button" className="button button-secondary" aria-pressed={labels} onClick={()=>setLabels(!labels)}>{labels?'Hide':'Show'} recorded labels</button></>}<button className="button button-secondary" onClick={replay} disabled={!selected.playback_url}><span aria-hidden="true">↻</span> Replay this clip</button><button className="text-button" onClick={() => { const video = playerRef.current; if (video) { bounded.current = false; void video.play().catch(() => undefined); } }}>Play surrounding footage</button>
              <button className="button button-secondary" disabled={!selected.playback_url} onClick={() => {
                const video = playerRef.current;
                onOpenCamera({ candidate: selected, position: video && video.readyState > 1 && !video.seeking ? video.currentTime : selected.start_seconds,
                  scroll: window.scrollY, listScroll: resultList.current?.scrollTop ?? 0 });
              }}>Open camera workspace</button>
            </div>
            <div className="object-preview">
              {crop?.evidence_url ? <img src={crop.evidence_url} alt={crop.variant === "crop" ? "Object preview from the selected clip" : "Frame preview from the selected clip"} loading="lazy" /> : <div className="object-placeholder" aria-hidden="true">Frame evidence</div>}
              <div><p className="eyebrow">VISUAL EVIDENCE</p><h3>{crop?.variant === "crop" ? "Object preview" : "Frame evidence"}</h3><p>{crop?.timestamp_seconds === undefined ? "Review the recording for supporting footage." : "Sampled at " + formatTime(crop.timestamp_seconds) + " within the recording."}</p></div>
              {echoEnabled && <><div><small>Camera</small><strong>{cameraName(selected.camera_id)}</strong></div>
              <div><small>In recording</small><strong>{formatTime(selected.start_seconds)} – {formatTime(selected.end_seconds)}</strong></div>
              <div><small>Relevance</small><strong>Rank {results.indexOf(selected)+1}</strong></div></>}
            </div>
            <details className="evidence-details"><summary>Recording and match details</summary>{recordingById.get(selected.video_id)?.filename && <p>{recordingById.get(selected.video_id)?.filename}</p>}{selected.match_outcome && <p><strong>Outcome:</strong> {outcomeLabels[selected.match_outcome]}{selected.quality_tier ? ` · Visual quality: ${selected.quality_tier}` : ''}</p>}{selected.evidence_hits && selected.evidence_hits.length > 0 && <p><strong>Corroborated evidence:</strong> {selected.evidence_hits.join(', ')}</p>}<ul>{selectedEvidence.map((item, index) => <li key={`${item.frame_index ?? item.timestamp_seconds}-${index}`}><strong>{item.variant === 'crop' ? 'Detector crop' : item.description ? 'Reviewed description' : 'Full-frame sample'}</strong><span>{item.timestamp_seconds !== undefined ? ` · ${formatTime(item.timestamp_seconds)}` : ''}</span>{item.description && <p>{item.description}</p>}</li>)}</ul></details>
          </> : <div className="player-empty"><div className="player-placeholder-mark" aria-hidden="true">▶</div><p>Select a possible match to review its original recording.</p></div>}
        </section>
        <p className="ranking-note">Possible matches are ranked suggestions. A search result does not establish a recorded detection.</p>
      </section>}
      {echoEnabled && gaps}
      <p className="page-footnote">A result helps you review a recording. It does not identify a person or establish what happened.</p>
    </main>
  );
}

function AboutPage({ onEvaluate }: { onEvaluate: () => void }) {
  return <main className="page-wrap narrow-page about-page">
    <p className="eyebrow">ABOUT THE SYSTEM</p><h1>About JarvisTrace</h1>
    <p className="intro-copy">JarvisTrace helps an investigator find moments in recorded CCTV footage by describing an item or scene in everyday language.</p>
    <section className="about-steps" aria-label="How to use JarvisTrace">
      <article><span>01</span><div><h2>Describe what you remember</h2><p>Write a simple description such as “a dark backpack beside a bench”.</p></div></article>
      <article><span>02</span><div><h2>Choose a possible clip</h2><p>Review the camera, recording, time range, and visual evidence for each ranked candidate.</p></div></article>
      <article><span>03</span><div><h2>Check the original footage</h2><p>Play the recording around the suggested time. A visual match is a lead for review, not a conclusion.</p></div></article>
    </section>
    <section className="about-callout"><span className="callout-icon" aria-hidden="true">i</span><div><h2>What a search result means</h2><p>The system ranks possible matches from indexed samples. It can return a candidate for an item that is not present, and it may miss an item. Results do not identify people or establish actions.</p></div></section>
    <div className="about-links"><a className="button button-primary" href="#/search">Back to search</a><a className="text-button" href="#/evaluation" onClick={(e) => { e.preventDefault(); onEvaluate(); }}>Research evaluation <span aria-hidden="true">→</span></a></div>
    <p className="about-footer">Group 8 · Final year project</p>
  </main>;
}

function EvaluationPage({ data, onBack }: { data: EvaluationSummary | null; onBack: () => void }) {
  return <main className="page-wrap narrow-page evaluation-page">
    <button className="back-link" onClick={onBack}><span aria-hidden="true">←</span> Back to About</button>
    <p className="eyebrow">PROJECT VALIDATION</p><h1>Research evaluation</h1>
    <p className="intro-copy">{data ? `${data.title} · ${data.clips} recorded clips from ${data.cameras} camera${data.cameras === 1 ? '' : 's'}` : 'Loading the latest reviewed results…'}</p>
    {data && <>
      <div className="table-scroll"><table className="evaluation-table"><thead><tr><th scope="col">Measure</th><th scope="col">Full frames</th><th scope="col">Frames + crops</th></tr></thead><tbody>
        <tr><th scope="row">Relevant clip ranked first</th><td>{data.full_frames.hit_at_1}</td><td>{data.frames_and_crops.hit_at_1}</td></tr>
        <tr><th scope="row">Precision in the top five</th><td>{data.full_frames.precision_at_5}</td><td>{data.frames_and_crops.precision_at_5}</td></tr>
        <tr><th scope="row">Absent-item searches that returned candidates</th><td colSpan={2}>{data.absent_item_queries_returning_candidates}</td></tr>
      </tbody></table></div>
      <p className="evaluation-scope">{data.positives} positive queries and {data.negatives} confirmed absent-item queries. {data.unresolved} unresolved query was excluded.</p>
      <section className="evaluation-meaning"><p className="eyebrow">HOW TO READ THIS</p><h2>Object crops improved these rankings</h2><p>The sample is small and comes from a single camera. Searches for absent items still returned possible matches. This result does not establish general accuracy.</p><div className="evaluation-meta"><span>{data.clips} clips reviewed</span><span>{data.cameras} camera</span><span>{data.positives + data.negatives} scored queries</span></div></section>
      <a className="report-link" href="/research-evaluation-report">Read the full results <span aria-hidden="true">↗</span></a>
      <p className="fine-print">{data.warning}</p>
    </>}
  </main>;
}

function CropSearchSetting() {
  const [enabled, setEnabled] = useState<boolean | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    requestJSON<{ crop_search_enabled: boolean }>('/api/admin/search-settings')
      .then(value => { if (active) setEnabled(value.crop_search_enabled); })
      .catch(() => { if (active) setError('Could not load the crop search setting.'); });
    return () => { active = false; };
  }, []);
  async function save(value: boolean) {
    setSaving(true);
    setError('');
    try {
      const result = await requestJSON<{ crop_search_enabled: boolean }>('/api/admin/search-settings', {
        method: 'PUT', body: JSON.stringify({ crop_search_enabled: value }),
      });
      setEnabled(result.crop_search_enabled);
    } catch {
      setError('Could not save the crop search setting.');
    } finally {
      setSaving(false);
    }
  }
  return <section aria-label="Search settings">
    <label><input type="checkbox" checked={enabled === true} disabled={saving || enabled === null}
      onChange={event => void save(event.target.checked)} /> Use crop search when footage has compatible crop evidence</label>
    {error && <p role="alert">{error}</p>}
  </section>;
}

function App() {
  const { theme, toggle } = useTheme();
  const [recent,setRecent] = useState<Recent[]>([]);
  const [submitted,setSubmitted] = useState('');
  function remember(text:string) {
    if (!echoEnabled) return;
    setSubmitted(text);
    const when=Date.now();
    setRecent(items=>[{text,when},...items.filter(item=>item.text!==text)].slice(0,5));
  }
  const [zone, setZone] = useState(displayZone);
  const [sessionExpired, setSessionExpired] = useState(false);
  const [onboarding,setOnboarding]=useState(false);
  function enter(next:User,created=false){
    let resume=false;
    if(echoEnabled && next.role==='administrator'){
      try{
        if(created)sessionStorage.setItem('jt.setup',next.id);
        resume=sessionStorage.getItem('jt.setup')===next.id && initialScreen()==='camera-settings';
      }catch{ /* Setup still works without browser storage. */ }
      if(created)navigate('camera-settings');
    }
    setOnboarding(echoEnabled && (created || resume));
    setUser(next);
  }
  const [authMode, setAuthMode] = useState<AuthMode>('loading');
  const [user, setUser] = useState<User | null>(null);
  const [screen, setScreen] = useState<Screen>(initialScreen);
  const [cameraRouteId, setCameraRouteId] = useState(cameraFromHash);
  const [directoryQuery, setDirectoryQuery] = useState('');
  const [directorySite, setDirectorySite] = useState('');
  const [cameraOrigin, setCameraOrigin] = useState<{ id: string; rect: DOMRect } | null>(null);
  const echoArchive = echoEnabled && screen === 'recordings';
  const surveillance = useSurveillanceCatalog(Boolean(user) && (screen === 'camera' || screen === 'cameras' || echoArchive));
  // A revocation can reach the camera catalogue before the recording list.
  const archiveRows = useMemo(() => {
    if (!echoArchive || surveillance.cameraError || surveillance.recordingError) return [];
    const allowed = new Set(surveillance.cameras.map(camera => camera.camera_id));
    return surveillance.recordings.filter(row => allowed.has(row.camera_id));
  }, [echoArchive, surveillance.cameras, surveillance.recordings, surveillance.cameraError, surveillance.recordingError]);
  const [recordings, setRecordings] = useState<Recording[]>([]);
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [users, setUsers] = useState<User[]>([]);
  const [listLoading, setListLoading] = useState(false);
  const [catalogueError,setCatalogueError]=useState('');
  const [catalogueLoading,setCatalogueLoading]=useState(false);
  const [listError, setListError] = useState('');
  const [query, setQuery] = useState(''); const [camera, setCamera] = useState(''); const [videoId, setVideoId] = useState('');
  const [startText, setStartText] = useState(''); const [endText, setEndText] = useState('');
  const [fromDay, setFromDay] = useState(''); const [toDay, setToDay] = useState('');
  const [profile, setProfile] = useState('');
  const [savedSearch, setSavedSearch] = useState<SearchReturn | null>(null);
  const cameraPosition = useRef<number | null>(null);
  const onCameraPosition = useCallback((seconds: number) => { cameraPosition.current = seconds; }, []);
  const getCameraPosition = useCallback(() => cameraPosition.current, []);
  const [phase, setPhase] = useState<SearchPhase>('idle'); const [results, setResults] = useState<Candidate[]>([]); const [selected, setSelected] = useState<Candidate | null>(null);
  const [emptyResultStatus, setEmptyResultStatus] = useState<EmptySearchStatus>('no_candidates');
  const [formError, setFormError] = useState(''); const [searchBusy, setSearchBusy] = useState(false);
  const [playerError, setPlayerError] = useState(false); const [importMessage, setImportMessage] = useState('');
  const [evaluation, setEvaluation] = useState<EvaluationSummary | null>(null);
  const requestId = useRef<AbortController | null>(null);

  useEffect(() => {
    let active = true;
    requestJSON<SessionPayload>('/api/session').then((payload) => {
      if (!active) return;
      if (payload.user) { enter(payload.user); setAuthMode('loading'); }
      else setAuthMode(payload.setup_required ? 'setup' : 'login');
    }).catch((cause: unknown) => {
      if (!active) return;
      setAuthMode(echoEnabled?'unavailable':cause instanceof ApiError && cause.status === 404 ? 'setup' : 'login');
    });
    return () => { active = false; };
  }, []);

  const navigate = useCallback((target: Screen) => {
    setScreen(target); setListError('');
    window.history.replaceState(null, '', `#/${target}`);
    if (target !== 'search') { requestId.current?.abort(); setSearchBusy(false); if(echoEnabled) setPhase(p=>p==='loading'?'idle':p); }
  }, []);

  useEffect(() => {
    const onHash = () => {
      if(echoEnabled && initialScreen()!=='search' && requestId.current){ requestId.current.abort(); setSearchBusy(false); setPhase(p=>p==='loading'?'idle':p); }
      setCameraRouteId(cameraFromHash());
      setScreen(initialScreen());
    };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  const refreshRecordings = useCallback(async () => {
    const payload = await requestJSON<{ recordings: Recording[] }>('/api/recordings');
    setRecordings(payload.recordings);setCatalogueError('');
  }, []);

  useEffect(() => {
    if (!user) return;
    let active = true;
    // An initial catalogue response must not clear an administration denial.
    const loading=echoEnabled?setCatalogueLoading:setListLoading;
    const failure=echoEnabled?setCatalogueError:setListError;
    loading(true); failure('');
    requestJSON<{ recordings: Recording[] }>('/api/recordings')
      .then(payload=>{if(active)setRecordings(payload.recordings);})
      .catch(cause=>{if(active)failure(cause instanceof Error?cause.message:'Recordings could not be loaded.');})
      .finally(()=>{if(active)loading(false);});
    requestJSON<{ cameras: Camera[] }>('/api/cameras').then((payload) => { if (active) setCameras(payload.cameras); }).catch(() => undefined);
    return () => { active = false; };
  }, [user?.id]);

  useEffect(() => {
    if (user?.role !== 'administrator' || screen !== 'processing') return;
    let active = true;
    const refresh = () => requestJSON<{ jobs: Job[] }>('/api/jobs').then((payload) => { if (active) { setJobs(payload.jobs); setListError(''); } }).catch((cause) => { if (active) setListError(cause instanceof Error ? cause.message : 'Processing queue is unavailable.'); });
    setListLoading(true); void refresh().finally(() => { if (active) setListLoading(false); });
    const timer = window.setInterval(() => { void refresh(); }, 5000);
    return () => { active = false; window.clearInterval(timer); };
  }, [user?.id, screen]);

  useEffect(() => {
    if (user?.role !== 'administrator' || screen !== 'users') return;
    let active = true;
    setListLoading(true); setListError('');
    requestJSON<{ users: User[] }>('/api/users').then((payload) => { if (active) setUsers(payload.users); }).catch((cause) => { if (active) setListError(cause instanceof Error ? cause.message : 'Users could not be loaded.'); }).finally(() => { if (active) setListLoading(false); });
    return () => { active = false; };
  }, [user?.id, screen]);

  useEffect(() => {
    if (!user || screen !== 'evaluation') return;
    let active = true;
    requestJSON<EvaluationSummary>('/api/research-evaluation').then((payload) => { if (active) setEvaluation(payload); }).catch(() => { if (active) setEvaluation(null); });
    return () => { active = false; };
  }, [user?.id, screen]);

  async function submitSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setFormError('');
    const cleanQuery = query.trim();
    if (!cleanQuery) { setFormError('Enter an item or scene description.'); return; }
    const start = parseTime(startText); const end = parseTime(endText);
    if (Number.isNaN(start) || Number.isNaN(end)) { setFormError('Enter time as MM:SS, for example 01:24.'); return; }
    if (start !== undefined && end !== undefined && end <= start) { setFormError('End time must be after the start time.'); return; }
    if (echoEnabled && profile==='fine-grained' && (startText || endText)) {
      setFormError('Clip times are unavailable for fine-grained search. Clear the times or choose another evidence source.'); return;
    }
    if (fromDay && toDay && fromDay > toDay) { setFormError('The last capture date must be on or after the first.'); return; }
    if ((fromDay || toDay) && !recordings.some(row => row.video_id === videoId && (!camera || row.camera_id === camera) && capturesInRange(row, fromDay, toDay))) {
      setFormError('Choose a recording within the capture dates before searching.'); return;
    }
    requestId.current?.abort();
    setSavedSearch(null);
    const controller = new AbortController(); requestId.current = controller;
    setSearchBusy(true); setPhase('loading'); setResults([]); setSelected(null); setPlayerError(false);
    remember(cleanQuery);
    const body: Record<string, string | number | string[]> = { query: cleanQuery, mode: 'hybrid', limit: 10 };
    if (profile) body.semantic_sources = profile.split(',');
    if (camera) body.camera_id = camera;
    if (videoId) body.video_id = videoId;
    if (start !== undefined) body.start_seconds = start;
    if (end !== undefined) body.end_seconds = end;
    try {
      if (profile === 'fine-grained') {
        const fgBody: Record<string, string | number | boolean> = { query: cleanQuery, limit: 10, use_reranker: true };
        if (camera) fgBody.camera_id = camera;
        if (videoId) fgBody.video_id = videoId;
        const payload = await requestJSON<FineGrainedSearchResponse>('/api/search/fine-grained', {
          method: 'POST', body: JSON.stringify(fgBody), signal: controller.signal,
        });
        if (controller.signal.aborted || requestId.current !== controller) return;
        const mapped: Candidate[] = payload.accepted_results.map((item) => {
          const rec = recordings.find((row) => row.video_id === item.video_id);
          const startS = item.start_seconds ?? item.timestamp_s ?? item.best_timestamp_s ?? 0;
          const endS = item.end_seconds ?? Math.min(rec?.duration_seconds ?? startS + 4, startS + 4);
          return {
            video_id: item.video_id,
            camera_id: item.camera_id,
            source_sha256: item.source_sha256,
            start_seconds: startS,
            end_seconds: endS,
            rrf_score: item.composite_score,
            playback_url: rec?.playback_url ?? null,
            playback_status: rec?.playback_status,
            match_outcome: item.match_outcome,
            evidence_hits: item.evidence_hits,
            contradictions: item.contradictions,
            bbox_xyxy: item.bbox_xyxy,
            quality_tier: item.quality?.quality_tier,
          };
        });
        setResults(mapped);
        if (echoEnabled) setSelected(mapped[0] ?? null);
        setEmptyResultStatus(
          payload.overall_outcome === 'insufficient_visual_detail'
            ? 'insufficient_visual_detail'
            : 'no_reliable_match',
        );
        setPhase(mapped.length ? 'results' : 'empty');
        return;
      }
      const payload = await requestJSON<SearchResponse>('/api/search', { method: 'POST', body: JSON.stringify(body), signal: controller.signal });
      if (controller.signal.aborted || requestId.current !== controller) return;
      setResults(payload.results);
      if (echoEnabled) setSelected(payload.results[0] ?? null);
      const scope = recordings.filter(row => (!camera || row.camera_id === camera) && (!videoId || row.video_id === videoId));
      const hasNoIndex = !profile && !(echoEnabled ? catalogueError || catalogueLoading : listError || listLoading) && scope.length > 0 && scope.every(row => row.indexed === false);
      const status = payload.result_status === 'matches' ? 'no_candidates' : payload.result_status;
      setEmptyResultStatus(status === 'no_candidates' && hasNoIndex ? 'unindexed' : status);
      setPhase(payload.results.length ? 'results' : 'empty');
    } catch (cause) {
      if (controller.signal.aborted || requestId.current !== controller) return;
      if (cause instanceof ApiError && (cause.status === 401 || cause.status === 403)) {
        setPhase('restricted');
        setFormError('Sign in with access to the selected camera or choose another camera.');
        return;
      }
      setPhase('error');
      setFormError(`Search did not complete. ${cause instanceof Error ? cause.message : 'Search service unavailable. Try again.'}`);
    } finally {
      if (requestId.current === controller) setSearchBusy(false);
    }
  }

  async function submitReferenceImageSearch(file: File) {
    if (echoEnabled && (startText || endText || ((fromDay || toDay) && !videoId))) {
      setFormError('For a photo search, select a recording for any date filter and clear clip times.'); return;
    }
    setFormError('');
    requestId.current?.abort();
    setSavedSearch(null);
    const controller = new AbortController(); requestId.current = controller;
    setSearchBusy(true); setPhase('loading'); setResults([]); setSelected(null); setPlayerError(false);
    if (echoEnabled) setSubmitted('Reference photo');
    const form = new FormData();
    form.append('image', file);
    if (camera) form.append('camera_id', camera);
    if (videoId) form.append('video_id', videoId);
    form.append('limit', '10');
    try {
      const payload = await requestJSON<FineGrainedSearchResponse>('/api/search/reference-image', {
        method: 'POST', body: form, signal: controller.signal,
      });
      if (controller.signal.aborted || requestId.current !== controller) return;
      const mapped: Candidate[] = payload.accepted_results.map((item) => {
        const rec = recordings.find((row) => row.video_id === item.video_id);
        const startS = item.start_seconds ?? item.timestamp_s ?? 0;
        const endS = item.end_seconds ?? Math.min(rec?.duration_seconds ?? startS + 4, startS + 4);
        return {
          video_id: item.video_id,
          camera_id: item.camera_id,
          source_sha256: item.source_sha256,
          start_seconds: startS,
          end_seconds: endS,
          rrf_score: item.composite_score,
          playback_url: rec?.playback_url ?? null,
          playback_status: rec?.playback_status,
          match_outcome: item.match_outcome,
          evidence_hits: item.evidence_hits ?? ['reference_image_visual_hypothesis'],
          bbox_xyxy: item.bbox_xyxy,
          quality_tier: item.quality?.quality_tier,
        };
      });
      setResults(mapped);
      if (echoEnabled) setSelected(mapped[0] ?? null);
      setEmptyResultStatus('no_reliable_match');
      setPhase(mapped.length ? 'results' : 'empty');
    } catch (cause) {
      if (controller.signal.aborted || requestId.current !== controller) return;
      if (cause instanceof ApiError && (cause.status === 401 || cause.status === 403)) {
        setPhase('restricted');
        setFormError('Sign in with access to the selected camera or choose another camera.');
        return;
      }
      setPhase('error');
      setFormError(`Reference search did not complete. ${cause instanceof Error ? cause.message : 'Service unavailable.'}`);
    } finally {
      if (requestId.current === controller) setSearchBusy(false);
    }
  }

  const clearSearch = useCallback(() => {
    requestId.current?.abort(); setQuery(''); setCamera(''); setVideoId(''); setStartText(''); setEndText('');
    setFromDay(''); setToDay(''); setProfile(''); setSavedSearch(null);
    setFormError(''); setPhase('idle'); setResults([]); setSelected(null); setEmptyResultStatus('no_candidates'); setSearchBusy(false); setPlayerError(false);
  }, []);

  useEffect(() => {
    if (!user) return;
    function expire() {
      setRecent([]); setSubmitted(''); setUser(null); setAuthMode('login'); setSessionExpired(true);
      setRecordings([]); setCameras([]); setJobs([]); setUsers([]); setImportMessage('');
      clearSearch();
    }
    window.addEventListener(SESSION_EXPIRED, expire);
    return () => window.removeEventListener(SESSION_EXPIRED, expire);
  }, [user, clearSearch]);

  async function signOut() {
    try { await requestJSON('/api/logout', { method: 'POST' }); } catch { /* Cookie expiry remains enforced by the server. */ }
    setRecent([]); setSubmitted(''); setUser(null); setAuthMode('login'); setSessionExpired(false); navigate('search'); setRecordings([]); setCameras([]); setJobs([]); setUsers([]); setImportMessage(''); clearSearch();
  }

  async function loadManagementList(target: Screen) {
    if (adminOnly.includes(target) && user?.role !== 'administrator') return;
    setListError(''); setListLoading(true);
    try {
      if (target === 'recordings') await refreshRecordings();
      if (target === 'camera-settings' || target === 'import' || target === 'account') {
        const payload = await requestJSON<{ cameras: Camera[] }>('/api/cameras'); setCameras(payload.cameras);
      }
      if (target === 'users') { const payload = await requestJSON<{ users: User[] }>('/api/users'); setUsers(payload.users); }
      if (target === 'processing') { const payload = await requestJSON<{ jobs: Job[] }>('/api/jobs'); setJobs(payload.jobs); }
    } catch (cause) { setListError(cause instanceof Error ? cause.message : 'This information could not be loaded.'); }
    finally { setListLoading(false); }
  }

  async function retryJob(job: Job) {
    await requestJSON('/api/jobs/' + encodeURIComponent(job.job_id) + '/retry', { method: 'POST' });
    setJobs(current => current.map(row => row.job_id === job.job_id ? { ...row, status: 'queued', failure_reason: null } : row));
  }

  useEffect(() => {
    if (!user || echoArchive || !['recordings', 'camera-settings', 'import', 'account'].includes(screen)) return;
    void loadManagementList(screen);
  }, [user?.id, screen]);

  if (authMode === 'loading' && !user) return <main className="auth-shell"><div className="loading-brand"><Brand /><p role="status">Opening your workspace…</p></div></main>;
  if(!user && authMode==='unavailable')return <main className="echo ea-access" data-screen="access" data-theme={theme}><section className="ea-card"><h1>Account service unavailable</h1><button className="ea-primary" onClick={()=>location.reload()}>Retry</button></section></main>;
  if (!user) return <LoginScreen sessionExpired={sessionExpired} mode={authMode === 'setup' ? 'setup' : 'login'}
    onSignedIn={(next,created) => { enter(next,created); setAuthMode('loading'); setSessionExpired(false); }} />;

  const isAdmin = user.role === 'administrator';
  const openScreen = navigate;
  const cameraParams = new URLSearchParams(window.location.hash.split('?')[1]);
  const recordingFromLibrary = cameraParams.get('recording');
  const listState = { loading: listLoading, error: listError, reload: () => { void loadManagementList(screen); } };
  const onSelect = (candidate: Candidate) => {
    setSavedSearch(null); setSelected(candidate); setPlayerError(false);
  };

  const settingsFrame=echoEnabled && screen!=='recordings' && managementScreens.includes(screen);
  const setupActive=onboarding && screen==='camera-settings' && isAdmin;
  function renderManagement(children:React.ReactNode){
    if(setupActive)return <FinishSetup done={()=>{
      try{sessionStorage.removeItem('jt.setup');}catch{ /* tab only */ }
      setOnboarding(false);navigate('search');
    }}>{children}</FinishSetup>;
    return settingsFrame?<Management screen={screen as AdminScreen} admin={isAdmin}>{children}</Management>:children;
  }
  return <div data-admin={settingsFrame || (echoEnabled && adminOnly.includes(screen))?'yes':undefined} className={echoEnabled ? 'app-shell echo' : 'app-shell'} data-theme={echoEnabled?theme:undefined} data-screen={echoEnabled?screen:undefined}>
    <TopBar themeToggle={toggle} user={user} screen={screen} navigate={openScreen} signOut={() => { void signOut(); }} />
    {echoEnabled && screen==='collections' && <Collections key={user.id}/>}
    {screen === 'cameras' && <CameraDirectory catalog={surveillance} query={directoryQuery} setQuery={setDirectoryQuery}
      location={directorySite} setLocation={setDirectorySite} onOpen={(id, rect) => setCameraOrigin({ id, rect })} />}
    {screen === 'camera' && <CameraWorkspace key={cameraRouteId} id={cameraRouteId} catalog={surveillance}
      initialMode={cameraParams.get('view') === 'live' ? 'live' : 'recorded'}
      match={recordingFromLibrary ? { videoId: recordingFromLibrary, seconds: 0 }
        : savedSearch?.candidate.camera_id === cameraRouteId ? { videoId: savedSearch.candidate.video_id, seconds: savedSearch.position,
          start: savedSearch.candidate.start_seconds, end: savedSearch.candidate.end_seconds } : undefined}
      onLibraryReturn={recordingFromLibrary ? () => openScreen('recordings') : undefined}
      onReturn={savedSearch ? () => {
        setSavedSearch(current => current ? { ...current, position: cameraPosition.current ?? current.position } : null);
        openScreen('search');
      } : undefined} onPosition={onCameraPosition} getPosition={getCameraPosition}
      origin={cameraOrigin?.id === cameraRouteId ? cameraOrigin.rect : undefined} onSearch={(cameraId) => {
      requestId.current?.abort(); setSearchBusy(false);
      setSavedSearch(null); setFromDay(''); setToDay(''); setCamera(cameraId); setVideoId(''); setSelected(null); setResults([]); setPhase('idle'); setFormError('');
      openScreen('search');
    }} />}
    {screen === 'search' && <SearchPage recent={recent} clearRecent={()=>setRecent([])} submitted={submitted} cameras={cameras} fromDay={fromDay} toDay={toDay} profile={profile} setProfile={setProfile}
      setDates={(from, to) => { setFromDay(from); setToDay(to); setVideoId(''); setFormError(''); }}
      saved={savedSearch} onOpenCamera={(state) => {
        setSavedSearch(state); cameraPosition.current = state.position; setCameraOrigin(null);
        window.location.hash = cameraLink(state.candidate.camera_id);
      }} recordings={recordings} recordingsLoading={echoEnabled?catalogueLoading:listLoading} recordingsError={echoEnabled?catalogueError:listError} phase={phase} results={results} selected={selected} query={query} setQuery={setQuery} camera={camera} setCamera={setCamera} videoId={videoId} setVideoId={setVideoId} startText={startText} setStartText={setStartText} endText={endText} setEndText={setEndText} error={formError} setError={setFormError} busy={searchBusy} onSearch={(event) => { void submitSearch(event); }} onClear={clearSearch} onSelect={onSelect} playerError={playerError} clearPlayerError={() => setPlayerError(false)} onPlaybackError={() => setPlayerError(true)} emptyResultStatus={emptyResultStatus} onReferenceImageSearch={(file) => { void submitReferenceImageSearch(file); }} />}
    {managementScreens.includes(screen) && (!adminOnly.includes(screen) || isAdmin) && <main className="page-wrap jt-surveillance jt-admin">
      {screen === 'recordings' && <RecordingsPage recordings={echoArchive ? archiveRows : recordings}
        cameras={echoArchive ? surveillance.cameras : cameras}
        state={echoArchive ? { loading: surveillance.loading, error: surveillance.cameraError || surveillance.recordingError,
          reload: surveillance.refresh } : listState} admin={isAdmin} onPlay={row => {
        setSavedSearch(null); setCameraOrigin(null);
        window.location.hash = cameraLink(row.camera_id) + '?recording=' + encodeURIComponent(row.video_id);
      }} />}
      {screen!=='recordings' && renderManagement(<>
      {screen === 'import' && <ImportPage cameras={cameras} zone={zone} onImported={message => {
        setImportMessage(message); openScreen('processing'); void refreshRecordings().catch(() => undefined);
      }} />}
      {screen === 'processing' && <ProcessingPage jobs={jobs} recordings={recordings} cameras={cameras} state={listState} receipt={importMessage} onRetry={retryJob} />}
      {screen === 'users' && <UsersPage users={users} cameras={cameras} state={listState} onCreated={item => setUsers(current => [...current, item])} />}
      {screen === 'camera-settings' && <CamerasPage cameras={cameras} state={listState} onSaved={item => {
        setCameras(current => [...current.filter(camera => camera.camera_id !== item.camera_id), item]);
        surveillance.refresh();
      }} />}
      {screen === 'settings' && <SettingsPage zone={zone} saveZone={value => { const saved = setDisplayZone(value); setZone(value); return saved; }} admin={isAdmin}
        advanced={isAdmin ? <CropSearchSetting /> : undefined} />}
      {screen === 'account' && <AccountPage user={user} cameras={cameras} signOut={() => { void signOut(); }} />}
      </>)}
    </main>}
    {adminOnly.includes(screen) && !isAdmin && <main className="page-wrap"><h1>Restricted access</h1><Feedback kind="restricted" title="Administrator access required"
      action={<a className="button button-secondary" href="#/search">Back to search</a>}>Your account can search footage from the cameras you have access to.</Feedback></main>}
    {screen === 'about' && <AboutPage onEvaluate={() => openScreen('evaluation')} />}
    {screen === 'evaluation' && <EvaluationPage data={evaluation} onBack={() => openScreen('about')} />}
  </div>;
}

export default App;
