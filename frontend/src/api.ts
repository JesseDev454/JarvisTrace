export const SESSION_EXPIRED = 'jt-session-expired';

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
    this.name = 'ApiError';
  }
}

export async function requestJSON<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set('Accept', 'application/json');
  if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const response = await fetch(path, { credentials: 'same-origin', ...init, headers });
  const payload = await response.json().catch(() => null) as { detail?: unknown } | null;
  if (!response.ok) {
    if (response.status === 401 && path !== '/api/login') window.dispatchEvent(new Event(SESSION_EXPIRED));
    const detail = typeof payload?.detail === 'string' ? payload.detail : 'The request could not be completed.';
    throw new ApiError(detail, response.status);
  }
  return payload as T;
}

export function formatTime(seconds: number): string {
  const whole = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
  const hours = Math.floor(whole / 3600);
  const minutes = Math.floor((whole % 3600) / 60);
  const remainder = whole % 60;
  return hours > 0
    ? `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(remainder).padStart(2, '0')}`
    : `${String(minutes).padStart(2, '0')}:${String(remainder).padStart(2, '0')}`;
}

export function parseTime(value: string): number | undefined {
  const cleaned = value.trim();
  if (!cleaned) return undefined;
  if (!/^\d{1,3}:\d{2}(?::\d{2})?$/.test(cleaned)) return Number.NaN;
  const parts = cleaned.split(':').map(Number);
  if (parts.some((part) => !Number.isInteger(part)) || parts.slice(1).some((part) => part > 59)) return Number.NaN;
  return parts.length === 2 ? parts[0] * 60 + parts[1] : parts[0] * 3600 + parts[1] * 60 + parts[2];
}

export const displayZones = [
  ['', 'Device time'], ['Africa/Lagos', 'West Africa Time (Lagos)'], ['UTC', 'Coordinated Universal Time'],
  ['Europe/London', 'London'], ['America/New_York', 'New York'], ['Asia/Dubai', 'Dubai'],
];
const zoneKey = 'jarvistrace-display-zone';
function readZone() {
  try {
    const value = window.localStorage.getItem(zoneKey) ?? '';
    return displayZones.some(([zone]) => zone === value) ? value : '';
  } catch { return ''; }
}
let currentZone = readZone();
let dayFormat: Intl.DateTimeFormat;
let captureFormat: Intl.DateTimeFormat;
function formatters(zone: string) {
  const timeZone = zone || undefined;
  dayFormat = new Intl.DateTimeFormat('en-GB', { year: 'numeric', month: '2-digit', day: '2-digit', timeZone });
  captureFormat = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'medium', timeZone });
}
formatters(currentZone);
export const displayZone = () => currentZone;
export function setDisplayZone(value: string) {
  currentZone = value;
  formatters(value);
  try { window.localStorage.setItem(zoneKey, value); return true; }
  catch { return false; }
}

export function captureDay(timestamp?: string | null): string {
  if (!timestamp || !Number.isFinite(Date.parse(timestamp))) return '';
  const parts = dayFormat.formatToParts(new Date(timestamp));
  const part = (key: string) => parts.find(item => item.type === key)?.value ?? '';
  return [part('year'), part('month'), part('day')].join('-');
}

export function displayTimestamp(timestamp?: string | null): string | undefined {
  return timestamp && Number.isFinite(Date.parse(timestamp)) ? captureFormat.format(new Date(timestamp)) : undefined;
}

export function recordingLabel(recording: { capture_start?: string | null; duration_seconds: number }): string {
  return (displayTimestamp(recording.capture_start) ?? 'Capture time unknown') + ' · ' + formatTime(recording.duration_seconds);
}

export function uploadRecording(body: FormData, progress: (percent: number | null) => void, signal: AbortSignal) {
  return new Promise<{ job_id: string; video_id: string }>((resolve, reject) => {
    const request = new XMLHttpRequest();
    const abort = () => request.abort();
    if (signal.aborted) { reject(signal.reason); return; }
    request.open('POST', '/api/recordings/upload');
    request.setRequestHeader('Accept', 'application/json');
    request.responseType = 'json';
    request.upload.onprogress = event => progress(event.lengthComputable ? Math.floor(event.loaded / event.total * 100) : null);
    request.upload.onload = () => progress(100);
    request.onload = () => {
      if (request.status === 202 && typeof request.response?.job_id === 'string') resolve(request.response);
      else {
        if (request.status === 401) window.dispatchEvent(new Event(SESSION_EXPIRED));
        const detail = request.response?.detail;
        reject(new ApiError(typeof detail === 'string' ? detail : 'The server did not accept the recording.', request.status));
      }
    };
    request.onerror = () => reject(new Error('Upload connection failed'));
    request.onabort = () => reject(signal.reason);
    request.onloadend = () => signal.removeEventListener('abort', abort);
    signal.addEventListener('abort', abort, { once: true });
    request.send(body);
  });
}

const folders = '/api/collections';
const folderPath = (key:string) => folders+'/'+encodeURIComponent(key);
const clipPath = (key:string, clip:string) => folderPath(key)+'/clips/'+encodeURIComponent(clip);
function writeReference(path:string, method:string, body?:object) {
  return requestJSON<{id:string}>(path, {method,body:JSON.stringify(body)});
}
export const collectionsAPI = {
  list: (signal:AbortSignal) => requestJSON<import('./types').ClipCollection[]>(folders,{signal}),
  read: (id:string,signal:AbortSignal) => requestJSON<import('./types').CollectionDetail>(folderPath(id),{signal}),
  create: (name:string,request_id:string) => writeReference(folders,'POST',{name,request_id}),
  rename: (id:string,name:string) => writeReference(folderPath(id),'PATCH',{name}),
  remove: (id:string) => requestJSON(folderPath(id),{method:'DELETE'}),
  save: (id:string,data:{request_id:string;media_id:string;start_ms:number;end_ms:number;note:string}) =>
    writeReference(folderPath(id)+'/clips','POST',data),
  update: (id:string,clip:string,collection_id:string,note:string) =>
    writeReference(clipPath(id,clip),'PATCH',{collection_id,note}),
  discard: (id:string,clip:string) => requestJSON(clipPath(id,clip),{method:'DELETE'}),
};
