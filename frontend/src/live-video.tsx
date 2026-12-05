import { useEffect, useRef, useState, type RefObject } from 'react';

export function useLiveVideo(player: RefObject<HTMLVideoElement | null>, url: string) {
  const [error, setError] = useState('');
  useEffect(() => {
    const video = player.current;
    if (!video) return;
    let cancelled = false;
    let dispose: (() => void) | undefined;
    const unavailable = () => {
      if (!cancelled) setError('Live footage is unavailable.');
    };
    const ready = () => setError('');
    video.addEventListener('error', unavailable);
    video.addEventListener('playing', ready);
    void import('hls.js').then(({ default: Hls }) => {
      if (cancelled) return;
      if (Hls.isSupported()) {
        const stream = new Hls({ enableWorker: false });
        dispose = () => stream.destroy();
        stream.on(Hls.Events.ERROR, (_event, details) => {
          if (details.fatal) unavailable();
        });
        stream.loadSource(url);
        stream.attachMedia(video);
      } else if (video.canPlayType('application/vnd.apple.mpegurl')) {
        video.src = url;
      } else {
        setError('This browser does not support live H.264 playback.');
      }
    }).catch(unavailable);
    return () => {
      cancelled = true;
      video.removeEventListener('error', unavailable);
      video.removeEventListener('playing', ready);
      dispose?.();
      video.removeAttribute('src');
      video.load();
    };
  }, [player, url]);
  return error;
}

export function LiveCameraVideo({ url, name }: { url: string; name: string }) {
  const player = useRef<HTMLVideoElement>(null);
  const error = useLiveVideo(player, url);
  const [ready, setReady] = useState(false);
  return <>
    <video ref={player} aria-label={name + ' live video'} className="jt-surveillance-video" controls autoPlay muted playsInline onLoadedData={() => setReady(true)} />
    {(error || !ready) && <p className="jt-media-message jt-live-message" role="status">
      {error || 'Connecting to live footage…'}
    </p>}
  </>;
}
