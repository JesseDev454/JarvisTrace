// Fragmented recordings may clamp the first seek to the first fragment.
// Confirm the actual element position before autoplay. Frame labels have
// their own stricter requestVideoFrameCallback and stored PTS check.
export function positionPreview(video:HTMLVideoElement, target:number, autoplay:boolean,
  notify:(message:string)=>void) {
  let attempts=0;
  let stopped=false;
  let timer=0;
  const deadline=window.setTimeout(()=>{
    stop();
    notify('The requested moment could not be loaded. Retry or open the camera workspace.');
  },45000);

  function stop() {
    stopped=true;
    window.clearTimeout(timer);
    window.clearTimeout(deadline);
    video.removeEventListener('seeked',check);
    video.removeEventListener('loadeddata',check);
    video.removeEventListener('canplay',check);
    video.closest('.player-column')?.removeEventListener('pointerdown',cancel,true);
    video.closest('.player-column')?.removeEventListener('keydown',cancel,true);
  }
  function cancel(){ stop(); notify(''); }
  function check(){
    if(stopped || video.seeking || video.readyState<2) return;
    window.clearTimeout(timer);
    if(Math.abs(video.currentTime-target)<=.1){
      cancel();
      if(autoplay) void video.play().catch(()=>{ /* manual controls remain available */ });
    } else if(attempts<4){
      timer=window.setTimeout(seek,attempts*180);
    } else {
      stop();
      notify('The player could not reach the requested time. Retry or open the camera workspace.');
    }
  }
  function seek(){
    if(stopped) return;
    attempts++;
    video.currentTime=target;
    check();
  }
  video.addEventListener('seeked',check);
  video.addEventListener('loadeddata',check);
  video.addEventListener('canplay',check);
  video.closest('.player-column')?.addEventListener('pointerdown',cancel,true);
  video.closest('.player-column')?.addEventListener('keydown',cancel,true);
  seek();
  return stop;
}
