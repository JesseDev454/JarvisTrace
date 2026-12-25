import { useLayoutEffect, useState, type RefObject } from 'react';
import { useRecordingHistory, type PresentedFrame } from '../appearance';
import { formatTime } from '../api';
import type { Recording, Candidate } from '../types';

import {useObjectWindow} from './object-window';
export function PreviewLabels({player, recording, candidate, query, loading, enabled}:{
  loading:boolean; enabled:boolean;
  query:string;
  player:RefObject<HTMLVideoElement|null>; recording: Recording; candidate: Candidate;
}) {
  const history = useRecordingHistory(query ? null : recording.media_id, candidate.video_id, candidate.camera_id);
  const automatic=useObjectWindow(recording.media_id,candidate,query);
  const [frame,setFrame] = useState<PresentedFrame>();
  const [size,setSize] = useState({width:0,height:0});
  useLayoutEffect(()=>{
    const video=player.current;
    if (!video || typeof video.requestVideoFrameCallback !== 'function') return;
    const observer=new ResizeObserver(()=>setSize({width:video.clientWidth,height:video.clientHeight}));
    observer.observe(video);
    const layer=video.parentElement!;
    let id=0, generation=0;
    function invalidate(){
      generation++;
      layer.removeAttribute('data-presented');
      setFrame(undefined);
    }
    function schedule(){
      const issued=generation;
      id=video!.requestVideoFrameCallback((_,meta)=>{
        if (issued!==generation) return;
        layer.removeAttribute('data-presented');
        if (!video!.seeking && video!.readyState>=2 && meta.width===video!.videoWidth && meta.height===video!.videoHeight &&
          Math.abs(meta.mediaTime-video!.currentTime)<=.05) {
          setFrame({seconds:meta.mediaTime,width:meta.width,height:meta.height});
        } else setFrame(undefined);
        schedule();
      });
    }
    const reset=()=>{ video.cancelVideoFrameCallback(id); invalidate(); schedule(); };
    const events=['seeking','emptied','error','waiting','loadstart'];
    events.forEach(e=>video.addEventListener(e,reset));
    schedule();
    return ()=>{ generation++; observer.disconnect(); video.cancelVideoFrameCallback(id);
      events.forEach(e=>video.removeEventListener(e,reset)); layer.removeAttribute('data-presented'); };
  },[player]);
  useLayoutEffect(()=>{
    const video=player.current;
    if (frame && video && !video.seeking && Math.abs(frame.seconds-video.currentTime)<=.05)
      video.parentElement?.setAttribute('data-presented',String(frame.seconds));
  },[frame,player]);
  if (!enabled) return null;
  if (typeof HTMLVideoElement.prototype.requestVideoFrameCallback !== 'function')
    return <span className="label-notice">Frame verification unavailable in this browser</span>;
  if (query) {
    const data=automatic.data;
    if (!data) return <span className="label-notice">{automatic.failed?'Object box unavailable':'Checking this clip…'}</span>;
    if (!data.observations.length) return <span className="label-notice">No clear object box in this clip</span>;
    if (loading || !size.width || !size.height) return null;
    if(frame && (data.width!==frame.width || data.height!==frame.height)) return null;
    const visible=data.observations.filter(o=>frame && Math.abs(o.seconds-frame.seconds)<=.001);
    if(!frame || visible.length!==1) {
      const sample=data.observations[Math.floor(data.observations.length/2)];
      return <button type="button" className="label-notice jump-object" onClick={()=>{
        const video=player.current;
        if(video){video.pause(); video.currentTime=sample.seconds+.00025;}
      }}>Show detected frame</button>;
    }
    const {box:[x,y,r,b],category,seconds}=visible[0];
    const scale=Math.min(size.width/frame.width,size.height/frame.height);
    const width=frame.width*scale, height=frame.height*scale;
    const left=x*scale, top=y*scale;
    return <div className="echo-labels auto-object" data-seconds={seconds} style={{width,height}}>
      <div style={{left,top,width:(r-x)*scale,height:(b-y)*scale}}/>
      <span style={{left:Math.min(left,Math.max(0,width-120)),top:top>=30?top-29:Math.min(height-26,b*scale+4)}}>{category}</span>
    </div>;
  }
  if (history.error || !history.report)
    return <span className="label-notice">{history.error ?? 'Checking stored observations…'}</span>;
  if(!frame || !size.width || !size.height) return <span className="label-notice">Play to verify the displayed frame</span>;
  const hits=history.frames.get(Math.round(frame.seconds*1000)) ?? [];
  if(!hits.length) return <span className="label-notice">No verified label on this frame</span>;
  const scale=Math.min(size.width/frame.width,size.height/frame.height);
  return <div className="echo-labels" style={{width:frame.width*scale,height:frame.height*scale}}>
    {hits.map(({id,category,observation})=>{
      const [x,y,r,b]=observation.box;
      if(Math.abs(observation.seconds-frame.seconds)>.001 || x<0 || y<0 || r>frame.width || b>frame.height || r<=x || b<=y) return null;
      return <div key={id} style={{left:x*scale,top:y*scale,width:(r-x)*scale,height:(b-y)*scale}}><span>{category}</span></div>;
    })}
  </div>;
}

export function Samples({times,duration,position,seek}:{times:number[];duration:number;position:number;seek:(t:number)=>void}) {
  const samples=[...new Set(times.filter(t=>Number.isFinite(t) && t>=0 && t<duration))].sort((a,b)=>a-b);
  if(!samples.length) return null;
  return <section className="echo-samples" aria-label="Sampled evidence">
    <span>Evidence samples</span>
    <div><i style={{left:Math.min(100,100*position/duration)+'%'}}/>
      {samples.map(t=><button type="button" key={t} style={{left:(100*t/duration)+'%'}} onClick={()=>seek(t)}
        title={formatTime(t)} aria-label={'Review sample at '+t.toFixed(3)+' seconds'}/>)}
    </div>
  </section>;
}
