import {useEffect, useState} from 'react';
import {requestJSON} from '../api';
import type {Candidate} from '../types';

type Detection = {seconds:number; category:string; box:number[]};
type Window = Pick<Candidate,'camera_id'|'video_id'|'source_sha256'> & {
  start:number;end:number;width:number;height:number;observations:Detection[];
};

// Resolve plain object names only. An object class cannot verify a colour,
// action or relationship. Unsupported searches still use normal retrieval.
const aliases = new Map([
  ['mobile phone','cell phone'],['phone','cell phone'],['smartphone','cell phone'],
  ['water bottle','bottle'],['rucksack','backpack'],['purse','handbag'],
  ['laptop computer','laptop'],['sofa','couch'],['television','tv']
]);
export function objectName(text:string) {
  const noun=text.toLowerCase().trim().replace(/^(?:a|an|the)\s+/,'').replace(/\s+/g,' ');
  return aliases.get(noun) ?? noun;
}

export function useObjectWindow(media:string|null, candidate:Candidate, query:string) {
  const [state,setState]=useState<{data?:Window;failed?:boolean}>({});
  const {video_id,camera_id,source_sha256,start_seconds:start,end_seconds:end}=candidate;
  useEffect(()=>{
    if (!media || !query || !source_sha256 || typeof HTMLVideoElement.prototype.requestVideoFrameCallback!=='function') return;
    const controller=new AbortController();
    const url='/api/object-preview/'+encodeURIComponent(media)+'?'+new URLSearchParams({start:String(start),end:String(end)});
    void requestJSON<Window>(url,{signal:controller.signal}).then(data=>{
      if(controller.signal.aborted) return;
      if(data.video_id!==video_id || data.camera_id!==camera_id || data.source_sha256!==source_sha256 ||
         data.start!==start || data.end!==end || !Array.isArray(data.observations)) throw Error();
      const observations=data.observations.filter(o=>o.category===objectName(query) &&
        Number.isFinite(o.seconds) && o.seconds>=start && o.seconds<end &&
        Array.isArray(o.box) && o.box.length===4 && o.box.every(Number.isFinite) &&
        o.box[0]>=0 && o.box[1]>=0 && o.box[0]<o.box[2] && o.box[1]<o.box[3] &&
        o.box[2]<=data.width && o.box[3]<=data.height);
      setState({data:{...data,observations}});
    }).catch(()=>{if(!controller.signal.aborted)setState({failed:true});});
    return ()=>controller.abort();
  },[media,query,video_id,camera_id,source_sha256,start,end]);
  return state;
}
