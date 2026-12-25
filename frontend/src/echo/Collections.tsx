import { positionPreview } from './preview';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { collectionsAPI as api, displayTimestamp, ApiError } from '../api';
import { usePreview } from '../camera-timeline';
import type { ClipCollection, CollectionDetail, Recording, SavedClip } from '../types';
import { Icon } from '../foundation';
import { Glyph } from './Shell';

const message = (e:unknown) => e instanceof ApiError ? e.message : 'Could not reach JarvisTrace. Try again.';
const clock = (ms:number) => Math.floor(ms/60000)+':'+((ms%60000)/1000).toFixed(3).padStart(6,'0');
const stamp = (c:SavedClip) => c.capture_start
  ? displayTimestamp(new Date(Date.parse(c.capture_start)+c.start_ms).toISOString())
  : 'Clip time '+clock(c.start_ms);

function Dialog({title, close, children, submit, action, busy=false, error}:{
  title:string; close:()=>void; children:ReactNode; submit?:()=>void; action?:string; busy?:boolean; error?:string;
}) {
  const ref=useRef<HTMLDialogElement>(null);
  useEffect(()=>{
    const dialog=ref.current!;
    const trigger=document.activeElement;
    dialog.showModal();
    return ()=>{
      dialog.close();
      // React can detach the native dialog before its implicit focus restore.
      if(trigger instanceof HTMLElement && trigger.isConnected)trigger.focus({preventScroll:true});
    };
  },[]);
  return <dialog className="ec-dialog" aria-label={title} ref={ref} onCancel={e=>{e.preventDefault();if(!busy)close();}}>
    <form onSubmit={e=>{e.preventDefault(); if(!busy)submit?.();}}>
      <h2>{title}</h2>{children}
      {error && <p role="alert">{error}</p>}
      <footer><button type="button" disabled={busy} onClick={close}>{action?'Cancel':'Close preview'}</button>
        {action && <button className="ec-primary" disabled={busy}>{busy?'Saving…':action}</button>}</footer>
    </form>
  </dialog>;
}

function Name({value,change}:{value:string;change:(v:string)=>void}){
  return <label>Collection name<input required maxLength={100} value={value} onChange={e=>change(e.target.value)}/></label>;
}

function Note({value,change}:{value:string;change:(v:string)=>void}){
  return <label>Clip note<textarea maxLength={2000} rows={3} value={value} onChange={e=>change(e.target.value)}/></label>;
}

function Destination({folders,value,change,create}:{folders:ClipCollection[];value:string;change:(v:string)=>void;create?:boolean}){
  return <label>Collection<select aria-label="Collection" value={value} onChange={e=>change(e.target.value)}>
    {folders.map(f=><option key={f.id} value={f.id}>{f.name}</option>)}
    {create && <option value="">New collection</option>}
  </select></label>;
}

function SaveForm({source,start,end,close}:{source:Recording;start:number;end:number;close:(ok:boolean)=>void}){
  const duration=Math.floor(source.duration_seconds*1000);
  const [from,setFrom]=useState(String(Math.max(0,Math.min(duration-1,Math.round(start*1000)))/1000));
  const [to,setTo]=useState(String(Math.min(duration,Math.round(end*1000))/1000));
  const [name,setName]=useState('');
  const [note,setNote]=useState('');
  const [folders,setFolders]=useState<ClipCollection[]>();
  const [dest,setDest]=useState('');
  const [error,setError]=useState('');
  const [busy,setBusy]=useState(false);
  const [ids]=useState(()=>[crypto.randomUUID(),crypto.randomUUID()]);
  useEffect(()=>{
    const controller=new AbortController();
    api.list(controller.signal).then(rows=>{setFolders(rows);setDest(rows[0]?.id??'');})
      .catch(e=>setError(message(e)));
    return ()=>controller.abort();
  },[]);
  async function save(){
    const start_ms=Math.round(Number(from)*1000),end_ms=Math.round(Number(to)*1000);
    if(!source.media_id || !folders) return;
    if(start_ms>=end_ms || end_ms>duration) return setError('Choose an end after the start and within the recording.');
    if(!dest && !name.trim()) return setError('Enter a collection name.');
    setBusy(true);setError('');
    try{
      const folder=dest || (await api.create(name.trim(),ids[0])).id;
      await api.save(folder,{request_id:ids[1],media_id:source.media_id,start_ms,end_ms,note});
      close(true);
    }catch(e){setError(message(e));setBusy(false);}
  }
  return <Dialog title="Save clip" close={()=>close(false)} busy={busy} action="Save to collection" submit={save} error={error}>
    {!folders ? !error && <p>Loading collections…</p> : <>
      <p>{source.camera_id} · Recording length {clock(duration)}. Saved clips depend on the original recording.</p>
      <Destination folders={folders} value={dest} change={setDest} create/>
      {!dest && <Name value={name} change={setName}/>}
      <div className="ec-times">
        <label>Start (seconds)<input type="number" required min="0" max={duration/1000} step=".001" value={from} onChange={e=>setFrom(e.target.value)}/></label>
        <label>End (seconds)<input type="number" required min="0" max={duration/1000} step=".001" value={to} onChange={e=>setTo(e.target.value)}/></label>
      </div>
      <Note value={note} change={setNote}/>
    </>}
  </Dialog>;
}

export function SaveClip({source,start,end}:{source:Recording;start:number;end:number}){
  const [range,setRange]=useState<[number,number]>();
  const [saved,setSaved]=useState(false);
  if(!source.media_id || !source.playback_url || !(source.duration_seconds>0))return null;
  return <><button type="button" className="button button-secondary" onClick={()=>{setRange([start,end]);setSaved(false);}}>Save clip</button>
    {saved && <a className="ec-saved" href="#/collections">Saved · Collections</a>}
    {range && <SaveForm source={source} start={range[0]} end={range[1]} close={ok=>{setRange(undefined);setSaved(ok);}}/>}
  </>;
}

function ClipImage({clip}:{clip:SavedClip}){
  const at=Math.floor((clip.start_ms+clip.end_ms)/2);
  const preview=usePreview(clip.available && clip.media_id ? '/media/'+encodeURIComponent(clip.media_id)+'/timeline-preview?at_ms='+at : undefined, true);
  const pts=(preview?.presentation??-1)*1000;
  return <span className="ec-image">
    {preview?.url && pts>=clip.start_ms && pts<clip.end_ms ? <img src={preview.url} alt=""/> :
      clip.available ? <Icon name="camera"/> : 'Recording unavailable'}
    <small>{clock(clip.end_ms-clip.start_ms)}</small></span>;
}

function Player({clip,close}:{clip:SavedClip;close:()=>void}){
  const [failed,setFailed]=useState(false);
  const [notice,setNotice]=useState('Opening saved moment…');
  const cancel=useRef<()=>void>(()=>{});
  const player=useRef<HTMLVideoElement>(null);
  const start=clip.start_ms/1000,end=clip.end_ms/1000;
  useEffect(()=>{
    const v=player.current;
    return ()=>{
      cancel.current();
      queueMicrotask(()=>{if(v && !v.isConnected){v.pause();v.removeAttribute('src');v.load();}});
    };
  },[]);
  return <Dialog title="Saved clip" close={close}>
    <p>{clip.camera_name} · {clock(clip.start_ms)} – {clock(clip.end_ms)}</p>
    {!failed && notice && <p role="status">{notice}</p>}
    {failed ? <p role="alert">Recording unavailable</p> :
      <video ref={player} aria-label="Saved clip preview" controls playsInline preload="auto"
        src={'/media/'+encodeURIComponent(clip.media_id!)+'#t='+start+','+end}
        style={{visibility:notice?'hidden':'visible'}}
        onLoadedMetadata={e=>{
          cancel.current();
          cancel.current=positionPreview(e.currentTarget,start,false,setNotice);
        }}
        onSeeking={e=>{
          const v=e.currentTarget;
          if(!notice && (v.currentTime<start || v.currentTime>end))v.currentTime=start;
        }}
        onPlay={e=>{const v=e.currentTarget;if(v.currentTime>=end || v.currentTime<start)v.currentTime=start;}}
        onTimeUpdate={e=>{const v=e.currentTarget;if(v.currentTime>=end && !v.paused)v.pause();}}
        onError={()=>{cancel.current();setFailed(true);}}/>}
  </Dialog>;
}

type Action='New collection'|'Rename collection'|'Delete collection'|'Edit clip'|'Remove clip'|'Play clip';

export function Collections(){
  const [folders,setFolders]=useState<ClipCollection[]>([]);
  const [detail,setDetail]=useState<CollectionDetail>();
  const [current,choose]=useState('');
  const [selected,select]=useState('');
  const [filter,setFilter]=useState('');
  const [action,setAction]=useState<Action>();
  const [name,setName]=useState('');
  const [note,setNote]=useState('');
  const [dest,setDest]=useState('');
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  const [problem,setProblem]=useState('');
  const [loading,setLoading]=useState(true);
  const [revision,reload]=useState(0);
  const request=useRef('');
  const clip=detail?.clips.find(c=>c.id===selected) ?? detail?.clips[0];
  function open(next:Action){
    setName(next==='Rename collection'?detail?.name??'':'');
    setNote(clip?.note??'');setDest(detail?.id??'');setError('');
    if(clip)select(clip.id);
    request.current=crypto.randomUUID();setAction(next);
  }
  useEffect(()=>{
    const controller=new AbortController();
    const {signal}=controller;
    let timer:number;
    async function refresh(){
      try{
        const bounded=AbortSignal.any([signal,AbortSignal.timeout(12000)]);
        const list=await api.list(bounded);
        const id=list.find(f=>f.id===current)?.id??list[0]?.id;
        const data=id?await api.read(id,bounded):undefined;
        if(signal.aborted)return;
        setFolders(list);setDetail(data);setProblem('');
        if(id && current!==id)choose(id);
      }catch(e){
        if(signal.aborted)return;
        setProblem(message(e));setFolders([]);setDetail(undefined);setAction(undefined);setNote('');
      }finally{
        if(!signal.aborted){setLoading(false);timer=window.setTimeout(refresh,6000);}
      }
    }
    void refresh();
    return ()=>{controller.abort();window.clearTimeout(timer);};
  },[current,revision]);
  useEffect(()=>{
    if(action && action!=='New collection' && (!detail || detail.id!==current ||
      (action.includes('clip') && (clip?.id!==selected || (action==='Play clip' && !clip.available))))){
      setAction(undefined);setNote('');
    }
  },[detail,current,action,clip,selected]);

  function navigate(id:string){
    setFilter('');setAction(undefined);setLoading(true);setDetail(undefined);select('');choose(id);reload(x=>x+1);
  }
  async function submit(){
    setBusy(true);setError('');
    try{
      let id=detail?.id??'';
      if((action==='New collection'||action==='Rename collection')&&!name.trim())throw new ApiError('Enter a collection name.',422);
      if(action==='New collection')id=(await api.create(name.trim(),request.current)).id;
      else if(action==='Rename collection')await api.rename(id,name.trim());
      else if(action==='Delete collection'){await api.remove(id);id='';}
      else if(action==='Remove clip' && clip)await api.discard(id,clip.id);
      else if(action==='Edit clip' && clip){await api.update(id,clip.id,dest,note);id=dest;}
      navigate(id);
    }catch(e){setError(message(e));}finally{setBusy(false);}
  }
  const visible=folders.filter(f=>f.name.toLocaleLowerCase().includes(filter.trim().toLocaleLowerCase()));
  return <main className="ec-page">
    <h1>Collections</h1><p>Organize your saved evidence clips.</p>
    <div className="ec-layout">
      <aside className="echo-panel ec-folders" aria-label="Your collections">
        <input type="search" aria-label="Search collections" placeholder="Search collections…" value={filter} onChange={e=>setFilter(e.target.value)}/>
        {visible.map(f=><button key={f.id} aria-pressed={detail?.id===f.id} onClick={()=>navigate(f.id)}>
          <Glyph name="folder"/>{f.name}<small>{f.count}</small></button>)}
        {!visible.length && filter && <p>No matching collections</p>}
        <button onClick={()=>open('New collection')}>New collection</button>
      </aside>
      <section className="echo-panel ec-content" aria-label="Collection contents">
        {loading ? <p role="status">Loading collections…</p> : problem ? <div role="alert">{problem}<button onClick={()=>navigate(current)}>Retry</button></div> :
          !detail ? <><h2>No collections yet</h2><p>Create a collection here or save a clip from Search or Cameras.</p></> : <>
          <h2><Glyph name="folder"/> {detail.name}</h2>
          <p>Private · Linked to original recordings</p>
          <h3>Saved evidence clips ({detail.clips.length})</h3>
          {!clip && <p>No clips available. Save a moment from a recording or a search result.</p>}
          <div className="ec-grid">{detail.clips.map(c=><button key={c.id} aria-pressed={c===clip} onClick={()=>select(c.id)}>
            <ClipImage clip={c}/><strong>{c.camera_name}</strong><small>{stamp(c)}</small>
          </button>)}</div>
          {clip && <>
            <h3>Evidence timeline</h3>
            <div className="ec-track">{detail.clips.map(c=><button key={c.id} aria-pressed={c===clip} onClick={()=>select(c.id)}>
              {stamp(c)}<small>{c.camera_name}</small></button>)}</div>
            <h3>Notes</h3>
            <p className="ec-note">{clip.note||'No note for this clip.'}</p>
          </>}
        </>}
      </section>
      <aside aria-label="Actions" className="echo-panel ec-actions">
        <h2>Actions</h2>
        {clip && <>
          <p>{clip.camera_name}<br/>{clock(clip.start_ms)} – {clock(clip.end_ms)}</p>
          <button className="ec-primary" disabled={!clip.available} onClick={()=>open('Play clip')}>Play clip</button>
          <button onClick={()=>open('Edit clip')}>Edit clip</button>
          <button onClick={()=>open('Remove clip')}>Remove clip</button>
        </>}
        <a href="#/search"><Icon name="search"/>Find footage</a>
        {detail && <><button onClick={()=>open('Rename collection')}>Rename collection</button>
          <button onClick={()=>open('Delete collection')}>Delete collection</button></>}
      </aside>
    </div>
    {action==='Play clip' ? clip?.available && clip.id===selected && <Player key={clip.id} clip={clip} close={()=>setAction(undefined)}/> :
      action && <Dialog title={action} close={()=>setAction(undefined)} submit={submit} error={error} busy={busy}
        action={action==='New collection'?'Create collection':action==='Delete collection'?'Delete permanently':action==='Remove clip'?'Remove reference':'Save changes'}>
        {action==='New collection'||action==='Rename collection'?<Name value={name} change={setName}/>:
          action==='Edit clip'?<><Destination folders={folders} value={dest} change={setDest}/><Note value={note} change={setNote}/></>:
          <p>{action==='Remove clip'?'Remove this clip and its note?':'Delete this collection including all its references and notes?'} Original recordings will remain unchanged.</p>}
      </Dialog>}
  </main>;
}
