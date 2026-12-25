import { useState } from 'react';
import { Icon } from '../foundation';

export const echoEnabled = import.meta.env.VITE_ECHO_V2 === '1';
export type Recent = { text: string; when: number };

const paths = {
  folder: 'M3 5h7l2 2h9v13H3z',
  layers: 'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  archive: 'M3 4h18v4H3zM5 8v12h14V8M10 12h4',
  date: 'M4 5h16v16H4zM8 3v4m8-4v4M4 10h16',
  history: 'M3 4v6h6M3 10a9 9 0 1 1 1 7M12 7v6l4 2',
  arrow: 'M5 9l7 7 7-7',
  enter: 'M20 5v9H4m5-5-5 5 5 5',
  close: 'M6 6l12 12M18 6 6 18',
};
export function Glyph({name}:{name:keyof typeof paths}) {
  return <svg className="jt-icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><path d={paths[name]}/></svg>;
}

export function EchoBrand({hero=false}:{hero?:boolean}) {
  const mark = <><span className="wave" aria-hidden="true" /><span className="wordmark">
    {hero && <small>Visual intelligence system</small>}
    <span>JARVIS <b>TRACE</b></span>{hero && <i>Search the memory of a building.</i>}
  </span></>;
  return hero ? <div className="echo-hero">{mark}</div> :
    <a className="echo-brand" href="#/search" aria-label="JarvisTrace home">{mark}<i>Search the memory of a building.</i></a>;
}

export function useTheme() {
  const [light, setLight] = useState(() => {
    try { return echoEnabled && localStorage.getItem('jt.theme') === 'light'; } catch { return false; }
  });
  const theme = light ? 'light' : 'dark';
  const toggle = <button type="button" onClick={() => {
    try { localStorage.setItem('jt.theme', light ? 'dark' : 'light'); } catch { /* private browsing */ }
    setLight(!light);
  }}>Use {light ? 'dark' : 'light'} theme</button>;
  return {theme, toggle};
}

export function Suggestions({recent,clear,choose}:{recent:Recent[];clear:()=>void;choose:(value:string)=>void}) {
  const items = recent.length ? recent : ['Black backpack','Water bottle','Bag beside a chair'].map(text=>({text,when:0}));
  return <section className="echo-recent">
    <header><Glyph name="history"/><h2>{recent.length ? 'Recent searches' : 'Example searches'}</h2>
      {!!recent.length && <button type="button" onClick={clear}>Clear all</button>}</header>
    <ul>{items.map(({text,when})=><li key={text}><button type="button" onClick={()=>choose(text)}>
      <Icon name="search"/><span>{text}</span>{!!when && <time dateTime={new Date(when).toISOString()}>{new Date(when).toLocaleString(undefined,{month:'short',day:'numeric',hour:'numeric',minute:'2-digit'})}</time>}
    </button></li>)}</ul>
  </section>;
}
