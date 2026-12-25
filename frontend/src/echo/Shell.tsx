import { useState } from 'react';
import { Icon } from '../foundation';

export const echoEnabled = import.meta.env.VITE_ECHO_V2 === '1';
export type Recent = { text: string; when: number };

const paths = {
  person:'M16 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0M4 21a8 8 0 0 1 16 0',
  lock:'M5 10h14v11H5zM8 10V7a4 4 0 1 1 8 0v3',
  mail:'M2 5h20v14H2zM2 6l10 7 10-7',
  camera:'M3 6h12v12H3zM15 10l6-4v12l-6-4',
  display:'M2 4h20v13H2zM12 17v4M8 21h8',
  upload:'M12 16V3M6 9l6-6 6 6M3 16v5h18v-5',
  eye:'M2 12Q12-3 22 12Q12 27 2 12M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  hidden:'M3 3l18 18M9 5q7-2 13 7l-3 4M5 8l-3 4q6 9 14 7M10 10a3 3 0 0 0 4 4',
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
