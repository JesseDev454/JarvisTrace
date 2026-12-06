import { useRef, type ReactNode } from 'react';

const paths = {
  upload: <><path d="M12 16V3m-4 4 4-4 4 4M4 14v6h16v-6" /></>,
  search: <><circle cx="10.5" cy="10.5" r="6.5" /><path d="m16 16 4.5 4.5" /></>,
  camera: <><path d="M3 6h12v12H3zM15 10l6-4v12l-6-4" /></>,
  clock: <><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></>,
  account: <><circle cx="12" cy="8" r="3.5" /><path d="M4 21v-2a5 5 0 0 1 5-5h6a5 5 0 0 1 5 5v2" /></>,
  lock: <><rect x="5" y="10" width="14" height="11" /><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 4v3" /></>,
  alert: <><path d="m12 3 10 18H2zM12 9v5m0 3v1" /></>,
};

export function Icon({ name }: { name: keyof typeof paths }) {
  return <svg className="jt-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>;
}

export function Brand() {
  return <a className="jt-brand" href="#/search" aria-label="JarvisTrace home">
    <svg viewBox="0 0 32 32" aria-hidden="true"><path fill="currentColor" fillRule="evenodd" d="M16 0 32 16 16 32 0 16Zm0 7-9 9 9 9 9-9Z" /><path fill="currentColor" d="m16 11 5 5-5 5-5-5z" /></svg>
    <span><strong>JarvisTrace</strong><small>Visual intelligence</small></span>
  </a>;
}

export function AccountMenu({ name, role, children }: { name: string; role: string; children: ReactNode }) {
  const menu = useRef<HTMLDetailsElement>(null);
  const trigger = useRef<HTMLElement>(null);
  return <details ref={menu} className="jt-account" onBlur={(event) => {
    if (!event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false;
  }} onKeyDown={(event) => {
    if (event.key !== 'Escape') return;
    event.preventDefault();
    event.currentTarget.open = false;
    trigger.current?.focus();
  }}>
    <summary ref={trigger} aria-label="Account"><Icon name="account" /></summary>
    <div className="jt-account-sheet" onClick={(event) => {
      if (event.target instanceof Element && event.target.closest('a, button') && menu.current) {
        menu.current.open = false;
        trigger.current?.focus();
      }
    }}>
      <strong>{name}</strong>
      <small>{role}</small>
      {children}
    </div>
  </details>;
}

type FeedbackProps =
  | { kind: 'loading' | 'error'; children: ReactNode }
  | { kind: 'empty' | 'restricted'; title: string; children: ReactNode; action?: ReactNode };

export function Feedback(props: FeedbackProps) {
  if (props.kind === 'loading') return <div className="state-panel loading-panel" role="status"><span className="spinner" aria-hidden="true" />{props.children}</div>;
  if (props.kind === 'error') return <p role="alert" className="notice notice-error jt-error"><Icon name="alert" />{props.children}</p>;
  if (!('title' in props)) return null;
  return <section className="state-panel empty-panel">
    <span className="state-icon"><Icon name={props.kind === 'restricted' ? 'lock' : 'search'} /></span>
    <h2>{props.title}</h2>
    <p>{props.children}</p>
    {props.action}
  </section>;
}
