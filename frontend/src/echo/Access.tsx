import {useState, type ReactNode} from 'react';
import type {AdminScreen} from '../administration';
import {EchoBrand, Glyph} from './Shell';

const steps=['System check','Storage','Administrator','Cameras','Finish'];
function Progress({step}:{step:number}){
  return <ol className="ea-progress" aria-label="Setup steps">{steps.map((name,i)=>
    <li key={name} aria-current={step===i?'step':undefined}><span>{i+1}</span>{name}</li>)}</ol>;
}

export function Access({setup,theme,children}:{setup:boolean;theme:string;children:ReactNode}){
  const [step,setStep]=useState(0);
  return <main className="echo ea-access" data-screen="access" data-theme={theme}>
    {!setup?<div className="ea-login">
      <span className="wave" aria-hidden="true"/>
      <div className="ea-brand">JARVIS <span>TRACE</span></div>
      <small>Visual intelligence system</small>
      <h1 aria-label="Sign in to JarvisTrace">Sign in to your account</h1>
      {children}
      <p>Need access? Contact your administrator.</p>
    </div>:<div className="ea-wizard">
      <header><EchoBrand/></header>
      <Progress step={step}/>
      <div aria-live="polite">
        <section className="ea-card">
          <small>Step {step+1} of 5</small>
          {step===0?<><h1>System check</h1><p>Prepare your first JarvisTrace workspace.</p>
            <dl><dt>Account service</dt><dd>Ready for setup</dd>
            <dt>Hardware and recording checks</dt><dd>Unavailable before sign-in</dd></dl></>:
          step===1?<><h1>Storage</h1><p>Recordings stay on the server configured for this workspace.</p>
            <dl><dt>Folder and retention</dt><dd>Managed on the server</dd>
            <dt>Free space</dt><dd>Check on the recording computer</dd></dl></>:
          <><h1>Set up your administrator account</h1>{children}</>}
        </section>
        {step<2 && <footer className="ea-card">
          {step===1 && <button onClick={()=>setStep(0)}>Back</button>}
          <button className="ea-primary" onClick={()=>setStep(step+1)}>Next</button>
        </footer>}
      </div>
    </div>}
  </main>;
}

export function PasswordToggle({visible,toggle}:{visible:boolean;toggle:()=>void}){
  return <button type="button" aria-label={visible?'Hide password':'Show password'} onClick={toggle}>
    <Glyph name={visible?'eye':'hidden'}/></button>;
}

const links=[
  ['settings','Preferences','display'],['camera-settings','Camera configuration','camera'],
  ['users','Users & access','lock'],['processing','Processing queue','layers'],
  ['import','Upload recording','upload'],['account','Your account','person']
] as const;

export function Management({screen,admin,children}:{screen:AdminScreen;admin:boolean;children:ReactNode}){
  return <div className="ea-layout">
    <nav aria-label="Workspace settings"><h2>Settings</h2>
      {links.filter(([key])=>admin || key==='account'||key==='settings').map(([key,text,icon])=>
        <a key={key} href={'#/'+key} aria-current={screen===key?'page':undefined}><Glyph name={icon}/>{text}</a>)}
    </nav>
    <div className="ea-content">{children}</div>
  </div>;
}

export function FinishSetup({children,done}:{children:ReactNode;done:()=>void}){
  const [finish,setFinish]=useState(false);
  return <div className="ea-finish">
    <Progress step={finish?4:3}/>
    {finish?<section className="ea-card"><h1>Administrator created</h1>
      <p>You can add or update cameras in Settings. Check each feed before relying on recordings.</p>
      <button onClick={()=>setFinish(false)}>Back</button>
      <button className="ea-primary" onClick={done}>Open workspace</button>
    </section>:<>{children}<footer className="ea-card"><span>You can add cameras later.</span>
      <button className="ea-primary" onClick={()=>setFinish(true)}>Continue to finish</button></footer></>}
  </div>;
}
