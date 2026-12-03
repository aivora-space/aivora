import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { ShieldCheck, CircleAlert, Cpu, LoaderCircle, ArrowUpRight } from 'lucide-react';
import logo from './assets/aivora-logo.svg';
import { engine } from './services/engine.js';
import { createSession } from './state/session.js';
import { bytesLabel, label } from './state/contracts.js';
import { Message } from './components/UI.jsx';
import Workspace from './views/Workspace.jsx';
import PredictionReport from './views/PredictionReport.jsx';
import ClassificationReport from './views/ClassificationReport.jsx';

export default function App() {
    const [controller] = useState(()=>createSession(engine));
    const state=useSyncExternalStore(controller.subscribe,controller.getSnapshot);
    const content=useRef(null), lastView=useRef('workspace');
    useEffect(()=>{void controller.start();},[controller]);
    useEffect(()=>{
        if(lastView.current===state.view)return;
        lastView.current=state.view;
        // Focus the new page heading after navigation; editors remain mounted.
        const heading=content.current?.querySelector('.view:not([hidden]) h1');
        if(heading){heading.tabIndex=-1;heading.focus({preventScroll:true});}
    },[state.view]);
    useEffect(()=>{
        function onKey(e){
            if(e.defaultPrevented||e.repeat||e.isComposing)return;
            if(e.target instanceof Element&&e.target.closest('.monaco-editor'))return;
            if((e.metaKey||e.ctrlKey)&&e.key==='Enter'&&state.view==='workspace') {e.preventDefault();void controller.run();}
        }
        window.addEventListener('keydown',onKey);return()=>window.removeEventListener('keydown',onKey);
    },[controller,state.view]);
    const d=state.info;
    return <div className="studio-shell">
        <header className="app-header"><button className="brand-lockup" onClick={()=>controller.navigate('workspace')} aria-label="Aivora Studio workspace"><img src={logo} alt=""/><span><b>Aivora <em>AI.</em></b><small>STUDIO / SOVEREIGN ENGINE</small></span></button>
            <div className="header-status"><span className="header-model">{d?`${d.experiment_id} / ${label(d.model_family).toUpperCase()}`:'NATIVE ENGINE'}</span><span className={`ready-status ${d?'ready':''}`} role="status">{d?<ShieldCheck size={16}/>:state.busy?<LoaderCircle className="spin" size={16}/>:<CircleAlert size={16}/>} {d?'VERIFIED LOCAL':state.busy?'INITIALIZING':'UNAVAILABLE'}</span></div></header>
        <div className="app-body" ref={content}>
            <Message error={state.error} notice={state.notice} dismiss={controller.dismiss}/>
            {!d&&!state.busy&&<div className="engine-retry"><button className="button primary" onClick={controller.refresh}>Retry engine status <ArrowUpRight size={16}/></button></div>}
            <Workspace state={state} controller={controller} hidden={state.view!=='workspace'}/>
            {state.view==='prediction'&&state.analysis&&<PredictionReport key={state.analysis.analysis_id} {...{state,controller}}/>}
            {state.view==='classification'&&state.analysis&&<ClassificationReport key={state.analysis.analysis_id} {...{state,controller}}/>}
        </div>
        <footer className="status-bar"><span><Cpu size={14}/> SOVEREIGN ENGINE <i/> LOCAL INFERENCE</span><span>{d?`${bytesLabel(d.artifact_bytes+d.vocabulary_bytes)} MODEL + VOCAB / ${d.development?'DEVELOPMENT':'RELEASE'}`:'ENGINE NOT READY'}<i/> NO REMOTE API</span></footer>
    </div>;
}
