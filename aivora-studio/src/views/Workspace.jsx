import { useCallback, useState } from 'react';
import { ArrowUpRight, ArrowLeftRight, FlaskConical, ScanLine, LoaderCircle, ShieldCheck } from 'lucide-react';
import SourceEditor from '../components/SourceEditor.jsx';
import { Heading, Tip } from '../components/UI.jsx';
import { sourceProblem, percent, decision, duration } from '../state/contracts.js';
export default function Workspace({ state, controller, hidden }) {
    const [ready, setReady] = useState([false, false]);
    const onReady = useCallback(index => setReady(old => old.map((v,i) => i === index ? true : v)), []);
    const maximum = state.info?.max_source_bytes ?? 65536;
    const problem = state.sources.map(s => sourceProblem(s.text, maximum));
    const blocked = !!state.busy || !state.info || !ready.every(Boolean) || problem.some(Boolean);
    const p = state.analysis?.prediction;
    return <main className="workspace view" hidden={hidden} aria-label="Comparison workspace">
        <Heading index="00 / WORKSPACE — SOURCE INTELLIGENCE" title="Similarity analysis" subtitle="Compare Python source code. Your intelligence stays on your device.">
            <div className="workspace-index" aria-hidden="true">00<ArrowUpRight/></div>
        </Heading>
        <div className="workspace-toolbar"><span className="mono muted"><ShieldCheck size={15}/> LOCAL SOURCE ONLY</span>
            <div className="toolbar-actions"><button className="button secondary" onClick={controller.example} disabled={!!state.busy}><FlaskConical size={15}/> Load example</button><button className="button secondary" onClick={controller.swap} disabled={!!state.busy}><ArrowLeftRight size={15}/> Swap</button></div></div>
        <div className="editors">{state.sources.map((source,index) => <SourceEditor key={index} {...{source,index,maximum,controller,onReady}} busy={state.busy}/>)}</div>
        <div className="analysis-controls"><div className="analysis-hint"><span className="mono">64 KiB MAX / SOURCE · NO CODE EXECUTION</span><span aria-live="polite">{state.busy === 'analysis' ? 'Running native inference…' : !state.info ? 'Waiting for verified engine.' : problem.some(Boolean) ? problem.map((v,i)=>v ? `Source ${i===0?'A':'B'}: ${v}` : null).filter(Boolean).join(' ') : !ready.every(Boolean) ? 'Loading local editors…' : state.analysis ? `Analysis complete · ${duration(state.analysis.timings_ns.total)}` : 'Ready to compare.'}</span></div>
            <button className="button primary run-button" disabled={blocked} onClick={controller.run}>{state.busy === 'analysis' ? <LoaderCircle className="spin" size={18}/> : <ScanLine size={18}/>} {state.busy === 'analysis' ? 'Analyzing…' : 'Run analysis'}<kbd>⌘/Ctrl ↵</kbd></button></div>
        <div className="result-grid" aria-live="polite">
            <section className="result-card result-pink"><div className="result-head"><span>01 / MODEL SCORE</span><Tip text="The model's score expressed as a percentage. It is not a percentage of copied lines or necessarily a calibrated probability."/></div>
                <button className="result-link" disabled={!p || !!state.busy} onClick={() => controller.navigate('prediction')} aria-label="Open prediction report"><div><strong key={state.analysis?.analysis_id}>{p ? percent(p.score) : '—'}</strong><span>{p ? 'Explore native prediction' : 'Run an analysis to reveal the score'}</span></div><ArrowUpRight size={24}/></button>
                <div className="result-track" aria-hidden="true"><span style={{width: `${p ? p.score * 100 : 0}%`}}/></div></section>
            <section className="result-card result-dark"><div className="result-head"><span>02 / CLASSIFICATION</span><Tip text="The native class compares the score with its verified decision threshold. A feature or sequence report describes model inputs, not causal attribution."/></div>
                <button className="result-link" disabled={!p || !!state.busy} onClick={() => controller.navigate('classification')} aria-label="Open classification and representation report"><div><strong key={state.analysis?.analysis_id}>{p ? decision(p) : '—'}</strong><span>{p ? 'Explore the representation' : 'Native model decision'}</span></div><ArrowUpRight size={24}/></button>
                <div className="result-track threshold-track" aria-hidden="true"><span style={{width: `${p ? p.score * 100 : 0}%`}}/>{p && <i style={{left:`${p.threshold*100}%`}}/>}</div></section>
        </div>
        <p className="disclaimer">Similarity is not proof of plagiarism. Use the result as evidence for human review.</p>
    </main>;
}
