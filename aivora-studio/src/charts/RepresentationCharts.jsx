import { useId, useMemo, useState } from 'react';
import { Tip } from '../components/UI.jsx';
import { label } from '../state/contracts.js';

const COLS = 32;
/** Actual token IDs/mask cells. Arrow keys move an inspectable cursor. */
export function SequenceGrid({ sequence, side, mode, kernel }) {
    const values = mode === 'tokens' ? sequence.token_ids : sequence.valid_window_mask;
    const [selected, setSelected] = useState(0);
    const index = Math.min(selected, values.length - 1), id = useId();
    const rows = Math.ceil(values.length/COLS);
    const color = value => mode === 'mask' ? (value ? 'var(--brand-accent)' : 'var(--surface-secondary)') : value === 0 ? 'var(--surface-secondary)' : value === 1 ? 'var(--unknown-color)' : 'var(--brand-hover)';
    function key(e) {
        let next;
        if(e.key==='ArrowRight') next=index+1;
        else if(e.key==='ArrowLeft') next=index-1;
        else if(e.key==='ArrowDown') next=index+COLS;
        else if(e.key==='ArrowUp') next=index-COLS;
        else if(e.key==='Home') next=0;
        else if(e.key==='End') next=values.length-1;
        else return;
        e.preventDefault(); setSelected(Math.max(0, Math.min(values.length-1,next)));
    }
    const val = values[index];
    const desc = mode === 'tokens' ? `Token ID ${val} · ${val===0?'PAD':val===1?'UNK':'learned vocabulary entry'}` : `Window ${index}–${index+kernel-1} · ${val?'valid':'excluded'}`;
    return <section className="sequence-card"><div className="sequence-title"><span className="eyebrow">SOURCE {side} / {mode === 'tokens'?'ENCODING':'VALID WINDOWS'}</span><span className="tag">{values.length} positions</span></div>
        <svg className="sequence-grid" viewBox={`0 0 ${COLS*10} ${rows*10}`} tabIndex={0} role="group" aria-label={`Source ${side} ${mode} grid; use arrow keys to inspect cells`} aria-describedby={id} onKeyDown={key}>
            {values.map((value,i)=><rect key={i} x={(i%COLS)*10+1} y={Math.floor(i/COLS)*10+1} width="8" height="8" rx=".7" fill={color(value)} className="token-cell" onPointerEnter={()=>setSelected(i)} onClick={()=>setSelected(i)}/>)}
            {sequence.truncated && <line x1="0" x2={COLS*10} y1="160" y2="160" stroke="var(--carbon)" strokeWidth="1.2" strokeDasharray="4 2" pointerEvents="none"/>}
            <rect x={(index%COLS)*10+.25} y={Math.floor(index/COLS)*10+.25} width="9.5" height="9.5" rx="1" fill="none" stroke="var(--carbon)" strokeWidth="1.4" pointerEvents="none"/>
        </svg><div id={id} className="token-readout" aria-live="polite"><span>INDEX {String(index).padStart(4,'0')} / ZERO-BASED</span><strong>{desc}</strong></div>
        <div className="sequence-stats"><div><b>{sequence.retained_tokens}</b><span>Retained</span></div><div><b>{sequence.padding_tokens}</b><span>Padding</span></div><div><b>{sequence.unknown_tokens}</b><span>Unknown</span></div><div><b>{sequence.valid_windows}</b><span>Valid windows</span></div></div>
        <p className="small muted">{sequence.truncated?'Truncated: first and last 512 tokens retained; two seam-crossing convolution windows are excluded.':'No truncation reported for this sequence.'}</p></section>;
}
export function TokenHistogram({ first, second }) {
    const data = useMemo(()=>{const a=Array(128).fill(0),b=Array(128).fill(0);first.token_ids.forEach(x=>{if(x!==0)a[x]++;});second.token_ids.forEach(x=>{if(x!==0)b[x]++;});return a.map((v,i)=>({id:i,a:v,b:b[i]})).filter(x=>x.id!==0&&(x.a||x.b)).sort((x,y)=>y.a+y.b-x.a-x.b||x.id-y.id);},[first,second]);
    const [all,setAll]=useState(false), max=Math.max(1,...data.flatMap(v=>[v.a,v.b]));
    return <><div className="histogram-heading"><span className="small muted">Retained token IDs only; padding excluded. Sorted by combined count.</span><button className="button secondary" onClick={()=>setAll(v=>!v)}>{all?'Top 12':'Show all'} ({data.length})</button></div>
        <div className="hist-legend"><span><i className="legend-square score"/> Source A</span><span><i className="legend-square plum"/> Source B</span></div>
        <div className="histogram">{(all?data:data.slice(0,12)).map(v=><div className="hist-row" key={v.id}><span className="mono">ID {String(v.id).padStart(3,'0')}{v.id===1?' / UNK':''}</span><div className="hist-bars"><div><span className="hist-a" style={{width:`${v.a/max*100}%`}}/></div><div><span className="hist-b" style={{width:`${v.b/max*100}%`}}/></div></div><span className="mono">{v.a} / {v.b}</span></div>)}</div>
        {!data.length&&<p>No retained non-padding tokens.</p>}</>;
}
export function Architecture({ length, kernel, experiment }) {
    const id = useId();
    return <div className="architecture"><svg viewBox="0 0 600 244" role="img" aria-labelledby={id}><title id={id}>E10 shared encoder architecture, schematic; no measured activations</title>
        <defs><pattern id={`${id}-grid`} width="18" height="18" patternUnits="userSpaceOnUse"><path d="M18 0H0V18" fill="none" stroke="white" opacity=".07"/></pattern></defs>
        <rect width="600" height="244" fill={`url(#${id}-grid)`}/>
        {[32,328].map((x,i)=><g key={x}><rect x={x} y="15" width="240" height="33" rx="3" fill="var(--dark-surface)" stroke="#656570"/><text x={x+120} y="29" textAnchor="middle" fill="white" fontSize="11">SOURCE {i===0?'A':'B'} · {length} TOKENS</text><text x={x+120} y="41" textAnchor="middle" fill="#bcbcc4" fontSize="9">ENCODED IDS + MASK</text><path d={`M${x+120} 48V62`} stroke="white" opacity=".7"/><rect x={x} y="62" width="240" height="74" rx="3" fill="var(--brand-accent)"/><text x={x+120} y="84" textAnchor="middle" fill="white" fontSize="12">SHARED ENCODER</text><text x={x+120} y="101" textAnchor="middle" fill="white" fontSize="11">Embedding {length} × 16</text><text x={x+120} y="116" textAnchor="middle" fill="white" fontSize="11">Conv1D {length-kernel+1} × 32 → Pool 32</text><path d={`M${x+120} 136V153H300V166`} fill="none" stroke="white" opacity=".65"/></g>)}
        <rect x="192" y="166" width="216" height="36" rx="3" fill="var(--brand-hover)"/><text x="300" y="188" fill="white" textAnchor="middle" fontSize="12">SYMMETRIC COMPARISON HEAD</text><path d="M300 202V214" stroke="white"/><text x="300" y="232" fill="white" textAnchor="middle" fontSize="11">{experiment} / LOGIT → SCORE → CLASS</text></svg><p>Architecture schematic only. Internal embedding vectors, convolution activations and feature attributions are not exposed by this native interface.</p></div>;
}
export function FeatureDiagram({ feature }) {
    const op=feature.operation.toLowerCase(), isCos=op.includes('cosine'), isJac=op.includes('jaccard'), isDiff=op.includes('difference')||op.includes('distance');
    // Schematic illustrations intentionally do not imply measured sets/vectors.
    const title=isCos?'Vector agreement':isJac?'Set overlap':isDiff?'Scalar difference':'Canonical operation';
    return <div className="feature-explanation"><div className="eyebrow">{feature.id} / MATHEMATICAL INSPECTOR</div><h3>{label(feature.name)}</h3><div className="feature-value">{feature.value.toFixed(6)}</div><p className="mono muted">{label(feature.orientation)} · {label(feature.operation)}</p>
        <svg viewBox="0 0 280 178" role="img" aria-label={`${title}, conceptual mathematical illustration`}>
            {isCos?<><path d="M30 20V150H260M30 120H260M30 90H260M30 60H260M60 20V150M100 20V150M140 20V150M180 20V150M220 20V150" stroke="var(--border)" fill="none"/><path d="M30 150L194 36M30 150L241 94" stroke="var(--brand-hover)" strokeWidth="3" fill="none"/><path d="M30 150L241 94" stroke="var(--brand-accent)" strokeWidth="3"/><path d="M70 122A49 49 0 0 1 77 137" fill="none" stroke="var(--carbon)" strokeDasharray="3 2"/><text x="200" y="34">A</text><text x="247" y="94">B</text><text x="83" y="126">θ</text></>:isJac?<><circle cx="105" cy="80" r="57" fill="var(--brand-hover)" opacity=".22" stroke="var(--brand-hover)"/><circle cx="175" cy="80" r="57" fill="var(--brand-accent)" opacity=".22" stroke="var(--brand-accent)"/><text x="75" y="84">A</text><text x="195" y="84">B</text><text x="140" y="84" textAnchor="middle">A ∩ B</text><text x="140" y="158" textAnchor="middle">A ∪ B</text></>:isDiff?<><text x="20" y="24">Source A</text><rect x="20" y="34" width="150" height="24" fill="var(--brand-hover)"/><text x="20" y="86">Source B</text><rect x="20" y="96" width="210" height="24" fill="var(--brand-accent)"/><path d="M170 58V143H230V120" stroke="var(--carbon)" fill="none" strokeDasharray="3 2"/><text x="200" y="160" textAnchor="middle">Difference</text></>:<><rect x="20" y="28" width="96" height="36" fill="var(--brand-tint)"/><rect x="164" y="28" width="96" height="36" fill="var(--brand-tint)"/><text x="68" y="50" textAnchor="middle">A</text><text x="212" y="50" textAnchor="middle">B</text><path d="M68 64V90H140M212 64V90H140V107" fill="none" stroke="var(--carbon)"/><rect x="80" y="107" width="120" height="36" fill="var(--brand-accent)"/><text x="140" y="130" textAnchor="middle" fill="white">Metric</text></>}
        </svg><div className="formula">{isCos?'cos(A, B) = (A · B) / (‖A‖ ‖B‖)':isJac?'J(A, B) = |A ∩ B| / |A ∪ B|':isDiff?'Normalized scalar difference':'Canonical representation metric'}</div><p className="small muted">Conceptual illustration, not a measured projection. See the canonical definition for edge cases and normalization.</p><p>{feature.description}</p><Tip text="This is a model input, not a contribution or causal explanation of the classifier decision."/></div>;
}
