import { useId } from 'react';
import { percent, duration, timingSegments, decision } from '../state/contracts.js';
import { Tip } from '../components/UI.jsx';
export function ScoreGauge({ score }) {
    const id = useId();
    return <div className="gauge-wrap"><svg viewBox="0 0 320 202" className="score-gauge" role="img" aria-labelledby={id}><title id={id}>Native model score {percent(score)}</title>
        <path d="M34 164 A126 126 0 0 1 286 164" pathLength="100" fill="none" stroke="currentColor" opacity=".16" strokeWidth="20"/>
        <path className="gauge-arc" d="M34 164 A126 126 0 0 1 286 164" pathLength="100" fill="none" stroke="currentColor" strokeWidth="20" strokeDasharray={`${score * 100} 100`} style={{'--arc': `${score * 100} 100`}}/>
        {Array.from({length:11},(_,i)=>{ const a=Math.PI*i/10;return <line key={i} x1={160-145*Math.cos(a)} y1={164-145*Math.sin(a)} x2={160-138*Math.cos(a)} y2={164-138*Math.sin(a)} stroke="currentColor" opacity=".7"/>;})}
        <text x="160" y="135" textAnchor="middle" className="gauge-number" fill="currentColor">{percent(score)}</text><text x="160" y="156" textAnchor="middle" className="gauge-label" fill="currentColor">NATIVE SCORE</text>
        <text x="25" y="188" className="gauge-label" fill="currentColor">0.00</text><text x="295" y="188" textAnchor="end" className="gauge-label" fill="currentColor">1.00</text></svg></div>;
}
export function DecisionBoundary({ prediction: p }) {
    const id = useId();
    return <div className="boundary"><svg viewBox="0 0 400 114" role="img" aria-labelledby={id}><title id={id}>Score {p.score}, threshold {p.threshold}, native decision {decision(p)}</title>
        <rect x="20" y="41" width="360" height="18" rx="2" fill="var(--surface-secondary)"/>
        <rect x={20 + p.threshold*360} y="41" width={(1-p.threshold)*360} height="18" fill="var(--brand-tint)"/>
        {Array.from({length:11},(_,i)=><line key={i} x1={20+i*36} x2={20+i*36} y1="64" y2="70" stroke="var(--graphite)"/>)}
        <line x1={20+p.threshold*360} x2={20+p.threshold*360} y1="24" y2="76" stroke="var(--carbon)" strokeDasharray="4 3" strokeWidth="1.5"/>
        <circle className="marker" cx={20+p.score*360} cy="50" r="7" fill="var(--brand-hover)" stroke="white" strokeWidth="2"/>
        <text x="20" y="90" className="svg-mono" fill="var(--graphite)">0.0</text><text x="380" y="90" textAnchor="end" className="svg-mono" fill="var(--graphite)">1.0</text>
        <text x="20" y="15" className="svg-mono" fill="var(--graphite)">DECISION SPACE</text></svg>
        <div className="boundary-legend"><span><i className="legend-square threshold"/> Threshold <b>{p.threshold.toFixed(6)}</b></span><span><i className="legend-square score"/> Score <b>{p.score.toFixed(6)}</b></span></div>
    </div>;
}
export function TimingBreakdown({ timings }) {
    const parts = timingSegments(timings);
    return <><div className="timing-total"><strong>{duration(timings.total)}</strong><span>Measured native pipeline <Tip text="Validation, representation extraction and inference measured by Rust; excludes IPC, rendering and later diagnostics. Other measured time is the residual, not a separately instrumented stage."/></span></div>
        <div className="timing-stack" role="img" aria-label={parts.map(p=>`${p.name}: ${p.value} nanoseconds`).join(', ')}>{parts.map(p=><span key={p.name} style={{width:`${timings.total ? p.value/timings.total*100 : 0}%`,background:p.color}}/>)}</div>
        <div className="timing-rows">{parts.map(p=><div key={p.name}><span><i className="legend-square" style={{background:p.color}}/>{p.name}</span><b>{duration(p.value)}</b><span className="mono muted">{timings.total ? (p.value/timings.total*100).toFixed(2) : '0.00'}%</span></div>)}</div></>;
}
