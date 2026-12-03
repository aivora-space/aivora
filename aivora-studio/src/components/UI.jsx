import { useId, useState } from 'react';
import { ArrowLeft, ArrowUpRight, Download, Info, X, AlertCircle, LoaderCircle } from 'lucide-react';
import { duration, label } from '../state/contracts.js';

export function Tip({ text }) {
    const id = useId(), [open, setOpen] = useState(false);
    return <span className="tip" onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>
        <button type="button" className="tip-trigger" aria-label="Explanation" aria-describedby={id}
            aria-expanded={open} onClick={() => setOpen(true)} onFocus={() => setOpen(true)} onBlur={() => setOpen(false)}
            onKeyDown={e => { if (e.key === 'Escape') setOpen(false); }}>
            <Info size={15} aria-hidden="true" />
        </button>
        <span id={id} role="tooltip" className={`tip-content ${open ? 'tip-open' : ''}`}>{text}</span>
    </span>;
}
export function Heading({ index, title, subtitle, children }) {
    return <div className="page-heading"><div><div className="eyebrow">{index}</div>
        <h1>{title}<span className="pink">.</span></h1><p>{subtitle}</p></div>{children}</div>;
}
export function Panel({ title, index, children, className = '', aside }) {
    return <section className={`panel ${className}`}><header className="panel-head"><div>
        {index && <div className="eyebrow">{index}</div>}<h2>{title}</h2></div>{aside}</header>{children}</section>;
}
export function Metric({ name, value, help, children }) {
    return <div className="metric"><div className="metric-label">{name}{help && <Tip text={help}/>}</div>
        <div className="metric-value">{value}</div>{children}</div>;
}
export function ReportBar({ controller, busy, onExport, include, setInclude, diagnostic = false }) {
    return <div className="report-bar"><button className="button secondary" onClick={() => controller.navigate('workspace')}><ArrowLeft size={16}/> Workspace</button>
        <div className="report-actions">{diagnostic && <label className="check-label"><input type="checkbox" checked={include} onChange={e => setInclude(e.target.checked)} disabled={!!busy}/> Include derived representation <Tip text="Token IDs and feature values may reveal information about your code. Export them only when intended."/></label>}
        <button className="button primary" onClick={onExport} disabled={!!busy}><Download size={16}/> Export JSON</button></div></div>;
}
export function Message({ error, notice, dismiss }) {
    if (!error && !notice) return null;
    return <div className={`message ${error ? 'failure' : 'success'}`} role={error ? 'alert' : 'status'}>
        {error ? <AlertCircle size={16}/> : <ArrowUpRight size={16}/>}
        <div>{error ? error.message : notice}{error && <small>{error.code}</small>}</div>
        <button className="icon-button" aria-label="Dismiss notification" onClick={dismiss}><X size={16}/></button></div>;
}
export function Loading({ text }) { return <div className="loading" role="status"><LoaderCircle className="spin" size={24}/><span>{text}</span></div>; }
export function Provenance({ info }) {
    return <dl className="data-list">
        {[[ 'Experiment', info.experiment_id ], ['Model family', label(info.model_family)], ['Representation', label(info.representation)], ['Parameters', info.parameter_count.toLocaleString('en-US')], ['Artifact size', `${info.artifact_bytes.toLocaleString('en-US')} B`], ['Vocabulary size', `${info.vocabulary_bytes.toLocaleString('en-US')} B`], ['Integrity', info.artifact_verified ? 'Verified' : 'Unverified'], ['Deployment', info.development ? 'Development / provisional' : 'Release']].map(([k,v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
        <div className="digest"><dt>Artifact SHA-256</dt><dd>{info.artifact_sha256}</dd></div>
        {info.vocabulary_digest && <div className="digest"><dt>Canonical vocabulary digest</dt><dd>{info.vocabulary_digest}</dd></div>}
    </dl>;
}
export function NativeTiming({ value }) { return <span title={`${value.toLocaleString('en-US')} nanoseconds`}>{duration(value)}</span>; }
