import { Heading, Panel, Metric, ReportBar, Provenance, Tip } from '../components/UI.jsx';
import { ScoreGauge, DecisionBoundary, TimingBreakdown } from '../charts/PredictionCharts.jsx';
import { decision, bytesLabel } from '../state/contracts.js';
export default function PredictionReport({ state, controller }) {
    const a = state.analysis, p = a.prediction, d = a.deployment;
    return <main className="report view" aria-label="Prediction report">
        <ReportBar {...{controller,busy:state.busy}} onExport={()=>controller.exportReport(false)}/>
        <Heading index="01 / NUMERICAL INTELLIGENCE" title="Prediction report" subtitle="The numerical decision, execution profile and verified model identity."/>
        <div className="report-grid prediction-top">
            <section className="panel gauge-panel"><div className="panel-head"><div><div className="eyebrow">01 / NATIVE OUTPUT</div><h2>Similarity score</h2></div><Tip text="The raw score is mapped to a percentage for readability. It does not measure copied lines or necessarily a calibrated probability."/></div><ScoreGauge score={p.score}/><p className="gauge-caption">Model output · Native inference</p></section>
            <Panel index="02 / DECISION" title={decision(p)} className="decision-panel" aside={<Tip text="The displayed class is returned directly by the model. Threshold comparison is inclusive at equality."/>}><DecisionBoundary prediction={p}/><div className="metric-grid"><Metric name="Signed margin" value={`${p.signed_margin>=0?'+':''}${p.signed_margin.toFixed(6)}`} help="Score minus the native threshold."/><Metric name="Class identifier" value={p.class_id} help="1 = similar, 0 = not similar."/></div></Panel>
        </div>
        <div className="report-grid"><Panel index="03 / COMPUTATION" title="Execution profile"><TimingBreakdown timings={a.timings_ns}/><p className="small muted">Single local execution, not an official benchmark. Native timings exclude diagnostics and UI.</p></Panel>
            <Panel index="04 / PRECISION" title="Numerical record"><div className="metric-grid"><Metric name="Raw score" value={p.score} help="Original model score from Rust, without display rounding."/><Metric name="Logit" value={p.logit} help="Native output before the sigmoid score transformation."/><Metric name="Threshold" value={p.threshold}/><Metric name="Parity tolerance" value={p.parity_tolerance ?? 'Not supplied'} help="Predefined numerical parity tolerance, not a confidence interval."/><Metric name="Source A" value={bytesLabel(a.source_a_bytes)}/><Metric name="Source B" value={bytesLabel(a.source_b_bytes)}/></div></Panel></div>
        <Panel index="05 / PROVENANCE" title="Verified deployment" aside={<span className="tag">{d.experiment_id}</span>}><Provenance info={d}/></Panel>
        <details className="raw-json"><summary>Raw native response / schema v{a.schema_version}</summary><pre tabIndex={0}>{JSON.stringify(a,null,2)}</pre></details>
        <p className="disclaimer">Similarity is not proof of plagiarism. The classifier is an analytical aid, not a determination of intent.</p>
    </main>;
}
