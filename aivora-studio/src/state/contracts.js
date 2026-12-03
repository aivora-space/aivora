/** Presentation boundary for schema v1. Never manufacture a prediction. */
export const byteLength = (text) => new TextEncoder().encode(text).length;
export const percent = (n) => `${(n * 100).toFixed(2)}%`;
export const duration = (ns) => ns >= 1e9 ? `${(ns / 1e9).toFixed(3)} s`
    : ns >= 1e6 ? `${(ns / 1e6).toFixed(3)} ms`
    : ns >= 1e3 ? `${(ns / 1e3).toFixed(2)} µs` : `${ns} ns`;
export const bytesLabel = (n) => n >= 1024 ? `${(n / 1024).toFixed(2)} KiB` : `${n} B`;
export const label = (name) => String(name).replaceAll('_', ' ');
export const decision = (p) => p.class_id === 1 ? 'Similar' : 'Not similar';
const finite = Number.isFinite;
const unit = n => finite(n) && n >= 0 && n <= 1;
const integer = n => Number.isSafeInteger(n) && n >= 0;
const hash = x => typeof x === 'string' && /^[0-9a-f]{64}$/.test(x);
function requireValue(ok) {
    if (!ok) throw { code: 'STUDIO_UI_CONTRACT', message: 'The native response is incompatible with this version of Studio.' };
}
export function validateInfo(v) {
    requireValue(v?.schema_version === 1 && v.artifact_verified === true &&
        /^E(0[1-9]|10)$/.test(v.experiment_id) && typeof v.model_family === 'string' &&
        typeof v.representation === 'string' && unit(v.threshold) && hash(v.artifact_sha256) &&
        (v.vocabulary_digest === null || hash(v.vocabulary_digest)) &&
        [v.parameter_count, v.artifact_bytes, v.vocabulary_bytes, v.max_source_bytes].every(integer) &&
        v.max_source_bytes > 0 && typeof v.development === 'boolean');
    return v;
}
export function timingSegments(t) {
    return [
        { name: 'Source validation', value: t.validate, color: 'var(--graphite)' },
        { name: 'Representation', value: t.represent, color: 'var(--brand-accent)' },
        { name: 'Native inference', value: t.infer, color: 'var(--brand-hover)' },
        { name: 'Other measured time', value: t.total - t.validate - t.represent - t.infer, color: 'var(--border)' },
    ];
}
export function validateAnalysis(v, info, a, b) {
    const p = v?.prediction, t = v?.timings_ns;
    requireValue(v?.schema_version === 1 && typeof v.analysis_id === 'string' && v.analysis_id.length > 0);
    const d = validateInfo(v.deployment);
    requireValue(d.artifact_sha256 === info.artifact_sha256 && d.experiment_id === info.experiment_id &&
        d.vocabulary_digest === info.vocabulary_digest && d.threshold === info.threshold &&
        p && unit(p.score) && unit(p.threshold) && p.threshold === d.threshold && finite(p.logit) &&
        [0, 1].includes(p.class_id) && finite(p.signed_margin) &&
        (p.parity_tolerance === null || (finite(p.parity_tolerance) && p.parity_tolerance >= 0)) &&
        t && [t.validate, t.represent, t.infer, t.total].every(integer) &&
        t.validate + t.represent + t.infer <= t.total &&
        v.source_a_bytes === byteLength(a) && v.source_b_bytes === byteLength(b));
    return v;
}
function sequenceOk(s, length, kernel) {
    return s && Array.isArray(s.token_ids) && s.token_ids.length === length &&
        s.token_ids.every(n => integer(n) && n <= 127) &&
        Array.isArray(s.valid_window_mask) && s.valid_window_mask.length === length - kernel + 1 &&
        s.valid_window_mask.every(v => typeof v === 'boolean') &&
        [s.retained_tokens, s.padding_tokens, s.unknown_tokens, s.valid_windows].every(integer) &&
        s.retained_tokens + s.padding_tokens === length && s.unknown_tokens <= s.retained_tokens &&
        s.valid_windows === s.valid_window_mask.filter(Boolean).length &&
        s.retained_tokens === s.token_ids.filter(n => n !== 0).length &&
        s.unknown_tokens === s.token_ids.filter(n => n === 1).length &&
        typeof s.truncated === 'boolean';
}
export function validateDiagnostic(v, analysis) {
    requireValue(v?.schema_version === 1 && v.analysis_id === analysis.analysis_id &&
        v.reconstruction === 'canonical_reconstruction' && integer(v.diagnostic_ns));
    const r = v.representation;
    requireValue(r && integer(r.payload_bytes));
    if (r.kind === 'sequence_pair') {
        requireValue(analysis.deployment.representation === 'sequence_pair' &&
            r.vocabulary_digest === analysis.deployment.vocabulary_digest &&
            r.sequence_length === 1024 && r.kernel_width === 3 &&
            sequenceOk(r.first, r.sequence_length, r.kernel_width) &&
            sequenceOk(r.second, r.sequence_length, r.kernel_width));
    } else {
        requireValue(r.kind === 'handcrafted' && analysis.deployment.representation !== 'sequence_pair' &&
            Array.isArray(r.features) && [11, 22].includes(r.features.length) &&
            r.features.every(f => typeof f.id === 'string' && typeof f.name === 'string' &&
                typeof f.description === 'string' && typeof f.operation === 'string' &&
                typeof f.orientation === 'string' && unit(f.value)) &&
            new Set(r.features.map(f => f.id)).size === r.features.length);
    }
    return v;
}
export function safeError(error) {
    if (error && typeof error.code === 'string' && /^STUDIO_[A-Z_]+$/.test(error.code) &&
        typeof error.message === 'string') return { code: error.code, message: error.message };
    return { code: 'STUDIO_UI_IPC', message: 'The native operation did not complete. Try again in the desktop application.' };
}
export function sourceProblem(text, maximum) {
    if (!text.trim()) return 'Enter Python source code.';
    if (byteLength(text) > maximum) return 'Source exceeds the UTF-8 byte limit.';
    return null;
}
