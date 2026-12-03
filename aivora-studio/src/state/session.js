/** Single-operation session controller; independent of React for regression tests.
 * All native work is serialized. Revisions invalidate late results even if
 * the underlying native operation cannot be cancelled. No source persistence.
 */
import { byteLength, safeError, sourceProblem, validateInfo, validateAnalysis, validateDiagnostic } from './contracts.js';
const blank = (name) => ({ text: '', name });
const examples = [
    { name: 'square.py', text: 'def square(x):\n    return x * x\n' },
    { name: 'calculate.py', text: 'def square(n):\n    return n ** 2\n' },
];
export function createSession(api) {
    let state = { sources: [blank('source_a.py'), blank('source_b.py')], info: null,
        analysis: null, diagnostic: null, busy: null, error: null, notice: '', view: 'workspace' };
    let revision = 0, started = false;
    const listeners = new Set(), clears = new Set();
    const update = patch => { state = { ...state, ...patch }; listeners.forEach(fn => fn()); };
    async function perform(kind, work) {
        if (state.busy) return false;
        update({ busy: kind, error: null, notice: '' });
        try { await work(); return true; }
        catch (error) { update({ error: safeError(error) }); return false; }
        finally {
            // A late clear is scoped to its own native ID, never a newer snapshot.
            // Keep the operation locked while processing resets.
            while (clears.size) {
                const id = clears.values().next().value;
                clears.delete(id);
                try { await api.clear(id); }
                catch (error) { update({ error: safeError(error) }); }
            }
            update({ busy: null });
        }
    }
    function replace(sources) {
        revision += 1;
        if (state.analysis) clears.add(state.analysis.analysis_id);
        update({ sources, analysis: null, diagnostic: null, view: 'workspace', error: null, notice: '' });
        if (clears.size && !state.busy) void perform('reset', async () => {});
    }
    const controller = {
        subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); },
        getSnapshot: () => state,
        start() { if (started) return; started = true; return controller.refresh(); },
        refresh: () => perform('initialize', async () => update({ info: validateInfo(await api.info()) })),
        edit(index, text) {
            if (text === state.sources[index].text) return;
            replace(state.sources.map((s, i) => i === index ? { ...s, text } : s));
        },
        clearSource(index) { replace(state.sources.map((s, i) => i === index ? blank(s.name) : s)); },
        example() { replace(examples.map(s => ({ ...s }))); },
        swap() { replace([...state.sources].reverse()); },
        run() {
            if (state.busy || !state.info || state.sources.some(s => sourceProblem(s.text, state.info.max_source_bytes))) return;
            const stamp = revision, [a, b] = state.sources, info = state.info;
            if (state.analysis) clears.add(state.analysis.analysis_id);
            update({ analysis: null, diagnostic: null, view: 'workspace' });
            return perform('analysis', async () => {
                let result;
                try {
                    result = await api.analyze(a.text, b.text);
                    validateAnalysis(result, info, a.text, b.text);
                } catch (error) {
                    if (typeof result?.analysis_id === 'string') clears.add(result.analysis_id);
                    if (stamp === revision) throw error;
                    return;
                }
                if (stamp !== revision) { clears.add(result.analysis_id); return; }
                update({ analysis: result, notice: 'Analysis complete.' });
            });
        },
        navigate(view) {
            if (!['workspace', 'prediction', 'classification'].includes(view)) return;
            if (view !== 'workspace' && !state.analysis) return;
            update({ view });
            if (view === 'classification' && !state.diagnostic && !state.busy) return controller.inspect();
        },
        inspect() {
            const analysis = state.analysis, stamp = revision;
            if (!analysis || state.diagnostic) return;
            return perform('diagnostics', async () => {
                try {
                    const value = validateDiagnostic(await api.inspect(analysis.analysis_id), analysis);
                    if (revision === stamp && state.analysis?.analysis_id === analysis.analysis_id) update({ diagnostic: value });
                } catch (error) { if (revision === stamp) throw error; }
            });
        },
        importSource(index) {
            const stamp = revision;
            return perform('import', async () => {
                const file = await api.importSource();
                if (file === null || revision !== stamp) return;
                if (typeof file?.text !== 'string' || typeof file.name !== 'string' ||
                    file.bytes !== byteLength(file.text) || file.bytes > (state.info?.max_source_bytes ?? 65536)) {
                    throw { code: 'STUDIO_UI_CONTRACT', message: 'The imported source response is invalid.' };
                }
                replace(state.sources.map((s, i) => i === index ? { text: file.text, name: file.name } : s));
                update({ notice: 'Source imported.' });
            });
        },
        exportReport(includeRepresentation = false) {
            const analysis = state.analysis;
            if (!analysis) return;
            return perform('export', async () => {
                const saved = await api.exportReport(analysis.analysis_id, includeRepresentation === true);
                if (saved === true) update({ notice: 'JSON report saved locally.' });
                else if (saved !== false) throw { code: 'STUDIO_UI_CONTRACT', message: 'Invalid export response.' };
            });
        },
        dismiss() { update({ error: null, notice: '' }); },
    };
    return controller;
}
