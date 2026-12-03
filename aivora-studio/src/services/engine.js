/** The desktop bridge. No HTTP, external API, or browser inference fallback. */
import { invoke } from '@tauri-apps/api/core';
export const engine = Object.freeze({
    info: () => invoke('engine_info'),
    analyze: (sourceA, sourceB) => invoke('analyze_sources', { sourceA, sourceB }),
    inspect: (analysisId) => invoke('inspect_representation', { analysisId }),
    clear: (analysisId) => invoke('clear_analysis', { analysisId }),
    importSource: () => invoke('import_source'),
    exportReport: (analysisId, includeRepresentation) =>
        invoke('export_report', { analysisId, includeRepresentation }),
});
