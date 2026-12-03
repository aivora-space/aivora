import { memo, useCallback } from 'react';
import Editor from '@monaco-editor/react';
import { FolderOpen, Eraser } from 'lucide-react';
import '../editor/configureMonaco.js';
import { byteLength, bytesLabel } from '../state/contracts.js';
import { Loading } from './UI.jsx';
const OPTIONS = {
    automaticLayout: true, minimap: { enabled: false }, fontFamily: 'IBM Plex Mono, monospace',
    fontSize: 14, lineHeight: 22, scrollBeyondLastLine: false, wordWrap: 'on',
    tabSize: 4, insertSpaces: true, autoIndent: 'full', renderWhitespace: 'selection',
    padding: { top: 12, bottom: 12 }, accessibilitySupport: 'auto', quickSuggestions: false,
    overviewRulerLanes: 0, scrollbar: { verticalScrollbarSize: 8, horizontalScrollbarSize: 8 },
    contextmenu: true, fixedOverflowWidgets: true,
};
function SourceEditor({ index, source, maximum, busy, controller, onReady }) {
    const side = index === 0 ? 'A' : 'B', count = byteLength(source.text), invalid = count > maximum;
    const mount = useCallback((editor, monaco) => {
        // Monaco owns editor keybindings; avoid relying on DOM propagation.
        editor.addAction({ id: `aivora-analyze-${side}`, label: 'Run Aivora analysis',
            keybindings: [monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter], run: () => { void controller.run(); } });
        onReady(index);
    }, [controller, index, onReady, side]);
    return <section className={`source-card ${invalid ? 'source-invalid' : ''}`} aria-label={`Source ${side}`}>
        <header className="editor-head"><div className="source-title"><span className="eyebrow">0{index + 1} /</span><h2>Source {side}</h2><span className="filename" title={source.name}>{source.name}</span></div>
            <div className="editor-tools"><button className="icon-button" title={`Import source ${side}`} aria-label={`Import source ${side}`} disabled={!!busy} onClick={() => controller.importSource(index)}><FolderOpen size={17}/></button>
            <button className="icon-button" title={`Clear source ${side}`} aria-label={`Clear source ${side}`} disabled={!source.text} onClick={() => controller.clearSource(index)}><Eraser size={17}/></button></div></header>
        <div className="editor-body"><Editor path={`aivora-source-${side}.py`} height="100%" language="python" theme="aivora-light" value={source.text}
            onChange={v => controller.edit(index, v ?? '')} onMount={mount} loading={<Loading text="Loading local editor…"/>}
            options={{ ...OPTIONS, ariaLabel: `Python source ${side}` }}/></div>
        <footer className="editor-foot"><span>PYTHON / UTF-8</span><span className={invalid ? 'text-error' : ''}>{invalid ? 'LIMIT EXCEEDED / ' : ''}{bytesLabel(count)} / {bytesLabel(maximum)}</span></footer>
    </section>;
}
export default memo(SourceEditor);
