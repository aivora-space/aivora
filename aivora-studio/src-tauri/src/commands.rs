//! Local desktop IPC handlers.
//!
//! Blocking inference, diagnostics and file operations run on the
//! blocking worker pool. The webview never supplies filesystem paths
//! or model configuration. Only native dialogs authorize file access.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

use aivora_engine::MAX_SOURCE_BYTES;
use tauri::{AppHandle, State};
use tauri_plugin_dialog::DialogExt;

use crate::dto::{Analysis, DiagnosticReport, EngineInfo, ImportedSource};
use crate::error::{StudioError, StudioResult};
use crate::state::StudioState;

async fn blocking<T: Send + 'static>(
    task: impl FnOnce() -> StudioResult<T> + Send + 'static,
) -> StudioResult<T> {
    tauri::async_runtime::spawn_blocking(task)
        .await
        .map_err(|_| StudioError::internal())?
}

#[tauri::command]
pub(crate) fn engine_info(state: State<'_, Arc<StudioState>>) -> StudioResult<EngineInfo> {
    state.info()
}

#[tauri::command]
pub(crate) async fn analyze_sources(
    state: State<'_, Arc<StudioState>>,
    source_a: String,
    source_b: String,
) -> StudioResult<Analysis> {
    let state = Arc::clone(state.inner());
    blocking(move || state.analyze(source_a, source_b)).await
}

#[tauri::command]
pub(crate) async fn inspect_representation(
    state: State<'_, Arc<StudioState>>,
    analysis_id: String,
) -> StudioResult<DiagnosticReport> {
    let state = Arc::clone(state.inner());
    blocking(move || state.inspect(&analysis_id)).await
}

#[tauri::command]
pub(crate) fn clear_analysis(
    state: State<'_, Arc<StudioState>>,
    analysis_id: String,
) -> StudioResult<()> {
    state.clear(&analysis_id)
}

#[tauri::command]
pub(crate) async fn import_source(app: AppHandle) -> StudioResult<Option<ImportedSource>> {
    blocking(move || {
        let Some(file) = app
            .dialog()
            .file()
            .add_filter("Python source", &["py", "pyw"])
            .blocking_pick_file()
        else {
            return Ok(None);
        };
        let path = file
            .into_path()
            .map_err(|_| StudioError::new("STUDIO_IMPORT_PATH", "Select a local source file."))?;
        read_source(&path).map(Some)
    })
    .await
}

fn read_source(path: &Path) -> StudioResult<ImportedSource> {
    let io_error = |_| StudioError::new("STUDIO_IMPORT_IO", "The source file could not be read.");
    if !path.metadata().map_err(io_error)?.is_file() {
        return Err(StudioError::new(
            "STUDIO_IMPORT_TYPE",
            "Select a regular source file.",
        ));
    }
    let file = File::open(path).map_err(io_error)?;
    let metadata = file.metadata().map_err(io_error)?;
    if !metadata.is_file() {
        return Err(StudioError::new(
            "STUDIO_IMPORT_TYPE",
            "Select a regular source file.",
        ));
    }
    if metadata.len() > MAX_SOURCE_BYTES as u64 {
        return Err(StudioError::new(
            "STUDIO_SOURCE_TOO_LARGE",
            "Source files are limited to 64 KiB.",
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_SOURCE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() > MAX_SOURCE_BYTES {
        return Err(StudioError::new(
            "STUDIO_SOURCE_TOO_LARGE",
            "Source files are limited to 64 KiB.",
        ));
    }
    let text = String::from_utf8(bytes).map_err(|_| {
        StudioError::new(
            "STUDIO_SOURCE_ENCODING",
            "Select a UTF-8 encoded source file.",
        )
    })?;
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "source.py".into());
    Ok(ImportedSource {
        name,
        bytes: text.len(),
        text,
    })
}

#[tauri::command]
pub(crate) async fn export_report(
    app: AppHandle,
    state: State<'_, Arc<StudioState>>,
    analysis_id: String,
    include_representation: bool,
) -> StudioResult<bool> {
    let state = Arc::clone(state.inner());
    blocking(move || {
        // Resolve the snapshot before presenting the native dialog.
        let report = state.report(&analysis_id, include_representation)?;
        let bytes = serde_json::to_vec_pretty(&report).map_err(|_| StudioError::internal())?;
        let Some(file) = app
            .dialog()
            .file()
            .add_filter("JSON report", &["json"])
            .set_file_name("aivora-analysis.json")
            .blocking_save_file()
        else {
            return Ok(false);
        };
        let path = file.into_path().map_err(|_| {
            StudioError::new("STUDIO_EXPORT_PATH", "Choose a local report destination.")
        })?;
        // Never overwrite an existing file, even if a platform dialog
        // permits selecting one. Report derived tokens may be sensitive.
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|error| {
                if error.kind() == std::io::ErrorKind::AlreadyExists {
                    StudioError::new("STUDIO_EXPORT_EXISTS", "Choose a new report filename.")
                } else {
                    StudioError::new("STUDIO_EXPORT_IO", "The report could not be created.")
                }
            })?;
        if output
            .write_all(&bytes)
            .and_then(|()| output.write_all(b"\n"))
            .and_then(|()| output.sync_all())
            .is_err()
        {
            return Err(StudioError::new(
                "STUDIO_EXPORT_IO",
                "The report may be incomplete; choose a new filename to retry.",
            ));
        }
        Ok(true)
    })
    .await
}
