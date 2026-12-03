//! Aivora Studio native desktop application.
//!
//! The desktop application consumes the accepted native SDK without
//! changing the research execution path. It exposes no shell, network,
//! arbitrary filesystem, or model-selection IPC command.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod commands;
mod deployment;
mod diagnostics;
mod dto;
mod error;
mod state;

use std::sync::Arc;

use tauri::Manager;

/// Starts the desktop runtime and registers the local IPC surface.
/// Model initialization failures remain visible to the frontend so the
/// user can see an actionable error instead of an empty window.
pub fn run() {
    let result = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let deployment = deployment::Deployment::load(app.handle());
            app.manage(Arc::new(state::StudioState::new(deployment)));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::engine_info,
            commands::analyze_sources,
            commands::inspect_representation,
            commands::clear_analysis,
            commands::import_source,
            commands::export_report,
        ])
        .run(tauri::generate_context!());
    if result.is_err() {
        eprintln!("STUDIO_RUNTIME_FAILURE: The desktop runtime could not start.");
        std::process::exit(1);
    }
}
