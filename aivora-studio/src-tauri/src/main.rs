//! Desktop process entry point.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![forbid(unsafe_code)]

fn main() {
    aivora_studio_lib::run();
}
