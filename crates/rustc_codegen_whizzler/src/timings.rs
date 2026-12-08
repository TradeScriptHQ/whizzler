//! `whizzler timings` (`WHIZZLER_TIMINGS_LOG=<file>`): the backend's phases of
//! this crate, one tab-separated line each, appended to the file (see
//! `whizzler-tool/src/timings.rs` for the format). Each line ends with the id
//! of the wrapper that ran this rustc (`__WHIZZLER_TIMINGS_ID`), so the report
//! matches it to its own unit even when another unit of the same crate name
//! runs at the same time.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// The crate being compiled, and when its code generation started (µs).
static BACKEND: Mutex<Option<(String, u64)>> = Mutex::new(None);

/// The log and the wrapper's invocation id, read once: without the log,
/// nothing is timed.
fn config() -> Option<&'static (PathBuf, String)> {
    static CONFIG: OnceLock<Option<(PathBuf, String)>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let path = std::env::var_os("WHIZZLER_TIMINGS_LOG").filter(|v| !v.is_empty())?;
            let inv = std::env::var("__WHIZZLER_TIMINGS_ID").unwrap_or_default();
            Some((PathBuf::from(path), inv))
        })
        .as_ref()
}

pub(crate) fn enabled() -> bool {
    config().is_some()
}

pub(crate) fn now_us() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64)
}

fn append(path: &Path, inv: &str, fields: &[&str]) {
    let line = fields.iter().chain([&inv]).map(|f| f.replace(['\t', '\n', '\r'], " ")).collect::<Vec<_>>().join("\t") + "\n";
    if let Ok(mut f) = std::fs::File::options().append(true).create(true).open(path) {
        let _ = f.write_all(line.as_bytes());
    }
}

/// `codegen_crate` begins: the frontend (parsing to MIR) is done.
pub(crate) fn backend_started(krate: &str) {
    if config().is_none() {
        return;
    }
    crate::backend::enable_phase_times();
    if let Ok(mut b) = BACKEND.lock() {
        *b = Some((krate.to_string(), now_us()));
    }
}

/// `join_codegen` is done: every codegen unit is an object file.
pub(crate) fn backend_done() {
    let Some((path, inv)) = config() else { return };
    let Some((krate, start)) = BACKEND.lock().ok().and_then(|b| b.clone()) else { return };
    let end = now_us();
    append(path, inv, &["phase", &krate, "backend", &start.to_string(), &end.to_string()]);
    let (opt, codegen) = crate::backend::phase_times();
    for (name, d) in [("opt", opt), ("codegen", codegen)] {
        if !d.is_zero() {
            append(path, inv, &["work", &krate, name, &d.as_micros().to_string(), &end.to_string()]);
        }
    }
}

/// The link of `krate` ran from `start` until now.
pub(crate) fn linked(krate: &str, start: u64) {
    if let Some((path, inv)) = config() {
        append(path, inv, &["phase", krate, "link", &start.to_string(), &now_us().to_string()]);
    }
}
