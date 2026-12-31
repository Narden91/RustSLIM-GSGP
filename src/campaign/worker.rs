//! Persistent stdio worker protocol, panic-guarded slot execution, and child process management.

use super::data::DatasetCache;
use super::execute::execute_single_run_detailed;
use super::types::{
    lock_unpoisoned, now_unix_ms, AttemptStatus, EnvironmentInfo, SingleRunExecutionOptions,
    SummaryMetricsRow,
};
use crate::run_config::SingleRunConfig;
use crate::types::{Result, SlimError};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write as _};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Instant;

const MAX_STDERR_CAPTURE_BYTES: usize = 16 * 1024;
const WORKER_RECURSION_ENV: &str = "FLORA_IN_WORKER";

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub(super) enum WorkerRequest {
    Run {
        run_id: String,
        experiments: Vec<String>,
        config: Box<SingleRunConfig>,
        attempt: u32,
        fallback_data_dir: Option<PathBuf>,
        artifact_dir: PathBuf,
        enforce_single_thread: bool,
    },
    Shutdown,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct WorkerResponse {
    pub(super) run_id: String,
    pub(super) attempt: u32,
    pub(super) status: AttemptStatus,
    pub(super) started_unix_ms: u128,
    pub(super) ended_unix_ms: u128,
    pub(super) wall_secs: f64,
    pub(super) pid: u32,
    pub(super) host: String,
    pub(super) cpu_model: String,
    pub(super) scheduler_job_id: Option<String>,
    pub(super) scheduler_task_id: Option<String>,
    pub(super) failure_reason: Option<String>,
    pub(super) last_completed_generation: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) summary: Option<SummaryMetricsRow>,
}

pub(super) struct GuardedRunOutcome {
    pub(super) status: AttemptStatus,
    pub(super) failure_reason: Option<String>,
    pub(super) last_completed_generation: Option<usize>,
    pub(super) summary: Option<SummaryMetricsRow>,
}

fn extract_panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        (*msg).to_string()
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

/// Runs one job inside `catch_unwind` and normalizes success, errors, and panics into ledger fields.
pub(super) fn run_slot_guarded(
    config: &SingleRunConfig,
    exec_opts: &SingleRunExecutionOptions,
    cache: &mut DatasetCache,
    panic_label: &str,
) -> GuardedRunOutcome {
    match catch_unwind(AssertUnwindSafe(|| {
        execute_single_run_detailed(config, exec_opts, Some(cache))
    })) {
        Ok((Ok(run_result), last_gen)) => GuardedRunOutcome {
            status: run_result.status,
            failure_reason: (!run_result.validation.valid)
                .then(|| run_result.validation.failures.join("; ")),
            last_completed_generation: last_gen,
            summary: Some(SummaryMetricsRow::from_run_result(&run_result)),
        },
        Ok((Err(err), last_gen)) => GuardedRunOutcome {
            status: AttemptStatus::Failed,
            failure_reason: Some(err.to_string()),
            last_completed_generation: last_gen,
            summary: None,
        },
        Err(payload) => GuardedRunOutcome {
            status: AttemptStatus::Failed,
            failure_reason: Some(format!(
                "{panic_label}: {}",
                extract_panic_message(payload.as_ref())
            )),
            last_completed_generation: None,
            summary: None,
        },
    }
}

/// Runs the persistent JSON-line worker loop over `stdin`/`stdout`.
///
/// Reuses a single [`DatasetCache`] across all requests, catches panics per run so failures are
/// reported cleanly as [`AttemptStatus::Failed`], and exits cleanly on `Shutdown` or `stdin` EOF.
///
/// # Errors
///
/// Returns [`SlimError::Io`] or [`SlimError::Serialization`] if reading `stdin`, decoding a
/// worker request, or writing/flushing `stdout` fails.
#[doc(hidden)]
pub fn run_worker_stdio() -> Result<()> {
    let base_env = EnvironmentInfo::collect(1);
    let mut cache = DatasetCache::new();
    let (stdin, stdout) = (io::stdin(), io::stdout());
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());
    let mut line = String::new();

    while reader.read_line(&mut line)? > 0 {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            line.clear();
            continue;
        }
        match serde_json::from_str::<WorkerRequest>(trimmed)? {
            WorkerRequest::Shutdown => break,
            WorkerRequest::Run {
                run_id,
                experiments,
                config,
                attempt,
                fallback_data_dir,
                artifact_dir,
                enforce_single_thread,
            } => {
                let (started_unix_ms, t0) = (now_unix_ms(), Instant::now());
                let exec_opts = SingleRunExecutionOptions {
                    attempt,
                    experiments,
                    fallback_data_dir,
                    artifact_dir: Some(artifact_dir),
                    validate_reloaded_model: None,
                    enforce_single_thread,
                };
                let g = run_slot_guarded(&config, &exec_opts, &mut cache, "worker panicked");
                let response = WorkerResponse {
                    run_id,
                    attempt,
                    status: g.status,
                    started_unix_ms,
                    ended_unix_ms: now_unix_ms(),
                    wall_secs: t0.elapsed().as_secs_f64(),
                    pid: base_env.pid,
                    host: base_env.host.clone(),
                    cpu_model: base_env.cpu_model.clone(),
                    scheduler_job_id: base_env.scheduler_job_id.clone(),
                    scheduler_task_id: base_env.scheduler_task_id.clone(),
                    failure_reason: g.failure_reason,
                    last_completed_generation: g.last_completed_generation,
                    summary: g.summary,
                };
                let encoded = serde_json::to_string(&response)?;
                writer.write_all(encoded.as_bytes())?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
        }
        line.clear();
    }
    Ok(())
}

#[derive(Default)]
struct BoundedStderr {
    bytes: Vec<u8>,
    truncated: bool,
}

impl BoundedStderr {
    fn push_chunk(&mut self, chunk: &[u8]) {
        let remaining = MAX_STDERR_CAPTURE_BYTES.saturating_sub(self.bytes.len());
        let take = chunk.len().min(remaining);
        self.bytes.extend_from_slice(&chunk[..take]);
        if take < chunk.len() {
            self.truncated = true;
        }
    }

    fn clear(&mut self) {
        self.bytes.clear();
        self.truncated = false;
    }

    fn take_text(&mut self) -> String {
        let mut text = String::from_utf8_lossy(&self.bytes).trim().to_string();
        if self.truncated && !text.is_empty() {
            text.push_str(" [stderr truncated]");
        }
        self.clear();
        text
    }
}

pub(super) struct ChildWorker {
    child: Child,
    stdin: Option<BufWriter<ChildStdin>>,
    pub(super) stdout_rx: mpsc::Receiver<io::Result<Option<String>>>,
    stdout_thread: Option<thread::JoinHandle<()>>,
    stderr_buf: Arc<Mutex<BoundedStderr>>,
    stderr_thread: Option<thread::JoinHandle<()>>,
    pub(super) pid: u32,
}

pub(super) fn ensure_not_in_worker() -> Result<()> {
    if std::env::var_os(WORKER_RECURSION_ENV).is_some() {
        return Err(SlimError::InvalidConfig(
            "recursive worker spawn detected (FLORA_IN_WORKER is already set); \
             pass worker_binary explicitly or run via flora"
                .into(),
        ));
    }
    Ok(())
}

fn resolve_worker_binary_from_exe(explicit: Option<&Path>, current: &Path) -> Result<PathBuf> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    if current
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| stem.eq_ignore_ascii_case("flora"))
    {
        return Ok(current.to_path_buf());
    }
    let sibling_name = format!("flora{}", std::env::consts::EXE_SUFFIX);
    if let Some(sibling) = current.parent().map(|p| p.join(&sibling_name)) {
        if sibling.is_file() {
            return Ok(sibling);
        }
    }
    Err(SlimError::InvalidConfig(format!(
        "cannot resolve '{sibling_name}' worker binary from current executable '{}'; \
         pass CampaignRunnerOptions {{ worker_binary: Some(path) }} pointing to '{sibling_name}', \
         run via '{sibling_name}', or use ExecutionMode::Threads",
        current.display()
    )))
}

pub(super) fn resolve_worker_binary(explicit: Option<&Path>) -> Result<PathBuf> {
    match explicit {
        Some(path) => Ok(path.to_path_buf()),
        None => resolve_worker_binary_from_exe(None, &std::env::current_exe()?),
    }
}

impl ChildWorker {
    pub(super) fn spawn(worker_exe: &Path) -> Result<Self> {
        ensure_not_in_worker()?;
        let mut child = Command::new(worker_exe)
            .arg("worker")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env(WORKER_RECURSION_ENV, "1")
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("RAYON_NUM_THREADS", "1")
            .spawn()?;

        let pid = child.id();
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| SlimError::Io("failed to capture worker stdin pipe".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| SlimError::Io("failed to capture worker stdout pipe".into()))?;
        let mut stderr = child
            .stderr
            .take()
            .ok_or_else(|| SlimError::Io("failed to capture worker stderr pipe".into()))?;

        let stderr_buf = Arc::new(Mutex::new(BoundedStderr::default()));
        let stderr_buf_clone = Arc::clone(&stderr_buf);
        let stderr_thread = thread::spawn(move || {
            let mut buf = [0u8; 4096];
            while let Ok(n) = stderr.read(&mut buf) {
                if n == 0 {
                    break;
                }
                lock_unpoisoned(&stderr_buf_clone).push_chunk(&buf[..n]);
            }
        });

        let (tx, rx) = mpsc::channel();
        let stdout_thread = thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        let _ = tx.send(Ok(None));
                        break;
                    }
                    Ok(_) => {
                        let trimmed = line.trim_end_matches(['\r', '\n']).to_string();
                        if tx.send(Ok(Some(trimmed))).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(Err(err));
                        break;
                    }
                }
            }
        });

        Ok(Self {
            child,
            stdin: Some(BufWriter::new(stdin)),
            stdout_rx: rx,
            stdout_thread: Some(stdout_thread),
            stderr_buf,
            stderr_thread: Some(stderr_thread),
            pid,
        })
    }

    pub(super) fn send_request(&mut self, req: &WorkerRequest) -> Result<()> {
        let encoded = serde_json::to_string(req)?;
        let Some(stdin) = self.stdin.as_mut() else {
            return Err(SlimError::Io("worker stdin pipe already closed".into()));
        };
        stdin.write_all(encoded.as_bytes())?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;
        Ok(())
    }

    pub(super) fn clear_stderr(&self) {
        lock_unpoisoned(&self.stderr_buf).clear();
    }

    pub(super) fn reap(mut self, kill: bool) -> (Option<ExitStatus>, String) {
        drop(self.stdin.take());
        if kill {
            let _ = self.child.kill();
        }
        let status = self.child.wait().ok();
        for handle in [self.stdout_thread.take(), self.stderr_thread.take()]
            .into_iter()
            .flatten()
        {
            let _ = handle.join();
        }
        let stderr = lock_unpoisoned(&self.stderr_buf).take_text();
        (status, stderr)
    }

    pub(super) fn shutdown_gracefully(mut self) {
        let _ = self.send_request(&WorkerRequest::Shutdown);
        let _ = self.reap(false);
    }
}

pub(super) fn classify_crash_status(exit_code: Option<i32>, stderr: &str) -> AttemptStatus {
    let lower = stderr.to_ascii_lowercase();
    let stderr_oom = [
        "memory allocation of",
        "out of memory",
        "cannot allocate memory",
        "bad_alloc",
        "outofmemory",
    ]
    .iter()
    .any(|pat| lower.contains(pat));
    // 137 = 128 + SIGKILL (Linux OOM killer); -1073741801 = 0xC0000017 (Windows STATUS_NO_MEMORY).
    if stderr_oom || matches!(exit_code, Some(137 | -1073741801)) {
        AttemptStatus::OutOfMemory
    } else {
        AttemptStatus::Failed
    }
}

pub(super) fn append_stderr_context(base: String, stderr: &str) -> String {
    if stderr.is_empty() {
        base
    } else {
        format!("{base}; stderr: {stderr}")
    }
}

#[cfg(test)]
mod tests {
    use super::super::types::test_temp_dir;
    use super::*;
    use std::fs;

    #[test]
    fn bounded_stderr_and_oom_classification() {
        let mut buf = BoundedStderr::default();
        buf.push_chunk(&vec![b'a'; MAX_STDERR_CAPTURE_BYTES + 128]);
        let text = buf.take_text();
        assert!(text.ends_with("[stderr truncated]"));
        assert!(text.len() <= MAX_STDERR_CAPTURE_BYTES + 32);

        assert_eq!(
            classify_crash_status(Some(137), ""),
            AttemptStatus::OutOfMemory
        );
        assert_eq!(
            classify_crash_status(Some(-1073741801), ""),
            AttemptStatus::OutOfMemory
        );
        assert_eq!(
            classify_crash_status(Some(101), "memory allocation of 4096 bytes failed"),
            AttemptStatus::OutOfMemory
        );
        assert_eq!(
            classify_crash_status(Some(1), "generic crash"),
            AttemptStatus::Failed
        );
    }

    #[test]
    fn resolve_worker_binary_handles_flora_sibling_and_custom_exe() {
        let dir = test_temp_dir("worker_resolve");
        let exe_suffix = std::env::consts::EXE_SUFFIX;
        let slim_exe = dir.join(format!("flora{exe_suffix}"));
        let custom_exe = dir.join(format!("my_app{exe_suffix}"));

        assert_eq!(
            resolve_worker_binary_from_exe(Some(&custom_exe), &custom_exe).unwrap(),
            custom_exe
        );
        assert_eq!(
            resolve_worker_binary_from_exe(None, &slim_exe).unwrap(),
            slim_exe
        );
        let err = resolve_worker_binary_from_exe(None, &custom_exe).unwrap_err();
        assert!(matches!(err, SlimError::InvalidConfig(ref m) if m.contains("flora")));

        fs::write(&slim_exe, b"stub").unwrap();
        assert_eq!(
            resolve_worker_binary_from_exe(None, &custom_exe).unwrap(),
            slim_exe
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
