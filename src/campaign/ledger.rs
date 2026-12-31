//! Append-only attempt ledger, manifest locking, status overlay, and resume reconciliation.

use super::output;
use super::types::{
    now_unix_ms, AttemptRecord, AttemptStatus, CampaignManifest, CampaignStatusSummary,
    EnvironmentInfo, ManifestRow, RunResult, SummaryMetricsRow, CAMPAIGN_SCHEMA_VERSION,
};
use crate::fs_io::{ensure_parent_dir, load_json};
use crate::run_config::{ResolvedOutputConfig, RunKey, RunSpec, TaskKind};
use crate::types::{Result, SlimError};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

const MANIFEST_LOCK_STALE_SECS: u64 = 60;

pub(super) struct AttemptLedger {
    file: File,
}

impl AttemptLedger {
    pub(super) fn open(path: &Path) -> Result<Self> {
        ensure_parent_dir(path)?;
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(path)?;
        // A killed process can leave a cut-off last line. End it, so it cannot swallow the next one.
        if file.metadata()?.len() > 0 {
            let mut last = [0u8; 1];
            file.seek(SeekFrom::End(-1))?;
            file.read_exact(&mut last)?;
            if last != *b"\n" {
                file.write_all(b"\n")?;
            }
        }
        Ok(Self { file })
    }

    pub(super) fn append(&mut self, record: &AttemptRecord) -> Result<()> {
        let mut line = serde_json::to_string(record)?;
        line.push('\n');
        self.file.write_all(line.as_bytes())?;
        self.file.sync_data()?;
        Ok(())
    }
}

/// Reads all attempt records, skipping lines cut off by a killed process.
pub(super) fn load_attempts_ledger(path: &Path) -> Result<Vec<AttemptRecord>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let reader = BufReader::new(File::open(path)?);
    let mut records = Vec::new();
    // Split bytes, not text: a line can be cut inside a multi-byte character.
    for (idx, line_res) in reader.split(b'\n').enumerate() {
        let line = line_res?;
        let trimmed = line.trim_ascii();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_slice::<AttemptRecord>(trimmed) {
            Ok(rec) => records.push(rec),
            Err(err) if err.is_eof() => {}
            Err(err) => {
                return Err(SlimError::Serialization(format!(
                    "invalid attempt ledger entry at '{}' line {}: {err}",
                    path.display(),
                    idx + 1
                )));
            }
        }
    }
    Ok(records)
}

/// Exclusive lock on `manifest.json`, held while a filtered run merges and writes it.
pub(super) struct ManifestLock {
    path: PathBuf,
}

impl ManifestLock {
    // ponytail: lock file with an age limit. Use `File::lock` once MSRV reaches 1.89.
    pub(super) fn acquire(manifest_path: &Path) -> Result<Self> {
        let path = manifest_path.with_extension("lock");
        let start = Instant::now();
        loop {
            let err = match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(_) => return Ok(Self { path }),
                Err(err) => err,
            };
            let busy = err.kind() == io::ErrorKind::AlreadyExists
                || (cfg!(windows) && err.kind() == io::ErrorKind::PermissionDenied);
            if !busy || start.elapsed().as_secs() > 2 * MANIFEST_LOCK_STALE_SECS {
                return Err(SlimError::Io(format!(
                    "failed to lock '{}': {err}",
                    path.display()
                )));
            }
            let is_stale = fs::metadata(&path)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age.as_secs() > MANIFEST_LOCK_STALE_SECS);
            if is_stale {
                let _ = fs::remove_file(&path);
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for ManifestLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Splits the manifest rows of a filtered run into its own rows and the rest of the campaign.
pub(super) struct SliceScope<'a> {
    pub(super) n_slice_rows: usize,
    pub(super) other_specs: HashMap<&'a str, &'a RunSpec>,
}

impl SliceScope<'_> {
    /// Replaces the rows after this slice with the current rows on disk. Caller must hold [`ManifestLock`].
    pub(super) fn reload_other_rows(
        &self,
        path: &Path,
        manifest: &mut CampaignManifest,
    ) -> Result<()> {
        manifest.rows.truncate(self.n_slice_rows);
        if !path.is_file() {
            return Ok(());
        }
        let prior = load_json::<CampaignManifest>(path)?;
        if prior.campaign_name != manifest.campaign_name || prior.task != manifest.task {
            return Ok(());
        }
        if prior.schema_version != CAMPAIGN_SCHEMA_VERSION {
            return Err(SlimError::InvalidConfig(format!(
                "incompatible manifest schema_version {} at '{}' (expected {})",
                prior.schema_version,
                path.display(),
                CAMPAIGN_SCHEMA_VERSION
            )));
        }
        manifest.rows.extend(
            prior
                .rows
                .into_iter()
                .filter(|row| self.other_specs.contains_key(row.run_id.as_str())),
        );
        Ok(())
    }
}

/// Returns the record with the highest attempt number for each run ID.
pub(super) fn latest_attempt_records(attempts: &[AttemptRecord]) -> HashMap<&str, &AttemptRecord> {
    let mut latest: HashMap<&str, &AttemptRecord> = HashMap::new();
    for rec in attempts {
        latest
            .entry(rec.run_id.as_str())
            .and_modify(|existing| {
                if rec.attempt >= existing.attempt {
                    *existing = rec;
                }
            })
            .or_insert(rec);
    }
    latest
}

pub(super) fn overlay_attempts_onto_rows(
    rows: &mut [ManifestRow],
    attempts: &[AttemptRecord],
    overlay_summary: bool,
) {
    let latest_by_run = latest_attempt_records(attempts);
    for row in rows {
        if let Some(rec) = latest_by_run.get(row.run_id.as_str()) {
            if rec.attempt >= row.latest_attempt && rec.attempt > 0 {
                row.latest_attempt = rec.attempt;
                row.status = rec.status;
                if overlay_summary && rec.summary.is_some() {
                    row.summary = rec.summary.clone();
                }
            }
        }
    }
}

/// Loads `manifest.json` and `attempts.jsonl` from `output_dir` and summarizes campaign progress.
///
/// Overlays the highest-attempt status per `run_id` from `attempts.jsonl` onto `manifest.json`
/// rows before computing `status_counts`, so progress reports remain accurate mid-run and after
/// scheduler walltime termination.
///
/// # Errors
///
/// Returns [`SlimError::Io`] or [`SlimError::Serialization`] if `manifest.json` is missing or
/// malformed, or if `attempts.jsonl` contains invalid JSON lines.
pub fn load_campaign_status(output_dir: &Path) -> Result<CampaignStatusSummary> {
    let manifest_path = output_dir.join("manifest.json");
    let attempts_path = output_dir.join("attempts.jsonl");
    let mut manifest: CampaignManifest = load_json(&manifest_path)?;
    let attempts = load_attempts_ledger(&attempts_path)?;
    overlay_attempts_onto_rows(&mut manifest.rows, &attempts, false);

    let mut status_counts: BTreeMap<String, usize> = BTreeMap::new();
    for row in &manifest.rows {
        *status_counts
            .entry(row.status.as_str().to_string())
            .or_insert(0) += 1;
    }
    Ok(CampaignStatusSummary {
        campaign_name: manifest.campaign_name,
        manifest_path,
        attempts_path,
        total_runs: manifest.rows.len(),
        total_attempts: attempts.len(),
        status_counts,
    })
}

/// Per-run fields shared by every ledger record the coordinator writes itself.
pub(super) struct CoordinatorRecordContext<'a> {
    pub(super) run_id: &'a str,
    pub(super) coord_env: &'a EnvironmentInfo,
    pub(super) artifact_dir: &'a str,
    pub(super) summary_path: &'a str,
    pub(super) per_gen_log_path: &'a str,
}

fn coordinator_record(
    ctx: &CoordinatorRecordContext<'_>,
    attempt: u32,
    status: AttemptStatus,
    failure_reason: Option<String>,
    summary: Option<SummaryMetricsRow>,
) -> AttemptRecord {
    let now = now_unix_ms();
    make_attempt_record(
        ctx.run_id,
        attempt,
        "coordinator",
        ctx.coord_env,
        (ctx.artifact_dir, ctx.summary_path, ctx.per_gen_log_path),
        CoordinatorAttemptOutcome {
            pid: Some(ctx.coord_env.pid),
            started_unix_ms: now,
            ended_unix_ms: now,
            wall_secs: 0.0,
            status,
            exit_code: None,
            failure_reason,
            last_completed_generation: None,
            summary,
        },
    )
}

/// Queues a `ConfigurationMismatch` ledger record unless identical to the run's latest record.
pub(super) fn push_mismatch_record(
    out: &mut Vec<AttemptRecord>,
    latest: Option<&AttemptRecord>,
    ctx: &CoordinatorRecordContext<'_>,
    attempt: u32,
    reason: String,
) -> u32 {
    if let Some(prev) = latest {
        if prev.status == AttemptStatus::ConfigurationMismatch
            && prev.failure_reason.as_deref() == Some(reason.as_str())
        {
            return prev.attempt;
        }
    }
    out.push(coordinator_record(
        ctx,
        attempt,
        AttemptStatus::ConfigurationMismatch,
        Some(reason),
        None,
    ));
    attempt
}

fn confirm_completed_after_mismatch(
    out: &mut Vec<AttemptRecord>,
    latest: Option<&AttemptRecord>,
    ctx: &CoordinatorRecordContext<'_>,
    high_attempt: u32,
    summary: Option<SummaryMetricsRow>,
) -> u32 {
    match latest {
        Some(prev) if prev.status == AttemptStatus::ConfigurationMismatch => {
            let attempt = high_attempt.max(prev.attempt).saturating_add(1);
            out.push(coordinator_record(
                ctx,
                attempt,
                AttemptStatus::Completed,
                None,
                summary,
            ));
            attempt
        }
        _ => high_attempt,
    }
}

#[derive(Clone)]
pub(super) struct PendingJob {
    pub(super) manifest_index: usize,
    pub(super) spec: RunSpec,
    pub(super) attempt: u32,
    pub(super) retries_used: usize,
    pub(super) rel_artifact_dir: String,
    pub(super) rel_summary_path: String,
    pub(super) rel_per_gen_path: String,
    pub(super) abs_artifact_dir: PathBuf,
}

pub(super) struct CoordinatorAttemptOutcome {
    pub(super) pid: Option<u32>,
    pub(super) started_unix_ms: u128,
    pub(super) ended_unix_ms: u128,
    pub(super) wall_secs: f64,
    pub(super) status: AttemptStatus,
    pub(super) exit_code: Option<i32>,
    pub(super) failure_reason: Option<String>,
    pub(super) last_completed_generation: Option<usize>,
    pub(super) summary: Option<SummaryMetricsRow>,
}

impl CoordinatorAttemptOutcome {
    pub(super) fn failure(
        pid: Option<u32>,
        started_unix_ms: u128,
        wall_secs: f64,
        status: AttemptStatus,
        exit_code: Option<i32>,
        reason: String,
    ) -> Self {
        Self {
            pid,
            started_unix_ms,
            ended_unix_ms: now_unix_ms(),
            wall_secs,
            status,
            exit_code,
            failure_reason: Some(reason),
            last_completed_generation: None,
            summary: None,
        }
    }
}

fn make_attempt_record(
    run_id: &str,
    attempt: u32,
    worker_id: &str,
    coord_env: &EnvironmentInfo,
    paths: (&str, &str, &str),
    outcome: CoordinatorAttemptOutcome,
) -> AttemptRecord {
    AttemptRecord {
        run_id: run_id.to_string(),
        attempt,
        worker_id: worker_id.to_string(),
        pid: outcome.pid,
        scheduler_job_id: coord_env.scheduler_job_id.clone(),
        scheduler_task_id: coord_env.scheduler_task_id.clone(),
        host: coord_env.host.clone(),
        cpu_model: coord_env.cpu_model.clone(),
        started_unix_ms: outcome.started_unix_ms,
        ended_unix_ms: outcome.ended_unix_ms,
        wall_secs: outcome.wall_secs,
        status: outcome.status,
        exit_code: outcome.exit_code,
        failure_reason: outcome.failure_reason,
        last_completed_generation: outcome.last_completed_generation,
        artifact_dir: paths.0.to_string(),
        summary_path: paths.1.to_string(),
        per_gen_log_path: paths.2.to_string(),
        summary: outcome.summary,
    }
}

pub(super) fn build_attempt_record(
    job: &PendingJob,
    worker_id: &str,
    coord_env: &EnvironmentInfo,
    outcome: CoordinatorAttemptOutcome,
) -> AttemptRecord {
    make_attempt_record(
        &job.spec.run_id,
        job.attempt,
        worker_id,
        coord_env,
        (
            &job.rel_artifact_dir,
            &job.rel_summary_path,
            &job.rel_per_gen_path,
        ),
        outcome,
    )
}

/// Recorded identity and hashes preserved on disk for an existing run during resume reconciliation.
pub(super) struct PriorRunSnapshot {
    pub(super) dataset_sha256: String,
    pub(super) output_spec: Option<ResolvedOutputConfig>,
    pub(super) key: RunKey,
    pub(super) config_hash: String,
    pub(super) execution_params_hash: String,
    pub(super) split_hash: String,
    pub(super) summary: Option<SummaryMetricsRow>,
}

impl PriorRunSnapshot {
    fn from_manifest_row(row: &ManifestRow) -> Self {
        Self {
            dataset_sha256: row.dataset_sha256.clone(),
            output_spec: row.output_spec,
            key: row.key.clone(),
            config_hash: row.config_hash.clone(),
            execution_params_hash: row.execution_params_hash.clone(),
            split_hash: row.split_hash.clone(),
            summary: row.summary.clone(),
        }
    }

    fn from_run_result(res: &RunResult) -> Self {
        Self {
            dataset_sha256: res.dataset_sha256.clone(),
            output_spec: res.output_spec,
            key: res.key.clone(),
            config_hash: res.config_hash.clone(),
            execution_params_hash: res.execution_params_hash.clone(),
            split_hash: res.split_hash.clone(),
            summary: (res.status == AttemptStatus::Completed)
                .then(|| SummaryMetricsRow::from_run_result(res)),
        }
    }

    fn matches_expected(&self, ctx: &ResumeContext<'_>) -> bool {
        self.key == ctx.spec.key
            && self.dataset_sha256 == ctx.expected_dataset_sha256
            && self.config_hash == ctx.spec.config_hash
            && self.split_hash == ctx.expected_split_hash
            && self.execution_params_hash == ctx.expected_exec_hash
    }

    fn format_mismatch_reason(
        &self,
        ctx: &ResumeContext<'_>,
        result_identity: Option<(&str, TaskKind)>,
    ) -> String {
        let hashes = format!(
            "config_hash (disk={}, expected={}), split_hash (disk={}, expected={}), execution_params_hash (disk={}, expected={})",
            self.config_hash,
            ctx.spec.config_hash,
            self.split_hash,
            ctx.expected_split_hash,
            self.execution_params_hash,
            ctx.expected_exec_hash
        );
        match result_identity {
            Some((disk_run_id, disk_task)) => format!(
                "existing result.json mismatch: run_id/key match={}, dataset (disk={}, expected={}), task (disk={}, expected={}), {hashes}",
                disk_run_id == ctx.spec.run_id && self.key == ctx.spec.key,
                self.dataset_sha256,
                ctx.expected_dataset_sha256,
                disk_task,
                ctx.spec.config.task,
            ),
            None => format!(
                "existing manifest row mismatch: key match={}, dataset (disk={}, expected={}), {hashes}",
                self.key == ctx.spec.key,
                self.dataset_sha256,
                ctx.expected_dataset_sha256,
            ),
        }
    }
}

/// Outcome of reconciling a requested run against existing on-disk `result.json` or manifest state.
pub(super) enum ResumeDecision {
    Queue {
        next_attempt: u32,
    },
    SkipCompleted {
        attempt: u32,
        summary: Option<SummaryMetricsRow>,
    },
    Mismatch {
        attempt: u32,
        preserved: Option<Box<PriorRunSnapshot>>,
    },
}

pub(super) struct ResumeContext<'a> {
    pub(super) spec: &'a RunSpec,
    pub(super) expected_exec_hash: &'a str,
    pub(super) expected_split_hash: &'a str,
    pub(super) expected_dataset_sha256: &'a str,
    pub(super) resolved_output: ResolvedOutputConfig,
    pub(super) abs_artifact_dir: &'a Path,
    pub(super) prev_attempt: u32,
    pub(super) latest_attempt: Option<&'a AttemptRecord>,
    pub(super) completed_last_gen: Option<usize>,
    pub(super) prior_manifest_row: Option<&'a ManifestRow>,
    pub(super) record_ctx: &'a CoordinatorRecordContext<'a>,
}

pub(super) fn reconcile_resume(
    ctx: &ResumeContext<'_>,
    coordinator_records: &mut Vec<AttemptRecord>,
) -> Result<ResumeDecision> {
    let result_path = ctx.abs_artifact_dir.join(output::RESULT);
    let (high_attempt, snapshot, can_skip_status, expected_last_gen, mismatch_reason) =
        if ctx.resolved_output.save_result_json && result_path.is_file() {
            match load_json::<RunResult>(&result_path) {
                Ok(existing) => {
                    let snap = PriorRunSnapshot::from_run_result(&existing);
                    let mismatch = existing.run_id != ctx.spec.run_id
                        || existing.task != ctx.spec.config.task
                        || !snap.matches_expected(ctx);
                    let reason = mismatch.then(|| {
                        snap.format_mismatch_reason(ctx, Some((&existing.run_id, existing.task)))
                    });
                    let last_gen = if existing.early_stopped {
                        existing
                            .last_generation
                            .or(ctx.completed_last_gen)
                            .filter(|&lg| lg <= ctx.spec.config.n_iter)
                            .unwrap_or(ctx.spec.config.n_iter)
                    } else {
                        ctx.spec.config.n_iter
                    };
                    (
                        ctx.prev_attempt.max(existing.attempt),
                        snap,
                        existing.status == AttemptStatus::Completed && existing.validation.valid,
                        last_gen,
                        reason,
                    )
                }
                Err(err) => {
                    let attempt = push_mismatch_record(
                        coordinator_records,
                        ctx.latest_attempt,
                        ctx.record_ctx,
                        ctx.prev_attempt.saturating_add(1),
                        format!("existing result.json could not be parsed: {err}"),
                    );
                    return Ok(ResumeDecision::Mismatch {
                        attempt,
                        preserved: ctx
                            .prior_manifest_row
                            .map(|row| Box::new(PriorRunSnapshot::from_manifest_row(row))),
                    });
                }
            }
        } else if let Some(prior) = ctx.prior_manifest_row {
            let snap = PriorRunSnapshot::from_manifest_row(prior);
            let reason =
                (!snap.matches_expected(ctx)).then(|| snap.format_mismatch_reason(ctx, None));
            let last_gen = ctx
                .completed_last_gen
                .filter(|&lg| lg <= ctx.spec.config.n_iter)
                .unwrap_or(ctx.spec.config.n_iter);
            let can_skip = !ctx.resolved_output.save_result_json
                && (prior.status == AttemptStatus::Completed
                    || (prior.status == AttemptStatus::ConfigurationMismatch
                        && prior.summary.is_some()));
            (
                ctx.prev_attempt.max(prior.latest_attempt),
                snap,
                can_skip,
                last_gen,
                reason,
            )
        } else {
            return Ok(ResumeDecision::Queue {
                next_attempt: ctx.prev_attempt.saturating_add(1),
            });
        };

    if let Some(reason) = mismatch_reason {
        let attempt = push_mismatch_record(
            coordinator_records,
            ctx.latest_attempt,
            ctx.record_ctx,
            high_attempt.saturating_add(1),
            reason,
        );
        return Ok(ResumeDecision::Mismatch {
            attempt,
            preserved: Some(Box::new(snapshot)),
        });
    }

    if can_skip_status
        && snapshot.output_spec == Some(ctx.resolved_output)
        && ctx.resolved_output.has_companion_files(
            ctx.abs_artifact_dir,
            ctx.spec.config.task,
            expected_last_gen,
        )?
    {
        let attempt = confirm_completed_after_mismatch(
            coordinator_records,
            ctx.latest_attempt,
            ctx.record_ctx,
            high_attempt,
            snapshot.summary.clone(),
        );
        return Ok(ResumeDecision::SkipCompleted {
            attempt,
            summary: snapshot.summary,
        });
    }

    Ok(ResumeDecision::Queue {
        next_attempt: high_attempt.saturating_add(1),
    })
}
