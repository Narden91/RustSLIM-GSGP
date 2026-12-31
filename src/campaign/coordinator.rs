//! Top-level campaign coordinator, dispatch pools, and config-document entrypoints.

use super::analysis::summarize_campaign;
use super::data::{prepare_or_load_split, prepare_targets, DatasetCache};
use super::execute::execute_single_run;
use super::ledger::{
    build_attempt_record, latest_attempt_records, load_attempts_ledger, overlay_attempts_onto_rows,
    push_mismatch_record, reconcile_resume, AttemptLedger, CoordinatorAttemptOutcome,
    CoordinatorRecordContext, ManifestLock, PendingJob, ResumeContext, ResumeDecision, SliceScope,
};
use super::output::{format_results_csv, save_manifest_atomic, RunDirLayout, RunFolders};
use super::types::{
    lock_unpoisoned, now_unix_ms, AttemptRecord, AttemptStatus, CampaignManifest, CampaignReport,
    CampaignRunnerOptions, ConfigRunOutput, EnvironmentInfo, ExperimentRunMap, ManifestRow,
    SingleRunExecutionOptions, CAMPAIGN_SCHEMA_VERSION,
};
use super::worker::{
    append_stderr_context, classify_crash_status, ensure_not_in_worker, resolve_worker_binary,
    run_slot_guarded, ChildWorker, WorkerRequest, WorkerResponse,
};
use crate::classification::StratifiedSplit;
use crate::fs_io::{load_json, save_json_atomic, write_atomic};
use crate::run_config::{
    CampaignConfig, CampaignExpansionSummary, ConfigDocument, ExecutionMode, RunFilter, RunSpec,
    SplitStrategy,
};
use crate::types::{Result, SlimError};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;
use std::sync::{mpsc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MANIFEST_CHECKPOINT_INTERVAL_ATTEMPTS: usize = 256;
const MANIFEST_CHECKPOINT_INTERVAL_SECS: u64 = 120;

type SplitKey = (String, u64, SplitStrategy);

fn should_retry(status: AttemptStatus, retries_used: usize, max_retries: usize) -> bool {
    matches!(status, AttemptStatus::Failed | AttemptStatus::Timeout) && retries_used < max_retries
}

/// Rough relative run cost, `pop_size * n_iter * training rows`, used only to order dispatch.
fn estimated_run_cost(job: &PendingJob, splits: &HashMap<SplitKey, StratifiedSplit>) -> u128 {
    let key = (
        job.spec.key.dataset.clone(),
        job.spec.key.split_seed,
        job.spec.config.effective_split_strategy(),
    );
    let n_train = splits.get(&key).map_or(0, |s| s.train_indices.len());
    job.spec.config.pop_size as u128 * job.spec.config.n_iter as u128 * n_train as u128
}

struct ManifestSyncState {
    rows: Vec<ManifestRow>,
    pending_updates: usize,
    last_flush: Instant,
}

struct SharedDispatchState<'a> {
    config: &'a CampaignConfig,
    coord_env: &'a EnvironmentInfo,
    manifest_path: &'a Path,
    created_unix_ms: u128,
    summary: &'a CampaignExpansionSummary,
    slice_scope: Option<&'a SliceScope<'a>>,
    queue: &'a Mutex<VecDeque<PendingJob>>,
    manifest_sync: &'a Mutex<ManifestSyncState>,
    ledger: &'a Mutex<AttemptLedger>,
    fatal_error: &'a Mutex<Option<SlimError>>,
}

impl SharedDispatchState<'_> {
    fn record_fatal(&self, err: SlimError) {
        let mut slot = lock_unpoisoned(self.fatal_error);
        if slot.is_none() {
            *slot = Some(err);
        }
    }

    fn finish_attempt(&self, job: PendingJob, record: AttemptRecord) {
        let status = record.status;
        if let Err(err) = lock_unpoisoned(self.ledger).append(&record) {
            self.record_fatal(err);
            return;
        }
        {
            let mut sync = lock_unpoisoned(self.manifest_sync);
            if let Some(row) = sync.rows.get_mut(job.manifest_index) {
                row.status = status;
                row.latest_attempt = job.attempt;
                if record.summary.is_some() {
                    row.summary = record.summary;
                }
            }
            sync.pending_updates = sync.pending_updates.saturating_add(1);
            if sync.pending_updates >= MANIFEST_CHECKPOINT_INTERVAL_ATTEMPTS
                || sync.last_flush.elapsed()
                    >= Duration::from_secs(MANIFEST_CHECKPOINT_INTERVAL_SECS)
            {
                let mut checkpoint = CampaignManifest {
                    schema_version: CAMPAIGN_SCHEMA_VERSION,
                    campaign_name: self.config.campaign_name.clone(),
                    task: self.config.task,
                    created_unix_ms: self.created_unix_ms,
                    environment: self.coord_env.clone(),
                    summary: self.summary.clone(),
                    rows: sync.rows.clone(),
                };
                let saved = match self.slice_scope {
                    Some(scope) => ManifestLock::acquire(self.manifest_path).and_then(|_lock| {
                        scope.reload_other_rows(self.manifest_path, &mut checkpoint)?;
                        save_manifest_atomic(self.manifest_path, &checkpoint)
                    }),
                    None => save_manifest_atomic(self.manifest_path, &checkpoint),
                };
                if let Err(err) = saved {
                    self.record_fatal(err);
                    return;
                }
                sync.pending_updates = 0;
                sync.last_flush = Instant::now();
            }
        }
        if should_retry(status, job.retries_used, self.config.execution.max_retries) {
            let mut retry_job = job;
            retry_job.attempt = retry_job.attempt.saturating_add(1);
            retry_job.retries_used = retry_job.retries_used.saturating_add(1);
            lock_unpoisoned(self.queue).push_back(retry_job);
        }
    }
}

fn run_multiprocess_slot(slot_idx: usize, worker_exe: &Path, state: &SharedDispatchState<'_>) {
    let worker_id = format!("mp-worker-{slot_idx}");
    let timeout = state
        .config
        .execution
        .worker_timeout_secs
        .map(Duration::from_secs);
    let mut worker: Option<ChildWorker> = None;

    let fail_reaped = |job: PendingJob,
                       active: ChildWorker,
                       kill: bool,
                       started_unix_ms: u128,
                       wall_secs: f64,
                       fixed_status: Option<AttemptStatus>,
                       fixed_msg: Option<String>| {
        let pid = active.pid;
        let (exit_status, stderr) = active.reap(kill);
        let code = exit_status.and_then(|s| s.code());
        let status = fixed_status.unwrap_or_else(|| classify_crash_status(code, &stderr));
        let base_msg = fixed_msg.unwrap_or_else(|| match code {
            Some(c) => format!("worker exited unexpectedly with code {c}"),
            None => "worker terminated unexpectedly without response".to_string(),
        });
        let outcome = CoordinatorAttemptOutcome::failure(
            Some(pid),
            started_unix_ms,
            wall_secs,
            status,
            code,
            append_stderr_context(base_msg, &stderr),
        );
        let record = build_attempt_record(&job, &worker_id, state.coord_env, outcome);
        state.finish_attempt(job, record);
    };

    while lock_unpoisoned(state.fatal_error).is_none() {
        let Some(job) = lock_unpoisoned(state.queue).pop_front() else {
            break;
        };
        let mut active = match worker.take() {
            Some(child) => child,
            None => match ChildWorker::spawn(worker_exe) {
                Ok(child) => child,
                Err(err) => {
                    let record = build_attempt_record(
                        &job,
                        &worker_id,
                        state.coord_env,
                        CoordinatorAttemptOutcome::failure(
                            None,
                            now_unix_ms(),
                            0.0,
                            AttemptStatus::Failed,
                            None,
                            format!("failed to spawn worker process: {err}"),
                        ),
                    );
                    state.finish_attempt(job, record);
                    continue;
                }
            },
        };
        active.clear_stderr();
        let (started_unix_ms, t0) = (now_unix_ms(), Instant::now());
        let req = WorkerRequest::Run {
            run_id: job.spec.run_id.clone(),
            experiments: job.spec.experiments.clone(),
            config: Box::new(job.spec.config.clone()),
            attempt: job.attempt,
            fallback_data_dir: Some(state.config.data_dir.clone()),
            artifact_dir: job.abs_artifact_dir.clone(),
            enforce_single_thread: state.config.execution.enforce_single_thread_workers,
        };

        if let Err(send_err) = active.send_request(&req) {
            fail_reaped(
                job,
                active,
                false,
                started_unix_ms,
                t0.elapsed().as_secs_f64(),
                None,
                Some(format!("failed to send request to worker: {send_err}")),
            );
            continue;
        }

        let recv_result = match timeout {
            Some(dur) => active.stdout_rx.recv_timeout(dur),
            None => active
                .stdout_rx
                .recv()
                .map_err(|_| mpsc::RecvTimeoutError::Disconnected),
        };
        let wall = t0.elapsed().as_secs_f64();
        match recv_result {
            Ok(Ok(Some(line))) => match serde_json::from_str::<WorkerResponse>(&line) {
                Ok(resp) => {
                    let record = AttemptRecord {
                        run_id: resp.run_id,
                        attempt: resp.attempt,
                        worker_id: worker_id.clone(),
                        pid: Some(resp.pid),
                        scheduler_job_id: resp.scheduler_job_id,
                        scheduler_task_id: resp.scheduler_task_id,
                        host: resp.host,
                        cpu_model: resp.cpu_model,
                        started_unix_ms: resp.started_unix_ms,
                        ended_unix_ms: resp.ended_unix_ms,
                        wall_secs: resp.wall_secs,
                        status: resp.status,
                        exit_code: Some(0),
                        failure_reason: resp.failure_reason,
                        last_completed_generation: resp.last_completed_generation,
                        artifact_dir: job.rel_artifact_dir.clone(),
                        summary_path: job.rel_summary_path.clone(),
                        per_gen_log_path: job.rel_per_gen_path.clone(),
                        summary: resp.summary,
                    };
                    worker = Some(active);
                    state.finish_attempt(job, record);
                }
                Err(parse_err) => fail_reaped(
                    job,
                    active,
                    true,
                    started_unix_ms,
                    wall,
                    Some(AttemptStatus::Failed),
                    Some(format!("invalid JSON response from worker: {parse_err}")),
                ),
            },
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let secs = state.config.execution.worker_timeout_secs.unwrap_or(0);
                fail_reaped(
                    job,
                    active,
                    true,
                    started_unix_ms,
                    wall,
                    Some(AttemptStatus::Timeout),
                    Some(format!("worker exceeded timeout of {secs}s")),
                );
            }
            Ok(Ok(None)) | Ok(Err(_)) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                fail_reaped(job, active, false, started_unix_ms, wall, None, None)
            }
        }
    }

    if let Some(active) = worker {
        active.shutdown_gracefully();
    }
}

fn run_threaded_slot(
    slot_idx: usize,
    shared_cache: &Mutex<DatasetCache>,
    state: &SharedDispatchState<'_>,
) {
    let worker_id = format!("thread-worker-{slot_idx}");
    while lock_unpoisoned(state.fatal_error).is_none() {
        let Some(job) = lock_unpoisoned(state.queue).pop_front() else {
            break;
        };
        let (started_unix_ms, t0) = (now_unix_ms(), Instant::now());
        // Populate a local 1-entry DatasetCache snapshot so evolution runs lock-free.
        let preload_res = job
            .spec
            .config
            .resolve_dataset_path(Some(&state.config.data_dir))
            .and_then(|ds_path| lock_unpoisoned(shared_cache).snapshot_for(&ds_path));
        let exec_opts = SingleRunExecutionOptions {
            attempt: job.attempt,
            experiments: job.spec.experiments.clone(),
            fallback_data_dir: Some(state.config.data_dir.clone()),
            artifact_dir: Some(job.abs_artifact_dir.clone()),
            validate_reloaded_model: None,
            enforce_single_thread: state.config.execution.enforce_single_thread_workers,
        };
        let outcome = match preload_res {
            Err(err) => CoordinatorAttemptOutcome::failure(
                Some(state.coord_env.pid),
                started_unix_ms,
                t0.elapsed().as_secs_f64(),
                AttemptStatus::Failed,
                None,
                err.to_string(),
            ),
            Ok(mut local_cache) => {
                let g = run_slot_guarded(
                    &job.spec.config,
                    &exec_opts,
                    &mut local_cache,
                    "worker thread panicked",
                );
                CoordinatorAttemptOutcome {
                    pid: Some(state.coord_env.pid),
                    started_unix_ms,
                    ended_unix_ms: now_unix_ms(),
                    wall_secs: t0.elapsed().as_secs_f64(),
                    status: g.status,
                    exit_code: None,
                    failure_reason: g.failure_reason,
                    last_completed_generation: g.last_completed_generation,
                    summary: g.summary,
                }
            }
        };
        let record = build_attempt_record(&job, &worker_id, state.coord_env, outcome);
        state.finish_attempt(job, record);
    }
}

fn build_experiment_run_map(config: &CampaignConfig, specs: &[RunSpec]) -> ExperimentRunMap {
    let mut experiments: BTreeMap<String, Vec<String>> = config
        .experiments
        .iter()
        .map(|exp| (exp.id.clone(), Vec::new()))
        .collect();
    for spec in specs {
        for exp_id in &spec.experiments {
            experiments
                .entry(exp_id.clone())
                .or_default()
                .push(spec.run_id.clone());
        }
    }
    ExperimentRunMap {
        schema_version: CAMPAIGN_SCHEMA_VERSION,
        campaign_name: config.campaign_name.clone(),
        experiments,
    }
}

type PreparedCampaignSplits = (
    DatasetCache,
    HashMap<String, String>,
    HashMap<SplitKey, StratifiedSplit>,
);

fn prepare_campaign_splits(
    config: &CampaignConfig,
    splits_dir: &Path,
    needed_specs: &[RunSpec],
    canonical_specs: &[RunSpec],
) -> Result<PreparedCampaignSplits> {
    let mut prep_cache = DatasetCache::new();
    let mut dataset_hashes = HashMap::new();
    let mut splits_by_key: HashMap<SplitKey, StratifiedSplit> = HashMap::new();
    let needed_keys: HashSet<SplitKey> = needed_specs
        .iter()
        .map(|s| {
            (
                s.key.dataset.clone(),
                s.key.split_seed,
                s.config.effective_split_strategy(),
            )
        })
        .collect();
    for spec in canonical_specs {
        let strategy = spec.config.effective_split_strategy();
        let split_key = (spec.key.dataset.clone(), spec.key.split_seed, strategy);
        if !needed_keys.contains(&split_key) || splits_by_key.contains_key(&split_key) {
            continue;
        }
        let csv_path = spec.config.resolve_dataset_path(Some(&config.data_dir))?;
        let (raw_ds, digest) = prep_cache.load_with_digest(&csv_path)?;
        dataset_hashes.insert(spec.key.dataset.clone(), digest);
        let (prepared_y, _) = prepare_targets(
            &raw_ds.y,
            spec.config.task,
            spec.config.preprocessing.encode_minority_as_one,
        )?;
        let split = prepare_or_load_split(
            splits_dir,
            &spec.key.dataset,
            &prepared_y,
            spec.config.test_fraction,
            spec.key.split_seed,
            strategy,
        )?;
        splits_by_key.insert(split_key, split);
    }
    Ok((prep_cache, dataset_hashes, splits_by_key))
}

fn load_prior_manifest_rows(
    config: &CampaignConfig,
    manifest_path: &Path,
    existing_attempts: &[AttemptRecord],
) -> Result<HashMap<String, ManifestRow>> {
    let mut out = HashMap::new();
    if !config.execution.resume || !manifest_path.is_file() {
        return Ok(out);
    }
    let mut prior = load_json::<CampaignManifest>(manifest_path)?;
    if prior.campaign_name != config.campaign_name || prior.task != config.task {
        return Ok(out);
    }
    if prior.schema_version != CAMPAIGN_SCHEMA_VERSION {
        return Err(SlimError::InvalidConfig(format!(
            "incompatible manifest schema_version {} at '{}' (expected {})",
            prior.schema_version,
            manifest_path.display(),
            CAMPAIGN_SCHEMA_VERSION
        )));
    }
    overlay_attempts_onto_rows(&mut prior.rows, existing_attempts, true);
    for row in prior.rows {
        out.insert(row.run_id.clone(), row);
    }
    Ok(out)
}

fn reconcile_other_slice_rows(
    scope: &SliceScope<'_>,
    other_rows: &mut [ManifestRow],
    attempts: &[AttemptRecord],
    dataset_hashes: &HashMap<String, String>,
    splits_by_key: &HashMap<SplitKey, StratifiedSplit>,
    coord_env: &EnvironmentInfo,
    coordinator_records: &mut Vec<AttemptRecord>,
) -> Result<()> {
    let latest = latest_attempt_records(attempts);
    overlay_attempts_onto_rows(other_rows, attempts, true);
    for row in other_rows {
        let spec = scope.other_specs[row.run_id.as_str()];
        let split_key = (
            spec.key.dataset.clone(),
            spec.key.split_seed,
            spec.config.effective_split_strategy(),
        );
        let matches = row.key == spec.key
            && row.config_hash == spec.config_hash
            && row.execution_params_hash == spec.config.execution_params_hash()?
            && dataset_hashes
                .get(&spec.key.dataset)
                .map_or(true, |digest| *digest == row.dataset_sha256)
            && splits_by_key
                .get(&split_key)
                .map_or(true, |split| split.split_hash == row.split_hash);
        if matches {
            continue;
        }
        let last = latest.get(row.run_id.as_str()).copied();
        row.latest_attempt = push_mismatch_record(
            coordinator_records,
            last,
            &CoordinatorRecordContext {
                run_id: &row.run_id,
                coord_env,
                artifact_dir: &row.artifact_dir,
                summary_path: last.map_or("", |r| r.summary_path.as_str()),
                per_gen_log_path: last.map_or("", |r| r.per_gen_log_path.as_str()),
            },
            row.latest_attempt.saturating_add(1),
            "row outside this filtered run was made with other settings, data or split".into(),
        );
        row.status = AttemptStatus::ConfigurationMismatch;
    }
    Ok(())
}

/// Executes a validated [`CampaignConfig`] using default [`CampaignRunnerOptions`].
///
/// In [`ExecutionMode::Multiprocess`], resolves the worker executable from [`std::env::current_exe`]
/// when running as `flora` or from a sibling `flora` binary in the same directory;
/// otherwise returns [`SlimError::InvalidConfig`] instructing callers to pass
/// [`CampaignRunnerOptions::worker_binary`] or use [`ExecutionMode::Threads`].
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`], [`SlimError::InvalidInput`], [`SlimError::Parse`],
/// [`SlimError::Io`], or [`SlimError::Serialization`] if configuration validation, split
/// preparation, manifest writing, or ledger updates fail.
pub fn run_campaign(config: &CampaignConfig) -> Result<CampaignReport> {
    run_campaign_with_options(config, &CampaignRunnerOptions::default())
}

/// Executes a validated [`CampaignConfig`] with explicit [`CampaignRunnerOptions`].
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`], [`SlimError::InvalidInput`], [`SlimError::Parse`],
/// [`SlimError::Io`], or [`SlimError::Serialization`] if campaign setup, dataset/split preparation,
/// worker pool initialization, or atomic manifest/ledger persistence fails.
pub fn run_campaign_with_options(
    config: &CampaignConfig,
    options: &CampaignRunnerOptions,
) -> Result<CampaignReport> {
    run_campaign_filtered(config, &RunFilter::default(), options)
}

/// Executes a filtered slice of a validated [`CampaignConfig`] with explicit [`CampaignRunnerOptions`].
///
/// Expands the full campaign first so run IDs, model seeds, and experiment memberships remain
/// identical to an unfiltered run, then executes only runs matching `filter`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`], [`SlimError::InvalidInput`], [`SlimError::Parse`],
/// [`SlimError::Io`], or [`SlimError::Serialization`] if campaign setup, filtering, dataset/split
/// preparation, worker pool initialization, or atomic manifest/ledger persistence fails.
pub fn run_campaign_filtered(
    config: &CampaignConfig,
    filter: &RunFilter,
    options: &CampaignRunnerOptions,
) -> Result<CampaignReport> {
    let campaign_start = Instant::now();
    config.validate()?;
    let resolved_output = config.output.resolved()?;
    let (specs, slice_summary) = config.expand_runs_filtered(filter)?;
    let is_slice = !filter.is_empty();
    let (all_specs, summary) = if is_slice {
        config.expand_runs()?
    } else {
        (Vec::new(), slice_summary)
    };

    fs::create_dir_all(&config.output_dir)?;
    let splits_dir = config
        .splits_dir
        .clone()
        .unwrap_or_else(|| config.output_dir.join("splits"));
    let canonical_specs = if is_slice { &all_specs } else { &specs };
    let (prep_cache, dataset_hashes, splits_by_key) =
        prepare_campaign_splits(config, &splits_dir, &specs, canonical_specs)?;

    let numbered = config.output.numbered_runs == Some(true);
    let campaign_dir = if numbered {
        let dir = config
            .output_dir
            .join("campaigns")
            .join(&config.campaign_name);
        fs::create_dir_all(&dir)?;
        dir
    } else {
        config.output_dir.clone()
    };
    let manifest_path = campaign_dir.join("manifest.json");
    let attempts_path = campaign_dir.join("attempts.jsonl");
    let experiment_map_path = campaign_dir.join("experiment_run_map.json");
    let results_csv_path = resolved_output
        .write_summary_csv
        .then(|| campaign_dir.join("results.csv"));

    let existing_attempts = load_attempts_ledger(&attempts_path)?;
    let mut max_attempt_by_run: HashMap<&str, u32> = HashMap::new();
    let mut completed_gen_by_run: HashMap<&str, usize> = HashMap::new();
    for rec in &existing_attempts {
        if rec.status == AttemptStatus::Completed {
            if let Some(g) = rec.last_completed_generation {
                completed_gen_by_run.insert(rec.run_id.as_str(), g);
            }
        }
        max_attempt_by_run
            .entry(rec.run_id.as_str())
            .and_modify(|m| *m = (*m).max(rec.attempt))
            .or_insert(rec.attempt);
    }
    let latest_attempt_by_run = latest_attempt_records(&existing_attempts);
    let prior_manifest_by_run =
        load_prior_manifest_rows(config, &manifest_path, &existing_attempts)?;

    let coord_env = EnvironmentInfo::collect(config.execution.workers);
    let mut manifest_rows = Vec::with_capacity(specs.len());
    let mut pending_jobs = VecDeque::new();
    let mut coordinator_records = Vec::new();
    let mut skipped_existing = 0usize;
    let mut folders = if numbered {
        RunFolders::from_existing_paths(
            prior_manifest_by_run
                .values()
                .map(|r| r.artifact_dir.as_str())
                .chain(existing_attempts.iter().map(|r| r.artifact_dir.as_str())),
        )
    } else {
        RunFolders::default()
    };

    for (manifest_index, spec) in specs.iter().enumerate() {
        let strategy = spec.config.effective_split_strategy();
        let split_key = (spec.key.dataset.clone(), spec.key.split_seed, strategy);
        let split_hash = splits_by_key
            .get(&split_key)
            .map(|s| s.split_hash.clone())
            .ok_or_else(|| {
                SlimError::InvalidInput(format!(
                    "internal error: missing prepared split for ({}, {}, {})",
                    spec.key.dataset, spec.key.split_seed, strategy
                ))
            })?;

        let resolved_output = resolved_output.for_run(spec.config.algorithm.reconstruct());
        let layout = RunDirLayout::from_output(resolved_output, config.output.numbered_runs);
        let prior_dir = if config.execution.resume && layout.is_numbered() {
            prior_manifest_by_run
                .get(&spec.run_id)
                .map(|r| r.artifact_dir.as_str())
                .or_else(|| {
                    latest_attempt_by_run
                        .get(spec.run_id.as_str())
                        .map(|r| r.artifact_dir.as_str())
                })
        } else {
            None
        };
        let paths = layout.resolve_campaign_paths(
            &config.output_dir,
            &spec.key,
            &spec.run_id,
            resolved_output,
            &mut folders,
            prior_dir,
        )?;
        let prev_attempt = max_attempt_by_run
            .get(spec.run_id.as_str())
            .copied()
            .unwrap_or(0);
        let expected_exec_hash = spec.config.execution_params_hash()?;
        let expected_dataset_sha256 = &dataset_hashes[&spec.key.dataset];
        let record_ctx = CoordinatorRecordContext {
            run_id: &spec.run_id,
            coord_env: &coord_env,
            artifact_dir: &paths.rel_artifact_dir,
            summary_path: &paths.rel_summary_path,
            per_gen_log_path: &paths.rel_per_gen_path,
        };

        let decision = if config.execution.resume {
            reconcile_resume(
                &ResumeContext {
                    spec,
                    expected_exec_hash: &expected_exec_hash,
                    expected_split_hash: &split_hash,
                    expected_dataset_sha256,
                    resolved_output,
                    abs_artifact_dir: &paths.abs_artifact_dir,
                    prev_attempt,
                    latest_attempt: latest_attempt_by_run.get(spec.run_id.as_str()).copied(),
                    completed_last_gen: completed_gen_by_run.get(spec.run_id.as_str()).copied(),
                    prior_manifest_row: prior_manifest_by_run.get(&spec.run_id),
                    record_ctx: &record_ctx,
                },
                &mut coordinator_records,
            )?
        } else {
            ResumeDecision::Queue {
                next_attempt: prev_attempt.saturating_add(1),
            }
        };

        let mut row = ManifestRow {
            dataset_sha256: expected_dataset_sha256.clone(),
            output_spec: Some(resolved_output),
            run_id: spec.run_id.clone(),
            config_hash: spec.config_hash.clone(),
            execution_params_hash: expected_exec_hash,
            split_hash,
            experiments: spec.experiments.clone(),
            key: spec.key.clone(),
            status: AttemptStatus::Submitted,
            latest_attempt: 0,
            artifact_dir: paths.rel_artifact_dir.clone(),
            summary: None,
        };
        match decision {
            ResumeDecision::Queue { next_attempt } => {
                if prev_attempt > 0 {
                    row.latest_attempt = next_attempt;
                }
                pending_jobs.push_back(PendingJob {
                    manifest_index,
                    spec: spec.clone(),
                    attempt: next_attempt,
                    retries_used: 0,
                    rel_artifact_dir: paths.rel_artifact_dir,
                    rel_summary_path: paths.rel_summary_path,
                    rel_per_gen_path: paths.rel_per_gen_path,
                    abs_artifact_dir: paths.abs_artifact_dir,
                });
            }
            ResumeDecision::SkipCompleted { attempt, summary } => {
                row.status = AttemptStatus::Completed;
                row.latest_attempt = attempt;
                row.summary = summary;
                skipped_existing += 1;
            }
            ResumeDecision::Mismatch { attempt, preserved } => {
                row.status = AttemptStatus::ConfigurationMismatch;
                row.latest_attempt = attempt;
                if let Some(snap) = preserved {
                    let snap = *snap;
                    row.dataset_sha256 = snap.dataset_sha256;
                    row.output_spec = snap.output_spec;
                    row.key = snap.key;
                    row.config_hash = snap.config_hash;
                    row.execution_params_hash = snap.execution_params_hash;
                    row.split_hash = snap.split_hash;
                    row.summary = snap.summary;
                }
            }
        }
        manifest_rows.push(row);
    }

    pending_jobs
        .make_contiguous()
        .sort_by_cached_key(|job| std::cmp::Reverse(estimated_run_cost(job, &splits_by_key)));

    let n_slice_rows = manifest_rows.len();
    let slice_scope = is_slice.then(|| {
        let in_slice: HashSet<&str> = specs.iter().map(|s| s.run_id.as_str()).collect();
        SliceScope {
            n_slice_rows,
            other_specs: all_specs
                .iter()
                .map(|s| (s.run_id.as_str(), s))
                .filter(|(id, _)| !in_slice.contains(id))
                .collect(),
        }
    });

    save_json_atomic(&campaign_dir.join("campaign_config.json"), config)?;
    save_json_atomic(
        &experiment_map_path,
        &build_experiment_run_map(config, canonical_specs),
    )?;

    let created_unix_ms = now_unix_ms();
    let mut initial_manifest = CampaignManifest {
        schema_version: CAMPAIGN_SCHEMA_VERSION,
        campaign_name: config.campaign_name.clone(),
        task: config.task,
        created_unix_ms,
        environment: coord_env.clone(),
        summary: summary.clone(),
        rows: manifest_rows,
    };
    if let Some(scope) = &slice_scope {
        let _lock = ManifestLock::acquire(&manifest_path)?;
        scope.reload_other_rows(&manifest_path, &mut initial_manifest)?;
        let attempts = load_attempts_ledger(&attempts_path)?;
        reconcile_other_slice_rows(
            scope,
            &mut initial_manifest.rows[n_slice_rows..],
            &attempts,
            &dataset_hashes,
            &splits_by_key,
            &coord_env,
            &mut coordinator_records,
        )?;
        save_manifest_atomic(&manifest_path, &initial_manifest)?;
    } else {
        save_manifest_atomic(&manifest_path, &initial_manifest)?;
    }
    manifest_rows = initial_manifest.rows;

    let mut fatal_err_out: Option<SlimError> = None;
    if !coordinator_records.is_empty() || !pending_jobs.is_empty() {
        let mut ledger = AttemptLedger::open(&attempts_path)?;
        for rec in coordinator_records {
            ledger.append(&rec)?;
        }
        if !pending_jobs.is_empty() {
            let resolved_worker_exe = match config.execution.mode {
                ExecutionMode::Multiprocess => {
                    ensure_not_in_worker()?;
                    Some(resolve_worker_binary(options.worker_binary.as_deref())?)
                }
                ExecutionMode::Threads => None,
            };
            let n_workers = config.execution.workers.min(pending_jobs.len()).max(1);
            let queue_mutex = Mutex::new(pending_jobs);
            let sync_mutex = Mutex::new(ManifestSyncState {
                rows: manifest_rows,
                pending_updates: 0,
                last_flush: Instant::now(),
            });
            let ledger_mutex = Mutex::new(ledger);
            let fatal_error: Mutex<Option<SlimError>> = Mutex::new(None);
            let state = SharedDispatchState {
                config,
                coord_env: &coord_env,
                manifest_path: &manifest_path,
                created_unix_ms,
                summary: &summary,
                slice_scope: slice_scope.as_ref(),
                queue: &queue_mutex,
                manifest_sync: &sync_mutex,
                ledger: &ledger_mutex,
                fatal_error: &fatal_error,
            };

            match config.execution.mode {
                ExecutionMode::Multiprocess => {
                    let worker_exe = resolved_worker_exe.ok_or_else(|| {
                        SlimError::InvalidConfig(
                            "internal error: missing resolved worker binary".into(),
                        )
                    })?;
                    thread::scope(|s| {
                        for slot_idx in 0..n_workers {
                            let (exe_ref, state_ref) = (&worker_exe, &state);
                            s.spawn(move || run_multiprocess_slot(slot_idx, exe_ref, state_ref));
                        }
                    });
                }
                ExecutionMode::Threads => {
                    let shared_cache = Mutex::new(prep_cache);
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(n_workers)
                        .build()
                        .map_err(|err| {
                            SlimError::Io(format!("failed to build campaign thread pool: {err}"))
                        })?;
                    pool.scope(|s| {
                        for slot_idx in 0..n_workers {
                            let (cache_ref, state_ref) = (&shared_cache, &state);
                            s.spawn(move |_| run_threaded_slot(slot_idx, cache_ref, state_ref));
                        }
                    });
                }
            }

            // Close ledger handle before returning so temp dirs can be removed on Windows.
            drop(ledger_mutex);
            fatal_err_out = lock_unpoisoned(&fatal_error).take();
            manifest_rows = sync_mutex
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .rows;
        }
    }

    let mut final_manifest = CampaignManifest {
        schema_version: CAMPAIGN_SCHEMA_VERSION,
        campaign_name: config.campaign_name.clone(),
        task: config.task,
        created_unix_ms,
        environment: coord_env,
        summary,
        rows: manifest_rows,
    };
    let mut save_final = || -> Result<()> {
        let mut _lock = None;
        if let Some(scope) = &slice_scope {
            _lock = Some(ManifestLock::acquire(&manifest_path)?);
            scope.reload_other_rows(&manifest_path, &mut final_manifest)?;
            overlay_attempts_onto_rows(
                &mut final_manifest.rows[n_slice_rows..],
                &load_attempts_ledger(&attempts_path)?,
                true,
            );
        }
        save_manifest_atomic(&manifest_path, &final_manifest)?;
        if let Some(ref csv_path) = results_csv_path {
            let csv = format_results_csv(config.task, &final_manifest.rows, numbered);
            write_atomic(csv_path, csv.as_bytes())?;
        }
        Ok(())
    };
    if let Some(err) = fatal_err_out {
        let _ = save_final();
        return Err(err);
    }
    save_final()?;

    // Run campaign statistical analysis strictly as the final downstream phase.
    let _ = summarize_campaign(&campaign_dir)?;

    let (mut completed, mut failed, mut invalid_metrics, mut configuration_mismatch, mut timed_out) =
        (0, 0, 0, 0, 0);
    for row in &final_manifest.rows[..n_slice_rows] {
        match row.status {
            AttemptStatus::Completed => completed += 1,
            AttemptStatus::InvalidMetrics => invalid_metrics += 1,
            AttemptStatus::ConfigurationMismatch => configuration_mismatch += 1,
            AttemptStatus::Timeout => timed_out += 1,
            _ => failed += 1,
        }
    }

    Ok(CampaignReport {
        manifest_path,
        attempts_path,
        experiment_map_path,
        results_csv_path,
        total_runs: n_slice_rows,
        completed,
        skipped_existing,
        failed,
        invalid_metrics,
        configuration_mismatch,
        timed_out,
        wall_secs: campaign_start.elapsed().as_secs_f64(),
    })
}

fn execute_config_document(
    doc: ConfigDocument,
    options: &CampaignRunnerOptions,
) -> Result<ConfigRunOutput> {
    match doc {
        ConfigDocument::Single(cfg) => Ok(ConfigRunOutput::Single(Box::new(execute_single_run(
            &cfg,
            &SingleRunExecutionOptions::default(),
            None,
        )?))),
        ConfigDocument::Campaign(cfg) => Ok(ConfigRunOutput::Campaign(run_campaign_with_options(
            &cfg, options,
        )?)),
    }
}

/// Loads a [`ConfigDocument`] from `path` and executes it with default [`CampaignRunnerOptions`].
///
/// # Errors
///
/// Propagates any validation, parsing, I/O, or execution error from [`ConfigDocument::from_file`],
/// [`execute_single_run`], or [`run_campaign`].
pub fn run_from_config_file(path: impl AsRef<Path>) -> Result<ConfigRunOutput> {
    run_from_config_file_with_options(path, &CampaignRunnerOptions::default())
}

/// Loads a [`ConfigDocument`] from `path` and executes it with explicit [`CampaignRunnerOptions`].
///
/// # Errors
///
/// Propagates any validation, parsing, I/O, or execution error from [`ConfigDocument::from_file`],
/// [`execute_single_run`], or [`run_campaign_with_options`].
pub fn run_from_config_file_with_options(
    path: impl AsRef<Path>,
    options: &CampaignRunnerOptions,
) -> Result<ConfigRunOutput> {
    execute_config_document(ConfigDocument::from_file(path)?, options)
}

/// Parses a [`ConfigDocument`] from JSON and executes it with default [`CampaignRunnerOptions`].
///
/// # Errors
///
/// Propagates any validation, parsing, I/O, or execution error from
/// [`ConfigDocument::from_json_str`], [`execute_single_run`], or [`run_campaign`].
pub fn run_from_config_str(json: &str) -> Result<ConfigRunOutput> {
    run_from_config_str_with_options(json, &CampaignRunnerOptions::default())
}

/// Parses a [`ConfigDocument`] from JSON and executes it with explicit [`CampaignRunnerOptions`].
///
/// # Errors
///
/// Propagates any validation, parsing, I/O, or execution error from
/// [`ConfigDocument::from_json_str`], [`execute_single_run`], or [`run_campaign_with_options`].
pub fn run_from_config_str_with_options(
    json: &str,
    options: &CampaignRunnerOptions,
) -> Result<ConfigRunOutput> {
    execute_config_document(ConfigDocument::from_json_str(json)?, options)
}

#[cfg(test)]
mod tests {
    use super::super::types::test_temp_dir;
    use super::*;
    use crate::run_config::{
        EvolutionaryDefaults, ExecutionConfig, ExperimentGridSpec, ImbalanceTreatment, MethodKind,
        ObjectiveKind, OutputConfig, OutputProfile, PreprocessingConfig, TaskKind,
        ThresholdStrategy, RUN_CONFIG_SCHEMA_VERSION,
    };

    fn unit_empty_grid(id: &str, method: MethodKind) -> ExperimentGridSpec {
        ExperimentGridSpec {
            id: id.to_string(),
            description: String::new(),
            datasets: Vec::new(),
            method,
            slim_variants: Vec::new(),
            objectives: Vec::new(),
            imbalance_treatments: Vec::new(),
            sigmas: Vec::new(),
            max_depths: Vec::new(),
            init_depths: Vec::new(),
            clamp_init_depth_to_max: false,
            p_inflates: Vec::new(),
            ms_uppers: Vec::new(),
            split_seeds: Vec::new(),
            model_seeds: Vec::new(),
            pop_size_override: None,
            n_iter_override: None,
            reconstruct_override: None,
            preprocessing_override: None,
            early_stopping_override: None,
        }
    }

    fn base_test_campaign(
        name: &str,
        task: TaskKind,
        data_dir: &Path,
        out_dir: &Path,
        resume: bool,
        experiments: Vec<ExperimentGridSpec>,
    ) -> CampaignConfig {
        CampaignConfig {
            schema_version: RUN_CONFIG_SCHEMA_VERSION,
            campaign_name: name.into(),
            description: String::new(),
            task,
            data_dir: data_dir.to_path_buf(),
            output_dir: out_dir.to_path_buf(),
            splits_dir: None,
            split_strategy: None,
            preprocessing: PreprocessingConfig::default(),
            execution: ExecutionConfig {
                mode: ExecutionMode::Threads,
                workers: 1,
                worker_timeout_secs: None,
                resume,
                max_retries: 0,
                enforce_single_thread_workers: true,
            },
            defaults: EvolutionaryDefaults {
                pop_size: 4,
                n_iter: 1,
                tournament_size: 2,
                ..EvolutionaryDefaults::default()
            },
            output: OutputConfig::with_profile(OutputProfile::Minimal),
            experiments,
        }
    }

    #[test]
    fn def_002_resume_isolates_foreign_campaign_and_rejects_schema_mismatch() {
        let dir = test_temp_dir("def_002");
        let data_dir = dir.join("data");
        fs::create_dir_all(&data_dir).unwrap();
        let mut csv = String::from("x0,x1,y\n");
        for i in 0..12 {
            let (f0, f1) = (i as f64 * 0.5, (i % 3) as f64);
            csv.push_str(&format!("{f0},{f1},{}\n", 2.0 * f0 - f1 + 1.0));
        }
        fs::write(data_dir.join("toy.csv"), csv).unwrap();

        let make_cfg = |out_dir: &Path, resume: bool| {
            base_test_campaign(
                "target_campaign",
                TaskKind::Regression,
                &data_dir,
                out_dir,
                resume,
                vec![ExperimentGridSpec {
                    datasets: vec!["toy".into()],
                    objectives: vec![ObjectiveKind::Rmse],
                    max_depths: vec![Some(4)],
                    init_depths: vec![2],
                    split_seeds: vec![42],
                    ..unit_empty_grid("EXP_REG", MethodKind::Gp)
                }],
            )
        };

        // 1. Foreign campaign_name with overlapping run_id & bogus hashes must be ignored.
        let out_foreign_name = dir.join("out_foreign_name");
        fs::create_dir_all(&out_foreign_name).unwrap();
        let cfg_a = make_cfg(&out_foreign_name, true);
        let (specs, summary) = cfg_a.expand_runs().unwrap();
        let foreign_row = ManifestRow {
            dataset_sha256: "f".repeat(64),
            output_spec: None,
            run_id: specs[0].run_id.clone(),
            config_hash: "0".repeat(64),
            execution_params_hash: "0".repeat(64),
            split_hash: "0".repeat(64),
            experiments: vec!["FOREIGN_EXP".into()],
            key: specs[0].key.clone(),
            status: AttemptStatus::Completed,
            latest_attempt: 1,
            artifact_dir: "foreign_artifact".into(),
            summary: None,
        };
        save_manifest_atomic(
            &out_foreign_name.join("manifest.json"),
            &CampaignManifest {
                schema_version: CAMPAIGN_SCHEMA_VERSION,
                campaign_name: "other_campaign".into(),
                task: TaskKind::Regression,
                created_unix_ms: 1,
                environment: EnvironmentInfo::collect(1),
                summary: summary.clone(),
                rows: vec![foreign_row.clone()],
            },
        )
        .unwrap();

        let report_a = run_campaign(&cfg_a).unwrap();
        assert_eq!(
            (
                report_a.configuration_mismatch,
                report_a.skipped_existing,
                report_a.completed
            ),
            (0, 0, 1)
        );
        let saved_a = load_json::<CampaignManifest>(&report_a.manifest_path).unwrap();
        assert_eq!(saved_a.campaign_name, "target_campaign");
        assert_eq!(saved_a.rows.len(), 1);
        assert_ne!(saved_a.rows[0].config_hash, "0".repeat(64));

        // 2. Same campaign_name but mismatched task must also be ignored.
        let out_foreign_task = dir.join("out_foreign_task");
        fs::create_dir_all(&out_foreign_task).unwrap();
        save_manifest_atomic(
            &out_foreign_task.join("manifest.json"),
            &CampaignManifest {
                schema_version: CAMPAIGN_SCHEMA_VERSION,
                campaign_name: "target_campaign".into(),
                task: TaskKind::BinaryClassification,
                created_unix_ms: 1,
                environment: EnvironmentInfo::collect(1),
                summary: summary.clone(),
                rows: vec![foreign_row],
            },
        )
        .unwrap();
        let report_b = run_campaign(&make_cfg(&out_foreign_task, true)).unwrap();
        assert_eq!(
            (
                report_b.configuration_mismatch,
                report_b.skipped_existing,
                report_b.completed
            ),
            (0, 0, 1)
        );

        // 3. Matching campaign_name + task with incompatible schema_version must return InvalidConfig.
        let out_bad_schema = dir.join("out_bad_schema");
        fs::create_dir_all(&out_bad_schema).unwrap();
        save_manifest_atomic(
            &out_bad_schema.join("manifest.json"),
            &CampaignManifest {
                schema_version: CAMPAIGN_SCHEMA_VERSION + 998,
                campaign_name: "target_campaign".into(),
                task: TaskKind::Regression,
                created_unix_ms: 1,
                environment: EnvironmentInfo::collect(1),
                summary,
                rows: Vec::new(),
            },
        )
        .unwrap();
        assert!(matches!(
            run_campaign(&make_cfg(&out_bad_schema, true)).unwrap_err(),
            SlimError::InvalidConfig(_)
        ));
        let slice_filter = RunFilter {
            experiments: vec!["EXP_REG".into()],
            ..RunFilter::default()
        };
        assert!(matches!(
            run_campaign_filtered(
                &make_cfg(&out_bad_schema, false),
                &slice_filter,
                &CampaignRunnerOptions::default()
            )
            .unwrap_err(),
            SlimError::InvalidConfig(_)
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn def_003_filtered_slice_preserves_canonical_stratified_split() {
        let dir = test_temp_dir("def_003");
        let data_dir = dir.join("data");
        fs::create_dir_all(&data_dir).unwrap();

        let mut csv = String::from("f0,f1,target\n");
        for i in 0..20usize {
            csv.push_str(&format!(
                "{},{},{}\n",
                (i as f64) * 0.25,
                ((i % 5) as f64) - 2.0,
                usize::from(i >= 6)
            ));
        }
        fs::write(data_dir.join("bin_minor0.csv"), csv).unwrap();

        let make_pre = |encode_minority_as_one: bool| PreprocessingConfig {
            scale_features: false,
            scale_targets: false,
            encode_minority_as_one,
            imbalance_treatment: ImbalanceTreatment::None,
            smote_k_neighbors: 5,
            threshold_strategy: ThresholdStrategy::FixedZeroFive,
        };
        let make_cfg = |out_dir: &Path| {
            let mut cfg = base_test_campaign(
                "split_slice_equiv",
                TaskKind::BinaryClassification,
                &data_dir,
                out_dir,
                false,
                vec![
                    ExperimentGridSpec {
                        datasets: vec!["bin_minor0".into()],
                        objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
                        sigmas: vec![1.0],
                        max_depths: vec![Some(4)],
                        init_depths: vec![2],
                        split_seeds: vec![42],
                        ..unit_empty_grid("EXP_A_FLIP", MethodKind::Gp)
                    },
                    ExperimentGridSpec {
                        datasets: vec!["bin_minor0".into()],
                        objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
                        sigmas: vec![1.0],
                        max_depths: vec![Some(5)],
                        init_depths: vec![2],
                        split_seeds: vec![42],
                        preprocessing_override: Some(make_pre(false)),
                        ..unit_empty_grid("EXP_B_NOFLIP", MethodKind::Gp)
                    },
                ],
            );
            cfg.preprocessing = make_pre(true);
            cfg
        };

        let out_slice = dir.join("out_slice");
        let slice_filter = RunFilter {
            experiments: vec!["EXP_B_NOFLIP".into()],
            ..RunFilter::default()
        };
        let slice_report = run_campaign_filtered(
            &make_cfg(&out_slice),
            &slice_filter,
            &CampaignRunnerOptions::default(),
        )
        .unwrap();
        assert_eq!(slice_report.completed, 1);

        let out_full = dir.join("out_full");
        let full_report = run_campaign(&make_cfg(&out_full)).unwrap();
        assert_eq!(full_report.completed, 2);

        let slice_split =
            load_json::<StratifiedSplit>(&out_slice.join("splits").join("bin_minor0_seed42.json"))
                .unwrap();
        let full_split =
            load_json::<StratifiedSplit>(&out_full.join("splits").join("bin_minor0_seed42.json"))
                .unwrap();
        assert_eq!(slice_split.split_hash, full_split.split_hash);
        assert_eq!(slice_split, full_split);
        let _ = fs::remove_dir_all(&dir);
    }
}
