//! Leaf schema, status, metrics, manifest, and configuration types for campaigns and single runs.

use crate::algorithms::common::StopReason;
use crate::classification::{
    BinaryMetrics, ClassificationDiagnostics, MinorityEncoding, RegressionMetrics,
    RunValidationReport, TargetScaler,
};
use crate::run_config::{CampaignExpansionSummary, ResolvedOutputConfig, RunKey, TaskKind};
use crate::stats::{FriedmanResult, GroupMetricSummary, PairwiseComparison};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

/// Schema version recorded in [`RunResult::schema_version`], [`CampaignManifest::schema_version`],
/// and [`ExperimentRunMap::schema_version`].
pub(crate) const CAMPAIGN_SCHEMA_VERSION: u32 = 1;

/// Schema version recorded in [`CampaignAnalysis::schema_version`].
pub const CAMPAIGN_ANALYSIS_SCHEMA_VERSION: u32 = 1;

const fn default_nan() -> f64 {
    f64::NAN
}

pub(super) fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

pub(super) fn now_unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn read_proc_field(path: &str, max_bytes: u64, prefix: &str) -> Option<String> {
    let mut reader = BufReader::new(File::open(path).ok()?.take(max_bytes));
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap_or(0) > 0 {
        if let Some(rest) = line.strip_prefix(prefix) {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        line.clear();
    }
    None
}

fn detect_host() -> String {
    non_empty_env("COMPUTERNAME")
        .or_else(|| non_empty_env("HOSTNAME"))
        .unwrap_or_else(|| "unknown".to_string())
}

fn detect_cpu_model() -> String {
    if let Some(id) = non_empty_env("PROCESSOR_IDENTIFIER") {
        return id;
    }
    if let Some(rest) = read_proc_field("/proc/cpuinfo", 64 * 1024, "model name") {
        if let Some((_, val)) = rest.split_once(':') {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS)
}

fn detect_peak_rss_bytes() -> Option<u64> {
    let rest = read_proc_field("/proc/self/status", 32 * 1024, "VmHWM:")?;
    rest.split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

/// Lifecycle and validation status for a run attempt or campaign manifest entry.
///
/// Serialized in `SCREAMING_SNAKE_CASE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum AttemptStatus {
    /// Run has never been scheduled or executed.
    Missing,
    /// Run has been queued for worker execution.
    Submitted,
    /// Run is currently executing on a worker.
    Running,
    /// Worker exceeded `execution.worker_timeout_secs` and was terminated.
    Timeout,
    /// Worker terminated due to memory exhaustion.
    OutOfMemory,
    /// Run failed due to an error, panic, or unexpected worker crash.
    Failed,
    /// Expected output artifacts are missing or unreadable.
    Incomplete,
    /// Run completed evolution but violated one or more run validation invariants.
    InvalidMetrics,
    /// Existing run record or `result.json` on disk disagrees with the requested hashes or is corrupt.
    ConfigurationMismatch,
    /// Run completed all generations and passed all run validation invariants.
    Completed,
}

impl AttemptStatus {
    /// Returns the canonical `SCREAMING_SNAKE_CASE` status name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Missing => "MISSING",
            Self::Submitted => "SUBMITTED",
            Self::Running => "RUNNING",
            Self::Timeout => "TIMEOUT",
            Self::OutOfMemory => "OUT_OF_MEMORY",
            Self::Failed => "FAILED",
            Self::Incomplete => "INCOMPLETE",
            Self::InvalidMetrics => "INVALID_METRICS",
            Self::ConfigurationMismatch => "CONFIGURATION_MISMATCH",
            Self::Completed => "COMPLETED",
        }
    }
}

impl fmt::Display for AttemptStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Best-effort host, hardware, scheduler, and crate metadata recorded alongside runs and manifests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvironmentInfo {
    /// Hostname obtained from `COMPUTERNAME` or `HOSTNAME` (or `"unknown"`).
    pub host: String,
    /// CPU model identifier obtained from `PROCESSOR_IDENTIFIER` or `/proc/cpuinfo` (best-effort).
    pub cpu_model: String,
    /// Thread count configured for this execution context.
    pub thread_count: usize,
    /// Operating system process identifier.
    pub pid: u32,
    /// Peak resident set size in bytes, when available from the OS without external dependencies.
    pub peak_rss_bytes: Option<u64>,
    /// Batch scheduler job identifier (`SLURM_JOB_ID` or `PBS_JOBID`), if present.
    pub scheduler_job_id: Option<String>,
    /// Batch scheduler array task identifier (`SLURM_ARRAY_TASK_ID` or `PBS_ARRAYID`), if present.
    pub scheduler_task_id: Option<String>,
    /// Version of the `flora-gp` crate (`CARGO_PKG_VERSION`).
    pub crate_version: String,
}

impl EnvironmentInfo {
    /// Collects best-effort host, CPU, scheduler, and process metadata without failing.
    #[must_use]
    pub fn collect(thread_count: usize) -> Self {
        let resolved_threads = if thread_count == 0 {
            thread::available_parallelism().map_or(1, usize::from)
        } else {
            thread_count
        };
        Self {
            host: detect_host(),
            cpu_model: detect_cpu_model(),
            thread_count: resolved_threads,
            pid: std::process::id(),
            peak_rss_bytes: detect_peak_rss_bytes(),
            scheduler_job_id: non_empty_env("SLURM_JOB_ID").or_else(|| non_empty_env("PBS_JOBID")),
            scheduler_task_id: non_empty_env("SLURM_ARRAY_TASK_ID")
                .or_else(|| non_empty_env("PBS_ARRAYID")),
            crate_version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }
}

/// Monotonic wall-clock timings (in seconds) broken down by execution stage.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct StageTimingsSecs {
    /// Dataset loading, optional target encoding, and split loading/preparation time.
    pub data_load: f64,
    /// Partition slicing, optional training-only standardization, and optional SMOTE resampling time.
    pub preprocess: f64,
    /// Evolutionary search time across generations `0..=n_iter`.
    pub train: f64,
    /// Final train/test prediction and metric evaluation time.
    pub predict: f64,
    /// Artifact serialization (`per_gen.csv`, `predictions.csv`, `model.json`) and reload verification time.
    pub serialize: f64,
    /// Total end-to-end run wall time.
    pub total: f64,
}

/// Structural complexity, feature usage, and reload-verification summary of the final elite model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSummary {
    /// Total structural node count of the final elite.
    pub nodes_count: usize,
    /// Effective depth of the final elite.
    pub depth: usize,
    /// Number of SLIM blocks (`Some(size)` for SLIM; `None` for GSGP and GP).
    pub block_count: Option<usize>,
    /// Raw terminal occurrence counts per feature (`Some` for reconstructed SLIM and GP; `None` otherwise).
    pub feature_counts: Option<Vec<usize>>,
    /// Whether structural reconstruction was enabled for this run.
    pub reconstruct: bool,
    /// Relative filename of the serialized model inside the run artifact directory (for example, `"model.json"`).
    pub model_path: Option<String>,
    /// Result of reloading `model.json` and checking exact test prediction parity, when performed.
    pub reloaded_match: Option<bool>,
}

/// One generation record written to `per_gen.csv`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct PerGenRow {
    pub(crate) generation: usize,
    pub(crate) elite_train_objective: f64,
    pub(crate) elite_test_metric_1: f64,
    pub(crate) elite_test_metric_2: f64,
    pub(crate) elite_nodes: usize,
    pub(crate) elite_depth: usize,
    pub(crate) mean_pop_nodes: f64,
    pub(crate) elapsed_secs: f64,
}

/// Task-polymorphic training and held-out test metrics stored inside [`RunResult`].
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "task", rename_all = "snake_case")]
pub enum TaskMetrics {
    /// Continuous regression metrics evaluated on un-resampled train and held-out test splits.
    Regression {
        /// Regression metrics evaluated on the training partition.
        train: RegressionMetrics,
        /// Regression metrics evaluated on the held-out test partition.
        test: RegressionMetrics,
    },
    /// Binary classification metrics and diagnostics evaluated on un-resampled train and test splits.
    BinaryClassification {
        /// Binary classification metrics evaluated on the un-resampled training partition.
        train: BinaryMetrics,
        /// Training-partition diagnostic indicators (including sigmoid saturation share).
        train_diagnostics: ClassificationDiagnostics,
        /// Binary classification metrics evaluated on the held-out test partition.
        test: BinaryMetrics,
        /// Held-out test diagnostic indicators.
        test_diagnostics: ClassificationDiagnostics,
    },
}

impl TaskMetrics {
    /// Returns `Some((train, test))` when this value holds [`TaskMetrics::Regression`].
    #[must_use]
    pub const fn as_regression(&self) -> Option<(&RegressionMetrics, &RegressionMetrics)> {
        match self {
            Self::Regression { train, test } => Some((train, test)),
            Self::BinaryClassification { .. } => None,
        }
    }

    /// Returns `Some((train, train_diagnostics, test, test_diagnostics))` when this value holds
    /// [`TaskMetrics::BinaryClassification`].
    #[must_use]
    pub const fn as_binary_classification(
        &self,
    ) -> Option<(
        &BinaryMetrics,
        &ClassificationDiagnostics,
        &BinaryMetrics,
        &ClassificationDiagnostics,
    )> {
        match self {
            Self::BinaryClassification {
                train,
                train_diagnostics,
                test,
                test_diagnostics,
            } => Some((train, train_diagnostics, test, test_diagnostics)),
            Self::Regression { .. } => None,
        }
    }
}

/// Task-specific scalar summary metrics embedded inside [`SummaryMetricsRow`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "task", rename_all = "snake_case")]
pub enum SummaryTaskMetrics {
    /// Compact regression summary fields exported to `results.csv`.
    Regression {
        /// Training-partition RMSE.
        #[serde(with = "crate::fs_io::f64_serde")]
        train_rmse: f64,
        /// Held-out test RMSE.
        #[serde(with = "crate::fs_io::f64_serde")]
        test_rmse: f64,
        /// Held-out test MAE.
        #[serde(with = "crate::fs_io::f64_serde")]
        test_mae: f64,
        /// Held-out test coefficient of determination (`R^2`).
        #[serde(with = "crate::fs_io::f64_serde")]
        test_r2: f64,
    },
    /// Compact binary classification summary fields exported to `results.csv`.
    BinaryClassification {
        /// Training-partition balanced accuracy.
        #[serde(with = "crate::fs_io::f64_serde")]
        train_balanced_accuracy: f64,
        /// Held-out test balanced accuracy.
        #[serde(with = "crate::fs_io::f64_serde")]
        test_balanced_accuracy: f64,
        /// Held-out test overall accuracy.
        #[serde(with = "crate::fs_io::f64_serde")]
        test_accuracy: f64,
        /// Held-out test ROC AUC.
        #[serde(with = "crate::fs_io::f64_serde")]
        test_roc_auc: f64,
        /// Held-out test average precision.
        #[serde(with = "crate::fs_io::f64_serde")]
        test_average_precision: f64,
        /// Held-out test positive-class F1 score.
        #[serde(with = "crate::fs_io::f64_serde")]
        test_f1: f64,
        /// Held-out test Matthews correlation coefficient.
        #[serde(with = "crate::fs_io::f64_serde")]
        test_mcc: f64,
        /// Held-out test ordinary sigmoid RMSE.
        #[serde(with = "crate::fs_io::f64_serde")]
        test_ordinary_rmse: f64,
        /// Held-out test class-balanced sigmoid RMSE.
        #[serde(with = "crate::fs_io::f64_serde")]
        test_balanced_rmse: f64,
        /// Held-out test logistic loss (cross-entropy).
        #[serde(default = "default_nan", with = "crate::fs_io::f64_serde")]
        test_log_loss: f64,
        /// Held-out test Brier score.
        #[serde(default = "default_nan", with = "crate::fs_io::f64_serde")]
        test_brier_score: f64,
        /// Whether held-out test predictions collapsed to a single class.
        single_class: bool,
        /// Training-partition sigmoid saturation share.
        #[serde(with = "crate::fs_io::f64_serde")]
        train_saturation_share: f64,
    },
}

/// Compact per-run summary carried back from workers and stored in [`ManifestRow`] and
/// [`AttemptRecord`] so root `results.csv` stays complete across resumes and minimal output runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SummaryMetricsRow {
    /// Task-specific scalar evaluation metrics.
    pub metrics: SummaryTaskMetrics,
    /// Final elite structural node count.
    pub nodes_count: usize,
    /// Final elite effective tree depth.
    pub depth: usize,
    /// Evolutionary training stage duration in seconds.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub train_secs: f64,
    /// Total end-to-end run wall-clock duration in seconds.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub total_secs: f64,
}

impl SummaryMetricsRow {
    /// Extracts a compact [`SummaryMetricsRow`] from a completed [`RunResult`].
    #[must_use]
    pub fn from_run_result(result: &RunResult) -> Self {
        let metrics = match &result.metrics {
            TaskMetrics::Regression { train, test } => SummaryTaskMetrics::Regression {
                train_rmse: train.rmse,
                test_rmse: test.rmse,
                test_mae: test.mae,
                test_r2: test.r2,
            },
            TaskMetrics::BinaryClassification {
                train,
                train_diagnostics,
                test,
                test_diagnostics,
            } => SummaryTaskMetrics::BinaryClassification {
                train_balanced_accuracy: train.balanced_accuracy,
                test_balanced_accuracy: test.balanced_accuracy,
                test_accuracy: test.accuracy,
                test_roc_auc: test.roc_auc,
                test_average_precision: test.average_precision,
                test_f1: test.f1,
                test_mcc: test.mcc,
                test_ordinary_rmse: test.ordinary_rmse,
                test_balanced_rmse: test.balanced_rmse,
                test_log_loss: test.log_loss,
                test_brier_score: test.brier_score,
                single_class: test_diagnostics.single_class,
                train_saturation_share: train_diagnostics.sigmoid_saturation_share,
            },
        };
        Self {
            metrics,
            nodes_count: result.model_summary.nodes_count,
            depth: result.model_summary.depth,
            train_secs: result.timings_secs.train,
            total_secs: result.timings_secs.total,
        }
    }
}

/// Complete atomic run summary optionally persisted as `result.json` inside the run directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunResult {
    /// SHA-256 of the input bytes, independent of the dataset path.
    #[serde(default)]
    pub dataset_sha256: String,
    /// Export settings used for this attempt.
    #[serde(default)]
    pub output_spec: Option<ResolvedOutputConfig>,
    /// Result schema version (currently `1`).
    pub schema_version: u32,
    /// Stable filesystem-safe run identifier.
    pub run_id: String,
    /// Numbered run directory relative to the output root, when enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_dir: Option<String>,
    /// Supervised learning task executed by this run.
    pub task: TaskKind,
    /// 64-character SHA-256 hex digest of the canonical 12-field [`RunKey`].
    pub config_hash: String,
    /// 64-character SHA-256 hex digest of all algorithm-affecting
    /// [`SingleRunConfig`](crate::run_config::SingleRunConfig) parameters.
    #[serde(default)]
    pub execution_params_hash: String,
    /// 64-character SHA-256 hex digest of the train/test split indices.
    pub split_hash: String,
    /// Sorted list of experiment identifiers referencing this run.
    pub experiments: Vec<String>,
    /// Canonical 12-field run key with resolved `model_seed`.
    pub key: RunKey,
    /// 1-based attempt number that produced this result.
    pub attempt: u32,
    /// Final run status (`Completed` if all validation invariants passed, otherwise `InvalidMetrics`).
    pub status: AttemptStatus,
    /// Detailed run validation report.
    pub validation: RunValidationReport,
    /// Binary target encoding metadata (`Some` for binary classification, `None` for regression).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minority_encoding: Option<MinorityEncoding>,
    /// Regression target standardization parameters (`Some` when `preprocessing.scale_targets` is `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_scaler: Option<TargetScaler>,
    /// Task-specific training and held-out test metrics.
    pub metrics: TaskMetrics,
    /// Structural complexity, feature counts, and model reload-parity metadata.
    pub model_summary: ModelSummary,
    /// Per-stage monotonic timings in seconds.
    pub timings_secs: StageTimingsSecs,
    /// Execution environment metadata captured inside the executing worker.
    pub environment: EnvironmentInfo,
    /// Whether evolutionary search stopped early before completing all `n_iter` generations.
    #[serde(default)]
    pub early_stopped: bool,
    /// Reason evolutionary search terminated.
    #[serde(default)]
    pub stop_reason: StopReason,
    /// Generation index of the selected elite (best validation generation, or final generation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_generation: Option<usize>,
    /// Best validation fitness observed when validation-based selection was active, in original
    /// target units.
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub validation_fitness: Option<f64>,
    /// Final generation completed during this run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_generation: Option<usize>,
    /// Fitted binary decision threshold in `[0.0, 1.0]` when `ThresholdStrategy::Youden` is active (`None` for `FixedZeroFive`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_threshold: Option<f64>,
}

/// Per-method rank and win/tie/loss summary across matched Friedman blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MethodRankSummary {
    /// Method group label (matching [`GroupMetricSummary::group`]).
    pub group: String,
    /// Mean within-block rank (`1` = best).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub avg_rank: f64,
    /// Number of blocks where this method is strictly uniquely best.
    pub wins: usize,
    /// Number of blocks where this method ties for best with at least one other method.
    pub ties: usize,
    /// Number of blocks where another method is strictly better.
    pub losses: usize,
}

/// Friedman omnibus rank test summary across complete `(dataset, split_seed)` blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FriedmanAnalysis {
    /// Underlying Friedman / Iman-Davenport / Nemenyi test result.
    #[serde(flatten)]
    pub result: FriedmanResult,
    /// Ordered method group labels corresponding to `result.avg_ranks` and `method_ranks`.
    pub groups: Vec<String>,
    /// Per-method rank and win/tie/loss breakdown.
    pub method_ranks: Vec<MethodRankSummary>,
}

/// Per-dataset grouped descriptive metric summaries across splits and seeds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetMetricAnalysis {
    /// Dataset identifier.
    pub dataset: String,
    /// Per-method descriptive summaries on this dataset ordered deterministically by group name.
    pub groups: Vec<GroupMetricSummary>,
}

/// Grouped descriptive summaries and paired Wilcoxon + Holm-Bonferroni comparisons for one metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricAnalysis {
    /// Metric identifier analyzed (for example, `"test_r2"` or `"test_log_loss"`).
    pub metric: String,
    /// Whether larger values of `metric` are better.
    pub higher_is_better: bool,
    /// Per-method descriptive summaries ordered deterministically by group name.
    pub groups: Vec<GroupMetricSummary>,
    /// Paired Wilcoxon signed-rank comparisons with Holm-Bonferroni adjusted $p$-values.
    pub pairwise: Vec<PairwiseComparison>,
    /// Pseudoreplication-free paired Wilcoxon comparisons aggregated by median per `(dataset, split_seed)`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub split_aggregated_pairwise: Vec<PairwiseComparison>,
    /// Friedman omnibus rank test across complete `(dataset, split_seed)` blocks (`B >= 2`, `k >= 2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friedman: Option<FriedmanAnalysis>,
    /// Per-dataset grouped descriptive summaries across splits and seeds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_dataset: Vec<DatasetMetricAnalysis>,
}

/// Descriptive group statistics and paired inferential comparisons for a completed campaign.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CampaignAnalysis {
    /// Analysis schema version ([`CAMPAIGN_ANALYSIS_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Supervised learning task evaluated in this campaign.
    pub task: TaskKind,
    /// Primary test metric analyzed (`"test_rmse"` or `"test_balanced_accuracy"` by default).
    pub primary_metric: String,
    /// Whether larger values of `primary_metric` are better.
    pub higher_is_better: bool,
    /// Per-method descriptive summaries ordered deterministically by group name.
    pub groups: Vec<GroupMetricSummary>,
    /// Paired Wilcoxon signed-rank comparisons with Holm-Bonferroni adjusted $p$-values.
    pub pairwise: Vec<PairwiseComparison>,
    /// Pseudoreplication-free paired Wilcoxon comparisons aggregated by median per `(dataset, split_seed)`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub split_aggregated_pairwise: Vec<PairwiseComparison>,
    /// Friedman omnibus rank test across complete `(dataset, split_seed)` blocks (`B >= 2`, `k >= 2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friedman: Option<FriedmanAnalysis>,
    /// Per-dataset grouped descriptive summaries across splits and seeds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_dataset: Vec<DatasetMetricAnalysis>,
    /// Additional scale-invariant or calibration metrics automatically summarized alongside `primary_metric`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub secondary_metrics: Vec<MetricAnalysis>,
}

/// Append-only ledger entry written as one JSON line in `attempts.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttemptRecord {
    /// Run identifier matching [`RunSpec::run_id`](crate::run_config::RunSpec::run_id).
    pub run_id: String,
    /// 1-based attempt number for this run.
    pub attempt: u32,
    /// Logical worker slot identifier (for example, `"mp-worker-0"` or `"thread-worker-0"`).
    pub worker_id: String,
    /// Worker OS process ID, when known.
    pub pid: Option<u32>,
    /// Scheduler job ID captured for this attempt, if present.
    pub scheduler_job_id: Option<String>,
    /// Scheduler array task ID captured for this attempt, if present.
    pub scheduler_task_id: Option<String>,
    /// Hostname where the attempt executed.
    pub host: String,
    /// CPU model where the attempt executed.
    pub cpu_model: String,
    /// Attempt start timestamp in milliseconds since Unix epoch.
    pub started_unix_ms: u128,
    /// Attempt end timestamp in milliseconds since Unix epoch.
    pub ended_unix_ms: u128,
    /// Monotonic wall-clock duration of the attempt in seconds.
    pub wall_secs: f64,
    /// Terminal status of this attempt.
    pub status: AttemptStatus,
    /// Process exit code if a child process terminated unexpectedly or timed out.
    pub exit_code: Option<i32>,
    /// Diagnostic explanation for non-`Completed` attempts.
    pub failure_reason: Option<String>,
    /// Last evolutionary generation completed before finishing or failing, if known.
    pub last_completed_generation: Option<usize>,
    /// Relative artifact directory path under the campaign output directory (empty if disabled).
    pub artifact_dir: String,
    /// Relative path to `result.json` under the campaign output directory (empty if disabled).
    pub summary_path: String,
    /// Relative path to `per_gen.csv` under the campaign output directory (empty if disabled).
    pub per_gen_log_path: String,
    /// Compact metrics snapshot captured when the attempt finished evaluation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<SummaryMetricsRow>,
}

/// One unique run entry inside [`CampaignManifest::rows`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestRow {
    /// SHA-256 of the input bytes used by the recorded attempt.
    #[serde(default)]
    pub dataset_sha256: String,
    /// Export settings for runs without a result file.
    #[serde(default)]
    pub output_spec: Option<ResolvedOutputConfig>,
    /// Stable filesystem-safe run identifier.
    pub run_id: String,
    /// 64-character SHA-256 hex digest of the canonical 12-field [`RunKey`].
    pub config_hash: String,
    /// 64-character SHA-256 hex digest of all algorithm-affecting
    /// [`SingleRunConfig`](crate::run_config::SingleRunConfig) parameters.
    #[serde(default)]
    pub execution_params_hash: String,
    /// 64-character SHA-256 hex digest of the train/test split indices.
    pub split_hash: String,
    /// Sorted experiment identifiers referencing this unique run.
    pub experiments: Vec<String>,
    /// Canonical 12-field run key.
    pub key: RunKey,
    /// Latest known status for this run.
    pub status: AttemptStatus,
    /// Highest attempt number recorded or queued for this run (`0` before its first attempt ends).
    pub latest_attempt: u32,
    /// Relative artifact directory path under the campaign output directory (empty if disabled).
    pub artifact_dir: String,
    /// Compact metrics snapshot populated on completion or resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<SummaryMetricsRow>,
}

/// Top-level `manifest.json` written atomically before and after campaign execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CampaignManifest {
    /// Manifest schema version (currently `1`).
    pub schema_version: u32,
    /// Campaign identifier matching
    /// [`CampaignConfig::campaign_name`](crate::run_config::CampaignConfig::campaign_name).
    pub campaign_name: String,
    /// Supervised learning task executed by the campaign.
    #[serde(default)]
    pub task: TaskKind,
    /// Manifest creation timestamp in milliseconds since Unix epoch.
    pub created_unix_ms: u128,
    /// Coordinator host and execution environment metadata.
    pub environment: EnvironmentInfo,
    /// Deduplication and grid-expansion summary for the campaign.
    pub summary: CampaignExpansionSummary,
    /// Ordered unique run rows matching
    /// [`CampaignConfig::expand_runs`](crate::run_config::CampaignConfig::expand_runs).
    pub rows: Vec<ManifestRow>,
}

/// Deterministic mapping written to `experiment_run_map.json` linking each experiment ID to its runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperimentRunMap {
    /// Schema version (currently `1`).
    pub schema_version: u32,
    /// Campaign identifier matching
    /// [`CampaignConfig::campaign_name`](crate::run_config::CampaignConfig::campaign_name).
    pub campaign_name: String,
    /// Map from experiment ID to ordered unique `run_id` entries belonging to that experiment.
    pub experiments: BTreeMap<String, Vec<String>>,
}

/// Summary report returned by [`run_campaign`](crate::campaign::run_campaign) and
/// [`run_campaign_with_options`](crate::campaign::run_campaign_with_options).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CampaignReport {
    /// Path to the campaign `manifest.json`.
    pub manifest_path: PathBuf,
    /// Path to the append-only `attempts.jsonl` ledger.
    pub attempts_path: PathBuf,
    /// Path to `experiment_run_map.json`.
    pub experiment_map_path: PathBuf,
    /// Path to the flat root `results.csv` summary table when `output.write_summary_csv` is `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub results_csv_path: Option<PathBuf>,
    /// Total unique runs declared by the campaign.
    pub total_runs: usize,
    /// Total runs ending in [`AttemptStatus::Completed`] (including `skipped_existing`).
    pub completed: usize,
    /// Subset of `completed` runs already valid on disk that were skipped on resume.
    pub skipped_existing: usize,
    /// Total runs ending in [`AttemptStatus::Failed`] or [`AttemptStatus::OutOfMemory`].
    pub failed: usize,
    /// Total runs ending in [`AttemptStatus::InvalidMetrics`].
    pub invalid_metrics: usize,
    /// Total runs ending in [`AttemptStatus::ConfigurationMismatch`].
    pub configuration_mismatch: usize,
    /// Total runs ending in [`AttemptStatus::Timeout`].
    pub timed_out: usize,
    /// Total coordinator wall-clock time in seconds.
    pub wall_secs: f64,
}

/// Output returned by [`run_from_config_file`](crate::campaign::run_from_config_file),
/// [`run_from_config_file_with_options`](crate::campaign::run_from_config_file_with_options),
/// [`run_from_config_str`](crate::campaign::run_from_config_str), and
/// [`run_from_config_str_with_options`](crate::campaign::run_from_config_str_with_options).
#[derive(Debug, Clone, PartialEq)]
pub enum ConfigRunOutput {
    /// Result of executing a standalone [`SingleRunConfig`](crate::run_config::SingleRunConfig).
    Single(Box<RunResult>),
    /// Report from executing a multi-experiment [`CampaignConfig`](crate::run_config::CampaignConfig).
    Campaign(CampaignReport),
}

/// Read-only status summary produced by
/// [`load_campaign_status`](crate::campaign::load_campaign_status).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignStatusSummary {
    /// Campaign identifier from `manifest.json`.
    pub campaign_name: String,
    /// Path to the loaded `manifest.json`.
    pub manifest_path: PathBuf,
    /// Path to `attempts.jsonl` inside the campaign output directory.
    pub attempts_path: PathBuf,
    /// Total unique runs listed in the manifest.
    pub total_runs: usize,
    /// Total attempt records present in `attempts.jsonl` (`0` if absent).
    pub total_attempts: usize,
    /// Run counts keyed by canonical `SCREAMING_SNAKE_CASE` [`AttemptStatus`] name.
    pub status_counts: BTreeMap<String, usize>,
}

/// Coordinator options passed to
/// [`run_campaign_with_options`](crate::campaign::run_campaign_with_options) and
/// [`run_from_config_file_with_options`](crate::campaign::run_from_config_file_with_options).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CampaignRunnerOptions {
    /// Optional explicit path to the worker executable (`flora`) used in
    /// [`ExecutionMode::Multiprocess`](crate::run_config::ExecutionMode::Multiprocess).
    /// Defaults to [`std::env::current_exe`] when running as `flora`, or a sibling `flora`
    /// executable.
    pub worker_binary: Option<PathBuf>,
}

/// Execution overrides controlling a single run via
/// [`execute_single_run`](crate::campaign::execute_single_run).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SingleRunExecutionOptions {
    /// 1-based attempt number recorded in [`RunResult::attempt`] (default: `1`).
    pub attempt: u32,
    /// Experiment identifiers recorded in [`RunResult::experiments`] (default: `["single"]`).
    pub experiments: Vec<String>,
    /// Optional fallback data directory if `config.data_dir` and `config.dataset_path` are unset.
    pub fallback_data_dir: Option<PathBuf>,
    /// Optional explicit artifact directory overriding `{output_dir}/runs/{dataset}/{run_id}` (or `runs/{run_id}`).
    pub artifact_dir: Option<PathBuf>,
    /// Optional override for `config.output.validate_reloaded_model` (`None` uses the resolved output config).
    pub validate_reloaded_model: Option<bool>,
    /// Force `n_jobs = 1` inside the evolutionary solver (default: `false`).
    pub enforce_single_thread: bool,
}

impl Default for SingleRunExecutionOptions {
    fn default() -> Self {
        Self {
            attempt: 1,
            experiments: vec!["single".to_string()],
            fallback_data_dir: None,
            artifact_dir: None,
            validate_reloaded_model: None,
            enforce_single_thread: false,
        }
    }
}

#[cfg(test)]
pub(super) fn test_temp_dir(label: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "flora_campaign_unit_{label}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create unit temp dir");
    dir
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attempt_status_serializes_as_screaming_snake_case() {
        let cases = [
            (AttemptStatus::Missing, "\"MISSING\""),
            (AttemptStatus::Submitted, "\"SUBMITTED\""),
            (AttemptStatus::Running, "\"RUNNING\""),
            (AttemptStatus::Timeout, "\"TIMEOUT\""),
            (AttemptStatus::OutOfMemory, "\"OUT_OF_MEMORY\""),
            (AttemptStatus::Failed, "\"FAILED\""),
            (AttemptStatus::Incomplete, "\"INCOMPLETE\""),
            (AttemptStatus::InvalidMetrics, "\"INVALID_METRICS\""),
            (
                AttemptStatus::ConfigurationMismatch,
                "\"CONFIGURATION_MISMATCH\"",
            ),
            (AttemptStatus::Completed, "\"COMPLETED\""),
        ];
        for (status, expected) in cases {
            let encoded = serde_json::to_string(&status).expect("serialize status");
            assert_eq!(encoded, expected);
            let decoded: AttemptStatus = serde_json::from_str(&encoded).expect("deserialize");
            assert_eq!(decoded, status);
            assert_eq!(format!("\"{}\"", status.as_str()), expected);
        }
    }
}
