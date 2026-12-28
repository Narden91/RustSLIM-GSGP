//! Multiprocessing and threaded batch runner, resumable attempt ledger, and single-run executor
//! for continuous regression and binary classification.
//!
//! Loads CSV or comma-delimited text datasets with automatic header detection, caches raw
//! [`Dataset`] tables inside persistent workers, and creates shared verified train/test splits
//! ([`SplitStrategy::Stratified`] or [`SplitStrategy::Random`]) before parallel dispatch.
//! Optional preprocessing ([`StandardScaler`], minority-as-`1` label encoding, and
//! [`fit_resample_smote`]) fits only on training data. Output verbosity is governed by
//! [`OutputProfile`](crate::run_config::OutputProfile) (`minimal`, `standard`, `full`), writing
//! a flat campaign-root `results.csv` summary table alongside optional sharded per-run artifacts.
//! [`ExecutionMode::Multiprocess`] runs persistent single-threaded child workers with bounded
//! `stderr` capture, timeouts, crash classification, and automatic respawn;
//! [`ExecutionMode::Threads`] runs the same jobs in a Rayon pool with bit-exact results.

mod output;

use crate::algorithms::common::{
    split_train_validation, validate_early_stopping, RunStats, StopReason,
};
use crate::algorithms::gp::{gp_with_validation_and_observer_and_stats, GpIndividual};
use crate::algorithms::gsgp::{gsgp_with_validation_and_observer_and_stats, GsgpTree};
use crate::algorithms::slim::{slim_with_validation_and_observer_and_stats, SlimIndividual};
use crate::classification::{
    count_gp_features, count_slim_features, encode_minority_as_one,
    evaluate_binary_classification_allow_nonfinite,
    evaluate_binary_classification_at_threshold_allow_nonfinite,
    evaluate_regression_allow_nonfinite, fit_resample_smote, optimal_threshold_youden,
    predict_binary_from_scores, predict_binary_from_scores_at_threshold, random_train_test_split,
    stratified_train_test_split, validate_full_run_metrics, validate_full_run_metrics_at_threshold,
    validate_regression_run_metrics, BinaryMetrics, ClassificationDiagnostics, MinorityEncoding,
    RegressionMetrics, RunValidationInput, RunValidationReport, SmoteConfig, StandardScaler,
    StratifiedSplit, TargetScaler,
};
use crate::datasets::{load_delimited_str, DelimitedOptions, Delimiter};
use crate::fitness::{balanced_sigmoid_rmse, r2_score, rmse, sigmoid_rmse};
use crate::fs_io::{ensure_parent_dir, load_json, save_json_atomic, write_atomic};
use crate::run_config::{
    CampaignConfig, CampaignExpansionSummary, ConfigDocument, ExecutionMode, ImbalanceTreatment,
    MethodKind, ObjectiveKind, ResolvedOutputConfig, RunFilter, RunKey, RunSpec, SingleRunConfig,
    SplitStrategy, TaskKind, ThresholdStrategy,
};
use crate::stats::{
    friedman_test, holm_bonferroni, summarize_sample, wilcoxon_signed_rank, FriedmanResult,
    GroupMetricSummary, PairwiseComparison,
};
use crate::types::{Dataset, Matrix, Result, SlimError};
use output::{
    append_single_index, format_analysis_csv, format_results_csv, relative_run_artifact_dir,
    RunFolders,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::{self, Write as _};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write as _};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Schema version recorded in [`RunResult::schema_version`], [`CampaignManifest::schema_version`],
/// and [`ExperimentRunMap::schema_version`].
pub const CAMPAIGN_SCHEMA_VERSION: u32 = 1;

/// Schema version recorded in [`CampaignAnalysis::schema_version`].
pub const CAMPAIGN_ANALYSIS_SCHEMA_VERSION: u32 = 1;

const fn default_nan() -> f64 {
    f64::NAN
}

/// Maximum bytes retained per run from a child worker's `stderr` stream.
const MAX_STDERR_CAPTURE_BYTES: usize = 16 * 1024;

/// Environment guard preventing recursive worker spawning outside `slim_campaign`.
const WORKER_RECURSION_ENV: &str = "SLIM_CAMPAIGN_IN_WORKER";

/// Flush an atomic `manifest.json` checkpoint at least every this many completed attempts.
const MANIFEST_CHECKPOINT_INTERVAL_ATTEMPTS: usize = 256;

/// Flush an atomic `manifest.json` checkpoint at least once every this many seconds.
const MANIFEST_CHECKPOINT_INTERVAL_SECS: u64 = 120;

/// Serialize manifests compactly above this row threshold to keep large-campaign checkpoints fast.
const MANIFEST_COMPACT_ROW_THRESHOLD: usize = 1_000;

fn save_manifest_atomic(path: &Path, manifest: &CampaignManifest) -> Result<()> {
    let bytes = if manifest.rows.len() > MANIFEST_COMPACT_ROW_THRESHOLD {
        serde_json::to_vec(manifest)?
    } else {
        serde_json::to_vec_pretty(manifest)?
    };
    write_atomic(path, &bytes)
}

fn save_json_with_compact<T: Serialize>(path: &Path, value: &T, compact: bool) -> Result<()> {
    let bytes = if compact {
        serde_json::to_vec(value)?
    } else {
        serde_json::to_vec_pretty(value)?
    };
    write_atomic(path, &bytes)
}

// ---------------------------------------------------------------------------
// 1. Status, Environment, Timing, Metrics, Result, Ledger & Manifest Types
// ---------------------------------------------------------------------------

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
    /// Version of the `slim_gsgp` crate (`CARGO_PKG_VERSION`).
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
///
/// The two held-out test metrics are task-dependent:
/// - [`TaskKind::BinaryClassification`]: `elite_test_metric_1` is ordinary sigmoid RMSE and
///   `elite_test_metric_2` is class-balanced sigmoid RMSE.
/// - [`TaskKind::Regression`]: `elite_test_metric_1` is RMSE and `elite_test_metric_2` is `R^2`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PerGenRow {
    /// Generation index (`0` for initialization, `1..=n_iter` for evolution).
    pub generation: usize,
    /// Elite training fitness under the configured objective.
    pub elite_train_objective: f64,
    /// Primary held-out test metric (ordinary sigmoid RMSE for classification; RMSE for regression).
    pub elite_test_metric_1: f64,
    /// Secondary held-out test metric (balanced sigmoid RMSE for classification; `R^2` for regression).
    pub elite_test_metric_2: f64,
    /// Elite structural node count at this generation.
    pub elite_nodes: usize,
    /// Elite structural depth at this generation.
    pub elite_depth: usize,
    /// Arithmetic mean node count across the population at this generation.
    pub mean_pop_nodes: f64,
    /// Generation wall-clock time in seconds.
    pub elapsed_secs: f64,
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
    /// Result schema version (always [`CAMPAIGN_SCHEMA_VERSION`]).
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
    /// 64-character SHA-256 hex digest of all algorithm-affecting [`SingleRunConfig`] parameters.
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
    /// Pseudoreplication-free paired Wilcoxon comparisons aggregated by median per `(dataset, split_seed)` when replicates exist across multiple blocks.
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
    /// Pseudoreplication-free paired Wilcoxon comparisons aggregated by median per `(dataset, split_seed)` when replicates exist across multiple blocks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub split_aggregated_pairwise: Vec<PairwiseComparison>,
    /// Friedman omnibus rank test across complete `(dataset, split_seed)` blocks (`B >= 2`, `k >= 2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friedman: Option<FriedmanAnalysis>,
    /// Per-dataset grouped descriptive summaries across splits and seeds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_dataset: Vec<DatasetMetricAnalysis>,
    /// Additional scale-invariant or calibration metrics automatically summarized alongside
    /// `primary_metric` (`test_r2` / `test_mae` for regression; `test_roc_auc` / `test_log_loss` /
    /// `test_brier_score` for binary classification).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub secondary_metrics: Vec<MetricAnalysis>,
}

/// Append-only ledger entry written as one JSON line in `attempts.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttemptRecord {
    /// Run identifier matching [`RunSpec::run_id`].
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
    /// 64-character SHA-256 hex digest of all algorithm-affecting [`SingleRunConfig`] parameters.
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
    /// Manifest schema version (always [`CAMPAIGN_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Campaign identifier matching [`CampaignConfig::campaign_name`].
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
    /// Ordered unique run rows matching [`CampaignConfig::expand_runs`].
    pub rows: Vec<ManifestRow>,
}

/// Deterministic mapping written to `experiment_run_map.json` linking each experiment ID to its runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperimentRunMap {
    /// Schema version (always [`CAMPAIGN_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Campaign identifier matching [`CampaignConfig::campaign_name`].
    pub campaign_name: String,
    /// Map from experiment ID to ordered unique `run_id` entries belonging to that experiment.
    pub experiments: BTreeMap<String, Vec<String>>,
}

/// Summary report returned by [`run_campaign`] and [`run_campaign_with_options`].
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

/// Output returned by [`run_from_config_file`], [`run_from_config_file_with_options`],
/// [`run_from_config_str`], and [`run_from_config_str_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub enum ConfigRunOutput {
    /// Result of executing a standalone [`SingleRunConfig`].
    Single(Box<RunResult>),
    /// Report from executing a multi-experiment [`CampaignConfig`].
    Campaign(CampaignReport),
}

/// Read-only status summary produced by [`load_campaign_status`].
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

/// Coordinator options passed to [`run_campaign_with_options`] and [`run_from_config_file_with_options`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CampaignRunnerOptions {
    /// Optional explicit path to the worker executable (`slim_campaign`) used in
    /// [`ExecutionMode::Multiprocess`]. Defaults to [`std::env::current_exe`] when running as
    /// `slim_campaign`, or a sibling `slim_campaign` executable.
    pub worker_binary: Option<PathBuf>,
}

/// Execution overrides controlling a single run via [`execute_single_run`].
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

// ---------------------------------------------------------------------------
// 2. Environment, Timestamp, Formatting, and Synchronization Helpers
// ---------------------------------------------------------------------------

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn now_unix_ms() -> u128 {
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

fn detect_host() -> String {
    non_empty_env("COMPUTERNAME")
        .or_else(|| non_empty_env("HOSTNAME"))
        .unwrap_or_else(|| "unknown".to_string())
}

fn detect_cpu_model() -> String {
    if let Some(id) = non_empty_env("PROCESSOR_IDENTIFIER") {
        return id;
    }
    if let Ok(file) = File::open("/proc/cpuinfo") {
        let mut reader = BufReader::new(file.take(64 * 1024));
        let mut line = String::new();
        while reader.read_line(&mut line).unwrap_or(0) > 0 {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some((_, val)) = rest.split_once(':') {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        return trimmed.to_string();
                    }
                }
            }
            line.clear();
        }
    }
    format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS)
}

fn detect_peak_rss_bytes() -> Option<u64> {
    let file = File::open("/proc/self/status").ok()?;
    let mut reader = BufReader::new(file.take(32 * 1024));
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap_or(0) > 0 {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let mut parts = rest.split_whitespace();
            if let Some(val_str) = parts.next() {
                if let Ok(kb) = val_str.parse::<u64>() {
                    return kb.checked_mul(1024);
                }
            }
        }
        line.clear();
    }
    None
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

/// Formats an `f64` for CSV export with optional significant-digit precision.
///
/// - Non-finite values format deterministically as `"NaN"`, `"inf"`, or `"-inf"`.
/// - `-0.0` normalizes to `"0"`.
/// - `precision == None` uses exact lossless Rust `f64` display formatting.
/// - `precision == Some(p)` (`p` clamped to `1..=17`) formats with `p` significant digits and
///   no trailing zeros (e.g. `0.461234`, `0`, `1.2e-5`).
#[must_use]
pub fn format_csv_f64(value: f64, precision: Option<usize>) -> String {
    let mut buf = String::new();
    push_csv_f64(&mut buf, value, precision);
    buf
}

fn push_csv_f64(out: &mut String, value: f64, precision: Option<usize>) {
    if value.is_nan() {
        out.push_str("NaN");
        return;
    }
    if value.is_infinite() {
        if value.is_sign_negative() {
            out.push_str("-inf");
        } else {
            out.push_str("inf");
        }
        return;
    }
    if value == 0.0 {
        out.push('0');
        return;
    }

    let Some(raw_prec) = precision else {
        let _ = write!(out, "{value}");
        return;
    };

    let p = raw_prec.clamp(1, 17);
    let neg = value.is_sign_negative();
    let abs = value.abs();
    let sci = format!("{abs:.prec$e}", prec = p - 1);
    let Some((mantissa, exp_str)) = sci.split_once('e') else {
        let _ = write!(out, "{value}");
        return;
    };
    let Ok(exp) = exp_str.parse::<i32>() else {
        let _ = write!(out, "{value}");
        return;
    };

    let mut digits = String::with_capacity(p);
    for ch in mantissa.chars() {
        if ch != '.' {
            digits.push(ch);
        }
    }
    if digits.is_empty() {
        let _ = write!(out, "{value}");
        return;
    }

    if neg {
        out.push('-');
    }

    let p_i32 = p as i32;
    if exp < -4 || exp >= p_i32 {
        let trimmed = digits.trim_end_matches('0');
        let sig = if trimmed.is_empty() { "0" } else { trimmed };
        let mut chars = sig.chars();
        if let Some(first) = chars.next() {
            out.push(first);
            let rest = chars.as_str();
            if !rest.is_empty() {
                out.push('.');
                out.push_str(rest);
            }
        }
        let _ = write!(out, "e{exp}");
    } else if exp < 0 {
        out.push_str("0.");
        let leading_zeros = (-exp - 1) as usize;
        for _ in 0..leading_zeros {
            out.push('0');
        }
        let trimmed = digits.trim_end_matches('0');
        out.push_str(if trimmed.is_empty() { "0" } else { trimmed });
    } else {
        let int_len = (exp + 1) as usize;
        if int_len >= digits.len() {
            out.push_str(&digits);
            for _ in 0..(int_len - digits.len()) {
                out.push('0');
            }
        } else {
            let (int_part, frac_raw) = digits.split_at(int_len);
            let frac_part = frac_raw.trim_end_matches('0');
            out.push_str(int_part);
            if !frac_part.is_empty() {
                out.push('.');
                out.push_str(frac_part);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. CSV Auto-Detection, DatasetCache, Target Prep, and Split Preparation
// ---------------------------------------------------------------------------

/// Returns whether the first non-empty row looks like a header: either it contains a non-numeric
/// field, or it is a purely integer column-index header (for example `0,1,2,...,625,627` as in
/// `bioavailability.txt`, `ld50.txt`, and `ppb.txt`).
///
/// Strips an optional leading UTF-8 BOM (`\u{feff}`) before inspecting the first line.
///
/// # Errors
///
/// Returns [`SlimError::Io`] if the file cannot be opened or read.
pub fn detect_csv_has_header(path: &Path) -> Result<bool> {
    Ok(table_options(path)?.has_header)
}

/// Detects plain unsigned-integer column-index headers such as `0,1,2,...,N-1` or `1,2,3,...,N`
/// (allowing one skipped ID before the target column, such as `...,625,627` in `ppb.txt`).
///
/// A larger jump, such as `1,2,3,10`, is a data row. A data row such as `1,2,3,4` cannot be told
/// apart from a header.
fn is_numeric_index_header<'a, I>(fields: I) -> bool
where
    I: IntoIterator<Item = &'a str>,
{
    let mut ints = Vec::new();
    for raw in fields {
        let s = raw.trim();
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        let Ok(v) = s.parse::<u64>() else {
            return false;
        };
        ints.push(v);
    }
    if ints.len() < 4 {
        return false;
    }
    let start = ints[0];
    if start > 1 {
        return false;
    }
    let n_prefix = ints.len() - 1;
    let prefix_contiguous = ints[..n_prefix]
        .iter()
        .enumerate()
        .all(|(idx, &v)| v == start + idx as u64);
    let step = ints[n_prefix].saturating_sub(ints[n_prefix - 1]);
    prefix_contiguous && (1..=2).contains(&step)
}

fn table_options_for_first_line(path: &Path, slice: &str) -> Option<DelimitedOptions> {
    let trimmed = slice.trim();
    if trimmed.is_empty() {
        return None;
    }
    let non_numeric = |field: &str| !field.trim().parse::<f64>().is_ok_and(f64::is_finite);
    if !trimmed.contains(',') {
        let has_header = trimmed.split_whitespace().any(non_numeric)
            || is_numeric_index_header(trimmed.split_whitespace());
        return Some(DelimitedOptions {
            delimiter: Delimiter::Whitespace,
            has_header,
            drop_first_col: false,
        });
    }
    let has_header =
        trimmed.split(',').any(non_numeric) || is_numeric_index_header(trimmed.split(','));
    Some(DelimitedOptions {
        delimiter: Delimiter::Comma,
        has_header,
        drop_first_col: path.ends_with("bike_sharing_day.txt") && trimmed.starts_with("dteday,"),
    })
}

fn table_options_for_content(path: &Path, content: &str) -> DelimitedOptions {
    let mut is_first_line = true;
    for raw_line in content.lines() {
        let slice = if is_first_line {
            is_first_line = false;
            raw_line.strip_prefix('\u{feff}').unwrap_or(raw_line)
        } else {
            raw_line
        };
        if let Some(opts) = table_options_for_first_line(path, slice) {
            return opts;
        }
    }
    DelimitedOptions::default()
}

fn table_options(path: &Path) -> Result<DelimitedOptions> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut is_first_line = true;

    loop {
        line.clear();
        let bytes = reader.read_line(&mut line)?;
        if bytes == 0 {
            return Ok(DelimitedOptions::default());
        }
        let slice = if is_first_line {
            is_first_line = false;
            line.strip_prefix('\u{feff}').unwrap_or(&line)
        } else {
            line.as_str()
        };
        if let Some(opts) = table_options_for_first_line(path, slice) {
            return Ok(opts);
        }
    }
}

/// Loads a comma- or whitespace-delimited table, omitting the bike-sharing example's date index.
///
/// # Errors
///
/// Returns [`SlimError::Io`], [`SlimError::Parse`], [`SlimError::ShapeMismatch`], or
/// [`SlimError::InvalidInput`] if reading or parsing fails.
pub fn load_dataset(path: &Path) -> Result<Dataset> {
    let content = fs::read_to_string(path)?;
    load_delimited_str(&content, table_options_for_content(path, &content))
}

/// Loads a binary classification CSV file with header auto-detection and encodes the minority
/// class as `1.0` via [`encode_minority_as_one`].
///
/// # Errors
///
/// Returns [`SlimError::Io`], [`SlimError::Parse`], [`SlimError::ShapeMismatch`], or
/// [`SlimError::InvalidInput`] if reading, parsing, or binary label encoding fails.
pub fn load_encoded_dataset(path: &Path) -> Result<(Dataset, MinorityEncoding)> {
    let raw = load_dataset(path)?;
    let (y_encoded, encoding) = encode_minority_as_one(&raw.y)?;
    let encoded_dataset = Dataset::new(raw.x, y_encoded)?;
    Ok((encoded_dataset, encoding))
}

/// In-process dataset cache keyed by CSV path storing parsed raw [`Dataset`] instances.
///
/// Caching raw targets without forcing binary label encoding allows both continuous regression
/// and binary classification runs to share one [`DatasetCache`] seamlessly inside persistent
/// workers.
#[derive(Debug, Default)]
pub struct DatasetCache {
    entries: HashMap<PathBuf, (Arc<Dataset>, String)>,
}

impl DatasetCache {
    /// Creates an empty [`DatasetCache`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    /// Returns the number of cached dataset files currently loaded.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no datasets are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns a cached raw [`Dataset`] for `path`, reading and parsing it on first access.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`load_dataset`].
    pub fn get_or_load(&mut self, path: &Path) -> Result<Arc<Dataset>> {
        Ok(self.load_with_digest(path)?.0)
    }

    fn load_with_digest(&mut self, path: &Path) -> Result<(Arc<Dataset>, String)> {
        if let Some(entry) = self.entries.get(path) {
            return Ok(entry.clone());
        }
        let content = fs::read_to_string(path)?;
        let opts = table_options_for_content(path, &content);
        let loaded = (
            Arc::new(load_delimited_str(&content, opts)?),
            crate::classification::sha256_hex(content.as_bytes()),
        );
        self.entries.insert(path.to_path_buf(), loaded.clone());
        Ok(loaded)
    }
}

fn prepare_targets(
    raw_y: &[f64],
    task: TaskKind,
    encode_minority: bool,
) -> Result<(Cow<'_, [f64]>, Option<MinorityEncoding>)> {
    match task {
        TaskKind::Regression => {
            if raw_y.is_empty() {
                return Err(SlimError::InvalidInput(
                    "regression target vector y must be non-empty".into(),
                ));
            }
            for (idx, &v) in raw_y.iter().enumerate() {
                if !v.is_finite() {
                    return Err(SlimError::InvalidInput(format!(
                        "regression target vector y contains non-finite value {v} at index {idx}"
                    )));
                }
            }
            Ok((Cow::Borrowed(raw_y), None))
        }
        TaskKind::BinaryClassification => {
            if encode_minority {
                let (encoded, meta) = encode_minority_as_one(raw_y)?;
                Ok((Cow::Owned(encoded), Some(meta)))
            } else {
                if raw_y.is_empty() {
                    return Err(SlimError::InvalidInput(
                        "binary classification target vector y must be non-empty".into(),
                    ));
                }
                let mut n0 = 0usize;
                let mut n1 = 0usize;
                for (idx, &v) in raw_y.iter().enumerate() {
                    if v == 0.0 {
                        n0 += 1;
                    } else if v == 1.0 {
                        n1 += 1;
                    } else {
                        return Err(SlimError::InvalidInput(format!(
                            "y must contain only binary labels {{0, 1}}, found {v} at index {idx}"
                        )));
                    }
                }
                if n0 == 0 || n1 == 0 {
                    return Err(SlimError::InvalidInput(format!(
                        "y must contain both binary classes 0 and 1 (got class0={n0}, class1={n1})"
                    )));
                }
                let meta = MinorityEncoding {
                    original_minority_label: 1,
                    original_majority_label: 0,
                    flipped: false,
                    n_minority: n1,
                    n_majority: n0,
                };
                Ok((Cow::Borrowed(raw_y), Some(meta)))
            }
        }
    }
}

fn expected_stratum_test_count(n_class: usize, test_fraction: f64) -> usize {
    ((n_class as f64) * test_fraction)
        .round()
        .clamp(1.0, (n_class - 1) as f64) as usize
}

fn expected_random_test_count(n_samples: usize, test_fraction: f64) -> usize {
    (((n_samples as f64) * test_fraction)
        .round()
        .clamp(1.0, (n_samples - 1) as f64) as usize)
        .clamp(1, n_samples - 1)
}

fn split_filename(dataset: &str, split_seed: u64, strategy: SplitStrategy) -> String {
    match strategy {
        SplitStrategy::Stratified => format!("{dataset}_seed{split_seed}.json"),
        SplitStrategy::Random => format!("{dataset}_random_seed{split_seed}.json"),
    }
}

fn verify_split_integrity(
    split: &StratifiedSplit,
    dataset: &str,
    split_seed: u64,
    y: &[f64],
    test_fraction: f64,
    strategy: SplitStrategy,
) -> Result<()> {
    if split.dataset != dataset {
        return Err(SlimError::InvalidInput(format!(
            "split file dataset '{}' does not match requested dataset '{dataset}'",
            split.dataset
        )));
    }
    if split.split_seed != split_seed {
        return Err(SlimError::InvalidInput(format!(
            "split file seed {} does not match requested split_seed {split_seed}",
            split.split_seed
        )));
    }
    if split.n_samples != y.len() {
        return Err(SlimError::InvalidInput(format!(
            "split file n_samples ({}) does not match dataset sample count ({})",
            split.n_samples,
            y.len()
        )));
    }
    // Enforces partition bounds, disjointness, union coverage, and canonical split_hash integrity.
    split.verify_split()?;

    match strategy {
        SplitStrategy::Stratified => {
            let mut total_0 = 0usize;
            let mut total_1 = 0usize;
            for (idx, &label) in y.iter().enumerate() {
                if label == 0.0 {
                    total_0 += 1;
                } else if label == 1.0 {
                    total_1 += 1;
                } else {
                    return Err(SlimError::InvalidInput(format!(
                        "y must contain only binary labels {{0, 1}}, found {label} at index {idx}"
                    )));
                }
            }
            if total_0 < 2 || total_1 < 2 {
                return Err(SlimError::InvalidInput(format!(
                    "stratified split requires at least 2 samples per class (got class0={total_0}, class1={total_1})"
                )));
            }

            let mut train_0 = 0usize;
            let mut train_1 = 0usize;
            for &idx in &split.train_indices {
                if y[idx] == 0.0 {
                    train_0 += 1;
                } else {
                    train_1 += 1;
                }
            }
            let mut test_0 = 0usize;
            let mut test_1 = 0usize;
            for &idx in &split.test_indices {
                if y[idx] == 0.0 {
                    test_0 += 1;
                } else {
                    test_1 += 1;
                }
            }
            if train_0 == 0 || train_1 == 0 || test_0 == 0 || test_1 == 0 {
                return Err(SlimError::InvalidInput(format!(
                    "cached split must include both classes in train and test \
                     (train: class0={train_0}, class1={train_1}; test: class0={test_0}, class1={test_1})"
                )));
            }

            let expected_test_0 = expected_stratum_test_count(total_0, test_fraction);
            let expected_test_1 = expected_stratum_test_count(total_1, test_fraction);
            if test_0 != expected_test_0 || test_1 != expected_test_1 {
                return Err(SlimError::InvalidInput(format!(
                    "cached split test class counts (class0={test_0}, class1={test_1}) do not match \
                     requested test_fraction={test_fraction} (expected class0={expected_test_0}, class1={expected_test_1})"
                )));
            }
        }
        SplitStrategy::Random => {
            if y.len() < 2 {
                return Err(SlimError::InvalidInput(format!(
                    "random split requires at least 2 samples (got {})",
                    y.len()
                )));
            }
            let expected_test = expected_random_test_count(y.len(), test_fraction);
            if split.test_indices.len() != expected_test {
                return Err(SlimError::InvalidInput(format!(
                    "cached random split test size ({}) does not match requested test_fraction={test_fraction} (expected {expected_test})",
                    split.test_indices.len()
                )));
            }
        }
    }

    Ok(())
}

/// Per-run fields shared by every ledger record the coordinator writes itself.
struct CoordinatorRecordContext<'a> {
    run_id: &'a str,
    coord_env: &'a EnvironmentInfo,
    artifact_dir: &'a str,
    summary_path: &'a str,
    per_gen_log_path: &'a str,
}

/// Queues a ConfigurationMismatch ledger record at `attempt` and returns the attempt number the
/// manifest row should show. A mismatch identical to the run's latest ledger record is not
/// appended again, so repeated resumes with the same mismatching config do not grow the ledger.
fn push_mismatch_record(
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

/// Returns the attempt number a skipped completed run should show. When the run's latest
/// ledger record is a ConfigurationMismatch (the settings were changed and then restored), a
/// COMPLETED record is queued after it, so status reports stop showing the mismatch.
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

fn coordinator_record(
    ctx: &CoordinatorRecordContext<'_>,
    attempt: u32,
    status: AttemptStatus,
    failure_reason: Option<String>,
    summary: Option<SummaryMetricsRow>,
) -> AttemptRecord {
    let now = now_unix_ms();
    AttemptRecord {
        run_id: ctx.run_id.to_string(),
        attempt,
        worker_id: "coordinator".to_string(),
        pid: Some(ctx.coord_env.pid),
        scheduler_job_id: ctx.coord_env.scheduler_job_id.clone(),
        scheduler_task_id: ctx.coord_env.scheduler_task_id.clone(),
        host: ctx.coord_env.host.clone(),
        cpu_model: ctx.coord_env.cpu_model.clone(),
        started_unix_ms: now,
        ended_unix_ms: now,
        wall_secs: 0.0,
        status,
        exit_code: None,
        failure_reason,
        last_completed_generation: None,
        artifact_dir: ctx.artifact_dir.to_string(),
        summary_path: ctx.summary_path.to_string(),
        per_gen_log_path: ctx.per_gen_log_path.to_string(),
        summary,
    }
}

fn validate_safe_dataset_filename(dataset: &str) -> Result<()> {
    match crate::fs_io::unsafe_filename_reason(dataset) {
        Some(reason) => Err(SlimError::InvalidConfig(format!(
            "dataset name '{dataset}' is not safe for split filenames: {reason}"
        ))),
        None => Ok(()),
    }
}

/// Loads a cached train/test split JSON from `splits_dir` if present and valid, or generates and
/// atomically saves a new split using `strategy`.
///
/// Filenames are separated by strategy so stratified classification splits and random regression
/// splits never collide:
/// - [`SplitStrategy::Stratified`][] -> `splits_dir/{dataset}_seed{split_seed}.json`
/// - [`SplitStrategy::Random`][] -> `splits_dir/{dataset}_random_seed{split_seed}.json`
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`] if `dataset` contains unsafe path characters,
/// [`SlimError::InvalidInput`] if `test_fraction` is outside `(0.0, 1.0)` or an existing split
/// file mismatches metadata, sample count, `test_fraction`, partition invariants, or hash, or
/// propagates I/O and serialization errors.
pub fn prepare_or_load_split(
    splits_dir: &Path,
    dataset: &str,
    y: &[f64],
    test_fraction: f64,
    split_seed: u64,
    strategy: SplitStrategy,
) -> Result<StratifiedSplit> {
    validate_safe_dataset_filename(dataset)?;
    if !test_fraction.is_finite() || test_fraction <= 0.0 || test_fraction >= 1.0 {
        return Err(SlimError::InvalidInput(format!(
            "test_fraction must be strictly between 0 and 1, got {test_fraction}"
        )));
    }
    let split_path = splits_dir.join(split_filename(dataset, split_seed, strategy));

    if split_path.exists() {
        let split = StratifiedSplit::load_from_file(&split_path)?;
        verify_split_integrity(&split, dataset, split_seed, y, test_fraction, strategy)?;
        return Ok(split);
    }

    let split = match strategy {
        SplitStrategy::Stratified => {
            stratified_train_test_split(dataset, y, test_fraction, split_seed)?
        }
        SplitStrategy::Random => {
            random_train_test_split(dataset, y.len(), test_fraction, split_seed)?
        }
    };
    split.verify_split()?;
    split.save_to_file(&split_path)?;
    Ok(split)
}

// ---------------------------------------------------------------------------
// 4. Single-Run Execution Engine
// ---------------------------------------------------------------------------

enum TrainedElite {
    Slim(SlimIndividual),
    Gsgp(GsgpTree),
    Gp(GpIndividual),
}

fn predict_elite_scores(elite: &TrainedElite, x: &Matrix) -> Result<Vec<f64>> {
    match elite {
        TrainedElite::Slim(ind) => ind.predict(x),
        TrainedElite::Gsgp(tree) => tree.predict(x),
        TrainedElite::Gp(ind) => ind.predict(x),
    }
}

fn should_record_per_gen(generation: usize, n_iter: usize, stride: usize) -> bool {
    let step = stride.max(1);
    generation == 0 || generation == n_iter || generation % step == 0
}

fn expected_per_gen_row_count(n_iter: usize, stride: usize) -> usize {
    let step = stride.max(1);
    let multiples = (n_iter / step).saturating_add(1);
    if n_iter % step == 0 {
        multiples
    } else {
        multiples.saturating_add(1)
    }
}

struct PendingPerGenMeta {
    generation: usize,
    elite_train_fitness: Option<f64>,
    elite_nodes: usize,
    elite_depth: usize,
    pop_nodes: usize,
    pop_size: usize,
    elapsed_secs: f64,
    has_preds: bool,
}

struct PerGenCapture {
    rows: Vec<PerGenRow>,
    last_test_scores: Option<Vec<f64>>,
    n_iter: usize,
    task: TaskKind,
    sigma: Option<f64>,
    target_scaler: Option<TargetScaler>,
    save_per_gen: bool,
    stride: usize,
    capture_last_test_scores: bool,
    pending_meta: Option<PendingPerGenMeta>,
    pending_preds: Vec<f64>,
}

struct GenerationObservation<'a> {
    generation: usize,
    elite_train_fitness: Option<f64>,
    elite_test_predictions: Option<&'a [f64]>,
    elite_nodes: usize,
    elite_depth: usize,
    pop_nodes: usize,
    pop_size: usize,
    elapsed_secs: f64,
}

impl PerGenCapture {
    fn new(
        n_iter: usize,
        task: TaskKind,
        sigma: Option<f64>,
        target_scaler: Option<TargetScaler>,
        save_per_gen: bool,
        stride: usize,
        capture_last_test_scores: bool,
    ) -> Self {
        let capacity = if save_per_gen {
            expected_per_gen_row_count(n_iter, stride)
        } else {
            0
        };
        Self {
            // `n_iter` can be a huge upper limit when early stopping is on.
            rows: Vec::with_capacity(capacity.min(4096)),
            last_test_scores: None,
            n_iter,
            task,
            sigma,
            target_scaler,
            save_per_gen,
            stride: stride.max(1),
            capture_last_test_scores,
            pending_meta: None,
            pending_preds: Vec::new(),
        }
    }

    fn build_row(&self, obs: &GenerationObservation<'_>, y_test: &[f64]) -> PerGenRow {
        let (metric_1, metric_2) = match obs.elite_test_predictions {
            Some(preds) if preds.len() == y_test.len() => match self.task {
                TaskKind::BinaryClassification => {
                    let s = self.sigma.unwrap_or(1.0);
                    (
                        sigmoid_rmse(y_test, preds, s),
                        balanced_sigmoid_rmse(y_test, preds, s),
                    )
                }
                TaskKind::Regression => {
                    if let Some(ts) = self.target_scaler {
                        let unscaled = ts.inverse_transform_allow_nonfinite(preds);
                        (rmse(y_test, &unscaled), r2_score(y_test, &unscaled))
                    } else {
                        (rmse(y_test, preds), r2_score(y_test, preds))
                    }
                }
            },
            _ => (f64::NAN, f64::NAN),
        };
        PerGenRow {
            generation: obs.generation,
            elite_train_objective: obs.elite_train_fitness.unwrap_or(f64::NAN),
            elite_test_metric_1: metric_1,
            elite_test_metric_2: metric_2,
            elite_nodes: obs.elite_nodes,
            elite_depth: obs.elite_depth,
            mean_pop_nodes: obs.pop_nodes as f64 / obs.pop_size.max(1) as f64,
            elapsed_secs: obs.elapsed_secs,
        }
    }

    fn record(&mut self, obs: GenerationObservation<'_>, y_test: &[f64]) {
        if self.save_per_gen {
            if should_record_per_gen(obs.generation, self.n_iter, self.stride) {
                let row = self.build_row(&obs, y_test);
                self.rows.push(row);
                self.pending_meta = None;
            } else {
                let has_preds = if let Some(preds) = obs.elite_test_predictions {
                    self.pending_preds.clear();
                    self.pending_preds.extend_from_slice(preds);
                    true
                } else {
                    false
                };
                self.pending_meta = Some(PendingPerGenMeta {
                    generation: obs.generation,
                    elite_train_fitness: obs.elite_train_fitness,
                    elite_nodes: obs.elite_nodes,
                    elite_depth: obs.elite_depth,
                    pop_nodes: obs.pop_nodes,
                    pop_size: obs.pop_size,
                    elapsed_secs: obs.elapsed_secs,
                    has_preds,
                });
            }
        }
        if self.capture_last_test_scores {
            if let Some(preds) = obs.elite_test_predictions {
                let buf = self.last_test_scores.get_or_insert_with(Vec::new);
                buf.clear();
                buf.extend_from_slice(preds);
            }
        }
    }

    fn finish(&mut self, y_test: &[f64]) {
        if self.save_per_gen {
            if let Some(meta) = self.pending_meta.take() {
                let preds = meta.has_preds.then_some(self.pending_preds.as_slice());
                let obs = GenerationObservation {
                    generation: meta.generation,
                    elite_train_fitness: meta.elite_train_fitness,
                    elite_test_predictions: preds,
                    elite_nodes: meta.elite_nodes,
                    elite_depth: meta.elite_depth,
                    pop_nodes: meta.pop_nodes,
                    pop_size: meta.pop_size,
                    elapsed_secs: meta.elapsed_secs,
                };
                let row = self.build_row(&obs, y_test);
                self.rows.push(row);
            }
        }
    }
}

/// Converts a fitness value of `objective` from standardized target units to original units.
fn fitness_to_original_units(scaler: &TargetScaler, objective: ObjectiveKind, v: f64) -> f64 {
    match objective {
        ObjectiveKind::Rmse | ObjectiveKind::Mae | ObjectiveKind::MaeInt => v * scaler.std,
        ObjectiveKind::Mse => v * scaler.std * scaler.std,
        // R2 does not depend on the target scale. The others are classification objectives.
        _ => v,
    }
}

/// Converts a fitness threshold of `objective` from original target units to standardized units.
///
/// Values that overflow saturate, because the engines reject a non-finite threshold.
fn threshold_to_scaled_units(scaler: &TargetScaler, objective: ObjectiveKind, v: f64) -> f64 {
    let scaled = match objective {
        ObjectiveKind::Rmse | ObjectiveKind::Mae | ObjectiveKind::MaeInt => v / scaler.std,
        ObjectiveKind::Mse => v / scaler.std / scaler.std,
        _ => v,
    };
    scaled.clamp(f64::MIN, f64::MAX)
}

fn check_per_gen_finite(save_per_gen: bool, rows: &[PerGenRow]) -> Option<bool> {
    save_per_gen.then(|| {
        !rows.is_empty()
            && rows.iter().all(|r| {
                r.elite_train_objective.is_finite()
                    && r.elite_test_metric_1.is_finite()
                    && r.elite_test_metric_2.is_finite()
                    && r.mean_pop_nodes.is_finite()
                    && r.elapsed_secs.is_finite()
            })
    })
}

fn format_per_gen_csv(rows: &[PerGenRow], task: TaskKind, precision: Option<usize>) -> String {
    let mut out = String::with_capacity(rows.len().saturating_mul(72).saturating_add(128));
    out.push_str(output::per_gen_header(task));
    out.push('\n');
    for row in rows {
        let _ = write!(out, "{},", row.generation);
        push_csv_f64(&mut out, row.elite_train_objective, precision);
        out.push(',');
        push_csv_f64(&mut out, row.elite_test_metric_1, precision);
        out.push(',');
        push_csv_f64(&mut out, row.elite_test_metric_2, precision);
        let _ = write!(out, ",{},{},", row.elite_nodes, row.elite_depth);
        push_csv_f64(&mut out, row.mean_pop_nodes, precision);
        out.push(',');
        push_csv_f64(&mut out, row.elapsed_secs, precision);
        out.push('\n');
    }
    out
}

fn format_classification_predictions_csv(
    test_indices: &[usize],
    y_test: &[f64],
    raw_scores: &[f64],
    preds: &[u8],
    precision: Option<usize>,
) -> String {
    let mut out = String::with_capacity(test_indices.len().saturating_mul(40).saturating_add(64));
    out.push_str("sample_id,y_true,raw_score,pred_class\n");
    for (((&sample_id, &y_true), &score), &pred_class) in test_indices
        .iter()
        .zip(y_test.iter())
        .zip(raw_scores.iter())
        .zip(preds.iter())
    {
        let y_int = u8::from(y_true == 1.0);
        let _ = write!(out, "{sample_id},{y_int},");
        push_csv_f64(&mut out, score, precision);
        let _ = writeln!(out, ",{pred_class}");
    }
    out
}

fn format_regression_predictions_csv(
    test_indices: &[usize],
    y_test: &[f64],
    y_pred: &[f64],
    precision: Option<usize>,
) -> String {
    let mut out = String::with_capacity(test_indices.len().saturating_mul(48).saturating_add(48));
    out.push_str("sample_id,y_true,y_pred\n");
    for ((&sample_id, &y_true), &pred) in test_indices.iter().zip(y_test.iter()).zip(y_pred.iter())
    {
        let _ = write!(out, "{sample_id},");
        push_csv_f64(&mut out, y_true, precision);
        out.push(',');
        push_csv_f64(&mut out, pred, precision);
        out.push('\n');
    }
    out
}

fn check_cached_train_len(len: usize, n_train: usize, method_label: &str) -> Result<()> {
    if len < n_train {
        return Err(SlimError::ShapeMismatch {
            expected: format!("at least {n_train} cached {method_label} training semantics"),
            actual: format!("{len} cached semantics"),
        });
    }
    Ok(())
}

struct ExtractedPredictions {
    train_scores: Vec<f64>,
    test_scores: Vec<f64>,
    nodes_count: usize,
    depth: usize,
    block_count: Option<usize>,
    feature_counts: Option<Vec<usize>>,
}

fn extract_elite_predictions(
    elite: &TrainedElite,
    reconstruct: bool,
    x_train_proc: &Matrix,
    x_test_proc: &Matrix,
    n_train: usize,
    last_test_scores: Option<Vec<f64>>,
) -> Result<ExtractedPredictions> {
    let n_features = x_train_proc.n_cols();
    match elite {
        TrainedElite::Slim(ind) => {
            let (train_scores, test_scores, feature_counts) = if reconstruct {
                let train = ind.predict(x_train_proc)?;
                let test = ind.predict(x_test_proc)?;
                let counts = count_slim_features(ind, n_features)?;
                (train, test, Some(counts))
            } else {
                let mut train =
                    ind.aggregated_train_semantics()
                        .ok_or(SlimError::PredictionUnavailable(
                            "cached SLIM training semantics unavailable when reconstruct is false",
                        ))?;
                check_cached_train_len(train.len(), n_train, "SLIM")?;
                train.truncate(n_train);
                let test = match last_test_scores {
                    Some(scores) => scores,
                    None => {
                        ind.aggregated_test_semantics()
                            .ok_or(SlimError::PredictionUnavailable(
                                "cached SLIM test semantics unavailable when reconstruct is false",
                            ))?
                    }
                };
                (train, test, None)
            };
            Ok(ExtractedPredictions {
                train_scores,
                test_scores,
                nodes_count: ind.nodes_count,
                depth: ind.depth,
                block_count: Some(ind.size),
                feature_counts,
            })
        }
        TrainedElite::Gsgp(tree) => {
            let (train_scores, test_scores) = if reconstruct {
                let train = tree.predict(x_train_proc)?;
                let test = tree.predict(x_test_proc)?;
                (train, test)
            } else {
                check_cached_train_len(tree.train_semantics.len(), n_train, "GSGP")?;
                let train = tree.train_semantics[..n_train].to_vec();
                let test = match last_test_scores {
                    Some(scores) => scores,
                    None => tree.test_semantics.as_deref().cloned().ok_or(
                        SlimError::PredictionUnavailable(
                            "cached GSGP test semantics unavailable when reconstruct is false",
                        ),
                    )?,
                };
                (train, test)
            };
            Ok(ExtractedPredictions {
                train_scores,
                test_scores,
                nodes_count: tree.nodes,
                depth: tree.depth,
                block_count: None,
                feature_counts: None,
            })
        }
        TrainedElite::Gp(ind) => {
            let train_scores = ind.predict(x_train_proc)?;
            let test_scores = ind.predict(x_test_proc)?;
            let feature_counts = Some(count_gp_features(ind, n_features)?);
            Ok(ExtractedPredictions {
                train_scores,
                test_scores,
                nodes_count: ind.node_count,
                depth: ind.depth,
                block_count: None,
                feature_counts,
            })
        }
    }
}

fn scores_bit_exact(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn save_and_verify_model(
    elite: &TrainedElite,
    save_model: bool,
    compact_json: bool,
    artifact_dir: &Path,
    x_test_proc: &Matrix,
    validate_reloaded: bool,
) -> Result<(Option<String>, Option<Vec<f64>>)> {
    if !save_model {
        return Ok((None, None));
    }
    let model_filename = output::MODEL;
    let model_file = artifact_dir.join(model_filename);
    let reloaded_scores = match elite {
        TrainedElite::Slim(ind) => {
            save_json_with_compact(&model_file, ind, compact_json)?;
            if validate_reloaded {
                let reloaded: SlimIndividual = load_json(&model_file)?;
                Some(reloaded.predict(x_test_proc)?)
            } else {
                None
            }
        }
        TrainedElite::Gsgp(tree) => {
            save_json_with_compact(&model_file, tree, compact_json)?;
            if validate_reloaded {
                let reloaded: GsgpTree = load_json(&model_file)?;
                Some(reloaded.predict(x_test_proc)?)
            } else {
                None
            }
        }
        TrainedElite::Gp(ind) => {
            save_json_with_compact(&model_file, ind, compact_json)?;
            if validate_reloaded {
                let reloaded: GpIndividual = load_json(&model_file)?;
                Some(reloaded.predict(x_test_proc)?)
            } else {
                None
            }
        }
    };
    Ok((Some(model_filename.to_string()), reloaded_scores))
}

fn execute_single_run_detailed(
    config: &SingleRunConfig,
    options: &SingleRunExecutionOptions,
    cache: Option<&mut DatasetCache>,
) -> (Result<RunResult>, Option<usize>) {
    let mut last_gen: Option<usize> = None;
    let res = execute_single_run_inner(config, options, cache, &mut last_gen, false);
    (res, last_gen)
}

fn execute_single_run_inner(
    config: &SingleRunConfig,
    options: &SingleRunExecutionOptions,
    cache: Option<&mut DatasetCache>,
    last_completed_gen: &mut Option<usize>,
    standalone: bool,
) -> Result<RunResult> {
    let t_total = Instant::now();

    config.validate()?;
    let resolved_output = config.output.resolved()?;
    let mut effective_config = config.clone();
    if options.enforce_single_thread {
        effective_config.n_jobs = 1;
    }

    let key = effective_config.to_run_key()?;
    let config_hash = key.config_hash()?;
    let execution_params_hash = effective_config.execution_params_hash()?;
    let run_id = key.run_id()?;
    let dataset_path =
        effective_config.resolve_dataset_path(options.fallback_data_dir.as_deref())?;
    let splits_dir = effective_config
        .splits_dir
        .clone()
        .unwrap_or_else(|| effective_config.output_dir.join("splits"));
    // Stage 1: Load raw dataset (via persistent cache if provided), prepare targets, and load split.
    let t_load = Instant::now();
    let (raw_ds, dataset_sha256) = match cache {
        Some(ds_cache) => ds_cache.load_with_digest(&dataset_path)?,
        None => DatasetCache::new().load_with_digest(&dataset_path)?,
    };
    let (prepared_y, minority_encoding) = prepare_targets(
        &raw_ds.y,
        effective_config.task,
        effective_config.preprocessing.encode_minority_as_one,
    )?;
    let split_strategy = effective_config.effective_split_strategy();
    let split = prepare_or_load_split(
        &splits_dir,
        &effective_config.dataset,
        &prepared_y,
        effective_config.test_fraction,
        effective_config.split_seed,
        split_strategy,
    )?;
    let data_load_secs = t_load.elapsed().as_secs_f64();

    // Stage 2: Zero-leakage preprocessing (validation split BEFORE scaling and SMOTE).
    let t_pre = Instant::now();
    let x_train_raw = raw_ds.x.select_rows(&split.train_indices)?;
    let y_train_raw: Vec<f64> = split.train_indices.iter().map(|&i| prepared_y[i]).collect();
    let x_test_raw = raw_ds.x.select_rows(&split.test_indices)?;
    let y_test_raw: Vec<f64> = split.test_indices.iter().map(|&i| prepared_y[i]).collect();
    // ROC-AUC needs both classes in y_test; fail here instead of after the whole evolution.
    if effective_config.task == TaskKind::BinaryClassification {
        crate::utils::validate_binary_labels("y_test", &y_test_raw, true)?;
    }

    let effective_reconstruct = effective_config.algorithm.reconstruct();
    if effective_config
        .early_stopping
        .validation_fraction
        .is_some()
        && !effective_reconstruct
    {
        return Err(SlimError::InvalidConfig(
            "early_stopping.validation_fraction requires reconstruct = true".into(),
        ));
    }
    validate_early_stopping(
        &effective_config.early_stopping,
        x_train_raw.n_rows(),
        &y_train_raw,
        effective_config.task.is_classification(),
    )?;

    let pre_val_split = if let Some(frac) = effective_config.early_stopping.validation_fraction {
        Some(split_train_validation(
            &x_train_raw,
            &y_train_raw,
            frac,
            key.model_seed ^ 0x5641_4c49_445f_5350,
            effective_config.task.is_classification(),
        )?)
    } else {
        None
    };

    let (x_train_proc, x_subtrain_proc, y_subtrain_raw, val_proc_raw, x_test_proc) =
        if let Some(((x_sub_raw, y_sub), (x_val_raw, y_val))) = pre_val_split {
            if effective_config.preprocessing.scale_features {
                let scaler = StandardScaler::fit(&x_sub_raw)?;
                (
                    scaler.transform(&x_train_raw)?,
                    scaler.transform(&x_sub_raw)?,
                    y_sub,
                    Some((scaler.transform(&x_val_raw)?, y_val)),
                    scaler.transform(&x_test_raw)?,
                )
            } else {
                (
                    x_train_raw,
                    x_sub_raw,
                    y_sub,
                    Some((x_val_raw, y_val)),
                    x_test_raw,
                )
            }
        } else if effective_config.preprocessing.scale_features {
            let scaler = StandardScaler::fit(&x_train_raw)?;
            let x_tr = scaler.transform(&x_train_raw)?;
            let x_te = scaler.transform(&x_test_raw)?;
            (x_tr.clone(), x_tr, y_train_raw.clone(), None, x_te)
        } else {
            (
                x_train_raw.clone(),
                x_train_raw,
                y_train_raw.clone(),
                None,
                x_test_raw,
            )
        };

    // Fit optional TargetScaler strictly on sub-training (or training) targets — never validation or test.
    let (target_scaler, y_subtrain, val_proc_pair) = if effective_config.task
        == TaskKind::Regression
        && effective_config.preprocessing.scale_targets
    {
        let ts = TargetScaler::fit(&y_subtrain_raw)?;
        let y_sub_scaled = ts.transform(&y_subtrain_raw)?;
        let val_scaled = match val_proc_raw {
            Some((xv, yv)) => Some((xv, ts.transform(&yv)?)),
            None => None,
        };
        (Some(ts), y_sub_scaled, val_scaled)
    } else {
        (None, y_subtrain_raw, val_proc_raw)
    };

    let smote_resampled = match effective_config.preprocessing.imbalance_treatment {
        ImbalanceTreatment::None => None,
        ImbalanceTreatment::Smote => Some(fit_resample_smote(
            &x_subtrain_proc,
            &y_subtrain,
            SmoteConfig {
                k_neighbors: effective_config.preprocessing.smote_k_neighbors,
                seed: key.model_seed,
            },
        )?),
    };
    let (x_fit_ref, y_fit_ref) = match &smote_resampled {
        Some((x_res, y_res)) => (x_res, y_res.as_slice()),
        None => (&x_subtrain_proc, y_subtrain.as_slice()),
    };
    let val_data_ref = val_proc_pair.as_ref().map(|(xv, yv)| (xv, yv.as_slice()));
    let preprocess_secs = t_pre.elapsed().as_secs_f64();

    // Stage 3: Evolution with observer capture (skipping per-gen test eval when not needed).
    let t_train = Instant::now();
    let effective_sigma = effective_config.effective_sigma();
    let need_test_during_evolution = resolved_output.save_per_gen || !effective_reconstruct;
    let x_test_evo = need_test_during_evolution.then_some(&x_test_proc);
    let y_test_evo = need_test_during_evolution.then_some(y_test_raw.as_slice());

    // Users set thresholds in original units, but the engines see standardized targets. Only the
    // engine copy changes: `effective_config` is saved to result.json.
    let objective = effective_config.objective;
    let mut engine_early_stopping = effective_config.early_stopping.clone();
    if val_data_ref.is_some() {
        engine_early_stopping.validation_fraction = None;
    }
    if let Some(ts) = &target_scaler {
        engine_early_stopping.min_delta =
            threshold_to_scaled_units(ts, objective, engine_early_stopping.min_delta);
        engine_early_stopping.target_fitness = engine_early_stopping
            .target_fitness
            .map(|v| threshold_to_scaled_units(ts, objective, v));
    }
    let to_original = |v: f64| match &target_scaler {
        Some(ts) => fitness_to_original_units(ts, objective, v),
        None => v,
    };

    let mut capture = PerGenCapture::new(
        effective_config.n_iter,
        effective_config.task,
        effective_sigma,
        target_scaler,
        resolved_output.save_per_gen,
        resolved_output.per_gen_stride,
        !effective_reconstruct,
    );

    let (elite, run_stats): (TrainedElite, RunStats) = match effective_config.algorithm.method() {
        MethodKind::Slim => {
            let mut slim_cfg = effective_config.to_slim_config()?;
            slim_cfg.test_elite = need_test_during_evolution;
            slim_cfg.early_stopping = engine_early_stopping;
            let (ind, stats) = slim_with_validation_and_observer_and_stats(
                x_fit_ref,
                y_fit_ref,
                val_data_ref,
                x_test_evo,
                y_test_evo,
                &slim_cfg,
                need_test_during_evolution,
                |snap, _| {
                    *last_completed_gen = Some(snap.generation);
                    capture.record(
                        GenerationObservation {
                            generation: snap.generation,
                            elite_train_fitness: snap.elite.fitness.map(to_original),
                            elite_test_predictions: snap.elite_test_predictions,
                            elite_nodes: snap.elite.nodes_count,
                            elite_depth: snap.elite.depth,
                            pop_nodes: snap.pop_nodes,
                            pop_size: snap.pop_size,
                            elapsed_secs: snap.elapsed_secs,
                        },
                        &y_test_raw,
                    );
                    std::ops::ControlFlow::Continue(())
                },
            )?;
            (TrainedElite::Slim(ind), stats)
        }
        MethodKind::Gsgp => {
            let mut gsgp_cfg = effective_config.to_gsgp_config()?;
            gsgp_cfg.test_elite = need_test_during_evolution;
            gsgp_cfg.early_stopping = engine_early_stopping;
            let (tree, stats) = gsgp_with_validation_and_observer_and_stats(
                x_fit_ref,
                y_fit_ref,
                val_data_ref,
                x_test_evo,
                y_test_evo,
                &gsgp_cfg,
                |snap, _| {
                    *last_completed_gen = Some(snap.generation);
                    capture.record(
                        GenerationObservation {
                            generation: snap.generation,
                            elite_train_fitness: snap.elite.fitness.map(to_original),
                            elite_test_predictions: snap.elite_test_predictions,
                            elite_nodes: snap.elite.nodes,
                            elite_depth: snap.elite.depth,
                            pop_nodes: snap.pop_nodes,
                            pop_size: snap.pop_size,
                            elapsed_secs: snap.elapsed_secs,
                        },
                        &y_test_raw,
                    );
                    std::ops::ControlFlow::Continue(())
                },
            )?;
            (TrainedElite::Gsgp(tree), stats)
        }
        MethodKind::Gp => {
            let mut gp_cfg = effective_config.to_gp_config()?;
            gp_cfg.test_elite = need_test_during_evolution;
            gp_cfg.early_stopping = engine_early_stopping;
            let (ind, stats) = gp_with_validation_and_observer_and_stats(
                x_fit_ref,
                y_fit_ref,
                val_data_ref,
                x_test_evo,
                y_test_evo,
                &gp_cfg,
                |snap, _| {
                    *last_completed_gen = Some(snap.generation);
                    capture.record(
                        GenerationObservation {
                            generation: snap.generation,
                            elite_train_fitness: snap.elite.fitness.map(to_original),
                            elite_test_predictions: snap.elite_test_predictions,
                            elite_nodes: snap.elite.node_count,
                            elite_depth: snap.elite.depth,
                            pop_nodes: snap.pop_nodes,
                            pop_size: snap.pop_size,
                            elapsed_secs: snap.elapsed_secs,
                        },
                        &y_test_raw,
                    );
                    std::ops::ControlFlow::Continue(())
                },
            )?;
            (TrainedElite::Gp(ind), stats)
        }
    };
    capture.finish(&y_test_raw);
    let train_secs = t_train.elapsed().as_secs_f64();

    // Stage 4: Final predictions and task-polymorphic metric evaluation (allowing non-finite
    // predictions so run validation always executes and marks INVALID_METRICS cleanly).
    let t_pred = Instant::now();
    let mut extracted = extract_elite_predictions(
        &elite,
        effective_reconstruct,
        &x_train_proc,
        &x_test_proc,
        y_train_raw.len(),
        capture.last_test_scores,
    )?;
    if let Some(ts) = target_scaler {
        extracted.train_scores = ts.inverse_transform_allow_nonfinite(&extracted.train_scores);
        extracted.test_scores = ts.inverse_transform_allow_nonfinite(&extracted.test_scores);
    }

    let (task_metrics, binary_test_preds, decision_threshold, val_scores_nonfinite) =
        match effective_config.task {
            TaskKind::Regression => {
                let train_metrics =
                    evaluate_regression_allow_nonfinite(&y_train_raw, &extracted.train_scores)?;
                let test_metrics =
                    evaluate_regression_allow_nonfinite(&y_test_raw, &extracted.test_scores)?;
                (
                    TaskMetrics::Regression {
                        train: train_metrics,
                        test: test_metrics,
                    },
                    None,
                    None,
                    false,
                )
            }
            TaskKind::BinaryClassification => {
                let sigma = effective_sigma.ok_or_else(|| {
                    SlimError::InvalidConfig("missing sigma for binary classification run".into())
                })?;
                match effective_config.preprocessing.threshold_strategy {
                    ThresholdStrategy::FixedZeroFive => {
                        let test_preds = predict_binary_from_scores(&extracted.test_scores);
                        let (train_metrics, train_diagnostics) =
                            evaluate_binary_classification_allow_nonfinite(
                                &y_train_raw,
                                &extracted.train_scores,
                                sigma,
                            )?;
                        let (test_metrics, test_diagnostics) =
                            evaluate_binary_classification_allow_nonfinite(
                                &y_test_raw,
                                &extracted.test_scores,
                                sigma,
                            )?;
                        (
                            TaskMetrics::BinaryClassification {
                                train: train_metrics,
                                train_diagnostics,
                                test: test_metrics,
                                test_diagnostics,
                            },
                            Some(test_preds),
                            None,
                            false,
                        )
                    }
                    ThresholdStrategy::Youden => {
                        let (threshold, val_nonfinite) = match &val_proc_pair {
                            Some((x_val, y_val)) => {
                                let val_scores = predict_elite_scores(&elite, x_val)?;
                                let nonfinite = val_scores.iter().any(|s| !s.is_finite());
                                let thr = optimal_threshold_youden(y_val, &val_scores, sigma)
                                    .unwrap_or(0.5);
                                (thr, nonfinite)
                            }
                            None => (
                                optimal_threshold_youden(
                                    &y_train_raw,
                                    &extracted.train_scores,
                                    sigma,
                                )
                                .unwrap_or(0.5),
                                false,
                            ),
                        };
                        let test_preds = predict_binary_from_scores_at_threshold(
                            &extracted.test_scores,
                            sigma,
                            threshold,
                        )?;
                        let (train_metrics, train_diagnostics) =
                            evaluate_binary_classification_at_threshold_allow_nonfinite(
                                &y_train_raw,
                                &extracted.train_scores,
                                sigma,
                                threshold,
                            )?;
                        let (test_metrics, test_diagnostics) =
                            evaluate_binary_classification_at_threshold_allow_nonfinite(
                                &y_test_raw,
                                &extracted.test_scores,
                                sigma,
                                threshold,
                            )?;
                        (
                            TaskMetrics::BinaryClassification {
                                train: train_metrics,
                                train_diagnostics,
                                test: test_metrics,
                                test_diagnostics,
                            },
                            Some(test_preds),
                            Some(threshold),
                            val_nonfinite,
                        )
                    }
                }
            }
        };
    let predict_secs = t_pred.elapsed().as_secs_f64();

    // Stage 5: Configurable artifact serialization, optional reload parity check, validation, commit.
    let t_ser = Instant::now();
    let resolved_output = resolved_output.for_run(effective_reconstruct);
    let do_validate_reload = resolved_output.save_model
        && options
            .validate_reloaded_model
            .unwrap_or(resolved_output.validate_reloaded_model);
    let writes_any_per_run_file = resolved_output.writes_run_files();
    let numbered = writes_any_per_run_file && config.output.numbered_runs == Some(true);
    let root = &effective_config.output_dir;
    let artifact_dir = match &options.artifact_dir {
        Some(dir) => dir.clone(),
        None if numbered => root.join(RunFolders::default().reserve(root, &key, None)?),
        None => root.join(relative_run_artifact_dir(
            &key.dataset,
            &run_id,
            resolved_output.shard_by_dataset,
        )),
    };
    let relative_dir = if numbered {
        artifact_dir
            .strip_prefix(root)
            .ok()
            .map(|dir| dir.to_string_lossy().replace('\\', "/"))
    } else {
        None
    };
    if writes_any_per_run_file {
        fs::create_dir_all(&artifact_dir)?;
        save_json_with_compact(
            &artifact_dir.join(output::SPLIT),
            &split,
            resolved_output.compact_json,
        )?;
    }

    if resolved_output.save_per_gen {
        let per_gen_csv = format_per_gen_csv(
            &capture.rows,
            effective_config.task,
            resolved_output.per_gen_precision,
        );
        write_atomic(&artifact_dir.join(output::PER_GEN), per_gen_csv.as_bytes())?;
    }

    if resolved_output.save_predictions {
        let predictions_csv = match effective_config.task {
            TaskKind::BinaryClassification => {
                let preds = binary_test_preds.as_deref().unwrap_or(&[]);
                format_classification_predictions_csv(
                    &split.test_indices,
                    &y_test_raw,
                    &extracted.test_scores,
                    preds,
                    resolved_output.predictions_precision,
                )
            }
            TaskKind::Regression => format_regression_predictions_csv(
                &split.test_indices,
                &y_test_raw,
                &extracted.test_scores,
                resolved_output.predictions_precision,
            ),
        };
        write_atomic(
            &artifact_dir.join(output::PREDICTIONS),
            predictions_csv.as_bytes(),
        )?;
    }

    let (model_path, reloaded_scores) = save_and_verify_model(
        &elite,
        resolved_output.save_model,
        resolved_output.compact_json,
        &artifact_dir,
        &x_test_proc,
        do_validate_reload,
    )?;
    let reloaded_scores = match (reloaded_scores, target_scaler) {
        (Some(rs), Some(ts)) => Some(ts.inverse_transform_allow_nonfinite(&rs)),
        (other, _) => other,
    };
    let reloaded_match = reloaded_scores
        .as_deref()
        .map(|rs| scores_bit_exact(&extracted.test_scores, rs));

    let early_stopped = run_stats.stop_reason != StopReason::Completed;
    let per_gen_finite = check_per_gen_finite(resolved_output.save_per_gen, &capture.rows);
    let observed_last_gen = if resolved_output.save_per_gen {
        capture.rows.last().map(|r| r.generation)
    } else {
        *last_completed_gen
    };
    let expected_rows = if early_stopped {
        observed_last_gen
            .map(|lg| expected_per_gen_row_count(lg, resolved_output.per_gen_stride))
            .unwrap_or(0)
    } else {
        expected_per_gen_row_count(effective_config.n_iter, resolved_output.per_gen_stride)
    };

    let validation = match &task_metrics {
        TaskMetrics::BinaryClassification { train, test, .. } => {
            let test_preds = binary_test_preds.as_deref().unwrap_or(&[]);
            let pass_row_count =
                if resolved_output.save_per_gen && resolved_output.per_gen_stride == 1 {
                    Some(capture.rows.len())
                } else {
                    None
                };
            let mut report = match decision_threshold {
                Some(thr) => {
                    let sigma = effective_sigma.ok_or_else(|| {
                        SlimError::InvalidConfig(
                            "missing sigma for binary classification run".into(),
                        )
                    })?;
                    let reloaded_binary = reloaded_scores
                        .as_deref()
                        .map(|rs| predict_binary_from_scores_at_threshold(rs, sigma, thr))
                        .transpose()?;
                    let val_input = RunValidationInput {
                        metrics: test,
                        raw_scores: &extracted.test_scores,
                        saved_predictions: test_preds,
                        n_test: y_test_raw.len(),
                        reloaded_predictions: reloaded_binary.as_deref(),
                        last_generation: observed_last_gen,
                        expected_generations: Some(effective_config.n_iter),
                        early_stopped,
                    };
                    validate_full_run_metrics_at_threshold(
                        &val_input,
                        Some(train),
                        Some(&extracted.train_scores),
                        per_gen_finite,
                        pass_row_count,
                        sigma,
                        thr,
                    )
                }
                None => {
                    let reloaded_binary =
                        reloaded_scores.as_deref().map(predict_binary_from_scores);
                    let val_input = RunValidationInput {
                        metrics: test,
                        raw_scores: &extracted.test_scores,
                        saved_predictions: test_preds,
                        n_test: y_test_raw.len(),
                        reloaded_predictions: reloaded_binary.as_deref(),
                        last_generation: observed_last_gen,
                        expected_generations: Some(effective_config.n_iter),
                        early_stopped,
                    };
                    validate_full_run_metrics(
                        &val_input,
                        Some(train),
                        Some(&extracted.train_scores),
                        per_gen_finite,
                        pass_row_count,
                    )
                }
            };
            if resolved_output.save_per_gen
                && resolved_output.per_gen_stride > 1
                && capture.rows.len() != expected_rows
            {
                report.failures.push(format!(
                    "per_gen_row_count ({}) does not equal expected strided row count ({expected_rows})",
                    capture.rows.len()
                ));
            }
            if reloaded_match == Some(false) {
                report.failures.push(
                    "reloaded model raw scores differ bit-for-bit from original test scores".into(),
                );
            }
            if val_scores_nonfinite {
                report.failures.push(
                    "validation scores used for Youden threshold calibration contain non-finite values"
                        .into(),
                );
            }
            report.valid = report.failures.is_empty();
            report
        }
        TaskMetrics::Regression { train, test } => validate_regression_run_metrics(
            test,
            Some(train),
            &extracted.test_scores,
            Some(&extracted.train_scores),
            y_test_raw.len(),
            reloaded_scores.as_deref(),
            observed_last_gen,
            Some(effective_config.n_iter),
            per_gen_finite,
            resolved_output.save_per_gen.then_some(capture.rows.len()),
            resolved_output.save_per_gen.then_some(expected_rows),
            early_stopped,
        ),
    };

    let status = if validation.valid {
        AttemptStatus::Completed
    } else {
        AttemptStatus::InvalidMetrics
    };

    let serialize_secs = t_ser.elapsed().as_secs_f64();
    let total_secs = t_total.elapsed().as_secs_f64();

    let result = RunResult {
        dataset_sha256,
        output_spec: Some(resolved_output),
        schema_version: CAMPAIGN_SCHEMA_VERSION,
        run_id,
        artifact_dir: relative_dir,
        task: effective_config.task,
        config_hash,
        execution_params_hash,
        split_hash: split.split_hash,
        experiments: options.experiments.clone(),
        key,
        attempt: options.attempt,
        status,
        validation,
        minority_encoding,
        target_scaler,
        metrics: task_metrics,
        model_summary: ModelSummary {
            nodes_count: extracted.nodes_count,
            depth: extracted.depth,
            block_count: extracted.block_count,
            feature_counts: extracted.feature_counts,
            reconstruct: effective_reconstruct,
            model_path,
            reloaded_match,
        },
        timings_secs: StageTimingsSecs {
            data_load: data_load_secs,
            preprocess: preprocess_secs,
            train: train_secs,
            predict: predict_secs,
            serialize: serialize_secs,
            total: total_secs,
        },
        environment: EnvironmentInfo::collect(effective_config.n_jobs),
        early_stopped,
        stop_reason: run_stats.stop_reason,
        best_generation: Some(run_stats.best_generation),
        validation_fitness: run_stats.best_validation_fitness.map(to_original),
        last_generation: observed_last_gen,
        decision_threshold,
    };

    // Write result.json last as the atomic commit marker for resumability.
    if resolved_output.save_result_json {
        #[derive(Serialize)]
        struct SavedResult<'a> {
            #[serde(flatten)]
            result: &'a RunResult,
            #[serde(skip_serializing_if = "Option::is_none")]
            config: Option<SingleRunConfig>,
        }

        // Campaigns already store their configuration once in campaign_config.json.
        let config = standalone.then(|| {
            effective_config.model_seed = Some(result.key.model_seed);
            effective_config.split_strategy = Some(split_strategy);
            effective_config.sigma = effective_sigma;
            effective_config.dataset_path = Some(dataset_path);
            effective_config.output.save_model = Some(resolved_output.save_model);
            effective_config.output.validate_reloaded_model = Some(do_validate_reload);
            effective_config
        });
        save_json_with_compact(
            &artifact_dir.join(output::RESULT),
            &SavedResult {
                result: &result,
                config,
            },
            resolved_output.compact_json,
        )?;
    }
    if numbered && options.artifact_dir.is_none() && resolved_output.write_summary_csv {
        append_single_index(&artifact_dir, &result)?;
    }
    Ok(result)
}

/// Executes a single validated regression or binary classification run end-to-end and writes the
/// artifacts enabled by `config.output`.
///
/// When `config.output.save_result_json` resolves to `true`, `result.json` is written atomically
/// last as the commit marker inside the run artifact directory. When all per-run files are
/// disabled (such as under [`OutputProfile::Minimal`](crate::run_config::OutputProfile::Minimal)),
/// no `runs/` directory is created.
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`], [`SlimError::InvalidInput`], [`SlimError::Parse`],
/// [`SlimError::ShapeMismatch`], [`SlimError::PredictionUnavailable`], [`SlimError::Io`], or
/// [`SlimError::Serialization`] if configuration validation, dataset loading, preprocessing,
/// evolution, evaluation, or artifact persistence fails.
pub fn execute_single_run(
    config: &SingleRunConfig,
    options: &SingleRunExecutionOptions,
    cache: Option<&mut DatasetCache>,
) -> Result<RunResult> {
    execute_single_run_inner(config, options, cache, &mut None, true)
}

// ---------------------------------------------------------------------------
// 5. Direct Config Ingestion Helpers
// ---------------------------------------------------------------------------

fn execute_config_document(
    doc: ConfigDocument,
    options: &CampaignRunnerOptions,
) -> Result<ConfigRunOutput> {
    match doc {
        ConfigDocument::Single(cfg) => {
            let result = execute_single_run(&cfg, &SingleRunExecutionOptions::default(), None)?;
            Ok(ConfigRunOutput::Single(Box::new(result)))
        }
        ConfigDocument::Campaign(cfg) => {
            let report = run_campaign_with_options(&cfg, options)?;
            Ok(ConfigRunOutput::Campaign(report))
        }
    }
}

/// Loads a [`ConfigDocument`] (either a single run or a multi-experiment campaign) from `path`
/// and executes it with default [`CampaignRunnerOptions`].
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
    let doc = ConfigDocument::from_file(path)?;
    execute_config_document(doc, options)
}

/// Parses a [`ConfigDocument`] from an in-memory JSON string and executes it with default
/// [`CampaignRunnerOptions`].
///
/// # Errors
///
/// Propagates any validation, parsing, I/O, or execution error from
/// [`ConfigDocument::from_json_str`], [`execute_single_run`], or [`run_campaign`].
pub fn run_from_config_str(json: &str) -> Result<ConfigRunOutput> {
    run_from_config_str_with_options(json, &CampaignRunnerOptions::default())
}

/// Parses a [`ConfigDocument`] from an in-memory JSON string and executes it with explicit
/// [`CampaignRunnerOptions`].
///
/// # Errors
///
/// Propagates any validation, parsing, I/O, or execution error from
/// [`ConfigDocument::from_json_str`], [`execute_single_run`], or [`run_campaign_with_options`].
pub fn run_from_config_str_with_options(
    json: &str,
    options: &CampaignRunnerOptions,
) -> Result<ConfigRunOutput> {
    let doc = ConfigDocument::from_json_str(json)?;
    execute_config_document(doc, options)
}

// ---------------------------------------------------------------------------
// 6. Worker IPC Protocol & Persistent Stdio Worker Loop
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum WorkerRequest {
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
struct WorkerResponse {
    run_id: String,
    attempt: u32,
    status: AttemptStatus,
    started_unix_ms: u128,
    ended_unix_ms: u128,
    wall_secs: f64,
    pid: u32,
    host: String,
    cpu_model: String,
    scheduler_job_id: Option<String>,
    scheduler_task_id: Option<String>,
    failure_reason: Option<String>,
    last_completed_generation: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    summary: Option<SummaryMetricsRow>,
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
pub fn run_worker_stdio() -> Result<()> {
    let base_env = EnvironmentInfo::collect(1);
    let mut cache = DatasetCache::new();

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());
    let mut line = String::new();

    loop {
        line.clear();
        let bytes = reader.read_line(&mut line)?;
        if bytes == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let request: WorkerRequest = serde_json::from_str(trimmed)?;
        match request {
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
                let started_unix_ms = now_unix_ms();
                let t0 = Instant::now();
                let exec_opts = SingleRunExecutionOptions {
                    attempt,
                    experiments,
                    fallback_data_dir,
                    artifact_dir: Some(artifact_dir),
                    validate_reloaded_model: None,
                    enforce_single_thread,
                };

                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    execute_single_run_detailed(&config, &exec_opts, Some(&mut cache))
                }));

                let (status, failure_reason, last_completed_generation, summary) = match outcome {
                    Ok((Ok(run_result), last_gen)) => {
                        let reason = if run_result.validation.valid {
                            None
                        } else {
                            Some(run_result.validation.failures.join("; "))
                        };
                        let sum = Some(SummaryMetricsRow::from_run_result(&run_result));
                        (run_result.status, reason, last_gen, sum)
                    }
                    Ok((Err(err), last_gen)) => {
                        (AttemptStatus::Failed, Some(err.to_string()), last_gen, None)
                    }
                    Err(payload) => (
                        AttemptStatus::Failed,
                        Some(format!(
                            "worker panicked: {}",
                            extract_panic_message(payload.as_ref())
                        )),
                        None,
                        None,
                    ),
                };

                let ended_unix_ms = now_unix_ms();
                let wall_secs = t0.elapsed().as_secs_f64();
                let response = WorkerResponse {
                    run_id,
                    attempt,
                    status,
                    started_unix_ms,
                    ended_unix_ms,
                    wall_secs,
                    pid: base_env.pid,
                    host: base_env.host.clone(),
                    cpu_model: base_env.cpu_model.clone(),
                    scheduler_job_id: base_env.scheduler_job_id.clone(),
                    scheduler_task_id: base_env.scheduler_task_id.clone(),
                    failure_reason,
                    last_completed_generation,
                    summary,
                };

                let encoded = serde_json::to_string(&response)?;
                writer.write_all(encoded.as_bytes())?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// 7. Attempt Ledger, Child Process Management & Campaign Coordinator
// ---------------------------------------------------------------------------

struct AttemptLedger {
    file: File,
}

impl AttemptLedger {
    fn open(path: &Path) -> Result<Self> {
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

    fn append(&mut self, record: &AttemptRecord) -> Result<()> {
        let mut line = serde_json::to_string(record)?;
        line.push('\n');
        self.file.write_all(line.as_bytes())?;
        self.file.sync_data()?;
        Ok(())
    }
}

/// Reads all attempt records, skipping lines cut off by a killed process.
///
/// The run of a skipped record is not lost: resume finds its files or executes it again. Any
/// other invalid line is an error.
fn load_attempts_ledger(path: &Path) -> Result<Vec<AttemptRecord>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let file = File::open(path)?;
    let reader = BufReader::new(file);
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

#[derive(Default)]
struct BoundedStderr {
    bytes: Vec<u8>,
    truncated: bool,
}

impl BoundedStderr {
    fn push_chunk(&mut self, chunk: &[u8]) {
        if self.bytes.len() >= MAX_STDERR_CAPTURE_BYTES {
            self.truncated = true;
            return;
        }
        let remaining = MAX_STDERR_CAPTURE_BYTES - self.bytes.len();
        if chunk.len() <= remaining {
            self.bytes.extend_from_slice(chunk);
        } else {
            self.bytes.extend_from_slice(&chunk[..remaining]);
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

struct ChildWorker {
    child: Child,
    stdin: Option<BufWriter<ChildStdin>>,
    stdout_rx: mpsc::Receiver<io::Result<Option<String>>>,
    stdout_thread: Option<thread::JoinHandle<()>>,
    stderr_buf: Arc<Mutex<BoundedStderr>>,
    stderr_thread: Option<thread::JoinHandle<()>>,
    pid: u32,
}

fn ensure_not_in_worker() -> Result<()> {
    if std::env::var_os(WORKER_RECURSION_ENV).is_some() {
        return Err(SlimError::InvalidConfig(
            "recursive worker spawn detected (SLIM_CAMPAIGN_IN_WORKER is already set); \
             pass worker_binary explicitly or run via slim_campaign"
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
        .is_some_and(|stem| stem.eq_ignore_ascii_case("slim_campaign"))
    {
        return Ok(current.to_path_buf());
    }
    let sibling_name = format!("slim_campaign{}", std::env::consts::EXE_SUFFIX);
    if let Some(parent) = current.parent() {
        let sibling = parent.join(&sibling_name);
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

fn resolve_worker_binary(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    let current = std::env::current_exe()?;
    resolve_worker_binary_from_exe(None, &current)
}

impl ChildWorker {
    fn spawn(worker_exe: &Path) -> Result<Self> {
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
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| SlimError::Io("failed to capture worker stderr pipe".into()))?;

        let stderr_buf = Arc::new(Mutex::new(BoundedStderr::default()));
        let stderr_buf_clone = Arc::clone(&stderr_buf);
        let stderr_thread = thread::spawn(move || {
            let mut reader = stderr;
            let mut buf = [0u8; 4096];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let mut guard = lock_unpoisoned(&stderr_buf_clone);
                        guard.push_chunk(&buf[..n]);
                    }
                }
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

    fn send_request(&mut self, req: &WorkerRequest) -> Result<()> {
        let encoded = serde_json::to_string(req)?;
        let Some(stdin) = self.stdin.as_mut() else {
            return Err(SlimError::Io("worker stdin pipe already closed".into()));
        };
        stdin.write_all(encoded.as_bytes())?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;
        Ok(())
    }

    fn clear_stderr(&self) {
        let mut guard = lock_unpoisoned(&self.stderr_buf);
        guard.clear();
    }

    fn take_stderr(&self) -> String {
        let mut guard = lock_unpoisoned(&self.stderr_buf);
        guard.take_text()
    }

    fn kill_and_reap(mut self) -> (Option<ExitStatus>, String) {
        drop(self.stdin.take());
        let _ = self.child.kill();
        let status = self.child.wait().ok();
        if let Some(handle) = self.stdout_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
        let stderr = self.take_stderr();
        (status, stderr)
    }

    fn wait_and_reap(mut self) -> (Option<ExitStatus>, String) {
        drop(self.stdin.take());
        let status = self.child.wait().ok();
        if let Some(handle) = self.stdout_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
        let stderr = self.take_stderr();
        (status, stderr)
    }

    fn shutdown_gracefully(mut self) {
        let _ = self.send_request(&WorkerRequest::Shutdown);
        drop(self.stdin.take());
        let _ = self.child.wait();
        if let Some(handle) = self.stdout_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
    }
}

fn classify_crash_status(exit_code: Option<i32>, stderr: &str) -> AttemptStatus {
    let lower = stderr.to_ascii_lowercase();
    let stderr_oom = lower.contains("memory allocation of")
        || lower.contains("out of memory")
        || lower.contains("cannot allocate memory")
        || lower.contains("bad_alloc")
        || lower.contains("outofmemory");
    // 137 = 128 + SIGKILL (Linux OOM killer); -1073741801 = 0xC0000017 (Windows STATUS_NO_MEMORY).
    let code_oom = matches!(exit_code, Some(137 | -1073741801));
    if stderr_oom || code_oom {
        AttemptStatus::OutOfMemory
    } else {
        AttemptStatus::Failed
    }
}

fn append_stderr_context(base: String, stderr: &str) -> String {
    if stderr.is_empty() {
        base
    } else {
        format!("{base}; stderr: {stderr}")
    }
}

/// Rough relative run cost, `pop_size * n_iter * training rows`, used only to order dispatch.
fn estimated_run_cost(
    job: &PendingJob,
    splits: &HashMap<(String, u64, SplitStrategy), StratifiedSplit>,
) -> u128 {
    let key = (
        job.spec.key.dataset.clone(),
        job.spec.key.split_seed,
        job.spec.config.effective_split_strategy(),
    );
    let n_train = splits.get(&key).map_or(0, |s| s.train_indices.len());
    job.spec.config.pop_size as u128 * job.spec.config.n_iter as u128 * n_train as u128
}

#[derive(Clone)]
struct PendingJob {
    manifest_index: usize,
    spec: RunSpec,
    attempt: u32,
    retries_used: usize,
    rel_artifact_dir: String,
    rel_summary_path: String,
    rel_per_gen_path: String,
    abs_artifact_dir: PathBuf,
}

struct CoordinatorAttemptOutcome {
    pid: Option<u32>,
    started_unix_ms: u128,
    ended_unix_ms: u128,
    wall_secs: f64,
    status: AttemptStatus,
    exit_code: Option<i32>,
    failure_reason: Option<String>,
    last_completed_generation: Option<usize>,
    summary: Option<SummaryMetricsRow>,
}

fn build_attempt_record_from_coordinator(
    job: &PendingJob,
    worker_id: &str,
    coord_env: &EnvironmentInfo,
    outcome: CoordinatorAttemptOutcome,
) -> AttemptRecord {
    AttemptRecord {
        run_id: job.spec.run_id.clone(),
        attempt: job.attempt,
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
        artifact_dir: job.rel_artifact_dir.clone(),
        summary_path: job.rel_summary_path.clone(),
        per_gen_log_path: job.rel_per_gen_path.clone(),
        summary: outcome.summary,
    }
}

fn should_retry(status: AttemptStatus, retries_used: usize, max_retries: usize) -> bool {
    matches!(status, AttemptStatus::Failed | AttemptStatus::Timeout) && retries_used < max_retries
}

/// Longest time a manifest lock is respected. It is held only while small files are read and
/// written, so an older lock belongs to a process that was killed.
const MANIFEST_LOCK_STALE_SECS: u64 = 60;

/// Exclusive lock on `manifest.json`, held while a filtered run merges and writes it.
struct ManifestLock {
    path: PathBuf,
}

impl ManifestLock {
    // ponytail: lock file with an age limit. Two waiters could both remove one stale lock. Use
    // `File::lock` once the minimum Rust version reaches 1.89.
    fn acquire(manifest_path: &Path) -> Result<Self> {
        let path = manifest_path.with_extension("lock");
        let start = Instant::now();
        loop {
            let err = match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(_) => return Ok(Self { path }),
                Err(err) => err,
            };
            // Windows reports a lock file that is being deleted as "permission denied".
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
                // A failed removal is retried by the loop until the time limit above.
                let _ = fs::remove_file(&path);
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for ManifestLock {
    fn drop(&mut self) {
        // If removal fails, later runs take over the lock after the age limit.
        let _ = fs::remove_file(&self.path);
    }
}

/// Splits the manifest rows of a filtered run into its own rows and the rest of the campaign.
struct SliceScope<'a> {
    n_slice_rows: usize,
    other_specs: HashMap<&'a str, &'a RunSpec>,
}

impl SliceScope<'_> {
    /// Replaces the rows after this slice with the current rows on disk, so that progress saved
    /// by another process is kept. The caller must hold the [`ManifestLock`].
    fn reload_other_rows(&self, path: &Path, manifest: &mut CampaignManifest) -> Result<()> {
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

    loop {
        if lock_unpoisoned(state.fatal_error).is_some() {
            break;
        }
        let job = {
            let mut q = lock_unpoisoned(state.queue);
            q.pop_front()
        };
        let Some(job) = job else {
            break;
        };

        if worker.is_none() {
            match ChildWorker::spawn(worker_exe) {
                Ok(child) => worker = Some(child),
                Err(err) => {
                    let now = now_unix_ms();
                    let record = build_attempt_record_from_coordinator(
                        &job,
                        &worker_id,
                        state.coord_env,
                        CoordinatorAttemptOutcome {
                            pid: None,
                            started_unix_ms: now,
                            ended_unix_ms: now,
                            wall_secs: 0.0,
                            status: AttemptStatus::Failed,
                            exit_code: None,
                            failure_reason: Some(format!("failed to spawn worker process: {err}")),
                            last_completed_generation: None,
                            summary: None,
                        },
                    );
                    state.finish_attempt(job, record);
                    continue;
                }
            }
        }

        let Some(mut active_worker) = worker.take() else {
            continue;
        };
        let child_pid = active_worker.pid;
        active_worker.clear_stderr();

        let started_unix_ms = now_unix_ms();
        let t0 = Instant::now();
        let req = WorkerRequest::Run {
            run_id: job.spec.run_id.clone(),
            experiments: job.spec.experiments.clone(),
            config: Box::new(job.spec.config.clone()),
            attempt: job.attempt,
            fallback_data_dir: Some(state.config.data_dir.clone()),
            artifact_dir: job.abs_artifact_dir.clone(),
            enforce_single_thread: state.config.execution.enforce_single_thread_workers,
        };

        if let Err(send_err) = active_worker.send_request(&req) {
            let (exit_status, stderr) = active_worker.wait_and_reap();
            let exit_code = exit_status.and_then(|s| s.code());
            let status = classify_crash_status(exit_code, &stderr);
            let ended_unix_ms = now_unix_ms();
            let reason = append_stderr_context(
                format!("failed to send request to worker: {send_err}"),
                &stderr,
            );
            let record = build_attempt_record_from_coordinator(
                &job,
                &worker_id,
                state.coord_env,
                CoordinatorAttemptOutcome {
                    pid: Some(child_pid),
                    started_unix_ms,
                    ended_unix_ms,
                    wall_secs: t0.elapsed().as_secs_f64(),
                    status,
                    exit_code,
                    failure_reason: Some(reason),
                    last_completed_generation: None,
                    summary: None,
                },
            );
            state.finish_attempt(job, record);
            continue;
        }

        let recv_result = match timeout {
            Some(dur) => active_worker.stdout_rx.recv_timeout(dur),
            None => active_worker
                .stdout_rx
                .recv()
                .map_err(|_| mpsc::RecvTimeoutError::Disconnected),
        };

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
                    // Worker responded cleanly; retain it for subsequent jobs.
                    worker = Some(active_worker);
                    state.finish_attempt(job, record);
                }
                Err(parse_err) => {
                    let (exit_status, stderr) = active_worker.kill_and_reap();
                    let exit_code = exit_status.and_then(|s| s.code());
                    let ended_unix_ms = now_unix_ms();
                    let reason = append_stderr_context(
                        format!("invalid JSON response from worker: {parse_err}"),
                        &stderr,
                    );
                    let record = build_attempt_record_from_coordinator(
                        &job,
                        &worker_id,
                        state.coord_env,
                        CoordinatorAttemptOutcome {
                            pid: Some(child_pid),
                            started_unix_ms,
                            ended_unix_ms,
                            wall_secs: t0.elapsed().as_secs_f64(),
                            status: AttemptStatus::Failed,
                            exit_code,
                            failure_reason: Some(reason),
                            last_completed_generation: None,
                            summary: None,
                        },
                    );
                    state.finish_attempt(job, record);
                }
            },
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let (exit_status, stderr) = active_worker.kill_and_reap();
                let exit_code = exit_status.and_then(|s| s.code());
                let ended_unix_ms = now_unix_ms();
                let timeout_secs = state.config.execution.worker_timeout_secs.unwrap_or(0);
                let reason = append_stderr_context(
                    format!("worker exceeded timeout of {timeout_secs}s"),
                    &stderr,
                );
                let record = build_attempt_record_from_coordinator(
                    &job,
                    &worker_id,
                    state.coord_env,
                    CoordinatorAttemptOutcome {
                        pid: Some(child_pid),
                        started_unix_ms,
                        ended_unix_ms,
                        wall_secs: t0.elapsed().as_secs_f64(),
                        status: AttemptStatus::Timeout,
                        exit_code,
                        failure_reason: Some(reason),
                        last_completed_generation: None,
                        summary: None,
                    },
                );
                state.finish_attempt(job, record);
            }
            Ok(Ok(None)) | Ok(Err(_)) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                let (exit_status, stderr) = active_worker.wait_and_reap();
                let exit_code = exit_status.and_then(|s| s.code());
                let status = classify_crash_status(exit_code, &stderr);
                let ended_unix_ms = now_unix_ms();
                let base = match exit_code {
                    Some(code) => format!("worker exited unexpectedly with code {code}"),
                    None => "worker terminated unexpectedly without response".to_string(),
                };
                let reason = append_stderr_context(base, &stderr);
                let record = build_attempt_record_from_coordinator(
                    &job,
                    &worker_id,
                    state.coord_env,
                    CoordinatorAttemptOutcome {
                        pid: Some(child_pid),
                        started_unix_ms,
                        ended_unix_ms,
                        wall_secs: t0.elapsed().as_secs_f64(),
                        status,
                        exit_code,
                        failure_reason: Some(reason),
                        last_completed_generation: None,
                        summary: None,
                    },
                );
                state.finish_attempt(job, record);
            }
        }
    }

    if let Some(active_worker) = worker {
        active_worker.shutdown_gracefully();
    }
}

fn run_threaded_slot(
    slot_idx: usize,
    shared_cache: &Mutex<DatasetCache>,
    state: &SharedDispatchState<'_>,
) {
    let worker_id = format!("thread-worker-{slot_idx}");
    loop {
        if lock_unpoisoned(state.fatal_error).is_some() {
            break;
        }
        let job = {
            let mut q = lock_unpoisoned(state.queue);
            q.pop_front()
        };
        let Some(job) = job else {
            break;
        };

        let started_unix_ms = now_unix_ms();
        let t0 = Instant::now();

        // Populate a local 1-entry DatasetCache snapshot from the shared cache so CSV parsing
        // happens only once across all threads while evolution runs lock-free.
        let mut local_cache = DatasetCache::new();
        let preload_res = job
            .spec
            .config
            .resolve_dataset_path(Some(&state.config.data_dir))
            .and_then(|ds_path| {
                let shared_arc = lock_unpoisoned(shared_cache).load_with_digest(&ds_path)?;
                local_cache.entries.insert(ds_path, shared_arc);
                Ok(())
            });

        let exec_opts = SingleRunExecutionOptions {
            attempt: job.attempt,
            experiments: job.spec.experiments.clone(),
            fallback_data_dir: Some(state.config.data_dir.clone()),
            artifact_dir: Some(job.abs_artifact_dir.clone()),
            validate_reloaded_model: None,
            enforce_single_thread: state.config.execution.enforce_single_thread_workers,
        };

        let (status, failure_reason, last_gen, summary) = match preload_res {
            Err(err) => (AttemptStatus::Failed, Some(err.to_string()), None, None),
            Ok(()) => {
                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    execute_single_run_detailed(
                        &job.spec.config,
                        &exec_opts,
                        Some(&mut local_cache),
                    )
                }));
                match outcome {
                    Ok((Ok(run_result), last_gen)) => {
                        let reason = if run_result.validation.valid {
                            None
                        } else {
                            Some(run_result.validation.failures.join("; "))
                        };
                        let sum = Some(SummaryMetricsRow::from_run_result(&run_result));
                        (run_result.status, reason, last_gen, sum)
                    }
                    Ok((Err(err), last_gen)) => {
                        (AttemptStatus::Failed, Some(err.to_string()), last_gen, None)
                    }
                    Err(payload) => (
                        AttemptStatus::Failed,
                        Some(format!(
                            "worker thread panicked: {}",
                            extract_panic_message(payload.as_ref())
                        )),
                        None,
                        None,
                    ),
                }
            }
        };

        let ended_unix_ms = now_unix_ms();
        let record = build_attempt_record_from_coordinator(
            &job,
            &worker_id,
            state.coord_env,
            CoordinatorAttemptOutcome {
                pid: Some(state.coord_env.pid),
                started_unix_ms,
                ended_unix_ms,
                wall_secs: t0.elapsed().as_secs_f64(),
                status,
                exit_code: None,
                failure_reason,
                last_completed_generation: last_gen,
                summary,
            },
        );
        state.finish_attempt(job, record);
    }
}

fn build_experiment_run_map(config: &CampaignConfig, specs: &[RunSpec]) -> ExperimentRunMap {
    let mut experiments: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for exp in &config.experiments {
        experiments.entry(exp.id.clone()).or_default();
    }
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

/// Executes a validated [`CampaignConfig`] using default [`CampaignRunnerOptions`].
///
/// In [`ExecutionMode::Multiprocess`], resolves the worker executable from [`std::env::current_exe`]
/// when running as `slim_campaign` or from a sibling `slim_campaign` binary in the same directory;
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
/// Pre-prepares all unique `(dataset, split_seed, split_strategy)` split files sequentially before
/// spawning workers, inspects existing `result.json` or manifest entries for resumability and
/// `CONFIGURATION_MISMATCH` protection across all output profiles, dispatches pending runs across
/// persistent OS child processes ([`ExecutionMode::Multiprocess`]) or a Rayon thread pool
/// ([`ExecutionMode::Threads`]), and atomically writes `manifest.json` and optional `results.csv`.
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
    // A filtered run is one slice of the campaign: the experiment map, the manifest summary and
    // the manifest rows of other slices must still describe the whole campaign.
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

    // Pre-prepare all unique (dataset, split_seed, strategy) files sequentially so parallel
    // workers never race on split creation and split hashes are known upfront for manifest.json.
    let mut prep_cache = DatasetCache::new();
    let mut dataset_hashes = HashMap::new();
    let mut splits_by_key: HashMap<(String, u64, SplitStrategy), StratifiedSplit> = HashMap::new();
    let needed_split_keys: HashSet<(String, u64, SplitStrategy)> = specs
        .iter()
        .map(|spec| {
            (
                spec.key.dataset.clone(),
                spec.key.split_seed,
                spec.config.effective_split_strategy(),
            )
        })
        .collect();
    for spec in if is_slice { &all_specs } else { &specs } {
        let strategy = spec.config.effective_split_strategy();
        let split_key = (spec.key.dataset.clone(), spec.key.split_seed, strategy);
        if !needed_split_keys.contains(&split_key) || splits_by_key.contains_key(&split_key) {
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
            &splits_dir,
            &spec.key.dataset,
            &prepared_y,
            spec.config.test_fraction,
            spec.key.split_seed,
            strategy,
        )?;
        splits_by_key.insert(split_key, split);
    }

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
    let campaign_config_path = campaign_dir.join("campaign_config.json");
    let results_csv_path = resolved_output
        .write_summary_csv
        .then(|| campaign_dir.join("results.csv"));

    let existing_attempts = load_attempts_ledger(&attempts_path)?;
    let mut max_attempt_by_run: HashMap<String, u32> = HashMap::new();
    let mut latest_attempt_by_run: HashMap<&str, &AttemptRecord> = HashMap::new();
    // A mismatch record carries no generation, so keep the last one that a completed fit reported.
    let mut completed_generation_by_run: HashMap<&str, usize> = HashMap::new();
    for rec in &existing_attempts {
        if rec.status == AttemptStatus::Completed {
            if let Some(generation) = rec.last_completed_generation {
                completed_generation_by_run.insert(rec.run_id.as_str(), generation);
            }
        }
        max_attempt_by_run
            .entry(rec.run_id.clone())
            .and_modify(|m| *m = (*m).max(rec.attempt))
            .or_insert(rec.attempt);
        latest_attempt_by_run
            .entry(rec.run_id.as_str())
            .and_modify(|existing| {
                if rec.attempt >= existing.attempt {
                    *existing = rec;
                }
            })
            .or_insert(rec);
    }

    // Load prior manifest rows when resuming so Minimal profile (no result.json) can skip
    // completed runs, detect hash mismatches, and retain summary metrics for results.csv.
    let mut prior_manifest_by_run: HashMap<String, ManifestRow> = HashMap::new();
    if config.execution.resume && manifest_path.is_file() {
        let prior_manifest = load_json::<CampaignManifest>(&manifest_path)?;
        if prior_manifest.campaign_name == config.campaign_name
            && prior_manifest.task == config.task
        {
            if prior_manifest.schema_version != CAMPAIGN_SCHEMA_VERSION {
                return Err(SlimError::InvalidConfig(format!(
                    "incompatible manifest schema_version {} at '{}' (expected {})",
                    prior_manifest.schema_version,
                    manifest_path.display(),
                    CAMPAIGN_SCHEMA_VERSION
                )));
            }
            for mut row in prior_manifest.rows {
                if let Some(rec) = latest_attempt_by_run.get(row.run_id.as_str()) {
                    if rec.attempt >= row.latest_attempt && rec.attempt > 0 {
                        row.latest_attempt = rec.attempt;
                        row.status = rec.status;
                        if rec.summary.is_some() {
                            row.summary = rec.summary.clone();
                        }
                    }
                }
                prior_manifest_by_run.insert(row.run_id.clone(), row);
            }
        }
    }

    let coord_env = EnvironmentInfo::collect(config.execution.workers);
    let mut manifest_rows = Vec::with_capacity(specs.len());
    let mut pending_jobs = VecDeque::new();
    let mut coordinator_records = Vec::new();
    let mut skipped_existing = 0usize;

    let mut folders = RunFolders::default();
    if numbered {
        // A missing folder can still belong to a run that will resume later.
        folders.remember(
            prior_manifest_by_run
                .values()
                .map(|r| r.artifact_dir.as_str()),
        );
        folders.remember(existing_attempts.iter().map(|r| r.artifact_dir.as_str()));
    }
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
        let writes_any_per_run_file = resolved_output.writes_run_files();
        let logical_rel_dir = if numbered && writes_any_per_run_file {
            let prior = if config.execution.resume {
                prior_manifest_by_run
                    .get(&spec.run_id)
                    .map(|row| row.artifact_dir.as_str())
                    .or_else(|| {
                        latest_attempt_by_run
                            .get(spec.run_id.as_str())
                            .map(|r| r.artifact_dir.as_str())
                    })
            } else {
                None
            };
            folders.reserve(&config.output_dir, &spec.key, prior)?
        } else {
            relative_run_artifact_dir(
                &spec.key.dataset,
                &spec.run_id,
                resolved_output.shard_by_dataset,
            )
        };
        let rel_artifact_dir = if writes_any_per_run_file {
            logical_rel_dir.clone()
        } else {
            String::new()
        };
        let rel_summary_path = if resolved_output.save_result_json {
            format!("{logical_rel_dir}/{}", output::RESULT)
        } else {
            String::new()
        };
        let rel_per_gen_path = if resolved_output.save_per_gen {
            format!("{logical_rel_dir}/{}", output::PER_GEN)
        } else {
            String::new()
        };
        let abs_artifact_dir = config.output_dir.join(&logical_rel_dir);
        let result_path = abs_artifact_dir.join(output::RESULT);
        let prev_attempt = max_attempt_by_run.get(&spec.run_id).copied().unwrap_or(0);
        let expected_exec_hash = spec.config.execution_params_hash()?;
        let mut dataset_sha256 = dataset_hashes[&spec.key.dataset].clone();
        let mut output_spec = Some(resolved_output);
        let mut recorded_key = spec.key.clone();

        let mut initial_status = AttemptStatus::Submitted;
        let mut latest_attempt = prev_attempt;
        let mut queue_run = true;
        let mut next_attempt = prev_attempt.saturating_add(1);
        let mut row_summary: Option<SummaryMetricsRow> = None;
        // On a mismatch the row keeps the (config, execution, split) hashes of the results on
        // disk, so the next resume still detects the mismatch instead of re-running.
        let mut row_on_disk: Option<(String, String, String)> = None;
        let record_ctx = CoordinatorRecordContext {
            run_id: &spec.run_id,
            coord_env: &coord_env,
            artifact_dir: &rel_artifact_dir,
            summary_path: &rel_summary_path,
            per_gen_log_path: &rel_per_gen_path,
        };

        if config.execution.resume {
            if resolved_output.save_result_json && result_path.is_file() {
                match load_json::<RunResult>(&result_path) {
                    Ok(existing) => {
                        let high_attempt = prev_attempt.max(existing.attempt);
                        if existing.run_id != spec.run_id
                            || existing.key != spec.key
                            || existing.dataset_sha256 != dataset_sha256
                            || existing.task != spec.config.task
                            || existing.config_hash != spec.config_hash
                            || existing.split_hash != split_hash
                            || existing.execution_params_hash != expected_exec_hash
                        {
                            queue_run = false;
                            initial_status = AttemptStatus::ConfigurationMismatch;
                            output_spec = existing.output_spec;
                            // Keep the recorded identity even if a later resume omits result.json.
                            recorded_key.clone_from(&existing.key);
                            let expected_digest = std::mem::replace(
                                &mut dataset_sha256,
                                existing.dataset_sha256.clone(),
                            );
                            row_on_disk = Some((
                                existing.config_hash.clone(),
                                existing.execution_params_hash.clone(),
                                existing.split_hash.clone(),
                            ));
                            if existing.status == AttemptStatus::Completed {
                                row_summary = Some(SummaryMetricsRow::from_run_result(&existing));
                            }
                            latest_attempt = push_mismatch_record(
                                &mut coordinator_records,
                                latest_attempt_by_run.get(spec.run_id.as_str()).copied(),
                                &record_ctx,
                                high_attempt.saturating_add(1),
                                format!(
                                    "existing result.json mismatch: run_id/key match={}, dataset (disk={dataset_sha256}, expected={expected_digest}), task (disk={}, expected={}), \
                                     config_hash (disk={}, expected={}), \
                                     split_hash (disk={}, expected={}), \
                                     execution_params_hash (disk={}, expected={})",
                                    existing.run_id == spec.run_id && existing.key == spec.key,
                                    existing.task,
                                    spec.config.task,
                                    existing.config_hash,
                                    spec.config_hash,
                                    existing.split_hash,
                                    split_hash,
                                    existing.execution_params_hash,
                                    expected_exec_hash
                                ),
                            );
                        } else if existing.status == AttemptStatus::Completed
                            && existing.output_spec == output_spec
                            && existing.validation.valid
                            && {
                                let expected_last_gen = if existing.early_stopped {
                                    existing
                                        .last_generation
                                        .or_else(|| {
                                            completed_generation_by_run
                                                .get(spec.run_id.as_str())
                                                .copied()
                                        })
                                        .filter(|&lg| lg <= spec.config.n_iter)
                                        .unwrap_or(spec.config.n_iter)
                                } else {
                                    spec.config.n_iter
                                };
                                resolved_output.has_companion_files(
                                    &abs_artifact_dir,
                                    spec.config.task,
                                    expected_last_gen,
                                )?
                            }
                        {
                            queue_run = false;
                            initial_status = AttemptStatus::Completed;
                            row_summary = Some(SummaryMetricsRow::from_run_result(&existing));
                            latest_attempt = confirm_completed_after_mismatch(
                                &mut coordinator_records,
                                latest_attempt_by_run.get(spec.run_id.as_str()).copied(),
                                &record_ctx,
                                high_attempt,
                                row_summary.clone(),
                            );
                            skipped_existing += 1;
                        } else {
                            next_attempt = high_attempt.saturating_add(1);
                        }
                    }
                    Err(err) => {
                        queue_run = false;
                        initial_status = AttemptStatus::ConfigurationMismatch;
                        if let Some(prior) = prior_manifest_by_run.get(&spec.run_id) {
                            dataset_sha256.clone_from(&prior.dataset_sha256);
                            recorded_key.clone_from(&prior.key);
                            output_spec = prior.output_spec;
                            row_on_disk = Some((
                                prior.config_hash.clone(),
                                prior.execution_params_hash.clone(),
                                prior.split_hash.clone(),
                            ));
                            row_summary = prior.summary.clone();
                        }
                        latest_attempt = push_mismatch_record(
                            &mut coordinator_records,
                            latest_attempt_by_run.get(spec.run_id.as_str()).copied(),
                            &record_ctx,
                            prev_attempt.saturating_add(1),
                            format!("existing result.json could not be parsed: {err}"),
                        );
                    }
                }
            } else if let Some(prior) = prior_manifest_by_run.get(&spec.run_id) {
                let high_attempt = prev_attempt.max(prior.latest_attempt);
                if prior.key != spec.key
                    || prior.dataset_sha256 != dataset_sha256
                    || prior.config_hash != spec.config_hash
                    || prior.split_hash != split_hash
                    || prior.execution_params_hash != expected_exec_hash
                {
                    queue_run = false;
                    initial_status = AttemptStatus::ConfigurationMismatch;
                    output_spec = prior.output_spec;
                    recorded_key.clone_from(&prior.key);
                    let expected_digest =
                        std::mem::replace(&mut dataset_sha256, prior.dataset_sha256.clone());
                    row_on_disk = Some((
                        prior.config_hash.clone(),
                        prior.execution_params_hash.clone(),
                        prior.split_hash.clone(),
                    ));
                    row_summary = prior.summary.clone();
                    latest_attempt = push_mismatch_record(
                        &mut coordinator_records,
                        latest_attempt_by_run.get(spec.run_id.as_str()).copied(),
                        &record_ctx,
                        high_attempt.saturating_add(1),
                        format!(
                            "existing manifest row mismatch: key match={}, dataset (disk={dataset_sha256}, expected={expected_digest}), config_hash (disk={}, expected={}), \
                             split_hash (disk={}, expected={}), execution_params_hash (disk={}, expected={})",
                            prior.key == spec.key,
                            prior.config_hash,
                            spec.config_hash,
                            prior.split_hash,
                            split_hash,
                            prior.execution_params_hash,
                            expected_exec_hash
                        ),
                    );
                } else if !resolved_output.save_result_json
                    && prior.output_spec == output_spec
                    && (prior.status == AttemptStatus::Completed
                        || (prior.status == AttemptStatus::ConfigurationMismatch
                            && prior.summary.is_some()))
                    && {
                        let expected_last_gen = completed_generation_by_run
                            .get(spec.run_id.as_str())
                            .copied()
                            .filter(|&lg| lg <= spec.config.n_iter)
                            .unwrap_or(spec.config.n_iter);
                        resolved_output.has_companion_files(
                            &abs_artifact_dir,
                            spec.config.task,
                            expected_last_gen,
                        )?
                    }
                {
                    queue_run = false;
                    initial_status = AttemptStatus::Completed;
                    row_summary = prior.summary.clone();
                    latest_attempt = confirm_completed_after_mismatch(
                        &mut coordinator_records,
                        latest_attempt_by_run.get(spec.run_id.as_str()).copied(),
                        &record_ctx,
                        high_attempt,
                        row_summary.clone(),
                    );
                    skipped_existing += 1;
                } else {
                    next_attempt = high_attempt.saturating_add(1);
                }
            }
        }

        // The row now describes the queued attempt, so an older ledger record, possibly made with
        // other settings, must not be overlaid onto it if this process is interrupted.
        if queue_run && latest_attempt > 0 {
            latest_attempt = next_attempt;
        }

        let (config_hash, execution_params_hash, split_hash) = row_on_disk
            .unwrap_or_else(|| (spec.config_hash.clone(), expected_exec_hash, split_hash));
        manifest_rows.push(ManifestRow {
            dataset_sha256,
            output_spec,
            run_id: spec.run_id.clone(),
            config_hash,
            execution_params_hash,
            split_hash,
            experiments: spec.experiments.clone(),
            key: recorded_key,
            status: initial_status,
            latest_attempt,
            artifact_dir: rel_artifact_dir.clone(),
            summary: row_summary,
        });

        if queue_run {
            pending_jobs.push_back(PendingJob {
                manifest_index,
                spec: spec.clone(),
                attempt: next_attempt,
                retries_used: 0,
                rel_artifact_dir,
                rel_summary_path,
                rel_per_gen_path,
                abs_artifact_dir,
            });
        }
    }

    // Start the costliest runs first so a long run does not start last and leave the other
    // workers idle. Only dispatch order changes: seeds come from the run spec and rows keep
    // their manifest_index. The stable sort keeps spec order for equal estimates.
    pending_jobs
        .make_contiguous()
        .sort_by_cached_key(|job| std::cmp::Reverse(estimated_run_cost(job, &splits_by_key)));

    // Keep the rows of runs outside this slice. They are appended after the slice rows, so
    // `manifest_index` of every queued job stays valid and the report can count the slice alone.
    let n_slice_rows = manifest_rows.len();
    let slice_scope = is_slice.then(|| {
        let in_slice: HashSet<&str> = specs.iter().map(|s| s.run_id.as_str()).collect();
        SliceScope {
            n_slice_rows,
            other_specs: all_specs
                .iter()
                .map(|s| (s.run_id.as_str(), s))
                .filter(|(run_id, _)| !in_slice.contains(run_id))
                .collect(),
        }
    });

    // Atomically write initial campaign metadata before executing workers.
    save_json_atomic(&campaign_config_path, config)?;
    let experiment_map =
        build_experiment_run_map(config, if is_slice { &all_specs } else { &specs });
    save_json_atomic(&experiment_map_path, &experiment_map)?;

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
        let latest = latest_attempt_records(&attempts);
        let other_rows = &mut initial_manifest.rows[n_slice_rows..];
        // An interrupted run can have finished fits that only the ledger knows about.
        overlay_attempts_onto_rows(other_rows, &attempts, true);

        // Rows made with other settings must not be analyzed together with this slice. Data and
        // split hashes are known only for the datasets of this slice.
        for row in other_rows {
            let spec = scope.other_specs[row.run_id.as_str()];
            let split_key = (
                spec.key.dataset.clone(),
                spec.key.split_seed,
                spec.config.effective_split_strategy(),
            );
            let matches_config = row.key == spec.key
                && row.config_hash == spec.config_hash
                && row.execution_params_hash == spec.config.execution_params_hash()?
                && dataset_hashes
                    .get(&spec.key.dataset)
                    .map_or(true, |digest| *digest == row.dataset_sha256)
                && splits_by_key
                    .get(&split_key)
                    .map_or(true, |split| split.split_hash == row.split_hash);
            if matches_config {
                continue;
            }
            let last = latest.get(row.run_id.as_str()).copied();
            row.latest_attempt = push_mismatch_record(
                &mut coordinator_records,
                last,
                &CoordinatorRecordContext {
                    run_id: &row.run_id,
                    coord_env: &coord_env,
                    artifact_dir: &row.artifact_dir,
                    summary_path: last.map_or("", |r| r.summary_path.as_str()),
                    per_gen_log_path: last.map_or("", |r| r.per_gen_log_path.as_str()),
                },
                row.latest_attempt.saturating_add(1),
                "row outside this filtered run was made with other settings, data or split".into(),
            );
            row.status = AttemptStatus::ConfigurationMismatch;
        }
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
                            let exe_ref = &worker_exe;
                            let state_ref = &state;
                            s.spawn(move || {
                                run_multiprocess_slot(slot_idx, exe_ref, state_ref);
                            });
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
                            let cache_ref = &shared_cache;
                            let state_ref = &state;
                            s.spawn(move |_| {
                                run_threaded_slot(slot_idx, cache_ref, state_ref);
                            });
                        }
                    });
                }
            }

            // Explicitly close ledger handle before returning so temp dirs can be removed on Windows.
            drop(ledger_mutex);
            fatal_err_out = lock_unpoisoned(&fatal_error).take();
            manifest_rows = sync_mutex
                .into_inner()
                .unwrap_or_else(|e| e.into_inner())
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
            let csv_text = format_results_csv(config.task, &final_manifest.rows, numbered);
            write_atomic(csv_path, csv_text.as_bytes())?;
        }
        Ok(())
    };
    if let Some(err) = fatal_err_out {
        // Persist latest manifest and summary CSV progress before surfacing coordinator error.
        let _ = save_final();
        return Err(err);
    }
    save_final()?;
    let _ = summarize_campaign(&campaign_dir)?;

    let mut completed = 0usize;
    let mut failed = 0usize;
    let mut invalid_metrics = 0usize;
    let mut configuration_mismatch = 0usize;
    let mut timed_out = 0usize;

    for row in &final_manifest.rows[..n_slice_rows] {
        match row.status {
            AttemptStatus::Completed => completed += 1,
            AttemptStatus::InvalidMetrics => invalid_metrics += 1,
            AttemptStatus::ConfigurationMismatch => configuration_mismatch += 1,
            AttemptStatus::Timeout => timed_out += 1,
            AttemptStatus::Failed
            | AttemptStatus::OutOfMemory
            | AttemptStatus::Incomplete
            | AttemptStatus::Missing
            | AttemptStatus::Submitted
            | AttemptStatus::Running => failed += 1,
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

/// Returns the record with the highest attempt number for each run ID.
fn latest_attempt_records(attempts: &[AttemptRecord]) -> HashMap<&str, &AttemptRecord> {
    let mut latest_by_run: HashMap<&str, &AttemptRecord> = HashMap::new();
    for rec in attempts {
        latest_by_run
            .entry(rec.run_id.as_str())
            .and_modify(|existing| {
                if rec.attempt >= existing.attempt {
                    *existing = rec;
                }
            })
            .or_insert(rec);
    }
    latest_by_run
}

fn overlay_attempts_onto_rows(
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

fn method_group_label(key: &RunKey) -> String {
    match (key.method, key.variant) {
        (MethodKind::Slim, Some(v)) => format!("slim:{}", v.as_str()),
        (MethodKind::Slim, None) => "slim".to_string(),
        (MethodKind::Gsgp, _) => "gsgp".to_string(),
        (MethodKind::Gp, _) => "gp".to_string(),
    }
}

fn resolve_campaign_metric(task: TaskKind, metric: Option<&str>) -> Result<(&'static str, bool)> {
    match task {
        TaskKind::Regression => match metric.unwrap_or("test_rmse") {
            "test_rmse" => Ok(("test_rmse", false)),
            "test_mae" => Ok(("test_mae", false)),
            "test_r2" => Ok(("test_r2", true)),
            "train_rmse" => Ok(("train_rmse", false)),
            other => Err(SlimError::InvalidInput(format!(
                "unknown regression metric '{other}'; expected one of: test_rmse, test_mae, test_r2, train_rmse"
            ))),
        },
        TaskKind::BinaryClassification => match metric.unwrap_or("test_balanced_accuracy") {
            "test_balanced_accuracy" => Ok(("test_balanced_accuracy", true)),
            "test_roc_auc" => Ok(("test_roc_auc", true)),
            "test_average_precision" => Ok(("test_average_precision", true)),
            "test_f1" => Ok(("test_f1", true)),
            "test_mcc" => Ok(("test_mcc", true)),
            "test_accuracy" => Ok(("test_accuracy", true)),
            "test_log_loss" => Ok(("test_log_loss", false)),
            "test_brier_score" => Ok(("test_brier_score", false)),
            "test_ordinary_rmse" => Ok(("test_ordinary_rmse", false)),
            "test_balanced_rmse" => Ok(("test_balanced_rmse", false)),
            "train_balanced_accuracy" => Ok(("train_balanced_accuracy", true)),
            "train_saturation_share" => Ok(("train_saturation_share", false)),
            other => Err(SlimError::InvalidInput(format!(
                "unknown binary_classification metric '{other}'; expected one of: test_balanced_accuracy, test_roc_auc, test_average_precision, test_f1, test_mcc, test_accuracy, test_log_loss, test_brier_score, test_ordinary_rmse, test_balanced_rmse, train_balanced_accuracy, train_saturation_share"
            ))),
        },
    }
}

fn extract_manifest_metric(
    task: TaskKind,
    summary: &SummaryMetricsRow,
    metric: &str,
) -> Option<f64> {
    let val = match (task, &summary.metrics) {
        (
            TaskKind::Regression,
            SummaryTaskMetrics::Regression {
                train_rmse,
                test_rmse,
                test_mae,
                test_r2,
            },
        ) => match metric {
            "train_rmse" => *train_rmse,
            "test_rmse" => *test_rmse,
            "test_mae" => *test_mae,
            "test_r2" => *test_r2,
            _ => return None,
        },
        (
            TaskKind::BinaryClassification,
            SummaryTaskMetrics::BinaryClassification {
                train_balanced_accuracy,
                test_balanced_accuracy,
                test_accuracy,
                test_roc_auc,
                test_average_precision,
                test_f1,
                test_mcc,
                test_ordinary_rmse,
                test_balanced_rmse,
                test_log_loss,
                test_brier_score,
                train_saturation_share,
                ..
            },
        ) => match metric {
            "train_balanced_accuracy" => *train_balanced_accuracy,
            "test_balanced_accuracy" => *test_balanced_accuracy,
            "test_accuracy" => *test_accuracy,
            "test_roc_auc" => *test_roc_auc,
            "test_average_precision" => *test_average_precision,
            "test_f1" => *test_f1,
            "test_mcc" => *test_mcc,
            "test_ordinary_rmse" => *test_ordinary_rmse,
            "test_balanced_rmse" => *test_balanced_rmse,
            "test_log_loss" => *test_log_loss,
            "test_brier_score" => *test_brier_score,
            "train_saturation_share" => *train_saturation_share,
            _ => return None,
        },
        _ => return None,
    };
    val.is_finite().then_some(val)
}

fn compute_pairwise_from_split_maps(
    groups: &[GroupMetricSummary],
    by_group_split: &BTreeMap<String, BTreeMap<(String, u64), Vec<f64>>>,
    metric: &str,
    higher_is_better: bool,
) -> Result<Vec<PairwiseComparison>> {
    let mut raw_pairs = Vec::new();
    let mut raw_p_values = Vec::new();
    for i in 0..groups.len() {
        for j in (i + 1)..groups.len() {
            let ga = &groups[i].group;
            let gb = &groups[j].group;
            let Some(map_a) = by_group_split.get(ga) else {
                continue;
            };
            let Some(map_b) = by_group_split.get(gb) else {
                continue;
            };
            let mut paired_a = Vec::new();
            let mut paired_b = Vec::new();
            for (split_key, reps_a) in map_a {
                if let Some(reps_b) = map_b.get(split_key) {
                    let k = reps_a.len().min(reps_b.len());
                    for idx in 0..k {
                        paired_a.push(reps_a[idx]);
                        paired_b.push(reps_b[idx]);
                    }
                }
            }
            if !paired_a.is_empty() {
                let wilcoxon = wilcoxon_signed_rank(&paired_a, &paired_b)?;
                raw_p_values.push(wilcoxon.p_value);
                raw_pairs.push((ga.clone(), gb.clone(), wilcoxon));
            }
        }
    }

    let adjusted_p_values = holm_bonferroni(&raw_p_values);
    let mut pairwise = Vec::with_capacity(raw_pairs.len());
    for ((group_a, group_b, wilcoxon), p_adjusted) in raw_pairs.into_iter().zip(adjusted_p_values) {
        pairwise.push(PairwiseComparison {
            group_a,
            group_b,
            metric: metric.to_string(),
            n_pairs: wilcoxon.n_pairs,
            higher_is_better,
            wilcoxon,
            p_adjusted,
            significant_05: p_adjusted.is_finite() && p_adjusted < 0.05,
        });
    }
    Ok(pairwise)
}

fn compute_metric_analysis(
    manifest: &CampaignManifest,
    metric: &str,
    higher_is_better: bool,
) -> Result<MetricAnalysis> {
    type ReplicateEntry = (u64, String, f64);
    let mut group_values: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut by_group_split: BTreeMap<String, BTreeMap<(String, u64), Vec<ReplicateEntry>>> =
        BTreeMap::new();
    let mut by_dataset_group: BTreeMap<String, BTreeMap<String, Vec<f64>>> = BTreeMap::new();

    for row in &manifest.rows {
        if row.status != AttemptStatus::Completed {
            continue;
        }
        let Some(summary) = row.summary.as_ref() else {
            continue;
        };
        let Some(metric_val) = extract_manifest_metric(manifest.task, summary, metric) else {
            continue;
        };
        let group = method_group_label(&row.key);
        group_values
            .entry(group.clone())
            .or_default()
            .push(metric_val);
        by_group_split
            .entry(group.clone())
            .or_default()
            .entry((row.key.dataset.clone(), row.key.split_seed))
            .or_default()
            .push((row.key.model_seed, row.run_id.clone(), metric_val));
        by_dataset_group
            .entry(row.key.dataset.clone())
            .or_default()
            .entry(group)
            .or_default()
            .push(metric_val);
    }

    let mut groups = Vec::with_capacity(group_values.len());
    for (group, values) in group_values {
        groups.push(GroupMetricSummary {
            group,
            metric: metric.to_string(),
            summary: summarize_sample(&values)?,
        });
    }

    let mut split_raw_values: BTreeMap<String, BTreeMap<(String, u64), Vec<f64>>> = BTreeMap::new();
    let mut split_medians: BTreeMap<String, BTreeMap<(String, u64), Vec<f64>>> = BTreeMap::new();
    let mut distinct_splits: BTreeSet<(String, u64)> = BTreeSet::new();
    let mut any_multi_replicate = false;

    for (group, split_map) in &mut by_group_split {
        let raw_entry = split_raw_values.entry(group.clone()).or_default();
        let med_entry = split_medians.entry(group.clone()).or_default();
        for (split_key, reps) in split_map.iter_mut() {
            reps.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            distinct_splits.insert(split_key.clone());
            if reps.len() > 1 {
                any_multi_replicate = true;
            }
            let vals: Vec<f64> = reps.iter().map(|r| r.2).collect();
            let med = summarize_sample(&vals)?.median;
            raw_entry.insert(split_key.clone(), vals);
            med_entry.insert(split_key.clone(), vec![med]);
        }
    }

    let pairwise =
        compute_pairwise_from_split_maps(&groups, &split_raw_values, metric, higher_is_better)?;

    let split_aggregated_pairwise = if distinct_splits.len() > 1 && any_multi_replicate {
        compute_pairwise_from_split_maps(&groups, &split_medians, metric, higher_is_better)?
    } else {
        Vec::new()
    };

    let friedman = if groups.len() >= 2 && distinct_splits.len() >= 2 {
        let method_names: Vec<String> = groups.iter().map(|g| g.group.clone()).collect();
        let mut blocks = Vec::new();
        for split_key in &distinct_splits {
            let mut row = Vec::with_capacity(method_names.len());
            let mut complete = true;
            for name in &method_names {
                if let Some(med_vec) = split_medians.get(name).and_then(|m| m.get(split_key)) {
                    row.push(med_vec[0]);
                } else {
                    complete = false;
                    break;
                }
            }
            if complete {
                blocks.push(row);
            }
        }
        if blocks.len() >= 2 {
            let result = friedman_test(&blocks, higher_is_better)?;
            let k = method_names.len();
            let mut wins = vec![0usize; k];
            let mut ties = vec![0usize; k];
            let mut losses = vec![0usize; k];
            for row in &blocks {
                let Some(best_val) = (if higher_is_better {
                    row.iter().copied().max_by(f64::total_cmp)
                } else {
                    row.iter().copied().min_by(f64::total_cmp)
                }) else {
                    continue;
                };
                let best_count = row.iter().filter(|&&v| v == best_val).count();
                for (m_idx, &v) in row.iter().enumerate() {
                    if v == best_val {
                        if best_count == 1 {
                            wins[m_idx] += 1;
                        } else {
                            ties[m_idx] += 1;
                        }
                    } else {
                        losses[m_idx] += 1;
                    }
                }
            }
            let method_ranks = method_names
                .iter()
                .enumerate()
                .map(|(m_idx, name)| MethodRankSummary {
                    group: name.clone(),
                    avg_rank: result.avg_ranks[m_idx],
                    wins: wins[m_idx],
                    ties: ties[m_idx],
                    losses: losses[m_idx],
                })
                .collect();
            Some(FriedmanAnalysis {
                result,
                groups: method_names,
                method_ranks,
            })
        } else {
            None
        }
    } else {
        None
    };

    let mut per_dataset = Vec::with_capacity(by_dataset_group.len());
    for (dataset, group_map) in by_dataset_group {
        let mut ds_groups = Vec::with_capacity(group_map.len());
        for (group, values) in group_map {
            ds_groups.push(GroupMetricSummary {
                group,
                metric: metric.to_string(),
                summary: summarize_sample(&values)?,
            });
        }
        per_dataset.push(DatasetMetricAnalysis {
            dataset,
            groups: ds_groups,
        });
    }

    Ok(MetricAnalysis {
        metric: metric.to_string(),
        higher_is_better,
        groups,
        pairwise,
        split_aggregated_pairwise,
        friedman,
        per_dataset,
    })
}

/// Computes descriptive group summaries and paired Wilcoxon + Holm-Bonferroni comparisons for a
/// completed campaign directory and writes `analysis.json` and `analysis.csv` inside
/// `campaign_dir`.
///
/// # Errors
///
/// Returns [`SlimError::Io`] or [`SlimError::Serialization`] if `manifest.json` or output
/// files cannot be read or written, or [`SlimError::InvalidInput`] if statistical calculations
/// fail.
pub fn summarize_campaign(campaign_dir: &Path) -> Result<CampaignAnalysis> {
    summarize_campaign_to_dir_with_metric(campaign_dir, campaign_dir, None)
}

/// Computes descriptive group summaries and paired Wilcoxon + Holm-Bonferroni comparisons for a
/// selected `metric` (or the task default when `metric` is `None`) and writes `analysis.json` and
/// `analysis.csv` inside `campaign_dir`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `metric` is unsupported for the campaign's task or
/// statistical calculations fail, or [`SlimError::Io`] / [`SlimError::Serialization`] on I/O errors.
pub fn summarize_campaign_metric(
    campaign_dir: &Path,
    metric: Option<&str>,
) -> Result<CampaignAnalysis> {
    summarize_campaign_to_dir_with_metric(campaign_dir, campaign_dir, metric)
}

/// Computes descriptive group summaries and paired Wilcoxon + Holm-Bonferroni comparisons from
/// `campaign_dir` and writes `analysis.json` and `analysis.csv` into `out_dir`.
///
/// Works on all [`OutputProfile`](crate::run_config::OutputProfile)s (`Minimal`, `Standard`,
/// `Full`) by reading `manifest.json` (with `attempts.jsonl` overlay if present), filtering to
/// [`AttemptStatus::Completed`] rows with finite primary metrics, and pairing methods by
/// `(dataset, split_seed)` sorted deterministically by `(model_seed, run_id)`.
///
/// # Errors
///
/// Returns [`SlimError::Io`] or [`SlimError::Serialization`] if `manifest.json` or output
/// files cannot be read or written, or [`SlimError::InvalidInput`] if statistical calculations
/// fail.
pub fn summarize_campaign_to_dir(campaign_dir: &Path, out_dir: &Path) -> Result<CampaignAnalysis> {
    summarize_campaign_to_dir_with_metric(campaign_dir, out_dir, None)
}

/// Like [`summarize_campaign_to_dir`], allowing an explicit primary `metric` selection (for
/// example, `"test_r2"` for scale-invariant regression comparisons or `"test_log_loss"` for
/// binary calibration) while populating `secondary_metrics` with the remaining standard test metrics.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `metric` is unsupported for the campaign's task or
/// statistical calculations fail, or [`SlimError::Io`] / [`SlimError::Serialization`] on I/O errors.
pub fn summarize_campaign_to_dir_with_metric(
    campaign_dir: &Path,
    out_dir: &Path,
    metric: Option<&str>,
) -> Result<CampaignAnalysis> {
    let manifest_path = campaign_dir.join("manifest.json");
    let attempts_path = campaign_dir.join("attempts.jsonl");
    let mut manifest: CampaignManifest = load_json(&manifest_path)?;
    let attempts = load_attempts_ledger(&attempts_path)?;
    overlay_attempts_onto_rows(&mut manifest.rows, &attempts, true);

    let (primary_metric, higher_is_better) = resolve_campaign_metric(manifest.task, metric)?;
    let primary = compute_metric_analysis(&manifest, primary_metric, higher_is_better)?;

    let secondary_candidates: &[&str] = match manifest.task {
        TaskKind::Regression => &["test_rmse", "test_r2", "test_mae"],
        TaskKind::BinaryClassification => &[
            "test_balanced_accuracy",
            "test_roc_auc",
            "test_log_loss",
            "test_brier_score",
        ],
    };
    let mut secondary_metrics = Vec::new();
    for &sec_name in secondary_candidates {
        if sec_name == primary_metric {
            continue;
        }
        let (sec_key, sec_higher) = resolve_campaign_metric(manifest.task, Some(sec_name))?;
        let sec_analysis = compute_metric_analysis(&manifest, sec_key, sec_higher)?;
        if !sec_analysis.groups.is_empty() {
            secondary_metrics.push(sec_analysis);
        }
    }

    let analysis = CampaignAnalysis {
        schema_version: CAMPAIGN_ANALYSIS_SCHEMA_VERSION,
        task: manifest.task,
        primary_metric: primary.metric,
        higher_is_better: primary.higher_is_better,
        groups: primary.groups,
        pairwise: primary.pairwise,
        split_aggregated_pairwise: primary.split_aggregated_pairwise,
        friedman: primary.friedman,
        per_dataset: primary.per_dataset,
        secondary_metrics,
    };

    fs::create_dir_all(out_dir)?;
    save_json_atomic(&out_dir.join("analysis.json"), &analysis)?;
    let csv = format_analysis_csv(&analysis.pairwise);
    write_atomic(&out_dir.join("analysis.csv"), csv.as_bytes())?;

    Ok(analysis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run_config::ObjectiveKind;
    use crate::types::SlimVersion;
    use std::sync::atomic::{AtomicU64, Ordering};

    static UNIT_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let seq = UNIT_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "slim_gsgp_campaign_unit_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create unit temp dir");
        dir
    }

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

    #[test]
    fn format_csv_f64_handles_special_exact_and_sig_digits() {
        assert_eq!(format_csv_f64(f64::NAN, Some(6)), "NaN");
        assert_eq!(format_csv_f64(f64::INFINITY, Some(6)), "inf");
        assert_eq!(format_csv_f64(f64::NEG_INFINITY, Some(6)), "-inf");
        assert_eq!(format_csv_f64(0.0, Some(6)), "0");
        assert_eq!(format_csv_f64(-0.0, Some(6)), "0");
        assert_eq!(format_csv_f64(-0.0, None), "0");

        assert_eq!(format_csv_f64(0.4612344, Some(6)), "0.461234");
        assert_eq!(format_csv_f64(0.5, Some(6)), "0.5");
        assert_eq!(format_csv_f64(1.0, Some(6)), "1");
        assert_eq!(format_csv_f64(12.3400, Some(6)), "12.34");
        assert_eq!(format_csv_f64(100_000.0, Some(6)), "100000");
        assert_eq!(format_csv_f64(1_000_000.0, Some(6)), "1e6");
        assert_eq!(format_csv_f64(1.2e-5, Some(6)), "1.2e-5");
        assert_eq!(format_csv_f64(-0.0001234567, Some(6)), "-0.000123457");
        assert_eq!(format_csv_f64(0.9999999, Some(6)), "1");
        assert_eq!(format_csv_f64(5.0, Some(1)), "5");
        assert_eq!(format_csv_f64(50.0, Some(1)), "5e1");
        assert_eq!(format_csv_f64(0.00005, Some(1)), "5e-5");

        let exact = 0.12345678901234568_f64;
        assert_eq!(
            format_csv_f64(exact, None)
                .parse::<f64>()
                .unwrap()
                .to_bits(),
            exact.to_bits()
        );
    }

    #[cfg(feature = "datasets")]
    #[test]
    fn example_tables_match_embedded_benchmarks() {
        use crate::datasets::{load_benchmark, BenchmarkDataset::*};
        for (rel_path, benchmark) in [
            ("data/regression/istanbul.txt", Istanbul),
            (
                "data/regression/resid_build_sale_price.txt",
                ResidBuildSalePrice,
            ),
            ("data/regression/airfoil.txt", Airfoil),
            ("data/regression/bike_sharing_day.txt", BikeSharing),
            ("data/regression/boston.txt", Boston),
            ("data/classification/breast_cancer.txt", BreastCancer),
            ("data/regression/concrete_slump.txt", ConcreteSlump),
            ("data/regression/concrete_strength.txt", ConcreteStrength),
            ("data/regression/diabetes.txt", Diabetes),
            ("data/regression/efficiency_heating.txt", EfficiencyHeating),
            ("data/regression/efficiency_cooling.txt", EfficiencyCooling),
            ("data/regression/forest_fires.txt", ForestFires),
            ("data/regression/parkinson_total_UPDRS.txt", ParkinsonUpdrs),
            ("data/regression/ld50.txt", Ld50),
            ("data/regression/ppb.txt", Ppb),
            ("data/regression/bioavailability.txt", Bioav),
        ] {
            let path = PathBuf::from(rel_path);
            assert_eq!(
                load_dataset(&path).unwrap(),
                load_benchmark(benchmark).unwrap(),
                "file loader mismatch for {rel_path}"
            );
        }
    }

    #[test]
    fn csv_header_autodetection_handles_bom_header_and_headerless() {
        let dir = temp_dir("csv_header");
        let with_hdr = dir.join("hdr.csv");
        let no_hdr = dir.join("no_hdr.csv");
        let bom_no_hdr = dir.join("bom_no_hdr.csv");
        let num_idx_hdr = dir.join("num_idx_hdr.csv");
        let float_seq_data = dir.join("float_seq_data.csv");

        fs::write(&with_hdr, "\u{feff}x0,x1,y\n1.0,2.0,0\n3.0,4.0,1\n").unwrap();
        fs::write(&no_hdr, "\n  1.0, 2.0, 0\n3.0, 4.0, 1\n").unwrap();
        fs::write(&bom_no_hdr, "\u{feff}1.0,2.0,0\n3.0,4.0,1\n").unwrap();
        fs::write(&num_idx_hdr, "0,1,2,4\n10.5,20.5,30.5,40.5\n").unwrap();
        fs::write(&float_seq_data, "0.0,1.0,2.0,3.0\n4.0,5.0,6.0,7.0\n").unwrap();

        assert!(detect_csv_has_header(&with_hdr).unwrap());
        assert!(!detect_csv_has_header(&no_hdr).unwrap());
        assert!(!detect_csv_has_header(&bom_no_hdr).unwrap());
        assert!(detect_csv_has_header(&num_idx_hdr).unwrap());
        assert!(!detect_csv_has_header(&float_seq_data).unwrap());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prepare_or_load_split_supports_stratified_and_random_and_rejects_mismatch() {
        let dir = temp_dir("split");
        let y_bin = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let s1 =
            prepare_or_load_split(&dir, "toy", &y_bin, 0.3, 42, SplitStrategy::Stratified).unwrap();
        let s2 =
            prepare_or_load_split(&dir, "toy", &y_bin, 0.3, 42, SplitStrategy::Stratified).unwrap();
        assert_eq!(s1, s2);
        assert!(dir.join("toy_seed42.json").is_file());

        // Random split uses distinct filename and supports continuous targets.
        let y_reg: Vec<f64> = (0..10).map(|i| (i as f64) * 1.75 - 3.2).collect();
        let r1 =
            prepare_or_load_split(&dir, "toy", &y_reg, 0.3, 42, SplitStrategy::Random).unwrap();
        let r2 =
            prepare_or_load_split(&dir, "toy", &y_reg, 0.3, 42, SplitStrategy::Random).unwrap();
        assert_eq!(r1, r2);
        assert!(dir.join("toy_random_seed42.json").is_file());
        assert_eq!(r1.test_indices.len(), 3);

        // Wrong test_fraction on cached random split must fail verification.
        assert!(
            prepare_or_load_split(&dir, "toy", &y_reg, 0.5, 42, SplitStrategy::Random).is_err()
        );

        // Wrong sample count must fail verification.
        let y_short = vec![0.0, 0.0, 1.0, 1.0];
        assert!(
            prepare_or_load_split(&dir, "toy", &y_short, 0.3, 42, SplitStrategy::Stratified)
                .is_err()
        );

        // Path traversal dataset name must be rejected.
        assert!(prepare_or_load_split(
            &dir,
            "../escape",
            &y_bin,
            0.3,
            42,
            SplitStrategy::Stratified
        )
        .is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn results_csv_column_counts_match_headers_for_populated_and_empty_rows() {
        let reg_key = RunKey {
            dataset: "housing".into(),
            method: MethodKind::Slim,
            variant: Some(SlimVersion::PlusSig2),
            objective: ObjectiveKind::Rmse,
            imbalance_treatment: ImbalanceTreatment::None,
            sigma: None,
            max_depth: Some(15),
            init_depth: 6,
            p_inflate: Some(0.2),
            ms_upper: Some(1.0),
            split_seed: 42,
            model_seed: 123,
        };
        let reg_rows = vec![
            ManifestRow {
                run_id: "r1".into(),
                config_hash: "a".repeat(64),
                execution_params_hash: "b".repeat(64),
                split_hash: "c".repeat(64),
                dataset_sha256: String::new(),
                output_spec: None,
                experiments: vec!["e1".into(), "e2".into()],
                key: reg_key.clone(),
                status: AttemptStatus::Completed,
                latest_attempt: 1,
                artifact_dir: String::new(),
                summary: Some(SummaryMetricsRow {
                    metrics: SummaryTaskMetrics::Regression {
                        train_rmse: 0.5,
                        test_rmse: 0.75,
                        test_mae: 0.6,
                        test_r2: 0.91,
                    },
                    nodes_count: 15,
                    depth: 4,
                    train_secs: 0.12,
                    total_secs: 0.15,
                }),
            },
            ManifestRow {
                run_id: "r2".into(),
                config_hash: "a".repeat(64),
                execution_params_hash: "b".repeat(64),
                split_hash: "c".repeat(64),
                dataset_sha256: String::new(),
                output_spec: None,
                experiments: vec!["e1".into()],
                key: reg_key,
                status: AttemptStatus::Failed,
                latest_attempt: 1,
                artifact_dir: String::new(),
                summary: None,
            },
        ];
        let reg_csv = format_results_csv(TaskKind::Regression, &reg_rows, false);
        let reg_lines: Vec<&str> = reg_csv.lines().collect();
        assert_eq!(reg_lines.len(), 3);
        let reg_cols = reg_lines[0].split(',').count();
        assert_eq!(reg_cols, 21);
        assert_eq!(reg_lines[1].split(',').count(), reg_cols);
        assert_eq!(reg_lines[2].split(',').count(), reg_cols);

        let cls_key = RunKey {
            dataset: "blood".into(),
            method: MethodKind::Slim,
            variant: Some(SlimVersion::PlusSig2),
            objective: ObjectiveKind::BalancedSigmoidRmse,
            imbalance_treatment: ImbalanceTreatment::None,
            sigma: Some(1.0),
            max_depth: Some(10),
            init_depth: 6,
            p_inflate: Some(0.5),
            ms_upper: Some(1.0),
            split_seed: 42,
            model_seed: 456,
        };
        let cls_rows = vec![
            ManifestRow {
                run_id: "c1".into(),
                config_hash: "a".repeat(64),
                execution_params_hash: "b".repeat(64),
                split_hash: "c".repeat(64),
                dataset_sha256: String::new(),
                output_spec: None,
                experiments: vec!["e1".into()],
                key: cls_key.clone(),
                status: AttemptStatus::Completed,
                latest_attempt: 1,
                artifact_dir: "runs/blood/c1".into(),
                summary: Some(SummaryMetricsRow {
                    metrics: SummaryTaskMetrics::BinaryClassification {
                        train_balanced_accuracy: 0.85,
                        test_balanced_accuracy: 0.80,
                        test_accuracy: 0.82,
                        test_roc_auc: 0.88,
                        test_average_precision: 0.79,
                        test_f1: 0.77,
                        test_mcc: 0.62,
                        test_ordinary_rmse: 0.31,
                        test_balanced_rmse: 0.33,
                        test_log_loss: 0.35,
                        test_brier_score: 0.12,
                        single_class: false,
                        train_saturation_share: 0.05,
                    },
                    nodes_count: 23,
                    depth: 6,
                    train_secs: 0.25,
                    total_secs: 0.30,
                }),
            },
            ManifestRow {
                run_id: "c2".into(),
                config_hash: "a".repeat(64),
                execution_params_hash: "b".repeat(64),
                split_hash: "c".repeat(64),
                dataset_sha256: String::new(),
                output_spec: None,
                experiments: vec!["e1".into()],
                key: cls_key,
                status: AttemptStatus::Timeout,
                latest_attempt: 1,
                artifact_dir: "runs/blood/c2".into(),
                summary: None,
            },
        ];
        let cls_csv = format_results_csv(TaskKind::BinaryClassification, &cls_rows, false);
        let cls_lines: Vec<&str> = cls_csv.lines().collect();
        assert_eq!(cls_lines.len(), 3);
        let cls_cols = cls_lines[0].split(',').count();
        assert_eq!(cls_cols, 32);
        assert_eq!(cls_lines[1].split(',').count(), cls_cols);
        assert_eq!(cls_lines[2].split(',').count(), cls_cols);

        for (task, rows, plain) in [
            (TaskKind::Regression, &reg_rows, reg_lines),
            (TaskKind::BinaryClassification, &cls_rows, cls_lines),
        ] {
            let numbered = format_results_csv(task, rows, true);
            let mut lines = numbered.lines();
            assert_eq!(lines.next().unwrap(), format!("{},artifact_dir", plain[0]));
            for (row, line) in rows.iter().zip(&plain[1..]) {
                assert_eq!(
                    lines.next().unwrap(),
                    format!("{line},{}", row.artifact_dir)
                );
            }
            assert!(lines.next().is_none());
        }
    }

    #[test]
    fn per_gen_stride_math_matches_explicit_enumeration() {
        for n_iter in [1usize, 3, 5, 10, 12, 25] {
            for stride in [1usize, 2, 5, 7, 50] {
                let explicit = (0..=n_iter)
                    .filter(|&g| should_record_per_gen(g, n_iter, stride))
                    .count();
                assert_eq!(
                    expected_per_gen_row_count(n_iter, stride),
                    explicit,
                    "mismatch for n_iter={n_iter}, stride={stride}"
                );
            }
        }
    }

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
    fn resolve_worker_binary_handles_slim_campaign_sibling_and_custom_exe() {
        let dir = temp_dir("worker_resolve");
        let exe_suffix = std::env::consts::EXE_SUFFIX;
        let slim_exe = dir.join(format!("slim_campaign{exe_suffix}"));
        let custom_exe = dir.join(format!("my_app{exe_suffix}"));

        // 1. Explicit path always wins.
        assert_eq!(
            resolve_worker_binary_from_exe(Some(&custom_exe), &custom_exe).unwrap(),
            custom_exe
        );

        // 2. When current_exe is slim_campaign, it resolves to itself.
        assert_eq!(
            resolve_worker_binary_from_exe(None, &slim_exe).unwrap(),
            slim_exe
        );

        // 3. Custom exe without sibling slim_campaign fails with InvalidConfig (no fork-bomb).
        let err = resolve_worker_binary_from_exe(None, &custom_exe).unwrap_err();
        assert!(matches!(err, SlimError::InvalidConfig(ref m) if m.contains("slim_campaign")));

        // 4. Custom exe WITH sibling slim_campaign file resolves to the sibling.
        fs::write(&slim_exe, b"stub").unwrap();
        assert_eq!(
            resolve_worker_binary_from_exe(None, &custom_exe).unwrap(),
            slim_exe
        );

        let _ = fs::remove_dir_all(&dir);
    }

    fn unit_empty_grid(id: &str, method: MethodKind) -> crate::run_config::ExperimentGridSpec {
        crate::run_config::ExperimentGridSpec {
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

    #[test]
    fn def_001_per_gen_finite_checks_all_rows_and_non_empty() {
        let finite_row = |generation: usize| PerGenRow {
            generation,
            elite_train_objective: 0.5,
            elite_test_metric_1: 0.6,
            elite_test_metric_2: 0.8,
            elite_nodes: 5,
            elite_depth: 2,
            mean_pop_nodes: 4.5,
            elapsed_secs: 0.01,
        };

        assert_eq!(check_per_gen_finite(false, &[]), None);
        assert_eq!(check_per_gen_finite(true, &[]), Some(false));
        assert_eq!(
            check_per_gen_finite(true, &[finite_row(0), finite_row(1)]),
            Some(true)
        );

        let mut bad_rows = [
            finite_row(0),
            finite_row(0),
            finite_row(0),
            finite_row(0),
            finite_row(0),
        ];
        bad_rows[0].elite_train_objective = f64::NAN;
        bad_rows[1].elite_test_metric_1 = f64::INFINITY;
        bad_rows[2].elite_test_metric_2 = f64::NEG_INFINITY;
        bad_rows[3].mean_pop_nodes = f64::NAN;
        bad_rows[4].elapsed_secs = f64::INFINITY;

        for bad in bad_rows {
            let rows = vec![bad, finite_row(1)];
            let per_gen_finite = check_per_gen_finite(true, &rows);
            assert_eq!(
                per_gen_finite,
                Some(false),
                "expected non-finite intermediate row to fail: {bad:?}"
            );
            let metrics = RegressionMetrics {
                rmse: 0.6,
                mse: 0.36,
                mae: 0.5,
                mae_int: 1.0,
                r2: 0.8,
            };
            let scores = [1.0, 2.0];
            let report = validate_regression_run_metrics(
                &metrics,
                Some(&metrics),
                &scores,
                Some(&scores),
                scores.len(),
                None,
                Some(1),
                Some(1),
                per_gen_finite,
                Some(rows.len()),
                Some(rows.len()),
                false,
            );
            assert!(!report.valid);
            assert!(report
                .failures
                .iter()
                .any(|f| f.contains("per_gen log contains non-finite values")));
        }
    }

    #[test]
    fn def_002_resume_isolates_foreign_campaign_and_rejects_schema_mismatch() {
        use crate::run_config::{
            EvolutionaryDefaults, ExecutionConfig, OutputConfig, OutputProfile,
            PreprocessingConfig, RUN_CONFIG_SCHEMA_VERSION,
        };

        let dir = temp_dir("def_002");
        let data_dir = dir.join("data");
        fs::create_dir_all(&data_dir).unwrap();
        let mut csv = String::from("x0,x1,y\n");
        for i in 0..12 {
            let f0 = i as f64 * 0.5;
            let f1 = (i % 3) as f64;
            let y = 2.0 * f0 - f1 + 1.0;
            csv.push_str(&format!("{f0},{f1},{y}\n"));
        }
        fs::write(data_dir.join("toy.csv"), csv).unwrap();

        let make_cfg = |out_dir: &Path, resume: bool| CampaignConfig {
            schema_version: RUN_CONFIG_SCHEMA_VERSION,
            campaign_name: "target_campaign".into(),
            description: String::new(),
            task: TaskKind::Regression,
            data_dir: data_dir.clone(),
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
            experiments: vec![crate::run_config::ExperimentGridSpec {
                datasets: vec!["toy".into()],
                objectives: vec![ObjectiveKind::Rmse],
                max_depths: vec![Some(4)],
                init_depths: vec![2],
                split_seeds: vec![42],
                ..unit_empty_grid("EXP_REG", MethodKind::Gp)
            }],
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
        let foreign_manifest = CampaignManifest {
            schema_version: CAMPAIGN_SCHEMA_VERSION,
            campaign_name: "other_campaign".into(),
            task: TaskKind::Regression,
            created_unix_ms: 1,
            environment: EnvironmentInfo::collect(1),
            summary: summary.clone(),
            rows: vec![foreign_row.clone()],
        };
        save_manifest_atomic(&out_foreign_name.join("manifest.json"), &foreign_manifest).unwrap();

        let report_a = run_campaign(&cfg_a).unwrap();
        assert_eq!(report_a.configuration_mismatch, 0);
        assert_eq!(report_a.skipped_existing, 0);
        assert_eq!(report_a.completed, 1);
        let saved_a = load_json::<CampaignManifest>(&report_a.manifest_path).unwrap();
        assert_eq!(saved_a.campaign_name, "target_campaign");
        assert_eq!(saved_a.rows.len(), 1);
        assert_ne!(saved_a.rows[0].config_hash, "0".repeat(64));

        // 2. Same campaign_name but mismatched task must also be ignored.
        let out_foreign_task = dir.join("out_foreign_task");
        fs::create_dir_all(&out_foreign_task).unwrap();
        let cfg_b = make_cfg(&out_foreign_task, true);
        let foreign_task_manifest = CampaignManifest {
            schema_version: CAMPAIGN_SCHEMA_VERSION,
            campaign_name: "target_campaign".into(),
            task: TaskKind::BinaryClassification,
            created_unix_ms: 1,
            environment: EnvironmentInfo::collect(1),
            summary: summary.clone(),
            rows: vec![foreign_row],
        };
        save_manifest_atomic(
            &out_foreign_task.join("manifest.json"),
            &foreign_task_manifest,
        )
        .unwrap();

        let report_b = run_campaign(&cfg_b).unwrap();
        assert_eq!(report_b.configuration_mismatch, 0);
        assert_eq!(report_b.skipped_existing, 0);
        assert_eq!(report_b.completed, 1);

        // 3. Matching campaign_name + task with incompatible schema_version must return InvalidConfig.
        let out_bad_schema = dir.join("out_bad_schema");
        fs::create_dir_all(&out_bad_schema).unwrap();
        let bad_schema_manifest = CampaignManifest {
            schema_version: CAMPAIGN_SCHEMA_VERSION + 998,
            campaign_name: "target_campaign".into(),
            task: TaskKind::Regression,
            created_unix_ms: 1,
            environment: EnvironmentInfo::collect(1),
            summary,
            rows: Vec::new(),
        };
        save_manifest_atomic(&out_bad_schema.join("manifest.json"), &bad_schema_manifest).unwrap();

        let err_resume = run_campaign(&make_cfg(&out_bad_schema, true)).unwrap_err();
        assert!(matches!(err_resume, SlimError::InvalidConfig(_)));

        let slice_filter = RunFilter {
            experiments: vec!["EXP_REG".into()],
            ..RunFilter::default()
        };
        let err_slice = run_campaign_filtered(
            &make_cfg(&out_bad_schema, false),
            &slice_filter,
            &CampaignRunnerOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(err_slice, SlimError::InvalidConfig(_)));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn def_003_filtered_slice_preserves_canonical_stratified_split() {
        use crate::run_config::{
            EvolutionaryDefaults, ExecutionConfig, OutputConfig, OutputProfile,
            PreprocessingConfig, ThresholdStrategy, RUN_CONFIG_SCHEMA_VERSION,
        };

        let dir = temp_dir("def_003");
        let data_dir = dir.join("data");
        fs::create_dir_all(&data_dir).unwrap();

        // Minority class is 0 (6 samples with label 0, 14 samples with label 1), so
        // encode_minority_as_one = true flips 0 <-> 1 while false leaves labels as-is.
        let mut csv = String::from("f0,f1,target\n");
        for i in 0..20usize {
            let f0 = (i as f64) * 0.25;
            let f1 = ((i % 5) as f64) - 2.0;
            let y = usize::from(i >= 6);
            csv.push_str(&format!("{f0},{f1},{y}\n"));
        }
        fs::write(data_dir.join("bin_minor0.csv"), csv).unwrap();

        let make_cfg = |out_dir: &Path| CampaignConfig {
            schema_version: RUN_CONFIG_SCHEMA_VERSION,
            campaign_name: "split_slice_equiv".into(),
            description: String::new(),
            task: TaskKind::BinaryClassification,
            data_dir: data_dir.clone(),
            output_dir: out_dir.to_path_buf(),
            splits_dir: None,
            split_strategy: None,
            preprocessing: PreprocessingConfig {
                scale_features: false,
                scale_targets: false,
                encode_minority_as_one: true,
                imbalance_treatment: ImbalanceTreatment::None,
                smote_k_neighbors: 5,
                threshold_strategy: ThresholdStrategy::FixedZeroFive,
            },
            execution: ExecutionConfig {
                mode: ExecutionMode::Threads,
                workers: 1,
                worker_timeout_secs: None,
                resume: false,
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
            experiments: vec![
                crate::run_config::ExperimentGridSpec {
                    datasets: vec!["bin_minor0".into()],
                    objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
                    sigmas: vec![1.0],
                    max_depths: vec![Some(4)],
                    init_depths: vec![2],
                    split_seeds: vec![42],
                    ..unit_empty_grid("EXP_A_FLIP", MethodKind::Gp)
                },
                crate::run_config::ExperimentGridSpec {
                    datasets: vec!["bin_minor0".into()],
                    objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
                    sigmas: vec![1.0],
                    max_depths: vec![Some(5)],
                    init_depths: vec![2],
                    split_seeds: vec![42],
                    preprocessing_override: Some(PreprocessingConfig {
                        scale_features: false,
                        scale_targets: false,
                        encode_minority_as_one: false,
                        imbalance_treatment: ImbalanceTreatment::None,
                        smote_k_neighbors: 5,
                        threshold_strategy: ThresholdStrategy::FixedZeroFive,
                    }),
                    ..unit_empty_grid("EXP_B_NOFLIP", MethodKind::Gp)
                },
            ],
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

    #[test]
    fn def_004_header_detection_treats_non_finite_float_names_as_headers() {
        let dir = temp_dir("def_004");
        let csv_path = dir.join("nan_inf.csv");
        let ws_path = dir.join("neg_inf_ws.txt");
        let mixed_path = dir.join("mixed.csv");

        fs::write(&csv_path, "nan,inf\n1.0,2.0\n3.0,4.0\n").unwrap();
        fs::write(&ws_path, "-inf infinity\n1.0 2.0\n3.0 4.0\n").unwrap();
        fs::write(&mixed_path, "NaN,-inf,1.0\n0.5,1.5,2.5\n").unwrap();

        assert!(detect_csv_has_header(&csv_path).unwrap());
        assert!(detect_csv_has_header(&ws_path).unwrap());
        assert!(detect_csv_has_header(&mixed_path).unwrap());

        let ds_csv = load_dataset(&csv_path).unwrap();
        assert_eq!(ds_csv.x.n_rows(), 2);
        assert_eq!(ds_csv.x.n_cols(), 1);
        assert_eq!(ds_csv.y, vec![2.0, 4.0]);

        let ds_ws = load_dataset(&ws_path).unwrap();
        assert_eq!(ds_ws.x.n_rows(), 2);
        assert_eq!(ds_ws.x.n_cols(), 1);
        assert_eq!(ds_ws.y, vec![2.0, 4.0]);

        let ds_mixed = load_dataset(&mixed_path).unwrap();
        assert_eq!(ds_mixed.x.n_rows(), 1);
        assert_eq!(ds_mixed.x.n_cols(), 2);
        assert_eq!(ds_mixed.y, vec![2.5]);

        let _ = fs::remove_dir_all(&dir);
    }
}
