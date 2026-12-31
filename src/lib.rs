//! Symbolic regression and binary classification with genetic programming (GP), geometric
//! semantic genetic programming (GSGP), and SLIM-GSGP.
//!
//! # Fit a model in Rust
//!
//! [`slim()`] takes a [`Matrix`] with one row per sample and a target per row.
//! Pass both validation arguments as `None` to train without a validation set.
//! Use the same feature order for prediction. This example needs no dataset files.
//!
//! ```rust
//! use slim_gsgp::{slim, Matrix, SlimConfig};
//!
//! fn main() -> slim_gsgp::Result<()> {
//!     let x = Matrix::from_rows(&[
//!         vec![1.0, 2.0],
//!         vec![2.0, 1.0],
//!         vec![3.0, 4.0],
//!         vec![4.0, 3.0],
//!     ])?;
//!     let y = [3.0, 3.0, 7.0, 7.0];
//!     let config = SlimConfig {
//!         seed: 42,
//!         pop_size: 16,
//!         n_iter: 10,
//!         ..SlimConfig::default()
//!     };
//!
//!     let model = slim(&x, &y, None, None, &config)?;
//!     let new_rows = Matrix::from_rows(&[vec![2.0, 4.0]])?;
//!     let predictions = model.predict(&new_rows)?;
//!     assert_eq!(predictions.len(), 1);
//!     assert!(predictions[0].is_finite());
//!     println!("Prediction = {}", predictions[0]);
//!     Ok(())
//! }
//! ```
//!
//! # Explainability and Genotype STN
//!
//! ```rust
//! use slim_gsgp::{
//!     explain_slim_on_data, format_slim_tree, slim_with_trajectory, FitnessKind, FitnessMetric,
//!     FormatOptions, LocationMode, Matrix, SlimConfig, StnBuilder,
//! };
//!
//! let x = Matrix::from_rows(&[
//!     vec![1.0, 2.0],
//!     vec![2.0, 1.0],
//!     vec![3.0, 4.0],
//!     vec![4.0, 3.0],
//! ])?;
//! let y = vec![3.0, 3.0, 7.0, 7.0];
//! let cfg = SlimConfig { pop_size: 16, n_iter: 10, seed: 74, ..SlimConfig::default() };
//!
//! let (elite, traj) = slim_with_trajectory(&x, &y, None, None, &cfg, "SLIM+SIG2", "seed74")?;
//! let opts = FormatOptions { feature_names: Some(&["a", "b"]), ..FormatOptions::default() };
//! assert!(!format_slim_tree(&elite, &opts)?.is_empty());
//!
//! let report = explain_slim_on_data(&elite, &x, &y, &FitnessMetric::Builtin(FitnessKind::Rmse), true, &opts)?;
//! assert!(report.full_fitness.unwrap_or(f64::NAN).is_finite());
//!
//! let mut builder = StnBuilder::new(LocationMode::Genotype);
//! builder.add_trajectory(&traj)?;
//! let stn = builder.build()?;
//! assert!(stn.metrics.n_nodes >= 1);
//! # Ok::<(), slim_gsgp::SlimError>(())
//! ```
//!
//! # Statistical Analysis, Calibration, and Search Extensions
//!
//! `slim_gsgp` includes zero-dependency descriptive and inferential statistics ([`stats`]:
//! [`summarize_sample`], [`wilcoxon_signed_rank`], [`holm_bonferroni`], and the tie-corrected
//! Friedman / Iman-Davenport test [`friedman_test`]), binary cross-entropy and Brier objectives
//! ([`log_loss`], [`balanced_log_loss`], [`log_loss_scores`], [`brier_score_scores`]),
//! maximum-margin Youden thresholding ([`optimal_threshold_youden`], [`ThresholdStrategy::Youden`]),
//! leakage-free target scaling ([`TargetScaler`]) and validation early stopping
//! ([`EarlyStoppingConfig`]), dimension-invariant Grow sampling and continuous ERCs
//! ([`TreeGrowOptions`]), fitted SLIM step sizing and block replacement ([`SlimStepStrategy`]),
//! and GP covariant parsimony with Gaussian constant mutation.
//!
//! ```rust
//! use slim_gsgp::{
//!     brier_score_scores, friedman_test, log_loss_scores, optimal_threshold_youden,
//!     summarize_sample, wilcoxon_signed_rank,
//! };
//!
//! let summary = summarize_sample(&[1.2, 1.5, 1.3, 1.6])?;
//! assert_eq!(summary.n, 4);
//! assert!(summary.ci95_low < summary.mean && summary.mean < summary.ci95_high);
//!
//! let w = wilcoxon_signed_rank(&[1.0, 2.0, 3.0, 4.0], &[1.5, 2.5, 3.5, 4.5])?;
//! assert_eq!(w.n_nonzero, 4);
//!
//! let fr = friedman_test(&[vec![1.0, 2.0, 3.0], vec![1.1, 2.1, 2.9]], false)?;
//! assert_eq!(fr.n_blocks, 2);
//! assert_eq!(fr.n_methods, 3);
//!
//! let y = [0.0, 0.0, 1.0, 1.0];
//! let scores = [-2.0, -0.5, 0.8, 2.5];
//! assert!(log_loss_scores(&y, &scores, 1.0)?.is_finite());
//! assert!(brier_score_scores(&y, &scores, 1.0)?.is_finite());
//! let thr = optimal_threshold_youden(&y, &scores, 1.0)?;
//! assert!((0.0..=1.0).contains(&thr));
//! # Ok::<(), slim_gsgp::SlimError>(())
//! ```
//!
//! # Config-Driven Runs
//!
//! Load and execute a single-run or multi-experiment JSON config file (see `configs/` and
//! `docs/configuration.md`):
//!
//! ```rust,no_run
//! use slim_gsgp::{run_from_config_file, Result};
//!
//! fn main() -> Result<()> {
//!     let output = run_from_config_file("configs/regression_slim.json")?;
//!     println!("{output:?}");
//!     Ok(())
//! }
//! ```
//!
//! # Features
//!
//! - `datasets` (enabled by default): bundles 16 regression and binary classification benchmarks
//!   under [`datasets`]. Disable with `default-features = false` to omit bundled data.

/// Evolutionary algorithms: Standard GP, Standard GSGP, and SLIM-GSGP.
pub mod algorithms;
pub mod campaign;
/// Splits, preprocessing, binary and regression metrics, SHA-256 hashing, and run checks.
pub mod classification;
/// Delimited numeric dataset parsing and bundled regression and classification benchmarks.
pub mod datasets;
/// Population structural and semantic diversity metrics.
pub mod diversity;
/// Structured experiment bundle saving for metrics, models, explanations, and STNs.
pub mod experiment;
/// Human-readable formulas, hierarchical trees, and per-block ablation for SLIM and GP.
pub mod explain;
/// Regression and binary classification fitness metrics and residual helpers.
pub mod fitness;
pub(crate) mod fs_io;
/// Protected arithmetic operators, clamping, and logistic activation.
pub mod functions;
/// CSV experiment logging, settings records, and verbose progress reporting.
pub mod logger;
pub mod run_config;
/// Tournament selection and `NaN`-safe elitist ranking.
pub mod selection;
/// Pure-Rust descriptive and inferential statistics for experiment and campaign analysis.
pub mod stats;
/// Genotype and Phenotype Search Trajectory Networks (STN) for SLIM-GSGP.
pub mod stn;
/// Expression trees, initialization strategies, genetic operators, and serialization.
pub mod tree;
/// Core domain types, matrices, datasets, configuration enums, and errors.
pub mod types;
/// Input validation, train/test splitting, sampling, and thread-pool utilities.
pub mod utils;

pub use algorithms::{
    estimate_gp_memory, estimate_gsgp_memory, estimate_slim_memory, gp, gsgp, slim,
    split_train_validation, validate_early_stopping, EarlyStoppingConfig, GenerationStats,
    MemoryBreakdown, RunStats, StopReason,
};

pub use campaign::{
    execute_single_run, run_campaign, run_campaign_filtered, run_from_config_file,
    run_from_config_str, summarize_campaign, summarize_campaign_metric, summarize_campaign_to_dir,
    summarize_campaign_to_dir_with_metric, CampaignAnalysis, CampaignReport, ConfigRunOutput,
    DatasetMetricAnalysis, FriedmanAnalysis, MethodRankSummary, MetricAnalysis, RunResult,
    CAMPAIGN_ANALYSIS_SCHEMA_VERSION,
};
pub use classification::{
    brier_score_scores, evaluate_binary_classification_at_threshold, log_loss_scores,
    optimal_threshold_youden, StandardScaler, TargetScaler,
};
pub use experiment::{
    ArtifactIndex, DatasetSummary, ExperimentDir, ExperimentManifest, MetricsSummary, RunMetricRow,
    SavedModelPaths, SavedStnPaths, EXPERIMENT_SCHEMA_VERSION,
};
pub use explain::{
    explain_gp, explain_gp_on_data, explain_slim, explain_slim_on_data, format_gp_formula,
    format_gp_latex, format_gp_tree, format_slim_formula, format_slim_latex, format_slim_tree,
    to_gp_dot, to_slim_dot, FormatOptions, GpComplexity, GpDataExplanation, GpExplanation,
    GpFeatureUsage, SimplifyMode, SlimExplanation,
};
pub use fitness::{
    balanced_log_loss, balanced_sigmoid_rmse, evaluate_fitness, log_loss, mae, mae_int, mse,
    r2_score, rmse, sigmoid_rmse, signed_errors,
};
pub use gp::{
    gp, gp_with_observer, gp_with_observer_and_stats, gp_with_stats,
    gp_with_validation_and_observer_and_stats, GpConfig, GpGenerationSnapshot, GpIndividual,
    GpPopulation,
};
pub use gsgp::{
    gsgp, gsgp_with_observer, gsgp_with_observer_and_stats, gsgp_with_stats,
    gsgp_with_validation_and_observer_and_stats, GsgpConfig, GsgpGenerationSnapshot, GsgpMutator,
    GsgpNode, GsgpStructure, GsgpTree,
};
pub use run_config::{
    AlgorithmConfig, CampaignConfig, ConfigDocument, ExecutionConfig, ExecutionMode,
    ImbalanceTreatment, MethodKind, ObjectiveKind, OutputConfig, OutputProfile,
    PreprocessingConfig, RunFilter, SingleRunConfig, SplitStrategy, TaskKind, ThresholdStrategy,
};
pub use slim::{
    slim, slim_with_observer, slim_with_observer_and_stats, slim_with_stats,
    slim_with_validation_and_observer_and_stats, SlimBlock, SlimConfig, SlimGenerationSnapshot,
    SlimIndividual, SlimPopulation, SlimStepStrategy,
};
pub use stats::{
    friedman_test, holm_bonferroni, summarize_sample, wilcoxon_signed_rank, FriedmanResult,
    GroupMetricSummary, PairwiseComparison, SampleSummary, WilcoxonResult,
};
pub use stn::{
    slim_with_trajectory, LocationMode, RunTrajectory, StnBuilder, StnGraph, StnMetrics,
    TransitionKind,
};
pub use tree::{ExprNode, TreeGrowOptions, TreeSpec};
pub use types::{
    default_constants, CustomFitnessFn, Dataset, FitnessKind, FitnessMetric, FunctionOp,
    InitializerKind, LogLevel, Matrix, Precision, Result, SlimError, SlimOperator, SlimVersion,
    CLAMP_MAX, CLAMP_MIN,
};
pub use utils::{train_test_split, validate_binary_labels, validate_fitness_targets};
