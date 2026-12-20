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
    GenerationStats, MemoryBreakdown, RunStats,
};

pub use campaign::{
    execute_single_run, run_campaign, run_campaign_filtered, run_from_config_file,
    run_from_config_str, CampaignReport, ConfigRunOutput, RunResult,
};
pub use experiment::{
    ArtifactIndex, DatasetSummary, ExperimentDir, ExperimentManifest, MetricsSummary, RunMetricRow,
    SavedModelPaths, SavedStnPaths, EXPERIMENT_SCHEMA_VERSION,
};
pub use explain::{
    explain_slim, explain_slim_on_data, format_slim_formula, format_slim_latex, format_slim_tree,
    to_slim_dot, FormatOptions, SimplifyMode, SlimExplanation,
};
pub use fitness::{
    balanced_sigmoid_rmse, evaluate_fitness, mae, mae_int, mse, r2_score, rmse, sigmoid_rmse,
    signed_errors,
};
pub use gp::{
    gp, gp_with_observer, gp_with_observer_and_stats, gp_with_stats, GpConfig,
    GpGenerationSnapshot, GpIndividual, GpPopulation,
};
pub use gsgp::{
    gsgp, gsgp_with_observer, gsgp_with_observer_and_stats, gsgp_with_stats, GsgpConfig,
    GsgpGenerationSnapshot, GsgpMutator, GsgpNode, GsgpStructure, GsgpTree,
};
pub use run_config::{
    AlgorithmConfig, CampaignConfig, ConfigDocument, ExecutionConfig, ExecutionMode,
    ImbalanceTreatment, MethodKind, ObjectiveKind, OutputConfig, OutputProfile,
    PreprocessingConfig, RunFilter, SingleRunConfig, SplitStrategy, TaskKind,
};
pub use slim::{
    slim, slim_with_observer, slim_with_observer_and_stats, slim_with_stats, SlimBlock, SlimConfig,
    SlimGenerationSnapshot, SlimIndividual, SlimPopulation,
};
pub use stn::{
    slim_with_trajectory, LocationMode, RunTrajectory, StnBuilder, StnGraph, StnMetrics,
    TransitionKind,
};
pub use tree::{ExprNode, TreeSpec};
pub use types::{
    default_constants, CustomFitnessFn, Dataset, FitnessKind, FitnessMetric, FunctionOp,
    InitializerKind, LogLevel, Matrix, Result, SlimError, SlimOperator, SlimVersion, CLAMP_MAX,
    CLAMP_MIN,
};
pub use utils::{train_test_split, validate_binary_labels, validate_fitness_targets};
