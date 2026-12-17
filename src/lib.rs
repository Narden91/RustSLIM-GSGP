//! **RustSlimGSGP** (`slim_gsgp`) — Rust implementation of Standard GP, Standard GSGP,
//! and SLIM-GSGP (Semantic Learning algorithm based on Inflate and deflate Mutation).
//!
//! # Quick Start
//!
//! ```rust
//! use slim_gsgp::{
//!     fitness::rmse,
//!     slim, Matrix, SlimConfig, SlimVersion,
//! };
//!
//! let x_train = Matrix::from_rows(&[
//!     vec![1.0, 2.0],
//!     vec![2.0, 1.0],
//!     vec![3.0, 4.0],
//!     vec![4.0, 3.0],
//! ])?;
//! let y_train = vec![3.0, 3.0, 7.0, 7.0];
//!
//! let config = SlimConfig {
//!     slim_version: SlimVersion::PlusSig2,
//!     pop_size: 16,
//!     n_iter: 10,
//!     seed: 42,
//!     ..SlimConfig::default()
//! };
//!
//! let elite = slim(&x_train, &y_train, None, None, &config)?;
//! let preds = elite.predict(&x_train)?;
//! assert!(rmse(&y_train, &preds).is_finite());
//! # Ok::<(), slim_gsgp::SlimError>(())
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
//! # Features
//!
//! - `datasets` (enabled by default): bundles 16 regression and binary classification benchmarks
//!   under [`datasets`]. Disable with `default-features = false` to omit bundled data.

/// Evolutionary algorithms: Standard GP, Standard GSGP, and SLIM-GSGP.
pub mod algorithms;
/// Delimited numeric dataset parsing and bundled regression benchmarks.
pub mod datasets;
/// Population structural and semantic diversity metrics.
pub mod diversity;
/// Structured experiment bundle saving for metrics, models, explanations, and STNs.
pub mod experiment;
/// Human-readable formulas, hierarchical trees, and per-block ablation for SLIM and GP.
pub mod explain;
/// Scalar regression fitness metrics and residual helpers.
pub mod fitness;
pub(crate) mod fs_io;
/// Protected arithmetic operators, clamping, and logistic activation.
pub mod functions;
/// CSV experiment logging, settings records, and verbose progress reporting.
pub mod logger;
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

pub use algorithms::{gp, gsgp, slim};

pub use experiment::{
    ArtifactIndex, DatasetSummary, ExperimentDir, ExperimentManifest, MetricsSummary, RunMetricRow,
    SavedModelPaths, SavedStnPaths, EXPERIMENT_SCHEMA_VERSION,
};
pub use explain::{
    explain_slim, explain_slim_on_data, format_slim_formula, format_slim_latex, format_slim_tree,
    to_slim_dot, FormatOptions, SimplifyMode, SlimExplanation,
};
pub use fitness::{evaluate_fitness, mae, mae_int, mse, r2_score, rmse, signed_errors};
pub use gp::{gp, GpConfig, GpIndividual, GpPopulation};
pub use gsgp::{gsgp, GsgpConfig, GsgpMutator, GsgpNode, GsgpStructure, GsgpTree};
pub use slim::{
    slim, slim_with_observer, SlimBlock, SlimConfig, SlimGenerationSnapshot, SlimIndividual,
    SlimPopulation,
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
pub use utils::train_test_split;
