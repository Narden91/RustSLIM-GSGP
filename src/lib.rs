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
//! # Intentional Differences from Python `slim_gsgp`
//!
//! - Uses `f64` internally (Python `slim_gsgp` casts loaded tensors to PyTorch `float32`).
//! - Clamps binary node outputs uniformly to `[-1e12, 1e12]` across GP, GSGP, and SLIM
//!   (harmonizing Python `GSGP/representations/tree_utils.py`'s `1e13` upper-bound typo).
//! - Fixes `InitializerKind::Full` to generate `pop_size` trees (Python's `range(2, pop_size + 1)`
//!   generated `pop_size - 1`).
//! - Fixes `GsgpTree::predict` for 1-tree mutators so `predict` matches training semantics
//!   without erroneously applying sigmoid.
//! - Computes `niche_entropy` on true tree node counts with a closed final bin `[lo, max]`.
//! - Selects crossover subtrees uniformly over non-root positions (no structural-equality aliasing)
//!   and caps GP depth-limit retries so tight `max_depth` configurations cannot loop forever.
//! - Clamps SLIM aggregated semantics to `[-1e12, 1e12]` before computing population diversity
//!   so multiplicative overflows do not yield `NaN` pairwise distances.
//! - Uses portable JSON (`serde_json`) for `save_to_file`/`load_from_file` instead of Python `dill`,
//!   and only writes CSV logs when `log_path` is explicitly provided (`Some(...)`).
//! - Returns `1.0` from [`fitness::r2_score`] when both `y_true` and `y_pred` are identically
//!   constant (preventing `-inf > NaN` selection inversions), and rejects non-finite `X`/`y`
//!   values during [`utils::validate_common_inputs`].

/// Evolutionary algorithms: Standard GP, Standard GSGP, and SLIM-GSGP.
pub mod algorithms;
/// Delimited numeric dataset parsing and bundled regression benchmarks.
pub mod datasets;
/// Population structural and semantic diversity metrics.
pub mod diversity;
/// Scalar regression fitness metrics and residual helpers.
pub mod fitness;
pub(crate) mod fs_io;
/// Protected arithmetic operators, clamping, and logistic activation.
pub mod functions;
/// CSV experiment logging, settings records, and verbose progress reporting.
pub mod logger;
/// Tournament selection and `NaN`-safe elitist ranking.
pub mod selection;
/// Expression trees, initialization strategies, genetic operators, and serialization.
pub mod tree;
/// Core domain types, matrices, datasets, configuration enums, and errors.
pub mod types;
/// Input validation, train/test splitting, sampling, and thread-pool utilities.
pub mod utils;

pub use algorithms::{gp, gsgp, slim};

pub use fitness::{evaluate_fitness, mae, mae_int, mse, r2_score, rmse, signed_errors};
pub use gp::{gp, GpConfig, GpIndividual, GpPopulation};
pub use gsgp::{gsgp, GsgpConfig, GsgpMutator, GsgpNode, GsgpStructure, GsgpTree};
pub use slim::{slim, SlimBlock, SlimConfig, SlimIndividual, SlimPopulation};
pub use tree::{ExprNode, TreeSpec};
pub use types::{
    default_constants, CustomFitnessFn, Dataset, FitnessKind, FitnessMetric, FunctionOp,
    InitializerKind, LogLevel, Matrix, Result, SlimError, SlimOperator, SlimVersion, CLAMP_MAX,
    CLAMP_MIN,
};
pub use utils::train_test_split;
