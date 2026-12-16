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

pub mod algorithms;
pub mod datasets;
pub mod diversity;
pub mod fitness;
pub mod functions;
pub mod logger;
pub mod selection;
pub mod tree;
pub mod types;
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
