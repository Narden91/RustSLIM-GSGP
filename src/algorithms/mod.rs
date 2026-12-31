//! Evolutionary algorithms: Standard GP, Standard GSGP, and SLIM-GSGP.

pub(crate) mod common;
pub(crate) mod memory;

pub use common::{
    split_train_validation, validate_early_stopping, EarlyStoppingConfig, GenerationObserver,
    GenerationSnapshot, GenerationStats, RunOptions, RunOutcome, RunStats, StopReason,
};
pub use memory::{estimate_gp_memory, estimate_gsgp_memory, estimate_slim_memory, MemoryBreakdown};

/// Standard Genetic Programming (GP).
pub mod gp;
/// Standard Geometric Semantic Genetic Programming (GSGP).
pub mod gsgp;
/// Semantic Learning algorithm based on Inflate and deflate Mutation (SLIM-GSGP).
pub mod slim;
