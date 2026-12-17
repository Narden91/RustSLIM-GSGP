//! Evolutionary algorithms: Standard GP, Standard GSGP, and SLIM-GSGP.

pub(crate) mod common;
/// Standard Genetic Programming (GP).
pub mod gp;
/// Standard Geometric Semantic Genetic Programming (GSGP).
pub mod gsgp;
/// Semantic Learning algorithm based on Inflate and deflate Mutation (SLIM-GSGP).
pub mod slim;
