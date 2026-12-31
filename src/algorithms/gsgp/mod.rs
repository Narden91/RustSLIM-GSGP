//! Standard Geometric Semantic Genetic Programming (GSGP).

mod config;
mod engine;
mod f32_engine;
mod operators;
mod tree;

pub use config::{GsgpConfig, GsgpMutator};
pub use engine::{gsgp, gsgp_run, GsgpGenerationSnapshot};
pub use tree::{GsgpNode, GsgpStructure, GsgpTree};
