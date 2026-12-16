//! SLIM-GSGP (Semantic Learning algorithm based on Inflate and deflate Mutation).

mod block;
mod config;
mod engine;
mod individual;
mod population;

pub use block::{aggregate_slim_semantics, one_tree_delta, two_trees_delta, SlimBlock};
pub use config::SlimConfig;
pub use engine::slim;
pub use individual::SlimIndividual;
pub use population::SlimPopulation;
