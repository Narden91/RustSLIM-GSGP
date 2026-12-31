//! SLIM-GSGP (Semantic Learning algorithm based on Inflate and deflate Mutation).

mod block;
mod config;
mod engine;
mod f32_engine;
mod individual;
mod population;

pub(crate) use block::accumulate_slice_in_place;
pub use block::{aggregate_slim_semantics, one_tree_delta, two_trees_delta, SlimBlock};
pub use config::{SlimConfig, SlimStepStrategy};
pub use engine::{
    slim, slim_block_limit, slim_with_observer, slim_with_observer_and_stats, slim_with_stats,
    slim_with_validation_and_observer_and_stats, SlimGenerationSnapshot,
};
pub use individual::SlimIndividual;
pub use population::SlimPopulation;
