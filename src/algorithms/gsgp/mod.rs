//! Standard Geometric Semantic Genetic Programming (GSGP).

mod config;
mod engine;
mod f32_engine;
mod operators;
mod tree;

pub use config::{GsgpConfig, GsgpMutator};
pub use engine::{
    gsgp, gsgp_with_observer, gsgp_with_observer_and_stats, gsgp_with_stats,
    gsgp_with_validation_and_observer_and_stats, GsgpGenerationSnapshot,
};
pub use operators::{
    geometric_crossover_semantics, product_one_tree_mutation_semantics,
    product_two_trees_mutation_semantics, standard_geometric_mutation_semantics,
    standard_one_tree_mutation_semantics,
};
pub use tree::{GsgpNode, GsgpStructure, GsgpTree};
