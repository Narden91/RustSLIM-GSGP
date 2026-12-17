//! Genotype and Phenotype Search Trajectory Networks (STN) for SLIM-GSGP.
//!
//! Records run-length compressed elite trajectories during [`slim_with_trajectory`] without
//! perturbing SLIM evolution, then merges single- or multi-seed runs into deterministic
//! directed graphs ([`StnGraph`]) with Ochoa et al. (2021) network metrics and JSON/DOT export.
//!
//! Three canonical location abstractions are supported via [`LocationMode`]:
//! - [`LocationMode::Genotype`]: exact `(version, blocks)` canonical encoding.
//! - [`LocationMode::Phenotype`]: variant-agnostic rounded clamped training semantics
//!   following Hu, Ochoa & Banzhaf (2023) to support cross-variant merging.
//! - [`LocationMode::Structural`]: variant-tagged block/depth/feature/operator skeleton.

pub(crate) mod export;
mod graph;
mod location;
mod trajectory;

pub use graph::{
    NodeRole, RunStnSummary, StnBuilder, StnEdge, StnGraph, StnMetrics, StnNode, TransitionCounts,
    TransitionFractions,
};
pub use location::{classify_transition, LocationMode};
pub use trajectory::{
    slim_with_trajectory, EdgeDirection, RunTrajectory, TrajectoryEvent, TransitionKind,
};
