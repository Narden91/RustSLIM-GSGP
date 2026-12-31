//! Run-length compressed SLIM-GSGP elite trajectory recording.

use super::location::blocks_exact_eq;
use crate::algorithms::common::RunOptions;
use crate::algorithms::slim::{
    slim_run, SlimBlock, SlimConfig, SlimGenerationSnapshot, SlimIndividual,
};
use crate::types::{Matrix, Result, SlimError, SlimVersion};
use serde::{Deserialize, Serialize};
use std::ops::ControlFlow;
use std::sync::Arc;

/// Structural transition between two consecutive elite states in a SLIM-GSGP run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TransitionKind {
    /// Exact append of one delta block to the previous block chain.
    Inflate,
    /// Exact removal of one delta block (`index >= 1`) while keeping the base tree unchanged.
    Deflate,
    /// Same base tree (block 0), but the delta chain changed by neither single inflate nor single deflate.
    BranchSwitch,
    /// Base tree (block 0) changed to a different lineage.
    BaseChange,
}

/// Fitness change direction along a directed STN transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EdgeDirection {
    /// Target fitness strictly improved relative to source fitness.
    Improving,
    /// Target fitness matched source fitness (or either fitness was non-finite).
    Neutral,
    /// Target fitness worsened relative to source fitness.
    Worsening,
}

/// Single run-length compressed elite state observed along a SLIM-GSGP trajectory.
///
/// Consecutive generations whose elite shares the exact same block chain are collapsed
/// into a single `TrajectoryEvent` by incrementing [`hold_len`](Self::hold_len).
#[derive(Debug, Clone)]
pub struct TrajectoryEvent {
    /// First generation index (`0..=n_iter`) at which this elite state was observed.
    pub first_gen: usize,
    /// Number of consecutive generations the run stayed at this exact block chain (`>= 1`).
    pub hold_len: usize,
    /// Ordered structural blocks (`[Base, Delta, ...]`) of the elite individual.
    pub blocks: Vec<Arc<SlimBlock>>,
    /// Number of blocks in the elite individual (`blocks.len()`).
    pub size: usize,
    /// Total node count across all blocks plus aggregation nodes.
    pub nodes_count: usize,
    /// Effective tree depth accounting for nested block aggregation.
    pub depth: usize,
    /// Training fitness score of this elite state.
    pub train_fitness: f64,
    /// Test fitness score of this elite state, if test evaluation was active.
    pub test_fitness: Option<f64>,
    /// Aggregated, clamped training semantics cached for phenotype STN encoding.
    pub train_semantics: Option<Vec<f64>>,
}

/// Compressed sequence of elite change events recorded from one SLIM-GSGP run.
#[derive(Debug, Clone)]
pub struct RunTrajectory {
    /// Human-readable run identifier (for example, `"SLIM+SIG2_seed42"`).
    pub run_label: String,
    /// Experiment group or variant label used when merging runs into an STN.
    pub group: String,
    /// SLIM-GSGP variant executed during this run.
    pub version: SlimVersion,
    /// Random seed initializing this run.
    pub seed: u64,
    /// Optimization direction (`true` minimizes fitness, `false` maximizes fitness).
    pub minimization: bool,
    /// Total number of observed generations (`n_iter + 1`, spanning `0..=n_iter`).
    pub total_generations: usize,
    /// Run-length compressed elite change events in chronological order.
    pub events: Vec<TrajectoryEvent>,
}

/// Runs SLIM-GSGP while recording the run-length compressed trajectory of elite states.
///
/// Returns the final [`SlimIndividual`] (bit-identical to [`slim`](crate::algorithms::slim::slim))
/// paired with the recorded [`RunTrajectory`].
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`] if `config.reconstruct` is `false` or if any SLIM
/// hyperparameter in `config` is invalid, and propagates input validation or evaluation errors
/// from [`slim_run`](crate::algorithms::slim::slim_run).
pub fn slim_with_trajectory(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &SlimConfig,
    group: impl Into<String>,
    run_label: impl Into<String>,
) -> Result<(SlimIndividual, RunTrajectory)> {
    if !config.reconstruct {
        return Err(SlimError::InvalidConfig(
            "slim_with_trajectory requires config.reconstruct = true to record elite block chains"
                .into(),
        ));
    }

    let record_test = config.test_elite && x_test.is_some() && y_test.is_some();
    let mut events: Vec<TrajectoryEvent> = Vec::new();
    let mut total_generations = 0usize;

    let elite = slim_run(
        x_train,
        y_train,
        config,
        RunOptions::<SlimIndividual>::new()
            .with_optional_test(x_test, y_test)
            .with_record_test(record_test)
            .with_observer(&mut |snap: SlimGenerationSnapshot<'_>, _| {
                total_generations += 1;
                let blocks = snap.elite.blocks.as_deref().unwrap_or(&[]);
                if let Some(last) = events.last_mut() {
                    if blocks_exact_eq(&last.blocks, blocks) {
                        last.hold_len += 1;
                        if last.test_fitness.is_none() {
                            last.test_fitness = snap.elite_test_fitness;
                        }
                        return ControlFlow::Continue(());
                    }
                }
                events.push(TrajectoryEvent {
                    first_gen: snap.generation,
                    hold_len: 1,
                    blocks: blocks.to_vec(),
                    size: snap.elite.size,
                    nodes_count: snap.elite.nodes_count,
                    depth: snap.elite.depth,
                    train_fitness: snap.elite.fitness.unwrap_or(f64::NAN),
                    test_fitness: snap.elite_test_fitness,
                    train_semantics: snap.elite.aggregated_train_semantics(),
                });
                ControlFlow::Continue(())
            }),
    )?
    .model;

    let trajectory = RunTrajectory {
        run_label: run_label.into(),
        group: group.into(),
        version: config.slim_version,
        seed: config.seed,
        minimization: config.minimization,
        total_generations,
        events,
    };

    Ok((elite, trajectory))
}
