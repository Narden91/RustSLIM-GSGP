//! Peak live memory breakdown estimators for GP, GSGP, and SLIM-GSGP configurations.
//!
//! Kept in a leaf module above `gp`, `gsgp`, `slim`, and `common` so `algorithms::common`
//! stays strictly lower-triangular (zero circular dependencies across algorithm families).

use crate::algorithms::common::{effective_elites, BoundedExprCache, GP_FIT_CACHE_MIN_ROWS};
use crate::algorithms::gp::{GpConfig, GpIndividual};
use crate::algorithms::gsgp::{GsgpConfig, GsgpMutator, GsgpNode, GsgpTree};
use crate::algorithms::slim::{SlimBlock, SlimConfig, SlimIndividual};
use crate::tree::{EvalScratch, ExprNode};
use serde::Serialize;
use std::sync::Arc;

/// Estimated per-component live peak memory breakdown in bytes.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MemoryBreakdown {
    /// Reference `8 * pop_size * n_train` single-semantic-vector baseline in bytes.
    pub baseline_8pn_bytes: usize,
    /// Shared structural/block bytes (`ExprNode` ASTs, `GsgpNode` DAG, or `SlimBlock` + `Arc<Vec<f64>>` semantics).
    pub shared_blocks_bytes: usize,
    /// Live parent population structs, fitness vectors, and dense parent/eager-test semantics.
    pub parents_bytes: usize,
    /// Peak transient offspring structs/semantics live during generation assembly before parents drop.
    pub offspring_bytes: usize,
    /// Bounded expression/random-tree caches plus peak staging entries (`PendingCache` / `CacheUpdate`).
    pub pending_caches_bytes: usize,
    /// Worker `EvalScratch` tile stacks and reusable per-worker row buffers across `n_jobs` workers.
    pub scratch_bytes: usize,
    /// Sum of live peak memory components (`shared_blocks + parents + offspring + pending_caches + scratch`).
    pub total_estimated_bytes: usize,
}

#[inline]
fn eval_scratch_bytes(avg_nodes: usize) -> usize {
    std::mem::size_of::<EvalScratch>().saturating_add(EvalScratch::estimated_bytes(avg_nodes))
}

/// Estimates peak live memory components for a Standard GP run configuration.
#[must_use]
pub fn estimate_gp_memory(
    config: &GpConfig,
    n_train: usize,
    n_test: usize,
    avg_nodes: usize,
) -> MemoryBreakdown {
    let p = config.pop_size;
    let e = effective_elites(config.elitism, config.n_elites).min(p);
    let n_off = p.saturating_sub(e);
    let workers = config.n_jobs.max(1);
    let nodes = avg_nodes.max(1);
    let f64_bytes = std::mem::size_of::<f64>();

    let baseline_8pn_bytes = 8usize.saturating_mul(p).saturating_mul(n_train);
    let ast_per_ind = nodes.saturating_mul(std::mem::size_of::<ExprNode>());
    let shared_blocks_bytes = p.saturating_mul(ast_per_ind);
    let parents_bytes = p
        .saturating_mul(std::mem::size_of::<GpIndividual>())
        .saturating_add(p.saturating_mul(f64_bytes));
    let offspring_bytes = p
        .saturating_mul(std::mem::size_of::<GpIndividual>())
        .saturating_add(n_off.saturating_mul(ast_per_ind))
        .saturating_add(p.saturating_mul(f64_bytes));
    let pending_caches_bytes = if n_train >= GP_FIT_CACHE_MIN_ROWS {
        BoundedExprCache::<f64>::DEFAULT_MAX_BYTES
    } else {
        0
    };
    let per_worker = eval_scratch_bytes(nodes).saturating_add(n_train.saturating_mul(f64_bytes));
    let test_buf = if config.test_elite && n_test > 0 {
        n_test.saturating_mul(f64_bytes)
    } else {
        0
    };
    let scratch_bytes = workers.saturating_mul(per_worker).saturating_add(test_buf);
    let total_estimated_bytes = shared_blocks_bytes
        .saturating_add(parents_bytes)
        .saturating_add(offspring_bytes)
        .saturating_add(pending_caches_bytes)
        .saturating_add(scratch_bytes);

    MemoryBreakdown {
        baseline_8pn_bytes,
        shared_blocks_bytes,
        parents_bytes,
        offspring_bytes,
        pending_caches_bytes,
        scratch_bytes,
        total_estimated_bytes,
    }
}

/// Estimates peak live memory components for a Standard GSGP run configuration.
#[must_use]
pub fn estimate_gsgp_memory(
    config: &GsgpConfig,
    n_train: usize,
    n_test: usize,
    avg_nodes: usize,
) -> MemoryBreakdown {
    let p = config.pop_size;
    let e = effective_elites(config.elitism, config.n_elites).min(p);
    let n_off = p.saturating_sub(e);
    let workers = config.n_jobs.max(1);
    let nodes = avg_nodes.max(1);
    let f64_bytes = std::mem::size_of::<f64>();
    let sem_scalar_bytes = config.precision.scalar_bytes();
    let eager_test = config.test_elite && !config.reconstruct;
    let n_test_eager = if eager_test { n_test } else { 0 };
    let two_trees = matches!(
        config.mutator,
        GsgpMutator::StandardTwoTrees | GsgpMutator::ProductTwoTrees
    );
    let trees_per_op = if two_trees { 2usize } else { 1usize };

    let baseline_8pn_bytes = 8usize.saturating_mul(p).saturating_mul(n_train);
    let node_plus_ast = std::mem::size_of::<GsgpNode>()
        .saturating_add(nodes.saturating_mul(std::mem::size_of::<ExprNode>()));
    let shared_blocks_bytes = if config.reconstruct {
        p.saturating_mul(node_plus_ast)
    } else {
        0
    };
    let sem_per_ind = n_train
        .saturating_add(n_test_eager)
        .saturating_mul(sem_scalar_bytes);
    let parents_bytes = p
        .saturating_mul(std::mem::size_of::<GsgpTree>().saturating_add(f64_bytes))
        .saturating_add(p.saturating_mul(sem_per_ind));
    let offspring_dag = if config.reconstruct {
        n_off.saturating_mul(node_plus_ast)
    } else {
        0
    };
    let offspring_bytes = n_off
        .saturating_mul(std::mem::size_of::<GsgpTree>().saturating_add(f64_bytes))
        .saturating_add(n_off.saturating_mul(sem_per_ind))
        .saturating_add(offspring_dag);
    let cache_cap = if two_trees || config.p_xo > 0.0 {
        BoundedExprCache::<f64>::DEFAULT_MAX_BYTES.saturating_mul(2)
    } else {
        BoundedExprCache::<f64>::DEFAULT_MAX_BYTES
    };
    let pending_staging = n_off.saturating_mul(trees_per_op).saturating_mul(
        std::mem::size_of::<ExprNode>().saturating_add(2 * std::mem::size_of::<usize>()),
    );
    let pending_caches_bytes = cache_cap.saturating_add(pending_staging);
    let worker_vecs = n_train
        .saturating_add(n_test_eager)
        .saturating_mul(2)
        .saturating_mul(f64_bytes);
    let per_worker = eval_scratch_bytes(nodes).saturating_add(worker_vecs);
    let test_scratch = if config.test_elite && config.reconstruct && n_test > 0 {
        n_test.saturating_mul(f64_bytes).saturating_mul(3)
    } else {
        0
    };
    let scratch_bytes = workers
        .saturating_mul(per_worker)
        .saturating_add(test_scratch);
    let total_estimated_bytes = shared_blocks_bytes
        .saturating_add(parents_bytes)
        .saturating_add(offspring_bytes)
        .saturating_add(pending_caches_bytes)
        .saturating_add(scratch_bytes);

    MemoryBreakdown {
        baseline_8pn_bytes,
        shared_blocks_bytes,
        parents_bytes,
        offspring_bytes,
        pending_caches_bytes,
        scratch_bytes,
        total_estimated_bytes,
    }
}

/// Estimates peak live memory components for a SLIM-GSGP run configuration.
#[must_use]
pub fn estimate_slim_memory(
    config: &SlimConfig,
    n_train: usize,
    n_test: usize,
    avg_nodes: usize,
    avg_blocks: usize,
) -> MemoryBreakdown {
    let p = config.pop_size;
    let e = effective_elites(config.elitism, config.n_elites).min(p);
    let n_off = p.saturating_sub(e);
    let workers = config.n_jobs.max(1);
    let nodes = avg_nodes.max(1);
    let blocks_per_ind = avg_blocks.max(1);
    let f64_bytes = std::mem::size_of::<f64>();
    let sem_scalar_bytes = config.precision.scalar_bytes();
    let eager_test = config.test_elite && !config.reconstruct;
    let n_test_eager = if eager_test { n_test } else { 0 };
    let trees_per_delta = if config.slim_version.two_trees() {
        2usize
    } else {
        1usize
    };

    let baseline_8pn_bytes = 8usize.saturating_mul(p).saturating_mul(n_train);
    let block_sem_bytes = n_train
        .saturating_add(n_test_eager)
        .saturating_mul(sem_scalar_bytes);
    let block_struct_bytes = if config.reconstruct {
        std::mem::size_of::<SlimBlock>().saturating_add(
            trees_per_delta
                .saturating_mul(nodes)
                .saturating_mul(std::mem::size_of::<ExprNode>()),
        )
    } else {
        0
    };
    let shared_blocks_bytes = p
        .saturating_mul(blocks_per_ind)
        .saturating_mul(block_sem_bytes.saturating_add(block_struct_bytes));

    let arc_ptr_bytes = std::mem::size_of::<Arc<Vec<f64>>>();
    let per_ind_meta = blocks_per_ind.saturating_mul(
        2usize
            .saturating_mul(std::mem::size_of::<usize>())
            .saturating_add(arc_ptr_bytes.saturating_mul(1 + usize::from(eager_test))),
    );
    let agg_bytes_per_ind = if blocks_per_ind > 1 {
        n_train.saturating_mul(sem_scalar_bytes)
    } else {
        0
    };
    let parents_bytes = p.saturating_mul(
        std::mem::size_of::<SlimIndividual>()
            .saturating_add(f64_bytes)
            .saturating_add(per_ind_meta)
            .saturating_add(agg_bytes_per_ind),
    );
    let offspring_bytes = n_off.saturating_mul(
        std::mem::size_of::<SlimIndividual>()
            .saturating_add(f64_bytes)
            .saturating_add(per_ind_meta)
            .saturating_add(block_sem_bytes)
            .saturating_add(agg_bytes_per_ind),
    );
    let pending_staging = n_off
        .saturating_mul(trees_per_delta)
        .saturating_mul(std::mem::size_of::<ExprNode>().saturating_add(arc_ptr_bytes));
    let pending_caches_bytes =
        BoundedExprCache::<Arc<Vec<f64>>>::DEFAULT_MAX_BYTES.saturating_add(pending_staging);
    let worker_vecs = n_train
        .max(n_test_eager)
        .saturating_add(n_train)
        .saturating_mul(f64_bytes);
    let per_worker = eval_scratch_bytes(nodes).saturating_add(worker_vecs);
    let test_scratch = if config.test_elite && config.reconstruct && n_test > 0 {
        n_test.saturating_mul(f64_bytes).saturating_mul(3)
    } else {
        0
    };
    let scratch_bytes = workers
        .saturating_mul(per_worker)
        .saturating_add(test_scratch);
    let total_estimated_bytes = shared_blocks_bytes
        .saturating_add(parents_bytes)
        .saturating_add(offspring_bytes)
        .saturating_add(pending_caches_bytes)
        .saturating_add(scratch_bytes);

    MemoryBreakdown {
        baseline_8pn_bytes,
        shared_blocks_bytes,
        parents_bytes,
        offspring_bytes,
        pending_caches_bytes,
        scratch_bytes,
        total_estimated_bytes,
    }
}
