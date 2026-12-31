use super::individual::GpIndividual;
use crate::algorithms::common::{
    BoundedExprCache, FxHasher, ScratchPool, GP_FIT_CACHE_MIN_ROWS, LARGE_N_FINE_GRAIN_ROWS,
};
use crate::fitness::PreparedMetric;
use crate::tree::f32_eval::{eval_batch_prepared_fitness_f32, EvalScratchF32, MatrixF32};
use crate::tree::{eval_batch_prepared_fitness, EvalScratch, ExprKey, ExprNode};
use crate::types::{FitnessMetric, Matrix, Result};
use crate::utils::{cached_thread_pool, check_matching_samples};
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;

/// Maximum node count eligible for cross-generation GP fitness caching.
///
/// Skipping bloated trees avoids deep AST cloning overhead on unshared deep misses.
pub(super) const GP_CACHE_MAX_NODES: usize = 64;
/// Maximum node count eligible for zero-clone within-generation `&ExprKey` deduplication
/// on medium/large datasets (`x.n_rows() >= GP_BLOATED_DEDUP_MIN_ROWS`).
const GP_DEDUP_MAX_NODES: usize = 2_048;
/// Minimum training row count to hash bloated (`> GP_CACHE_MAX_NODES`) trees for within-gen dedup.
const GP_BLOATED_DEDUP_MIN_ROWS: usize = 2_048;
/// Minimum training row count to activate multi-tree X-tile batching.
const GP_BATCH_MIN_ROWS: usize = 4_096;
/// Target batch size on sequential GP runs (keeps 32 `TiledFitnessAcc`s + ops inside L1d).
const GP_SEQ_BATCH_SIZE: usize = 32;

/// Per-generation evaluation breakdown returned by [`GpPopulation::evaluate_cached`].
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct GpEvalCounts {
    pub(super) evaluations: usize,
    pub(super) cache_hits: usize,
    pub(super) duplicate_candidates: usize,
}

#[inline]
pub(super) const fn gp_min_cache_entry_bytes() -> usize {
    std::mem::size_of::<ExprNode>().saturating_add(std::mem::size_of::<f64>())
}

/// Reusable per-worker scratch buffers for GP fitness evaluation.
pub(super) struct GpEvalScratch {
    eval: EvalScratch,
    eval_f32: EvalScratchF32,
    pred_buf: Vec<f64>,
}

impl GpEvalScratch {
    pub(super) fn new() -> Self {
        Self {
            eval: EvalScratch::new(),
            eval_f32: EvalScratchF32::new(),
            pred_buf: Vec::new(),
        }
    }
}

/// Population of GP individuals and their cached fitness vector.
#[derive(Debug, Clone, PartialEq)]
pub struct GpPopulation {
    /// Individuals currently in the population.
    pub individuals: Vec<GpIndividual>,
    /// Total number of expression tree nodes summed across `individuals`.
    pub nodes_count: usize,
    /// Cached fitness scores aligned 1-to-1 with `individuals` after evaluation.
    pub fit: Vec<f64>,
}

impl GpPopulation {
    /// Creates a population and sums node counts across all individuals.
    #[must_use]
    pub fn new(individuals: Vec<GpIndividual>) -> Self {
        let nodes_count = sum_node_counts(&individuals);
        Self {
            individuals,
            nodes_count,
            fit: Vec::new(),
        }
    }

    /// Returns the number of individuals in the population.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.individuals.len()
    }

    /// Returns `true` if the population contains no individuals.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.individuals.is_empty()
    }

    /// Returns a read-only slice of the individuals in this population.
    #[inline]
    #[must_use]
    pub fn individuals(&self) -> &[GpIndividual] {
        &self.individuals
    }

    /// Returns the total number of expression tree nodes across all individuals, saturating on overflow.
    #[inline]
    #[must_use]
    pub fn total_nodes(&self) -> usize {
        sum_node_counts(&self.individuals)
    }

    /// Evaluates all individuals on `(x, y)` using `n_jobs` worker threads (`1` runs sequentially).
    ///
    /// # Errors
    ///
    /// Returns [`crate::SlimError::InvalidConfig`] if `n_jobs == 0`,
    /// [`crate::SlimError::ShapeMismatch`] if `x.n_rows() != y.len()` or an individual's recorded
    /// `n_features` mismatches `x.n_cols()`, or [`crate::SlimError::InvalidInput`] if a tree
    /// terminal index exceeds `x.n_cols()`.
    pub fn evaluate(
        &mut self,
        metric: &FitnessMetric,
        x: &Matrix,
        y: &[f64],
        n_jobs: usize,
    ) -> Result<()> {
        let pool = cached_thread_pool(n_jobs)?;
        self.evaluate_with_pool(metric, x, y, pool.as_deref())
    }

    pub(super) fn evaluate_with_pool(
        &mut self,
        metric: &FitnessMetric,
        x: &Matrix,
        y: &[f64],
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<()> {
        check_matching_samples(x, y)?;
        if self.individuals.is_empty() {
            self.fit.clear();
            return Ok(());
        }

        let prepared = PreparedMetric::prepare(metric, y);
        let mut scratch_pool = ScratchPool::<GpEvalScratch>::new();
        let mut work: Vec<usize> = (0..self.individuals.len()).collect();
        if pool.is_some() && work.len() > 1 {
            let individuals = &self.individuals;
            work.sort_unstable_by(|&a, &b| {
                individuals[b]
                    .node_count
                    .cmp(&individuals[a].node_count)
                    .then_with(|| a.cmp(&b))
            });
        }

        let individuals = &self.individuals;
        let evaluated = evaluate_indices_tiled(
            individuals,
            work,
            &prepared,
            x,
            None,
            y,
            pool,
            &mut scratch_pool,
        )?;

        let mut fits = vec![0.0_f64; self.individuals.len()];
        for (idx, f) in evaluated {
            self.individuals[idx].fitness = Some(f);
            fits[idx] = f;
        }
        self.fit = fits;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn evaluate_cached(
        &mut self,
        metric: &PreparedMetric<'_>,
        x: &Matrix,
        y: &[f64],
        pool: Option<&rayon::ThreadPool>,
        cache: &mut BoundedExprCache<f64>,
        scratch_pool: &mut ScratchPool<GpEvalScratch>,
    ) -> Result<GpEvalCounts> {
        self.evaluate_cached_with_f32(metric, x, None, y, pool, cache, scratch_pool)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_cached_with_f32(
        &mut self,
        metric: &PreparedMetric<'_>,
        x: &Matrix,
        x_f32: Option<&MatrixF32>,
        y: &[f64],
        pool: Option<&rayon::ThreadPool>,
        cache: &mut BoundedExprCache<f64>,
        scratch_pool: &mut ScratchPool<GpEvalScratch>,
    ) -> Result<GpEvalCounts> {
        check_matching_samples(x, y)?;
        if self.individuals.is_empty() {
            self.fit.clear();
            return Ok(GpEvalCounts::default());
        }

        let min_entry_bytes = gp_min_cache_entry_bytes();
        let mut cache_open = cache.has_room(min_entry_bytes);
        // Keep zero-clone within-generation dedup active when the cache is open or saturated on
        // medium/large datasets, while preserving the zero-hash fast path for disabled 0-cap caches.
        let dedup_active = cache_open || (x.n_rows() >= GP_FIT_CACHE_MIN_ROWS && cache.len() > 0);
        let dedup_max_nodes = if x.n_rows() >= GP_BLOATED_DEDUP_MIN_ROWS {
            GP_DEDUP_MAX_NODES
        } else {
            GP_CACHE_MAX_NODES
        };
        let mut fits = vec![0.0_f64; self.individuals.len()];
        let mut cache_hit_indices = Vec::new();
        let mut unique_misses = Vec::with_capacity(self.individuals.len());
        let mut duplicate_misses = Vec::new();

        if dedup_active {
            let mut seen: HashMap<&ExprKey, usize, BuildHasherDefault<FxHasher>> =
                HashMap::with_hasher(BuildHasherDefault::default());
            for (idx, ind) in self.individuals.iter().enumerate() {
                if let Some(f) = ind.fitness {
                    fits[idx] = f;
                    continue;
                }
                if ind.node_count <= GP_CACHE_MAX_NODES {
                    if let Some(&f) = cache.get(&ind.expr) {
                        fits[idx] = f;
                        cache_hit_indices.push(idx);
                        continue;
                    }
                }
                if ind.node_count <= dedup_max_nodes {
                    match seen.entry(ExprKey::from_ref(&ind.expr)) {
                        Entry::Occupied(occ) => duplicate_misses.push((idx, *occ.get())),
                        Entry::Vacant(vac) => {
                            vac.insert(idx);
                            unique_misses.push(idx);
                        }
                    }
                } else {
                    unique_misses.push(idx);
                }
            }
        } else {
            for (idx, ind) in self.individuals.iter().enumerate() {
                if let Some(f) = ind.fitness {
                    fits[idx] = f;
                    continue;
                }
                if ind.node_count <= GP_CACHE_MAX_NODES {
                    if let Some(&f) = cache.get(&ind.expr) {
                        fits[idx] = f;
                        cache_hit_indices.push(idx);
                        continue;
                    }
                }
                unique_misses.push(idx);
            }
        }

        let evaluations = unique_misses.len();
        let cache_hits = cache_hit_indices.len();
        let duplicate_candidates = duplicate_misses.len();

        if !unique_misses.is_empty() {
            let individuals = &self.individuals;
            let mut evaluated = evaluate_indices_tiled(
                individuals,
                unique_misses,
                metric,
                x,
                x_f32,
                y,
                pool,
                scratch_pool,
            )?;

            if cache_open && evaluated.len() > 1 {
                // Restore original population order so bounded cache insertion is bit-identical across n_jobs.
                evaluated.sort_unstable_by_key(|&(idx, _)| idx);
            }

            for (idx, f) in evaluated {
                let ind = &mut self.individuals[idx];
                ind.fitness = Some(f);
                fits[idx] = f;
                if cache_open && ind.node_count <= GP_CACHE_MAX_NODES {
                    let entry_bytes = ind
                        .expr
                        .estimated_heap_bytes()
                        .saturating_add(std::mem::size_of::<f64>());
                    cache.insert(&ind.expr, f, entry_bytes);
                    cache_open = cache.has_room(min_entry_bytes);
                }
            }

            for (dup_idx, rep_idx) in duplicate_misses {
                let f = fits[rep_idx];
                self.individuals[dup_idx].fitness = Some(f);
                fits[dup_idx] = f;
            }
        }

        for idx in cache_hit_indices {
            self.individuals[idx].fitness = Some(fits[idx]);
        }

        self.fit = fits;
        Ok(GpEvalCounts {
            evaluations,
            cache_hits,
            duplicate_candidates,
        })
    }
}

/// Evaluates `indices` against `(x, y)` using LPT-balanced multi-tree X-tile batching on large `N`
/// (with `.with_max_len(1)` work-stealing across hybrid cores) and direct evaluation on small `N`.
#[allow(clippy::too_many_arguments)]
fn evaluate_indices_tiled(
    individuals: &[GpIndividual],
    mut indices: Vec<usize>,
    metric: &PreparedMetric<'_>,
    x: &Matrix,
    x_f32: Option<&MatrixF32>,
    y: &[f64],
    pool: Option<&rayon::ThreadPool>,
    scratch_pool: &mut ScratchPool<GpEvalScratch>,
) -> Result<Vec<(usize, f64)>> {
    let m = indices.len();
    if m == 0 {
        return Ok(Vec::new());
    }

    if let Some(xf32) = x_f32 {
        for &idx in &indices {
            individuals[idx].check_n_features(x)?;
        }
        indices.sort_unstable_by(|&a, &b| {
            individuals[b]
                .node_count
                .cmp(&individuals[a].node_count)
                .then_with(|| a.cmp(&b))
        });
        let num_batches = match pool {
            None => m.div_ceil(GP_SEQ_BATCH_SIZE).max(1),
            Some(tp) => (3 * tp.current_num_threads()).min(m).max(1),
        };
        let mut batches: Vec<Vec<usize>> = (0..num_batches)
            .map(|_| Vec::with_capacity(m.div_ceil(num_batches)))
            .collect();
        let mut batch_loads = vec![0usize; num_batches];
        for idx in indices {
            let mut best_b = 0usize;
            let mut best_load = batch_loads[0];
            for (b, &load) in batch_loads.iter().enumerate().skip(1) {
                if load < best_load {
                    best_load = load;
                    best_b = b;
                }
            }
            batches[best_b].push(idx);
            batch_loads[best_b] = batch_loads[best_b].saturating_add(individuals[idx].node_count);
        }
        batches.retain(|b| !b.is_empty());
        let batch_results = scratch_pool.try_map_with_max_len(
            batches,
            pool,
            Some(1),
            GpEvalScratch::new,
            |scratch, batch_idx| {
                let exprs: Vec<&ExprNode> =
                    batch_idx.iter().map(|&i| &individuals[i].expr).collect();
                let scores = eval_batch_prepared_fitness_f32(
                    &exprs,
                    xf32,
                    y,
                    metric,
                    &mut scratch.eval_f32,
                )?;
                Ok(batch_idx.into_iter().zip(scores).collect::<Vec<_>>())
            },
        )?;
        let mut flat = Vec::with_capacity(m);
        for part in batch_results {
            flat.extend(part);
        }
        return Ok(flat);
    }

    let n_rows = x.n_rows();
    let use_batch = n_rows >= GP_BATCH_MIN_ROWS
        && m >= 4
        && metric.supports_tiled_eval()
        && pool.map_or(true, |tp| m > tp.current_num_threads());

    if use_batch {
        // Validate n_features up front so batching matches single-tree error semantics.
        for &idx in &indices {
            individuals[idx].check_n_features(x)?;
        }

        // LPT sort by node_count desc, idx asc, then greedy bin-pack into balanced batches.
        indices.sort_unstable_by(|&a, &b| {
            individuals[b]
                .node_count
                .cmp(&individuals[a].node_count)
                .then_with(|| a.cmp(&b))
        });

        let num_batches = match pool {
            None => m.div_ceil(GP_SEQ_BATCH_SIZE).max(1),
            Some(tp) => (3 * tp.current_num_threads()).min(m).max(1),
        };
        let mut batches: Vec<Vec<usize>> = (0..num_batches)
            .map(|_| Vec::with_capacity(m.div_ceil(num_batches)))
            .collect();
        let mut batch_loads = vec![0usize; num_batches];
        for idx in indices {
            let mut best_b = 0usize;
            let mut best_load = batch_loads[0];
            for (b, &load) in batch_loads.iter().enumerate().skip(1) {
                if load < best_load {
                    best_load = load;
                    best_b = b;
                }
            }
            batches[best_b].push(idx);
            batch_loads[best_b] = batch_loads[best_b].saturating_add(individuals[idx].node_count);
        }
        batches.retain(|b| !b.is_empty());

        let batch_results = scratch_pool.try_map_with_max_len(
            batches,
            pool,
            Some(1),
            GpEvalScratch::new,
            |scratch, batch_idx| {
                let exprs: Vec<&ExprNode> =
                    batch_idx.iter().map(|&i| &individuals[i].expr).collect();
                let scores = eval_batch_prepared_fitness(
                    &exprs,
                    x,
                    y,
                    metric,
                    &mut scratch.eval,
                    &mut scratch.pred_buf,
                )?;
                Ok(batch_idx.into_iter().zip(scores).collect::<Vec<_>>())
            },
        )?;

        let mut flat = Vec::with_capacity(m);
        for part in batch_results {
            flat.extend(part);
        }
        return Ok(flat);
    }

    if pool.is_some() && m > 1 {
        indices.sort_unstable_by(|&a, &b| {
            individuals[b]
                .node_count
                .cmp(&individuals[a].node_count)
                .then_with(|| a.cmp(&b))
        });
    }
    let max_len = (n_rows >= LARGE_N_FINE_GRAIN_ROWS).then_some(1);
    scratch_pool.try_map_with_max_len(
        indices,
        pool,
        max_len,
        GpEvalScratch::new,
        |scratch, idx| {
            let fit = eval_ind_prepared(
                &individuals[idx],
                metric,
                x,
                y,
                &mut scratch.eval,
                &mut scratch.pred_buf,
            )?;
            Ok((idx, fit))
        },
    )
}

#[inline]
fn sum_node_counts(individuals: &[GpIndividual]) -> usize {
    individuals
        .iter()
        .fold(0usize, |acc, ind| acc.saturating_add(ind.node_count))
}

fn eval_ind_prepared(
    ind: &GpIndividual,
    metric: &PreparedMetric<'_>,
    x: &Matrix,
    y: &[f64],
    scratch: &mut EvalScratch,
    pred_buf: &mut Vec<f64>,
) -> Result<f64> {
    ind.check_n_features(x)?;
    ind.expr
        .eval_prepared_fitness(x, y, metric, scratch, pred_buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitness::rmse;
    use crate::tree::ExprNode;
    use crate::types::{FitnessKind, FunctionOp};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn population_sequential_and_parallel_eval_match() {
        let (x, y) = super::super::small_dataset();
        let trees = vec![
            GpIndividual::from_expr(ExprNode::Terminal(0)),
            GpIndividual::from_expr(ExprNode::Terminal(1)),
            GpIndividual::from_expr(ExprNode::Binary {
                op: FunctionOp::Add,
                left: Box::new(ExprNode::Terminal(0)),
                right: Box::new(ExprNode::Terminal(1)),
            }),
        ];
        let metric = FitnessMetric::from(FitnessKind::Rmse);

        let mut seq = GpPopulation::new(trees.clone());
        let mut par = GpPopulation::new(trees);
        assert_eq!(seq.len(), 3);
        assert!(!seq.is_empty());
        assert_eq!(seq.individuals().len(), 3);
        assert_eq!(seq.nodes_count, 5);
        assert_eq!(seq.total_nodes(), 5);

        seq.evaluate(&metric, &x, &y, 1).unwrap();
        par.evaluate(&metric, &x, &y, 2).unwrap();
        assert_eq!(seq, par);
        assert!(seq.evaluate(&metric, &x, &y, 0).is_err());
    }

    #[test]
    fn total_nodes_saturates_on_overflow() {
        let mut a = GpIndividual::from_expr(ExprNode::Terminal(0));
        let mut b = GpIndividual::from_expr(ExprNode::Terminal(1));
        a.node_count = usize::MAX;
        b.node_count = 10;
        let pop = GpPopulation::new(vec![a, b]);
        assert_eq!(pop.nodes_count, usize::MAX);
        assert_eq!(pop.total_nodes(), usize::MAX);
    }

    #[test]
    fn evaluate_cached_dedups_skips_bloated_and_matches_uncached_bit_exact() {
        let (x, y) = super::super::small_dataset();
        let e_add = ExprNode::Binary {
            op: FunctionOp::Add,
            left: Box::new(ExprNode::Terminal(0)),
            right: Box::new(ExprNode::Terminal(1)),
        };
        let e_mul = ExprNode::Binary {
            op: FunctionOp::Multiply,
            left: Box::new(ExprNode::Terminal(0)),
            right: Box::new(ExprNode::Constant(1.5)),
        };
        let e_div = ExprNode::Binary {
            op: FunctionOp::Divide,
            left: Box::new(ExprNode::Terminal(1)),
            right: Box::new(ExprNode::Terminal(0)),
        };
        let e_new = ExprNode::Binary {
            op: FunctionOp::Subtract,
            left: Box::new(e_mul.clone()),
            right: Box::new(ExprNode::Constant(0.25)),
        };
        let mut e_bloated = ExprNode::Terminal(0);
        for _ in 0..40 {
            e_bloated = ExprNode::Binary {
                op: FunctionOp::Add,
                left: Box::new(e_bloated),
                right: Box::new(ExprNode::Constant(0.0)),
            };
        }
        assert!(e_bloated.node_count() > GP_CACHE_MAX_NODES);

        let gen0_inds = vec![
            GpIndividual::from_expr(e_add.clone()),
            GpIndividual::from_expr(e_mul.clone()),
            GpIndividual::from_expr(e_div.clone()),
            GpIndividual::from_expr(e_add.clone()),
            GpIndividual::from_expr(e_bloated.clone()),
            GpIndividual::from_expr(e_bloated.clone()),
        ];

        let metric = FitnessMetric::from(FitnessKind::Rmse);
        let pool4 = cached_thread_pool(4).unwrap();

        let mut uncached_1t = GpPopulation::new(gen0_inds.clone());
        let mut uncached_4t = GpPopulation::new(gen0_inds.clone());
        uncached_1t
            .evaluate_with_pool(&metric, &x, &y, None)
            .unwrap();
        uncached_4t
            .evaluate_with_pool(&metric, &x, &y, pool4.as_deref())
            .unwrap();

        let eval_calls_1t = Arc::new(AtomicUsize::new(0));
        let counter_1t = Arc::clone(&eval_calls_1t);
        let counting_metric_1t = FitnessMetric::custom("counting_rmse", move |yt, yp| {
            counter_1t.fetch_add(1, Ordering::Relaxed);
            rmse(yt, yp)
        });
        let prepared_1t = PreparedMetric::prepare(&counting_metric_1t, &y);

        let eval_calls_4t = Arc::new(AtomicUsize::new(0));
        let counter_4t = Arc::clone(&eval_calls_4t);
        let counting_metric_4t = FitnessMetric::custom("counting_rmse", move |yt, yp| {
            counter_4t.fetch_add(1, Ordering::Relaxed);
            rmse(yt, yp)
        });
        let prepared_4t = PreparedMetric::prepare(&counting_metric_4t, &y);

        let mut cache_1t =
            BoundedExprCache::<f64>::new(64, BoundedExprCache::<f64>::DEFAULT_MAX_BYTES);
        let mut cache_4t =
            BoundedExprCache::<f64>::new(64, BoundedExprCache::<f64>::DEFAULT_MAX_BYTES);
        let mut scratch_1t = ScratchPool::<GpEvalScratch>::new();
        let mut scratch_4t = ScratchPool::<GpEvalScratch>::new();

        let mut cached_1t = GpPopulation::new(gen0_inds.clone());
        let mut cached_4t = GpPopulation::new(gen0_inds);
        cached_1t
            .evaluate_cached(&prepared_1t, &x, &y, None, &mut cache_1t, &mut scratch_1t)
            .unwrap();
        cached_4t
            .evaluate_cached(
                &prepared_4t,
                &x,
                &y,
                pool4.as_deref(),
                &mut cache_4t,
                &mut scratch_4t,
            )
            .unwrap();

        // Small duplicates (`e_add`) deduplicate once; bloated trees (> GP_CACHE_MAX_NODES) skip hashing -> 5 evals.
        assert_eq!(eval_calls_1t.load(Ordering::Relaxed), 5);
        assert_eq!(eval_calls_4t.load(Ordering::Relaxed), 5);
        // Bloated tree (> GP_CACHE_MAX_NODES) must not be inserted into the cross-generation cache.
        assert!(cache_1t.get(&e_bloated).is_none());
        assert!(cache_4t.get(&e_bloated).is_none());
        assert!(cache_1t.get(&e_add).is_some());

        // Disabled cache (0 capacity, matching small-N fast path) skips intra-gen dedup hashing completely.
        let calls_before_disabled_1t = eval_calls_1t.load(Ordering::Relaxed);
        let calls_before_disabled_4t = eval_calls_4t.load(Ordering::Relaxed);
        let dup_pair = vec![
            GpIndividual::from_expr(e_add.clone()),
            GpIndividual::from_expr(e_add),
        ];
        let mut disabled_cache = BoundedExprCache::<f64>::new(0, 0);
        let mut disabled_1t = GpPopulation::new(dup_pair.clone());
        let mut disabled_4t = GpPopulation::new(dup_pair);
        disabled_1t
            .evaluate_cached(
                &prepared_1t,
                &x,
                &y,
                None,
                &mut disabled_cache,
                &mut scratch_1t,
            )
            .unwrap();
        disabled_4t
            .evaluate_cached(
                &prepared_4t,
                &x,
                &y,
                pool4.as_deref(),
                &mut disabled_cache,
                &mut scratch_4t,
            )
            .unwrap();
        assert_eq!(
            eval_calls_1t.load(Ordering::Relaxed) - calls_before_disabled_1t,
            2
        );
        assert_eq!(
            eval_calls_4t.load(Ordering::Relaxed) - calls_before_disabled_4t,
            2
        );
        assert_eq!(disabled_1t.fit[0].to_bits(), disabled_4t.fit[0].to_bits());
        assert_eq!(disabled_1t.fit[0].to_bits(), uncached_1t.fit[0].to_bits());

        for i in 0..cached_1t.len() {
            let ref_bits = uncached_1t.fit[i].to_bits();
            assert_eq!(uncached_4t.fit[i].to_bits(), ref_bits);
            assert_eq!(cached_1t.fit[i].to_bits(), ref_bits);
            assert_eq!(cached_4t.fit[i].to_bits(), ref_bits);
            assert_eq!(
                cached_1t.individuals[i].fitness.unwrap().to_bits(),
                ref_bits
            );
            assert_eq!(
                cached_4t.individuals[i].fitness.unwrap().to_bits(),
                ref_bits
            );
        }

        // Gen 1: surviving elite, two cached exprs, one novel small expr, and the uncached bloated expr.
        let calls_before_gen1_1t = eval_calls_1t.load(Ordering::Relaxed);
        let calls_before_gen1_4t = eval_calls_4t.load(Ordering::Relaxed);
        let surviving_elite = cached_1t.individuals[0].clone();
        assert!(surviving_elite.fitness.is_some());

        let gen1_inds = vec![
            surviving_elite,
            GpIndividual::from_expr(e_mul),
            GpIndividual::from_expr(e_div),
            GpIndividual::from_expr(e_new),
            GpIndividual::from_expr(e_bloated),
        ];

        let mut gen1_uncached_1t = GpPopulation::new(gen1_inds.clone());
        let mut gen1_uncached_4t = GpPopulation::new(gen1_inds.clone());
        gen1_uncached_1t
            .evaluate_with_pool(&metric, &x, &y, None)
            .unwrap();
        gen1_uncached_4t
            .evaluate_with_pool(&metric, &x, &y, pool4.as_deref())
            .unwrap();

        let mut gen1_cached_1t = GpPopulation::new(gen1_inds.clone());
        let mut gen1_cached_4t = GpPopulation::new(gen1_inds);
        gen1_cached_1t
            .evaluate_cached(&prepared_1t, &x, &y, None, &mut cache_1t, &mut scratch_1t)
            .unwrap();
        gen1_cached_4t
            .evaluate_cached(
                &prepared_4t,
                &x,
                &y,
                pool4.as_deref(),
                &mut cache_4t,
                &mut scratch_4t,
            )
            .unwrap();

        // Only `e_new` and the uncached `e_bloated` should have been evaluated in Gen 1.
        assert_eq!(
            eval_calls_1t.load(Ordering::Relaxed) - calls_before_gen1_1t,
            2
        );
        assert_eq!(
            eval_calls_4t.load(Ordering::Relaxed) - calls_before_gen1_4t,
            2
        );

        for i in 0..gen1_cached_1t.len() {
            let ref_bits = gen1_uncached_1t.fit[i].to_bits();
            assert_eq!(gen1_uncached_4t.fit[i].to_bits(), ref_bits);
            assert_eq!(gen1_cached_1t.fit[i].to_bits(), ref_bits);
            assert_eq!(gen1_cached_4t.fit[i].to_bits(), ref_bits);
            assert_eq!(
                gen1_cached_1t.individuals[i].fitness.unwrap().to_bits(),
                ref_bits
            );
            assert_eq!(
                gen1_cached_4t.individuals[i].fitness.unwrap().to_bits(),
                ref_bits
            );
        }
    }
}
