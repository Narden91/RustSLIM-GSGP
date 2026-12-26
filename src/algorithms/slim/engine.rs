use super::block::{
    accumulate_slice_in_place, combine_two_sigs_lhs_mut, combine_two_sigs_rhs_mut,
    eval_clamped_slice, one_tree_delta, one_tree_delta_from_sigmoid, two_trees_delta_from_sigmoid,
    SlimBlock,
};
use super::config::SlimConfig;
use super::individual::{InflatedBlock, SlimIndividual};
use super::population::{SlimPopulation, SlimWorkerScratch};
use crate::algorithms::common::{
    active_log_path, effective_elites, report_generation, resolve_test_pair,
    write_settings_if_logged, BoundedExprCache, EarlyStoppingState, FxHasher, GenerationReport,
    GenerationStats, ReportConfig, ResolvedTrainingSplit, RunStats, ScratchPool,
};
use crate::fitness::PreparedMetric;
use crate::functions::clamp_slice_in_place;
use crate::logger::{GenerationLogWriter, RunInfo};
use crate::selection::{get_best_indices, tournament_select_index};
use crate::tree::{
    create_grow_random_tree, initialize_trees, EvalScratch, ExprKey, ExprNode, TreeSpec,
};
use crate::types::{Matrix, Result, SlimError, SlimOperator, SlimVersion, CLAMP_MAX, CLAMP_MIN};
use crate::utils::{cached_thread_pool, new_run_id, sample_uniform};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::ops::ControlFlow;
use std::sync::{Arc, Weak};
use std::time::Instant;

const EXPR_CACHE_MAX_ENTRIES: usize = 4_096;
const BLOCK_TEST_CACHE_PRUNE_THRESHOLD: usize = 4_096;
const BLOCK_TEST_CACHE_MAX_ENTRIES: usize = 8_192;

type FxBuildHasher = BuildHasherDefault<FxHasher>;
type BlockTestCache = HashMap<usize, (Weak<SlimBlock>, Vec<f64>), FxBuildHasher>;
type SlimExprCache = BoundedExprCache<Arc<Vec<f64>>>;

#[inline]
fn cache_entry_bytes(expr: &ExprNode, vec_len: usize) -> usize {
    vec_len
        .saturating_mul(std::mem::size_of::<f64>())
        .saturating_add(expr.estimated_heap_bytes())
}

/// Read-only per-generation best-individual snapshot passed to [`slim_with_observer`].
#[derive(Debug, Clone, Copy)]
pub struct SlimGenerationSnapshot<'a> {
    /// Generation index (`0` for initialization, `1..=n_iter` for evolution).
    pub generation: usize,
    /// Best individual in this generation.
    pub elite: &'a SlimIndividual,
    /// Test fitness evaluated for `elite` on this generation, if enabled and available.
    pub elite_test_fitness: Option<f64>,
    /// Clamped test predictions `P(x_test)` for `elite`, populated whenever per-generation test evaluation is active.
    pub elite_test_predictions: Option<&'a [f64]>,
    /// Total node count summed across all individuals in this generation's population.
    pub pop_nodes: usize,
    /// Number of individuals in this generation's population.
    pub pop_size: usize,
    /// Elapsed wall-clock time in seconds for this generation.
    pub elapsed_secs: f64,
}

/// Immutable per-run context shared across SLIM initialization, evolution, and reporting.
struct SlimRunContext<'a> {
    block_limit: usize,
    x_train: &'a Matrix,
    y_train: &'a [f64],
    val_pair: Option<(&'a Matrix, &'a [f64])>,
    val_metric: Option<PreparedMetric<'a>>,
    test_pair: Option<(&'a Matrix, &'a [f64])>,
    eager_x_test: Option<&'a Matrix>,
    needs_per_gen_test: bool,
    spec: TreeSpec<'a>,
    config: &'a SlimConfig,
    p_deflate: f64,
    train_metric: PreparedMetric<'a>,
    test_metric: Option<PreparedMetric<'a>>,
    pool: Option<&'a rayon::ThreadPool>,
    report_cfg: ReportConfig<'a>,
}

/// Persistent mutable evolution state recycled across all generations of a single SLIM run.
struct SlimEvoState {
    cache: SlimExprCache,
    scratch_pool: ScratchPool<SlimWorkerScratch>,
}

struct TestEvalScratch {
    scratch: EvalScratch,
    block_buf: Vec<f64>,
    tmp_buf: Vec<f64>,
}

impl TestEvalScratch {
    fn new() -> Self {
        Self {
            scratch: EvalScratch::new(),
            block_buf: Vec::new(),
            tmp_buf: Vec::new(),
        }
    }
}

enum LastEliteTestIdentity {
    None,
    Blocks(Vec<Weak<SlimBlock>>),
    TestSems(Vec<Weak<Vec<f64>>>),
}

/// Mutable per-run output state (buffered CSV writer and elite test evaluation buffers/caches).
struct SlimOutputState {
    log_writer: Option<GenerationLogWriter>,
    test_scratch: TestEvalScratch,
    block_test_cache: BlockTestCache,
    elite_test_preds: Vec<f64>,
    last_elite: LastEliteTestIdentity,
    block_val_cache: BlockTestCache,
    val_preds: Vec<f64>,
    best_val_elite: Option<SlimIndividual>,
    es_state: EarlyStoppingState,
}

enum OffspringPlan {
    Copy(usize),
    Deflate {
        p_idx: usize,
        remove_idx: usize,
    },
    Inflate {
        p_idx: usize,
        block: SlimBlock,
        cached_t1: Option<Arc<Vec<f64>>>,
        cached_t2: Option<Arc<Vec<f64>>>,
    },
}

enum CacheUpdate {
    None,
    One(ExprNode, Arc<Vec<f64>>),
    Two(ExprNode, Arc<Vec<f64>>, ExprNode, Arc<Vec<f64>>),
}

fn sample_delta_block<R: Rng>(
    version: SlimVersion,
    ms: f64,
    init_depth: usize,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> SlimBlock {
    let operator = version.operator();
    if version.two_trees() {
        let tree1 = create_grow_random_tree(init_depth, spec, true, rng);
        let tree2 = create_grow_random_tree(init_depth, spec, true, rng);
        SlimBlock::TwoTreeDelta {
            tree1,
            tree2,
            ms,
            operator,
        }
    } else {
        let tree = create_grow_random_tree(init_depth, spec, true, rng);
        SlimBlock::OneTreeDelta {
            tree,
            ms,
            operator,
            sigmoid: version.uses_sigmoid(),
        }
    }
}

fn plan_inflate_block(p_idx: usize, block: SlimBlock, cache: &SlimExprCache) -> OffspringPlan {
    let (cached_t1, cached_t2) = match &block {
        SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
            (cache.get(tree1).cloned(), cache.get(tree2).cloned())
        }
        SlimBlock::OneTreeDelta { tree, .. } => (cache.get(tree).cloned(), None),
        SlimBlock::Base(_) => (None, None),
    };
    OffspringPlan::Inflate {
        p_idx,
        block,
        cached_t1,
        cached_t2,
    }
}

fn plan_fallback_copy_or_deflate<R: Rng>(
    p_idx: usize,
    parent: &SlimIndividual,
    cfg: &SlimConfig,
    rng: &mut R,
) -> OffspringPlan {
    if cfg.copy_parent || parent.size == 1 {
        OffspringPlan::Copy(p_idx)
    } else {
        let remove_idx = rng.gen_range(1..parent.size);
        OffspringPlan::Deflate { p_idx, remove_idx }
    }
}

fn plan_deflate<R: Rng>(
    population: &SlimPopulation,
    ctx: &SlimRunContext<'_>,
    cache: &SlimExprCache,
    rng: &mut R,
) -> (OffspringPlan, bool) {
    let cfg = ctx.config;
    let p_idx =
        tournament_select_index(&population.fit, cfg.tournament_size, cfg.minimization, rng);
    let parent = &population.individuals[p_idx];
    if parent.size == 1 {
        if cfg.copy_parent || ctx.block_limit == 1 {
            (OffspringPlan::Copy(p_idx), true)
        } else {
            let ms = sample_uniform(cfg.ms_lower, cfg.ms_upper, rng);
            let block = sample_delta_block(parent.version, ms, cfg.init_depth, &ctx.spec, rng);
            if cfg
                .max_depth
                .is_some_and(|max_d| parent.predicted_depth_with(&block) > max_d)
            {
                (OffspringPlan::Copy(p_idx), true)
            } else {
                (plan_inflate_block(p_idx, block, cache), false)
            }
        }
    } else {
        let remove_idx = rng.gen_range(1..parent.size);
        (OffspringPlan::Deflate { p_idx, remove_idx }, false)
    }
}

fn plan_inflate<R: Rng>(
    population: &SlimPopulation,
    ctx: &SlimRunContext<'_>,
    cache: &SlimExprCache,
    rng: &mut R,
) -> (OffspringPlan, bool) {
    let cfg = ctx.config;
    let p_idx =
        tournament_select_index(&population.fit, cfg.tournament_size, cfg.minimization, rng);
    let parent = &population.individuals[p_idx];
    let ms = sample_uniform(cfg.ms_lower, cfg.ms_upper, rng);

    if parent.size >= ctx.block_limit || cfg.max_depth.is_some_and(|max_d| parent.depth >= max_d) {
        return (plan_fallback_copy_or_deflate(p_idx, parent, cfg, rng), true);
    }

    let block = sample_delta_block(cfg.slim_version, ms, cfg.init_depth, &ctx.spec, rng);
    if cfg
        .max_depth
        .is_some_and(|max_d| parent.predicted_depth_with(&block) > max_d)
    {
        return (plan_fallback_copy_or_deflate(p_idx, parent, cfg, rng), true);
    }

    (plan_inflate_block(p_idx, block, cache), false)
}

fn plan_offspring<R: Rng>(
    population: &SlimPopulation,
    ctx: &SlimRunContext<'_>,
    cache: &SlimExprCache,
    rng: &mut R,
) -> (OffspringPlan, bool) {
    if rng.gen::<f64>() < ctx.p_deflate {
        plan_deflate(population, ctx, cache, rng)
    } else {
        plan_inflate(population, ctx, cache, rng)
    }
}

/// A random tree and its training semantics, ready for insertion into the semantics cache.
type CacheEntry = (ExprNode, Arc<Vec<f64>>);

/// Resolves a cached semantic vector or evaluates `tree` and emits a new cache entry.
fn resolve_cached_tree(
    tree: &ExprNode,
    cached: Option<Arc<Vec<f64>>>,
    logistic: bool,
    x_train: &Matrix,
    scratch: &mut EvalScratch,
) -> Result<(Arc<Vec<f64>>, Option<CacheEntry>)> {
    if let Some(sem) = cached {
        return Ok((sem, None));
    }
    let vec = if logistic {
        tree.eval_logistic_with_scratch(x_train, scratch)?
    } else {
        tree.eval_with_scratch(x_train, scratch)?
    };
    let sem = Arc::new(vec);
    let entry = (tree.clone(), Arc::clone(&sem));
    Ok((sem, Some(entry)))
}

fn eval_train_delta_block(
    block: &SlimBlock,
    cached_t1: Option<Arc<Vec<f64>>>,
    cached_t2: Option<Arc<Vec<f64>>>,
    x_train: &Matrix,
    cache_has_room: bool,
    scratch: &mut EvalScratch,
    tmp_buf: &mut Vec<f64>,
) -> Result<(Vec<f64>, CacheUpdate)> {
    match block {
        SlimBlock::TwoTreeDelta {
            tree1,
            tree2,
            ms,
            operator,
        } => {
            if !cache_has_room {
                let sem = match (cached_t1, cached_t2) {
                    (Some(s1), Some(s2)) => two_trees_delta_from_sigmoid(&s1, &s2, *ms, *operator),
                    (Some(s1), None) => {
                        let mut sig2 = tree2.eval_logistic_with_scratch(x_train, scratch)?;
                        combine_two_sigs_rhs_mut(&s1, &mut sig2, *ms, *operator);
                        sig2
                    }
                    (None, Some(s2)) => {
                        let mut sig1 = tree1.eval_logistic_with_scratch(x_train, scratch)?;
                        combine_two_sigs_lhs_mut(&mut sig1, &s2, *ms, *operator);
                        sig1
                    }
                    (None, None) => block.eval_with_scratch(x_train, scratch, tmp_buf)?,
                };
                return Ok((sem, CacheUpdate::None));
            }

            let (s1, u1) = resolve_cached_tree(tree1, cached_t1, true, x_train, scratch)?;
            let (s2, u2) =
                if cached_t2.is_none() && ExprKey::from_ref(tree1) == ExprKey::from_ref(tree2) {
                    (Arc::clone(&s1), None)
                } else {
                    resolve_cached_tree(tree2, cached_t2, true, x_train, scratch)?
                };
            let sem = two_trees_delta_from_sigmoid(&s1, &s2, *ms, *operator);
            let update = match (u1, u2) {
                (None, None) => CacheUpdate::None,
                (Some((e, s)), None) | (None, Some((e, s))) => CacheUpdate::One(e, s),
                (Some((e1, s1)), Some((e2, s2))) => CacheUpdate::Two(e1, s1, e2, s2),
            };
            Ok((sem, update))
        }
        SlimBlock::OneTreeDelta {
            tree,
            ms,
            operator,
            sigmoid,
        } => {
            if !cache_has_room && cached_t1.is_none() {
                let sem = block.eval_with_scratch(x_train, scratch, tmp_buf)?;
                return Ok((sem, CacheUpdate::None));
            }
            let (val, update) = resolve_cached_tree(tree, cached_t1, *sigmoid, x_train, scratch)?;
            let sem = if *sigmoid {
                one_tree_delta_from_sigmoid(&val, *ms, *operator)
            } else {
                one_tree_delta(&val, *ms, *operator, false)
            };
            let cache_update = match update {
                Some((e, s)) => CacheUpdate::One(e, s),
                None => CacheUpdate::None,
            };
            Ok((sem, cache_update))
        }
        SlimBlock::Base(_) => Ok((
            block.eval_with_scratch(x_train, scratch, tmp_buf)?,
            CacheUpdate::None,
        )),
    }
}

fn blocks_match_last(last: &LastEliteTestIdentity, blocks: &[Arc<SlimBlock>]) -> bool {
    match last {
        LastEliteTestIdentity::Blocks(prev) => {
            prev.len() == blocks.len()
                && prev
                    .iter()
                    .zip(blocks.iter())
                    .all(|(w, b)| w.upgrade().is_some_and(|u| Arc::ptr_eq(&u, b)))
        }
        LastEliteTestIdentity::None | LastEliteTestIdentity::TestSems(_) => false,
    }
}

fn sems_match_last(last: &LastEliteTestIdentity, sems: &[Arc<Vec<f64>>]) -> bool {
    match last {
        LastEliteTestIdentity::TestSems(prev) => {
            prev.len() == sems.len()
                && prev
                    .iter()
                    .zip(sems.iter())
                    .all(|(w, s)| w.upgrade().is_some_and(|u| Arc::ptr_eq(&u, s)))
        }
        LastEliteTestIdentity::None | LastEliteTestIdentity::Blocks(_) => false,
    }
}

fn accumulate_block_test_sem(
    cache: &mut BlockTestCache,
    block: &Arc<SlimBlock>,
    x_test: &Matrix,
    operator: SlimOperator,
    is_first: bool,
    preds: &mut Vec<f64>,
    test_scratch: &mut TestEvalScratch,
) -> Result<()> {
    let key = Arc::as_ptr(block) as usize;
    if let Some((weak, sem)) = cache.get(&key) {
        if weak.upgrade().is_some_and(|b| Arc::ptr_eq(&b, block)) {
            if is_first {
                preds.clear();
                preds.extend_from_slice(sem);
            } else {
                accumulate_slice_in_place(preds, sem, operator);
            }
            return Ok(());
        }
    }

    // Remove any dead/stale ABA slot for this address and prune dead entries when large.
    cache.remove(&key);
    if cache.len() > BLOCK_TEST_CACHE_PRUNE_THRESHOLD {
        cache.retain(|_, (weak, _)| weak.strong_count() > 0);
    }

    if cache.len() < BLOCK_TEST_CACHE_MAX_ENTRIES {
        let sem = block.eval_with_scratch(
            x_test,
            &mut test_scratch.scratch,
            &mut test_scratch.tmp_buf,
        )?;
        if is_first {
            preds.clear();
            preds.extend_from_slice(&sem);
        } else {
            accumulate_slice_in_place(preds, &sem, operator);
        }
        cache.insert(key, (Arc::downgrade(block), sem));
    } else {
        block.eval_into(
            x_test,
            &mut test_scratch.scratch,
            &mut test_scratch.block_buf,
            &mut test_scratch.tmp_buf,
        )?;
        if is_first {
            preds.clear();
            preds.extend_from_slice(&test_scratch.block_buf);
        } else {
            accumulate_slice_in_place(preds, &test_scratch.block_buf, operator);
        }
    }
    Ok(())
}

fn eval_elite_test_and_preds(
    ctx: &SlimRunContext<'_>,
    ind: &SlimIndividual,
    out: &mut SlimOutputState,
) -> Result<(Option<f64>, bool)> {
    if !ctx.needs_per_gen_test {
        return Ok((ind.test_fitness, false));
    }
    let (Some((x_test, y_test)), Some(metric)) = (ctx.test_pair, ctx.test_metric.as_ref()) else {
        return Ok((ind.test_fitness, false));
    };

    let operator = ind.version.operator();
    if ctx.config.reconstruct {
        let Some(blocks) = ind.blocks.as_deref() else {
            return Ok((ind.test_fitness, false));
        };
        if blocks.is_empty() {
            return Ok((ind.test_fitness, false));
        }
        if !blocks_match_last(&out.last_elite, blocks) {
            for (i, block) in blocks.iter().enumerate() {
                accumulate_block_test_sem(
                    &mut out.block_test_cache,
                    block,
                    x_test,
                    operator,
                    i == 0,
                    &mut out.elite_test_preds,
                    &mut out.test_scratch,
                )?;
            }
            clamp_slice_in_place(&mut out.elite_test_preds, CLAMP_MIN, CLAMP_MAX);
            out.last_elite =
                LastEliteTestIdentity::Blocks(blocks.iter().map(Arc::downgrade).collect());
        }
        let score = match ind.test_fitness {
            Some(existing) => existing,
            None => metric.evaluate(y_test, &out.elite_test_preds),
        };
        Ok((Some(score), true))
    } else {
        let Some(sems) = ind.test_semantics() else {
            return Ok((ind.test_fitness, false));
        };
        let Some((first, rest)) = sems.split_first() else {
            return Ok((ind.test_fitness, false));
        };
        if !sems_match_last(&out.last_elite, sems) {
            out.elite_test_preds.clear();
            out.elite_test_preds.extend_from_slice(first);
            for block_sem in rest {
                accumulate_slice_in_place(&mut out.elite_test_preds, block_sem, operator);
            }
            clamp_slice_in_place(&mut out.elite_test_preds, CLAMP_MIN, CLAMP_MAX);
            out.last_elite =
                LastEliteTestIdentity::TestSems(sems.iter().map(Arc::downgrade).collect());
        }
        let score = match ind.test_fitness {
            Some(existing) => existing,
            None => metric.evaluate(y_test, &out.elite_test_preds),
        };
        Ok((Some(score), true))
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct SlimGenCounts {
    nominal_slots: usize,
    evaluations: usize,
    cache_hits: usize,
    duplicate_candidates: usize,
    copies: usize,
    fallbacks: usize,
}

fn slim_unique_graph_nodes(elite: &SlimIndividual, reconstruct: bool) -> usize {
    if !reconstruct {
        return 0;
    }
    let Some(blocks) = elite.blocks.as_deref() else {
        return 0;
    };
    let mut seen: HashSet<usize, FxBuildHasher> = HashSet::with_hasher(FxBuildHasher::default());
    let mut total = 0usize;
    for block in blocks {
        let key = Arc::as_ptr(block) as usize;
        if seen.insert(key) {
            total = total.saturating_add(block.depth_and_node_count().1);
        }
    }
    total
}

#[inline]
fn slim_min_cache_entry_bytes(n_train: usize) -> usize {
    n_train
        .saturating_mul(std::mem::size_of::<f64>())
        .saturating_add(std::mem::size_of::<ExprNode>())
}

fn count_slim_plan_stats(
    plans: &[OffspringPlan],
    parents: &[SlimIndividual],
    n_elites_copied: usize,
    fallbacks: usize,
) -> SlimGenCounts {
    let mut seen: HashSet<&ExprKey, FxBuildHasher> = HashSet::with_hasher(FxBuildHasher::default());
    let mut evaluations = 0usize;
    let mut cache_hits = 0usize;
    let mut duplicate_candidates = 0usize;
    let mut copy_plans = 0usize;

    for plan in plans {
        match plan {
            OffspringPlan::Copy(p_idx) => {
                copy_plans += 1;
                if parents[*p_idx].fitness.is_none() {
                    evaluations += 1;
                }
            }
            OffspringPlan::Deflate { .. } => {
                evaluations += 1;
            }
            OffspringPlan::Inflate {
                block,
                cached_t1,
                cached_t2,
                ..
            } => {
                evaluations += 1;
                match block {
                    SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
                        if cached_t1.is_some() {
                            cache_hits += 1;
                        } else if !seen.insert(ExprKey::from_ref(tree1)) {
                            duplicate_candidates += 1;
                        }
                        if cached_t2.is_some() {
                            cache_hits += 1;
                        } else if !seen.insert(ExprKey::from_ref(tree2)) {
                            duplicate_candidates += 1;
                        }
                    }
                    SlimBlock::OneTreeDelta { tree, .. } => {
                        if cached_t1.is_some() {
                            cache_hits += 1;
                        } else if !seen.insert(ExprKey::from_ref(tree)) {
                            duplicate_candidates += 1;
                        }
                    }
                    SlimBlock::Base(_) => {}
                }
            }
        }
    }

    SlimGenCounts {
        nominal_slots: plans.len(),
        evaluations,
        cache_hits,
        duplicate_candidates,
        copies: n_elites_copied.saturating_add(copy_plans),
        fallbacks,
    }
}

fn eval_ind_validation(
    ind: &SlimIndividual,
    x_val: &Matrix,
    y_val: &[f64],
    val_metric: &PreparedMetric<'_>,
    out: &mut SlimOutputState,
) -> Result<f64> {
    let blocks = ind
        .blocks
        .as_deref()
        .ok_or(SlimError::PredictionUnavailable(
            "validation-based early stopping requires reconstruct = true",
        ))?;
    if blocks.is_empty() {
        return Err(SlimError::InvalidInput(
            "cannot evaluate validation on an empty SLIM individual".into(),
        ));
    }
    let operator = ind.version.operator();
    for (i, block) in blocks.iter().enumerate() {
        accumulate_block_test_sem(
            &mut out.block_val_cache,
            block,
            x_val,
            operator,
            i == 0,
            &mut out.val_preds,
            &mut out.test_scratch,
        )?;
    }
    clamp_slice_in_place(&mut out.val_preds, CLAMP_MIN, CLAMP_MAX);
    Ok(val_metric.evaluate(y_val, &out.val_preds))
}

#[allow(clippy::too_many_arguments)]
fn finalize_generation<F>(
    ctx: &SlimRunContext<'_>,
    population: &SlimPopulation,
    gen_timing: (usize, f64),
    counts: SlimGenCounts,
    cache: &SlimExprCache,
    run_stats: Option<&mut RunStats>,
    out: &mut SlimOutputState,
    on_generation: &mut F,
) -> Result<(Vec<SlimIndividual>, Option<SlimIndividual>, ControlFlow<()>)>
where
    F: FnMut(SlimGenerationSnapshot<'_>, &GenerationStats) -> ControlFlow<()>,
{
    let (generation, timing) = gen_timing;
    let is_final = generation == ctx.config.n_iter;
    let n_elites = if is_final {
        0
    } else {
        effective_elites(ctx.config.elitism, ctx.config.n_elites)
    };
    let (elite_indices, best_idx) =
        get_best_indices(&population.fit, n_elites, ctx.config.minimization);

    let (elites, final_elite, elite_fit, elite_test_fit, has_test_preds, elite_nodes, should_stop) =
        if let (Some((x_val, y_val)), Some(val_metric)) = (ctx.val_pair, ctx.val_metric.as_ref()) {
            let gen_best = &population.individuals[best_idx];
            let val_fit = eval_ind_validation(gen_best, x_val, y_val, val_metric, out)?;
            let (is_new_best_val, stop) = out.es_state.record_generation(generation, val_fit);
            if is_new_best_val {
                out.best_val_elite = Some(gen_best.clone());
            }
            let elites = if is_final || stop {
                Vec::new()
            } else {
                let mut e = Vec::with_capacity(ctx.config.pop_size);
                e.extend(
                    elite_indices
                        .into_iter()
                        .map(|i| population.individuals[i].clone()),
                );
                e
            };
            let mut selected = match out.best_val_elite.take() {
                Some(elite) => elite,
                None => gen_best.clone(),
            };
            let (test_fit, has_preds) = eval_elite_test_and_preds(ctx, &selected, out)?;
            selected.test_fitness = test_fit;
            let fit = selected.fitness.unwrap_or(f64::NAN);
            let nodes = selected.nodes_count;
            out.best_val_elite = Some(selected);
            (elites, None, fit, test_fit, has_preds, nodes, stop)
        } else {
            let gen_fit = population.fit[best_idx];
            let (_, stop) = out.es_state.record_generation(generation, gen_fit);
            if is_final || stop {
                let mut best = population.individuals[best_idx].clone();
                let (test_fit, has_preds) = eval_elite_test_and_preds(ctx, &best, out)?;
                best.test_fitness = test_fit;
                let fit = best.fitness.unwrap_or(f64::NAN);
                let nodes = best.nodes_count;
                (
                    Vec::new(),
                    Some(best),
                    fit,
                    test_fit,
                    has_preds,
                    nodes,
                    stop,
                )
            } else {
                // The next generation appends its children to this buffer.
                let mut elites = Vec::with_capacity(ctx.config.pop_size);
                elites.extend(
                    elite_indices
                        .into_iter()
                        .map(|i| population.individuals[i].clone()),
                );
                let best_ref = elites.first().unwrap_or(&population.individuals[best_idx]);
                let (test_fit, has_preds) = eval_elite_test_and_preds(ctx, best_ref, out)?;
                let fit = best_ref.fitness.unwrap_or(f64::NAN);
                let nodes = best_ref.nodes_count;
                // Propagate evaluated test_fitness to the surviving best elite to skip re-eval.
                if let Some(first_elite) = elites.first_mut() {
                    first_elite.test_fitness = test_fit;
                }
                (elites, None, fit, test_fit, has_preds, nodes, stop)
            }
        };

    let report = GenerationReport {
        generation,
        timing,
        elite_fit,
        elite_test_fit,
        elite_nodes,
        pop_nodes: population.nodes_count,
    };
    report_generation(
        &ctx.report_cfg,
        out.log_writer.as_mut(),
        report,
        &population.fit,
        |_| population.semantic_diversity_with_pool(ctx.pool),
        || {
            population
                .individuals
                .iter()
                .map(|i| i.nodes_count)
                .collect()
        },
    )?;

    let best_ref = out
        .best_val_elite
        .as_ref()
        .or(final_elite.as_ref())
        .or_else(|| elites.first())
        .unwrap_or(&population.individuals[best_idx]);
    let min_entry_bytes = slim_min_cache_entry_bytes(ctx.x_train.n_rows());
    let stats_val = if run_stats.is_some() {
        Some(GenerationStats {
            generation,
            nominal_slots: counts.nominal_slots,
            generated_candidates: counts.nominal_slots,
            evaluations: counts.evaluations,
            sample_cases: counts.evaluations.saturating_mul(ctx.x_train.n_rows()),
            cache_hits: counts.cache_hits,
            duplicate_candidates: counts.duplicate_candidates,
            copies: counts.copies,
            retries: 0,
            fallbacks: counts.fallbacks,
            unique_graph_nodes: slim_unique_graph_nodes(best_ref, ctx.config.reconstruct),
            expanded_nodes: best_ref.nodes_count,
            pop_nodes: population.nodes_count,
            cache_entries: cache.len(),
            cache_bytes: cache.bytes(),
            cache_saturated: cache.is_saturated(min_entry_bytes),
            elapsed_secs: timing,
        })
    } else {
        None
    };
    let empty_stats = GenerationStats::default();
    let stats_ref = if let Some(rs) = run_stats {
        let s = stats_val.expect("stats built when run_stats is Some");
        rs.generations.push(s);
        rs.generations.last().unwrap_or(&empty_stats)
    } else {
        &empty_stats
    };
    let flow = on_generation(
        SlimGenerationSnapshot {
            generation,
            elite: best_ref,
            elite_test_fitness: elite_test_fit,
            elite_test_predictions: has_test_preds.then_some(out.elite_test_preds.as_slice()),
            pop_nodes: population.nodes_count,
            pop_size: population.individuals.len(),
            elapsed_secs: timing,
        },
        stats_ref,
    );

    let next_flow = if should_stop || flow.is_break() {
        ControlFlow::Break(())
    } else {
        ControlFlow::Continue(())
    };

    Ok((elites, final_elite, next_flow))
}

fn initialize_generation_zero<R: Rng>(
    ctx: &SlimRunContext<'_>,
    scratch_pool: &mut ScratchPool<SlimWorkerScratch>,
    rng: &mut R,
) -> Result<(SlimPopulation, f64, SlimGenCounts)> {
    let cfg = ctx.config;
    let start = Instant::now();
    let init_trees = initialize_trees(
        cfg.initializer,
        cfg.pop_size,
        cfg.init_depth,
        &ctx.spec,
        rng,
    );
    let n_trees = init_trees.len();
    let population = SlimPopulation::initialize_and_evaluate(
        init_trees,
        (ctx.x_train, ctx.y_train),
        ctx.eager_x_test,
        cfg,
        &ctx.train_metric,
        ctx.pool,
        scratch_pool,
    )?;
    let counts = SlimGenCounts {
        nominal_slots: n_trees,
        evaluations: n_trees,
        cache_hits: 0,
        duplicate_candidates: 0,
        copies: 0,
        fallbacks: 0,
    };
    Ok((population, start.elapsed().as_secs_f64(), counts))
}

fn evolve_generation<R: Rng>(
    ctx: &SlimRunContext<'_>,
    population: &SlimPopulation,
    elites: Vec<SlimIndividual>,
    evo: &mut SlimEvoState,
    rng: &mut R,
    collect_stats: bool,
) -> Result<(SlimPopulation, f64, SlimGenCounts)> {
    let cfg = ctx.config;
    let start = Instant::now();

    // Phase 1 (sequential): preserve exact ChaCha8Rng draw order and resolve cache hits.
    let n_elites_copied = elites.len();
    let n_offspring = cfg.pop_size.saturating_sub(n_elites_copied);
    let mut plans = Vec::with_capacity(n_offspring);
    let mut fallbacks = 0usize;
    for _ in 0..n_offspring {
        let (plan, is_fallback) = plan_offspring(population, ctx, &evo.cache, rng);
        plans.push(plan);
        if is_fallback {
            fallbacks += 1;
        }
    }

    let counts = if collect_stats {
        count_slim_plan_stats(&plans, &population.individuals, n_elites_copied, fallbacks)
    } else {
        SlimGenCounts::default()
    };

    // Phase 2 (parallel/sequential): evaluate cache misses, update train_agg, and score fitness
    // in a single fused L1-tiled pass using persistent per-worker scratch buffers.
    let n_train = ctx.x_train.n_rows();
    let min_entry_bytes = slim_min_cache_entry_bytes(n_train);
    let cache_has_room = evo.cache.has_room(min_entry_bytes);
    let parents = &population.individuals;
    let x_train = ctx.x_train;
    let y_train = ctx.y_train;
    let eager_x_test = ctx.eager_x_test;
    let train_metric = ctx.train_metric;
    let reconstruct = cfg.reconstruct;

    let built = if plans.is_empty() {
        Vec::new()
    } else {
        evo.scratch_pool.try_map(
            plans,
            ctx.pool,
            SlimWorkerScratch::new,
            |w, plan| match plan {
                OffspringPlan::Copy(p_idx) => {
                    let mut child = parents[p_idx].clone_as_offspring(reconstruct);
                    if child.fitness.is_none() {
                        if let Some(agg) = child.train_agg_slice() {
                            child.fitness = Some(eval_clamped_slice(
                                agg,
                                y_train,
                                &train_metric,
                                &mut w.clamp_buf,
                            ));
                        }
                    }
                    Ok((child, CacheUpdate::None))
                }
                OffspringPlan::Deflate { p_idx, remove_idx } => {
                    let child = parents[p_idx].without_block(
                        remove_idx,
                        reconstruct,
                        y_train,
                        &train_metric,
                        &mut w.clamp_buf,
                    );
                    Ok((child, CacheUpdate::None))
                }
                OffspringPlan::Inflate {
                    p_idx,
                    block,
                    cached_t1,
                    cached_t2,
                } => {
                    let parent = &parents[p_idx];
                    let (train_block_sem, cache_update) = eval_train_delta_block(
                        &block,
                        cached_t1,
                        cached_t2,
                        x_train,
                        cache_has_room,
                        &mut w.eval,
                        &mut w.tmp_buf,
                    )?;
                    let test_block_sem = match (parent.test_semantics(), eager_x_test) {
                        (Some(_), Some(xt)) => {
                            Some(block.eval_with_scratch(xt, &mut w.eval, &mut w.tmp_buf)?)
                        }
                        _ => None,
                    };
                    let child = parent.with_inflated_block(
                        InflatedBlock {
                            block,
                            train_sem: train_block_sem,
                            test_sem: test_block_sem,
                        },
                        reconstruct,
                        y_train,
                        &train_metric,
                        &mut w.clamp_buf,
                    );
                    Ok((child, cache_update))
                }
            },
        )?
    };

    // Phase 3 (sequential): insert new cache entries in deterministic plan order and assemble.
    let mut offs = elites;
    for (child, cache_update) in built {
        match cache_update {
            CacheUpdate::None => {}
            CacheUpdate::One(expr, sem) => {
                let bytes = cache_entry_bytes(&expr, sem.len());
                evo.cache.insert_owned(expr, sem, bytes);
            }
            CacheUpdate::Two(expr1, sem1, expr2, sem2) => {
                let bytes1 = cache_entry_bytes(&expr1, sem1.len());
                evo.cache.insert_owned(expr1, sem1, bytes1);
                let bytes2 = cache_entry_bytes(&expr2, sem2.len());
                evo.cache.insert_owned(expr2, sem2, bytes2);
            }
        }
        offs.push(child);
    }
    offs.truncate(cfg.pop_size);

    let next_pop = SlimPopulation::new(offs);
    Ok((next_pop, start.elapsed().as_secs_f64(), counts))
}

fn build_run_info(config: &SlimConfig) -> RunInfo {
    RunInfo {
        algo: config.slim_version.as_str().to_string(),
        run_id: new_run_id(config.seed),
        dataset_name: config.dataset_name.clone(),
    }
}

/// Observe a training-only run with a maximum block count including the base.
pub fn slim_block_limit(
    x: &Matrix,
    y: &[f64],
    config: &SlimConfig,
    limit: std::num::NonZeroUsize,
    mut observer: impl FnMut(SlimGenerationSnapshot<'_>),
) -> Result<SlimIndividual> {
    slim_inner(
        x,
        y,
        None,
        None,
        None,
        config,
        false,
        false,
        |snap, _| {
            observer(snap);
            ControlFlow::Continue(())
        },
        limit.get(),
    )
    .map(|(elite, _)| elite)
}

#[allow(clippy::too_many_arguments)]
fn slim_inner<F>(
    x_train: &Matrix,
    y_train: &[f64],
    validation_data: Option<(&Matrix, &[f64])>,
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &SlimConfig,
    record_test: bool,
    collect_stats: bool,
    mut on_generation: F,
    block_limit: usize,
) -> Result<(SlimIndividual, RunStats)>
where
    F: FnMut(SlimGenerationSnapshot<'_>, &GenerationStats) -> ControlFlow<()>,
{
    config.validate(x_train, y_train, x_test, y_test)?;
    let is_cls = config.fitness_function.is_binary_classification();
    let training_split = ResolvedTrainingSplit::prepare(
        x_train,
        y_train,
        validation_data,
        &config.early_stopping,
        config.seed,
        is_cls,
    )?;
    if validation_data.is_some() && !config.reconstruct {
        return Err(SlimError::InvalidConfig(
            "validation-based early stopping in SLIM requires reconstruct = true".into(),
        ));
    }
    let (eff_x_train, eff_y_train, val_pair) = training_split.parts();

    let test_pair = resolve_test_pair(config.test_elite, x_test, y_test);
    let test_elite = test_pair.is_some();
    let eager_x_test = test_pair.and_then(|(xt, _)| (!config.reconstruct).then_some(xt));
    let log_path = active_log_path(config.log_path.as_deref(), config.log_level);
    let needs_per_gen_test = config.verbose || log_path.is_some() || record_test;

    let pool = cached_thread_pool(config.n_jobs)?;
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let run_info = build_run_info(config);
    let ctx = SlimRunContext {
        block_limit,
        x_train: eff_x_train,
        y_train: eff_y_train,
        val_pair,
        val_metric: val_pair.map(|(_, yv)| PreparedMetric::prepare(&config.fitness_function, yv)),
        test_pair,
        eager_x_test,
        needs_per_gen_test,
        spec: TreeSpec {
            functions: &config.tree_functions,
            n_features: eff_x_train.n_cols(),
            constants: &config.tree_constants,
            prob_const: config.prob_const,
        },
        config,
        p_deflate: 1.0 - config.p_inflate,
        train_metric: PreparedMetric::prepare(&config.fitness_function, eff_y_train),
        test_metric: test_pair.map(|(_, yt)| PreparedMetric::prepare(&config.fitness_function, yt)),
        pool: pool.as_deref(),
        report_cfg: ReportConfig {
            log_path: config.log_path.as_deref(),
            log_level: config.log_level,
            verbose: config.verbose,
            seed: config.seed,
            run_info: &run_info,
        },
    };
    let mut evo = SlimEvoState {
        cache: SlimExprCache::new(EXPR_CACHE_MAX_ENTRIES, SlimExprCache::DEFAULT_MAX_BYTES),
        scratch_pool: ScratchPool::new(),
    };
    let mut out = SlimOutputState {
        log_writer: match log_path {
            Some(path) => GenerationLogWriter::open(path, config.log_level)?,
            None => None,
        },
        test_scratch: TestEvalScratch::new(),
        block_test_cache: HashMap::with_hasher(FxBuildHasher::default()),
        elite_test_preds: Vec::new(),
        last_elite: LastEliteTestIdentity::None,
        block_val_cache: HashMap::with_hasher(FxBuildHasher::default()),
        val_preds: Vec::new(),
        best_val_elite: None,
        es_state: EarlyStoppingState::new(
            &config.early_stopping,
            config.minimization,
            val_pair.is_some(),
        ),
    };
    let mut run_stats = RunStats::default();

    let (mut population, gen0_timing, gen0_counts) =
        initialize_generation_zero(&ctx, &mut evo.scratch_pool, &mut rng)?;
    let (mut elites, mut final_elite, flow) = finalize_generation(
        &ctx,
        &population,
        (0, gen0_timing),
        gen0_counts,
        &evo.cache,
        collect_stats.then_some(&mut run_stats),
        &mut out,
        &mut on_generation,
    )?;

    if flow.is_continue() {
        for generation in 1..=config.n_iter {
            let (next_pop, gen_timing, gen_counts) =
                evolve_generation(&ctx, &population, elites, &mut evo, &mut rng, collect_stats)?;
            population = next_pop;
            let (next_elites, maybe_elite, step) = finalize_generation(
                &ctx,
                &population,
                (generation, gen_timing),
                gen_counts,
                &evo.cache,
                collect_stats.then_some(&mut run_stats),
                &mut out,
                &mut on_generation,
            )?;
            elites = next_elites;
            if maybe_elite.is_some() {
                final_elite = maybe_elite;
            }
            if step.is_break() {
                break;
            }
        }
    }

    let mut elite = out
        .best_val_elite
        .take()
        .or(final_elite)
        .unwrap_or_else(|| {
            let (_, best_idx) = get_best_indices(&population.fit, 0, config.minimization);
            population.individuals[best_idx].clone()
        });

    if let Some((x_test, y_test)) = test_pair {
        if let Some(test_metric) = ctx.test_metric.as_ref() {
            if config.reconstruct {
                elite.populate_test_semantics_and_fitness(
                    x_test,
                    y_test,
                    test_metric,
                    &mut out.test_scratch.scratch,
                    &mut out.test_scratch.tmp_buf,
                )?;
            } else if elite.test_fitness.is_none() {
                elite.evaluate_test_fitness(y_test, test_metric);
            }
        }
    }
    elite.n_features = Some(eff_x_train.n_cols());

    if let Some(mut writer) = out.log_writer {
        writer.flush()?;
    }
    write_settings_if_logged(
        config.log_path.as_deref(),
        config.log_level,
        &run_info.run_id,
        &config.settings_snapshot(test_elite),
    )?;
    out.es_state.apply_to_run_stats(&mut run_stats);
    Ok((elite, run_stats))
}

/// Runs the SLIM-GSGP evolutionary algorithm and returns the best individual from the final generation.
///
/// The returned elite carries `n_features = Some(x_train.n_cols())` so subsequent
/// [`SlimIndividual::predict`] and [`SlimIndividual::evaluate`] calls reject matrices with
/// mismatched feature counts.
///
/// When CSV logging is enabled at [`LogLevel::Diversity`](crate::types::LogLevel::Diversity) or
/// [`LogLevel::Full`](crate::types::LogLevel::Full), population semantic diversity is computed
/// over aggregated semantics clamped to `[CLAMP_MIN, CLAMP_MAX]` (`[-1e12, 1e12]`) to prevent
/// `inf - inf = NaN` distances under multiplicative variants.
pub fn slim(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &SlimConfig,
) -> Result<SlimIndividual> {
    slim_inner(
        x_train,
        y_train,
        None,
        x_test,
        y_test,
        config,
        false,
        false,
        |_, _| ControlFlow::Continue(()),
        usize::MAX,
    )
    .map(|(elite, _)| elite)
}

/// Runs SLIM-GSGP and invokes `on_generation` sequentially after each generation `0..=n_iter`.
///
/// Produces bit-identical evolution and final elite to [`slim`], including across `n_jobs = 1`
/// and `n_jobs > 1`. When `record_test` is `true` and test evaluation is active
/// (`config.test_elite && x_test.is_some() && y_test.is_some()`), evaluates the generation elite's
/// test fitness on every generation and supplies it in
/// [`SlimGenerationSnapshot::elite_test_fitness`].
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`](crate::types::SlimError::InvalidConfig),
/// [`SlimError::InvalidInput`](crate::types::SlimError::InvalidInput), or
/// [`SlimError::ShapeMismatch`](crate::types::SlimError::ShapeMismatch) if inputs or `config` fail
/// validation, or [`SlimError::Io`](crate::types::SlimError::Io) if CSV logging fails.
pub fn slim_with_observer<F>(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &SlimConfig,
    record_test: bool,
    mut on_generation: F,
) -> Result<SlimIndividual>
where
    F: FnMut(SlimGenerationSnapshot<'_>),
{
    slim_inner(
        x_train,
        y_train,
        None,
        x_test,
        y_test,
        config,
        record_test,
        false,
        |snap, _| {
            on_generation(snap);
            ControlFlow::Continue(())
        },
        usize::MAX,
    )
    .map(|(elite, _)| elite)
}

/// Runs SLIM-GSGP and returns `(elite, RunStats)` covering all completed generations.
pub fn slim_with_stats(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &SlimConfig,
) -> Result<(SlimIndividual, RunStats)> {
    slim_inner(
        x_train,
        y_train,
        None,
        x_test,
        y_test,
        config,
        false,
        true,
        |_, _| ControlFlow::Continue(()),
        usize::MAX,
    )
}

/// Runs SLIM-GSGP, invoking `on_generation` with both snapshot and [`GenerationStats`]
/// after each generation `0..=n_iter` until completion or `ControlFlow::Break(())`.
pub fn slim_with_observer_and_stats<F>(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &SlimConfig,
    record_test: bool,
    on_generation: F,
) -> Result<(SlimIndividual, RunStats)>
where
    F: FnMut(SlimGenerationSnapshot<'_>, &GenerationStats) -> ControlFlow<()>,
{
    slim_inner(
        x_train,
        y_train,
        None,
        x_test,
        y_test,
        config,
        record_test,
        true,
        on_generation,
        usize::MAX,
    )
}

/// Runs SLIM-GSGP with an optional pre-split validation set, invoking `on_generation` with both
/// snapshot and [`GenerationStats`] after each generation until completion, early stopping, or
/// `ControlFlow::Break(())`.
#[allow(clippy::too_many_arguments)]
pub fn slim_with_validation_and_observer_and_stats<F>(
    x_train: &Matrix,
    y_train: &[f64],
    validation_data: Option<(&Matrix, &[f64])>,
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &SlimConfig,
    record_test: bool,
    on_generation: F,
) -> Result<(SlimIndividual, RunStats)>
where
    F: FnMut(SlimGenerationSnapshot<'_>, &GenerationStats) -> ControlFlow<()>,
{
    slim_inner(
        x_train,
        y_train,
        validation_data,
        x_test,
        y_test,
        config,
        record_test,
        true,
        on_generation,
        usize::MAX,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logger::settings_log_path;
    use crate::tree::ExprNode;
    use crate::types::{default_constants, FunctionOp, LogLevel};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "slim_gsgp_engine_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn bin(op: FunctionOp, left: ExprNode, right: ExprNode) -> ExprNode {
        ExprNode::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    #[test]
    fn inflate_and_deflate_preserve_base_block_and_exact_semantics() {
        let x_train =
            Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, -1.0], vec![0.5, 4.0]]).unwrap();
        let y_train = [0.0, 0.0, 0.0];
        let x_test = Matrix::from_rows(&[vec![2.0, 0.5], vec![-1.0, 3.0]]).unwrap();
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = TreeSpec {
            functions: &funcs,
            n_features: 2,
            constants: &consts,
            prob_const: 0.2,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(19);

        let base_expr = bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Terminal(1),
        );
        let cfg = SlimConfig {
            slim_version: SlimVersion::MulAbs,
            init_depth: 3,
            reconstruct: true,
            ..SlimConfig::default()
        };
        let prepared = PreparedMetric::prepare(&cfg.fitness_function, &y_train);
        let pop = SlimPopulation::initialize(
            vec![base_expr.clone()],
            &x_train,
            &y_train,
            Some(&x_test),
            &cfg,
            None,
        )
        .unwrap();
        let p0 = &pop.individuals[0];

        let b1 = sample_delta_block(p0.version, 0.3, cfg.init_depth, &spec, &mut rng);
        let p1 = p0
            .with_appended_block(b1, &x_train, &y_train, &prepared, Some(&x_test), true)
            .unwrap();
        assert_eq!(p1.size, 2);
        assert_eq!(p1.nodes_collection.len(), 2);
        assert_eq!(
            p1.nodes_count,
            p1.nodes_collection.iter().sum::<usize>() + 1
        );
        assert_eq!(
            p1.predict(&x_train).unwrap(),
            p1.aggregated_train_semantics().unwrap()
        );
        assert_eq!(
            p1.predict(&x_test).unwrap(),
            p1.aggregated_test_semantics().unwrap()
        );

        let b2 = sample_delta_block(p1.version, 0.7, cfg.init_depth, &spec, &mut rng);
        let p2 = p1
            .with_appended_block(b2, &x_train, &y_train, &prepared, Some(&x_test), true)
            .unwrap();
        assert_eq!(p2.size, 3);
        assert_eq!(
            p2.predict(&x_train).unwrap(),
            p2.aggregated_train_semantics().unwrap()
        );
        assert_eq!(
            p2.predict(&x_test).unwrap(),
            p2.aggregated_test_semantics().unwrap()
        );

        let mut clamp_buf = Vec::new();
        let remove_idx = rng.gen_range(1..p2.size);
        let deflated = p2.without_block(remove_idx, true, &y_train, &prepared, &mut clamp_buf);
        assert_eq!(deflated.size, 2);
        // Block 0 (base GP tree) is never removed by deflate.
        assert_eq!(
            *deflated.blocks.as_ref().unwrap()[0],
            SlimBlock::Base(base_expr)
        );
        assert_eq!(
            deflated.predict(&x_train).unwrap(),
            deflated.aggregated_train_semantics().unwrap()
        );
        assert_eq!(
            deflated.predict(&x_test).unwrap(),
            deflated.aggregated_test_semantics().unwrap()
        );
    }

    #[test]
    fn reconstruct_and_parallel_modes_match_bit_for_bit_across_variants_and_logging() {
        let dir = temp_dir("bit_exact_logging");
        let x_train = Matrix::from_rows(&[
            vec![1.0, -2.0, 0.5],
            vec![3.0, 0.25, -1.5],
            vec![-0.5, 4.0, 2.0],
            vec![2.25, -1.0, 0.75],
            vec![-2.0, 1.5, 3.0],
            vec![0.0, -0.5, -2.5],
        ])
        .unwrap();
        let y_train = [1.5, -2.0, 3.25, 0.5, -1.0, 2.0];
        let x_test = Matrix::from_rows(&[vec![1.5, -0.5, 1.0], vec![-1.0, 2.5, -0.75]]).unwrap();
        let y_test = [0.75, -1.25];

        for version in [
            SlimVersion::PlusSig2,
            SlimVersion::MulSig2,
            SlimVersion::PlusSig1,
            SlimVersion::MulSig1,
            SlimVersion::PlusAbs,
            SlimVersion::MulAbs,
        ] {
            let base_cfg = SlimConfig {
                slim_version: version,
                pop_size: 18,
                n_iter: 10,
                init_depth: 3,
                max_depth: Some(12),
                p_inflate: 0.6,
                reconstruct: true,
                test_elite: true,
                n_jobs: 1,
                seed: 123,
                verbose: false,
                ..SlimConfig::default()
            };
            let recon_1t =
                slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &base_cfg).unwrap();
            assert_eq!(recon_1t.n_features, Some(x_train.n_cols()));

            let mut par_cfg = base_cfg.clone();
            par_cfg.n_jobs = 4;
            let recon_4t =
                slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &par_cfg).unwrap();

            let mut no_recon_cfg = base_cfg.clone();
            no_recon_cfg.reconstruct = false;
            let no_recon_1t = slim(
                &x_train,
                &y_train,
                Some(&x_test),
                Some(&y_test),
                &no_recon_cfg,
            )
            .unwrap();

            // Active CSV logging triggers per-generation elite test evaluation via predict();
            // verify it matches lazy final evaluation bit-for-bit and writes settings with algo/verbose.
            let tag = version
                .as_str()
                .replace('*', "_mul_")
                .replace('+', "_plus_");
            let log_basic_path = dir.join(format!("{tag}_basic.csv"));
            let mut logged_basic_cfg = base_cfg.clone();
            logged_basic_cfg.log_path = Some(log_basic_path.clone());
            logged_basic_cfg.log_level = LogLevel::Basic;
            logged_basic_cfg.verbose = false;
            let logged_1t = slim(
                &x_train,
                &y_train,
                Some(&x_test),
                Some(&y_test),
                &logged_basic_cfg,
            )
            .unwrap();

            let log_full_1t_path = dir.join(format!("{tag}_full_1t.csv"));
            let log_full_4t_path = dir.join(format!("{tag}_full_4t.csv"));
            let mut full_1t_cfg = base_cfg.clone();
            full_1t_cfg.log_path = Some(log_full_1t_path.clone());
            full_1t_cfg.log_level = LogLevel::Full;
            let full_1t = slim(
                &x_train,
                &y_train,
                Some(&x_test),
                Some(&y_test),
                &full_1t_cfg,
            )
            .unwrap();

            let mut full_4t_cfg = full_1t_cfg;
            full_4t_cfg.log_path = Some(log_full_4t_path.clone());
            full_4t_cfg.n_jobs = 4;
            let full_4t = slim(
                &x_train,
                &y_train,
                Some(&x_test),
                Some(&y_test),
                &full_4t_cfg,
            )
            .unwrap();

            assert_eq!(
                recon_1t.fitness.unwrap().to_bits(),
                recon_4t.fitness.unwrap().to_bits(),
                "{version}: 1t vs 4t train fitness"
            );
            assert_eq!(
                recon_1t.test_fitness.unwrap().to_bits(),
                recon_4t.test_fitness.unwrap().to_bits(),
                "{version}: 1t vs 4t test fitness"
            );
            assert_eq!(
                recon_1t.blocks, recon_4t.blocks,
                "{version}: 1t vs 4t blocks"
            );

            assert_eq!(
                recon_1t.fitness.unwrap().to_bits(),
                no_recon_1t.fitness.unwrap().to_bits(),
                "{version}: reconstruct=true vs false train fitness"
            );
            assert_eq!(
                recon_1t.test_fitness.unwrap().to_bits(),
                no_recon_1t.test_fitness.unwrap().to_bits(),
                "{version}: reconstruct=true vs false test fitness"
            );

            // Per-gen logged test evaluation must match lazy evaluation bit-for-bit.
            assert_eq!(
                recon_1t.fitness.unwrap().to_bits(),
                logged_1t.fitness.unwrap().to_bits(),
                "{version}: logged vs unlogged train fitness"
            );
            assert_eq!(
                recon_1t.test_fitness.unwrap().to_bits(),
                logged_1t.test_fitness.unwrap().to_bits(),
                "{version}: logged per-gen vs lazy test fitness"
            );
            assert_eq!(
                recon_1t.blocks, logged_1t.blocks,
                "{version}: logged vs unlogged blocks"
            );
            assert_eq!(
                full_1t.test_fitness.unwrap().to_bits(),
                full_4t.test_fitness.unwrap().to_bits(),
                "{version}: full logged 1t vs 4t test fitness"
            );

            // Verify logged Basic CSV final row matches elite test fitness and settings record includes algo & verbose.
            let basic_csv = fs::read_to_string(&log_basic_path).unwrap();
            let basic_lines: Vec<&str> = basic_csv.lines().filter(|l| !l.is_empty()).collect();
            assert_eq!(basic_lines.len(), base_cfg.n_iter + 1);
            let last_cols: Vec<&str> = basic_lines.last().unwrap().split(',').collect();
            let logged_final_test: f64 = last_cols[8].parse().unwrap();
            assert_eq!(
                logged_final_test.to_bits(),
                recon_1t.test_fitness.unwrap().to_bits(),
                "{version}: CSV final row test fitness mismatch"
            );

            let settings_csv = fs::read_to_string(settings_log_path(&log_basic_path)).unwrap();
            assert!(settings_csv.contains("\"\"algo\"\""));
            assert!(settings_csv.contains("\"\"verbose\"\":false"));

            // Verify Full CSV diversity column matches bit-for-bit between 1t and 4t.
            let full_1t_csv = fs::read_to_string(&log_full_1t_path).unwrap();
            let full_4t_csv = fs::read_to_string(&log_full_4t_path).unwrap();
            let f1_lines: Vec<&str> = full_1t_csv.lines().filter(|l| !l.is_empty()).collect();
            let f4_lines: Vec<&str> = full_4t_csv.lines().filter(|l| !l.is_empty()).collect();
            assert_eq!(f1_lines.len(), f4_lines.len());
            for (l1, l4) in f1_lines.iter().zip(f4_lines.iter()) {
                let c1: Vec<&str> = l1.split(',').collect();
                let c4: Vec<&str> = l4.split(',').collect();
                assert_eq!(
                    c1[10], c4[10],
                    "{version}: 1t vs 4t semantic diversity mismatch"
                );
                assert_eq!(c1[11], c4[11], "{version}: 1t vs 4t fit_std mismatch");
            }

            assert_eq!(
                recon_1t.predict(&x_test).unwrap(),
                recon_1t.aggregated_test_semantics().unwrap(),
                "{version}: lazy final test_semantics must match predict"
            );
            assert_eq!(
                recon_1t.aggregated_test_semantics().unwrap(),
                no_recon_1t.aggregated_test_semantics().unwrap(),
                "{version}: lazy vs eager aggregated_test_semantics"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn slim_with_observer_matches_slim_and_parallel_bit_for_bit() {
        let x_train = Matrix::from_rows(&[
            vec![1.0, -2.0, 0.5],
            vec![3.0, 0.25, -1.5],
            vec![-0.5, 4.0, 2.0],
            vec![2.25, -1.0, 0.75],
            vec![-2.0, 1.5, 3.0],
            vec![0.0, -0.5, -2.5],
        ])
        .unwrap();
        let y_train = [1.5, -2.0, 3.25, 0.5, -1.0, 2.0];
        let x_test = Matrix::from_rows(&[vec![1.5, -0.5, 1.0], vec![-1.0, 2.5, -0.75]]).unwrap();
        let y_test = [0.75, -1.25];

        for elitism in [true, false] {
            let base_cfg = SlimConfig {
                slim_version: SlimVersion::PlusSig2,
                pop_size: 16,
                n_iter: 8,
                elitism,
                init_depth: 3,
                max_depth: Some(12),
                p_inflate: 0.5,
                reconstruct: true,
                test_elite: true,
                n_jobs: 1,
                seed: 77,
                verbose: false,
                ..SlimConfig::default()
            };

            let base = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &base_cfg).unwrap();

            let mut snaps_1t = Vec::new();
            let obs_1t = slim_with_observer(
                &x_train,
                &y_train,
                Some(&x_test),
                Some(&y_test),
                &base_cfg,
                true,
                |snap| {
                    snaps_1t.push((
                        snap.generation,
                        snap.elite.fitness.unwrap().to_bits(),
                        snap.elite_test_fitness.map(f64::to_bits),
                        snap.elite.blocks.clone(),
                    ));
                },
            )
            .unwrap();

            assert_eq!(snaps_1t.len(), base_cfg.n_iter + 1);
            let gens: Vec<usize> = snaps_1t.iter().map(|s| s.0).collect();
            assert_eq!(gens, (0..=base_cfg.n_iter).collect::<Vec<_>>());
            assert!(snaps_1t.iter().all(|s| s.2.is_some()));

            assert_eq!(
                obs_1t.fitness.unwrap().to_bits(),
                base.fitness.unwrap().to_bits(),
                "elitism={elitism}: observer vs slim train fitness"
            );
            assert_eq!(
                obs_1t.test_fitness.unwrap().to_bits(),
                base.test_fitness.unwrap().to_bits(),
                "elitism={elitism}: observer vs slim test fitness"
            );
            assert_eq!(obs_1t.blocks, base.blocks, "elitism={elitism}: blocks");
            assert_eq!(obs_1t.n_features, base.n_features);
            assert_eq!(
                obs_1t.aggregated_test_semantics(),
                base.aggregated_test_semantics()
            );

            let last = snaps_1t.last().unwrap();
            assert_eq!(last.1, base.fitness.unwrap().to_bits());
            assert_eq!(last.2, Some(base.test_fitness.unwrap().to_bits()));
            assert_eq!(last.3, base.blocks);

            let mut par_cfg = base_cfg.clone();
            par_cfg.n_jobs = 4;
            let mut snaps_4t = Vec::new();
            let obs_4t = slim_with_observer(
                &x_train,
                &y_train,
                Some(&x_test),
                Some(&y_test),
                &par_cfg,
                true,
                |snap| {
                    snaps_4t.push((
                        snap.generation,
                        snap.elite.fitness.unwrap().to_bits(),
                        snap.elite_test_fitness.map(f64::to_bits),
                        snap.elite.blocks.clone(),
                    ));
                },
            )
            .unwrap();

            assert_eq!(
                obs_4t.fitness.unwrap().to_bits(),
                base.fitness.unwrap().to_bits(),
                "elitism={elitism}: 4t train fitness"
            );
            assert_eq!(
                obs_4t.test_fitness.unwrap().to_bits(),
                base.test_fitness.unwrap().to_bits(),
                "elitism={elitism}: 4t test fitness"
            );
            assert_eq!(obs_4t.blocks, base.blocks);
            assert_eq!(snaps_1t, snaps_4t, "elitism={elitism}: 1t vs 4t snapshots");

            // When record_test is false (and verbose/logging off), per-gen test fitness is skipped.
            let mut no_test_snaps = Vec::new();
            let obs_no_test = slim_with_observer(
                &x_train,
                &y_train,
                Some(&x_test),
                Some(&y_test),
                &base_cfg,
                false,
                |snap| {
                    no_test_snaps.push((snap.generation, snap.elite_test_fitness));
                },
            )
            .unwrap();
            assert_eq!(no_test_snaps.len(), base_cfg.n_iter + 1);
            assert!(no_test_snaps.iter().all(|(_, tf)| tf.is_none()));
            assert_eq!(
                obs_no_test.test_fitness.unwrap().to_bits(),
                base.test_fitness.unwrap().to_bits()
            );
        }
    }

    #[test]
    fn block_test_cache_reuses_live_blocks_prunes_dead_and_caps_entries() {
        let x_test = Matrix::from_rows(&[vec![1.0, 2.0], vec![-0.5, 3.0]]).unwrap();
        let mut cache: BlockTestCache = HashMap::with_hasher(FxBuildHasher::default());
        let mut preds = Vec::new();
        let mut scratch = TestEvalScratch::new();

        // Insert dead Weak entries above prune threshold; next miss must prune them.
        for i in 0..=BLOCK_TEST_CACHE_PRUNE_THRESHOLD {
            let dead = Arc::new(SlimBlock::Base(ExprNode::Constant(i as f64)));
            accumulate_block_test_sem(
                &mut cache,
                &dead,
                &x_test,
                SlimOperator::Sum,
                true,
                &mut preds,
                &mut scratch,
            )
            .unwrap();
        }
        assert_eq!(cache.len(), BLOCK_TEST_CACHE_PRUNE_THRESHOLD + 1);

        let fresh = Arc::new(SlimBlock::Base(ExprNode::Constant(42.0)));
        accumulate_block_test_sem(
            &mut cache,
            &fresh,
            &x_test,
            SlimOperator::Sum,
            true,
            &mut preds,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(preds, vec![42.0, 42.0]);
        assert_eq!(cache.len(), 1);

        // Live entries past BLOCK_TEST_CACHE_MAX_ENTRIES are capped without failing evaluation.
        let mut live = Vec::with_capacity(BLOCK_TEST_CACHE_MAX_ENTRIES + 8);
        live.push(fresh);
        for i in 0..(BLOCK_TEST_CACHE_MAX_ENTRIES + 4) {
            let block = Arc::new(SlimBlock::Base(ExprNode::Constant(i as f64)));
            accumulate_block_test_sem(
                &mut cache,
                &block,
                &x_test,
                SlimOperator::Sum,
                true,
                &mut preds,
                &mut scratch,
            )
            .unwrap();
            assert_eq!(preds, vec![i as f64, i as f64]);
            live.push(block);
        }
        assert_eq!(cache.len(), BLOCK_TEST_CACHE_MAX_ENTRIES);
    }
}
