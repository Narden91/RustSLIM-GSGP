use super::block::{
    accumulate_slice_in_place, combine_scaled_sum_and_eval_into, dispatch_avx2,
    eval_block_and_inflate_fused, eval_clamped_slice, eval_delta_block_from_sources_into,
    scale_slice_in_place, AggTarget, DeltaTreeSource, SlimBlock,
};
use super::config::{SlimConfig, SlimStepStrategy};
use super::individual::{InflatedBlock, SlimIndividual};
use super::population::{semantic_diversity_from_slice, SlimWorkerScratch};
use crate::algorithms::common::{
    active_log_path, dedup_exprs, effective_elites, emit_generation_and_observe, resolve_test_pair,
    write_settings_if_logged, BoundedExprCache, BufferPool, EarlyStoppingState, FxHasher,
    GenerationEmit, GenerationObserver, GenerationReport, GenerationSnapshot, GenerationStats,
    ReportConfig, ResolvedTrainingSplit, RunOptions, RunOutcome, RunStats, ScratchPool,
    LARGE_N_FINE_GRAIN_ROWS, SEMANTIC_CACHE_MAX_ROWS,
};
use crate::fitness::PreparedMetric;
use crate::functions::clamp_slice_in_place;
use crate::logger::{GenerationLogWriter, RunInfo};
use crate::selection::{get_best_indices, tournament_select_index};
use crate::tree::{
    create_grow_random_tree_with_options, initialize_trees_with_options, EvalScratch, ExprKey,
    ExprNode, TreeGrowOptions, TreeSpec,
};
use crate::types::{Matrix, Result, SlimError, SlimOperator, SlimVersion, CLAMP_MAX, CLAMP_MIN};
use crate::utils::{cached_thread_pool, new_run_id, sample_uniform};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::{Arc, Weak};
use std::time::Instant;

const EXPR_CACHE_MAX_ENTRIES: usize = 4_096;
/// Admit only shallow depth-<=2 trees (`node_count <= 3`, 62-98% of Grow draws) to cross-gen
/// semantic cache so one-off deep trees do not evict/block high-reuse entries under the 4 MiB cap.
const CACHE_ADMIT_MAX_NODES: usize = 3;
/// Cap transient within-generation shared-tree deduplication memory at 32 MiB.
const SHARED_DEDUP_MAX_BYTES: usize = 32 * 1024 * 1024;
const BLOCK_TEST_CACHE_PRUNE_THRESHOLD: usize = 4_096;
const BLOCK_TEST_CACHE_MAX_ENTRIES: usize = 8_192;
const MIN_DELTA_NORM_SQ: f64 = 1e-30;
const FAST_SCALE_MAX: f64 = 1e140;
const FAST_SCALE_MIN: f64 = 1e-140;

type FxBuildHasher = BuildHasherDefault<FxHasher>;
type BlockTestCache = HashMap<usize, (Weak<SlimBlock>, Vec<f64>), FxBuildHasher>;
type SlimExprCache = BoundedExprCache<Arc<Vec<f64>>>;

#[inline]
fn cache_entry_bytes(expr: &ExprNode, vec_len: usize) -> usize {
    vec_len
        .saturating_mul(std::mem::size_of::<f64>())
        .saturating_add(expr.estimated_heap_bytes())
}

/// Read-only per-generation best-individual snapshot passed to [`slim_run`] observers.
pub type SlimGenerationSnapshot<'a> = GenerationSnapshot<'a, SlimIndividual>;

/// Compact structural/fitness metadata shared across `SlimIndividual` and `SlimIndF32`.
#[derive(Clone, Copy)]
pub(super) struct SlimIndMeta {
    pub(super) size: usize,
    pub(super) depth: usize,
    pub(super) nodes_count: usize,
    pub(super) fitness: Option<f64>,
    pub(super) test_fitness: Option<f64>,
}

/// Uniform individual interface implemented by `SlimIndividual` (`f64`) and `SlimIndF32` (`f32`).
pub(super) trait SlimInd: Clone + Send + Sync {
    type Scalar: Copy + Send + Sync;

    fn empty_placeholder(version: SlimVersion) -> Self;
    fn meta(&self) -> SlimIndMeta;
    fn set_test_fitness(&mut self, tf: Option<f64>);
    fn predicted_depth_with(&self, block: &SlimBlock) -> usize;
    fn take_unique_train_agg(&mut self) -> Option<Vec<Self::Scalar>>;
    fn reclaim_buffers(self, pool: &mut BufferPool<Self::Scalar>);
    fn clone_as_offspring(&self, reconstruct: bool) -> Self;
    fn to_slim_individual(&self, n_features: usize, copy_sems: bool) -> SlimIndividual;
}

impl SlimInd for SlimIndividual {
    type Scalar = f64;

    fn empty_placeholder(version: SlimVersion) -> Self {
        SlimIndividual::empty_placeholder(version)
    }

    #[inline]
    fn meta(&self) -> SlimIndMeta {
        SlimIndMeta {
            size: self.size,
            depth: self.depth,
            nodes_count: self.nodes_count,
            fitness: self.fitness,
            test_fitness: self.test_fitness,
        }
    }

    #[inline]
    fn set_test_fitness(&mut self, tf: Option<f64>) {
        self.test_fitness = tf;
    }

    #[inline]
    fn predicted_depth_with(&self, block: &SlimBlock) -> usize {
        SlimIndividual::predicted_depth_with(self, block)
    }

    #[inline]
    fn take_unique_train_agg(&mut self) -> Option<Vec<f64>> {
        SlimIndividual::take_unique_train_agg(self)
    }

    fn reclaim_buffers(self, pool: &mut BufferPool<f64>) {
        SlimIndividual::reclaim_buffers(self, pool);
    }

    fn clone_as_offspring(&self, reconstruct: bool) -> Self {
        SlimIndividual::clone_as_offspring(self, reconstruct)
    }

    fn to_slim_individual(&self, _n_features: usize, _copy_sems: bool) -> SlimIndividual {
        self.clone()
    }
}

/// Shared population container used across `f64` and `f32` SLIM generations.
pub(super) struct PopState<I> {
    pub(super) individuals: Vec<I>,
    pub(super) fits: Vec<f64>,
    pub(super) nodes_count: usize,
}

impl<I: SlimInd> PopState<I> {
    fn new(individuals: Vec<I>) -> Self {
        let mut fits = Vec::with_capacity(individuals.len());
        let mut nodes_count = 0usize;
        for ind in &individuals {
            let m = ind.meta();
            fits.push(m.fitness.unwrap_or(f64::NAN));
            nodes_count = nodes_count.saturating_add(m.nodes_count);
        }
        Self {
            individuals,
            fits,
            nodes_count,
        }
    }

    fn clone_elites(&self, indices: &[usize], capacity: usize) -> Vec<I> {
        let mut elites = Vec::with_capacity(capacity);
        elites.extend(indices.iter().map(|&idx| self.individuals[idx].clone()));
        elites
    }
}

/// Immutable per-run context shared across SLIM initialization, evolution, and reporting.
pub(super) struct SlimRunContext<'a> {
    pub(super) block_limit: usize,
    pub(super) x_train: &'a Matrix,
    pub(super) y_train: &'a [f64],
    pub(super) val_pair: Option<(&'a Matrix, &'a [f64])>,
    pub(super) val_metric: Option<PreparedMetric<'a>>,
    pub(super) test_pair: Option<(&'a Matrix, &'a [f64])>,
    pub(super) eager_x_test: Option<&'a Matrix>,
    pub(super) needs_per_gen_test: bool,
    pub(super) record_test: bool,
    pub(super) spec: TreeSpec<'a>,
    pub(super) grow_opts: TreeGrowOptions,
    pub(super) config: &'a SlimConfig,
    pub(super) p_deflate: f64,
    pub(super) train_metric: PreparedMetric<'a>,
    pub(super) test_metric: Option<PreparedMetric<'a>>,
    pub(super) pool: Option<&'a rayon::ThreadPool>,
    pub(super) report_cfg: ReportConfig<'a>,
}

/// Shared mutable loop state owned by the generic SLIM driver (CSV logger, ES, validation elite).
struct RunLoopState {
    log_writer: Option<GenerationLogWriter>,
    best_val_elite: Option<SlimIndividual>,
    has_val_elite_test_preds: bool,
    es_state: EarlyStoppingState,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SlimCacheStats {
    pub(super) entries: usize,
    pub(super) bytes: usize,
    pub(super) saturated: bool,
}

pub(super) struct Gen0Item<S> {
    pub(super) train_agg: Arc<Vec<S>>,
    pub(super) test_sem: Option<Arc<Vec<S>>>,
    pub(super) fitness: f64,
    pub(super) nodes: usize,
    pub(super) depth: usize,
}

/// Phase-2b per-slot execution output returned by SLIM workers.
pub(super) struct BuiltSlot<I, S> {
    pub(super) slot_idx: usize,
    pub(super) child: I,
    pub(super) extra_evals: usize,
    pub(super) extra_copies: usize,
    pub(super) extra_fallbacks: usize,
    pub(super) recycled: [Option<Vec<S>>; 2],
}

impl<I, S> BuiltSlot<I, S> {
    #[inline]
    pub(super) fn plain(slot_idx: usize, child: I, recycled: [Option<Vec<S>>; 2]) -> Self {
        Self {
            slot_idx,
            child,
            extra_evals: 0,
            extra_copies: 0,
            extra_fallbacks: 0,
            recycled,
        }
    }
}

/// Phase-2b execution plan with pre-assigned recycled/in-place buffers and resolved sources.
pub(super) enum ExecPlan<S, T = ()> {
    Copy(usize),
    Deflate {
        p_idx: usize,
        remove_idx: usize,
        agg_buf: Vec<S>,
        in_place_agg: bool,
    },
    InformedDeflate {
        p_idx: usize,
        cands: [usize; 2],
        n_cands: usize,
        buf0: Vec<S>,
        buf1: Vec<S>,
        in_place_single: bool,
    },
    Inflate {
        p_idx: usize,
        block: SlimBlock,
        t1: T,
        t2: Option<T>,
        agg_buf: Vec<S>,
        in_place_agg: bool,
        block_buf: Option<Vec<S>>,
        test_buf: Option<Vec<S>>,
    },
    FittedStep {
        p_idx: usize,
        unit_block: SlimBlock,
        t1: T,
        t2: Option<T>,
        try_inflate: bool,
        replace_cands: Option<([usize; 2], usize)>,
        h_buf: Vec<S>,
        agg_buf: Vec<S>,
    },
}

/// Reclaims dead parents (`read_count == 0`) back into `buf_pool` before Phase-2 allocations.
fn reclaim_dead_parents<I: SlimInd>(
    parents: &mut [I],
    read_count: &[usize],
    version: SlimVersion,
    buf_pool: &mut BufferPool<I::Scalar>,
) {
    for (idx, &rc) in read_count.iter().enumerate() {
        if rc == 0 {
            let dead = std::mem::replace(&mut parents[idx], I::empty_placeholder(version));
            dead.reclaim_buffers(buf_pool);
        }
    }
}

/// Phase-1 parent reader counts, clone-slot deduplication map, and backend shared tasks.
pub(super) struct Phase1Prep<R> {
    pub(super) read_count: Vec<usize>,
    pub(super) is_clone_slot: Vec<bool>,
    pub(super) clone_slots: Vec<(usize, usize)>,
    pub(super) shared_run: R,
}

/// Monomorphized precision backend plugged into the shared SLIM evolution driver.
pub(super) trait SlimBackend: Sized {
    type Scalar: Copy + Send + Sync;
    type Individual: SlimInd<Scalar = Self::Scalar>;
    type WorkerScratch: Default + Send;
    type PlanCache: Default;
    type TreeSrc: Default + Send;
    type Phase2Data: Sync;
    type SharedRun: Default;

    const DRAW_SINGLE_NON_BASE_RNG: bool;
    const USE_LPT_SORT: bool = false;

    fn new(ctx: &SlimRunContext<'_>) -> Self;
    fn buf_pool_limits(
        &self,
        ctx: &SlimRunContext<'_>,
        n_off_max: usize,
        n_test: usize,
    ) -> (usize, usize);
    fn phase2_data(&self) -> &Self::Phase2Data;
    fn omit_block_train_semantics(&self) -> bool;
    fn wants_inflate_test_buf(&self) -> bool {
        false
    }

    fn eval_gen0_expr(
        data: &Self::Phase2Data,
        ctx: &SlimRunContext<'_>,
        w: &mut Self::WorkerScratch,
        expr: &ExprNode,
    ) -> Result<Gen0Item<Self::Scalar>>;

    fn build_gen0_ind(
        &self,
        ctx: &SlimRunContext<'_>,
        expr: ExprNode,
        item: &Gen0Item<Self::Scalar>,
    ) -> Self::Individual;

    fn lookup_plan_cache(&self, _block: &SlimBlock) -> Self::PlanCache {
        Self::PlanCache::default()
    }

    fn init_gen_counts(
        &self,
        plans: &[SlimPlan<Self::PlanCache>],
        _parents: &[Self::Individual],
        n_elites_copied: usize,
        fallbacks: usize,
        _collect_stats: bool,
    ) -> SlimGenCounts {
        SlimGenCounts {
            nominal_slots: plans.len(),
            copies: n_elites_copied.saturating_add(fallbacks),
            fallbacks,
            ..Default::default()
        }
    }

    fn prepare_phase1(
        &mut self,
        plans: &[SlimPlan<Self::PlanCache>],
        parents: &mut [Self::Individual],
        ctx: &SlimRunContext<'_>,
        buf_pool: &mut BufferPool<Self::Scalar>,
    ) -> Phase1Prep<Self::SharedRun> {
        let mut read_count = vec![0usize; parents.len()];
        for plan in plans {
            read_count[plan.parent_idx()] += 1;
        }
        reclaim_dead_parents(parents, &read_count, ctx.config.slim_version, buf_pool);
        Phase1Prep {
            read_count,
            is_clone_slot: Vec::new(),
            clone_slots: Vec::new(),
            shared_run: Self::SharedRun::default(),
        }
    }

    fn resolve_plan_sources(
        _block: &SlimBlock,
        _cache: Self::PlanCache,
        _slot: usize,
        _shared_run: &Self::SharedRun,
    ) -> (Self::TreeSrc, Option<Self::TreeSrc>) {
        (Self::TreeSrc::default(), None)
    }

    fn eval_shared_tasks(
        _data: &Self::Phase2Data,
        _shared_run: &mut Self::SharedRun,
        _ctx: &SlimRunContext<'_>,
        _scratch_pool: &mut ScratchPool<Self::WorkerScratch>,
        _max_len: Option<usize>,
    ) -> Result<Vec<Vec<Self::Scalar>>> {
        Ok(Vec::new())
    }

    fn plan_cost_weight(_plan: &ExecPlan<Self::Scalar, Self::TreeSrc>) -> u8 {
        0
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_plan(
        data: &Self::Phase2Data,
        ctx: &SlimRunContext<'_>,
        parents: &[Self::Individual],
        shared_sems: &[Vec<Self::Scalar>],
        w: &mut Self::WorkerScratch,
        slot_idx: usize,
        plan: ExecPlan<Self::Scalar, Self::TreeSrc>,
    ) -> Result<BuiltSlot<Self::Individual, Self::Scalar>>;

    fn finish_shared_tasks(
        &mut self,
        _shared_run: Self::SharedRun,
        _shared_sems: Vec<Vec<Self::Scalar>>,
        _buf_pool: &mut BufferPool<Self::Scalar>,
    ) {
    }

    fn pop_semantic_diversity(
        pop: &PopState<Self::Individual>,
        pool: Option<&rayon::ThreadPool>,
    ) -> f64;

    fn eval_validation(
        &mut self,
        ctx: &SlimRunContext<'_>,
        pop: &PopState<Self::Individual>,
        best_idx: usize,
        x_val: &Matrix,
        y_val: &[f64],
        val_metric: &PreparedMetric<'_>,
    ) -> Result<f64>;

    fn eval_elite_test_on_pop(
        &mut self,
        ctx: &SlimRunContext<'_>,
        pop: &mut PopState<Self::Individual>,
        best_idx: usize,
        x_test: &Matrix,
        y_test: &[f64],
        test_metric: &PreparedMetric<'_>,
    ) -> Result<(Option<f64>, bool)>;

    fn elite_test_preds(&self) -> &[f64];

    fn snapshot_elite<'p>(
        ctx: &SlimRunContext<'_>,
        pop: &'p PopState<Self::Individual>,
        elites: &'p [Self::Individual],
        best_idx: usize,
        test_fit: Option<f64>,
    ) -> Cow<'p, SlimIndividual>;

    fn cache_stats(&self, _n_train: usize) -> SlimCacheStats {
        SlimCacheStats::default()
    }

    fn finalize_elite_test(
        &mut self,
        ctx: &SlimRunContext<'_>,
        elite: &mut SlimIndividual,
    ) -> Result<()>;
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

/// Mutable `f64` test/validation block caches and prediction scratch buffers.
struct F64TestValState {
    test_scratch: TestEvalScratch,
    block_test_cache: BlockTestCache,
    elite_test_preds: Vec<f64>,
    last_elite: LastEliteTestIdentity,
    block_val_cache: BlockTestCache,
    val_preds: Vec<f64>,
}

struct F64Phase2 {
    omit_block_train_semantics: bool,
}

#[derive(Default)]
struct F64SharedRun {
    shared_tasks: Vec<SharedTreeTask>,
    shared_bufs: Vec<Vec<f64>>,
    slot_tasks: Vec<(Option<usize>, Option<usize>)>,
}

struct F64SlimBackend {
    phase2: F64Phase2,
    cache_enabled: bool,
    cache: SlimExprCache,
    test_val: F64TestValState,
}

/// Shared Phase-1 offspring plan parameterized by optional backend cache payload `C`.
pub(super) enum SlimPlan<C = ()> {
    Copy(usize),
    Deflate {
        p_idx: usize,
        remove_idx: usize,
    },
    InformedDeflate {
        p_idx: usize,
        cands: [usize; 2],
        n_cands: usize,
    },
    Inflate {
        p_idx: usize,
        block: SlimBlock,
        cache: C,
    },
    FittedStep {
        p_idx: usize,
        unit_block: SlimBlock,
        cache: C,
        try_inflate: bool,
        replace_cands: Option<([usize; 2], usize)>,
    },
}

impl<C> SlimPlan<C> {
    #[inline]
    pub(super) fn parent_idx(&self) -> usize {
        match *self {
            Self::Copy(p_idx)
            | Self::Deflate { p_idx, .. }
            | Self::InformedDeflate { p_idx, .. }
            | Self::Inflate { p_idx, .. }
            | Self::FittedStep { p_idx, .. } => p_idx,
        }
    }
}

type OffspringPlan = SlimPlan<CachedBlockSems>;

/// Tree evaluation source selected in Phase 1 for Phase 2b execution.
#[derive(Default)]
enum ExecTreeSource {
    Cached(Arc<Vec<f64>>),
    Shared(usize),
    #[default]
    Inline,
}

impl ExecTreeSource {
    #[inline]
    fn is_miss(&self) -> bool {
        matches!(self, Self::Inline)
    }

    #[inline]
    fn as_delta_source<'a>(
        &'a self,
        expr: &'a ExprNode,
        shared_sems: &'a [Vec<f64>],
    ) -> DeltaTreeSource<'a> {
        match self {
            Self::Cached(arc) => DeltaTreeSource::Cached(arc.as_slice()),
            Self::Shared(idx) => DeltaTreeSource::Cached(shared_sems[*idx].as_slice()),
            Self::Inline => DeltaTreeSource::Expr(expr),
        }
    }
}

/// Phase-2a deduplicated or cache-admitted tree task evaluated once before Phase 2b.
struct SharedTreeTask {
    expr: ExprNode,
    admit_to_cache: bool,
}

pub(super) fn block_with_ms(block: &SlimBlock, ms: f64) -> SlimBlock {
    match block {
        SlimBlock::Base(expr) => SlimBlock::Base(expr.clone()),
        SlimBlock::TwoTreeDelta {
            tree1,
            tree2,
            operator,
            ..
        } => SlimBlock::TwoTreeDelta {
            tree1: tree1.clone(),
            tree2: tree2.clone(),
            ms,
            operator: *operator,
        },
        SlimBlock::OneTreeDelta {
            tree,
            operator,
            sigmoid,
            ..
        } => SlimBlock::OneTreeDelta {
            tree: tree.clone(),
            ms,
            operator: *operator,
            sigmoid: *sigmoid,
        },
    }
}

pub(super) fn sample_delta_block<R: Rng>(
    version: SlimVersion,
    ms: f64,
    init_depth: usize,
    spec: &TreeSpec<'_>,
    grow_opts: TreeGrowOptions,
    rng: &mut R,
) -> SlimBlock {
    let operator = version.operator();
    if version.two_trees() {
        let tree1 = create_grow_random_tree_with_options(init_depth, spec, true, grow_opts, rng);
        let tree2 = create_grow_random_tree_with_options(init_depth, spec, true, grow_opts, rng);
        SlimBlock::TwoTreeDelta {
            tree1,
            tree2,
            ms,
            operator,
        }
    } else {
        let tree = create_grow_random_tree_with_options(init_depth, spec, true, grow_opts, rng);
        SlimBlock::OneTreeDelta {
            tree,
            ms,
            operator,
            sigmoid: version.uses_sigmoid(),
        }
    }
}

type CachedBlockSems = (Option<Arc<Vec<f64>>>, Option<Arc<Vec<f64>>>);

fn draw_distinct_non_base_candidates<R: Rng>(
    size: usize,
    draw_single_rng: bool,
    rng: &mut R,
) -> ([usize; 2], usize) {
    if size < 2 {
        return ([0, 0], 0);
    }
    if size == 2 {
        let first = if draw_single_rng {
            rng.gen_range(1..size)
        } else {
            1
        };
        return ([first, 0], 1);
    }
    let c0 = rng.gen_range(1..size);
    let r = rng.gen_range(1..(size - 1));
    let c1 = if r >= c0 { r + 1 } else { r };
    ([c0, c1], 2)
}

fn plan_deflate_non_base<B: SlimBackend, R: Rng>(
    p_idx: usize,
    parent_size: usize,
    cfg: &SlimConfig,
    rng: &mut R,
) -> SlimPlan<B::PlanCache> {
    if cfg.informed_deflate {
        let (cands, n_cands) =
            draw_distinct_non_base_candidates(parent_size, B::DRAW_SINGLE_NON_BASE_RNG, rng);
        SlimPlan::InformedDeflate {
            p_idx,
            cands,
            n_cands,
        }
    } else {
        let remove_idx = rng.gen_range(1..parent_size);
        SlimPlan::Deflate { p_idx, remove_idx }
    }
}

fn plan_fallback_copy_or_deflate<B: SlimBackend, R: Rng>(
    p_idx: usize,
    parent_size: usize,
    cfg: &SlimConfig,
    rng: &mut R,
) -> SlimPlan<B::PlanCache> {
    if cfg.copy_parent || parent_size == 1 {
        SlimPlan::Copy(p_idx)
    } else {
        plan_deflate_non_base::<B, _>(p_idx, parent_size, cfg, rng)
    }
}

fn plan_inflate_for_parent<B: SlimBackend, R: Rng>(
    p_idx: usize,
    parent: &B::Individual,
    ctx: &SlimRunContext<'_>,
    backend: &B,
    rng: &mut R,
) -> (SlimPlan<B::PlanCache>, bool) {
    let cfg = ctx.config;
    let pm = parent.meta();
    let blocked_by_cap =
        pm.size >= ctx.block_limit || cfg.max_depth.is_some_and(|max_d| pm.depth >= max_d);

    if cfg.step_strategy == SlimStepStrategy::Uniform {
        let ms = sample_uniform(cfg.ms_lower, cfg.ms_upper, rng);
        if blocked_by_cap {
            return (
                plan_fallback_copy_or_deflate::<B, _>(p_idx, pm.size, cfg, rng),
                true,
            );
        }
        let block = sample_delta_block(
            cfg.slim_version,
            ms,
            cfg.init_depth,
            &ctx.spec,
            ctx.grow_opts,
            rng,
        );
        if cfg
            .max_depth
            .is_some_and(|max_d| parent.predicted_depth_with(&block) > max_d)
        {
            return (
                plan_fallback_copy_or_deflate::<B, _>(p_idx, pm.size, cfg, rng),
                true,
            );
        }
        let cache = backend.lookup_plan_cache(&block);
        return (
            SlimPlan::Inflate {
                p_idx,
                block,
                cache,
            },
            false,
        );
    }

    let allow_replace = cfg.step_strategy == SlimStepStrategy::FittedWithReplacement;
    if blocked_by_cap && !(allow_replace && pm.size >= 2) {
        return (
            plan_fallback_copy_or_deflate::<B, _>(p_idx, pm.size, cfg, rng),
            true,
        );
    }
    let unit_block = sample_delta_block(
        cfg.slim_version,
        1.0,
        cfg.init_depth,
        &ctx.spec,
        ctx.grow_opts,
        rng,
    );
    let try_inflate = !blocked_by_cap
        && !cfg
            .max_depth
            .is_some_and(|max_d| parent.predicted_depth_with(&unit_block) > max_d);
    let can_replace = allow_replace && pm.size >= 2;
    if !try_inflate && !can_replace {
        return (
            plan_fallback_copy_or_deflate::<B, _>(p_idx, pm.size, cfg, rng),
            true,
        );
    }
    let cache = backend.lookup_plan_cache(&unit_block);
    let replace_cands = can_replace
        .then(|| draw_distinct_non_base_candidates(pm.size, B::DRAW_SINGLE_NON_BASE_RNG, rng));
    (
        SlimPlan::FittedStep {
            p_idx,
            unit_block,
            cache,
            try_inflate,
            replace_cands,
        },
        false,
    )
}

fn plan_deflate<B: SlimBackend, R: Rng>(
    parents: &[B::Individual],
    fits: &[f64],
    ctx: &SlimRunContext<'_>,
    backend: &B,
    rng: &mut R,
) -> (SlimPlan<B::PlanCache>, bool) {
    let cfg = ctx.config;
    let p_idx = tournament_select_index(fits, cfg.tournament_size, cfg.minimization, rng);
    let parent = &parents[p_idx];
    let p_size = parent.meta().size;
    if p_size > 1 {
        return (
            plan_deflate_non_base::<B, _>(p_idx, p_size, cfg, rng),
            false,
        );
    }
    if cfg.step_strategy != SlimStepStrategy::Uniform {
        return if ctx.block_limit > 1 {
            plan_inflate_for_parent(p_idx, parent, ctx, backend, rng)
        } else {
            (SlimPlan::Copy(p_idx), true)
        };
    }
    if cfg.copy_parent || ctx.block_limit == 1 {
        return (SlimPlan::Copy(p_idx), true);
    }
    let ms = sample_uniform(cfg.ms_lower, cfg.ms_upper, rng);
    let block = sample_delta_block(
        cfg.slim_version,
        ms,
        cfg.init_depth,
        &ctx.spec,
        ctx.grow_opts,
        rng,
    );
    if cfg
        .max_depth
        .is_some_and(|max_d| parent.predicted_depth_with(&block) > max_d)
    {
        (SlimPlan::Copy(p_idx), true)
    } else {
        let cache = backend.lookup_plan_cache(&block);
        (
            SlimPlan::Inflate {
                p_idx,
                block,
                cache,
            },
            false,
        )
    }
}

/// Deterministic sequential Phase-1 planner shared across `f64` and `f32` SLIM backends.
fn plan_generation_offspring<B: SlimBackend, R: Rng>(
    ctx: &SlimRunContext<'_>,
    backend: &B,
    parents: &[B::Individual],
    fits: &[f64],
    n_offspring: usize,
    rng: &mut R,
) -> (Vec<SlimPlan<B::PlanCache>>, usize) {
    let mut plans = Vec::with_capacity(n_offspring);
    let mut fallbacks = 0usize;
    for _ in 0..n_offspring {
        let (plan, is_fallback) = if rng.gen::<f64>() < ctx.p_deflate {
            plan_deflate(parents, fits, ctx, backend, rng)
        } else {
            let p_idx = tournament_select_index(
                fits,
                ctx.config.tournament_size,
                ctx.config.minimization,
                rng,
            );
            plan_inflate_for_parent(p_idx, &parents[p_idx], ctx, backend, rng)
        };
        plans.push(plan);
        if is_fallback {
            fallbacks += 1;
        }
    }
    (plans, fallbacks)
}

fn weak_slice_matches<T>(prev: &[Weak<T>], cur: &[Arc<T>]) -> bool {
    prev.len() == cur.len()
        && prev
            .iter()
            .zip(cur.iter())
            .all(|(w, a)| w.upgrade().is_some_and(|u| Arc::ptr_eq(&u, a)))
}

#[inline]
fn apply_or_init_preds(preds: &mut Vec<f64>, sem: &[f64], operator: SlimOperator, is_first: bool) {
    if is_first {
        preds.clear();
        preds.extend_from_slice(sem);
    } else {
        accumulate_slice_in_place(preds, sem, operator);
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
            apply_or_init_preds(preds, sem, operator, is_first);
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
        apply_or_init_preds(preds, &sem, operator, is_first);
        cache.insert(key, (Arc::downgrade(block), sem));
    } else {
        block.eval_into(
            x_test,
            &mut test_scratch.scratch,
            &mut test_scratch.block_buf,
            &mut test_scratch.tmp_buf,
        )?;
        apply_or_init_preds(preds, &test_scratch.block_buf, operator, is_first);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SlimGenCounts {
    pub(super) nominal_slots: usize,
    pub(super) evaluations: usize,
    pub(super) cache_hits: usize,
    pub(super) duplicate_candidates: usize,
    pub(super) copies: usize,
    pub(super) fallbacks: usize,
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
        if seen.insert(Arc::as_ptr(block) as usize) {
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

    fn count_tree<'a>(
        tree: &'a ExprNode,
        cached: &Option<Arc<Vec<f64>>>,
        seen: &mut HashSet<&'a ExprKey, FxBuildHasher>,
        cache_hits: &mut usize,
        duplicate_candidates: &mut usize,
    ) {
        if cached.is_some() {
            *cache_hits += 1;
        } else if !seen.insert(ExprKey::from_ref(tree)) {
            *duplicate_candidates += 1;
        }
    }

    for plan in plans {
        match plan {
            SlimPlan::Copy(p_idx) => {
                copy_plans += 1;
                if parents[*p_idx].fitness.is_none() {
                    evaluations += 1;
                }
            }
            SlimPlan::Deflate { .. } => evaluations += 1,
            SlimPlan::InformedDeflate { n_cands, .. } => evaluations += *n_cands,
            SlimPlan::Inflate {
                block,
                cache: (c1, c2),
                ..
            }
            | SlimPlan::FittedStep {
                unit_block: block,
                cache: (c1, c2),
                ..
            } => {
                if matches!(plan, SlimPlan::Inflate { .. }) {
                    evaluations += 1;
                }
                match block {
                    SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
                        count_tree(
                            tree1,
                            c1,
                            &mut seen,
                            &mut cache_hits,
                            &mut duplicate_candidates,
                        );
                        count_tree(
                            tree2,
                            c2,
                            &mut seen,
                            &mut cache_hits,
                            &mut duplicate_candidates,
                        );
                    }
                    SlimBlock::OneTreeDelta { tree, .. } => {
                        count_tree(
                            tree,
                            c1,
                            &mut seen,
                            &mut cache_hits,
                            &mut duplicate_candidates,
                        );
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

fn eval_gen_elite_test<B: SlimBackend>(
    ctx: &SlimRunContext<'_>,
    backend: &mut B,
    population: &mut PopState<B::Individual>,
    best_idx: usize,
) -> Result<(Option<f64>, bool)> {
    if ctx.needs_per_gen_test {
        if let (Some((xt, yt)), Some(tm)) = (ctx.test_pair, ctx.test_metric.as_ref()) {
            return backend.eval_elite_test_on_pop(ctx, population, best_idx, xt, yt, tm);
        }
    }
    Ok((population.individuals[best_idx].meta().test_fitness, false))
}

type FinalizedGen<I> = (Vec<I>, Option<SlimIndividual>, ControlFlow<()>);

#[allow(clippy::too_many_arguments)]
fn finalize_generation<B: SlimBackend>(
    ctx: &SlimRunContext<'_>,
    backend: &mut B,
    population: &mut PopState<B::Individual>,
    gen_timing: (usize, f64),
    counts: SlimGenCounts,
    collect_stats: bool,
    run_stats: &mut RunStats,
    state: &mut RunLoopState,
    observer: &mut Option<GenerationObserver<'_, SlimIndividual>>,
) -> Result<FinalizedGen<B::Individual>> {
    let (generation, timing) = gen_timing;
    let is_final = generation == ctx.config.n_iter;
    let n_elites = if is_final {
        0
    } else {
        effective_elites(ctx.config.elitism, ctx.config.n_elites)
    };
    let (elite_indices, best_idx) =
        get_best_indices(&population.fits, n_elites, ctx.config.minimization);
    let n_features = ctx.x_train.n_cols();

    let (elites, final_elite, elite_test_fit, has_test_preds, should_stop) =
        if let (Some((x_val, y_val)), Some(val_metric)) = (ctx.val_pair, ctx.val_metric.as_ref()) {
            let val_fit =
                backend.eval_validation(ctx, population, best_idx, x_val, y_val, val_metric)?;
            let (is_new_best_val, stop) = state.es_state.record_generation(generation, val_fit);
            if is_new_best_val {
                let (test_fit, has_preds) =
                    eval_gen_elite_test(ctx, backend, population, best_idx)?;
                let mut selected =
                    population.individuals[best_idx].to_slim_individual(n_features, false);
                selected.test_fitness = test_fit;
                state.has_val_elite_test_preds = has_preds;
                state.best_val_elite = Some(selected);
            }
            let elites = if is_final || stop {
                Vec::new()
            } else {
                population.clone_elites(&elite_indices, ctx.config.pop_size)
            };
            let selected = state
                .best_val_elite
                .as_ref()
                .expect("best_val_elite is always populated at generation 0");
            (
                elites,
                None,
                selected.test_fitness,
                state.has_val_elite_test_preds,
                stop,
            )
        } else {
            let gen_fit = population.fits[best_idx];
            let (_, stop) = state.es_state.record_generation(generation, gen_fit);
            let (test_fit, has_preds) = eval_gen_elite_test(ctx, backend, population, best_idx)?;
            if is_final || stop {
                let mut best =
                    population.individuals[best_idx].to_slim_individual(n_features, true);
                best.test_fitness = test_fit;
                (Vec::new(), Some(best), test_fit, has_preds, stop)
            } else {
                let mut elites = population.clone_elites(&elite_indices, ctx.config.pop_size);
                if let Some(first_elite) = elites.first_mut() {
                    first_elite.set_test_fitness(test_fit);
                }
                (elites, None, test_fit, has_preds, stop)
            }
        };

    let best_cow = if let Some(ref val_elite) = state.best_val_elite {
        Cow::Borrowed(val_elite)
    } else if let Some(ref fin) = final_elite {
        Cow::Borrowed(fin)
    } else {
        B::snapshot_elite(ctx, population, &elites, best_idx, elite_test_fit)
    };
    let best_ref = best_cow.as_ref();
    let elite_fit = best_ref.fitness.unwrap_or(f64::NAN);
    let elite_nodes = best_ref.nodes_count;
    let pop_nodes = population.nodes_count;
    let pop_size = population.individuals.len();

    let cache_stats = backend.cache_stats(ctx.x_train.n_rows());
    let stats = collect_stats.then(|| GenerationStats {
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
        pop_nodes,
        cache_entries: cache_stats.entries,
        cache_bytes: cache_stats.bytes,
        cache_saturated: cache_stats.saturated,
        elapsed_secs: timing,
    });
    let next_flow = emit_generation_and_observe(
        &ctx.report_cfg,
        state.log_writer.as_mut(),
        run_stats,
        observer,
        GenerationEmit {
            report: GenerationReport {
                generation,
                timing,
                elite_fit,
                elite_test_fit,
                elite_nodes,
                pop_nodes,
            },
            fits: &population.fits,
            snapshot: GenerationSnapshot {
                generation,
                elite: best_ref,
                elite_test_fitness: elite_test_fit,
                elite_test_predictions: (ctx.record_test && has_test_preds)
                    .then_some(backend.elite_test_preds()),
                pop_nodes,
                pop_size,
                elapsed_secs: timing,
            },
            stats,
            should_stop,
        },
        |_| B::pop_semantic_diversity(population, ctx.pool),
        || {
            population
                .individuals
                .iter()
                .map(|i| i.meta().nodes_count)
                .collect()
        },
    )?;

    Ok((elites, final_elite, next_flow))
}

fn initialize_generation_zero<B: SlimBackend, R: Rng>(
    ctx: &SlimRunContext<'_>,
    backend: &B,
    scratch_pool: &mut ScratchPool<B::WorkerScratch>,
    rng: &mut R,
) -> Result<(PopState<B::Individual>, f64, SlimGenCounts)> {
    let cfg = ctx.config;
    let start = Instant::now();
    let init_trees = initialize_trees_with_options(
        cfg.initializer,
        cfg.pop_size,
        cfg.init_depth,
        &ctx.spec,
        ctx.grow_opts,
        rng,
    );
    let n_trees = init_trees.len();
    let (unique_indices, tree_to_uid) = dedup_exprs(&init_trees);
    let n_unique = unique_indices.len();
    let unique_refs: Vec<&ExprNode> = unique_indices.iter().map(|&i| &init_trees[i]).collect();
    let max_len = (ctx.x_train.n_rows() >= LARGE_N_FINE_GRAIN_ROWS).then_some(1);
    let data = backend.phase2_data();
    let evaluated = scratch_pool.try_map_with_max_len(
        unique_refs,
        ctx.pool,
        max_len,
        B::WorkerScratch::default,
        |w, expr| B::eval_gen0_expr(data, ctx, w, expr),
    )?;
    let mut individuals = Vec::with_capacity(n_trees);
    for (expr, uid) in init_trees.into_iter().zip(tree_to_uid) {
        individuals.push(backend.build_gen0_ind(ctx, expr, &evaluated[uid]));
    }
    let counts = SlimGenCounts {
        nominal_slots: n_trees,
        evaluations: n_unique,
        cache_hits: 0,
        duplicate_candidates: n_trees.saturating_sub(n_unique),
        copies: 0,
        fallbacks: 0,
    };
    Ok((
        PopState::new(individuals),
        start.elapsed().as_secs_f64(),
        counts,
    ))
}

#[allow(clippy::too_many_arguments)]
fn evolve_generation<B: SlimBackend, R: Rng>(
    ctx: &SlimRunContext<'_>,
    backend: &mut B,
    mut population: PopState<B::Individual>,
    elites: Vec<B::Individual>,
    scratch_pool: &mut ScratchPool<B::WorkerScratch>,
    buf_pool: &mut BufferPool<B::Scalar>,
    rng: &mut R,
    collect_stats: bool,
) -> Result<(PopState<B::Individual>, f64, SlimGenCounts)> {
    let cfg = ctx.config;
    let start = Instant::now();
    let n_elites_copied = elites.len();
    let n_offspring = cfg.pop_size.saturating_sub(n_elites_copied);

    // Phase 1 (sequential): exact ChaCha8Rng draw order, optional cache/dedup prep,
    // dead-parent reclamation, and recycled / single-consumer in-place buffer handoff.
    let (plans, fallbacks) = plan_generation_offspring(
        ctx,
        backend,
        &population.individuals,
        &population.fits,
        n_offspring,
        rng,
    );
    let mut counts = backend.init_gen_counts(
        &plans,
        &population.individuals,
        n_elites_copied,
        fallbacks,
        collect_stats,
    );
    let Phase1Prep {
        read_count,
        is_clone_slot,
        clone_slots,
        mut shared_run,
    } = backend.prepare_phase1(&plans, &mut population.individuals, ctx, buf_pool);

    let omit_block_sems = backend.omit_block_train_semantics();
    let wants_test_buf = backend.wants_inflate_test_buf();
    let take_agg_target = |ind: &mut B::Individual,
                           rc: usize,
                           pool: &mut BufferPool<B::Scalar>|
     -> (Vec<B::Scalar>, bool) {
        if rc == 1 {
            if let Some(buf) = ind.take_unique_train_agg() {
                return (buf, true);
            }
        }
        (pool.take_train(), false)
    };

    let mut indexed_plans = Vec::with_capacity(n_offspring.saturating_sub(clone_slots.len()));
    for (slot, plan) in plans.into_iter().enumerate() {
        if is_clone_slot.get(slot).copied().unwrap_or(false) {
            continue;
        }
        let exec = match plan {
            SlimPlan::Copy(p_idx) => ExecPlan::Copy(p_idx),
            SlimPlan::Deflate { p_idx, remove_idx } => {
                let (agg_buf, in_place_agg) = if population.individuals[p_idx].meta().size > 2 {
                    take_agg_target(
                        &mut population.individuals[p_idx],
                        read_count[p_idx],
                        buf_pool,
                    )
                } else {
                    (Vec::new(), false)
                };
                ExecPlan::Deflate {
                    p_idx,
                    remove_idx,
                    agg_buf,
                    in_place_agg,
                }
            }
            SlimPlan::InformedDeflate {
                p_idx,
                cands,
                n_cands,
            } => {
                let parent_size = population.individuals[p_idx].meta().size;
                let (buf0, buf1, in_place_single) = if n_cands == 2 && parent_size > 2 {
                    (buf_pool.take_train(), buf_pool.take_train(), false)
                } else if n_cands == 1 && parent_size > 2 {
                    let (b, ip) = take_agg_target(
                        &mut population.individuals[p_idx],
                        read_count[p_idx],
                        buf_pool,
                    );
                    (b, Vec::new(), ip)
                } else {
                    (Vec::new(), Vec::new(), false)
                };
                ExecPlan::InformedDeflate {
                    p_idx,
                    cands,
                    n_cands,
                    buf0,
                    buf1,
                    in_place_single,
                }
            }
            SlimPlan::Inflate {
                p_idx,
                block,
                cache,
            } => {
                let (t1, t2) = B::resolve_plan_sources(&block, cache, slot, &shared_run);
                let (agg_buf, in_place_agg) = take_agg_target(
                    &mut population.individuals[p_idx],
                    read_count[p_idx],
                    buf_pool,
                );
                let block_buf = (!omit_block_sems).then(|| buf_pool.take_train());
                let test_buf = wants_test_buf.then(|| buf_pool.take_test());
                ExecPlan::Inflate {
                    p_idx,
                    block,
                    t1,
                    t2,
                    agg_buf,
                    in_place_agg,
                    block_buf,
                    test_buf,
                }
            }
            SlimPlan::FittedStep {
                p_idx,
                unit_block,
                cache,
                try_inflate,
                replace_cands,
            } => {
                let (t1, t2) = B::resolve_plan_sources(&unit_block, cache, slot, &shared_run);
                ExecPlan::FittedStep {
                    p_idx,
                    unit_block,
                    t1,
                    t2,
                    try_inflate,
                    replace_cands,
                    h_buf: buf_pool.take_train(),
                    agg_buf: buf_pool.take_train(),
                }
            }
        };
        indexed_plans.push((slot, exec));
    }

    let max_len = (ctx.x_train.n_rows() >= LARGE_N_FINE_GRAIN_ROWS).then_some(1);
    let data = backend.phase2_data();

    // Phase 2a: optional shared/cache-admitted tree evaluation.
    let shared_sems = B::eval_shared_tasks(data, &mut shared_run, ctx, scratch_pool, max_len)?;

    // Phase 2b: parallel/sequential fused offspring evaluation (LPT-ordered for f64).
    if B::USE_LPT_SORT && ctx.pool.is_some() && indexed_plans.len() > 1 {
        indexed_plans.sort_unstable_by(|(ia, a), (ib, b)| {
            B::plan_cost_weight(b)
                .cmp(&B::plan_cost_weight(a))
                .then_with(|| ia.cmp(ib))
        });
    }

    let parents = population.individuals.as_slice();
    let shared_ref = shared_sems.as_slice();
    let built = if indexed_plans.is_empty() {
        Vec::new()
    } else {
        scratch_pool.try_map_with_max_len(
            indexed_plans,
            ctx.pool,
            max_len,
            B::WorkerScratch::default,
            |w, (slot_idx, plan)| B::exec_plan(data, ctx, parents, shared_ref, w, slot_idx, plan),
        )?
    };

    // Phase 3 (sequential): scatter results into deterministic plan order, resolve cloned
    // deflate slots, insert cached shared entries, and reclaim unused/parent buffers.
    let mut slot_results: Vec<Option<B::Individual>> = (0..n_offspring).map(|_| None).collect();
    for item in built {
        if collect_stats {
            counts.evaluations = counts.evaluations.saturating_add(item.extra_evals);
            counts.copies = counts.copies.saturating_add(item.extra_copies);
            counts.fallbacks = counts.fallbacks.saturating_add(item.extra_fallbacks);
        }
        for buf in item.recycled.into_iter().flatten() {
            buf_pool.reclaim_train(buf);
        }
        slot_results[item.slot_idx] = Some(item.child);
    }
    for (slot_idx, rep_slot) in clone_slots {
        let cloned = slot_results[rep_slot]
            .as_ref()
            .expect("representative slot built in Phase 2b")
            .clone_as_offspring(cfg.reconstruct);
        slot_results[slot_idx] = Some(cloned);
    }

    backend.finish_shared_tasks(shared_run, shared_sems, buf_pool);

    let mut offs = elites;
    offs.extend(slot_results.into_iter().flatten());
    offs.truncate(cfg.pop_size);

    for ind in population.individuals {
        ind.reclaim_buffers(buf_pool);
    }

    Ok((PopState::new(offs), start.elapsed().as_secs_f64(), counts))
}

#[inline]
fn is_strictly_better_fit(cand: f64, current: f64, minimization: bool) -> bool {
    crate::selection::compare_best_first(cand, current, minimization) == std::cmp::Ordering::Less
}

#[inline]
fn is_better_scaled_delta(d_cand: f64, m_cand: f64, d_best: f64, m_best: f64) -> bool {
    let m = m_cand.max(m_best);
    if m == 0.0 {
        return d_cand < d_best;
    }
    let s_cand = m_cand / m;
    let s_best = m_best / m;
    (d_cand * (s_cand * s_cand)) < (d_best * (s_best * s_best))
}

/// Returns `(num, den, max_r, max_h, all_finite)` for residual `r_i = y_i - clamp(agg_i)` vs `h_i`
/// in a single AVX2 pass with zero heap allocation for `r`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn residual_dot_stats_avx2(
    y_train: &[f64],
    parent_agg: &[f64],
    h: &[f64],
) -> (f64, f64, f64, f64, bool) {
    use crate::functions::clamp_vec_avx2;
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_andnot_pd, _mm256_loadu_pd, _mm256_max_pd, _mm256_mul_pd,
        _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };
    let n = y_train.len();
    let (yp, ap, hp) = (y_train.as_ptr(), parent_agg.as_ptr(), h.as_ptr());
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let sign = _mm256_set1_pd(-0.0_f64);
    let mut vnum = _mm256_setzero_pd();
    let mut vden = _mm256_setzero_pd();
    let mut vmax_r = _mm256_setzero_pd();
    let mut vmax_h = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 4 <= n {
        let vr = _mm256_sub_pd(
            _mm256_loadu_pd(yp.add(i)),
            clamp_vec_avx2(_mm256_loadu_pd(ap.add(i)), lo, hi),
        );
        let vh = _mm256_loadu_pd(hp.add(i));
        let ar = _mm256_andnot_pd(sign, vr);
        let ah = _mm256_andnot_pd(sign, vh);
        vmax_r = _mm256_max_pd(vmax_r, ar);
        vmax_h = _mm256_max_pd(vmax_h, ah);
        vnum = _mm256_add_pd(vnum, _mm256_mul_pd(vr, vh));
        vden = _mm256_add_pd(vden, _mm256_mul_pd(vh, vh));
        i += 4;
    }
    let mut num_l = [0.0_f64; 4];
    let mut den_l = [0.0_f64; 4];
    let mut mr_l = [0.0_f64; 4];
    let mut mh_l = [0.0_f64; 4];
    _mm256_storeu_pd(num_l.as_mut_ptr(), vnum);
    _mm256_storeu_pd(den_l.as_mut_ptr(), vden);
    _mm256_storeu_pd(mr_l.as_mut_ptr(), vmax_r);
    _mm256_storeu_pd(mh_l.as_mut_ptr(), vmax_h);

    let mut num = (num_l[0] + num_l[1]) + (num_l[2] + num_l[3]);
    let mut den = (den_l[0] + den_l[1]) + (den_l[2] + den_l[3]);
    let mut max_r = 0.0_f64;
    let mut max_h = 0.0_f64;
    for k in 0..4 {
        if !mr_l[k].is_finite() || !mh_l[k].is_finite() {
            return (0.0, 0.0, 0.0, 0.0, false);
        }
        max_r = max_r.max(mr_l[k]);
        max_h = max_h.max(mh_l[k]);
    }
    // Check NaN propagation: `_mm256_max_pd(vmax, NaN)` in x86 returns second operand (NaN),
    // which triggers `!is_finite()` above unless a subsequent lane overwrote it; check sum finiteness
    // and scan for non-finite only if needed, OR verify via `num`/`den` + explicit finite check:
    // Actually x86 `vmaxpd(a, b)` returns `b` if either is NaN, so a later non-NaN `b` could mask
    // an earlier NaN! Guard against that explicitly with `num.is_finite() && den.is_finite()` plus
    // scanning if any NaN could have been zeroed by `0 * NaN = NaN` (which ALWAYS poisons `num`/`den`!).
    if !num.is_finite() || !den.is_finite() {
        // Wait: overflow of `num`/`den` on large finite numbers is valid (handled by rescaled fallback),
        // whereas NaN or Inf in inputs returns `all_finite = false`. Verify exact input finiteness.
        let mut exact_mr = 0.0_f64;
        let mut exact_mh = 0.0_f64;
        for idx in 0..n {
            let ri = *yp.add(idx) - (*ap.add(idx)).clamp(CLAMP_MIN, CLAMP_MAX);
            let hi = *hp.add(idx);
            if !ri.is_finite() || !hi.is_finite() {
                return (0.0, 0.0, 0.0, 0.0, false);
            }
            exact_mr = exact_mr.max(ri.abs());
            exact_mh = exact_mh.max(hi.abs());
        }
        return (num, den, exact_mr, exact_mh, true);
    }
    while i < n {
        let ri = *yp.add(i) - (*ap.add(i)).clamp(CLAMP_MIN, CLAMP_MAX);
        let hi = *hp.add(i);
        if !ri.is_finite() || !hi.is_finite() {
            return (0.0, 0.0, 0.0, 0.0, false);
        }
        max_r = max_r.max(ri.abs());
        max_h = max_h.max(hi.abs());
        num += ri * hi;
        den += hi * hi;
        i += 1;
    }
    (num, den, max_r, max_h, true)
}

/// Scales a normalized `(num_scaled, den_scaled)` ratio back to `[ms_lower, ms_upper]` without
/// intermediate overflow (`ratio * max_r > f64::MAX`) or subnormal underflow.
#[inline]
fn finalize_scaled_step(
    num_scaled: f64,
    den_scaled: f64,
    max_r: f64,
    max_h: f64,
    ms_lower: f64,
    ms_upper: f64,
) -> Option<f64> {
    if !num_scaled.is_finite()
        || !den_scaled.is_finite()
        || den_scaled <= 0.0
        || (max_h <= 1.0 && max_h * max_h * den_scaled <= MIN_DELTA_NORM_SQ)
    {
        return None;
    }
    let ratio = num_scaled / den_scaled;
    let a_raw = if ratio == 0.0 {
        0.0
    } else {
        let scale = max_r / max_h;
        if scale.is_finite() && scale > 0.0 {
            ratio * scale
        } else {
            (ratio * max_r) / max_h
        }
    };
    let a_star = a_raw.clamp(ms_lower, ms_upper);
    (a_star.is_finite() && a_star != 0.0).then_some(a_star)
}

fn rescaled_step_from_iter(
    r_iter: impl Iterator<Item = f64>,
    h: &[f64],
    max_r: f64,
    max_h: f64,
    ms_lower: f64,
    ms_upper: f64,
) -> Option<f64> {
    let mut den_scaled = 0.0_f64;
    if max_r == 0.0 {
        for &hi in h {
            let sh = hi / max_h;
            den_scaled += sh * sh;
        }
        return finalize_scaled_step(0.0, den_scaled, 0.0, max_h, ms_lower, ms_upper);
    }
    let mut num_scaled = 0.0_f64;
    for (ri, &hi) in r_iter.zip(h.iter()) {
        let sh = hi / max_h;
        num_scaled += (ri / max_r) * sh;
        den_scaled += sh * sh;
    }
    finalize_scaled_step(num_scaled, den_scaled, max_r, max_h, ms_lower, ms_upper)
}

/// Fits the bounded optimal step `a*` directly from `(y_train, parent_agg, h)` in one pass
/// without allocating a residual buffer, falling back to exact rescaled accumulation only on
/// extreme magnitudes outside `[1e-140, 1e140]`. Also returns `(max_h, den)` for replacement scoring.
fn fit_bounded_step_from_slices(
    y_train: &[f64],
    parent_agg: &[f64],
    h: &[f64],
    ms_lower: f64,
    ms_upper: f64,
) -> (Option<f64>, f64, f64) {
    assert_eq!(y_train.len(), parent_agg.len());
    assert_eq!(y_train.len(), h.len());

    let (num, den, max_r, max_h, all_finite) = dispatch_avx2!(
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA; slice lengths match.
        avx2: unsafe { residual_dot_stats_avx2(y_train, parent_agg, h) },
        scalar: {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            let mut max_r = 0.0_f64;
            let mut max_h = 0.0_f64;
            let mut ok = true;
            for ((&yi, &ai), &hi) in y_train.iter().zip(parent_agg.iter()).zip(h.iter()) {
                let ri = yi - ai.clamp(CLAMP_MIN, CLAMP_MAX);
                if !ri.is_finite() || !hi.is_finite() {
                    ok = false;
                    break;
                }
                max_r = max_r.max(ri.abs());
                max_h = max_h.max(hi.abs());
                num += ri * hi;
                den += hi * hi;
            }
            (num, den, max_r, max_h, ok)
        },
    );

    if !all_finite || max_h == 0.0 {
        return (None, max_h, den);
    }

    let safe_scale = (FAST_SCALE_MIN..=FAST_SCALE_MAX).contains(&max_h)
        && max_r <= FAST_SCALE_MAX
        && (max_r == 0.0 || max_r >= FAST_SCALE_MIN);

    if safe_scale && num.is_finite() && den.is_finite() {
        if den <= MIN_DELTA_NORM_SQ {
            return (None, max_h, den);
        }
        let a_raw = if max_r == 0.0 { 0.0 } else { num / den };
        let a_star = a_raw.clamp(ms_lower, ms_upper);
        return (
            (a_star.is_finite() && a_star != 0.0).then_some(a_star),
            max_h,
            den,
        );
    }

    let r_iter = y_train
        .iter()
        .zip(parent_agg.iter())
        .map(|(&yi, &ai)| yi - ai.clamp(CLAMP_MIN, CLAMP_MAX));
    (
        rescaled_step_from_iter(r_iter, h, max_r, max_h, ms_lower, ms_upper),
        max_h,
        den,
    )
}

fn fit_bounded_step(r: &[f64], h: &[f64], ms_lower: f64, ms_upper: f64) -> Option<f64> {
    assert_eq!(r.len(), h.len());
    let mut max_h = 0.0_f64;
    let mut max_r = 0.0_f64;
    for (&ri, &hi) in r.iter().zip(h.iter()) {
        if !ri.is_finite() || !hi.is_finite() {
            return None;
        }
        max_h = max_h.max(hi.abs());
        max_r = max_r.max(ri.abs());
    }
    if max_h == 0.0 {
        return None;
    }
    rescaled_step_from_iter(r.iter().copied(), h, max_r, max_h, ms_lower, ms_upper)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn replacement_pass_avx2(
    y_train: &[f64],
    parent_agg: &[f64],
    r: &[f64],
    g_j: &[f64],
    h: &[f64],
) -> (f64, f64, f64, f64, bool) {
    use crate::functions::clamp_vec_avx2;
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_and_pd, _mm256_andnot_pd, _mm256_cmp_pd, _mm256_loadu_pd,
        _mm256_max_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd, _mm256_sub_pd, _CMP_EQ_OQ, _CMP_LT_OQ,
    };
    let n = y_train.len();
    let (yp, ap, rp, gp, hp) = (
        y_train.as_ptr(),
        parent_agg.as_ptr(),
        r.as_ptr(),
        g_j.as_ptr(),
        h.as_ptr(),
    );
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let sign = _mm256_set1_pd(-0.0_f64);
    let vinf = _mm256_set1_pd(f64::INFINITY);
    let mut agg_ok = _mm256_cmp_pd::<_CMP_EQ_OQ>(lo, lo);
    let mut va = _mm256_setzero_pd();
    let mut vb = _mm256_setzero_pd();
    let mut vmax_term = _mm256_setzero_pd();
    let mut vmax_rj = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 4 <= n {
        let agg_minus_g = _mm256_sub_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(gp.add(i)));
        agg_ok = _mm256_and_pd(
            agg_ok,
            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign, agg_minus_g), vinf),
        );
        let vrj = _mm256_sub_pd(
            _mm256_loadu_pd(yp.add(i)),
            clamp_vec_avx2(agg_minus_g, lo, hi),
        );
        let vr = _mm256_loadu_pd(rp.add(i));
        let vh = _mm256_loadu_pd(hp.add(i));
        let arj = _mm256_andnot_pd(sign, vrj);
        let ar = _mm256_andnot_pd(sign, vr);
        vmax_rj = _mm256_max_pd(vmax_rj, arj);
        vmax_term = _mm256_max_pd(vmax_term, _mm256_max_pd(ar, arj));
        // A = sum((rj - r) * (rj + r)), B = sum(rj * h)
        va = _mm256_add_pd(
            va,
            _mm256_mul_pd(_mm256_sub_pd(vrj, vr), _mm256_add_pd(vrj, vr)),
        );
        vb = _mm256_add_pd(vb, _mm256_mul_pd(vrj, vh));
        i += 4;
    }
    if _mm256_movemask_pd(agg_ok) != 0xF {
        return (0.0, 0.0, f64::INFINITY, f64::INFINITY, false);
    }
    let mut a_l = [0.0_f64; 4];
    let mut b_l = [0.0_f64; 4];
    let mut mt_l = [0.0_f64; 4];
    let mut mrj_l = [0.0_f64; 4];
    _mm256_storeu_pd(a_l.as_mut_ptr(), va);
    _mm256_storeu_pd(b_l.as_mut_ptr(), vb);
    _mm256_storeu_pd(mt_l.as_mut_ptr(), vmax_term);
    _mm256_storeu_pd(mrj_l.as_mut_ptr(), vmax_rj);
    let mut a_sum = (a_l[0] + a_l[1]) + (a_l[2] + a_l[3]);
    let mut b_sum = (b_l[0] + b_l[1]) + (b_l[2] + b_l[3]);
    if !a_sum.is_finite() || !b_sum.is_finite() {
        return (a_sum, b_sum, f64::INFINITY, f64::INFINITY, false);
    }
    let mut max_term = mt_l[0].max(mt_l[1]).max(mt_l[2]).max(mt_l[3]);
    let mut max_rj = mrj_l[0].max(mrj_l[1]).max(mrj_l[2]).max(mrj_l[3]);
    while i < n {
        let agg_minus_g = *ap.add(i) - *gp.add(i);
        if !agg_minus_g.is_finite() {
            return (0.0, 0.0, 0.0, 0.0, false);
        }
        let rj = *yp.add(i) - agg_minus_g.clamp(CLAMP_MIN, CLAMP_MAX);
        let ri = *rp.add(i);
        let hi = *hp.add(i);
        if !rj.is_finite() {
            return (0.0, 0.0, 0.0, 0.0, false);
        }
        max_rj = max_rj.max(rj.abs());
        max_term = max_term.max(ri.abs()).max(rj.abs());
        a_sum += (rj - ri) * (rj + ri);
        b_sum += rj * hi;
        i += 1;
    }
    // Note: if `agg_minus_g` was ±Inf on any SIMD lane, `clamp_vec_avx2` clamps it to ±1e12 so
    // `a_sum`/`b_sum` stays finite! Check `agg_minus_g` finiteness whenever parent_agg/g_j could overflow,
    // which only happens if `|parent_agg - g_j|` is non-finite. Verify quickly via max(|agg|, |g|)?
    // Actually `agg_minus_g` is only non-finite when `agg_i` or `g_i` is non-finite or `> 1e307`.
    // Check `a_sum.is_finite() && b_sum.is_finite() && max_term.is_finite() && max_rj.is_finite()`.
    let ok = a_sum.is_finite() && b_sum.is_finite() && max_term.is_finite() && max_rj.is_finite();
    (a_sum, b_sum, max_term, max_rj, ok)
}

#[allow(clippy::too_many_arguments)]
fn score_replacement_candidate_with_h_stats(
    y_train: &[f64],
    parent_agg: &[f64],
    r: &[f64],
    g_j: &[f64],
    h: &[f64],
    max_h: f64,
    h_norm_sq: f64,
    r_j_buf: &mut Vec<f64>,
    ms_bounds: (f64, f64),
) -> Option<(f64, f64, f64)> {
    let (ms_lower, ms_upper) = ms_bounds;
    assert_eq!(y_train.len(), parent_agg.len());
    assert_eq!(y_train.len(), r.len());
    assert_eq!(r.len(), g_j.len());
    assert_eq!(r.len(), h.len());

    // Fast 1-pass algebraic path when `h` has normal scale (avoids allocating/populating `r_j_buf`
    // and cuts 5 passes down to 1). Falls back to exact scaled 2-pass on extreme scales or
    // near-cancellation ties.
    let h_safe = max_h > 0.0
        && (FAST_SCALE_MIN..=FAST_SCALE_MAX).contains(&max_h)
        && h_norm_sq.is_finite()
        && h_norm_sq > MIN_DELTA_NORM_SQ;

    if h_safe {
        let fast_res = dispatch_avx2!(
            // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA; all 5 slice lengths match.
            avx2: unsafe { replacement_pass_avx2(y_train, parent_agg, r, g_j, h) },
            scalar: {
                let mut a_sum = 0.0_f64;
                let mut b_sum = 0.0_f64;
                let mut max_term = 0.0_f64;
                let mut max_rj = 0.0_f64;
                let mut ok = true;
                for ((((&yi, &ai), &ri), &gi), &hi) in y_train
                    .iter()
                    .zip(parent_agg.iter())
                    .zip(r.iter())
                    .zip(g_j.iter())
                    .zip(h.iter())
                {
                    let agg_minus_g = ai - gi;
                    if !agg_minus_g.is_finite() {
                        return None;
                    }
                    let rj = yi - agg_minus_g.clamp(CLAMP_MIN, CLAMP_MAX);
                    if !rj.is_finite() {
                        return None;
                    }
                    max_rj = max_rj.max(rj.abs());
                    max_term = max_term.max(ri.abs()).max(rj.abs());
                    a_sum += (rj - ri) * (rj + ri);
                    b_sum += rj * hi;
                }
                if !a_sum.is_finite() || !b_sum.is_finite() {
                    ok = false;
                }
                (a_sum, b_sum, max_term, max_rj, ok)
            },
        );

        let (a_sum, b_sum, mut max_term, max_rj, ok) = fast_res;
        if ok && max_term <= FAST_SCALE_MAX && (max_rj == 0.0 || max_rj >= FAST_SCALE_MIN) {
            let a_raw = if max_rj == 0.0 {
                0.0
            } else {
                b_sum / h_norm_sq
            };
            let a_j = a_raw.clamp(ms_lower, ms_upper);
            if !a_j.is_finite() || a_j == 0.0 {
                return None;
            }
            let max_ah = (a_j * max_h).abs();
            if !max_ah.is_finite() {
                return None;
            }
            max_term = max_term.max(max_ah);
            if max_term == 0.0 {
                return Some((a_j, 0.0, 0.0));
            }
            let delta = a_sum + a_j * (a_j * h_norm_sq - 2.0 * b_sum);
            let scale_sum = a_sum.abs() + (a_j * a_j * h_norm_sq).abs() + (2.0 * a_j * b_sum).abs();
            let mt_sq = max_term * max_term;
            if delta.is_finite()
                && mt_sq.is_finite()
                && mt_sq > 0.0
                && (scale_sum == 0.0 || delta.abs() >= 1e-6 * scale_sum)
            {
                return Some((a_j, delta / mt_sq, max_term));
            }
        }
    }

    // Exact rescaled fallback (handles extreme magnitudes, non-finite `agg - g`, and near-ties).
    r_j_buf.clear();
    r_j_buf.reserve(r.len());
    let mut max_term = 0.0_f64;
    for (((&yi, &agg_i), &ri), &gi) in y_train
        .iter()
        .zip(parent_agg.iter())
        .zip(r.iter())
        .zip(g_j.iter())
    {
        let agg_minus_g = agg_i - gi;
        if !agg_minus_g.is_finite() {
            return None;
        }
        let rj = yi - agg_minus_g.clamp(CLAMP_MIN, CLAMP_MAX);
        if !rj.is_finite() {
            return None;
        }
        max_term = max_term.max(ri.abs()).max(rj.abs());
        r_j_buf.push(rj);
    }

    let a_j = fit_bounded_step(r_j_buf, h, ms_lower, ms_upper)?;
    let max_ah = (a_j * max_h).abs();
    if !max_ah.is_finite() {
        return None;
    }
    max_term = max_term.max(max_ah);
    if !max_term.is_finite() {
        return None;
    }
    if max_term == 0.0 {
        return Some((a_j, 0.0, 0.0));
    }

    // Cancellation-free scaled SSE change: sum_i ((r_new_i - r_i) * (r_new_i + r_i)) / max_term^2.
    let mut delta_scaled = 0.0_f64;
    for ((&ri, &rji), &hi) in r.iter().zip(r_j_buf.iter()).zip(h.iter()) {
        let sr = ri / max_term;
        let sr_new = (rji / max_term) - ((a_j * hi) / max_term);
        delta_scaled += (sr_new - sr) * (sr_new + sr);
    }
    delta_scaled
        .is_finite()
        .then_some((a_j, delta_scaled, max_term))
}

fn copy_parent_offspring(
    parent: &SlimIndividual,
    reconstruct: bool,
    y_train: &[f64],
    train_metric: &PreparedMetric<'_>,
    clamp_buf: &mut Vec<f64>,
) -> SlimIndividual {
    let mut child = parent.clone_as_offspring(reconstruct);
    if child.fitness.is_none() {
        if let Some(agg) = child.train_agg_slice() {
            child.fitness = Some(eval_clamped_slice(agg, y_train, train_metric, clamp_buf));
        }
    }
    child
}

#[derive(Clone, Copy)]
struct ParentResidual<'a> {
    parent: &'a SlimIndividual,
    agg: &'a [f64],
    fit: f64,
    max_h: f64,
    h_norm_sq: f64,
}

#[derive(Clone, Copy)]
struct ReplacementEvalCtx<'a> {
    max_depth: Option<usize>,
    ms_bounds: (f64, f64),
    reconstruct: bool,
    y_train: &'a [f64],
    train_metric: &'a PreparedMetric<'a>,
    eager_x_test: Option<&'a Matrix>,
}

impl ReplacementEvalCtx<'_> {
    #[allow(clippy::too_many_arguments)]
    fn try_replace_best_candidate(
        self,
        src: ParentResidual<'_>,
        unit_block: &SlimBlock,
        mut h: Vec<f64>,
        agg_buf: Vec<f64>,
        replace_cands: ([usize; 2], usize),
        w: &mut SlimWorkerScratch,
    ) -> Result<ReplacementOutcome> {
        let (cands, n_cands) = replace_cands;
        let train_sems = src.parent.train_semantics();

        // Populate reusable `w.r_buf` lazily only when replacement scoring runs (0 alloc after warmup).
        w.r_buf.clear();
        w.r_buf.reserve(self.y_train.len());
        w.r_buf.extend(
            self.y_train
                .iter()
                .zip(src.agg.iter())
                .map(|(&yi, &fi)| yi - fi.clamp(CLAMP_MIN, CLAMP_MAX)),
        );

        let mut best: Option<(usize, f64, f64, f64)> = None;
        for &idx in &cands[..n_cands] {
            if idx == 0 || idx >= src.parent.size || idx >= train_sems.len() {
                continue;
            }
            if self.max_depth.is_some_and(|max_d| {
                src.parent.predicted_depth_with_replaced(idx, unit_block) > max_d
            }) {
                continue;
            }
            if let Some((a_j, delta_scaled, max_term)) = score_replacement_candidate_with_h_stats(
                self.y_train,
                src.agg,
                &w.r_buf,
                &train_sems[idx],
                &h,
                src.max_h,
                src.h_norm_sq,
                &mut w.r_j_buf,
                self.ms_bounds,
            ) {
                if best.map_or(true, |(_, _, best_delta, best_scale)| {
                    is_better_scaled_delta(delta_scaled, max_term, best_delta, best_scale)
                }) {
                    best = Some((idx, a_j, delta_scaled, max_term));
                }
            }
        }

        let Some((rep_idx, a_star, _, _)) = best else {
            return Ok(ReplacementOutcome {
                child: None,
                evals: 0,
                recycled: [Some(h), Some(agg_buf)],
            });
        };
        let rep_block = block_with_ms(unit_block, a_star);
        scale_slice_in_place(&mut h, a_star);
        let mut child = src.parent.with_replaced_block_into(
            rep_idx,
            InflatedBlock {
                block: rep_block.clone(),
                train_sem: h,
                test_sem: None,
            },
            self.reconstruct,
            self.y_train,
            self.train_metric,
            agg_buf,
            &mut w.clamp_buf,
        )?;

        if self.max_depth.is_some_and(|max_d| child.depth > max_d)
            || !child
                .fitness
                .is_some_and(|f| f.is_finite() && is_strictly_better_fit(f, src.fit, true))
        {
            return Ok(ReplacementOutcome {
                child: None,
                evals: 1,
                recycled: [None, None],
            });
        }

        if let (Some(parent_te), Some(xt)) = (src.parent.test_semantics(), self.eager_x_test) {
            let test_sem = rep_block.eval_with_scratch(xt, &mut w.eval, &mut w.tmp_buf)?;
            child.attach_replaced_test_sem(parent_te, rep_idx, test_sem);
        }
        Ok(ReplacementOutcome {
            child: Some(child),
            evals: 1,
            recycled: [None, None],
        })
    }
}

/// Result of attempting block replacement in `f64` SLIM.
struct ReplacementOutcome {
    child: Option<SlimIndividual>,
    evals: usize,
    recycled: [Option<Vec<f64>>; 2],
}

#[inline]
fn resolve_delta_sources<'a>(
    block: &'a SlimBlock,
    t1: &'a ExecTreeSource,
    t2: &'a Option<ExecTreeSource>,
    shared: &'a [Vec<f64>],
) -> (DeltaTreeSource<'a>, Option<DeltaTreeSource<'a>>) {
    match block {
        SlimBlock::TwoTreeDelta { tree1, tree2, .. } => (
            t1.as_delta_source(tree1, shared),
            Some(
                t2.as_ref()
                    .expect("two tree t2")
                    .as_delta_source(tree2, shared),
            ),
        ),
        SlimBlock::OneTreeDelta { tree, .. } => (t1.as_delta_source(tree, shared), None),
        SlimBlock::Base(e) => (DeltaTreeSource::Expr(e), None),
    }
}

#[inline]
fn plan_block_and_misses(plan: &OffspringPlan) -> Option<(&SlimBlock, bool, bool)> {
    match plan {
        SlimPlan::Inflate {
            block,
            cache: (t1, t2),
            ..
        }
        | SlimPlan::FittedStep {
            unit_block: block,
            cache: (t1, t2),
            ..
        } => Some((block, t1.is_none(), t2.is_none())),
        _ => None,
    }
}

impl SlimBackend for F64SlimBackend {
    type Scalar = f64;
    type Individual = SlimIndividual;
    type WorkerScratch = SlimWorkerScratch;
    type PlanCache = CachedBlockSems;
    type TreeSrc = ExecTreeSource;
    type Phase2Data = F64Phase2;
    type SharedRun = F64SharedRun;

    const DRAW_SINGLE_NON_BASE_RNG: bool = false;
    const USE_LPT_SORT: bool = true;

    fn new(ctx: &SlimRunContext<'_>) -> Self {
        let config = ctx.config;
        let omit_block_train_semantics = config.p_inflate == 1.0
            && config.step_strategy != SlimStepStrategy::FittedWithReplacement
            && (config.copy_parent
                || (config.max_depth.is_none() && ctx.block_limit == usize::MAX));
        let cache_enabled = ctx.x_train.n_rows() <= SEMANTIC_CACHE_MAX_ROWS;
        Self {
            phase2: F64Phase2 {
                omit_block_train_semantics,
            },
            cache_enabled,
            cache: SlimExprCache::new(EXPR_CACHE_MAX_ENTRIES, SlimExprCache::DEFAULT_MAX_BYTES),
            test_val: F64TestValState {
                test_scratch: TestEvalScratch::new(),
                block_test_cache: HashMap::with_hasher(FxBuildHasher::default()),
                elite_test_preds: Vec::new(),
                last_elite: LastEliteTestIdentity::None,
                block_val_cache: HashMap::with_hasher(FxBuildHasher::default()),
                val_preds: Vec::new(),
            },
        }
    }

    fn buf_pool_limits(
        &self,
        ctx: &SlimRunContext<'_>,
        n_off_max: usize,
        n_test: usize,
    ) -> (usize, usize) {
        let max_train = if self.phase2.omit_block_train_semantics {
            n_off_max.saturating_add(16)
        } else {
            let est_blocks = ((n_off_max as f64) * ctx.config.p_inflate).ceil() as usize;
            n_off_max
                .saturating_add(est_blocks)
                .saturating_add(16)
                .min(n_off_max.saturating_mul(2).saturating_add(16))
        };
        (max_train, if n_test > 0 { n_off_max } else { 0 })
    }

    #[inline]
    fn phase2_data(&self) -> &Self::Phase2Data {
        &self.phase2
    }

    #[inline]
    fn omit_block_train_semantics(&self) -> bool {
        self.phase2.omit_block_train_semantics
    }

    fn eval_gen0_expr(
        _data: &Self::Phase2Data,
        ctx: &SlimRunContext<'_>,
        w: &mut Self::WorkerScratch,
        expr: &ExprNode,
    ) -> Result<Gen0Item<f64>> {
        let mut train_vec = Vec::with_capacity(ctx.x_train.n_rows());
        let fitness = expr.eval_into_and_score(
            ctx.x_train,
            ctx.y_train,
            &ctx.train_metric,
            true,
            &mut w.eval,
            &mut train_vec,
            &mut w.clamp_buf,
        )?;
        let test_sem = match ctx.eager_x_test {
            Some(xt) => Some(Arc::new(expr.eval_with_scratch(xt, &mut w.eval)?)),
            None => None,
        };
        Ok(Gen0Item {
            train_agg: Arc::new(train_vec),
            test_sem,
            fitness,
            nodes: 0,
            depth: 0,
        })
    }

    fn build_gen0_ind(
        &self,
        ctx: &SlimRunContext<'_>,
        expr: ExprNode,
        item: &Gen0Item<f64>,
    ) -> SlimIndividual {
        SlimIndividual::from_base_shared(
            ctx.config.slim_version,
            expr,
            Arc::clone(&item.train_agg),
            item.test_sem.as_ref().map(Arc::clone),
            item.fitness,
            ctx.config.reconstruct,
            self.phase2.omit_block_train_semantics,
        )
    }

    fn lookup_plan_cache(&self, block: &SlimBlock) -> CachedBlockSems {
        if !self.cache_enabled {
            return (None, None);
        }
        match block {
            SlimBlock::TwoTreeDelta { tree1, tree2, .. } => (
                self.cache.get(tree1).cloned(),
                self.cache.get(tree2).cloned(),
            ),
            SlimBlock::OneTreeDelta { tree, .. } => (self.cache.get(tree).cloned(), None),
            SlimBlock::Base(_) => (None, None),
        }
    }

    fn init_gen_counts(
        &self,
        plans: &[OffspringPlan],
        parents: &[SlimIndividual],
        n_elites_copied: usize,
        fallbacks: usize,
        collect_stats: bool,
    ) -> SlimGenCounts {
        if collect_stats {
            count_slim_plan_stats(plans, parents, n_elites_copied, fallbacks)
        } else {
            SlimGenCounts::default()
        }
    }

    fn prepare_phase1(
        &mut self,
        plans: &[OffspringPlan],
        parents: &mut [SlimIndividual],
        ctx: &SlimRunContext<'_>,
        buf_pool: &mut BufferPool<f64>,
    ) -> Phase1Prep<F64SharedRun> {
        let n_train = ctx.x_train.n_rows();
        let n_slots = plans.len();
        // 1. Deduplicate identical Deflate / InformedDeflate slots into zero-compute CloneSlots.
        let mut clone_slots: Vec<(usize, usize)> = Vec::new();
        let mut is_clone_slot = vec![false; n_slots];
        if n_train >= 512 {
            fn dedup_slot<K: Eq + std::hash::Hash>(
                map: &mut HashMap<K, usize, FxBuildHasher>,
                key: K,
                slot: usize,
                clone_slots: &mut Vec<(usize, usize)>,
                is_clone_slot: &mut [bool],
            ) {
                if let Some(&rep) = map.get(&key) {
                    clone_slots.push((slot, rep));
                    is_clone_slot[slot] = true;
                } else {
                    map.insert(key, slot);
                }
            }
            let mut deflate_seen: HashMap<(usize, usize), usize, FxBuildHasher> =
                HashMap::with_hasher(FxBuildHasher::default());
            let mut inf_deflate_seen: HashMap<(usize, usize, usize), usize, FxBuildHasher> =
                HashMap::with_hasher(FxBuildHasher::default());
            for (slot, plan) in plans.iter().enumerate() {
                match *plan {
                    SlimPlan::Deflate { p_idx, remove_idx } => dedup_slot(
                        &mut deflate_seen,
                        (p_idx, remove_idx),
                        slot,
                        &mut clone_slots,
                        &mut is_clone_slot,
                    ),
                    SlimPlan::InformedDeflate {
                        p_idx,
                        cands,
                        n_cands: 1,
                    } => dedup_slot(
                        &mut deflate_seen,
                        (p_idx, cands[0]),
                        slot,
                        &mut clone_slots,
                        &mut is_clone_slot,
                    ),
                    SlimPlan::InformedDeflate {
                        p_idx,
                        cands,
                        n_cands: 2,
                    } => {
                        let (a, b) = if cands[0] <= cands[1] {
                            (cands[0], cands[1])
                        } else {
                            (cands[1], cands[0])
                        };
                        dedup_slot(
                            &mut inf_deflate_seen,
                            (p_idx, a, b),
                            slot,
                            &mut clone_slots,
                            &mut is_clone_slot,
                        );
                    }
                    _ => {}
                }
            }
        }

        // 2. Count parent readers across surviving plans & frequency-count missed trees.
        fn note_miss<'a>(
            tree: &'a ExprNode,
            tree_freq: &mut HashMap<&'a ExprKey, (usize, u32, usize), FxBuildHasher>,
            next_seen_id: &mut usize,
        ) {
            let key = ExprKey::from_ref(tree);
            if let Some(entry) = tree_freq.get_mut(key) {
                entry.1 = entry.1.saturating_add(1);
            } else {
                let id = *next_seen_id;
                *next_seen_id += 1;
                tree_freq.insert(key, (id, 1, tree.node_count()));
            }
        }

        let mut read_count = vec![0usize; parents.len()];
        let min_entry_bytes = slim_min_cache_entry_bytes(n_train);
        let cache_slots_left = if self.cache_enabled {
            self.cache.remaining_slots(min_entry_bytes)
        } else {
            0
        };
        let run_tree_dedup = n_train >= 1_024 || cache_slots_left > 0;
        let mut tree_freq: HashMap<&ExprKey, (usize, u32, usize), FxBuildHasher> =
            HashMap::with_hasher(FxBuildHasher::default());
        let mut next_seen_id = 0usize;

        for (slot, plan) in plans.iter().enumerate() {
            if is_clone_slot[slot] {
                continue;
            }
            read_count[plan.parent_idx()] += 1;
            if run_tree_dedup {
                if let Some((block, m1, m2)) = plan_block_and_misses(plan) {
                    match block {
                        SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
                            if m1 {
                                note_miss(tree1, &mut tree_freq, &mut next_seen_id);
                            }
                            if m2 {
                                note_miss(tree2, &mut tree_freq, &mut next_seen_id);
                            }
                        }
                        SlimBlock::OneTreeDelta { tree, .. } if m1 => {
                            note_miss(tree, &mut tree_freq, &mut next_seen_id);
                        }
                        _ => {}
                    }
                }
            }
        }

        // 3. Reclaim dead parents (read_count == 0) BEFORE allocating Phase-2 buffers!
        reclaim_dead_parents(parents, &read_count, ctx.config.slim_version, buf_pool);

        // 4. Frequency-gated Phase-2a shared task selection (freq >= 2 or depth-<=2 cache admission).
        let vec_bytes = n_train.saturating_mul(std::mem::size_of::<f64>()).max(1);
        let max_dedup_tasks = SHARED_DEDUP_MAX_BYTES / vec_bytes;

        let mut candidates: Vec<(&ExprKey, usize, u32, bool)> = tree_freq
            .into_iter()
            .filter_map(|(key, (seen_id, freq, nodes))| {
                let cache_eligible = cache_slots_left > 0 && nodes <= CACHE_ADMIT_MAX_NODES;
                ((n_train >= 1_024 && freq >= 2) || cache_eligible).then_some((
                    key,
                    seen_id,
                    freq,
                    cache_eligible,
                ))
            })
            .collect();
        let shared_run = if candidates.is_empty() {
            F64SharedRun::default()
        } else {
            candidates.sort_unstable_by_key(|&(_, seen_id, _, _)| seen_id);
            let mut cache_admitted = 0usize;
            let mut chosen: Vec<(&ExprKey, usize, bool)> = Vec::new();
            let mut dedup_only: Vec<(&ExprKey, usize, u32)> = Vec::new();
            for (key, seen_id, freq, cache_eligible) in candidates {
                if cache_eligible && cache_admitted < cache_slots_left {
                    chosen.push((key, seen_id, true));
                    cache_admitted += 1;
                } else if n_train >= 1_024 && freq >= 2 {
                    dedup_only.push((key, seen_id, freq));
                }
            }
            if dedup_only.len() > max_dedup_tasks {
                dedup_only.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
                dedup_only.truncate(max_dedup_tasks);
            }
            chosen.extend(
                dedup_only
                    .into_iter()
                    .take(max_dedup_tasks)
                    .map(|(k, id, _)| (k, id, false)),
            );
            chosen.sort_unstable_by_key(|&(_, seen_id, _)| seen_id);

            let mut key_to_task: HashMap<&ExprKey, usize, FxBuildHasher> =
                HashMap::with_capacity_and_hasher(chosen.len(), FxBuildHasher::default());
            let mut shared_tasks = Vec::with_capacity(chosen.len());
            let mut shared_bufs = Vec::with_capacity(chosen.len());
            for (key, _, admit_to_cache) in chosen {
                key_to_task.insert(key, shared_tasks.len());
                let buf = if admit_to_cache {
                    Vec::with_capacity(n_train)
                } else {
                    buf_pool.take_train()
                };
                shared_tasks.push(SharedTreeTask {
                    expr: key.0.clone(),
                    admit_to_cache,
                });
                shared_bufs.push(buf);
            }
            let mut slot_tasks = vec![(None, None); n_slots];
            for (slot, plan) in plans.iter().enumerate() {
                if is_clone_slot[slot] {
                    continue;
                }
                let Some((block, c1, c2)) = plan_block_and_misses(plan) else {
                    continue;
                };
                let task_for = |miss: bool, tree: &ExprNode| {
                    miss.then(|| key_to_task.get(ExprKey::from_ref(tree)).copied())
                        .flatten()
                };
                slot_tasks[slot] = match block {
                    SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
                        (task_for(c1, tree1), task_for(c2, tree2))
                    }
                    SlimBlock::OneTreeDelta { tree, .. } => (task_for(c1, tree), None),
                    SlimBlock::Base(_) => (None, None),
                };
            }
            F64SharedRun {
                shared_tasks,
                shared_bufs,
                slot_tasks,
            }
        };

        Phase1Prep {
            read_count,
            is_clone_slot,
            clone_slots,
            shared_run,
        }
    }

    fn resolve_plan_sources(
        block: &SlimBlock,
        cache: CachedBlockSems,
        slot: usize,
        shared_run: &F64SharedRun,
    ) -> (ExecTreeSource, Option<ExecTreeSource>) {
        let pick =
            |arc_opt: Option<Arc<Vec<f64>>>, task_opt: Option<usize>| match (arc_opt, task_opt) {
                (Some(arc), _) => ExecTreeSource::Cached(arc),
                (None, Some(tid)) => ExecTreeSource::Shared(tid),
                (None, None) => ExecTreeSource::Inline,
            };
        let (c1, c2) = cache;
        let (s1, s2) = shared_run
            .slot_tasks
            .get(slot)
            .copied()
            .unwrap_or((None, None));
        match block {
            SlimBlock::TwoTreeDelta { .. } => (pick(c1, s1), Some(pick(c2, s2))),
            SlimBlock::OneTreeDelta { .. } => (pick(c1, s1), None),
            SlimBlock::Base(_) => (ExecTreeSource::Inline, None),
        }
    }

    fn eval_shared_tasks(
        _data: &F64Phase2,
        shared_run: &mut F64SharedRun,
        ctx: &SlimRunContext<'_>,
        scratch_pool: &mut ScratchPool<SlimWorkerScratch>,
        max_len: Option<usize>,
    ) -> Result<Vec<Vec<f64>>> {
        if shared_run.shared_tasks.is_empty() {
            return Ok(Vec::new());
        }
        let logistic_delta =
            ctx.config.slim_version.two_trees() || ctx.config.slim_version.uses_sigmoid();
        let shared_bufs = std::mem::take(&mut shared_run.shared_bufs);
        let work: Vec<(&ExprNode, Vec<f64>)> = shared_run
            .shared_tasks
            .iter()
            .zip(shared_bufs)
            .map(|(t, b)| (&t.expr, b))
            .collect();
        scratch_pool.try_map_with_max_len(
            work,
            ctx.pool,
            max_len,
            SlimWorkerScratch::default,
            |w, (expr, mut buf)| {
                if logistic_delta {
                    expr.eval_logistic_into(ctx.x_train, &mut w.eval, &mut buf)?;
                } else {
                    expr.eval_into(ctx.x_train, &mut w.eval, &mut buf)?;
                }
                Ok(buf)
            },
        )
    }

    #[inline]
    fn plan_cost_weight(plan: &ExecPlan<f64, ExecTreeSource>) -> u8 {
        match plan {
            ExecPlan::Copy(_) => 0,
            ExecPlan::Deflate { .. } => 2,
            ExecPlan::InformedDeflate { n_cands, .. } => {
                if *n_cands >= 2 {
                    3
                } else {
                    2
                }
            }
            ExecPlan::Inflate { t1, t2, .. } => {
                let misses = u8::from(t1.is_miss())
                    + u8::from(t2.as_ref().is_some_and(ExecTreeSource::is_miss));
                1 + misses + u8::from(misses > 0)
            }
            ExecPlan::FittedStep { .. } => 5,
        }
    }

    fn exec_plan(
        data: &F64Phase2,
        ctx: &SlimRunContext<'_>,
        parents: &[SlimIndividual],
        shared_sems: &[Vec<f64>],
        w: &mut SlimWorkerScratch,
        slot_idx: usize,
        plan: ExecPlan<f64, ExecTreeSource>,
    ) -> Result<BuiltSlot<SlimIndividual, f64>> {
        let cfg = ctx.config;
        let reconstruct = cfg.reconstruct;
        let y_train = ctx.y_train;
        let train_metric = &ctx.train_metric;

        match plan {
            ExecPlan::Copy(p_idx) => Ok(BuiltSlot::plain(
                slot_idx,
                copy_parent_offspring(
                    &parents[p_idx],
                    reconstruct,
                    y_train,
                    train_metric,
                    &mut w.clamp_buf,
                ),
                [None, None],
            )),
            ExecPlan::Deflate {
                p_idx,
                remove_idx,
                agg_buf,
                in_place_agg,
            } => {
                let (child, unused) = parents[p_idx].without_block_with_target(
                    remove_idx,
                    reconstruct,
                    y_train,
                    train_metric,
                    agg_buf,
                    in_place_agg,
                    &mut w.clamp_buf,
                );
                Ok(BuiltSlot::plain(slot_idx, child, [unused, None]))
            }
            ExecPlan::InformedDeflate {
                p_idx,
                cands,
                n_cands,
                buf0,
                buf1,
                in_place_single,
            } => {
                let parent = &parents[p_idx];
                if n_cands == 0 {
                    let child = copy_parent_offspring(
                        parent,
                        reconstruct,
                        y_train,
                        train_metric,
                        &mut w.clamp_buf,
                    );
                    return Ok(BuiltSlot::plain(slot_idx, child, [Some(buf0), Some(buf1)]));
                }
                if n_cands == 1 {
                    let (child, unused) = parent.without_block_with_target(
                        cands[0],
                        reconstruct,
                        y_train,
                        train_metric,
                        buf0,
                        in_place_single,
                        &mut w.clamp_buf,
                    );
                    return Ok(BuiltSlot::plain(slot_idx, child, [unused, Some(buf1)]));
                }
                let (child, loser_buf) = parent.without_best_of_two_blocks(
                    cands[0],
                    cands[1],
                    reconstruct,
                    cfg.minimization,
                    y_train,
                    train_metric,
                    buf0,
                    buf1,
                    &mut w.clamp_buf,
                );
                Ok(BuiltSlot::plain(slot_idx, child, [loser_buf, None]))
            }
            ExecPlan::Inflate {
                p_idx,
                block,
                t1,
                t2,
                agg_buf,
                in_place_agg,
                block_buf,
                ..
            } => {
                let parent = &parents[p_idx];
                let (t1_src, t2_src) = resolve_delta_sources(&block, &t1, &t2, shared_sems);
                let eval_eager_test =
                    |b: &SlimBlock, w: &mut SlimWorkerScratch| -> Result<Option<Vec<f64>>> {
                        match (parent.test_semantics(), ctx.eager_x_test) {
                            (Some(_), Some(xt)) => Ok(Some(b.eval_with_scratch(
                                xt,
                                &mut w.eval,
                                &mut w.tmp_buf,
                            )?)),
                            _ => Ok(None),
                        }
                    };
                let target = if in_place_agg {
                    AggTarget::InPlace(agg_buf)
                } else if let Some(parent_agg) = parent.train_agg_slice() {
                    AggTarget::OutOfPlace {
                        parent: parent_agg,
                        out: agg_buf,
                    }
                } else {
                    let mut b_sem =
                        block_buf.unwrap_or_else(|| Vec::with_capacity(ctx.x_train.n_rows()));
                    eval_delta_block_from_sources_into(
                        &block,
                        t1_src,
                        t2_src,
                        ctx.x_train,
                        &mut w.eval,
                        &mut b_sem,
                    )?;
                    let test_block_sem = eval_eager_test(&block, w)?;
                    let child = parent.with_inflated_block(
                        InflatedBlock {
                            block,
                            train_sem: b_sem,
                            test_sem: test_block_sem,
                        },
                        reconstruct,
                        y_train,
                        train_metric,
                        &mut w.clamp_buf,
                    );
                    return Ok(BuiltSlot::plain(slot_idx, child, [Some(agg_buf), None]));
                };

                let (new_agg, block_train_sem, score) = eval_block_and_inflate_fused(
                    &block,
                    t1_src,
                    t2_src,
                    ctx.x_train,
                    y_train,
                    train_metric,
                    target,
                    block_buf,
                    &mut w.eval,
                    &mut w.clamp_buf,
                )?;
                let test_block_sem = eval_eager_test(&block, w)?;
                let child = parent.with_inflated_fused(
                    block,
                    new_agg,
                    block_train_sem,
                    test_block_sem,
                    score,
                    reconstruct,
                );
                Ok(BuiltSlot::plain(slot_idx, child, [None, None]))
            }
            ExecPlan::FittedStep {
                p_idx,
                unit_block,
                t1,
                t2,
                try_inflate,
                replace_cands,
                mut h_buf,
                mut agg_buf,
            } => {
                let parent = &parents[p_idx];
                let (t1_src, t2_src) = resolve_delta_sources(&unit_block, &t1, &t2, shared_sems);
                eval_delta_block_from_sources_into(
                    &unit_block,
                    t1_src,
                    t2_src,
                    ctx.x_train,
                    &mut w.eval,
                    &mut h_buf,
                )?;
                let fallback =
                    |evals: usize, rec: [Option<Vec<f64>>; 2], w: &mut SlimWorkerScratch| {
                        let copy_eval = usize::from(parent.fitness.is_none());
                        BuiltSlot {
                            slot_idx,
                            child: copy_parent_offspring(
                                parent,
                                reconstruct,
                                y_train,
                                train_metric,
                                &mut w.clamp_buf,
                            ),
                            extra_evals: evals + copy_eval,
                            extra_copies: 1,
                            extra_fallbacks: 1,
                            recycled: rec,
                        }
                    };
                let Some(parent_agg) = parent.train_agg_slice() else {
                    return Ok(fallback(0, [Some(h_buf), Some(agg_buf)], w));
                };
                let parent_fit = parent.fitness.unwrap_or_else(|| {
                    eval_clamped_slice(parent_agg, y_train, train_metric, &mut w.clamp_buf)
                });
                let mut evals_done = 0usize;
                let (max_h, h_norm_sq) = if try_inflate {
                    let (a_opt, max_h, h_norm_sq) = fit_bounded_step_from_slices(
                        y_train,
                        parent_agg,
                        &h_buf,
                        cfg.ms_lower,
                        cfg.ms_upper,
                    );
                    if let Some(a_star) = a_opt {
                        let fitted_block = block_with_ms(&unit_block, a_star);
                        let scale_h_now =
                            replace_cands.is_none() && !data.omit_block_train_semantics;
                        let score = combine_scaled_sum_and_eval_into(
                            parent_agg,
                            &mut h_buf,
                            a_star,
                            scale_h_now,
                            y_train,
                            train_metric,
                            &mut agg_buf,
                            &mut w.clamp_buf,
                        );
                        evals_done += 1;
                        if score.is_finite() && is_strictly_better_fit(score, parent_fit, true) {
                            let (block_train_sem, recycled_h) = if data.omit_block_train_semantics {
                                (None, Some(h_buf))
                            } else {
                                if !scale_h_now {
                                    scale_slice_in_place(&mut h_buf, a_star);
                                }
                                (Some(h_buf), None)
                            };
                            let test_sem = match (parent.test_semantics(), ctx.eager_x_test) {
                                (Some(_), Some(xt)) => Some(fitted_block.eval_with_scratch(
                                    xt,
                                    &mut w.eval,
                                    &mut w.tmp_buf,
                                )?),
                                _ => None,
                            };
                            let child = parent.with_inflated_fused(
                                fitted_block,
                                agg_buf,
                                block_train_sem,
                                test_sem,
                                score,
                                reconstruct,
                            );
                            return Ok(BuiltSlot {
                                slot_idx,
                                child,
                                extra_evals: evals_done,
                                extra_copies: 0,
                                extra_fallbacks: 0,
                                recycled: [recycled_h, None],
                            });
                        }
                    }
                    (max_h, h_norm_sq)
                } else {
                    let mut max_h = 0.0_f64;
                    let mut h_norm_sq = 0.0_f64;
                    let mut h_finite = true;
                    for &hi in &h_buf {
                        if !hi.is_finite() {
                            h_finite = false;
                            break;
                        }
                        max_h = max_h.max(hi.abs());
                        h_norm_sq += hi * hi;
                    }
                    (if h_finite { max_h } else { 0.0 }, h_norm_sq)
                };

                if let Some(cands) = replace_cands {
                    let rep = ReplacementEvalCtx {
                        max_depth: cfg.max_depth,
                        ms_bounds: (cfg.ms_lower, cfg.ms_upper),
                        reconstruct,
                        y_train,
                        train_metric,
                        eager_x_test: ctx.eager_x_test,
                    }
                    .try_replace_best_candidate(
                        ParentResidual {
                            parent,
                            agg: parent_agg,
                            fit: parent_fit,
                            max_h,
                            h_norm_sq,
                        },
                        &unit_block,
                        h_buf,
                        agg_buf,
                        cands,
                        w,
                    )?;
                    let total_evals = evals_done + rep.evals;
                    if let Some(child) = rep.child {
                        return Ok(BuiltSlot {
                            slot_idx,
                            child,
                            extra_evals: total_evals,
                            extra_copies: 0,
                            extra_fallbacks: 0,
                            recycled: rep.recycled,
                        });
                    }
                    return Ok(fallback(total_evals, rep.recycled, w));
                }
                Ok(fallback(evals_done, [Some(h_buf), Some(agg_buf)], w))
            }
        }
    }

    fn finish_shared_tasks(
        &mut self,
        shared_run: F64SharedRun,
        shared_sems: Vec<Vec<f64>>,
        buf_pool: &mut BufferPool<f64>,
    ) {
        for (task, sem) in shared_run.shared_tasks.into_iter().zip(shared_sems) {
            if task.admit_to_cache {
                let bytes = cache_entry_bytes(&task.expr, sem.len());
                self.cache.insert_owned(task.expr, Arc::new(sem), bytes);
            } else {
                buf_pool.reclaim_train(sem);
            }
        }
    }

    fn pop_semantic_diversity(
        pop: &PopState<SlimIndividual>,
        pool: Option<&rayon::ThreadPool>,
    ) -> f64 {
        semantic_diversity_from_slice(&pop.individuals, pool)
    }

    fn eval_validation(
        &mut self,
        _ctx: &SlimRunContext<'_>,
        pop: &PopState<SlimIndividual>,
        best_idx: usize,
        x_val: &Matrix,
        y_val: &[f64],
        val_metric: &PreparedMetric<'_>,
    ) -> Result<f64> {
        let ind = &pop.individuals[best_idx];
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
                &mut self.test_val.block_val_cache,
                block,
                x_val,
                operator,
                i == 0,
                &mut self.test_val.val_preds,
                &mut self.test_val.test_scratch,
            )?;
        }
        clamp_slice_in_place(&mut self.test_val.val_preds, CLAMP_MIN, CLAMP_MAX);
        Ok(val_metric.evaluate(y_val, &self.test_val.val_preds))
    }

    fn eval_elite_test_on_pop(
        &mut self,
        ctx: &SlimRunContext<'_>,
        pop: &mut PopState<SlimIndividual>,
        best_idx: usize,
        x_test: &Matrix,
        y_test: &[f64],
        metric: &PreparedMetric<'_>,
    ) -> Result<(Option<f64>, bool)> {
        let ind = &pop.individuals[best_idx];
        let out = &mut self.test_val;
        let operator = ind.version.operator();
        if ctx.config.reconstruct {
            let Some(blocks) = ind.blocks.as_deref().filter(|b| !b.is_empty()) else {
                return Ok((ind.test_fitness, false));
            };
            let matched = matches!(&out.last_elite, LastEliteTestIdentity::Blocks(p) if weak_slice_matches(p, blocks));
            if !matched {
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
        } else {
            let Some(sems) = ind.test_semantics() else {
                return Ok((ind.test_fitness, false));
            };
            let Some((first, rest)) = sems.split_first() else {
                return Ok((ind.test_fitness, false));
            };
            let matched = matches!(&out.last_elite, LastEliteTestIdentity::TestSems(p) if weak_slice_matches(p, sems));
            if !matched {
                out.elite_test_preds.clear();
                out.elite_test_preds.extend_from_slice(first);
                for block_sem in rest {
                    accumulate_slice_in_place(&mut out.elite_test_preds, block_sem, operator);
                }
                clamp_slice_in_place(&mut out.elite_test_preds, CLAMP_MIN, CLAMP_MAX);
                out.last_elite =
                    LastEliteTestIdentity::TestSems(sems.iter().map(Arc::downgrade).collect());
            }
        }
        let score = ind
            .test_fitness
            .unwrap_or_else(|| metric.evaluate(y_test, &out.elite_test_preds));
        Ok((Some(score), true))
    }

    #[inline]
    fn elite_test_preds(&self) -> &[f64] {
        &self.test_val.elite_test_preds
    }

    fn snapshot_elite<'p>(
        _ctx: &SlimRunContext<'_>,
        pop: &'p PopState<SlimIndividual>,
        elites: &'p [SlimIndividual],
        best_idx: usize,
        _test_fit: Option<f64>,
    ) -> Cow<'p, SlimIndividual> {
        Cow::Borrowed(elites.first().unwrap_or(&pop.individuals[best_idx]))
    }

    fn cache_stats(&self, n_train: usize) -> SlimCacheStats {
        let min_entry_bytes = slim_min_cache_entry_bytes(n_train);
        SlimCacheStats {
            entries: self.cache.len(),
            bytes: self.cache.bytes(),
            saturated: self.cache.is_saturated(min_entry_bytes),
        }
    }

    fn finalize_elite_test(
        &mut self,
        ctx: &SlimRunContext<'_>,
        elite: &mut SlimIndividual,
    ) -> Result<()> {
        if let (Some((x_test, y_test)), Some(test_metric)) =
            (ctx.test_pair, ctx.test_metric.as_ref())
        {
            if ctx.config.reconstruct {
                elite.populate_test_semantics_and_fitness(
                    x_test,
                    y_test,
                    test_metric,
                    &mut self.test_val.test_scratch.scratch,
                    &mut self.test_val.test_scratch.tmp_buf,
                )?;
            } else if elite.test_fitness.is_none() {
                elite.evaluate_test_fitness(y_test, test_metric);
            }
        }
        elite.n_features = Some(ctx.x_train.n_cols());
        Ok(())
    }
}

fn build_run_info(config: &SlimConfig) -> RunInfo {
    RunInfo {
        algo: config.slim_version.as_str().to_string(),
        run_id: new_run_id(config.seed),
        dataset_name: config.dataset_name.clone(),
    }
}

fn run_slim_with_backend<B: SlimBackend>(
    ctx: &SlimRunContext<'_>,
    log_path: Option<&Path>,
    collect_stats: bool,
    mut observer: Option<GenerationObserver<'_, SlimIndividual>>,
) -> Result<(SlimIndividual, RunStats)> {
    let mut rng = ChaCha8Rng::seed_from_u64(ctx.config.seed);
    let mut backend = B::new(ctx);
    let n_off_max = ctx
        .config
        .pop_size
        .saturating_sub(effective_elites(ctx.config.elitism, ctx.config.n_elites));
    let n_test = ctx.eager_x_test.map_or(0, Matrix::n_rows);
    let (max_train, max_test) = backend.buf_pool_limits(ctx, n_off_max, n_test);
    let mut scratch_pool = ScratchPool::<B::WorkerScratch>::new();
    let mut buf_pool =
        BufferPool::<B::Scalar>::new(ctx.x_train.n_rows(), n_test, max_train, max_test);
    let mut state = RunLoopState {
        log_writer: match log_path {
            Some(path) => GenerationLogWriter::open(path, ctx.config.log_level)?,
            None => None,
        },
        best_val_elite: None,
        has_val_elite_test_preds: false,
        es_state: EarlyStoppingState::new(
            &ctx.config.early_stopping,
            ctx.config.minimization,
            ctx.val_pair.is_some(),
        ),
    };
    let mut run_stats = RunStats::default();

    let (mut population, gen0_timing, gen0_counts) =
        initialize_generation_zero(ctx, &backend, &mut scratch_pool, &mut rng)?;
    let (mut elites, mut final_elite, flow) = finalize_generation(
        ctx,
        &mut backend,
        &mut population,
        (0, gen0_timing),
        gen0_counts,
        collect_stats,
        &mut run_stats,
        &mut state,
        &mut observer,
    )?;

    if flow.is_continue() {
        for generation in 1..=ctx.config.n_iter {
            let (next_pop, gen_timing, gen_counts) = evolve_generation(
                ctx,
                &mut backend,
                population,
                elites,
                &mut scratch_pool,
                &mut buf_pool,
                &mut rng,
                collect_stats,
            )?;
            population = next_pop;
            let (next_elites, maybe_elite, step) = finalize_generation(
                ctx,
                &mut backend,
                &mut population,
                (generation, gen_timing),
                gen_counts,
                collect_stats,
                &mut run_stats,
                &mut state,
                &mut observer,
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

    let mut elite = state
        .best_val_elite
        .take()
        .or(final_elite)
        .unwrap_or_else(|| {
            let (_, best_idx) = get_best_indices(&population.fits, 0, ctx.config.minimization);
            population.individuals[best_idx].to_slim_individual(ctx.x_train.n_cols(), true)
        });
    backend.finalize_elite_test(ctx, &mut elite)?;

    if let Some(mut writer) = state.log_writer {
        writer.flush()?;
    }
    write_settings_if_logged(
        ctx.config.log_path.as_deref(),
        ctx.config.log_level,
        &ctx.report_cfg.run_info.run_id,
        &ctx.config.settings_snapshot(ctx.test_pair.is_some()),
    )?;
    state.es_state.apply_to_run_stats(&mut run_stats);
    Ok((elite, run_stats))
}

/// Observe a training-only run with a maximum block count including the base.
pub fn slim_block_limit(
    x: &Matrix,
    y: &[f64],
    config: &SlimConfig,
    limit: std::num::NonZeroUsize,
    mut observer: impl FnMut(SlimGenerationSnapshot<'_>),
) -> Result<SlimIndividual> {
    let mut wrapped = |snap: SlimGenerationSnapshot<'_>, _: &GenerationStats| {
        observer(snap);
        ControlFlow::Continue(())
    };
    slim_inner(
        x,
        y,
        None,
        None,
        None,
        config,
        false,
        false,
        Some(&mut wrapped),
        limit.get(),
    )
    .map(|(elite, _)| elite)
}

#[allow(clippy::too_many_arguments)]
fn slim_inner(
    x_train: &Matrix,
    y_train: &[f64],
    validation_data: Option<(&Matrix, &[f64])>,
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &SlimConfig,
    record_test: bool,
    collect_stats: bool,
    observer: Option<GenerationObserver<'_, SlimIndividual>>,
    block_limit: usize,
) -> Result<(SlimIndividual, RunStats)> {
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
    let eager_x_test = test_pair.and_then(|(xt, _)| (!config.reconstruct).then_some(xt));
    let log_path = active_log_path(config.log_path.as_deref(), config.log_level);
    let needs_per_gen_test =
        test_pair.is_some() && (config.verbose || log_path.is_some() || record_test);
    let pool = cached_thread_pool(config.n_jobs)?;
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
        record_test,
        spec: TreeSpec {
            functions: &config.tree_functions,
            n_features: eff_x_train.n_cols(),
            constants: &config.tree_constants,
            prob_const: config.prob_const,
        },
        grow_opts: TreeGrowOptions {
            grow_terminal_prob: config.grow_terminal_prob,
            erc_range: config.erc_range,
        },
        config,
        p_deflate: 1.0 - config.p_inflate,
        train_metric: PreparedMetric::prepare(&config.fitness_function, eff_y_train),
        test_metric: test_pair.map(|(_, yt)| PreparedMetric::prepare(&config.fitness_function, yt)),
        pool: pool.as_deref(),
        report_cfg: ReportConfig {
            log_path,
            log_level: config.log_level,
            verbose: config.verbose,
            seed: config.seed,
            run_info: &run_info,
        },
    };

    match config.precision {
        crate::types::Precision::F64 => {
            run_slim_with_backend::<F64SlimBackend>(&ctx, log_path, collect_stats, observer)
        }
        crate::types::Precision::F32 => run_slim_with_backend::<super::f32_engine::F32SlimBackend>(
            &ctx,
            log_path,
            collect_stats,
            observer,
        ),
    }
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
        None,
        usize::MAX,
    )
    .map(|(elite, _)| elite)
}

/// Runs SLIM-GSGP with configurable validation, test evaluation, telemetry, and observer callback
/// via [`RunOptions`], returning [`RunOutcome`] (`model` and [`RunStats`]).
///
/// Produces bit-identical evolution and final elite to [`slim`], including across `n_jobs = 1`
/// and `n_jobs > 1`. When `opts.record_test` is `true` and test evaluation is active
/// (`config.test_elite && opts.x_test.is_some() && opts.y_test.is_some()`), evaluates the
/// generation elite's test fitness on every generation and supplies it in
/// [`GenerationSnapshot::elite_test_fitness`] and
/// [`GenerationSnapshot::elite_test_predictions`].
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`](crate::types::SlimError::InvalidConfig),
/// [`SlimError::InvalidInput`](crate::types::SlimError::InvalidInput), or
/// [`SlimError::ShapeMismatch`](crate::types::SlimError::ShapeMismatch) if inputs or `config` fail
/// validation, or [`SlimError::Io`](crate::types::SlimError::Io) if CSV logging fails.
pub fn slim_run(
    x_train: &Matrix,
    y_train: &[f64],
    config: &SlimConfig,
    opts: RunOptions<'_, SlimIndividual>,
) -> Result<RunOutcome<SlimIndividual>> {
    let RunOptions {
        validation,
        x_test,
        y_test,
        record_test,
        observer,
    } = opts;
    let (model, stats) = slim_inner(
        x_train,
        y_train,
        validation,
        x_test,
        y_test,
        config,
        record_test,
        true,
        observer,
        usize::MAX,
    )?;
    Ok(RunOutcome { model, stats })
}

#[cfg(test)]
mod tests {
    use super::super::population::SlimPopulation;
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
            "flora_engine_{label}_{}_{}",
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

    fn score_replacement_candidate(
        y_train: &[f64],
        parent_agg: &[f64],
        r: &[f64],
        g_j: &[f64],
        h: &[f64],
        r_j_buf: &mut Vec<f64>,
        ms_bounds: (f64, f64),
    ) -> Option<(f64, f64, f64)> {
        let mut max_h = 0.0_f64;
        let mut h_norm_sq = 0.0_f64;
        for &hi in h {
            if !hi.is_finite() {
                return None;
            }
            max_h = max_h.max(hi.abs());
            h_norm_sq += hi * hi;
        }
        score_replacement_candidate_with_h_stats(
            y_train, parent_agg, r, g_j, h, max_h, h_norm_sq, r_j_buf, ms_bounds,
        )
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

        let b1 = sample_delta_block(
            p0.version,
            0.3,
            cfg.init_depth,
            &spec,
            TreeGrowOptions::default(),
            &mut rng,
        );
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

        let b2 = sample_delta_block(
            p1.version,
            0.7,
            cfg.init_depth,
            &spec,
            TreeGrowOptions::default(),
            &mut rng,
        );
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
    fn slim_run_matches_slim_and_parallel_bit_for_bit() {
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
            let mut obs_fn_1t = |snap: SlimGenerationSnapshot<'_>, _: &GenerationStats| {
                snaps_1t.push((
                    snap.generation,
                    snap.elite.fitness.unwrap().to_bits(),
                    snap.elite_test_fitness.map(f64::to_bits),
                    snap.elite.blocks.clone(),
                ));
                ControlFlow::Continue(())
            };
            let obs_1t = slim_run(
                &x_train,
                &y_train,
                &base_cfg,
                RunOptions::<SlimIndividual>::new()
                    .with_test(&x_test, &y_test)
                    .with_record_test(true)
                    .with_observer(&mut obs_fn_1t),
            )
            .unwrap()
            .model;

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
            let mut obs_fn_4t = |snap: SlimGenerationSnapshot<'_>, _: &GenerationStats| {
                snaps_4t.push((
                    snap.generation,
                    snap.elite.fitness.unwrap().to_bits(),
                    snap.elite_test_fitness.map(f64::to_bits),
                    snap.elite.blocks.clone(),
                ));
                ControlFlow::Continue(())
            };
            let obs_4t = slim_run(
                &x_train,
                &y_train,
                &par_cfg,
                RunOptions::<SlimIndividual>::new()
                    .with_test(&x_test, &y_test)
                    .with_record_test(true)
                    .with_observer(&mut obs_fn_4t),
            )
            .unwrap()
            .model;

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
            let mut obs_fn_no_test = |snap: SlimGenerationSnapshot<'_>, _: &GenerationStats| {
                assert!(snap.elite_test_predictions.is_none());
                no_test_snaps.push((snap.generation, snap.elite_test_fitness));
                ControlFlow::Continue(())
            };
            let obs_no_test = slim_run(
                &x_train,
                &y_train,
                &base_cfg,
                RunOptions::<SlimIndividual>::new()
                    .with_test(&x_test, &y_test)
                    .with_record_test(false)
                    .with_observer(&mut obs_fn_no_test),
            )
            .unwrap()
            .model;
            assert_eq!(no_test_snaps.len(), base_cfg.n_iter + 1);
            assert!(no_test_snaps.iter().all(|(_, tf)| tf.is_none()));
            assert_eq!(
                obs_no_test.test_fitness.unwrap().to_bits(),
                base.test_fitness.unwrap().to_bits()
            );

            // Even with active CSV logging evaluating per-gen test fitness, record_test=false
            // must not leak elite_test_predictions into observer snapshots.
            let log_dir = temp_dir(&format!("slim_run_no_rec_logged_{elitism}"));
            let mut logged_cfg = base_cfg.clone();
            logged_cfg.log_path = Some(log_dir.join("log.csv"));
            logged_cfg.log_level = LogLevel::Basic;
            let mut obs_logged_no_rec = |snap: SlimGenerationSnapshot<'_>, _: &GenerationStats| {
                assert!(snap.elite_test_fitness.is_some());
                assert!(snap.elite_test_predictions.is_none());
                ControlFlow::Continue(())
            };
            let _ = slim_run(
                &x_train,
                &y_train,
                &logged_cfg,
                RunOptions::<SlimIndividual>::new()
                    .with_test(&x_test, &y_test)
                    .with_record_test(false)
                    .with_observer(&mut obs_logged_no_rec),
            )
            .unwrap();
            let _ = fs::remove_dir_all(&log_dir);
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

    #[test]
    fn fit_bounded_step_matches_analytical_optimum_clamps_and_rejects_degenerate() {
        // Interior optimum: r = [1, 2, -3], h = [2, 4, -6] => a* = 0.5.
        let r = [1.0, 2.0, -3.0];
        let h = [2.0, 4.0, -6.0];
        let a = fit_bounded_step(&r, &h, 0.0, 1.0).unwrap();
        assert!((a - 0.5).abs() < 1e-15);

        // Overflow-safe rescaling at huge magnitudes.
        let r_huge = [1e200, 2e200];
        let h_huge = [2e200, 4e200];
        let a_huge = fit_bounded_step(&r_huge, &h_huge, 0.0, 1.0).unwrap();
        assert!((a_huge - 0.5).abs() < 1e-15);

        // Tiny h above MIN_DELTA_NORM_SQ (1e-30) still fits cleanly; below is rejected.
        let r_small = [1e-10, 2e-10];
        let h_small = [2e-10, 4e-10];
        let a_small = fit_bounded_step(&r_small, &h_small, 0.0, 1.0).unwrap();
        assert!((a_small - 0.5).abs() < 1e-12);
        let h_too_tiny = [1e-16, 1e-16];
        assert!(fit_bounded_step(&[1e-16, 1e-16], &h_too_tiny, 0.0, 1.0).is_none());

        // Clamping to [ms_lower, ms_upper].
        let r_big = [10.0, 20.0];
        let h_unit = [1.0, 2.0];
        assert_eq!(fit_bounded_step(&r_big, &h_unit, 0.0, 1.5), Some(1.5));
        assert_eq!(
            fit_bounded_step(&[-10.0, -20.0], &h_unit, -1.5, 1.5),
            Some(-1.5)
        );
        // Clamping negative optimum to 0.0 triggers a* == 0.0 -> None.
        assert!(fit_bounded_step(&[-10.0, -20.0], &h_unit, 0.0, 1.0).is_none());

        // Zero or non-finite directions return None cleanly.
        assert!(fit_bounded_step(&r, &[0.0, 0.0, 0.0], 0.0, 1.0).is_none());
        assert!(fit_bounded_step(&r, &[1.0, f64::NAN, 0.0], 0.0, 1.0).is_none());
        assert!(fit_bounded_step(&[1.0, f64::INFINITY, 0.0], &h, 0.0, 1.0).is_none());
    }

    #[test]
    fn fitted_replacement_and_informed_deflate_are_thread_invariant_and_bit_exact() {
        let x_train = Matrix::from_rows(&[
            vec![1.0, -2.0, 0.5],
            vec![3.0, 0.25, -1.5],
            vec![-0.5, 4.0, 2.0],
            vec![2.25, -1.0, 0.75],
            vec![-2.0, 1.5, 3.0],
            vec![0.0, -0.5, -2.5],
            vec![1.2, 0.8, -0.4],
            vec![-1.3, 2.1, 1.4],
        ])
        .unwrap();
        let y_train = [1.5, -2.0, 3.25, 0.5, -1.0, 2.0, 0.9, -1.1];
        let x_test = Matrix::from_rows(&[vec![1.5, -0.5, 1.0], vec![-1.0, 2.5, -0.75]]).unwrap();
        let y_test = [0.75, -1.25];

        let configs = [
            SlimConfig {
                slim_version: SlimVersion::PlusSig2,
                step_strategy: SlimStepStrategy::Uniform,
                informed_deflate: false,
                grow_terminal_prob: None,
                erc_range: None,
                pop_size: 16,
                n_iter: 8,
                init_depth: 3,
                max_depth: Some(12),
                p_inflate: 0.5,
                ms_lower: -1.0,
                ms_upper: 2.0,
                seed: 31,
                ..SlimConfig::default()
            },
            SlimConfig {
                slim_version: SlimVersion::PlusSig2,
                step_strategy: SlimStepStrategy::Fitted,
                informed_deflate: false,
                grow_terminal_prob: Some(0.5),
                erc_range: Some((-2.0, 2.0)),
                pop_size: 16,
                n_iter: 8,
                init_depth: 3,
                max_depth: Some(12),
                p_inflate: 0.5,
                ms_lower: -2.0,
                ms_upper: 2.0,
                seed: 31,
                ..SlimConfig::default()
            },
            SlimConfig {
                slim_version: SlimVersion::PlusSig1,
                step_strategy: SlimStepStrategy::FittedWithReplacement,
                informed_deflate: true,
                grow_terminal_prob: Some(0.5),
                erc_range: Some((-1.5, 1.5)),
                pop_size: 16,
                n_iter: 10,
                init_depth: 3,
                max_depth: Some(9),
                p_inflate: 0.6,
                ms_lower: -2.0,
                ms_upper: 2.0,
                seed: 31,
                ..SlimConfig::default()
            },
            SlimConfig {
                slim_version: SlimVersion::PlusAbs,
                step_strategy: SlimStepStrategy::FittedWithReplacement,
                informed_deflate: true,
                grow_terminal_prob: None,
                erc_range: None,
                pop_size: 16,
                n_iter: 8,
                init_depth: 3,
                max_depth: Some(10),
                p_inflate: 0.4,
                ms_lower: 0.0,
                ms_upper: 2.0,
                seed: 31,
                ..SlimConfig::default()
            },
        ];

        for base_cfg in configs {
            let mut par_cfg = base_cfg.clone();
            par_cfg.n_jobs = 4;
            let mut no_recon_cfg = base_cfg.clone();
            no_recon_cfg.reconstruct = false;

            let seq = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &base_cfg).unwrap();
            let par = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &par_cfg).unwrap();
            let no_recon = slim(
                &x_train,
                &y_train,
                Some(&x_test),
                Some(&y_test),
                &no_recon_cfg,
            )
            .unwrap();

            assert_eq!(
                seq.fitness.unwrap().to_bits(),
                par.fitness.unwrap().to_bits()
            );
            assert_eq!(
                seq.test_fitness.unwrap().to_bits(),
                par.test_fitness.unwrap().to_bits()
            );
            assert_eq!(seq.blocks, par.blocks);
            assert_eq!(
                seq.fitness.unwrap().to_bits(),
                no_recon.fitness.unwrap().to_bits()
            );
            assert_eq!(
                seq.test_fitness.unwrap().to_bits(),
                no_recon.test_fitness.unwrap().to_bits()
            );
            assert!(seq.depth <= base_cfg.max_depth.unwrap());
            assert!(matches!(
                seq.blocks.as_ref().unwrap()[0].as_ref(),
                SlimBlock::Base(_)
            ));
            let pred_train = seq.predict(&x_train).unwrap();
            let agg_train = seq.aggregated_train_semantics().unwrap();
            if seq.deflates_since_refold() == 0 {
                assert_eq!(
                    pred_train.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    agg_train.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            } else {
                for (p, a) in pred_train.iter().zip(agg_train.iter()) {
                    assert!(
                        (p - a).abs() <= 1e-12,
                        "fast-deflate train prediction drift exceeded 1e-12: {p} vs {a}"
                    );
                }
            }
            assert_eq!(
                seq.predict(&x_test)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                seq.aggregated_test_semantics()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn gen1_size1_deflate_redirects_to_fitted_inflate_and_block_limit_triggers_replacement() {
        let x_train = Matrix::from_rows(&[
            vec![1.0, 2.0],
            vec![-1.5, 0.5],
            vec![2.0, -1.0],
            vec![0.5, 3.0],
            vec![-2.0, -1.5],
            vec![3.0, 1.0],
        ])
        .unwrap();
        let y_train = [4.5, -2.0, 1.5, 5.5, -4.0, 6.0];

        // With p_inflate = 0.0, Uniform + copy_parent keeps size == 1 at gen 1,
        // whereas Fitted redirects size-1 deflate to fitted inflate when block_limit > 1.
        let uniform_cfg = SlimConfig {
            pop_size: 14,
            n_iter: 1,
            init_depth: 3,
            max_depth: Some(12),
            p_inflate: 0.0,
            copy_parent: true,
            step_strategy: SlimStepStrategy::Uniform,
            seed: 55,
            ..SlimConfig::default()
        };
        let mut uniform_gen1_sizes = Vec::new();
        let mut obs_uniform = |snap: SlimGenerationSnapshot<'_>, _: &GenerationStats| {
            if snap.generation == 1 {
                uniform_gen1_sizes.push(snap.elite.size);
            }
            ControlFlow::Continue(())
        };
        let _ = slim_run(
            &x_train,
            &y_train,
            &uniform_cfg,
            RunOptions::<SlimIndividual>::new().with_observer(&mut obs_uniform),
        )
        .unwrap();
        assert_eq!(uniform_gen1_sizes, vec![1]);

        let fitted_cfg = SlimConfig {
            step_strategy: SlimStepStrategy::Fitted,
            ms_lower: -5.0,
            ms_upper: 5.0,
            ..uniform_cfg.clone()
        };
        let fitted_elite = slim(&x_train, &y_train, None, None, &fitted_cfg).unwrap();
        assert!(
            fitted_elite.size >= 2,
            "expected gen-1 size-1 deflate redirect to inflate, got size {}",
            fitted_elite.size
        );

        // Under block_limit = 2, FittedWithReplacement respects size <= 2 and replaces in place.
        let replace_cfg = SlimConfig {
            pop_size: 16,
            n_iter: 10,
            init_depth: 3,
            max_depth: Some(12),
            p_inflate: 0.9,
            ms_lower: -5.0,
            ms_upper: 5.0,
            step_strategy: SlimStepStrategy::FittedWithReplacement,
            seed: 99,
            ..SlimConfig::default()
        };
        let mut max_seen_size = 0usize;
        let rep_elite = slim_block_limit(
            &x_train,
            &y_train,
            &replace_cfg,
            std::num::NonZeroUsize::new(2).unwrap(),
            |snap| {
                max_seen_size = max_seen_size.max(snap.elite.size);
            },
        )
        .unwrap();
        assert!(max_seen_size <= 2);
        assert!(rep_elite.size <= 2);
        assert_eq!(
            rep_elite
                .predict(&x_train)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            rep_elite
                .aggregated_train_semantics()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn slim_step_fitting_replacement_scoring_and_inf_ordering_hardening() {
        // 1. Intermediate overflow in `(ratio * max_r) / max_h` avoided at 1.5e308.
        let r_big = [1.5e308, 1.5e308];
        let h_big = [1.0e308, 1.0e308];
        let a_big = fit_bounded_step(&r_big, &h_big, -10.0, 10.0).expect("finite step");
        assert!((a_big - 1.5).abs() < 1e-12, "got {a_big}");

        // 2. Intermediate underflow avoided when max_r ~ 1e-305 and max_h ~ 1e-14.
        let r_tiny = [1.0e-305, 0.0, 0.0, 0.0];
        let h_tiny = [1.0e-14, 1.0e-14, 1.0e-14, 1.0e-14];
        let a_tiny = fit_bounded_step(&r_tiny, &h_tiny, -1.0, 1.0).expect("non-zero tiny step");
        assert!(a_tiny > 0.0 && a_tiny.is_finite());

        // 3. score_replacement_candidate stays finite at 1e200 and 1e-200 and handles clamped agg.
        let mut buf = Vec::new();
        let y_hi = [2.0e200, -1.0e200];
        let agg_hi = [1.0e12, -1.0e12];
        let r_hi = [2.0e200 - 1.0e12, -1.0e200 + 1.0e12];
        let g_hi = [0.5e12, -0.5e12];
        let h_hi = [1.0, -0.5];
        let (a_hi, d_hi, m_hi) =
            score_replacement_candidate(&y_hi, &agg_hi, &r_hi, &g_hi, &h_hi, &mut buf, (-5.0, 5.0))
                .expect("replacement stays finite at 1e200");
        assert!(a_hi.is_finite() && d_hi.is_finite() && m_hi.is_finite() && m_hi > 1e199);

        let y_lo = [2.0e-200, -1.0e-200];
        let agg_lo = [1.0e-200, -0.5e-200];
        let r_lo = [1.0e-200, -0.5e-200];
        let g_lo = [0.5e-200, -0.25e-200];
        let h_lo = [1.0e-14, -0.5e-14];
        let (a_lo, d_lo, m_lo) =
            score_replacement_candidate(&y_lo, &agg_lo, &r_lo, &g_lo, &h_lo, &mut buf, (-5.0, 5.0))
                .expect("replacement stays finite at 1e-200");
        assert!(a_lo.is_finite() && d_lo.is_finite() && m_lo > 0.0);
        assert!(is_better_scaled_delta(-2.0, 1e-200, -1.0, 1e-200));
        assert!(is_better_scaled_delta(-2.0, 1e200, -1.0, 1e200));

        // 4. Clamped parent_agg (2e12) with g_j = 1.5e12 has unclamped post-removal residual -0.5e12.
        let y_cl = [0.0, 0.0];
        let agg_cl = [2.0e12, 2.0e12];
        let r_cl = [-1.0e12, -1.0e12];
        let g_cl = [1.5e12, 1.5e12];
        let h_cl = [1.0, 1.0];
        let (a_cl, _, _) = score_replacement_candidate(
            &y_cl,
            &agg_cl,
            &r_cl,
            &g_cl,
            &h_cl,
            &mut buf,
            (-1e12, 1e12),
        )
        .expect("clamped parent_agg replacement");
        assert!(
            a_cl < 0.0,
            "expected negative step for true post-removal residual -0.5e12, got {a_cl}"
        );

        // 5. is_strictly_better_fit honors ±Inf / NaN ordering consistently with compare_best_first.
        assert!(!is_strictly_better_fit(100.0, f64::NEG_INFINITY, true));
        assert!(is_strictly_better_fit(f64::NEG_INFINITY, 100.0, true));
        assert!(is_strictly_better_fit(f64::INFINITY, f64::NAN, true));
        assert!(!is_strictly_better_fit(-100.0, f64::INFINITY, false));
        assert!(is_strictly_better_fit(f64::INFINITY, -100.0, false));
        assert!(is_strictly_better_fit(f64::NEG_INFINITY, f64::NAN, false));
    }
}
