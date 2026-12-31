use super::config::{settings_summary, GsgpConfig, GsgpMutator, ALGO_NAME};
use super::f32_engine::F32GsgpBackend;
use super::operators::{
    crossover_size, eval_and_crossover, eval_and_one_tree, eval_and_two_tree,
    one_tree_mutation_size, two_tree_mutation_size, GsgpCrossoverTarget, GsgpTarget,
    GsgpTreeSource,
};
use super::tree::{GsgpNode, GsgpStructure, GsgpTree};
use crate::algorithms::common::{
    active_log_path, dedup_exprs, effective_elites, emit_generation_and_observe, resolve_test_pair,
    write_settings_if_logged, BoundedExprCache, BufferPool, EarlyStoppingState, FxHasher,
    GenerationEmit, GenerationObserver, GenerationReport, GenerationSnapshot, GenerationStats,
    ReportConfig, ResolvedTrainingSplit, RunOptions, RunOutcome, RunStats, ScratchPool,
    LARGE_N_FINE_GRAIN_ROWS, SEMANTIC_CACHE_MAX_ROWS,
};
use crate::diversity::gsgp_pop_div_from_vectors_clamped_with_pool;
use crate::fitness::PreparedMetric;
use crate::logger::{GenerationLogWriter, RunInfo};
use crate::selection::{get_best_indices, select_distinct_parents, tournament_select_index};
use crate::tree::{
    create_grow_random_tree_with_options, initialize_trees_with_options, EvalScratch, ExprKey,
    ExprNode, TreeGrowOptions, TreeSpec,
};
use crate::types::{Matrix, Precision, Result, SlimError, CLAMP_MAX, CLAMP_MIN};
use crate::utils::{cached_thread_pool, new_run_id, sample_uniform};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::{Arc, Weak};
use std::time::Instant;

const RANDOM_CACHE_MAX_ENTRIES: usize = 4_096;
/// Admit only shallow depth-<=2 trees (`node_count <= 3`, 62-98% of Grow draws) into the 4 MiB
/// cross-generation random-tree cache so one-off deep trees do not displace high-reuse entries.
const CACHE_ADMIT_MAX_NODES: usize = 3;
/// Cap transient within-generation shared-tree deduplication memory at 32 MiB.
const SHARED_DEDUP_MAX_BYTES: usize = 32 * 1024 * 1024;
const NODE_TEST_CACHE_PRUNE_THRESHOLD: usize = 1_024;
const NODE_TEST_CACHE_MAX_ENTRIES: usize = 2_048;

type FxBuildHasher = BuildHasherDefault<FxHasher>;
type NodeTestCache = HashMap<usize, (Weak<GsgpNode>, Arc<Vec<f64>>), FxBuildHasher>;

#[derive(Clone)]
struct CachedSem {
    train: Arc<Vec<f64>>,
    test: Option<Arc<Vec<f64>>>,
}

struct RandomTreeCaches {
    logistic: BoundedExprCache<CachedSem>,
    raw: BoundedExprCache<CachedSem>,
}

impl RandomTreeCaches {
    fn new() -> Self {
        Self {
            logistic: BoundedExprCache::new(
                RANDOM_CACHE_MAX_ENTRIES,
                BoundedExprCache::<CachedSem>::DEFAULT_MAX_BYTES,
            ),
            raw: BoundedExprCache::new(
                RANDOM_CACHE_MAX_ENTRIES,
                BoundedExprCache::<CachedSem>::DEFAULT_MAX_BYTES,
            ),
        }
    }
}

/// Read-only per-generation best-individual snapshot passed to [`gsgp_run`] observers.
pub type GsgpGenerationSnapshot<'a> = GenerationSnapshot<'a, GsgpTree>;

pub(super) struct GsgpRunContext<'a> {
    pub x_train: &'a Matrix,
    pub y_train: &'a [f64],
    pub val_pair: Option<(&'a Matrix, &'a [f64])>,
    pub test_pair: Option<(&'a Matrix, &'a [f64])>,
    pub train_metric: PreparedMetric<'a>,
    pub val_metric: Option<PreparedMetric<'a>>,
    pub test_metric: Option<PreparedMetric<'a>>,
    pub log_path: Option<&'a Path>,
    pub record_test: bool,
    pub needs_per_gen_test: bool,
    pub eager_test: bool,
    pub spec: TreeSpec<'a>,
    pub grow_options: TreeGrowOptions,
    pub config: &'a GsgpConfig,
    pub effective_n_elites: usize,
    pub cache_enabled: bool,
    pub run_info: RunInfo,
    pub pool: Option<&'a rayon::ThreadPool>,
}

impl<'a> GsgpRunContext<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        x_train: &'a Matrix,
        y_train: &'a [f64],
        val_pair: Option<(&'a Matrix, &'a [f64])>,
        x_test: Option<&'a Matrix>,
        y_test: Option<&'a [f64]>,
        config: &'a GsgpConfig,
        pool: Option<&'a rayon::ThreadPool>,
        record_test: bool,
    ) -> Self {
        let test_pair = resolve_test_pair(config.test_elite, x_test, y_test);
        let log_path = active_log_path(config.log_path.as_deref(), config.log_level);
        let needs_per_gen_test =
            test_pair.is_some() && (config.verbose || log_path.is_some() || record_test);
        // When `reconstruct == true`, evaluate test semantics lazily on elites only;
        // when `reconstruct == false`, propagate test semantics eagerly because predict() is unavailable.
        let eager_test = test_pair.is_some() && !config.reconstruct;
        let train_metric = PreparedMetric::prepare(&config.fitness_function, y_train);
        let val_metric =
            val_pair.map(|(_, yv)| PreparedMetric::prepare(&config.fitness_function, yv));
        let test_metric =
            test_pair.map(|(_, yt)| PreparedMetric::prepare(&config.fitness_function, yt));
        let effective_n_elites = effective_elites(config.elitism, config.n_elites);

        Self {
            x_train,
            y_train,
            val_pair,
            test_pair,
            train_metric,
            val_metric,
            test_metric,
            log_path,
            record_test,
            needs_per_gen_test,
            eager_test,
            spec: TreeSpec {
                functions: &config.tree_functions,
                n_features: x_train.n_cols(),
                constants: &config.tree_constants,
                prob_const: config.prob_const,
            },
            grow_options: config.grow_options(),
            config,
            effective_n_elites,
            cache_enabled: x_train.n_rows() <= SEMANTIC_CACHE_MAX_ROWS,
            run_info: RunInfo {
                algo: ALGO_NAME.to_string(),
                run_id: new_run_id(config.seed),
                dataset_name: config.dataset_name.clone(),
            },
            pool,
        }
    }

    #[inline]
    pub(super) fn eager_x_test(&self) -> Option<&'a Matrix> {
        self.eager_test
            .then(|| self.test_pair.map(|(xt, _)| xt))
            .flatten()
    }

    #[inline]
    pub(super) fn offspring_buffer_cap(&self) -> usize {
        self.config
            .pop_size
            .saturating_sub(self.effective_n_elites)
            .saturating_add(16)
    }

    #[inline]
    fn cache_entry_bytes(&self, expr: &ExprNode) -> usize {
        let test_rows = self.eager_x_test().map_or(0, Matrix::n_rows);
        let total_len = self.x_train.n_rows().saturating_add(test_rows);
        total_len
            .saturating_mul(std::mem::size_of::<f64>())
            .saturating_add(expr.estimated_heap_bytes())
    }

    #[inline]
    fn cache_min_entry_bytes(&self) -> usize {
        let test_rows = self.eager_x_test().map_or(0, Matrix::n_rows);
        let total_len = self.x_train.n_rows().saturating_add(test_rows);
        total_len
            .saturating_mul(std::mem::size_of::<f64>())
            .saturating_add(std::mem::size_of::<ExprNode>())
    }
}

pub(super) enum RawOffspringPlan {
    Crossover {
        p1_idx: usize,
        p2_idx: usize,
        r: ExprNode,
        r_nodes: usize,
        r_depth: usize,
    },
    MutationTwoTrees {
        parent_idx: usize,
        r1: ExprNode,
        r1_nodes: usize,
        r1_depth: usize,
        r2: ExprNode,
        r2_nodes: usize,
        r2_depth: usize,
        ms: f64,
        product: bool,
    },
    MutationOneTree {
        parent_idx: usize,
        r1: ExprNode,
        r1_nodes: usize,
        r1_depth: usize,
        ms: f64,
        product: bool,
    },
}

pub(super) enum CrossoverTargetPlan<T = f64> {
    OutOfPlace(Vec<T>),
    InPlaceP1(Vec<T>),
    InPlaceP2(Vec<T>),
    InPlaceSelf(Vec<T>),
}

pub(super) enum MutTargetPlan<T = f64> {
    OutOfPlace(Vec<T>),
    InPlace(Vec<T>),
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct GsgpPlanCounts {
    pub evaluations: usize,
    pub cache_hits: usize,
    pub duplicate_candidates: usize,
}

pub(super) fn reclaim_arc_buffers<T>(
    train: Arc<Vec<T>>,
    test: Option<Arc<Vec<T>>>,
    buf_pool: &mut BufferPool<T>,
) {
    if let Ok(buf) = Arc::try_unwrap(train) {
        buf_pool.reclaim_train(buf);
    }
    if let Some(te) = test {
        if let Ok(buf) = Arc::try_unwrap(te) {
            buf_pool.reclaim_test(buf);
        }
    }
}

pub(super) fn reclaim_dead_parents<T, Ind>(
    population: &mut [Ind],
    read_count: &[usize],
    buf_pool: &mut BufferPool<T>,
    mut slots: impl FnMut(&mut Ind) -> (&mut Arc<Vec<T>>, &mut Option<Arc<Vec<T>>>),
) {
    for (idx, &rc) in read_count.iter().enumerate() {
        if rc == 0 {
            let (train_slot, test_slot) = slots(&mut population[idx]);
            let prev_tr = std::mem::replace(train_slot, Arc::new(Vec::new()));
            reclaim_arc_buffers(prev_tr, test_slot.take(), buf_pool);
        }
    }
}

pub(super) fn try_take_unique_vec<T>(slot: &mut Arc<Vec<T>>) -> Option<Vec<T>> {
    let prev = std::mem::replace(slot, Arc::new(Vec::new()));
    match Arc::try_unwrap(prev) {
        Ok(buf) => Some(buf),
        Err(shared) => {
            *slot = shared;
            None
        }
    }
}

pub(super) fn count_parent_reads(plans: &[RawOffspringPlan], pop_len: usize) -> Vec<usize> {
    let mut read_count = vec![0usize; pop_len];
    for plan in plans {
        match plan {
            RawOffspringPlan::Crossover { p1_idx, p2_idx, .. } => {
                read_count[*p1_idx] += 1;
                read_count[*p2_idx] += 1;
            }
            RawOffspringPlan::MutationTwoTrees { parent_idx, .. }
            | RawOffspringPlan::MutationOneTree { parent_idx, .. } => {
                read_count[*parent_idx] += 1;
            }
        }
    }
    read_count
}

pub(super) fn select_crossover_target<T, Ind>(
    population: &mut [Ind],
    read_count: &[usize],
    p1_idx: usize,
    p2_idx: usize,
    buf_pool: &mut BufferPool<T>,
    mut train_slot: impl FnMut(&mut Ind) -> &mut Arc<Vec<T>>,
) -> CrossoverTargetPlan<T> {
    if p1_idx == p2_idx {
        if read_count[p1_idx] == 2 {
            if let Some(buf) = try_take_unique_vec(train_slot(&mut population[p1_idx])) {
                return CrossoverTargetPlan::InPlaceSelf(buf);
            }
        }
    } else if read_count[p1_idx] == 1 {
        if let Some(buf) = try_take_unique_vec(train_slot(&mut population[p1_idx])) {
            return CrossoverTargetPlan::InPlaceP1(buf);
        }
    } else if read_count[p2_idx] == 1 {
        if let Some(buf) = try_take_unique_vec(train_slot(&mut population[p2_idx])) {
            return CrossoverTargetPlan::InPlaceP2(buf);
        }
    }
    CrossoverTargetPlan::OutOfPlace(buf_pool.take_train())
}

pub(super) fn select_mut_target<T, Ind>(
    population: &mut [Ind],
    read_count: &[usize],
    parent_idx: usize,
    buf_pool: &mut BufferPool<T>,
    mut train_slot: impl FnMut(&mut Ind) -> &mut Arc<Vec<T>>,
) -> MutTargetPlan<T> {
    if read_count[parent_idx] == 1 {
        if let Some(buf) = try_take_unique_vec(train_slot(&mut population[parent_idx])) {
            return MutTargetPlan::InPlace(buf);
        }
    }
    MutTargetPlan::OutOfPlace(buf_pool.take_train())
}

/// Monomorphized precision backend for Standard GSGP (`Precision::F64` and `Precision::F32`).
pub(super) trait GsgpBackend {
    type Individual: Clone;

    fn select_crossover_parents<R: Rng>(
        fits: &[f64],
        tournament_size: usize,
        minimization: bool,
        rng: &mut R,
    ) -> (usize, usize);

    fn init_population(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        base_trees: Vec<ExprNode>,
        unique_indices: Vec<usize>,
        tree_to_unique: Vec<usize>,
    ) -> Result<(Vec<Self::Individual>, Vec<f64>)>;

    fn breed_generation(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        population: Vec<Self::Individual>,
        elites: Vec<Self::Individual>,
        plans: Vec<RawOffspringPlan>,
    ) -> Result<(Vec<Self::Individual>, Vec<f64>, GsgpPlanCounts)>;

    fn eval_validation_candidate(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        population: &[Self::Individual],
        best_idx: usize,
    ) -> Result<(f64, GsgpTree)>;

    fn snapshot_elite(
        &self,
        ctx: &GsgpRunContext<'_>,
        population: &[Self::Individual],
        best_idx: usize,
    ) -> GsgpTree;

    fn eval_per_gen_elite_test(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        ind: &mut Self::Individual,
        elite_tree: &mut GsgpTree,
    ) -> Result<()>;

    fn finalize_elite(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        best_val_elite: Option<GsgpTree>,
        elite_opt: Option<GsgpTree>,
        population: &[Self::Individual],
        best_idx: usize,
    ) -> Result<GsgpTree>;

    fn elite_test_predictions<'a>(
        &'a self,
        ctx: &GsgpRunContext<'_>,
        reported_elite: &'a GsgpTree,
    ) -> Option<&'a [f64]>;

    fn individual_nodes(ind: &Self::Individual) -> usize;

    fn semantic_diversity(&self, ctx: &GsgpRunContext<'_>, population: &[Self::Individual]) -> f64;

    fn cache_stats(&self, ctx: &GsgpRunContext<'_>) -> (usize, usize, bool);
}

/// Phase-1 resolved tree source for Phase-2b fused execution.
enum ExecGsgpTree {
    Cached {
        sem: CachedSem,
        expr: Option<ExprNode>,
        nodes: usize,
        depth: usize,
    },
    Shared {
        task_idx: usize,
        expr: Option<ExprNode>,
        nodes: usize,
        depth: usize,
    },
    Inline {
        expr: ExprNode,
        nodes: usize,
        depth: usize,
    },
}

impl ExecGsgpTree {
    #[inline]
    fn is_inline(&self) -> bool {
        matches!(self, Self::Inline { .. })
    }

    #[inline]
    fn nodes_depth(&self) -> (usize, usize) {
        match self {
            Self::Cached { nodes, depth, .. }
            | Self::Shared { nodes, depth, .. }
            | Self::Inline { nodes, depth, .. } => (*nodes, *depth),
        }
    }

    #[inline]
    fn train_source<'a>(&'a self, shared: &'a [SharedGsgpSem]) -> GsgpTreeSource<'a> {
        match self {
            Self::Cached { sem, .. } => GsgpTreeSource::Cached(sem.train.as_slice()),
            Self::Shared { task_idx, .. } => {
                GsgpTreeSource::Cached(shared[*task_idx].train.as_slice())
            }
            Self::Inline { expr, .. } => GsgpTreeSource::Expr(expr),
        }
    }

    #[inline]
    fn test_source<'a>(&'a self, shared: &'a [SharedGsgpSem]) -> GsgpTreeSource<'a> {
        match self {
            Self::Cached { sem, .. } => {
                GsgpTreeSource::Cached(sem.test.as_deref().expect("eager test semantics cached"))
            }
            Self::Shared { task_idx, .. } => GsgpTreeSource::Cached(
                shared[*task_idx]
                    .test
                    .as_deref()
                    .expect("eager test semantics evaluated"),
            ),
            Self::Inline { expr, .. } => GsgpTreeSource::Expr(expr),
        }
    }

    #[inline]
    fn take_expr(self) -> Option<ExprNode> {
        match self {
            Self::Cached { expr, .. } | Self::Shared { expr, .. } => expr,
            Self::Inline { expr, .. } => Some(expr),
        }
    }
}

struct SharedGsgpTask {
    expr: ExprNode,
    logistic: bool,
    admit_to_cache: bool,
}

struct SharedGsgpSem {
    train: Vec<f64>,
    test: Option<Vec<f64>>,
}

enum ExecGsgpPlan {
    Crossover {
        p1_idx: usize,
        p2_idx: usize,
        r: ExecGsgpTree,
        train_target: CrossoverTargetPlan,
        test_out: Option<Vec<f64>>,
    },
    MutationTwoTrees {
        parent_idx: usize,
        r1: ExecGsgpTree,
        r2: ExecGsgpTree,
        ms: f64,
        product: bool,
        train_target: MutTargetPlan,
        test_out: Option<Vec<f64>>,
    },
    MutationOneTree {
        parent_idx: usize,
        r1: ExecGsgpTree,
        ms: f64,
        product: bool,
        train_target: MutTargetPlan,
        test_out: Option<Vec<f64>>,
    },
}

impl ExecGsgpPlan {
    #[inline]
    fn cost_weight(&self) -> u8 {
        match self {
            Self::MutationTwoTrees { r1, r2, .. } => {
                let misses = u8::from(r1.is_inline()) + u8::from(r2.is_inline());
                2 + misses
            }
            Self::Crossover { r, .. } => 2 + u8::from(r.is_inline()),
            Self::MutationOneTree { r1, .. } => 1 + u8::from(r1.is_inline()),
        }
    }
}

/// Lightweight per-worker scratch holding only the L1-tiled `EvalScratch` (zero full-`N` vectors!).
struct GsgpWorkerScratch {
    eval: EvalScratch,
    clamp_buf: Vec<f64>,
}

impl GsgpWorkerScratch {
    fn new() -> Self {
        Self {
            eval: EvalScratch::new(),
            clamp_buf: Vec::new(),
        }
    }
}

#[inline]
fn parent_test_semantics(parent: &GsgpTree) -> &[f64] {
    parent
        .test_semantics
        .as_deref()
        .expect("parent test semantics")
}

#[inline]
fn parent_structure(parent: &GsgpTree) -> GsgpStructure {
    Arc::clone(parent.structure.as_ref().expect("reconstruct enabled"))
}

#[inline]
fn eval_expr_with_mode(
    expr: &ExprNode,
    x: &Matrix,
    logistic: bool,
    scratch: &mut EvalScratch,
    out: &mut Vec<f64>,
) -> Result<()> {
    if logistic {
        expr.eval_logistic_into(x, scratch, out)
    } else {
        expr.eval_into(x, scratch, out)
    }
}

fn plan_offspring_raw<B: GsgpBackend, R: Rng>(
    ctx: &GsgpRunContext<'_>,
    fits: &[f64],
    n_offspring: usize,
    rng: &mut R,
) -> Vec<RawOffspringPlan> {
    let config = ctx.config;
    let mut plans = Vec::with_capacity(n_offspring);

    for _ in 0..n_offspring {
        let plan = if rng.gen::<f64>() < config.p_xo {
            let (p1_idx, p2_idx) =
                B::select_crossover_parents(fits, config.tournament_size, config.minimization, rng);
            let r = create_grow_random_tree_with_options(
                config.init_depth,
                &ctx.spec,
                true,
                ctx.grow_options,
                rng,
            );
            let (r_depth, r_nodes) = r.depth_and_node_count();
            RawOffspringPlan::Crossover {
                p1_idx,
                p2_idx,
                r,
                r_nodes,
                r_depth,
            }
        } else {
            let parent_idx =
                tournament_select_index(fits, config.tournament_size, config.minimization, rng);
            let ms = sample_uniform(config.ms_lower, config.ms_upper, rng);
            match config.mutator {
                GsgpMutator::StandardTwoTrees | GsgpMutator::ProductTwoTrees => {
                    let product = matches!(config.mutator, GsgpMutator::ProductTwoTrees);
                    let r1 = create_grow_random_tree_with_options(
                        config.init_depth,
                        &ctx.spec,
                        true,
                        ctx.grow_options,
                        rng,
                    );
                    let r2 = create_grow_random_tree_with_options(
                        config.init_depth,
                        &ctx.spec,
                        true,
                        ctx.grow_options,
                        rng,
                    );
                    let (r1_depth, r1_nodes) = r1.depth_and_node_count();
                    let (r2_depth, r2_nodes) = r2.depth_and_node_count();
                    RawOffspringPlan::MutationTwoTrees {
                        parent_idx,
                        r1,
                        r1_nodes,
                        r1_depth,
                        r2,
                        r2_nodes,
                        r2_depth,
                        ms,
                        product,
                    }
                }
                GsgpMutator::StandardOneTree | GsgpMutator::ProductOneTree => {
                    let product = matches!(config.mutator, GsgpMutator::ProductOneTree);
                    let r1 = create_grow_random_tree_with_options(
                        config.init_depth,
                        &ctx.spec,
                        true,
                        ctx.grow_options,
                        rng,
                    );
                    let (r1_depth, r1_nodes) = r1.depth_and_node_count();
                    RawOffspringPlan::MutationOneTree {
                        parent_idx,
                        r1,
                        r1_nodes,
                        r1_depth,
                        ms,
                        product,
                    }
                }
            }
        };
        plans.push(plan);
    }

    plans
}

type PreparedGsgpPlans = (
    Vec<SharedGsgpTask>,
    Vec<(Vec<f64>, Option<Vec<f64>>)>,
    Vec<(usize, ExecGsgpPlan)>,
    GsgpPlanCounts,
);

fn prepare_gsgp_exec_plans(
    plans: Vec<RawOffspringPlan>,
    population: &mut [GsgpTree],
    ctx: &GsgpRunContext<'_>,
    caches: &RandomTreeCaches,
    buf_pool: &mut BufferPool,
) -> PreparedGsgpPlans {
    let n_train = ctx.x_train.n_rows();
    let n_test_eager = ctx.eager_x_test().map_or(0, Matrix::n_rows);
    let eager_test = ctx.eager_test;
    let reconstruct = ctx.config.reconstruct;
    let min_entry_bytes = ctx.cache_min_entry_bytes();
    let n_offspring = plans.len();

    // 1. Count parent reads, cache hits, duplicates, and missed-tree frequencies (logistic vs raw).
    enum TreeLookup {
        Cached(CachedSem),
        Miss(usize),
    }

    let read_count = count_parent_reads(&plans, population.len());
    let (shared_tasks, shared_bufs, seen_to_task, lookups, cache_hits, duplicate_candidates) = {
        type FreqMap<'a> = HashMap<&'a ExprKey, (usize, u32, usize), FxBuildHasher>;
        struct MissTracker<'a> {
            cache_enabled: bool,
            log_freq: FreqMap<'a>,
            raw_freq: FreqMap<'a>,
            lookups: Vec<TreeLookup>,
            next_id: usize,
            cache_hits: usize,
            duplicate_candidates: usize,
        }
        impl<'a> MissTracker<'a> {
            fn note(
                &mut self,
                expr: &'a ExprNode,
                nodes: usize,
                logistic: bool,
                caches: &RandomTreeCaches,
            ) {
                let cache = if logistic {
                    &caches.logistic
                } else {
                    &caches.raw
                };
                if self.cache_enabled {
                    if let Some(sem) = cache.get(expr) {
                        self.cache_hits += 1;
                        self.lookups.push(TreeLookup::Cached(sem.clone()));
                        return;
                    }
                }
                let map = if logistic {
                    &mut self.log_freq
                } else {
                    &mut self.raw_freq
                };
                let key = ExprKey::from_ref(expr);
                let seen_id = if let Some(entry) = map.get_mut(key) {
                    entry.1 = entry.1.saturating_add(1);
                    self.duplicate_candidates += 1;
                    entry.0
                } else {
                    let id = self.next_id;
                    self.next_id += 1;
                    map.insert(key, (id, 1, nodes));
                    id
                };
                self.lookups.push(TreeLookup::Miss(seen_id));
            }
        }
        let mut tracker = MissTracker {
            cache_enabled: ctx.cache_enabled,
            log_freq: HashMap::with_hasher(FxBuildHasher::default()),
            raw_freq: HashMap::with_hasher(FxBuildHasher::default()),
            lookups: Vec::with_capacity(n_offspring.saturating_mul(2)),
            next_id: 0,
            cache_hits: 0,
            duplicate_candidates: 0,
        };
        for plan in &plans {
            match plan {
                RawOffspringPlan::Crossover { r, r_nodes, .. } => {
                    tracker.note(r, *r_nodes, true, caches);
                }
                RawOffspringPlan::MutationTwoTrees {
                    r1,
                    r1_nodes,
                    r2,
                    r2_nodes,
                    ..
                } => {
                    tracker.note(r1, *r1_nodes, true, caches);
                    tracker.note(r2, *r2_nodes, true, caches);
                }
                RawOffspringPlan::MutationOneTree { r1, r1_nodes, .. } => {
                    tracker.note(r1, *r1_nodes, false, caches);
                }
            }
        }
        let cache_hits = tracker.cache_hits;
        let duplicate_candidates = tracker.duplicate_candidates;

        // 2. Reclaim dead parents (read_count == 0) BEFORE allocating Phase-2 buffers!
        reclaim_dead_parents(population, &read_count, buf_pool, |tree| {
            (&mut tree.train_semantics, &mut tree.test_semantics)
        });

        // 3. Select Phase-2a shared tasks (freq >= 2 or depth-<=2 cache admission).
        let log_cache_slots = if ctx.cache_enabled {
            caches.logistic.remaining_slots(min_entry_bytes)
        } else {
            0
        };
        let raw_cache_slots = if ctx.cache_enabled {
            caches.raw.remaining_slots(min_entry_bytes)
        } else {
            0
        };
        let item_bytes = n_train
            .saturating_add(n_test_eager)
            .saturating_mul(std::mem::size_of::<f64>())
            .max(1);
        let max_dedup = SHARED_DEDUP_MAX_BYTES / item_bytes;

        let mut cands: Vec<(&ExprKey, bool, usize, u32, bool)> = Vec::new();
        for (freq_map, logistic, slots) in [
            (&tracker.log_freq, true, log_cache_slots),
            (&tracker.raw_freq, false, raw_cache_slots),
        ] {
            for (&key, &(seen_id, freq, nodes)) in freq_map {
                let cache_ok = slots > 0 && nodes <= CACHE_ADMIT_MAX_NODES;
                if freq >= 2 || cache_ok {
                    cands.push((key, logistic, seen_id, freq, cache_ok));
                }
            }
        }
        cands.sort_unstable_by_key(|&(_, _, seen_id, _, _)| seen_id);

        let mut admitted = [0usize; 2];
        let limits = [raw_cache_slots, log_cache_slots];
        let mut chosen: Vec<(&ExprKey, bool, usize, bool)> = Vec::new();
        let mut dedup_only: Vec<(&ExprKey, bool, usize, u32)> = Vec::new();
        for (key, logistic, seen_id, freq, cache_ok) in cands {
            let slot_idx = usize::from(logistic);
            if cache_ok && admitted[slot_idx] < limits[slot_idx] {
                chosen.push((key, logistic, seen_id, true));
                admitted[slot_idx] += 1;
            } else if freq >= 2 {
                dedup_only.push((key, logistic, seen_id, freq));
            }
        }
        if dedup_only.len() > max_dedup {
            dedup_only.sort_unstable_by(|a, b| b.3.cmp(&a.3).then_with(|| a.2.cmp(&b.2)));
            dedup_only.truncate(max_dedup);
        }
        for (key, logistic, seen_id, _) in dedup_only {
            chosen.push((key, logistic, seen_id, false));
        }
        chosen.sort_unstable_by_key(|&(_, _, seen_id, _)| seen_id);

        let mut seen_to_task: Vec<Option<usize>> = vec![None; tracker.next_id];
        let mut shared_tasks: Vec<SharedGsgpTask> = Vec::with_capacity(chosen.len());
        let mut shared_bufs: Vec<(Vec<f64>, Option<Vec<f64>>)> = Vec::with_capacity(chosen.len());
        for (key, logistic, seen_id, admit_to_cache) in chosen {
            let tid = shared_tasks.len();
            seen_to_task[seen_id] = Some(tid);
            let tr_buf = if admit_to_cache {
                Vec::with_capacity(n_train)
            } else {
                buf_pool.take_train()
            };
            let te_buf = eager_test.then(|| {
                if admit_to_cache {
                    Vec::with_capacity(n_test_eager)
                } else {
                    buf_pool.take_test()
                }
            });
            shared_tasks.push(SharedGsgpTask {
                expr: key.0.clone(),
                logistic,
                admit_to_cache,
            });
            shared_bufs.push((tr_buf, te_buf));
        }
        (
            shared_tasks,
            shared_bufs,
            seen_to_task,
            tracker.lookups,
            cache_hits,
            duplicate_candidates,
        )
    };

    // 4. Materialize ExecGsgpPlans with single-consumer in-place parent extraction (zero re-hashing).
    let mut lookups = lookups.into_iter();
    let mut resolve_tree = |expr: ExprNode, nodes: usize, depth: usize| -> ExecGsgpTree {
        match lookups.next().expect("lookup per random tree") {
            TreeLookup::Cached(sem) => ExecGsgpTree::Cached {
                sem,
                expr: reconstruct.then_some(expr),
                nodes,
                depth,
            },
            TreeLookup::Miss(seen_id) => match seen_to_task[seen_id] {
                Some(task_idx) => ExecGsgpTree::Shared {
                    task_idx,
                    expr: reconstruct.then_some(expr),
                    nodes,
                    depth,
                },
                None => ExecGsgpTree::Inline { expr, nodes, depth },
            },
        }
    };

    let mut indexed: Vec<(usize, ExecGsgpPlan)> = Vec::with_capacity(n_offspring);
    for (slot_idx, plan) in plans.into_iter().enumerate() {
        let exec = match plan {
            RawOffspringPlan::Crossover {
                p1_idx,
                p2_idx,
                r,
                r_nodes,
                r_depth,
            } => {
                let r_exec = resolve_tree(r, r_nodes, r_depth);
                let train_target = select_crossover_target(
                    population,
                    &read_count,
                    p1_idx,
                    p2_idx,
                    buf_pool,
                    |tree| &mut tree.train_semantics,
                );
                let test_out = eager_test.then(|| buf_pool.take_test());
                ExecGsgpPlan::Crossover {
                    p1_idx,
                    p2_idx,
                    r: r_exec,
                    train_target,
                    test_out,
                }
            }
            RawOffspringPlan::MutationTwoTrees {
                parent_idx,
                r1,
                r1_nodes,
                r1_depth,
                r2,
                r2_nodes,
                r2_depth,
                ms,
                product,
            } => {
                let r1_exec = resolve_tree(r1, r1_nodes, r1_depth);
                let r2_exec = resolve_tree(r2, r2_nodes, r2_depth);
                let train_target =
                    select_mut_target(population, &read_count, parent_idx, buf_pool, |tree| {
                        &mut tree.train_semantics
                    });
                let test_out = eager_test.then(|| buf_pool.take_test());
                ExecGsgpPlan::MutationTwoTrees {
                    parent_idx,
                    r1: r1_exec,
                    r2: r2_exec,
                    ms,
                    product,
                    train_target,
                    test_out,
                }
            }
            RawOffspringPlan::MutationOneTree {
                parent_idx,
                r1,
                r1_nodes,
                r1_depth,
                ms,
                product,
            } => {
                let r1_exec = resolve_tree(r1, r1_nodes, r1_depth);
                let train_target =
                    select_mut_target(population, &read_count, parent_idx, buf_pool, |tree| {
                        &mut tree.train_semantics
                    });
                let test_out = eager_test.then(|| buf_pool.take_test());
                ExecGsgpPlan::MutationOneTree {
                    parent_idx,
                    r1: r1_exec,
                    ms,
                    product,
                    train_target,
                    test_out,
                }
            }
        };
        indexed.push((slot_idx, exec));
    }

    let plan_counts = GsgpPlanCounts {
        evaluations: n_offspring,
        cache_hits,
        duplicate_candidates,
    };
    (shared_tasks, shared_bufs, indexed, plan_counts)
}

fn execute_gsgp_plan(
    ctx: &GsgpRunContext<'_>,
    population: &[GsgpTree],
    shared: &[SharedGsgpSem],
    scratch: &mut GsgpWorkerScratch,
    plan: ExecGsgpPlan,
) -> Result<(GsgpTree, f64)> {
    let clamp = ctx.config.clamp_semantics;
    let reconstruct = ctx.config.reconstruct;
    let n_features = ctx.x_train.n_cols();
    let eval_x_test = ctx.eager_x_test();
    let train_scoring = Some((ctx.y_train, &ctx.train_metric));

    let (structure, train_semantics, test_semantics, size, fit) = match plan {
        ExecGsgpPlan::Crossover {
            p1_idx,
            p2_idx,
            r,
            train_target,
            test_out,
        } => {
            let p1 = &population[p1_idx];
            let p2 = &population[p2_idx];
            let target = match train_target {
                CrossoverTargetPlan::OutOfPlace(out) => GsgpCrossoverTarget::OutOfPlace {
                    p1: &p1.train_semantics,
                    p2: &p2.train_semantics,
                    out,
                },
                CrossoverTargetPlan::InPlaceP1(buf) => GsgpCrossoverTarget::InPlaceP1 {
                    p1: buf,
                    p2: &p2.train_semantics,
                },
                CrossoverTargetPlan::InPlaceP2(buf) => GsgpCrossoverTarget::InPlaceP2 {
                    p1: &p1.train_semantics,
                    p2: buf,
                },
                CrossoverTargetPlan::InPlaceSelf(buf) => GsgpCrossoverTarget::InPlaceSelf(buf),
            };
            let (train_sem, fit) = eval_and_crossover(
                target,
                r.train_source(shared),
                ctx.x_train,
                train_scoring,
                clamp,
                &mut scratch.eval,
            )?;
            let test_sem = match (eval_x_test, test_out) {
                (Some(xt), Some(te_buf)) => {
                    let (filled, _) = eval_and_crossover(
                        GsgpCrossoverTarget::OutOfPlace {
                            p1: parent_test_semantics(p1),
                            p2: parent_test_semantics(p2),
                            out: te_buf,
                        },
                        r.test_source(shared),
                        xt,
                        None,
                        clamp,
                        &mut scratch.eval,
                    )?;
                    Some(Arc::new(filled))
                }
                _ => None,
            };
            let (r_nodes, r_depth) = r.nodes_depth();
            let size = crossover_size(p1.nodes, p1.depth, p2.nodes, p2.depth, r_nodes, r_depth);
            let structure = reconstruct.then(|| {
                Arc::new(GsgpNode::Crossover {
                    parent1: parent_structure(p1),
                    parent2: parent_structure(p2),
                    random_tree: r.take_expr().expect("reconstruct random_tree"),
                })
            });
            (structure, train_sem, test_sem, size, fit)
        }
        ExecGsgpPlan::MutationTwoTrees {
            parent_idx,
            r1,
            r2,
            ms,
            product,
            train_target,
            test_out,
        } => {
            let parent = &population[parent_idx];
            let target = match train_target {
                MutTargetPlan::OutOfPlace(out) => GsgpTarget::OutOfPlace {
                    parent: &parent.train_semantics,
                    out,
                },
                MutTargetPlan::InPlace(buf) => GsgpTarget::InPlace(buf),
            };
            let (train_sem, fit) = eval_and_two_tree(
                target,
                r1.train_source(shared),
                r2.train_source(shared),
                ms,
                product,
                ctx.x_train,
                train_scoring,
                clamp,
                &mut scratch.eval,
            )?;
            let test_sem = match (eval_x_test, test_out) {
                (Some(xt), Some(te_buf)) => {
                    let (filled, _) = eval_and_two_tree(
                        GsgpTarget::OutOfPlace {
                            parent: parent_test_semantics(parent),
                            out: te_buf,
                        },
                        r1.test_source(shared),
                        r2.test_source(shared),
                        ms,
                        product,
                        xt,
                        None,
                        clamp,
                        &mut scratch.eval,
                    )?;
                    Some(Arc::new(filled))
                }
                _ => None,
            };
            let (r1_nodes, r1_depth) = r1.nodes_depth();
            let (r2_nodes, r2_depth) = r2.nodes_depth();
            let size = two_tree_mutation_size(
                parent.nodes,
                parent.depth,
                r1_nodes,
                r1_depth,
                r2_nodes,
                r2_depth,
                product,
            );
            let structure = reconstruct.then(|| {
                Arc::new(GsgpNode::MutationTwoTrees {
                    parent: parent_structure(parent),
                    r1: r1.take_expr().expect("reconstruct r1"),
                    r2: r2.take_expr().expect("reconstruct r2"),
                    ms,
                    product,
                })
            });
            (structure, train_sem, test_sem, size, fit)
        }
        ExecGsgpPlan::MutationOneTree {
            parent_idx,
            r1,
            ms,
            product,
            train_target,
            test_out,
        } => {
            let parent = &population[parent_idx];
            let target = match train_target {
                MutTargetPlan::OutOfPlace(out) => GsgpTarget::OutOfPlace {
                    parent: &parent.train_semantics,
                    out,
                },
                MutTargetPlan::InPlace(buf) => GsgpTarget::InPlace(buf),
            };
            let (train_sem, fit) = eval_and_one_tree(
                target,
                r1.train_source(shared),
                ms,
                product,
                ctx.x_train,
                train_scoring,
                clamp,
                &mut scratch.eval,
            )?;
            let test_sem = match (eval_x_test, test_out) {
                (Some(xt), Some(te_buf)) => {
                    let (filled, _) = eval_and_one_tree(
                        GsgpTarget::OutOfPlace {
                            parent: parent_test_semantics(parent),
                            out: te_buf,
                        },
                        r1.test_source(shared),
                        ms,
                        product,
                        xt,
                        None,
                        clamp,
                        &mut scratch.eval,
                    )?;
                    Some(Arc::new(filled))
                }
                _ => None,
            };
            let (r1_nodes, r1_depth) = r1.nodes_depth();
            let size =
                one_tree_mutation_size(parent.nodes, parent.depth, r1_nodes, r1_depth, product);
            let structure = reconstruct.then(|| {
                Arc::new(GsgpNode::MutationOneTree {
                    parent: parent_structure(parent),
                    r1: r1.take_expr().expect("reconstruct r1"),
                    ms,
                    product,
                })
            });
            (structure, train_sem, test_sem, size, fit)
        }
    };

    let (nodes, depth) = size;
    Ok((
        GsgpTree {
            structure,
            train_semantics: Arc::new(train_semantics),
            test_semantics,
            nodes,
            depth,
            fitness: Some(fit),
            test_fitness: None,
            n_features: Some(n_features),
            clamped: clamp,
        },
        fit,
    ))
}

struct F64GsgpBackend {
    caches: RandomTreeCaches,
    scratch_pool: ScratchPool<GsgpWorkerScratch>,
    buf_pool: BufferPool<f64>,
    elite_test_state: EliteTestState,
    elite_val_state: EliteTestState,
}

impl F64GsgpBackend {
    fn new(ctx: &GsgpRunContext<'_>) -> Self {
        let n_test_eager = ctx.eager_x_test().map_or(0, Matrix::n_rows);
        let buf_cap = ctx.offspring_buffer_cap();
        Self {
            caches: RandomTreeCaches::new(),
            scratch_pool: ScratchPool::new(),
            buf_pool: BufferPool::new(
                ctx.x_train.n_rows(),
                n_test_eager,
                buf_cap,
                if n_test_eager > 0 { buf_cap } else { 0 },
            ),
            elite_test_state: EliteTestState::new(),
            elite_val_state: EliteTestState::new(),
        }
    }
}

impl GsgpBackend for F64GsgpBackend {
    type Individual = GsgpTree;

    fn select_crossover_parents<R: Rng>(
        fits: &[f64],
        tournament_size: usize,
        minimization: bool,
        rng: &mut R,
    ) -> (usize, usize) {
        select_distinct_parents(fits, tournament_size, minimization, rng)
    }

    fn init_population(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        base_trees: Vec<ExprNode>,
        unique_indices: Vec<usize>,
        tree_to_unique: Vec<usize>,
    ) -> Result<(Vec<GsgpTree>, Vec<f64>)> {
        let n_train = ctx.x_train.n_rows();
        let n_features = ctx.x_train.n_cols();
        let eval_x_test = ctx.eager_x_test();
        let reconstruct = ctx.config.reconstruct;
        let clamp_semantics = ctx.config.clamp_semantics;
        let unique_refs: Vec<&ExprNode> = unique_indices.iter().map(|&i| &base_trees[i]).collect();

        type Gen0EvalResult = (Arc<Vec<f64>>, Option<Arc<Vec<f64>>>, f64, usize, usize);
        let max_len = (n_train >= LARGE_N_FINE_GRAIN_ROWS).then_some(1);
        let evaluated = self.scratch_pool.try_map_with_max_len(
            unique_refs,
            ctx.pool,
            max_len,
            GsgpWorkerScratch::new,
            |scratch, expr| -> Result<Gen0EvalResult> {
                let mut train_vec = Vec::with_capacity(n_train);
                let fit = expr.eval_into_and_score(
                    ctx.x_train,
                    ctx.y_train,
                    &ctx.train_metric,
                    false,
                    &mut scratch.eval,
                    &mut train_vec,
                    &mut scratch.clamp_buf,
                )?;
                let test_semantics = match eval_x_test {
                    Some(xt) => Some(Arc::new(expr.eval_with_scratch(xt, &mut scratch.eval)?)),
                    None => None,
                };
                let (depth, nodes) = expr.depth_and_node_count();
                Ok((Arc::new(train_vec), test_semantics, fit, nodes, depth))
            },
        )?;

        let mut population = Vec::with_capacity(base_trees.len());
        let mut fits = Vec::with_capacity(base_trees.len());
        for (expr, uid) in base_trees.into_iter().zip(tree_to_unique) {
            let (ref train_sem, ref test_sem, fit, nodes, depth) = evaluated[uid];
            let structure = reconstruct.then(|| Arc::new(GsgpNode::Base(expr)));
            population.push(GsgpTree {
                structure,
                train_semantics: Arc::clone(train_sem),
                test_semantics: test_sem.as_ref().map(Arc::clone),
                nodes,
                depth,
                fitness: Some(fit),
                test_fitness: None,
                n_features: Some(n_features),
                clamped: clamp_semantics,
            });
            fits.push(fit);
        }
        Ok((population, fits))
    }

    fn breed_generation(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        mut population: Vec<GsgpTree>,
        elites: Vec<GsgpTree>,
        plans: Vec<RawOffspringPlan>,
    ) -> Result<(Vec<GsgpTree>, Vec<f64>, GsgpPlanCounts)> {
        let pop_size = ctx.config.pop_size;
        let mut next_pop = Vec::with_capacity(pop_size);
        let mut next_fits = Vec::with_capacity(pop_size);

        for elite in elites {
            let fit = elite.fitness.expect("preserved elite must have fitness");
            next_fits.push(fit);
            next_pop.push(elite);
        }

        if plans.is_empty() {
            for tree in population {
                reclaim_arc_buffers(
                    tree.train_semantics,
                    tree.test_semantics,
                    &mut self.buf_pool,
                );
            }
            return Ok((next_pop, next_fits, GsgpPlanCounts::default()));
        }

        // Phase 1b: frequency-gated within-generation dedup, dead-parent buffer reclamation,
        // and in-place buffer handoff.
        let (shared_tasks, shared_bufs, mut indexed_plans, plan_counts) = prepare_gsgp_exec_plans(
            plans,
            &mut population,
            ctx,
            &self.caches,
            &mut self.buf_pool,
        );

        let n_train = ctx.x_train.n_rows();
        let max_len = (n_train >= LARGE_N_FINE_GRAIN_ROWS).then_some(1);
        let eval_x_test = ctx.eager_x_test();

        // Phase 2a: evaluate frequency-gated shared / cache-admitted trees once.
        let shared_sems: Vec<SharedGsgpSem> = if shared_tasks.is_empty() {
            Vec::new()
        } else {
            type SharedGsgpWork<'a> = (&'a ExprNode, bool, Vec<f64>, Option<Vec<f64>>);
            let work: Vec<SharedGsgpWork<'_>> = shared_tasks
                .iter()
                .zip(shared_bufs)
                .map(|(t, (tr, te))| (&t.expr, t.logistic, tr, te))
                .collect();
            self.scratch_pool.try_map_with_max_len(
                work,
                ctx.pool,
                max_len,
                GsgpWorkerScratch::new,
                |scratch, (expr, logistic, mut tr_buf, mut te_buf)| {
                    eval_expr_with_mode(
                        expr,
                        ctx.x_train,
                        logistic,
                        &mut scratch.eval,
                        &mut tr_buf,
                    )?;
                    if let (Some(xt), Some(ref mut tb)) = (eval_x_test, &mut te_buf) {
                        eval_expr_with_mode(expr, xt, logistic, &mut scratch.eval, tb)?;
                    }
                    Ok(SharedGsgpSem {
                        train: tr_buf,
                        test: te_buf,
                    })
                },
            )?
        };

        // Phase 2b: LPT-sorted single-pass L1-tiled fused offspring evaluation.
        if ctx.pool.is_some() && indexed_plans.len() > 1 {
            indexed_plans.sort_unstable_by(|(ia, a), (ib, b)| {
                b.cost_weight()
                    .cmp(&a.cost_weight())
                    .then_with(|| ia.cmp(ib))
            });
        }

        let pop_ref = population.as_slice();
        let shared_ref = shared_sems.as_slice();
        let mut evaluated = self.scratch_pool.try_map_with_max_len(
            indexed_plans,
            ctx.pool,
            max_len,
            GsgpWorkerScratch::new,
            |scratch, (slot_idx, plan)| {
                let (tree, fit) = execute_gsgp_plan(ctx, pop_ref, shared_ref, scratch, plan)?;
                Ok((slot_idx, tree, fit))
            },
        )?;

        if ctx.pool.is_some() && evaluated.len() > 1 {
            evaluated.sort_unstable_by_key(|(slot_idx, _, _)| *slot_idx);
        }

        // Phase 3: deterministic sequential collection, cache insertion, and buffer reclamation.
        for (_, tree, fit) in evaluated {
            next_fits.push(fit);
            next_pop.push(tree);
        }

        for (task, sem) in shared_tasks.into_iter().zip(shared_sems) {
            if task.admit_to_cache {
                let bytes = ctx.cache_entry_bytes(&task.expr);
                let cached = CachedSem {
                    train: Arc::new(sem.train),
                    test: sem.test.map(Arc::new),
                };
                if task.logistic {
                    self.caches.logistic.insert_owned(task.expr, cached, bytes);
                } else {
                    self.caches.raw.insert_owned(task.expr, cached, bytes);
                }
            } else {
                self.buf_pool.reclaim_train(sem.train);
                if let Some(te) = sem.test {
                    self.buf_pool.reclaim_test(te);
                }
            }
        }

        for tree in population {
            reclaim_arc_buffers(
                tree.train_semantics,
                tree.test_semantics,
                &mut self.buf_pool,
            );
        }

        Ok((next_pop, next_fits, plan_counts))
    }

    fn eval_validation_candidate(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        population: &[GsgpTree],
        best_idx: usize,
    ) -> Result<(f64, GsgpTree)> {
        let (x_val, y_val) = ctx.val_pair.expect("validation pair present");
        let vm = ctx.val_metric.as_ref().expect("validation metric present");
        let gen_best = &population[best_idx];
        let root = gen_best.structure.as_ref().ok_or_else(|| {
            SlimError::InvalidConfig(
                "validation-based early stopping in GSGP requires reconstruct = true".into(),
            )
        })?;
        let val_sem = eval_dag_cached(
            root,
            x_val,
            &mut self.elite_val_state,
            ctx.config.clamp_semantics,
        )?;
        let val_fit = vm.evaluate(y_val, &val_sem);
        Ok((val_fit, gen_best.clone()))
    }

    fn snapshot_elite(
        &self,
        _ctx: &GsgpRunContext<'_>,
        population: &[GsgpTree],
        best_idx: usize,
    ) -> GsgpTree {
        population[best_idx].clone()
    }

    fn eval_per_gen_elite_test(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        ind: &mut GsgpTree,
        elite_tree: &mut GsgpTree,
    ) -> Result<()> {
        evaluate_elite_on_test(ctx, ind, &mut self.elite_test_state)?;
        elite_tree.test_fitness = ind.test_fitness;
        elite_tree.test_semantics = ind.test_semantics.clone();
        Ok(())
    }

    fn finalize_elite(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        best_val_elite: Option<GsgpTree>,
        elite_opt: Option<GsgpTree>,
        population: &[GsgpTree],
        best_idx: usize,
    ) -> Result<GsgpTree> {
        let mut final_elite = best_val_elite
            .or(elite_opt)
            .unwrap_or_else(|| population[best_idx].clone());
        evaluate_elite_on_test(ctx, &mut final_elite, &mut self.elite_test_state)?;
        final_elite.n_features = Some(ctx.x_train.n_cols());
        Ok(final_elite)
    }

    fn elite_test_predictions<'a>(
        &'a self,
        ctx: &GsgpRunContext<'_>,
        reported_elite: &'a GsgpTree,
    ) -> Option<&'a [f64]> {
        (ctx.record_test && ctx.test_pair.is_some())
            .then(|| reported_elite.test_semantics.as_deref().map(Vec::as_slice))
            .flatten()
    }

    fn individual_nodes(ind: &GsgpTree) -> usize {
        ind.nodes
    }

    fn semantic_diversity(&self, ctx: &GsgpRunContext<'_>, population: &[GsgpTree]) -> f64 {
        compute_semantic_diversity(population, ctx.pool)
    }

    fn cache_stats(&self, ctx: &GsgpRunContext<'_>) -> (usize, usize, bool) {
        let min_entry_bytes = ctx.cache_min_entry_bytes();
        let two_trees = matches!(
            ctx.config.mutator,
            GsgpMutator::StandardTwoTrees | GsgpMutator::ProductTwoTrees
        );
        let cache_saturated = if two_trees {
            self.caches.logistic.is_saturated(min_entry_bytes)
        } else if ctx.config.p_xo > 0.0 {
            self.caches.logistic.is_saturated(min_entry_bytes)
                || self.caches.raw.is_saturated(min_entry_bytes)
        } else {
            self.caches.raw.is_saturated(min_entry_bytes)
        };
        (
            self.caches
                .logistic
                .len()
                .saturating_add(self.caches.raw.len()),
            self.caches
                .logistic
                .bytes()
                .saturating_add(self.caches.raw.bytes()),
            cache_saturated,
        )
    }
}

struct EliteTestState {
    scratch: EvalScratch,
    node_cache: NodeTestCache,
    last_elite_node: Option<Weak<GsgpNode>>,
    last_elite_sem: Option<Arc<Vec<f64>>>,
    last_elite_fit: Option<f64>,
}

impl EliteTestState {
    fn new() -> Self {
        Self {
            scratch: EvalScratch::new(),
            node_cache: HashMap::with_hasher(FxBuildHasher::default()),
            last_elite_node: None,
            last_elite_sem: None,
            last_elite_fit: None,
        }
    }
}

#[inline]
fn node_cache_key(node: &Arc<GsgpNode>) -> usize {
    Arc::as_ptr(node) as usize
}

#[inline]
fn lookup_cached_node(cache: &NodeTestCache, node: &Arc<GsgpNode>) -> Option<Arc<Vec<f64>>> {
    let key = node_cache_key(node);
    cache.get(&key).and_then(|(weak, sem)| {
        weak.upgrade()
            .is_some_and(|live| Arc::ptr_eq(&live, node))
            .then(|| Arc::clone(sem))
    })
}

fn insert_cached_node(cache: &mut NodeTestCache, node: &Arc<GsgpNode>, sem: &Arc<Vec<f64>>) {
    let key = node_cache_key(node);
    if let Some((weak, _)) = cache.get(&key) {
        if weak.upgrade().is_some_and(|live| Arc::ptr_eq(&live, node)) {
            return;
        }
        cache.remove(&key);
    }
    if cache.len() > NODE_TEST_CACHE_PRUNE_THRESHOLD {
        cache.retain(|_, (weak, _)| weak.strong_count() > 0);
    }
    if cache.len() < NODE_TEST_CACHE_MAX_ENTRIES {
        cache.insert(key, (Arc::downgrade(node), Arc::clone(sem)));
    }
}

/// Evaluates `root` on `x` using an iterative post-order walk that stops at any cached
/// ancestor node in `state.node_cache`, producing output bit-identical to `GsgpTree::predict`.
fn eval_dag_cached(
    root: &Arc<GsgpNode>,
    x: &Matrix,
    state: &mut EliteTestState,
    clamped: bool,
) -> Result<Arc<Vec<f64>>> {
    if let Some(hit) = lookup_cached_node(&state.node_cache, root) {
        return Ok(hit);
    }

    let mut local: HashMap<usize, Arc<Vec<f64>>, FxBuildHasher> =
        HashMap::with_hasher(FxBuildHasher::default());
    let mut visited: HashSet<usize, FxBuildHasher> = HashSet::with_hasher(FxBuildHasher::default());
    let mut postorder: Vec<&Arc<GsgpNode>> = Vec::new();
    let mut stack: Vec<(&Arc<GsgpNode>, bool)> = vec![(root, false)];

    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            postorder.push(node);
            continue;
        }
        let key = node_cache_key(node);
        if !visited.insert(key) {
            continue;
        }
        if let Some(hit) = lookup_cached_node(&state.node_cache, node) {
            local.insert(key, hit);
            continue;
        }
        stack.push((node, true));
        node.for_each_parent(|p| stack.push((p, false)));
    }

    let n_rows = x.n_rows();
    fn get_parent<'a>(
        local: &'a HashMap<usize, Arc<Vec<f64>>, FxBuildHasher>,
        parent: &Arc<GsgpNode>,
        label: &str,
    ) -> Result<&'a Arc<Vec<f64>>> {
        local.get(&node_cache_key(parent)).ok_or_else(|| {
            SlimError::InvalidInput(format!("missing {label} semantics during GSGP DAG eval"))
        })
    }
    for node in postorder {
        let key = node_cache_key(node);
        let out_vec = match node.as_ref() {
            GsgpNode::Base(expr) => {
                let mut out = Vec::with_capacity(n_rows);
                expr.eval_into(x, &mut state.scratch, &mut out)?;
                out
            }
            GsgpNode::Crossover {
                parent1,
                parent2,
                random_tree,
            } => {
                let p1 = get_parent(&local, parent1, "parent1")?;
                let p2 = get_parent(&local, parent2, "parent2")?;
                eval_and_crossover(
                    GsgpCrossoverTarget::OutOfPlace {
                        p1,
                        p2,
                        out: Vec::with_capacity(n_rows),
                    },
                    GsgpTreeSource::Expr(random_tree),
                    x,
                    None,
                    clamped,
                    &mut state.scratch,
                )?
                .0
            }
            GsgpNode::MutationTwoTrees {
                parent,
                r1,
                r2,
                ms,
                product,
            } => {
                let p = get_parent(&local, parent, "parent")?;
                eval_and_two_tree(
                    GsgpTarget::OutOfPlace {
                        parent: p,
                        out: Vec::with_capacity(n_rows),
                    },
                    GsgpTreeSource::Expr(r1),
                    GsgpTreeSource::Expr(r2),
                    *ms,
                    *product,
                    x,
                    None,
                    clamped,
                    &mut state.scratch,
                )?
                .0
            }
            GsgpNode::MutationOneTree {
                parent,
                r1,
                ms,
                product,
            } => {
                let p = get_parent(&local, parent, "parent")?;
                eval_and_one_tree(
                    GsgpTarget::OutOfPlace {
                        parent: p,
                        out: Vec::with_capacity(n_rows),
                    },
                    GsgpTreeSource::Expr(r1),
                    *ms,
                    *product,
                    x,
                    None,
                    clamped,
                    &mut state.scratch,
                )?
                .0
            }
        };
        let sem = Arc::new(out_vec);
        insert_cached_node(&mut state.node_cache, node, &sem);
        local.insert(key, sem);
    }

    local
        .remove(&node_cache_key(root))
        .ok_or_else(|| SlimError::InvalidInput("missing root semantics after GSGP DAG eval".into()))
}

fn evaluate_elite_on_test(
    ctx: &GsgpRunContext<'_>,
    elite: &mut GsgpTree,
    state: &mut EliteTestState,
) -> Result<()> {
    let Some((xt, yt)) = ctx.test_pair else {
        return Ok(());
    };
    if elite.test_fitness.is_some() && elite.test_semantics.is_some() {
        return Ok(());
    }
    let metric = ctx.test_metric.as_ref().expect("prepared test metric");
    if ctx.eager_test {
        let sem = elite
            .test_semantics
            .as_deref()
            .expect("eager test semantics present");
        elite.test_fitness = Some(metric.evaluate(yt, sem));
    } else if ctx.needs_per_gen_test {
        let root = elite.structure.as_ref().expect("reconstruct enabled");
        if state
            .last_elite_node
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|prev| Arc::ptr_eq(&prev, root))
        {
            if let (Some(sem), Some(fit)) = (&state.last_elite_sem, state.last_elite_fit) {
                elite.test_semantics = Some(Arc::clone(sem));
                elite.test_fitness = Some(fit);
                return Ok(());
            }
        }
        let test_sem = eval_dag_cached(root, xt, state, ctx.config.clamp_semantics)?;
        let fit = metric.evaluate(yt, &test_sem);
        elite.test_fitness = Some(fit);
        elite.test_semantics = Some(Arc::clone(&test_sem));
        state.last_elite_node = Some(Arc::downgrade(root));
        state.last_elite_sem = Some(test_sem);
        state.last_elite_fit = Some(fit);
    } else {
        let test_sem = elite.predict_with_pool(xt, &mut state.scratch, ctx.pool)?;
        elite.test_fitness = Some(metric.evaluate(yt, &test_sem));
        elite.test_semantics = Some(Arc::new(test_sem));
    }
    Ok(())
}

/// Computes GSGP semantic diversity, clamping out-of-range / `±Inf` vectors to
/// `[CLAMP_MIN, CLAMP_MAX]` (matching SLIM so `Inf - Inf` cannot yield `NaN` diversity)
/// while remaining zero-copy on normal finite populations and preserving `Arc` deduplication.
fn compute_semantic_diversity(population: &[GsgpTree], pool: Option<&rayon::ThreadPool>) -> f64 {
    let sem_slices: Vec<&[f64]> = population
        .iter()
        .map(|ind| ind.train_semantics.as_slice())
        .collect();
    gsgp_pop_div_from_vectors_clamped_with_pool(&sem_slices, CLAMP_MIN, CLAMP_MAX, pool)
}

#[allow(clippy::too_many_arguments)]
fn emit_generation<B: GsgpBackend>(
    ctx: &GsgpRunContext<'_>,
    backend: &B,
    writer: Option<&mut GenerationLogWriter>,
    run_stats: &mut RunStats,
    observer: &mut Option<GenerationObserver<'_, GsgpTree>>,
    population: &[B::Individual],
    fits: &[f64],
    reported_elite: &GsgpTree,
    generation: usize,
    timing: f64,
    pop_nodes: usize,
    stats: Option<GenerationStats>,
    should_stop: bool,
) -> Result<ControlFlow<()>> {
    let elite_test_predictions = backend.elite_test_predictions(ctx, reported_elite);
    let report_cfg = ReportConfig {
        log_path: ctx.log_path,
        log_level: ctx.config.log_level,
        verbose: ctx.config.verbose,
        seed: ctx.config.seed,
        run_info: &ctx.run_info,
    };
    emit_generation_and_observe(
        &report_cfg,
        writer,
        run_stats,
        observer,
        GenerationEmit {
            report: GenerationReport {
                generation,
                timing,
                elite_fit: reported_elite.fitness.unwrap_or(f64::NAN),
                elite_test_fit: reported_elite.test_fitness,
                elite_nodes: reported_elite.nodes,
                pop_nodes,
            },
            fits,
            snapshot: GenerationSnapshot {
                generation,
                elite: reported_elite,
                elite_test_fitness: reported_elite.test_fitness,
                elite_test_predictions,
                pop_nodes,
                pop_size: population.len(),
                elapsed_secs: timing,
            },
            stats,
            should_stop,
        },
        |_all_nodes| backend.semantic_diversity(ctx, population),
        || population.iter().map(B::individual_nodes).collect(),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_generation_stats(
    generation: usize,
    nominal_slots: usize,
    copies: usize,
    plan_counts: GsgpPlanCounts,
    ctx: &GsgpRunContext<'_>,
    elite: &GsgpTree,
    pop_nodes: usize,
    (cache_entries, cache_bytes, cache_saturated): (usize, usize, bool),
    elapsed_secs: f64,
) -> GenerationStats {
    GenerationStats {
        generation,
        nominal_slots,
        generated_candidates: nominal_slots,
        evaluations: plan_counts.evaluations,
        sample_cases: plan_counts.evaluations.saturating_mul(ctx.x_train.n_rows()),
        cache_hits: plan_counts.cache_hits,
        duplicate_candidates: plan_counts.duplicate_candidates,
        copies,
        retries: 0,
        fallbacks: 0,
        unique_graph_nodes: if ctx.config.reconstruct {
            elite.dag_node_count()
        } else {
            0
        },
        expanded_nodes: elite.nodes,
        pop_nodes,
        cache_entries,
        cache_bytes,
        cache_saturated,
        elapsed_secs,
    }
}

fn run_gsgp_with_backend<B: GsgpBackend>(
    ctx: &GsgpRunContext<'_>,
    backend: &mut B,
    collect_stats: bool,
    mut observer: Option<GenerationObserver<'_, GsgpTree>>,
) -> Result<(GsgpTree, RunStats)> {
    let mut es_state = EarlyStoppingState::new(
        &ctx.config.early_stopping,
        ctx.config.minimization,
        ctx.val_pair.is_some(),
    );
    let mut log_writer = match ctx.log_path {
        Some(path) => GenerationLogWriter::open(path, ctx.config.log_level)?,
        None => None,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(ctx.config.seed);
    let mut best_val_elite: Option<GsgpTree> = None;
    let needs_pop_nodes =
        ctx.log_path.is_some() || ctx.record_test || collect_stats || observer.is_some();
    let mut run_stats = RunStats::default();

    let mut population: Vec<B::Individual> = Vec::new();
    let mut fits: Vec<f64> = Vec::new();
    let mut elites: Vec<B::Individual> = Vec::new();
    let mut elite_opt: Option<GsgpTree> = None;
    let mut best_idx = 0usize;

    for generation in 0..=ctx.config.n_iter {
        let gen_start = Instant::now();
        let (nominal_slots, copies, plan_counts) = if generation == 0 {
            let base_trees = initialize_trees_with_options(
                ctx.config.initializer,
                ctx.config.pop_size,
                ctx.config.init_depth,
                &ctx.spec,
                ctx.grow_options,
                &mut rng,
            );
            let (unique_indices, tree_to_unique) = dedup_exprs(&base_trees);
            let gen0_unique = unique_indices.len();
            (population, fits) =
                backend.init_population(ctx, base_trees, unique_indices, tree_to_unique)?;
            (
                ctx.config.pop_size,
                0,
                GsgpPlanCounts {
                    evaluations: gen0_unique,
                    cache_hits: 0,
                    duplicate_candidates: ctx.config.pop_size.saturating_sub(gen0_unique),
                },
            )
        } else {
            let elites_kept: Vec<B::Individual> = std::mem::take(&mut elites)
                .into_iter()
                .take(ctx.config.pop_size)
                .collect();
            let copies = elites_kept.len();
            let n_offspring = ctx.config.pop_size.saturating_sub(copies);
            // Release prior non-elite reference before breeding so its buffer can be recycled
            // or updated in place when `!elitism`.
            elite_opt = None;
            let plans = if n_offspring == 0 {
                Vec::new()
            } else {
                plan_offspring_raw::<B, _>(ctx, &fits, n_offspring, &mut rng)
            };
            let plan_counts;
            (population, fits, plan_counts) =
                backend.breed_generation(ctx, population, elites_kept, plans)?;
            (n_offspring, copies, plan_counts)
        };
        let timing = gen_start.elapsed().as_secs_f64();

        let (elite_indices, next_best_idx) =
            get_best_indices(&fits, ctx.effective_n_elites, ctx.config.minimization);
        best_idx = next_best_idx;
        let should_stop = if ctx.val_pair.is_some() {
            let (val_fit, mut cand) =
                backend.eval_validation_candidate(ctx, &population, best_idx)?;
            let (is_new_best, stop) = es_state.record_generation(generation, val_fit);
            if is_new_best {
                if ctx.needs_per_gen_test {
                    backend.eval_per_gen_elite_test(ctx, &mut population[best_idx], &mut cand)?;
                }
                best_val_elite = Some(cand);
            }
            stop
        } else {
            let mut cand = backend.snapshot_elite(ctx, &population, best_idx);
            if ctx.needs_per_gen_test {
                backend.eval_per_gen_elite_test(ctx, &mut population[best_idx], &mut cand)?;
            }
            let fit = cand.fitness.unwrap_or(f64::NAN);
            elite_opt = Some(cand);
            es_state.record_generation(generation, fit).1
        };
        elites = elite_indices
            .into_iter()
            .map(|idx| population[idx].clone())
            .collect();

        let pop_nodes = if needs_pop_nodes {
            population.iter().fold(0usize, |acc, ind| {
                acc.saturating_add(B::individual_nodes(ind))
            })
        } else {
            0
        };
        let reported_elite = best_val_elite
            .as_ref()
            .or(elite_opt.as_ref())
            .expect("either best_val_elite or generation elite is populated");
        let gen_stats = collect_stats.then(|| {
            build_generation_stats(
                generation,
                nominal_slots,
                copies,
                plan_counts,
                ctx,
                reported_elite,
                pop_nodes,
                backend.cache_stats(ctx),
                timing,
            )
        });
        if emit_generation(
            ctx,
            backend,
            log_writer.as_mut(),
            &mut run_stats,
            &mut observer,
            &population,
            &fits,
            reported_elite,
            generation,
            timing,
            pop_nodes,
            gen_stats,
            should_stop,
        )?
        .is_break()
        {
            break;
        }
    }

    let final_elite =
        backend.finalize_elite(ctx, best_val_elite, elite_opt, &population, best_idx)?;

    if let Some(writer) = log_writer.as_mut() {
        writer.flush()?;
    }

    let summary = settings_summary(ctx.config, ctx.effective_n_elites, ctx.test_pair.is_some());
    write_settings_if_logged(
        ctx.log_path,
        ctx.config.log_level,
        &ctx.run_info.run_id,
        &summary,
    )?;
    es_state.apply_to_run_stats(&mut run_stats);
    Ok((final_elite, run_stats))
}

#[allow(clippy::too_many_arguments)]
fn gsgp_inner(
    x_train: &Matrix,
    y_train: &[f64],
    validation_data: Option<(&Matrix, &[f64])>,
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GsgpConfig,
    record_test: bool,
    collect_stats: bool,
    observer: Option<GenerationObserver<'_, GsgpTree>>,
) -> Result<(GsgpTree, RunStats)> {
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
            "validation-based early stopping in GSGP requires reconstruct = true".into(),
        ));
    }
    let (eff_x_train, eff_y_train, val_pair) = training_split.parts();
    let pool = cached_thread_pool(config.n_jobs)?;
    let ctx = GsgpRunContext::new(
        eff_x_train,
        eff_y_train,
        val_pair,
        x_test,
        y_test,
        config,
        pool.as_deref(),
        record_test,
    );
    match config.precision {
        Precision::F64 => {
            let mut backend = F64GsgpBackend::new(&ctx);
            run_gsgp_with_backend(&ctx, &mut backend, collect_stats, observer)
        }
        Precision::F32 => {
            let mut backend = F32GsgpBackend::new(&ctx);
            run_gsgp_with_backend(&ctx, &mut backend, collect_stats, observer)
        }
    }
}

/// Executes Standard Geometric Semantic Genetic Programming (GSGP) and returns the final elite.
///
/// # Errors
///
/// Returns [`crate::SlimError::ShapeMismatch`] or [`crate::SlimError::InvalidInput`] if dataset
/// shapes or values are invalid, [`crate::SlimError::InvalidConfig`] if `config` fails
/// [`GsgpConfig::validate`], or [`crate::SlimError::Io`] / [`crate::SlimError::Serialization`] if
/// logging fails.
pub fn gsgp(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GsgpConfig,
) -> Result<GsgpTree> {
    gsgp_inner(
        x_train, y_train, None, x_test, y_test, config, false, false, None,
    )
    .map(|(elite, _)| elite)
}

/// Executes Standard GSGP with configurable validation, test evaluation, telemetry, and observer
/// callback via [`RunOptions`], returning [`RunOutcome`] (`model` and [`RunStats`]).
///
/// Produces bit-identical evolution and final elite to [`gsgp`], including across `n_jobs = 1`
/// and `n_jobs > 1`. When `opts.record_test` is `true` and test evaluation is active
/// (`config.test_elite && opts.x_test.is_some() && opts.y_test.is_some()`), populates
/// [`GenerationSnapshot::elite_test_fitness`] and
/// [`GenerationSnapshot::elite_test_predictions`] in both `reconstruct = true` and
/// `reconstruct = false` modes.
///
/// # Errors
///
/// Returns [`crate::SlimError::ShapeMismatch`] or [`crate::SlimError::InvalidInput`] if dataset
/// shapes or values are invalid, [`crate::SlimError::InvalidConfig`] if `config` fails
/// [`GsgpConfig::validate`], or [`crate::SlimError::Io`] / [`crate::SlimError::Serialization`] if
/// logging fails.
pub fn gsgp_run(
    x_train: &Matrix,
    y_train: &[f64],
    config: &GsgpConfig,
    opts: RunOptions<'_, GsgpTree>,
) -> Result<RunOutcome<GsgpTree>> {
    let RunOptions {
        validation,
        x_test,
        y_test,
        record_test,
        observer,
    } = opts;
    let (model, stats) = gsgp_inner(
        x_train,
        y_train,
        validation,
        x_test,
        y_test,
        config,
        record_test,
        true,
        observer,
    )?;
    Ok(RunOutcome { model, stats })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::LogLevel;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "flora_engine_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn sample_dataset() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
        let x_train = Matrix::from_rows(&[
            vec![1.0, 2.0, -0.5],
            vec![2.0, -1.0, 1.5],
            vec![-1.5, 0.5, 2.0],
            vec![0.5, 3.0, -1.0],
            vec![3.0, 1.0, 0.25],
            vec![-2.0, -2.5, 1.0],
            vec![1.5, 0.0, -2.0],
            vec![0.0, 1.5, 0.5],
        ])
        .unwrap();
        let y_train = vec![3.5, 2.5, 0.5, 5.5, 5.25, -6.0, -0.5, 3.5];

        let x_test = Matrix::from_rows(&[
            vec![0.25, 1.0, -0.25],
            vec![2.5, -0.5, 1.0],
            vec![-1.0, 2.0, 0.5],
            vec![1.0, -2.0, -1.5],
        ])
        .unwrap();
        let y_test = vec![2.0, 2.5, 3.5, -4.5];

        (x_train, y_train, x_test, y_test)
    }

    fn assert_slice_bit_exact(a: &[f64], b: &[f64], label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}: index {i} differed ({x} vs {y})"
            );
        }
    }

    #[test]
    fn lazy_test_matches_eager_test_and_parallel_bit_exact() {
        let (x_train, y_train, x_test, y_test) = sample_dataset();
        let dir = temp_dir("lazy_vs_eager");
        let mutators = [
            GsgpMutator::StandardTwoTrees,
            GsgpMutator::StandardOneTree,
            GsgpMutator::ProductTwoTrees,
            GsgpMutator::ProductOneTree,
        ];

        for mutator in mutators {
            for p_xo in [0.0, 0.5] {
                let base = GsgpConfig {
                    pop_size: 24,
                    n_iter: 10,
                    p_xo,
                    elitism: true,
                    n_elites: 2,
                    init_depth: 3,
                    ms_lower: 0.0,
                    ms_upper: 0.5,
                    mutator,
                    reconstruct: true,
                    verbose: false,
                    log_path: None,
                    seed: 321,
                    n_jobs: 1,
                    ..GsgpConfig::default()
                };

                // Lazy test (reconstruct=true, verbose=false, log_path=None): 1t and 4t.
                let lazy_1t =
                    gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &base).unwrap();
                assert_eq!(lazy_1t.n_features, Some(x_train.n_cols()));
                let lazy_4t = gsgp(
                    &x_train,
                    &y_train,
                    Some(&x_test),
                    Some(&y_test),
                    &GsgpConfig {
                        n_jobs: 4,
                        ..base.clone()
                    },
                )
                .unwrap();

                // Eager test via reconstruct=false (with logging to verify per-gen elite_test_fit parity).
                let log_no_recon = dir.join(format!("{mutator}_{p_xo}_norecon.csv"));
                let eager_no_recon = gsgp(
                    &x_train,
                    &y_train,
                    Some(&x_test),
                    Some(&y_test),
                    &GsgpConfig {
                        reconstruct: false,
                        log_path: Some(log_no_recon.clone()),
                        log_level: LogLevel::Basic,
                        ..base.clone()
                    },
                )
                .unwrap();
                assert_eq!(eager_no_recon.n_features, Some(x_train.n_cols()));

                // Lazy per-gen elite test with active logging: 1t and 4t.
                let log1 = dir.join(format!("{mutator}_{p_xo}_1t.csv"));
                let log4 = dir.join(format!("{mutator}_{p_xo}_4t.csv"));
                let lazy_logged_1t = gsgp(
                    &x_train,
                    &y_train,
                    Some(&x_test),
                    Some(&y_test),
                    &GsgpConfig {
                        log_path: Some(log1.clone()),
                        log_level: LogLevel::Basic,
                        ..base.clone()
                    },
                )
                .unwrap();
                let lazy_logged_4t = gsgp(
                    &x_train,
                    &y_train,
                    Some(&x_test),
                    Some(&y_test),
                    &GsgpConfig {
                        log_path: Some(log4.clone()),
                        log_level: LogLevel::Basic,
                        n_jobs: 4,
                        ..base.clone()
                    },
                )
                .unwrap();

                // Every generation's logged elite_fit, pop_nodes, elite_test_fit, elite_nodes must match.
                let extract_deterministic_cols = |path: &Path| -> Vec<Vec<String>> {
                    fs::read_to_string(path)
                        .unwrap()
                        .lines()
                        .map(|line| {
                            let cols: Vec<&str> = line.split(',').collect();
                            // Skip run_id (col 1) and timing (col 6).
                            vec![
                                cols[0].to_string(),
                                cols[4].to_string(),
                                cols[5].to_string(),
                                cols[7].to_string(),
                                cols[8].to_string(),
                                cols[9].to_string(),
                            ]
                        })
                        .collect()
                };
                let rows_no_recon = extract_deterministic_cols(&log_no_recon);
                let rows_1t = extract_deterministic_cols(&log1);
                let rows_4t = extract_deterministic_cols(&log4);
                assert_eq!(rows_1t, rows_no_recon);
                assert_eq!(rows_1t, rows_4t);

                let label = format!("{mutator:?} p_xo={p_xo}");
                for (tag, other) in [
                    ("lazy_4t", &lazy_4t),
                    ("eager_no_recon", &eager_no_recon),
                    ("lazy_logged_1t", &lazy_logged_1t),
                    ("lazy_logged_4t", &lazy_logged_4t),
                ] {
                    assert_eq!(
                        lazy_1t.fitness.unwrap().to_bits(),
                        other.fitness.unwrap().to_bits(),
                        "{label} ({tag}): fitness mismatch"
                    );
                    assert_eq!(
                        lazy_1t.test_fitness.unwrap().to_bits(),
                        other.test_fitness.unwrap().to_bits(),
                        "{label} ({tag}): test_fitness mismatch"
                    );
                    assert_slice_bit_exact(
                        &lazy_1t.train_semantics,
                        &other.train_semantics,
                        &format!("{label} ({tag}) train_semantics"),
                    );
                    assert_slice_bit_exact(
                        lazy_1t.test_semantics.as_deref().unwrap(),
                        other.test_semantics.as_deref().unwrap(),
                        &format!("{label} ({tag}) test_semantics"),
                    );
                }

                let pred_lazy_1t = lazy_1t.predict(&x_test).unwrap();
                let pred_lazy_4t = lazy_4t.predict(&x_test).unwrap();
                let pred_logged_1t = lazy_logged_1t.predict(&x_test).unwrap();
                let pred_logged_4t = lazy_logged_4t.predict(&x_test).unwrap();
                assert_slice_bit_exact(&pred_lazy_1t, &pred_lazy_4t, &format!("{label} pred 4t"));
                assert_slice_bit_exact(
                    &pred_lazy_1t,
                    &pred_logged_1t,
                    &format!("{label} pred logged 1t"),
                );
                assert_slice_bit_exact(
                    &pred_lazy_1t,
                    &pred_logged_4t,
                    &format!("{label} pred logged 4t"),
                );
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pure_mutation_grows_depth_and_matches_from_node_recomputation() {
        let (x_train, y_train, _, _) = sample_dataset();
        for mutator in [
            GsgpMutator::StandardTwoTrees,
            GsgpMutator::StandardOneTree,
            GsgpMutator::ProductTwoTrees,
            GsgpMutator::ProductOneTree,
        ] {
            let cfg = GsgpConfig {
                pop_size: 10,
                n_iter: 6,
                p_xo: 0.0,
                elitism: false,
                init_depth: 3,
                mutator,
                reconstruct: true,
                seed: 77,
                ..GsgpConfig::default()
            };
            let elite = gsgp(&x_train, &y_train, None, None, &cfg).unwrap();
            assert!(
                elite.depth > cfg.init_depth,
                "{mutator:?}: expected symbolic depth ({}) to grow past init_depth ({})",
                elite.depth,
                cfg.init_depth
            );
            let recomputed = GsgpTree::from_node(
                Arc::clone(elite.structure.as_ref().unwrap()),
                elite.n_features,
            );
            assert_eq!(elite.nodes, recomputed.nodes, "{mutator:?} nodes mismatch");
            assert_eq!(elite.depth, recomputed.depth, "{mutator:?} depth mismatch");
        }
    }

    #[test]
    fn semantic_diversity_clamps_infinities_and_matches_parallel_bit_exact() {
        let mk = |sem: Arc<Vec<f64>>| GsgpTree {
            structure: None,
            train_semantics: sem,
            test_semantics: None,
            nodes: 1,
            depth: 1,
            fitness: None,
            test_fitness: None,
            n_features: None,
            clamped: false,
        };

        let inf_shared = Arc::new(vec![f64::INFINITY, 1.0, f64::NEG_INFINITY, 0.0]);
        let mut pop = Vec::with_capacity(20);
        pop.push(mk(Arc::clone(&inf_shared)));
        pop.push(mk(Arc::clone(&inf_shared)));
        for i in 0..18 {
            let base = (i as f64) * 2.5 - 10.0;
            pop.push(mk(Arc::new(vec![base, base + 1.0, -base, base * 0.5])));
        }

        let seq = compute_semantic_diversity(&pop, None);
        assert!(
            seq.is_finite() && seq > 0.0,
            "expected finite diversity, got {seq}"
        );

        let pool = cached_thread_pool(2).unwrap();
        let par = compute_semantic_diversity(&pop, pool.as_deref());
        assert_eq!(seq.to_bits(), par.to_bits());
    }

    #[test]
    fn random_sem_cache_caps_entries_and_bytes_and_tracks_room() {
        let mut cache = BoundedExprCache::<u32>::new(2, 100);
        let e1 = ExprNode::Terminal(0);
        let e2 = ExprNode::Terminal(1);
        let e3 = ExprNode::Terminal(2);

        assert!(cache.has_room(40));
        cache.insert_owned(e1.clone(), 10, 40);
        assert_eq!(cache.get(&e1), Some(&10));

        // Duplicate insert is a no-op and does not consume additional budget.
        cache.insert_owned(e1.clone(), 99, 40);
        assert_eq!(cache.get(&e1), Some(&10));

        // Byte cap blocks oversized entries without locking out smaller ones.
        assert!(!cache.has_room(61));
        cache.insert_owned(e2.clone(), 20, 61);
        assert!(cache.get(&e2).is_none());

        assert!(cache.has_room(60));
        cache.insert_owned(e2.clone(), 20, 60);
        assert_eq!(cache.get(&e2), Some(&20));

        // Entry cap reached -> no room even for 0-byte entries.
        assert!(!cache.has_room(0));
        cache.insert_owned(e3.clone(), 30, 0);
        assert!(cache.get(&e3).is_none());
    }

    #[test]
    fn node_test_cache_reuses_ancestors_prunes_dead_and_caps_live_entries() {
        let (_, _, x_test, _) = sample_dataset();
        let mut state = EliteTestState::new();

        // Build a 2,100-step mutation chain to verify iterative stack-safety and O(1) incremental hits.
        let mut cur = Arc::new(GsgpNode::Base(ExprNode::Terminal(0)));
        let base_sem = eval_dag_cached(&cur, &x_test, &mut state, false).unwrap();
        assert_eq!(state.node_cache.len(), 1);
        assert_slice_bit_exact(&base_sem, x_test.col(0), "base");

        for step in 0..2_100usize {
            let next = Arc::new(GsgpNode::MutationOneTree {
                parent: Arc::clone(&cur),
                r1: ExprNode::Constant((step % 11) as f64 * 0.25 - 1.0),
                ms: 0.1,
                product: false,
            });
            let cached_sem = eval_dag_cached(&next, &x_test, &mut state, false).unwrap();
            if step == 2_099 {
                let direct = GsgpTree::from_node(Arc::clone(&next), Some(x_test.n_cols()))
                    .predict(&x_test)
                    .unwrap();
                assert_slice_bit_exact(&cached_sem, &direct, "deep 2100-step chain");
            }
            cur = next;
        }
        assert_eq!(state.node_cache.len(), NODE_TEST_CACHE_MAX_ENTRIES);
        drop(cur);

        // Push dead Weak entries past NODE_TEST_CACHE_PRUNE_THRESHOLD; next miss prunes dead entries.
        let mut fresh_state = EliteTestState::new();
        for i in 0..=NODE_TEST_CACHE_PRUNE_THRESHOLD {
            let dead = Arc::new(GsgpNode::Base(ExprNode::Constant(i as f64)));
            let sem = eval_dag_cached(&dead, &x_test, &mut fresh_state, false).unwrap();
            assert_eq!(sem[0], i as f64);
        }
        assert_eq!(
            fresh_state.node_cache.len(),
            NODE_TEST_CACHE_PRUNE_THRESHOLD + 1
        );

        let survivor = Arc::new(GsgpNode::Base(ExprNode::Constant(77.0)));
        let sem = eval_dag_cached(&survivor, &x_test, &mut fresh_state, false).unwrap();
        assert_eq!(sem[0], 77.0);
        assert_eq!(fresh_state.node_cache.len(), 1);

        // Live entries past NODE_TEST_CACHE_MAX_ENTRIES are capped without breaking evaluation.
        let mut live = Vec::with_capacity(NODE_TEST_CACHE_MAX_ENTRIES + 8);
        live.push(survivor);
        for i in 0..(NODE_TEST_CACHE_MAX_ENTRIES + 4) {
            let node = Arc::new(GsgpNode::Base(ExprNode::Constant(i as f64)));
            let val = eval_dag_cached(&node, &x_test, &mut fresh_state, false).unwrap();
            assert_eq!(val[0], i as f64);
            live.push(node);
        }
        assert_eq!(fresh_state.node_cache.len(), NODE_TEST_CACHE_MAX_ENTRIES);
    }

    #[test]
    fn grow_terminal_prob_erc_and_thread_invariance() {
        let (x_train, y_train, x_test, y_test) = sample_dataset();

        // 1. Thread-count invariance (n_jobs = 1 vs 4) with grow_terminal_prob & erc_range enabled.
        for reconstruct in [true, false] {
            let cfg_1 = GsgpConfig {
                pop_size: 16,
                n_iter: 6,
                p_xo: 0.3,
                init_depth: 4,
                prob_const: 0.4,
                grow_terminal_prob: Some(0.5),
                erc_range: Some((-2.5, 2.5)),
                reconstruct,
                seed: 515,
                n_jobs: 1,
                ..GsgpConfig::default()
            };
            let cfg_4 = GsgpConfig {
                n_jobs: 4,
                ..cfg_1.clone()
            };
            let e1 = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_1).unwrap();
            let e4 = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_4).unwrap();
            assert_eq!(e1.fitness.unwrap().to_bits(), e4.fitness.unwrap().to_bits());
            assert_eq!(
                e1.test_fitness.unwrap().to_bits(),
                e4.test_fitness.unwrap().to_bits()
            );
            assert_slice_bit_exact(&e1.train_semantics, &e4.train_semantics, "gsgp train");
            assert_slice_bit_exact(
                e1.test_semantics.as_deref().unwrap(),
                e4.test_semantics.as_deref().unwrap(),
                "gsgp test",
            );
            if reconstruct {
                assert_slice_bit_exact(
                    &e1.predict(&x_test).unwrap(),
                    &e4.predict(&x_test).unwrap(),
                    "gsgp predict",
                );
            }
        }

        // 2. High-D Grow initialization with grow_terminal_prob=Some(0.5) avoids 3-node collapse
        //    and ERC sampling emits continuous constants in [-2.0, 2.0].
        let n_cols = 200usize;
        let rows: Vec<Vec<f64>> = (0..4)
            .map(|r| (0..n_cols).map(|c| ((r + c) % 7) as f64 * 0.25).collect())
            .collect();
        let x_hi = Matrix::from_rows(&rows).unwrap();
        let y_hi = vec![1.0, 2.0, 3.0, 4.0];
        let hi_cfg = GsgpConfig {
            pop_size: 40,
            n_iter: 1,
            init_depth: 5,
            initializer: crate::types::InitializerKind::Grow,
            prob_const: 0.4,
            grow_terminal_prob: Some(0.5),
            erc_range: Some((-2.0, 2.0)),
            reconstruct: true,
            seed: 88,
            ..GsgpConfig::default()
        };
        let pool = cached_thread_pool(1).unwrap();
        let ctx = GsgpRunContext::new(
            &x_hi,
            &y_hi,
            None,
            None,
            None,
            &hi_cfg,
            pool.as_deref(),
            false,
        );
        let mut backend = F64GsgpBackend::new(&ctx);
        let mut rng = ChaCha8Rng::seed_from_u64(hi_cfg.seed);
        let base_trees = initialize_trees_with_options(
            hi_cfg.initializer,
            hi_cfg.pop_size,
            hi_cfg.init_depth,
            &ctx.spec,
            ctx.grow_options,
            &mut rng,
        );
        let (unique_indices, tree_to_unique) = dedup_exprs(&base_trees);
        let (pop, _) = backend
            .init_population(&ctx, base_trees, unique_indices, tree_to_unique)
            .unwrap();
        let non_stumps = pop.iter().filter(|t| t.nodes > 3).count();
        assert!(
            non_stumps > 20,
            "expected balanced grow_terminal_prob=0.5 on D=200 to avoid stumps, got {non_stumps}/40"
        );

        fn has_non_integer_const_in_range(node: &ExprNode, lo: f64, hi: f64) -> (bool, bool) {
            match node {
                ExprNode::Constant(c) => ((lo..=hi).contains(c), c.fract() != 0.0),
                ExprNode::Terminal(_) => (true, false),
                ExprNode::Binary { left, right, .. } => {
                    let (ok_l, frac_l) = has_non_integer_const_in_range(left, lo, hi);
                    let (ok_r, frac_r) = has_non_integer_const_in_range(right, lo, hi);
                    (ok_l && ok_r, frac_l || frac_r)
                }
            }
        }
        let mut all_in_range = true;
        let mut saw_frac = false;
        for ind in &pop {
            if let Some(GsgpNode::Base(expr)) = ind.structure.as_deref() {
                let (ok, frac) = has_non_integer_const_in_range(expr, -2.0, 2.0);
                all_in_range &= ok;
                saw_frac |= frac;
            }
        }
        assert!(all_in_range, "all ERC leaves must fall in [-2.0, 2.0]");
        assert!(saw_frac, "expected continuous ERC constants");
    }

    #[test]
    fn gsgp_run_gates_test_predictions_on_record_test() {
        let (x_train, y_train, x_test, y_test) = sample_dataset();
        let cfg = GsgpConfig {
            pop_size: 10,
            n_iter: 3,
            init_depth: 3,
            reconstruct: false,
            test_elite: true,
            seed: 41,
            ..GsgpConfig::default()
        };

        let mut no_rec_gens = Vec::new();
        let mut obs_no_rec = |snap: GsgpGenerationSnapshot<'_>, stats: &GenerationStats| {
            assert_eq!(snap.generation, stats.generation);
            assert!(snap.elite_test_predictions.is_none());
            no_rec_gens.push(snap.generation);
            ControlFlow::Continue(())
        };
        let out_no_rec = gsgp_run(
            &x_train,
            &y_train,
            &cfg,
            RunOptions::<GsgpTree>::new()
                .with_test(&x_test, &y_test)
                .with_record_test(false)
                .with_observer(&mut obs_no_rec),
        )
        .unwrap();
        assert_eq!(no_rec_gens, vec![0, 1, 2, 3]);
        assert!(out_no_rec.model.test_fitness.is_some());

        let mut rec_gens = Vec::new();
        let mut obs_rec = |snap: GsgpGenerationSnapshot<'_>, _: &GenerationStats| {
            assert!(snap.elite_test_fitness.is_some());
            assert_eq!(
                snap.elite_test_predictions.map(<[f64]>::len),
                Some(y_test.len())
            );
            rec_gens.push(snap.generation);
            if snap.generation == 1 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let out_rec = gsgp_run(
            &x_train,
            &y_train,
            &cfg,
            RunOptions::<GsgpTree>::new()
                .with_test(&x_test, &y_test)
                .with_record_test(true)
                .with_observer(&mut obs_rec),
        )
        .unwrap();
        assert_eq!(rec_gens, vec![0, 1]);
        assert_eq!(out_rec.stats.generations.len(), 2);
    }
}
