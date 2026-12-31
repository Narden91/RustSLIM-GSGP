use super::config::{settings_summary, GsgpConfig, GsgpMutator, ALGO_NAME};
use super::operators::{
    crossover_size, eval_and_crossover_fused, eval_and_crossover_only, eval_and_one_tree_fused,
    eval_and_one_tree_only, eval_and_two_tree_fused, eval_and_two_tree_only,
    one_tree_mutation_size, two_tree_mutation_size, GsgpCrossoverTarget, GsgpTarget,
    GsgpTreeSource,
};
use super::tree::{GsgpNode, GsgpStructure, GsgpTree};
use crate::algorithms::common::{
    active_log_path, effective_elites, report_generation, resolve_test_pair,
    write_settings_if_logged, BoundedExprCache, BufferPool, EarlyStoppingState, FxHasher,
    GenerationReport, GenerationStats, ReportConfig, ResolvedTrainingSplit, RunStats, ScratchPool,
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
use crate::types::{Matrix, Result, SlimError, CLAMP_MAX, CLAMP_MIN};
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

/// Read-only per-generation best-individual snapshot passed to [`gsgp_with_observer`].
#[derive(Debug, Clone, Copy)]
pub struct GsgpGenerationSnapshot<'a> {
    /// Generation index (`0` for initialization, `1..=n_iter` for evolution).
    pub generation: usize,
    /// Best individual in this generation.
    pub elite: &'a GsgpTree,
    /// Test fitness evaluated for `elite` on this generation, if test evaluation is active.
    pub elite_test_fitness: Option<f64>,
    /// Test predictions `P(x_test)` for `elite`, populated whenever test evaluation is active (including `reconstruct = false`).
    pub elite_test_predictions: Option<&'a [f64]>,
    /// Total symbolic node count summed across all individuals in this generation's population.
    pub pop_nodes: usize,
    /// Number of individuals in this generation's population.
    pub pop_size: usize,
    /// Elapsed wall-clock time in seconds for this generation.
    pub elapsed_secs: f64,
}

struct EvolutionContext<'a> {
    x_train: &'a Matrix,
    y_train: &'a [f64],
    test_pair: Option<(&'a Matrix, &'a [f64])>,
    train_metric: PreparedMetric<'a>,
    test_metric: Option<PreparedMetric<'a>>,
    log_path: Option<&'a Path>,
    record_test: bool,
    needs_per_gen_test: bool,
    eager_test: bool,
    spec: TreeSpec<'a>,
    grow_options: TreeGrowOptions,
    config: &'a GsgpConfig,
    effective_n_elites: usize,
    cache_enabled: bool,
    run_info: RunInfo,
    pool: Option<&'a rayon::ThreadPool>,
}

impl<'a> EvolutionContext<'a> {
    fn new(
        x_train: &'a Matrix,
        y_train: &'a [f64],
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
        let test_metric =
            test_pair.map(|(_, yt)| PreparedMetric::prepare(&config.fitness_function, yt));
        let effective_n_elites = effective_elites(config.elitism, config.n_elites);

        Self {
            x_train,
            y_train,
            test_pair,
            train_metric,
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
    fn eager_x_test(&self) -> Option<&'a Matrix> {
        self.eager_test
            .then(|| self.test_pair.map(|(xt, _)| xt))
            .flatten()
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

enum RandomPlan {
    Cached {
        sem: CachedSem,
        expr: Option<ExprNode>,
        nodes: usize,
        depth: usize,
    },
    Miss {
        expr: ExprNode,
        nodes: usize,
        depth: usize,
    },
}

enum OffspringPlan {
    Crossover {
        p1_idx: usize,
        p2_idx: usize,
        r: RandomPlan,
    },
    MutationTwoTrees {
        parent_idx: usize,
        r1: RandomPlan,
        r2: RandomPlan,
        ms: f64,
        product: bool,
    },
    MutationOneTree {
        parent_idx: usize,
        r1: RandomPlan,
        ms: f64,
        product: bool,
    },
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

enum CrossoverTargetPlan {
    OutOfPlace(Vec<f64>),
    InPlaceP1(Vec<f64>),
    InPlaceP2(Vec<f64>),
    InPlaceSelf(Vec<f64>),
}

enum MutTargetPlan {
    OutOfPlace(Vec<f64>),
    InPlace(Vec<f64>),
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

fn build_offspring_tree(
    structure: Option<GsgpStructure>,
    train_semantics: Vec<f64>,
    test_semantics: Option<Arc<Vec<f64>>>,
    (nodes, depth): (usize, usize),
    fit: f64,
    n_features: usize,
    clamped: bool,
) -> GsgpTree {
    GsgpTree {
        structure,
        train_semantics: Arc::new(train_semantics),
        test_semantics,
        nodes,
        depth,
        fitness: Some(fit),
        test_fitness: None,
        n_features: Some(n_features),
        clamped,
    }
}

fn try_take_unique_train(tree: &mut GsgpTree) -> Option<Vec<f64>> {
    let prev = std::mem::replace(&mut tree.train_semantics, Arc::new(Vec::new()));
    match Arc::try_unwrap(prev) {
        Ok(buf) => Some(buf),
        Err(shared) => {
            tree.train_semantics = shared;
            None
        }
    }
}

fn reclaim_tree_buffers(tree: GsgpTree, buf_pool: &mut BufferPool) {
    if let Ok(buf) = Arc::try_unwrap(tree.train_semantics) {
        buf_pool.reclaim_train(buf);
    }
    if let Some(te) = tree.test_semantics {
        if let Ok(buf) = Arc::try_unwrap(te) {
            buf_pool.reclaim_test(buf);
        }
    }
}

fn initialize_population<R: Rng>(
    ctx: &EvolutionContext<'_>,
    scratch_pool: &mut ScratchPool<GsgpWorkerScratch>,
    rng: &mut R,
) -> Result<(Vec<GsgpTree>, Vec<f64>, usize)> {
    let base_trees = initialize_trees_with_options(
        ctx.config.initializer,
        ctx.config.pop_size,
        ctx.config.init_depth,
        &ctx.spec,
        ctx.grow_options,
        rng,
    );

    let n_train = ctx.x_train.n_rows();
    let n_features = ctx.x_train.n_cols();
    let eval_x_test = ctx.eager_x_test();
    let reconstruct = ctx.config.reconstruct;
    let clamp_semantics = ctx.config.clamp_semantics;

    // Exact Gen-0 deduplication of base trees (0.0 ULP bit-exact).
    let mut seen: HashMap<&ExprKey, usize, FxBuildHasher> =
        HashMap::with_capacity_and_hasher(base_trees.len(), FxBuildHasher::default());
    let mut unique_indices: Vec<usize> = Vec::with_capacity(base_trees.len());
    let mut tree_to_unique: Vec<usize> = Vec::with_capacity(base_trees.len());
    for (i, expr) in base_trees.iter().enumerate() {
        if let Some(&uid) = seen.get(ExprKey::from_ref(expr)) {
            tree_to_unique.push(uid);
        } else {
            let uid = unique_indices.len();
            seen.insert(ExprKey::from_ref(expr), uid);
            unique_indices.push(i);
            tree_to_unique.push(uid);
        }
    }
    let n_unique = unique_indices.len();
    let unique_refs: Vec<&ExprNode> = unique_indices.iter().map(|&i| &base_trees[i]).collect();

    type Gen0EvalResult = (Arc<Vec<f64>>, Option<Arc<Vec<f64>>>, f64, usize, usize);
    let max_len = (n_train >= LARGE_N_FINE_GRAIN_ROWS).then_some(1);
    let evaluated = scratch_pool.try_map_with_max_len(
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
    Ok((population, fits, n_unique))
}

fn plan_random_tree<R: Rng>(
    ctx: &EvolutionContext<'_>,
    cache: &BoundedExprCache<CachedSem>,
    rng: &mut R,
) -> RandomPlan {
    let expr = create_grow_random_tree_with_options(
        ctx.config.init_depth,
        &ctx.spec,
        true,
        ctx.grow_options,
        rng,
    );
    let (depth, nodes) = expr.depth_and_node_count();
    if ctx.cache_enabled {
        if let Some(sem) = cache.get(&expr) {
            return RandomPlan::Cached {
                sem: sem.clone(),
                expr: ctx.config.reconstruct.then_some(expr),
                nodes,
                depth,
            };
        }
    }
    RandomPlan::Miss { expr, nodes, depth }
}

fn plan_offspring_generation<R: Rng>(
    ctx: &EvolutionContext<'_>,
    fits: &[f64],
    n_offspring: usize,
    caches: &RandomTreeCaches,
    rng: &mut R,
) -> Vec<OffspringPlan> {
    let config = ctx.config;
    let mut plans = Vec::with_capacity(n_offspring);

    for _ in 0..n_offspring {
        let plan = if rng.gen::<f64>() < config.p_xo {
            let (p1_idx, p2_idx) =
                select_distinct_parents(fits, config.tournament_size, config.minimization, rng);
            let r = plan_random_tree(ctx, &caches.logistic, rng);
            OffspringPlan::Crossover { p1_idx, p2_idx, r }
        } else {
            let parent_idx =
                tournament_select_index(fits, config.tournament_size, config.minimization, rng);
            let ms = sample_uniform(config.ms_lower, config.ms_upper, rng);
            match config.mutator {
                GsgpMutator::StandardTwoTrees | GsgpMutator::ProductTwoTrees => {
                    let product = matches!(config.mutator, GsgpMutator::ProductTwoTrees);
                    let r1 = plan_random_tree(ctx, &caches.logistic, rng);
                    let r2 = plan_random_tree(ctx, &caches.logistic, rng);
                    OffspringPlan::MutationTwoTrees {
                        parent_idx,
                        r1,
                        r2,
                        ms,
                        product,
                    }
                }
                GsgpMutator::StandardOneTree | GsgpMutator::ProductOneTree => {
                    let product = matches!(config.mutator, GsgpMutator::ProductOneTree);
                    let r1 = plan_random_tree(ctx, &caches.raw, rng);
                    OffspringPlan::MutationOneTree {
                        parent_idx,
                        r1,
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
);

fn prepare_gsgp_exec_plans(
    plans: Vec<OffspringPlan>,
    population: &mut [GsgpTree],
    ctx: &EvolutionContext<'_>,
    caches: &RandomTreeCaches,
    buf_pool: &mut BufferPool,
) -> PreparedGsgpPlans {
    let n_train = ctx.x_train.n_rows();
    let n_test_eager = ctx.eager_x_test().map_or(0, Matrix::n_rows);
    let eager_test = ctx.eager_test;
    let reconstruct = ctx.config.reconstruct;
    let min_entry_bytes = ctx.cache_min_entry_bytes();

    // 1. Count parent reads and frequency-count missed random trees (separate logistic vs raw).
    let mut read_count = vec![0usize; population.len()];
    let (shared_tasks, shared_bufs, logistic_map, raw_map) = {
        let mut log_freq: HashMap<&ExprKey, (usize, u32, usize), FxBuildHasher> =
            HashMap::with_hasher(FxBuildHasher::default());
        let mut raw_freq: HashMap<&ExprKey, (usize, u32, usize), FxBuildHasher> =
            HashMap::with_hasher(FxBuildHasher::default());
        let mut next_seen_id = 0usize;

        fn note_miss<'a>(
            plan: &'a RandomPlan,
            map: &mut HashMap<&'a ExprKey, (usize, u32, usize), FxBuildHasher>,
            next_id: &mut usize,
        ) {
            if let RandomPlan::Miss { expr, nodes, .. } = plan {
                let key = ExprKey::from_ref(expr);
                if let Some(entry) = map.get_mut(key) {
                    entry.1 = entry.1.saturating_add(1);
                } else {
                    let id = *next_id;
                    *next_id += 1;
                    map.insert(key, (id, 1, *nodes));
                }
            }
        }

        for plan in &plans {
            match plan {
                OffspringPlan::Crossover { p1_idx, p2_idx, r } => {
                    read_count[*p1_idx] += 1;
                    read_count[*p2_idx] += 1;
                    note_miss(r, &mut log_freq, &mut next_seen_id);
                }
                OffspringPlan::MutationTwoTrees {
                    parent_idx, r1, r2, ..
                } => {
                    read_count[*parent_idx] += 1;
                    note_miss(r1, &mut log_freq, &mut next_seen_id);
                    note_miss(r2, &mut log_freq, &mut next_seen_id);
                }
                OffspringPlan::MutationOneTree { parent_idx, r1, .. } => {
                    read_count[*parent_idx] += 1;
                    note_miss(r1, &mut raw_freq, &mut next_seen_id);
                }
            }
        }

        // 2. Reclaim dead parents (read_count == 0) BEFORE allocating Phase-2 buffers!
        for (p_idx, &rc) in read_count.iter().enumerate() {
            if rc == 0 {
                let prev_tr =
                    std::mem::replace(&mut population[p_idx].train_semantics, Arc::new(Vec::new()));
                if let Ok(buf) = Arc::try_unwrap(prev_tr) {
                    buf_pool.reclaim_train(buf);
                }
                if let Some(te) = population[p_idx].test_semantics.take() {
                    if let Ok(buf) = Arc::try_unwrap(te) {
                        buf_pool.reclaim_test(buf);
                    }
                }
            }
        }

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
        for (&key, &(seen_id, freq, nodes)) in &log_freq {
            let cache_ok = log_cache_slots > 0 && nodes <= CACHE_ADMIT_MAX_NODES;
            if freq >= 2 || cache_ok {
                cands.push((key, true, seen_id, freq, cache_ok));
            }
        }
        for (&key, &(seen_id, freq, nodes)) in &raw_freq {
            let cache_ok = raw_cache_slots > 0 && nodes <= CACHE_ADMIT_MAX_NODES;
            if freq >= 2 || cache_ok {
                cands.push((key, false, seen_id, freq, cache_ok));
            }
        }
        cands.sort_unstable_by_key(|&(_, _, seen_id, _, _)| seen_id);

        let mut log_admitted = 0usize;
        let mut raw_admitted = 0usize;
        let mut chosen: Vec<(&ExprKey, bool, usize, bool)> = Vec::new();
        let mut dedup_only: Vec<(&ExprKey, bool, usize, u32)> = Vec::new();
        for (key, logistic, seen_id, freq, cache_ok) in cands {
            if cache_ok {
                let slot_ref = if logistic {
                    &mut log_admitted
                } else {
                    &mut raw_admitted
                };
                let limit = if logistic {
                    log_cache_slots
                } else {
                    raw_cache_slots
                };
                if *slot_ref < limit {
                    chosen.push((key, logistic, seen_id, true));
                    *slot_ref += 1;
                    continue;
                }
            }
            if freq >= 2 {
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

        let mut log_map: HashMap<ExprKey, usize, FxBuildHasher> =
            HashMap::with_hasher(FxBuildHasher::default());
        let mut raw_map: HashMap<ExprKey, usize, FxBuildHasher> =
            HashMap::with_hasher(FxBuildHasher::default());
        let mut shared_tasks: Vec<SharedGsgpTask> = Vec::with_capacity(chosen.len());
        let mut shared_bufs: Vec<(Vec<f64>, Option<Vec<f64>>)> = Vec::with_capacity(chosen.len());
        for (key, logistic, _, admit_to_cache) in chosen {
            let tid = shared_tasks.len();
            if logistic {
                log_map.insert(ExprKey(key.0.clone()), tid);
            } else {
                raw_map.insert(ExprKey(key.0.clone()), tid);
            }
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
        (shared_tasks, shared_bufs, log_map, raw_map)
    };

    // 4. Materialize ExecGsgpPlans with single-consumer in-place parent extraction.
    let resolve_tree =
        |rp: RandomPlan, map: &HashMap<ExprKey, usize, FxBuildHasher>| -> ExecGsgpTree {
            match rp {
                RandomPlan::Cached {
                    sem,
                    expr,
                    nodes,
                    depth,
                } => ExecGsgpTree::Cached {
                    sem,
                    expr,
                    nodes,
                    depth,
                },
                RandomPlan::Miss { expr, nodes, depth } => {
                    if let Some(&task_idx) = map.get(ExprKey::from_ref(&expr)) {
                        ExecGsgpTree::Shared {
                            task_idx,
                            expr: reconstruct.then_some(expr),
                            nodes,
                            depth,
                        }
                    } else {
                        ExecGsgpTree::Inline { expr, nodes, depth }
                    }
                }
            }
        };

    let mut indexed: Vec<(usize, ExecGsgpPlan)> = Vec::with_capacity(plans.len());
    for (slot_idx, plan) in plans.into_iter().enumerate() {
        let exec = match plan {
            OffspringPlan::Crossover { p1_idx, p2_idx, r } => {
                let r_exec = resolve_tree(r, &logistic_map);
                let train_target = if p1_idx == p2_idx {
                    if read_count[p1_idx] == 2 {
                        match try_take_unique_train(&mut population[p1_idx]) {
                            Some(buf) => CrossoverTargetPlan::InPlaceSelf(buf),
                            None => CrossoverTargetPlan::OutOfPlace(buf_pool.take_train()),
                        }
                    } else {
                        CrossoverTargetPlan::OutOfPlace(buf_pool.take_train())
                    }
                } else if read_count[p1_idx] == 1 {
                    match try_take_unique_train(&mut population[p1_idx]) {
                        Some(buf) => CrossoverTargetPlan::InPlaceP1(buf),
                        None => CrossoverTargetPlan::OutOfPlace(buf_pool.take_train()),
                    }
                } else if read_count[p2_idx] == 1 {
                    match try_take_unique_train(&mut population[p2_idx]) {
                        Some(buf) => CrossoverTargetPlan::InPlaceP2(buf),
                        None => CrossoverTargetPlan::OutOfPlace(buf_pool.take_train()),
                    }
                } else {
                    CrossoverTargetPlan::OutOfPlace(buf_pool.take_train())
                };
                let test_out = eager_test.then(|| buf_pool.take_test());
                ExecGsgpPlan::Crossover {
                    p1_idx,
                    p2_idx,
                    r: r_exec,
                    train_target,
                    test_out,
                }
            }
            OffspringPlan::MutationTwoTrees {
                parent_idx,
                r1,
                r2,
                ms,
                product,
            } => {
                let r1_exec = resolve_tree(r1, &logistic_map);
                let r2_exec = resolve_tree(r2, &logistic_map);
                let train_target = if read_count[parent_idx] == 1 {
                    match try_take_unique_train(&mut population[parent_idx]) {
                        Some(buf) => MutTargetPlan::InPlace(buf),
                        None => MutTargetPlan::OutOfPlace(buf_pool.take_train()),
                    }
                } else {
                    MutTargetPlan::OutOfPlace(buf_pool.take_train())
                };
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
            OffspringPlan::MutationOneTree {
                parent_idx,
                r1,
                ms,
                product,
            } => {
                let r1_exec = resolve_tree(r1, &raw_map);
                let train_target = if read_count[parent_idx] == 1 {
                    match try_take_unique_train(&mut population[parent_idx]) {
                        Some(buf) => MutTargetPlan::InPlace(buf),
                        None => MutTargetPlan::OutOfPlace(buf_pool.take_train()),
                    }
                } else {
                    MutTargetPlan::OutOfPlace(buf_pool.take_train())
                };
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

    (shared_tasks, shared_bufs, indexed)
}

fn execute_gsgp_plan(
    ctx: &EvolutionContext<'_>,
    population: &[GsgpTree],
    shared: &[SharedGsgpSem],
    scratch: &mut GsgpWorkerScratch,
    plan: ExecGsgpPlan,
) -> Result<(GsgpTree, f64)> {
    let clamp = ctx.config.clamp_semantics;
    let reconstruct = ctx.config.reconstruct;
    let n_features = ctx.x_train.n_cols();
    let eval_x_test = ctx.eager_x_test();

    match plan {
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
            let (train_semantics, fit) = eval_and_crossover_fused(
                target,
                r.train_source(shared),
                ctx.x_train,
                ctx.y_train,
                &ctx.train_metric,
                clamp,
                &mut scratch.eval,
            )?;
            let test_semantics = match (eval_x_test, test_out) {
                (Some(xt), Some(mut te_buf)) => {
                    eval_and_crossover_only(
                        parent_test_semantics(p1),
                        parent_test_semantics(p2),
                        r.test_source(shared),
                        xt,
                        clamp,
                        &mut scratch.eval,
                        &mut te_buf,
                    )?;
                    Some(Arc::new(te_buf))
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
            Ok((
                build_offspring_tree(
                    structure,
                    train_semantics,
                    test_semantics,
                    size,
                    fit,
                    n_features,
                    clamp,
                ),
                fit,
            ))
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
            let (train_semantics, fit) = eval_and_two_tree_fused(
                target,
                r1.train_source(shared),
                r2.train_source(shared),
                ms,
                product,
                ctx.x_train,
                ctx.y_train,
                &ctx.train_metric,
                clamp,
                &mut scratch.eval,
            )?;
            let test_semantics = match (eval_x_test, test_out) {
                (Some(xt), Some(mut te_buf)) => {
                    eval_and_two_tree_only(
                        parent_test_semantics(parent),
                        r1.test_source(shared),
                        r2.test_source(shared),
                        ms,
                        product,
                        xt,
                        clamp,
                        &mut scratch.eval,
                        &mut te_buf,
                    )?;
                    Some(Arc::new(te_buf))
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
            Ok((
                build_offspring_tree(
                    structure,
                    train_semantics,
                    test_semantics,
                    size,
                    fit,
                    n_features,
                    clamp,
                ),
                fit,
            ))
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
            let (train_semantics, fit) = eval_and_one_tree_fused(
                target,
                r1.train_source(shared),
                ms,
                product,
                ctx.x_train,
                ctx.y_train,
                &ctx.train_metric,
                clamp,
                &mut scratch.eval,
            )?;
            let test_semantics = match (eval_x_test, test_out) {
                (Some(xt), Some(mut te_buf)) => {
                    eval_and_one_tree_only(
                        parent_test_semantics(parent),
                        r1.test_source(shared),
                        ms,
                        product,
                        xt,
                        clamp,
                        &mut scratch.eval,
                        &mut te_buf,
                    )?;
                    Some(Arc::new(te_buf))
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
            Ok((
                build_offspring_tree(
                    structure,
                    train_semantics,
                    test_semantics,
                    size,
                    fit,
                    n_features,
                    clamp,
                ),
                fit,
            ))
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct GsgpPlanCounts {
    evaluations: usize,
    cache_hits: usize,
    duplicate_candidates: usize,
}

fn check_random_plan<'a>(
    plan: &'a RandomPlan,
    seen: &mut HashSet<&'a ExprKey, FxBuildHasher>,
    cache_hits: &mut usize,
    duplicate_candidates: &mut usize,
) {
    match plan {
        RandomPlan::Cached { .. } => *cache_hits += 1,
        RandomPlan::Miss { expr, .. } => {
            if !seen.insert(ExprKey::from_ref(expr)) {
                *duplicate_candidates += 1;
            }
        }
    }
}

fn count_plan_cache_and_duplicates(plans: &[OffspringPlan]) -> GsgpPlanCounts {
    let mut seen_logistic: HashSet<&ExprKey, FxBuildHasher> =
        HashSet::with_hasher(FxBuildHasher::default());
    let mut seen_raw: HashSet<&ExprKey, FxBuildHasher> =
        HashSet::with_hasher(FxBuildHasher::default());
    let mut cache_hits = 0usize;
    let mut duplicate_candidates = 0usize;

    for plan in plans {
        match plan {
            OffspringPlan::Crossover { r, .. } => {
                check_random_plan(
                    r,
                    &mut seen_logistic,
                    &mut cache_hits,
                    &mut duplicate_candidates,
                );
            }
            OffspringPlan::MutationTwoTrees { r1, r2, .. } => {
                check_random_plan(
                    r1,
                    &mut seen_logistic,
                    &mut cache_hits,
                    &mut duplicate_candidates,
                );
                check_random_plan(
                    r2,
                    &mut seen_logistic,
                    &mut cache_hits,
                    &mut duplicate_candidates,
                );
            }
            OffspringPlan::MutationOneTree { r1, .. } => {
                check_random_plan(
                    r1,
                    &mut seen_raw,
                    &mut cache_hits,
                    &mut duplicate_candidates,
                );
            }
        }
    }

    GsgpPlanCounts {
        evaluations: plans.len(),
        cache_hits,
        duplicate_candidates,
    }
}

#[allow(clippy::too_many_arguments)]
fn breed_and_evaluate_generation<R: Rng>(
    ctx: &EvolutionContext<'_>,
    mut population: Vec<GsgpTree>,
    fits: &[f64],
    elites: Vec<GsgpTree>,
    caches: &mut RandomTreeCaches,
    scratch_pool: &mut ScratchPool<GsgpWorkerScratch>,
    buf_pool: &mut BufferPool,
    rng: &mut R,
    collect_stats: bool,
) -> Result<(Vec<GsgpTree>, Vec<f64>, GsgpPlanCounts)> {
    let pop_size = ctx.config.pop_size;
    let mut next_pop = Vec::with_capacity(pop_size);
    let mut next_fits = Vec::with_capacity(pop_size);

    for elite in elites.into_iter().take(pop_size) {
        let fit = elite.fitness.expect("preserved elite must have fitness");
        next_fits.push(fit);
        next_pop.push(elite);
    }

    let n_offspring = pop_size - next_pop.len();
    if n_offspring == 0 {
        for tree in population {
            reclaim_tree_buffers(tree, buf_pool);
        }
        return Ok((next_pop, next_fits, GsgpPlanCounts::default()));
    }

    // Phase 1: deterministic sequential planning in exact original RNG order, frequency-gated
    // within-generation dedup, dead-parent buffer reclamation, and in-place buffer handoff.
    let plans = plan_offspring_generation(ctx, fits, n_offspring, caches, rng);
    let plan_counts = if collect_stats {
        count_plan_cache_and_duplicates(&plans)
    } else {
        GsgpPlanCounts::default()
    };

    let (shared_tasks, shared_bufs, mut indexed_plans) =
        prepare_gsgp_exec_plans(plans, &mut population, ctx, caches, buf_pool);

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
        scratch_pool.try_map_with_max_len(
            work,
            ctx.pool,
            max_len,
            GsgpWorkerScratch::new,
            |scratch, (expr, logistic, mut tr_buf, mut te_buf)| {
                eval_expr_with_mode(expr, ctx.x_train, logistic, &mut scratch.eval, &mut tr_buf)?;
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
    let mut evaluated = scratch_pool.try_map_with_max_len(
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
                caches.logistic.insert_owned(task.expr, cached, bytes);
            } else {
                caches.raw.insert_owned(task.expr, cached, bytes);
            }
        } else {
            buf_pool.reclaim_train(sem.train);
            if let Some(te) = sem.test {
                buf_pool.reclaim_test(te);
            }
        }
    }

    for tree in population {
        reclaim_tree_buffers(tree, buf_pool);
    }

    Ok((next_pop, next_fits, plan_counts))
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
                let p1 = local.get(&node_cache_key(parent1)).ok_or_else(|| {
                    SlimError::InvalidInput("missing parent1 semantics during GSGP DAG eval".into())
                })?;
                let p2 = local.get(&node_cache_key(parent2)).ok_or_else(|| {
                    SlimError::InvalidInput("missing parent2 semantics during GSGP DAG eval".into())
                })?;
                let mut out = Vec::with_capacity(n_rows);
                eval_and_crossover_only(
                    p1,
                    p2,
                    GsgpTreeSource::Expr(random_tree),
                    x,
                    clamped,
                    &mut state.scratch,
                    &mut out,
                )?;
                out
            }
            GsgpNode::MutationTwoTrees {
                parent,
                r1,
                r2,
                ms,
                product,
            } => {
                let p = local.get(&node_cache_key(parent)).ok_or_else(|| {
                    SlimError::InvalidInput("missing parent semantics during GSGP DAG eval".into())
                })?;
                let mut out = Vec::with_capacity(n_rows);
                eval_and_two_tree_only(
                    p,
                    GsgpTreeSource::Expr(r1),
                    GsgpTreeSource::Expr(r2),
                    *ms,
                    *product,
                    x,
                    clamped,
                    &mut state.scratch,
                    &mut out,
                )?;
                out
            }
            GsgpNode::MutationOneTree {
                parent,
                r1,
                ms,
                product,
            } => {
                let p = local.get(&node_cache_key(parent)).ok_or_else(|| {
                    SlimError::InvalidInput("missing parent semantics during GSGP DAG eval".into())
                })?;
                let mut out = Vec::with_capacity(n_rows);
                eval_and_one_tree_only(
                    p,
                    GsgpTreeSource::Expr(r1),
                    *ms,
                    *product,
                    x,
                    clamped,
                    &mut state.scratch,
                    &mut out,
                )?;
                out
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
    ctx: &EvolutionContext<'_>,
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

fn select_elites_and_test(
    ctx: &EvolutionContext<'_>,
    population: &mut [GsgpTree],
    fits: &[f64],
    elite_test_state: &mut EliteTestState,
) -> Result<(Vec<GsgpTree>, GsgpTree)> {
    let (elite_indices, best_idx) =
        get_best_indices(fits, ctx.effective_n_elites, ctx.config.minimization);
    if ctx.needs_per_gen_test {
        evaluate_elite_on_test(ctx, &mut population[best_idx], elite_test_state)?;
    }
    let elites: Vec<GsgpTree> = elite_indices
        .into_iter()
        .map(|idx| population[idx].clone())
        .collect();
    let elite = population[best_idx].clone();
    Ok((elites, elite))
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

struct GenMetrics {
    generation: usize,
    timing: f64,
    pop_nodes: usize,
}

fn log_and_report(
    ctx: &EvolutionContext<'_>,
    writer: Option<&mut GenerationLogWriter>,
    metrics: GenMetrics,
    population: &[GsgpTree],
    fits: &[f64],
    elite: &GsgpTree,
) -> Result<()> {
    if ctx.log_path.is_none() && !ctx.config.verbose {
        return Ok(());
    }
    let report_cfg = ReportConfig {
        log_path: ctx.log_path,
        log_level: ctx.config.log_level,
        verbose: ctx.config.verbose,
        seed: ctx.config.seed,
        run_info: &ctx.run_info,
    };
    let report = GenerationReport {
        generation: metrics.generation,
        timing: metrics.timing,
        elite_fit: elite.fitness.unwrap_or(f64::NAN),
        elite_test_fit: elite.test_fitness,
        elite_nodes: elite.nodes,
        pop_nodes: metrics.pop_nodes,
    };
    report_generation(
        &report_cfg,
        writer,
        report,
        fits,
        |_all_nodes| compute_semantic_diversity(population, ctx.pool),
        || population.iter().map(|ind| ind.nodes).collect(),
    )
}

fn sum_population_nodes(population: &[GsgpTree]) -> usize {
    population
        .iter()
        .fold(0usize, |acc, ind| acc.saturating_add(ind.nodes))
}

#[allow(clippy::too_many_arguments)]
fn build_gsgp_generation_stats(
    generation: usize,
    nominal_slots: usize,
    copies: usize,
    plan_counts: GsgpPlanCounts,
    ctx: &EvolutionContext<'_>,
    elite: &GsgpTree,
    pop_nodes: usize,
    caches: &RandomTreeCaches,
    elapsed_secs: f64,
) -> GenerationStats {
    let min_entry_bytes = ctx.cache_min_entry_bytes();
    let two_trees = matches!(
        ctx.config.mutator,
        GsgpMutator::StandardTwoTrees | GsgpMutator::ProductTwoTrees
    );
    let cache_saturated = if two_trees {
        caches.logistic.is_saturated(min_entry_bytes)
    } else if ctx.config.p_xo > 0.0 {
        caches.logistic.is_saturated(min_entry_bytes) || caches.raw.is_saturated(min_entry_bytes)
    } else {
        caches.raw.is_saturated(min_entry_bytes)
    };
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
        cache_entries: caches.logistic.len().saturating_add(caches.raw.len()),
        cache_bytes: caches.logistic.bytes().saturating_add(caches.raw.bytes()),
        cache_saturated,
        elapsed_secs,
    }
}

#[allow(clippy::too_many_arguments)]
fn gsgp_inner<F>(
    x_train: &Matrix,
    y_train: &[f64],
    validation_data: Option<(&Matrix, &[f64])>,
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GsgpConfig,
    record_test: bool,
    collect_stats: bool,
    mut observer: F,
) -> Result<(GsgpTree, RunStats)>
where
    F: FnMut(GsgpGenerationSnapshot<'_>, &GenerationStats) -> ControlFlow<()>,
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
            "validation-based early stopping in GSGP requires reconstruct = true".into(),
        ));
    }
    let (eff_x_train, eff_y_train, val_pair) = training_split.parts();
    if config.precision == crate::types::Precision::F32 {
        return super::f32_engine::gsgp_f32_inner(
            eff_x_train,
            eff_y_train,
            val_pair,
            x_test,
            y_test,
            config,
            record_test,
            collect_stats,
            observer,
        );
    }

    let pool = cached_thread_pool(config.n_jobs)?;
    let ctx = EvolutionContext::new(
        eff_x_train,
        eff_y_train,
        x_test,
        y_test,
        config,
        pool.as_deref(),
        record_test,
    );
    let val_metric = val_pair.map(|(_, yv)| PreparedMetric::prepare(&config.fitness_function, yv));
    let mut es_state = EarlyStoppingState::new(
        &config.early_stopping,
        config.minimization,
        val_pair.is_some(),
    );

    let mut log_writer = match ctx.log_path {
        Some(path) => GenerationLogWriter::open(path, config.log_level)?,
        None => None,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut caches = RandomTreeCaches::new();
    let mut scratch_pool = ScratchPool::<GsgpWorkerScratch>::new();
    let n_offspring_max = config.pop_size.saturating_sub(ctx.effective_n_elites);
    let n_test_eager = ctx.eager_x_test().map_or(0, Matrix::n_rows);
    let mut buf_pool = BufferPool::new(
        eff_x_train.n_rows(),
        n_test_eager,
        n_offspring_max.saturating_add(16),
        if n_test_eager > 0 {
            n_offspring_max.saturating_add(16)
        } else {
            0
        },
    );
    let mut elite_test_state = EliteTestState::new();
    let mut elite_val_state = EliteTestState::new();
    let mut best_val_elite: Option<GsgpTree> = None;
    let needs_pop_nodes = ctx.log_path.is_some() || ctx.record_test || collect_stats;
    let mut run_stats = RunStats::default();
    let empty_stats = GenerationStats::default();

    let gen0_start = Instant::now();
    let (mut population, mut fits, gen0_unique) =
        initialize_population(&ctx, &mut scratch_pool, &mut rng)?;
    let gen0_timing = gen0_start.elapsed().as_secs_f64();

    let (mut elites, mut elite, gen0_should_stop) = if let (Some((x_val, y_val)), Some(vm)) =
        (val_pair, val_metric.as_ref())
    {
        let (elite_indices, best_idx) =
            get_best_indices(&fits, ctx.effective_n_elites, config.minimization);
        let gen0_best = &population[best_idx];
        let root = gen0_best.structure.as_ref().ok_or_else(|| {
            SlimError::InvalidConfig(
                "validation-based early stopping in GSGP requires reconstruct = true".into(),
            )
        })?;
        let val_sem = eval_dag_cached(root, x_val, &mut elite_val_state, config.clamp_semantics)?;
        let val_fit = vm.evaluate(y_val, &val_sem);
        let (_, should_stop) = es_state.record_generation(0, val_fit);
        let mut cand = gen0_best.clone();
        if ctx.needs_per_gen_test {
            evaluate_elite_on_test(&ctx, &mut cand, &mut elite_test_state)?;
        }
        best_val_elite = Some(cand.clone());
        let elites_vec = elite_indices
            .into_iter()
            .map(|idx| population[idx].clone())
            .collect();
        (elites_vec, cand, should_stop)
    } else {
        let (elites_vec, gen0_elite) =
            select_elites_and_test(&ctx, &mut population, &fits, &mut elite_test_state)?;
        let (_, should_stop) =
            es_state.record_generation(0, gen0_elite.fitness.unwrap_or(f64::NAN));
        (elites_vec, gen0_elite, should_stop)
    };

    let gen0_pop_nodes = if needs_pop_nodes {
        sum_population_nodes(&population)
    } else {
        0
    };
    {
        let reported_elite = best_val_elite.as_ref().unwrap_or(&elite);
        log_and_report(
            &ctx,
            log_writer.as_mut(),
            GenMetrics {
                generation: 0,
                timing: gen0_timing,
                pop_nodes: gen0_pop_nodes,
            },
            &population,
            &fits,
            reported_elite,
        )?;
        let gen0_stats = if collect_stats {
            let stats = build_gsgp_generation_stats(
                0,
                config.pop_size,
                0,
                GsgpPlanCounts {
                    evaluations: gen0_unique,
                    cache_hits: 0,
                    duplicate_candidates: config.pop_size.saturating_sub(gen0_unique),
                },
                &ctx,
                reported_elite,
                gen0_pop_nodes,
                &caches,
                gen0_timing,
            );
            run_stats.generations.push(stats.clone());
            Some(stats)
        } else {
            None
        };
        let mut flow = ControlFlow::Continue(());
        if ctx.record_test || collect_stats {
            flow = observer(
                GsgpGenerationSnapshot {
                    generation: 0,
                    elite: reported_elite,
                    elite_test_fitness: reported_elite.test_fitness,
                    elite_test_predictions: ctx
                        .test_pair
                        .and_then(|_| reported_elite.test_semantics.as_deref().map(Vec::as_slice)),
                    pop_nodes: gen0_pop_nodes,
                    pop_size: population.len(),
                    elapsed_secs: gen0_timing,
                },
                gen0_stats.as_ref().unwrap_or(&empty_stats),
            );
        }

        let mut elite_opt = Some(elite);
        if !gen0_should_stop && flow.is_continue() {
            for generation in 1..=config.n_iter {
                let gen_start = Instant::now();
                let copies = elites.len().min(config.pop_size);
                // Release prior non-elite reference before breeding so its buffer can be recycled
                // or updated in place when `!elitism`.
                elite_opt = None;
                let plan_counts;
                (population, fits, plan_counts) = breed_and_evaluate_generation(
                    &ctx,
                    population,
                    &fits,
                    elites,
                    &mut caches,
                    &mut scratch_pool,
                    &mut buf_pool,
                    &mut rng,
                    collect_stats,
                )?;
                let timing = gen_start.elapsed().as_secs_f64();

                let should_stop = if let (Some((x_val, y_val)), Some(vm)) =
                    (val_pair, val_metric.as_ref())
                {
                    let (elite_indices, best_idx) =
                        get_best_indices(&fits, ctx.effective_n_elites, config.minimization);
                    elites = elite_indices
                        .into_iter()
                        .map(|idx| population[idx].clone())
                        .collect();
                    let gen_best = &population[best_idx];
                    let root = gen_best.structure.as_ref().ok_or_else(|| {
                        SlimError::InvalidConfig(
                            "validation-based early stopping in GSGP requires reconstruct = true"
                                .into(),
                        )
                    })?;
                    let val_sem =
                        eval_dag_cached(root, x_val, &mut elite_val_state, config.clamp_semantics)?;
                    let val_fit = vm.evaluate(y_val, &val_sem);
                    let (is_new_best, stop) = es_state.record_generation(generation, val_fit);
                    if is_new_best {
                        let mut cand = gen_best.clone();
                        if ctx.needs_per_gen_test {
                            evaluate_elite_on_test(&ctx, &mut cand, &mut elite_test_state)?;
                        }
                        best_val_elite = Some(cand);
                    }
                    stop
                } else {
                    let (next_elites, next_elite) = select_elites_and_test(
                        &ctx,
                        &mut population,
                        &fits,
                        &mut elite_test_state,
                    )?;
                    elites = next_elites;
                    let fit = next_elite.fitness.unwrap_or(f64::NAN);
                    elite_opt = Some(next_elite);
                    let (_, stop) = es_state.record_generation(generation, fit);
                    stop
                };

                let pop_nodes = if needs_pop_nodes {
                    sum_population_nodes(&population)
                } else {
                    0
                };
                let reported_elite = best_val_elite
                    .as_ref()
                    .or(elite_opt.as_ref())
                    .expect("either best_val_elite or generation elite is populated");
                log_and_report(
                    &ctx,
                    log_writer.as_mut(),
                    GenMetrics {
                        generation,
                        timing,
                        pop_nodes,
                    },
                    &population,
                    &fits,
                    reported_elite,
                )?;
                let gen_stats = if collect_stats {
                    let nominal_slots = config.pop_size.saturating_sub(copies);
                    let stats = build_gsgp_generation_stats(
                        generation,
                        nominal_slots,
                        copies,
                        plan_counts,
                        &ctx,
                        reported_elite,
                        pop_nodes,
                        &caches,
                        timing,
                    );
                    run_stats.generations.push(stats.clone());
                    Some(stats)
                } else {
                    None
                };
                let mut obs_break = false;
                if ctx.record_test || collect_stats {
                    let step = observer(
                        GsgpGenerationSnapshot {
                            generation,
                            elite: reported_elite,
                            elite_test_fitness: reported_elite.test_fitness,
                            elite_test_predictions: ctx.test_pair.and_then(|_| {
                                reported_elite.test_semantics.as_deref().map(Vec::as_slice)
                            }),
                            pop_nodes,
                            pop_size: population.len(),
                            elapsed_secs: timing,
                        },
                        gen_stats.as_ref().unwrap_or(&empty_stats),
                    );
                    obs_break = step.is_break();
                }
                if should_stop || obs_break {
                    break;
                }
            }
        }
        elite = elite_opt.unwrap_or_else(|| {
            let (_, best_idx) = get_best_indices(&fits, 0, config.minimization);
            population[best_idx].clone()
        });
    }

    let mut final_elite = best_val_elite.unwrap_or(elite);
    evaluate_elite_on_test(&ctx, &mut final_elite, &mut elite_test_state)?;
    final_elite.n_features = Some(eff_x_train.n_cols());

    if let Some(writer) = log_writer.as_mut() {
        writer.flush()?;
    }

    let summary = settings_summary(config, ctx.effective_n_elites, ctx.test_pair.is_some());
    write_settings_if_logged(
        ctx.log_path,
        config.log_level,
        &ctx.run_info.run_id,
        &summary,
    )?;
    es_state.apply_to_run_stats(&mut run_stats);
    Ok((final_elite, run_stats))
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
        x_train,
        y_train,
        None,
        x_test,
        y_test,
        config,
        false,
        false,
        |_, _| ControlFlow::Continue(()),
    )
    .map(|(elite, _)| elite)
}

/// Executes Standard GSGP and invokes `observer` sequentially after each generation `0..=n_iter`.
///
/// Produces bit-identical evolution and final elite to [`gsgp`], including across `n_jobs = 1`
/// and `n_jobs > 1`. When test evaluation is active (`config.test_elite && x_test.is_some() &&
/// y_test.is_some()`), populates [`GsgpGenerationSnapshot::elite_test_fitness`] and
/// [`GsgpGenerationSnapshot::elite_test_predictions`] in both `reconstruct = true` and
/// `reconstruct = false` modes.
///
/// # Errors
///
/// Returns [`crate::SlimError::ShapeMismatch`] or [`crate::SlimError::InvalidInput`] if dataset
/// shapes or values are invalid, [`crate::SlimError::InvalidConfig`] if `config` fails
/// [`GsgpConfig::validate`], or [`crate::SlimError::Io`] / [`crate::SlimError::Serialization`] if
/// logging fails.
pub fn gsgp_with_observer<F>(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GsgpConfig,
    mut observer: F,
) -> Result<GsgpTree>
where
    F: FnMut(GsgpGenerationSnapshot<'_>),
{
    gsgp_inner(
        x_train,
        y_train,
        None,
        x_test,
        y_test,
        config,
        true,
        false,
        |snap, _| {
            observer(snap);
            ControlFlow::Continue(())
        },
    )
    .map(|(elite, _)| elite)
}

/// Executes Standard GSGP and returns `(elite, RunStats)` covering all completed generations.
pub fn gsgp_with_stats(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GsgpConfig,
) -> Result<(GsgpTree, RunStats)> {
    gsgp_inner(
        x_train,
        y_train,
        None,
        x_test,
        y_test,
        config,
        false,
        true,
        |_, _| ControlFlow::Continue(()),
    )
}

/// Executes Standard GSGP, invoking `observer` with both snapshot and [`GenerationStats`]
/// after each generation `0..=n_iter` until completion or `ControlFlow::Break(())`.
pub fn gsgp_with_observer_and_stats<F>(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GsgpConfig,
    observer: F,
) -> Result<(GsgpTree, RunStats)>
where
    F: FnMut(GsgpGenerationSnapshot<'_>, &GenerationStats) -> ControlFlow<()>,
{
    gsgp_inner(
        x_train, y_train, None, x_test, y_test, config, true, true, observer,
    )
}

/// Executes Standard GSGP with an optional pre-split validation set, invoking `observer` with
/// both snapshot and [`GenerationStats`] after each generation until completion, early stopping,
/// or `ControlFlow::Break(())`.
pub fn gsgp_with_validation_and_observer_and_stats<F>(
    x_train: &Matrix,
    y_train: &[f64],
    validation_data: Option<(&Matrix, &[f64])>,
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GsgpConfig,
    observer: F,
) -> Result<(GsgpTree, RunStats)>
where
    F: FnMut(GsgpGenerationSnapshot<'_>, &GenerationStats) -> ControlFlow<()>,
{
    gsgp_inner(
        x_train,
        y_train,
        validation_data,
        x_test,
        y_test,
        config,
        true,
        true,
        observer,
    )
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
            "slim_gsgp_engine_{label}_{}_{}",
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
        let ctx = EvolutionContext::new(&x_hi, &y_hi, None, None, &hi_cfg, pool.as_deref(), false);
        let mut scratch = ScratchPool::<GsgpWorkerScratch>::new();
        let mut rng = ChaCha8Rng::seed_from_u64(hi_cfg.seed);
        let (pop, _, _) = initialize_population(&ctx, &mut scratch, &mut rng).unwrap();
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
}
