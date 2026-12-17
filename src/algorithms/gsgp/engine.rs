use super::config::{settings_summary, GsgpConfig, GsgpMutator, ALGO_NAME};
use super::operators::{
    apply_crossover_and_eval, apply_one_tree_and_eval, apply_one_tree_mutation,
    apply_two_tree_and_eval, apply_two_tree_mutation, crossover_size,
    geometric_crossover_semantics, one_tree_mutation_size, two_tree_mutation_size,
};
use super::tree::{GsgpNode, GsgpStructure, GsgpTree};
use crate::algorithms::common::{
    active_log_path, effective_elites, report_generation, resolve_test_pair,
    write_settings_if_logged, BoundedExprCache, FxHasher, GenerationReport, ReportConfig,
    ScratchPool,
};
use crate::diversity::gsgp_pop_div_from_vectors_with_pool;
use crate::fitness::PreparedMetric;
use crate::logger::{GenerationLogWriter, RunInfo};
use crate::selection::{get_best_indices, select_distinct_parents, tournament_select_index};
use crate::tree::{create_grow_random_tree, initialize_trees, EvalScratch, ExprNode, TreeSpec};
use crate::types::{Matrix, Result, CLAMP_MAX, CLAMP_MIN};
use crate::utils::{cached_thread_pool, new_run_id, sample_uniform};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const RANDOM_CACHE_MAX_ENTRIES: usize = 4_096;

type FxBuildHasher = BuildHasherDefault<FxHasher>;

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

struct EvolutionContext<'a> {
    x_train: &'a Matrix,
    y_train: &'a [f64],
    test_pair: Option<(&'a Matrix, &'a [f64])>,
    train_metric: PreparedMetric<'a>,
    test_metric: Option<PreparedMetric<'a>>,
    log_path: Option<&'a Path>,
    needs_per_gen_test: bool,
    eager_test: bool,
    spec: TreeSpec<'a>,
    config: &'a GsgpConfig,
    effective_n_elites: usize,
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
    ) -> Self {
        let test_pair = resolve_test_pair(config.test_elite, x_test, y_test);
        let log_path = active_log_path(config.log_path.as_deref(), config.log_level);
        let needs_per_gen_test = test_pair.is_some() && (config.verbose || log_path.is_some());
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
            needs_per_gen_test,
            eager_test,
            spec: TreeSpec {
                functions: &config.tree_functions,
                n_features: x_train.n_cols(),
                constants: &config.tree_constants,
                prob_const: config.prob_const,
            },
            config,
            effective_n_elites,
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
        store_bytes: Option<usize>,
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

struct GsgpWorkerScratch {
    eval: EvalScratch,
    train_r1: Vec<f64>,
    train_r2: Vec<f64>,
    test_r1: Vec<f64>,
    test_r2: Vec<f64>,
}

impl GsgpWorkerScratch {
    fn new(n_train: usize, n_test_eager: usize) -> Self {
        Self {
            eval: EvalScratch::new(),
            train_r1: Vec::with_capacity(n_train),
            train_r2: Vec::with_capacity(n_train),
            test_r1: Vec::with_capacity(n_test_eager),
            test_r2: Vec::with_capacity(n_test_eager),
        }
    }
}

struct RandomBufs<'a> {
    train: &'a mut Vec<f64>,
    test: &'a mut Vec<f64>,
}

enum ResolvedSem<'a> {
    Cached(CachedSem),
    Scratch {
        train: &'a [f64],
        test: Option<&'a [f64]>,
    },
}

impl<'a> ResolvedSem<'a> {
    #[inline]
    fn train(&self) -> &[f64] {
        match self {
            Self::Cached(sem) => &sem.train,
            Self::Scratch { train, .. } => train,
        }
    }

    #[inline]
    fn test(&self) -> &[f64] {
        match self {
            Self::Cached(sem) => sem.test.as_deref().expect("eager test semantics cached"),
            Self::Scratch { test, .. } => test.expect("eager test semantics evaluated"),
        }
    }
}

struct NewCacheEntry {
    expr: ExprNode,
    sem: CachedSem,
    bytes: usize,
}

enum PendingCache {
    Logistic1(Option<NewCacheEntry>),
    Logistic2(Option<NewCacheEntry>, Option<NewCacheEntry>),
    Raw1(Option<NewCacheEntry>),
}

struct EvaluatedRandom<'a> {
    sem: ResolvedSem<'a>,
    expr: Option<ExprNode>,
    new_cache: Option<NewCacheEntry>,
    nodes: usize,
    depth: usize,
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
    }
}

fn initialize_population<R: Rng>(
    ctx: &EvolutionContext<'_>,
    scratch_pool: &mut ScratchPool<GsgpWorkerScratch>,
    rng: &mut R,
) -> Result<(Vec<GsgpTree>, Vec<f64>)> {
    let base_trees = initialize_trees(
        ctx.config.initializer,
        ctx.config.pop_size,
        ctx.config.init_depth,
        &ctx.spec,
        rng,
    );

    let n_train = ctx.x_train.n_rows();
    let n_features = ctx.x_train.n_cols();
    let eval_x_test = ctx.eager_x_test();
    let n_test_eager = eval_x_test.map_or(0, Matrix::n_rows);
    let reconstruct = ctx.config.reconstruct;

    let evaluated = scratch_pool.try_map(
        base_trees,
        ctx.pool,
        || GsgpWorkerScratch::new(n_train, n_test_eager),
        |scratch, expr| -> Result<(GsgpTree, f64)> {
            let train_semantics = expr.eval_with_scratch(ctx.x_train, &mut scratch.eval)?;
            let test_semantics = match eval_x_test {
                Some(xt) => Some(Arc::new(expr.eval_with_scratch(xt, &mut scratch.eval)?)),
                None => None,
            };
            let fit = ctx.train_metric.evaluate(ctx.y_train, &train_semantics);
            let (depth, nodes) = expr.depth_and_node_count();
            let structure = reconstruct.then(|| Arc::new(GsgpNode::Base(expr)));
            let tree = build_offspring_tree(
                structure,
                train_semantics,
                test_semantics,
                (nodes, depth),
                fit,
                n_features,
            );
            Ok((tree, fit))
        },
    )?;

    let mut population = Vec::with_capacity(evaluated.len());
    let mut fits = Vec::with_capacity(evaluated.len());
    for (tree, fit) in evaluated {
        population.push(tree);
        fits.push(fit);
    }
    Ok((population, fits))
}

fn plan_random_tree<R: Rng>(
    ctx: &EvolutionContext<'_>,
    cache: &BoundedExprCache<CachedSem>,
    rng: &mut R,
) -> RandomPlan {
    let expr = create_grow_random_tree(ctx.config.init_depth, &ctx.spec, true, rng);
    let (depth, nodes) = expr.depth_and_node_count();
    if let Some(sem) = cache.get(&expr) {
        RandomPlan::Cached {
            sem: sem.clone(),
            expr: ctx.config.reconstruct.then_some(expr),
            nodes,
            depth,
        }
    } else {
        let entry_bytes = ctx.cache_entry_bytes(&expr);
        RandomPlan::Miss {
            expr,
            nodes,
            depth,
            store_bytes: cache.has_room(entry_bytes).then_some(entry_bytes),
        }
    }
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

fn eval_random_plan<'a>(
    ctx: &EvolutionContext<'_>,
    plan: RandomPlan,
    logistic: bool,
    eval_scratch: &mut EvalScratch,
    bufs: RandomBufs<'a>,
) -> Result<EvaluatedRandom<'a>> {
    let reconstruct = ctx.config.reconstruct;
    let eval_x_test = ctx.eager_x_test();

    match plan {
        RandomPlan::Cached {
            sem,
            expr,
            nodes,
            depth,
        } => Ok(EvaluatedRandom {
            sem: ResolvedSem::Cached(sem),
            expr,
            new_cache: None,
            nodes,
            depth,
        }),
        RandomPlan::Miss {
            expr,
            nodes,
            depth,
            store_bytes: Some(bytes),
        } => {
            let mut train_vec = Vec::with_capacity(ctx.x_train.n_rows());
            eval_expr_with_mode(&expr, ctx.x_train, logistic, eval_scratch, &mut train_vec)?;
            let test_vec = match eval_x_test {
                Some(xt) => {
                    let mut tv = Vec::with_capacity(xt.n_rows());
                    eval_expr_with_mode(&expr, xt, logistic, eval_scratch, &mut tv)?;
                    Some(Arc::new(tv))
                }
                None => None,
            };
            let sem = CachedSem {
                train: Arc::new(train_vec),
                test: test_vec,
            };
            let (kept_expr, cache_expr) = if reconstruct {
                (Some(expr.clone()), expr)
            } else {
                (None, expr)
            };
            Ok(EvaluatedRandom {
                sem: ResolvedSem::Cached(sem.clone()),
                expr: kept_expr,
                new_cache: Some(NewCacheEntry {
                    expr: cache_expr,
                    sem,
                    bytes,
                }),
                nodes,
                depth,
            })
        }
        RandomPlan::Miss {
            expr,
            nodes,
            depth,
            store_bytes: None,
        } => {
            eval_expr_with_mode(&expr, ctx.x_train, logistic, eval_scratch, bufs.train)?;
            let test = match eval_x_test {
                Some(xt) => {
                    eval_expr_with_mode(&expr, xt, logistic, eval_scratch, bufs.test)?;
                    Some(bufs.test.as_slice())
                }
                None => None,
            };
            Ok(EvaluatedRandom {
                sem: ResolvedSem::Scratch {
                    train: bufs.train.as_slice(),
                    test,
                },
                expr: reconstruct.then_some(expr),
                new_cache: None,
                nodes,
                depth,
            })
        }
    }
}

fn exec_crossover(
    ctx: &EvolutionContext<'_>,
    population: &[GsgpTree],
    scratch: &mut GsgpWorkerScratch,
    p1_idx: usize,
    p2_idx: usize,
    r: RandomPlan,
) -> Result<(GsgpTree, f64, PendingCache)> {
    let p1 = &population[p1_idx];
    let p2 = &population[p2_idx];
    let r_eval = eval_random_plan(
        ctx,
        r,
        true,
        &mut scratch.eval,
        RandomBufs {
            train: &mut scratch.train_r1,
            test: &mut scratch.test_r1,
        },
    )?;
    let (train_semantics, fit) = apply_crossover_and_eval(
        &p1.train_semantics,
        &p2.train_semantics,
        r_eval.sem.train(),
        ctx.y_train,
        &ctx.train_metric,
    );
    let test_semantics = ctx.eager_test.then(|| {
        Arc::new(geometric_crossover_semantics(
            parent_test_semantics(p1),
            parent_test_semantics(p2),
            r_eval.sem.test(),
        ))
    });
    let size = crossover_size(
        p1.nodes,
        p1.depth,
        p2.nodes,
        p2.depth,
        r_eval.nodes,
        r_eval.depth,
    );
    let structure = ctx.config.reconstruct.then(|| {
        Arc::new(GsgpNode::Crossover {
            parent1: parent_structure(p1),
            parent2: parent_structure(p2),
            random_tree: r_eval.expr.expect("reconstruct random_tree"),
        })
    });
    let tree = build_offspring_tree(
        structure,
        train_semantics,
        test_semantics,
        size,
        fit,
        ctx.x_train.n_cols(),
    );
    Ok((tree, fit, PendingCache::Logistic1(r_eval.new_cache)))
}

struct TwoTreeArgs {
    parent_idx: usize,
    r1: RandomPlan,
    r2: RandomPlan,
    ms: f64,
    product: bool,
}

fn exec_two_tree_mutation(
    ctx: &EvolutionContext<'_>,
    population: &[GsgpTree],
    scratch: &mut GsgpWorkerScratch,
    args: TwoTreeArgs,
) -> Result<(GsgpTree, f64, PendingCache)> {
    let parent = &population[args.parent_idx];
    let s1 = eval_random_plan(
        ctx,
        args.r1,
        true,
        &mut scratch.eval,
        RandomBufs {
            train: &mut scratch.train_r1,
            test: &mut scratch.test_r1,
        },
    )?;
    let s2 = eval_random_plan(
        ctx,
        args.r2,
        true,
        &mut scratch.eval,
        RandomBufs {
            train: &mut scratch.train_r2,
            test: &mut scratch.test_r2,
        },
    )?;
    let (train_semantics, fit) = apply_two_tree_and_eval(
        &parent.train_semantics,
        s1.sem.train(),
        s2.sem.train(),
        args.ms,
        args.product,
        ctx.y_train,
        &ctx.train_metric,
    );
    let test_semantics = ctx.eager_test.then(|| {
        Arc::new(apply_two_tree_mutation(
            parent_test_semantics(parent),
            s1.sem.test(),
            s2.sem.test(),
            args.ms,
            args.product,
        ))
    });
    let size = two_tree_mutation_size(
        parent.nodes,
        parent.depth,
        s1.nodes,
        s1.depth,
        s2.nodes,
        s2.depth,
        args.product,
    );
    let structure = ctx.config.reconstruct.then(|| {
        Arc::new(GsgpNode::MutationTwoTrees {
            parent: parent_structure(parent),
            r1: s1.expr.expect("reconstruct r1"),
            r2: s2.expr.expect("reconstruct r2"),
            ms: args.ms,
            product: args.product,
        })
    });
    let tree = build_offspring_tree(
        structure,
        train_semantics,
        test_semantics,
        size,
        fit,
        ctx.x_train.n_cols(),
    );
    Ok((tree, fit, PendingCache::Logistic2(s1.new_cache, s2.new_cache)))
}

fn exec_one_tree_mutation(
    ctx: &EvolutionContext<'_>,
    population: &[GsgpTree],
    scratch: &mut GsgpWorkerScratch,
    parent_idx: usize,
    r1: RandomPlan,
    ms: f64,
    product: bool,
) -> Result<(GsgpTree, f64, PendingCache)> {
    let parent = &population[parent_idx];
    let s1 = eval_random_plan(
        ctx,
        r1,
        false,
        &mut scratch.eval,
        RandomBufs {
            train: &mut scratch.train_r1,
            test: &mut scratch.test_r1,
        },
    )?;
    let (train_semantics, fit) = apply_one_tree_and_eval(
        &parent.train_semantics,
        s1.sem.train(),
        ms,
        product,
        ctx.y_train,
        &ctx.train_metric,
    );
    let test_semantics = ctx.eager_test.then(|| {
        Arc::new(apply_one_tree_mutation(
            parent_test_semantics(parent),
            s1.sem.test(),
            ms,
            product,
        ))
    });
    let size = one_tree_mutation_size(parent.nodes, parent.depth, s1.nodes, s1.depth, product);
    let structure = ctx.config.reconstruct.then(|| {
        Arc::new(GsgpNode::MutationOneTree {
            parent: parent_structure(parent),
            r1: s1.expr.expect("reconstruct r1"),
            ms,
            product,
        })
    });
    let tree = build_offspring_tree(
        structure,
        train_semantics,
        test_semantics,
        size,
        fit,
        ctx.x_train.n_cols(),
    );
    Ok((tree, fit, PendingCache::Raw1(s1.new_cache)))
}

fn execute_offspring_plan(
    ctx: &EvolutionContext<'_>,
    population: &[GsgpTree],
    scratch: &mut GsgpWorkerScratch,
    plan: OffspringPlan,
) -> Result<(GsgpTree, f64, PendingCache)> {
    match plan {
        OffspringPlan::Crossover { p1_idx, p2_idx, r } => {
            exec_crossover(ctx, population, scratch, p1_idx, p2_idx, r)
        }
        OffspringPlan::MutationTwoTrees {
            parent_idx,
            r1,
            r2,
            ms,
            product,
        } => exec_two_tree_mutation(
            ctx,
            population,
            scratch,
            TwoTreeArgs {
                parent_idx,
                r1,
                r2,
                ms,
                product,
            },
        ),
        OffspringPlan::MutationOneTree {
            parent_idx,
            r1,
            ms,
            product,
        } => exec_one_tree_mutation(ctx, population, scratch, parent_idx, r1, ms, product),
    }
}

fn insert_pending_cache(caches: &mut RandomTreeCaches, pending: PendingCache) {
    match pending {
        PendingCache::Logistic1(Some(entry)) => {
            caches
                .logistic
                .insert_owned(entry.expr, entry.sem, entry.bytes);
        }
        PendingCache::Logistic2(e1, e2) => {
            if let Some(entry) = e1 {
                caches
                    .logistic
                    .insert_owned(entry.expr, entry.sem, entry.bytes);
            }
            if let Some(entry) = e2 {
                caches
                    .logistic
                    .insert_owned(entry.expr, entry.sem, entry.bytes);
            }
        }
        PendingCache::Raw1(Some(entry)) => {
            caches.raw.insert_owned(entry.expr, entry.sem, entry.bytes);
        }
        PendingCache::Logistic1(None) | PendingCache::Raw1(None) => {}
    }
}

fn breed_and_evaluate_generation<R: Rng>(
    ctx: &EvolutionContext<'_>,
    population: &[GsgpTree],
    fits: &[f64],
    elites: Vec<GsgpTree>,
    caches: &mut RandomTreeCaches,
    scratch_pool: &mut ScratchPool<GsgpWorkerScratch>,
    rng: &mut R,
) -> Result<(Vec<GsgpTree>, Vec<f64>)> {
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
        return Ok((next_pop, next_fits));
    }

    // Phase 1: deterministic sequential planning in exact original RNG order.
    let plans = plan_offspring_generation(ctx, fits, n_offspring, caches, rng);

    // Phase 2: single fused parallel/sequential pass evaluating misses, semantics, and fitness.
    let n_train = ctx.x_train.n_rows();
    let n_test_eager = ctx.eager_x_test().map_or(0, Matrix::n_rows);
    let evaluated = scratch_pool.try_map(
        plans,
        ctx.pool,
        || GsgpWorkerScratch::new(n_train, n_test_eager),
        |scratch, plan| execute_offspring_plan(ctx, population, scratch, plan),
    )?;

    // Phase 3: deterministic sequential cache updates and collection.
    for (tree, fit, pending) in evaluated {
        insert_pending_cache(caches, pending);
        next_fits.push(fit);
        next_pop.push(tree);
    }

    Ok((next_pop, next_fits))
}

fn evaluate_elite_on_test(
    ctx: &EvolutionContext<'_>,
    elite: &mut GsgpTree,
    scratch: &mut EvalScratch,
) -> Result<()> {
    let Some((xt, yt)) = ctx.test_pair else {
        return Ok(());
    };
    if elite.test_fitness.is_some() {
        return Ok(());
    }
    let metric = ctx.test_metric.as_ref().expect("prepared test metric");
    if ctx.eager_test {
        let sem = elite
            .test_semantics
            .as_deref()
            .expect("eager test semantics present");
        elite.test_fitness = Some(metric.evaluate(yt, sem));
    } else {
        let test_sem = elite.predict_with_scratch(xt, scratch)?;
        elite.test_fitness = Some(metric.evaluate(yt, &test_sem));
        elite.test_semantics = Some(Arc::new(test_sem));
    }
    Ok(())
}

fn select_elites_and_test(
    ctx: &EvolutionContext<'_>,
    population: &mut [GsgpTree],
    fits: &[f64],
    elite_scratch: &mut EvalScratch,
) -> Result<(Vec<GsgpTree>, GsgpTree)> {
    let (elite_indices, best_idx) =
        get_best_indices(fits, ctx.effective_n_elites, ctx.config.minimization);
    if ctx.needs_per_gen_test {
        evaluate_elite_on_test(ctx, &mut population[best_idx], elite_scratch)?;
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
fn compute_semantic_diversity(
    population: &[GsgpTree],
    pool: Option<&rayon::ThreadPool>,
) -> f64 {
    let mut clamped_store: Vec<Vec<f64>> = Vec::new();
    let mut seen: HashMap<*const f64, Option<usize>, FxBuildHasher> =
        HashMap::with_capacity_and_hasher(population.len(), FxBuildHasher::default());
    let mut slots: Vec<Option<usize>> = Vec::with_capacity(population.len());

    for ind in population {
        let slice = ind.train_semantics.as_slice();
        let slot = *seen.entry(slice.as_ptr()).or_insert_with(|| {
            if slice.iter().all(|v| (CLAMP_MIN..=CLAMP_MAX).contains(v)) {
                None
            } else {
                let idx = clamped_store.len();
                clamped_store.push(slice.iter().map(|&v| v.clamp(CLAMP_MIN, CLAMP_MAX)).collect());
                Some(idx)
            }
        });
        slots.push(slot);
    }

    let sem_slices: Vec<&[f64]> = population
        .iter()
        .zip(&slots)
        .map(|(ind, slot)| match *slot {
            Some(idx) => clamped_store[idx].as_slice(),
            None => ind.train_semantics.as_slice(),
        })
        .collect();
    gsgp_pop_div_from_vectors_with_pool(&sem_slices, pool)
}

fn log_and_report(
    ctx: &EvolutionContext<'_>,
    writer: Option<&mut GenerationLogWriter>,
    generation: usize,
    timing: f64,
    population: &[GsgpTree],
    fits: &[f64],
    elite: &GsgpTree,
) -> Result<()> {
    if ctx.log_path.is_none() && !ctx.config.verbose {
        return Ok(());
    }
    let pop_nodes = if ctx.log_path.is_some() {
        population
            .iter()
            .fold(0usize, |acc, ind| acc.saturating_add(ind.nodes))
    } else {
        0
    };
    let report_cfg = ReportConfig {
        log_path: ctx.log_path,
        log_level: ctx.config.log_level,
        verbose: ctx.config.verbose,
        seed: ctx.config.seed,
        run_info: &ctx.run_info,
    };
    let report = GenerationReport {
        generation,
        timing,
        elite_fit: elite.fitness.unwrap_or(f64::NAN),
        elite_test_fit: elite.test_fitness,
        elite_nodes: elite.nodes,
        pop_nodes,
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

/// Executes Standard Geometric Semantic Genetic Programming (GSGP) and returns the final elite.
pub fn gsgp(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GsgpConfig,
) -> Result<GsgpTree> {
    config.validate(x_train, y_train, x_test, y_test)?;

    let pool = cached_thread_pool(config.n_jobs)?;
    let ctx = EvolutionContext::new(x_train, y_train, x_test, y_test, config, pool.as_deref());
    let mut log_writer = match ctx.log_path {
        Some(path) => GenerationLogWriter::open(path, config.log_level)?,
        None => None,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut caches = RandomTreeCaches::new();
    let mut scratch_pool = ScratchPool::<GsgpWorkerScratch>::new();
    let mut elite_scratch = EvalScratch::new();

    let gen0_start = Instant::now();
    let (mut population, mut fits) = initialize_population(&ctx, &mut scratch_pool, &mut rng)?;
    let gen0_timing = gen0_start.elapsed().as_secs_f64();

    let (mut elites, mut elite) =
        select_elites_and_test(&ctx, &mut population, &fits, &mut elite_scratch)?;
    log_and_report(
        &ctx,
        log_writer.as_mut(),
        0,
        gen0_timing,
        &population,
        &fits,
        &elite,
    )?;

    for generation in 1..=config.n_iter {
        let gen_start = Instant::now();
        (population, fits) = breed_and_evaluate_generation(
            &ctx,
            &population,
            &fits,
            elites,
            &mut caches,
            &mut scratch_pool,
            &mut rng,
        )?;
        let timing = gen_start.elapsed().as_secs_f64();

        (elites, elite) =
            select_elites_and_test(&ctx, &mut population, &fits, &mut elite_scratch)?;
        log_and_report(
            &ctx,
            log_writer.as_mut(),
            generation,
            timing,
            &population,
            &fits,
            &elite,
        )?;
    }

    evaluate_elite_on_test(&ctx, &mut elite, &mut elite_scratch)?;
    elite.n_features = Some(x_train.n_cols());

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
    Ok(elite)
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
            let recomputed =
                GsgpTree::from_node(Arc::clone(elite.structure.as_ref().unwrap()), elite.n_features);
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
        assert!(seq.is_finite() && seq > 0.0, "expected finite diversity, got {seq}");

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
}
