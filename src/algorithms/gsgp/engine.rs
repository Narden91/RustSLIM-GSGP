use super::config::{
    settings_summary, validate_gsgp_config, GsgpConfig, GsgpMutator, ALGO_NAME,
};
use super::operators::{
    apply_one_tree_mutation, apply_two_tree_mutation, crossover_size,
    geometric_crossover_semantics, one_tree_mutation_size, two_tree_mutation_size,
};
use super::tree::{GsgpNode, GsgpStructure, GsgpTree};
use crate::algorithms::common::{
    active_log_path, effective_elites, report_generation, resolve_test_pair,
    try_map_maybe_parallel, write_settings_if_logged, BoundedExprCache, GenerationReport,
    ReportConfig,
};
use crate::diversity::gsgp_pop_div_from_vectors;
use crate::fitness::evaluate_fitness;
use crate::logger::RunInfo;
use crate::selection::{get_best_indices, select_distinct_parents, tournament_select_index};
use crate::tree::{create_grow_random_tree, initialize_trees, EvalScratch, ExprNode, TreeSpec};
use crate::types::{Matrix, Result};
use crate::utils::{build_thread_pool, new_run_id, sample_uniform};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const RANDOM_CACHE_MAX_ENTRIES: usize = 4_096;
const RANDOM_CACHE_MAX_BYTES: usize = 4 * 1024 * 1024;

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
            logistic: BoundedExprCache::new(RANDOM_CACHE_MAX_ENTRIES, RANDOM_CACHE_MAX_BYTES),
            raw: BoundedExprCache::new(RANDOM_CACHE_MAX_ENTRIES, RANDOM_CACHE_MAX_BYTES),
        }
    }
}

struct EvolutionContext<'a> {
    x_train: &'a Matrix,
    y_train: &'a [f64],
    test_pair: Option<(&'a Matrix, &'a [f64])>,
    log_path: Option<&'a Path>,
    needs_per_gen_test: bool,
    eager_test: bool,
    spec: TreeSpec<'a>,
    config: &'a GsgpConfig,
    effective_n_elites: usize,
    run_info: RunInfo,
}

impl<'a> EvolutionContext<'a> {
    fn new(
        x_train: &'a Matrix,
        y_train: &'a [f64],
        x_test: Option<&'a Matrix>,
        y_test: Option<&'a [f64]>,
        config: &'a GsgpConfig,
    ) -> Self {
        let test_pair = resolve_test_pair(config.test_elite, x_test, y_test);
        let log_path = active_log_path(config.log_path.as_deref(), config.log_level);
        let needs_per_gen_test = test_pair.is_some() && (config.verbose || log_path.is_some());
        let eager_test = test_pair.is_some() && (!config.reconstruct || needs_per_gen_test);
        let effective_n_elites = effective_elites(config.elitism, config.n_elites);

        Self {
            x_train,
            y_train,
            test_pair,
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
        }
    }

    #[inline]
    fn eager_x_test(&self) -> Option<&'a Matrix> {
        self.eager_test
            .then(|| self.test_pair.map(|(xt, _)| xt))
            .flatten()
    }

    #[inline]
    fn cache_entry_bytes(&self, expr_nodes: usize) -> usize {
        let test_rows = self.eager_x_test().map_or(0, Matrix::n_rows);
        let total_len = self.x_train.n_rows().saturating_add(test_rows);
        total_len
            .saturating_mul(std::mem::size_of::<f64>())
            .saturating_add(expr_nodes.saturating_mul(32))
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
        store_in_cache: bool,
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

struct WorkerScratch {
    eval: EvalScratch,
    train_r1: Vec<f64>,
    train_r2: Vec<f64>,
    test_r1: Vec<f64>,
    test_r2: Vec<f64>,
}

impl WorkerScratch {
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
    /// `None` when `reconstruct == true` (Phase 3 borrows `&ExprNode` from `tree.structure`).
    expr: Option<ExprNode>,
    sem: CachedSem,
    nodes: usize,
}

enum PendingCache {
    Crossover(Option<NewCacheEntry>),
    TwoTrees(Option<NewCacheEntry>, Option<NewCacheEntry>),
    OneTree(Option<NewCacheEntry>),
}

struct EvaluatedRandom<'a> {
    sem: ResolvedSem<'a>,
    expr: Option<ExprNode>,
    new_cache: Option<NewCacheEntry>,
    nodes: usize,
    depth: usize,
}

fn parent_test_semantics(parent: &GsgpTree) -> &[f64] {
    parent
        .test_semantics
        .as_deref()
        .expect("parent test semantics")
}

fn parent_structure(parent: &GsgpTree) -> GsgpStructure {
    Arc::clone(parent.structure.as_ref().expect("reconstruct enabled"))
}

fn initialize_population<R: Rng>(
    ctx: &EvolutionContext<'_>,
    pool: Option<&rayon::ThreadPool>,
    rng: &mut R,
) -> Result<(Vec<GsgpTree>, Vec<f64>)> {
    let base_trees = initialize_trees(
        ctx.config.initializer,
        ctx.config.pop_size,
        ctx.config.init_depth,
        &ctx.spec,
        rng,
    );

    let eval_x_test = ctx.eager_x_test();
    let y_train = ctx.y_train;
    let metric = &ctx.config.fitness_function;
    let reconstruct = ctx.config.reconstruct;

    let evaluated = try_map_maybe_parallel(
        base_trees,
        pool,
        EvalScratch::new,
        |scratch, expr| -> Result<(GsgpTree, f64)> {
            let train_semantics = expr.eval_with_scratch(ctx.x_train, scratch)?;
            let test_semantics = match eval_x_test {
                Some(xt) => Some(Arc::new(expr.eval_with_scratch(xt, scratch)?)),
                None => None,
            };
            let fit = evaluate_fitness(metric, y_train, &train_semantics);
            let nodes = expr.node_count();
            let depth = expr.depth();
            let structure = reconstruct.then(|| Arc::new(GsgpNode::Base(expr)));
            let tree = GsgpTree {
                structure,
                train_semantics: Arc::new(train_semantics),
                test_semantics,
                nodes,
                depth,
                fitness: Some(fit),
                test_fitness: None,
            };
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
    let nodes = expr.node_count();
    let depth = expr.depth();
    if let Some(sem) = cache.get(&expr) {
        RandomPlan::Cached {
            sem: sem.clone(),
            expr: ctx.config.reconstruct.then_some(expr),
            nodes,
            depth,
        }
    } else {
        let entry_bytes = ctx.cache_entry_bytes(nodes);
        RandomPlan::Miss {
            expr,
            nodes,
            depth,
            store_in_cache: cache.has_room(entry_bytes),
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

#[allow(clippy::too_many_arguments)]
fn eval_random_plan<'a>(
    plan: RandomPlan,
    x_train: &Matrix,
    eval_x_test: Option<&Matrix>,
    logistic: bool,
    reconstruct: bool,
    eval_scratch: &mut EvalScratch,
    train_buf: &'a mut Vec<f64>,
    test_buf: &'a mut Vec<f64>,
) -> Result<EvaluatedRandom<'a>> {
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
            store_in_cache: true,
        } => {
            let train_vec = if logistic {
                expr.eval_logistic_with_scratch(x_train, eval_scratch)?
            } else {
                expr.eval_with_scratch(x_train, eval_scratch)?
            };
            let test_vec = match eval_x_test {
                Some(xt) => Some(Arc::new(if logistic {
                    expr.eval_logistic_with_scratch(xt, eval_scratch)?
                } else {
                    expr.eval_with_scratch(xt, eval_scratch)?
                })),
                None => None,
            };
            let sem = CachedSem {
                train: Arc::new(train_vec),
                test: test_vec,
            };
            let (kept_expr, cache_expr) = if reconstruct {
                (Some(expr), None)
            } else {
                (None, Some(expr))
            };
            let new_cache = Some(NewCacheEntry {
                expr: cache_expr,
                sem: sem.clone(),
                nodes,
            });
            Ok(EvaluatedRandom {
                sem: ResolvedSem::Cached(sem),
                expr: kept_expr,
                new_cache,
                nodes,
                depth,
            })
        }
        RandomPlan::Miss {
            expr,
            nodes,
            depth,
            store_in_cache: false,
        } => {
            if logistic {
                expr.eval_logistic_into(x_train, eval_scratch, train_buf)?;
            } else {
                expr.eval_into(x_train, eval_scratch, train_buf)?;
            }
            let test = match eval_x_test {
                Some(xt) => {
                    if logistic {
                        expr.eval_logistic_into(xt, eval_scratch, test_buf)?;
                    } else {
                        expr.eval_into(xt, eval_scratch, test_buf)?;
                    }
                    Some(test_buf.as_slice())
                }
                None => None,
            };
            Ok(EvaluatedRandom {
                sem: ResolvedSem::Scratch {
                    train: train_buf.as_slice(),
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

fn execute_offspring_plan(
    ctx: &EvolutionContext<'_>,
    population: &[GsgpTree],
    scratch: &mut WorkerScratch,
    plan: OffspringPlan,
) -> Result<(GsgpTree, f64, PendingCache)> {
    let x_train = ctx.x_train;
    let y_train = ctx.y_train;
    let eval_x_test = ctx.eager_x_test();
    let metric = &ctx.config.fitness_function;
    let reconstruct = ctx.config.reconstruct;

    match plan {
        OffspringPlan::Crossover { p1_idx, p2_idx, r } => {
            let p1 = &population[p1_idx];
            let p2 = &population[p2_idx];
            let r_eval = eval_random_plan(
                r,
                x_train,
                eval_x_test,
                true,
                reconstruct,
                &mut scratch.eval,
                &mut scratch.train_r1,
                &mut scratch.test_r1,
            )?;
            let train_semantics = geometric_crossover_semantics(
                &p1.train_semantics,
                &p2.train_semantics,
                r_eval.sem.train(),
            );
            let test_semantics = eval_x_test.map(|_| {
                Arc::new(geometric_crossover_semantics(
                    parent_test_semantics(p1),
                    parent_test_semantics(p2),
                    r_eval.sem.test(),
                ))
            });
            let fit = evaluate_fitness(metric, y_train, &train_semantics);
            let (nodes, depth) = crossover_size(
                p1.nodes,
                p1.depth,
                p2.nodes,
                p2.depth,
                r_eval.nodes,
                r_eval.depth,
            );
            let structure = reconstruct.then(|| {
                Arc::new(GsgpNode::Crossover {
                    parent1: parent_structure(p1),
                    parent2: parent_structure(p2),
                    random_tree: r_eval.expr.expect("reconstruct random_tree"),
                })
            });
            let tree = GsgpTree {
                structure,
                train_semantics: Arc::new(train_semantics),
                test_semantics,
                nodes,
                depth,
                fitness: Some(fit),
                test_fitness: None,
            };
            Ok((tree, fit, PendingCache::Crossover(r_eval.new_cache)))
        }
        OffspringPlan::MutationTwoTrees {
            parent_idx,
            r1,
            r2,
            ms,
            product,
        } => {
            let parent = &population[parent_idx];
            let s1 = eval_random_plan(
                r1,
                x_train,
                eval_x_test,
                true,
                reconstruct,
                &mut scratch.eval,
                &mut scratch.train_r1,
                &mut scratch.test_r1,
            )?;
            let s2 = eval_random_plan(
                r2,
                x_train,
                eval_x_test,
                true,
                reconstruct,
                &mut scratch.eval,
                &mut scratch.train_r2,
                &mut scratch.test_r2,
            )?;
            let train_semantics = apply_two_tree_mutation(
                &parent.train_semantics,
                s1.sem.train(),
                s2.sem.train(),
                ms,
                product,
            );
            let test_semantics = eval_x_test.map(|_| {
                Arc::new(apply_two_tree_mutation(
                    parent_test_semantics(parent),
                    s1.sem.test(),
                    s2.sem.test(),
                    ms,
                    product,
                ))
            });
            let fit = evaluate_fitness(metric, y_train, &train_semantics);
            let (nodes, depth) = two_tree_mutation_size(
                parent.nodes,
                parent.depth,
                s1.nodes,
                s1.depth,
                s2.nodes,
                s2.depth,
            );
            let structure = reconstruct.then(|| {
                Arc::new(GsgpNode::MutationTwoTrees {
                    parent: parent_structure(parent),
                    r1: s1.expr.expect("reconstruct r1"),
                    r2: s2.expr.expect("reconstruct r2"),
                    ms,
                    product,
                })
            });
            let tree = GsgpTree {
                structure,
                train_semantics: Arc::new(train_semantics),
                test_semantics,
                nodes,
                depth,
                fitness: Some(fit),
                test_fitness: None,
            };
            Ok((
                tree,
                fit,
                PendingCache::TwoTrees(s1.new_cache, s2.new_cache),
            ))
        }
        OffspringPlan::MutationOneTree {
            parent_idx,
            r1,
            ms,
            product,
        } => {
            let parent = &population[parent_idx];
            let s1 = eval_random_plan(
                r1,
                x_train,
                eval_x_test,
                false,
                reconstruct,
                &mut scratch.eval,
                &mut scratch.train_r1,
                &mut scratch.test_r1,
            )?;
            let train_semantics =
                apply_one_tree_mutation(&parent.train_semantics, s1.sem.train(), ms, product);
            let test_semantics = eval_x_test.map(|_| {
                Arc::new(apply_one_tree_mutation(
                    parent_test_semantics(parent),
                    s1.sem.test(),
                    ms,
                    product,
                ))
            });
            let fit = evaluate_fitness(metric, y_train, &train_semantics);
            let (nodes, depth) =
                one_tree_mutation_size(parent.nodes, parent.depth, s1.nodes, s1.depth);
            let structure = reconstruct.then(|| {
                Arc::new(GsgpNode::MutationOneTree {
                    parent: parent_structure(parent),
                    r1: s1.expr.expect("reconstruct r1"),
                    ms,
                    product,
                })
            });
            let tree = GsgpTree {
                structure,
                train_semantics: Arc::new(train_semantics),
                test_semantics,
                nodes,
                depth,
                fitness: Some(fit),
                test_fitness: None,
            };
            Ok((tree, fit, PendingCache::OneTree(s1.new_cache)))
        }
    }
}

fn insert_pending_cache(
    ctx: &EvolutionContext<'_>,
    caches: &mut RandomTreeCaches,
    tree: &GsgpTree,
    pending: PendingCache,
) {
    match pending {
        PendingCache::Crossover(Some(entry)) => {
            let expr = entry.expr.as_ref().unwrap_or_else(|| match tree.structure.as_deref() {
                Some(GsgpNode::Crossover { random_tree, .. }) => random_tree,
                _ => unreachable!("crossover structure missing while reconstruct enabled"),
            });
            let bytes = ctx.cache_entry_bytes(entry.nodes);
            caches.logistic.insert(expr, entry.sem, bytes);
        }
        PendingCache::TwoTrees(e1, e2) => {
            if let Some(entry) = e1 {
                let expr = entry.expr.as_ref().unwrap_or_else(|| match tree.structure.as_deref() {
                    Some(GsgpNode::MutationTwoTrees { r1, .. }) => r1,
                    _ => unreachable!("two-tree structure missing while reconstruct enabled"),
                });
                let bytes = ctx.cache_entry_bytes(entry.nodes);
                caches.logistic.insert(expr, entry.sem, bytes);
            }
            if let Some(entry) = e2 {
                let expr = entry.expr.as_ref().unwrap_or_else(|| match tree.structure.as_deref() {
                    Some(GsgpNode::MutationTwoTrees { r2, .. }) => r2,
                    _ => unreachable!("two-tree structure missing while reconstruct enabled"),
                });
                let bytes = ctx.cache_entry_bytes(entry.nodes);
                caches.logistic.insert(expr, entry.sem, bytes);
            }
        }
        PendingCache::OneTree(Some(entry)) => {
            let expr = entry.expr.as_ref().unwrap_or_else(|| match tree.structure.as_deref() {
                Some(GsgpNode::MutationOneTree { r1, .. }) => r1,
                _ => unreachable!("one-tree structure missing while reconstruct enabled"),
            });
            let bytes = ctx.cache_entry_bytes(entry.nodes);
            caches.raw.insert(expr, entry.sem, bytes);
        }
        PendingCache::Crossover(None) | PendingCache::OneTree(None) => {}
    }
}

fn breed_and_evaluate_generation<R: Rng>(
    ctx: &EvolutionContext<'_>,
    population: &[GsgpTree],
    fits: &[f64],
    elites: Vec<GsgpTree>,
    caches: &mut RandomTreeCaches,
    pool: Option<&rayon::ThreadPool>,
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
    let evaluated = try_map_maybe_parallel(
        plans,
        pool,
        || WorkerScratch::new(n_train, n_test_eager),
        |scratch, plan| execute_offspring_plan(ctx, population, scratch, plan),
    )?;

    // Phase 3: deterministic sequential cache updates and collection.
    for (tree, fit, pending) in evaluated {
        insert_pending_cache(ctx, caches, &tree, pending);
        next_fits.push(fit);
        next_pop.push(tree);
    }

    Ok((next_pop, next_fits))
}

fn select_elites_and_test(
    ctx: &EvolutionContext<'_>,
    population: &mut [GsgpTree],
    fits: &[f64],
) -> Result<(Vec<GsgpTree>, GsgpTree)> {
    let (elite_indices, best_idx) =
        get_best_indices(fits, ctx.effective_n_elites, ctx.config.minimization);
    if ctx.needs_per_gen_test {
        if let Some((_, yt)) = ctx.test_pair {
            if population[best_idx].test_fitness.is_none() {
                population[best_idx].evaluate(&ctx.config.fitness_function, yt, true)?;
            }
        }
    }
    let elites: Vec<GsgpTree> = elite_indices
        .into_iter()
        .map(|idx| population[idx].clone())
        .collect();
    let elite = population[best_idx].clone();
    Ok((elites, elite))
}

fn log_and_report(
    ctx: &EvolutionContext<'_>,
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
        report,
        fits,
        |_all_nodes| {
            let sem_slices: Vec<&[f64]> = population
                .iter()
                .map(|ind| ind.train_semantics.as_slice())
                .collect();
            gsgp_pop_div_from_vectors(&sem_slices)
        },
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
    validate_gsgp_config(x_train, y_train, x_test, y_test, config)?;

    let ctx = EvolutionContext::new(x_train, y_train, x_test, y_test, config);
    let pool = build_thread_pool(config.n_jobs)?;
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut caches = RandomTreeCaches::new();

    let gen0_start = Instant::now();
    let (mut population, mut fits) = initialize_population(&ctx, pool.as_ref(), &mut rng)?;
    let gen0_timing = gen0_start.elapsed().as_secs_f64();

    let (mut elites, mut elite) = select_elites_and_test(&ctx, &mut population, &fits)?;
    log_and_report(&ctx, 0, gen0_timing, &population, &fits, &elite)?;

    for generation in 1..=config.n_iter {
        let gen_start = Instant::now();
        (population, fits) = breed_and_evaluate_generation(
            &ctx,
            &population,
            &fits,
            elites,
            &mut caches,
            pool.as_ref(),
            &mut rng,
        )?;
        let timing = gen_start.elapsed().as_secs_f64();

        (elites, elite) = select_elites_and_test(&ctx, &mut population, &fits)?;
        log_and_report(&ctx, generation, timing, &population, &fits, &elite)?;
    }

    if let Some((xt, yt)) = ctx.test_pair {
        if elite.test_fitness.is_none() {
            if ctx.eager_test {
                elite.evaluate(&config.fitness_function, yt, true)?;
            } else {
                let test_sem = elite.predict(xt)?;
                elite.test_fitness =
                    Some(evaluate_fitness(&config.fitness_function, yt, &test_sem));
                elite.test_semantics = Some(Arc::new(test_sem));
            }
        }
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

                // Eager test via reconstruct=false.
                let eager_no_recon = gsgp(
                    &x_train,
                    &y_train,
                    Some(&x_test),
                    Some(&y_test),
                    &GsgpConfig {
                        reconstruct: false,
                        ..base.clone()
                    },
                )
                .unwrap();

                // Eager test via active logging: 1t and 4t.
                let log1 = dir.join(format!("{mutator}_{p_xo}_1t.csv"));
                let log4 = dir.join(format!("{mutator}_{p_xo}_4t.csv"));
                let eager_logged_1t = gsgp(
                    &x_train,
                    &y_train,
                    Some(&x_test),
                    Some(&y_test),
                    &GsgpConfig {
                        log_path: Some(log1),
                        log_level: LogLevel::Basic,
                        ..base.clone()
                    },
                )
                .unwrap();
                let eager_logged_4t = gsgp(
                    &x_train,
                    &y_train,
                    Some(&x_test),
                    Some(&y_test),
                    &GsgpConfig {
                        log_path: Some(log4),
                        log_level: LogLevel::Basic,
                        n_jobs: 4,
                        ..base.clone()
                    },
                )
                .unwrap();

                let label = format!("{mutator:?} p_xo={p_xo}");
                for (tag, other) in [
                    ("lazy_4t", &lazy_4t),
                    ("eager_no_recon", &eager_no_recon),
                    ("eager_logged_1t", &eager_logged_1t),
                    ("eager_logged_4t", &eager_logged_4t),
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
                let pred_logged_1t = eager_logged_1t.predict(&x_test).unwrap();
                let pred_logged_4t = eager_logged_4t.predict(&x_test).unwrap();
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
    fn random_sem_cache_caps_entries_and_bytes_and_tracks_room() {
        let mut cache = BoundedExprCache::<u32>::new(2, 100);
        let e1 = ExprNode::Terminal(0);
        let e2 = ExprNode::Terminal(1);
        let e3 = ExprNode::Terminal(2);

        assert!(cache.has_room(40));
        cache.insert(&e1, 10, 40);
        assert_eq!(cache.get(&e1), Some(&10));

        // Duplicate insert is a no-op and does not consume additional budget.
        cache.insert(&e1, 99, 40);
        assert_eq!(cache.get(&e1), Some(&10));

        // Byte cap blocks oversized entries without locking out smaller ones.
        assert!(!cache.has_room(61));
        cache.insert(&e2, 20, 61);
        assert!(cache.get(&e2).is_none());

        assert!(cache.has_room(60));
        cache.insert(&e2, 20, 60);
        assert_eq!(cache.get(&e2), Some(&20));

        // Entry cap reached -> no room even for 0-byte entries.
        assert!(!cache.has_room(0));
        cache.insert(&e3, 30, 0);
        assert!(cache.get(&e3).is_none());
    }
}
