use super::block::{
    clamp_into, combine_two_sigs_lhs_mut, combine_two_sigs_rhs_mut, one_tree_delta,
    one_tree_delta_from_sigmoid, two_trees_delta_from_sigmoid, SlimBlock,
};
use super::config::SlimConfig;
use super::individual::SlimIndividual;
use super::population::SlimPopulation;
use crate::algorithms::common::{
    active_log_path, effective_elites, report_generation, resolve_test_pair,
    try_map_maybe_parallel, write_settings_if_logged, BoundedExprCache, GenerationReport,
    ReportConfig,
};
use crate::fitness::evaluate_fitness;
use crate::logger::RunInfo;
use crate::selection::tournament_select_index;
use crate::tree::{create_grow_random_tree, initialize_trees, EvalScratch, ExprKey, ExprNode, TreeSpec};
use crate::types::{Matrix, Result, SlimVersion};
use crate::utils::{build_thread_pool, new_run_id, sample_uniform};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use std::time::Instant;

const EXPR_CACHE_MAX_ENTRIES: usize = 4_096;
const EXPR_CACHE_MAX_BYTES: usize = 4 * 1024 * 1024;

type SlimExprCache = BoundedExprCache<Arc<Vec<f64>>>;

#[inline]
fn cache_entry_bytes(expr: &ExprNode, vec_len: usize) -> usize {
    vec_len
        .saturating_mul(8)
        .saturating_add(expr.node_count().saturating_mul(32))
}

struct MutationCtx<'a> {
    x_train: &'a Matrix,
    eager_x_test: Option<&'a Matrix>,
    spec: &'a TreeSpec<'a>,
    config: &'a SlimConfig,
    p_deflate: f64,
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
    ctx: &MutationCtx<'_>,
    cache: &SlimExprCache,
    rng: &mut R,
) -> OffspringPlan {
    let cfg = ctx.config;
    let p_idx = tournament_select_index(
        &population.fit,
        cfg.tournament_size,
        cfg.minimization,
        rng,
    );
    let parent = &population.individuals[p_idx];
    if parent.size == 1 {
        if cfg.copy_parent {
            OffspringPlan::Copy(p_idx)
        } else {
            let ms = sample_uniform(cfg.ms_lower, cfg.ms_upper, rng);
            let block = sample_delta_block(parent.version, ms, cfg.init_depth, ctx.spec, rng);
            plan_inflate_block(p_idx, block, cache)
        }
    } else {
        let remove_idx = rng.gen_range(1..parent.size);
        OffspringPlan::Deflate { p_idx, remove_idx }
    }
}

fn plan_inflate<R: Rng>(
    population: &SlimPopulation,
    ctx: &MutationCtx<'_>,
    cache: &SlimExprCache,
    rng: &mut R,
) -> OffspringPlan {
    let cfg = ctx.config;
    let p_idx = tournament_select_index(
        &population.fit,
        cfg.tournament_size,
        cfg.minimization,
        rng,
    );
    let parent = &population.individuals[p_idx];
    let ms = sample_uniform(cfg.ms_lower, cfg.ms_upper, rng);

    if cfg.max_depth.is_some_and(|max_d| parent.depth >= max_d) {
        return plan_fallback_copy_or_deflate(p_idx, parent, cfg, rng);
    }

    let block = sample_delta_block(cfg.slim_version, ms, cfg.init_depth, ctx.spec, rng);
    if cfg
        .max_depth
        .is_some_and(|max_d| parent.predicted_depth_with(&block) > max_d)
    {
        return plan_fallback_copy_or_deflate(p_idx, parent, cfg, rng);
    }

    plan_inflate_block(p_idx, block, cache)
}

fn plan_offspring<R: Rng>(
    population: &SlimPopulation,
    ctx: &MutationCtx<'_>,
    cache: &SlimExprCache,
    rng: &mut R,
) -> OffspringPlan {
    if rng.gen::<f64>() < ctx.p_deflate {
        plan_deflate(population, ctx, cache, rng)
    } else {
        plan_inflate(population, ctx, cache, rng)
    }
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
        } => match (cached_t1, cached_t2) {
            (Some(s1), Some(s2)) => Ok((
                two_trees_delta_from_sigmoid(&s1, &s2, *ms, *operator),
                CacheUpdate::None,
            )),
            (Some(s1), None) => {
                if cache_has_room {
                    let s2 = Arc::new(tree2.eval_logistic_with_scratch(x_train, scratch)?);
                    let sem = two_trees_delta_from_sigmoid(&s1, &s2, *ms, *operator);
                    Ok((sem, CacheUpdate::One(tree2.clone(), s2)))
                } else {
                    let mut sig2 = tree2.eval_logistic_with_scratch(x_train, scratch)?;
                    combine_two_sigs_rhs_mut(&s1, &mut sig2, *ms, *operator);
                    Ok((sig2, CacheUpdate::None))
                }
            }
            (None, Some(s2)) => {
                if cache_has_room {
                    let s1 = Arc::new(tree1.eval_logistic_with_scratch(x_train, scratch)?);
                    let sem = two_trees_delta_from_sigmoid(&s1, &s2, *ms, *operator);
                    Ok((sem, CacheUpdate::One(tree1.clone(), s1)))
                } else {
                    let mut sig1 = tree1.eval_logistic_with_scratch(x_train, scratch)?;
                    combine_two_sigs_lhs_mut(&mut sig1, &s2, *ms, *operator);
                    Ok((sig1, CacheUpdate::None))
                }
            }
            (None, None) => {
                if cache_has_room {
                    let s1 = Arc::new(tree1.eval_logistic_with_scratch(x_train, scratch)?);
                    if ExprKey::from_ref(tree1) == ExprKey::from_ref(tree2) {
                        let sem = two_trees_delta_from_sigmoid(&s1, &s1, *ms, *operator);
                        Ok((sem, CacheUpdate::One(tree1.clone(), s1)))
                    } else {
                        let s2 = Arc::new(tree2.eval_logistic_with_scratch(x_train, scratch)?);
                        let sem = two_trees_delta_from_sigmoid(&s1, &s2, *ms, *operator);
                        Ok((sem, CacheUpdate::Two(tree1.clone(), s1, tree2.clone(), s2)))
                    }
                } else {
                    let sem = block.eval_with_scratch(x_train, scratch, tmp_buf)?;
                    Ok((sem, CacheUpdate::None))
                }
            }
        },
        SlimBlock::OneTreeDelta {
            tree,
            ms,
            operator,
            sigmoid: true,
        } => match cached_t1 {
            Some(sig) => Ok((
                one_tree_delta_from_sigmoid(&sig, *ms, *operator),
                CacheUpdate::None,
            )),
            None => {
                if cache_has_room {
                    let sig = Arc::new(tree.eval_logistic_with_scratch(x_train, scratch)?);
                    let sem = one_tree_delta_from_sigmoid(&sig, *ms, *operator);
                    Ok((sem, CacheUpdate::One(tree.clone(), sig)))
                } else {
                    let sem = block.eval_with_scratch(x_train, scratch, tmp_buf)?;
                    Ok((sem, CacheUpdate::None))
                }
            }
        },
        SlimBlock::OneTreeDelta {
            tree,
            ms,
            operator,
            sigmoid: false,
        } => match cached_t1 {
            Some(raw) => Ok((
                one_tree_delta(&raw, *ms, *operator, false),
                CacheUpdate::None,
            )),
            None => {
                if cache_has_room {
                    let raw = Arc::new(tree.eval_with_scratch(x_train, scratch)?);
                    let sem = one_tree_delta(&raw, *ms, *operator, false);
                    Ok((sem, CacheUpdate::One(tree.clone(), raw)))
                } else {
                    let sem = block.eval_with_scratch(x_train, scratch, tmp_buf)?;
                    Ok((sem, CacheUpdate::None))
                }
            }
        },
        SlimBlock::Base(_) => {
            let sem = block.eval_with_scratch(x_train, scratch, tmp_buf)?;
            Ok((sem, CacheUpdate::None))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_generation(
    population: &SlimPopulation,
    test_pair: Option<(&Matrix, &[f64])>,
    needs_per_gen_test: bool,
    generation: usize,
    timing: f64,
    config: &SlimConfig,
    report_cfg: &ReportConfig<'_>,
    test_scratch: &mut TestEvalScratch,
) -> Result<(Vec<SlimIndividual>, SlimIndividual)> {
    let n_elites = effective_elites(config.elitism, config.n_elites);
    let (mut elites, mut elite) = population.select_elites(n_elites, config.minimization);

    if needs_per_gen_test {
        if let Some((x_test, y_test)) = test_pair {
            if elite.test_fitness.is_none() {
                if config.reconstruct {
                    let preds = elite.predict_with_scratch(
                        x_test,
                        &mut test_scratch.scratch,
                        &mut test_scratch.block_buf,
                        &mut test_scratch.tmp_buf,
                    )?;
                    elite.test_fitness =
                        Some(evaluate_fitness(&config.fitness_function, y_test, &preds));
                } else {
                    elite.evaluate_test_fitness(y_test, &config.fitness_function);
                }
                // Propagate evaluated test_fitness to the surviving best elite to skip re-eval.
                if let Some(first_elite) = elites.first_mut() {
                    first_elite.test_fitness = elite.test_fitness;
                }
            }
        }
    }

    let report = GenerationReport {
        generation,
        timing,
        elite_fit: elite.fitness.unwrap_or(f64::NAN),
        elite_test_fit: elite.test_fitness,
        elite_nodes: elite.nodes_count,
        pop_nodes: population.nodes_count,
    };
    report_generation(
        report_cfg,
        report,
        &population.fit,
        |_| population.semantic_diversity(config.slim_version.operator()),
        || population.individuals.iter().map(|i| i.nodes_count).collect(),
    )?;

    Ok((elites, elite))
}

fn initialize_generation_zero<R: Rng>(
    y_train: &[f64],
    ctx: &MutationCtx<'_>,
    pool: Option<&rayon::ThreadPool>,
    rng: &mut R,
) -> Result<(SlimPopulation, f64)> {
    let cfg = ctx.config;
    let start = Instant::now();
    let init_trees = initialize_trees(cfg.initializer, cfg.pop_size, cfg.init_depth, ctx.spec, rng);
    let population = SlimPopulation::initialize(
        init_trees,
        ctx.x_train,
        y_train,
        ctx.eager_x_test,
        cfg,
        pool,
    )?;
    Ok((population, start.elapsed().as_secs_f64()))
}

fn evolve_generation<R: Rng>(
    population: &SlimPopulation,
    elites: &[SlimIndividual],
    y_train: &[f64],
    ctx: &MutationCtx<'_>,
    cache: &mut SlimExprCache,
    pool: Option<&rayon::ThreadPool>,
    rng: &mut R,
) -> Result<(SlimPopulation, f64)> {
    let cfg = ctx.config;
    let start = Instant::now();

    // Phase 1 (sequential): preserve exact ChaCha8Rng draw order and resolve cache hits.
    let elite_count = if cfg.elitism { elites.len() } else { 0 };
    let n_offspring = cfg.pop_size.saturating_sub(elite_count);
    let mut plans = Vec::with_capacity(n_offspring);
    for _ in 0..n_offspring {
        plans.push(plan_offspring(population, ctx, cache, rng));
    }

    // Phase 2 (parallel/sequential): evaluate cache misses, update train_agg, and score fitness
    // in a single fused pass with per-worker scratch buffers.
    let n_train = ctx.x_train.n_rows();
    let min_entry_bytes = n_train.saturating_mul(8).saturating_add(32);
    let cache_has_room = cache.has_room(min_entry_bytes);
    let parents = &population.individuals;
    let x_train = ctx.x_train;
    let eager_x_test = ctx.eager_x_test;
    let metric = &cfg.fitness_function;
    let reconstruct = cfg.reconstruct;

    let built = if plans.is_empty() {
        Vec::new()
    } else {
        try_map_maybe_parallel(
            plans,
            pool,
            || (EvalScratch::new(), Vec::new(), Vec::new()),
            |(scratch, tmp_buf, clamp_buf), plan| match plan {
                OffspringPlan::Copy(p_idx) => {
                    let mut child = parents[p_idx].clone_as_offspring(reconstruct);
                    if child.fitness.is_none() {
                        if let Some(agg) = child.train_agg_slice() {
                            clamp_into(agg, clamp_buf);
                            child.fitness = Some(evaluate_fitness(metric, y_train, clamp_buf));
                        }
                    }
                    Ok((child, CacheUpdate::None))
                }
                OffspringPlan::Deflate { p_idx, remove_idx } => {
                    let mut child = parents[p_idx].without_block(remove_idx, reconstruct);
                    if let Some(agg) = child.train_agg_slice() {
                        clamp_into(agg, clamp_buf);
                        child.fitness = Some(evaluate_fitness(metric, y_train, clamp_buf));
                    }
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
                        scratch,
                        tmp_buf,
                    )?;
                    let test_block_sem = match (parent.test_semantics(), eager_x_test) {
                        (Some(_), Some(xt)) => {
                            Some(block.eval_with_scratch(xt, scratch, tmp_buf)?)
                        }
                        _ => None,
                    };
                    let mut child = parent.inflate_with_semantics(
                        block,
                        train_block_sem,
                        test_block_sem,
                        reconstruct,
                        clamp_buf,
                    );
                    child.fitness = Some(evaluate_fitness(metric, y_train, clamp_buf));
                    Ok((child, cache_update))
                }
            },
        )?
    };

    // Phase 3 (sequential): insert new cache entries in deterministic plan order and assemble.
    let mut offs = Vec::with_capacity(cfg.pop_size);
    if cfg.elitism {
        offs.extend(elites.iter().cloned());
    }
    for (child, cache_update) in built {
        if cache_has_room {
            match cache_update {
                CacheUpdate::None => {}
                CacheUpdate::One(expr, sem) => {
                    let bytes = cache_entry_bytes(&expr, sem.len());
                    cache.insert(&expr, sem, bytes);
                }
                CacheUpdate::Two(expr1, sem1, expr2, sem2) => {
                    let bytes1 = cache_entry_bytes(&expr1, sem1.len());
                    cache.insert(&expr1, sem1, bytes1);
                    let bytes2 = cache_entry_bytes(&expr2, sem2.len());
                    cache.insert(&expr2, sem2, bytes2);
                }
            }
        }
        offs.push(child);
    }
    offs.truncate(cfg.pop_size);

    let next_pop = SlimPopulation::from_individuals(offs);
    Ok((next_pop, start.elapsed().as_secs_f64()))
}

fn build_run_info(config: &SlimConfig) -> RunInfo {
    RunInfo {
        algo: config.slim_version.as_str().to_string(),
        run_id: new_run_id(config.seed),
        dataset_name: config.dataset_name.clone(),
    }
}

/// Runs the SLIM-GSGP evolutionary algorithm and returns the best individual from the final generation.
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
    config.validate_inputs(x_train, y_train, x_test, y_test)?;

    let test_pair = resolve_test_pair(config.test_elite, x_test, y_test);
    let test_elite = test_pair.is_some();
    let eager_x_test = test_pair.and_then(|(xt, _)| (!config.reconstruct).then_some(xt));
    let needs_per_gen_test =
        config.verbose || active_log_path(config.log_path.as_deref(), config.log_level).is_some();

    let pool = build_thread_pool(config.n_jobs)?;
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let spec = TreeSpec {
        functions: &config.tree_functions,
        n_features: x_train.n_cols(),
        constants: &config.tree_constants,
        prob_const: config.prob_const,
    };
    let run_info = build_run_info(config);
    let report_cfg = ReportConfig {
        log_path: config.log_path.as_deref(),
        log_level: config.log_level,
        verbose: config.verbose,
        seed: config.seed,
        run_info: &run_info,
    };
    let mut_ctx = MutationCtx {
        x_train,
        eager_x_test,
        spec: &spec,
        config,
        p_deflate: 1.0 - config.p_inflate,
    };
    let mut expr_cache = SlimExprCache::new(EXPR_CACHE_MAX_ENTRIES, EXPR_CACHE_MAX_BYTES);
    let mut test_scratch = TestEvalScratch::new();

    let (mut population, gen0_timing) =
        initialize_generation_zero(y_train, &mut_ctx, pool.as_ref(), &mut rng)?;
    let (mut elites, mut elite) = finalize_generation(
        &population,
        test_pair,
        needs_per_gen_test,
        0,
        gen0_timing,
        config,
        &report_cfg,
        &mut test_scratch,
    )?;

    for generation in 1..=config.n_iter {
        let (next_pop, gen_timing) = evolve_generation(
            &population,
            &elites,
            y_train,
            &mut_ctx,
            &mut expr_cache,
            pool.as_ref(),
            &mut rng,
        )?;
        population = next_pop;
        (elites, elite) = finalize_generation(
            &population,
            test_pair,
            needs_per_gen_test,
            generation,
            gen_timing,
            config,
            &report_cfg,
            &mut test_scratch,
        )?;
    }

    if let Some((x_test, y_test)) = test_pair {
        if config.reconstruct {
            elite.populate_test_semantics_and_fitness(
                x_test,
                y_test,
                &config.fitness_function,
                &mut test_scratch.scratch,
                &mut test_scratch.tmp_buf,
            )?;
        } else if elite.test_fitness.is_none() {
            elite.evaluate_test_fitness(y_test, &config.fitness_function);
        }
    }

    write_settings_if_logged(
        config.log_path.as_deref(),
        config.log_level,
        &run_info.run_id,
        &config.settings_snapshot(test_elite),
    )?;
    Ok(elite)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::ExprNode;
    use crate::types::{default_constants, FunctionOp};

    fn bin(op: FunctionOp, left: ExprNode, right: ExprNode) -> ExprNode {
        ExprNode::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    fn inflate_mutation<R: Rng>(
        parent: &SlimIndividual,
        ms: f64,
        ctx: &MutationCtx<'_>,
        rng: &mut R,
    ) -> Result<SlimIndividual> {
        let cfg = ctx.config;
        let block = sample_delta_block(parent.version, ms, cfg.init_depth, ctx.spec, rng);
        parent.with_appended_block(block, ctx.x_train, ctx.eager_x_test, cfg.reconstruct)
    }

    fn deflate_mutation<R: Rng>(
        parent: &SlimIndividual,
        reconstruct: bool,
        rng: &mut R,
    ) -> SlimIndividual {
        debug_assert!(parent.size > 1, "deflate_mutation requires size > 1");
        let mut_point = rng.gen_range(1..parent.size);
        parent.without_block(mut_point, reconstruct)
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

        let base_expr = bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Terminal(1));
        let cfg = SlimConfig {
            slim_version: SlimVersion::MulAbs,
            init_depth: 3,
            reconstruct: true,
            ..SlimConfig::default()
        };
        let ctx = MutationCtx {
            x_train: &x_train,
            eager_x_test: Some(&x_test),
            spec: &spec,
            config: &cfg,
            p_deflate: 1.0 - cfg.p_inflate,
        };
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

        let p1 = inflate_mutation(p0, 0.3, &ctx, &mut rng).unwrap();
        assert_eq!(p1.size, 2);
        assert_eq!(p1.nodes_collection.len(), 2);
        assert_eq!(p1.nodes_count, p1.nodes_collection.iter().sum::<usize>() + 1);
        assert_eq!(
            p1.predict(&x_train).unwrap(),
            p1.aggregated_train_semantics().unwrap()
        );
        assert_eq!(
            p1.predict(&x_test).unwrap(),
            p1.aggregated_test_semantics().unwrap()
        );

        let p2 = inflate_mutation(&p1, 0.7, &ctx, &mut rng).unwrap();
        assert_eq!(p2.size, 3);
        assert_eq!(
            p2.predict(&x_train).unwrap(),
            p2.aggregated_train_semantics().unwrap()
        );
        assert_eq!(
            p2.predict(&x_test).unwrap(),
            p2.aggregated_test_semantics().unwrap()
        );

        let deflated = deflate_mutation(&p2, true, &mut rng);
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
                ..SlimConfig::default()
            };
            let recon_1t =
                slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &base_cfg).unwrap();

            let mut par_cfg = base_cfg.clone();
            par_cfg.n_jobs = 4;
            let recon_4t =
                slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &par_cfg).unwrap();

            let mut no_recon_cfg = base_cfg.clone();
            no_recon_cfg.reconstruct = false;
            let no_recon_1t =
                slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &no_recon_cfg).unwrap();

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
            assert_eq!(recon_1t.blocks, recon_4t.blocks, "{version}: 1t vs 4t blocks");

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
    }
}
