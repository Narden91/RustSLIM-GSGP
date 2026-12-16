use super::block::SlimBlock;
use super::config::SlimConfig;
use super::individual::SlimIndividual;
use super::population::SlimPopulation;
use crate::logger::{log_generation, verbose_reporter, GenerationLog, RunInfo};
use crate::selection::tournament_select_index;
use crate::tree::{create_grow_random_tree, initialize_trees, TreeSpec};
use crate::types::{LogLevel, Matrix, Result, SlimVersion};
use crate::utils::{build_thread_pool, new_run_id, sample_uniform, std_dev};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

struct MutationCtx<'a> {
    x_train: &'a Matrix,
    x_test_active: Option<&'a Matrix>,
    spec: &'a TreeSpec<'a>,
    config: &'a SlimConfig,
    p_deflate: f64,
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

fn inflate_mutation<R: Rng>(
    parent: &SlimIndividual,
    ms: f64,
    ctx: &MutationCtx<'_>,
    rng: &mut R,
) -> Result<SlimIndividual> {
    let cfg = ctx.config;
    let block = sample_delta_block(parent.version, ms, cfg.init_depth, ctx.spec, rng);
    parent.with_appended_block(block, ctx.x_train, ctx.x_test_active, cfg.reconstruct)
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

fn fallback_copy_or_deflate<R: Rng>(
    parent: &SlimIndividual,
    cfg: &SlimConfig,
    rng: &mut R,
) -> SlimIndividual {
    if cfg.copy_parent || parent.size == 1 {
        parent.clone_as_offspring(cfg.reconstruct)
    } else {
        deflate_mutation(parent, cfg.reconstruct, rng)
    }
}

fn breed_deflate<R: Rng>(
    population: &SlimPopulation,
    ctx: &MutationCtx<'_>,
    rng: &mut R,
) -> Result<SlimIndividual> {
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
            Ok(parent.clone_as_offspring(cfg.reconstruct))
        } else {
            let ms = sample_uniform(cfg.ms_lower, cfg.ms_upper, rng);
            inflate_mutation(parent, ms, ctx, rng)
        }
    } else {
        Ok(deflate_mutation(parent, cfg.reconstruct, rng))
    }
}

fn breed_inflate<R: Rng>(
    population: &SlimPopulation,
    ctx: &MutationCtx<'_>,
    rng: &mut R,
) -> Result<SlimIndividual> {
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
        return Ok(fallback_copy_or_deflate(parent, cfg, rng));
    }

    let block = sample_delta_block(cfg.slim_version, ms, cfg.init_depth, ctx.spec, rng);
    if cfg
        .max_depth
        .is_some_and(|max_d| parent.predicted_depth_with(&block) > max_d)
    {
        return Ok(fallback_copy_or_deflate(parent, cfg, rng));
    }

    parent.with_appended_block(block, ctx.x_train, ctx.x_test_active, cfg.reconstruct)
}

fn produce_offspring<R: Rng>(
    population: &SlimPopulation,
    ctx: &MutationCtx<'_>,
    rng: &mut R,
) -> Result<SlimIndividual> {
    if rng.gen::<f64>() < ctx.p_deflate {
        breed_deflate(population, ctx, rng)
    } else {
        breed_inflate(population, ctx, rng)
    }
}

fn log_generation_csv(
    population: &SlimPopulation,
    elite: &SlimIndividual,
    generation: usize,
    timing: f64,
    config: &SlimConfig,
    run_info: &RunInfo,
) -> Result<()> {
    if config.log_level == LogLevel::None {
        return Ok(());
    }
    let Some(log_path) = &config.log_path else {
        return Ok(());
    };

    let need_div = matches!(config.log_level, LogLevel::Diversity | LogLevel::Full);
    let need_pop = matches!(config.log_level, LogLevel::Population | LogLevel::Full);

    let diversity = need_div.then(|| population.semantic_diversity(config.slim_version.operator()));
    let fit_std = need_div.then(|| std_dev(&population.fit));
    let all_nodes: Option<Vec<usize>> =
        need_pop.then(|| population.individuals.iter().map(|i| i.nodes_count).collect());

    let entry = GenerationLog {
        seed: config.seed,
        generation,
        elite_fit: elite.fitness.unwrap_or(f64::NAN),
        timing,
        pop_nodes: population.nodes_count,
        elite_test_fit: elite.test_fitness,
        elite_nodes: elite.nodes_count,
        diversity,
        fit_std,
        all_nodes: all_nodes.as_deref(),
        all_fits: need_pop.then_some(population.fit.as_slice()),
    };
    log_generation(log_path, config.log_level, run_info, &entry)
}

fn report_generation(
    population: &SlimPopulation,
    elite: &SlimIndividual,
    generation: usize,
    timing: f64,
    config: &SlimConfig,
    run_info: &RunInfo,
) -> Result<()> {
    log_generation_csv(population, elite, generation, timing, config, run_info)?;

    if config.verbose {
        verbose_reporter(
            &config.dataset_name,
            generation,
            elite.fitness.unwrap_or(f64::NAN),
            elite.test_fitness,
            timing,
            elite.nodes_count,
        );
    }
    Ok(())
}

fn finalize_generation(
    population: &SlimPopulation,
    y_test_active: Option<&[f64]>,
    generation: usize,
    timing: f64,
    config: &SlimConfig,
    run_info: &RunInfo,
) -> Result<(Vec<SlimIndividual>, SlimIndividual)> {
    let (elites, mut elite) =
        population.select_elites(config.effective_elites(), config.minimization);
    if let Some(yt) = y_test_active {
        elite.evaluate_test_fitness(yt, &config.fitness_function);
    }
    report_generation(population, &elite, generation, timing, config, run_info)?;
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
    let mut population =
        SlimPopulation::initialize(init_trees, ctx.x_train, ctx.x_test_active, cfg, pool)?;
    population.evaluate(
        y_train,
        &cfg.fitness_function,
        cfg.slim_version.operator(),
        pool,
    );
    Ok((population, start.elapsed().as_secs_f64()))
}

fn evolve_generation<R: Rng>(
    population: &SlimPopulation,
    elites: &[SlimIndividual],
    y_train: &[f64],
    ctx: &MutationCtx<'_>,
    pool: Option<&rayon::ThreadPool>,
    rng: &mut R,
) -> Result<(SlimPopulation, f64)> {
    let cfg = ctx.config;
    let start = Instant::now();
    let mut offs = Vec::with_capacity(cfg.pop_size);
    if cfg.elitism {
        offs.extend(elites.iter().cloned());
    }
    while offs.len() < cfg.pop_size {
        offs.push(produce_offspring(population, ctx, rng)?);
    }
    offs.truncate(cfg.pop_size);

    let mut next_pop = SlimPopulation::from_individuals(offs);
    next_pop.evaluate(
        y_train,
        &cfg.fitness_function,
        cfg.slim_version.operator(),
        pool,
    );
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
/// When CSV logging is enabled at [`LogLevel::Diversity`] or [`LogLevel::Full`], population
/// semantic diversity is computed over aggregated semantics clamped to `[CLAMP_MIN, CLAMP_MAX]`
/// (`[-1e12, 1e12]`) to prevent `inf - inf = NaN` distances under multiplicative variants.
pub fn slim(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &SlimConfig,
) -> Result<SlimIndividual> {
    config.validate_inputs(x_train, y_train, x_test, y_test)?;

    let test_elite = config.test_elite && x_test.is_some() && y_test.is_some();
    let x_test_active = test_elite.then_some(x_test).flatten();
    let y_test_active = test_elite.then_some(y_test).flatten();

    let pool = build_thread_pool(config.n_jobs)?;
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let spec = TreeSpec {
        functions: &config.tree_functions,
        n_features: x_train.n_cols(),
        constants: &config.tree_constants,
        prob_const: config.prob_const,
    };
    let run_info = build_run_info(config);
    let mut_ctx = MutationCtx {
        x_train,
        x_test_active,
        spec: &spec,
        config,
        p_deflate: 1.0 - config.p_inflate,
    };

    let (mut population, gen0_timing) =
        initialize_generation_zero(y_train, &mut_ctx, pool.as_ref(), &mut rng)?;
    let (mut elites, mut elite) =
        finalize_generation(&population, y_test_active, 0, gen0_timing, config, &run_info)?;

    for generation in 1..=config.n_iter {
        let (next_pop, gen_timing) =
            evolve_generation(&population, &elites, y_train, &mut_ctx, pool.as_ref(), &mut rng)?;
        population = next_pop;
        (elites, elite) =
            finalize_generation(&population, y_test_active, generation, gen_timing, config, &run_info)?;
    }

    config.write_settings_if_logged(test_elite, &run_info)?;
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

    #[test]
    fn inflate_and_deflate_preserve_base_block_and_exact_semantics() {
        let x_train =
            Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, -1.0], vec![0.5, 4.0]]).unwrap();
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
            x_test_active: Some(&x_test),
            spec: &spec,
            config: &cfg,
            p_deflate: 1.0 - cfg.p_inflate,
        };
        let pop = SlimPopulation::initialize(
            vec![base_expr.clone()],
            &x_train,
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
}
