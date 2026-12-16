use super::config::{log_gp_settings, validate_gp_inputs, GpConfig, ALGO_NAME};
use super::individual::GpIndividual;
use super::population::GpPopulation;
use crate::diversity::niche_entropy;
use crate::logger::{log_generation, verbose_reporter, GenerationLog, RunInfo};
use crate::selection::{get_best_indices, select_distinct_parents, tournament_select_index};
use crate::tree::{crossover_trees, initialize_trees, mutate_tree_subtree, ExprNode, TreeSpec};
use crate::types::{LogLevel, Matrix, Result};
use crate::utils::{build_thread_pool, new_run_id, std_dev};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::path::Path;
use std::time::Instant;

const NICHE_ENTROPY_BINS: usize = 10;
const MAX_OPERATOR_RETRIES: usize = 64;

struct RunContext<'a> {
    x_train: &'a Matrix,
    y_train: &'a [f64],
    test_pair: Option<(&'a Matrix, &'a [f64])>,
    n_elites: usize,
    config: &'a GpConfig,
    spec: TreeSpec<'a>,
    run_info: RunInfo,
    log_path: Option<&'a Path>,
    pool: Option<rayon::ThreadPool>,
}

impl<'a> RunContext<'a> {
    fn new(
        x_train: &'a Matrix,
        y_train: &'a [f64],
        x_test: Option<&'a Matrix>,
        y_test: Option<&'a [f64]>,
        config: &'a GpConfig,
    ) -> Result<Self> {
        let test_pair = match (config.test_elite, x_test, y_test) {
            (true, Some(xt), Some(yt)) => Some((xt, yt)),
            _ => None,
        };
        let n_elites = if config.elitism { config.n_elites } else { 0 };
        let spec = TreeSpec {
            functions: &config.tree_functions,
            n_features: x_train.n_cols(),
            constants: &config.tree_constants,
            prob_const: config.prob_const,
        };
        let run_info = RunInfo {
            algo: ALGO_NAME.to_string(),
            run_id: new_run_id(config.seed),
            dataset_name: config.dataset_name.clone(),
        };
        let log_path = config
            .log_path
            .as_deref()
            .filter(|_| config.log_level != LogLevel::None);
        let pool = build_thread_pool(config.n_jobs)?;

        Ok(Self {
            x_train,
            y_train,
            test_pair,
            n_elites,
            config,
            spec,
            run_info,
            log_path,
            pool,
        })
    }
}

/// Runs Standard Genetic Programming and returns the best individual from the final generation.
pub fn gp(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GpConfig,
) -> Result<GpIndividual> {
    validate_gp_inputs(x_train, y_train, x_test, y_test, config)?;

    let ctx = RunContext::new(x_train, y_train, x_test, y_test, config)?;
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);

    let (mut population, init_elapsed) = initialize_population(&ctx, &mut rng)?;
    let (mut elites, mut elite) = select_elites(&population, &ctx)?;
    report_generation(0, &elite, &population, init_elapsed, &ctx)?;

    for generation in 1..=config.n_iter {
        let (next_pop, gen_elapsed) = evolve_generation(&population, &elites, &ctx, &mut rng)?;
        population = next_pop;
        let (next_elites, next_elite) = select_elites(&population, &ctx)?;
        elites = next_elites;
        elite = next_elite;
        report_generation(generation, &elite, &population, gen_elapsed, &ctx)?;
    }

    if let Some(log_path) = ctx.log_path {
        log_gp_settings(
            log_path,
            &ctx.run_info.run_id,
            config,
            ctx.n_elites,
            ctx.test_pair.is_some(),
        )?;
    }

    Ok(elite)
}

fn initialize_population<R: Rng>(ctx: &RunContext<'_>, rng: &mut R) -> Result<(GpPopulation, f64)> {
    let start = Instant::now();
    let initial_trees = initialize_trees(
        ctx.config.initializer,
        ctx.config.pop_size,
        ctx.config.init_depth,
        &ctx.spec,
        rng,
    );
    let mut population = GpPopulation::new(
        initial_trees
            .into_iter()
            .map(GpIndividual::from_expr)
            .collect(),
    );
    population.evaluate_with_pool(
        &ctx.config.fitness_function,
        ctx.x_train,
        ctx.y_train,
        ctx.pool.as_ref(),
    )?;
    let elapsed = start.elapsed().as_secs_f64();
    Ok((population, elapsed))
}

fn select_elites(
    population: &GpPopulation,
    ctx: &RunContext<'_>,
) -> Result<(Vec<GpIndividual>, GpIndividual)> {
    let (elite_indices, best_idx) =
        get_best_indices(&population.fit, ctx.n_elites, ctx.config.minimization);
    let elites = elite_indices
        .iter()
        .map(|&idx| population.individuals[idx].clone())
        .collect();
    let mut elite = population.individuals[best_idx].clone();
    if let Some((x_test, y_test)) = ctx.test_pair {
        elite.evaluate(&ctx.config.fitness_function, x_test, y_test, true)?;
    }
    Ok((elites, elite))
}

fn evolve_generation<R: Rng>(
    population: &GpPopulation,
    elites: &[GpIndividual],
    ctx: &RunContext<'_>,
    rng: &mut R,
) -> Result<(GpPopulation, f64)> {
    let gen_start = Instant::now();
    let mut next_pop = breed_population(population, elites, ctx.config, &ctx.spec, rng);
    next_pop.evaluate_with_pool(
        &ctx.config.fitness_function,
        ctx.x_train,
        ctx.y_train,
        ctx.pool.as_ref(),
    )?;
    let gen_elapsed = gen_start.elapsed().as_secs_f64();
    Ok((next_pop, gen_elapsed))
}

fn breed_population<R: Rng>(
    population: &GpPopulation,
    elites: &[GpIndividual],
    config: &GpConfig,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> GpPopulation {
    let mut offspring = Vec::with_capacity(config.pop_size + 1);
    if config.elitism {
        offspring.extend(elites.iter().cloned());
    }

    while offspring.len() < config.pop_size {
        if rng.gen::<f64>() < config.p_xo {
            breed_crossover(population, config, rng, &mut offspring);
        } else {
            breed_mutation(population, config, spec, rng, &mut offspring);
        }
    }

    offspring.truncate(config.pop_size);
    GpPopulation::new(offspring)
}

fn breed_crossover<R: Rng>(
    population: &GpPopulation,
    config: &GpConfig,
    rng: &mut R,
    offspring: &mut Vec<GpIndividual>,
) {
    let (i1, i2) = select_distinct_parents(
        &population.fit,
        config.tournament_size,
        config.minimization,
        rng,
    );
    let children = perform_crossover(
        &population.individuals[i1].expr,
        &population.individuals[i2].expr,
        config.max_depth,
        rng,
    );
    offspring.extend(children.into_iter().map(GpIndividual::from_expr));
}

fn breed_mutation<R: Rng>(
    population: &GpPopulation,
    config: &GpConfig,
    spec: &TreeSpec<'_>,
    rng: &mut R,
    offspring: &mut Vec<GpIndividual>,
) {
    let i1 = tournament_select_index(
        &population.fit,
        config.tournament_size,
        config.minimization,
        rng,
    );
    let child = perform_mutation(
        &population.individuals[i1].expr,
        config.init_depth,
        config.max_depth,
        spec,
        rng,
    );
    offspring.push(GpIndividual::from_expr(child));
}

fn perform_crossover<R: Rng>(
    p1: &ExprNode,
    p2: &ExprNode,
    max_depth: Option<usize>,
    rng: &mut R,
) -> Vec<ExprNode> {
    let Some(limit) = max_depth else {
        let (c1, c2) = crossover_trees(p1, p2, rng);
        return vec![c1, c2];
    };

    for _ in 0..MAX_OPERATOR_RETRIES {
        let (c1, c2) = crossover_trees(p1, p2, rng);
        let mut valid = Vec::with_capacity(2);
        if c1.depth() <= limit {
            valid.push(c1);
        }
        if c2.depth() <= limit {
            valid.push(c2);
        }
        if !valid.is_empty() {
            return valid;
        }
    }

    // Fall back to parents (both satisfy depth <= limit) so crossover cannot infinite-loop.
    vec![p1.clone(), p2.clone()]
}

fn perform_mutation<R: Rng>(
    parent: &ExprNode,
    init_depth: usize,
    max_depth: Option<usize>,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> ExprNode {
    let Some(limit) = max_depth else {
        return mutate_tree_subtree(parent, init_depth, spec, rng);
    };

    for _ in 0..MAX_OPERATOR_RETRIES {
        let candidate = mutate_tree_subtree(parent, init_depth, spec, rng);
        if candidate.depth() <= limit {
            return candidate;
        }
    }

    parent.clone()
}

fn report_generation(
    generation: usize,
    elite: &GpIndividual,
    population: &GpPopulation,
    timing: f64,
    ctx: &RunContext<'_>,
) -> Result<()> {
    let elite_fit = elite.fitness.unwrap_or(f64::NAN);

    if let Some(path) = ctx.log_path {
        log_generation_state(path, generation, elite, population, timing, ctx)?;
    }

    if ctx.config.verbose {
        verbose_reporter(
            &ctx.config.dataset_name,
            generation,
            elite_fit,
            elite.test_fitness,
            timing,
            elite.node_count,
        );
    }

    Ok(())
}

fn log_generation_state(
    path: &Path,
    generation: usize,
    elite: &GpIndividual,
    population: &GpPopulation,
    timing: f64,
    ctx: &RunContext<'_>,
) -> Result<()> {
    let level = ctx.config.log_level;
    let needs_nodes = matches!(
        level,
        LogLevel::Diversity | LogLevel::Population | LogLevel::Full
    );
    let needs_diversity = matches!(level, LogLevel::Diversity | LogLevel::Full);
    let needs_population = matches!(level, LogLevel::Population | LogLevel::Full);

    let all_nodes: Vec<usize> = if needs_nodes {
        population.individuals.iter().map(|i| i.node_count).collect()
    } else {
        Vec::new()
    };

    let entry = GenerationLog {
        seed: ctx.config.seed,
        generation,
        elite_fit: elite.fitness.unwrap_or(f64::NAN),
        timing,
        pop_nodes: population.nodes_count,
        elite_test_fit: elite.test_fitness,
        elite_nodes: elite.node_count,
        diversity: needs_diversity.then(|| niche_entropy(&all_nodes, NICHE_ENTROPY_BINS)),
        fit_std: needs_diversity.then(|| std_dev(&population.fit)),
        all_nodes: needs_population.then_some(all_nodes.as_slice()),
        all_fits: needs_population.then_some(population.fit.as_slice()),
    };

    log_generation(path, level, &ctx.run_info, &entry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::InitializerKind;

    #[test]
    fn tight_depth_and_tiny_pop_never_hang() {
        let (x, y) = super::super::small_dataset();
        for p_xo in [0.0, 0.5, 1.0] {
            let cfg = GpConfig {
                pop_size: 2,
                n_iter: 4,
                init_depth: 2,
                max_depth: Some(2),
                p_xo,
                tournament_size: 20,
                elitism: false,
                n_elites: 0,
                ..GpConfig::default()
            };
            let elite = gp(&x, &y, None, None, &cfg).unwrap();
            assert!(elite.depth <= 2);
            assert!(elite.test_fitness.is_none());
        }

        let single_cfg = GpConfig {
            pop_size: 1,
            n_iter: 3,
            init_depth: 2,
            max_depth: Some(4),
            p_xo: 1.0,
            ..GpConfig::default()
        };
        let elite = gp(&x, &y, None, None, &single_cfg).unwrap();
        assert!(elite.fitness.is_some());
    }

    #[test]
    fn all_initializers_produce_valid_elites() {
        let (x, y) = super::super::small_dataset();
        for initializer in [
            InitializerKind::Rhh,
            InitializerKind::Grow,
            InitializerKind::Full,
        ] {
            let cfg = GpConfig {
                pop_size: 12,
                n_iter: 2,
                init_depth: 3,
                max_depth: Some(6),
                initializer,
                ..GpConfig::default()
            };
            let elite = gp(&x, &y, None, None, &cfg).unwrap();
            assert!(elite.depth <= 6);
            assert!(elite.fitness.is_some());
        }
    }
}
