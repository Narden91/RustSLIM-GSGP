use super::config::{settings_record, validate_gp_inputs, GpConfig, ALGO_NAME};
use super::individual::GpIndividual;
use super::population::GpPopulation;
use crate::algorithms::common::{
    active_log_path, effective_elites, report_generation, resolve_test_pair,
    write_settings_if_logged, BoundedExprCache, GenerationReport, ReportConfig,
};
use crate::diversity::niche_entropy;
use crate::logger::RunInfo;
use crate::selection::{get_best_indices, select_distinct_parents, tournament_select_index};
use crate::tree::{
    crossover_trees, initialize_trees, mutate_tree_subtree, EvalScratch, ExprNode, TreeSpec,
};
use crate::types::{Matrix, Result};
use crate::utils::{build_thread_pool, new_run_id};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::path::Path;
use std::time::Instant;

const NICHE_ENTROPY_BINS: usize = 10;
const MAX_OPERATOR_RETRIES: usize = 64;
const FIT_CACHE_MAX_ENTRIES: usize = 8_192;
const FIT_CACHE_MAX_BYTES: usize = 4 * 1024 * 1024;
/// Below this row count, direct evaluation is cheaper than cloning AST keys into the fitness cache.
const FIT_CACHE_MIN_ROWS: usize = 128;

struct RunContext<'a> {
    x_train: &'a Matrix,
    y_train: &'a [f64],
    test_pair: Option<(&'a Matrix, &'a [f64])>,
    n_elites: usize,
    config: &'a GpConfig,
    spec: TreeSpec<'a>,
    run_info: RunInfo,
    log_path: Option<&'a Path>,
    needs_per_gen_test: bool,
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
        let test_pair = resolve_test_pair(config.test_elite, x_test, y_test);
        let n_elites = effective_elites(config.elitism, config.n_elites);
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
        let log_path = active_log_path(config.log_path.as_deref(), config.log_level);
        let needs_per_gen_test = test_pair.is_some() && (config.verbose || log_path.is_some());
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
            needs_per_gen_test,
            pool,
        })
    }

    fn report_config(&self) -> ReportConfig<'_> {
        ReportConfig {
            log_path: self.log_path,
            log_level: self.config.log_level,
            verbose: self.config.verbose,
            seed: self.config.seed,
            run_info: &self.run_info,
        }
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
    let mut fit_cache = if x_train.n_rows() >= FIT_CACHE_MIN_ROWS {
        BoundedExprCache::<f64>::new(FIT_CACHE_MAX_ENTRIES, FIT_CACHE_MAX_BYTES)
    } else {
        BoundedExprCache::new(0, 0)
    };
    let mut test_scratch = EvalScratch::new();
    let mut test_pred_buf = match ctx.test_pair {
        Some((x_test, _)) => Vec::with_capacity(x_test.n_rows()),
        None => Vec::new(),
    };

    let (mut population, init_elapsed) = initialize_population(&ctx, &mut fit_cache, &mut rng)?;
    let (mut elites, mut elite) =
        select_elites(&population, &ctx, &mut test_scratch, &mut test_pred_buf)?;
    emit_generation_report(0, &elite, &population, init_elapsed, &ctx)?;

    for generation in 1..=config.n_iter {
        let (next_pop, gen_elapsed) =
            evolve_generation(&population, &elites, &ctx, &mut fit_cache, &mut rng)?;
        population = next_pop;
        let (next_elites, next_elite) =
            select_elites(&population, &ctx, &mut test_scratch, &mut test_pred_buf)?;
        elites = next_elites;
        elite = next_elite;
        emit_generation_report(generation, &elite, &population, gen_elapsed, &ctx)?;
    }

    if let Some((x_test, y_test)) = ctx.test_pair {
        if elite.test_fitness.is_none() {
            elite.evaluate_with_scratch(
                &ctx.config.fitness_function,
                x_test,
                y_test,
                true,
                &mut test_scratch,
                &mut test_pred_buf,
            )?;
        }
    }

    let settings = settings_record(config, ctx.n_elites, ctx.test_pair.is_some());
    write_settings_if_logged(
        ctx.log_path,
        config.log_level,
        &ctx.run_info.run_id,
        &settings,
    )?;

    Ok(elite)
}

fn initialize_population<R: Rng>(
    ctx: &RunContext<'_>,
    fit_cache: &mut BoundedExprCache<f64>,
    rng: &mut R,
) -> Result<(GpPopulation, f64)> {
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
    population.evaluate_cached(
        &ctx.config.fitness_function,
        ctx.x_train,
        ctx.y_train,
        ctx.pool.as_ref(),
        fit_cache,
    )?;
    let elapsed = start.elapsed().as_secs_f64();
    Ok((population, elapsed))
}

fn select_elites(
    population: &GpPopulation,
    ctx: &RunContext<'_>,
    test_scratch: &mut EvalScratch,
    test_pred_buf: &mut Vec<f64>,
) -> Result<(Vec<GpIndividual>, GpIndividual)> {
    let (elite_indices, best_idx) =
        get_best_indices(&population.fit, ctx.n_elites, ctx.config.minimization);
    let mut elites: Vec<GpIndividual> = elite_indices
        .iter()
        .map(|&idx| population.individuals[idx].clone())
        .collect();
    let mut elite = population.individuals[best_idx].clone();

    if ctx.needs_per_gen_test && elite.test_fitness.is_none() {
        if let Some((x_test, y_test)) = ctx.test_pair {
            elite.evaluate_with_scratch(
                &ctx.config.fitness_function,
                x_test,
                y_test,
                true,
                test_scratch,
                test_pred_buf,
            )?;
            // `get_best_indices` always places `best_idx` first when `elites` is non-empty.
            if let Some(first_elite) = elites.first_mut() {
                first_elite.test_fitness = elite.test_fitness;
            }
        }
    }

    Ok((elites, elite))
}

fn evolve_generation<R: Rng>(
    population: &GpPopulation,
    elites: &[GpIndividual],
    ctx: &RunContext<'_>,
    fit_cache: &mut BoundedExprCache<f64>,
    rng: &mut R,
) -> Result<(GpPopulation, f64)> {
    let gen_start = Instant::now();
    let mut next_pop = breed_population(population, elites, ctx.config, &ctx.spec, rng);
    next_pop.evaluate_cached(
        &ctx.config.fitness_function,
        ctx.x_train,
        ctx.y_train,
        ctx.pool.as_ref(),
        fit_cache,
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
    push_crossover_children(
        &population.individuals[i1].expr,
        &population.individuals[i2].expr,
        config.max_depth,
        rng,
        offspring,
    );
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
    offspring.push(child);
}

fn push_crossover_children<R: Rng>(
    p1: &ExprNode,
    p2: &ExprNode,
    max_depth: Option<usize>,
    rng: &mut R,
    offspring: &mut Vec<GpIndividual>,
) {
    let Some(limit) = max_depth else {
        let (c1, c2) = crossover_trees(p1, p2, rng);
        offspring.push(GpIndividual::from_expr(c1));
        offspring.push(GpIndividual::from_expr(c2));
        return;
    };

    for _ in 0..MAX_OPERATOR_RETRIES {
        let (c1, c2) = crossover_trees(p1, p2, rng);
        let d1 = c1.depth();
        let d2 = c2.depth();
        let ok1 = d1 <= limit;
        let ok2 = d2 <= limit;
        if ok1 || ok2 {
            if ok1 {
                offspring.push(GpIndividual::from_expr_with_depth(c1, d1));
            }
            if ok2 {
                offspring.push(GpIndividual::from_expr_with_depth(c2, d2));
            }
            return;
        }
    }

    // Fall back to parents (both satisfy depth <= limit) so crossover cannot infinite-loop.
    offspring.push(GpIndividual::from_expr(p1.clone()));
    offspring.push(GpIndividual::from_expr(p2.clone()));
}

fn perform_mutation<R: Rng>(
    parent: &ExprNode,
    init_depth: usize,
    max_depth: Option<usize>,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> GpIndividual {
    let Some(limit) = max_depth else {
        return GpIndividual::from_expr(mutate_tree_subtree(parent, init_depth, spec, rng));
    };

    for _ in 0..MAX_OPERATOR_RETRIES {
        let candidate = mutate_tree_subtree(parent, init_depth, spec, rng);
        let depth = candidate.depth();
        if depth <= limit {
            return GpIndividual::from_expr_with_depth(candidate, depth);
        }
    }

    GpIndividual::from_expr(parent.clone())
}

fn population_node_counts(population: &GpPopulation) -> Vec<usize> {
    population
        .individuals
        .iter()
        .map(|ind| ind.node_count)
        .collect()
}

fn emit_generation_report(
    generation: usize,
    elite: &GpIndividual,
    population: &GpPopulation,
    timing: f64,
    ctx: &RunContext<'_>,
) -> Result<()> {
    let report = GenerationReport {
        generation,
        timing,
        elite_fit: elite.fitness.unwrap_or(f64::NAN),
        elite_test_fit: elite.test_fitness,
        elite_nodes: elite.node_count,
        pop_nodes: population.nodes_count,
    };
    report_generation(
        &ctx.report_config(),
        report,
        &population.fit,
        |cached_nodes| match cached_nodes {
            Some(nodes) => niche_entropy(nodes, NICHE_ENTROPY_BINS),
            None => niche_entropy(&population_node_counts(population), NICHE_ENTROPY_BINS),
        },
        || population_node_counts(population),
    )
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

    #[test]
    fn lazy_and_logged_test_eval_produce_bit_exact_elites() {
        use crate::fitness::rmse;
        use crate::types::FitnessMetric;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let (x, y) = super::super::small_dataset();
        let x_test = Matrix::from_rows(&[vec![5.0, 6.0], vec![6.0, 7.0]]).unwrap();
        let y_test = vec![11.0, 13.0];

        let dir = std::env::temp_dir().join(format!(
            "slim_gsgp_gp_lazy_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let log_path = dir.join("gp.csv");

        let test_len = y_test.len();
        let lazy_test_calls = Arc::new(AtomicUsize::new(0));
        let lazy_counter = Arc::clone(&lazy_test_calls);
        let logged_test_calls = Arc::new(AtomicUsize::new(0));
        let logged_counter = Arc::clone(&logged_test_calls);

        let n_iter = 10;
        let cfg_lazy = GpConfig {
            pop_size: 20,
            n_iter,
            init_depth: 3,
            max_depth: Some(7),
            seed: 99,
            verbose: false,
            log_path: None,
            fitness_function: FitnessMetric::custom("counting_rmse", move |yt, yp| {
                if yt.len() == test_len {
                    lazy_counter.fetch_add(1, Ordering::Relaxed);
                }
                rmse(yt, yp)
            }),
            ..GpConfig::default()
        };
        let cfg_logged = GpConfig {
            log_path: Some(log_path.clone()),
            fitness_function: FitnessMetric::custom("counting_rmse", move |yt, yp| {
                if yt.len() == test_len {
                    logged_counter.fetch_add(1, Ordering::Relaxed);
                }
                rmse(yt, yp)
            }),
            ..cfg_lazy.clone()
        };

        let elite_lazy = gp(&x, &y, Some(&x_test), Some(&y_test), &cfg_lazy).unwrap();
        let elite_logged = gp(&x, &y, Some(&x_test), Some(&y_test), &cfg_logged).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        // Lazy mode evaluates test fitness only once after the evolution loop.
        assert_eq!(lazy_test_calls.load(Ordering::Relaxed), 1);
        // Logged mode evaluates test fitness only when a new elite is found, skipping repeats.
        let logged_calls = logged_test_calls.load(Ordering::Relaxed);
        assert!((1..=n_iter).contains(&logged_calls), "logged_calls={logged_calls}");

        assert_eq!(elite_lazy.expr, elite_logged.expr);
        assert_eq!(
            elite_lazy.fitness.unwrap().to_bits(),
            elite_logged.fitness.unwrap().to_bits()
        );
        assert_eq!(
            elite_lazy.test_fitness.unwrap().to_bits(),
            elite_logged.test_fitness.unwrap().to_bits()
        );
    }
}
