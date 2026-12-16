use super::config::{
    validate_gsgp_config, write_settings_if_enabled, GsgpConfig, GsgpMutator, ALGO_NAME,
};
use super::operators::{
    apply_one_tree_mutation, apply_two_tree_mutation, crossover_size,
    geometric_crossover_semantics, one_tree_mutation_size, two_tree_mutation_size,
};
use super::tree::{GsgpNode, GsgpStructure, GsgpTree};
use crate::diversity::gsgp_pop_div_from_vectors;
use crate::fitness::evaluate_fitness;
use crate::logger::{log_generation, verbose_reporter, GenerationLog, RunInfo};
use crate::selection::{get_best_indices, select_distinct_parents, tournament_select_index};
use crate::tree::{create_grow_random_tree, initialize_trees, ExprNode, TreeSpec};
use crate::types::{FitnessMetric, LogLevel, Matrix, Result};
use crate::utils::{build_thread_pool, new_run_id, sample_uniform, std_dev};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

struct EvolutionContext<'a> {
    x_train: &'a Matrix,
    x_test: Option<&'a Matrix>,
    y_test: Option<&'a [f64]>,
    spec: TreeSpec<'a>,
    config: &'a GsgpConfig,
    effective_n_elites: usize,
    test_elite: bool,
    run_info: RunInfo,
}

impl<'a> EvolutionContext<'a> {
    fn new(
        x_train: &'a Matrix,
        x_test: Option<&'a Matrix>,
        y_test: Option<&'a [f64]>,
        config: &'a GsgpConfig,
    ) -> Self {
        let test_elite = config.test_elite && x_test.is_some() && y_test.is_some();
        let eval_x_test = if test_elite { x_test } else { None };
        let eval_y_test = if test_elite { y_test } else { None };
        let effective_n_elites = if config.elitism { config.n_elites } else { 0 };

        Self {
            x_train,
            x_test: eval_x_test,
            y_test: eval_y_test,
            spec: TreeSpec {
                functions: &config.tree_functions,
                n_features: x_train.n_cols(),
                constants: &config.tree_constants,
                prob_const: config.prob_const,
            },
            config,
            effective_n_elites,
            test_elite,
            run_info: RunInfo {
                algo: ALGO_NAME.to_string(),
                run_id: new_run_id(config.seed),
                dataset_name: config.dataset_name.clone(),
            },
        }
    }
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

fn unevaluated_tree(
    structure: Option<GsgpStructure>,
    train_semantics: Vec<f64>,
    test_semantics: Option<Vec<f64>>,
    nodes: usize,
    depth: usize,
) -> GsgpTree {
    GsgpTree {
        structure,
        train_semantics: Arc::new(train_semantics),
        test_semantics: test_semantics.map(Arc::new),
        nodes,
        depth,
        fitness: None,
        test_fitness: None,
    }
}

fn initialize_population<R: Rng>(
    ctx: &EvolutionContext<'_>,
    pool: Option<&rayon::ThreadPool>,
    rng: &mut R,
) -> Result<Vec<GsgpTree>> {
    let base_trees = initialize_trees(
        ctx.config.initializer,
        ctx.config.pop_size,
        ctx.config.init_depth,
        &ctx.spec,
        rng,
    );

    let build_one = |expr: ExprNode| -> Result<GsgpTree> {
        let train_semantics = expr.eval(ctx.x_train)?;
        let test_semantics = match ctx.x_test {
            Some(xt) => Some(expr.eval(xt)?),
            None => None,
        };
        let nodes = expr.node_count();
        let depth = expr.depth();
        let structure = ctx
            .config
            .reconstruct
            .then(|| Arc::new(GsgpNode::Base(expr)));
        Ok(unevaluated_tree(
            structure,
            train_semantics,
            test_semantics,
            nodes,
            depth,
        ))
    };

    match pool {
        Some(p) => p.install(|| base_trees.into_par_iter().map(build_one).collect()),
        None => base_trees.into_iter().map(build_one).collect(),
    }
}

fn evaluate_population(
    population: &mut [GsgpTree],
    y_train: &[f64],
    metric: &FitnessMetric,
    pool: Option<&rayon::ThreadPool>,
) -> Vec<f64> {
    let eval_one = |ind: &mut GsgpTree| {
        let fit = evaluate_fitness(metric, y_train, &ind.train_semantics);
        ind.fitness = Some(fit);
        fit
    };

    match pool {
        Some(p) => p.install(|| population.par_iter_mut().map(eval_one).collect()),
        None => population.iter_mut().map(eval_one).collect(),
    }
}

fn build_crossover_offspring<R: Rng>(
    ctx: &EvolutionContext<'_>,
    p1: &GsgpTree,
    p2: &GsgpTree,
    rng: &mut R,
) -> Result<GsgpTree> {
    let r_tree = create_grow_random_tree(ctx.config.init_depth, &ctx.spec, true, rng);
    let r_train = r_tree.eval_logistic(ctx.x_train)?;
    let train_semantics =
        geometric_crossover_semantics(&p1.train_semantics, &p2.train_semantics, &r_train);

    let test_semantics = match ctx.x_test {
        Some(xt) => Some(geometric_crossover_semantics(
            parent_test_semantics(p1),
            parent_test_semantics(p2),
            &r_tree.eval_logistic(xt)?,
        )),
        None => None,
    };

    let (nodes, depth) = crossover_size(
        p1.nodes,
        p1.depth,
        p2.nodes,
        p2.depth,
        r_tree.node_count(),
        r_tree.depth(),
    );
    let structure = ctx.config.reconstruct.then(|| {
        Arc::new(GsgpNode::Crossover {
            parent1: parent_structure(p1),
            parent2: parent_structure(p2),
            random_tree: r_tree,
        })
    });

    Ok(unevaluated_tree(
        structure,
        train_semantics,
        test_semantics,
        nodes,
        depth,
    ))
}

fn eval_two_tree_mutation(
    parent_sem: &[f64],
    r1: &ExprNode,
    r2: &ExprNode,
    x: &Matrix,
    ms: f64,
    product: bool,
) -> Result<Vec<f64>> {
    let s1 = r1.eval_logistic(x)?;
    let s2 = r2.eval_logistic(x)?;
    Ok(apply_two_tree_mutation(parent_sem, &s1, &s2, ms, product))
}

fn build_two_tree_mutation_offspring<R: Rng>(
    ctx: &EvolutionContext<'_>,
    parent: &GsgpTree,
    ms: f64,
    product: bool,
    rng: &mut R,
) -> Result<GsgpTree> {
    let r1 = create_grow_random_tree(ctx.config.init_depth, &ctx.spec, true, rng);
    let r2 = create_grow_random_tree(ctx.config.init_depth, &ctx.spec, true, rng);
    let train_semantics =
        eval_two_tree_mutation(&parent.train_semantics, &r1, &r2, ctx.x_train, ms, product)?;
    let test_semantics = match ctx.x_test {
        Some(xt) => Some(eval_two_tree_mutation(
            parent_test_semantics(parent),
            &r1,
            &r2,
            xt,
            ms,
            product,
        )?),
        None => None,
    };

    let (nodes, depth) = two_tree_mutation_size(
        parent.nodes,
        parent.depth,
        r1.node_count(),
        r1.depth(),
        r2.node_count(),
        r2.depth(),
    );
    let structure = ctx.config.reconstruct.then(|| {
        Arc::new(GsgpNode::MutationTwoTrees {
            parent: parent_structure(parent),
            r1,
            r2,
            ms,
            product,
        })
    });

    Ok(unevaluated_tree(
        structure,
        train_semantics,
        test_semantics,
        nodes,
        depth,
    ))
}

fn build_one_tree_mutation_offspring<R: Rng>(
    ctx: &EvolutionContext<'_>,
    parent: &GsgpTree,
    ms: f64,
    product: bool,
    rng: &mut R,
) -> Result<GsgpTree> {
    let r1 = create_grow_random_tree(ctx.config.init_depth, &ctx.spec, true, rng);
    let s1_train = r1.eval(ctx.x_train)?;

    let train_semantics = apply_one_tree_mutation(&parent.train_semantics, &s1_train, ms, product);
    let test_semantics = match ctx.x_test {
        Some(xt) => Some(apply_one_tree_mutation(
            parent_test_semantics(parent),
            &r1.eval(xt)?,
            ms,
            product,
        )),
        None => None,
    };

    let (nodes, depth) =
        one_tree_mutation_size(parent.nodes, parent.depth, r1.node_count(), r1.depth());
    let structure = ctx.config.reconstruct.then(|| {
        Arc::new(GsgpNode::MutationOneTree {
            parent: parent_structure(parent),
            r1,
            ms,
            product,
        })
    });

    Ok(unevaluated_tree(
        structure,
        train_semantics,
        test_semantics,
        nodes,
        depth,
    ))
}

fn build_mutation_offspring<R: Rng>(
    ctx: &EvolutionContext<'_>,
    parent: &GsgpTree,
    rng: &mut R,
) -> Result<GsgpTree> {
    let ms = sample_uniform(ctx.config.ms_lower, ctx.config.ms_upper, rng);

    match ctx.config.mutator {
        GsgpMutator::StandardTwoTrees | GsgpMutator::ProductTwoTrees => {
            let product = matches!(ctx.config.mutator, GsgpMutator::ProductTwoTrees);
            build_two_tree_mutation_offspring(ctx, parent, ms, product, rng)
        }
        GsgpMutator::StandardOneTree | GsgpMutator::ProductOneTree => {
            let product = matches!(ctx.config.mutator, GsgpMutator::ProductOneTree);
            build_one_tree_mutation_offspring(ctx, parent, ms, product, rng)
        }
    }
}

fn breed_generation<R: Rng>(
    ctx: &EvolutionContext<'_>,
    population: &[GsgpTree],
    fits: &[f64],
    elites: &[GsgpTree],
    rng: &mut R,
) -> Result<Vec<GsgpTree>> {
    let config = ctx.config;
    let mut offs_pop = Vec::with_capacity(config.pop_size);
    if config.elitism {
        offs_pop.extend(elites.iter().cloned());
    }

    while offs_pop.len() < config.pop_size {
        let offspring = if rng.gen::<f64>() < config.p_xo {
            let (p1_idx, p2_idx) =
                select_distinct_parents(fits, config.tournament_size, config.minimization, rng);
            build_crossover_offspring(ctx, &population[p1_idx], &population[p2_idx], rng)?
        } else {
            let p1_idx =
                tournament_select_index(fits, config.tournament_size, config.minimization, rng);
            build_mutation_offspring(ctx, &population[p1_idx], rng)?
        };
        offs_pop.push(offspring);
    }

    offs_pop.truncate(config.pop_size);
    Ok(offs_pop)
}

fn select_elites_and_test(
    ctx: &EvolutionContext<'_>,
    population: &mut [GsgpTree],
    fits: &[f64],
) -> Result<(Vec<GsgpTree>, GsgpTree)> {
    let (elite_indices, best_idx) =
        get_best_indices(fits, ctx.effective_n_elites, ctx.config.minimization);
    if let Some(yt) = ctx.y_test {
        population[best_idx].evaluate(&ctx.config.fitness_function, yt, true)?;
    }
    let elites: Vec<GsgpTree> = elite_indices
        .into_iter()
        .map(|idx| population[idx].clone())
        .collect();
    let elite = population[best_idx].clone();
    Ok((elites, elite))
}

fn compute_diversity_metrics(
    log_level: LogLevel,
    population: &[GsgpTree],
    fits: &[f64],
) -> (Option<f64>, Option<f64>) {
    if !matches!(log_level, LogLevel::Diversity | LogLevel::Full) {
        return (None, None);
    }
    let sem_slices: Vec<&[f64]> = population
        .iter()
        .map(|ind| ind.train_semantics.as_slice())
        .collect();
    (
        Some(gsgp_pop_div_from_vectors(&sem_slices)),
        Some(std_dev(fits)),
    )
}

fn write_generation_log(
    ctx: &EvolutionContext<'_>,
    generation: usize,
    timing: f64,
    population: &[GsgpTree],
    fits: &[f64],
    elite: &GsgpTree,
) -> Result<()> {
    let config = ctx.config;
    let Some(log_path) = config
        .log_path
        .as_deref()
        .filter(|_| config.log_level != LogLevel::None)
    else {
        return Ok(());
    };

    let pop_nodes = population
        .iter()
        .fold(0usize, |acc, ind| acc.saturating_add(ind.nodes));
    let (diversity, fit_std) = compute_diversity_metrics(config.log_level, population, fits);

    let include_population = matches!(config.log_level, LogLevel::Population | LogLevel::Full);
    let all_nodes: Option<Vec<usize>> =
        include_population.then(|| population.iter().map(|ind| ind.nodes).collect());
    let all_fits = include_population.then_some(fits);

    let entry = GenerationLog {
        seed: config.seed,
        generation,
        elite_fit: elite.fitness.unwrap_or(f64::NAN),
        timing,
        pop_nodes,
        elite_test_fit: elite.test_fitness,
        elite_nodes: elite.nodes,
        diversity,
        fit_std,
        all_nodes: all_nodes.as_deref(),
        all_fits,
    };
    log_generation(log_path, config.log_level, &ctx.run_info, &entry)
}

fn log_and_report(
    ctx: &EvolutionContext<'_>,
    generation: usize,
    timing: f64,
    population: &[GsgpTree],
    fits: &[f64],
    elite: &GsgpTree,
) -> Result<()> {
    write_generation_log(ctx, generation, timing, population, fits, elite)?;

    if ctx.config.verbose {
        verbose_reporter(
            &ctx.config.dataset_name,
            generation,
            elite.fitness.unwrap_or(f64::NAN),
            elite.test_fitness,
            timing,
            elite.nodes,
        );
    }

    Ok(())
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

    let ctx = EvolutionContext::new(x_train, x_test, y_test, config);
    let pool = build_thread_pool(config.n_jobs)?;
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);

    let gen0_start = Instant::now();
    let mut population = initialize_population(&ctx, pool.as_ref(), &mut rng)?;
    let mut fits = evaluate_population(
        &mut population,
        y_train,
        &config.fitness_function,
        pool.as_ref(),
    );
    let gen0_timing = gen0_start.elapsed().as_secs_f64();

    let (mut elites, mut elite) = select_elites_and_test(&ctx, &mut population, &fits)?;
    log_and_report(&ctx, 0, gen0_timing, &population, &fits, &elite)?;

    for generation in 1..=config.n_iter {
        let gen_start = Instant::now();
        let mut offs_pop = breed_generation(&ctx, &population, &fits, &elites, &mut rng)?;
        fits = evaluate_population(
            &mut offs_pop,
            y_train,
            &config.fitness_function,
            pool.as_ref(),
        );
        population = offs_pop;
        let timing = gen_start.elapsed().as_secs_f64();

        (elites, elite) = select_elites_and_test(&ctx, &mut population, &fits)?;
        log_and_report(&ctx, generation, timing, &population, &fits, &elite)?;
    }

    write_settings_if_enabled(config, &ctx.run_info, ctx.effective_n_elites, ctx.test_elite)?;
    Ok(elite)
}
