use super::config::{settings_record, GpConfig, ALGO_NAME};
use super::individual::GpIndividual;
use super::population::{gp_min_cache_entry_bytes, GpEvalCounts, GpEvalScratch, GpPopulation};
use crate::algorithms::common::{
    active_log_path, effective_elites, report_generation, resolve_test_pair,
    write_settings_if_logged, BoundedExprCache, EarlyStoppingState, GenerationReport,
    GenerationStats, ReportConfig, ResolvedTrainingSplit, RunStats, ScratchPool,
    GP_FIT_CACHE_MIN_ROWS,
};
use crate::diversity::niche_entropy;
use crate::fitness::PreparedMetric;
use crate::logger::{GenerationLogWriter, RunInfo};
use crate::selection::{
    get_best_indices, select_distinct_parents, select_distinct_parents_with_size,
    tournament_select_index, tournament_select_index_with_size,
};
use crate::tree::f32_eval::MatrixF32;
use crate::tree::{
    crossover_trees, crossover_trees_bounded_counted, initialize_trees_with_options,
    mutate_tree_subtree_bounded_counted_with_options, mutate_tree_subtree_with_options,
    EvalScratch, ExprKey, ExprNode, TreeGrowOptions, TreeSpec,
};
use crate::types::{FunctionOp, Matrix, Precision, Result, CLAMP_MAX, CLAMP_MIN};
use crate::utils::{cached_thread_pool, new_run_id};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const NICHE_ENTROPY_BINS: usize = 10;
const MAX_OPERATOR_RETRIES: usize = 64;
const FIT_CACHE_MAX_ENTRIES: usize = 32_768;

/// Read-only per-generation best-individual snapshot passed to [`gp_with_observer`].
#[derive(Debug, Clone, Copy)]
pub struct GpGenerationSnapshot<'a> {
    /// Generation index (`0` for initialization, `1..=n_iter` for evolution).
    pub generation: usize,
    /// Best individual in this generation.
    pub elite: &'a GpIndividual,
    /// Test fitness evaluated for `elite` on this generation, if test evaluation is active.
    pub elite_test_fitness: Option<f64>,
    /// Clamped test predictions `P(x_test)` for `elite`, populated whenever test evaluation is active.
    pub elite_test_predictions: Option<&'a [f64]>,
    /// Total node count summed across all individuals in this generation's population.
    pub pop_nodes: usize,
    /// Number of individuals in this generation's population.
    pub pop_size: usize,
    /// Elapsed wall-clock time in seconds for this generation.
    pub elapsed_secs: f64,
}

struct RunContext<'a> {
    x_train: &'a Matrix,
    x_train_f32: Option<MatrixF32>,
    y_train: &'a [f64],
    test_pair: Option<(&'a Matrix, &'a [f64])>,
    train_metric: PreparedMetric<'a>,
    test_metric: Option<PreparedMetric<'a>>,
    n_elites: usize,
    config: &'a GpConfig,
    spec: TreeSpec<'a>,
    run_info: RunInfo,
    log_path: Option<&'a Path>,
    needs_per_gen_test: bool,
    collect_test_preds: bool,
    pool: Option<Arc<rayon::ThreadPool>>,
}

impl<'a> RunContext<'a> {
    fn new(
        x_train: &'a Matrix,
        y_train: &'a [f64],
        x_test: Option<&'a Matrix>,
        y_test: Option<&'a [f64]>,
        config: &'a GpConfig,
        record_test: bool,
    ) -> Result<Self> {
        let test_pair = resolve_test_pair(config.test_elite, x_test, y_test);
        let train_metric = PreparedMetric::prepare(&config.fitness_function, y_train);
        let test_metric =
            test_pair.map(|(_, yt)| PreparedMetric::prepare(&config.fitness_function, yt));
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
        let needs_per_gen_test =
            test_pair.is_some() && (config.verbose || log_path.is_some() || record_test);
        let collect_test_preds = test_pair.is_some() && record_test;
        let pool = cached_thread_pool(config.n_jobs)?;
        let x_train_f32 =
            (config.precision == Precision::F32).then(|| MatrixF32::from_f64(x_train));

        Ok(Self {
            x_train,
            x_train_f32,
            y_train,
            test_pair,
            train_metric,
            test_metric,
            n_elites,
            config,
            spec,
            run_info,
            log_path,
            needs_per_gen_test,
            collect_test_preds,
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

/// Selected parents for each population slot, and the elite slot per generation.
#[derive(Default)]
pub struct Pedigree {
    /// Generation zero has no parents. A single parent occupies both slots.
    pub parents: Vec<Vec<[usize; 2]>>,
    /// Elite indices into each population.
    pub best: Vec<usize>,
}

/// Trace GP parent selection with an optional per-node tournament penalty.
pub fn gp_pedigree(
    x: &Matrix,
    y: &[f64],
    config: &GpConfig,
    penalty: f64,
    mut observer: impl FnMut(GpGenerationSnapshot<'_>),
) -> Result<Pedigree> {
    if !penalty.is_finite() || penalty < 0.0 || !config.minimization {
        return Err(crate::SlimError::InvalidConfig(
            "expected nonnegative penalty and minimization".into(),
        ));
    }
    let mut trace = Pedigree::default();
    gp_inner(
        x,
        y,
        None,
        None,
        None,
        config,
        false,
        false,
        |snap, _| {
            observer(snap);
            ControlFlow::Continue(())
        },
        Some((penalty, &mut trace)),
    )?;
    Ok(trace)
}

#[derive(Debug, Clone, Copy, Default)]
struct GpBreedStats {
    retries: usize,
    fallbacks: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_gp_generation_stats(
    generation: usize,
    nominal_slots: usize,
    copies: usize,
    breed_stats: GpBreedStats,
    eval_counts: GpEvalCounts,
    n_train: usize,
    elite_nodes: usize,
    pop_nodes: usize,
    fit_cache: &BoundedExprCache<f64>,
    elapsed_secs: f64,
) -> GenerationStats {
    GenerationStats {
        generation,
        nominal_slots,
        generated_candidates: nominal_slots,
        evaluations: eval_counts.evaluations,
        sample_cases: eval_counts.evaluations.saturating_mul(n_train),
        cache_hits: eval_counts.cache_hits,
        duplicate_candidates: eval_counts.duplicate_candidates,
        copies,
        retries: breed_stats.retries,
        fallbacks: breed_stats.fallbacks,
        unique_graph_nodes: elite_nodes,
        expanded_nodes: elite_nodes,
        pop_nodes,
        cache_entries: fit_cache.len(),
        cache_bytes: fit_cache.bytes(),
        cache_saturated: fit_cache.is_saturated(gp_min_cache_entry_bytes()),
        elapsed_secs,
    }
}

#[allow(clippy::too_many_arguments)]
fn gp_inner<F>(
    x_train: &Matrix,
    y_train: &[f64],
    validation_data: Option<(&Matrix, &[f64])>,
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GpConfig,
    record_test: bool,
    collect_stats: bool,
    mut observer: F,
    mut study: Option<(f64, &mut Pedigree)>,
) -> Result<(GpIndividual, RunStats)>
where
    F: FnMut(GpGenerationSnapshot<'_>, &GenerationStats) -> ControlFlow<()>,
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
    let (eff_x_train, eff_y_train, val_pair) = training_split.parts();

    let ctx = RunContext::new(
        eff_x_train,
        eff_y_train,
        x_test,
        y_test,
        config,
        record_test,
    )?;
    let val_metric = val_pair.map(|(_, yv)| PreparedMetric::prepare(&config.fitness_function, yv));
    let mut es_state = EarlyStoppingState::new(
        &config.early_stopping,
        config.minimization,
        val_pair.is_some(),
    );

    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut fit_cache = if eff_x_train.n_rows() >= GP_FIT_CACHE_MIN_ROWS {
        BoundedExprCache::<f64>::new(
            FIT_CACHE_MAX_ENTRIES,
            BoundedExprCache::<f64>::DEFAULT_MAX_BYTES,
        )
    } else {
        BoundedExprCache::new(0, 0)
    };
    let mut eval_scratch = ScratchPool::<GpEvalScratch>::new();
    let mut test_scratch = EvalScratch::new();
    let mut test_pred_buf = Vec::new();
    let mut last_test_expr: Option<ExprKey> = None;
    let mut val_scratch = EvalScratch::new();
    let mut val_pred_buf = Vec::new();
    let mut best_val_elite: Option<GpIndividual> = None;
    let mut log_writer = match ctx.log_path {
        Some(path) => GenerationLogWriter::open(path, config.log_level)?,
        None => None,
    };
    let mut run_stats = RunStats::default();
    let empty_stats = GenerationStats::default();

    let (mut population, init_elapsed, gen0_eval_counts) =
        initialize_population(&ctx, &mut fit_cache, &mut eval_scratch, &mut rng)?;
    let (mut elite_indices, mut best_idx) =
        get_best_indices(&population.fit, ctx.n_elites, ctx.config.minimization);

    let (gen0_has_test_preds, gen0_should_stop) =
        if let (Some((x_val, y_val)), Some(vm)) = (val_pair, val_metric.as_ref()) {
            let gen0_best = &population.individuals[best_idx];
            gen0_best.check_n_features(x_val)?;
            gen0_best
                .expr
                .eval_into(x_val, &mut val_scratch, &mut val_pred_buf)?;
            let val_fit = vm.evaluate(y_val, &val_pred_buf);
            let (_, should_stop) = es_state.record_generation(0, val_fit);
            let mut cand = gen0_best.clone();
            let has_preds = prepare_elite_test(
                &mut cand,
                &ctx,
                &mut test_scratch,
                &mut test_pred_buf,
                &mut last_test_expr,
            )?;
            best_val_elite = Some(cand);
            (has_preds, should_stop)
        } else {
            let (_, should_stop) = es_state.record_generation(0, population.fit[best_idx]);
            let has_preds = prepare_elite_test(
                &mut population.individuals[best_idx],
                &ctx,
                &mut test_scratch,
                &mut test_pred_buf,
                &mut last_test_expr,
            )?;
            (has_preds, should_stop)
        };

    {
        let reported_elite = best_val_elite
            .as_ref()
            .unwrap_or(&population.individuals[best_idx]);
        emit_generation_report(
            0,
            reported_elite,
            &population,
            init_elapsed,
            &ctx,
            log_writer.as_mut(),
        )?;
        let gen0_stats = if collect_stats {
            let stats = build_gp_generation_stats(
                0,
                config.pop_size,
                0,
                GpBreedStats::default(),
                gen0_eval_counts,
                eff_x_train.n_rows(),
                reported_elite.node_count,
                population.nodes_count,
                &fit_cache,
                init_elapsed,
            );
            run_stats.generations.push(stats.clone());
            Some(stats)
        } else {
            None
        };
        let gen0_snap = GpGenerationSnapshot {
            generation: 0,
            elite: reported_elite,
            elite_test_fitness: reported_elite.test_fitness,
            elite_test_predictions: gen0_has_test_preds.then_some(test_pred_buf.as_slice()),
            pop_nodes: population.nodes_count,
            pop_size: population.individuals.len(),
            elapsed_secs: init_elapsed,
        };
        let flow = observer(gen0_snap, gen0_stats.as_ref().unwrap_or(&empty_stats));

        if let Some((_, trace)) = &mut study {
            trace.best.push(best_idx);
            trace.parents.push(Vec::new());
        }

        if !gen0_should_stop && flow.is_continue() {
            let extra_penalty = study.as_ref().map_or(0.0, |(p, _)| *p);
            let effective_parsimony = config.parsimony_coefficient + extra_penalty;

            for generation in 1..=config.n_iter {
                if let Some((_, trace)) = &mut study {
                    trace.parents.push(if config.elitism {
                        elite_indices.iter().map(|&i| [i, i]).collect()
                    } else {
                        Vec::new()
                    });
                }
                let elites = if config.elitism {
                    elite_indices
                        .iter()
                        .map(|&idx| population.individuals[idx].clone())
                        .collect()
                } else {
                    Vec::new()
                };
                let n_elites_copied = elites.len();
                let (next_pop, gen_elapsed, gen_eval_counts, breed_stats) = evolve_generation(
                    &population,
                    elites,
                    effective_parsimony,
                    &ctx,
                    &mut fit_cache,
                    &mut eval_scratch,
                    &mut rng,
                    study
                        .as_mut()
                        .and_then(|(_, trace)| trace.parents.last_mut()),
                )?;
                population = next_pop;
                let (next_elites, next_best) =
                    get_best_indices(&population.fit, ctx.n_elites, ctx.config.minimization);
                elite_indices = next_elites;
                best_idx = next_best;
                if let Some((_, trace)) = &mut study {
                    trace.best.push(best_idx);
                }

                let (gen_has_test_preds, should_stop) =
                    if let (Some((x_val, y_val)), Some(vm)) = (val_pair, val_metric.as_ref()) {
                        let gen_best = &population.individuals[best_idx];
                        gen_best.check_n_features(x_val)?;
                        gen_best
                            .expr
                            .eval_into(x_val, &mut val_scratch, &mut val_pred_buf)?;
                        let val_fit = vm.evaluate(y_val, &val_pred_buf);
                        let (is_new_best, should_stop) =
                            es_state.record_generation(generation, val_fit);
                        if is_new_best {
                            let mut cand = gen_best.clone();
                            let has_preds = prepare_elite_test(
                                &mut cand,
                                &ctx,
                                &mut test_scratch,
                                &mut test_pred_buf,
                                &mut last_test_expr,
                            )?;
                            best_val_elite = Some(cand);
                            (has_preds, should_stop)
                        } else {
                            (
                                ctx.collect_test_preds && ctx.test_pair.is_some(),
                                should_stop,
                            )
                        }
                    } else {
                        let (_, should_stop) =
                            es_state.record_generation(generation, population.fit[best_idx]);
                        let has_preds = prepare_elite_test(
                            &mut population.individuals[best_idx],
                            &ctx,
                            &mut test_scratch,
                            &mut test_pred_buf,
                            &mut last_test_expr,
                        )?;
                        (has_preds, should_stop)
                    };

                let reported_elite = best_val_elite
                    .as_ref()
                    .unwrap_or(&population.individuals[best_idx]);
                emit_generation_report(
                    generation,
                    reported_elite,
                    &population,
                    gen_elapsed,
                    &ctx,
                    log_writer.as_mut(),
                )?;
                let gen_stats = if collect_stats {
                    let nominal_slots = config.pop_size.saturating_sub(n_elites_copied);
                    let copies = n_elites_copied.saturating_add(breed_stats.fallbacks);
                    let stats = build_gp_generation_stats(
                        generation,
                        nominal_slots,
                        copies,
                        breed_stats,
                        gen_eval_counts,
                        eff_x_train.n_rows(),
                        reported_elite.node_count,
                        population.nodes_count,
                        &fit_cache,
                        gen_elapsed,
                    );
                    run_stats.generations.push(stats.clone());
                    Some(stats)
                } else {
                    None
                };
                let snap = GpGenerationSnapshot {
                    generation,
                    elite: reported_elite,
                    elite_test_fitness: reported_elite.test_fitness,
                    elite_test_predictions: gen_has_test_preds.then_some(test_pred_buf.as_slice()),
                    pop_nodes: population.nodes_count,
                    pop_size: population.individuals.len(),
                    elapsed_secs: gen_elapsed,
                };
                let step = observer(snap, gen_stats.as_ref().unwrap_or(&empty_stats));
                if should_stop || step.is_break() {
                    break;
                }
            }
        }
    }

    let mut elite = best_val_elite.unwrap_or_else(|| population.individuals.swap_remove(best_idx));
    if let (Some((x_test, y_test)), Some(test_metric)) = (ctx.test_pair, ctx.test_metric.as_ref()) {
        if elite.test_fitness.is_none() {
            elite.evaluate_prepared(
                test_metric,
                x_test,
                y_test,
                true,
                &mut test_scratch,
                &mut test_pred_buf,
            )?;
        }
    }
    elite.n_features = Some(eff_x_train.n_cols());

    if let Some(mut writer) = log_writer {
        writer.flush()?;
    }

    let settings = settings_record(config, ctx.n_elites, ctx.test_pair.is_some());
    write_settings_if_logged(
        ctx.log_path,
        config.log_level,
        &ctx.run_info.run_id,
        &settings,
    )?;

    es_state.apply_to_run_stats(&mut run_stats);
    Ok((elite, run_stats))
}

/// Runs Standard Genetic Programming and returns the best individual from the final generation.
///
/// The returned elite has [`GpIndividual::n_features`] populated from `x_train.n_cols()` so
/// subsequent calls to [`GpIndividual::predict`] validate feature dimensionality.
///
/// # Errors
///
/// Returns [`crate::SlimError::ShapeMismatch`] or [`crate::SlimError::InvalidInput`] if dataset
/// shapes or values are invalid, [`crate::SlimError::InvalidConfig`] if `config` fails
/// [`GpConfig::validate`], or [`crate::SlimError::Io`] / [`crate::SlimError::Serialization`] if
/// logging fails.
pub fn gp(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GpConfig,
) -> Result<GpIndividual> {
    gp_inner(
        x_train,
        y_train,
        None,
        x_test,
        y_test,
        config,
        false,
        false,
        |_, _| ControlFlow::Continue(()),
        None,
    )
    .map(|(elite, _)| elite)
}

/// Runs Standard Genetic Programming and invokes `observer` sequentially after each generation `0..=n_iter`.
///
/// Produces bit-identical evolution and final elite to [`gp`], including across `n_jobs = 1`
/// and `n_jobs > 1`. When test evaluation is active (`config.test_elite && x_test.is_some() &&
/// y_test.is_some()`), populates both [`GpGenerationSnapshot::elite_test_fitness`] and
/// [`GpGenerationSnapshot::elite_test_predictions`] (bit-identical to `elite.predict(x_test)`).
///
/// # Errors
///
/// Returns [`crate::SlimError::ShapeMismatch`] or [`crate::SlimError::InvalidInput`] if dataset
/// shapes or values are invalid, [`crate::SlimError::InvalidConfig`] if `config` fails
/// [`GpConfig::validate`], or [`crate::SlimError::Io`] / [`crate::SlimError::Serialization`] if
/// logging fails.
pub fn gp_with_observer<F>(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GpConfig,
    mut observer: F,
) -> Result<GpIndividual>
where
    F: FnMut(GpGenerationSnapshot<'_>),
{
    gp_inner(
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
        None,
    )
    .map(|(elite, _)| elite)
}

/// Runs Standard Genetic Programming and returns `(elite, RunStats)` covering all completed generations.
pub fn gp_with_stats(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GpConfig,
) -> Result<(GpIndividual, RunStats)> {
    gp_inner(
        x_train,
        y_train,
        None,
        x_test,
        y_test,
        config,
        false,
        true,
        |_, _| ControlFlow::Continue(()),
        None,
    )
}

/// Runs Standard Genetic Programming, invoking `observer` with both snapshot and [`GenerationStats`]
/// after each generation `0..=n_iter` until completion or `ControlFlow::Break(())`.
pub fn gp_with_observer_and_stats<F>(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GpConfig,
    observer: F,
) -> Result<(GpIndividual, RunStats)>
where
    F: FnMut(GpGenerationSnapshot<'_>, &GenerationStats) -> ControlFlow<()>,
{
    gp_inner(
        x_train, y_train, None, x_test, y_test, config, true, true, observer, None,
    )
}

/// Runs Standard Genetic Programming with an optional pre-split validation set, invoking
/// `observer` with both snapshot and [`GenerationStats`] after each generation until completion,
/// early stopping, or `ControlFlow::Break(())`.
pub fn gp_with_validation_and_observer_and_stats<F>(
    x_train: &Matrix,
    y_train: &[f64],
    validation_data: Option<(&Matrix, &[f64])>,
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GpConfig,
    observer: F,
) -> Result<(GpIndividual, RunStats)>
where
    F: FnMut(GpGenerationSnapshot<'_>, &GenerationStats) -> ControlFlow<()>,
{
    gp_inner(
        x_train,
        y_train,
        validation_data,
        x_test,
        y_test,
        config,
        true,
        true,
        observer,
        None,
    )
}

fn initialize_population<R: Rng>(
    ctx: &RunContext<'_>,
    fit_cache: &mut BoundedExprCache<f64>,
    eval_scratch: &mut ScratchPool<GpEvalScratch>,
    rng: &mut R,
) -> Result<(GpPopulation, f64, GpEvalCounts)> {
    let start = Instant::now();
    let initial_trees = initialize_trees_with_options(
        ctx.config.initializer,
        ctx.config.pop_size,
        ctx.config.init_depth,
        &ctx.spec,
        ctx.config.grow_options(),
        rng,
    );
    let mut population = GpPopulation::new(
        initial_trees
            .into_iter()
            .map(GpIndividual::from_expr)
            .collect(),
    );
    let counts = population.evaluate_cached_with_f32(
        &ctx.train_metric,
        ctx.x_train,
        ctx.x_train_f32.as_ref(),
        ctx.y_train,
        ctx.pool.as_deref(),
        fit_cache,
        eval_scratch,
    )?;
    let elapsed = start.elapsed().as_secs_f64();
    Ok((population, elapsed, counts))
}

fn prepare_elite_test(
    best: &mut GpIndividual,
    ctx: &RunContext<'_>,
    test_scratch: &mut EvalScratch,
    test_pred_buf: &mut Vec<f64>,
    last_test_expr: &mut Option<ExprKey>,
) -> Result<bool> {
    let mut has_test_preds = false;
    if ctx.collect_test_preds {
        if let (Some((x_test, y_test)), Some(test_metric)) =
            (ctx.test_pair, ctx.test_metric.as_ref())
        {
            best.check_n_features(x_test)?;
            let same_as_cached = last_test_expr
                .as_ref()
                .is_some_and(|prev| prev == ExprKey::from_ref(&best.expr));
            if !same_as_cached {
                best.expr.eval_into(x_test, test_scratch, test_pred_buf)?;
                *last_test_expr = Some(ExprKey(best.expr.clone()));
            }
            if best.test_fitness.is_none() {
                best.test_fitness = Some(test_metric.evaluate(y_test, test_pred_buf));
            }
            has_test_preds = true;
        }
    } else if ctx.needs_per_gen_test && best.test_fitness.is_none() {
        if let (Some((x_test, y_test)), Some(test_metric)) =
            (ctx.test_pair, ctx.test_metric.as_ref())
        {
            best.evaluate_prepared(
                test_metric,
                x_test,
                y_test,
                true,
                test_scratch,
                test_pred_buf,
            )?;
        }
    }

    Ok(has_test_preds)
}

#[allow(clippy::too_many_arguments)]
fn evolve_generation<R: Rng>(
    population: &GpPopulation,
    elites: Vec<GpIndividual>,
    parsimony_coeff: f64,
    ctx: &RunContext<'_>,
    fit_cache: &mut BoundedExprCache<f64>,
    eval_scratch: &mut ScratchPool<GpEvalScratch>,
    rng: &mut R,
    parents: Option<&mut Vec<[usize; 2]>>,
) -> Result<(GpPopulation, f64, GpEvalCounts, GpBreedStats)> {
    let gen_start = Instant::now();
    let (mut next_pop, breed_stats) = breed_population(
        population,
        elites,
        parsimony_coeff,
        ctx.config,
        &ctx.spec,
        rng,
        parents,
    );
    let eval_counts = next_pop.evaluate_cached_with_f32(
        &ctx.train_metric,
        ctx.x_train,
        ctx.x_train_f32.as_ref(),
        ctx.y_train,
        ctx.pool.as_deref(),
        fit_cache,
        eval_scratch,
    )?;
    let gen_elapsed = gen_start.elapsed().as_secs_f64();
    Ok((next_pop, gen_elapsed, eval_counts, breed_stats))
}

fn compute_covariant_parsimony_coeff(
    fits: &[f64],
    individuals: &[GpIndividual],
    minimization: bool,
) -> f64 {
    let mut m = 0usize;
    let mut sum_l = 0.0_f64;
    let mut sum_f = 0.0_f64;
    let mut max_abs_f = 0.0_f64;
    let mut min_f = f64::INFINITY;
    let mut max_f = f64::NEG_INFINITY;

    for (&fit, ind) in fits.iter().zip(individuals) {
        if fit.is_finite() {
            m += 1;
            sum_l += ind.node_count as f64;
            sum_f += fit;
            max_abs_f = max_abs_f.max(fit.abs());
            if fit < min_f {
                min_f = fit;
            }
            if fit > max_f {
                max_f = fit;
            }
        }
    }

    // Exact constant-fitness short-circuit prevents spurious 1-ULP mean rounding noise.
    if m < 2 || max_abs_f == 0.0 || min_f == max_f {
        return 0.0;
    }

    let m_f = m as f64;
    let mean_l = sum_l / m_f;
    let mean_f = if sum_f.is_finite() {
        sum_f / m_f
    } else {
        let scaled_sum_f: f64 = fits
            .iter()
            .filter(|&&fit| fit.is_finite())
            .map(|&fit| fit / max_abs_f)
            .sum();
        max_abs_f * (scaled_sum_f / m_f)
    };
    if !mean_f.is_finite() {
        return 0.0;
    }

    let mut scale_f = 0.0_f64;
    for &fit in fits {
        if fit.is_finite() {
            let dev = (fit - mean_f).abs();
            if !dev.is_finite() {
                scale_f = f64::INFINITY;
                break;
            }
            if dev > scale_f {
                scale_f = dev;
            }
        }
    }
    if scale_f == 0.0 {
        return 0.0;
    }

    let mut cov_lf_tilde = 0.0_f64;
    let mut var_l = 0.0_f64;

    if scale_f.is_finite() {
        for (&fit, ind) in fits.iter().zip(individuals) {
            if fit.is_finite() {
                let dl = (ind.node_count as f64) - mean_l;
                let df_tilde = (fit - mean_f) / scale_f;
                cov_lf_tilde += dl * df_tilde;
                var_l += dl * dl;
            }
        }
        if var_l <= 0.0 || !var_l.is_finite() || !cov_lf_tilde.is_finite() {
            return 0.0;
        }
        let slope = (cov_lf_tilde / var_l) * scale_f;
        let c_t = if minimization { -slope } else { slope };
        if c_t.is_finite() && c_t > 0.0 {
            c_t
        } else {
            0.0
        }
    } else {
        let mean_f_scaled = mean_f / max_abs_f;
        for (&fit, ind) in fits.iter().zip(individuals) {
            if fit.is_finite() {
                let dl = (ind.node_count as f64) - mean_l;
                let df_tilde = (fit / max_abs_f) - mean_f_scaled;
                cov_lf_tilde += dl * df_tilde;
                var_l += dl * dl;
            }
        }
        if var_l <= 0.0 || !var_l.is_finite() || !cov_lf_tilde.is_finite() {
            return 0.0;
        }
        let slope = (cov_lf_tilde / var_l) * max_abs_f;
        let c_t = if minimization { -slope } else { slope };
        if c_t.is_finite() && c_t > 0.0 {
            c_t
        } else {
            0.0
        }
    }
}

fn build_parsimony_selection_fits(
    fits: &[f64],
    individuals: &[GpIndividual],
    linear_coeff: f64,
    cov_coeff: f64,
    minimization: bool,
) -> Option<Vec<f64>> {
    if linear_coeff <= 0.0 && cov_coeff <= 0.0 {
        return None;
    }

    let max_nodes_f = individuals
        .iter()
        .map(|ind| ind.node_count)
        .max()
        .unwrap_or(0) as f64;
    let max_abs_fit = fits
        .iter()
        .filter(|f| f.is_finite())
        .fold(0.0_f64, |acc, &f| acc.max(f.abs()));
    let effective = linear_coeff + cov_coeff;
    let max_pen = effective * max_nodes_f;

    // Fast path: bit-exact unscaled evaluation whenever no finite score can overflow.
    if effective.is_finite()
        && max_pen.is_finite()
        && max_abs_fit <= f64::MAX * 0.25
        && max_pen <= f64::MAX * 0.25
    {
        return Some(
            fits.iter()
                .zip(individuals)
                .map(|(&fit, ind)| {
                    if !fit.is_finite() {
                        // Never turn -Inf/+Inf into NaN via Inf - Inf.
                        fit
                    } else {
                        let penalty = effective * (ind.node_count as f64);
                        if minimization {
                            fit + penalty
                        } else {
                            fit - penalty
                        }
                    }
                })
                .collect(),
        );
    }

    // Overflow-safe rescaling preserves exact relative ordering across all finite individuals.
    let max_c = linear_coeff.max(cov_coeff);
    let max_nodes_pos = max_nodes_f.max(1.0);
    let pen_scale = max_c * max_nodes_pos;
    if pen_scale.is_finite() {
        let s = max_abs_fit.max(pen_scale);
        let c_scaled = (linear_coeff / s) + (cov_coeff / s);
        Some(
            fits.iter()
                .zip(individuals)
                .map(|(&fit, ind)| {
                    if !fit.is_finite() {
                        fit
                    } else {
                        let fit_s = fit / s;
                        let pen_s = c_scaled * (ind.node_count as f64);
                        if minimization {
                            fit_s + pen_s
                        } else {
                            fit_s - pen_s
                        }
                    }
                })
                .collect(),
        )
    } else {
        // Even `max_c * max_nodes` overflows f64::MAX: divide sequentially by `max_c` then `max_nodes_pos`.
        let c_unit = (linear_coeff / max_c) + (cov_coeff / max_c);
        Some(
            fits.iter()
                .zip(individuals)
                .map(|(&fit, ind)| {
                    if !fit.is_finite() {
                        fit
                    } else {
                        let fit_s = (fit / max_c) / max_nodes_pos;
                        let pen_s = c_unit * ((ind.node_count as f64) / max_nodes_pos);
                        if minimization {
                            fit_s + pen_s
                        } else {
                            fit_s - pen_s
                        }
                    }
                })
                .collect(),
        )
    }
}

fn breed_population<R: Rng>(
    population: &GpPopulation,
    elites: Vec<GpIndividual>,
    parsimony_coeff: f64,
    config: &GpConfig,
    spec: &TreeSpec<'_>,
    rng: &mut R,
    mut parents: Option<&mut Vec<[usize; 2]>>,
) -> (GpPopulation, GpBreedStats) {
    let c_t = if config.covariant_parsimony {
        compute_covariant_parsimony_coeff(
            &population.fit,
            &population.individuals,
            config.minimization,
        )
    } else {
        0.0
    };
    let selection_fits = build_parsimony_selection_fits(
        &population.fit,
        &population.individuals,
        parsimony_coeff,
        c_t,
        config.minimization,
    );
    let fits_for_selection = selection_fits.as_deref().unwrap_or(&population.fit);
    let node_counts: Option<Vec<usize>> = if config.lexicographic_parsimony {
        Some(
            population
                .individuals
                .iter()
                .map(|ind| ind.node_count)
                .collect(),
        )
    } else {
        None
    };

    let mut offspring = Vec::with_capacity(config.pop_size);
    if config.elitism {
        offspring.extend(elites);
    }
    let mut stats = GpBreedStats::default();

    while offspring.len() < config.pop_size {
        let remaining = config.pop_size.saturating_sub(offspring.len());
        if rng.gen::<f64>() < config.p_xo {
            let (a, b, crossed, op_stats) = breed_crossover(
                population,
                fits_for_selection,
                node_counts.as_deref(),
                config,
                remaining > 1,
                rng,
                &mut offspring,
            );
            stats.retries = stats.retries.saturating_add(op_stats.retries);
            stats.fallbacks = stats.fallbacks.saturating_add(op_stats.fallbacks);
            if let Some(p) = &mut parents {
                if crossed {
                    p.resize(offspring.len(), [a, b]);
                } else {
                    p.push([a, a]);
                    if remaining > 1 {
                        p.push([b, b]);
                    }
                }
            }
        } else {
            let (a, op_stats) = breed_mutation(
                population,
                fits_for_selection,
                node_counts.as_deref(),
                config,
                spec,
                rng,
                &mut offspring,
            );
            stats.retries = stats.retries.saturating_add(op_stats.retries);
            stats.fallbacks = stats.fallbacks.saturating_add(op_stats.fallbacks);
            if let Some(p) = &mut parents {
                p.push([a, a]);
            }
        }
    }

    debug_assert_eq!(offspring.len(), config.pop_size);
    (GpPopulation::new(offspring), stats)
}

fn breed_crossover<R: Rng>(
    population: &GpPopulation,
    fits_for_selection: &[f64],
    node_counts: Option<&[usize]>,
    config: &GpConfig,
    need_second: bool,
    rng: &mut R,
    offspring: &mut Vec<GpIndividual>,
) -> (usize, usize, bool, GpBreedStats) {
    let (i1, i2) = match node_counts {
        Some(counts) => select_distinct_parents_with_size(
            fits_for_selection,
            counts,
            config.tournament_size,
            config.minimization,
            rng,
        ),
        None => select_distinct_parents(
            fits_for_selection,
            config.tournament_size,
            config.minimization,
            rng,
        ),
    };
    let (crossed, retries, fallbacks) = push_crossover_children(
        &population.individuals[i1],
        &population.individuals[i2],
        config.max_depth,
        need_second,
        rng,
        offspring,
    );
    (i1, i2, crossed, GpBreedStats { retries, fallbacks })
}

fn breed_mutation<R: Rng>(
    population: &GpPopulation,
    fits_for_selection: &[f64],
    node_counts: Option<&[usize]>,
    config: &GpConfig,
    spec: &TreeSpec<'_>,
    rng: &mut R,
    offspring: &mut Vec<GpIndividual>,
) -> (usize, GpBreedStats) {
    let i1 = match node_counts {
        Some(counts) => tournament_select_index_with_size(
            fits_for_selection,
            counts,
            config.tournament_size,
            config.minimization,
            rng,
        ),
        None => tournament_select_index(
            fits_for_selection,
            config.tournament_size,
            config.minimization,
            rng,
        ),
    };
    let (child, retries, fallbacks) = perform_mutation_counted(
        &population.individuals[i1],
        config.init_depth,
        config.max_depth,
        spec,
        config.grow_options(),
        config.p_const_mutate,
        config.const_mutate_sigma,
        rng,
    );
    offspring.push(child);
    (i1, GpBreedStats { retries, fallbacks })
}

fn push_crossover_children<R: Rng>(
    p1: &GpIndividual,
    p2: &GpIndividual,
    max_depth: Option<usize>,
    need_second: bool,
    rng: &mut R,
    offspring: &mut Vec<GpIndividual>,
) -> (bool, usize, usize) {
    let Some(limit) = max_depth else {
        let (c1, c2) = crossover_trees(&p1.expr, &p2.expr, rng);
        offspring.push(GpIndividual::from_expr(c1));
        if need_second {
            offspring.push(GpIndividual::from_expr(c2));
        }
        return (true, 0, 0);
    };

    let (result, retries) = crossover_trees_bounded_counted(
        &p1.expr,
        p1.node_count,
        &p2.expr,
        p2.node_count,
        limit,
        need_second,
        MAX_OPERATOR_RETRIES,
        rng,
    );
    if let Some((c1, c2)) = result {
        if let Some((expr1, _)) = c1 {
            offspring.push(GpIndividual::from_expr(expr1));
        }
        if let Some((expr2, _)) = c2 {
            offspring.push(GpIndividual::from_expr(expr2));
        }
        return (true, retries, 0);
    }

    // Fall back to parents (both satisfy depth <= limit) so crossover cannot infinite-loop.
    offspring.push(p1.clone_preserving_fitness());
    if need_second {
        offspring.push(p2.clone_preserving_fitness());
    }
    (false, retries, 1 + usize::from(need_second))
}

fn count_constants(expr: &ExprNode) -> usize {
    let mut count = 0usize;
    let mut cur = expr;
    let mut small = [expr; 32];
    let mut small_len = 0usize;
    let mut overflow: Vec<&ExprNode> = Vec::new();

    loop {
        match cur {
            ExprNode::Constant(_) => count += 1,
            ExprNode::Terminal(_) => {}
            ExprNode::Binary { left, right, .. } => {
                if overflow.is_empty() && small_len < small.len() {
                    small[small_len] = right;
                    small_len += 1;
                } else {
                    overflow.push(right);
                }
                cur = left;
                continue;
            }
        }
        if let Some(next) = overflow.pop() {
            cur = next;
        } else if small_len > 0 {
            small_len -= 1;
            cur = small[small_len];
        } else {
            return count;
        }
    }
}

fn perturb_kth_constant(expr: &ExprNode, target_k: usize, delta: f64) -> ExprNode {
    enum Frame<'a> {
        Visit(&'a ExprNode),
        Build(FunctionOp),
    }

    let mut frames = Vec::with_capacity(64);
    let mut values: Vec<ExprNode> = Vec::with_capacity(64);
    let mut seen = 0usize;
    frames.push(Frame::Visit(expr));

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Visit(node) => {
                if seen > target_k {
                    values.push(node.clone());
                    continue;
                }
                match node {
                    ExprNode::Terminal(i) => values.push(ExprNode::Terminal(*i)),
                    ExprNode::Constant(c) => {
                        let val = if seen == target_k {
                            (*c + delta).clamp(CLAMP_MIN, CLAMP_MAX)
                        } else {
                            *c
                        };
                        seen += 1;
                        values.push(ExprNode::Constant(val));
                    }
                    ExprNode::Binary { op, left, right } => {
                        frames.push(Frame::Build(*op));
                        frames.push(Frame::Visit(right));
                        frames.push(Frame::Visit(left));
                    }
                }
            }
            Frame::Build(op) => {
                let right = values.pop().expect("right child built");
                let left = values.pop().expect("left child built");
                values.push(ExprNode::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                });
            }
        }
    }

    values.pop().expect("perturbed root node")
}

#[cfg(test)]
fn perform_mutation<R: Rng>(
    parent: &GpIndividual,
    init_depth: usize,
    max_depth: Option<usize>,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> GpIndividual {
    perform_mutation_counted(
        parent,
        init_depth,
        max_depth,
        spec,
        TreeGrowOptions::default(),
        0.0,
        0.1,
        rng,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
fn perform_mutation_counted<R: Rng>(
    parent: &GpIndividual,
    init_depth: usize,
    max_depth: Option<usize>,
    spec: &TreeSpec<'_>,
    grow_options: TreeGrowOptions,
    p_const_mutate: f64,
    const_mutate_sigma: f64,
    rng: &mut R,
) -> (GpIndividual, usize, usize) {
    if p_const_mutate > 0.0 && rng.gen::<f64>() < p_const_mutate {
        let n_consts = count_constants(&parent.expr);
        if n_consts > 0 {
            let target_k = rng.gen_range(0..n_consts);
            let u1 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
            let u2 = rng.gen::<f64>();
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            let delta = const_mutate_sigma * z;
            let mutated = perturb_kth_constant(&parent.expr, target_k, delta);
            return (GpIndividual::from_expr(mutated), 0, 0);
        }
    }

    let Some(limit) = max_depth else {
        return (
            GpIndividual::from_expr(mutate_tree_subtree_with_options(
                &parent.expr,
                init_depth,
                spec,
                grow_options,
                rng,
            )),
            0,
            0,
        );
    };

    let (result, retries) = mutate_tree_subtree_bounded_counted_with_options(
        &parent.expr,
        parent.node_count,
        init_depth,
        limit,
        spec,
        grow_options,
        MAX_OPERATOR_RETRIES,
        rng,
    );
    if let Some((candidate, _)) = result {
        return (GpIndividual::from_expr(candidate), retries, 0);
    }

    (parent.clone_preserving_fitness(), retries, 1)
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
    writer: Option<&mut GenerationLogWriter>,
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
        writer,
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
    use crate::tree::ExprNode;
    use crate::types::{FunctionOp, InitializerKind, SlimError};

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
            assert_eq!(elite.n_features, Some(x.n_cols()));
        }

        let single_cfg = GpConfig {
            pop_size: 1,
            n_iter: 3,
            init_depth: 2,
            max_depth: Some(4),
            p_xo: 1.0,
            elitism: false,
            ..GpConfig::default()
        };
        let elite = gp(&x, &y, None, None, &single_cfg).unwrap();
        assert!(elite.fitness.is_some());
        assert_eq!(elite.n_features, Some(x.n_cols()));

        let wrong_x = Matrix::from_rows(&[vec![1.0, 2.0, 3.0]]).unwrap();
        assert!(matches!(
            elite.predict(&wrong_x),
            Err(SlimError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn mutation_at_max_depth_two_produces_distinct_valid_children() {
        let funcs = FunctionOp::default_set();
        let consts = crate::types::default_constants();
        let spec = TreeSpec {
            functions: &funcs,
            n_features: 4,
            constants: &consts,
            prob_const: 0.3,
        };
        let parent = GpIndividual::from_expr(ExprNode::Binary {
            op: FunctionOp::Add,
            left: Box::new(ExprNode::Terminal(0)),
            right: Box::new(ExprNode::Terminal(1)),
        });
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut changed = 0usize;
        for _ in 0..32 {
            let child = perform_mutation(&parent, 2, Some(2), &spec, &mut rng);
            assert!(child.depth <= 2);
            if child.expr != parent.expr {
                changed += 1;
            }
        }
        assert!(
            changed > 0,
            "max_depth == Some(2) mutation must not be a no-op"
        );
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
            assert_eq!(elite.n_features, Some(x.n_cols()));
        }
    }

    #[test]
    fn lazy_and_logged_test_eval_produce_bit_exact_elites() {
        use crate::fitness::rmse;
        use crate::types::FitnessMetric;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (x, y) = super::super::small_dataset();
        let x_test = Matrix::from_rows(&[vec![5.0, 6.0], vec![6.0, 7.0]]).unwrap();
        let y_test = vec![11.0, 13.0];

        let dir =
            std::env::temp_dir().join(format!("slim_gsgp_gp_lazy_test_{}", std::process::id()));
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

        // Lazy mode evaluates test fitness only once after the evolution loop.
        assert_eq!(lazy_test_calls.load(Ordering::Relaxed), 1);
        // Logged mode evaluates test fitness at generation 0 and whenever a new elite is found.
        let logged_calls = logged_test_calls.load(Ordering::Relaxed);
        assert!(
            (1..=n_iter + 1).contains(&logged_calls),
            "logged_calls={logged_calls}"
        );

        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(elite_lazy.expr, elite_logged.expr);
        assert_eq!(elite_lazy.n_features, elite_logged.n_features);
        assert_eq!(
            elite_lazy.fitness.unwrap().to_bits(),
            elite_logged.fitness.unwrap().to_bits()
        );
        assert_eq!(
            elite_lazy.test_fitness.unwrap().to_bits(),
            elite_logged.test_fitness.unwrap().to_bits()
        );
    }

    fn make_ind(nodes: usize, fit: f64) -> (GpIndividual, f64) {
        assert!(
            nodes >= 1 && nodes % 2 == 1,
            "binary tree node count is odd"
        );
        let mut expr = ExprNode::Terminal(0);
        for _ in 0..(nodes - 1) / 2 {
            expr = ExprNode::Binary {
                op: FunctionOp::Add,
                left: Box::new(expr),
                right: Box::new(ExprNode::Terminal(1)),
            };
        }
        let mut ind = GpIndividual::from_expr(expr);
        ind.fitness = Some(fit);
        assert_eq!(ind.node_count, nodes);
        (ind, fit)
    }

    #[test]
    fn covariant_parsimony_signs_guards_and_scale_invariance() {
        // Minimization: negative Cov(L, F) -> c_t = -Cov(L, F) / Var(L) > 0.
        let pairs_min = [
            make_ind(1, 10.0),
            make_ind(3, 7.0),
            make_ind(5, 4.0),
            make_ind(7, 1.0),
        ];
        let inds_min: Vec<GpIndividual> = pairs_min.iter().map(|(i, _)| i.clone()).collect();
        let fits_min: Vec<f64> = pairs_min.iter().map(|(_, f)| *f).collect();
        let c_min = compute_covariant_parsimony_coeff(&fits_min, &inds_min, true);
        assert!((c_min - 1.5).abs() < 1e-12, "expected 1.5, got {c_min}");

        // Under minimization, positive Cov(L, F) (bigger trees already worse) clamps to 0.0.
        assert_eq!(
            compute_covariant_parsimony_coeff(&fits_min, &inds_min, false),
            0.0
        );

        // Maximization: positive Cov(L, F) -> c_t = +Cov(L, F) / Var(L) > 0.
        let pairs_max = [
            make_ind(1, 1.0),
            make_ind(3, 4.0),
            make_ind(5, 7.0),
            make_ind(7, 10.0),
        ];
        let inds_max: Vec<GpIndividual> = pairs_max.iter().map(|(i, _)| i.clone()).collect();
        let fits_max: Vec<f64> = pairs_max.iter().map(|(_, f)| *f).collect();
        let c_max = compute_covariant_parsimony_coeff(&fits_max, &inds_max, false);
        assert!((c_max - 1.5).abs() < 1e-12, "expected 1.5, got {c_max}");
        assert_eq!(
            compute_covariant_parsimony_coeff(&fits_max, &inds_max, true),
            0.0
        );

        // Non-finite individuals are ignored without affecting finite c_t.
        let mut inds_nan = inds_min.clone();
        let mut fits_nan = fits_min.clone();
        inds_nan.push(make_ind(9, f64::NAN).0);
        fits_nan.push(f64::NAN);
        inds_nan.push(make_ind(11, f64::INFINITY).0);
        fits_nan.push(f64::INFINITY);
        inds_nan.push(make_ind(13, f64::NEG_INFINITY).0);
        fits_nan.push(f64::NEG_INFINITY);
        let c_nan = compute_covariant_parsimony_coeff(&fits_nan, &inds_nan, true);
        assert!((c_nan - 1.5).abs() < 1e-12, "expected 1.5, got {c_nan}");

        // Fewer than 2 finite individuals -> 0.0.
        assert_eq!(
            compute_covariant_parsimony_coeff(&[1.0, f64::NAN], &inds_min[..2], true),
            0.0
        );

        // Var(L) == 0 guard -> 0.0.
        let same_len_inds = vec![make_ind(3, 1.0).0, make_ind(3, 5.0).0, make_ind(3, 9.0).0];
        assert_eq!(
            compute_covariant_parsimony_coeff(&[1.0, 5.0, 9.0], &same_len_inds, true),
            0.0
        );

        // Overflow safety on huge finite fitnesses.
        let huge_fits = [1e307, 7e306, 4e306, 1e306];
        let c_huge = compute_covariant_parsimony_coeff(&huge_fits, &inds_min, true);
        assert!(c_huge.is_finite() && c_huge > 0.0);

        // 10^3 target scaling invariance: c_t scales by 10^3 and selection rankings stay identical.
        let raw_pairs = [
            make_ind(1, 5.2),
            make_ind(3, 4.1),
            make_ind(5, 2.3),
            make_ind(7, 1.9),
            make_ind(9, 1.5),
        ];
        let inds_scale: Vec<GpIndividual> = raw_pairs.iter().map(|(i, _)| i.clone()).collect();
        let fits_1: Vec<f64> = raw_pairs.iter().map(|(_, f)| *f).collect();
        let fits_1k: Vec<f64> = fits_1.iter().map(|&f| f * 1000.0).collect();

        let c_1 = compute_covariant_parsimony_coeff(&fits_1, &inds_scale, true);
        let c_1k = compute_covariant_parsimony_coeff(&fits_1k, &inds_scale, true);
        assert!(c_1 > 0.0);
        assert!(((c_1k / c_1) - 1000.0).abs() < 1e-9);

        let sel_1: Vec<f64> = fits_1
            .iter()
            .zip(&inds_scale)
            .map(|(&f, i)| f + c_1 * i.node_count as f64)
            .collect();
        let sel_1k: Vec<f64> = fits_1k
            .iter()
            .zip(&inds_scale)
            .map(|(&f, i)| f + c_1k * i.node_count as f64)
            .collect();
        for a in 0..sel_1.len() {
            for b in 0..sel_1.len() {
                assert_eq!(
                    sel_1[a].total_cmp(&sel_1[b]),
                    sel_1k[a].total_cmp(&sel_1k[b])
                );
            }
        }

        // End-to-end pedigree invariance under 10^3 scaling of linear homogeneous problem.
        let x1 = Matrix::from_rows(&[
            vec![1.0, 2.0],
            vec![2.0, 0.5],
            vec![3.0, 1.5],
            vec![4.0, 3.0],
            vec![5.0, 2.5],
        ])
        .unwrap();
        let y1: Vec<f64> = (0..x1.n_rows())
            .map(|r| 2.0 * x1.get(r, 0) + x1.get(r, 1))
            .collect();
        let x1k = Matrix::from_rows(
            &(0..x1.n_rows())
                .map(|r| vec![x1.get(r, 0) * 1000.0, x1.get(r, 1) * 1000.0])
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let y1k: Vec<f64> = y1.iter().map(|&v| v * 1000.0).collect();

        let cov_cfg = GpConfig {
            pop_size: 20,
            n_iter: 6,
            init_depth: 4,
            max_depth: Some(7),
            prob_const: 0.0,
            tree_functions: vec![FunctionOp::Add, FunctionOp::Subtract],
            covariant_parsimony: true,
            seed: 42,
            ..GpConfig::default()
        };
        let ped1 = gp_pedigree(&x1, &y1, &cov_cfg, 0.0, |_| {}).unwrap();
        let ped1k = gp_pedigree(&x1k, &y1k, &cov_cfg, 0.0, |_| {}).unwrap();
        assert_eq!(ped1.parents, ped1k.parents);
        assert_eq!(ped1.best, ped1k.best);
    }

    #[test]
    fn constant_mutation_zero_rng_parity_perturbation_and_deep_safety() {
        let funcs = FunctionOp::default_set();
        let consts = crate::types::default_constants();
        let spec = TreeSpec {
            functions: &funcs,
            n_features: 3,
            constants: &consts,
            prob_const: 0.4,
        };
        let parent = GpIndividual::from_expr(ExprNode::Binary {
            op: FunctionOp::Multiply,
            left: Box::new(ExprNode::Binary {
                op: FunctionOp::Add,
                left: Box::new(ExprNode::Terminal(0)),
                right: Box::new(ExprNode::Constant(2.0)),
            }),
            right: Box::new(ExprNode::Binary {
                op: FunctionOp::Subtract,
                left: Box::new(ExprNode::Terminal(1)),
                right: Box::new(ExprNode::Constant(-3.0)),
            }),
        });

        // 1. p_const_mutate == 0.0 consumes zero extra RNG draws vs legacy perform_mutation.
        let mut r_legacy = ChaCha8Rng::seed_from_u64(999);
        let mut r_v05 = ChaCha8Rng::seed_from_u64(999);
        let c_legacy = perform_mutation(&parent, 3, Some(6), &spec, &mut r_legacy);
        let (c_v05, retries, fallbacks) = perform_mutation_counted(
            &parent,
            3,
            Some(6),
            &spec,
            TreeGrowOptions::default(),
            0.0,
            0.5,
            &mut r_v05,
        );
        assert_eq!(retries, 0);
        assert_eq!(fallbacks, 0);
        assert_eq!(c_legacy.expr, c_v05.expr);
        assert_eq!(r_legacy.gen::<u64>(), r_v05.gen::<u64>());

        // 2. p_const_mutate == 1.0 with sigma > 0 perturbs exactly one constant leaf while preserving shape.
        let mut r_pert = ChaCha8Rng::seed_from_u64(1234);
        let mut first_changed = 0usize;
        let mut second_changed = 0usize;
        for _ in 0..40 {
            let (child, ret, fb) = perform_mutation_counted(
                &parent,
                3,
                Some(6),
                &spec,
                TreeGrowOptions::default(),
                1.0,
                0.5,
                &mut r_pert,
            );
            assert_eq!(ret, 0);
            assert_eq!(fb, 0);
            assert_eq!(child.node_count, parent.node_count);
            assert_eq!(child.depth, parent.depth);
            if let ExprNode::Binary { left, right, .. } = &child.expr {
                let c0 = match left.as_ref() {
                    ExprNode::Binary { right, .. } => match right.as_ref() {
                        ExprNode::Constant(v) => *v,
                        _ => panic!("expected left constant"),
                    },
                    _ => panic!("expected left binary"),
                };
                let c1 = match right.as_ref() {
                    ExprNode::Binary { right, .. } => match right.as_ref() {
                        ExprNode::Constant(v) => *v,
                        _ => panic!("expected right constant"),
                    },
                    _ => panic!("expected right binary"),
                };
                assert!(c0.is_finite() && (CLAMP_MIN..=CLAMP_MAX).contains(&c0));
                assert!(c1.is_finite() && (CLAMP_MIN..=CLAMP_MAX).contains(&c1));
                if c0 != 2.0 {
                    assert_eq!(c1, -3.0);
                    first_changed += 1;
                } else if c1 != -3.0 {
                    second_changed += 1;
                }
            } else {
                panic!("expected binary root");
            }
        }
        assert!(first_changed > 5 && second_changed > 5);

        // 3. p_const_mutate == 1.0 with sigma == 0.0 is an exact no-op on constants in bounds.
        let (noop_child, ret, fb) = perform_mutation_counted(
            &parent,
            3,
            Some(6),
            &spec,
            TreeGrowOptions::default(),
            1.0,
            0.0,
            &mut r_pert,
        );
        assert_eq!(ret, 0);
        assert_eq!(fb, 0);
        assert_eq!(noop_child.expr, parent.expr);

        // 4. Tree with no constants falls back to subtree mutation even when p_const_mutate == 1.0.
        let no_const_parent = GpIndividual::from_expr(ExprNode::Binary {
            op: FunctionOp::Add,
            left: Box::new(ExprNode::Terminal(0)),
            right: Box::new(ExprNode::Terminal(1)),
        });
        let (fallback_child, _, _) = perform_mutation_counted(
            &no_const_parent,
            3,
            Some(4),
            &spec,
            TreeGrowOptions::default(),
            1.0,
            0.5,
            &mut r_pert,
        );
        assert!(fallback_child.depth <= 4);

        // 5. Deep tree (> RECURSIVE_DEPTH_LIMIT) constant perturbation is stack-safe.
        let mut deep_expr = ExprNode::Constant(1.0);
        for _ in 0..80 {
            deep_expr = ExprNode::Binary {
                op: FunctionOp::Add,
                left: Box::new(deep_expr),
                right: Box::new(ExprNode::Terminal(0)),
            };
        }
        assert_eq!(count_constants(&deep_expr), 1);
        let deep_mut = perturb_kth_constant(&deep_expr, 0, 2.5);
        assert_eq!(deep_mut.depth(), 81);
        assert_eq!(count_constants(&deep_mut), 1);
        let mut cur = &deep_mut;
        while let ExprNode::Binary { left, .. } = cur {
            cur = left;
        }
        assert_eq!(*cur, ExprNode::Constant(3.5));
    }

    #[test]
    fn default_parity_erc_and_thread_invariance_with_v05_features() {
        let x_train = Matrix::from_rows(&[
            vec![1.0, 2.0, 0.5, -1.0],
            vec![2.0, 1.0, 1.5, 0.5],
            vec![3.0, 4.0, 2.5, -0.5],
            vec![4.0, 3.0, 3.5, 1.5],
            vec![5.0, 6.0, 4.5, -2.0],
            vec![6.0, 5.0, 5.5, 2.0],
        ])
        .unwrap();
        let y_train = vec![3.5, 4.5, 9.5, 10.5, 15.5, 16.5];
        let x_test =
            Matrix::from_rows(&[vec![2.5, 3.5, 1.0, 0.0], vec![7.0, 8.0, 6.0, 1.0]]).unwrap();
        let y_test = vec![7.0, 21.0];

        // 1. Thread-count invariance (n_jobs = 1 vs 4) with all v0.5 GP features enabled (minimization).
        let v05_min_1 = GpConfig {
            pop_size: 24,
            n_iter: 6,
            init_depth: 4,
            max_depth: Some(8),
            prob_const: 0.4,
            covariant_parsimony: true,
            erc_range: Some((-3.0, 3.0)),
            p_const_mutate: 0.4,
            const_mutate_sigma: 0.25,
            grow_terminal_prob: Some(0.5),
            seed: 2026,
            n_jobs: 1,
            ..GpConfig::default()
        };
        let v05_min_4 = GpConfig {
            n_jobs: 4,
            ..v05_min_1.clone()
        };
        let e1 = gp(&x_train, &y_train, Some(&x_test), Some(&y_test), &v05_min_1).unwrap();
        let e4 = gp(&x_train, &y_train, Some(&x_test), Some(&y_test), &v05_min_4).unwrap();
        assert_eq!(e1.expr, e4.expr);
        assert_eq!(e1.fitness.unwrap().to_bits(), e4.fitness.unwrap().to_bits());
        assert_eq!(
            e1.test_fitness.unwrap().to_bits(),
            e4.test_fitness.unwrap().to_bits()
        );
        assert_eq!(e1.predict(&x_test).unwrap(), e4.predict(&x_test).unwrap());

        // 2. Thread-count invariance under R2 maximization + covariant parsimony.
        let v05_max_1 = GpConfig {
            minimization: false,
            fitness_function: crate::types::FitnessMetric::Builtin(crate::types::FitnessKind::R2),
            n_jobs: 1,
            ..v05_min_1.clone()
        };
        let v05_max_4 = GpConfig {
            n_jobs: 4,
            ..v05_max_1.clone()
        };
        let m1 = gp(&x_train, &y_train, Some(&x_test), Some(&y_test), &v05_max_1).unwrap();
        let m4 = gp(&x_train, &y_train, Some(&x_test), Some(&y_test), &v05_max_4).unwrap();
        assert_eq!(m1.expr, m4.expr);
        assert_eq!(m1.fitness.unwrap().to_bits(), m4.fitness.unwrap().to_bits());

        // 3. ERC sampling produces continuous non-integer constants in [-3.0, 3.0].
        fn collect_consts(node: &ExprNode, out: &mut Vec<f64>) {
            match node {
                ExprNode::Constant(c) => out.push(*c),
                ExprNode::Terminal(_) => {}
                ExprNode::Binary { left, right, .. } => {
                    collect_consts(left, out);
                    collect_consts(right, out);
                }
            }
        }
        let mut rng = ChaCha8Rng::seed_from_u64(77);
        let spec = TreeSpec {
            functions: &v05_min_1.tree_functions,
            n_features: x_train.n_cols(),
            constants: &v05_min_1.tree_constants,
            prob_const: v05_min_1.prob_const,
        };
        let init_trees = initialize_trees_with_options(
            v05_min_1.initializer,
            30,
            v05_min_1.init_depth,
            &spec,
            v05_min_1.grow_options(),
            &mut rng,
        );
        let mut sampled_consts = Vec::new();
        for t in &init_trees {
            collect_consts(t, &mut sampled_consts);
        }
        assert!(!sampled_consts.is_empty());
        assert!(sampled_consts.iter().any(|c| c.fract() != 0.0));
        assert!(sampled_consts
            .iter()
            .all(|&c| c.is_finite() && (-3.0..3.0).contains(&c)));
    }

    #[test]
    fn covariant_parsimony_constant_fitness_is_exact_zero_and_selection_never_overflows() {
        let small = GpIndividual::from_expr(ExprNode::Terminal(0)); // 1 node
        let med = GpIndividual::from_expr(ExprNode::Binary {
            op: FunctionOp::Add,
            left: Box::new(ExprNode::Terminal(0)),
            right: Box::new(ExprNode::Terminal(1)),
        }); // 3 nodes
        let large = GpIndividual::from_expr(ExprNode::Binary {
            op: FunctionOp::Add,
            left: Box::new(med.expr.clone()),
            right: Box::new(ExprNode::Terminal(0)),
        }); // 5 nodes

        // Constant fitness [0.1, 0.1, 0.1] with varying sizes must produce exact c_t = 0.0.
        let const_inds = vec![med.clone(), med.clone(), large.clone()];
        assert_eq!(
            compute_covariant_parsimony_coeff(&[0.1, 0.1, 0.1], &const_inds, true),
            0.0
        );
        assert_eq!(
            compute_covariant_parsimony_coeff(&[0.1, 0.1, 0.1], &const_inds, false),
            0.0
        );

        // Extreme fitnesses [-1e308, 1e308] + large linear parsimony + -Inf/NaN never produce
        // spurious NaN or collapse distinct finite individuals to +Inf.
        let extreme_inds = vec![large.clone(), small.clone(), med.clone(), small.clone()];
        let extreme_fits = [-1e308, 1e308, f64::NEG_INFINITY, f64::NAN];
        let c_t = compute_covariant_parsimony_coeff(&extreme_fits, &extreme_inds, true);
        assert!(c_t.is_finite() && c_t > 0.0);
        let sel =
            build_parsimony_selection_fits(&extreme_fits, &extreme_inds, f64::MAX * 0.6, c_t, true)
                .expect("selection fits built");
        assert!(sel[0].is_finite(), "finite ind 0 overflowed: {}", sel[0]);
        assert!(sel[1].is_finite(), "finite ind 1 overflowed: {}", sel[1]);
        assert!(sel[2] == f64::NEG_INFINITY, "-Inf corrupted to {}", sel[2]);
        assert!(sel[3].is_nan(), "NaN corrupted to {}", sel[3]);
    }
}
