//! Isolated scalability, memory breakdown, numerical drift, and progressive-N trials.
use super::{partition, Result};
use flora::datasets::{load_benchmark, BenchmarkDataset};
use flora::selection::{get_best_indices, select_distinct_parents, tournament_select_index};
use flora::tree::{
    create_grow_random_tree, crossover_trees, initialize_trees, mutate_tree_subtree,
};
use flora::utils::sample_uniform;
use flora::{
    estimate_gp_memory, estimate_gsgp_memory, estimate_slim_memory, gp_run, gsgp_run, rmse,
    slim_run, Dataset, ExprNode, GpConfig, GsgpConfig, LogLevel, Matrix, MemoryBreakdown,
    RunOptions, RunOutcome, RunStats, SlimBlock, SlimConfig, SlimIndividual, SlimVersion, TreeSpec,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::Instant;

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind")]
pub enum TrialDataset {
    Synthetic {
        n_train: usize,
        n_test: usize,
        n_features: usize,
        seed: u64,
    },
    Benchmark {
        name: String,
        split_seed: u64,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub struct ScalabilityTrialSpec {
    pub algorithm: String,
    pub dataset: TrialDataset,
    pub pop_size: usize,
    #[serde(default = "default_n_iter")]
    pub n_iter: usize,
    #[serde(default = "default_init_depth")]
    pub init_depth: usize,
    #[serde(default = "default_n_jobs")]
    pub n_jobs: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub max_depth: Option<usize>,
    #[serde(default = "default_true")]
    pub reconstruct: bool,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default)]
    pub preflight_only: bool,
    #[serde(default)]
    pub emit_predictions: bool,
    #[serde(default)]
    pub subsample_n: Option<usize>,
    #[serde(default)]
    pub progressive_schedule: Option<Vec<usize>>,
}

const fn default_n_iter() -> usize {
    10
}
const fn default_init_depth() -> usize {
    4
}
const fn default_n_jobs() -> usize {
    1
}
const fn default_seed() -> u64 {
    42
}
const fn default_true() -> bool {
    true
}
fn default_mode() -> String {
    "standard".to_string()
}

pub fn generate_synthetic_dataset(
    n_train: usize,
    n_test: usize,
    n_features: usize,
    seed: u64,
) -> Result<(Dataset, Dataset)> {
    let d = n_features.max(1);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let make_split = |n: usize, rng: &mut ChaCha8Rng| -> Result<Dataset> {
        let mut cols = vec![0.0_f64; n * d];
        for c in 0..d {
            let col = &mut cols[c * n..(c + 1) * n];
            for v in col.iter_mut() {
                *v = rng.gen_range(-2.0..2.0);
            }
        }
        let mut y = Vec::with_capacity(n);
        let scale = 1.0 / (d as f64).sqrt();
        for i in 0..n {
            let x0 = cols[i];
            let x1 = cols[(1 % d) * n + i];
            let x2 = cols[(2 % d) * n + i];
            let x3 = cols[(3 % d) * n + i];
            let x4 = cols[(4 % d) * n + i];
            let mut acc = 1.5 * x0 + 0.5 * (x1 * x2) - 0.35 * x3 + 0.25 * x4.sin();
            if d > 5 {
                let mut tail = 0.0;
                for c in 5..d {
                    tail += cols[c * n + i];
                }
                acc += 0.05 * scale * tail;
            }
            acc += rng.gen_range(-0.1..0.1);
            y.push(acc);
        }
        let x = Matrix::from_col_major(n, d, cols)?;
        Ok(Dataset::new(x, y)?)
    };
    let train = make_split(n_train, &mut rng)?;
    let test = make_split(n_test, &mut rng)?;
    Ok((train, test))
}

fn parse_benchmark(name: &str) -> Result<BenchmarkDataset> {
    match name {
        "Airfoil" => Ok(BenchmarkDataset::Airfoil),
        "ParkinsonUpdrs" => Ok(BenchmarkDataset::ParkinsonUpdrs),
        "Ld50" => Ok(BenchmarkDataset::Ld50),
        "ConcreteStrength" => Ok(BenchmarkDataset::ConcreteStrength),
        "EfficiencyHeating" => Ok(BenchmarkDataset::EfficiencyHeating),
        other => Err(format!("unsupported benchmark dataset '{other}'").into()),
    }
}

pub fn default_progressive_schedule(n_iter: usize, n_full: usize) -> Vec<usize> {
    let stages = [
        1_000usize.min(n_full),
        5_000usize.min(n_full),
        10_000usize.min(n_full),
        n_full,
    ];
    (0..=n_iter)
        .map(|g| {
            let idx = (g * stages.len()) / (n_iter + 1);
            stages[idx.min(stages.len() - 1)]
        })
        .collect()
}

fn dataset_dims(spec: &ScalabilityTrialSpec) -> Result<(usize, usize, usize)> {
    match &spec.dataset {
        TrialDataset::Synthetic {
            n_train,
            n_test,
            n_features,
            ..
        } => {
            let eff_train = spec.subsample_n.map_or(*n_train, |s| s.min(*n_train));
            Ok((eff_train, *n_test, *n_features))
        }
        TrialDataset::Benchmark { name, .. } => {
            let ds = load_benchmark(parse_benchmark(name)?)?;
            let n = ds.n_samples();
            let n_train = 3 * n / 5;
            let n_test = n - (4 * n / 5);
            let eff_train = spec.subsample_n.map_or(n_train, |s| s.min(n_train));
            Ok((eff_train, n_test, ds.n_features()))
        }
    }
}

fn build_gp_config(spec: &ScalabilityTrialSpec) -> GpConfig {
    GpConfig {
        dataset_name: "scalability".into(),
        pop_size: spec.pop_size,
        n_iter: spec.n_iter,
        init_depth: spec.init_depth,
        max_depth: spec.max_depth.or(Some(17)),
        n_jobs: spec.n_jobs,
        seed: spec.seed,
        log_level: LogLevel::None,
        test_elite: false,
        ..GpConfig::default()
    }
}

fn build_gsgp_config(spec: &ScalabilityTrialSpec) -> Result<GsgpConfig> {
    let p_xo = match spec.algorithm.as_str() {
        "GSGP_mut" => 0.0,
        "GSGP_xo" => 0.5,
        other => return Err(format!("invalid GSGP variant '{other}'").into()),
    };
    Ok(GsgpConfig {
        dataset_name: "scalability".into(),
        pop_size: spec.pop_size,
        n_iter: spec.n_iter,
        p_xo,
        init_depth: spec.init_depth,
        reconstruct: spec.reconstruct,
        n_jobs: spec.n_jobs,
        seed: spec.seed,
        log_level: LogLevel::None,
        test_elite: false,
        ..GsgpConfig::default()
    })
}

fn build_slim_config(spec: &ScalabilityTrialSpec) -> Result<SlimConfig> {
    let slim_version = match spec.algorithm.as_str() {
        "SLIM+SIG2" => SlimVersion::PlusSig2,
        "SLIM*SIG2" => SlimVersion::MulSig2,
        other => return Err(format!("invalid SLIM variant '{other}'").into()),
    };
    Ok(SlimConfig {
        dataset_name: "scalability".into(),
        slim_version,
        pop_size: spec.pop_size,
        n_iter: spec.n_iter,
        init_depth: spec.init_depth,
        max_depth: spec.max_depth.or(Some(15)),
        p_inflate: 0.5,
        reconstruct: spec.reconstruct,
        n_jobs: spec.n_jobs,
        seed: spec.seed,
        log_level: LogLevel::None,
        test_elite: false,
        ..SlimConfig::default()
    })
}

pub fn estimate_memory_for_spec(
    spec: &ScalabilityTrialSpec,
    n_train: usize,
    n_test: usize,
    avg_nodes: usize,
    avg_blocks: usize,
) -> Result<MemoryBreakdown> {
    match spec.algorithm.as_str() {
        "GP" => Ok(estimate_gp_memory(
            &build_gp_config(spec),
            n_train,
            n_test,
            avg_nodes,
        )),
        "GSGP_mut" | "GSGP_xo" => Ok(estimate_gsgp_memory(
            &build_gsgp_config(spec)?,
            n_train,
            n_test,
            avg_nodes,
        )),
        "SLIM+SIG2" | "SLIM*SIG2" => Ok(estimate_slim_memory(
            &build_slim_config(spec)?,
            n_train,
            n_test,
            avg_nodes,
            avg_blocks,
        )),
        other => Err(format!("unknown algorithm '{other}'").into()),
    }
}

fn hash_f64_slice(vals: &[f64]) -> String {
    let mut hasher = DefaultHasher::new();
    vals.len().hash(&mut hasher);
    for &v in vals {
        v.to_bits().hash(&mut hasher);
    }
    format!("{:016x}", hasher.finish())
}

fn slice_rows(data: &Dataset, n: usize) -> Result<Dataset> {
    if n >= data.n_samples() {
        return Ok(data.clone());
    }
    let idx: Vec<usize> = (0..n).collect();
    Ok(Dataset::new(
        data.x.select_rows(&idx)?,
        data.y[..n].to_vec(),
    )?)
}

#[derive(Serialize)]
struct ProgressiveSummary {
    schedule: Vec<usize>,
    sample_cases: usize,
    solve_ms: f64,
    predict_ms: f64,
    train_rmse: f64,
    test_rmse: f64,
    final_nodes: usize,
}

trait ProgressiveInd: Sized {
    fn eval_matrix(&self, x: &Matrix) -> flora::Result<Vec<f64>>;
    fn node_len(&self) -> usize;
}

impl ProgressiveInd for ExprNode {
    fn eval_matrix(&self, x: &Matrix) -> flora::Result<Vec<f64>> {
        self.eval(x)
    }
    fn node_len(&self) -> usize {
        self.node_count()
    }
}

impl ProgressiveInd for SlimIndividual {
    fn eval_matrix(&self, x: &Matrix) -> flora::Result<Vec<f64>> {
        self.predict(x)
    }
    fn node_len(&self) -> usize {
        self.nodes_count
    }
}

fn eval_pop<I: ProgressiveInd>(
    pop: &[I],
    sub: &Dataset,
    sample_cases: &mut usize,
) -> Result<Vec<f64>> {
    pop.iter()
        .map(|ind| {
            *sample_cases += sub.n_samples();
            Ok(rmse(&sub.y, &ind.eval_matrix(&sub.x)?))
        })
        .collect()
}

fn run_progressive<I: ProgressiveInd>(
    spec: &ScalabilityTrialSpec,
    train: &Dataset,
    test: &Dataset,
    init_pop: impl FnOnce(&mut ChaCha8Rng) -> Vec<I>,
    mut step: impl FnMut(
        &[I],
        &[f64],
        &Dataset,
        &mut usize,
        &mut ChaCha8Rng,
    ) -> Result<(Vec<I>, Vec<f64>)>,
) -> Result<ProgressiveSummary> {
    let schedule = spec
        .progressive_schedule
        .clone()
        .unwrap_or_else(|| default_progressive_schedule(spec.n_iter, train.n_samples()));
    if schedule.is_empty() {
        return Err("progressive_schedule must not be empty".into());
    }
    if spec.pop_size == 0 {
        return Err("pop_size must be at least 1".into());
    }
    let mut rng = ChaCha8Rng::seed_from_u64(spec.seed);
    let t0 = Instant::now();
    let mut pop = init_pop(&mut rng);
    let mut current_n = schedule[0].min(train.n_samples());
    let mut sub = slice_rows(train, current_n)?;
    let mut sample_cases = 0usize;
    let mut fit = eval_pop(&pop, &sub, &mut sample_cases)?;

    for &target_n in schedule.iter().skip(1) {
        let next_n = target_n.min(train.n_samples());
        if next_n != current_n {
            current_n = next_n;
            sub = slice_rows(train, current_n)?;
            fit = eval_pop(&pop, &sub, &mut sample_cases)?;
        }
        (pop, fit) = step(&pop, &fit, &sub, &mut sample_cases, &mut rng)?;
    }
    let (_, best_idx) = get_best_indices(&fit, 1, true);
    let elite = &pop[best_idx];
    let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let train_rmse = rmse(&train.y, &elite.eval_matrix(&train.x)?);
    let t1 = Instant::now();
    let test_preds = elite.eval_matrix(&test.x)?;
    let predict_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let test_rmse = rmse(&test.y, &test_preds);
    Ok(ProgressiveSummary {
        schedule,
        sample_cases,
        solve_ms,
        predict_ms,
        train_rmse,
        test_rmse,
        final_nodes: elite.node_len(),
    })
}

fn run_progressive_gp(
    spec: &ScalabilityTrialSpec,
    train: &Dataset,
    test: &Dataset,
) -> Result<ProgressiveSummary> {
    let cfg = build_gp_config(spec);
    let tree_spec = TreeSpec {
        functions: &cfg.tree_functions,
        n_features: train.n_features(),
        constants: &cfg.tree_constants,
        prob_const: cfg.prob_const,
    };
    run_progressive(
        spec,
        train,
        test,
        |rng| {
            initialize_trees(
                cfg.initializer,
                cfg.pop_size,
                cfg.init_depth,
                &tree_spec,
                rng,
            )
        },
        |pop, fit, sub, sample_cases, rng| {
            let (_, best_idx) = get_best_indices(fit, 1, true);
            let mut next_pop = Vec::with_capacity(cfg.pop_size);
            next_pop.push(pop[best_idx].clone());
            while next_pop.len() < cfg.pop_size {
                let child = if rng.gen_bool(cfg.p_xo) {
                    let (i, j) = select_distinct_parents(fit, cfg.tournament_size, true, rng);
                    (0..64)
                        .find_map(|_| {
                            let (c1, c2) = crossover_trees(&pop[i], &pop[j], rng);
                            if cfg.max_depth.map_or(true, |m| c1.depth() <= m) {
                                Some(c1)
                            } else if cfg.max_depth.map_or(true, |m| c2.depth() <= m) {
                                Some(c2)
                            } else {
                                None
                            }
                        })
                        .unwrap_or_else(|| pop[i].clone())
                } else {
                    let i = tournament_select_index(fit, cfg.tournament_size, true, rng);
                    (0..64)
                        .find_map(|_| {
                            let c = mutate_tree_subtree(&pop[i], cfg.init_depth, &tree_spec, rng);
                            cfg.max_depth.map_or(true, |m| c.depth() <= m).then_some(c)
                        })
                        .unwrap_or_else(|| pop[i].clone())
                };
                next_pop.push(child);
            }
            let next_fit = eval_pop(&next_pop, sub, sample_cases)?;
            Ok((next_pop, next_fit))
        },
    )
}

fn run_progressive_slim(
    spec: &ScalabilityTrialSpec,
    train: &Dataset,
    test: &Dataset,
) -> Result<ProgressiveSummary> {
    let cfg = build_slim_config(spec)?;
    let tree_spec = TreeSpec {
        functions: &cfg.tree_functions,
        n_features: train.n_features(),
        constants: &cfg.tree_constants,
        prob_const: cfg.prob_const,
    };
    run_progressive(
        spec,
        train,
        test,
        |rng| {
            initialize_trees(
                cfg.initializer,
                cfg.pop_size,
                cfg.init_depth,
                &tree_spec,
                rng,
            )
            .into_iter()
            .map(|t| SlimIndividual::from_blocks(cfg.slim_version, vec![SlimBlock::Base(t)]))
            .collect()
        },
        |pop, fit, sub, sample_cases, rng| {
            let (_, best_idx) = get_best_indices(fit, 1, true);
            let mut next_pop = Vec::with_capacity(cfg.pop_size);
            let mut next_fit = Vec::with_capacity(cfg.pop_size);
            next_pop.push(pop[best_idx].clone());
            next_fit.push(fit[best_idx]);
            while next_pop.len() < cfg.pop_size {
                let p_idx = tournament_select_index(fit, cfg.tournament_size, true, rng);
                let parent = &pop[p_idx];
                let mut blocks: Vec<SlimBlock> = parent
                    .blocks
                    .as_ref()
                    .expect("blocks")
                    .iter()
                    .map(|b| (**b).clone())
                    .collect();
                let cand = if rng.gen::<f64>() < cfg.p_inflate {
                    let ms = sample_uniform(cfg.ms_lower, cfg.ms_upper, rng);
                    let t1 = create_grow_random_tree(cfg.init_depth, &tree_spec, true, rng);
                    let t2 = create_grow_random_tree(cfg.init_depth, &tree_spec, true, rng);
                    blocks.push(SlimBlock::TwoTreeDelta {
                        tree1: t1,
                        tree2: t2,
                        ms,
                        operator: cfg.slim_version.operator(),
                    });
                    let c = SlimIndividual::try_from_blocks(cfg.slim_version, blocks)?;
                    cfg.max_depth.map_or(true, |m| c.depth <= m).then_some(c)
                } else if blocks.len() > 1 {
                    blocks.remove(rng.gen_range(1..blocks.len()));
                    Some(SlimIndividual::try_from_blocks(cfg.slim_version, blocks)?)
                } else {
                    None
                };
                if let Some(c) = cand {
                    *sample_cases += sub.n_samples();
                    next_fit.push(rmse(&sub.y, &c.predict(&sub.x)?));
                    next_pop.push(c);
                } else {
                    next_pop.push(parent.clone());
                    next_fit.push(fit[p_idx]);
                }
            }
            Ok((next_pop, next_fit))
        },
    )
}

fn total_sample_cases(stats: &RunStats) -> usize {
    stats
        .generations
        .iter()
        .fold(0usize, |acc, g| acc.saturating_add(g.sample_cases))
}

fn avg_pop_nodes(stats: &RunStats, pop_size: usize) -> usize {
    stats
        .generations
        .last()
        .map_or(15, |g| (g.pop_nodes / pop_size).max(1))
}

struct TrialOutcome {
    solve_ms: f64,
    predict_ms: f64,
    train_rmse: f64,
    test_rmse: f64,
    drift: Option<f64>,
    stats: RunStats,
    preds: Vec<f64>,
    mem: MemoryBreakdown,
}

fn finish_trial(
    solve_ms: f64,
    train_rmse: Option<f64>,
    stats: RunStats,
    test: &Dataset,
    predict: Option<impl FnOnce(&Matrix) -> flora::Result<Vec<f64>>>,
    mem: MemoryBreakdown,
) -> Result<TrialOutcome> {
    let t1 = Instant::now();
    let preds = match predict {
        Some(f) => f(&test.x)?,
        None => Vec::new(),
    };
    let predict_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let test_rmse = if preds.is_empty() {
        f64::NAN
    } else {
        rmse(&test.y, &preds)
    };
    Ok(TrialOutcome {
        solve_ms,
        predict_ms,
        train_rmse: train_rmse.unwrap_or(f64::NAN),
        test_rmse,
        drift: None,
        stats,
        preds,
        mem,
    })
}

fn max_deflate_drift(elite: &SlimIndividual, x: &Matrix) -> Result<Option<f64>> {
    let Some(agg) = elite.aggregated_train_semantics() else {
        return Ok(None);
    };
    let replayed = elite.predict(x)?;
    Ok(Some(
        agg.iter()
            .zip(&replayed)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max),
    ))
}

fn summarize_run_stats(stats: &RunStats) -> serde_json::Value {
    let last = stats.generations.last();
    json!({
        "generations": stats.generations.len(),
        "total_nominal_slots": stats.total_nominal_slots(),
        "total_evaluations": stats.total_evaluations(),
        "total_sample_cases": total_sample_cases(stats),
        "total_cache_hits": stats.total_cache_hits(),
        "total_duplicates": stats.total_duplicates(),
        "total_copies": stats.total_copies(),
        "total_retries": stats.total_retries(),
        "total_fallbacks": stats.total_fallbacks(),
        "final_unique_graph_nodes": last.map_or(0, |g| g.unique_graph_nodes),
        "final_expanded_nodes": last.map_or(0, |g| g.expanded_nodes),
        "final_pop_nodes": last.map_or(0, |g| g.pop_nodes),
        "final_cache_entries": last.map_or(0, |g| g.cache_entries),
        "final_cache_bytes": last.map_or(0, |g| g.cache_bytes),
        "final_cache_saturated": last.is_some_and(|g| g.cache_saturated),
    })
}

pub fn run_trial() -> Result<()> {
    let spec: ScalabilityTrialSpec = serde_json::from_reader(std::io::stdin().lock())?;
    let (n_train_est, n_test_est, _d_est) = dataset_dims(&spec)?;
    let preflight_mem = estimate_memory_for_spec(&spec, n_train_est, n_test_est, 15, 4)?;
    if spec.preflight_only {
        println!(
            "{}",
            json!({
                "status": "preflight",
                "memory_breakdown": preflight_mem,
            })
        );
        return Ok(());
    }

    let (full_train, test) = match &spec.dataset {
        TrialDataset::Synthetic {
            n_train,
            n_test,
            n_features,
            seed,
        } => generate_synthetic_dataset(*n_train, *n_test, *n_features, *seed)?,
        TrialDataset::Benchmark { name, split_seed } => {
            let ds = load_benchmark(parse_benchmark(name)?)?;
            let [tr, _, te] = partition(&ds, *split_seed)?;
            (tr, te)
        }
    };
    let train = match spec.subsample_n {
        Some(n_sub) => slice_rows(&full_train, n_sub)?,
        None => full_train.clone(),
    };

    if spec.mode == "progressive" {
        let summary = match spec.algorithm.as_str() {
            "GP" => run_progressive_gp(&spec, &full_train, &test)?,
            "SLIM+SIG2" => run_progressive_slim(&spec, &full_train, &test)?,
            other => {
                return Err(
                    format!("progressive mode supports GP or SLIM+SIG2, got {other}").into(),
                )
            }
        };
        let throughput = if summary.solve_ms > 0.0 {
            (summary.sample_cases as f64) / (summary.solve_ms / 1000.0)
        } else {
            0.0
        };
        println!(
            "{}",
            json!({
                "status": "ok",
                "mode": "progressive",
                "algorithm": spec.algorithm,
                "n_train_full": full_train.n_samples(),
                "n_test": test.n_samples(),
                "n_features": full_train.n_features(),
                "pop_size": spec.pop_size,
                "n_iter": spec.n_iter,
                "solve_ms": summary.solve_ms,
                "predict_ms": summary.predict_ms,
                "throughput_samples_per_sec": throughput,
                "train_rmse": summary.train_rmse,
                "test_rmse": summary.test_rmse,
                "memory_breakdown": preflight_mem,
                "progressive": summary,
            })
        );
        return Ok(());
    }

    let (n_tr, n_te) = (train.n_samples(), test.n_samples());
    let t0 = Instant::now();
    let out = match spec.algorithm.as_str() {
        "GP" => {
            let cfg = build_gp_config(&spec);
            let RunOutcome { model, stats } = gp_run(&train.x, &train.y, &cfg, RunOptions::new())?;
            let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mem = estimate_gp_memory(&cfg, n_tr, n_te, avg_pop_nodes(&stats, cfg.pop_size));
            finish_trial(
                solve_ms,
                model.fitness,
                stats,
                &test,
                Some(|x: &Matrix| model.predict(x)),
                mem,
            )?
        }
        "GSGP_mut" | "GSGP_xo" => {
            let cfg = build_gsgp_config(&spec)?;
            let RunOutcome { model, stats } =
                gsgp_run(&train.x, &train.y, &cfg, RunOptions::new())?;
            let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mem = estimate_gsgp_memory(&cfg, n_tr, n_te, avg_pop_nodes(&stats, cfg.pop_size));
            finish_trial(
                solve_ms,
                model.fitness,
                stats,
                &test,
                cfg.reconstruct.then_some(|x: &Matrix| model.predict(x)),
                mem,
            )?
        }
        "SLIM+SIG2" | "SLIM*SIG2" => {
            let mut cfg = build_slim_config(&spec)?;
            if spec.mode == "deflate_stress" {
                // High n_iter + low p_inflate exercises consecutive deflates > 32 across the run.
                cfg.n_iter = cfg.n_iter.max(80);
                cfg.p_inflate = 0.25;
            }
            let RunOutcome { model, stats } =
                slim_run(&train.x, &train.y, &cfg, RunOptions::new())?;
            let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let drift = if cfg.reconstruct {
                max_deflate_drift(&model, &train.x)?
            } else {
                None
            };
            let mem = estimate_slim_memory(
                &cfg,
                n_tr,
                n_te,
                avg_pop_nodes(&stats, cfg.pop_size),
                model.size.max(1),
            );
            let mut out = finish_trial(
                solve_ms,
                model.fitness,
                stats,
                &test,
                cfg.reconstruct.then_some(|x: &Matrix| model.predict(x)),
                mem,
            )?;
            out.drift = drift;
            out
        }
        other => return Err(format!("unknown algorithm '{other}'").into()),
    };

    let throughput = if out.solve_ms > 0.0 {
        (total_sample_cases(&out.stats) as f64) / (out.solve_ms / 1000.0)
    } else {
        0.0
    };
    let pred_hash = (!out.preds.is_empty()).then(|| hash_f64_slice(&out.preds));
    let emit_preds = spec.emit_predictions && out.preds.len() <= 5_000 && !out.preds.is_empty();

    println!(
        "{}",
        json!({
            "status": "ok",
            "mode": spec.mode,
            "algorithm": spec.algorithm,
            "n_train": n_tr,
            "n_test": n_te,
            "n_features": train.n_features(),
            "pop_size": spec.pop_size,
            "n_iter": spec.n_iter,
            "n_jobs": spec.n_jobs,
            "seed": spec.seed,
            "solve_ms": out.solve_ms,
            "predict_ms": out.predict_ms,
            "throughput_samples_per_sec": throughput,
            "train_rmse": out.train_rmse,
            "test_rmse": out.test_rmse,
            "max_deflate_drift": out.drift,
            "predict_sha256": pred_hash,
            "predictions": emit_preds.then_some(out.preds),
            "stats": summarize_run_stats(&out.stats),
            "preflight_memory": preflight_mem,
            "memory_breakdown": out.mem,
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_dataset_is_deterministic_and_finite() {
        let (tr1, te1) = generate_synthetic_dataset(120, 40, 8, 99).unwrap();
        let (tr2, te2) = generate_synthetic_dataset(120, 40, 8, 99).unwrap();
        assert_eq!(tr1, tr2);
        assert_eq!(te1, te2);
        assert_eq!(tr1.n_samples(), 120);
        assert_eq!(te1.n_samples(), 40);
        assert_eq!(tr1.n_features(), 8);
        assert!(tr1.y.iter().all(|v| v.is_finite()));
        assert!(te1.y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn progressive_schedule_is_monotone_and_reaches_full_n() {
        let sched = default_progressive_schedule(10, 20_000);
        assert_eq!(sched.len(), 11);
        assert_eq!(sched[0], 1_000);
        assert_eq!(*sched.last().unwrap(), 20_000);
        assert!(sched.windows(2).all(|w| w[0] <= w[1]));

        let small = default_progressive_schedule(6, 500);
        assert!(small.iter().all(|&n| n == 500));
    }

    fn test_spec(
        algorithm: &str,
        n_train: usize,
        n_test: usize,
        n_features: usize,
        pop_size: usize,
    ) -> ScalabilityTrialSpec {
        ScalabilityTrialSpec {
            algorithm: algorithm.into(),
            dataset: TrialDataset::Synthetic {
                n_train,
                n_test,
                n_features,
                seed: 1,
            },
            pop_size,
            n_iter: 2,
            init_depth: 2,
            n_jobs: 1,
            seed: 42,
            max_depth: Some(6),
            reconstruct: true,
            mode: "progressive".into(),
            preflight_only: false,
            emit_predictions: false,
            subsample_n: None,
            progressive_schedule: None,
        }
    }

    #[test]
    fn preflight_memory_breakdown_matches_8pn_and_components() {
        let mut spec = test_spec("GSGP_xo", 1_000, 200, 10, 50);
        spec.n_iter = 5;
        spec.init_depth = 4;
        spec.max_depth = None;
        spec.mode = "standard".into();
        spec.preflight_only = true;
        let mem = estimate_memory_for_spec(&spec, 1_000, 200, 15, 4).unwrap();
        assert_eq!(mem.baseline_8pn_bytes, 8 * 50 * 1_000);
        assert_eq!(
            mem.total_estimated_bytes,
            mem.shared_blocks_bytes
                + mem.parents_bytes
                + mem.offspring_bytes
                + mem.pending_caches_bytes
                + mem.scratch_bytes
        );
        assert!(mem.total_estimated_bytes > mem.baseline_8pn_bytes);
    }

    #[test]
    fn deflate_drift_is_small_on_small_slim_run() {
        let (train, _) = generate_synthetic_dataset(150, 30, 5, 7).unwrap();
        let cfg = SlimConfig {
            slim_version: SlimVersion::PlusSig2,
            pop_size: 12,
            n_iter: 8,
            init_depth: 3,
            max_depth: Some(12),
            p_inflate: 0.3,
            seed: 7,
            log_level: LogLevel::None,
            test_elite: false,
            ..SlimConfig::default()
        };
        let RunOutcome {
            model: elite,
            stats,
        } = slim_run(&train.x, &train.y, &cfg, RunOptions::new()).unwrap();
        let max_d = max_deflate_drift(&elite, &train.x).unwrap().unwrap();
        assert!(max_d < 1e-10, "unexpected deflate drift {max_d}");
        assert_eq!(stats.generations.len(), 9);
    }

    #[test]
    fn progressive_runs_reject_empty_schedule_without_panicking() {
        let (train, test) = generate_synthetic_dataset(20, 10, 3, 1).unwrap();
        let mut gp_spec = test_spec("GP", 20, 10, 3, 8);
        gp_spec.progressive_schedule = Some(vec![]);
        let gp_err = run_progressive_gp(&gp_spec, &train, &test)
            .err()
            .expect("expected empty progressive_schedule to fail for GP");
        assert!(gp_err
            .to_string()
            .contains("progressive_schedule must not be empty"));

        let mut slim_spec = gp_spec;
        slim_spec.algorithm = "SLIM+SIG2".into();
        let slim_err = run_progressive_slim(&slim_spec, &train, &test)
            .err()
            .expect("expected empty progressive_schedule to fail for SLIM");
        assert!(slim_err
            .to_string()
            .contains("progressive_schedule must not be empty"));
    }

    #[test]
    fn progressive_runs_reject_zero_pop_size() {
        let (train, test) = generate_synthetic_dataset(20, 10, 3, 1).unwrap();
        let mut gp_spec = test_spec("GP", 20, 10, 3, 0);
        gp_spec.progressive_schedule = Some(vec![10, 20]);
        let gp_err = run_progressive_gp(&gp_spec, &train, &test)
            .err()
            .expect("expected zero pop_size to fail for GP");
        assert!(gp_err.to_string().contains("pop_size must be at least 1"));

        let mut slim_spec = gp_spec;
        slim_spec.algorithm = "SLIM+SIG2".into();
        let slim_err = run_progressive_slim(&slim_spec, &train, &test)
            .err()
            .expect("expected zero pop_size to fail for SLIM");
        assert!(slim_err.to_string().contains("pop_size must be at least 1"));
    }
}
