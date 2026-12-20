//! Task 7: Fixed-evaluation and fixed-wall-clock budget allocation & generalization study.
use super::{partition, Result};
use rayon::prelude::*;
use serde::Serialize;
use slim_gsgp::datasets::{load_benchmark, BenchmarkDataset};
use slim_gsgp::{
    gp_with_observer_and_stats, gsgp_with_observer_and_stats, rmse, slim_with_observer_and_stats,
    Dataset, GenerationStats, GpConfig, GpIndividual, GsgpConfig, GsgpMutator, GsgpTree, LogLevel,
    SlimConfig, SlimIndividual, SlimVersion,
};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::Instant;

const DATASETS: [BenchmarkDataset; 3] = [
    BenchmarkDataset::ConcreteStrength,
    BenchmarkDataset::EfficiencyHeating,
    BenchmarkDataset::Airfoil,
];

const PILOT_DATASETS: [BenchmarkDataset; 2] = [
    BenchmarkDataset::ConcreteStrength,
    BenchmarkDataset::EfficiencyHeating,
];

const EVAL_POPS: [usize; 5] = [50, 100, 500, 1_000, 5_000];
const EVAL_TARGETS: [usize; 3] = [1_000, 10_000, 100_000];

const PILOT_POPS: [usize; 3] = [100, 500, 1_000];
const PILOT_TARGETS: [usize; 2] = [1_000_000, 10_000_000];

const TIME_POPS: [usize; 4] = [50, 100, 500, 1_000];
const TIME_TARGETS_MS: [f64; 3] = [50.0, 200.0, 1_000.0];

const DEFAULT_SPLITS: usize = 4;
const PILOT_SPLITS: usize = 2;
const EVAL_TIMEOUT_SECS: f64 = 12.0;
const PILOT_TIMEOUT_SECS: f64 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StudyAlgo {
    Gp,
    GsgpXo05,
    GsgpMut,
    SlimPlus02,
    SlimPlus05,
}

impl StudyAlgo {
    fn label(self) -> &'static str {
        match self {
            Self::Gp => "GP",
            Self::GsgpXo05 => "GSGP_xo05",
            Self::GsgpMut => "GSGP_mut",
            Self::SlimPlus02 => "SLIM+SIG2_02",
            Self::SlimPlus05 => "SLIM+SIG2_05",
        }
    }
}

const ALL_ALGOS: [StudyAlgo; 5] = [
    StudyAlgo::Gp,
    StudyAlgo::GsgpXo05,
    StudyAlgo::GsgpMut,
    StudyAlgo::SlimPlus02,
    StudyAlgo::SlimPlus05,
];

const PILOT_ALGOS: [StudyAlgo; 3] = [StudyAlgo::Gp, StudyAlgo::GsgpXo05, StudyAlgo::SlimPlus05];

#[derive(Clone)]
pub enum CapturedElite {
    Gp(GpIndividual),
    Gsgp(GsgpTree),
    Slim(SlimIndividual),
}

impl CapturedElite {
    fn predict(&self, x: &slim_gsgp::Matrix) -> Result<Vec<f64>> {
        match self {
            Self::Gp(ind) => Ok(ind.predict(x)?),
            Self::Gsgp(ind) => Ok(ind.predict(x)?),
            Self::Slim(ind) => Ok(ind.predict(x)?),
        }
    }

    fn train_fitness(&self) -> f64 {
        match self {
            Self::Gp(ind) => ind.fitness.unwrap_or(f64::NAN),
            Self::Gsgp(ind) => ind.fitness.unwrap_or(f64::NAN),
            Self::Slim(ind) => ind.fitness.unwrap_or(f64::NAN),
        }
    }
}

#[derive(Clone, Default)]
pub struct CumulativeCounters {
    pub nominal_slots: usize,
    pub generated_candidates: usize,
    pub evaluations: usize,
    pub sample_cases: usize,
    pub cache_hits: usize,
    pub duplicate_candidates: usize,
    pub copies: usize,
    pub retries: usize,
    pub fallbacks: usize,
}

impl CumulativeCounters {
    pub fn accumulate(&mut self, s: &GenerationStats) {
        self.nominal_slots = self.nominal_slots.saturating_add(s.nominal_slots);
        self.generated_candidates = self
            .generated_candidates
            .saturating_add(s.generated_candidates);
        self.evaluations = self.evaluations.saturating_add(s.evaluations);
        self.sample_cases = self.sample_cases.saturating_add(s.sample_cases);
        self.cache_hits = self.cache_hits.saturating_add(s.cache_hits);
        self.duplicate_candidates = self
            .duplicate_candidates
            .saturating_add(s.duplicate_candidates);
        self.copies = self.copies.saturating_add(s.copies);
        self.retries = self.retries.saturating_add(s.retries);
        self.fallbacks = self.fallbacks.saturating_add(s.fallbacks);
    }
}

#[derive(Clone)]
pub struct CheckpointCapture {
    pub target_idx: usize,
    pub reached: bool,
    pub timed_out: bool,
    pub generation: usize,
    pub cumulative: CumulativeCounters,
    pub last_gen: GenerationStats,
    pub elapsed_ms: f64,
    pub elite: CapturedElite,
}

pub struct BudgetTracker {
    targets: Vec<f64>,
    is_time: bool,
    timeout_ms: f64,
    next_idx: usize,
    cumulative: CumulativeCounters,
    captures: Vec<CheckpointCapture>,
    last_state: Option<(
        usize,
        CumulativeCounters,
        GenerationStats,
        f64,
        CapturedElite,
    )>,
    timed_out: bool,
}

impl BudgetTracker {
    pub fn new(targets: Vec<f64>, is_time: bool, timeout_ms: f64) -> Self {
        Self {
            targets,
            is_time,
            timeout_ms,
            next_idx: 0,
            cumulative: CumulativeCounters::default(),
            captures: Vec::new(),
            last_state: None,
            timed_out: false,
        }
    }

    pub fn observe(
        &mut self,
        stats: &GenerationStats,
        elapsed_ms: f64,
        clone_elite: impl FnOnce() -> CapturedElite,
    ) -> ControlFlow<()> {
        self.cumulative.accumulate(stats);
        let metric = if self.is_time {
            elapsed_ms
        } else {
            self.cumulative.evaluations as f64
        };

        let mut captured_here: Option<CapturedElite> = None;
        let mut clone_opt = Some(clone_elite);
        while self.next_idx < self.targets.len() && metric >= self.targets[self.next_idx] {
            let elite = captured_here
                .get_or_insert_with(|| (clone_opt.take().expect("clone_elite once"))())
                .clone();
            self.captures.push(CheckpointCapture {
                target_idx: self.next_idx,
                reached: true,
                timed_out: false,
                generation: stats.generation,
                cumulative: self.cumulative.clone(),
                last_gen: stats.clone(),
                elapsed_ms,
                elite,
            });
            self.next_idx += 1;
        }

        if self.next_idx >= self.targets.len() {
            return ControlFlow::Break(());
        }

        let elite =
            captured_here.unwrap_or_else(|| (clone_opt.take().expect("clone_elite once"))());
        self.last_state = Some((
            stats.generation,
            self.cumulative.clone(),
            stats.clone(),
            elapsed_ms,
            elite,
        ));

        if elapsed_ms >= self.timeout_ms {
            self.timed_out = true;
            return ControlFlow::Break(());
        }

        ControlFlow::Continue(())
    }

    pub fn finish(mut self) -> Vec<CheckpointCapture> {
        if self.next_idx < self.targets.len() {
            if let Some((generation, cumulative, last_gen, elapsed_ms, elite)) = self.last_state {
                for idx in self.next_idx..self.targets.len() {
                    self.captures.push(CheckpointCapture {
                        target_idx: idx,
                        reached: false,
                        timed_out: self.timed_out,
                        generation,
                        cumulative: cumulative.clone(),
                        last_gen: last_gen.clone(),
                        elapsed_ms,
                        elite: elite.clone(),
                    });
                }
            }
        }
        self.captures
    }
}

#[derive(Serialize)]
pub struct BudgetRow {
    experiment: String,
    data: String,
    split: u64,
    seed: u64,
    algorithm: String,
    pop_size: usize,
    budget_kind: String,
    target_budget: f64,
    target_label: String,
    reached: bool,
    timed_out: bool,
    p_exceeds_budget: bool,
    generation: usize,
    actual_evaluations: usize,
    checkpoint_overshoot: i64,
    time_overshoot_ms: f64,
    nominal_slots: usize,
    generated_candidates: usize,
    sample_cases: usize,
    cache_hits: usize,
    duplicate_candidates: usize,
    copies: usize,
    retries: usize,
    fallbacks: usize,
    unique_graph_nodes: usize,
    expanded_nodes: usize,
    pop_nodes: usize,
    cache_entries: usize,
    cache_bytes: usize,
    cache_saturated: bool,
    elapsed_ms: f64,
    train_rmse: f64,
    val_rmse: f64,
    test_rmse: f64,
    train_sd: f64,
}

fn target_label(is_time: bool, val: f64) -> &'static str {
    if is_time {
        if val <= 50.0 {
            "50ms"
        } else if val <= 200.0 {
            "200ms"
        } else {
            "1000ms"
        }
    } else {
        match val as usize {
            1_000 => "1e3",
            10_000 => "1e4",
            100_000 => "1e5",
            1_000_000 => "1e6",
            10_000_000 => "1e7",
            _ => "other",
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_budget_trajectory(
    experiment: &str,
    data_name: &str,
    train: &Dataset,
    val: &Dataset,
    test: &Dataset,
    train_sd: f64,
    split_seed: u64,
    algo: StudyAlgo,
    pop_size: usize,
    targets: &[f64],
    is_time: bool,
    timeout_secs: f64,
) -> Result<Vec<BudgetRow>> {
    let seed = split_seed * 100;
    let max_n_iter = if is_time {
        200_000usize
    } else {
        let max_eval = *targets.last().unwrap_or(&100_000.0) as usize;
        // High ceiling so even heavy cache-hit GP runs can hit the target eval budget.
        ((max_eval / pop_size.max(1)).max(10)) * 40 + 200
    };

    let mut tracker = BudgetTracker::new(targets.to_vec(), is_time, timeout_secs * 1000.0);
    let t0 = Instant::now();

    match algo {
        StudyAlgo::Gp => {
            let cfg = GpConfig {
                dataset_name: data_name.into(),
                pop_size,
                n_iter: max_n_iter,
                p_xo: 0.8,
                init_depth: 6,
                max_depth: Some(17),
                n_jobs: 1,
                seed,
                log_level: LogLevel::None,
                test_elite: false,
                verbose: false,
                ..GpConfig::default()
            };
            let _ =
                gp_with_observer_and_stats(&train.x, &train.y, None, None, &cfg, |snap, stats| {
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    tracker.observe(stats, elapsed_ms, || CapturedElite::Gp(snap.elite.clone()))
                })?;
        }
        StudyAlgo::GsgpXo05 | StudyAlgo::GsgpMut => {
            let cfg = GsgpConfig {
                dataset_name: data_name.into(),
                pop_size,
                n_iter: max_n_iter,
                p_xo: if algo == StudyAlgo::GsgpXo05 {
                    0.5
                } else {
                    0.0
                },
                init_depth: 6,
                mutator: GsgpMutator::StandardTwoTrees,
                reconstruct: true,
                n_jobs: 1,
                seed,
                log_level: LogLevel::None,
                test_elite: false,
                verbose: false,
                ..GsgpConfig::default()
            };
            let _ = gsgp_with_observer_and_stats(
                &train.x,
                &train.y,
                None,
                None,
                &cfg,
                |snap, stats| {
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    tracker.observe(stats, elapsed_ms, || {
                        CapturedElite::Gsgp(snap.elite.clone())
                    })
                },
            )?;
        }
        StudyAlgo::SlimPlus02 | StudyAlgo::SlimPlus05 => {
            let cfg = SlimConfig {
                dataset_name: data_name.into(),
                slim_version: SlimVersion::PlusSig2,
                pop_size,
                n_iter: max_n_iter,
                init_depth: 6,
                max_depth: Some(15),
                p_inflate: if algo == StudyAlgo::SlimPlus02 {
                    0.2
                } else {
                    0.5
                },
                reconstruct: true,
                n_jobs: 1,
                seed,
                log_level: LogLevel::None,
                test_elite: false,
                verbose: false,
                ..SlimConfig::default()
            };
            let _ = slim_with_observer_and_stats(
                &train.x,
                &train.y,
                None,
                None,
                &cfg,
                false,
                |snap, stats| {
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    tracker.observe(stats, elapsed_ms, || {
                        CapturedElite::Slim(snap.elite.clone())
                    })
                },
            )?;
        }
    }

    // Score checkpoint elites post-hoc on validation and held-out test sets.
    let mut rows = Vec::new();
    for cap in tracker.finish() {
        let target_val = targets[cap.target_idx];
        let val_preds = cap.elite.predict(&val.x)?;
        let test_preds = cap.elite.predict(&test.x)?;
        let val_rmse = rmse(&val.y, &val_preds);
        let test_rmse = rmse(&test.y, &test_preds);
        let train_rmse = cap.elite.train_fitness();

        let (eval_overshoot, time_overshoot) = if is_time {
            (0i64, cap.elapsed_ms - target_val)
        } else {
            (cap.cumulative.evaluations as i64 - target_val as i64, 0.0)
        };

        rows.push(BudgetRow {
            experiment: experiment.to_string(),
            data: data_name.to_string(),
            split: split_seed,
            seed,
            algorithm: algo.label().to_string(),
            pop_size,
            budget_kind: if is_time { "wall_ms" } else { "evaluations" }.to_string(),
            target_budget: target_val,
            target_label: target_label(is_time, target_val).to_string(),
            reached: cap.reached,
            timed_out: cap.timed_out,
            p_exceeds_budget: !is_time && (pop_size as f64 > target_val),
            generation: cap.generation,
            actual_evaluations: cap.cumulative.evaluations,
            checkpoint_overshoot: eval_overshoot,
            time_overshoot_ms: time_overshoot,
            nominal_slots: cap.cumulative.nominal_slots,
            generated_candidates: cap.cumulative.generated_candidates,
            sample_cases: cap.cumulative.sample_cases,
            cache_hits: cap.cumulative.cache_hits,
            duplicate_candidates: cap.cumulative.duplicate_candidates,
            copies: cap.cumulative.copies,
            retries: cap.cumulative.retries,
            fallbacks: cap.cumulative.fallbacks,
            unique_graph_nodes: cap.last_gen.unique_graph_nodes,
            expanded_nodes: cap.last_gen.expanded_nodes,
            pop_nodes: cap.last_gen.pop_nodes,
            cache_entries: cap.last_gen.cache_entries,
            cache_bytes: cap.last_gen.cache_bytes,
            cache_saturated: cap.last_gen.cache_saturated,
            elapsed_ms: cap.elapsed_ms,
            train_rmse,
            val_rmse,
            test_rmse,
            train_sd,
        });
    }
    Ok(rows)
}

fn write_rows(writer: &mut BufWriter<File>, rows: &[BudgetRow]) -> Result<()> {
    for row in rows {
        serde_json::to_writer(&mut *writer, row)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

fn target_sd(y: &[f64]) -> f64 {
    let n = y.len() as f64;
    let mean = y.iter().sum::<f64>() / n;
    (y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
}

pub fn run() -> Result<()> {
    let mut out_path = PathBuf::from("development/evidence/study-budgets.jsonl");
    let mut n_splits = DEFAULT_SPLITS;
    let mut n_pilot_splits = PILOT_SPLITS;
    let mut args = std::env::args().skip(2);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => {
                let p = args.next().ok_or("expected path after --out")?;
                out_path = PathBuf::from(p);
            }
            "--splits" => {
                let s = args.next().ok_or("expected count after --splits")?;
                n_splits = s.parse()?;
            }
            "--pilot-splits" => {
                let s = args.next().ok_or("expected count after --pilot-splits")?;
                n_pilot_splits = s.parse()?;
            }
            other => return Err(format!("unknown budgets arg '{other}'").into()),
        }
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(&out_path)?;
    let mut writer = BufWriter::new(file);

    let t_total = Instant::now();

    struct SplitBundle {
        name: String,
        split_seed: u64,
        train: Dataset,
        val: Dataset,
        test: Dataset,
        sd: f64,
    }

    let mut eval_splits = Vec::new();
    for ds in DATASETS {
        let loaded = load_benchmark(ds)?;
        let name = format!("{ds:?}");
        for split_idx in 0..n_splits {
            let split_seed = 8000 + split_idx as u64;
            let [train, val, test] = partition(&loaded, split_seed)?;
            let sd = target_sd(&train.y);
            eval_splits.push(SplitBundle {
                name: name.clone(),
                split_seed,
                train,
                val,
                test,
                sd,
            });
        }
    }

    let mut pilot_splits = Vec::new();
    for ds in PILOT_DATASETS {
        let loaded = load_benchmark(ds)?;
        let name = format!("{ds:?}");
        for split_idx in 0..n_pilot_splits {
            let split_seed = 8000 + split_idx as u64;
            let [train, val, test] = partition(&loaded, split_seed)?;
            let sd = target_sd(&train.y);
            pilot_splits.push(SplitBundle {
                name: name.clone(),
                split_seed,
                train,
                val,
                test,
                sd,
            });
        }
    }

    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;

    // 1. Fixed-evaluation P x B grid (parallel across deterministic evaluation runs)
    let eval_targets: Vec<f64> = EVAL_TARGETS.iter().map(|&b| b as f64).collect();
    let mut eval_jobs = Vec::new();
    for (s_idx, _) in eval_splits.iter().enumerate() {
        for algo in ALL_ALGOS {
            for pop in EVAL_POPS {
                eval_jobs.push((s_idx, algo, pop));
            }
        }
    }
    let eval_results: Vec<Vec<BudgetRow>> = pool.install(|| {
        eval_jobs
            .par_iter()
            .map(|&(s_idx, algo, pop)| {
                let b = &eval_splits[s_idx];
                run_budget_trajectory(
                    "fixed_eval",
                    &b.name,
                    &b.train,
                    &b.val,
                    &b.test,
                    b.sd,
                    b.split_seed,
                    algo,
                    pop,
                    &eval_targets,
                    false,
                    EVAL_TIMEOUT_SECS,
                )
                .map_err(|e| e.to_string())
            })
            .collect::<std::result::Result<Vec<_>, String>>()
    })?;
    for rows in &eval_results {
        write_rows(&mut writer, rows)?;
    }
    eprintln!(
        "[budgets] fixed_eval finished ({} runs, {:.1}s)",
        eval_results.len(),
        t_total.elapsed().as_secs_f64()
    );

    // 2. Fixed-evaluation 1e6 & 1e7 feasibility pilot on anchor subset (parallel)
    let pilot_targets: Vec<f64> = PILOT_TARGETS.iter().map(|&b| b as f64).collect();
    let mut pilot_jobs = Vec::new();
    for (s_idx, _) in pilot_splits.iter().enumerate() {
        for algo in PILOT_ALGOS {
            for pop in PILOT_POPS {
                pilot_jobs.push((s_idx, algo, pop));
            }
        }
    }
    let pilot_results: Vec<Vec<BudgetRow>> = pool.install(|| {
        pilot_jobs
            .par_iter()
            .map(|&(s_idx, algo, pop)| {
                let b = &pilot_splits[s_idx];
                run_budget_trajectory(
                    "fixed_eval_pilot",
                    &b.name,
                    &b.train,
                    &b.val,
                    &b.test,
                    b.sd,
                    b.split_seed,
                    algo,
                    pop,
                    &pilot_targets,
                    false,
                    PILOT_TIMEOUT_SECS,
                )
                .map_err(|e| e.to_string())
            })
            .collect::<std::result::Result<Vec<_>, String>>()
    })?;
    for rows in &pilot_results {
        write_rows(&mut writer, rows)?;
    }
    eprintln!(
        "[budgets] fixed_eval_pilot finished ({} runs, {:.1}s)",
        pilot_results.len(),
        t_total.elapsed().as_secs_f64()
    );

    // 3. Fixed wall-clock time budgets (strictly sequential so wall-clock timing has zero contention)
    let time_targets = TIME_TARGETS_MS.to_vec();
    for b in &eval_splits {
        for algo in PILOT_ALGOS {
            for pop in TIME_POPS {
                let rows = run_budget_trajectory(
                    "fixed_time",
                    &b.name,
                    &b.train,
                    &b.val,
                    &b.test,
                    b.sd,
                    b.split_seed,
                    algo,
                    pop,
                    &time_targets,
                    true,
                    5.0,
                )?;
                write_rows(&mut writer, &rows)?;
            }
        }
    }
    eprintln!(
        "[budgets] fixed_time finished ({:.1}s)",
        t_total.elapsed().as_secs_f64()
    );

    writer.flush()?;
    eprintln!(
        "[budgets] complete in {:.1}s -> {}",
        t_total.elapsed().as_secs_f64(),
        out_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use slim_gsgp::ExprNode;

    fn dummy_elite() -> CapturedElite {
        CapturedElite::Gp(GpIndividual::from_expr(ExprNode::Terminal(0)))
    }

    fn mk_stats(gen: usize, evals: usize) -> GenerationStats {
        GenerationStats {
            generation: gen,
            nominal_slots: evals,
            generated_candidates: evals,
            evaluations: evals,
            sample_cases: evals * 10,
            ..GenerationStats::default()
        }
    }

    #[test]
    fn checkpoint_capture_and_overshoot_logic() {
        // P=5000 crosses B=1000 on gen 0 (overshoot=4000) and B=10000 on gen 2.
        let mut tracker = BudgetTracker::new(vec![1_000.0, 10_000.0], false, 10_000.0);
        assert!(matches!(
            tracker.observe(&mk_stats(0, 5_000), 1.0, dummy_elite),
            ControlFlow::Continue(())
        ));
        assert!(matches!(
            tracker.observe(&mk_stats(1, 4_999), 2.0, dummy_elite),
            ControlFlow::Continue(())
        ));
        assert!(matches!(
            tracker.observe(&mk_stats(2, 4_999), 3.0, dummy_elite),
            ControlFlow::Break(())
        ));
        let caps = tracker.finish();
        assert_eq!(caps.len(), 2);
        assert!(caps[0].reached);
        assert_eq!(caps[0].generation, 0);
        assert_eq!(caps[0].cumulative.evaluations, 5_000);
        assert!(caps[1].reached);
        assert_eq!(caps[1].generation, 2);
        assert_eq!(caps[1].cumulative.evaluations, 14_998);
    }

    #[test]
    fn time_budget_checkpoint_capture_stops_cleanly() {
        let mut tracker = BudgetTracker::new(vec![50.0, 200.0, 1_000.0], true, 5_000.0);
        assert!(matches!(
            tracker.observe(&mk_stats(0, 100), 60.0, dummy_elite),
            ControlFlow::Continue(())
        ));
        assert!(matches!(
            tracker.observe(&mk_stats(1, 99), 150.0, dummy_elite),
            ControlFlow::Continue(())
        ));
        assert!(matches!(
            tracker.observe(&mk_stats(2, 99), 1_010.0, dummy_elite),
            ControlFlow::Break(())
        ));
        let caps = tracker.finish();
        assert_eq!(caps.len(), 3);
        assert_eq!(caps[0].generation, 0);
        assert_eq!(caps[1].generation, 2);
        assert_eq!(caps[2].generation, 2);
        assert!(caps.iter().all(|c| c.reached && !c.timed_out));
    }

    #[test]
    fn timeout_marks_remaining_checkpoints_unreached() {
        let mut tracker = BudgetTracker::new(vec![1_000.0, 1_000_000.0], false, 500.0);
        assert!(matches!(
            tracker.observe(&mk_stats(0, 1_200), 50.0, dummy_elite),
            ControlFlow::Continue(())
        ));
        assert!(matches!(
            tracker.observe(&mk_stats(1, 1_200), 510.0, dummy_elite),
            ControlFlow::Break(())
        ));
        let caps = tracker.finish();
        assert_eq!(caps.len(), 2);
        assert!(caps[0].reached && !caps[0].timed_out);
        assert!(!caps[1].reached && caps[1].timed_out);
        assert_eq!(caps[1].cumulative.evaluations, 2_400);
    }
}
