//! Fixed-evaluation and fixed-wall-clock budget allocation & generalization study.
use super::{partition, Result};
use flora::datasets::{load_benchmark, BenchmarkDataset};
use flora::{
    gp_run, gsgp_run, rmse, slim_run, summarize_sample, Dataset, GenerationSnapshot,
    GenerationStats, GpConfig, GpIndividual, GsgpConfig, GsgpTree, LogLevel, RunOptions,
    SlimConfig, SlimIndividual,
};
use rayon::prelude::*;
use serde::Serialize;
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
    fn predict(&self, x: &flora::Matrix) -> Result<Vec<f64>> {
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

    pub fn observe_snap<I: Clone>(
        &mut self,
        t0: Instant,
        snap: GenerationSnapshot<'_, I>,
        stats: &GenerationStats,
        wrap: fn(I) -> CapturedElite,
    ) -> ControlFlow<()> {
        self.observe(stats, t0.elapsed().as_secs_f64() * 1000.0, || {
            wrap(snap.elite.clone())
        })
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

fn run_budget_trajectory(
    experiment: &str,
    split: &SplitBundle,
    algo: StudyAlgo,
    pop_size: usize,
    targets: &[f64],
    is_time: bool,
    timeout_secs: f64,
) -> Result<Vec<BudgetRow>> {
    let seed = split.split_seed * 100;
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
                dataset_name: split.name.clone(),
                pop_size,
                n_iter: max_n_iter,
                seed,
                log_level: LogLevel::None,
                test_elite: false,
                ..GpConfig::default()
            };
            let _ = gp_run(
                &split.train.x,
                &split.train.y,
                &cfg,
                RunOptions::<GpIndividual>::new()
                    .with_record_test(true)
                    .with_observer(&mut |s, st| tracker.observe_snap(t0, s, st, CapturedElite::Gp)),
            )?;
        }
        StudyAlgo::GsgpXo05 | StudyAlgo::GsgpMut => {
            let cfg = GsgpConfig {
                dataset_name: split.name.clone(),
                pop_size,
                n_iter: max_n_iter,
                p_xo: if algo == StudyAlgo::GsgpXo05 {
                    0.5
                } else {
                    0.0
                },
                init_depth: 6,
                reconstruct: true,
                seed,
                log_level: LogLevel::None,
                test_elite: false,
                ..GsgpConfig::default()
            };
            let _ = gsgp_run(
                &split.train.x,
                &split.train.y,
                &cfg,
                RunOptions::<GsgpTree>::new()
                    .with_record_test(true)
                    .with_observer(&mut |s, st| {
                        tracker.observe_snap(t0, s, st, CapturedElite::Gsgp)
                    }),
            )?;
        }
        StudyAlgo::SlimPlus02 | StudyAlgo::SlimPlus05 => {
            let cfg = SlimConfig {
                dataset_name: split.name.clone(),
                pop_size,
                n_iter: max_n_iter,
                p_inflate: if algo == StudyAlgo::SlimPlus02 {
                    0.2
                } else {
                    0.5
                },
                seed,
                log_level: LogLevel::None,
                test_elite: false,
                ..SlimConfig::default()
            };
            let _ = slim_run(
                &split.train.x,
                &split.train.y,
                &cfg,
                RunOptions::<SlimIndividual>::new()
                    .with_record_test(false)
                    .with_observer(&mut |s, st| {
                        tracker.observe_snap(t0, s, st, CapturedElite::Slim)
                    }),
            )?;
        }
    }

    // Score checkpoint elites post-hoc on validation and held-out test sets.
    let mut rows = Vec::new();
    for cap in tracker.finish() {
        let target_val = targets[cap.target_idx];
        let val_rmse = rmse(&split.val.y, &cap.elite.predict(&split.val.x)?);
        let test_rmse = rmse(&split.test.y, &cap.elite.predict(&split.test.x)?);
        let train_rmse = cap.elite.train_fitness();

        let (eval_overshoot, time_overshoot) = if is_time {
            (0i64, cap.elapsed_ms - target_val)
        } else {
            (cap.cumulative.evaluations as i64 - target_val as i64, 0.0)
        };

        rows.push(BudgetRow {
            experiment: experiment.to_string(),
            data: split.name.clone(),
            split: split.split_seed,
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
            train_sd: split.sd,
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

struct SplitBundle {
    name: String,
    split_seed: u64,
    train: Dataset,
    val: Dataset,
    test: Dataset,
    sd: f64,
}

fn load_splits(datasets: &[BenchmarkDataset], n_splits: usize) -> Result<Vec<SplitBundle>> {
    let mut splits = Vec::new();
    for &ds in datasets {
        let loaded = load_benchmark(ds)?;
        let name = format!("{ds:?}");
        for split_idx in 0..n_splits {
            let split_seed = 8000 + split_idx as u64;
            let [train, val, test] = partition(&loaded, split_seed)?;
            let sd = summarize_sample(&train.y)?.std_sample;
            splits.push(SplitBundle {
                name: name.clone(),
                split_seed,
                train,
                val,
                test,
                sd,
            });
        }
    }
    Ok(splits)
}

struct GridRunner<'a> {
    pool: &'a rayon::ThreadPool,
    writer: &'a mut BufWriter<File>,
    t_total: Instant,
}

impl GridRunner<'_> {
    fn run_parallel(
        &mut self,
        experiment: &str,
        splits: &[SplitBundle],
        algos: &[StudyAlgo],
        pops: &[usize],
        targets: &[usize],
        timeout_secs: f64,
    ) -> Result<()> {
        let targets: Vec<f64> = targets.iter().map(|&b| b as f64).collect();
        let jobs: Vec<(usize, StudyAlgo, usize)> = (0..splits.len())
            .flat_map(|s_idx| {
                algos
                    .iter()
                    .flat_map(move |&algo| pops.iter().map(move |&pop| (s_idx, algo, pop)))
            })
            .collect();
        let results: Vec<Vec<BudgetRow>> = self.pool.install(|| {
            jobs.par_iter()
                .map(|&(s_idx, algo, pop)| {
                    run_budget_trajectory(
                        experiment,
                        &splits[s_idx],
                        algo,
                        pop,
                        &targets,
                        false,
                        timeout_secs,
                    )
                    .map_err(|e| e.to_string())
                })
                .collect::<std::result::Result<Vec<_>, String>>()
        })?;
        for rows in &results {
            write_rows(self.writer, rows)?;
        }
        eprintln!(
            "[budgets] {experiment} finished ({} runs, {:.1}s)",
            results.len(),
            self.t_total.elapsed().as_secs_f64()
        );
        Ok(())
    }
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
    let mut writer = BufWriter::new(File::create(&out_path)?);
    let t_total = Instant::now();
    let eval_splits = load_splits(&DATASETS, n_splits)?;
    let pilot_splits = load_splits(&PILOT_DATASETS, n_pilot_splits)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
    let mut runner = GridRunner {
        pool: &pool,
        writer: &mut writer,
        t_total,
    };

    // 1. Fixed-evaluation P x B grid (parallel across deterministic evaluation runs)
    runner.run_parallel(
        "fixed_eval",
        &eval_splits,
        &ALL_ALGOS,
        &EVAL_POPS,
        &EVAL_TARGETS,
        EVAL_TIMEOUT_SECS,
    )?;

    // 2. Fixed-evaluation 1e6 & 1e7 feasibility pilot on anchor subset (parallel)
    runner.run_parallel(
        "fixed_eval_pilot",
        &pilot_splits,
        &PILOT_ALGOS,
        &PILOT_POPS,
        &PILOT_TARGETS,
        PILOT_TIMEOUT_SECS,
    )?;

    // 3. Fixed wall-clock time budgets (strictly sequential so wall-clock timing has zero contention)
    let time_targets = TIME_TARGETS_MS.to_vec();
    for b in &eval_splits {
        for algo in PILOT_ALGOS {
            for pop in TIME_POPS {
                let rows =
                    run_budget_trajectory("fixed_time", b, algo, pop, &time_targets, true, 5.0)?;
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
    use flora::ExprNode;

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
