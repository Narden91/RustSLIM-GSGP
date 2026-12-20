//! Rust operator, validation pruning, scalability, budget, and elite trajectory experiments.
#[path = "study/budgets.rs"]
mod budgets;
#[path = "study/gp_sampling.rs"]
mod gp_sampling;
#[path = "study/scalability.rs"]
mod scalability;
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::json;
use slim_gsgp::datasets::{load_benchmark, BenchmarkDataset};
use slim_gsgp::{
    gp, gsgp, rmse, slim_with_trajectory, Dataset, ExprNode, FunctionOp, GpConfig, GsgpConfig,
    LocationMode, LogLevel, RunTrajectory, SlimConfig, SlimIndividual, SlimVersion, StnBuilder,
};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SEEDS: usize = 3;
const SPLITS: usize = 12;
const MARGIN: f64 = 0.05;
const DATA: [BenchmarkDataset; 4] = [
    BenchmarkDataset::ConcreteStrength,
    BenchmarkDataset::EfficiencyHeating,
    BenchmarkDataset::Airfoil,
    BenchmarkDataset::Diabetes,
];
const VERSIONS: [SlimVersion; 6] = [
    SlimVersion::PlusSig2,
    SlimVersion::MulSig2,
    SlimVersion::PlusSig1,
    SlimVersion::MulSig1,
    SlimVersion::PlusAbs,
    SlimVersion::MulAbs,
];

fn sampling() {
    use ExprNode::Terminal;
    let add = |a, b| ExprNode::Binary {
        op: FunctionOp::Add,
        left: Box::new(a),
        right: Box::new(b),
    };
    let left = add(Terminal(0), Terminal(1));
    let tree = add(left.clone(), Terminal(2));
    let donor = add(Terminal(3), Terminal(3));
    let subtrees = [left, Terminal(0), Terminal(1), Terminal(2)];
    let mut uniform = [0; 4];
    let mut reference = [0; 4];
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut fallback = 0;
    for _ in 0..10000 {
        // The donor's changed leaf identifies the actual subtree selected by Rust.
        let (_, child) = slim_gsgp::tree::crossover_trees(&tree, &donor, &mut rng);
        let ExprNode::Binary { left, right, .. } = &child else {
            unreachable!()
        };
        let chosen = if **left == Terminal(3) { right } else { left };
        uniform[subtrees
            .iter()
            .position(|t| t == chosen.as_ref())
            .expect("fixture subtree")] += 1;
        // 0.1.10 random_subtree_picker reuses p for stop and left thresholds.
        // On this three-node branch both thresholds are 1/3.
        let index = if rng.gen::<f64>() >= 0.75 {
            3
        } else if rng.gen::<f64>() < 1. / 3. {
            0
        } else {
            2
        };
        reference[index] += 1;
        // Replay the depth-three crossover acceptance rule with two valid parents.
        if !(0..64).any(|_| {
            let (a, b) = slim_gsgp::tree::crossover_trees(&tree, &tree, &mut rng);
            a.depth() <= 3 || b.depth() <= 3
        }) {
            fallback += 1;
        }
    }
    println!(
        "{}",
        json!({"sampling":uniform,"reference_rule":reference,"fallback_replay":fallback})
    );
}

fn partition(data: &Dataset, seed: u64) -> Result<[Dataset; 3]> {
    let n = data.n_samples();
    let mut ids: Vec<_> = (0..n).collect();
    ids.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    let take = |ix: &[usize]| {
        Dataset::new(
            data.x.select_rows(ix)?,
            ix.iter().map(|&i| data.y[i]).collect(),
        )
    };
    Ok([
        take(&ids[..3 * n / 5])?,
        take(&ids[3 * n / 5..4 * n / 5])?,
        take(&ids[4 * n / 5..])?,
    ])
}

fn score(model: &SlimIndividual, data: &Dataset) -> Result<f64> {
    let error = rmse(&data.y, &model.predict(&data.x)?);
    if !error.is_finite() {
        return Err("nonfinite model RMSE".into());
    }
    Ok(error)
}

fn subset(model: &SlimIndividual, keep: &[usize]) -> Result<SlimIndividual> {
    let blocks = model.blocks.as_ref().ok_or("missing reconstruction")?;
    Ok(SlimIndividual::try_from_blocks(
        model.version,
        keep.iter().map(|&i| blocks[i].as_ref().clone()).collect(),
    )?)
}

fn rank(model: &SlimIndividual, keep: &[usize], val: &Dataset) -> Result<Vec<usize>> {
    let mut errors = Vec::new();
    for &i in &keep[1..] {
        let reduced: Vec<_> = keep.iter().copied().filter(|&j| j != i).collect();
        errors.push((score(&subset(model, &reduced)?, val)?, i));
    }
    errors.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(errors.into_iter().map(|(_, i)| i).collect())
}

fn prune(
    model: &SlimIndividual,
    val: &Dataset,
    test: &Dataset,
    seed: u64,
) -> Result<(serde_json::Value, f64)> {
    let remove = model.size / 2;
    let mut candidates = Vec::new();
    for method in ["intact", "random", "recent", "single", "greedy"] {
        let start = Instant::now();
        let mut keep: Vec<_> = (0..model.size).collect();
        if remove > 0 {
            match method {
                "intact" => (),
                "recent" => keep.truncate(model.size - remove),
                "random" => {
                    keep[1..].shuffle(&mut ChaCha8Rng::seed_from_u64(seed ^ 0xab1a));
                    keep.truncate(model.size - remove);
                    keep.sort_unstable();
                }
                "single" => {
                    let order = rank(model, &keep, val)?;
                    keep.retain(|i| !order[..remove].contains(i));
                }
                "greedy" => {
                    for _ in 0..remove {
                        let drop = rank(model, &keep, val)?[0];
                        keep.retain(|&i| i != drop);
                    }
                }
                _ => unreachable!(),
            }
        }
        let candidate = subset(model, &keep)?;
        candidates.push((method, keep, candidate, start.elapsed().as_micros()));
    }
    // All choices are final before the first held-out score.
    let mut rows = json!({});
    let mut errors = std::collections::BTreeMap::new();
    for (method, keep, candidate, us) in candidates {
        let start = Instant::now();
        let error = score(&candidate, test)?;
        let test_us = start.elapsed().as_micros();
        errors.insert(method, error);
        rows[method] = json!({"keep":keep,"nodes":candidate.nodes_count,"rmse":error,"prune_us":us,"test_us":test_us});
    }
    Ok((rows, errors["greedy"] - errors["intact"]))
}

fn network(runs: &[RunTrajectory], mode: LocationMode) -> Result<serde_json::Value> {
    let mut builder = StnBuilder::new(mode);
    let mut ends = StnBuilder::new(mode);
    for run in runs {
        builder.add_trajectory(run)?;
        let mut last = run.events.last().ok_or("empty trajectory")?.clone();
        last.first_gen = 0;
        last.hold_len = 1;
        ends.add_trajectory(&RunTrajectory {
            events: vec![last],
            total_generations: 1,
            ..run.clone()
        })?;
    }
    let g = builder.build()?;
    let total = g.nodes.iter().map(|n| n.visits).sum::<usize>() as f64;
    let entropy = g
        .nodes
        .iter()
        .map(|n| {
            let p = n.visits as f64 / total;
            -p * p.ln()
        })
        .sum::<f64>();
    let shared = g.nodes.iter().filter(|n| n.run_count > 1).count();
    let final_nodes = ends.build()?.nodes.len();
    let paths: Vec<_> = g.metrics.per_run.iter().map(|r| r.n_transitions).collect();
    let revisits: Vec<_> = g
        .metrics
        .per_run
        .iter()
        .map(|r| 1 + r.n_transitions - r.n_unique_nodes)
        .collect();
    Ok(
        json!({"nodes":g.nodes.len(),"shared":shared,"final_nodes":final_nodes,"entropy":entropy,"paths":paths,"revisits":revisits}),
    )
}

// Integrate the smaller t(11) tail directly to avoid cancellation near zero.
// With t = sqrt(11) cot(theta), the density is proportional to sin^10(theta).
fn upper_tail(t: f64) -> f64 {
    let step = 11_f64.sqrt().atan2(t.abs()) / 512.;
    let density = |i| (f64::from(i) * step).sin().powi(10);
    let sum = (1..512)
        .map(|i| density(i) * if i % 2 == 0 { 2. } else { 4. })
        .sum::<f64>();
    let small = step * (sum + density(512)) / 3. / (63. * std::f64::consts::PI / 256.);
    if t < 0. {
        1. - small
    } else {
        small
    }
}
fn equivalence(deltas: &[f64]) -> serde_json::Value {
    assert_eq!(deltas.len(), 12);
    let mean = deltas.iter().sum::<f64>() / 12.;
    let se = (deltas.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / 132.).sqrt();
    if se == 0. {
        return json!({"mean":mean,"decision":"inconclusive: zero split variance"});
    }
    let comparisons = (VERSIONS.len() * DATA.len()) as f64;
    let mut lo = 0.;
    let mut hi = 20.;
    for _ in 0..60 {
        let t = (lo + hi) / 2.;
        if upper_tail(t) > 0.05 / comparisons {
            lo = t;
        } else {
            hi = t;
        }
    }
    let lower = upper_tail((mean + MARGIN) / se);
    let upper = upper_tail((MARGIN - mean) / se);
    let adjusted = (lower.max(upper) * comparisons).min(1.);
    json!({"mean":mean,"interval":[mean-hi*se,mean+hi*se],"lower_p":lower,"upper_p":upper,"adjusted_p":adjusted,
        "decision":if adjusted<0.05 {"equivalent"} else {"inconclusive"}})
}

fn baselines(train: &Dataset, test: &Dataset, seed: u64) -> Result<serde_json::Value> {
    let a = GpConfig {
        seed,
        pop_size: 64,
        n_iter: 30,
        init_depth: 4,
        test_elite: false,
        log_level: LogLevel::None,
        ..Default::default()
    };
    let b = GsgpConfig {
        seed,
        pop_size: 64,
        n_iter: 30,
        init_depth: 4,
        test_elite: false,
        log_level: LogLevel::None,
        reconstruct: true,
        ..Default::default()
    };
    let before = format!("{a:?}{b:?}");
    let tree = gp(&train.x, &train.y, None, None, &a)?;
    let dag = gsgp(&train.x, &train.y, None, None, &b)?;
    assert_eq!(before, format!("{a:?}{b:?}"));
    let gp_error = rmse(&test.y, &tree.predict(&test.x)?);
    let gsgp_error = rmse(&test.y, &dag.predict(&test.x)?);
    if !gp_error.is_finite() || !gsgp_error.is_finite() {
        return Err("nonfinite baseline".into());
    }
    Ok(json!({"gp":gp_error,"gsgp":gsgp_error}))
}

fn main() -> Result<()> {
    let pilot = match std::env::args().nth(1).as_deref() {
        Some("pilot") => true,
        Some("confirm") => false,
        Some("sampling") => return gp_sampling::compare(),
        Some("--scalability-trial") => return scalability::run_trial(),
        Some("budgets") => return budgets::run(),
        _ => {
            return Err("expected pilot, confirm, sampling, --scalability-trial, or budgets".into())
        }
    };
    sampling();
    for dataset in DATA {
        let data = load_benchmark(dataset)?;
        let name = format!("{dataset:?}");
        let mut differences = vec![Vec::new(); VERSIONS.len()];
        for split in 0..if pilot { 1 } else { SPLITS } {
            let split_seed = if pilot { 7000 } else { 8000 + split as u64 };
            let [train, val, test] = partition(&data, split_seed)?;
            let n = train.y.len() as f64;
            let mean = train.y.iter().sum::<f64>() / n;
            let sd = (train.y.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / (n - 1.)).sqrt();
            let seeds: Vec<_> = (0..SEEDS).map(|i| split_seed * 100 + i as u64).collect();
            for &seed in &seeds {
                let errors = baselines(&train, &test, seed)?;
                println!(
                    "{}",
                    json!({"data":name,"split":split_seed,"sd":sd,"seed":seed,"baseline":errors})
                );
            }
            for (index, version) in VERSIONS.into_iter().enumerate() {
                let variant = format!("{version:?}");
                let mut trajectories = Vec::new();
                let mut delta = 0.;
                for &seed in &seeds {
                    let config = SlimConfig {
                        seed,
                        slim_version: version,
                        pop_size: 64,
                        n_iter: 30,
                        init_depth: 4,
                        test_elite: false,
                        log_level: LogLevel::None,
                        ..Default::default()
                    };
                    let before = format!("{config:?}");
                    let start = Instant::now();
                    let (model, run) = slim_with_trajectory(
                        &train.x,
                        &train.y,
                        None,
                        None,
                        &config,
                        &variant,
                        seed.to_string(),
                    )?;
                    let train_us = start.elapsed().as_micros();
                    assert_eq!(before, format!("{config:?}"));
                    if run.events.iter().any(|e| !e.train_fitness.is_finite())
                        || run
                            .events
                            .windows(2)
                            .any(|p| p[1].train_fitness > p[0].train_fitness)
                    {
                        return Err("invalid elite sequence".into());
                    }
                    let target = run
                        .events
                        .iter()
                        .find(|e| e.train_fitness <= sd)
                        .map(|e| e.first_gen);
                    let (scores, change) = prune(&model, &val, &test, seed)?;
                    delta += change;
                    println!(
                        "{}",
                        json!({"data":name,"split":split_seed,"variant":variant,"seed":seed,"train_us":train_us,"target":target,"scores":scores})
                    );
                    trajectories.push(run);
                }
                if sd > 0. {
                    differences[index].push(delta / (SEEDS as f64 * sd));
                }
                for mode in [
                    LocationMode::Genotype,
                    LocationMode::Structural,
                    LocationMode::Phenotype { sig_digits: 1 },
                    LocationMode::Phenotype { sig_digits: 3 },
                    LocationMode::Phenotype { sig_digits: 6 },
                ] {
                    let metrics = network(&trajectories, mode)?;
                    println!(
                        "{}",
                        json!({"data":name,"split":split_seed,"variant":variant,"mode":format!("{mode:?}"),"network":metrics})
                    );
                }
            }
        }
        if !pilot {
            for (version, deltas) in VERSIONS.iter().zip(differences) {
                let result = if deltas.len() == SPLITS {
                    equivalence(&deltas)
                } else {
                    json!({"decision":"constant target: raw errors only"})
                };
                println!(
                    "{}",
                    json!({"data":name,"variant":format!("{version:?}"),"tost":result})
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_tost_checks_tail_and_margin() {
        assert!(upper_tail(100.) > 0. && upper_tail(100.) < 1e-16);
        assert!((upper_tail(0.) - 0.5).abs() < 1e-12);
        assert!((upper_tail(2.20098516) - 0.025).abs() < 1e-8);
        for (center, decision) in [
            (0., "equivalent"),
            (MARGIN, "inconclusive"),
            (-MARGIN, "inconclusive"),
        ] {
            let values: Vec<_> = (0..12).map(|i| center + (i as f64 - 5.5) * 0.001).collect();
            assert_eq!(equivalence(&values)["decision"], decision);
        }
    }
}
