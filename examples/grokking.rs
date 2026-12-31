//! Delayed generalization pilot. Write one JSON record per run to stdout.
#[path = "grokking/confirmation.rs"]
mod confirmation;
use flora::{
    gp_run, gsgp_run, rmse, slim_run, stn::classify_transition, FitnessMetric, GpConfig,
    GpIndividual, GsgpConfig, GsgpTree, LogLevel, Matrix, RunOptions, SlimBlock, SlimConfig,
    SlimIndividual, TransitionKind,
};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::io::{self, Write};
use std::ops::ControlFlow;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

#[derive(Clone, Copy, Serialize)]
enum Target {
    Cubic,
    ProductLinear,
    Difference,
}
#[derive(Clone, Copy, Serialize)]
enum Control {
    Clean,
    Permuted,
    Noise,
    Irrelevant,
}
#[derive(Clone, Copy, Serialize)]
enum Method {
    Gp,
    Gsgp,
    Slim,
}
#[derive(Clone, Copy)]
enum Split {
    Train(usize),
    Validation,
    Outside,
    Test,
    Probe,
}

fn sample(
    target: Target,
    control: Control,
    seed: u64,
    split: Split,
) -> flora::Result<(Matrix, Vec<f64>)> {
    let (n, stream) = match split {
        Split::Train(rows) => (rows, 0),
        Split::Validation => (128, 1),
        Split::Outside => (128, 2),
        Split::Test => (1024, 3),
        Split::Probe => (128, 8),
    };
    // Separate streams keep signal coordinates paired across controls.
    let mut rng = ChaCha8Rng::seed_from_u64(seed * 16 + stream);
    let mut extra = ChaCha8Rng::seed_from_u64(seed * 16 + stream + 4);
    let mut rows = Vec::with_capacity(n);
    let mut labels = Vec::with_capacity(n);
    for _ in 0..n {
        let mut coordinate = || -> f64 {
            if matches!(split, Split::Outside) {
                extra_sign(&mut rng) * rng.gen_range(1.0..2.0)
            } else {
                rng.gen_range(-1.0..1.0)
            }
        };
        let x = coordinate();
        let y = coordinate();
        let (mut row, value) = match target {
            Target::Cubic => (vec![x], x * x * x),
            Target::ProductLinear => (vec![x, y], x * y + x),
            Target::Difference => (vec![x, y], x * x - y * y),
        };
        if matches!(control, Control::Irrelevant) {
            row.extend((0..4).map(|_| extra.gen_range(-1.0..1.0)));
        }
        rows.push(row);
        labels.push(value);
    }
    if matches!(split, Split::Train(_)) {
        match control {
            Control::Permuted => labels.shuffle(&mut extra),
            Control::Noise => labels
                .iter_mut()
                .for_each(|v| *v += extra.gen_range(-0.1..0.1)),
            _ => {}
        }
    }
    Ok((Matrix::from_rows(&rows)?, labels))
}

fn extra_sign(rng: &mut ChaCha8Rng) -> f64 {
    if rng.gen_bool(0.5) {
        1.0
    } else {
        -1.0
    }
}

#[derive(Clone, Serialize)]
struct Point {
    generation: usize,
    calls: usize,
    train: f64,
    validation: f64,
    outside: f64,
    nodes: usize,
    blocks: Option<usize>,
    founder_changed: Option<bool>,
    deflation: Option<bool>,
    prediction_step: Option<f64>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    NeverMemorized,
    Censored { m: usize, last: usize },
    Delayed { m: usize, g: usize, log_delay: f64 },
}

fn detect(trace: &[Point]) -> Outcome {
    // A generation with no new fitness calls cannot extend persistence.
    let mut points: Vec<_> = trace.iter().filter(|p| p.calls > 0).collect();
    points.dedup_by_key(|p| p.calls);
    let Some(start) = points
        .windows(3)
        .position(|w| w.iter().all(|p| p.train <= 0.05))
    else {
        return Outcome::NeverMemorized;
    };
    let tail = &points[start..];
    let m = tail[0].calls;
    for (i, w) in tail.windows(3).enumerate() {
        if w[0].validation < 0.20 {
            let g = w[0].calls;
            if i >= 3 && g - m >= 200 && w.iter().all(|p| p.validation <= 0.10 && p.train <= 0.05) {
                return Outcome::Delayed {
                    m,
                    g,
                    log_delay: (g as f64 / m as f64).log10(),
                };
            }
            // A gradual or early improvement breaks the required poor interval.
            break;
        }
        if w[0].train > 0.05 {
            break;
        }
    }
    Outcome::Censored {
        m,
        last: tail[tail.len() - 1].calls,
    }
}

#[derive(Serialize)]
struct Run {
    target: Target,
    control: Control,
    method: Method,
    data_seed: u64,
    search_seed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    training_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    labels_changed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay: Option<Replay>,
    outcome: Outcome,
    trace: Vec<Point>,
}

#[derive(Serialize)]
struct Replay {
    confirmed: bool,
    test_rmse: Vec<f64>,
    before: flora::ExprNode,
    after: flora::ExprNode,
}

#[derive(Clone, Copy)]
enum Phase {
    Pilot,
    Search(usize),
    Replicate(usize),
}

fn counted(calls: &Arc<AtomicUsize>) -> FitnessMetric {
    let counter = Arc::clone(calls);
    FitnessMetric::custom("counted_rmse", move |actual, predicted| {
        counter.fetch_add(1, Ordering::Relaxed);
        rmse(actual, predicted)
    })
}

fn run(
    target: Target,
    control: Control,
    method: Method,
    data_seed: u64,
    search_seed: u64,
    phase: Phase,
) -> Result<Run, Box<dyn std::error::Error>> {
    let training_rows = match phase {
        Phase::Pilot => None,
        Phase::Search(n) | Phase::Replicate(n) => Some(n),
    };
    let (x, y) = sample(
        target,
        control,
        data_seed,
        Split::Train(training_rows.unwrap_or(12)),
    )?;
    // A uniform permutation can be the identity, especially with three labels.
    let labels_changed = match (control, training_rows) {
        (Control::Permuted, Some(n)) => {
            let (_, original) = sample(target, Control::Clean, data_seed, Split::Train(n))?;
            Some(original != y)
        }
        _ => None,
    };
    let (v, vy) = sample(target, control, data_seed, Split::Validation)?;
    let (z, zy) = sample(target, control, data_seed, Split::Outside)?;
    let calls = Arc::new(AtomicUsize::new(0));
    let metric = counted(&calls);
    let mut trace = Vec::new();
    let mut previous: Option<Vec<f64>> = None;
    let mut lineage: Option<Vec<Arc<SlimBlock>>> = None;
    // Observer callbacks return ControlFlow. Retain the first failed measurement.
    let mut status: Result<(), Box<dyn std::error::Error>> = Ok(());
    let mut record = |generation,
                      train: Option<f64>,
                      nodes,
                      blocks: Option<&[Arc<SlimBlock>]>,
                      predictions: flora::Result<Vec<f64>>,
                      outside: flora::Result<Vec<f64>>|
     -> ControlFlow<()> {
        if status.is_ok() {
            status = (|| -> Result<(), Box<dyn std::error::Error>> {
                let predictions = predictions?;
                let train = train.ok_or("missing elite fitness")?;
                let validation = rmse(&vy, &predictions);
                let outside = rmse(&zy, &outside?);
                let prediction_step = previous.as_ref().map(|p| rmse(p, &predictions));
                if ![train, validation, outside]
                    .into_iter()
                    .chain(prediction_step)
                    .all(f64::is_finite)
                {
                    return Err("nonfinite pilot observation".into());
                }
                let pair = lineage.as_deref().zip(blocks);
                trace.push(Point {
                    generation,
                    calls: calls.load(Ordering::Relaxed),
                    train,
                    validation,
                    outside,
                    nodes,
                    blocks: blocks.map(<[_]>::len),
                    founder_changed: pair.map(|(a, b)| !Arc::ptr_eq(&a[0], &b[0])),
                    deflation: pair
                        .map(|(a, b)| classify_transition(a, b) == TransitionKind::Deflate),
                    prediction_step,
                });
                previous = Some(predictions);
                lineage = blocks.map(<[_]>::to_vec);
                Ok(())
            })();
        }
        ControlFlow::Continue(())
    };
    let mut elites = Vec::new();
    match method {
        Method::Gp => {
            let cfg = GpConfig {
                pop_size: 40,
                n_iter: 60,
                init_depth: 4,
                seed: search_seed,
                fitness_function: metric,
                test_elite: false,
                log_level: LogLevel::None,
                ..Default::default()
            };
            let _ = gp_run(
                &x,
                &y,
                &cfg,
                RunOptions::<GpIndividual>::new()
                    .with_record_test(true)
                    .with_observer(&mut |s, _| {
                        if matches!(phase, Phase::Replicate(_)) {
                            elites.push(s.elite.clone());
                        }
                        record(
                            s.generation,
                            s.elite.fitness,
                            s.elite.node_count,
                            None,
                            s.elite.predict(&v),
                            s.elite.predict(&z),
                        )
                    }),
            )?;
        }
        Method::Gsgp => {
            let cfg = GsgpConfig {
                pop_size: 40,
                n_iter: 60,
                init_depth: 4,
                seed: search_seed,
                fitness_function: metric,
                reconstruct: true,
                test_elite: false,
                log_level: LogLevel::None,
                ..Default::default()
            };
            let _ = gsgp_run(
                &x,
                &y,
                &cfg,
                RunOptions::<GsgpTree>::new()
                    .with_record_test(true)
                    .with_observer(&mut |s, _| {
                        record(
                            s.generation,
                            s.elite.fitness,
                            s.elite.nodes,
                            None,
                            s.elite.predict(&v),
                            s.elite.predict(&z),
                        )
                    }),
            )?;
        }
        Method::Slim => {
            let cfg = SlimConfig {
                pop_size: 40,
                n_iter: 60,
                init_depth: 4,
                seed: search_seed,
                fitness_function: metric,
                test_elite: false,
                log_level: LogLevel::None,
                ..Default::default()
            };
            let _ = slim_run(
                &x,
                &y,
                &cfg,
                RunOptions::<SlimIndividual>::new()
                    .with_record_test(false)
                    .with_observer(&mut |s, _| {
                        record(
                            s.generation,
                            s.elite.fitness,
                            s.elite.nodes_count,
                            s.elite.blocks.as_deref(),
                            s.elite.predict(&v),
                            s.elite.predict(&z),
                        )
                    }),
            )?;
        }
    }
    status?;
    let outcome = detect(&trace);
    // Test the same elite sequence only after validation fixes the event times.
    let replay = if let (Phase::Replicate(_), Outcome::Delayed { m, g, .. }) = (phase, &outcome) {
        let (test, labels) = sample(target, control, data_seed, Split::Test)?;
        let mut test_rmse = Vec::with_capacity(elites.len());
        for elite in &elites {
            let score = rmse(&labels, &elite.predict(&test)?);
            if !score.is_finite() {
                return Err("nonfinite replay score".into());
            }
            test_rmse.push(score);
        }
        let i = trace
            .iter()
            .position(|p| p.calls == *g)
            .ok_or("missing transition")?;
        let start = trace
            .iter()
            .position(|p| p.calls == *m)
            .ok_or("missing memorization")?;
        // Never move either boundary to improve agreement on the test sample.
        let confirmed = test_rmse[start..i].iter().all(|&score| score >= 0.20)
            && test_rmse[i..i + 3].iter().all(|&score| score <= 0.10);
        Some(Replay {
            confirmed,
            test_rmse,
            before: elites[i - 1].expr.clone(),
            after: elites[i].expr.clone(),
        })
    } else {
        None
    };
    Ok(Run {
        target,
        control,
        method,
        data_seed,
        search_seed,
        training_rows,
        labels_changed,
        replay,
        outcome,
        trace,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["confirm"] {
        confirmation::study(&mut out)?;
        out.flush()?;
        return Ok(());
    }
    if !args.is_empty() {
        sweep(&mut out, &args)?;
        out.flush()?;
        return Ok(());
    }
    for target in [Target::Cubic, Target::ProductLinear, Target::Difference] {
        for control in [
            Control::Clean,
            Control::Permuted,
            Control::Noise,
            Control::Irrelevant,
        ] {
            for method in [Method::Gp, Method::Gsgp, Method::Slim] {
                for data in [101, 102] {
                    for search in [201, 202] {
                        serde_json::to_writer(
                            &mut out,
                            &run(target, control, method, data, search, Phase::Pilot)?,
                        )?;
                        writeln!(out)?;
                    }
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

fn sweep(out: &mut impl Write, args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut batch = |target, control, phase, seeds: std::ops::RangeInclusive<u64>| {
        for seed in seeds {
            let result = run(target, control, Method::Gp, seed, seed + 1000, phase)?;
            serde_json::to_writer(&mut *out, &result)?;
            writeln!(out)?;
        }
        Ok::<_, Box<dyn std::error::Error>>(())
    };
    match args {
        [cmd] if cmd == "search" => {
            for target in [Target::Cubic, Target::ProductLinear, Target::Difference] {
                for n in [3, 4, 6, 8] {
                    batch(target, Control::Clean, Phase::Search(n), 1001..=1064)?;
                }
            }
        }
        [cmd, target, n] if cmd == "replicate" => {
            let target = match target.as_str() {
                "Cubic" => Target::Cubic,
                "ProductLinear" => Target::ProductLinear,
                "Difference" => Target::Difference,
                _ => return Err("unknown target".into()),
            };
            let n = n.parse()?;
            if !matches!(n, 3 | 4 | 6 | 8) {
                return Err("expected 3, 4, 6 or 8 training rows".into());
            }
            for control in [
                Control::Clean,
                Control::Permuted,
                Control::Noise,
                Control::Irrelevant,
            ] {
                batch(target, control, Phase::Replicate(n), 3001..=3128)?;
            }
        }
        _ => return Err("expected search or replicate TARGET ROWS".into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archived_witness_replays_both_expressions_across_the_delay() {
        let (x, y) = sample(Target::Difference, Control::Clean, 3047, Split::Train(3)).unwrap();
        let cfg = GpConfig {
            seed: 4047,
            pop_size: 40,
            n_iter: 60,
            init_depth: 4,
            n_jobs: 1,
            fitness_function: FitnessMetric::custom("counted_rmse", rmse),
            test_elite: false,
            log_level: LogLevel::None,
            ..Default::default()
        };
        let mut expressions = Vec::new();
        let pedigree = flora::gp::gp_pedigree(&x, &y, &cfg, 0.0, |s| {
            expressions.push(serde_json::to_value(&s.elite.expr).unwrap());
        })
        .unwrap();
        let _ = gp_run(
            &x,
            &y,
            &cfg,
            RunOptions::<GpIndividual>::new()
                .with_record_test(true)
                .with_observer(&mut |s, _| {
                    assert_eq!(
                        expressions[s.generation],
                        serde_json::to_value(&s.elite.expr).unwrap()
                    );
                    ControlFlow::Continue(())
                }),
        )
        .unwrap();
        let archive = run(
            Target::Difference,
            Control::Clean,
            Method::Gp,
            3047,
            4047,
            Phase::Replicate(3),
        )
        .unwrap();
        assert!(matches!(
            archive.outcome,
            Outcome::Delayed { m: 196, g: 820, .. }
        ));
        let replay = archive.replay.unwrap();
        assert!(replay.confirmed);
        let before = serde_json::to_value(replay.before).unwrap();
        let after = serde_json::to_value(replay.after).unwrap();
        assert!(expressions[4..20].iter().all(|e| *e == before));
        assert!(expressions[20..23].iter().all(|e| *e == after));
        for i in 1..=60 {
            assert_eq!(pedigree.parents[i].len(), 40);
            assert_eq!(pedigree.parents[i][0], [pedigree.best[i - 1]; 2]);
        }
    }

    #[test]
    fn slim_limit_includes_base_even_when_deflation_falls_back_to_inflation() {
        let (x, y) = sample(Target::Difference, Control::Clean, 6001, Split::Train(3)).unwrap();
        for (limit, inflate) in [(1, 0.0), (1, 1.0), (3, 1.0)] {
            let cfg = SlimConfig {
                pop_size: 40,
                n_iter: 10,
                init_depth: 4,
                seed: 7001,
                p_inflate: inflate,
                copy_parent: false,
                test_elite: false,
                log_level: LogLevel::None,
                ..Default::default()
            };
            flora::slim::slim_block_limit(
                &x,
                &y,
                &cfg,
                std::num::NonZeroUsize::new(limit).unwrap(),
                |s| assert!((1..=limit).contains(&s.elite.size)),
            )
            .unwrap();
        }
    }

    #[test]
    fn delay_requires_distinct_calls_and_sustained_transition() {
        let trace: Vec<_> = [10, 70, 150, 210, 220, 230]
            .into_iter()
            .enumerate()
            .map(|(generation, calls)| Point {
                generation,
                calls,
                train: 0.05,
                validation: if generation < 3 { 0.20 } else { 0.10 },
                outside: 1.0,
                nodes: 1,
                blocks: None,
                founder_changed: None,
                deflation: None,
                prediction_step: None,
            })
            .collect();
        assert!(
            matches!(detect(&trace),Outcome::Delayed {m:10,g:210,log_delay} if (log_delay-21_f64.log10()).abs()<1e-12)
        );
        for (i, calls, val) in [
            (3, 209, 0.10),
            (1, 10, 0.20),
            (2, 150, 0.19),
            (5, 230, 0.11),
        ] {
            let mut changed = trace.clone();
            changed[i].calls = calls;
            changed[i].validation = val;
            assert!(matches!(
                detect(&changed),
                Outcome::Censored { m: 10, last: 230 }
            ));
        }
        assert!(matches!(detect(&trace[..2]), Outcome::NeverMemorized));
        assert!(matches!(
            detect(&trace[..5]),
            Outcome::Censored { m: 10, last: 220 }
        ));
    }

    #[test]
    fn controls_preserve_inputs_and_holdout_labels() {
        let draw = |control, split| sample(Target::Difference, control, 101, split).unwrap();
        let (x, mut y) = draw(Control::Clean, Split::Train(12));
        let (v, vy) = draw(Control::Clean, Split::Validation);
        let (t, _) = draw(Control::Clean, Split::Test);
        assert!(v.col(0).iter().all(|a| !t.col(0).contains(a)));
        assert!(x.col(0).iter().all(|a| !v.col(0).contains(a)));
        assert!(draw(Control::Clean, Split::Outside)
            .0
            .col(0)
            .iter()
            .all(|a| a.abs() >= 1.0));
        for control in [Control::Noise, Control::Permuted, Control::Irrelevant] {
            assert_eq!(draw(control, Split::Train(12)).0.col(0), x.col(0));
            assert_eq!(draw(control, Split::Validation).1, vy);
        }
        let mut permuted = draw(Control::Permuted, Split::Train(12)).1;
        assert_ne!(y, permuted);
        y.sort_by(f64::total_cmp);
        permuted.sort_by(f64::total_cmp);
        assert_eq!(y, permuted);
        assert!(
            (y[0]
                - x.col(0)
                    .iter()
                    .zip(x.col(1))
                    .map(|(a, b)| a * a - b * b)
                    .fold(f64::INFINITY, f64::min))
            .abs()
                < 1e-12
        );
    }

    #[test]
    fn gsgp_counts_initial_population_and_only_nonelite_offspring() {
        let r = run(
            Target::Cubic,
            Control::Clean,
            Method::Gsgp,
            101,
            201,
            Phase::Pilot,
        )
        .unwrap();
        assert_eq!(r.trace.len(), 61);
        for (i, p) in r.trace.iter().enumerate() {
            assert_eq!(p.calls, 40 + 39 * i);
        }
    }
}
