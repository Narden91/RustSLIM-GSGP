use super::*;
use slim_gsgp::{
    gp::gp_pedigree, slim::slim_block_limit, GpIndividual, GsgpNode, GsgpTree, SlimIndividual,
};
use std::error::Error;

type Checked<T> = Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, Serialize, PartialEq)]
enum Arm {
    Gp,
    Depth,
    Parsimony,
    Narrow,
    Gsgp,
    Step,
    Crossover,
    Slim,
    Inflation,
    Cap,
}

enum Model {
    Gp(GpIndividual),
    Gsgp(GsgpTree),
    Slim(SlimIndividual),
}

impl Model {
    fn predict(&self, x: &Matrix) -> slim_gsgp::Result<Vec<f64>> {
        match self {
            Self::Gp(m) => m.predict(x),
            Self::Gsgp(m) => m.predict(x),
            Self::Slim(m) => m.predict(x),
        }
    }
}

fn counted(calls: &Arc<AtomicUsize>) -> FitnessMetric {
    let c = Arc::clone(calls);
    FitnessMetric::custom("counted_rmse", move |actual, predicted| {
        c.fetch_add(1, Ordering::Relaxed);
        rmse(actual, predicted)
    })
}

#[derive(Serialize)]
struct Restart {
    prefix: usize,
    extra_calls: usize,
    continued: f64,
    restarted: f64,
}

fn compare_restart(
    data: (&Matrix, &[f64]),
    test: &(Matrix, Vec<f64>),
    seed: u64,
    trace: &[Point],
    models: &[Model],
) -> Checked<Option<Restart>> {
    let Some(m) = trace
        .windows(3)
        .position(|w| w.iter().all(|p| p.train <= 0.05))
    else {
        return Ok(None);
    };
    if m > 19 || trace[m..m + 3].iter().any(|p| p.validation < 0.20) {
        return Ok(None);
    }
    let prefix = m + 2;
    let calls = Arc::new(AtomicUsize::new(0));
    let cfg = GpConfig {
        pop_size: 39,
        n_iter: 39,
        init_depth: 4,
        seed: seed + 3000,
        fitness_function: counted(&calls),
        test_elite: false,
        log_level: LogLevel::None,
        n_jobs: 1,
        ..Default::default()
    };
    let fresh = gp_with_observer(data.0, data.1, None, None, &cfg, |_| {})?;
    let extra_calls = trace[prefix + 39].calls - trace[prefix].calls;
    if extra_calls != 1521 || calls.load(Ordering::Relaxed) != extra_calls {
        return Err("restart budget mismatch".into());
    }
    Ok(Some(Restart {
        prefix,
        extra_calls,
        continued: rmse(&test.1, &models[prefix + 39].predict(&test.0)?),
        restarted: rmse(&test.1, &fresh.predict(&test.0)?),
    }))
}

fn includes_parent(node: &Arc<GsgpNode>, prior: &Arc<GsgpNode>) -> bool {
    if Arc::ptr_eq(node, prior) {
        return true;
    }
    match node.as_ref() {
        GsgpNode::Base(_) => false,
        GsgpNode::Crossover {
            parent1, parent2, ..
        } => Arc::ptr_eq(parent1, prior) || Arc::ptr_eq(parent2, prior),
        GsgpNode::MutationOneTree { parent, .. } | GsgpNode::MutationTwoTrees { parent, .. } => {
            Arc::ptr_eq(parent, prior)
        }
    }
}

#[derive(Serialize)]
struct Record {
    arm: Arm,
    control: Control,
    data: u64,
    seed: u64,
    outcome: Outcome,
    trace: Vec<Point>,
    test: Option<Vec<f64>>,
    restart: Option<Restart>,
    replaced: Vec<bool>,
    identity_shuffle: bool,
}

fn trial(arm: Arm, control: Control, data: u64, seed: u64) -> Checked<Record> {
    let draw = |split| sample(Target::Difference, control, data, split);
    let (x, y) = draw(Split::Train(3))?;
    let identity_shuffle = matches!(control, Control::Permuted)
        && y == sample(Target::Difference, Control::Clean, data, Split::Train(3))?.1;
    let (v, vy) = draw(Split::Validation)?;
    let (z, zy) = draw(Split::Outside)?;
    let (probe, _) = draw(Split::Probe)?;
    let calls = Arc::new(AtomicUsize::new(0));
    let metric = counted(&calls);
    let mut models = Vec::new();
    let mut counts = Vec::new();
    let mut save = |model| {
        models.push(model);
        counts.push(calls.load(Ordering::Relaxed));
    };
    let mut replaced = vec![false];
    match arm {
        Arm::Gp | Arm::Depth | Arm::Parsimony | Arm::Narrow => {
            let (pop_size, n_iter) = if arm == Arm::Narrow {
                (14, 182)
            } else {
                (40, 60)
            };
            let mut cfg = GpConfig {
                pop_size,
                n_iter,
                init_depth: 4,
                seed,
                fitness_function: metric,
                test_elite: false,
                log_level: LogLevel::None,
                n_jobs: 1,
                ..Default::default()
            };
            if arm == Arm::Depth {
                cfg.max_depth = Some(6);
            }
            let penalty = if arm == Arm::Parsimony { 0.001 } else { 0.0 };
            let pedigree =
                gp_pedigree(&x, &y, &cfg, penalty, |s| save(Model::Gp(s.elite.clone())))?;
            for i in 1..pedigree.best.len() {
                if pedigree.parents[i].len() != pop_size {
                    return Err("incomplete pedigree".into());
                }
                replaced
                    .push(!pedigree.parents[i][pedigree.best[i]].contains(&pedigree.best[i - 1]));
            }
            if counts.last() != Some(&2380) {
                return Err("GP call budget mismatch".into());
            }
        }
        Arm::Gsgp | Arm::Step | Arm::Crossover => {
            let mut cfg = GsgpConfig {
                pop_size: 40,
                n_iter: 60,
                init_depth: 4,
                seed,
                fitness_function: metric,
                reconstruct: true,
                test_elite: false,
                log_level: LogLevel::None,
                n_jobs: 1,
                ..Default::default()
            };
            if arm == Arm::Step {
                cfg.ms_upper = 0.25;
            }
            if arm == Arm::Crossover {
                cfg.p_xo = 0.2;
            }
            gsgp_with_observer(&x, &y, None, None, &cfg, |s| {
                save(Model::Gsgp(s.elite.clone()))
            })?;
        }
        Arm::Slim | Arm::Inflation | Arm::Cap => {
            let mut cfg = SlimConfig {
                pop_size: 40,
                n_iter: 60,
                init_depth: 4,
                seed,
                fitness_function: metric,
                reconstruct: true,
                test_elite: false,
                log_level: LogLevel::None,
                n_jobs: 1,
                ..Default::default()
            };
            if arm == Arm::Inflation {
                cfg.p_inflate = 0.7;
            }
            let limit = if arm == Arm::Cap { 3 } else { usize::MAX };
            slim_block_limit(&x, &y, &cfg, limit.try_into()?, |s| {
                save(Model::Slim(s.elite.clone()))
            })?;
        }
    }
    let mut trace = Vec::new();
    let mut previous: Option<Vec<f64>> = None;
    for (generation, model) in models.iter().enumerate() {
        let prior = generation.checked_sub(1).map(|i| &models[i]);
        let mut deflation = None;
        let mut founder_changed = None;
        let (fitness, nodes, blocks) = match model {
            Model::Gp(m) => (m.fitness, m.node_count, None),
            Model::Gsgp(m) => {
                if let Some(Model::Gsgp(p)) = prior {
                    replaced.push(!includes_parent(
                        m.structure.as_ref().ok_or("missing node")?,
                        p.structure.as_ref().ok_or("missing parent")?,
                    ));
                }
                (m.fitness, m.nodes, None)
            }
            Model::Slim(m) => {
                if arm == Arm::Cap && m.size > 3 {
                    return Err("block limit exceeded".into());
                }
                if let Some(Model::Slim(p)) = prior {
                    let a = p.blocks.as_ref().ok_or("missing prior blocks")?;
                    let b = m.blocks.as_ref().ok_or("missing blocks")?;
                    let changed = !Arc::ptr_eq(&a[0], &b[0]);
                    replaced.push(changed);
                    founder_changed = Some(changed);
                    deflation = Some(classify_transition(a, b) == TransitionKind::Deflate);
                }
                (m.fitness, m.nodes_count, Some(m.size))
            }
        };
        let predictions = model.predict(&probe)?;
        let prediction_step = previous.as_ref().map(|p| rmse(p, &predictions));
        previous = Some(predictions);
        let train = fitness.ok_or("missing fitness")?;
        let validation = rmse(&vy, &model.predict(&v)?);
        let outside = rmse(&zy, &model.predict(&z)?);
        if ![train, validation, outside]
            .into_iter()
            .chain(prediction_step)
            .all(f64::is_finite)
        {
            return Err("nonfinite trace".into());
        }
        trace.push(Point {
            generation,
            calls: counts[generation],
            train,
            validation,
            outside,
            nodes,
            blocks,
            founder_changed,
            deflation,
            prediction_step,
        });
    }
    let outcome = detect(&trace);
    let holdout = draw(Split::Test)?;
    let test = if matches!(outcome, Outcome::Delayed { .. }) {
        let mut scores = Vec::new();
        for model in &models {
            let score = rmse(&holdout.1, &model.predict(&holdout.0)?);
            if !score.is_finite() {
                return Err("nonfinite test error".into());
            }
            scores.push(score);
        }
        Some(scores)
    } else {
        None
    };
    let restart = if arm == Arm::Gp && matches!(control, Control::Clean) && seed == data + 1000 {
        compare_restart((&x, &y), &holdout, data, &trace, &models)?
    } else {
        None
    };
    Ok(Record {
        arm,
        control,
        data,
        seed,
        outcome,
        trace,
        test,
        restart,
        replaced,
        identity_shuffle,
    })
}

pub(super) fn study(out: &mut impl Write) -> Checked<()> {
    for arm in [
        Arm::Gp,
        Arm::Depth,
        Arm::Parsimony,
        Arm::Narrow,
        Arm::Gsgp,
        Arm::Step,
        Arm::Crossover,
        Arm::Slim,
        Arm::Inflation,
        Arm::Cap,
    ] {
        for data in 6001..=6064 {
            for offset in [1000, 2000] {
                for control in [
                    Control::Clean,
                    Control::Permuted,
                    Control::Noise,
                    Control::Irrelevant,
                ] {
                    if arm != Arm::Gp && !matches!(control, Control::Clean) {
                        continue;
                    }
                    let record = trial(arm, control, data, data + offset)?;
                    serde_json::to_writer(&mut *out, &record)?;
                    writeln!(out)?;
                }
            }
        }
    }
    Ok(())
}
