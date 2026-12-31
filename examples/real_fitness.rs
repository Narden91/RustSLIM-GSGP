//! Group-disjoint fitness traces for two measured regression datasets.
use flora::{
    datasets::{load_airfoil, load_concrete_strength},
    gp_run, rmse, Dataset, GpConfig, GpIndividual, LogLevel, Matrix, RunOptions,
};
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::{
    collections::BTreeMap,
    error::Error,
    io::{self, Write},
    ops::ControlFlow,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn partition(d: &Dataset, airfoil: bool, seed: u64) -> [Vec<usize>; 3] {
    let mut groups = BTreeMap::<Vec<u64>, Vec<usize>>::new();
    for i in 0..d.y.len() {
        // Hold out whole frequency sweeps or whole recipes across curing ages.
        let keys = if airfoil { 1..5 } else { 0..7 };
        groups
            .entry(keys.map(|j| d.x.col(j)[i].to_bits()).collect())
            .or_default()
            .push(i);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut groups: Vec<_> = groups.into_values().collect();
    groups.shuffle(&mut rng);
    let k = groups.len() / 4;
    let mut train = groups[2 * k..].concat();
    train.shuffle(&mut rng);
    [train, groups[..k].concat(), groups[k..2 * k].concat()]
}

fn moments(values: &[f64], rows: &[usize]) -> (f64, f64) {
    let sub: Vec<f64> = rows.iter().map(|&i| values[i]).collect();
    let mean = sub.iter().sum::<f64>() / sub.len() as f64;
    (mean, flora::utils::std_dev(&sub))
}

#[derive(Serialize)]
struct Run {
    name: &'static str,
    seed: u64,
    n: usize,
    shuffled: bool,
    sd: f64,
    validation_n: usize,
    test_n: usize,
    validation_baseline: f64,
    test_baseline: f64,
    train: Vec<f64>,
    validation: Vec<f64>,
    test: Vec<f64>,
}

fn run(
    d: &Dataset,
    name: &'static str,
    seed: u64,
    n: usize,
    shuffled: bool,
    log_inputs: bool,
) -> Result<Run> {
    let [pool, v, z] = partition(d, name == "Airfoil", seed);
    let rows = &pool[..n];
    let (mean, sd) = moments(&d.y, rows);
    if sd <= 0.0 {
        return Err("constant response".into());
    }
    let mut columns = Vec::new();
    for j in 0..d.x.n_cols() {
        let transformed;
        let col = if log_inputs && j == if name == "Airfoil" { 0 } else { 7 } {
            transformed = d.x.col(j).iter().map(|x| x.ln()).collect::<Vec<_>>();
            transformed.as_slice()
        } else {
            d.x.col(j)
        };
        let (mu, s) = moments(col, rows);
        columns.extend(col.iter().map(|x| if s > 0.0 { (x - mu) / s } else { 0.0 }));
    }
    let x = Matrix::from_col_major(d.y.len(), d.x.n_cols(), columns)?;
    let mut y: Vec<_> = rows.iter().map(|&i| (d.y[i] - mean) / sd).collect();
    if shuffled {
        y.shuffle(&mut ChaCha8Rng::seed_from_u64(seed + 10000));
    }
    let mut cfg = GpConfig {
        seed: seed + 20000,
        pop_size: 64,
        n_iter: 120,
        init_depth: 4,
        n_jobs: 1,
        test_elite: false,
        log_level: LogLevel::None,
        ..Default::default()
    };
    if log_inputs {
        cfg.tree_functions
            .retain(|op| !matches!(op, flora::FunctionOp::Divide));
    }
    let mut train = Vec::new();
    let mut elites = Vec::new();
    let _ = gp_run(
        &x.select_rows(rows)?,
        &y,
        &cfg,
        RunOptions::<GpIndividual>::new()
            .with_record_test(true)
            .with_observer(&mut |s, _| {
                train.push(s.elite.fitness.expect("evaluated elite") * sd);
                elites.push(s.elite.clone());
                ControlFlow::Continue(())
            }),
    )?;
    let score = |ids: &[usize]| -> Result<(f64, Vec<f64>)> {
        let labels: Vec<_> = ids.iter().map(|&i| d.y[i]).collect();
        let baseline = rmse(&labels, &vec![mean; ids.len()]);
        let inputs = x.select_rows(ids)?;
        let mut scores = Vec::new();
        let mut previous = None;
        for elite in &elites {
            if previous != Some(&elite.expr) {
                let mut pred = elite.predict(&inputs)?;
                for p in &mut pred {
                    *p = *p * sd + mean;
                }
                scores.push(rmse(&labels, &pred));
            } else {
                scores.push(*scores.last().expect("prior prediction"));
            }
            previous = Some(&elite.expr);
        }
        Ok((baseline, scores))
    };
    let (validation_baseline, validation) = score(&v)?;
    let (test_baseline, test) = score(&z)?;
    if train
        .iter()
        .chain(&validation)
        .chain(&test)
        .any(|s| !s.is_finite())
    {
        return Err("nonfinite fitness".into());
    }
    Ok(Run {
        name,
        seed,
        n,
        shuffled,
        sd,
        validation_n: v.len(),
        test_n: z.len(),
        validation_baseline,
        test_baseline,
        train,
        validation,
        test,
    })
}

fn main() -> Result<()> {
    let log_inputs = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [arg] if arg == "--log-no-div" => true,
        _ => return Err("expected --log-no-div or no arguments".into()),
    };
    let start = if log_inputs { 13001 } else { 12001 };
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (name, data) in [
        ("Airfoil", load_airfoil()?),
        ("Concrete", load_concrete_strength()?),
    ] {
        for n in [16, 64] {
            for seed in start..start + 128 {
                for shuffled in [false, true] {
                    serde_json::to_writer(
                        &mut out,
                        &run(&data, name, seed, n, shuffled, log_inputs)?,
                    )?;
                    writeln!(out)?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn groups_stay_in_one_partition() {
        for (data, airfoil) in [
            (load_airfoil().unwrap(), true),
            (load_concrete_strength().unwrap(), false),
        ] {
            let parts = partition(&data, airfoil, 12001);
            let mut owners = BTreeMap::new();
            let mut ids = Vec::new();
            for (p, part) in parts.iter().enumerate() {
                for &i in part {
                    let mut row: Vec<_> = (0..data.x.n_cols())
                        .map(|j| data.x.col(j)[i].to_bits())
                        .collect();
                    row.remove(if airfoil { 0 } else { 7 });
                    assert_eq!(*owners.entry(row).or_insert(p), p);
                    ids.push(i);
                }
            }
            ids.sort_unstable();
            assert_eq!(ids, (0..data.y.len()).collect::<Vec<_>>());
        }
    }
    #[test]
    fn scaling_uses_only_training_rows() {
        assert_eq!(moments(&[1., 3., 100.], &[0, 1]), (2., 1.));
        assert_eq!(moments(&[7., 7., 100.], &[0, 1]), (7., 0.));
    }
}
