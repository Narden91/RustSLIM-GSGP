//! Reproducible CPU benchmark suite for FLORA (`slim_gsgp`).
//!
//! Run all cases (human-readable table):
//!     cargo run --release --example benchmark
//!
//! Run a single case and emit JSON:
//!     cargo run --release --example benchmark -- --case slim_sig2_parkinson_1t --json

mod runner {
    use serde::Serialize;
    use slim_gsgp::datasets::{load_benchmark, BenchmarkDataset};
    use slim_gsgp::fitness::rmse;
    use slim_gsgp::gp::{gp, GpConfig};
    use slim_gsgp::gsgp::{gsgp, GsgpConfig};
    use slim_gsgp::slim::{slim, SlimConfig};
    use slim_gsgp::types::{LogLevel, Matrix, Result, SlimError, SlimVersion};
    use slim_gsgp::utils::train_test_split;
    use std::collections::HashMap;
    use std::time::Instant;

    const SEEDS: [u64; 3] = [1, 2, 3];
    const SPLIT_SEED: u64 = 0;

    #[derive(Clone, Copy, serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    enum CaseSpec {
        Gp {
            pop_size: usize,
            n_iter: usize,
            init_depth: usize,
            max_depth: Option<usize>,
            p_xo: f64,
            n_jobs: usize,
        },
        Gsgp {
            pop_size: usize,
            n_iter: usize,
            init_depth: usize,
            p_xo: f64,
            reconstruct: bool,
            n_jobs: usize,
        },
        Slim {
            version: SlimVersion,
            pop_size: usize,
            n_iter: usize,
            init_depth: usize,
            max_depth: Option<usize>,
            p_inflate: f64,
            reconstruct: bool,
            n_jobs: usize,
        },
    }

    #[derive(Clone, Copy)]
    struct BenchmarkCase {
        name: &'static str,
        dataset: BenchmarkDataset,
        dataset_label: &'static str,
        spec: CaseSpec,
    }

    const BENCHMARK_CASES: [BenchmarkCase; 11] = [
        BenchmarkCase {
            name: "gp_ppb_1t",
            dataset: BenchmarkDataset::Ppb,
            dataset_label: "ppb",
            spec: CaseSpec::Gp {
                pop_size: 100,
                n_iter: 50,
                init_depth: 6,
                max_depth: Some(17),
                p_xo: 0.8,
                n_jobs: 1,
            },
        },
        BenchmarkCase {
            name: "gp_parkinson_1t",
            dataset: BenchmarkDataset::ParkinsonUpdrs,
            dataset_label: "parkinson_total_UPDRS",
            spec: CaseSpec::Gp {
                pop_size: 100,
                n_iter: 50,
                init_depth: 6,
                max_depth: Some(17),
                p_xo: 0.8,
                n_jobs: 1,
            },
        },
        BenchmarkCase {
            name: "gp_parkinson_4t",
            dataset: BenchmarkDataset::ParkinsonUpdrs,
            dataset_label: "parkinson_total_UPDRS",
            spec: CaseSpec::Gp {
                pop_size: 100,
                n_iter: 50,
                init_depth: 6,
                max_depth: Some(17),
                p_xo: 0.8,
                n_jobs: 4,
            },
        },
        BenchmarkCase {
            name: "gsgp_ppb_1t",
            dataset: BenchmarkDataset::Ppb,
            dataset_label: "ppb",
            spec: CaseSpec::Gsgp {
                pop_size: 100,
                n_iter: 100,
                init_depth: 8,
                p_xo: 0.0,
                reconstruct: true,
                n_jobs: 1,
            },
        },
        BenchmarkCase {
            name: "gsgp_airfoil_1t",
            dataset: BenchmarkDataset::Airfoil,
            dataset_label: "airfoil",
            spec: CaseSpec::Gsgp {
                pop_size: 100,
                n_iter: 100,
                init_depth: 8,
                p_xo: 0.0,
                reconstruct: true,
                n_jobs: 1,
            },
        },
        BenchmarkCase {
            name: "slim_sig2_ppb_1t",
            dataset: BenchmarkDataset::Ppb,
            dataset_label: "ppb",
            spec: CaseSpec::Slim {
                version: SlimVersion::PlusSig2,
                pop_size: 100,
                n_iter: 100,
                init_depth: 6,
                max_depth: Some(15),
                p_inflate: 0.2,
                reconstruct: true,
                n_jobs: 1,
            },
        },
        BenchmarkCase {
            name: "slim_sig2_concrete_1t",
            dataset: BenchmarkDataset::ConcreteStrength,
            dataset_label: "concrete_strength",
            spec: CaseSpec::Slim {
                version: SlimVersion::PlusSig2,
                pop_size: 100,
                n_iter: 100,
                init_depth: 6,
                max_depth: Some(15),
                p_inflate: 0.2,
                reconstruct: true,
                n_jobs: 1,
            },
        },
        BenchmarkCase {
            name: "slim_sig2_parkinson_1t",
            dataset: BenchmarkDataset::ParkinsonUpdrs,
            dataset_label: "parkinson_total_UPDRS",
            spec: CaseSpec::Slim {
                version: SlimVersion::PlusSig2,
                pop_size: 100,
                n_iter: 100,
                init_depth: 6,
                max_depth: Some(15),
                p_inflate: 0.2,
                reconstruct: true,
                n_jobs: 1,
            },
        },
        BenchmarkCase {
            name: "slim_sig2_parkinson_4t",
            dataset: BenchmarkDataset::ParkinsonUpdrs,
            dataset_label: "parkinson_total_UPDRS",
            spec: CaseSpec::Slim {
                version: SlimVersion::PlusSig2,
                pop_size: 100,
                n_iter: 100,
                init_depth: 6,
                max_depth: Some(15),
                p_inflate: 0.2,
                reconstruct: true,
                n_jobs: 4,
            },
        },
        BenchmarkCase {
            name: "slim_abs_airfoil_1t",
            dataset: BenchmarkDataset::Airfoil,
            dataset_label: "airfoil",
            spec: CaseSpec::Slim {
                version: SlimVersion::MulAbs,
                pop_size: 100,
                n_iter: 100,
                init_depth: 6,
                max_depth: Some(15),
                p_inflate: 0.2,
                reconstruct: true,
                n_jobs: 1,
            },
        },
        BenchmarkCase {
            name: "gsgp_xo_predict",
            dataset: BenchmarkDataset::Airfoil,
            dataset_label: "airfoil",
            spec: CaseSpec::Gsgp {
                pop_size: 50,
                n_iter: 10,
                init_depth: 4,
                p_xo: 0.5,
                reconstruct: true,
                n_jobs: 1,
            },
        },
    ];

    struct SplitData {
        n_samples: usize,
        n_features: usize,
        x_train: Matrix,
        y_train: Vec<f64>,
        x_val: Matrix,
        y_val: Vec<f64>,
        x_test: Matrix,
        y_test: Vec<f64>,
    }

    #[derive(Serialize)]
    struct SeedResult {
        #[serde(skip)]
        predictions: Vec<f64>,
        seed: u64,
        solve_ms: f64,
        predict_ms: f64,
        total_ms: f64,
        test_rmse: f64,
    }

    #[derive(Serialize)]
    struct CaseResult {
        name: &'static str,
        algorithm: &'static str,
        dataset: &'static str,
        n_samples: usize,
        n_features: usize,
        n_train: usize,
        n_val: usize,
        n_test: usize,
        pop_size: usize,
        n_iter: usize,
        n_jobs: usize,
        median_solve_ms: f64,
        median_predict_ms: f64,
        median_total_ms: f64,
        mean_test_rmse: f64,
        runs: Vec<SeedResult>,
    }

    #[derive(Serialize)]
    struct BenchmarkReport {
        runtime: &'static str,
        seeds: Vec<u64>,
        timing_phase: &'static str,
        split: &'static str,
        cases: Vec<CaseResult>,
    }

    struct CliArgs {
        json: bool,
        list: bool,
        case_filter: Option<String>,
    }

    fn print_usage() {
        eprintln!(
            "Usage: benchmark [--json] [--case <name>] [--list] [--help]\n\
             \n\
             Options:\n\
               --json         Emit structured JSON summary to stdout\n\
               --case <name>  Run only the named benchmark case\n\
               --list         Print available benchmark case names and exit\n\
               -h, --help     Show this help message"
        );
    }

    fn parse_args() -> Result<Option<CliArgs>> {
        let mut json = false;
        let mut list = false;
        let mut case_filter = None;
        let mut args = std::env::args().skip(1);

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--json" => json = true,
                "--list" => list = true,
                "--case" => {
                    let name = args.next().ok_or_else(|| {
                        SlimError::InvalidInput("--case requires a benchmark case name".into())
                    })?;
                    case_filter = Some(name);
                }
                "-h" | "--help" => {
                    print_usage();
                    return Ok(None);
                }
                other => {
                    return Err(SlimError::InvalidInput(format!(
                        "unknown argument '{other}' (use --help for usage)"
                    )));
                }
            }
        }

        Ok(Some(CliArgs {
            json,
            list,
            case_filter,
        }))
    }

    fn load_split(dataset: BenchmarkDataset) -> Result<SplitData> {
        let ds = load_benchmark(dataset)?;
        let n_samples = ds.n_samples();
        let n_features = ds.n_features();
        let (x_train, x_rest, y_train, y_rest) =
            train_test_split(&ds.x, &ds.y, 0.4, true, SPLIT_SEED)?;
        let (x_val, x_test, y_val, y_test) =
            train_test_split(&x_rest, &y_rest, 0.5, true, SPLIT_SEED)?;
        Ok(SplitData {
            n_samples,
            n_features,
            x_train,
            y_train,
            x_val,
            y_val,
            x_test,
            y_test,
        })
    }

    fn median(values: &[f64]) -> f64 {
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            sorted[mid]
        } else {
            0.5 * (sorted[mid - 1] + sorted[mid])
        }
    }

    fn mean(values: &[f64]) -> f64 {
        values.iter().sum::<f64>() / values.len() as f64
    }

    fn run_single_seed(
        case: &BenchmarkCase,
        data: &SplitData,
        seed: u64,
        diagnostics: bool,
        validation_only: bool,
    ) -> Result<SeedResult> {
        let t0 = Instant::now();
        let (solve_ms, predict_ms, preds) = match case.spec {
            CaseSpec::Gp {
                pop_size,
                n_iter,
                init_depth,
                max_depth,
                p_xo,
                n_jobs,
            } => {
                let config = GpConfig {
                    dataset_name: case.dataset_label.to_string(),
                    pop_size,
                    n_iter,
                    p_xo,
                    elitism: true,
                    n_elites: 1,
                    max_depth,
                    init_depth,
                    log_path: None,
                    seed,
                    log_level: LogLevel::None,
                    verbose: false,
                    n_jobs,
                    prob_const: 0.0,
                    test_elite: true,
                    ..GpConfig::default()
                };
                let elite = gp(
                    &data.x_train,
                    &data.y_train,
                    Some(&data.x_val),
                    Some(&data.y_val),
                    &config,
                )?;
                let t1 = Instant::now();
                let preds = elite.predict(&data.x_test)?;
                let t2 = Instant::now();
                (
                    (t1 - t0).as_secs_f64() * 1000.0,
                    (t2 - t1).as_secs_f64() * 1000.0,
                    preds,
                )
            }
            CaseSpec::Gsgp {
                pop_size,
                n_iter,
                init_depth,
                p_xo,
                reconstruct,
                n_jobs,
            } => {
                let config = GsgpConfig {
                    dataset_name: case.dataset_label.to_string(),
                    pop_size,
                    n_iter,
                    p_xo,
                    elitism: true,
                    n_elites: 1,
                    init_depth,
                    ms_lower: 0.0,
                    ms_upper: 1.0,
                    log_path: diagnostics.then(|| "diagnostics.csv".into()),
                    seed,
                    log_level: if diagnostics {
                        LogLevel::Full
                    } else {
                        LogLevel::None
                    },
                    verbose: false,
                    reconstruct,
                    prob_const: 0.2,
                    n_jobs,
                    test_elite: true,
                    ..GsgpConfig::default()
                };
                let elite = gsgp(
                    &data.x_train,
                    &data.y_train,
                    Some(&data.x_val),
                    Some(&data.y_val),
                    &config,
                )?;
                let t1 = Instant::now();
                let preds = if validation_only {
                    // Both reconstruction profiles already scored the validation set during solve.
                    elite
                        .test_semantics
                        .as_deref()
                        .ok_or(SlimError::PredictionUnavailable(
                            "missing validation semantics",
                        ))?
                        .clone()
                } else {
                    elite.predict(&data.x_test)?
                };
                let t2 = Instant::now();
                (
                    (t1 - t0).as_secs_f64() * 1000.0,
                    (t2 - t1).as_secs_f64() * 1000.0,
                    preds,
                )
            }
            CaseSpec::Slim {
                version,
                pop_size,
                n_iter,
                init_depth,
                max_depth,
                p_inflate,
                reconstruct,
                n_jobs,
            } => {
                let config = SlimConfig {
                    dataset_name: case.dataset_label.to_string(),
                    slim_version: version,
                    pop_size,
                    n_iter,
                    elitism: true,
                    n_elites: 1,
                    init_depth,
                    ms_lower: 0.0,
                    ms_upper: 1.0,
                    p_inflate,
                    log_path: None,
                    seed,
                    log_level: LogLevel::None,
                    verbose: false,
                    reconstruct,
                    prob_const: 0.2,
                    copy_parent: true,
                    max_depth,
                    n_jobs,
                    test_elite: true,
                    ..SlimConfig::default()
                };
                let elite = slim(
                    &data.x_train,
                    &data.y_train,
                    Some(&data.x_val),
                    Some(&data.y_val),
                    &config,
                )?;
                let t1 = Instant::now();
                let preds = elite.predict(&data.x_test)?;
                let t2 = Instant::now();
                (
                    (t1 - t0).as_secs_f64() * 1000.0,
                    (t2 - t1).as_secs_f64() * 1000.0,
                    preds,
                )
            }
        };

        let test_rmse = rmse(
            if validation_only {
                &data.y_val
            } else {
                &data.y_test
            },
            &preds,
        );
        Ok(SeedResult {
            predictions: preds,
            seed,
            solve_ms,
            predict_ms,
            total_ms: solve_ms + predict_ms,
            test_rmse,
        })
    }

    fn run_case(case: &BenchmarkCase, data: &SplitData) -> Result<CaseResult> {
        let mut runs = Vec::with_capacity(SEEDS.len());
        for &seed in &SEEDS {
            runs.push(run_single_seed(case, data, seed, false, false)?);
        }

        let solve_vals: Vec<f64> = runs.iter().map(|r| r.solve_ms).collect();
        let predict_vals: Vec<f64> = runs.iter().map(|r| r.predict_ms).collect();
        let total_vals: Vec<f64> = runs.iter().map(|r| r.total_ms).collect();
        let rmse_vals: Vec<f64> = runs.iter().map(|r| r.test_rmse).collect();

        let (algorithm, pop_size, n_iter, n_jobs) = match case.spec {
            CaseSpec::Gp {
                pop_size,
                n_iter,
                n_jobs,
                ..
            } => ("StandardGP", pop_size, n_iter, n_jobs),
            CaseSpec::Gsgp {
                pop_size,
                n_iter,
                n_jobs,
                ..
            } => ("StandardGSGP", pop_size, n_iter, n_jobs),
            CaseSpec::Slim {
                version,
                pop_size,
                n_iter,
                n_jobs,
                ..
            } => (version.as_str(), pop_size, n_iter, n_jobs),
        };

        Ok(CaseResult {
            name: case.name,
            algorithm,
            dataset: case.dataset_label,
            n_samples: data.n_samples,
            n_features: data.n_features,
            n_train: data.y_train.len(),
            n_val: data.y_val.len(),
            n_test: data.y_test.len(),
            pop_size,
            n_iter,
            n_jobs,
            median_solve_ms: median(&solve_vals),
            median_predict_ms: median(&predict_vals),
            median_total_ms: median(&total_vals),
            mean_test_rmse: mean(&rmse_vals),
            runs,
        })
    }

    fn print_table(results: &[CaseResult]) {
        println!(
            "{:<24} {:<13} {:<22} {:>4} {:>10} {:>10} {:>10} {:>11}",
            "Case",
            "Algorithm",
            "Dataset",
            "Jobs",
            "Solve(ms)",
            "Pred(ms)",
            "Total(ms)",
            "Mean RMSE"
        );
        println!("{}", "-".repeat(111));
        for r in results {
            println!(
                "{:<24} {:<13} {:<22} {:>4} {:>10.2} {:>10.3} {:>10.2} {:>11.4}",
                r.name,
                r.algorithm,
                r.dataset,
                r.n_jobs,
                r.median_solve_ms,
                r.median_predict_ms,
                r.median_total_ms,
                r.mean_test_rmse
            );
        }
    }

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Trial {
        spec: CaseSpec,
        seed: u64,
        diagnostics: bool,
        validation_only: bool,
    }

    fn trial() -> Result<()> {
        use slim_gsgp::utils::train_test_split_indices;
        let args: Trial = serde_json::from_reader(std::io::stdin().lock())?;
        if matches!(
            args.spec,
            CaseSpec::Gsgp {
                reconstruct: false,
                ..
            }
        ) && !args.validation_only
        {
            return Err(SlimError::InvalidInput(
                "without reconstruction only validation scores are available".into(),
            ));
        }
        let case = BenchmarkCase {
            name: "trial",
            dataset: BenchmarkDataset::Airfoil,
            dataset_label: "airfoil",
            spec: args.spec,
        };
        if (args.validation_only || args.diagnostics) && !matches!(args.spec, CaseSpec::Gsgp { .. })
        {
            return Err(SlimError::InvalidInput(
                "profiling options require GSGP".into(),
            ));
        }
        let data = load_split(case.dataset)?;
        let (train, rest) = train_test_split_indices(data.n_samples, 0.4, true, SPLIT_SEED)?;
        let (val, test) = train_test_split_indices(rest.len(), 0.5, true, SPLIT_SEED)?;
        let original = |idx: Vec<usize>| idx.into_iter().map(|i| rest[i]).collect::<Vec<_>>();
        let result = run_single_seed(
            &case,
            &data,
            args.seed,
            args.diagnostics,
            args.validation_only,
        )?;
        println!(
            "{}",
            serde_json::json!({
                "result": result,
                "predictions": result.predictions,
                "indices": {"train": train, "validation": original(val), "test": original(test)}
            })
        );
        Ok(())
    }

    pub fn run() -> Result<()> {
        if std::env::args().nth(1).as_deref() == Some("--trial") {
            return trial();
        }
        let Some(cli) = parse_args()? else {
            return Ok(());
        };

        if cli.list {
            for case in &BENCHMARK_CASES {
                println!("{}", case.name);
            }
            return Ok(());
        }

        let selected: Vec<&BenchmarkCase> = match &cli.case_filter {
            Some(target) => {
                let found: Vec<&BenchmarkCase> = BENCHMARK_CASES
                    .iter()
                    .filter(|c| c.name == target)
                    .collect();
                if found.is_empty() {
                    return Err(SlimError::InvalidInput(format!(
                        "unknown benchmark case '{target}' (use --list to see valid cases)"
                    )));
                }
                found
            }
            None => BENCHMARK_CASES.iter().collect(),
        };

        // Pre-load and split required datasets once so dataset I/O is excluded from solve timing.
        let mut cache: HashMap<BenchmarkDataset, SplitData> = HashMap::new();
        for case in &selected {
            if let std::collections::hash_map::Entry::Vacant(slot) = cache.entry(case.dataset) {
                slot.insert(load_split(case.dataset)?);
            }
        }

        let mut results = Vec::with_capacity(selected.len());
        for case in selected {
            let data = &cache[&case.dataset];
            results.push(run_case(case, data)?);
        }

        if cli.json {
            let report = BenchmarkReport {
                runtime: "rust",
                seeds: SEEDS.to_vec(),
                timing_phase: "solve_plus_predict_excluding_load_and_split",
                split: "60/20/20 (p_test=0.4 then 0.5, shuffle=true, seed=0)",
                cases: results,
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            print_table(&results);
        }

        Ok(())
    }
}

fn main() -> slim_gsgp::Result<()> {
    runner::run()
}
