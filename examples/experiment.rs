mod app {
    use serde_json::{json, Value};
    use slim_gsgp::datasets::{load_concrete_strength, load_efficiency_heating};
    use slim_gsgp::experiment::{
        DatasetSummary, ExperimentDir, ExperimentManifest, MetricsSummary,
    };
    use slim_gsgp::explain::{explain_slim_on_data, format_slim_tree, FormatOptions};
    use slim_gsgp::fitness::rmse;
    use slim_gsgp::slim::{slim, SlimConfig};
    use slim_gsgp::stn::{slim_with_trajectory, LocationMode, RunTrajectory, StnBuilder};
    use slim_gsgp::types::{
        FitnessKind, FitnessMetric, LogLevel, Matrix, Result, SlimError, SlimVersion,
    };
    use slim_gsgp::utils::{train_test_split, train_test_split_indices};
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    const CONCRETE_FEATURES: [&str; 8] = [
        "Cement",
        "Slag",
        "FlyAsh",
        "Water",
        "Superplast",
        "CoarseAgg",
        "FineAgg",
        "Age",
    ];
    const HEATING_N_SEEDS: u64 = 15;
    const HEATING_GROUPS: [(&str, f64); 2] = [
        ("SLIM+SIG2 (p_inflate=0.2)", 0.2),
        ("SLIM+SIG2 (p_inflate=0.7)", 0.7),
    ];

    struct CliArgs {
        out_dir: PathBuf,
        seed: u64,
        show_help: bool,
        summary: bool,
        indices: bool,
    }

    fn parse_args() -> Result<CliArgs> {
        let mut args = CliArgs {
            out_dir: PathBuf::from("results/slim_study"),
            seed: SlimConfig::default().seed,
            show_help: false,
            summary: false,
            indices: false,
        };
        let mut iter = std::env::args().skip(1);
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--out" => {
                    let val = iter.next().ok_or_else(|| {
                        SlimError::InvalidConfig("--out requires a directory path".into())
                    })?;
                    args.out_dir = PathBuf::from(val);
                }
                "--seed" => {
                    let val = iter.next().ok_or_else(|| {
                        SlimError::InvalidConfig("--seed requires an unsigned integer".into())
                    })?;
                    args.seed = val.parse::<u64>().map_err(|_| {
                        SlimError::InvalidConfig(format!("invalid --seed value: '{val}'"))
                    })?;
                }
                "--summary" => args.summary = true,
                "--indices" => args.indices = true,
                "-h" | "--help" => args.show_help = true,
                other => {
                    return Err(SlimError::InvalidConfig(format!(
                        "unknown argument '{other}'. Use --help for usage."
                    )));
                }
            }
        }
        Ok(args)
    }

    fn constant_mean_baseline(y_train: &[f64], y_test: &[f64]) -> (f64, f64, f64) {
        let mean = y_train.iter().sum::<f64>() / y_train.len().max(1) as f64;
        (
            mean,
            rmse(y_train, &vec![mean; y_train.len()]),
            rmse(y_test, &vec![mean; y_test.len()]),
        )
    }

    fn run_heating_group(
        x_train: &Matrix,
        y_train: &[f64],
        x_test: &Matrix,
        y_test: &[f64],
        group: &str,
        p_inflate: f64,
    ) -> Result<Vec<RunTrajectory>> {
        let mut trajs = Vec::with_capacity(HEATING_N_SEEDS as usize);
        for seed in 1..=HEATING_N_SEEDS {
            let cfg = SlimConfig {
                dataset_name: "efficiency_heating".to_string(),
                slim_version: SlimVersion::PlusSig2,
                pop_size: 100,
                n_iter: 150,
                elitism: true,
                init_depth: 6,
                max_depth: None,
                ms_lower: 0.0,
                ms_upper: 5.0,
                p_inflate,
                copy_parent: true,
                reconstruct: true,
                test_elite: true,
                log_level: LogLevel::None,
                verbose: false,
                seed,
                ..SlimConfig::default()
            };
            let (_elite, traj) = slim_with_trajectory(
                x_train,
                y_train,
                Some(x_test),
                Some(y_test),
                &cfg,
                group,
                format!("{group}_s{seed}"),
            )?;
            trajs.push(traj);
        }
        Ok(trajs)
    }

    fn print_summary(root: &std::path::Path) -> Result<()> {
        let (dir, manifest) = ExperimentDir::open(root)?;
        println!("{} - {}", manifest.name, manifest.description);
        for dataset in manifest.datasets.values() {
            println!(
                "{} ({} train, {} test)",
                dataset.display_name, dataset.n_train, dataset.n_test
            );
        }
        let mut names = manifest.summary_names().peekable();
        if names.peek().is_none() {
            println!("No run summaries listed in manifest.json");
        }
        for name in names {
            let summary = dir.load_metrics_summary(name)?;
            println!(
                "\n{name} | {} | {} runs",
                summary.metric_name,
                summary.runs.len()
            );
            println!("group\trun\tseed\ttrain\ttest\tblocks\tnodes\tdepth");
            for row in summary.runs {
                let test = row
                    .test_fitness
                    .map_or_else(|| "-".into(), |score| score.to_string());
                println!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    row.group,
                    row.run_label,
                    row.seed,
                    row.train_fitness,
                    test,
                    row.final_size,
                    row.final_nodes,
                    row.final_depth
                );
            }
        }
        Ok(())
    }

    pub fn run() -> Result<()> {
        let args = parse_args()?;
        if args.show_help {
            println!(
                "Usage: cargo run --release --example experiment -- [--out <DIR>] [--seed <U64>] [--summary] [--indices]\n\
                 Defaults: --out results/slim_study --seed 74"
            );
            return Ok(());
        }

        if args.summary {
            return print_summary(&args.out_dir);
        }
        let exp = ExperimentDir::create(&args.out_dir)?;
        let mut manifest = ExperimentManifest::new(
            "slim_study",
            "ConcreteStrength SLIM+SIG2 explainability and EfficiencyHeating paired Genotype STN",
        );

        let concrete = load_concrete_strength()?;
        let (cx_train, cx_test, cy_train, cy_test) =
            train_test_split(&concrete.x, &concrete.y, 0.3, true, 0)?;
        let (c_mean, c_mean_train, c_mean_test) = constant_mean_baseline(&cy_train, &cy_test);

        let concrete_cfg = SlimConfig {
            dataset_name: "concrete_strength".to_string(),
            slim_version: SlimVersion::PlusSig2,
            pop_size: 100,
            n_iter: 200,
            init_depth: 4,
            max_depth: Some(15),
            ms_lower: 0.0,
            ms_upper: 15.0,
            p_inflate: 0.5,
            copy_parent: true,
            reconstruct: true,
            log_level: LogLevel::None,
            verbose: false,
            seed: args.seed,
            ..SlimConfig::default()
        };
        let concrete_elite = slim(&cx_train, &cy_train, None, None, &concrete_cfg)?;
        let opts = FormatOptions {
            feature_names: Some(&CONCRETE_FEATURES),
            ..FormatOptions::default()
        };
        let metric = FitnessMetric::Builtin(FitnessKind::Rmse);
        let train_exp =
            explain_slim_on_data(&concrete_elite, &cx_train, &cy_train, &metric, true, &opts)?;
        let test_exp =
            explain_slim_on_data(&concrete_elite, &cx_test, &cy_test, &metric, true, &opts)?;

        println!("=== Study 1: ConcreteStrength SLIM+SIG2 Explainability ===");
        println!("{}\n", format_slim_tree(&concrete_elite, &opts)?);
        println!("{}\n", test_exp.format_report(true));

        let mp = exp.save_slim_model(
            "concrete_slim",
            &concrete_elite,
            Some(&train_exp),
            Some(&test_exp),
            &opts,
        )?;
        exp.register_model(&mut manifest.artifacts, &mp);
        manifest.datasets.insert(
            "concrete".to_string(),
            DatasetSummary {
                dataset: "concrete_strength".to_string(),
                display_name: "ConcreteStrength".to_string(),
                unit: "MPa".to_string(),
                split: "70/30".to_string(),
                n_train: cx_train.n_rows(),
                n_test: cx_test.n_rows(),
                train_mean: c_mean,
                train_mean_train_rmse: c_mean_train,
                train_mean_test_rmse: c_mean_test,
                config: BTreeMap::from([
                    ("copy_parent".to_string(), json!(concrete_cfg.copy_parent)),
                    ("init_depth".to_string(), json!(concrete_cfg.init_depth)),
                    ("max_depth".to_string(), json!(concrete_cfg.max_depth)),
                    ("ms_lower".to_string(), json!(concrete_cfg.ms_lower)),
                    ("ms_upper".to_string(), json!(concrete_cfg.ms_upper)),
                    ("n_iter".to_string(), json!(concrete_cfg.n_iter)),
                    ("p_inflate".to_string(), json!(concrete_cfg.p_inflate)),
                    ("pop_size".to_string(), json!(concrete_cfg.pop_size)),
                    ("seed".to_string(), json!(concrete_cfg.seed)),
                    (
                        "slim_version".to_string(),
                        json!(concrete_cfg.slim_version.as_str()),
                    ),
                ]),
            },
        );

        let heating = load_efficiency_heating()?;
        let (hx_train, hx_test, hy_train, hy_test) =
            train_test_split(&heating.x, &heating.y, 0.3, true, 0)?;
        let (h_mean, h_mean_train, h_mean_test) = constant_mean_baseline(&hy_train, &hy_test);

        let mut all_trajs = Vec::with_capacity((HEATING_N_SEEDS as usize) * HEATING_GROUPS.len());
        for &(group, p_inflate) in &HEATING_GROUPS {
            all_trajs.extend(run_heating_group(
                &hx_train, &hy_train, &hx_test, &hy_test, group, p_inflate,
            )?);
        }

        let mut builder = StnBuilder::new(LocationMode::Genotype);
        for traj in &all_trajs {
            builder.add_trajectory(traj)?;
        }
        let stn = builder.build()?;
        let summary = MetricsSummary::from_trajectories(
            &all_trajs,
            "rmse",
            Some(h_mean_train),
            Some(h_mean_test),
        )?;

        let sp = exp.save_stn("heating_genotype_stn", &stn)?;
        let conv_csv = exp.save_trajectories_csv("heating", &all_trajs)?;
        let (sum_json, sum_csv) = exp.save_metrics_summary("heating", &summary)?;

        exp.register_stn(&mut manifest.artifacts, &sp);
        for path in [&conv_csv, &sum_json, &sum_csv] {
            manifest.artifacts.metrics.push(exp.relative_path(path));
        }
        manifest.datasets.insert(
            "heating".to_string(),
            DatasetSummary {
                dataset: "efficiency_heating".to_string(),
                display_name: "EfficiencyHeating".to_string(),
                unit: "Heating Load".to_string(),
                split: "70/30".to_string(),
                n_train: hx_train.n_rows(),
                n_test: hx_test.n_rows(),
                train_mean: h_mean,
                train_mean_train_rmse: h_mean_train,
                train_mean_test_rmse: h_mean_test,
                config: BTreeMap::from([
                    ("copy_parent".to_string(), json!(true)),
                    ("elitism".to_string(), json!(true)),
                    ("init_depth".to_string(), json!(6usize)),
                    ("max_depth".to_string(), Value::Null),
                    ("ms_lower".to_string(), json!(0.0f64)),
                    ("ms_upper".to_string(), json!(5.0f64)),
                    ("n_iter".to_string(), json!(150usize)),
                    ("n_seeds".to_string(), json!(HEATING_N_SEEDS)),
                    ("pop_size".to_string(), json!(100usize)),
                    (
                        "groups".to_string(),
                        json!(HEATING_GROUPS.iter().map(|(g, _)| *g).collect::<Vec<_>>()),
                    ),
                    (
                        "slim_version".to_string(),
                        json!(SlimVersion::PlusSig2.as_str()),
                    ),
                ]),
            },
        );

        let manifest_path = exp.save_manifest(&manifest)?;
        if args.indices {
            let split = |n| -> Result<Value> {
                let (train, test) = train_test_split_indices(n, 0.3, true, 0)?;
                Ok(json!({"train": train, "test": test}))
            };
            let indices = json!({
                "split_seed": 0,
                "concrete_strength": split(concrete.n_samples())?,
                "efficiency_heating": split(heating.n_samples())?
            });
            std::fs::write(
                args.out_dir.join("indices.json"),
                serde_json::to_vec(&indices)?,
            )?;
        }
        println!("=== Study 2: EfficiencyHeating Genotype STN ===");
        println!(
            "Runs: {} | Nodes: {} | Edges: {} | Shared: {} | Best train RMSE: {:.2} (mean baseline test RMSE: {:.2})",
            stn.metrics.n_runs, stn.metrics.n_nodes, stn.metrics.n_edges,
            stn.metrics.n_shared, stn.metrics.best_fitness, h_mean_test,
        );
        println!(
            "ConcreteStrength test RMSE: {:.2} MPa (mean baseline: {:.2} MPa)",
            test_exp.full_fitness.unwrap_or(f64::NAN),
            c_mean_test,
        );
        println!("Saved experiment bundle: {}", exp.root().display());
        println!("Manifest: {}", manifest_path.display());
        Ok(())
    }
}

fn main() -> slim_gsgp::Result<()> {
    app::run()
}
