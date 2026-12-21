use slim_gsgp::campaign::{
    detect_csv_has_header, format_csv_f64, load_dataset, CampaignRunnerOptions,
};
use slim_gsgp::datasets::{load_delimited_str, DelimitedOptions, Delimiter};
use slim_gsgp::experiment::{ExperimentDir, MetricsSummary, RunMetricRow};
use slim_gsgp::logger::{log_generation, GenerationLog, RunInfo};
use slim_gsgp::run_config::{
    CampaignConfig, EvolutionaryDefaults, ExecutionConfig, ExecutionMode, ExperimentGridSpec,
    OutputConfig, OutputProfile, PreprocessingConfig, RunFilter, TaskKind,
    RUN_CONFIG_SCHEMA_VERSION,
};
use slim_gsgp::slim::SlimBlock;
use slim_gsgp::stn::{LocationMode, RunTrajectory, StnBuilder, TrajectoryEvent};
use slim_gsgp::tree::ExprNode;
use slim_gsgp::{
    run_campaign, run_campaign_filtered, LogLevel, MethodKind, ObjectiveKind, SlimError,
    SlimVersion,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static PROBE_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = PROBE_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "slim_gsgp_challenger_probe_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create challenger probe temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn empty_grid(id: &str, method: MethodKind) -> ExperimentGridSpec {
    ExperimentGridSpec {
        id: id.to_string(),
        description: String::new(),
        datasets: Vec::new(),
        method,
        slim_variants: Vec::new(),
        objectives: Vec::new(),
        imbalance_treatments: Vec::new(),
        sigmas: Vec::new(),
        max_depths: Vec::new(),
        init_depths: Vec::new(),
        clamp_init_depth_to_max: false,
        p_inflates: Vec::new(),
        ms_uppers: Vec::new(),
        split_seeds: Vec::new(),
        model_seeds: Vec::new(),
        pop_size_override: None,
        n_iter_override: None,
        reconstruct_override: None,
        preprocessing_override: None,
    }
}

fn slim_campaign_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_slim_campaign"))
}

fn write_toy_regression_csv(path: &Path) {
    let mut csv = String::from("x0,x1,y\n");
    for i in 0..16usize {
        let x0 = (i as f64) * 0.35;
        let x1 = ((i % 4) as f64) - 1.5;
        let y = 2.0 * x0 - x1 + 1.0;
        csv.push_str(&format!("{x0},{x1},{y}\n"));
    }
    fs::write(path, csv).expect("write toy regression csv");
}

// ---------------------------------------------------------------------------
// 1. Adversarial CSV Headers, BOM, CRLF, 1-Column, and Ragged Inputs
// ---------------------------------------------------------------------------

#[test]
fn probe_adversarial_csv_headers_bom_crlf_and_ragged_inputs() {
    let tmp = TempDir::new("csv_adv");

    // Header starting with whitespace and comma: " ,b"
    let empty_first_hdr = tmp.path().join("empty_first_hdr.csv");
    fs::write(&empty_first_hdr, " ,b\r\n1.0,2.0\r\n3.0,4.0\r\n").unwrap();
    assert!(detect_csv_has_header(&empty_first_hdr).unwrap());
    let ds_empty_first = load_dataset(&empty_first_hdr).unwrap();
    assert_eq!(ds_empty_first.n_samples(), 2);
    assert_eq!(ds_empty_first.n_features(), 1);
    assert_eq!(ds_empty_first.y, vec![2.0, 4.0]);

    // UTF-8 BOM followed by whitespace-only lines and CRLF, headerless
    let bom_ws_no_hdr = tmp.path().join("bom_ws_no_hdr.csv");
    fs::write(
        &bom_ws_no_hdr,
        "\u{feff}   \r\n\t \r\n1.0,2.0,3.0\r\n4.0,5.0,6.0\r\n",
    )
    .unwrap();
    assert!(!detect_csv_has_header(&bom_ws_no_hdr).unwrap());
    let ds_bom_ws = load_dataset(&bom_ws_no_hdr).unwrap();
    assert_eq!(ds_bom_ws.n_samples(), 2);
    assert_eq!(ds_bom_ws.n_features(), 2);
    assert_eq!(ds_bom_ws.y, vec![3.0, 6.0]);

    // UTF-8 BOM followed by whitespace-only line and non-finite header "NaN,Inf,-inf"
    let bom_nan_hdr = tmp.path().join("bom_nan_hdr.csv");
    fs::write(
        &bom_nan_hdr,
        "\u{feff}   \r\nNaN,Inf,-inf\r\n1.0,2.0,3.0\r\n",
    )
    .unwrap();
    assert!(detect_csv_has_header(&bom_nan_hdr).unwrap());
    let ds_bom_nan = load_dataset(&bom_nan_hdr).unwrap();
    assert_eq!(ds_bom_nan.n_samples(), 1);
    assert_eq!(ds_bom_nan.n_features(), 2);
    assert_eq!(ds_bom_nan.y, vec![3.0]);

    // 1-column CSV (with and without header) must return SlimError::Parse
    let one_col_hdr = tmp.path().join("one_col_hdr.csv");
    fs::write(&one_col_hdr, "y\n1.0\n2.0\n").unwrap();
    assert!(matches!(load_dataset(&one_col_hdr), Err(SlimError::Parse(_))));

    let one_col_no_hdr = tmp.path().join("one_col_no_hdr.csv");
    fs::write(&one_col_no_hdr, "1.0\n2.0\n").unwrap();
    assert!(matches!(
        load_dataset(&one_col_no_hdr),
        Err(SlimError::Parse(_))
    ));

    // Whitespace-only and BOM-only files must return SlimError::Parse
    let ws_only = tmp.path().join("ws_only.csv");
    fs::write(&ws_only, "\u{feff}   \r\n\t\r\n").unwrap();
    assert!(matches!(load_dataset(&ws_only), Err(SlimError::Parse(_))));

    // Mismatched column counts across data rows must return SlimError::Parse
    let ragged = tmp.path().join("ragged.csv");
    fs::write(&ragged, "a,b,c\n1.0,2.0,3.0\n4.0,5.0\n").unwrap();
    assert!(matches!(load_dataset(&ragged), Err(SlimError::Parse(_))));

    // Non-finite values in data rows (when header is finite) must return SlimError::Parse
    let bad_data = tmp.path().join("bad_data.csv");
    fs::write(&bad_data, "1.0,2.0\n3.0,-inf\n").unwrap();
    assert!(matches!(load_dataset(&bad_data), Err(SlimError::Parse(_))));

    // Direct delimited parser rejects non-finite header when has_header=false
    let err = load_delimited_str(
        "NaN,Inf\n1.0,2.0\n",
        DelimitedOptions {
            delimiter: Delimiter::Comma,
            has_header: false,
            drop_first_col: false,
        },
    )
    .unwrap_err();
    assert!(matches!(err, SlimError::Parse(_)));
}

// ---------------------------------------------------------------------------
// 2. Campaign Filtering, Resume With Corrupted/Partial Artifacts, and Strides
// ---------------------------------------------------------------------------

#[test]
fn probe_filtered_empty_slice_and_corrupted_resume_artifacts() {
    let tmp = TempDir::new("resume_corrupt");
    let data_dir = tmp.path().join("data, spaced dir");
    let out_dir = tmp.path().join("out, spaced dir");
    fs::create_dir_all(&data_dir).unwrap();
    write_toy_regression_csv(&data_dir.join("toy_a.csv"));
    write_toy_regression_csv(&data_dir.join("toy_b.csv"));

    let make_cfg = |resume: bool, stride: usize, numbered: bool| CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "probe_camp".into(),
        description: String::new(),
        task: TaskKind::Regression,
        data_dir: data_dir.clone(),
        output_dir: out_dir.clone(),
        splits_dir: None,
        split_strategy: None,
        preprocessing: PreprocessingConfig::default(),
        execution: ExecutionConfig {
            mode: ExecutionMode::Threads,
            workers: 1,
            worker_timeout_secs: None,
            resume,
            max_retries: 0,
            enforce_single_thread_workers: true,
        },
        defaults: EvolutionaryDefaults {
            pop_size: 6,
            n_iter: 4,
            tournament_size: 2,
            ..EvolutionaryDefaults::default()
        },
        output: OutputConfig {
            per_gen_stride: Some(stride),
            numbered_runs: Some(numbered),
            ..OutputConfig::with_profile(OutputProfile::Full)
        },
        experiments: vec![
            ExperimentGridSpec {
                datasets: vec!["toy_a".into()],
                objectives: vec![ObjectiveKind::Rmse],
                max_depths: vec![Some(4)],
                init_depths: vec![2],
                split_seeds: vec![42],
                ..empty_grid("EXP, \"A\"", MethodKind::Gp)
            },
            ExperimentGridSpec {
                datasets: vec!["toy_b".into()],
                objectives: vec![ObjectiveKind::Rmse],
                max_depths: vec![Some(4)],
                init_depths: vec![2],
                split_seeds: vec![42],
                ..empty_grid("EXP_B", MethodKind::Gp)
            },
        ],
    };

    // A) Empty filtered slice: EXP_A + toy_b has zero intersection.
    let empty_filter = RunFilter {
        experiments: vec!["EXP, \"A\"".into()],
        datasets: vec!["toy_b".into()],
        primary_experiment_only: false,
    };
    let empty_rep = run_campaign_filtered(
        &make_cfg(false, 99, false),
        &empty_filter,
        &CampaignRunnerOptions::default(),
    )
    .expect("empty slice should succeed");
    assert_eq!(empty_rep.total_runs, 0);
    assert_eq!(empty_rep.completed, 0);

    // B) Full run with per_gen_stride > n_iter (99 > 4) writes gen 0 and gen 4 (2 data rows).
    let cfg_stride = make_cfg(false, 99, false);
    let rep_full = run_campaign(&cfg_stride).expect("full campaign with stride > n_iter");
    assert_eq!(rep_full.completed, 2);
    let (specs, _) = cfg_stride.expand_runs().unwrap();
    let run0_dir = out_dir.join("runs").join("toy_a").join(&specs[0].run_id);
    let run1_dir = out_dir.join("runs").join("toy_b").join(&specs[1].run_id);

    let per_gen_text = fs::read_to_string(run0_dir.join("per_gen.csv")).unwrap();
    let pg_lines: Vec<&str> = per_gen_text.lines().collect();
    assert_eq!(pg_lines.len(), 3); // header + gen 0 + gen 4
    assert!(pg_lines[1].starts_with("0,"));
    assert!(pg_lines[2].starts_with("4,"));

    // C) Resume cleanly skips completed runs when stride > n_iter.
    let cfg_resume = make_cfg(true, 99, false);
    let rep_skip = run_campaign(&cfg_resume).expect("resume skips complete runs");
    assert_eq!(rep_skip.skipped_existing, 2);
    assert_eq!(rep_skip.completed, 2);

    // D) Partial/truncated per_gen.csv triggers re-run on resume; missing predictions.csv also re-runs;
    // corrupted result.json triggers ConfigurationMismatch without panicking.
    fs::write(
        run0_dir.join("per_gen.csv"),
        format!("{}\n0,1,2,3,4,2,4,0.01\n", pg_lines[0]),
    )
    .unwrap();
    fs::remove_file(run1_dir.join("predictions.csv")).unwrap();
    let rep_repair = run_campaign(&cfg_resume).expect("resume repairs incomplete artifacts");
    assert_eq!(rep_repair.completed, 2);
    assert_eq!(rep_repair.skipped_existing, 0);

    // Now corrupt result.json in run0_dir and remove model.json in run1_dir.
    fs::write(run0_dir.join("result.json"), "{truncated json").unwrap();
    fs::remove_file(run1_dir.join("model.json")).unwrap();
    let rep_corrupt_res = run_campaign(&cfg_resume).expect("resume handles corrupt result.json");
    assert_eq!(rep_corrupt_res.configuration_mismatch, 1);
    assert_eq!(rep_corrupt_res.completed, 1);
    assert_eq!(rep_corrupt_res.skipped_existing, 0);

    // E) Corrupted attempts.jsonl or manifest.json returns SlimError::Serialization cleanly.
    let bad_ledger_dir = tmp.path().join("bad_ledger");
    fs::create_dir_all(&bad_ledger_dir).unwrap();
    let mut cfg_bad_ledger = make_cfg(true, 1, false);
    cfg_bad_ledger.output_dir = bad_ledger_dir.clone();
    fs::write(bad_ledger_dir.join("attempts.jsonl"), "{not valid json\n").unwrap();
    assert!(matches!(
        run_campaign(&cfg_bad_ledger),
        Err(SlimError::Serialization(_))
    ));

    let bad_manifest_dir = tmp.path().join("bad_manifest");
    fs::create_dir_all(&bad_manifest_dir).unwrap();
    let mut cfg_bad_manifest = make_cfg(true, 1, false);
    cfg_bad_manifest.output_dir = bad_manifest_dir.clone();
    fs::write(bad_manifest_dir.join("manifest.json"), "{not valid json").unwrap();
    assert!(matches!(
        run_campaign(&cfg_bad_manifest),
        Err(SlimError::Serialization(_))
    ));

    // F) per_gen_stride = 0 is rejected at validation time.
    let bad_stride = make_cfg(false, 0, false);
    assert!(matches!(
        bad_stride.validate(),
        Err(SlimError::InvalidConfig(_))
    ));
}

#[test]
fn probe_numbered_campaign_slices_with_commas_and_spaces_in_paths() {
    let tmp = TempDir::new("numbered_commas");
    let data_dir = tmp.path().join("my, data dir");
    let out_dir = tmp.path().join("my, output dir");
    fs::create_dir_all(&data_dir).unwrap();
    write_toy_regression_csv(&data_dir.join("toy.csv"));

    let cfg = CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "camp_numbered".into(),
        description: String::new(),
        task: TaskKind::Regression,
        data_dir,
        output_dir: out_dir.clone(),
        splits_dir: None,
        split_strategy: None,
        preprocessing: PreprocessingConfig::default(),
        execution: ExecutionConfig {
            mode: ExecutionMode::Threads,
            workers: 1,
            worker_timeout_secs: None,
            resume: true,
            max_retries: 0,
            enforce_single_thread_workers: true,
        },
        defaults: EvolutionaryDefaults {
            pop_size: 6,
            n_iter: 2,
            tournament_size: 2,
            ..EvolutionaryDefaults::default()
        },
        output: OutputConfig {
            numbered_runs: Some(true),
            ..OutputConfig::with_profile(OutputProfile::Standard)
        },
        experiments: vec![
            ExperimentGridSpec {
                datasets: vec!["toy".into()],
                objectives: vec![ObjectiveKind::Rmse],
                max_depths: vec![Some(4)],
                init_depths: vec![2],
                split_seeds: vec![42],
                ..empty_grid("EXP, \"ONE\"", MethodKind::Gp)
            },
            ExperimentGridSpec {
                datasets: vec!["toy".into()],
                objectives: vec![ObjectiveKind::Rmse],
                max_depths: vec![Some(5)],
                init_depths: vec![2],
                split_seeds: vec![42],
                ..empty_grid("EXP_TWO", MethodKind::Gp)
            },
        ],
    };

    let rep1 = run_campaign_filtered(
        &cfg,
        &RunFilter {
            experiments: vec!["EXP_TWO".into()],
            ..RunFilter::default()
        },
        &CampaignRunnerOptions::default(),
    )
    .unwrap();
    assert_eq!(rep1.completed, 1);

    let rep2 = run_campaign_filtered(
        &cfg,
        &RunFilter {
            experiments: vec!["EXP, \"ONE\"".into()],
            ..RunFilter::default()
        },
        &CampaignRunnerOptions::default(),
    )
    .unwrap();
    assert_eq!(rep2.completed, 1);

    let results_csv = fs::read_to_string(rep2.results_csv_path.unwrap()).unwrap();
    let lines: Vec<&str> = results_csv.lines().collect();
    assert_eq!(lines.len(), 3);
    // Experiment ID containing comma and quotes must be RFC 4180 escaped in results.csv
    assert!(results_csv.contains("\"EXP, \"\"ONE\"\"\""));
    assert!(results_csv.contains("toy/gp/run_001_42"));
    assert!(results_csv.contains("toy/gp/run_002_42"));
}

// ---------------------------------------------------------------------------
// 3. Negative-Zero (-0.0) Formatting & Escaping Across CSV Writers
// ---------------------------------------------------------------------------

#[test]
fn probe_negative_zero_and_escaping_across_csv_writers() {
    assert_eq!(format_csv_f64(-0.0, None), "0");
    assert_eq!(format_csv_f64(-0.0, Some(1)), "0");
    assert_eq!(format_csv_f64(-0.0, Some(6)), "0");
    assert_eq!(format_csv_f64(-0.0, Some(17)), "0");

    let tmp = TempDir::new("neg_zero_csv");
    let exp = ExperimentDir::create(tmp.path().join("exp, dir")).unwrap();

    let summary = MetricsSummary {
        metric_name: "rmse".into(),
        minimization: true,
        baseline_train: Some(-0.0),
        baseline_test: Some(-0.0),
        runs: vec![RunMetricRow {
            group: "grp, \"a\"".into(),
            run_label: "lbl, \"b\"".into(),
            seed: 1,
            train_fitness: -0.0,
            test_fitness: Some(-0.0),
            final_size: 3,
            final_nodes: 3,
            final_depth: 1,
            inflate_count: 0,
            deflate_count: 0,
            deflate_share: -0.0,
        }],
    };
    let (_, summary_csv_path) = exp.save_metrics_summary("neg_zero", &summary).unwrap();
    let summary_csv = fs::read_to_string(summary_csv_path).unwrap();
    assert!(!summary_csv.contains(",-0,"), "unexpected -0 in {summary_csv}");
    assert!(!summary_csv.ends_with(",-0\n"));

    let block = Arc::new(SlimBlock::Base(ExprNode::Terminal(0)));
    let traj = vec![RunTrajectory {
        group: "grp, \"a\"".into(),
        run_label: "lbl, \"b\"".into(),
        version: SlimVersion::PlusSig2,
        seed: 1,
        minimization: true,
        total_generations: 1,
        events: vec![TrajectoryEvent {
            first_gen: 0,
            hold_len: 1,
            blocks: vec![block],
            size: 1,
            nodes_count: 3,
            depth: 1,
            train_fitness: -0.0,
            test_fitness: Some(-0.0),
            train_semantics: None,
        }],
    }];
    let conv_csv_path = exp.save_trajectories_csv("neg_zero", &traj).unwrap();
    let conv_csv = fs::read_to_string(conv_csv_path).unwrap();
    assert!(!conv_csv.contains(",-0,"), "unexpected -0 in {conv_csv}");

    // STN CSV also normalizes -0.0 via write_csv_f64
    let mut builder = StnBuilder::new(LocationMode::Genotype);
    builder.add_trajectory(&traj[0]).unwrap();
    let stn = builder.build().unwrap();
    let stn_paths = exp.save_stn("neg_zero_stn", &stn).unwrap();
    let stn_csv = fs::read_to_string(stn_paths.runs_csv).unwrap();
    assert!(!stn_csv.contains(",-0,"), "unexpected -0 in {stn_csv}");

    // Check logger::log_generation with -0.0 values
    let log_path = tmp.path().join("logger_neg_zero.csv");
    let info = RunInfo {
        algo: "GP, \"v1\"".into(),
        run_id: "r, 1".into(),
        dataset_name: "ds, 1".into(),
    };
    let entry = GenerationLog {
        seed: 1,
        generation: 0,
        elite_fit: -0.0,
        timing: -0.0,
        pop_nodes: 3,
        elite_test_fit: Some(-0.0),
        elite_nodes: 3,
        diversity: Some(-0.0),
        fit_std: Some(-0.0),
        all_nodes: Some(&[3]),
        all_fits: Some(&[-0.0]),
    };
    log_generation(&log_path, LogLevel::Full, &info, &entry).unwrap();
    let log_csv = fs::read_to_string(&log_path).unwrap();
    assert!(
        !log_csv.contains(",-0,"),
        "logger wrote negative zero '-0' to CSV: {log_csv}"
    );
}

// ---------------------------------------------------------------------------
// 4. CLI slim_campaign Flag Parsing Edge Cases
// ---------------------------------------------------------------------------

#[test]
fn probe_cli_flag_parsing_edge_cases_and_spaced_paths() {
    let bin = slim_campaign_bin();

    let bad_cases: &[(&[&str], &str)] = &[
        // Missing value at end of args
        (&["run", "--config"], "requires a value"),
        (&["inspect-config", "--config"], "requires a value"),
        (&["run-single", "--config"], "requires a value"),
        (&["status", "--out-dir"], "requires a value"),
        (&["init-config", "--template"], "requires a value"),
        (&["run", "--workers"], "requires a value"),
        (&["run", "--out-dir"], "requires a value"),
        (&["run", "--splits-dir"], "requires a value"),
        (&["run", "--experiment"], "requires a value"),
        (&["run", "--dataset"], "requires a value"),
        (&["run", "--timeout-secs"], "requires a value"),
        // Empty values (--flag="" and --flag "")
        (&["run", "--out-dir="], "requires a non-empty value"),
        (&["run", "--out-dir", ""], "requires a non-empty value"),
        (&["run", "--splits-dir="], "requires a non-empty value"),
        (&["run", "--splits-dir", ""], "requires a non-empty value"),
        (&["run-single", "--out-dir="], "requires a non-empty value"),
        (&["run-single", "--out-dir", ""], "requires a non-empty value"),
        (&["init-config", "--data-dir="], "requires a non-empty value"),
        (&["init-config", "--data-dir", ""], "requires a non-empty value"),
        (&["init-config", "--out-dir="], "requires a non-empty value"),
        (&["init-config", "--out-dir", ""], "requires a non-empty value"),
        (&["init-config", "--config="], "requires a non-empty value"),
        (&["init-config", "--config", ""], "requires a non-empty value"),
        // Unknown flags & subcommands
        (&["unknown-subcommand"], "unknown subcommand"),
        (&["run", "--unknown-flag"], "unknown option"),
        (&["inspect-config", "--unknown-flag"], "unknown option"),
        (&["run-single", "--unknown-flag"], "unknown option"),
        (&["init-config", "--unknown-flag"], "unknown option"),
        (&["status", "--unknown-flag"], "unknown option"),
        (&["worker", "--unexpected"], "worker takes no arguments"),
        // Conflicting / invalid boolean inline values
        (&["run", "--no-resume=true"], "does not take a value"),
        (
            &["run", "--primary-experiment-only=true"],
            "does not take a value",
        ),
        (
            &["inspect-config", "--primary-experiment-only=false"],
            "does not take a value",
        ),
        // Invalid numeric / enum / path values
        (&["run", "--workers", "abc"], "invalid integer"),
        (&["run", "--timeout-secs", "xyz"], "invalid u64 integer"),
        (&["run", "--mode", "invalid_mode"], "unknown"),
        (&["run", "--output-profile", "invalid_prof"], "unknown"),
        (
            &[
                "init-config",
                "--template",
                "bogus",
                "--data-dir",
                "d",
                "--out-dir",
                "o",
                "--config",
                "c.json",
            ],
            "unknown template",
        ),
        (
            &[
                "init-config",
                "--template",
                "regression",
                "--data-dir",
                "d",
                "--out-dir",
                "o",
                "--config",
                "c.json",
                "--workers",
                "2",
            ],
            "apply to sweep campaign templates",
        ),
        (&["run", "--config", "nonexistent_slim_cfg.json"], "error:"),
        (&["status", "--out-dir", "nonexistent_slim_out_dir"], "error:"),
    ];

    for (args, expected_substr) in bad_cases {
        let out = Command::new(&bin)
            .args(*args)
            .output()
            .expect("spawn slim_campaign");
        assert!(
            !out.status.success(),
            "expected failure for args {args:?}, got success"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.to_lowercase().contains(&expected_substr.to_lowercase()),
            "expected '{expected_substr}' in stderr for {args:?}, got: {stderr}"
        );
    }

    // Conflicting config flags: positional .json + --config
    let tmp = TempDir::new("cli_spaced");
    let spaced_dir = tmp.path().join("dir, with spaces");
    let data_dir = spaced_dir.join("data");
    let out_dir = spaced_dir.join("out");
    let cfg_path = spaced_dir.join("my, campaign.json");
    fs::create_dir_all(&data_dir).unwrap();
    write_toy_regression_csv(&data_dir.join("toy.csv"));

    let init_out = Command::new(&bin)
        .args([
            "init-config",
            "--template",
            "regression-sweep",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--config",
            cfg_path.to_str().unwrap(),
            "--dataset",
            "toy",
            "--workers",
            "1",
            "--mode",
            "threads",
            "--output-profile",
            "minimal",
        ])
        .output()
        .expect("run init-config");
    assert!(
        init_out.status.success(),
        "init-config failed: {}",
        String::from_utf8_lossy(&init_out.stderr)
    );

    let conflict_out = Command::new(&bin)
        .args([
            cfg_path.to_str().unwrap(),
            "--config",
            cfg_path.to_str().unwrap(),
        ])
        .output()
        .expect("run conflicting config");
    assert!(!conflict_out.status.success());
    assert!(String::from_utf8_lossy(&conflict_out.stderr)
        .contains("specify only one configuration file"));

    // inspect-config --primary-experiment-only without --experiment must fail cleanly
    let primary_err = Command::new(&bin)
        .args([
            "inspect-config",
            "--config",
            cfg_path.to_str().unwrap(),
            "--primary-experiment-only",
        ])
        .output()
        .expect("run inspect-config primary-only");
    assert!(!primary_err.status.success());
    assert!(String::from_utf8_lossy(&primary_err.stderr)
        .contains("primary_experiment_only requires at least one experiment filter"));
}
