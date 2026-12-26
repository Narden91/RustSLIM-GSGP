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
        early_stopping_override: None,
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
    assert!(matches!(
        load_dataset(&one_col_hdr),
        Err(SlimError::Parse(_))
    ));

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
        group_stats: Vec::new(),
    };
    let (_, summary_csv_path) = exp.save_metrics_summary("neg_zero", &summary).unwrap();
    let summary_csv = fs::read_to_string(summary_csv_path).unwrap();
    assert!(
        !summary_csv.contains(",-0,"),
        "unexpected -0 in {summary_csv}"
    );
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
        (
            &["run-single", "--out-dir", ""],
            "requires a non-empty value",
        ),
        (
            &["init-config", "--data-dir="],
            "requires a non-empty value",
        ),
        (
            &["init-config", "--data-dir", ""],
            "requires a non-empty value",
        ),
        (&["init-config", "--out-dir="], "requires a non-empty value"),
        (
            &["init-config", "--out-dir", ""],
            "requires a non-empty value",
        ),
        (&["init-config", "--config="], "requires a non-empty value"),
        (
            &["init-config", "--config", ""],
            "requires a non-empty value",
        ),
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
        (
            &["status", "--out-dir", "nonexistent_slim_out_dir"],
            "error:",
        ),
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
            stderr
                .to_lowercase()
                .contains(&expected_substr.to_lowercase()),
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

// ===========================================================================
// Additional Invariant Probes: SMOTE Leakage, Parallel Determinism, Early
// Stopping, Parsimony, Campaign/CLI Inputs, and Explainability AST Cases
// ===========================================================================

fn write_imbalanced_classification_csv(path: &Path, n_neg: usize, n_pos: usize) {
    let mut csv = String::from("x0,x1,x2,y\n");
    for i in 0..n_neg {
        let x0 = -2.0 - (i as f64) * 0.15;
        let x1 = ((i % 5) as f64) * 0.2 - 0.4;
        let x2 = (i as f64) * 0.05;
        csv.push_str(&format!("{x0},{x1},{x2},0\n"));
    }
    for i in 0..n_pos {
        let x0 = 2.0 + (i as f64) * 0.2;
        let x1 = ((i % 4) as f64) * 0.3 + 0.5;
        let x2 = -(i as f64) * 0.05;
        csv.push_str(&format!("{x0},{x1},{x2},1\n"));
    }
    fs::write(path, csv).expect("write classification csv");
}

#[test]
fn probe_shard2_smote_zero_validation_leakage_and_small_imbalanced_errors() {
    use slim_gsgp::campaign::{execute_single_run, AttemptStatus, SingleRunExecutionOptions};
    use slim_gsgp::classification::{
        encode_minority_as_one, fit_resample_smote, SmoteConfig, StandardScaler, StratifiedSplit,
    };
    use slim_gsgp::run_config::{
        AlgorithmConfig, GsgpMutatorKind, ImbalanceTreatment, PreprocessingConfig, SingleRunConfig,
    };
    use slim_gsgp::{
        gp_with_validation_and_observer_and_stats, gsgp_with_validation_and_observer_and_stats,
        slim_with_validation_and_observer_and_stats, split_train_validation, EarlyStoppingConfig,
        StopReason,
    };

    let tmp = TempDir::new("smote_leakage");
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(&data_dir).unwrap();
    // 32 negatives, 12 positives -> 44 samples total; 70% train (~22 neg, 8 pos)
    write_imbalanced_classification_csv(&data_dir.join("imb.csv"), 32, 12);

    // 1. Verify zero SMOTE leakage across GP, GSGP, and SLIM with both scale_features=true/false
    for scale_features in [true, false] {
        for method in [MethodKind::Slim, MethodKind::Gsgp, MethodKind::Gp] {
            let out_dir = tmp
                .path()
                .join(format!("out_{}_{}", method.as_str(), scale_features));
            let mut cfg = SingleRunConfig::classification_template("imb", &data_dir, &out_dir);
            cfg.pop_size = 10;
            cfg.n_iter = 6;
            cfg.init_depth = 3;
            cfg.objective = ObjectiveKind::BalancedSigmoidRmse;
            cfg.sigma = Some(1.0);
            cfg.preprocessing = PreprocessingConfig {
                scale_features,
                scale_targets: false,
                encode_minority_as_one: true,
                imbalance_treatment: ImbalanceTreatment::Smote,
                smote_k_neighbors: 3,
            };
            cfg.early_stopping = EarlyStoppingConfig {
                validation_fraction: Some(0.25),
                patience: Some(3),
                min_delta: 0.0,
                target_fitness: None,
            };
            cfg.algorithm = match method {
                MethodKind::Slim => AlgorithmConfig::Slim {
                    version: SlimVersion::PlusSig2,
                    max_depth: Some(9),
                    allow_shallow_max_depth: false,
                    p_inflate: 0.3,
                    ms_lower: 0.0,
                    ms_upper: 1.0,
                    copy_parent: true,
                    reconstruct: true,
                },
                MethodKind::Gsgp => AlgorithmConfig::Gsgp {
                    ms_lower: 0.0,
                    ms_upper: 1.0,
                    p_xo: 0.2,
                    mutator: GsgpMutatorKind::StandardTwoTrees,
                    reconstruct: true,
                    clamp_semantics: true,
                },
                MethodKind::Gp => AlgorithmConfig::Gp {
                    max_depth: 6,
                    p_xo: 0.7,
                    parsimony_coefficient: 0.0,
                    lexicographic_parsimony: false,
                },
            };

            let res =
                execute_single_run(&cfg, &SingleRunExecutionOptions::default(), None).unwrap();
            assert_eq!(res.status, AttemptStatus::Completed, "{:?}", res.validation);
            assert!(res.validation_fitness.is_some());

            // Manual leakage-free reconstruction: split BEFORE scaler and BEFORE SMOTE.
            let raw_ds = load_dataset(&data_dir.join("imb.csv")).unwrap();
            let (enc_y, _) = encode_minority_as_one(&raw_ds.y).unwrap();
            let split =
                StratifiedSplit::load_from_file(&out_dir.join("splits/imb_seed42.json")).unwrap();
            let x_tr_raw = raw_ds.x.select_rows(&split.train_indices).unwrap();
            let y_tr_raw: Vec<f64> = split.train_indices.iter().map(|&i| enc_y[i]).collect();

            let key = cfg.to_run_key().unwrap();
            let ((x_sub_raw, y_sub), (x_val_raw, y_val)) = split_train_validation(
                &x_tr_raw,
                &y_tr_raw,
                0.25,
                key.model_seed ^ 0x5641_4c49_445f_5350,
                true,
            )
            .unwrap();

            // Verify validation split remained un-resampled (imbalanced, not 50/50 SMOTE).
            let val_pos = y_val.iter().filter(|&&v| v == 1.0).count();
            let val_neg = y_val.iter().filter(|&&v| v == 0.0).count();
            assert!(
                val_neg > val_pos,
                "validation must preserve original imbalance"
            );

            let (x_sub_proc, x_val_proc) = if scale_features {
                let scaler = StandardScaler::fit(&x_sub_raw).unwrap();
                (
                    scaler.transform(&x_sub_raw).unwrap(),
                    scaler.transform(&x_val_raw).unwrap(),
                )
            } else {
                (x_sub_raw.clone(), x_val_raw.clone())
            };

            let (x_smote, y_smote) = fit_resample_smote(
                &x_sub_proc,
                &y_sub,
                SmoteConfig {
                    k_neighbors: 3,
                    seed: key.model_seed,
                },
            )
            .unwrap();

            let manual_val_fit = match method {
                MethodKind::Slim => {
                    let mut c = cfg.to_slim_config().unwrap();
                    c.early_stopping.validation_fraction = None;
                    let (_, st) = slim_with_validation_and_observer_and_stats(
                        &x_smote,
                        &y_smote,
                        Some((&x_val_proc, &y_val)),
                        None,
                        None,
                        &c,
                        false,
                        |_, _| std::ops::ControlFlow::Continue(()),
                    )
                    .unwrap();
                    st.best_validation_fitness
                }
                MethodKind::Gsgp => {
                    let mut c = cfg.to_gsgp_config().unwrap();
                    c.early_stopping.validation_fraction = None;
                    let (_, st) = gsgp_with_validation_and_observer_and_stats(
                        &x_smote,
                        &y_smote,
                        Some((&x_val_proc, &y_val)),
                        None,
                        None,
                        &c,
                        |_, _| std::ops::ControlFlow::Continue(()),
                    )
                    .unwrap();
                    st.best_validation_fitness
                }
                MethodKind::Gp => {
                    let mut c = cfg.to_gp_config().unwrap();
                    c.early_stopping.validation_fraction = None;
                    let (_, st) = gp_with_validation_and_observer_and_stats(
                        &x_smote,
                        &y_smote,
                        Some((&x_val_proc, &y_val)),
                        None,
                        None,
                        &c,
                        |_, _| std::ops::ControlFlow::Continue(()),
                    )
                    .unwrap();
                    st.best_validation_fitness
                }
            };
            assert_eq!(
                res.validation_fitness.map(f64::to_bits),
                manual_val_fit.map(f64::to_bits),
                "SMOTE validation mismatch for {method:?} scale={scale_features}"
            );

            // Counter-oracle check on SLIM: if SMOTE had leaked before validation split,
            // both training rows and validation fitness would differ.
            if method == MethodKind::Slim && !scale_features {
                let (x_leaked_all, y_leaked_all) = fit_resample_smote(
                    &x_tr_raw,
                    &y_tr_raw,
                    SmoteConfig {
                        k_neighbors: 3,
                        seed: key.model_seed,
                    },
                )
                .unwrap();
                let ((x_leak_sub, y_leak_sub), (x_leak_val, y_leak_val)) = split_train_validation(
                    &x_leaked_all,
                    &y_leaked_all,
                    0.25,
                    key.model_seed ^ 0x5641_4c49_445f_5350,
                    true,
                )
                .unwrap();
                let mut c = cfg.to_slim_config().unwrap();
                c.early_stopping.validation_fraction = None;
                let (_, leak_st) = slim_with_validation_and_observer_and_stats(
                    &x_leak_sub,
                    &y_leak_sub,
                    Some((&x_leak_val, &y_leak_val)),
                    None,
                    None,
                    &c,
                    false,
                    |_, _| std::ops::ControlFlow::Continue(()),
                )
                .unwrap();
                assert_ne!(
                    res.validation_fitness.map(f64::to_bits),
                    leak_st.best_validation_fitness.map(f64::to_bits),
                    "leaked SMOTE should differ from leakage-free validation"
                );
            }
        }
    }

    // 2. Small / severely imbalanced classification datasets:
    // 2a. Only 2 minority samples total -> train split has 1 minority -> stratified val split fails cleanly.
    write_imbalanced_classification_csv(&data_dir.join("tiny_min2.csv"), 12, 2);
    let mut cfg_min2 = SingleRunConfig::classification_template(
        "tiny_min2",
        &data_dir,
        tmp.path().join("out_min2"),
    );
    cfg_min2.pop_size = 6;
    cfg_min2.n_iter = 2;
    cfg_min2.init_depth = 2;
    cfg_min2.algorithm = AlgorithmConfig::Gp {
        max_depth: 4,
        p_xo: 0.5,
        parsimony_coefficient: 0.0,
        lexicographic_parsimony: false,
    };
    cfg_min2.early_stopping = EarlyStoppingConfig {
        validation_fraction: Some(0.25),
        patience: Some(1),
        min_delta: 0.0,
        target_fitness: None,
    };
    assert!(matches!(
        execute_single_run(&cfg_min2, &SingleRunExecutionOptions::default(), None),
        Err(SlimError::InvalidInput(_))
    ));

    // 2b. 3 minority samples total -> train has 2, test has 1; validation_fraction=0.5 leaves 1
    // minority in subtrain and 1 in val -> SMOTE rejects n_minority < 2 cleanly.
    write_imbalanced_classification_csv(&data_dir.join("tiny_min3.csv"), 14, 3);
    let mut cfg_min3 = SingleRunConfig::classification_template(
        "tiny_min3",
        &data_dir,
        tmp.path().join("out_min3"),
    );
    cfg_min3.pop_size = 6;
    cfg_min3.n_iter = 2;
    cfg_min3.init_depth = 2;
    cfg_min3.preprocessing.imbalance_treatment = ImbalanceTreatment::Smote;
    cfg_min3.algorithm = AlgorithmConfig::Gp {
        max_depth: 4,
        p_xo: 0.5,
        parsimony_coefficient: 0.0,
        lexicographic_parsimony: false,
    };
    cfg_min3.early_stopping = EarlyStoppingConfig {
        validation_fraction: Some(0.5),
        patience: Some(1),
        min_delta: 0.0,
        target_fitness: None,
    };
    assert!(matches!(
        execute_single_run(&cfg_min3, &SingleRunExecutionOptions::default(), None),
        Err(SlimError::InvalidInput(_))
    ));

    // 2c. 5 minority samples total -> train has 3 or 4; validation_fraction=0.25 leaves >= 2 in
    // subtrain -> SMOTE with k_neighbors=5 clamps effective_k and succeeds!
    write_imbalanced_classification_csv(&data_dir.join("small_min5.csv"), 15, 5);
    let mut cfg_min5 = SingleRunConfig::classification_template(
        "small_min5",
        &data_dir,
        tmp.path().join("out_min5"),
    );
    cfg_min5.pop_size = 8;
    cfg_min5.n_iter = 3;
    cfg_min5.init_depth = 2;
    cfg_min5.preprocessing.imbalance_treatment = ImbalanceTreatment::Smote;
    cfg_min5.preprocessing.smote_k_neighbors = 5;
    cfg_min5.algorithm = AlgorithmConfig::Gp {
        max_depth: 4,
        p_xo: 0.5,
        parsimony_coefficient: 0.0,
        lexicographic_parsimony: false,
    };
    cfg_min5.early_stopping = EarlyStoppingConfig {
        validation_fraction: Some(0.25),
        patience: Some(2),
        min_delta: 0.0,
        target_fitness: None,
    };
    let ok_min5 =
        execute_single_run(&cfg_min5, &SingleRunExecutionOptions::default(), None).unwrap();
    assert_eq!(ok_min5.status, AttemptStatus::Completed);
    assert!(matches!(
        ok_min5.stop_reason,
        StopReason::Completed | StopReason::PatienceExhausted
    ));
}

#[test]
fn probe_shard2_parallel_determinism_best_val_parity_and_gp_parsimony() {
    use slim_gsgp::fitness::{r2_score, rmse};
    use slim_gsgp::gp::{gp_with_validation_and_observer_and_stats, GpConfig};
    use slim_gsgp::gsgp::{gsgp_with_validation_and_observer_and_stats, GsgpConfig, GsgpMutator};
    use slim_gsgp::slim::{slim_with_validation_and_observer_and_stats, SlimConfig};
    use slim_gsgp::types::{FitnessKind, FitnessMetric, Matrix};
    use slim_gsgp::{EarlyStoppingConfig, StopReason};

    let x_train = Matrix::from_rows(&[
        vec![1.0, 0.5],
        vec![2.0, -1.0],
        vec![3.0, 1.5],
        vec![4.0, 0.0],
        vec![5.0, 2.0],
        vec![6.0, -0.5],
        vec![7.0, 1.0],
        vec![8.0, -1.5],
    ])
    .unwrap();
    let y_train: Vec<f64> = (0..x_train.n_rows())
        .map(|r| 1.5 * x_train.get(r, 0) - 0.5 * x_train.get(r, 1) + 0.25)
        .collect();
    let x_val = Matrix::from_rows(&[vec![1.5, 0.25], vec![4.5, -0.75], vec![7.5, 0.5]]).unwrap();
    let y_val: Vec<f64> = (0..x_val.n_rows())
        .map(|r| 1.5 * x_val.get(r, 0) - 0.5 * x_val.get(r, 1) + 0.25)
        .collect();
    let x_test = Matrix::from_rows(&[vec![2.5, 0.0], vec![5.5, 1.0]]).unwrap();
    let y_test: Vec<f64> = (0..x_test.n_rows())
        .map(|r| 1.5 * x_test.get(r, 0) - 0.5 * x_test.get(r, 1) + 0.25)
        .collect();

    let normalize_stats = |mut st: slim_gsgp::RunStats| {
        for g in &mut st.generations {
            g.elapsed_secs = 0.0;
        }
        st
    };

    // 1. GP, GSGP, SLIM parallel determinism + best_val_elite snapshot parity + gen-0 target stop
    for use_r2 in [false, true] {
        let metric = if use_r2 {
            FitnessMetric::Builtin(FitnessKind::R2)
        } else {
            FitnessMetric::Builtin(FitnessKind::Rmse)
        };
        let minimization = !use_r2;
        let gen0_target = if use_r2 { -1e6 } else { 1e6 };

        // 1a. GP with validation + patience + parsimony + lexicographic_parsimony
        let gp_cfg_1 = GpConfig {
            pop_size: 16,
            n_iter: 12,
            init_depth: 3,
            max_depth: Some(7),
            minimization,
            fitness_function: metric.clone(),
            parsimony_coefficient: 0.02,
            lexicographic_parsimony: true,
            n_jobs: 1,
            seed: 101,
            early_stopping: EarlyStoppingConfig {
                validation_fraction: None,
                patience: Some(2),
                min_delta: if use_r2 { 10.0 } else { 100.0 },
                target_fitness: None,
            },
            ..GpConfig::default()
        };
        let gp_cfg_4 = GpConfig {
            n_jobs: 4,
            ..gp_cfg_1.clone()
        };

        let mut gp_last_preds_1 = None;
        let mut gp_last_fit_1 = None;
        let mut gp_last_test_fit_1 = None;
        let (ge1, gs1) = gp_with_validation_and_observer_and_stats(
            &x_train,
            &y_train,
            Some((&x_val, &y_val)),
            Some(&x_test),
            Some(&y_test),
            &gp_cfg_1,
            |snap, _| {
                gp_last_preds_1 = snap.elite_test_predictions.map(|s| s.to_vec());
                gp_last_fit_1 = snap.elite.fitness;
                gp_last_test_fit_1 = snap.elite_test_fitness;
                std::ops::ControlFlow::Continue(())
            },
        )
        .unwrap();
        let (ge4, gs4) = gp_with_validation_and_observer_and_stats(
            &x_train,
            &y_train,
            Some((&x_val, &y_val)),
            Some(&x_test),
            Some(&y_test),
            &gp_cfg_4,
            |_, _| std::ops::ControlFlow::Continue(()),
        )
        .unwrap();

        assert_eq!(gs1.stop_reason, StopReason::PatienceExhausted);
        assert_eq!(normalize_stats(gs1.clone()), normalize_stats(gs4));
        assert_eq!(ge1.expr, ge4.expr);
        assert_eq!(
            ge1.fitness.unwrap().to_bits(),
            ge4.fitness.unwrap().to_bits()
        );
        assert_eq!(
            ge1.test_fitness.unwrap().to_bits(),
            ge4.test_fitness.unwrap().to_bits()
        );
        // Returned elite fitness must be unpenalized raw metric!
        let raw_train = if use_r2 {
            r2_score(&y_train, &ge1.predict(&x_train).unwrap())
        } else {
            rmse(&y_train, &ge1.predict(&x_train).unwrap())
        };
        assert!((ge1.fitness.unwrap() - raw_train).abs() < 1e-12);
        // Observer last snapshot must match returned best_val_elite bit-for-bit!
        assert_eq!(
            gp_last_fit_1.unwrap().to_bits(),
            ge1.fitness.unwrap().to_bits()
        );
        assert_eq!(
            gp_last_test_fit_1.unwrap().to_bits(),
            ge1.test_fitness.unwrap().to_bits()
        );
        assert_eq!(gp_last_preds_1.unwrap(), ge1.predict(&x_test).unwrap());

        // 1b. GP gen-0 target_fitness stop (n_jobs=1 vs n_jobs=4)
        let gp_gen0 = GpConfig {
            early_stopping: EarlyStoppingConfig {
                target_fitness: Some(gen0_target),
                ..EarlyStoppingConfig::default()
            },
            ..gp_cfg_1.clone()
        };
        let (gg1, ggs1) = gp_with_validation_and_observer_and_stats(
            &x_train,
            &y_train,
            None,
            Some(&x_test),
            Some(&y_test),
            &gp_gen0,
            |_, _| std::ops::ControlFlow::Continue(()),
        )
        .unwrap();
        let (gg4, ggs4) = gp_with_validation_and_observer_and_stats(
            &x_train,
            &y_train,
            None,
            Some(&x_test),
            Some(&y_test),
            &GpConfig {
                n_jobs: 4,
                ..gp_gen0
            },
            |_, _| std::ops::ControlFlow::Continue(()),
        )
        .unwrap();
        assert_eq!(ggs1.stop_reason, StopReason::TargetReached);
        assert_eq!(ggs1.generations.len(), 1);
        assert_eq!(ggs1.best_generation, 0);
        assert_eq!(ggs1.generations[0].generation, 0);
        assert_eq!(gg1.expr, gg4.expr);
        assert_eq!(normalize_stats(ggs1), normalize_stats(ggs4));

        // 1c. GSGP with validation + patience + n_jobs=1 vs 4
        let gsgp_cfg_1 = GsgpConfig {
            pop_size: 14,
            n_iter: 12,
            init_depth: 3,
            mutator: GsgpMutator::ProductTwoTrees,
            reconstruct: true,
            clamp_semantics: true,
            minimization,
            fitness_function: metric.clone(),
            n_jobs: 1,
            seed: 202,
            early_stopping: EarlyStoppingConfig {
                validation_fraction: Some(0.25),
                patience: Some(2),
                min_delta: if use_r2 { 10.0 } else { 100.0 },
                target_fitness: None,
            },
            ..GsgpConfig::default()
        };
        let mut gsgp_last_preds = None;
        let mut gsgp_last_fit = None;
        let (se1, ss1) = gsgp_with_validation_and_observer_and_stats(
            &x_train,
            &y_train,
            None,
            Some(&x_test),
            Some(&y_test),
            &gsgp_cfg_1,
            |snap, _| {
                gsgp_last_preds = snap.elite_test_predictions.map(|s| s.to_vec());
                gsgp_last_fit = snap.elite.fitness;
                std::ops::ControlFlow::Continue(())
            },
        )
        .unwrap();
        let (se4, ss4) = gsgp_with_validation_and_observer_and_stats(
            &x_train,
            &y_train,
            None,
            Some(&x_test),
            Some(&y_test),
            &GsgpConfig {
                n_jobs: 4,
                ..gsgp_cfg_1
            },
            |_, _| std::ops::ControlFlow::Continue(()),
        )
        .unwrap();
        assert_eq!(ss1.stop_reason, StopReason::PatienceExhausted);
        assert_eq!(ss1.best_generation, ss4.best_generation);
        assert_eq!(
            ss1.best_validation_fitness.unwrap().to_bits(),
            ss4.best_validation_fitness.unwrap().to_bits()
        );
        assert_eq!(se1.predict(&x_test).unwrap(), se4.predict(&x_test).unwrap());
        assert_eq!(
            gsgp_last_fit.unwrap().to_bits(),
            se1.fitness.unwrap().to_bits()
        );
        assert_eq!(gsgp_last_preds.unwrap(), se1.predict(&x_test).unwrap());

        // 1d. SLIM with validation + patience + n_jobs=1 vs 4
        let slim_cfg_1 = SlimConfig {
            slim_version: SlimVersion::MulSig2,
            pop_size: 14,
            n_iter: 12,
            init_depth: 3,
            max_depth: Some(10),
            minimization,
            fitness_function: metric,
            n_jobs: 1,
            seed: 303,
            early_stopping: EarlyStoppingConfig {
                validation_fraction: Some(0.25),
                patience: Some(2),
                min_delta: if use_r2 { 10.0 } else { 100.0 },
                target_fitness: None,
            },
            ..SlimConfig::default()
        };
        let mut slim_last_preds = None;
        let mut slim_last_fit = None;
        let (le1, ls1) = slim_with_validation_and_observer_and_stats(
            &x_train,
            &y_train,
            None,
            Some(&x_test),
            Some(&y_test),
            &slim_cfg_1,
            true,
            |snap, _| {
                slim_last_preds = snap.elite_test_predictions.map(|s| s.to_vec());
                slim_last_fit = snap.elite.fitness;
                std::ops::ControlFlow::Continue(())
            },
        )
        .unwrap();
        let (le4, ls4) = slim_with_validation_and_observer_and_stats(
            &x_train,
            &y_train,
            None,
            Some(&x_test),
            Some(&y_test),
            &SlimConfig {
                n_jobs: 4,
                ..slim_cfg_1
            },
            true,
            |_, _| std::ops::ControlFlow::Continue(()),
        )
        .unwrap();
        assert_eq!(ls1.stop_reason, StopReason::PatienceExhausted);
        assert_eq!(ls1.best_generation, ls4.best_generation);
        assert_eq!(
            ls1.best_validation_fitness.unwrap().to_bits(),
            ls4.best_validation_fitness.unwrap().to_bits()
        );
        assert_eq!(le1.blocks, le4.blocks);
        assert_eq!(le1.predict(&x_test).unwrap(), le4.predict(&x_test).unwrap());
        assert_eq!(
            slim_last_fit.unwrap().to_bits(),
            le1.fitness.unwrap().to_bits()
        );
        assert_eq!(slim_last_preds.unwrap(), le1.predict(&x_test).unwrap());
    }

    // 2. Campaign execute_single_run per_gen.csv final-row vs RunResult parity with validation_fraction + patience + stride
    {
        use slim_gsgp::campaign::{execute_single_run, AttemptStatus, SingleRunExecutionOptions};
        use slim_gsgp::run_config::{AlgorithmConfig, GsgpMutatorKind, SingleRunConfig};

        let tmp = TempDir::new("per_gen_val_parity");
        let data_dir = tmp.path().join("data");
        fs::create_dir_all(&data_dir).unwrap();
        write_toy_regression_csv(&data_dir.join("toy.csv"));

        for method in [MethodKind::Gp, MethodKind::Gsgp, MethodKind::Slim] {
            let out_dir = tmp.path().join(format!("out_{}", method.as_str()));
            let mut cfg = SingleRunConfig::regression_template("toy", &data_dir, &out_dir);
            cfg.pop_size = 10;
            cfg.n_iter = 10;
            cfg.init_depth = 2;
            cfg.output = OutputConfig {
                per_gen_stride: Some(3),
                per_gen_precision: Some(17),
                ..OutputConfig::with_profile(OutputProfile::Full)
            };
            cfg.early_stopping = EarlyStoppingConfig {
                validation_fraction: Some(0.25),
                patience: Some(2),
                min_delta: 1e6,
                target_fitness: None,
            };
            cfg.algorithm = match method {
                MethodKind::Gp => AlgorithmConfig::Gp {
                    max_depth: 5,
                    p_xo: 0.7,
                    parsimony_coefficient: 0.01,
                    lexicographic_parsimony: true,
                },
                MethodKind::Gsgp => AlgorithmConfig::Gsgp {
                    ms_lower: 0.0,
                    ms_upper: 1.0,
                    p_xo: 0.2,
                    mutator: GsgpMutatorKind::ProductTwoTrees,
                    reconstruct: true,
                    clamp_semantics: true,
                },
                MethodKind::Slim => AlgorithmConfig::Slim {
                    version: SlimVersion::PlusSig2,
                    max_depth: Some(9),
                    allow_shallow_max_depth: false,
                    p_inflate: 0.3,
                    ms_lower: 0.0,
                    ms_upper: 1.0,
                    copy_parent: true,
                    reconstruct: true,
                },
            };

            let res =
                execute_single_run(&cfg, &SingleRunExecutionOptions::default(), None).unwrap();
            assert_eq!(res.status, AttemptStatus::Completed, "{:?}", res.validation);
            assert_eq!(res.stop_reason, StopReason::PatienceExhausted);
            assert_eq!(res.last_generation, Some(2));
            let (_, test_m) = res.metrics.as_regression().unwrap();

            let pg_path = out_dir
                .join("runs")
                .join("toy")
                .join(&res.run_id)
                .join("per_gen.csv");
            let pg_text = fs::read_to_string(&pg_path).unwrap();
            let last_cols: Vec<&str> = pg_text.lines().last().unwrap().split(',').collect();
            assert_eq!(last_cols[0], "2");
            let pg_test_rmse: f64 = last_cols[2].parse().unwrap();
            let pg_test_r2: f64 = last_cols[3].parse().unwrap();
            let pg_nodes: usize = last_cols[4].parse().unwrap();
            let pg_depth: usize = last_cols[5].parse().unwrap();
            assert!(
                (pg_test_rmse - test_m.rmse).abs() < 1e-12,
                "method={method:?}: pg_test_rmse={pg_test_rmse} vs test_m.rmse={} (pg_text=\n{pg_text})",
                test_m.rmse
            );
            assert!(
                (pg_test_r2 - test_m.r2).abs() < 1e-12,
                "method={method:?}: pg_test_r2={pg_test_r2} vs test_m.r2={}",
                test_m.r2
            );
            assert_eq!(pg_nodes, res.model_summary.nodes_count);
            assert_eq!(pg_depth, res.model_summary.depth);
        }
    }
}

#[test]
fn probe_shard2_campaign_cli_analyze_resume_and_reconstruct_false_early_stop() {
    use slim_gsgp::campaign::{
        execute_single_run, summarize_campaign, AttemptStatus, CampaignAnalysis, CampaignManifest,
        EnvironmentInfo, SingleRunExecutionOptions, CAMPAIGN_SCHEMA_VERSION,
    };
    use slim_gsgp::run_config::{AlgorithmConfig, GsgpMutatorKind, SingleRunConfig};
    use slim_gsgp::{EarlyStoppingConfig, StopReason};

    let bin = slim_campaign_bin();
    let tmp = TempDir::new("cli_analyze_es");
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(&data_dir).unwrap();
    write_toy_regression_csv(&data_dir.join("toy.csv"));

    // 1. --version and -V
    for flag in ["--version", "-V"] {
        let out = Command::new(&bin).arg(flag).output().unwrap();
        assert!(out.status.success(), "{flag} failed");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            format!("slim_campaign {}", env!("CARGO_PKG_VERSION"))
        );
    }

    // 2. analyze on empty campaign (rows: [])
    let empty_dir = tmp.path().join("empty_camp");
    fs::create_dir_all(&empty_dir).unwrap();
    let empty_manifest = CampaignManifest {
        schema_version: CAMPAIGN_SCHEMA_VERSION,
        campaign_name: "empty".into(),
        task: TaskKind::Regression,
        created_unix_ms: 1,
        environment: EnvironmentInfo::collect(1),
        summary: slim_gsgp::run_config::CampaignExpansionSummary {
            experiments: Vec::new(),
            grid_runs: 0,
            unique_runs: 0,
        },
        rows: Vec::new(),
    };
    fs::write(
        empty_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&empty_manifest).unwrap(),
    )
    .unwrap();
    let empty_out = Command::new(&bin)
        .args(["analyze", empty_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        empty_out.status.success(),
        "analyze empty failed: {}",
        String::from_utf8_lossy(&empty_out.stderr)
    );
    let empty_analysis: CampaignAnalysis =
        serde_json::from_slice(&fs::read(empty_dir.join("analysis.json")).unwrap()).unwrap();
    assert!(empty_analysis.groups.is_empty());
    assert!(empty_analysis.pairwise.is_empty());

    // 3. analyze on all-failed campaign & single-method (n=1) campaign
    let single_cfg = CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "single_method".into(),
        description: String::new(),
        task: TaskKind::Regression,
        data_dir: data_dir.clone(),
        output_dir: tmp.path().join("single_method_out"),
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
            pop_size: 8,
            n_iter: 4,
            tournament_size: 2,
            ..EvolutionaryDefaults::default()
        },
        output: OutputConfig::with_profile(OutputProfile::Minimal),
        experiments: vec![ExperimentGridSpec {
            datasets: vec!["toy".into()],
            objectives: vec![ObjectiveKind::Rmse],
            max_depths: vec![Some(4)],
            init_depths: vec![2],
            split_seeds: vec![42],
            ..empty_grid("GP_ONLY", MethodKind::Gp)
        }],
    };
    let rep_single = run_campaign(&single_cfg).unwrap();
    assert_eq!(rep_single.completed, 1);

    let single_out = Command::new(&bin)
        .args(["analyze", single_cfg.output_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        single_out.status.success(),
        "analyze single-method n=1 failed: {}",
        String::from_utf8_lossy(&single_out.stderr)
    );
    let single_analysis = summarize_campaign(&single_cfg.output_dir).unwrap();
    assert_eq!(single_analysis.groups.len(), 1);
    assert_eq!(single_analysis.groups[0].summary.n, 1);
    assert!(single_analysis.groups[0].summary.std_sample.is_nan());
    assert!(single_analysis.pairwise.is_empty());

    // Mark the sole row as Failed in a separate directory to test all-failed analyze.
    let all_failed_dir = tmp.path().join("all_failed");
    fs::create_dir_all(&all_failed_dir).unwrap();
    let mut failed_man: CampaignManifest =
        serde_json::from_slice(&fs::read(&rep_single.manifest_path).unwrap()).unwrap();
    failed_man.rows[0].status = AttemptStatus::Failed;
    fs::write(
        all_failed_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&failed_man).unwrap(),
    )
    .unwrap();
    let failed_out = Command::new(&bin)
        .args(["analyze", all_failed_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(failed_out.status.success());
    let failed_analysis = summarize_campaign(&all_failed_dir).unwrap();
    assert!(failed_analysis.groups.is_empty());
    assert!(failed_analysis.pairwise.is_empty());

    // Invalid analyze invocations fail cleanly.
    for bad_args in [
        &["analyze"][..],
        &["analyze", "--out-dir="][..],
        &[
            "analyze",
            tmp.path().join("does_not_exist").to_str().unwrap(),
        ][..],
    ] {
        let out = Command::new(&bin).args(bad_args).output().unwrap();
        assert!(!out.status.success());
    }

    // 4. Resume after early stop with custom profile (save_result_json=false, save_per_gen=true)
    // and strided per_gen.csv + tampering detection.
    let custom_es_dir = tmp.path().join("custom_es_resume");
    let custom_es_cfg = CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "custom_es".into(),
        description: String::new(),
        task: TaskKind::Regression,
        data_dir: data_dir.clone(),
        output_dir: custom_es_dir.clone(),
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
            pop_size: 8,
            n_iter: 10,
            tournament_size: 2,
            early_stopping: EarlyStoppingConfig {
                validation_fraction: None,
                patience: Some(2),
                min_delta: 1e6,
                target_fitness: None,
            },
            ..EvolutionaryDefaults::default()
        },
        output: OutputConfig {
            profile: OutputProfile::Minimal,
            save_per_gen: Some(true),
            per_gen_stride: Some(2),
            ..OutputConfig::with_profile(OutputProfile::Minimal)
        },
        experiments: vec![ExperimentGridSpec {
            datasets: vec!["toy".into()],
            objectives: vec![ObjectiveKind::Rmse],
            max_depths: vec![Some(4)],
            init_depths: vec![2],
            split_seeds: vec![42],
            ..empty_grid("ES_NO_RES_JSON", MethodKind::Gp)
        }],
    };
    let r1 = run_campaign(&custom_es_cfg).unwrap();
    assert_eq!(r1.completed, 1);
    assert_eq!(r1.skipped_existing, 0);
    let r2 = run_campaign(&custom_es_cfg).unwrap();
    assert_eq!(r2.completed, 1);
    assert_eq!(r2.skipped_existing, 1);

    // Tamper with per_gen.csv (truncate to gen 0 only): resume must re-run, not skip.
    let (specs, _) = custom_es_cfg.expand_runs().unwrap();
    let pg_path = custom_es_dir
        .join("runs")
        .join("toy")
        .join(&specs[0].run_id)
        .join("per_gen.csv");
    let pg_lines: Vec<String> = fs::read_to_string(&pg_path)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(pg_lines.len(), 3); // header + gen 0 + gen 2
    fs::write(&pg_path, format!("{}\n{}\n", pg_lines[0], pg_lines[1])).unwrap();
    let r3 = run_campaign(&custom_es_cfg).unwrap();
    assert_eq!(r3.completed, 1);
    assert_eq!(r3.skipped_existing, 0);

    // 5. reconstruct: false early stop (Minimal & Standard, SLIM & GSGP, gen-0 & patience)
    for method in [MethodKind::Slim, MethodKind::Gsgp] {
        for profile in [OutputProfile::Minimal, OutputProfile::Standard] {
            let out_dir = tmp
                .path()
                .join(format!("norecon_{}_{}", method.as_str(), profile));
            let mut cfg = SingleRunConfig::regression_template("toy", &data_dir, &out_dir);
            cfg.pop_size = 8;
            cfg.n_iter = 6;
            cfg.init_depth = 2;
            cfg.output = OutputConfig::with_profile(profile);
            cfg.early_stopping = EarlyStoppingConfig {
                validation_fraction: None,
                patience: Some(2),
                min_delta: 1e6,
                target_fitness: None,
            };
            cfg.algorithm = match method {
                MethodKind::Slim => AlgorithmConfig::Slim {
                    version: SlimVersion::PlusSig2,
                    max_depth: Some(9),
                    allow_shallow_max_depth: false,
                    p_inflate: 0.3,
                    ms_lower: 0.0,
                    ms_upper: 1.0,
                    copy_parent: true,
                    reconstruct: false,
                },
                MethodKind::Gsgp => AlgorithmConfig::Gsgp {
                    ms_lower: 0.0,
                    ms_upper: 1.0,
                    p_xo: 0.0,
                    mutator: GsgpMutatorKind::StandardTwoTrees,
                    reconstruct: false,
                    clamp_semantics: true,
                },
                MethodKind::Gp => unreachable!(),
            };
            let res =
                execute_single_run(&cfg, &SingleRunExecutionOptions::default(), None).unwrap();
            assert_eq!(res.status, AttemptStatus::Completed, "{:?}", res.validation);
            assert!(res.early_stopped);
            assert_eq!(res.stop_reason, StopReason::PatienceExhausted);
            assert_eq!(res.last_generation, Some(2));
        }
    }
}

#[test]
fn probe_shard2_explainability_adversarial_introns_pdiv_dot_and_deep_trees() {
    use slim_gsgp::explain::{
        explain_gp, explain_gp_on_data, explain_slim, explain_slim_on_data, format_gp_tree,
        to_gp_dot, FormatOptions, SimplifyMode,
    };
    use slim_gsgp::slim::SlimIndividual;
    use slim_gsgp::types::{FitnessKind, FitnessMetric, FunctionOp, Matrix};

    let count_unescaped_quotes = |line: &str| -> usize {
        let mut escaped = false;
        let mut count = 0usize;
        for ch in line.chars() {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                count += 1;
            }
        }
        count
    };

    let bin = |op, l, r| ExprNode::Binary {
        op,
        left: Box::new(l),
        right: Box::new(r),
    };
    let x0 = ExprNode::Terminal(0);
    let x1 = ExprNode::Terminal(1);
    let x2 = ExprNode::Terminal(2);

    // 1. Adversarial nested intron GP AST:
    // ((x0 - x0) + ((x1 * 0) + x2)) + (x0 / (x1 - x1)) -> simplifies algebraically to x2 + 1
    let adv_ast = bin(
        FunctionOp::Add,
        bin(
            FunctionOp::Add,
            bin(FunctionOp::Subtract, x0.clone(), x0.clone()),
            bin(
                FunctionOp::Add,
                bin(FunctionOp::Multiply, x1.clone(), ExprNode::Constant(0.0)),
                x2.clone(),
            ),
        ),
        bin(
            FunctionOp::Divide,
            x0.clone(),
            bin(FunctionOp::Subtract, x1.clone(), x1.clone()),
        ),
    );

    let opts_ascii = FormatOptions {
        unicode: false,
        ..FormatOptions::default()
    };
    let exp_alg = explain_gp(&adv_ast, SimplifyMode::Algebraic, &opts_ascii);
    assert_eq!(exp_alg.simplified_formula, "x2 + 1");
    assert_eq!(exp_alg.complexity.active_features, 1);
    assert_eq!(exp_alg.complexity.nodes, 3);
    assert_eq!(exp_alg.complexity.terminals, 1);
    assert_eq!(exp_alg.complexity.constants, 1);
    assert_eq!(
        exp_alg
            .features
            .iter()
            .find(|f| f.feature_index == 0)
            .unwrap()
            .effective_count,
        0
    );
    assert_eq!(
        exp_alg
            .features
            .iter()
            .find(|f| f.feature_index == 1)
            .unwrap()
            .effective_count,
        0
    );
    assert_eq!(
        exp_alg
            .features
            .iter()
            .find(|f| f.feature_index == 2)
            .unwrap()
            .effective_count,
        1
    );

    // Protected division 0 / x0 must NOT simplify to 0!
    let zero_div_x0 = bin(FunctionOp::Divide, ExprNode::Constant(0.0), x0.clone());
    let exp_zdiv = explain_gp(&zero_div_x0, SimplifyMode::Algebraic, &opts_ascii);
    assert_eq!(exp_zdiv.simplified_formula, "pdiv(0, x0)");
    assert_eq!(exp_zdiv.complexity.active_features, 1);

    let x_mat = Matrix::from_rows(&[
        vec![0.0, 2.0, 3.0],
        vec![0.0005, -1.0, 4.0],
        vec![5.0, 1.0, 2.0],
    ])
    .unwrap();
    let y_const = vec![1.0, 1.0, 1.0];
    let data_exp = explain_gp_on_data(
        &zero_div_x0,
        &x_mat,
        Some(&y_const),
        Some(FitnessMetric::Builtin(FitnessKind::R2)),
        SimplifyMode::Algebraic,
        &opts_ascii,
    )
    .unwrap();
    assert_eq!(data_exp.prediction_min, 0.0);
    assert_eq!(data_exp.prediction_max, 1.0);
    // Constant y_true gives -inf R2; JSON roundtrip via opt_f64_serde must not fail.
    assert_eq!(data_exp.fitness, Some(f64::NEG_INFINITY));
    let json = data_exp.to_json_pretty().unwrap();
    let decoded: slim_gsgp::explain::GpDataExplanation = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.fitness, Some(f64::NEG_INFINITY));

    // 2. DOT escaping with special characters & right-skewed deep tree (depth 1500)
    let special_names = ["a\"b\\c\nd<e>{f}|g"];
    let special_opts = FormatOptions {
        feature_names: Some(&special_names),
        ..FormatOptions::default()
    };
    let dot_special = to_gp_dot(&x0, &special_opts);
    assert!(dot_special.contains(r#"a\"b\\c\nd\<e\>\{f\}\|g"#));
    for line in dot_special.lines() {
        assert_eq!(
            count_unescaped_quotes(line) % 2,
            0,
            "unbalanced quotes in {line}"
        );
    }

    let mut right_chain = ExprNode::Terminal(0);
    for _ in 0..1500 {
        right_chain = bin(FunctionOp::Add, ExprNode::Constant(1.0), right_chain);
    }
    let deep_tree_str = format_gp_tree(&right_chain, &opts_ascii);
    let deep_dot = to_gp_dot(&right_chain, &opts_ascii);
    let deep_exp = explain_gp(&right_chain, SimplifyMode::None, &opts_ascii);
    assert!(deep_tree_str.lines().count() > 1500);
    assert_eq!(deep_exp.complexity.depth, 1501);
    assert!(deep_dot.ends_with('}'));

    // 3. SLIM*SIG1 and SLIM+SIG1 degenerate OneTreeDelta { sigmoid: true } & effective_count
    for version in [SlimVersion::PlusSig1, SlimVersion::MulSig1] {
        let op = version.operator();
        let base = SlimBlock::Base(bin(
            FunctionOp::Add,
            bin(FunctionOp::Subtract, x0.clone(), x0.clone()),
            bin(
                FunctionOp::Add,
                bin(FunctionOp::Multiply, x1.clone(), ExprNode::Constant(0.0)),
                x2.clone(),
            ),
        ));
        let deg_nested = SlimBlock::OneTreeDelta {
            tree: bin(
                FunctionOp::Subtract,
                bin(FunctionOp::Divide, x0.clone(), ExprNode::Constant(0.0)),
                ExprNode::Constant(1.0),
            ),
            ms: 0.75,
            operator: op,
            sigmoid: true,
        };
        let non_deg_zdiv = SlimBlock::OneTreeDelta {
            tree: zero_div_x0.clone(),
            ms: 0.5,
            operator: op,
            sigmoid: true,
        };
        let ind =
            SlimIndividual::try_from_blocks(version, vec![base, deg_nested, non_deg_zdiv]).unwrap();
        let s_exp = explain_slim(&ind, &opts_ascii).unwrap();
        assert!(!s_exp.blocks[0].is_degenerate);
        assert!(
            s_exp.blocks[1].is_degenerate,
            "{version}: (x0 / 0) - 1 simplifies to 0 so SIG1 must be degenerate"
        );
        assert!(
            !s_exp.blocks[2].is_degenerate,
            "{version}: 0 / x0 does not simplify to 0 so SIG1 must stay active"
        );

        let f0 = s_exp
            .features
            .iter()
            .find(|f| f.feature_index == 0)
            .unwrap();
        let f1 = s_exp
            .features
            .iter()
            .find(|f| f.feature_index == 1)
            .unwrap();
        let f2 = s_exp
            .features
            .iter()
            .find(|f| f.feature_index == 2)
            .unwrap();
        assert_eq!(f0.effective_count, 1); // only from block 2 (0/x0), not block 0 or block 1
        assert_eq!(f1.effective_count, 0); // x1 * 0 intron
        assert_eq!(f2.effective_count, 1);

        let s_data = explain_slim_on_data(
            &ind,
            &x_mat,
            &y_const,
            &FitnessMetric::Builtin(FitnessKind::Rmse),
            true,
            &opts_ascii,
        )
        .unwrap();
        let c1 = s_data.blocks[1].contribution.as_ref().unwrap();
        assert_eq!(c1.step_output_rms.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            c1.loo_fitness_degradation.unwrap().to_bits(),
            0.0_f64.to_bits()
        );
    }
}
