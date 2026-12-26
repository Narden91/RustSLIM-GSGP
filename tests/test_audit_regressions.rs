use slim_gsgp::campaign::{
    detect_csv_has_header, load_dataset, AttemptStatus, CampaignManifest, CampaignRunnerOptions,
    EnvironmentInfo, ManifestRow, SingleRunExecutionOptions, CAMPAIGN_SCHEMA_VERSION,
};
use slim_gsgp::classification::StratifiedSplit;
use slim_gsgp::run_config::{EvolutionaryDefaults, ExperimentGridSpec, RUN_CONFIG_SCHEMA_VERSION};
use slim_gsgp::{
    execute_single_run, run_campaign, run_campaign_filtered, AlgorithmConfig, CampaignConfig,
    ExecutionConfig, ExecutionMode, FunctionOp, ImbalanceTreatment, InitializerKind, MethodKind,
    ObjectiveKind, OutputConfig, OutputProfile, PreprocessingConfig, RunFilter, SingleRunConfig,
    SlimError, TaskKind,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "slim_gsgp_audit_reg_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create audit regression temp dir");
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

// ---------------------------------------------------------------------------
// DEF-001: per_gen_finite must validate EVERY row of per_gen.csv, not only last
// ---------------------------------------------------------------------------

#[test]
fn def_001_intermediate_non_finite_per_gen_marks_run_invalid_metrics() {
    let tmp = TempDir::new("def_001");
    let data_dir = tmp.path().join("data");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&data_dir).expect("create data_dir");

    // Constant target y = 4.0 gives s_tot == 0.0 on the held-out test split, so any
    // intermediate elite whose test predictions differ from 4.0 writes `-inf` into
    // `elite_test_r2`, while an elite predicting exact 4.0 at the final generation writes `1`.
    let mut csv = String::from("x0,x1,y\n");
    for _ in 0..20 {
        csv.push_str("1.0,1.0,4.0\n");
    }
    fs::write(data_dir.join("const_target.csv"), csv).expect("write const_target.csv");

    let mut chosen = None;
    for seed in 1_u64..=30 {
        let try_out = out_dir.join(format!("seed_{seed}"));
        let cfg = SingleRunConfig {
            dataset: "const_target".into(),
            data_dir: Some(data_dir.clone()),
            output_dir: try_out.clone(),
            model_seed: Some(seed),
            pop_size: 4,
            n_iter: 4,
            elitism: true,
            n_elites: 1,
            tournament_size: 2,
            init_depth: 2,
            prob_const: 0.0,
            tree_functions: vec![FunctionOp::Add, FunctionOp::Subtract],
            tree_constants: vec![1.0],
            initializer: InitializerKind::Full,
            algorithm: AlgorithmConfig::Gp {
                max_depth: 4,
                p_xo: 0.5,
                parsimony_coefficient: 0.0,
                lexicographic_parsimony: false,
            },
            output: OutputConfig::with_profile(OutputProfile::Standard),
            ..SingleRunConfig::regression_template("const_target", &data_dir, &try_out)
        };
        let res = execute_single_run(&cfg, &SingleRunExecutionOptions::default(), None)
            .expect("execute single run");
        let per_gen_path = try_out
            .join("runs")
            .join("const_target")
            .join(&res.run_id)
            .join("per_gen.csv");
        let per_gen = fs::read_to_string(&per_gen_path).expect("read per_gen.csv");
        let lines: Vec<&str> = per_gen.lines().collect();
        let intermediate_non_finite = lines[1..lines.len() - 1]
            .iter()
            .any(|l| l.contains("-inf") || l.contains("inf") || l.contains("NaN"));
        let final_finite = lines
            .last()
            .is_some_and(|l| !l.contains("inf") && !l.contains("NaN"));
        let final_metrics_finite = match &res.metrics {
            slim_gsgp::campaign::TaskMetrics::Regression { train, test } => {
                train.rmse.is_finite()
                    && train.r2.is_finite()
                    && test.rmse.is_finite()
                    && test.r2.is_finite()
            }
            _ => false,
        };
        if intermediate_non_finite && final_finite && final_metrics_finite {
            chosen = Some((res, per_gen));
            break;
        }
    }

    let (result, per_gen_csv) = chosen.expect(
        "expected a deterministic GP run with intermediate -inf R2 and finite final generation",
    );
    assert_eq!(
        result.status,
        AttemptStatus::InvalidMetrics,
        "intermediate non-finite per_gen row must fail validation; per_gen.csv:\n{per_gen_csv}"
    );
    assert!(!result.validation.valid);
    assert!(
        result
            .validation
            .failures
            .iter()
            .any(|f| f.contains("per_gen log contains non-finite values")),
        "expected per_gen non-finite failure message, got: {:?}",
        result.validation.failures
    );
}

// ---------------------------------------------------------------------------
// DEF-002: Cross-campaign resume isolation & schema_version rejection
// ---------------------------------------------------------------------------

#[test]
fn def_002_resume_isolates_foreign_campaigns_and_rejects_incompatible_schema() {
    let tmp = TempDir::new("def_002");
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(&data_dir).expect("create data_dir");

    let mut csv = String::from("x0,x1,y\n");
    for i in 0..16usize {
        let x0 = (i as f64) * 0.4;
        let x1 = ((i % 4) as f64) - 1.5;
        let y = 2.0 * x0 - x1 + 1.0;
        csv.push_str(&format!("{x0},{x1},{y}\n"));
    }
    fs::write(data_dir.join("toy.csv"), csv).expect("write toy.csv");

    let make_cfg = |out_dir: &Path, resume: bool| CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "target_campaign".into(),
        description: String::new(),
        task: TaskKind::Regression,
        data_dir: data_dir.clone(),
        output_dir: out_dir.to_path_buf(),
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
            n_iter: 2,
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
            ..empty_grid("EXP_REG", MethodKind::Gp)
        }],
    };

    // 1. Foreign campaign_name with matching run_id and bogus hashes must be ignored on resume.
    let out_foreign_name = tmp.path().join("out_foreign_name");
    fs::create_dir_all(&out_foreign_name).expect("create out_foreign_name");
    let cfg_name = make_cfg(&out_foreign_name, true);
    let (specs, summary) = cfg_name.expand_runs().expect("expand target runs");
    let bogus_row = ManifestRow {
        dataset_sha256: "f".repeat(64),
        output_spec: None,
        run_id: specs[0].run_id.clone(),
        config_hash: "0".repeat(64),
        execution_params_hash: "0".repeat(64),
        split_hash: "0".repeat(64),
        experiments: vec!["FOREIGN_EXP".into()],
        key: specs[0].key.clone(),
        status: AttemptStatus::Completed,
        latest_attempt: 1,
        artifact_dir: "foreign_dir".into(),
        summary: None,
    };
    let foreign_name_manifest = CampaignManifest {
        schema_version: CAMPAIGN_SCHEMA_VERSION,
        campaign_name: "other_campaign".into(),
        task: TaskKind::Regression,
        created_unix_ms: 1,
        environment: EnvironmentInfo::collect(1),
        summary: summary.clone(),
        rows: vec![bogus_row.clone()],
    };
    fs::write(
        out_foreign_name.join("manifest.json"),
        serde_json::to_string_pretty(&foreign_name_manifest).expect("serialize foreign manifest"),
    )
    .expect("write foreign manifest.json");

    let report_a = run_campaign(&cfg_name).expect("run_campaign ignores foreign campaign_name");
    assert_eq!(report_a.configuration_mismatch, 0);
    assert_eq!(report_a.skipped_existing, 0);
    assert_eq!(report_a.completed, 1);
    let saved_a: CampaignManifest =
        serde_json::from_str(&fs::read_to_string(&report_a.manifest_path).unwrap()).unwrap();
    assert_eq!(saved_a.campaign_name, "target_campaign");
    assert_eq!(saved_a.rows.len(), 1);
    assert_ne!(saved_a.rows[0].config_hash, "0".repeat(64));

    // 2. Matching campaign_name but mismatched task must also be ignored on resume.
    let out_foreign_task = tmp.path().join("out_foreign_task");
    fs::create_dir_all(&out_foreign_task).expect("create out_foreign_task");
    let cfg_task = make_cfg(&out_foreign_task, true);
    let foreign_task_manifest = CampaignManifest {
        schema_version: CAMPAIGN_SCHEMA_VERSION,
        campaign_name: "target_campaign".into(),
        task: TaskKind::BinaryClassification,
        created_unix_ms: 1,
        environment: EnvironmentInfo::collect(1),
        summary: summary.clone(),
        rows: vec![bogus_row],
    };
    fs::write(
        out_foreign_task.join("manifest.json"),
        serde_json::to_string_pretty(&foreign_task_manifest)
            .expect("serialize foreign task manifest"),
    )
    .expect("write foreign task manifest.json");

    let report_b = run_campaign(&cfg_task).expect("run_campaign ignores foreign task");
    assert_eq!(report_b.configuration_mismatch, 0);
    assert_eq!(report_b.skipped_existing, 0);
    assert_eq!(report_b.completed, 1);
    let saved_b: CampaignManifest =
        serde_json::from_str(&fs::read_to_string(&report_b.manifest_path).unwrap()).unwrap();
    assert_eq!(saved_b.task, TaskKind::Regression);

    // 3. Matching campaign_name + task with incompatible schema_version must return InvalidConfig.
    let out_bad_schema = tmp.path().join("out_bad_schema");
    fs::create_dir_all(&out_bad_schema).expect("create out_bad_schema");
    let bad_schema_manifest = CampaignManifest {
        schema_version: CAMPAIGN_SCHEMA_VERSION + 998,
        campaign_name: "target_campaign".into(),
        task: TaskKind::Regression,
        created_unix_ms: 1,
        environment: EnvironmentInfo::collect(1),
        summary,
        rows: Vec::new(),
    };
    fs::write(
        out_bad_schema.join("manifest.json"),
        serde_json::to_string_pretty(&bad_schema_manifest).expect("serialize bad schema manifest"),
    )
    .expect("write bad schema manifest.json");

    let err_resume = run_campaign(&make_cfg(&out_bad_schema, true)).unwrap_err();
    assert!(
        matches!(err_resume, SlimError::InvalidConfig(_)),
        "expected SlimError::InvalidConfig, got: {err_resume:?}"
    );

    let slice_filter = RunFilter {
        experiments: vec!["EXP_REG".into()],
        ..RunFilter::default()
    };
    let err_slice = run_campaign_filtered(
        &make_cfg(&out_bad_schema, false),
        &slice_filter,
        &CampaignRunnerOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(err_slice, SlimError::InvalidConfig(_)),
        "expected SlimError::InvalidConfig on filtered slice, got: {err_slice:?}"
    );
}

// ---------------------------------------------------------------------------
// DEF-003: Filtered campaign slices preserve canonical stratified split hashes
// ---------------------------------------------------------------------------

#[test]
fn def_003_filtered_slice_matches_unfiltered_split_hash_when_minority_encoding_differs() {
    let tmp = TempDir::new("def_003");
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(&data_dir).expect("create data_dir");

    // Minority class is `0` (6 samples with label 0, 14 samples with label 1), so
    // `encode_minority_as_one = true` flips labels while `false` preserves them.
    let mut csv = String::from("f0,f1,target\n");
    for i in 0..20usize {
        let f0 = (i as f64) * 0.25;
        let f1 = ((i % 5) as f64) - 2.0;
        let y = usize::from(i >= 6);
        csv.push_str(&format!("{f0},{f1},{y}\n"));
    }
    fs::write(data_dir.join("bin_minor0.csv"), csv).expect("write bin_minor0.csv");

    let make_cfg = |out_dir: &Path| CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "split_slice_equiv".into(),
        description: String::new(),
        task: TaskKind::BinaryClassification,
        data_dir: data_dir.clone(),
        output_dir: out_dir.to_path_buf(),
        splits_dir: None,
        split_strategy: None,
        preprocessing: PreprocessingConfig {
            scale_features: false,
            scale_targets: false,
            encode_minority_as_one: true,
            imbalance_treatment: ImbalanceTreatment::None,
            smote_k_neighbors: 5,
        },
        execution: ExecutionConfig {
            mode: ExecutionMode::Threads,
            workers: 1,
            worker_timeout_secs: None,
            resume: false,
            max_retries: 0,
            enforce_single_thread_workers: true,
        },
        defaults: EvolutionaryDefaults {
            pop_size: 4,
            n_iter: 2,
            tournament_size: 2,
            ..EvolutionaryDefaults::default()
        },
        output: OutputConfig::with_profile(OutputProfile::Minimal),
        experiments: vec![
            ExperimentGridSpec {
                datasets: vec!["bin_minor0".into()],
                objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
                sigmas: vec![1.0],
                max_depths: vec![Some(4)],
                init_depths: vec![2],
                split_seeds: vec![42],
                ..empty_grid("EXP_A_FLIP", MethodKind::Gp)
            },
            ExperimentGridSpec {
                datasets: vec!["bin_minor0".into()],
                objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
                sigmas: vec![1.0],
                max_depths: vec![Some(5)],
                init_depths: vec![2],
                split_seeds: vec![42],
                preprocessing_override: Some(PreprocessingConfig {
                    scale_features: false,
                    scale_targets: false,
                    encode_minority_as_one: false,
                    imbalance_treatment: ImbalanceTreatment::None,
                    smote_k_neighbors: 5,
                }),
                ..empty_grid("EXP_B_NOFLIP", MethodKind::Gp)
            },
        ],
    };

    let out_slice = tmp.path().join("out_slice");
    let slice_filter = RunFilter {
        experiments: vec!["EXP_B_NOFLIP".into()],
        ..RunFilter::default()
    };
    let slice_report = run_campaign_filtered(
        &make_cfg(&out_slice),
        &slice_filter,
        &CampaignRunnerOptions::default(),
    )
    .expect("run filtered slice");
    assert_eq!(slice_report.completed, 1);

    let out_full = tmp.path().join("out_full");
    let full_report = run_campaign(&make_cfg(&out_full)).expect("run full campaign");
    assert_eq!(full_report.completed, 2);

    let slice_split =
        StratifiedSplit::load_from_file(&out_slice.join("splits").join("bin_minor0_seed42.json"))
            .expect("load slice split");
    let full_split =
        StratifiedSplit::load_from_file(&out_full.join("splits").join("bin_minor0_seed42.json"))
            .expect("load full split");
    assert_eq!(slice_split.split_hash, full_split.split_hash);
    assert_eq!(slice_split, full_split);
}

// ---------------------------------------------------------------------------
// DEF-004: CSV and whitespace header detection on non-finite float names
// ---------------------------------------------------------------------------

#[test]
fn def_004_header_detection_and_load_dataset_treat_non_finite_float_names_as_headers() {
    let tmp = TempDir::new("def_004");
    let csv_path = tmp.path().join("nan_inf.csv");
    let ws_path = tmp.path().join("nan_inf_ws.txt");
    let mixed_path = tmp.path().join("mixed.csv");

    fs::write(&csv_path, "nan,inf\n1.0,2.0\n3.0,4.0\n").expect("write nan_inf.csv");
    fs::write(&ws_path, "nan inf\n1.0 2.0\n3.0 4.0\n").expect("write nan_inf_ws.txt");
    fs::write(&mixed_path, "NaN,-inf,1.0\n0.5,1.5,2.5\n").expect("write mixed.csv");

    assert!(detect_csv_has_header(&csv_path).expect("detect csv header"));
    assert!(detect_csv_has_header(&ws_path).expect("detect ws header"));
    assert!(detect_csv_has_header(&mixed_path).expect("detect mixed header"));

    let ds_csv = load_dataset(&csv_path).expect("load nan_inf.csv");
    assert_eq!(ds_csv.x.n_rows(), 2);
    assert_eq!(ds_csv.x.n_cols(), 1);
    assert_eq!(ds_csv.y, vec![2.0, 4.0]);

    let ds_ws = load_dataset(&ws_path).expect("load nan_inf_ws.txt");
    assert_eq!(ds_ws.x.n_rows(), 2);
    assert_eq!(ds_ws.x.n_cols(), 1);
    assert_eq!(ds_ws.y, vec![2.0, 4.0]);

    let ds_mixed = load_dataset(&mixed_path).expect("load mixed.csv");
    assert_eq!(ds_mixed.x.n_rows(), 1);
    assert_eq!(ds_mixed.x.n_cols(), 2);
    assert_eq!(ds_mixed.y, vec![2.5]);
}

// ---------------------------------------------------------------------------
// DEF-005: Numbered single-run index.csv output formatting via public API
// ---------------------------------------------------------------------------

#[test]
fn def_005_numbered_single_run_writes_well_formed_index_csv() {
    let tmp = TempDir::new("def_005");
    let data_dir = tmp.path().join("data");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&data_dir).expect("create data_dir");

    // Regression dataset with exact linear target y = 2.0 * x0.
    let mut reg_csv = String::from("x0,y\n");
    for i in 1..=20usize {
        let x0 = i as f64;
        reg_csv.push_str(&format!("{x0},{}\n", 2.0 * x0));
    }
    fs::write(data_dir.join("exact_lin.csv"), reg_csv).expect("write exact_lin.csv");

    let mut reg_cfg = SingleRunConfig::regression_template("exact_lin", &data_dir, &out_dir);
    reg_cfg.pop_size = 8;
    reg_cfg.n_iter = 4;
    reg_cfg.model_seed = Some(7);
    reg_cfg.output = OutputConfig {
        numbered_runs: Some(true),
        write_summary_csv: Some(true),
        ..OutputConfig::with_profile(OutputProfile::Minimal)
    };
    reg_cfg.output.save_result_json = Some(true);

    let reg_res = execute_single_run(&reg_cfg, &SingleRunExecutionOptions::default(), None)
        .expect("execute numbered regression single run");
    assert_eq!(reg_res.status, AttemptStatus::Completed);
    let reg_index_path = out_dir
        .join("exact_lin")
        .join("slim")
        .join("plus_sig2")
        .join("index.csv");
    let reg_index = fs::read_to_string(&reg_index_path).expect("read regression index.csv");
    let reg_lines: Vec<&str> = reg_index.lines().collect();
    assert_eq!(reg_lines.len(), 2);
    assert_eq!(
        reg_lines[0],
        "folder,task,variant,objective,split_seed,model_seed,status,test_rmse,test_balanced_accuracy,nodes,run_id"
    );
    let reg_cols: Vec<&str> = reg_lines[1].split(',').collect();
    assert_eq!(reg_cols.len(), 11);
    assert_eq!(reg_cols[0], "run_001_42");
    assert_eq!(reg_cols[1], "regression");
    assert_eq!(reg_cols[6], "COMPLETED");
    assert_ne!(reg_cols[7], "-0");
    assert!(reg_cols[7].parse::<f64>().unwrap().is_finite());
    assert!(reg_cols[8].is_empty());
    assert_eq!(reg_cols[10], reg_res.run_id);

    // Binary classification numbered run populates test_balanced_accuracy (col 8) and leaves test_rmse (col 7) empty.
    let mut cls_csv = String::from("f0,f1,target\n");
    for i in 0..20usize {
        let label = usize::from(i >= 10);
        let f0 = if label == 1 { 2.0 } else { -2.0 } + (i as f64) * 0.01;
        let f1 = if label == 1 { 1.0 } else { -1.0 };
        cls_csv.push_str(&format!("{f0},{f1},{label}\n"));
    }
    fs::write(data_dir.join("sep_bin.csv"), cls_csv).expect("write sep_bin.csv");

    let mut cls_cfg = SingleRunConfig::classification_template("sep_bin", &data_dir, &out_dir);
    cls_cfg.pop_size = 8;
    cls_cfg.n_iter = 4;
    cls_cfg.model_seed = Some(7);
    cls_cfg.output = OutputConfig {
        numbered_runs: Some(true),
        write_summary_csv: Some(true),
        ..OutputConfig::with_profile(OutputProfile::Minimal)
    };
    cls_cfg.output.save_result_json = Some(true);

    let cls_res = execute_single_run(&cls_cfg, &SingleRunExecutionOptions::default(), None)
        .expect("execute numbered classification single run");
    assert_eq!(cls_res.status, AttemptStatus::Completed);
    let cls_index_path = out_dir
        .join("sep_bin")
        .join("slim")
        .join("plus_sig2")
        .join("index.csv");
    let cls_index = fs::read_to_string(&cls_index_path).expect("read classification index.csv");
    let cls_lines: Vec<&str> = cls_index.lines().collect();
    assert_eq!(cls_lines.len(), 2);
    let cls_cols: Vec<&str> = cls_lines[1].split(',').collect();
    assert_eq!(cls_cols.len(), 11);
    assert_eq!(cls_cols[0], "run_001_42");
    assert_eq!(cls_cols[1], "binary_classification");
    assert_eq!(cls_cols[6], "COMPLETED");
    assert!(cls_cols[7].is_empty());
    assert_ne!(cls_cols[8], "-0");
    assert!(cls_cols[8].parse::<f64>().unwrap().is_finite());
    assert_eq!(cls_cols[10], cls_res.run_id);
}

// ---------------------------------------------------------------------------
// DEF-006: CLI subprocess rejects both --flag="" and --flag "" consistently
// ---------------------------------------------------------------------------

#[test]
fn def_006_cli_rejects_empty_two_token_and_inline_flag_values() {
    let bin = slim_campaign_bin();
    let cases: &[&[&str]] = &[
        &["run", "--config="],
        &["run", "--config", ""],
        &["inspect-config", "--config="],
        &["inspect-config", "--config", ""],
        &["run-single", "--config="],
        &["run-single", "--config", ""],
        &["inspect-config", "--experiment="],
        &["inspect-config", "--experiment", ""],
        &["run", "--experiment="],
        &["run", "--experiment", ""],
        &["init-config", "--dataset="],
        &["init-config", "--dataset", ""],
        &["inspect-config", "--dataset="],
        &["inspect-config", "--dataset", ""],
        &["run", "--dataset="],
        &["run", "--dataset", ""],
    ];

    for args in cases {
        let output = Command::new(&bin)
            .args(*args)
            .output()
            .expect("spawn slim_campaign");
        assert!(
            !output.status.success(),
            "expected non-zero exit for args {args:?}, got success"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("requires a non-empty value"),
            "expected 'requires a non-empty value' in stderr for {args:?}, got: {stderr}"
        );
    }
}
