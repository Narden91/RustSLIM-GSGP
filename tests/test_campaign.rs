use slim_gsgp::campaign::{
    load_campaign_status, load_dataset, prepare_or_load_split, run_campaign_with_options,
    run_from_config_file_with_options, run_from_config_str, run_from_config_str_with_options,
    summarize_campaign, AttemptRecord, AttemptStatus, CampaignAnalysis, CampaignManifest,
    CampaignRunnerOptions, ExperimentRunMap, SummaryMetricsRow, SummaryTaskMetrics,
};
use slim_gsgp::classification::{sha256_hex, StratifiedSplit};
use slim_gsgp::run_config::{EvolutionaryDefaults, ExperimentGridSpec, RUN_CONFIG_SCHEMA_VERSION};
use slim_gsgp::{
    execute_single_run, run_campaign, AlgorithmConfig, CampaignConfig, ConfigRunOutput,
    EarlyStoppingConfig, ExecutionConfig, ExecutionMode, ImbalanceTreatment, MethodKind,
    ObjectiveKind, OutputConfig, OutputProfile, PreprocessingConfig, RunResult, SingleRunConfig,
    SlimError, SlimVersion, SplitStrategy, StopReason, TaskKind,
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
            "slim_gsgp_test_campaign_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create integration test temp dir");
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

fn worker_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_slim_campaign"))
}

/// Writes two deterministic synthetic binary classification CSVs into `data_dir`:
/// - `ds_header.csv`: has header, 40 rows, 3 features, class `1` is minority (10 pos / 30 neg).
/// - `ds_noheader.csv`: no header, 40 rows, 3 features, class `0` is minority (10 neg / 30 pos,
///   triggering `MinorityEncoding.flipped == true` when `encode_minority_as_one == true`).
fn write_synthetic_classification_datasets(data_dir: &Path) {
    fs::create_dir_all(data_dir).expect("create data_dir");

    let mut with_hdr = String::from("f0,f1,f2,target\n");
    let mut no_hdr = String::new();
    for i in 0..40usize {
        let is_minority = i < 10;
        let t = (i as f64) * 0.17;
        let shift = if is_minority { 1.8 } else { -1.2 };
        let f0 = shift + (t * 1.3).sin() * 0.4;
        let f1 = shift * 0.6 + (t * 0.7).cos() * 0.5;
        let f2 = ((i % 7) as f64 - 3.0) * 0.35;

        let y_minor_is_one = if is_minority { 1 } else { 0 };
        let y_major_is_one = if is_minority { 0 } else { 1 };

        with_hdr.push_str(&format!("{f0:.6},{f1:.6},{f2:.6},{y_minor_is_one}\n"));
        no_hdr.push_str(&format!("{f0:.6},{f1:.6},{f2:.6},{y_major_is_one}\n"));
    }

    fs::write(data_dir.join("ds_header.csv"), with_hdr).expect("write ds_header.csv");
    fs::write(data_dir.join("ds_noheader.csv"), no_hdr).expect("write ds_noheader.csv");
}

/// Writes two deterministic synthetic continuous regression CSVs into `data_dir`:
/// - `reg_header.csv`: has header, 40 rows, 3 features, continuous `y = 2.5*f0 - 1.2*f1 + 0.5*f2 + 3.0`.
/// - `reg_noheader.csv`: no header, 40 rows, 3 features, continuous nonlinear target.
fn write_synthetic_regression_datasets(data_dir: &Path) {
    fs::create_dir_all(data_dir).expect("create data_dir");

    let mut with_hdr = String::from("x0,x1,x2,y\n");
    let mut no_hdr = String::new();
    for i in 0..40usize {
        let t = (i as f64) * 0.21;
        let f0 = (t * 1.1).sin() * 2.5 + (i as f64) * 0.05;
        let f1 = (t * 0.7).cos() * 1.8 - 0.5;
        let f2 = ((i % 9) as f64 - 4.0) * 0.4;
        let y_lin = 2.5 * f0 - 1.2 * f1 + 0.5 * f2 + 3.0;
        let y_nonlin = 0.8 * f0 * f1 + 1.5 * f2 - 2.25;

        with_hdr.push_str(&format!("{f0:.6},{f1:.6},{f2:.6},{y_lin:.6}\n"));
        no_hdr.push_str(&format!("{f0:.6},{f1:.6},{f2:.6},{y_nonlin:.6}\n"));
    }

    fs::write(data_dir.join("reg_header.csv"), with_hdr).expect("write reg_header.csv");
    fs::write(data_dir.join("reg_noheader.csv"), no_hdr).expect("write reg_noheader.csv");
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

fn build_regression_campaign(
    data_dir: &Path,
    out_dir: &Path,
    mode: ExecutionMode,
    output: OutputConfig,
) -> CampaignConfig {
    let defaults = EvolutionaryDefaults {
        pop_size: 12,
        n_iter: 5,
        tournament_size: 3,
        ..EvolutionaryDefaults::default()
    };

    CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "test_regression_multi".to_string(),
        description: "Regression sweep across SLIM+SIG2, GSGP (recon on/off), and GP (R2)"
            .to_string(),
        task: TaskKind::Regression,
        data_dir: data_dir.to_path_buf(),
        output_dir: out_dir.to_path_buf(),
        splits_dir: None,
        split_strategy: None,
        preprocessing: PreprocessingConfig::default(),
        execution: ExecutionConfig {
            mode,
            workers: 2,
            worker_timeout_secs: (mode == ExecutionMode::Multiprocess).then_some(60),
            resume: true,
            max_retries: 0,
            enforce_single_thread_workers: true,
        },
        defaults,
        output,
        experiments: vec![
            ExperimentGridSpec {
                datasets: vec!["reg_header".into(), "reg_noheader".into()],
                slim_variants: vec![SlimVersion::PlusSig2],
                objectives: vec![ObjectiveKind::Rmse],
                split_seeds: vec![42],
                ..empty_grid("REG_SLIM", MethodKind::Slim)
            },
            ExperimentGridSpec {
                datasets: vec!["reg_header".into()],
                objectives: vec![ObjectiveKind::Rmse],
                init_depths: vec![4],
                split_seeds: vec![42],
                reconstruct_override: Some(true),
                ..empty_grid("REG_GSGP_RECON", MethodKind::Gsgp)
            },
            ExperimentGridSpec {
                datasets: vec!["reg_noheader".into()],
                objectives: vec![ObjectiveKind::Rmse],
                init_depths: vec![4],
                split_seeds: vec![42],
                reconstruct_override: Some(false),
                preprocessing_override: Some(PreprocessingConfig {
                    scale_features: true,
                    ..PreprocessingConfig::default()
                }),
                ..empty_grid("REG_GSGP_NORECON_SCALED", MethodKind::Gsgp)
            },
            ExperimentGridSpec {
                datasets: vec!["reg_header".into()],
                objectives: vec![ObjectiveKind::R2],
                max_depths: vec![Some(6)],
                init_depths: vec![4],
                split_seeds: vec![42],
                ..empty_grid("REG_GP_R2", MethodKind::Gp)
            },
        ],
    }
}

fn build_classification_campaign(
    data_dir: &Path,
    out_dir: &Path,
    mode: ExecutionMode,
    output: OutputConfig,
) -> CampaignConfig {
    let defaults = EvolutionaryDefaults {
        pop_size: 12,
        n_iter: 5,
        tournament_size: 3,
        allow_shallow_max_depth: true,
        ..EvolutionaryDefaults::default()
    };

    CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "test_classification_multi".to_string(),
        description:
            "Classification sweep covering SLIM shallow/deep/SMOTE/no-flip, GSGP recon on/off, GP"
                .to_string(),
        task: TaskKind::BinaryClassification,
        data_dir: data_dir.to_path_buf(),
        output_dir: out_dir.to_path_buf(),
        splits_dir: None,
        split_strategy: None,
        preprocessing: PreprocessingConfig::classification_default(),
        execution: ExecutionConfig {
            mode,
            workers: 2,
            worker_timeout_secs: (mode == ExecutionMode::Multiprocess).then_some(60),
            resume: true,
            max_retries: 0,
            enforce_single_thread_workers: true,
        },
        defaults,
        output,
        experiments: vec![
            ExperimentGridSpec {
                datasets: vec!["ds_header".into(), "ds_noheader".into()],
                slim_variants: vec![SlimVersion::PlusSig2],
                objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
                imbalance_treatments: vec![ImbalanceTreatment::None],
                sigmas: vec![1.0],
                max_depths: vec![Some(10), Some(2)],
                init_depths: vec![6],
                clamp_init_depth_to_max: true,
                p_inflates: vec![0.7],
                ms_uppers: vec![1.0],
                split_seeds: vec![42],
                ..empty_grid("CLS_SLIM_DEPTHS", MethodKind::Slim)
            },
            ExperimentGridSpec {
                datasets: vec!["ds_header".into()],
                slim_variants: vec![SlimVersion::PlusSig2],
                objectives: vec![ObjectiveKind::SigmoidRmse],
                imbalance_treatments: vec![ImbalanceTreatment::Smote],
                sigmas: vec![1.0],
                max_depths: vec![Some(10)],
                init_depths: vec![6],
                p_inflates: vec![0.7],
                ms_uppers: vec![1.0],
                split_seeds: vec![42],
                ..empty_grid("CLS_SLIM_SMOTE", MethodKind::Slim)
            },
            ExperimentGridSpec {
                datasets: vec!["ds_header".into()],
                objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
                sigmas: vec![1.0],
                init_depths: vec![4],
                split_seeds: vec![42],
                reconstruct_override: Some(true),
                ..empty_grid("CLS_GSGP_RECON", MethodKind::Gsgp)
            },
            ExperimentGridSpec {
                datasets: vec!["ds_noheader".into()],
                objectives: vec![ObjectiveKind::SigmoidRmse],
                sigmas: vec![1.0],
                init_depths: vec![4],
                split_seeds: vec![42],
                reconstruct_override: Some(false),
                preprocessing_override: Some(PreprocessingConfig {
                    scale_features: true,
                    scale_targets: false,
                    encode_minority_as_one: false,
                    imbalance_treatment: ImbalanceTreatment::None,
                    smote_k_neighbors: 5,
                    ..PreprocessingConfig::default()
                }),
                ..empty_grid("CLS_GSGP_NORECON_NOFLIP", MethodKind::Gsgp)
            },
            ExperimentGridSpec {
                datasets: vec!["ds_header".into()],
                objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
                sigmas: vec![1.0],
                max_depths: vec![Some(6)],
                init_depths: vec![4],
                split_seeds: vec![42],
                ..empty_grid("CLS_GP", MethodKind::Gp)
            },
        ],
    }
}

fn read_attempt_records(path: &Path) -> Vec<AttemptRecord> {
    let text = fs::read_to_string(path).expect("read attempts.jsonl");
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<AttemptRecord>(l).expect("parse AttemptRecord"))
        .collect()
}

fn strip_timing_col_from_per_gen(csv: &str) -> Vec<String> {
    csv.lines()
        .map(|line| match line.rsplit_once(',') {
            Some((prefix, _)) => prefix.to_string(),
            None => line.to_string(),
        })
        .collect()
}

#[test]
fn regression_multiprocess_end_to_end_all_methods_sharded_and_compact() {
    let tmp = TempDir::new("reg_mp_e2e");
    let data_dir = tmp.path().join("data");
    let out_dir = tmp.path().join("out");
    write_synthetic_regression_datasets(&data_dir);

    let cfg = build_regression_campaign(
        &data_dir,
        &out_dir,
        ExecutionMode::Multiprocess,
        OutputConfig::with_profile(OutputProfile::Full),
    );
    let opts = CampaignRunnerOptions {
        worker_binary: Some(worker_bin()),
    };

    let report = run_campaign_with_options(&cfg, &opts).expect("regression multiprocess campaign");
    let attempts_debug = read_attempt_records(&report.attempts_path);
    // 2 (SLIM) + 1 (GSGP recon) + 1 (GSGP no-recon scaled) + 1 (GP R2) = 5 unique runs.
    assert_eq!(report.total_runs, 5);
    assert_eq!(
        report.completed, 5,
        "report={report:?}, attempts={attempts_debug:?}"
    );
    assert_eq!(report.skipped_existing, 0);
    assert_eq!(report.failed, 0);
    assert_eq!(report.invalid_metrics, 0);
    assert_eq!(report.configuration_mismatch, 0);
    assert_eq!(report.timed_out, 0);

    // Random split files must exist under splits/{dataset}_random_seed42.json.
    for ds in ["reg_header", "reg_noheader"] {
        let split_path = out_dir
            .join("splits")
            .join(format!("{ds}_random_seed42.json"));
        let split = StratifiedSplit::load_from_file(&split_path).expect("load random split");
        assert_eq!(split.dataset, ds);
        assert_eq!(split.split_seed, 42);
        assert_eq!(split.n_samples, 40);
        assert_eq!(split.test_indices.len(), 12);
    }

    // Flat regression results.csv must exist with 21 columns and 5 completed rows.
    let results_csv = report
        .results_csv_path
        .as_ref()
        .expect("results_csv_path present");
    let csv_text = fs::read_to_string(results_csv).expect("read results.csv");
    let csv_lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(csv_lines.len(), 6);
    assert_eq!(
        csv_lines[0],
        "run_id,experiments,dataset,method,variant,objective,max_depth,init_depth,p_inflate,\
         ms_upper,split_seed,model_seed,status,train_rmse,test_rmse,test_mae,test_r2,\
         nodes_count,depth,train_secs,total_secs"
    );
    for line in &csv_lines[1..] {
        let cols: Vec<&str> = line.split(',').collect();
        assert_eq!(cols.len(), 21);
        assert_eq!(cols[12], "COMPLETED");
        assert!(cols[13].parse::<f64>().unwrap().is_finite());
        assert!(cols[14].parse::<f64>().unwrap().is_finite());
        assert!(cols[15].parse::<f64>().unwrap().is_finite());
        assert!(cols[16].parse::<f64>().unwrap().is_finite());
    }

    let manifest: CampaignManifest =
        serde_json::from_str(&fs::read_to_string(&report.manifest_path).unwrap()).unwrap();
    assert_eq!(manifest.task, TaskKind::Regression);
    assert_eq!(manifest.rows.len(), 5);

    let mut saw_gp_r2 = false;
    let mut saw_gsgp_recon = false;
    let mut saw_gsgp_norecon = false;

    for row in &manifest.rows {
        // Default shard_by_dataset = true -> runs/{dataset}/{run_id}.
        assert_eq!(
            row.artifact_dir,
            format!("runs/{}/{}", row.key.dataset, row.run_id)
        );
        let run_dir = out_dir.join(&row.artifact_dir);
        let result_raw = fs::read_to_string(run_dir.join("result.json")).unwrap();
        // Default compact_json = true -> single-line compact JSON.
        assert!(!result_raw.contains('\n'));
        let result: RunResult = serde_json::from_str(&result_raw).unwrap();

        assert_eq!(result.task, TaskKind::Regression);
        assert_eq!(result.status, AttemptStatus::Completed);
        assert!(result.validation.valid, "{:?}", result.validation.failures);
        assert!(result.minority_encoding.is_none());
        let (train_m, test_m) = result
            .metrics
            .as_regression()
            .expect("regression metrics variant");
        assert!(train_m.rmse.is_finite() && test_m.rmse.is_finite() && test_m.r2.is_finite());

        // Regression per_gen.csv header + 6 rows (gens 0..=5).
        let per_gen = fs::read_to_string(run_dir.join("per_gen.csv")).unwrap();
        let pg_lines: Vec<&str> = per_gen.lines().collect();
        assert_eq!(pg_lines.len(), 7);
        assert_eq!(
            pg_lines[0],
            "generation,elite_train_objective,elite_test_rmse,elite_test_r2,\
             elite_nodes,elite_depth,mean_pop_nodes,elapsed_secs"
        );

        // Regression predictions.csv header + 12 test rows (3 columns).
        let preds = fs::read_to_string(run_dir.join("predictions.csv")).unwrap();
        let pred_lines: Vec<&str> = preds.lines().collect();
        assert_eq!(pred_lines.len(), 13);
        assert_eq!(pred_lines[0], "sample_id,y_true,y_pred");
        for line in &pred_lines[1..] {
            let cols: Vec<&str> = line.split(',').collect();
            assert_eq!(cols.len(), 3);
            let _id: usize = cols[0].parse().unwrap();
            assert!(cols[1].parse::<f64>().unwrap().is_finite());
            assert!(cols[2].parse::<f64>().unwrap().is_finite());
        }

        // Compact model.json & bit-exact reload check.
        let model_file = run_dir.join("model.json");
        if result.model_summary.reconstruct {
            let model_raw = fs::read_to_string(&model_file).unwrap();
            assert!(!model_raw.contains('\n'), "model.json should be compact");
            assert_eq!(result.model_summary.reloaded_match, Some(true));
            if result.key.method == MethodKind::Gsgp {
                saw_gsgp_recon = true;
            }
            if result.key.method == MethodKind::Gp {
                assert_eq!(result.key.objective, ObjectiveKind::R2);
                saw_gp_r2 = true;
            }
        } else {
            assert!(!model_file.exists());
            assert_eq!(result.model_summary.reloaded_match, None);
            saw_gsgp_norecon = true;
        }
    }

    assert!(saw_gp_r2);
    assert!(saw_gsgp_recon);
    assert!(saw_gsgp_norecon);
}

#[test]
fn classification_multiprocess_end_to_end_all_methods_and_artifacts() {
    let tmp = TempDir::new("cls_mp_e2e");
    let data_dir = tmp.path().join("data");
    let out_dir = tmp.path().join("out");
    write_synthetic_classification_datasets(&data_dir);

    let cfg = build_classification_campaign(
        &data_dir,
        &out_dir,
        ExecutionMode::Multiprocess,
        OutputConfig::with_profile(OutputProfile::Full),
    );
    let opts = CampaignRunnerOptions {
        worker_binary: Some(worker_bin()),
    };

    let report = run_campaign_with_options(&cfg, &opts).expect("classification campaign succeeds");
    // 4 (SLIM depths) + 1 (SLIM SMOTE) + 1 (GSGP recon) + 1 (GSGP no-recon/no-flip) + 1 (GP) = 8.
    assert_eq!(report.total_runs, 8);
    assert_eq!(report.completed, 8);
    assert_eq!(report.skipped_existing, 0);
    assert_eq!(report.failed, 0);
    assert_eq!(report.invalid_metrics, 0);
    assert_eq!(report.configuration_mismatch, 0);
    assert_eq!(report.timed_out, 0);

    assert!(out_dir.join("campaign_config.json").is_file());
    let manifest: CampaignManifest =
        serde_json::from_str(&fs::read_to_string(&report.manifest_path).unwrap()).unwrap();
    assert_eq!(manifest.task, TaskKind::BinaryClassification);
    assert_eq!(manifest.rows.len(), 8);
    assert!(manifest
        .rows
        .iter()
        .all(|r| r.status == AttemptStatus::Completed && r.latest_attempt == 1));

    let exp_map: ExperimentRunMap =
        serde_json::from_str(&fs::read_to_string(&report.experiment_map_path).unwrap()).unwrap();
    assert_eq!(exp_map.experiments.len(), 5);
    assert_eq!(exp_map.experiments["CLS_SLIM_DEPTHS"].len(), 4);

    // Classification results.csv has 32 columns and 8 completed rows.
    let results_csv = report
        .results_csv_path
        .as_ref()
        .expect("results.csv written");
    let csv_text = fs::read_to_string(results_csv).unwrap();
    let csv_lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(csv_lines.len(), 9);
    assert_eq!(
        csv_lines[0],
        "run_id,experiments,dataset,method,variant,objective,imbalance,sigma,max_depth,init_depth,\
         p_inflate,ms_upper,split_seed,model_seed,status,train_balanced_accuracy,\
         test_balanced_accuracy,test_accuracy,test_roc_auc,test_average_precision,test_f1,\
         test_mcc,test_ordinary_rmse,test_balanced_rmse,test_log_loss,test_brier_score,\
         single_class,train_saturation_share,nodes_count,depth,train_secs,total_secs"
    );
    for line in &csv_lines[1..] {
        let cols: Vec<&str> = line.split(',').collect();
        assert_eq!(cols.len(), 32);
        assert_eq!(cols[14], "COMPLETED");
        assert!(cols[16].parse::<f64>().unwrap().is_finite());
        assert!(cols[18].parse::<f64>().unwrap().is_finite());
    }

    let attempts = read_attempt_records(&report.attempts_path);
    assert_eq!(attempts.len(), 8);
    for att in &attempts {
        assert_eq!(att.status, AttemptStatus::Completed);
        assert!(att.worker_id.starts_with("mp-worker-"));
        assert!(att.pid.is_some());
        assert_eq!(att.last_completed_generation, Some(5));
        assert!(att.failure_reason.is_none());
        assert!(att.summary.is_some());
    }

    for ds in ["ds_header", "ds_noheader"] {
        let split_path = out_dir.join("splits").join(format!("{ds}_seed42.json"));
        let split = StratifiedSplit::load_from_file(&split_path).expect("load split file");
        assert_eq!(split.dataset, ds);
        assert_eq!(split.split_seed, 42);
        assert_eq!(split.n_samples, 40);
    }

    let mut saw_gsgp_recon = false;
    let mut saw_gsgp_norecon_noflip = false;
    let mut saw_slim_smote = false;
    let mut saw_slim_depth2 = false;
    let mut saw_gp = false;

    for row in &manifest.rows {
        let run_dir = out_dir.join(&row.artifact_dir);
        let result: RunResult =
            serde_json::from_str(&fs::read_to_string(run_dir.join("result.json")).unwrap())
                .unwrap();
        assert_eq!(result.task, TaskKind::BinaryClassification);
        assert_eq!(result.status, AttemptStatus::Completed);
        assert!(result.validation.valid, "{:?}", result.validation.failures);
        assert_eq!(result.config_hash, row.config_hash);
        assert_eq!(result.split_hash, row.split_hash);

        let encoding = result
            .minority_encoding
            .as_ref()
            .expect("minority_encoding present");
        let (_, _, test_metrics, _) = result
            .metrics
            .as_binary_classification()
            .expect("classification metrics");

        // Verify per_gen.csv classification header & 6 rows (gens 0..=5).
        let per_gen_text = fs::read_to_string(run_dir.join("per_gen.csv")).unwrap();
        let per_gen_lines: Vec<&str> = per_gen_text.lines().collect();
        assert_eq!(per_gen_lines.len(), 7);
        assert_eq!(
            per_gen_lines[0],
            "generation,elite_train_objective,elite_test_ordinary_rmse,elite_test_balanced_rmse,\
             elite_nodes,elite_depth,mean_pop_nodes,elapsed_secs"
        );
        for (idx, line) in per_gen_lines.iter().skip(1).enumerate() {
            let gen_str = line.split(',').next().unwrap();
            assert_eq!(gen_str, idx.to_string());
        }

        // Verify lightweight 4-column predictions.csv with clean integer y_true (0 or 1).
        let pred_text = fs::read_to_string(run_dir.join("predictions.csv")).unwrap();
        let pred_lines: Vec<&str> = pred_text.lines().collect();
        assert_eq!(pred_lines[0], "sample_id,y_true,raw_score,pred_class");
        assert_eq!(pred_lines.len(), test_metrics.confusion.total() + 1);
        let mut counts = [[0usize; 2]; 2];
        for line in pred_lines.iter().skip(1) {
            let cols: Vec<&str> = line.split(',').collect();
            assert_eq!(cols.len(), 4);
            assert!(cols[1] == "0" || cols[1] == "1", "got y_true={}", cols[1]);
            let score: f64 = cols[2].parse().unwrap();
            let pred: u8 = cols[3].parse().unwrap();
            assert_eq!(pred, u8::from(score > 0.0));
            counts[cols[1].parse::<usize>().unwrap()][usize::from(pred)] += 1;
        }
        let matrix = test_metrics.confusion;
        assert_eq!(counts, [[matrix.tn, matrix.fp], [matrix.fn_, matrix.tp]]);
        let saved: serde_json::Value =
            serde_json::from_slice(&fs::read(run_dir.join("result.json")).unwrap()).unwrap();
        for split in ["train", "test"] {
            let cm = &saved["metrics"][split]["confusion"];
            for key in ["tn", "fp", "fn_", "tp"] {
                assert!(cm[key].is_u64(), "missing {split} confusion count {key}");
            }
        }

        let model_file = run_dir.join("model.json");
        match result.key.method {
            MethodKind::Slim => {
                assert!(model_file.is_file());
                assert!(!fs::read_to_string(&model_file).unwrap().contains('\n'));
                assert_eq!(
                    result.model_summary.model_path.as_deref(),
                    Some("model.json")
                );
                assert_eq!(result.model_summary.reloaded_match, Some(true));
                assert!(result.model_summary.block_count.is_some());
                assert_eq!(
                    result.model_summary.feature_counts.as_ref().map(Vec::len),
                    Some(3)
                );
                if result.key.dataset == "ds_noheader" {
                    assert!(encoding.flipped);
                } else {
                    assert!(!encoding.flipped);
                }
                if result.key.imbalance_treatment == ImbalanceTreatment::Smote {
                    saw_slim_smote = true;
                }
                if result.key.max_depth == Some(2) {
                    assert_eq!(result.key.init_depth, 2);
                    assert!(result.model_summary.depth <= 2);
                    saw_slim_depth2 = true;
                }
            }
            MethodKind::Gsgp => {
                assert!(result.model_summary.block_count.is_none());
                assert!(result.model_summary.feature_counts.is_none());
                if result.model_summary.reconstruct {
                    assert!(model_file.is_file());
                    assert_eq!(result.model_summary.reloaded_match, Some(true));
                    saw_gsgp_recon = true;
                } else {
                    assert!(!model_file.exists());
                    assert!(result.model_summary.model_path.is_none());
                    assert!(result.model_summary.reloaded_match.is_none());
                    // This experiment explicitly disabled encode_minority_as_one on ds_noheader.
                    assert!(!encoding.flipped);
                    assert_eq!(encoding.n_minority, 30);
                    assert_eq!(encoding.n_majority, 10);
                    saw_gsgp_norecon_noflip = true;
                }
            }
            MethodKind::Gp => {
                assert!(model_file.is_file());
                assert_eq!(result.model_summary.reloaded_match, Some(true));
                assert!(result.model_summary.block_count.is_none());
                assert_eq!(
                    result.model_summary.feature_counts.as_ref().map(Vec::len),
                    Some(3)
                );
                saw_gp = true;
            }
        }
    }

    assert!(saw_gsgp_recon);
    assert!(saw_gsgp_norecon_noflip);
    assert!(saw_slim_smote);
    assert!(saw_slim_depth2);
    assert!(saw_gp);
}

#[test]
fn numbered_sweep_crosses_seeds_and_resumes_by_identity() {
    let tmp = TempDir::new("numbered_sweep");
    let data = tmp.path().join("data");
    write_synthetic_regression_datasets(&data);
    let mut cfg = build_regression_campaign(
        &data,
        tmp.path(),
        ExecutionMode::Threads,
        OutputConfig {
            numbered_runs: Some(true),
            save_model: Some(true),
            save_predictions: Some(true),
            ..OutputConfig::default()
        },
    );
    cfg.experiments.truncate(1);
    let grid = &mut cfg.experiments[0];
    grid.datasets.truncate(1);
    grid.split_seeds = vec![42, 43];
    grid.model_seeds = (1..=10).collect();
    let (runs, summary) = cfg.expand_runs().unwrap();
    assert_eq!((summary.grid_runs, runs.len()), (20, 20));
    let report = run_campaign(&cfg).unwrap();
    assert_eq!(report.completed, 20);
    let csv = fs::read_to_string(report.results_csv_path.unwrap()).unwrap();
    assert!(csv.lines().next().unwrap().ends_with(",artifact_dir"));
    for (i, spec) in runs.iter().enumerate() {
        let split_seed = 42 + (i / 10) as u64;
        let path = format!("reg_header/slim/plus_sig2/run_{:03}_{split_seed}", i + 1);
        assert!(csv.lines().nth(i + 1).unwrap().ends_with(&path));
        let folder = tmp.path().join(&path);
        assert!(folder.join("model.json").is_file());
        let result: RunResult =
            serde_json::from_slice(&fs::read(folder.join("result.json")).unwrap()).unwrap();
        assert_eq!(result.key.split_seed, split_seed);
        assert_eq!(result.key.model_seed, 1 + (i % 10) as u64);
        assert_eq!(result.run_id, spec.run_id);
    }
    cfg.experiments[0].model_seeds.reverse();
    cfg.experiments[0].model_seeds.push(1);
    assert_eq!(run_campaign(&cfg).unwrap().skipped_existing, 20);
    assert!(!tmp
        .path()
        .join("reg_header/slim/plus_sig2/run_021_42")
        .exists());
    assert!(!tmp
        .path()
        .join("reg_header/slim/plus_sig2/run_021_43")
        .exists());
    // Expand the grid before a missing run so a new run with another seed cannot take its number.
    let restored = tmp.path().join("reg_header/slim/plus_sig2/run_020_43");
    let snapshot = || {
        let run: RunResult =
            serde_json::from_slice(&fs::read(restored.join("result.json")).unwrap()).unwrap();
        (
            run.run_id,
            run.metrics,
            fs::read(restored.join("predictions.csv")).unwrap(),
        )
    };
    let original = snapshot();
    fs::remove_dir_all(&restored).unwrap();
    cfg.experiments[0].model_seeds.insert(0, 11);
    let expanded = run_campaign(&cfg).unwrap();
    assert_eq!(expanded.completed, 22);
    assert_eq!(expanded.skipped_existing, 19);
    assert_eq!(snapshot(), original);
    assert!(tmp
        .path()
        .join("reg_header/slim/plus_sig2/run_020_43/result.json")
        .is_file());
    assert!(tmp
        .path()
        .join("reg_header/slim/plus_sig2/run_021_42/result.json")
        .is_file());
    assert!(tmp
        .path()
        .join("reg_header/slim/plus_sig2/run_022_43/result.json")
        .is_file());
    let path = data.join("reg_header.csv");
    let bytes = fs::read_to_string(&path).unwrap();
    fs::write(&path, bytes.replacen("0.000000,", "9.000000,", 1)).unwrap();
    for _ in 0..2 {
        assert_eq!(run_campaign(&cfg).unwrap().configuration_mismatch, 22);
    }
    fs::write(path, bytes).unwrap();
    assert_eq!(run_campaign(&cfg).unwrap().skipped_existing, 22);
    cfg.output.predictions_precision = Some(3);
    assert_eq!(run_campaign(&cfg).unwrap().skipped_existing, 0);
    let (id, metrics, csv) = snapshot();
    assert_eq!((id, metrics), (original.0, original.1));
    assert_ne!(csv, original.2);
    assert_eq!(run_campaign(&cfg).unwrap().skipped_existing, 22);
}

#[test]
fn numbered_single_runs_preserve_existing_folders_and_separate_methods() {
    let tmp = TempDir::new("numbered_single");
    let data = tmp.path().join("data");
    write_synthetic_regression_datasets(&data);
    let mut cfg = build_regression_campaign(
        &data,
        tmp.path(),
        ExecutionMode::Threads,
        OutputConfig {
            numbered_runs: Some(true),
            ..OutputConfig::default()
        },
    );
    cfg.experiments[0].slim_variants = vec![SlimVersion::PlusSig2, SlimVersion::MulSig2];
    let (runs, _) = cfg.expand_runs().unwrap();
    let run = |method, variant| {
        let spec = runs
            .iter()
            .find(|r| {
                r.key.method == method && r.key.variant == variant && r.key.dataset == "reg_header"
            })
            .unwrap();
        let json = serde_json::to_string(&spec.config).unwrap();
        let ConfigRunOutput::Single(result) = run_from_config_str(&json).unwrap() else {
            panic!("expected single result")
        };
        result.artifact_dir.unwrap()
    };
    fs::create_dir_all(tmp.path().join("reg_header/slim/plus_sig2/run_009_99")).unwrap();
    assert_eq!(
        run(MethodKind::Slim, Some(SlimVersion::PlusSig2)),
        "reg_header/slim/plus_sig2/run_010_42"
    );
    assert_eq!(
        run(MethodKind::Slim, Some(SlimVersion::PlusSig2)),
        "reg_header/slim/plus_sig2/run_011_42"
    );
    assert_eq!(
        run(MethodKind::Slim, Some(SlimVersion::MulSig2)),
        "reg_header/slim/mul_sig2/run_001_42"
    );
    assert_eq!(run(MethodKind::Gsgp, None), "reg_header/gsgp/run_001_42");
    assert_eq!(run(MethodKind::Gp, None), "reg_header/gp/run_001_42");
    let index = fs::read_to_string(tmp.path().join("reg_header/slim/plus_sig2/index.csv")).unwrap();
    assert_eq!(index.lines().count(), 3);
}

#[test]
fn output_profiles_minimal_standard_full_strided_and_flat_sharding() {
    let tmp = TempDir::new("output_profiles");
    let data_dir = tmp.path().join("data");
    write_synthetic_regression_datasets(&data_dir);
    let opts = CampaignRunnerOptions {
        worker_binary: Some(worker_bin()),
    };

    let make_campaign = |out_dir: PathBuf, n_iter: usize, output: OutputConfig| CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "profiles_test".into(),
        description: "Verify Minimal, Standard, and Full strided output profiles".into(),
        task: TaskKind::Regression,
        data_dir: data_dir.clone(),
        output_dir: out_dir,
        splits_dir: None,
        split_strategy: None,
        preprocessing: PreprocessingConfig::default(),
        execution: ExecutionConfig {
            mode: ExecutionMode::Multiprocess,
            workers: 2,
            worker_timeout_secs: Some(60),
            resume: true,
            max_retries: 0,
            enforce_single_thread_workers: true,
        },
        defaults: EvolutionaryDefaults {
            pop_size: 10,
            n_iter,
            tournament_size: 3,
            ..EvolutionaryDefaults::default()
        },
        output,
        experiments: vec![ExperimentGridSpec {
            datasets: vec!["reg_header".into()],
            slim_variants: vec![SlimVersion::PlusSig2],
            objectives: vec![ObjectiveKind::Rmse],
            split_seeds: vec![42, 43],
            ..empty_grid("P1", MethodKind::Slim)
        }],
    };

    // 1. Minimal profile: zero runs/ directory created, results.csv complete, clean resume & mismatch.
    let out_min = tmp.path().join("out_minimal");
    let cfg_min = make_campaign(
        out_min.clone(),
        12,
        OutputConfig::with_profile(OutputProfile::Minimal),
    );
    let rep_min = run_campaign_with_options(&cfg_min, &opts).expect("minimal run");
    assert_eq!(rep_min.completed, 2);
    assert_eq!(rep_min.skipped_existing, 0);
    assert!(
        !out_min.join("runs").exists(),
        "Minimal profile must not create runs/ directory"
    );
    let min_csv = fs::read_to_string(rep_min.results_csv_path.as_ref().unwrap()).unwrap();
    let min_lines: Vec<&str> = min_csv.lines().collect();
    assert_eq!(min_lines.len(), 3);
    let min_test_rmse_0: f64 = min_lines[1].split(',').nth(14).unwrap().parse().unwrap();
    assert!(min_test_rmse_0.is_finite());

    // Re-running Minimal skips all completed runs AND preserves metrics in results.csv!
    let rep_min_resume = run_campaign_with_options(&cfg_min, &opts).expect("minimal resume");
    assert_eq!(rep_min_resume.completed, 2);
    assert_eq!(rep_min_resume.skipped_existing, 2);
    assert!(!out_min.join("runs").exists());
    assert_eq!(read_attempt_records(&rep_min_resume.attempts_path).len(), 2);
    let min_csv_after =
        fs::read_to_string(rep_min_resume.results_csv_path.as_ref().unwrap()).unwrap();
    assert_eq!(min_csv_after, min_csv);

    // Changing n_iter under Minimal detects ConfigurationMismatch via ManifestRow.execution_params_hash!
    let cfg_min_changed = make_campaign(
        out_min.clone(),
        20,
        OutputConfig::with_profile(OutputProfile::Minimal),
    );
    let rep_min_mismatch =
        run_campaign_with_options(&cfg_min_changed, &opts).expect("minimal mismatch");
    assert_eq!(rep_min_mismatch.configuration_mismatch, 2);
    assert_eq!(rep_min_mismatch.completed, 0);

    let path = &rep_min_mismatch.manifest_path;
    let mut recorded: CampaignManifest = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    recorded.rows[0].key.model_seed += 100;
    fs::write(path, serde_json::to_vec(&recorded).unwrap()).unwrap();
    for _ in 0..2 {
        let report = run_campaign_with_options(&cfg_min, &opts).unwrap();
        assert_eq!(
            (report.configuration_mismatch, report.skipped_existing),
            (1, 1)
        );
    }

    // 2. Standard records initialization and every generation without a model.
    let out_std = tmp.path().join("out_standard");
    let cfg_std = make_campaign(
        out_std.clone(),
        12,
        OutputConfig::with_profile(OutputProfile::Standard),
    );
    let rep_std = run_campaign_with_options(&cfg_std, &opts).expect("standard run");
    assert_eq!(rep_std.completed, 2);
    let std_manifest: CampaignManifest =
        serde_json::from_str(&fs::read_to_string(&rep_std.manifest_path).unwrap()).unwrap();
    for row in &std_manifest.rows {
        let rdir = out_std.join(&row.artifact_dir);
        assert!(rdir.join("result.json").is_file());
        assert!(rdir.join("predictions.csv").is_file());
        let history = fs::read_to_string(rdir.join("per_gen.csv")).unwrap();
        let generations: Vec<usize> = history
            .lines()
            .skip(1)
            .map(|line| line.split_once(',').unwrap().0.parse().unwrap())
            .collect();
        assert_eq!(generations, (0..=12).collect::<Vec<_>>());
        assert!(!rdir.join("model.json").exists());
    }
    let std_csv = fs::read_to_string(rep_std.results_csv_path.as_ref().unwrap()).unwrap();
    let std_test_rmse_0: f64 = std_csv
        .lines()
        .nth(1)
        .unwrap()
        .split(',')
        .nth(14)
        .unwrap()
        .parse()
        .unwrap();
    // Minimal and Standard must evolve the exact same model (bit-exact test RMSE).
    assert_eq!(min_test_rmse_0.to_bits(), std_test_rmse_0.to_bits());

    // Resuming Standard skips all runs.
    let rep_std_resume = run_campaign_with_options(&cfg_std, &opts).expect("standard resume");
    assert_eq!(rep_std_resume.skipped_existing, 2);

    // A previous stride can leave a valid file with gaps in the requested history.
    let path = out_std
        .join(&std_manifest.rows[0].artifact_dir)
        .join("per_gen.csv");
    let history = fs::read_to_string(&path).unwrap();
    let sparse = history
        .lines()
        .filter(|line| !line.starts_with("1,"))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&path, sparse).unwrap();
    let repaired = run_campaign_with_options(&cfg_std, &opts).unwrap();
    assert_eq!(repaired.skipped_existing, 1);
    assert_eq!(fs::read_to_string(path).unwrap().lines().count(), 14);

    // 3. Full profile with per_gen_stride = 5, n_iter = 12, and flat (unsharded) runs/{run_id}/.
    let out_full = tmp.path().join("out_full_stride");
    let cfg_full = make_campaign(
        out_full.clone(),
        12,
        OutputConfig {
            profile: OutputProfile::Full,
            per_gen_stride: Some(5),
            shard_by_dataset: Some(false),
            ..OutputConfig::default()
        },
    );
    let rep_full = run_campaign_with_options(&cfg_full, &opts).expect("full strided run");
    assert_eq!(rep_full.completed, 2);
    let full_manifest: CampaignManifest =
        serde_json::from_str(&fs::read_to_string(&rep_full.manifest_path).unwrap()).unwrap();
    for row in &full_manifest.rows {
        assert_eq!(row.artifact_dir, format!("runs/{}", row.run_id));
        let rdir = out_full.join(&row.artifact_dir);
        assert!(rdir.join("result.json").is_file());
        assert!(rdir.join("predictions.csv").is_file());
        assert!(rdir.join("model.json").is_file());

        let pg_text = fs::read_to_string(rdir.join("per_gen.csv")).unwrap();
        let gens: Vec<usize> = pg_text
            .lines()
            .skip(1)
            .map(|l| l.split(',').next().unwrap().parse::<usize>().unwrap())
            .collect();
        assert_eq!(gens, vec![0, 5, 10, 12]);
    }
    let full_csv = fs::read_to_string(rep_full.results_csv_path.as_ref().unwrap()).unwrap();
    let full_test_rmse_0: f64 = full_csv
        .lines()
        .nth(1)
        .unwrap()
        .split(',')
        .nth(14)
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(min_test_rmse_0.to_bits(), full_test_rmse_0.to_bits());
}

#[test]
fn multiprocess_and_threads_bit_exact_parity_regression_and_classification() {
    let tmp = TempDir::new("mp_vs_threads_both");
    let data_dir = tmp.path().join("data");
    write_synthetic_regression_datasets(&data_dir);
    write_synthetic_classification_datasets(&data_dir);

    let opts = CampaignRunnerOptions {
        worker_binary: Some(worker_bin()),
    };

    let verify_parity = |cfg_mp: CampaignConfig, cfg_th: CampaignConfig| {
        let out_mp = cfg_mp.output_dir.clone();
        let out_th = cfg_th.output_dir.clone();
        let rep_mp = run_campaign_with_options(&cfg_mp, &opts).expect("mp run");
        let rep_th = run_campaign_with_options(&cfg_th, &opts).expect("threads run");
        assert_eq!(rep_mp.total_runs, rep_th.total_runs);
        assert_eq!(rep_mp.completed, rep_mp.total_runs);
        assert_eq!(rep_th.completed, rep_th.total_runs);

        let man_mp: CampaignManifest =
            serde_json::from_str(&fs::read_to_string(&rep_mp.manifest_path).unwrap()).unwrap();
        let man_th: CampaignManifest =
            serde_json::from_str(&fs::read_to_string(&rep_th.manifest_path).unwrap()).unwrap();
        assert_eq!(man_mp.rows.len(), man_th.rows.len());

        for (row_mp, row_th) in man_mp.rows.iter().zip(man_th.rows.iter()) {
            assert_eq!(row_mp.run_id, row_th.run_id);
            assert_eq!(row_mp.config_hash, row_th.config_hash);
            assert_eq!(row_mp.split_hash, row_th.split_hash);

            let dir_mp = out_mp.join(&row_mp.artifact_dir);
            let dir_th = out_th.join(&row_th.artifact_dir);

            assert_eq!(
                fs::read_to_string(dir_mp.join("predictions.csv")).unwrap(),
                fs::read_to_string(dir_th.join("predictions.csv")).unwrap(),
                "predictions.csv parity mismatch for {}",
                row_mp.run_id
            );
            assert_eq!(
                strip_timing_col_from_per_gen(
                    &fs::read_to_string(dir_mp.join("per_gen.csv")).unwrap()
                ),
                strip_timing_col_from_per_gen(
                    &fs::read_to_string(dir_th.join("per_gen.csv")).unwrap()
                ),
                "per_gen.csv parity mismatch for {}",
                row_mp.run_id
            );

            let res_mp: RunResult =
                serde_json::from_str(&fs::read_to_string(dir_mp.join("result.json")).unwrap())
                    .unwrap();
            let res_th: RunResult =
                serde_json::from_str(&fs::read_to_string(dir_th.join("result.json")).unwrap())
                    .unwrap();
            assert_eq!(res_mp.minority_encoding, res_th.minority_encoding);
            assert_eq!(res_mp.metrics, res_th.metrics);
            assert_eq!(res_mp.model_summary, res_th.model_summary);

            if res_mp.model_summary.reconstruct {
                assert_eq!(
                    fs::read_to_string(dir_mp.join("model.json")).unwrap(),
                    fs::read_to_string(dir_th.join("model.json")).unwrap(),
                    "model.json parity mismatch for {}",
                    row_mp.run_id
                );
            }
        }
    };

    verify_parity(
        build_regression_campaign(
            &data_dir,
            &tmp.path().join("reg_mp"),
            ExecutionMode::Multiprocess,
            OutputConfig::with_profile(OutputProfile::Full),
        ),
        build_regression_campaign(
            &data_dir,
            &tmp.path().join("reg_th"),
            ExecutionMode::Threads,
            OutputConfig::with_profile(OutputProfile::Full),
        ),
    );

    verify_parity(
        build_classification_campaign(
            &data_dir,
            &tmp.path().join("cls_mp"),
            ExecutionMode::Multiprocess,
            OutputConfig::with_profile(OutputProfile::Full),
        ),
        build_classification_campaign(
            &data_dir,
            &tmp.path().join("cls_th"),
            ExecutionMode::Threads,
            OutputConfig::with_profile(OutputProfile::Full),
        ),
    );
}

#[test]
fn library_config_ingestion_single_and_campaign_from_file_and_str() {
    let tmp = TempDir::new("config_ingestion");
    let data_dir = tmp.path().join("data");
    write_synthetic_regression_datasets(&data_dir);
    write_synthetic_classification_datasets(&data_dir);

    // 1. Minimal hand-written single-run regression JSON via `run_from_config_str`.
    let single_out = tmp.path().join("single_reg_out");
    let single_json = serde_json::json!({
        "dataset": "reg_header",
        "data_dir": data_dir,
        "output_dir": single_out,
        "objective": "rmse",
        "pop_size": 10,
        "n_iter": 4,
        "algorithm": { "type": "slim" }
    })
    .to_string();

    let single_out_val = run_from_config_str(&single_json).expect("run_from_config_str single");
    match single_out_val {
        ConfigRunOutput::Single(res) => {
            assert_eq!(res.task, TaskKind::Regression);
            assert_eq!(res.status, AttemptStatus::Completed);
            let (_, test_m) = res.metrics.as_regression().expect("regression metrics");
            assert!(test_m.rmse.is_finite());
        }
        ConfigRunOutput::Campaign(_) => panic!("expected Single output"),
    }

    // 2. Single-run classification JSON from file via `run_from_config_file_with_options`.
    let cls_cfg_path = tmp.path().join("single_cls.json");
    let mut cls_cfg = SingleRunConfig::classification_template(
        "ds_header",
        &data_dir,
        tmp.path().join("single_cls_out"),
    );
    cls_cfg.pop_size = 10;
    cls_cfg.n_iter = 4;
    cls_cfg.save_to_file(&cls_cfg_path).unwrap();

    let cls_out =
        run_from_config_file_with_options(&cls_cfg_path, &CampaignRunnerOptions::default())
            .expect("run_from_config_file_with_options single");
    assert!(matches!(
        cls_out,
        ConfigRunOutput::Single(res) if res.task == TaskKind::BinaryClassification && res.status == AttemptStatus::Completed
    ));

    // A random split whose test rows are all class 0 is rejected at setup, not after evolution.
    // ds_header rows 0..10 are class 1, so pick a seed whose test indices are all >= 10.
    let single_class_seed = (0..1000u64)
        .find(|&s| {
            slim_gsgp::classification::random_train_test_split("ds_header", 40, 0.1, s)
                .unwrap()
                .test_indices
                .iter()
                .all(|&i| i >= 10)
        })
        .expect("some seed gives a single-class test split");
    let mut bad_cls = SingleRunConfig::classification_template(
        "ds_header",
        &data_dir,
        tmp.path().join("single_cls_bad_out"),
    );
    bad_cls.split_strategy = Some(SplitStrategy::Random);
    bad_cls.test_fraction = 0.1;
    bad_cls.split_seed = single_class_seed;
    let err = run_from_config_str(&serde_json::to_string(&bad_cls).unwrap()).unwrap_err();
    assert!(
        err.to_string()
            .contains("y_test must contain at least one sample of each"),
        "{err}"
    );

    // 3. Campaign JSON via `run_from_config_file_with_options` (multiprocess) and `run_from_config_str_with_options`.
    let camp_cfg_path = tmp.path().join("camp_reg.json");
    let mut camp =
        CampaignConfig::regression_sweep_template(&data_dir, tmp.path().join("camp_file_out"));
    camp.defaults.pop_size = 8;
    camp.defaults.n_iter = 3;
    camp.execution.workers = 2;
    for exp in &mut camp.experiments {
        exp.datasets = vec!["reg_header".into()];
        exp.split_seeds = vec![42];
    }
    camp.save_to_file(&camp_cfg_path).unwrap();

    let opts = CampaignRunnerOptions {
        worker_binary: Some(worker_bin()),
    };
    let camp_file_out =
        run_from_config_file_with_options(&camp_cfg_path, &opts).expect("campaign from file");
    match camp_file_out {
        ConfigRunOutput::Campaign(rep) => {
            assert_eq!(rep.total_runs, 4);
            assert_eq!(rep.completed, 4);
            assert!(rep.results_csv_path.as_ref().unwrap().is_file());
        }
        ConfigRunOutput::Single(_) => panic!("expected Campaign output"),
    }

    camp.output_dir = tmp.path().join("camp_str_out");
    camp.execution.mode = ExecutionMode::Threads;
    let camp_json = serde_json::to_string(&camp).unwrap();
    let camp_str_out =
        run_from_config_str_with_options(&camp_json, &opts).expect("campaign from str");
    assert!(matches!(
        camp_str_out,
        ConfigRunOutput::Campaign(rep) if rep.total_runs == 4 && rep.completed == 4
    ));
}

#[test]
fn resumability_mismatch_corrupt_result_and_stale_manifest_overlay() {
    let tmp = TempDir::new("resume_mismatch_overlay");
    let data_dir = tmp.path().join("data");
    let out_dir = tmp.path().join("out");
    write_synthetic_classification_datasets(&data_dir);

    let make_cfg = |n_iter: usize| CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "resume_exec_test".into(),
        description: "Resume, n_iter mismatch, config_hash tamper, corrupt result.json".into(),
        task: TaskKind::BinaryClassification,
        data_dir: data_dir.clone(),
        output_dir: out_dir.clone(),
        splits_dir: None,
        split_strategy: None,
        preprocessing: PreprocessingConfig::classification_default(),
        execution: ExecutionConfig {
            mode: ExecutionMode::Multiprocess,
            workers: 2,
            worker_timeout_secs: Some(60),
            resume: true,
            max_retries: 0,
            enforce_single_thread_workers: true,
        },
        defaults: EvolutionaryDefaults {
            pop_size: 10,
            n_iter,
            tournament_size: 3,
            ..EvolutionaryDefaults::default()
        },
        output: OutputConfig::with_profile(OutputProfile::Full),
        experiments: vec![ExperimentGridSpec {
            datasets: vec!["ds_header".into()],
            slim_variants: vec![SlimVersion::PlusSig2],
            objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
            sigmas: vec![1.0],
            max_depths: vec![Some(12)],
            init_depths: vec![6],
            split_seeds: vec![42, 43],
            ..empty_grid("EX1", MethodKind::Slim)
        }],
    };
    let opts = CampaignRunnerOptions {
        worker_binary: Some(worker_bin()),
    };

    // 1. Initial run completes 2 runs.
    let cfg_5 = make_cfg(5);
    let rep1 = run_campaign_with_options(&cfg_5, &opts).expect("initial run");
    assert_eq!(rep1.completed, 2);
    assert_eq!(rep1.skipped_existing, 0);

    // 2. Resume with identical config skips both runs.
    let rep2 = run_campaign_with_options(&cfg_5, &opts).expect("clean resume");
    assert_eq!(rep2.completed, 2);
    assert_eq!(rep2.skipped_existing, 2);
    assert_eq!(read_attempt_records(&rep2.attempts_path).len(), 2);

    let man: CampaignManifest =
        serde_json::from_str(&fs::read_to_string(&rep2.manifest_path).unwrap()).unwrap();
    let run0_res = out_dir.join(&man.rows[0].artifact_dir).join("result.json");
    let run1_res = out_dir.join(&man.rows[1].artifact_dir).join("result.json");
    let orig_run0_bytes = fs::read_to_string(&run0_res).unwrap();

    // 3. Resume with n_iter = 10 -> ConfigurationMismatch on both without overwriting!
    let cfg_10 = make_cfg(10);
    let rep3 = run_campaign_with_options(&cfg_10, &opts).expect("n_iter mismatch");
    assert_eq!(rep3.configuration_mismatch, 2);
    assert_eq!(rep3.completed, 0);
    assert_eq!(fs::read_to_string(&run0_res).unwrap(), orig_run0_bytes);
    // Mismatch rows keep the on-disk hashes and metrics; repeating the resume adds no ledger lines.
    let man3: CampaignManifest =
        serde_json::from_str(&fs::read_to_string(&rep3.manifest_path).unwrap()).unwrap();
    assert_eq!(man3.rows[0].config_hash, man.rows[0].config_hash);
    assert!(man3.rows.iter().all(|r| r.summary.is_some()));
    let n_ledger = read_attempt_records(&rep3.attempts_path).len();
    let rep3b = run_campaign_with_options(&cfg_10, &opts).expect("repeated mismatch");
    assert_eq!(rep3b.configuration_mismatch, 2);
    assert_eq!(read_attempt_records(&rep3b.attempts_path).len(), n_ledger);

    // 4. Corrupt result.json on run 1 and resume with n_iter = 5:
    //    run 0 skips cleanly; run 1 is flagged ConfigurationMismatch and corrupt bytes preserved!
    let corrupt_payload = "{ not valid json !!!";
    fs::write(&run1_res, corrupt_payload).unwrap();
    let rep4 = run_campaign_with_options(&cfg_5, &opts).expect("corrupt resume");
    assert_eq!(rep4.completed, 1);
    assert_eq!(rep4.skipped_existing, 1);
    assert_eq!(rep4.configuration_mismatch, 1);
    assert_eq!(fs::read_to_string(&run1_res).unwrap(), corrupt_payload);

    // 5. Simulate stale SUBMITTED manifest overlaid by attempts.jsonl in load_campaign_status.
    let out_ov = tmp.path().join("out_overlay");
    let mut cfg_ov = make_cfg(3);
    cfg_ov.output_dir = out_ov.clone();
    cfg_ov.execution.mode = ExecutionMode::Threads;
    cfg_ov.execution.worker_timeout_secs = None;
    let rep_ov = run_campaign_with_options(&cfg_ov, &CampaignRunnerOptions::default()).unwrap();
    assert_eq!(rep_ov.completed, 2);

    // Minimal profile (no result.json): a mismatch must stay refused on every later resume,
    // and reverting the config must skip the old completed runs instead of re-running them.
    let mut cfg_min = make_cfg(3);
    cfg_min.output_dir = tmp.path().join("out_minimal");
    cfg_min.execution.mode = ExecutionMode::Threads;
    cfg_min.execution.worker_timeout_secs = None;
    cfg_min.output = OutputConfig::with_profile(OutputProfile::Minimal);
    let mut cfg_min_changed = cfg_min.clone();
    cfg_min_changed.defaults.n_iter = 4;
    let threads = CampaignRunnerOptions::default();
    assert_eq!(
        run_campaign_with_options(&cfg_min, &threads)
            .unwrap()
            .completed,
        2
    );
    for _ in 0..2 {
        let rep = run_campaign_with_options(&cfg_min_changed, &threads).unwrap();
        assert_eq!((rep.configuration_mismatch, rep.completed), (2, 0));
    }
    let rep_back = run_campaign_with_options(&cfg_min, &threads).unwrap();
    assert_eq!((rep_back.completed, rep_back.skipped_existing), (2, 2));
    let status_back = load_campaign_status(&cfg_min.output_dir).unwrap();
    assert_eq!(status_back.status_counts.get("COMPLETED").copied(), Some(2));

    let mut stale: CampaignManifest =
        serde_json::from_str(&fs::read_to_string(&rep_ov.manifest_path).unwrap()).unwrap();
    for row in &mut stale.rows {
        row.status = AttemptStatus::Submitted;
        row.latest_attempt = 0;
    }
    fs::write(
        &rep_ov.manifest_path,
        serde_json::to_string_pretty(&stale).unwrap(),
    )
    .unwrap();

    let status = load_campaign_status(&out_ov).expect("load_campaign_status");
    assert_eq!(status.total_runs, 2);
    assert_eq!(status.total_attempts, 2);
    assert_eq!(status.status_counts.get("COMPLETED").copied(), Some(2));
    assert_eq!(status.status_counts.get("SUBMITTED").copied(), None);
}

#[test]
fn split_validation_and_worker_recursion_guard() {
    let tmp = TempDir::new("split_and_guard");
    let splits_dir = tmp.path().join("splits");
    let mut y = vec![0.0; 30];
    y.extend(std::iter::repeat(1.0).take(10));

    // Stratified split checks.
    let split_30 = prepare_or_load_split(
        &splits_dir,
        "ds_frac",
        &y,
        0.3,
        42,
        SplitStrategy::Stratified,
    )
    .expect("create 0.3 stratified split");
    assert_eq!(split_30.test_indices.len(), 12);
    assert_eq!(
        prepare_or_load_split(
            &splits_dir,
            "ds_frac",
            &y,
            0.3,
            42,
            SplitStrategy::Stratified
        )
        .unwrap(),
        split_30
    );
    let err_mismatch = prepare_or_load_split(
        &splits_dir,
        "ds_frac",
        &y,
        0.5,
        42,
        SplitStrategy::Stratified,
    )
    .unwrap_err();
    assert!(matches!(
        err_mismatch,
        SlimError::InvalidInput(ref msg) if msg.contains("test_fraction")
    ));
    assert!(matches!(
        prepare_or_load_split(
            &splits_dir,
            "ds_frac",
            &y,
            0.0,
            42,
            SplitStrategy::Stratified
        ),
        Err(SlimError::InvalidInput(_))
    ));

    // Random split checks (same dataset + seed does NOT collide with stratified file!).
    let y_reg: Vec<f64> = (0..40).map(|i| (i as f64) * 0.75 - 5.0).collect();
    let rand_30 = prepare_or_load_split(
        &splits_dir,
        "ds_frac",
        &y_reg,
        0.3,
        42,
        SplitStrategy::Random,
    )
    .expect("create 0.3 random split");
    assert_eq!(rand_30.test_indices.len(), 12);
    assert!(prepare_or_load_split(
        &splits_dir,
        "ds_frac",
        &y_reg,
        0.5,
        42,
        SplitStrategy::Random
    )
    .is_err());

    // Recursion guard & non-slim_campaign binary resolution.
    let data_dir = tmp.path().join("data");
    write_synthetic_regression_datasets(&data_dir);
    let cfg = CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "guard_test".into(),
        description: "Verify recursion guard and binary resolution".into(),
        task: TaskKind::Regression,
        data_dir: data_dir.clone(),
        output_dir: tmp.path().join("out_guard"),
        splits_dir: None,
        split_strategy: None,
        preprocessing: PreprocessingConfig::default(),
        execution: ExecutionConfig {
            mode: ExecutionMode::Multiprocess,
            workers: 1,
            worker_timeout_secs: Some(30),
            resume: true,
            max_retries: 0,
            enforce_single_thread_workers: true,
        },
        defaults: EvolutionaryDefaults {
            pop_size: 8,
            n_iter: 2,
            tournament_size: 3,
            ..EvolutionaryDefaults::default()
        },
        output: OutputConfig::with_profile(OutputProfile::Minimal),
        experiments: vec![ExperimentGridSpec {
            datasets: vec!["reg_header".into()],
            slim_variants: vec![SlimVersion::PlusSig2],
            objectives: vec![ObjectiveKind::Rmse],
            split_seeds: vec![42],
            ..empty_grid("G1", MethodKind::Slim)
        }],
    };

    match run_campaign(&cfg) {
        Ok(rep) => {
            assert_eq!(rep.total_runs, 1);
            assert_eq!(rep.completed, 1);
        }
        Err(SlimError::InvalidConfig(ref msg)) if msg.contains("slim_campaign") => {}
        Err(other) => panic!("unexpected error from run_campaign: {other:?}"),
    }

    let mut rec_cfg = cfg;
    rec_cfg.output_dir = tmp.path().join("out_rec");
    let cfg_path = tmp.path().join("guard.json");
    rec_cfg.save_to_file(&cfg_path).unwrap();
    let rec_out = Command::new(worker_bin())
        .args(["run", "--config", cfg_path.to_str().unwrap()])
        .env("SLIM_CAMPAIGN_IN_WORKER", "1")
        .output()
        .expect("run slim_campaign with recursion env");
    assert!(!rec_out.status.success());
    assert!(String::from_utf8_lossy(&rec_out.stderr).contains("SLIM_CAMPAIGN_IN_WORKER"));
}

#[test]
fn cli_templates_inspect_run_auto_detect_run_single_and_status_smoke() {
    let tmp = TempDir::new("cli_smoke");
    let data_dir = tmp.path().join("data");
    write_synthetic_regression_datasets(&data_dir);
    write_synthetic_classification_datasets(&data_dir);

    let bin = worker_bin();

    // 1. --help succeeds and lists subcommands.
    let help_out = Command::new(&bin).arg("--help").output().expect("--help");
    assert!(help_out.status.success());
    let help_stdout = String::from_utf8_lossy(&help_out.stdout);
    assert!(help_stdout.contains("init-config"));
    assert!(help_stdout.contains("inspect-config"));
    assert!(help_stdout.contains("run-single"));

    // 2. init-config --template regression + inspect-config + `run` (auto-detecting single run!).
    let reg_single_path = tmp.path().join("reg_single.json");
    let reg_single_out = tmp.path().join("reg_single_out");
    let init_reg = Command::new(&bin)
        .args([
            "init-config",
            "--template",
            "regression",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--out-dir",
            reg_single_out.to_str().unwrap(),
            "--config",
            reg_single_path.to_str().unwrap(),
            "--dataset",
            "reg_header",
            "--output-profile",
            "standard",
        ])
        .output()
        .expect("init-config regression");
    assert!(
        init_reg.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&init_reg.stderr)
    );

    let mut reg_cfg = SingleRunConfig::from_file(&reg_single_path).unwrap();
    reg_cfg.pop_size = 10;
    reg_cfg.n_iter = 3;
    reg_cfg.save_to_file(&reg_single_path).unwrap();

    let inspect_reg = Command::new(&bin)
        .args([
            "inspect-config",
            "--config",
            reg_single_path.to_str().unwrap(),
        ])
        .output()
        .expect("inspect-config regression");
    assert!(inspect_reg.status.success());
    let inspect_reg_out = String::from_utf8_lossy(&inspect_reg.stdout);
    assert!(inspect_reg_out.contains("type: single_run"));
    assert!(inspect_reg_out.contains("task: regression"));
    assert!(inspect_reg_out.contains("dataset: reg_header"));

    let run_reg = Command::new(&bin)
        .args(["run", "--config", reg_single_path.to_str().unwrap()])
        .output()
        .expect("run single via auto-detect");
    assert!(
        run_reg.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run_reg.stderr)
    );
    let run_reg_stdout = String::from_utf8_lossy(&run_reg.stdout);
    assert!(run_reg_stdout.contains("task=regression"));
    assert!(run_reg_stdout.contains("status=COMPLETED"));

    let reg_run_id = reg_cfg.to_run_key().unwrap().run_id().unwrap();
    let reg_run_dir = reg_single_out
        .join("runs")
        .join("reg_header")
        .join(&reg_run_id);
    assert!(reg_run_dir.join("result.json").is_file());
    assert!(reg_run_dir.join("split.json").is_file());
    assert!(reg_run_dir.join("predictions.csv").is_file());
    assert!(reg_run_dir.join("per_gen.csv").is_file());
    assert!(!reg_run_dir.join("model.json").exists());

    reg_cfg.output_dir = tmp.path().join("compact");
    reg_cfg.output.save_predictions = Some(false);
    reg_cfg.output.save_per_gen = Some(false);
    reg_cfg.save_to_file(&reg_single_path).unwrap();
    let direct = Command::new(&bin).arg(&reg_single_path).output().unwrap();
    assert!(
        direct.status.success(),
        "{}",
        String::from_utf8_lossy(&direct.stderr)
    );
    let dir = reg_cfg.output_dir.join("runs/reg_header").join(&reg_run_id);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
    assert!(dir.join("result.json").is_file());
    assert!(dir.join("split.json").is_file());
    let saved: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("result.json")).unwrap()).unwrap();
    let original: RunResult =
        serde_json::from_slice(&fs::read(reg_run_dir.join("result.json")).unwrap()).unwrap();
    let replay: SingleRunConfig = serde_json::from_value(saved["config"].clone()).unwrap();
    assert_eq!(replay.model_seed, Some(original.key.model_seed));
    assert_eq!(replay.split_strategy, Some(SplitStrategy::Random));
    assert_eq!(
        replay.execution_params_hash().unwrap(),
        original.execution_params_hash
    );
    assert_eq!(
        saved["metrics"],
        serde_json::to_value(original.metrics).unwrap()
    );

    // 3. init-config --template classification + run-single with --output-profile full.
    let cls_single_path = tmp.path().join("cls_single.json");
    let cls_single_out = tmp.path().join("cls_single_out");
    let init_cls = Command::new(&bin)
        .args([
            "init-config",
            "--template",
            "classification",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--out-dir",
            cls_single_out.to_str().unwrap(),
            "--config",
            cls_single_path.to_str().unwrap(),
            "--dataset",
            "ds_header",
            "--split-seed",
            "42",
        ])
        .output()
        .expect("init-config classification");
    assert!(init_cls.status.success());

    let mut cls_cfg = SingleRunConfig::from_file(&cls_single_path).unwrap();
    cls_cfg.pop_size = 10;
    cls_cfg.n_iter = 3;
    cls_cfg.save_to_file(&cls_single_path).unwrap();

    let run_cls = Command::new(&bin)
        .args([
            "run-single",
            "--config",
            cls_single_path.to_str().unwrap(),
            "--output-profile",
            "full",
        ])
        .output()
        .expect("run-single classification");
    assert!(
        run_cls.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run_cls.stderr)
    );
    let run_cls_stdout = String::from_utf8_lossy(&run_cls.stdout);
    assert!(run_cls_stdout.contains("task=binary_classification"));
    assert!(run_cls_stdout.contains("status=COMPLETED"));

    let cls_run_id = cls_cfg.to_run_key().unwrap().run_id().unwrap();
    let cls_run_dir = cls_single_out
        .join("runs")
        .join("ds_header")
        .join(&cls_run_id);
    assert!(cls_run_dir.join("result.json").is_file());
    assert!(cls_run_dir.join("predictions.csv").is_file());
    assert!(cls_run_dir.join("per_gen.csv").is_file());
    assert!(cls_run_dir.join("model.json").is_file());

    // 4. init-config --template regression-sweep & classification-sweep + inspect + run + status.
    let reg_sweep_path = tmp.path().join("reg_sweep.json");
    let reg_sweep_out = tmp.path().join("reg_sweep_out");
    let init_rsweep = Command::new(&bin)
        .args([
            "init-config",
            "--template",
            "regression-sweep",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--out-dir",
            reg_sweep_out.to_str().unwrap(),
            "--config",
            reg_sweep_path.to_str().unwrap(),
            "--dataset",
            "reg_header",
            "--split-seed",
            "42",
            "--workers",
            "2",
            "--mode",
            "multiprocess",
            "--output-profile",
            "minimal",
        ])
        .output()
        .expect("init-config regression-sweep");
    assert!(
        init_rsweep.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&init_rsweep.stderr)
    );

    let mut sweep_cfg = CampaignConfig::from_file(&reg_sweep_path).unwrap();
    sweep_cfg.defaults.pop_size = 8;
    sweep_cfg.defaults.n_iter = 3;
    sweep_cfg.save_to_file(&reg_sweep_path).unwrap();

    let inspect_sweep = Command::new(&bin)
        .args([
            "inspect-config",
            "--config",
            reg_sweep_path.to_str().unwrap(),
        ])
        .output()
        .expect("inspect-config sweep");
    assert!(inspect_sweep.status.success());
    let inspect_sweep_out = String::from_utf8_lossy(&inspect_sweep.stdout);
    assert!(inspect_sweep_out.contains("type: campaign"));
    assert!(inspect_sweep_out.contains("task: regression"));
    assert!(inspect_sweep_out.contains("unique=4"));

    let run_sweep = Command::new(&bin)
        .args(["run", "--config", reg_sweep_path.to_str().unwrap()])
        .output()
        .expect("cli run sweep");
    assert!(
        run_sweep.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run_sweep.stderr)
    );
    let run_sweep_out = String::from_utf8_lossy(&run_sweep.stdout);
    assert!(run_sweep_out.contains("completed=4"));
    assert!(run_sweep_out.contains("results_csv:"));
    assert!(reg_sweep_out.join("results.csv").is_file());
    assert!(!reg_sweep_out.join("runs").exists());

    let status_out = Command::new(&bin)
        .args(["status", "--out-dir", reg_sweep_out.to_str().unwrap()])
        .output()
        .expect("cli status");
    assert!(status_out.status.success());
    let status_stdout = String::from_utf8_lossy(&status_out.stdout);
    assert!(status_stdout.contains("campaign_name: regression_sweep"));
    assert!(status_stdout.contains("total_runs: 4, total_attempts: 4"));
    assert!(status_stdout.contains("COMPLETED: 4"));

    // 5. init-config --template classification-sweep also validates cleanly.
    let cls_sweep_path = tmp.path().join("cls_sweep.json");
    let init_csweep = Command::new(&bin)
        .args([
            "init-config",
            "--template",
            "classification-sweep",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--out-dir",
            tmp.path().join("cls_sweep_out").to_str().unwrap(),
            "--config",
            cls_sweep_path.to_str().unwrap(),
        ])
        .output()
        .expect("init-config classification-sweep");
    assert!(init_csweep.status.success());

    // 6. inspect-config rejects single-run config missing both data_dir and dataset_path.
    let unresolvable_path = tmp.path().join("no_data_dir.json");
    let mut bad_cfg =
        SingleRunConfig::regression_template("reg_header", tmp.path(), tmp.path().join("bad_out"));
    bad_cfg.data_dir = None;
    bad_cfg.dataset_path = None;
    bad_cfg.algorithm = AlgorithmConfig::gp_default();
    bad_cfg.save_to_file(&unresolvable_path).unwrap();

    let inspect_bad = Command::new(&bin)
        .args([
            "inspect-config",
            "--config",
            unresolvable_path.to_str().unwrap(),
        ])
        .output()
        .expect("inspect-config unresolvable");
    assert!(!inspect_bad.status.success());
    let stderr = String::from_utf8_lossy(&inspect_bad.stderr);
    assert!(stderr.contains("dataset_path") || stderr.contains("data_dir"));

    // 7. Unknown subcommand returns non-zero.
    let bad_cmd = Command::new(&bin)
        .arg("nonexistent")
        .output()
        .expect("bad cmd");
    assert!(!bad_cmd.status.success());
}

#[test]
fn campaign_slice_filtering_primary_experiment_dedup_and_shared_splits() {
    let tmp = TempDir::new("slice_filter");
    let data_dir = tmp.path().join("data");
    write_synthetic_regression_datasets(&data_dir);

    let shared_splits = tmp.path().join("shared_splits");
    let cfg_path = tmp.path().join("overlap_campaign.json");
    let cfg = CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "overlap_slice".into(),
        description: "Verify --experiment, --dataset, --primary-experiment-only, --splits-dir"
            .into(),
        task: TaskKind::Regression,
        data_dir: data_dir.clone(),
        output_dir: tmp.path().join("default_out"),
        splits_dir: None,
        split_strategy: None,
        preprocessing: PreprocessingConfig::default(),
        execution: ExecutionConfig {
            mode: ExecutionMode::Multiprocess,
            workers: 2,
            worker_timeout_secs: Some(60),
            resume: true,
            max_retries: 0,
            enforce_single_thread_workers: true,
        },
        defaults: EvolutionaryDefaults {
            pop_size: 8,
            n_iter: 2,
            tournament_size: 3,
            ..EvolutionaryDefaults::default()
        },
        output: OutputConfig::with_profile(OutputProfile::Minimal),
        experiments: vec![
            ExperimentGridSpec {
                datasets: vec!["reg_header".into(), "reg_no_header".into()],
                slim_variants: vec![SlimVersion::PlusSig2],
                objectives: vec![ObjectiveKind::Rmse],
                split_seeds: vec![42],
                ..empty_grid("E1", MethodKind::Slim)
            },
            ExperimentGridSpec {
                datasets: vec!["reg_header".into(), "reg_no_header".into()],
                slim_variants: vec![SlimVersion::PlusSig2, SlimVersion::MulSig2],
                objectives: vec![ObjectiveKind::Rmse],
                split_seeds: vec![42],
                ..empty_grid("E2", MethodKind::Slim)
            },
        ],
    };
    cfg.save_to_file(&cfg_path).unwrap();

    // Full campaign has 4 unique runs: E1 owns 2 (PlusSig2 x 2 ds), E2 owns 2 new (MulSig2 x 2 ds).
    let (full_specs, full_summary) = cfg.expand_runs().unwrap();
    assert_eq!(full_specs.len(), 4);
    assert_eq!(full_summary.unique_runs, 4);

    // Filter E2 on reg_header WITHOUT primary_experiment_only => 2 runs (shared PlusSig2 + MulSig2).
    let f_all = slim_gsgp::RunFilter {
        experiments: vec!["E2".into()],
        datasets: vec!["reg_header".into()],
        primary_experiment_only: false,
    };
    let (e2_all, _) = cfg.expand_runs_filtered(&f_all).unwrap();
    assert_eq!(e2_all.len(), 2);

    // Filter E2 on reg_header WITH primary_experiment_only => 1 run (only MulSig2, zero overlap with E1).
    let f_primary = slim_gsgp::RunFilter {
        experiments: vec!["E2".into()],
        datasets: vec!["reg_header".into()],
        primary_experiment_only: true,
    };
    let (e2_primary, _) = cfg.expand_runs_filtered(&f_primary).unwrap();
    assert_eq!(e2_primary.len(), 1);
    assert_eq!(e2_primary[0].key.variant, Some(SlimVersion::MulSig2));

    // primary_experiment_only without an experiment filter would silently select everything.
    for datasets in [vec![], vec!["reg_header".to_string()]] {
        assert!(cfg
            .expand_runs_filtered(&slim_gsgp::RunFilter {
                experiments: vec![],
                datasets,
                primary_experiment_only: true,
            })
            .is_err());
    }

    // Unknown experiment or dataset fails loudly.
    assert!(cfg
        .expand_runs_filtered(&slim_gsgp::RunFilter {
            experiments: vec!["NOPE".into()],
            ..Default::default()
        })
        .is_err());
    assert!(cfg
        .expand_runs_filtered(&slim_gsgp::RunFilter {
            datasets: vec!["missing_ds".into()],
            ..Default::default()
        })
        .is_err());

    // Execute via CLI using --experiment, --dataset, --primary-experiment-only, --splits-dir.
    let bin = worker_bin();
    let out_e1 = tmp.path().join("out_E1_reg_header");
    let out_e2 = tmp.path().join("out_E2_reg_header");

    for (exp, out_dir, expected_runs) in [("E1", &out_e1, 1usize), ("E2", &out_e2, 1usize)] {
        let out = Command::new(&bin)
            .args([
                "run",
                "--config",
                cfg_path.to_str().unwrap(),
                "--experiment",
                exp,
                "--dataset",
                "reg_header",
                "--primary-experiment-only",
                "--splits-dir",
                shared_splits.to_str().unwrap(),
                "--out-dir",
                out_dir.to_str().unwrap(),
                "--workers",
                "1",
            ])
            .output()
            .expect("cli filtered run");
        assert!(
            out.status.success(),
            "filtered run {exp} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let manifest: CampaignManifest =
            serde_json::from_slice(&fs::read(out_dir.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest.rows.len(), expected_runs);
        assert_eq!(manifest.rows[0].status, AttemptStatus::Completed);
    }

    // Both slices shared the exact same split file in shared_splits.
    assert!(shared_splits
        .join("reg_header_random_seed42.json")
        .is_file());
    let m1: CampaignManifest =
        serde_json::from_slice(&fs::read(out_e1.join("manifest.json")).unwrap()).unwrap();
    let m2: CampaignManifest =
        serde_json::from_slice(&fs::read(out_e2.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(m1.rows[0].split_hash, m2.rows[0].split_hash);
    assert_ne!(m1.rows[0].run_id, m2.rows[0].run_id);

    // Two slices run into the SAME output dir: the second merges into the manifest of the first.
    let out_both = tmp.path().join("out_both");
    for exp in ["E1", "E2"] {
        let out = Command::new(&bin)
            .args([
                "run",
                "--config",
                cfg_path.to_str().unwrap(),
                "--experiment",
                exp,
                "--dataset",
                "reg_header",
                "--primary-experiment-only",
                "--out-dir",
                out_both.to_str().unwrap(),
                "--workers",
                "1",
            ])
            .output()
            .expect("cli slice into shared dir");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let merged: CampaignManifest =
        serde_json::from_slice(&fs::read(out_both.join("manifest.json")).unwrap()).unwrap();
    let mut ids: Vec<&str> = merged.rows.iter().map(|r| r.run_id.as_str()).collect();
    ids.sort_unstable();
    let mut want = vec![m1.rows[0].run_id.as_str(), m2.rows[0].run_id.as_str()];
    want.sort_unstable();
    assert_eq!(ids, want);
    assert!(merged
        .rows
        .iter()
        .all(|r| r.status == AttemptStatus::Completed));
}

#[test]
fn split_json_written_in_run_seed_folder_and_repaired_on_resume() {
    let tmp = TempDir::new("split_in_seed_folder");
    let data = tmp.path().join("data");
    write_synthetic_regression_datasets(&data);
    write_synthetic_classification_datasets(&data);

    // 1. Standalone numbered regression run writes split.json inside run_001_42/.
    let single_out = tmp.path().join("single_reg");
    let mut single_cfg = SingleRunConfig::regression_template("reg_header", &data, &single_out);
    single_cfg.pop_size = 10;
    single_cfg.n_iter = 4;
    single_cfg.split_seed = 42;
    single_cfg.output.numbered_runs = Some(true);
    single_cfg.output.save_predictions = Some(false);
    let single_res = slim_gsgp::execute_single_run(
        &single_cfg,
        &slim_gsgp::campaign::SingleRunExecutionOptions::default(),
        None,
    )
    .expect("standalone numbered run");
    assert_eq!(
        single_res.artifact_dir.as_deref(),
        Some("reg_header/slim/plus_sig2/run_001_42")
    );
    let single_dir = single_out.join("reg_header/slim/plus_sig2/run_001_42");
    let single_split =
        StratifiedSplit::load_from_file(&single_dir.join("split.json")).expect("run split.json");
    let shared_reg_split =
        StratifiedSplit::load_from_file(&single_out.join("splits/reg_header_random_seed42.json"))
            .expect("shared reg split");
    assert_eq!(single_split, shared_reg_split);
    assert_eq!(single_split.dataset, "reg_header");
    assert_eq!(single_split.split_seed, 42);
    assert_eq!(single_split.split_hash, single_res.split_hash);

    // 2. Numbered binary classification sweep writes split.json in each seed folder and
    //    restores it on resume if removed.
    let sweep_out = tmp.path().join("cls_sweep");
    let mut sweep_cfg = build_classification_campaign(
        &data,
        &sweep_out,
        ExecutionMode::Threads,
        OutputConfig {
            numbered_runs: Some(true),
            save_predictions: Some(false),
            ..OutputConfig::default()
        },
    );
    sweep_cfg.experiments.truncate(1);
    sweep_cfg.experiments[0].datasets = vec!["ds_header".into()];
    sweep_cfg.experiments[0].max_depths = vec![Some(10)];
    sweep_cfg.experiments[0].split_seeds = vec![42, 43];
    let report = run_campaign(&sweep_cfg).expect("classification sweep");
    assert_eq!(report.completed, 2);

    for (idx, seed) in [(1usize, 42u64), (2usize, 43u64)] {
        let seed_dir = sweep_out.join(format!("ds_header/slim/plus_sig2/run_{idx:03}_{seed}"));
        let run_split =
            StratifiedSplit::load_from_file(&seed_dir.join("split.json")).expect("seed split.json");
        let shared_split = StratifiedSplit::load_from_file(
            &sweep_out.join(format!("splits/ds_header_seed{seed}.json")),
        )
        .expect("shared cls split");
        let result: RunResult =
            serde_json::from_slice(&fs::read(seed_dir.join("result.json")).unwrap()).unwrap();
        assert_eq!(run_split, shared_split);
        assert_eq!(run_split.split_seed, seed);
        assert_eq!(run_split.split_hash, result.split_hash);
    }

    // Deleting split.json from run_001_42 causes resume to repair only that run.
    let first_split_path = sweep_out.join("ds_header/slim/plus_sig2/run_001_42/split.json");
    fs::remove_file(&first_split_path).unwrap();
    let repaired = run_campaign(&sweep_cfg).expect("resume after removing split.json");
    assert_eq!(repaired.completed, 2);
    assert_eq!(repaired.skipped_existing, 1);
    let restored_split =
        StratifiedSplit::load_from_file(&first_split_path).expect("restored split.json");
    assert_eq!(restored_split.split_seed, 42);

    // 3. Minimal profile still creates no per-run folders.
    let min_out = tmp.path().join("cls_minimal");
    let mut min_cfg = sweep_cfg.clone();
    min_cfg.output_dir = min_out.clone();
    min_cfg.output = OutputConfig {
        numbered_runs: Some(true),
        ..OutputConfig::with_profile(OutputProfile::Minimal)
    };
    let min_report = run_campaign(&min_cfg).expect("minimal numbered sweep");
    assert_eq!(min_report.completed, 2);
    assert!(!min_out.join("ds_header").exists());
    assert!(!min_out.join("runs").exists());
}

#[test]
fn cli_version_and_analyze_and_summarize_campaign_work_across_minimal_and_derived_seeds() {
    let bin = worker_bin();
    for flag in ["--version", "-V"] {
        let out = Command::new(&bin)
            .arg(flag)
            .output()
            .expect("run slim_campaign --version");
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(
            stdout.trim(),
            concat!("slim_campaign ", env!("CARGO_PKG_VERSION"))
        );
    }

    let tmp = TempDir::new("analyze_minimal");
    let data = tmp.path().join("data");
    write_synthetic_regression_datasets(&data);
    let out_dir = tmp.path().join("out");

    // Multi-method Minimal campaign with empty model_seeds (auto-derived per method/variant)
    // and two datasets x two split_seeds => 4 paired observations per method pair.
    let cfg = CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "analyze_reg_minimal".into(),
        description: "Test paired analysis with derived model_seeds on Minimal profile".into(),
        task: TaskKind::Regression,
        data_dir: data.clone(),
        output_dir: out_dir.clone(),
        splits_dir: None,
        split_strategy: None,
        preprocessing: PreprocessingConfig::default(),
        execution: ExecutionConfig {
            mode: ExecutionMode::Threads,
            workers: 2,
            worker_timeout_secs: None,
            resume: false,
            max_retries: 0,
            enforce_single_thread_workers: true,
        },
        defaults: EvolutionaryDefaults {
            pop_size: 8,
            n_iter: 4,
            default_slim_max_depth: Some(9),
            default_gp_max_depth: 5,
            ..EvolutionaryDefaults::default()
        },
        output: OutputConfig::with_profile(OutputProfile::Minimal),
        experiments: vec![
            ExperimentGridSpec {
                id: "SLIM".into(),
                description: String::new(),
                datasets: vec!["reg_header".into(), "reg_noheader".into()],
                method: MethodKind::Slim,
                slim_variants: vec![SlimVersion::PlusSig2],
                objectives: vec![ObjectiveKind::Rmse],
                imbalance_treatments: Vec::new(),
                sigmas: Vec::new(),
                max_depths: Vec::new(),
                init_depths: vec![3],
                clamp_init_depth_to_max: false,
                p_inflates: Vec::new(),
                ms_uppers: Vec::new(),
                split_seeds: vec![42, 43],
                model_seeds: Vec::new(),
                pop_size_override: None,
                n_iter_override: None,
                reconstruct_override: None,
                preprocessing_override: None,
                early_stopping_override: None,
            },
            ExperimentGridSpec {
                id: "GSGP".into(),
                description: String::new(),
                datasets: vec!["reg_header".into(), "reg_noheader".into()],
                method: MethodKind::Gsgp,
                slim_variants: Vec::new(),
                objectives: vec![ObjectiveKind::Rmse],
                imbalance_treatments: Vec::new(),
                sigmas: Vec::new(),
                max_depths: Vec::new(),
                init_depths: vec![3],
                clamp_init_depth_to_max: false,
                p_inflates: Vec::new(),
                ms_uppers: Vec::new(),
                split_seeds: vec![42, 43],
                model_seeds: Vec::new(),
                pop_size_override: None,
                n_iter_override: None,
                reconstruct_override: None,
                preprocessing_override: None,
                early_stopping_override: None,
            },
            ExperimentGridSpec {
                id: "GP".into(),
                description: String::new(),
                datasets: vec!["reg_header".into(), "reg_noheader".into()],
                method: MethodKind::Gp,
                slim_variants: Vec::new(),
                objectives: vec![ObjectiveKind::Rmse],
                imbalance_treatments: Vec::new(),
                sigmas: Vec::new(),
                max_depths: Vec::new(),
                init_depths: vec![3],
                clamp_init_depth_to_max: false,
                p_inflates: Vec::new(),
                ms_uppers: Vec::new(),
                split_seeds: vec![42, 43],
                model_seeds: Vec::new(),
                pop_size_override: None,
                n_iter_override: None,
                reconstruct_override: None,
                preprocessing_override: None,
                early_stopping_override: None,
            },
        ],
    };

    let report = run_campaign(&cfg).expect("minimal campaign completes");
    assert_eq!(report.completed, 12);
    assert!(!out_dir.join("runs").exists());
    assert!(out_dir.join("analysis.json").is_file());
    assert!(out_dir.join("analysis.csv").is_file());

    let analysis: CampaignAnalysis =
        serde_json::from_slice(&fs::read(out_dir.join("analysis.json")).unwrap()).unwrap();
    assert_eq!(analysis.task, TaskKind::Regression);
    assert_eq!(analysis.primary_metric, "test_rmse");
    assert!(!analysis.higher_is_better);
    assert_eq!(analysis.groups.len(), 3);
    assert_eq!(analysis.pairwise.len(), 3);
    for g in &analysis.groups {
        assert_eq!(g.summary.n, 4);
    }
    for p in &analysis.pairwise {
        assert_eq!(p.n_pairs, 4);
        assert!(p.p_adjusted >= p.wilcoxon.p_value - 1e-15);
    }

    // Inject a non-Completed row into manifest.json and verify summarize_campaign skips it.
    let mut manifest: CampaignManifest =
        serde_json::from_slice(&fs::read(&report.manifest_path).unwrap()).unwrap();
    let mut failed_row = manifest.rows[0].clone();
    failed_row.run_id = "bogus_failed".into();
    failed_row.status = AttemptStatus::Failed;
    failed_row.key.split_seed = 999;
    manifest.rows.push(failed_row);
    fs::write(
        &report.manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    // Run `slim_campaign analyze` writing to a separate --out-dir.
    let custom_out = tmp.path().join("custom_analysis");
    let cli_analyze = Command::new(&bin)
        .args([
            "analyze",
            out_dir.to_str().unwrap(),
            "--out-dir",
            custom_out.to_str().unwrap(),
        ])
        .output()
        .expect("run slim_campaign analyze");
    assert!(
        cli_analyze.status.success(),
        "{}",
        String::from_utf8_lossy(&cli_analyze.stderr)
    );
    let reanalyzed = summarize_campaign(&out_dir).unwrap();
    assert_eq!(reanalyzed.groups.len(), 3);
    for g in &reanalyzed.groups {
        assert_eq!(g.summary.n, 4);
    }
    let csv = fs::read_to_string(custom_out.join("analysis.csv")).unwrap();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(
        lines[0],
        "group_a,group_b,metric,higher_is_better,n_pairs,n_nonzero,w_stat,p_value,p_adjusted,rank_biserial,median_diff,significant_05"
    );
}

#[test]
fn campaign_early_stopping_smote_reconstruct_false_gen0_and_resume_work_end_to_end() {
    let tmp = TempDir::new("early_stop_e2e");
    let data = tmp.path().join("data");
    write_synthetic_classification_datasets(&data);
    write_synthetic_regression_datasets(&data);

    // 1. Pre-SMOTE validation split + StandardScaler + strided per_gen + resume.
    let cls_out = tmp.path().join("cls_smote_es");
    let mut cls_cfg = SingleRunConfig::classification_template("ds_header", &data, &cls_out);
    cls_cfg.pop_size = 10;
    cls_cfg.n_iter = 10;
    cls_cfg.init_depth = 3;
    cls_cfg.algorithm = AlgorithmConfig::Slim {
        version: SlimVersion::PlusSig2,
        max_depth: Some(9),
        allow_shallow_max_depth: false,
        p_inflate: 0.3,
        ms_lower: 0.0,
        ms_upper: 1.0,
        copy_parent: true,
        reconstruct: true,
    };
    cls_cfg.preprocessing = PreprocessingConfig {
        scale_features: true,
        scale_targets: false,
        encode_minority_as_one: true,
        imbalance_treatment: ImbalanceTreatment::Smote,
        smote_k_neighbors: 3,
        ..PreprocessingConfig::default()
    };
    cls_cfg.early_stopping = EarlyStoppingConfig {
        validation_fraction: Some(0.25),
        patience: Some(2),
        min_delta: 1e6,
        target_fitness: None,
    };
    cls_cfg.output = OutputConfig {
        per_gen_stride: Some(2),
        ..OutputConfig::with_profile(OutputProfile::Full)
    };

    let res = execute_single_run(
        &cls_cfg,
        &slim_gsgp::campaign::SingleRunExecutionOptions::default(),
        None,
    )
    .expect("SMOTE + validation early-stopping run succeeds");
    assert_eq!(res.status, AttemptStatus::Completed, "{:?}", res.validation);
    assert!(res.early_stopped);
    assert_eq!(res.stop_reason, StopReason::PatienceExhausted);
    assert!(res.validation_fitness.is_some());
    assert!(res.best_generation.is_some());
    assert_eq!(res.last_generation, Some(2));

    let run_dir = cls_out.join("runs").join("ds_header").join(&res.run_id);
    let per_gen_text = fs::read_to_string(run_dir.join("per_gen.csv")).unwrap();
    let per_gen_lines: Vec<&str> = per_gen_text.lines().collect();
    // gens 0, 2 -> 2 data rows + 1 header
    assert_eq!(per_gen_lines.len(), 3);

    // Verify exact parity with manual pre-SMOTE split -> StandardScaler -> SMOTE -> SLIM.
    let raw_ds = load_dataset(&data.join("ds_header.csv")).unwrap();
    let (enc_y, _) = slim_gsgp::classification::encode_minority_as_one(&raw_ds.y).unwrap();
    let split =
        StratifiedSplit::load_from_file(&cls_out.join("splits/ds_header_seed42.json")).unwrap();
    let x_tr_raw = raw_ds.x.select_rows(&split.train_indices).unwrap();
    let y_tr_raw: Vec<f64> = split.train_indices.iter().map(|&i| enc_y[i]).collect();
    let x_te_raw = raw_ds.x.select_rows(&split.test_indices).unwrap();
    let key = cls_cfg.to_run_key().unwrap();
    let ((x_sub_raw, y_sub), (x_val_raw, y_val)) = slim_gsgp::split_train_validation(
        &x_tr_raw,
        &y_tr_raw,
        0.25,
        key.model_seed ^ 0x5641_4c49_445f_5350,
        true,
    )
    .unwrap();
    let scaler = slim_gsgp::classification::StandardScaler::fit(&x_sub_raw).unwrap();
    let x_sub_sc = scaler.transform(&x_sub_raw).unwrap();
    let x_val_sc = scaler.transform(&x_val_raw).unwrap();
    let x_te_sc = scaler.transform(&x_te_raw).unwrap();
    let (x_smote, y_smote) = slim_gsgp::classification::fit_resample_smote(
        &x_sub_sc,
        &y_sub,
        slim_gsgp::classification::SmoteConfig {
            k_neighbors: 3,
            seed: key.model_seed,
        },
    )
    .unwrap();
    let mut manual_cfg = cls_cfg.to_slim_config().unwrap();
    manual_cfg.early_stopping.validation_fraction = None;
    let (manual_elite, manual_stats) = slim_gsgp::slim_with_validation_and_observer_and_stats(
        &x_smote,
        &y_smote,
        Some((&x_val_sc, &y_val)),
        Some(&x_te_sc),
        None,
        &manual_cfg,
        false,
        |_, _| std::ops::ControlFlow::Continue(()),
    )
    .unwrap();
    assert_eq!(manual_stats.best_validation_fitness, res.validation_fitness);
    assert_eq!(
        manual_elite.predict(&x_te_sc).unwrap().len(),
        x_te_sc.n_rows()
    );

    // 2. Campaign resume skips completed early-stopped runs (including gen-0 stops)
    //    and rejects truncated non-early-stopped runs.
    let camp_out = tmp.path().join("camp_es_resume");
    let camp_cfg = CampaignConfig {
        schema_version: RUN_CONFIG_SCHEMA_VERSION,
        campaign_name: "es_resume_test".into(),
        description: String::new(),
        task: TaskKind::Regression,
        data_dir: data.clone(),
        output_dir: camp_out.clone(),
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
            default_gp_max_depth: 5,
            early_stopping: EarlyStoppingConfig {
                validation_fraction: None,
                patience: None,
                min_delta: 0.0,
                target_fitness: Some(1e6), // Triggers gen-0 stop!
            },
            ..EvolutionaryDefaults::default()
        },
        output: OutputConfig {
            per_gen_stride: Some(3),
            ..OutputConfig::with_profile(OutputProfile::Standard)
        },
        experiments: vec![ExperimentGridSpec {
            id: "GEN0_GP".into(),
            description: String::new(),
            datasets: vec!["reg_header".into()],
            method: MethodKind::Gp,
            slim_variants: Vec::new(),
            objectives: vec![ObjectiveKind::Rmse],
            imbalance_treatments: Vec::new(),
            sigmas: Vec::new(),
            max_depths: vec![Some(5)],
            init_depths: vec![3],
            clamp_init_depth_to_max: false,
            p_inflates: Vec::new(),
            ms_uppers: Vec::new(),
            split_seeds: vec![42],
            model_seeds: Vec::new(),
            pop_size_override: None,
            n_iter_override: None,
            reconstruct_override: None,
            preprocessing_override: None,
            early_stopping_override: None,
        }],
    };
    let rep1 = run_campaign(&camp_cfg).expect("gen-0 early stop campaign");
    assert_eq!(rep1.completed, 1);
    assert_eq!(rep1.skipped_existing, 0);

    let rep2 = run_campaign(&camp_cfg).expect("resume gen-0 early stop campaign");
    assert_eq!(rep2.completed, 1);
    assert_eq!(rep2.skipped_existing, 1);

    // 3. reconstruct = false + patience/target_fitness (without validation_fraction) captures last_test_scores!
    let norecon_out = tmp.path().join("norecon_es");
    let mut norecon_cfg = SingleRunConfig::regression_template("reg_header", &data, &norecon_out);
    norecon_cfg.pop_size = 8;
    norecon_cfg.n_iter = 6;
    norecon_cfg.init_depth = 3;
    norecon_cfg.algorithm = AlgorithmConfig::Gsgp {
        ms_lower: 0.0,
        ms_upper: 1.0,
        p_xo: 0.0,
        mutator: slim_gsgp::run_config::GsgpMutatorKind::StandardTwoTrees,
        reconstruct: false,
        clamp_semantics: true,
    };
    norecon_cfg.early_stopping = EarlyStoppingConfig {
        validation_fraction: None,
        patience: Some(2),
        min_delta: 1e6,
        target_fitness: None,
    };
    let norecon_res = execute_single_run(
        &norecon_cfg,
        &slim_gsgp::campaign::SingleRunExecutionOptions::default(),
        None,
    )
    .expect("reconstruct=false early stopping succeeds");
    assert_eq!(
        norecon_res.status,
        AttemptStatus::Completed,
        "{:?}",
        norecon_res.validation
    );
    assert!(norecon_res.early_stopped);
    assert_eq!(norecon_res.last_generation, Some(2));

    // validation_fraction + reconstruct = false is rejected as InvalidConfig.
    norecon_cfg.early_stopping.validation_fraction = Some(0.2);
    assert!(matches!(
        execute_single_run(
            &norecon_cfg,
            &slim_gsgp::campaign::SingleRunExecutionOptions::default(),
            None,
        ),
        Err(SlimError::InvalidConfig(_))
    ));
}

#[test]
fn legacy_v020_result_json_and_dataset_digest_parity() {
    let tmp = TempDir::new("legacy_and_digest");
    let csv_path = tmp.path().join("sample.csv");
    let raw_bytes = b"\xef\xbb\xbfx0,x1,y\n1.0,2.0,3.0\n4.0,5.0,6.0\n";
    fs::write(&csv_path, raw_bytes).unwrap();

    // Single-read DatasetCache digest matches direct SHA-256 of file bytes.
    let ds = load_dataset(&csv_path).unwrap();
    assert_eq!(ds.n_samples(), 2);
    let data = tmp.path().join("data");
    fs::create_dir_all(&data).unwrap();
    fs::write(data.join("sample.csv"), raw_bytes).unwrap();
    let out = tmp.path().join("out");
    let mut cfg = SingleRunConfig::regression_template("sample", &data, &out);
    cfg.pop_size = 6;
    cfg.n_iter = 2;
    cfg.init_depth = 2;
    cfg.algorithm = AlgorithmConfig::Gp {
        max_depth: 4,
        p_xo: 0.5,
        parsimony_coefficient: 0.0,
        lexicographic_parsimony: false,
    };
    cfg.test_fraction = 0.5;
    let res = execute_single_run(
        &cfg,
        &slim_gsgp::campaign::SingleRunExecutionOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(res.dataset_sha256, sha256_hex(raw_bytes));

    // Legacy v0.2.0 SummaryMetricsRow JSON without test_log_loss / test_brier_score deserializes with NaN defaults.
    let legacy_summary_json = r#"{
        "metrics": {
            "task": "binary_classification",
            "train_balanced_accuracy": 0.8,
            "test_balanced_accuracy": 0.75,
            "test_accuracy": 0.78,
            "test_roc_auc": 0.85,
            "test_average_precision": 0.82,
            "test_f1": 0.74,
            "test_mcc": 0.55,
            "test_ordinary_rmse": 0.35,
            "test_balanced_rmse": 0.37,
            "single_class": false,
            "train_saturation_share": 0.02
        },
        "nodes_count": 11,
        "depth": 4,
        "train_secs": 0.1,
        "total_secs": 0.15
    }"#;
    let summary_row: SummaryMetricsRow = serde_json::from_str(legacy_summary_json).unwrap();
    match summary_row.metrics {
        SummaryTaskMetrics::BinaryClassification {
            test_log_loss,
            test_brier_score,
            test_balanced_accuracy,
            ..
        } => {
            assert_eq!(test_balanced_accuracy, 0.75);
            assert!(test_log_loss.is_nan());
            assert!(test_brier_score.is_nan());
        }
        other => panic!("expected BinaryClassification, got {other:?}"),
    }

    // Legacy v0.2.0 RunResult JSON without early_stopped/stop_reason/best_generation/validation_fitness deserializes cleanly.
    let result_json_path = out
        .join("runs")
        .join("sample")
        .join(&res.run_id)
        .join("result.json");
    let mut val: serde_json::Value =
        serde_json::from_slice(&fs::read(result_json_path).unwrap()).unwrap();
    let obj = val.as_object_mut().unwrap();
    obj.remove("early_stopped");
    obj.remove("stop_reason");
    obj.remove("best_generation");
    obj.remove("validation_fitness");
    obj.remove("last_generation");
    let legacy_res: RunResult = serde_json::from_value(val).unwrap();
    assert!(!legacy_res.early_stopped);
    assert_eq!(legacy_res.stop_reason, StopReason::Completed);
    assert_eq!(legacy_res.best_generation, None);
    assert_eq!(legacy_res.validation_fitness, None);
    assert_eq!(legacy_res.last_generation, None);
    assert_eq!(legacy_res.target_scaler, None);
}

#[test]
fn v040_target_scaling_zero_leakage_reload_parity_and_analyze_metric_flag() {
    use slim_gsgp::{summarize_campaign_metric, TargetScaler};

    // 1. TargetScaler unit invariants (roundtrip + constant target).
    let ts = TargetScaler::fit(&[100.0, 110.0, 120.0, 130.0]).unwrap();
    assert!((ts.mean - 115.0).abs() < 1e-12);
    let scaled = ts.transform(&[100.0, 115.0, 130.0]).unwrap();
    assert!(scaled[1].abs() < 1e-12);
    let restored = ts.inverse_transform(&scaled).unwrap();
    for (a, b) in [100.0, 115.0, 130.0].iter().zip(restored.iter()) {
        assert!((a - b).abs() < 1e-11);
    }
    let const_ts = TargetScaler::fit(&[42.0, 42.0, 42.0]).unwrap();
    assert_eq!(const_ts.mean, 42.0);
    assert_eq!(const_ts.std, 1.0);
    assert_eq!(const_ts.transform(&[42.0]).unwrap(), vec![0.0]);
    assert_eq!(const_ts.inverse_transform(&[0.0]).unwrap(), vec![42.0]);

    // 2. End-to-end regression run with large target offset + scale_targets + validation early stopping + full reload parity.
    let tmp = TempDir::new("v040_scale_targets");
    let data = tmp.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let mut csv = String::from("x0,x1,y\n");
    for i in 0..40usize {
        let x0 = (i as f64) * 0.25;
        let x1 = ((i % 7) as f64) - 3.0;
        // Large offset (+1000) and wide scale (~200) that starves unscaled SLIM+SIG2 with ms_upper=1.
        let y = 1000.0 + 40.0 * x0 - 15.0 * x1;
        csv.push_str(&format!("{x0},{x1},{y}\n"));
    }
    fs::write(data.join("shifted.csv"), csv).unwrap();

    let out = tmp.path().join("out");
    let mut cfg = SingleRunConfig::regression_template("shifted", &data, &out);
    cfg.pop_size = 16;
    cfg.n_iter = 12;
    cfg.init_depth = 3;
    cfg.preprocessing.scale_features = true;
    cfg.preprocessing.scale_targets = true;
    cfg.early_stopping = EarlyStoppingConfig {
        validation_fraction: Some(0.2),
        patience: Some(6),
        min_delta: 0.0,
        target_fitness: None,
    };
    cfg.output = OutputConfig::with_profile(OutputProfile::Full);

    let res = execute_single_run(
        &cfg,
        &slim_gsgp::campaign::SingleRunExecutionOptions::default(),
        None,
    )
    .expect("scaled-target regression run succeeds");
    assert_eq!(res.status, AttemptStatus::Completed, "{:?}", res.validation);
    assert_eq!(res.model_summary.reloaded_match, Some(true));
    let recorded_ts = res.target_scaler.expect("target_scaler recorded");
    assert!((recorded_ts.mean - 1195.0).abs() < 150.0);
    assert!(recorded_ts.std > 10.0);

    // 3. Campaign with secondary_metrics and CLI `analyze --metric test_r2`.
    let camp_out = tmp.path().join("camp_out");
    let mut camp = CampaignConfig::regression_sweep_template(&data, &camp_out);
    camp.preprocessing.scale_features = true;
    camp.preprocessing.scale_targets = true;
    camp.execution.mode = ExecutionMode::Threads;
    camp.execution.workers = 2;
    camp.defaults.pop_size = 10;
    camp.defaults.n_iter = 5;
    camp.defaults.gp_lexicographic_parsimony = true;
    camp.defaults.gp_parsimony_coefficient = 1e-4;
    camp.output = OutputConfig::with_profile(OutputProfile::Minimal);
    for exp in &mut camp.experiments {
        exp.datasets = vec!["shifted".into()];
        exp.split_seeds = vec![42, 43];
        exp.init_depths = vec![3];
        if exp.method == MethodKind::Slim {
            exp.max_depths = vec![Some(9)];
        } else if exp.method == MethodKind::Gp {
            exp.max_depths = vec![Some(5)];
        }
    }

    let report = run_campaign(&camp).expect("v040 regression campaign completes");
    assert_eq!(report.completed, 8);

    let default_analysis = summarize_campaign(&camp_out).unwrap();
    assert_eq!(default_analysis.primary_metric, "test_rmse");
    let sec_names: Vec<&str> = default_analysis
        .secondary_metrics
        .iter()
        .map(|s| s.metric.as_str())
        .collect();
    assert_eq!(sec_names, vec!["test_r2", "test_mae"]);

    let r2_analysis = summarize_campaign_metric(&camp_out, Some("test_r2")).unwrap();
    assert_eq!(r2_analysis.primary_metric, "test_r2");
    assert!(r2_analysis.higher_is_better);

    let bin = worker_bin();
    let custom_out = tmp.path().join("r2_out");
    let cli = Command::new(&bin)
        .args([
            "analyze",
            camp_out.to_str().unwrap(),
            "--out-dir",
            custom_out.to_str().unwrap(),
            "--metric",
            "test_r2",
        ])
        .output()
        .expect("run slim_campaign analyze --metric test_r2");
    assert!(
        cli.status.success(),
        "{}",
        String::from_utf8_lossy(&cli.stderr)
    );
    let stdout = String::from_utf8_lossy(&cli.stdout);
    assert!(stdout.contains("primary_metric: test_r2 (higher_is_better=true)"));
    assert!(stdout.contains("secondary_metrics: 2"));
    let csv = fs::read_to_string(custom_out.join("analysis.csv")).unwrap();
    assert!(csv.contains(",test_r2,true,"));
}

#[test]
fn v05_classification_logloss_youden_smote_zero_leakage_and_validation() {
    use slim_gsgp::classification::{
        evaluate_binary_classification_at_threshold, predict_binary_from_scores_at_threshold,
        validate_full_run_metrics_at_threshold, RunValidationInput,
    };
    use slim_gsgp::ThresholdStrategy;

    let tmp = TempDir::new("v05_cls_youden");
    let data = tmp.path().join("data");
    fs::create_dir_all(&data).unwrap();

    // Imbalanced binary dataset (36 class-0, 14 class-1 -> 50 rows).
    let mut rows: Vec<(f64, f64, usize)> = Vec::with_capacity(50);
    for i in 0..50usize {
        let label = if i < 36 { 0 } else { 1 };
        let x0 = if label == 0 {
            -1.5 + (i as f64) * 0.05
        } else {
            0.6 + ((i - 36) as f64) * 0.1
        };
        let x1 = ((i % 5) as f64) * 0.2 - 0.4;
        rows.push((x0, x1, label));
    }
    let write_cls_csv = |path: &Path, items: &[(f64, f64, usize)]| {
        let mut s = String::from("x0,x1,y\n");
        for (x0, x1, y) in items {
            s.push_str(&format!("{x0},{x1},{y}\n"));
        }
        fs::write(path, s).unwrap();
    };
    write_cls_csv(&data.join("imb.csv"), &rows);

    // 1. FixedZeroFive leaves decision_threshold == None.
    let out_fixed = tmp.path().join("out_fixed");
    let mut cfg_fixed = SingleRunConfig::classification_template("imb", &data, &out_fixed);
    cfg_fixed.objective = ObjectiveKind::LogLoss;
    cfg_fixed.pop_size = 14;
    cfg_fixed.n_iter = 4;
    cfg_fixed.init_depth = 3;
    cfg_fixed.preprocessing.imbalance_treatment = ImbalanceTreatment::Smote;
    cfg_fixed.preprocessing.threshold_strategy = ThresholdStrategy::FixedZeroFive;
    cfg_fixed.output = OutputConfig::with_profile(OutputProfile::Full);

    let res_fixed = execute_single_run(
        &cfg_fixed,
        &slim_gsgp::campaign::SingleRunExecutionOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(res_fixed.status, AttemptStatus::Completed);
    assert_eq!(res_fixed.decision_threshold, None);

    // 2. Youden + BalancedLogLoss + SMOTE + validation early stopping fits threshold without leakage.
    let out_youden = tmp.path().join("out_youden");
    let mut cfg_youden = cfg_fixed.clone();
    cfg_youden.output_dir = out_youden.clone();
    cfg_youden.objective = ObjectiveKind::BalancedLogLoss;
    cfg_youden.preprocessing.threshold_strategy = ThresholdStrategy::Youden;
    cfg_youden.early_stopping = EarlyStoppingConfig {
        validation_fraction: Some(0.25),
        patience: Some(4),
        min_delta: 0.0,
        target_fitness: None,
    };

    let res_youden = execute_single_run(
        &cfg_youden,
        &slim_gsgp::campaign::SingleRunExecutionOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(
        res_youden.status,
        AttemptStatus::Completed,
        "{:?}",
        res_youden.validation
    );
    let thr = res_youden
        .decision_threshold
        .expect("Youden must record decision_threshold");
    assert!((0.0..=1.0).contains(&thr));
    assert_eq!(res_youden.model_summary.reloaded_match, Some(true));

    // Verify predictions.csv and metrics match thresholded evaluation.
    let run_dir = out_youden.join("runs").join("imb").join(&res_youden.run_id);
    let pred_csv = fs::read_to_string(run_dir.join("predictions.csv")).unwrap();
    let mut y_test = Vec::new();
    let mut raw_scores = Vec::new();
    let mut saved_preds = Vec::new();
    for line in pred_csv.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        y_test.push(cols[1].parse::<f64>().unwrap());
        raw_scores.push(cols[2].parse::<f64>().unwrap());
        saved_preds.push(cols[3].parse::<u8>().unwrap());
    }
    let sigma = cfg_youden.effective_sigma().unwrap();
    let expected_preds = predict_binary_from_scores_at_threshold(&raw_scores, sigma, thr).unwrap();
    assert_eq!(saved_preds, expected_preds);

    let (expected_test_metrics, _) =
        evaluate_binary_classification_at_threshold(&y_test, &raw_scores, sigma, thr).unwrap();
    let recorded_test = match &res_youden.metrics {
        slim_gsgp::campaign::TaskMetrics::BinaryClassification { test, .. } => test,
        _ => panic!("expected binary classification metrics"),
    };
    assert!(
        (recorded_test.balanced_accuracy - expected_test_metrics.balanced_accuracy).abs() < 1e-12
    );
    assert!((recorded_test.log_loss - expected_test_metrics.log_loss).abs() < 1e-12);

    let val_report = validate_full_run_metrics_at_threshold(
        &RunValidationInput {
            metrics: recorded_test,
            raw_scores: &raw_scores,
            saved_predictions: &saved_preds,
            n_test: y_test.len(),
            reloaded_predictions: Some(&expected_preds),
            last_generation: res_youden.last_generation,
            expected_generations: Some(cfg_youden.n_iter),
            early_stopped: res_youden.early_stopped,
        },
        None,
        None,
        Some(true),
        None,
        sigma,
        thr,
    );
    assert!(val_report.valid, "{:?}", val_report.failures);

    // 3. Zero test-label leakage: swapping a (0, 1) label pair inside test_indices leaves
    //    the stratified split and decision_threshold bit-identical when using the exact same split.
    let split = StratifiedSplit::load_from_file(&run_dir.join("split.json")).unwrap();
    let test_zero_idx = split
        .test_indices
        .iter()
        .copied()
        .find(|&idx| rows[idx].2 == 0)
        .expect("class 0 row in test split");
    let test_one_idx = split
        .test_indices
        .iter()
        .copied()
        .find(|&idx| rows[idx].2 == 1)
        .expect("class 1 row in test split");
    let mut perturbed_rows = rows.clone();
    perturbed_rows[test_zero_idx].2 = 1;
    perturbed_rows[test_one_idx].2 = 0;
    write_cls_csv(&data.join("imb.csv"), &perturbed_rows);
    let splits_dir = tmp.path().join("shared_splits");
    fs::create_dir_all(&splits_dir).unwrap();
    fs::copy(
        run_dir.join("split.json"),
        splits_dir.join("imb_seed42.json"),
    )
    .unwrap();
    let out_perturbed = tmp.path().join("out_perturbed");
    cfg_youden.output_dir = out_perturbed;
    cfg_youden.splits_dir = Some(splits_dir);
    let res_perturbed = execute_single_run(
        &cfg_youden,
        &slim_gsgp::campaign::SingleRunExecutionOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(
        res_perturbed.decision_threshold.unwrap().to_bits(),
        thr.to_bits(),
        "test-set label perturbation must never affect Youden threshold"
    );
}

#[test]
fn v05_campaign_analyze_friedman_split_aggregation_per_dataset_and_csv_compat() {
    let tmp = TempDir::new("v05_friedman_camp");
    let data = tmp.path().join("data");
    fs::create_dir_all(&data).unwrap();

    // Two heterogeneous-scale regression datasets (~1 vs ~1000).
    let mut small_csv = String::from("x0,x1,y\n");
    let mut large_csv = String::from("x0,x1,y\n");
    for i in 0..24usize {
        let x0 = (i as f64) * 0.25 - 2.5;
        let x1 = ((i % 6) as f64) * 0.3 - 0.8;
        let y_small = 1.5 * x0 - 0.5 * x1 + 0.5;
        let y_large = 1000.0 * y_small + 500.0;
        small_csv.push_str(&format!("{x0},{x1},{y_small}\n"));
        large_csv.push_str(&format!("{x0},{x1},{y_large}\n"));
    }
    fs::write(data.join("ds_small.csv"), small_csv).unwrap();
    fs::write(data.join("ds_large.csv"), large_csv).unwrap();

    let out_dir = tmp.path().join("out");
    let mut cfg = CampaignConfig::regression_sweep_template(&data, &out_dir);
    cfg.execution.mode = ExecutionMode::Threads;
    cfg.execution.workers = 2;
    cfg.defaults.pop_size = 8;
    cfg.defaults.n_iter = 3;
    cfg.output = OutputConfig::with_profile(OutputProfile::Minimal);
    for exp in &mut cfg.experiments {
        exp.datasets = vec!["ds_small".into(), "ds_large".into()];
        exp.split_seeds = vec![42, 43];
        exp.model_seeds = vec![1, 2];
        exp.init_depths = vec![3];
        if exp.method == MethodKind::Slim {
            exp.slim_variants = vec![SlimVersion::PlusSig2];
            exp.max_depths = vec![Some(9)];
        } else if exp.method == MethodKind::Gp {
            exp.max_depths = vec![Some(5)];
        }
    }

    let report = run_campaign(&cfg).expect("multi-seed campaign completes");
    assert_eq!(report.completed, 24);

    let analysis: CampaignAnalysis =
        serde_json::from_slice(&fs::read(out_dir.join("analysis.json")).unwrap()).unwrap();
    assert_eq!(analysis.groups.len(), 3);
    // Raw pairwise concatenates 2 datasets * 2 splits * 2 model_seeds = 8 pairs.
    for p in &analysis.pairwise {
        assert_eq!(p.n_pairs, 8);
    }
    // Split-aggregated pairwise eliminates model_seed pseudoreplication: 2 datasets * 2 splits = 4 pairs.
    assert_eq!(analysis.split_aggregated_pairwise.len(), 3);
    for p in &analysis.split_aggregated_pairwise {
        assert_eq!(p.n_pairs, 4);
    }

    // Friedman omnibus test over the 4 complete (dataset, split_seed) blocks x 3 methods.
    let fr = analysis
        .friedman
        .as_ref()
        .expect("friedman analysis populated");
    assert_eq!(fr.result.n_blocks, 4);
    assert_eq!(fr.result.n_methods, 3);
    assert_eq!(fr.groups.len(), 3);
    assert_eq!(fr.method_ranks.len(), 3);
    let rank_sum: f64 = fr.result.avg_ranks.iter().sum();
    assert!((rank_sum - 6.0).abs() < 1e-12);
    for mr in &fr.method_ranks {
        assert_eq!(mr.wins + mr.ties + mr.losses, 4);
    }

    // Per-dataset summaries isolate the heterogeneous target scales (~1 vs ~1000).
    assert_eq!(analysis.per_dataset.len(), 2);
    let ds_large = analysis
        .per_dataset
        .iter()
        .find(|d| d.dataset == "ds_large")
        .unwrap();
    let ds_small = analysis
        .per_dataset
        .iter()
        .find(|d| d.dataset == "ds_small")
        .unwrap();
    assert!(ds_large.groups[0].summary.median > ds_small.groups[0].summary.median * 100.0);

    // Secondary metrics also carry split_aggregated_pairwise, friedman, and per_dataset.
    assert!(!analysis.secondary_metrics.is_empty());
    for sec in &analysis.secondary_metrics {
        assert_eq!(sec.split_aggregated_pairwise.len(), 3);
        assert!(sec.friedman.is_some());
        assert_eq!(sec.per_dataset.len(), 2);
    }

    // analysis.csv remains strictly 12-column backwards compatible.
    let csv = fs::read_to_string(out_dir.join("analysis.csv")).unwrap();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 4);
    for line in &lines {
        assert_eq!(
            line.split(',').count(),
            12,
            "expected 12 CSV columns: {line}"
        );
    }

    // CLI `analyze` prints Friedman and split-aggregated pairwise sections.
    let bin = worker_bin();
    let cli = Command::new(&bin)
        .args(["analyze", out_dir.to_str().unwrap()])
        .output()
        .expect("run slim_campaign analyze");
    assert!(
        cli.status.success(),
        "{}",
        String::from_utf8_lossy(&cli.stderr)
    );
    let stdout = String::from_utf8_lossy(&cli.stdout);
    assert!(stdout.contains("split_aggregated_pairwise"));
    assert!(stdout.contains("friedman:"));
}

/// Two-experiment regression campaign (SLIM and GP on one dataset) for filtered-run tests.
fn two_slice_campaign(root: &Path, n_iter: usize) -> CampaignConfig {
    let data_dir = root.join("data");
    write_synthetic_regression_datasets(&data_dir);
    let mut cfg = build_regression_campaign(
        &data_dir,
        &root.join("out"),
        ExecutionMode::Threads,
        OutputConfig::with_profile(OutputProfile::Minimal),
    );
    cfg.defaults.n_iter = n_iter;
    cfg.experiments = vec![
        ExperimentGridSpec {
            datasets: vec!["reg_header".into()],
            slim_variants: vec![SlimVersion::PlusSig2],
            objectives: vec![ObjectiveKind::Rmse],
            split_seeds: vec![1, 2, 3],
            ..empty_grid("S", MethodKind::Slim)
        },
        ExperimentGridSpec {
            datasets: vec!["reg_header".into()],
            objectives: vec![ObjectiveKind::Rmse],
            max_depths: vec![Some(6)],
            init_depths: vec![4],
            split_seeds: vec![1, 2, 3],
            ..empty_grid("G", MethodKind::Gp)
        },
    ];
    cfg
}

fn run_slice(cfg: &CampaignConfig, id: &str) -> slim_gsgp::campaign::CampaignReport {
    let filter = slim_gsgp::RunFilter {
        experiments: vec![id.into()],
        ..Default::default()
    };
    slim_gsgp::campaign::run_campaign_filtered(cfg, &filter, &CampaignRunnerOptions::default())
        .expect("filtered run")
}

fn read_manifest(out_dir: &Path) -> CampaignManifest {
    serde_json::from_str(&fs::read_to_string(out_dir.join("manifest.json")).unwrap()).unwrap()
}

fn count_status(manifest: &CampaignManifest, status: AttemptStatus) -> usize {
    manifest.rows.iter().filter(|r| r.status == status).count()
}

#[test]
fn filtered_run_marks_rows_made_with_other_settings() {
    let tmp = TempDir::new("slice_stale");
    let out = tmp.path().join("out");
    let old = two_slice_campaign(tmp.path(), 2);
    let new = two_slice_campaign(tmp.path(), 4);

    run_slice(&old, "S");
    for _ in 0..2 {
        run_slice(&new, "G");
        let manifest = read_manifest(&out);
        assert_eq!(manifest.rows.len(), 6);
        assert_eq!(count_status(&manifest, AttemptStatus::Completed), 3);
        assert_eq!(
            count_status(&manifest, AttemptStatus::ConfigurationMismatch),
            3
        );
        // The mismatch must survive the ledger overlay that `status` and `analyze` apply.
        let status = load_campaign_status(&out).unwrap();
        assert_eq!(status.status_counts["CONFIGURATION_MISMATCH"], 3);
        assert!(summarize_campaign(&out).unwrap().pairwise.is_empty());
    }
    // Repeating the filtered run does not add more mismatch records.
    let records = read_attempt_records(&out.join("attempts.jsonl"));
    assert_eq!(records.len(), 3 + 3 + 3);

    // Restoring the settings and running the same filter accepts the rows again.
    assert_eq!(run_slice(&old, "S").skipped_existing, 3);
}

#[test]
fn filtered_run_keeps_finished_rows_of_interrupted_and_parallel_runs() {
    let tmp = TempDir::new("slice_merge");
    let out = tmp.path().join("out");
    let cfg = two_slice_campaign(tmp.path(), 2);
    run_slice(&cfg, "G");

    // A killed coordinator leaves finished fits in the ledger but not in the manifest.
    let mut manifest = read_manifest(&out);
    for row in &mut manifest.rows {
        row.status = AttemptStatus::Submitted;
        row.latest_attempt = 0;
        row.summary = None;
    }
    fs::write(
        out.join("manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    run_slice(&cfg, "S");
    let manifest = read_manifest(&out);
    assert_eq!(count_status(&manifest, AttemptStatus::Completed), 6);
    assert!(manifest.rows.iter().all(|r| r.summary.is_some()));

    // Parallel filtered runs in one folder keep the rows of both, whichever ends last.
    for round in 0..5 {
        let mut cfg = cfg.clone();
        cfg.output_dir = tmp.path().join(format!("parallel{round}"));
        cfg.splits_dir = Some(out.join("splits"));
        std::thread::scope(|s| {
            s.spawn(|| run_slice(&cfg, "S"));
            s.spawn(|| run_slice(&cfg, "G"));
        });
        let manifest = read_manifest(&cfg.output_dir);
        assert_eq!(count_status(&manifest, AttemptStatus::Completed), 6);
        let csv = fs::read_to_string(cfg.output_dir.join("results.csv")).unwrap();
        assert_eq!(csv.lines().count(), 7);
        assert!(!cfg.output_dir.join("manifest.lock").exists());
    }
}

#[test]
fn resume_skips_cut_off_ledger_line_but_rejects_other_damage() {
    let tmp = TempDir::new("torn_ledger");
    let out = tmp.path().join("out");
    let cfg = two_slice_campaign(tmp.path(), 2);
    run_campaign(&cfg).unwrap();

    let ledger = out.join("attempts.jsonl");
    let full = fs::read(&ledger).unwrap();
    fs::write(&ledger, &full[..full.len() - 40]).unwrap();
    fs::remove_file(out.join("manifest.json")).unwrap();

    // Without a manifest every run is fitted again, which appends after the cut-off line.
    let report = run_campaign(&cfg).unwrap();
    assert_eq!(report.completed, 6);
    let status = load_campaign_status(&out).unwrap();
    assert_eq!(status.total_attempts, 5 + 6);

    fs::write(&ledger, b"not json\n").unwrap();
    assert!(matches!(
        run_campaign(&cfg),
        Err(SlimError::Serialization(_))
    ));
}

#[test]
fn restored_config_reuses_finished_early_stopped_runs() {
    let tmp = TempDir::new("restore_early_stopped");
    let mut cfg = two_slice_campaign(tmp.path(), 10);
    cfg.output.save_per_gen = Some(true);
    cfg.defaults.early_stopping = EarlyStoppingConfig {
        patience: Some(1),
        min_delta: 1e6,
        ..EarlyStoppingConfig::default()
    };
    assert_eq!(run_campaign(&cfg).unwrap().completed, 6);

    let mut changed = cfg.clone();
    changed.defaults.n_iter = 11;
    assert_eq!(run_campaign(&changed).unwrap().configuration_mismatch, 6);
    assert_eq!(run_campaign(&cfg).unwrap().skipped_existing, 6);
}

#[test]
fn scaled_targets_report_and_compare_fitness_in_original_units() {
    let tmp = TempDir::new("scaled_units");
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(&data_dir).unwrap();
    let mut csv = String::from("x0,x1,y\n");
    for i in 0..60 {
        let t = i as f64 * 0.21;
        let (a, b) = (t.sin() * 2.0, (t * 0.7).cos());
        csv.push_str(&format!("{a},{b},{}\n", 5000.0 + 1000.0 * (a * b + a)));
    }
    fs::write(data_dir.join("big.csv"), csv).unwrap();

    let run = |label: &str, edit: &dyn Fn(&mut SingleRunConfig)| {
        let mut cfg =
            SingleRunConfig::regression_template("big", &data_dir, tmp.path().join(label));
        cfg.pop_size = 20;
        cfg.n_iter = 6;
        cfg.preprocessing.scale_targets = true;
        cfg.output = OutputConfig {
            per_gen_precision: Some(17),
            ..OutputConfig::with_profile(OutputProfile::Standard)
        };
        edit(&mut cfg);
        let text = serde_json::to_string(&cfg).unwrap();
        let ConfigRunOutput::Single(res) = run_from_config_str(&text).unwrap() else {
            panic!("expected a single run");
        };
        assert_eq!(res.status, AttemptStatus::Completed, "{:?}", res.validation);
        let dir = tmp.path().join(label).join(
            res.artifact_dir
                .clone()
                .unwrap_or_else(|| format!("runs/big/{}", res.run_id)),
        );
        let per_gen = fs::read_to_string(dir.join("per_gen.csv")).unwrap();
        let last_objective: f64 = per_gen
            .lines()
            .last()
            .and_then(|l| l.split(',').nth(1))
            .unwrap()
            .parse()
            .unwrap();
        let saved = fs::read_to_string(dir.join("result.json")).unwrap();
        (*res, last_objective, saved)
    };
    let train = |res: &RunResult| match &res.metrics {
        slim_gsgp::campaign::TaskMetrics::Regression { train, .. } => train.clone(),
        _ => panic!("expected regression metrics"),
    };

    for objective in [
        ObjectiveKind::Rmse,
        ObjectiveKind::Mse,
        ObjectiveKind::Mae,
        ObjectiveKind::R2,
    ] {
        let (res, last, _) = run(objective.as_str(), &|c| c.objective = objective);
        let m = train(&res);
        let expected = match objective {
            ObjectiveKind::Rmse => m.rmse,
            ObjectiveKind::Mse => m.rmse * m.rmse,
            ObjectiveKind::Mae => m.mae,
            _ => m.r2,
        };
        assert!(
            (last - expected).abs() <= 1e-9 * expected.abs().max(1.0),
            "{objective:?}: per_gen {last}, final {expected}"
        );
    }

    // A target in original units is not met by a standardized error of about 1.
    let (res, _, saved) = run("strict", &|c| c.early_stopping.target_fitness = Some(10.0));
    assert!(!res.early_stopped);
    let saved: serde_json::Value = serde_json::from_str(&saved).unwrap();
    assert_eq!(saved["config"]["early_stopping"]["target_fitness"], 10.0);
    let (res, _, _) = run("loose", &|c| c.early_stopping.target_fitness = Some(1e5));
    assert_eq!(res.stop_reason, StopReason::TargetReached);

    let (res, _, _) = run("validation", &|c| {
        c.early_stopping.validation_fraction = Some(0.3);
    });
    assert!(res.validation_fitness.unwrap() > 20.0, "{res:?}");
}

#[test]
fn huge_generation_limit_with_target_does_not_abort() {
    let tmp = TempDir::new("huge_n_iter");
    let data_dir = tmp.path().join("data");
    write_synthetic_regression_datasets(&data_dir);
    let mut cfg =
        SingleRunConfig::regression_template("reg_header", &data_dir, tmp.path().join("out"));
    cfg.pop_size = 8;
    cfg.n_iter = 1_000_000_000_000_000_000;
    cfg.early_stopping.target_fitness = Some(1e9);
    let res = execute_single_run(
        &cfg,
        &slim_gsgp::campaign::SingleRunExecutionOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(res.stop_reason, StopReason::TargetReached);
}

#[test]
fn jump_in_last_column_is_data_and_skipped_id_is_header() {
    let tmp = TempDir::new("index_header");
    let path = tmp.path().join("t.csv");
    for (first, is_header) in [
        ("1,2,3,10", false),
        ("1,2,3,6", false),
        ("1,2,3,5", true),
        ("0,1,2,3", true),
    ] {
        fs::write(&path, format!("{first}\n5,6,7,8\n")).unwrap();
        assert_eq!(
            slim_gsgp::campaign::detect_csv_has_header(&path).unwrap(),
            is_header,
            "{first}"
        );
    }
}

#[test]
fn interrupted_rerun_does_not_take_over_results_of_old_settings() {
    let tmp = TempDir::new("rerun_interrupted");
    let out = tmp.path().join("out");
    run_slice(&two_slice_campaign(tmp.path(), 2), "S");

    // A read-only ledger stops the rerun after the manifest is written and before any fit.
    let new = two_slice_campaign(tmp.path(), 4);
    let mut rerun = new.clone();
    rerun.execution.resume = false;
    let filter = slim_gsgp::RunFilter {
        experiments: vec!["S".into()],
        ..Default::default()
    };
    let ledger = out.join("attempts.jsonl");
    let writable = fs::metadata(&ledger).unwrap().permissions();
    let mut read_only = writable.clone();
    read_only.set_readonly(true);
    fs::set_permissions(&ledger, read_only).unwrap();
    let options = CampaignRunnerOptions::default();
    slim_gsgp::campaign::run_campaign_filtered(&rerun, &filter, &options).unwrap_err();
    fs::set_permissions(&ledger, writable).unwrap();

    run_slice(&new, "G");
    let manifest = read_manifest(&out);
    assert_eq!(count_status(&manifest, AttemptStatus::Completed), 3);
    assert_eq!(count_status(&manifest, AttemptStatus::Submitted), 3);
    // The interrupted fits run now instead of being skipped with the old metrics.
    assert_eq!(run_slice(&new, "S").skipped_existing, 0);
}
