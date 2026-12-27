use slim_gsgp::classification::{derive_model_seed_31bit, sha256_hex};
use slim_gsgp::run_config::{
    AlgorithmConfig, CampaignConfig, ConfigDocument, EvolutionaryDefaults, ExecutionConfig,
    ExecutionMode, ExperimentGridSpec, GsgpMutatorKind, ImbalanceTreatment, MethodKind,
    ObjectiveKind, OutputConfig, OutputProfile, PreprocessingConfig, ResolvedOutputConfig, RunKey,
    SingleRunConfig, SplitStrategy, TaskKind, RUN_CONFIG_SCHEMA_VERSION,
};
use slim_gsgp::{
    gp, gsgp, slim, FitnessKind, FitnessMetric, FunctionOp, GsgpMutator, InitializerKind, LogLevel,
    Matrix, SlimError, SlimVersion,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "slim_gsgp_run_config_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn synthetic_regression_dataset() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let x_train = Matrix::from_rows(&[
        vec![1.0, 2.0, -0.5],
        vec![2.0, 1.0, 0.25],
        vec![3.0, 4.0, -1.0],
        vec![4.0, 3.0, 0.5],
        vec![5.0, 2.0, 1.0],
        vec![6.0, 5.0, -0.25],
    ])
    .unwrap();
    let y_train = vec![3.5, 4.25, 8.0, 8.5, 11.0, 15.75];

    let x_test = Matrix::from_rows(&[
        vec![1.5, 2.5, 0.0],
        vec![3.5, 2.0, -0.5],
        vec![5.5, 4.0, 0.5],
    ])
    .unwrap();
    let y_test = vec![5.5, 8.5, 14.5];

    (x_train, y_train, x_test, y_test)
}

fn synthetic_binary_dataset() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let x_train = Matrix::from_rows(&[
        vec![-2.0, -1.0, 0.5],
        vec![-1.5, -0.5, 0.2],
        vec![-1.0, -0.2, 0.1],
        vec![-0.8, -0.4, 0.3],
        vec![1.0, 0.8, -0.2],
        vec![1.5, 1.2, -0.4],
        vec![2.0, 1.5, -0.5],
        vec![2.5, 1.8, -0.7],
    ])
    .unwrap();
    let y_train = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];

    let x_test = Matrix::from_rows(&[
        vec![-1.8, -0.7, 0.4],
        vec![-0.9, -0.3, 0.2],
        vec![1.2, 0.9, -0.3],
        vec![2.2, 1.6, -0.6],
    ])
    .unwrap();
    let y_test = vec![0.0, 0.0, 1.0, 1.0];

    (x_train, y_train, x_test, y_test)
}

#[test]
fn enums_display_from_str_and_objective_fitness_conversion() {
    assert_eq!(RUN_CONFIG_SCHEMA_VERSION, 1);

    assert_eq!(TaskKind::default(), TaskKind::Regression);
    assert_eq!(TaskKind::Regression.as_str(), "regression");
    assert_eq!(
        TaskKind::BinaryClassification.as_str(),
        "binary_classification"
    );
    assert!(TaskKind::Regression.is_regression());
    assert!(!TaskKind::Regression.is_classification());
    assert!(TaskKind::BinaryClassification.is_classification());
    assert_eq!(
        TaskKind::Regression.default_split_strategy(),
        SplitStrategy::Random
    );
    assert_eq!(
        TaskKind::BinaryClassification.default_split_strategy(),
        SplitStrategy::Stratified
    );
    assert_eq!(
        "REGRESSION".parse::<TaskKind>().unwrap(),
        TaskKind::Regression
    );
    assert_eq!(
        "binary_classification".parse::<TaskKind>().unwrap(),
        TaskKind::BinaryClassification
    );
    assert!("multiclass".parse::<TaskKind>().is_err());

    assert_eq!(MethodKind::Slim.as_str(), "slim");
    assert_eq!(MethodKind::Gsgp.as_str(), "gsgp");
    assert_eq!(MethodKind::Gp.as_str(), "gp");
    assert_eq!("slim".parse::<MethodKind>().unwrap(), MethodKind::Slim);
    assert_eq!("GSGP".parse::<MethodKind>().unwrap(), MethodKind::Gsgp);
    assert_eq!("gp".parse::<MethodKind>().unwrap(), MethodKind::Gp);
    assert!("rf".parse::<MethodKind>().is_err());

    let reg_cases = [
        (ObjectiveKind::Rmse, "rmse", true, FitnessKind::Rmse),
        (ObjectiveKind::Mse, "mse", true, FitnessKind::Mse),
        (ObjectiveKind::Mae, "mae", true, FitnessKind::Mae),
        (ObjectiveKind::MaeInt, "mae_int", true, FitnessKind::MaeInt),
        (ObjectiveKind::R2, "r2", false, FitnessKind::R2),
    ];
    for (obj, name, min, expected_kind) in reg_cases {
        assert_eq!(obj.as_str(), name);
        assert_eq!(obj.to_string(), name);
        assert_eq!(name.to_uppercase().parse::<ObjectiveKind>().unwrap(), obj);
        assert!(obj.is_regression());
        assert!(!obj.is_classification());
        assert_eq!(obj.default_minimization(), min);
        assert!(matches!(
            obj.to_fitness_metric(None).unwrap(),
            FitnessMetric::Builtin(k) if k == expected_kind
        ));
        assert!(matches!(
            obj.to_fitness_metric(Some(1.0)),
            Err(SlimError::InvalidConfig(_))
        ));
    }

    assert_eq!(
        ObjectiveKind::BalancedSigmoidRmse.as_str(),
        "balanced_sigmoid_rmse"
    );
    assert_eq!(ObjectiveKind::SigmoidRmse.as_str(), "sigmoid_rmse");
    assert!(ObjectiveKind::BalancedSigmoidRmse.is_classification());
    assert!(ObjectiveKind::SigmoidRmse.is_classification());
    assert!(ObjectiveKind::BalancedSigmoidRmse.default_minimization());
    assert!(ObjectiveKind::SigmoidRmse.default_minimization());
    assert!(matches!(
        ObjectiveKind::BalancedSigmoidRmse
            .to_fitness_metric(Some(0.25))
            .unwrap(),
        FitnessMetric::BalancedSigmoidRmse { sigma } if sigma == 0.25
    ));
    assert!(matches!(
        ObjectiveKind::SigmoidRmse
            .to_fitness_metric(Some(1.5))
            .unwrap(),
        FitnessMetric::SigmoidRmse { sigma } if sigma == 1.5
    ));
    assert!(ObjectiveKind::BalancedSigmoidRmse
        .to_fitness_metric(None)
        .is_err());
    assert!(ObjectiveKind::BalancedSigmoidRmse
        .to_fitness_metric(Some(0.0))
        .is_err());
    assert!(ObjectiveKind::SigmoidRmse
        .to_fitness_metric(Some(f64::NAN))
        .is_err());
    assert!("huber".parse::<ObjectiveKind>().is_err());

    assert_eq!(SplitStrategy::Random.as_str(), "random");
    assert_eq!(SplitStrategy::Stratified.as_str(), "stratified");
    assert_eq!(
        "RANDOM".parse::<SplitStrategy>().unwrap(),
        SplitStrategy::Random
    );
    assert_eq!(
        "stratified".parse::<SplitStrategy>().unwrap(),
        SplitStrategy::Stratified
    );
    assert!("kfold".parse::<SplitStrategy>().is_err());

    assert_eq!(ImbalanceTreatment::default(), ImbalanceTreatment::None);
    assert_eq!(ImbalanceTreatment::None.as_str(), "none");
    assert_eq!(ImbalanceTreatment::Smote.as_str(), "smote");
    assert_eq!(
        "smote".parse::<ImbalanceTreatment>().unwrap(),
        ImbalanceTreatment::Smote
    );

    assert_eq!(ExecutionMode::default(), ExecutionMode::Multiprocess);
    assert_eq!(ExecutionMode::Multiprocess.as_str(), "multiprocess");
    assert_eq!(ExecutionMode::Threads.as_str(), "threads");
    assert_eq!(
        "threads".parse::<ExecutionMode>().unwrap(),
        ExecutionMode::Threads
    );

    assert_eq!(OutputProfile::default(), OutputProfile::Standard);
    assert_eq!(OutputProfile::Minimal.as_str(), "minimal");
    assert_eq!(OutputProfile::Standard.as_str(), "standard");
    assert_eq!(OutputProfile::Full.as_str(), "full");
    assert_eq!(
        "FULL".parse::<OutputProfile>().unwrap(),
        OutputProfile::Full
    );
    assert!("verbose".parse::<OutputProfile>().is_err());

    assert_eq!(
        GsgpMutatorKind::default(),
        GsgpMutatorKind::StandardTwoTrees
    );
    let mut_cases = [
        (
            GsgpMutatorKind::StandardTwoTrees,
            "standard_two_trees",
            GsgpMutator::StandardTwoTrees,
        ),
        (
            GsgpMutatorKind::ProductTwoTrees,
            "product_two_trees",
            GsgpMutator::ProductTwoTrees,
        ),
        (
            GsgpMutatorKind::StandardOneTree,
            "standard_one_tree",
            GsgpMutator::StandardOneTree,
        ),
        (
            GsgpMutatorKind::ProductOneTree,
            "product_one_tree",
            GsgpMutator::ProductOneTree,
        ),
    ];
    for (kind, name, expected_rt) in mut_cases {
        assert_eq!(kind.as_str(), name);
        assert_eq!(kind.to_string(), name);
        assert_eq!(name.parse::<GsgpMutatorKind>().unwrap(), kind);
        assert_eq!(kind.to_gsgp_mutator(), expected_rt);
        assert_eq!(GsgpMutator::from(kind), expected_rt);
        assert_eq!(GsgpMutatorKind::from(expected_rt), kind);
    }
    assert!("invalid".parse::<GsgpMutatorKind>().is_err());
}

#[test]
fn output_config_profiles_overrides_and_validation() {
    let min_res = OutputConfig::with_profile(OutputProfile::Minimal)
        .resolved()
        .unwrap();
    assert_eq!(
        min_res,
        ResolvedOutputConfig {
            profile: OutputProfile::Minimal,
            save_result_json: false,
            save_predictions: false,
            save_per_gen: false,
            per_gen_stride: 1,
            per_gen_precision: Some(6),
            predictions_precision: None,
            save_model: false,
            validate_reloaded_model: false,
            compact_json: true,
            shard_by_dataset: true,
            write_summary_csv: true,
        }
    );

    let std_res = OutputConfig::default().resolved().unwrap();
    assert_eq!(std_res.profile, OutputProfile::Standard);
    assert!(std_res.save_result_json);
    assert!(std_res.save_predictions);
    assert!(std_res.save_per_gen);
    let no_history = OutputConfig {
        save_per_gen: Some(false),
        ..OutputConfig::default()
    };
    assert!(!no_history.resolved().unwrap().save_per_gen);
    assert!(!std_res.save_model);
    assert!(!std_res.validate_reloaded_model);
    assert!(std_res.compact_json);
    assert!(std_res.shard_by_dataset);
    assert!(std_res.write_summary_csv);
    assert_eq!(std_res.per_gen_stride, 1);
    assert_eq!(std_res.per_gen_precision, Some(6));
    assert_eq!(std_res.predictions_precision, None);

    let full_res = OutputConfig::with_profile(OutputProfile::Full)
        .resolved()
        .unwrap();
    assert!(full_res.save_result_json);
    assert!(full_res.save_predictions);
    assert!(full_res.save_per_gen);
    assert!(full_res.save_model);
    assert!(full_res.validate_reloaded_model);

    // Turning off save_model on Full automatically turns off validate_reloaded_model.
    let full_no_model = OutputConfig {
        profile: OutputProfile::Full,
        save_model: Some(false),
        per_gen_stride: Some(10),
        per_gen_precision: Some(4),
        predictions_precision: Some(8),
        compact_json: Some(false),
        shard_by_dataset: Some(false),
        write_summary_csv: Some(false),
        ..OutputConfig::default()
    };
    let resolved = full_no_model.resolved().unwrap();
    assert!(!resolved.save_model);
    assert!(!resolved.validate_reloaded_model);
    assert_eq!(resolved.per_gen_stride, 10);
    assert_eq!(resolved.per_gen_precision, Some(4));
    assert_eq!(resolved.predictions_precision, Some(8));
    assert!(!resolved.compact_json);
    assert!(!resolved.shard_by_dataset);
    assert!(!resolved.write_summary_csv);

    // Clean compact JSON serialization for default OutputConfig.
    let default_json = serde_json::to_string(&OutputConfig::default()).unwrap();
    assert_eq!(default_json, r#"{"profile":"standard"}"#);
    assert_eq!(
        serde_json::from_str::<OutputConfig>(&default_json).unwrap(),
        OutputConfig::default()
    );

    // Invalid stride and precision bounds rejected.
    let bad_stride = OutputConfig {
        per_gen_stride: Some(0),
        ..OutputConfig::default()
    };
    assert!(matches!(
        bad_stride.resolved(),
        Err(SlimError::InvalidConfig(_))
    ));
    for bad_prec in [0, 18, 99] {
        let bad_pg = OutputConfig {
            per_gen_precision: Some(bad_prec),
            ..OutputConfig::default()
        };
        assert!(matches!(
            bad_pg.resolved(),
            Err(SlimError::InvalidConfig(_))
        ));
        let bad_pr = OutputConfig {
            predictions_precision: Some(bad_prec),
            ..OutputConfig::default()
        };
        assert!(matches!(
            bad_pr.resolved(),
            Err(SlimError::InvalidConfig(_))
        ));
    }
    // Boundary precisions 1 and 17 accepted.
    let edge_prec = OutputConfig {
        per_gen_precision: Some(17),
        predictions_precision: Some(1),
        ..OutputConfig::default()
    };
    let edge_res = edge_prec.resolved().unwrap();
    assert_eq!(edge_res.per_gen_precision, Some(17));
    assert_eq!(edge_res.predictions_precision, Some(1));
}

#[test]
fn single_run_templates_minimal_json_tagged_algorithms_and_roundtrip() {
    let dir = TempDirGuard::new("single_roundtrip");

    // 1. Regression template save/load roundtrip.
    let reg = SingleRunConfig::regression_template(
        "concrete",
        dir.path().join("datasets"),
        dir.path().join("out_reg"),
    );
    let reg_path = dir.path().join("configs").join("single_reg.json");
    reg.save_to_file(&reg_path).unwrap();
    let raw_reg = fs::read_to_string(&reg_path).unwrap();
    assert!(raw_reg.contains(r#""task": "regression""#));
    assert!(raw_reg.contains(r#""type": "slim""#));
    assert!(raw_reg.contains(r#""version": "SLIM+SIG2""#));
    assert!(raw_reg.contains(r#""initializer": "rhh""#));
    assert!(!raw_reg.contains(r#""sigma""#));
    assert_eq!(SingleRunConfig::from_file(&reg_path).unwrap(), reg);
    assert_eq!(SingleRunConfig::load_from_file(&reg_path).unwrap(), reg);

    // 2. Classification template save/load roundtrip.
    let cls = SingleRunConfig::classification_template(
        "cancer",
        dir.path().join("datasets"),
        dir.path().join("out_cls"),
    );
    let cls_path = dir.path().join("configs").join("single_cls.json");
    cls.save_to_file(&cls_path).unwrap();
    assert_eq!(SingleRunConfig::from_file(&cls_path).unwrap(), cls);
    assert_eq!(cls.effective_sigma(), Some(1.0));
    assert_eq!(cls.effective_split_strategy(), SplitStrategy::Stratified);
    assert!(cls.preprocessing.scale_features);
    assert!(cls.preprocessing.encode_minority_as_one);

    // 3. Minimal hand-authored regression JSON (with BOM prefix & Rust variant alias).
    let minimal_reg_json = "\u{feff}{\
        \"dataset\": \"housing\",\
        \"data_dir\": \"data\",\
        \"output_dir\": \"out\",\
        \"objective\": \"rmse\",\
        \"initializer\": \"Rhh\",\
        \"tree_functions\": [\"Add\", \"subtract\", \"Multiply\", \"divide\"],\
        \"algorithm\": { \"type\": \"slim\", \"version\": \"PlusSig2\" }\
    }";
    let parsed_reg = SingleRunConfig::from_json_str(minimal_reg_json).unwrap();
    assert_eq!(parsed_reg.schema_version, RUN_CONFIG_SCHEMA_VERSION);
    assert_eq!(parsed_reg.task, TaskKind::Regression);
    assert_eq!(parsed_reg.effective_sigma(), None);
    assert_eq!(parsed_reg.effective_split_strategy(), SplitStrategy::Random);
    assert_eq!(parsed_reg.pop_size, 100);
    assert_eq!(parsed_reg.n_iter, 1000);
    assert_eq!(parsed_reg.tournament_size, 2);
    assert_eq!(parsed_reg.init_depth, 6);
    assert_eq!(parsed_reg.tree_functions, FunctionOp::default_set());
    assert_eq!(parsed_reg.algorithm, AlgorithmConfig::slim_default());

    // 4. Unbounded SLIM (explicit max_depth: null) roundtrips without reverting to Some(15).
    let unbounded_slim_json = r#"{
        "dataset": "housing",
        "data_dir": "data",
        "output_dir": "out",
        "objective": "mae",
        "algorithm": { "type": "slim", "version": "slim*abs", "max_depth": null }
    }"#;
    let unbounded = SingleRunConfig::from_json_str(unbounded_slim_json).unwrap();
    assert!(matches!(
        unbounded.algorithm,
        AlgorithmConfig::Slim {
            version: SlimVersion::MulAbs,
            max_depth: None,
            ..
        }
    ));
    let reserialized = serde_json::to_string(&unbounded).unwrap();
    assert!(reserialized.contains(r#""version":"SLIM*ABS""#));
    assert!(reserialized.contains(r#""max_depth":null"#));
    assert_eq!(
        SingleRunConfig::from_json_str(&reserialized).unwrap(),
        unbounded
    );

    // 5. Minimal classification JSON omitting sigma defaults effective_sigma() to Some(1.0).
    let minimal_cls_json = r#"{
        "task": "binary_classification",
        "dataset": "cancer",
        "data_dir": "data",
        "output_dir": "out",
        "objective": "balanced_sigmoid_rmse",
        "algorithm": { "type": "gsgp", "mutator": "product_one_tree", "p_xo": 0.25 }
    }"#;
    let parsed_cls = SingleRunConfig::from_json_str(minimal_cls_json).unwrap();
    assert_eq!(parsed_cls.sigma, None);
    assert_eq!(parsed_cls.effective_sigma(), Some(1.0));
    assert_eq!(parsed_cls.to_run_key().unwrap().sigma, Some(1.0));
    assert_eq!(
        parsed_cls.effective_split_strategy(),
        SplitStrategy::Stratified
    );
    assert_eq!(parsed_cls.algorithm.method(), MethodKind::Gsgp);
    assert!(parsed_cls.algorithm.reconstruct());

    // 6. Minimal GP JSON.
    let minimal_gp_json = r#"{
        "dataset": "housing",
        "data_dir": "data",
        "output_dir": "out",
        "objective": "r2",
        "algorithm": { "type": "gp" }
    }"#;
    let parsed_gp = SingleRunConfig::from_json_str(minimal_gp_json).unwrap();
    assert_eq!(parsed_gp.algorithm, AlgorithmConfig::gp_default());
    assert!(parsed_gp.algorithm.reconstruct());
}

#[test]
fn deny_unknown_fields_rejects_typos_and_cross_algorithm_fields() {
    let dir = TempDirGuard::new("unknown_fields");

    // Top-level typo in SingleRunConfig.
    let bad_single = r#"{
        "dataset": "housing",
        "output_dir": "out",
        "objective": "rmse",
        "pop_siz": 100,
        "algorithm": { "type": "slim" }
    }"#;
    assert!(matches!(
        SingleRunConfig::from_json_str(bad_single),
        Err(SlimError::Serialization(_))
    ));
    let bad_path = dir.path().join("bad_single.json");
    fs::write(&bad_path, bad_single).unwrap();
    assert!(matches!(
        SingleRunConfig::from_file(&bad_path),
        Err(SlimError::Serialization(_))
    ));

    // Cross-algorithm fields rejected inside tagged AlgorithmConfig.
    let slim_with_pxo = r#"{
        "dataset": "housing",
        "output_dir": "out",
        "objective": "rmse",
        "algorithm": { "type": "slim", "p_xo": 0.5 }
    }"#;
    assert!(matches!(
        SingleRunConfig::from_json_str(slim_with_pxo),
        Err(SlimError::Serialization(_))
    ));

    let gsgp_with_version = r#"{
        "dataset": "housing",
        "output_dir": "out",
        "objective": "rmse",
        "algorithm": { "type": "gsgp", "version": "SLIM+SIG2" }
    }"#;
    assert!(matches!(
        SingleRunConfig::from_json_str(gsgp_with_version),
        Err(SlimError::Serialization(_))
    ));

    let gp_with_ms_upper = r#"{
        "dataset": "housing",
        "output_dir": "out",
        "objective": "rmse",
        "algorithm": { "type": "gp", "ms_upper": 1.0 }
    }"#;
    assert!(matches!(
        SingleRunConfig::from_json_str(gp_with_ms_upper),
        Err(SlimError::Serialization(_))
    ));

    // Unknown fields in PreprocessingConfig, OutputConfig, ExecutionConfig, EvolutionaryDefaults,
    // CampaignConfig, ExperimentGridSpec, and RunKey.
    let mut bad_preproc = serde_json::to_value(PreprocessingConfig::default()).unwrap();
    bad_preproc
        .as_object_mut()
        .unwrap()
        .insert("extra".to_string(), serde_json::json!(true));
    assert!(serde_json::from_value::<PreprocessingConfig>(bad_preproc).is_err());

    let mut bad_out = serde_json::to_value(OutputConfig::default()).unwrap();
    bad_out
        .as_object_mut()
        .unwrap()
        .insert("extra".to_string(), serde_json::json!(1));
    assert!(serde_json::from_value::<OutputConfig>(bad_out).is_err());

    let mut bad_exec = serde_json::to_value(ExecutionConfig::default()).unwrap();
    bad_exec
        .as_object_mut()
        .unwrap()
        .insert("workerz".to_string(), serde_json::json!(4));
    assert!(serde_json::from_value::<ExecutionConfig>(bad_exec).is_err());

    let mut bad_defaults = serde_json::to_value(EvolutionaryDefaults::default()).unwrap();
    bad_defaults
        .as_object_mut()
        .unwrap()
        .insert("unknown_param".to_string(), serde_json::json!(true));
    assert!(serde_json::from_value::<EvolutionaryDefaults>(bad_defaults).is_err());

    let campaign = CampaignConfig::regression_sweep_template("data", "out");
    let mut bad_camp = serde_json::to_value(&campaign).unwrap();
    bad_camp
        .as_object_mut()
        .unwrap()
        .insert("extra_typo_field".to_string(), serde_json::json!(123));
    assert!(serde_json::from_value::<CampaignConfig>(bad_camp).is_err());

    // Dataset names that differ only by case would share files on Windows and macOS.
    let mut case_dup = campaign.clone();
    let first = case_dup.experiments[0].datasets[0].clone();
    case_dup.experiments[0].datasets.push(first.to_uppercase());
    assert!(case_dup.validate().is_err());

    let mut bad_exp = serde_json::to_value(&campaign.experiments[0]).unwrap();
    bad_exp
        .as_object_mut()
        .unwrap()
        .insert("extra_axis".to_string(), serde_json::json!([1]));
    assert!(serde_json::from_value::<ExperimentGridSpec>(bad_exp).is_err());

    let key = SingleRunConfig::regression_template("housing", "data", "out")
        .to_run_key()
        .unwrap();
    let mut bad_key = serde_json::to_value(&key).unwrap();
    bad_key
        .as_object_mut()
        .unwrap()
        .insert("unexpected".to_string(), serde_json::json!(0));
    assert!(serde_json::from_value::<RunKey>(bad_key).is_err());
}

#[test]
fn validation_enforces_task_objective_split_preprocessing_and_algorithm_invariants() {
    let reg = SingleRunConfig::regression_template("housing", "data", "out");
    assert!(reg.validate().is_ok());

    // Regression rejects classification objectives, sigma, stratified split, minority encoding, SMOTE.
    let mut reg_cls_obj = reg.clone();
    reg_cls_obj.objective = ObjectiveKind::BalancedSigmoidRmse;
    assert!(matches!(
        reg_cls_obj.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut reg_sigma = reg.clone();
    reg_sigma.sigma = Some(1.0);
    assert!(matches!(
        reg_sigma.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut reg_strat = reg.clone();
    reg_strat.split_strategy = Some(SplitStrategy::Stratified);
    assert!(matches!(
        reg_strat.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut reg_minor = reg.clone();
    reg_minor.preprocessing.encode_minority_as_one = true;
    assert!(matches!(
        reg_minor.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut reg_smote = reg.clone();
    reg_smote.preprocessing.imbalance_treatment = ImbalanceTreatment::Smote;
    assert!(matches!(
        reg_smote.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    // Classification rejects regression objectives and invalid sigmas, accepts Random or Stratified + SMOTE.
    let cls = SingleRunConfig::classification_template("cancer", "data", "out");
    assert!(cls.validate().is_ok());

    let mut cls_reg_obj = cls.clone();
    cls_reg_obj.objective = ObjectiveKind::Rmse;
    assert!(matches!(
        cls_reg_obj.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    for bad_sigma in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut cfg = cls.clone();
        cfg.sigma = Some(bad_sigma);
        assert!(
            matches!(cfg.validate(), Err(SlimError::InvalidConfig(_))),
            "expected error for sigma={bad_sigma:?}"
        );
    }

    let mut cls_random_smote = cls.clone();
    cls_random_smote.split_strategy = Some(SplitStrategy::Random);
    cls_random_smote.preprocessing.imbalance_treatment = ImbalanceTreatment::Smote;
    assert!(cls_random_smote.validate().is_ok());

    cls_random_smote.preprocessing.smote_k_neighbors = 0;
    assert!(matches!(
        cls_random_smote.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    // SLIM shallow max_depth gating and invalid p_inflate / ms_bounds.
    let mut strict_shallow = reg.clone();
    strict_shallow.algorithm = AlgorithmConfig::Slim {
        version: SlimVersion::PlusSig2,
        max_depth: Some(10),
        allow_shallow_max_depth: false,
        p_inflate: 0.2,
        ms_lower: 0.0,
        ms_upper: 1.0,
        copy_parent: true,
        reconstruct: true,
    };
    assert!(matches!(
        strict_shallow.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut allowed_shallow = reg.clone();
    allowed_shallow.init_depth = 2;
    allowed_shallow.algorithm = AlgorithmConfig::Slim {
        version: SlimVersion::PlusSig2,
        max_depth: Some(2),
        allow_shallow_max_depth: true,
        p_inflate: 0.2,
        ms_lower: 0.0,
        ms_upper: 1.0,
        copy_parent: true,
        reconstruct: true,
    };
    assert!(allowed_shallow.validate().is_ok());
    allowed_shallow.init_depth = 6;
    assert!(matches!(
        allowed_shallow.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad_gsgp = reg.clone();
    bad_gsgp.algorithm = AlgorithmConfig::Gsgp {
        ms_lower: 2.0,
        ms_upper: 1.0,
        p_xo: 0.0,
        mutator: GsgpMutatorKind::StandardTwoTrees,
        reconstruct: true,
        clamp_semantics: true,
    };
    assert!(matches!(
        bad_gsgp.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad_gp = reg.clone();
    bad_gp.init_depth = 6;
    bad_gp.algorithm = AlgorithmConfig::Gp {
        max_depth: 5,
        p_xo: 0.8,
        parsimony_coefficient: 0.0,
        lexicographic_parsimony: false,
    };
    assert!(matches!(
        bad_gp.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    // Unsafe dataset names rejected.
    for bad_ds in [
        "",
        " housing",
        "housing ",
        ".",
        "..",
        "../evil",
        "sub/housing",
        r"sub\housing",
        "ds*1",
        "a:b",
    ] {
        let mut cfg = reg.clone();
        cfg.dataset = bad_ds.to_string();
        assert!(
            matches!(cfg.validate(), Err(SlimError::InvalidConfig(_))),
            "expected dataset '{bad_ds}' to be rejected"
        );
    }

    // Dataset path resolution.
    let mut no_dir = reg.clone();
    no_dir.data_dir = None;
    assert!(matches!(
        no_dir.resolve_dataset_path(None),
        Err(SlimError::InvalidConfig(_))
    ));
    assert_eq!(
        no_dir
            .resolve_dataset_path(Some(Path::new("fallback")))
            .unwrap(),
        PathBuf::from("fallback").join("housing.csv")
    );
    let root = TempDirGuard::new("task_paths");
    for (task, folder) in [
        (TaskKind::Regression, "regression"),
        (TaskKind::BinaryClassification, "classification"),
    ] {
        let task_dir = root.path().join(folder);
        fs::create_dir(&task_dir).unwrap();
        no_dir.task = task;
        no_dir.dataset = folder.into();
        for parent in [task_dir.as_path(), root.path()] {
            for ext in ["txt", "csv"] {
                let expected = parent.join(format!("{folder}.{ext}"));
                fs::write(&expected, "").unwrap();
                assert_eq!(
                    no_dir.resolve_dataset_path(Some(root.path())).unwrap(),
                    expected
                );
            }
        }
    }
    no_dir.dataset_path = Some(PathBuf::from("custom").join("my_data.csv"));
    assert_eq!(
        no_dir.resolve_dataset_path(None).unwrap(),
        PathBuf::from("custom").join("my_data.csv")
    );

    // ExecutionConfig checks including Threads + worker_timeout_secs rejection.
    let mut exec = ExecutionConfig {
        mode: ExecutionMode::Threads,
        workers: 4,
        worker_timeout_secs: None,
        ..ExecutionConfig::default()
    };
    assert!(exec.validate().is_ok());

    exec.worker_timeout_secs = Some(60);
    let err = exec.validate().unwrap_err();
    assert!(matches!(
        err,
        SlimError::InvalidConfig(ref msg)
            if msg.contains("worker_timeout_secs is only supported in multiprocess execution mode")
    ));

    exec.mode = ExecutionMode::Multiprocess;
    assert!(exec.validate().is_ok());

    exec.worker_timeout_secs = Some(0);
    assert!(matches!(exec.validate(), Err(SlimError::InvalidConfig(_))));
    exec.worker_timeout_secs = None;
    exec.workers = 0;
    assert!(matches!(exec.validate(), Err(SlimError::InvalidConfig(_))));
}

#[test]
fn run_key_canonical_json_seed_hash_and_windows_safe_run_id() {
    // 1. Classification RunKey preserves exact canonical JSON with numeric sigma.
    let key_pos_zero = RunKey {
        dataset: "sample_bin".to_string(),
        method: MethodKind::Slim,
        variant: Some(SlimVersion::MulSig2),
        objective: ObjectiveKind::BalancedSigmoidRmse,
        imbalance_treatment: ImbalanceTreatment::None,
        sigma: Some(1.0),
        max_depth: Some(10),
        init_depth: 6,
        p_inflate: Some(0.0),
        ms_upper: Some(1.0),
        split_seed: 42,
        model_seed: 0,
    };
    let mut key_neg_zero = key_pos_zero.clone();
    key_neg_zero.p_inflate = Some(-0.0);

    let json_pos = key_pos_zero.canonical_json_without_model_seed().unwrap();
    let json_neg = key_neg_zero.canonical_json_without_model_seed().unwrap();
    assert_eq!(json_pos, json_neg);
    assert_eq!(
        json_pos,
        r#"{"dataset":"sample_bin","method":"slim","variant":"SLIM*SIG2","objective":"balanced_sigmoid_rmse","imbalance_treatment":"none","sigma":1.0,"max_depth":10,"init_depth":6,"p_inflate":0.0,"ms_upper":1.0,"split_seed":42}"#
    );

    let seed = key_pos_zero.derive_model_seed().unwrap();
    assert_eq!(seed, derive_model_seed_31bit(&json_pos));
    assert!(seed <= ((1u64 << 31) - 1));

    let seeded = key_pos_zero.with_derived_model_seed().unwrap();
    assert_eq!(seeded.model_seed, seed);
    let full_json = seeded.canonical_json().unwrap();
    assert!(full_json.ends_with(&format!(r#","model_seed":{seed}}}"#)));

    let hash = seeded.config_hash().unwrap();
    assert_eq!(hash.len(), 64);
    assert_eq!(hash, sha256_hex(full_json.as_bytes()));

    // 2. Regression RunKey serializes sigma as null.
    let reg_key = RunKey {
        dataset: "concrete".to_string(),
        method: MethodKind::Slim,
        variant: Some(SlimVersion::PlusSig2),
        objective: ObjectiveKind::Rmse,
        imbalance_treatment: ImbalanceTreatment::None,
        sigma: None,
        max_depth: Some(15),
        init_depth: 6,
        p_inflate: Some(0.2),
        ms_upper: Some(1.0),
        split_seed: 42,
        model_seed: 0,
    }
    .with_derived_model_seed()
    .unwrap();
    let reg_json = reg_key.canonical_json_without_model_seed().unwrap();
    assert!(reg_json.contains(r#""objective":"rmse""#));
    assert!(reg_json.contains(r#""sigma":null"#));

    // 3. All 6 SLIM variants, GSGP, and GP produce Windows-safe run_ids without '*' or '+'.
    let all_variants = [
        SlimVersion::PlusAbs,
        SlimVersion::PlusSig1,
        SlimVersion::PlusSig2,
        SlimVersion::MulAbs,
        SlimVersion::MulSig1,
        SlimVersion::MulSig2,
    ];
    for variant in all_variants {
        let mut k = seeded.clone();
        k.variant = Some(variant);
        let k = k.with_derived_model_seed().unwrap();
        let rid = k.run_id().unwrap();
        assert!(!rid.contains('*'), "run_id '{rid}' contains '*'");
        assert!(!rid.contains('+'), "run_id '{rid}' contains '+'");
        assert!(rid.starts_with("sample_bin_slim_"));
    }

    let gsgp_key = RunKey {
        dataset: "concrete".to_string(),
        method: MethodKind::Gsgp,
        variant: None,
        objective: ObjectiveKind::R2,
        imbalance_treatment: ImbalanceTreatment::None,
        sigma: None,
        max_depth: None,
        init_depth: 6,
        p_inflate: None,
        ms_upper: Some(1.0),
        split_seed: 7,
        model_seed: 0,
    }
    .with_derived_model_seed()
    .unwrap();
    assert!(gsgp_key.run_id().unwrap().starts_with("concrete_gsgp_s7_"));

    let gp_key = RunKey {
        dataset: "concrete".to_string(),
        method: MethodKind::Gp,
        variant: None,
        objective: ObjectiveKind::Mae,
        imbalance_treatment: ImbalanceTreatment::None,
        sigma: None,
        max_depth: Some(17),
        init_depth: 6,
        p_inflate: None,
        ms_upper: None,
        split_seed: 7,
        model_seed: 0,
    }
    .with_derived_model_seed()
    .unwrap();
    assert!(gp_key.run_id().unwrap().starts_with("concrete_gp_s7_"));

    // Non-finite floats in RunKey return SlimError::InvalidConfig.
    let mut bad_key = seeded;
    bad_key.sigma = Some(f64::NAN);
    assert!(matches!(
        bad_key.canonical_json_without_model_seed(),
        Err(SlimError::InvalidConfig(_))
    ));
}

#[test]
fn converters_run_end_to_end_for_regression_r2_and_classification() {
    let (rx_tr, ry_tr, rx_te, ry_te) = synthetic_regression_dataset();
    let (cx_tr, cy_tr, cx_te, cy_te) = synthetic_binary_dataset();

    // 1. Regression SLIM with R2 (must set minimization = false!).
    let mut reg_slim = SingleRunConfig::regression_template("reg_toy", "data", "out");
    reg_slim.objective = ObjectiveKind::R2;
    reg_slim.pop_size = 10;
    reg_slim.n_iter = 3;
    reg_slim.init_depth = 3;
    reg_slim.algorithm = AlgorithmConfig::Slim {
        version: SlimVersion::PlusSig2,
        max_depth: Some(9),
        allow_shallow_max_depth: false,
        p_inflate: 0.3,
        ms_lower: 0.0,
        ms_upper: 1.0,
        copy_parent: true,
        reconstruct: true,
    };
    assert!(reg_slim.to_gsgp_config().is_err());
    assert!(reg_slim.to_gp_config().is_err());

    let slim_cfg = reg_slim.to_slim_config().unwrap();
    assert!(!slim_cfg.minimization);
    assert_eq!(slim_cfg.log_level, LogLevel::None);
    assert!(!slim_cfg.verbose);
    assert!(slim_cfg.test_elite);
    assert_eq!(slim_cfg.seed, reg_slim.to_run_key().unwrap().model_seed);
    let slim_elite = slim(&rx_tr, &ry_tr, Some(&rx_te), Some(&ry_te), &slim_cfg).unwrap();
    let slim_preds = slim_elite.predict(&rx_te).unwrap();
    assert_eq!(slim_preds.len(), rx_te.n_rows());
    assert!(slim_preds.iter().all(|v| v.is_finite()));

    // 2. Regression GSGP with custom mutator and p_xo > 0.
    let mut reg_gsgp = reg_slim.clone();
    reg_gsgp.objective = ObjectiveKind::Rmse;
    reg_gsgp.algorithm = AlgorithmConfig::Gsgp {
        ms_lower: 0.0,
        ms_upper: 0.5,
        p_xo: 0.2,
        mutator: GsgpMutatorKind::ProductOneTree,
        reconstruct: true,
        clamp_semantics: true,
    };
    assert!(reg_gsgp.to_slim_config().is_err());
    assert!(reg_gsgp.to_gp_config().is_err());
    let gsgp_cfg = reg_gsgp.to_gsgp_config().unwrap();
    assert!(gsgp_cfg.minimization);
    assert_eq!(gsgp_cfg.p_xo, 0.2);
    assert_eq!(gsgp_cfg.mutator, GsgpMutator::ProductOneTree);
    let gsgp_elite = gsgp(&rx_tr, &ry_tr, Some(&rx_te), Some(&ry_te), &gsgp_cfg).unwrap();
    assert!(gsgp_elite
        .predict(&rx_te)
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));

    // 3. Regression GP with MAE.
    let mut reg_gp = reg_slim.clone();
    reg_gp.objective = ObjectiveKind::Mae;
    reg_gp.algorithm = AlgorithmConfig::Gp {
        max_depth: 6,
        p_xo: 0.75,
        parsimony_coefficient: 0.0,
        lexicographic_parsimony: false,
    };
    assert!(reg_gp.to_slim_config().is_err());
    assert!(reg_gp.to_gsgp_config().is_err());
    let gp_cfg = reg_gp.to_gp_config().unwrap();
    assert!(gp_cfg.minimization);
    assert_eq!(gp_cfg.max_depth, Some(6));
    assert_eq!(gp_cfg.p_xo, 0.75);
    let gp_elite = gp(&rx_tr, &ry_tr, Some(&rx_te), Some(&ry_te), &gp_cfg).unwrap();
    assert!(gp_elite
        .predict(&rx_te)
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));

    // 4. Binary classification SLIM (shallow), GSGP, and GP.
    let mut cls_slim = SingleRunConfig::classification_template("cls_toy", "data", "out");
    cls_slim.pop_size = 10;
    cls_slim.n_iter = 3;
    cls_slim.init_depth = 2;
    cls_slim.algorithm = AlgorithmConfig::Slim {
        version: SlimVersion::MulSig2,
        max_depth: Some(2),
        allow_shallow_max_depth: true,
        p_inflate: 0.5,
        ms_lower: 0.0,
        ms_upper: 1.0,
        copy_parent: true,
        reconstruct: true,
    };
    let cls_slim_cfg = cls_slim.to_slim_config().unwrap();
    assert!(cls_slim_cfg.minimization);
    assert!(cls_slim_cfg.allow_shallow_max_depth);
    let cls_slim_elite = slim(&cx_tr, &cy_tr, Some(&cx_te), Some(&cy_te), &cls_slim_cfg).unwrap();
    assert!(cls_slim_elite
        .predict(&cx_te)
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));

    let mut cls_gsgp = cls_slim.clone();
    cls_gsgp.objective = ObjectiveKind::SigmoidRmse;
    cls_gsgp.sigma = Some(0.5);
    cls_gsgp.algorithm = AlgorithmConfig::gsgp_default();
    let cls_gsgp_cfg = cls_gsgp.to_gsgp_config().unwrap();
    let cls_gsgp_elite = gsgp(&cx_tr, &cy_tr, Some(&cx_te), Some(&cy_te), &cls_gsgp_cfg).unwrap();
    assert!(cls_gsgp_elite
        .predict(&cx_te)
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));

    let mut cls_gp = cls_slim;
    cls_gp.algorithm = AlgorithmConfig::Gp {
        max_depth: 5,
        p_xo: 0.8,
        parsimony_coefficient: 0.0,
        lexicographic_parsimony: false,
    };
    let cls_gp_cfg = cls_gp.to_gp_config().unwrap();
    let cls_gp_elite = gp(&cx_tr, &cy_tr, Some(&cx_te), Some(&cy_te), &cls_gp_cfg).unwrap();
    assert!(cls_gp_elite
        .predict(&cx_te)
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));
}

#[test]
fn campaign_templates_minimal_grids_deduplication_and_conflict_detection() {
    let dir = TempDirGuard::new("campaign_expand");

    // 1. Both generic templates roundtrip JSON and expand cleanly with exact key parity.
    for camp in [
        CampaignConfig::regression_sweep_template(
            dir.path().join("data"),
            dir.path().join("out_reg"),
        ),
        CampaignConfig::classification_sweep_template(
            dir.path().join("data"),
            dir.path().join("out_cls"),
        ),
    ] {
        let path = dir.path().join(format!("{}.json", camp.campaign_name));
        camp.save_to_file(&path).unwrap();
        let loaded = CampaignConfig::from_file(&path).unwrap();
        assert_eq!(loaded, camp);
        assert_eq!(CampaignConfig::load_from_file(&path).unwrap(), camp);

        // 2 SLIM variants * 3 seeds + 1 GSGP * 3 seeds + 1 GP * 3 seeds = 12 unique runs.
        let (runs, summary) = loaded.expand_runs().unwrap();
        assert_eq!(summary.grid_runs, 12);
        assert_eq!(summary.unique_runs, 12);
        assert_eq!(summary.shared_runs(), 0);
        assert_eq!(runs.len(), 12);

        let mut seen_ids = HashSet::new();
        for spec in &runs {
            assert!(!spec.run_id.contains('*'));
            assert!(!spec.run_id.contains('+'));
            assert!(seen_ids.insert(spec.run_id.as_str()));
            assert_eq!(spec.config.to_run_key().unwrap(), spec.key);
            assert_eq!(spec.key.config_hash().unwrap(), spec.config_hash);
            assert_eq!(spec.key.run_id().unwrap(), spec.run_id);
        }
    }

    // 2. Minimal hand-authored regression campaign omitting all optional grid axes.
    let minimal_reg_camp_json = r#"{
        "campaign_name": "minimal_reg",
        "data_dir": "data",
        "output_dir": "out",
        "output": { "profile": "minimal" },
        "experiments": [
            {
                "id": "E_SLIM",
                "datasets": ["concrete", "energy"],
                "method": "slim",
                "slim_variants": ["SLIM+SIG2"],
                "objectives": ["rmse"],
                "split_seeds": [42, 43]
            },
            {
                "id": "E_SLIM_OVERLAP",
                "datasets": ["concrete"],
                "method": "slim",
                "slim_variants": ["PlusSig2", "SLIM*SIG2"],
                "objectives": ["rmse"],
                "split_seeds": [42, 43]
            },
            {
                "id": "E_GSGP",
                "datasets": ["concrete"],
                "method": "gsgp",
                "objectives": ["r2"],
                "split_seeds": [42]
            },
            {
                "id": "E_GP",
                "datasets": ["concrete"],
                "method": "gp",
                "objectives": ["mae"],
                "split_seeds": [42]
            }
        ]
    }"#;
    let parsed_camp = CampaignConfig::from_json_str(minimal_reg_camp_json).unwrap();
    assert_eq!(parsed_camp.task, TaskKind::Regression);
    assert_eq!(
        parsed_camp.effective_split_strategy(),
        SplitStrategy::Random
    );
    let (runs, summary) = parsed_camp.expand_runs().unwrap();
    // E_SLIM: 4 (all new); E_SLIM_OVERLAP: 4 (2 shared with E_SLIM, 2 new); E_GSGP: 1; E_GP: 1.
    assert_eq!(summary.grid_runs, 10);
    assert_eq!(summary.unique_runs, 8);
    assert_eq!(summary.shared_runs(), 2);
    assert_eq!(summary.experiments[0].new_unique_runs, 4);
    assert_eq!(summary.experiments[1].new_unique_runs, 2);
    assert_eq!(summary.experiments[1].shared_runs, 2);

    let shared: Vec<_> = runs
        .iter()
        .filter(|r| r.experiments == ["E_SLIM", "E_SLIM_OVERLAP"])
        .collect();
    assert_eq!(shared.len(), 2);
    assert!(shared.iter().all(|r| r.key.sigma.is_none()));
    assert!(shared
        .iter()
        .all(|r| r.config.output.profile == OutputProfile::Minimal));

    // 3. Clamped init_depth with allow_shallow_max_depth = true.
    let mut clamped = CampaignConfig::classification_sweep_template("data", "out");
    clamped.defaults.allow_shallow_max_depth = true;
    clamped.experiments = vec![ExperimentGridSpec {
        id: "DEPTH_SWEEP".to_string(),
        description: String::new(),
        datasets: vec!["ds_a".to_string()],
        method: MethodKind::Slim,
        slim_variants: vec![SlimVersion::PlusSig2],
        objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
        imbalance_treatments: Vec::new(),
        sigmas: Vec::new(), // defaults to [1.0] for classification
        max_depths: vec![Some(2), Some(15)],
        init_depths: vec![6],
        clamp_init_depth_to_max: true,
        p_inflates: Vec::new(),
        ms_uppers: Vec::new(),
        split_seeds: vec![42],
        model_seeds: Vec::new(),
        pop_size_override: None,
        n_iter_override: None,
        reconstruct_override: None,
        preprocessing_override: None,
        early_stopping_override: None,
    }];
    let (clamped_runs, _) = clamped.expand_runs().unwrap();
    assert_eq!(clamped_runs.len(), 2);
    let by_depth: HashMap<Option<usize>, usize> = clamped_runs
        .iter()
        .map(|r| (r.key.max_depth, r.key.init_depth))
        .collect();
    assert_eq!(by_depth.get(&Some(2)), Some(&2));
    assert_eq!(by_depth.get(&Some(15)), Some(&6));
    assert!(clamped_runs.iter().all(|r| r.key.sigma == Some(1.0)));

    // 4. Conflict detection via execution_params_hash catches n_iter, pop_size, reconstruct,
    //    and preprocessing overrides colliding on the same RunKey.
    let mut base_conflict = CampaignConfig::regression_sweep_template("data", "out");
    base_conflict.experiments.truncate(1);
    let dup = ExperimentGridSpec {
        id: "slim_dup".to_string(),
        ..base_conflict.experiments[0].clone()
    };

    // Identical preprocessing_override deduplicates without error.
    let mut same_preproc = base_conflict.clone();
    let mut dup_same = dup.clone();
    dup_same.preprocessing_override = Some(PreprocessingConfig::default());
    same_preproc.experiments.push(dup_same);
    let (_, same_sum) = same_preproc.expand_runs().unwrap();
    assert_eq!(same_sum.shared_runs(), 6);

    // Differing preprocessing_override (scale_features: true vs false) is rejected.
    let mut conflict_preproc = base_conflict.clone();
    let mut dup_preproc = dup.clone();
    dup_preproc.preprocessing_override = Some(PreprocessingConfig {
        scale_features: true,
        ..PreprocessingConfig::default()
    });
    conflict_preproc.experiments.push(dup_preproc);
    assert!(matches!(
        conflict_preproc.expand_runs(),
        Err(SlimError::InvalidConfig(_))
    ));

    // Differing n_iter_override is rejected.
    let mut conflict_iter = base_conflict.clone();
    let mut dup_iter = dup.clone();
    dup_iter.n_iter_override = Some(50);
    conflict_iter.experiments.push(dup_iter);
    assert!(matches!(
        conflict_iter.expand_runs(),
        Err(SlimError::InvalidConfig(_))
    ));

    // Differing reconstruct_override is rejected.
    let mut conflict_recon = base_conflict.clone();
    let mut dup_recon = dup;
    dup_recon.reconstruct_override = Some(false);
    conflict_recon.experiments.push(dup_recon);
    assert!(matches!(
        conflict_recon.expand_runs(),
        Err(SlimError::InvalidConfig(_))
    ));

    // 5. Invalid experiment configurations rejected cleanly.
    let mut dup_id = base_conflict.clone();
    dup_id
        .experiments
        .push(base_conflict.experiments[0].clone());
    assert!(matches!(
        dup_id.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut reg_with_sigmas = base_conflict.clone();
    reg_with_sigmas.experiments[0].sigmas = vec![1.0];
    assert!(matches!(
        reg_with_sigmas.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut reg_with_smote = base_conflict.clone();
    reg_with_smote.experiments[0].imbalance_treatments = vec![ImbalanceTreatment::Smote];
    assert!(matches!(
        reg_with_smote.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut gp_no_reconstruct = CampaignConfig::regression_sweep_template("data", "out");
    gp_no_reconstruct.experiments[2].reconstruct_override = Some(false);
    assert!(matches!(
        gp_no_reconstruct.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut gsgp_with_depth = CampaignConfig::regression_sweep_template("data", "out");
    gsgp_with_depth.experiments[1].max_depths = vec![Some(10)];
    assert!(matches!(
        gsgp_with_depth.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut gp_with_null_depth = CampaignConfig::regression_sweep_template("data", "out");
    gp_with_null_depth.experiments[2].max_depths = vec![None];
    assert!(matches!(
        gp_with_null_depth.validate(),
        Err(SlimError::InvalidConfig(_))
    ));
}

#[test]
fn execution_params_hash_sensitivity_and_invariance() {
    let base = SingleRunConfig::classification_template("cancer", "data_1", "out_1");
    let base_hash = base.execution_params_hash().unwrap();
    assert_eq!(base_hash.len(), 64);

    // Paths, n_jobs, output policy, explicit equivalent split_strategy/sigma, and -0.0 do not alter hash.
    let mut moved = base.clone();
    moved.output_dir = PathBuf::from("other_out");
    moved.data_dir = Some(PathBuf::from("other_data"));
    moved.dataset_path = Some(PathBuf::from("direct.csv"));
    moved.splits_dir = Some(PathBuf::from("custom_splits"));
    moved.n_jobs = 8;
    moved.sigma = None; // effective_sigma() == Some(1.0), matching base
    moved.split_strategy = Some(SplitStrategy::Stratified); // matches default
    moved.output = OutputConfig::with_profile(OutputProfile::Full);
    if let AlgorithmConfig::Slim { ms_lower, .. } = &mut moved.algorithm {
        *ms_lower = -0.0;
    }
    assert_eq!(moved.execution_params_hash().unwrap(), base_hash);

    // Model-affecting changes must alter execution_params_hash while leaving RunKey identical.
    let mut diff_pop = base.clone();
    diff_pop.pop_size = 250;
    assert_eq!(diff_pop.to_run_key().unwrap(), base.to_run_key().unwrap());
    assert_ne!(diff_pop.execution_params_hash().unwrap(), base_hash);

    let mut diff_split = base.clone();
    diff_split.split_strategy = Some(SplitStrategy::Random);
    assert_ne!(diff_split.execution_params_hash().unwrap(), base_hash);

    let mut diff_scale = base.clone();
    diff_scale.preprocessing.scale_features = false;
    assert_ne!(diff_scale.execution_params_hash().unwrap(), base_hash);

    let mut diff_minor = base.clone();
    diff_minor.preprocessing.encode_minority_as_one = false;
    assert_ne!(diff_minor.execution_params_hash().unwrap(), base_hash);

    let mut diff_init = base.clone();
    diff_init.initializer = InitializerKind::Grow;
    assert_ne!(diff_init.execution_params_hash().unwrap(), base_hash);

    let mut diff_recon = base.clone();
    if let AlgorithmConfig::Slim { reconstruct, .. } = &mut diff_recon.algorithm {
        *reconstruct = false;
    }
    assert_ne!(diff_recon.execution_params_hash().unwrap(), base_hash);

    let mut diff_const = base;
    diff_const.tree_constants = vec![1.0, 2.0];
    assert_ne!(diff_const.execution_params_hash().unwrap(), base_hash);

    // GSGP mutator change must alter execution_params_hash.
    let mut gsgp_a = SingleRunConfig::regression_template("housing", "data", "out");
    gsgp_a.algorithm = AlgorithmConfig::gsgp_default();
    let mut gsgp_b = gsgp_a.clone();
    gsgp_b.algorithm = AlgorithmConfig::Gsgp {
        ms_lower: 0.0,
        ms_upper: 1.0,
        p_xo: 0.0,
        mutator: GsgpMutatorKind::ProductTwoTrees,
        reconstruct: true,
        clamp_semantics: true,
    };
    assert_ne!(
        gsgp_a.execution_params_hash().unwrap(),
        gsgp_b.execution_params_hash().unwrap()
    );
}

#[test]
fn config_document_detects_single_campaign_bom_and_errors() {
    let dir = TempDirGuard::new("config_document");

    let single = SingleRunConfig::regression_template("housing", "data", "out");
    let single_path = dir.path().join("single.json");
    single.save_to_file(&single_path).unwrap();
    let doc_single = ConfigDocument::from_file(&single_path).unwrap();
    assert_eq!(doc_single, ConfigDocument::Single(Box::new(single.clone())));

    let campaign = CampaignConfig::classification_sweep_template("data", "out");
    let camp_path = dir.path().join("campaign.json");
    campaign.save_to_file(&camp_path).unwrap();
    let doc_camp = ConfigDocument::from_file(&camp_path).unwrap();
    assert_eq!(
        doc_camp,
        ConfigDocument::Campaign(Box::new(campaign.clone()))
    );

    // UTF-8 BOM handled transparently in both from_json_str and from_file.
    let bom_single = format!("\u{feff}{}", serde_json::to_string(&single).unwrap());
    assert_eq!(
        ConfigDocument::from_json_str(&bom_single).unwrap(),
        ConfigDocument::Single(Box::new(single))
    );
    let bom_camp_path = dir.path().join("bom_campaign.json");
    let mut bom_bytes = vec![0xEF, 0xBB, 0xBF];
    bom_bytes.extend_from_slice(serde_json::to_string(&campaign).unwrap().as_bytes());
    fs::write(&bom_camp_path, bom_bytes).unwrap();
    assert_eq!(
        ConfigDocument::from_file(&bom_camp_path).unwrap(),
        ConfigDocument::Campaign(Box::new(campaign))
    );

    // Ambiguous document containing both experiments and algorithm rejected.
    let ambiguous = r#"{"experiments": [], "algorithm": {"type": "slim"}}"#;
    assert!(matches!(
        ConfigDocument::from_json_str(ambiguous),
        Err(SlimError::InvalidConfig(_))
    ));

    // Non-object and unidentifiable objects rejected.
    assert!(matches!(
        ConfigDocument::from_json_str("[1, 2, 3]"),
        Err(SlimError::InvalidConfig(_))
    ));
    assert!(matches!(
        ConfigDocument::from_json_str("{}"),
        Err(SlimError::InvalidConfig(_))
    ));

    // Unknown field inside single or campaign returns Serialization error.
    let unknown_in_single = r#"{
        "dataset": "housing",
        "output_dir": "out",
        "objective": "rmse",
        "algorithm": {"type": "slim"},
        "bogus_key": 1
    }"#;
    assert!(matches!(
        ConfigDocument::from_json_str(unknown_in_single),
        Err(SlimError::Serialization(_))
    ));

    // Semantic validation error inside detected single returns InvalidConfig.
    let invalid_single = r#"{
        "task": "regression",
        "dataset": "housing",
        "output_dir": "out",
        "objective": "rmse",
        "sigma": 1.0,
        "algorithm": {"type": "slim"}
    }"#;
    assert!(matches!(
        ConfigDocument::from_json_str(invalid_single),
        Err(SlimError::InvalidConfig(_))
    ));
}

#[test]
fn v03_config_fields_parsimony_clamp_early_stopping_validate_and_hash() {
    use slim_gsgp::EarlyStoppingConfig;

    // 1. Legacy JSON without v0.3.0 fields defaults cleanly.
    let legacy_gp = r#"{
        "dataset": "housing",
        "data_dir": "data",
        "output_dir": "out",
        "objective": "rmse",
        "algorithm": { "type": "gp", "max_depth": 10, "p_xo": 0.7 }
    }"#;
    let gp_parsed = SingleRunConfig::from_json_str(legacy_gp).unwrap();
    assert_eq!(
        gp_parsed.algorithm,
        AlgorithmConfig::Gp {
            max_depth: 10,
            p_xo: 0.7,
            parsimony_coefficient: 0.0,
            lexicographic_parsimony: false,
        }
    );
    assert_eq!(gp_parsed.early_stopping, EarlyStoppingConfig::default());

    let legacy_gsgp = r#"{
        "dataset": "housing",
        "data_dir": "data",
        "output_dir": "out",
        "objective": "rmse",
        "algorithm": { "type": "gsgp" }
    }"#;
    let gsgp_parsed = SingleRunConfig::from_json_str(legacy_gsgp).unwrap();
    assert!(matches!(
        gsgp_parsed.algorithm,
        AlgorithmConfig::Gsgp {
            clamp_semantics: true,
            ..
        }
    ));

    // 2. Converters propagate v0.3.0 fields.
    let mut custom_gp = gp_parsed.clone();
    custom_gp.algorithm = AlgorithmConfig::Gp {
        max_depth: 8,
        p_xo: 0.6,
        parsimony_coefficient: 0.01,
        lexicographic_parsimony: true,
    };
    custom_gp.early_stopping = EarlyStoppingConfig {
        validation_fraction: Some(0.2),
        patience: Some(3),
        min_delta: 0.001,
        target_fitness: Some(0.05),
    };
    let gp_cfg = custom_gp.to_gp_config().unwrap();
    assert_eq!(gp_cfg.parsimony_coefficient, 0.01);
    assert!(gp_cfg.lexicographic_parsimony);
    assert_eq!(gp_cfg.early_stopping, custom_gp.early_stopping);

    let mut custom_gsgp = gsgp_parsed.clone();
    if let AlgorithmConfig::Gsgp {
        clamp_semantics, ..
    } = &mut custom_gsgp.algorithm
    {
        *clamp_semantics = false;
    }
    let gsgp_cfg = custom_gsgp.to_gsgp_config().unwrap();
    assert!(!gsgp_cfg.clamp_semantics);

    // 3. Invalid v0.3.0 config invariants rejected.
    let mut bad_parsimony = custom_gp.clone();
    if let AlgorithmConfig::Gp {
        parsimony_coefficient,
        ..
    } = &mut bad_parsimony.algorithm
    {
        *parsimony_coefficient = -0.1;
    }
    assert!(matches!(
        bad_parsimony.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad_val_norecon = custom_gsgp.clone();
    if let AlgorithmConfig::Gsgp { reconstruct, .. } = &mut bad_val_norecon.algorithm {
        *reconstruct = false;
    }
    bad_val_norecon.early_stopping.validation_fraction = Some(0.2);
    assert!(matches!(
        bad_val_norecon.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    // 4. execution_params_hash reacts to all v0.3.0 fields.
    let h_gp_base = gp_parsed.execution_params_hash().unwrap();
    let mut gp_lex = gp_parsed.clone();
    if let AlgorithmConfig::Gp {
        lexicographic_parsimony,
        ..
    } = &mut gp_lex.algorithm
    {
        *lexicographic_parsimony = true;
    }
    assert_ne!(gp_lex.execution_params_hash().unwrap(), h_gp_base);

    let mut gp_es = gp_parsed.clone();
    gp_es.early_stopping.patience = Some(2);
    assert_ne!(gp_es.execution_params_hash().unwrap(), h_gp_base);

    assert_ne!(
        gsgp_parsed.execution_params_hash().unwrap(),
        custom_gsgp.execution_params_hash().unwrap()
    );

    // 5. Unknown fields inside early_stopping still rejected by deny_unknown_fields.
    let bad_es_json = r#"{
        "dataset": "housing",
        "output_dir": "out",
        "objective": "rmse",
        "algorithm": {"type": "gp"},
        "early_stopping": {"patience": 3, "bogus": 1}
    }"#;
    assert!(matches!(
        SingleRunConfig::from_json_str(bad_es_json),
        Err(SlimError::Serialization(_))
    ));
}

#[test]
fn v040_scale_targets_campaign_overrides_and_diagnostic_warnings() {
    // 1. scale_targets validation: allowed on regression RMSE, rejected on classification & mae_int.
    let mut reg = SingleRunConfig::regression_template("airfoil", "data", "out");
    reg.preprocessing.scale_targets = true;
    assert!(reg.validate().is_ok());

    let mut reg_mae_int = reg.clone();
    reg_mae_int.objective = ObjectiveKind::MaeInt;
    assert!(matches!(
        reg_mae_int.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut cls = SingleRunConfig::classification_template("hill", "data", "out");
    cls.preprocessing.scale_targets = true;
    assert!(matches!(cls.validate(), Err(SlimError::InvalidConfig(_))));

    // 2. execution_params_hash reacts to scale_targets.
    let reg_unscaled = SingleRunConfig::regression_template("airfoil", "data", "out");
    assert_ne!(
        reg.execution_params_hash().unwrap(),
        reg_unscaled.execution_params_hash().unwrap()
    );

    // 3. Campaign defaults propagate gp_parsimony_coefficient, gp_lexicographic_parsimony,
    //    gsgp_clamp_semantics, and per-experiment early_stopping_override.
    let mut camp = CampaignConfig::regression_sweep_template("data", "out");
    camp.preprocessing.scale_targets = true;
    camp.defaults.gp_parsimony_coefficient = 0.001;
    camp.defaults.gp_lexicographic_parsimony = true;
    camp.defaults.gsgp_clamp_semantics = false;
    camp.experiments[1].early_stopping_override = Some(slim_gsgp::EarlyStoppingConfig {
        validation_fraction: Some(0.2),
        patience: Some(15),
        min_delta: 1e-4,
        target_fitness: None,
    });
    let (runs, _) = camp.expand_runs().unwrap();
    let gp_run = runs
        .iter()
        .find(|r| r.key.method == MethodKind::Gp)
        .expect("gp run");
    match gp_run.config.algorithm {
        AlgorithmConfig::Gp {
            parsimony_coefficient,
            lexicographic_parsimony,
            ..
        } => {
            assert_eq!(parsimony_coefficient, 0.001);
            assert!(lexicographic_parsimony);
        }
        _ => panic!("expected gp"),
    }
    assert_eq!(gp_run.config.early_stopping.patience, None);

    let gsgp_run = runs
        .iter()
        .find(|r| r.key.method == MethodKind::Gsgp)
        .expect("gsgp run");
    match gsgp_run.config.algorithm {
        AlgorithmConfig::Gsgp {
            clamp_semantics, ..
        } => assert!(!clamp_semantics),
        _ => panic!("expected gsgp"),
    }
    assert_eq!(
        gsgp_run.config.early_stopping.validation_fraction,
        Some(0.2)
    );
    assert_eq!(gsgp_run.config.early_stopping.patience, Some(15));

    // Reject negative gp_parsimony_coefficient and early_stopping_override with reconstruct=false.
    let mut bad_camp = camp.clone();
    bad_camp.defaults.gp_parsimony_coefficient = -0.5;
    assert!(matches!(
        bad_camp.validate(),
        Err(SlimError::InvalidConfig(_))
    ));
    let mut bad_es_recon = camp.clone();
    bad_es_recon.experiments[1].reconstruct_override = Some(false);
    assert!(matches!(
        bad_es_recon.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    // 4. Diagnostic warnings detect SLIM* sign-lock in binary classification, shallow depth,
    //    and bike_sharing_day target leakage.
    let mut mul_cls = SingleRunConfig::classification_template("hill", "data", "out");
    mul_cls.algorithm = AlgorithmConfig::Slim {
        version: SlimVersion::MulSig2,
        max_depth: Some(10),
        allow_shallow_max_depth: true,
        p_inflate: 0.7,
        ms_lower: 0.0,
        ms_upper: 1.0,
        copy_parent: true,
        reconstruct: true,
    };
    let w_single = mul_cls.diagnostic_warnings();
    assert!(w_single.iter().any(|w| w.contains("strictly positive")));
    assert!(w_single.iter().any(|w| w.contains("max_depth=10")));

    // Raising ms_upper > 1.0 and max_depth >= 20 clears those warnings.
    mul_cls.algorithm = AlgorithmConfig::Slim {
        version: SlimVersion::MulSig2,
        max_depth: Some(25),
        allow_shallow_max_depth: false,
        p_inflate: 0.7,
        ms_lower: 0.0,
        ms_upper: 2.0,
        copy_parent: true,
        reconstruct: true,
    };
    assert!(mul_cls.diagnostic_warnings().is_empty());

    // Campaign template for classification now uses additive SLIM+ variants (zero warnings).
    let cls_camp = CampaignConfig::classification_sweep_template("data", "out");
    assert!(cls_camp.diagnostic_warnings().is_empty());

    let mut bike_camp = CampaignConfig::regression_sweep_template("data", "out");
    bike_camp.experiments[0].datasets = vec!["bike_sharing_day".into()];
    assert!(bike_camp
        .diagnostic_warnings()
        .iter()
        .any(|w| w.contains("bike_sharing_day")));
}

#[test]
fn v05_additive_fields_preserve_v040_hashes_and_propagate_to_configs() {
    use slim_gsgp::{SlimStepStrategy, ThresholdStrategy};

    // 1. Legacy v0.4.0 JSON without v0.5 fields deserializes to v0.4.0 defaults and exact same hash.
    let base_reg = SingleRunConfig::regression_template("housing", "data", "out");
    let expected_hash = base_reg.execution_params_hash().unwrap();

    let legacy_reg_json = r#"{
        "schema_version": 1,
        "task": "regression",
        "dataset": "housing",
        "data_dir": "data",
        "output_dir": "out",
        "objective": "rmse",
        "algorithm": {
            "type": "slim",
            "version": "SLIM+SIG2",
            "max_depth": 15,
            "p_inflate": 0.2,
            "ms_lower": 0.0,
            "ms_upper": 1.0,
            "copy_parent": true,
            "reconstruct": true
        }
    }"#;
    let decoded_reg: SingleRunConfig = serde_json::from_str(legacy_reg_json).unwrap();
    assert_eq!(
        decoded_reg.preprocessing.threshold_strategy,
        ThresholdStrategy::FixedZeroFive
    );
    assert_eq!(decoded_reg.grow_terminal_prob, None);
    assert!(!decoded_reg.gp_covariant_parsimony);
    assert_eq!(decoded_reg.slim_step_strategy, SlimStepStrategy::Uniform);
    assert!(!decoded_reg.slim_informed_deflate);
    assert_eq!(decoded_reg.erc_range, None);
    assert_eq!(decoded_reg.execution_params_hash().unwrap(), expected_hash);

    // 2. Enabling any new option changes execution_params_hash and propagates to engine configs.
    let mut seen_hashes = HashSet::new();
    seen_hashes.insert(expected_hash);

    let mut slim_mod = base_reg.clone();
    slim_mod.grow_terminal_prob = Some(0.5);
    assert!(seen_hashes.insert(slim_mod.execution_params_hash().unwrap()));

    slim_mod.slim_step_strategy = SlimStepStrategy::FittedWithReplacement;
    assert!(seen_hashes.insert(slim_mod.execution_params_hash().unwrap()));

    slim_mod.slim_informed_deflate = true;
    assert!(seen_hashes.insert(slim_mod.execution_params_hash().unwrap()));

    slim_mod.erc_range = Some((-2.5, 2.5));
    assert!(seen_hashes.insert(slim_mod.execution_params_hash().unwrap()));

    let slim_engine = slim_mod.to_slim_config().unwrap();
    assert_eq!(slim_engine.grow_terminal_prob, Some(0.5));
    assert_eq!(
        slim_engine.step_strategy,
        SlimStepStrategy::FittedWithReplacement
    );
    assert!(slim_engine.informed_deflate);
    assert_eq!(slim_engine.erc_range, Some((-2.5, 2.5)));

    // GP propagation & hash sensitivity.
    let mut gp_cfg = SingleRunConfig::regression_template("housing", "data", "out");
    gp_cfg.algorithm = AlgorithmConfig::Gp {
        p_xo: 0.8,
        max_depth: 10,
        parsimony_coefficient: 0.0,
        lexicographic_parsimony: false,
    };
    let gp_base_hash = gp_cfg.execution_params_hash().unwrap();
    gp_cfg.gp_covariant_parsimony = true;
    gp_cfg.grow_terminal_prob = Some(0.5);
    gp_cfg.erc_range = Some((-1.0, 1.0));
    assert_ne!(gp_cfg.execution_params_hash().unwrap(), gp_base_hash);
    let gp_engine = gp_cfg.to_gp_config().unwrap();
    assert!(gp_engine.covariant_parsimony);
    assert_eq!(gp_engine.grow_terminal_prob, Some(0.5));
    assert_eq!(gp_engine.erc_range, Some((-1.0, 1.0)));

    // GSGP propagation & hash sensitivity.
    let mut gsgp_cfg = SingleRunConfig::regression_template("housing", "data", "out");
    gsgp_cfg.algorithm = AlgorithmConfig::Gsgp {
        p_xo: 0.0,
        ms_lower: 0.0,
        ms_upper: 1.0,
        mutator: GsgpMutatorKind::StandardTwoTrees,
        reconstruct: true,
        clamp_semantics: true,
    };
    let gsgp_base_hash = gsgp_cfg.execution_params_hash().unwrap();
    gsgp_cfg.grow_terminal_prob = Some(0.5);
    gsgp_cfg.erc_range = Some((-3.0, 3.0));
    assert_ne!(gsgp_cfg.execution_params_hash().unwrap(), gsgp_base_hash);
    let gsgp_engine = gsgp_cfg.to_gsgp_config().unwrap();
    assert_eq!(gsgp_engine.grow_terminal_prob, Some(0.5));
    assert_eq!(gsgp_engine.erc_range, Some((-3.0, 3.0)));

    // Classification LogLoss / BalancedLogLoss + Youden hash sensitivity.
    let mut cls_cfg = SingleRunConfig::classification_template("hill", "data", "out");
    let cls_base_hash = cls_cfg.execution_params_hash().unwrap();
    cls_cfg.objective = ObjectiveKind::BalancedLogLoss;
    assert_ne!(cls_cfg.execution_params_hash().unwrap(), cls_base_hash);
    let bll_hash = cls_cfg.execution_params_hash().unwrap();
    cls_cfg.preprocessing.threshold_strategy = ThresholdStrategy::Youden;
    assert_ne!(cls_cfg.execution_params_hash().unwrap(), bll_hash);

    // 3. Diagnostic warning when erc_range is set with prob_const == 0.0; disappears when prob_const > 0.
    gp_cfg.prob_const = 0.0;
    assert!(gp_cfg
        .diagnostic_warnings()
        .iter()
        .any(|w| w.contains("erc_range") && w.contains("prob_const == 0.0")));
    gp_cfg.prob_const = 0.2;
    assert!(!gp_cfg
        .diagnostic_warnings()
        .iter()
        .any(|w| w.contains("erc_range")));

    // 4. Youden threshold_strategy is rejected on regression tasks.
    let mut bad_reg = SingleRunConfig::regression_template("housing", "data", "out");
    bad_reg.preprocessing.threshold_strategy = ThresholdStrategy::Youden;
    assert!(matches!(
        bad_reg.validate(),
        Err(SlimError::InvalidConfig(_))
    ));
}
