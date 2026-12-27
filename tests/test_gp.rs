use slim_gsgp::algorithms::{EarlyStoppingConfig, StopReason};
use slim_gsgp::fitness::{r2_score, rmse};
use slim_gsgp::gp::{
    gp, gp_with_stats, gp_with_validation_and_observer_and_stats, GpConfig, GpIndividual,
};
use slim_gsgp::tree::ExprNode;
use slim_gsgp::{FitnessKind, FitnessMetric, FunctionOp, LogLevel, Matrix, SlimError};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "slim_gsgp_test_gp_{label}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn dummy_data() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let x_train = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
    let y_train = vec![1.0, 0.0];
    let x_test = Matrix::from_rows(&[vec![5.0, 6.0], vec![7.0, 8.0]]).unwrap();
    let y_test = vec![1.0, 0.0];
    (x_train, y_train, x_test, y_test)
}

#[test]
fn test_gp_valid_inputs() {
    let (x_train, y_train, x_test, y_test) = dummy_data();
    let cfg = GpConfig {
        pop_size: 20,
        n_iter: 3,
        init_depth: 3,
        ..GpConfig::default()
    };

    // Without test data, test_elite silently disables and test_fitness stays None.
    let elite_no_test = gp(&x_train, &y_train, None, None, &cfg).unwrap();
    assert!(elite_no_test.fitness.is_some());
    assert!(elite_no_test.test_fitness.is_none());
    assert_eq!(elite_no_test.depth, elite_no_test.expr.depth());
    assert_eq!(elite_no_test.node_count, elite_no_test.expr.node_count());

    // With test data, test_fitness matches RMSE of predict(x_test).
    let elite_with_test = gp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();
    let preds = elite_with_test.predict(&x_test).unwrap();
    let expected = rmse(&y_test, &preds);
    assert!((elite_with_test.test_fitness.unwrap() - expected).abs() < 1e-12);
}

#[test]
fn test_gp_invalid_configs_and_shapes() {
    let (x_train, y_train, x_test, y_test) = dummy_data();
    let base = GpConfig {
        pop_size: 10,
        n_iter: 2,
        init_depth: 3,
        max_depth: Some(6),
        ..GpConfig::default()
    };

    // Shape errors
    assert!(matches!(
        gp(&x_train, &[1.0], None, None, &base),
        Err(SlimError::ShapeMismatch { .. })
    ));
    let x_wrong_cols = Matrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
    assert!(matches!(
        gp(
            &x_train,
            &y_train,
            Some(&x_wrong_cols),
            Some(&y_test),
            &base
        ),
        Err(SlimError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        gp(&x_train, &y_train, Some(&x_test), Some(&[1.0]), &base),
        Err(SlimError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        gp(&x_train, &y_train, None, Some(&y_test), &base),
        Err(SlimError::InvalidInput(_))
    ));

    // Config errors
    let bad_configs = [
        GpConfig {
            pop_size: 0,
            ..base.clone()
        },
        GpConfig {
            n_iter: 0,
            ..base.clone()
        },
        GpConfig {
            init_depth: 1,
            ..base.clone()
        },
        GpConfig {
            prob_const: 1.5,
            ..base.clone()
        },
        GpConfig {
            prob_const: -0.1,
            ..base.clone()
        },
        GpConfig {
            prob_const: f64::NAN,
            ..base.clone()
        },
        GpConfig {
            p_xo: 1.1,
            ..base.clone()
        },
        GpConfig {
            p_xo: -0.2,
            ..base.clone()
        },
        GpConfig {
            p_xo: f64::NAN,
            ..base.clone()
        },
        GpConfig {
            init_depth: 5,
            max_depth: Some(4),
            ..base.clone()
        },
        GpConfig {
            n_jobs: 0,
            ..base.clone()
        },
        GpConfig {
            tournament_size: 1,
            ..base.clone()
        },
        GpConfig {
            elitism: true,
            n_elites: 0,
            ..base.clone()
        },
        GpConfig {
            elitism: true,
            n_elites: 11,
            ..base.clone()
        },
        GpConfig {
            tree_functions: vec![],
            ..base.clone()
        },
        GpConfig {
            tree_constants: vec![],
            ..base.clone()
        },
        GpConfig {
            tree_constants: vec![1.0, f64::INFINITY],
            ..base.clone()
        },
    ];
    for cfg in &bad_configs {
        assert!(
            matches!(
                gp(&x_train, &y_train, None, None, cfg),
                Err(SlimError::InvalidConfig(_))
            ),
            "expected InvalidConfig for {cfg:?}"
        );
    }
}

#[test]
fn test_gp_seed_reproducibility() {
    let (x_train, y_train, x_test, _) = dummy_data();
    let cfg = GpConfig {
        pop_size: 30,
        n_iter: 5,
        init_depth: 4,
        seed: 42,
        ..GpConfig::default()
    };

    let r1 = gp(&x_train, &y_train, None, None, &cfg).unwrap();
    let r2 = gp(&x_train, &y_train, None, None, &cfg).unwrap();

    assert_eq!(r1, r2);
    assert_eq!(r1.predict(&x_test).unwrap(), r2.predict(&x_test).unwrap());
}

#[test]
fn test_gp_n_jobs_exact_determinism() {
    let x_train = Matrix::from_rows(&[
        vec![1.0, 2.0, 0.5],
        vec![2.0, 1.0, 1.5],
        vec![3.0, 4.0, 2.5],
        vec![4.0, 3.0, 3.5],
        vec![5.0, 6.0, 4.5],
        vec![6.0, 5.0, 5.5],
    ])
    .unwrap();
    let y_train = vec![3.5, 4.5, 9.5, 10.5, 15.5, 16.5];
    let x_test = Matrix::from_rows(&[vec![2.5, 3.5, 1.0], vec![7.0, 8.0, 6.0]]).unwrap();
    let y_test = vec![7.0, 21.0];

    let cfg_seq = GpConfig {
        pop_size: 40,
        n_iter: 10,
        init_depth: 4,
        max_depth: Some(10),
        prob_const: 0.2,
        seed: 123,
        n_jobs: 1,
        ..GpConfig::default()
    };
    let cfg_par = GpConfig {
        n_jobs: 4,
        ..cfg_seq.clone()
    };

    let elite_seq = gp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_seq).unwrap();
    let elite_par = gp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_par).unwrap();

    assert_eq!(elite_seq.expr, elite_par.expr);
    assert_eq!(
        elite_seq.fitness.unwrap().to_bits(),
        elite_par.fitness.unwrap().to_bits()
    );
    assert_eq!(
        elite_seq.test_fitness.unwrap().to_bits(),
        elite_par.test_fitness.unwrap().to_bits()
    );
    assert_eq!(
        elite_seq.predict(&x_test).unwrap(),
        elite_par.predict(&x_test).unwrap()
    );
}

#[test]
fn test_gp_no_max_depth_and_enforced_max_depth() {
    let (x_train, y_train, _, _) = dummy_data();

    let unbounded = GpConfig {
        pop_size: 10,
        n_iter: 4,
        init_depth: 3,
        max_depth: None,
        ..GpConfig::default()
    };
    let res = gp(&x_train, &y_train, None, None, &unbounded).unwrap();
    assert!(res.fitness.is_some());

    let bounded = GpConfig {
        pop_size: 20,
        n_iter: 8,
        init_depth: 3,
        max_depth: Some(5),
        ..GpConfig::default()
    };
    let res_bounded = gp(&x_train, &y_train, None, None, &bounded).unwrap();
    assert!(res_bounded.depth <= 5);
    assert_eq!(res_bounded.depth, res_bounded.expr.depth());
}

#[test]
fn test_gp_maximization_with_r2_and_custom_fitness() {
    // Exact linear target: y = 2 * x0 + x1
    let x_train = Matrix::from_rows(&[
        vec![1.0, 0.5],
        vec![2.0, 1.5],
        vec![3.0, 0.0],
        vec![4.0, 2.0],
        vec![5.0, 1.0],
        vec![6.0, 3.0],
        vec![7.0, 2.5],
        vec![8.0, 4.0],
    ])
    .unwrap();
    let y_train: Vec<f64> = (0..x_train.n_rows())
        .map(|r| 2.0 * x_train.get(r, 0) + x_train.get(r, 1))
        .collect();

    let cfg_r2 = GpConfig {
        pop_size: 50,
        n_iter: 20,
        init_depth: 4,
        max_depth: Some(8),
        prob_const: 0.2,
        minimization: false,
        fitness_function: FitnessMetric::from(FitnessKind::R2),
        seed: 7,
        ..GpConfig::default()
    };

    let elite = gp(&x_train, &y_train, None, None, &cfg_r2).unwrap();
    let preds = elite.predict(&x_train).unwrap();
    let computed_r2 = r2_score(&y_train, &preds);
    assert!((elite.fitness.unwrap() - computed_r2).abs() < 1e-12);
    assert!(
        computed_r2 > 0.9,
        "expected GP maximizing R^2 on linear target to achieve > 0.9, got {computed_r2}"
    );

    // Custom fitness closure works across parallel evaluation as well.
    let custom_cfg = GpConfig {
        pop_size: 20,
        n_iter: 5,
        init_depth: 3,
        n_jobs: 2,
        minimization: true,
        fitness_function: FitnessMetric::custom("max_abs_err", |yt, yp| {
            yt.iter()
                .zip(yp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
        }),
        ..GpConfig::default()
    };
    let custom_elite = gp(&x_train, &y_train, None, None, &custom_cfg).unwrap();
    assert!(custom_elite.fitness.unwrap().is_finite());
}

#[test]
fn test_gp_save_and_load_roundtrip() {
    let (x_train, y_train, x_test, y_test) = dummy_data();
    let dir = temp_dir("model_io");
    let model_path = dir.join("nested").join("elite.json");

    let cfg = GpConfig {
        pop_size: 20,
        n_iter: 4,
        init_depth: 4,
        seed: 55,
        ..GpConfig::default()
    };
    let elite = gp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();
    elite.save_to_file(&model_path).unwrap();

    let loaded = GpIndividual::load_from_file(&model_path).unwrap();
    assert_eq!(loaded, elite);
    assert_eq!(
        loaded.predict(&x_test).unwrap(),
        elite.predict(&x_test).unwrap()
    );
    assert_eq!(
        loaded.get_tree_representation(),
        elite.get_tree_representation()
    );

    // Tampered depth/node_count metadata in JSON must be recomputed from `expr`.
    let raw_json = fs::read_to_string(&model_path).unwrap();
    let mut parsed: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
    parsed["depth"] = serde_json::json!(9999);
    parsed["node_count"] = serde_json::json!(1);
    let corrupt_path = dir.join("nested").join("corrupt_meta.json");
    fs::write(
        &corrupt_path,
        serde_json::to_string_pretty(&parsed).unwrap(),
    )
    .unwrap();

    let repaired = GpIndividual::load_from_file(&corrupt_path).unwrap();
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(repaired.depth, elite.expr.depth());
    assert_eq!(repaired.node_count, elite.expr.node_count());
    assert_eq!(repaired, elite);
}

#[test]
fn test_gp_deep_individual_save_and_load_roundtrip() {
    let target_depth = 220usize;
    let mut expr = ExprNode::Terminal(0);
    for _ in 1..target_depth {
        expr = ExprNode::Binary {
            op: FunctionOp::Add,
            left: Box::new(expr),
            right: Box::new(ExprNode::Constant(1.0)),
        };
    }

    let x = Matrix::from_rows(&[vec![1.5], vec![-2.5]]).unwrap();
    let y = vec![220.5, 216.5];
    let metric = FitnessMetric::from(FitnessKind::Rmse);

    let mut ind = GpIndividual::from_expr(expr);
    assert_eq!(ind.depth, target_depth);
    assert_eq!(ind.node_count, 2 * target_depth - 1);
    let fit = ind.evaluate(&metric, &x, &y, false).unwrap();
    assert!(fit.abs() < 1e-12);

    let dir = temp_dir("deep_io");
    let model_path = dir.join("deep_elite.json");
    ind.save_to_file(&model_path).unwrap();

    let loaded = GpIndividual::load_from_file(&model_path).unwrap();
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(loaded, ind);
    assert_eq!(loaded.depth, target_depth);
    assert_eq!(loaded.node_count, 2 * target_depth - 1);
    assert_eq!(loaded.predict(&x).unwrap(), vec![220.5, 216.5]);
}

#[test]
fn test_gp_regressions_constant_r2_depth2_predict_io_and_settings_schema() {
    let dir = temp_dir("regressions");

    // (a) Constant-y R2 maximization picks a perfect 1.0 predictor rather than -inf.
    let x_const = Matrix::from_rows(&[
        vec![1.0, 2.0],
        vec![2.0, 3.0],
        vec![3.0, 4.0],
        vec![4.0, 5.0],
        vec![5.0, 6.0],
        vec![6.0, 7.0],
    ])
    .unwrap();
    let y_const = vec![3.0; 6];
    let const_cfg = GpConfig {
        pop_size: 40,
        n_iter: 6,
        init_depth: 2,
        max_depth: Some(4),
        prob_const: 0.6,
        tree_constants: vec![3.0, 1.0, 2.0],
        minimization: false,
        fitness_function: FitnessMetric::from(FitnessKind::R2),
        seed: 11,
        ..GpConfig::default()
    };
    let const_elite = gp(&x_const, &y_const, None, None, &const_cfg).unwrap();
    assert_eq!(const_elite.fitness, Some(1.0));
    assert_eq!(const_elite.predict(&x_const).unwrap(), y_const);

    // (b) Bounded mutation at max_depth == Some(2) succeeds and writes canonical settings JSON.
    let log_path = dir.join("depth2.csv");
    let settings_path = dir.join("depth2_settings.csv");
    let depth2_cfg = GpConfig {
        dataset_name: "depth2_toy".to_string(),
        pop_size: 20,
        n_iter: 8,
        init_depth: 2,
        max_depth: Some(2),
        p_xo: 0.0,
        prob_const: 0.5,
        elitism: false,
        n_elites: 0,
        log_path: Some(log_path),
        log_level: LogLevel::Basic,
        verbose: false,
        seed: 23,
        ..GpConfig::default()
    };
    let elite = gp(&x_const, &y_const, None, None, &depth2_cfg).unwrap();
    assert!(elite.depth <= 2);
    assert_eq!(elite.depth, elite.expr.depth());
    assert!(elite.fitness.unwrap().is_finite());

    // (c) Trained elite rejects feature matrices with mismatched column count.
    let wider_x = Matrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
    assert_eq!(elite.n_features, Some(2));
    assert!(matches!(
        elite.predict(&wider_x),
        Err(SlimError::ShapeMismatch { .. })
    ));

    // (d) load_from_file rejects missing files and corrupt JSON.
    let missing_path = dir.join("missing.json");
    assert!(matches!(
        GpIndividual::load_from_file(&missing_path),
        Err(SlimError::Io(_))
    ));
    let corrupt_path = dir.join("corrupt.json");
    fs::write(&corrupt_path, "{ not valid json").unwrap();
    assert!(matches!(
        GpIndividual::load_from_file(&corrupt_path),
        Err(SlimError::Serialization(_))
    ));

    // (e) *_settings.csv matches canonical CommonSettingsRecord schema.
    let settings_line = fs::read_to_string(&settings_path)
        .unwrap()
        .lines()
        .next()
        .expect("settings row present")
        .to_string();
    let (_, json_csv) = settings_line.split_once(',').expect("run_id,json");
    let json_raw = json_csv
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .expect("quoted JSON column")
        .replace("\"\"", "\"");
    assert!(json_raw.contains(r#""algo":"StandardGP""#));
    let parsed: serde_json::Value = serde_json::from_str(&json_raw).unwrap();
    assert_eq!(parsed["algo"], "StandardGP");
    assert_eq!(parsed["verbose"], false);
    assert_eq!(parsed["log_level"].as_u64(), Some(1));
    assert_eq!(parsed["initializer"], "rhh");
    assert_eq!(
        parsed["tree_functions"],
        serde_json::json!(["add", "subtract", "multiply", "divide"])
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_gp_early_stopping_gen0_target_and_validation_patience_parity() {
    let x_train = Matrix::from_rows(&[
        vec![1.0, 2.0],
        vec![2.0, 1.0],
        vec![3.0, 4.0],
        vec![4.0, 3.0],
        vec![5.0, 6.0],
        vec![6.0, 5.0],
        vec![7.0, 8.0],
        vec![8.0, 7.0],
    ])
    .unwrap();
    let y_train: Vec<f64> = (0..x_train.n_rows())
        .map(|r| x_train.get(r, 0) + x_train.get(r, 1))
        .collect();
    let x_val = Matrix::from_rows(&[vec![1.5, 2.5], vec![3.5, 4.5]]).unwrap();
    let y_val = vec![4.0, 8.0];
    let x_test = Matrix::from_rows(&[vec![2.0, 3.0], vec![4.0, 5.0]]).unwrap();
    let y_test = vec![5.0, 9.0];

    // 1. Target fitness satisfied at generation 0 stops immediately without evolving generation 1.
    let target_cfg = GpConfig {
        pop_size: 12,
        n_iter: 10,
        init_depth: 3,
        max_depth: Some(6),
        early_stopping: EarlyStoppingConfig {
            target_fitness: Some(1e6),
            ..EarlyStoppingConfig::default()
        },
        seed: 19,
        ..GpConfig::default()
    };
    let mut seen_gens = Vec::new();
    let (gen0_elite, gen0_stats) = gp_with_validation_and_observer_and_stats(
        &x_train,
        &y_train,
        None,
        Some(&x_test),
        Some(&y_test),
        &target_cfg,
        |snap, _| {
            seen_gens.push(snap.generation);
            std::ops::ControlFlow::Continue(())
        },
    )
    .unwrap();
    assert_eq!(gen0_stats.stop_reason, StopReason::TargetReached);
    assert_eq!(gen0_stats.best_generation, 0);
    assert!(gen0_stats.best_validation_fitness.is_none());
    assert_eq!(gen0_stats.generations.len(), 1);
    assert_eq!(gen0_stats.generations[0].generation, 0);
    assert_eq!(seen_gens, vec![0]);
    assert!(gen0_elite.test_fitness.is_some());

    // 2. Explicit validation_data + patience stops early, matches n_jobs=1 vs 4, and syncs observer.
    let val_cfg_1 = GpConfig {
        pop_size: 16,
        n_iter: 20,
        init_depth: 2,
        max_depth: Some(4),
        prob_const: 1.0,
        tree_constants: vec![1.0],
        tree_functions: vec![FunctionOp::Add],
        early_stopping: EarlyStoppingConfig {
            patience: Some(2),
            min_delta: 0.0,
            ..EarlyStoppingConfig::default()
        },
        seed: 42,
        n_jobs: 1,
        ..GpConfig::default()
    };
    let val_cfg_4 = GpConfig {
        n_jobs: 4,
        ..val_cfg_1.clone()
    };
    let mut last_snap_expr = None;
    let (e1, s1) = gp_with_validation_and_observer_and_stats(
        &x_train,
        &y_train,
        Some((&x_val, &y_val)),
        Some(&x_test),
        Some(&y_test),
        &val_cfg_1,
        |snap, _| {
            last_snap_expr = Some(snap.elite.expr.clone());
            std::ops::ControlFlow::Continue(())
        },
    )
    .unwrap();
    let (e4, s4) = gp_with_validation_and_observer_and_stats(
        &x_train,
        &y_train,
        Some((&x_val, &y_val)),
        Some(&x_test),
        Some(&y_test),
        &val_cfg_4,
        |_, _| std::ops::ControlFlow::Continue(()),
    )
    .unwrap();
    assert_eq!(s1.stop_reason, StopReason::PatienceExhausted);
    assert!(s1.generations.len() <= val_cfg_1.n_iter);
    assert!(s1.best_validation_fitness.is_some());
    assert_eq!(last_snap_expr.as_ref(), Some(&e1.expr));
    assert_eq!(e1.expr, e4.expr);
    assert_eq!(
        e1.test_fitness.unwrap().to_bits(),
        e4.test_fitness.unwrap().to_bits()
    );
    assert_eq!(s1.best_generation, s4.best_generation);
    assert_eq!(
        s1.best_validation_fitness.unwrap().to_bits(),
        s4.best_validation_fitness.unwrap().to_bits()
    );

    // 3. Internal validation_fraction + strict 2-class / minimum-row error checks.
    let split_cfg = GpConfig {
        early_stopping: EarlyStoppingConfig {
            validation_fraction: Some(0.25),
            patience: Some(2),
            ..EarlyStoppingConfig::default()
        },
        ..val_cfg_1.clone()
    };
    let (es_elite, es_stats) = gp_with_stats(&x_train, &y_train, None, None, &split_cfg).unwrap();
    assert_eq!(es_stats.stop_reason, StopReason::PatienceExhausted);
    assert!(es_stats.best_validation_fitness.is_some());
    assert_eq!(es_elite.n_features, Some(2));

    let y_cls_bad = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let cls_cfg = GpConfig {
        fitness_function: FitnessMetric::SigmoidRmse { sigma: 1.0 },
        minimization: true,
        ..split_cfg
    };
    assert!(matches!(
        gp(&x_train, &y_cls_bad, None, None, &cls_cfg),
        Err(SlimError::InvalidInput(_))
    ));
}

#[test]
fn test_gp_parsimony_pressure_sign_and_lexicographic_tie_break_and_default_identity() {
    let x_train = Matrix::from_rows(&[
        vec![1.0, 0.5],
        vec![2.0, 1.5],
        vec![3.0, 0.0],
        vec![4.0, 2.0],
        vec![5.0, 1.0],
        vec![6.0, 3.0],
        vec![7.0, 2.5],
        vec![8.0, 4.0],
    ])
    .unwrap();
    let y_train: Vec<f64> = (0..x_train.n_rows())
        .map(|r| 2.0 * x_train.get(r, 0) + x_train.get(r, 1))
        .collect();

    // 1. Maximization (R2) with positive parsimony_coefficient penalizes size and keeps raw R2.
    let base_r2 = GpConfig {
        pop_size: 40,
        n_iter: 12,
        init_depth: 4,
        max_depth: Some(10),
        prob_const: 0.2,
        minimization: false,
        fitness_function: FitnessMetric::from(FitnessKind::R2),
        seed: 7,
        ..GpConfig::default()
    };
    let pen_r2 = GpConfig {
        parsimony_coefficient: 0.05,
        ..base_r2.clone()
    };
    let (elite_base, stats_base) = gp_with_stats(&x_train, &y_train, None, None, &base_r2).unwrap();
    let (elite_pen, stats_pen) = gp_with_stats(&x_train, &y_train, None, None, &pen_r2).unwrap();
    let raw_r2 = r2_score(&y_train, &elite_pen.predict(&x_train).unwrap());
    assert!((elite_pen.fitness.unwrap() - raw_r2).abs() < 1e-12);
    assert!(
        stats_pen.generations.last().unwrap().pop_nodes
            <= stats_base.generations.last().unwrap().pop_nodes,
        "positive parsimony under R2 maximization must not encourage larger trees"
    );
    assert!(elite_base.fitness.is_some());

    // 2. Lexicographic parsimony prefers smaller trees on near-tied zero-error populations.
    let y_zero = vec![0.0; x_train.n_rows()];
    let lex_off = GpConfig {
        pop_size: 30,
        n_iter: 8,
        init_depth: 3,
        max_depth: Some(6),
        prob_const: 1.0,
        tree_constants: vec![0.0],
        tree_functions: vec![FunctionOp::Add],
        elitism: false,
        seed: 31,
        ..GpConfig::default()
    };
    let lex_on = GpConfig {
        lexicographic_parsimony: true,
        ..lex_off.clone()
    };
    let (_, s_off) = gp_with_stats(&x_train, &y_zero, None, None, &lex_off).unwrap();
    let (_, s_on) = gp_with_stats(&x_train, &y_zero, None, None, &lex_on).unwrap();
    assert!(
        s_on.generations.last().unwrap().pop_nodes <= s_off.generations.last().unwrap().pop_nodes
    );

    // 3. Default early_stopping & zero parsimony produce bit-exact results to gp().
    let plain = gp(&x_train, &y_train, None, None, &base_r2).unwrap();
    assert_eq!(plain.expr, elite_base.expr);
    assert_eq!(
        plain.fitness.unwrap().to_bits(),
        elite_base.fitness.unwrap().to_bits()
    );
    assert_eq!(stats_base.stop_reason, StopReason::Completed);
    assert_eq!(stats_base.best_generation, base_r2.n_iter);
    assert!(stats_base.best_validation_fitness.is_none());
}

#[test]
fn gp_covariant_parsimony_erc_const_mutation_thread_invariance_and_default_parity() {
    let (x_train, y_train, x_test, y_test) = dummy_data();
    let x_rich = Matrix::from_rows(&[
        vec![1.0, 2.0],
        vec![2.0, -1.0],
        vec![3.0, 0.5],
        vec![4.0, 1.5],
        vec![5.0, -2.0],
        vec![6.0, 3.0],
        vec![7.0, 0.0],
        vec![8.0, 2.5],
    ])
    .unwrap();
    let y_rich: Vec<f64> = (0..x_rich.n_rows())
        .map(|r| 2.0 * x_rich.get(r, 0) - 0.5 * x_rich.get(r, 1) + 1.25)
        .collect();

    // 1. Default parity with explicit v0.4.0 fields.
    let base = GpConfig {
        pop_size: 24,
        n_iter: 6,
        init_depth: 3,
        max_depth: Some(8),
        seed: 19,
        ..GpConfig::default()
    };
    let explicit_default = GpConfig {
        covariant_parsimony: false,
        erc_range: None,
        p_const_mutate: 0.0,
        const_mutate_sigma: 0.1,
        grow_terminal_prob: None,
        ..base.clone()
    };
    let e_base = gp(&x_rich, &y_rich, None, None, &base).unwrap();
    let e_def = gp(&x_rich, &y_rich, None, None, &explicit_default).unwrap();
    assert_eq!(e_base.expr, e_def.expr);
    assert_eq!(
        e_base.fitness.unwrap().to_bits(),
        e_def.fitness.unwrap().to_bits()
    );

    // 2. Thread-count invariance (n_jobs=1 vs n_jobs=4) with all new GP options enabled.
    let adv_1t = GpConfig {
        pop_size: 24,
        n_iter: 8,
        init_depth: 4,
        max_depth: Some(10),
        p_xo: 0.5,
        prob_const: 0.3,
        covariant_parsimony: true,
        erc_range: Some((-3.0, 3.0)),
        p_const_mutate: 0.25,
        const_mutate_sigma: 0.2,
        grow_terminal_prob: Some(0.5),
        seed: 42,
        n_jobs: 1,
        ..GpConfig::default()
    };
    let adv_4t = GpConfig {
        n_jobs: 4,
        ..adv_1t.clone()
    };
    let e1 = gp(&x_rich, &y_rich, Some(&x_test), Some(&y_test), &adv_1t).unwrap();
    let e4 = gp(&x_rich, &y_rich, Some(&x_test), Some(&y_test), &adv_4t).unwrap();
    assert_eq!(e1.expr, e4.expr);
    assert_eq!(e1.fitness.unwrap().to_bits(), e4.fitness.unwrap().to_bits());
    assert_eq!(
        e1.test_fitness.unwrap().to_bits(),
        e4.test_fitness.unwrap().to_bits()
    );
    let p1: Vec<u64> = e1
        .predict(&x_test)
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();
    let p4: Vec<u64> = e4
        .predict(&x_test)
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();
    assert_eq!(p1, p4);

    // 3. Scale-adaptive covariant parsimony: unlike fixed scalar parsimony, covariant parsimony
    //    adapts automatically when target values are scaled by 1e-3 without collapsing to stumps.
    let y_tiny: Vec<f64> = y_rich.iter().map(|&y| y * 1e-3).collect();
    let (_, stats_cov) = gp_with_stats(
        &x_rich,
        &y_tiny,
        None,
        None,
        &GpConfig {
            pop_size: 32,
            n_iter: 6,
            init_depth: 4,
            max_depth: Some(10),
            covariant_parsimony: true,
            parsimony_coefficient: 0.0,
            seed: 7,
            ..GpConfig::default()
        },
    )
    .unwrap();
    let (_, stats_fixed) = gp_with_stats(
        &x_rich,
        &y_tiny,
        None,
        None,
        &GpConfig {
            pop_size: 32,
            n_iter: 6,
            init_depth: 4,
            max_depth: Some(10),
            covariant_parsimony: false,
            parsimony_coefficient: 0.5,
            seed: 7,
            ..GpConfig::default()
        },
    )
    .unwrap();
    assert!(
        stats_cov.generations.last().unwrap().pop_nodes
            > stats_fixed.generations.last().unwrap().pop_nodes,
        "covariant parsimony should not crush tiny-target trees like fixed parsimony_coefficient=0.5"
    );

    // 4. Config validation rejects invalid p_const_mutate / const_mutate_sigma / grow_terminal_prob.
    for bad_p in [-0.1, 1.1, f64::NAN] {
        let cfg = GpConfig {
            p_const_mutate: bad_p,
            ..base.clone()
        };
        assert!(matches!(
            gp(&x_train, &y_train, None, None, &cfg),
            Err(SlimError::InvalidConfig(_))
        ));
    }
    for bad_sigma in [-0.1, f64::NAN, f64::INFINITY] {
        let cfg = GpConfig {
            const_mutate_sigma: bad_sigma,
            ..base.clone()
        };
        assert!(matches!(
            gp(&x_train, &y_train, None, None, &cfg),
            Err(SlimError::InvalidConfig(_))
        ));
    }
}
