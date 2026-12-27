use slim_gsgp::algorithms::{EarlyStoppingConfig, StopReason};
use slim_gsgp::fitness::{evaluate_fitness, r2_score, rmse};
use slim_gsgp::functions::sigmoid;
use slim_gsgp::slim::{
    slim, slim_with_stats, slim_with_validation_and_observer_and_stats, SlimBlock, SlimConfig,
    SlimIndividual, SlimPopulation,
};
use slim_gsgp::tree::ExprNode;
use slim_gsgp::types::{
    FitnessKind, FitnessMetric, FunctionOp, InitializerKind, LogLevel, Matrix, SlimError,
    SlimOperator, SlimVersion,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "slim_gsgp_slim_test_{label}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn tiny_data() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let x_train = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
    let y_train = vec![1.0, 0.0];
    let x_test = Matrix::from_rows(&[vec![5.0, 6.0], vec![7.0, 8.0]]).unwrap();
    let y_test = vec![1.0, 0.0];
    (x_train, y_train, x_test, y_test)
}

fn synthetic_regression_data() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let make = |offset: usize, n: usize| -> (Matrix, Vec<f64>) {
        let mut rows = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let t = (offset + i) as f64 * 0.25 - 2.0;
            let x0 = t;
            let x1 = t * 0.5 + 1.0;
            let x2 = (t * 0.7).sin();
            let x3 = (t * 0.3).cos() + 0.5;
            rows.push(vec![x0, x1, x2, x3]);
            y.push(2.0 * x0 - x1 + 0.5 * x2 * x3 + 1.5);
        }
        (Matrix::from_rows(&rows).unwrap(), y)
    };
    let (x_train, y_train) = make(0, 20);
    let (x_test, y_test) = make(20, 10);
    (x_train, y_train, x_test, y_test)
}

fn fast_config() -> SlimConfig {
    SlimConfig {
        pop_size: 20,
        n_iter: 5,
        init_depth: 3,
        max_depth: Some(12),
        p_inflate: 0.5,
        seed: 42,
        ..SlimConfig::default()
    }
}

fn assert_vec_close(a: &[f64], b: &[f64], tol: f64, ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            (x - y).abs() <= tol,
            "{ctx}: index {i} differed: {x} vs {y} (diff {})",
            (x - y).abs()
        );
    }
}

#[test]
fn test_slim_valid_inputs() {
    let (x_train, y_train, _, _) = tiny_data();
    let cfg = SlimConfig {
        n_iter: 3,
        pop_size: 16,
        init_depth: 3,
        max_depth: Some(12),
        ..SlimConfig::default()
    };
    let result = slim(&x_train, &y_train, None, None, &cfg).expect("valid slim run");
    assert!(result.fitness.expect("train fitness set").is_finite());
    assert!(result.test_fitness.is_none());
    assert!(result.size >= 1);
}

#[test]
fn test_slim_invalid_inputs_and_configs() {
    let (x_train, y_train, x_test, y_test) = tiny_data();
    let base = fast_config();

    // Shape mismatches.
    assert!(matches!(
        slim(&x_train, &[1.0], None, None, &base),
        Err(SlimError::ShapeMismatch { .. })
    ));
    let x_bad_cols = Matrix::from_rows(&[vec![1.0, 2.0, 3.0]]).unwrap();
    assert!(matches!(
        slim(&x_train, &y_train, Some(&x_bad_cols), Some(&[1.0]), &base),
        Err(SlimError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        slim(&x_train, &y_train, Some(&x_test), Some(&[1.0]), &base),
        Err(SlimError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        slim(&x_train, &y_train, None, Some(&y_test), &base),
        Err(SlimError::InvalidInput(_))
    ));

    // Out-of-range prob_const.
    for bad_pc in [-0.1, 1.5, f64::NAN] {
        let mut cfg = base.clone();
        cfg.prob_const = bad_pc;
        assert!(matches!(
            slim(&x_train, &y_train, None, None, &cfg),
            Err(SlimError::InvalidConfig(_))
        ));
    }

    // Out-of-range p_inflate.
    for bad_pi in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
        let mut cfg = base.clone();
        cfg.p_inflate = bad_pi;
        assert!(matches!(
            slim(&x_train, &y_train, None, None, &cfg),
            Err(SlimError::InvalidConfig(_))
        ));
    }

    // Invalid n_iter, pop_size, init_depth, n_jobs, tournament_size, elitism.
    let mut bad = base.clone();
    bad.n_iter = 0;
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = base.clone();
    bad.pop_size = 0;
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = base.clone();
    bad.init_depth = 1;
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = base.clone();
    bad.n_jobs = 0;
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = base.clone();
    bad.tournament_size = 1;
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = base.clone();
    bad.elitism = true;
    bad.n_elites = 0;
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = base.clone();
    bad.elitism = true;
    bad.n_elites = bad.pop_size + 1;
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    // Invalid ms bounds.
    let mut bad = base.clone();
    bad.ms_lower = 2.0;
    bad.ms_upper = 1.0;
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = base.clone();
    bad.ms_upper = f64::NAN;
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    // max_depth must be >= init_depth + 6.
    let mut bad = base.clone();
    bad.init_depth = 6;
    bad.max_depth = Some(11);
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    // Boundary max_depth == init_depth + 6 must succeed.
    let mut ok_bound = base.clone();
    ok_bound.init_depth = 3;
    ok_bound.max_depth = Some(9);
    ok_bound.n_iter = 2;
    assert!(slim(&x_train, &y_train, None, None, &ok_bound).is_ok());

    // Empty functions/constants or non-finite constants.
    let mut bad = base.clone();
    bad.tree_functions.clear();
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = base.clone();
    bad.tree_constants.clear();
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = base;
    bad.tree_constants = vec![1.0, f64::INFINITY];
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));
}

#[test]
fn test_slim_seed_reproducibility() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data();
    let cfg = fast_config();
    let r1 = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();
    let r2 = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();

    assert_eq!(r1.fitness, r2.fitness);
    assert_eq!(r1.test_fitness, r2.test_fitness);
    assert_eq!(r1.size, r2.size);
    assert_eq!(r1.depth, r2.depth);
    assert_eq!(r1.nodes_count, r2.nodes_count);
    assert_eq!(
        r1.get_tree_representation().unwrap(),
        r2.get_tree_representation().unwrap()
    );
    assert_eq!(r1.predict(&x_test).unwrap(), r2.predict(&x_test).unwrap());
}

#[test]
fn test_slim_n_jobs_parallel_exact_equality_with_single_thread() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data();
    let mut cfg1 = fast_config();
    cfg1.pop_size = 32;
    cfg1.n_iter = 8;
    cfg1.n_jobs = 1;

    let mut cfg4 = cfg1.clone();
    cfg4.n_jobs = 4;

    let single = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg1).unwrap();
    let parallel = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg4).unwrap();

    assert_eq!(single.fitness, parallel.fitness);
    assert_eq!(single.test_fitness, parallel.test_fitness);
    assert_eq!(single.size, parallel.size);
    assert_eq!(single.depth, parallel.depth);
    assert_eq!(single.nodes_count, parallel.nodes_count);
    assert_eq!(single.blocks, parallel.blocks);
    assert_eq!(
        single.predict(&x_test).unwrap(),
        parallel.predict(&x_test).unwrap()
    );
}

#[test]
fn test_slim_all_six_versions_predict_matches_cached_semantics_and_test_fitness() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data();
    let versions = [
        SlimVersion::PlusSig2,
        SlimVersion::MulSig2,
        SlimVersion::PlusSig1,
        SlimVersion::MulSig1,
        SlimVersion::PlusAbs,
        SlimVersion::MulAbs,
    ];

    for version in versions {
        let cfg = SlimConfig {
            slim_version: version,
            pop_size: 24,
            n_iter: 12,
            init_depth: 3,
            max_depth: Some(15),
            p_inflate: 0.7,
            seed: 101,
            reconstruct: true,
            test_elite: true,
            ..SlimConfig::default()
        };
        let elite = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg)
            .unwrap_or_else(|e| panic!("{version} failed: {e}"));

        assert_eq!(elite.version, version);
        assert!(
            elite.depth <= 15,
            "{version} exceeded max_depth: {}",
            elite.depth
        );
        assert_eq!(
            elite.nodes_count,
            elite.nodes_collection.iter().sum::<usize>() + (elite.size - 1)
        );

        let pred_train = elite.predict(&x_train).unwrap();
        let cached_train = elite.aggregated_train_semantics().unwrap();
        assert_vec_close(&pred_train, &cached_train, 1e-10, version.as_str());

        let train_fit = evaluate_fitness(&cfg.fitness_function, &y_train, &pred_train);
        assert!(
            (train_fit - elite.fitness.unwrap()).abs() <= 1e-10,
            "{version}: train_fit {train_fit} != cached {:?}",
            elite.fitness
        );

        let pred_test = elite.predict(&x_test).unwrap();
        let cached_test = elite.aggregated_test_semantics().unwrap();
        assert_vec_close(&pred_test, &cached_test, 1e-10, version.as_str());

        let test_fit = evaluate_fitness(&cfg.fitness_function, &y_test, &pred_test);
        assert!(
            (test_fit - elite.test_fitness.unwrap()).abs() <= 1e-10,
            "{version}: test_fit {test_fit} != cached {:?}",
            elite.test_fitness
        );

        let repr = elite.get_tree_representation().unwrap();
        assert!(!repr.is_empty());
        if elite.size > 1 {
            let expected_sep = format!(" {} ", version.operator().symbol());
            assert!(
                repr.contains(&expected_sep),
                "{version}: expected '{expected_sep}' in '{repr}'"
            );
        }
    }
}

#[test]
fn test_slim_copy_parent_modes_and_max_depth_options() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data();

    // 1. Tight depth cap (init_depth + 6) with both copy_parent=true and copy_parent=false.
    for version in [SlimVersion::PlusSig2, SlimVersion::MulAbs] {
        for copy_parent in [true, false] {
            let cfg = SlimConfig {
                slim_version: version,
                pop_size: 20,
                n_iter: 15,
                init_depth: 3,
                max_depth: Some(9),
                p_inflate: 0.9,
                copy_parent,
                seed: 7,
                ..SlimConfig::default()
            };
            let elite = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();
            assert!(
                elite.depth <= 9,
                "{version} copy_parent={copy_parent}: depth {} > 9",
                elite.depth
            );
            assert_vec_close(
                &elite.predict(&x_train).unwrap(),
                &elite.aggregated_train_semantics().unwrap(),
                1e-10,
                "tight depth cap",
            );
        }
    }

    // 2. Pure deflate (p_inflate = 0.0): copy_parent=true keeps size == 1;
    // with copy_parent=false and odd n_iter=7, size alternates 1->2->1->...->2.
    let cfg_copy = SlimConfig {
        pop_size: 20,
        n_iter: 7,
        init_depth: 3,
        max_depth: Some(12),
        p_inflate: 0.0,
        copy_parent: true,
        elitism: false,
        seed: 13,
        ..SlimConfig::default()
    };
    let stayed_single = slim(&x_train, &y_train, None, None, &cfg_copy).unwrap();
    assert_eq!(stayed_single.size, 1);

    let mut cfg_no_copy = cfg_copy;
    cfg_no_copy.copy_parent = false;
    let mutated = slim(&x_train, &y_train, None, None, &cfg_no_copy).unwrap();
    assert_eq!(mutated.size, 2);
    assert_vec_close(
        &mutated.predict(&x_train).unwrap(),
        &mutated.aggregated_train_semantics().unwrap(),
        1e-10,
        "p_inflate=0 copy_parent=false",
    );

    // 3. max_depth = None allows unbounded block growth with p_inflate = 1.0.
    let cfg_unbounded = SlimConfig {
        slim_version: SlimVersion::PlusSig1,
        pop_size: 12,
        n_iter: 12,
        init_depth: 3,
        max_depth: None,
        p_inflate: 1.0,
        elitism: false,
        seed: 29,
        ..SlimConfig::default()
    };
    let unbounded = slim(
        &x_train,
        &y_train,
        Some(&x_test),
        Some(&y_test),
        &cfg_unbounded,
    )
    .unwrap();
    assert_eq!(unbounded.size, 13);
    assert!(unbounded.depth > 12);
    assert_vec_close(
        &unbounded.predict(&x_train).unwrap(),
        &unbounded.aggregated_train_semantics().unwrap(),
        1e-10,
        "max_depth=None",
    );
}

#[test]
fn test_slim_reconstruct_false_disables_predict_and_matches_evolution() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data();

    let cfg_true = SlimConfig {
        slim_version: SlimVersion::MulSig2,
        pop_size: 20,
        n_iter: 8,
        init_depth: 3,
        max_depth: Some(15),
        p_inflate: 0.6,
        reconstruct: true,
        seed: 55,
        ..SlimConfig::default()
    };
    let mut cfg_false = cfg_true.clone();
    cfg_false.reconstruct = false;

    let with_recon = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_true).unwrap();
    let without_recon = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_false).unwrap();

    assert!(without_recon.blocks.is_none());
    assert!(matches!(
        without_recon.predict(&x_test),
        Err(SlimError::PredictionUnavailable(_))
    ));
    assert!(matches!(
        without_recon.get_tree_representation(),
        Err(SlimError::PredictionUnavailable(_))
    ));
    assert_eq!(with_recon.fitness, without_recon.fitness);
    assert_eq!(with_recon.test_fitness, without_recon.test_fitness);
    assert_eq!(with_recon.size, without_recon.size);
    assert_eq!(with_recon.depth, without_recon.depth);
    assert_eq!(with_recon.nodes_count, without_recon.nodes_count);

    // Also verify Gen-0 elite survival with reconstruct=false still blocks predict().
    let cfg_gen0_elite = SlimConfig {
        pop_size: 10,
        n_iter: 1,
        init_depth: 3,
        max_depth: Some(12),
        p_inflate: 0.0,
        copy_parent: true,
        elitism: true,
        reconstruct: false,
        seed: 55,
        ..SlimConfig::default()
    };
    let gen0_elite = slim(&x_train, &y_train, None, None, &cfg_gen0_elite).unwrap();
    assert!(matches!(
        gen0_elite.predict(&x_train),
        Err(SlimError::PredictionUnavailable(_))
    ));
}

#[test]
fn test_slim_saving_and_loading_roundtrip() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data();
    let cfg = SlimConfig {
        slim_version: SlimVersion::PlusAbs,
        pop_size: 20,
        n_iter: 8,
        init_depth: 3,
        max_depth: Some(15),
        p_inflate: 0.7,
        seed: 88,
        reconstruct: true,
        ..SlimConfig::default()
    };
    let elite = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();

    let dir = temp_dir("save_load");
    let path = dir.join("nested").join("slim_model.json");
    elite.save_to_file(&path).unwrap();
    let loaded = SlimIndividual::load_from_file(&path).unwrap();
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(elite.version, loaded.version);
    assert_eq!(elite.size, loaded.size);
    assert_eq!(elite.depth, loaded.depth);
    assert_eq!(elite.nodes_count, loaded.nodes_count);
    assert!((elite.fitness.unwrap() - loaded.fitness.unwrap()).abs() <= 1e-12);
    assert!((elite.test_fitness.unwrap() - loaded.test_fitness.unwrap()).abs() <= 1e-12);
    assert_eq!(
        elite.get_tree_representation().unwrap(),
        loaded.get_tree_representation().unwrap()
    );
    assert_vec_close(
        &elite.predict(&x_test).unwrap(),
        &loaded.predict(&x_test).unwrap(),
        1e-12,
        "save/load roundtrip predict",
    );
    // Cached semantics are intentionally skipped during serialization.
    assert!(loaded.train_semantics().is_empty());
    assert!(loaded.test_semantics().is_none());
}

#[test]
fn test_slim_csv_logging_levels_1_to_4_and_noop() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data();
    let dir = temp_dir("logging");

    // 1. No files written when log_path is None or log_level is None.
    let noop_path = dir.join("should_not_exist.csv");
    let cfg_none_level = SlimConfig {
        log_path: Some(noop_path.clone()),
        log_level: LogLevel::None,
        ..fast_config()
    };
    slim(
        &x_train,
        &y_train,
        Some(&x_test),
        Some(&y_test),
        &cfg_none_level,
    )
    .unwrap();
    assert!(!noop_path.exists());
    assert!(!dir.join("should_not_exist_settings.csv").exists());

    // 2. Levels 1..=4 produce exact column counts and settings CSV.
    let cases = [
        (
            LogLevel::Basic,
            11usize,
            "level1.csv",
            "level1_settings.csv",
        ),
        (
            LogLevel::Diversity,
            13usize,
            "level2.csv",
            "level2_settings.csv",
        ),
        (
            LogLevel::Population,
            13usize,
            "level3.csv",
            "level3_settings.csv",
        ),
        (LogLevel::Full, 15usize, "level4.csv", "level4_settings.csv"),
    ];

    for (level, expected_cols, csv_name, settings_name) in cases {
        let log_path = dir.join(csv_name);
        let settings_path = dir.join(settings_name);
        let cfg = SlimConfig {
            dataset_name: "synth_reg".to_string(),
            slim_version: SlimVersion::MulSig1,
            pop_size: 12,
            n_iter: 4,
            init_depth: 3,
            max_depth: Some(12),
            log_path: Some(log_path.clone()),
            log_level: level,
            seed: 21,
            ..SlimConfig::default()
        };
        slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();

        let csv_text = fs::read_to_string(&log_path).expect("log CSV exists");
        let lines: Vec<&str> = csv_text.lines().filter(|l| !l.is_empty()).collect();
        assert_eq!(lines.len(), cfg.n_iter + 1);

        let first_cols: Vec<&str> = lines[0].split(',').collect();
        assert_eq!(
            first_cols.len(),
            expected_cols,
            "level {level:?} column count"
        );
        assert_eq!(first_cols[0], "SLIM*SIG1");
        let run_id = first_cols[1];
        assert_eq!(first_cols[2], "synth_reg");
        assert_eq!(*first_cols.last().unwrap(), level.as_u8().to_string());

        if matches!(level, LogLevel::Diversity | LogLevel::Full) {
            let div: f64 = first_cols[10].parse().expect("numeric diversity");
            let std: f64 = first_cols[11].parse().expect("numeric fit_std");
            assert!(div.is_finite() && div >= 0.0);
            assert!(std.is_finite() && std >= 0.0);
        }
        if matches!(level, LogLevel::Population | LogLevel::Full) {
            let nodes_col = if level == LogLevel::Population {
                10
            } else {
                12
            };
            let fits_col = nodes_col + 1;
            assert_eq!(
                first_cols[nodes_col].split_whitespace().count(),
                cfg.pop_size
            );
            assert_eq!(
                first_cols[fits_col].split_whitespace().count(),
                cfg.pop_size
            );
        }

        let settings_text = fs::read_to_string(&settings_path).expect("settings CSV exists");
        assert!(settings_text.contains(run_id));
        assert!(settings_text.contains("SLIM*SIG1"));
        assert!(settings_text.contains("p_inflate"));
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_slim_custom_binarized_rmse_and_maximization_r2() {
    // Binary classification with custom binarized_rmse fitness metric.
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for i in 0..30 {
        let x0 = (i as f64 - 15.0) * 0.2;
        let x1 = ((i * 3) as f64 * 0.1).sin();
        rows.push(vec![x0, x1]);
        labels.push(if x0 + 0.5 * x1 >= 0.0 { 1.0 } else { 0.0 });
    }
    let x_train = Matrix::from_rows(&rows[..20]).unwrap();
    let y_train = labels[..20].to_vec();
    let x_test = Matrix::from_rows(&rows[20..]).unwrap();
    let y_test = labels[20..].to_vec();

    let binarized_rmse_fn = |y_true: &[f64], y_pred: &[f64]| -> f64 {
        let binarized: Vec<f64> = y_pred
            .iter()
            .map(|&p| if sigmoid(p) >= 0.5 { 1.0 } else { 0.0 })
            .collect();
        rmse(y_true, &binarized)
    };

    let cfg_cls = SlimConfig {
        dataset_name: "binary_cls".to_string(),
        slim_version: SlimVersion::PlusSig2,
        pop_size: 24,
        n_iter: 10,
        init_depth: 3,
        max_depth: Some(12),
        p_inflate: 0.5,
        fitness_function: FitnessMetric::custom("binarized_rmse", binarized_rmse_fn),
        minimization: true,
        seed: 77,
        ..SlimConfig::default()
    };

    let cls_elite = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_cls).unwrap();
    let pred_test = cls_elite.predict(&x_test).unwrap();
    let manual_test_fit = binarized_rmse_fn(&y_test, &pred_test);
    assert!(
        (manual_test_fit - cls_elite.test_fitness.unwrap()).abs() <= 1e-10,
        "custom binarized_rmse mismatch: {manual_test_fit} vs {:?}",
        cls_elite.test_fitness
    );
    assert!((0.0..=1.0).contains(&manual_test_fit));

    // Maximization with R2.
    let (xr_tr, yr_tr, xr_te, yr_te) = synthetic_regression_data();
    let cfg_r2 = SlimConfig {
        slim_version: SlimVersion::PlusSig1,
        pop_size: 24,
        n_iter: 10,
        init_depth: 3,
        max_depth: Some(12),
        p_inflate: 0.5,
        fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
        minimization: false,
        seed: 33,
        ..SlimConfig::default()
    };
    let r2_elite = slim(&xr_tr, &yr_tr, Some(&xr_te), Some(&yr_te), &cfg_r2).unwrap();
    let r2_preds = r2_elite.predict(&xr_te).unwrap();
    assert!((r2_score(&yr_te, &r2_preds) - r2_elite.test_fitness.unwrap()).abs() <= 1e-10);
}

#[test]
fn test_slim_initializers_and_elitism_false() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data();
    for init in [
        InitializerKind::Rhh,
        InitializerKind::Grow,
        InitializerKind::Full,
    ] {
        let cfg = SlimConfig {
            initializer: init,
            elitism: false,
            n_elites: 0,
            pop_size: 16,
            n_iter: 4,
            init_depth: 3,
            max_depth: Some(12),
            seed: 17,
            ..SlimConfig::default()
        };
        let elite = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();
        assert!(elite.fitness.unwrap().is_finite());
        assert!(elite.test_fitness.unwrap().is_finite());
    }
}

#[test]
fn test_slim_load_from_file_equals_original_and_rejects_corrupt_json() {
    let dir = temp_dir("serde_validation");
    let base = SlimBlock::Base(ExprNode::Binary {
        op: FunctionOp::Add,
        left: Box::new(ExprNode::Terminal(0)),
        right: Box::new(ExprNode::Constant(2.0)),
    });
    let delta = SlimBlock::TwoTreeDelta {
        tree1: ExprNode::Terminal(1),
        tree2: ExprNode::Constant(-1.0),
        ms: 0.5,
        operator: SlimOperator::Sum,
    };
    let mut original = SlimIndividual::from_blocks(SlimVersion::PlusSig2, vec![base, delta]);
    original.fitness = Some(1.25);
    original.test_fitness = Some(2.5);

    let ok_path = dir.join("valid.json");
    original.save_to_file(&ok_path).unwrap();
    let loaded = SlimIndividual::load_from_file(&ok_path).unwrap();
    assert_eq!(loaded, original);

    // Mismatched operator in JSON file must fail load_from_file.
    let raw_json = fs::read_to_string(&ok_path).unwrap();
    let mismatched_op = raw_json.replace("\"Sum\"", "\"Mul\"");
    let bad_op_path = dir.join("bad_op.json");
    fs::write(&bad_op_path, mismatched_op).unwrap();
    assert!(matches!(
        SlimIndividual::load_from_file(&bad_op_path),
        Err(SlimError::Serialization(_))
    ));

    // Empty blocks array must fail load_from_file.
    let bad_empty_path = dir.join("empty_blocks.json");
    fs::write(
        &bad_empty_path,
        r#"{"version":"PlusSig2","blocks":[],"size":0,"nodes_collection":[],"nodes_count":0,"depth_collection":[],"depth":0,"fitness":null,"test_fitness":null}"#,
    )
    .unwrap();
    assert!(matches!(
        SlimIndividual::load_from_file(&bad_empty_path),
        Err(SlimError::Serialization(_))
    ));

    // Incompatible version vs block variant must fail load_from_file.
    let mismatched_ver = raw_json.replace("\"PlusSig2\"", "\"PlusSig1\"");
    let bad_ver_path = dir.join("bad_ver.json");
    fs::write(&bad_ver_path, mismatched_ver).unwrap();
    assert!(matches!(
        SlimIndividual::load_from_file(&bad_ver_path),
        Err(SlimError::Serialization(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_slim_regressions_extreme_ms_builders_population_predict_and_settings_schema() {
    let (x_train, y_train, x_test, y_test) = tiny_data();
    let dir = temp_dir("regressions");

    // (a) Extreme finite ms bounds whose difference overflows f64 do not panic.
    let extreme_cfg = SlimConfig {
        pop_size: 8,
        n_iter: 3,
        init_depth: 3,
        max_depth: Some(12),
        ms_lower: -1e308,
        ms_upper: 1e308,
        reconstruct: false,
        seed: 5,
        ..SlimConfig::default()
    };
    let extreme_elite = slim(&x_train, &y_train, None, None, &extreme_cfg)
        .expect("extreme ms bounds should not panic");
    assert!(extreme_elite.fitness.is_some());

    // (b) try_from_blocks rejects invalid blocks, evaluate works, and SlimPopulation accessors work.
    let base = SlimBlock::Base(ExprNode::Terminal(0));
    let valid_delta = SlimBlock::TwoTreeDelta {
        tree1: ExprNode::Terminal(1),
        tree2: ExprNode::Constant(0.0),
        ms: 0.5,
        operator: SlimOperator::Sum,
    };
    let wrong_op_delta = SlimBlock::TwoTreeDelta {
        tree1: ExprNode::Terminal(1),
        tree2: ExprNode::Constant(0.0),
        ms: 0.5,
        operator: SlimOperator::Mul,
    };
    let wrong_kind_delta = SlimBlock::OneTreeDelta {
        tree: ExprNode::Terminal(1),
        ms: 0.5,
        operator: SlimOperator::Sum,
        sigmoid: true,
    };
    let nan_ms_delta = SlimBlock::TwoTreeDelta {
        tree1: ExprNode::Terminal(1),
        tree2: ExprNode::Constant(0.0),
        ms: f64::NAN,
        operator: SlimOperator::Sum,
    };

    for bad_blocks in [
        vec![],
        vec![valid_delta.clone()],
        vec![base.clone(), base.clone()],
        vec![base.clone(), wrong_op_delta],
        vec![base.clone(), wrong_kind_delta],
        vec![base.clone(), nan_ms_delta],
    ] {
        assert!(matches!(
            SlimIndividual::try_from_blocks(SlimVersion::PlusSig2, bad_blocks),
            Err(SlimError::InvalidInput(_))
        ));
    }

    let mut ind =
        SlimIndividual::try_from_blocks(SlimVersion::PlusSig2, vec![base, valid_delta]).unwrap();
    let metric = FitnessMetric::Builtin(FitnessKind::Rmse);
    let train_score = ind.evaluate(&metric, &x_train, &y_train, false).unwrap();
    let test_score = ind.evaluate(&metric, &x_test, &y_test, true).unwrap();
    assert!((train_score - rmse(&y_train, &ind.predict(&x_train).unwrap())).abs() < 1e-12);
    assert!((test_score - rmse(&y_test, &ind.predict(&x_test).unwrap())).abs() < 1e-12);
    assert_eq!(ind.fitness, Some(train_score));
    assert_eq!(ind.test_fitness, Some(test_score));

    let empty_pop = SlimPopulation::new(vec![]);
    assert!(empty_pop.is_empty());
    assert_eq!(empty_pop.len(), 0);
    assert!(empty_pop.individuals().is_empty());

    let pop = SlimPopulation::new(vec![ind.clone()]);
    assert!(!pop.is_empty());
    assert_eq!(pop.len(), 1);
    assert_eq!(pop.individuals(), &[ind.clone()]);
    assert_eq!(pop.nodes_count, ind.nodes_count);

    // (c) Trained elite rejects feature matrices with mismatched column count.
    let log_path = dir.join("slim_reg.csv");
    let settings_path = dir.join("slim_reg_settings.csv");
    let trained_cfg = SlimConfig {
        dataset_name: "slim_reg".to_string(),
        slim_version: SlimVersion::PlusSig2,
        pop_size: 10,
        n_iter: 3,
        init_depth: 3,
        max_depth: Some(12),
        log_path: Some(log_path),
        log_level: LogLevel::Basic,
        verbose: false,
        seed: 13,
        ..SlimConfig::default()
    };
    let elite = slim(&x_train, &y_train, None, None, &trained_cfg).unwrap();
    let wider_x = Matrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
    assert_eq!(elite.n_features, Some(2));
    assert!(matches!(
        elite.predict(&wider_x),
        Err(SlimError::ShapeMismatch { .. })
    ));

    // (d) *_settings.csv matches canonical CommonSettingsRecord schema.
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
    assert!(json_raw.contains(r#""algo":"SLIM+SIG2""#));
    let parsed: serde_json::Value = serde_json::from_str(&json_raw).unwrap();
    assert_eq!(parsed["algo"], "SLIM+SIG2");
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
fn multiplicative_leave_one_out_matches_rebuilt_models_at_zero_and_clipping() {
    use slim_gsgp::{explain_slim_on_data, FormatOptions};

    let x = Matrix::from_rows(&[vec![0.], vec![1e-14], vec![3.]]).unwrap();
    let y = [0.; 3];
    for version in [
        SlimVersion::MulAbs,
        SlimVersion::MulSig1,
        SlimVersion::MulSig2,
    ] {
        let delta = |ms| match version {
            SlimVersion::MulSig2 => SlimBlock::TwoTreeDelta {
                tree1: ExprNode::Terminal(0),
                tree2: ExprNode::Constant(100.),
                ms,
                operator: SlimOperator::Mul,
            },
            _ => SlimBlock::OneTreeDelta {
                tree: ExprNode::Terminal(0),
                ms,
                operator: SlimOperator::Mul,
                sigmoid: version == SlimVersion::MulSig1,
            },
        };
        let base = SlimBlock::Base(ExprNode::Constant(1e12));
        let mut blocks = vec![base, delta(1.), delta(3.), delta(4.)];
        if version == SlimVersion::MulSig1 {
            blocks[1] = SlimBlock::OneTreeDelta {
                tree: ExprNode::Constant(-100.),
                ms: 1.,
                operator: SlimOperator::Mul,
                sigmoid: true,
            };
        } else if version == SlimVersion::MulSig2 {
            blocks[1] = delta(2.);
        }
        let model = SlimIndividual::from_blocks(version, blocks.clone());
        let report = explain_slim_on_data(
            &model,
            &x,
            &y,
            &FitnessMetric::Builtin(FitnessKind::Rmse),
            true,
            &FormatOptions::default(),
        )
        .unwrap();
        for i in 1..blocks.len() {
            let mut retained = blocks.clone();
            retained.remove(i);
            let prediction = SlimIndividual::from_blocks(version, retained)
                .predict(&x)
                .unwrap();
            let contribution = report.blocks[i].contribution.as_ref().unwrap();
            assert_eq!(contribution.loo_fitness, Some(rmse(&y, &prediction)));
        }
    }
}

#[test]
fn test_slim_early_stopping_gen0_validation_patience_and_reconstruct_guards() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data();
    let (x_val, y_val) = (x_test.clone(), y_test.clone());

    // 1. Target fitness satisfied at generation 0 stops immediately.
    let target_cfg = SlimConfig {
        pop_size: 12,
        n_iter: 10,
        init_depth: 3,
        max_depth: Some(12),
        early_stopping: EarlyStoppingConfig {
            target_fitness: Some(1e6),
            ..EarlyStoppingConfig::default()
        },
        seed: 21,
        ..SlimConfig::default()
    };
    let mut seen_gens = Vec::new();
    let (gen0_elite, gen0_stats) = slim_with_validation_and_observer_and_stats(
        &x_train,
        &y_train,
        None,
        Some(&x_test),
        Some(&y_test),
        &target_cfg,
        true,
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

    // 2. Explicit validation_data + patience stops early, matches 1t vs 4t, and syncs observer.
    let val_cfg_1 = SlimConfig {
        slim_version: SlimVersion::PlusSig2,
        pop_size: 12,
        n_iter: 20,
        init_depth: 2,
        max_depth: Some(10),
        prob_const: 1.0,
        tree_constants: vec![1.0],
        tree_functions: vec![FunctionOp::Add],
        ms_lower: 0.0,
        ms_upper: 0.0,
        early_stopping: EarlyStoppingConfig {
            patience: Some(2),
            min_delta: 0.0,
            ..EarlyStoppingConfig::default()
        },
        seed: 33,
        n_jobs: 1,
        ..SlimConfig::default()
    };
    let val_cfg_4 = SlimConfig {
        n_jobs: 4,
        ..val_cfg_1.clone()
    };
    let mut last_snap_blocks = None;
    let (e1, s1) = slim_with_validation_and_observer_and_stats(
        &x_train,
        &y_train,
        Some((&x_val, &y_val)),
        Some(&x_test),
        Some(&y_test),
        &val_cfg_1,
        true,
        |snap, _| {
            last_snap_blocks = Some(snap.elite.blocks.clone());
            std::ops::ControlFlow::Continue(())
        },
    )
    .unwrap();
    let (e4, s4) = slim_with_validation_and_observer_and_stats(
        &x_train,
        &y_train,
        Some((&x_val, &y_val)),
        Some(&x_test),
        Some(&y_test),
        &val_cfg_4,
        true,
        |_, _| std::ops::ControlFlow::Continue(()),
    )
    .unwrap();
    assert_eq!(s1.stop_reason, StopReason::PatienceExhausted);
    assert!(s1.generations.len() <= val_cfg_1.n_iter);
    assert!(s1.best_validation_fitness.is_some());
    assert_eq!(last_snap_blocks, Some(e1.blocks.clone()));
    assert_eq!(e1.blocks, e4.blocks);
    assert_eq!(
        e1.test_fitness.unwrap().to_bits(),
        e4.test_fitness.unwrap().to_bits()
    );
    assert_eq!(s1.best_generation, s4.best_generation);
    assert_eq!(
        s1.best_validation_fitness.unwrap().to_bits(),
        s4.best_validation_fitness.unwrap().to_bits()
    );

    // 3. validation_fraction with reconstruct == false returns InvalidConfig,
    // while patience without validation works with reconstruct == false.
    let bad_split_no_recon = SlimConfig {
        reconstruct: false,
        early_stopping: EarlyStoppingConfig {
            validation_fraction: Some(0.2),
            patience: Some(2),
            ..EarlyStoppingConfig::default()
        },
        ..val_cfg_1.clone()
    };
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad_split_no_recon),
        Err(SlimError::InvalidConfig(_))
    ));
    let ok_patience_no_recon = SlimConfig {
        reconstruct: false,
        ..val_cfg_1.clone()
    };
    let (no_recon_elite, no_recon_stats) = slim_with_validation_and_observer_and_stats(
        &x_train,
        &y_train,
        None,
        Some(&x_test),
        Some(&y_test),
        &ok_patience_no_recon,
        true,
        |_, _| std::ops::ControlFlow::Continue(()),
    )
    .unwrap();
    assert_eq!(no_recon_stats.stop_reason, StopReason::PatienceExhausted);
    assert!(no_recon_elite.test_fitness.is_some());

    // 4. Explicit validation_data with reconstruct == false returns InvalidConfig.
    assert!(matches!(
        slim_with_validation_and_observer_and_stats(
            &x_train,
            &y_train,
            Some((&x_val, &y_val)),
            None,
            None,
            &ok_patience_no_recon,
            false,
            |_, _| std::ops::ControlFlow::Continue(()),
        ),
        Err(SlimError::InvalidConfig(_))
    ));

    // 5. Default EarlyStoppingConfig matches plain slim() bit-for-bit.
    let default_cfg = fast_config();
    let plain = slim(
        &x_train,
        &y_train,
        Some(&x_test),
        Some(&y_test),
        &default_cfg,
    )
    .unwrap();
    let (with_stats, stats) = slim_with_stats(
        &x_train,
        &y_train,
        Some(&x_test),
        Some(&y_test),
        &default_cfg,
    )
    .unwrap();
    assert_eq!(plain.blocks, with_stats.blocks);
    assert_eq!(
        plain.fitness.unwrap().to_bits(),
        with_stats.fitness.unwrap().to_bits()
    );
    assert_eq!(
        plain.test_fitness.unwrap().to_bits(),
        with_stats.test_fitness.unwrap().to_bits()
    );
    assert_eq!(stats.stop_reason, StopReason::Completed);
    assert_eq!(stats.best_generation, default_cfg.n_iter);
    assert!(stats.best_validation_fitness.is_none());
}

#[test]
fn slim_step_strategy_fitted_replacement_informed_deflate_and_erc_invariants() {
    use slim_gsgp::SlimStepStrategy;

    let (x_train, y_train, x_test, y_test) = synthetic_regression_data();

    // 1. Uniform + defaults matches baseline SlimConfig::default() bit-for-bit.
    let base = fast_config();
    let explicit_uniform = SlimConfig {
        step_strategy: SlimStepStrategy::Uniform,
        informed_deflate: false,
        grow_terminal_prob: None,
        erc_range: None,
        ..base.clone()
    };
    let e_base = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &base).unwrap();
    let e_uni = slim(
        &x_train,
        &y_train,
        Some(&x_test),
        Some(&y_test),
        &explicit_uniform,
    )
    .unwrap();
    assert_eq!(e_base.blocks, e_uni.blocks);
    assert_eq!(
        e_base.fitness.unwrap().to_bits(),
        e_uni.fitness.unwrap().to_bits()
    );
    assert_eq!(
        e_base.test_fitness.unwrap().to_bits(),
        e_uni.test_fitness.unwrap().to_bits()
    );

    // 2. Fitted and FittedWithReplacement with informed_deflate, grow_terminal_prob, and erc_range
    //    exercise gen-1 size-1 redirection and shallow max_depth block replacement deterministically.
    for strategy in [
        SlimStepStrategy::Fitted,
        SlimStepStrategy::FittedWithReplacement,
    ] {
        let cfg_1t = SlimConfig {
            slim_version: SlimVersion::PlusSig2,
            pop_size: 16,
            n_iter: 8,
            init_depth: 3,
            max_depth: Some(5),
            allow_shallow_max_depth: true,
            p_inflate: 0.25,
            ms_lower: 0.0,
            ms_upper: 2.0,
            prob_const: 0.3,
            step_strategy: strategy,
            informed_deflate: true,
            grow_terminal_prob: Some(0.5),
            erc_range: Some((-2.0, 2.0)),
            reconstruct: true,
            seed: 42,
            n_jobs: 1,
            ..SlimConfig::default()
        };
        let cfg_4t = SlimConfig {
            n_jobs: 4,
            ..cfg_1t.clone()
        };
        let e1 = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_1t).unwrap();
        let e4 = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_4t).unwrap();

        assert_eq!(e1.blocks, e4.blocks);
        assert_eq!(e1.fitness.unwrap().to_bits(), e4.fitness.unwrap().to_bits());
        assert_eq!(
            e1.test_fitness.unwrap().to_bits(),
            e4.test_fitness.unwrap().to_bits()
        );
        assert!(e1.depth <= 5, "depth {} exceeded max_depth 5", e1.depth);

        let preds_1 = e1.predict(&x_test).unwrap();
        let preds_4 = e4.predict(&x_test).unwrap();
        assert_eq!(
            preds_1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            preds_4.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(preds_1.iter().all(|v| v.is_finite()));
        assert!((rmse(&y_test, &preds_1) - e1.test_fitness.unwrap()).abs() < 1e-12);
    }

    // 3. Fitted strategies reject multiplicative variants and unsupported objectives.
    let bad_mul = SlimConfig {
        slim_version: SlimVersion::MulSig2,
        step_strategy: SlimStepStrategy::Fitted,
        ..fast_config()
    };
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad_mul),
        Err(SlimError::InvalidConfig(_))
    ));

    let bad_obj = SlimConfig {
        slim_version: SlimVersion::PlusSig2,
        fitness_function: FitnessMetric::Builtin(FitnessKind::Mae),
        step_strategy: SlimStepStrategy::FittedWithReplacement,
        ..fast_config()
    };
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &bad_obj),
        Err(SlimError::InvalidConfig(_))
    ));
}
