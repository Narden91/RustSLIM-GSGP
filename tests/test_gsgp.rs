use slim_gsgp::fitness::rmse;
use slim_gsgp::gsgp::{
    geometric_crossover_semantics, gsgp, product_one_tree_mutation_semantics,
    product_two_trees_mutation_semantics, standard_geometric_mutation_semantics,
    standard_one_tree_mutation_semantics, GsgpConfig, GsgpMutator, GsgpTree,
};
use slim_gsgp::{FitnessKind, FitnessMetric, InitializerKind, LogLevel, Matrix, SlimError};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "slim_gsgp_test_gsgp_{label}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn synthetic_data() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let x_train = Matrix::from_rows(&[
        vec![1.0, 2.0, -0.5],
        vec![2.0, -1.0, 1.5],
        vec![-1.5, 0.5, 2.0],
        vec![0.5, 3.0, -1.0],
        vec![3.0, 1.0, 0.25],
        vec![-2.0, -2.5, 1.0],
        vec![1.5, 0.0, -2.0],
        vec![0.0, 1.5, 0.5],
    ])
    .unwrap();
    let y_train = vec![3.5, 2.5, 0.5, 5.5, 5.25, -6.0, -0.5, 3.5];

    let x_test = Matrix::from_rows(&[
        vec![0.25, 1.0, -0.25],
        vec![2.5, -0.5, 1.0],
        vec![-1.0, 2.0, 0.5],
        vec![1.0, -2.0, -1.5],
    ])
    .unwrap();
    let y_test = vec![2.0, 2.5, 3.5, -4.5];

    (x_train, y_train, x_test, y_test)
}

fn dummy_small_data() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let x_train = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
    let y_train = vec![1.0, 0.0];
    let x_test = Matrix::from_rows(&[vec![5.0, 6.0], vec![7.0, 8.0]]).unwrap();
    let y_test = vec![1.0, 0.0];
    (x_train, y_train, x_test, y_test)
}

fn base_fast_config() -> GsgpConfig {
    GsgpConfig {
        pop_size: 20,
        n_iter: 5,
        init_depth: 4,
        seed: 42,
        reconstruct: true,
        ..GsgpConfig::default()
    }
}

fn assert_slices_close(actual: &[f64], expected: &[f64], tol: f64, ctx: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{ctx}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{ctx}: index {i}: actual={a}, expected={e}, diff={}",
            (a - e).abs()
        );
    }
}

#[test]
fn test_gsgp_valid_inputs() {
    let (x_train, y_train, _, _) = dummy_small_data();
    let cfg = GsgpConfig {
        n_iter: 3,
        pop_size: 20,
        init_depth: 4,
        ..GsgpConfig::default()
    };
    let elite = gsgp(&x_train, &y_train, None, None, &cfg).expect("valid gsgp run should succeed");
    assert!(elite.fitness.is_some());
    assert!(elite.test_fitness.is_none());
    assert!(elite.nodes >= 1);
    assert!(elite.depth >= 1);
}

#[test]
fn test_gsgp_rejects_invalid_shapes_and_configs() {
    let (x_train, y_train, x_test, y_test) = dummy_small_data();
    let valid = base_fast_config();

    // Shape mismatches.
    assert!(matches!(
        gsgp(&x_train, &[1.0], None, None, &valid),
        Err(SlimError::ShapeMismatch { .. })
    ));

    let bad_cols = Matrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
    assert!(matches!(
        gsgp(&x_train, &y_train, Some(&bad_cols), Some(&y_test), &valid),
        Err(SlimError::ShapeMismatch { .. })
    ));

    assert!(matches!(
        gsgp(&x_train, &y_train, Some(&x_test), Some(&[1.0]), &valid),
        Err(SlimError::ShapeMismatch { .. })
    ));

    assert!(matches!(
        gsgp(&x_train, &y_train, None, Some(&y_test), &valid),
        Err(SlimError::InvalidInput(_))
    ));

    // Invalid hyperparameters.
    let mut bad = valid.clone();
    bad.pop_size = 0;
    assert!(matches!(
        gsgp(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = valid.clone();
    bad.n_iter = 0;
    assert!(matches!(
        gsgp(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = valid.clone();
    bad.init_depth = 1;
    assert!(matches!(
        gsgp(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    for prob_const in [-0.1, 1.5, f64::NAN] {
        let mut bad = valid.clone();
        bad.prob_const = prob_const;
        assert!(matches!(
            gsgp(&x_train, &y_train, None, None, &bad),
            Err(SlimError::InvalidConfig(_))
        ));
    }

    for p_xo in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
        let mut bad = valid.clone();
        bad.p_xo = p_xo;
        assert!(matches!(
            gsgp(&x_train, &y_train, None, None, &bad),
            Err(SlimError::InvalidConfig(_))
        ));
    }

    for (lo, hi) in [(1.0, 0.5), (f64::NAN, 1.0), (0.0, f64::INFINITY)] {
        let mut bad = valid.clone();
        bad.ms_lower = lo;
        bad.ms_upper = hi;
        assert!(matches!(
            gsgp(&x_train, &y_train, None, None, &bad),
            Err(SlimError::InvalidConfig(_))
        ));
    }

    let mut bad = valid.clone();
    bad.tree_functions.clear();
    assert!(matches!(
        gsgp(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = valid.clone();
    bad.tree_constants.clear();
    assert!(matches!(
        gsgp(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = valid.clone();
    bad.tree_constants = vec![1.0, f64::NAN];
    assert!(matches!(
        gsgp(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = valid.clone();
    bad.n_jobs = 0;
    assert!(matches!(
        gsgp(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = valid.clone();
    bad.tournament_size = 1;
    assert!(matches!(
        gsgp(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = valid.clone();
    bad.elitism = true;
    bad.n_elites = 0;
    assert!(matches!(
        gsgp(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad = valid.clone();
    bad.elitism = true;
    bad.n_elites = bad.pop_size + 1;
    assert!(matches!(
        gsgp(&x_train, &y_train, None, None, &bad),
        Err(SlimError::InvalidConfig(_))
    ));
}

#[test]
fn test_gsgp_seed_reproducibility() {
    let (x_train, y_train, x_test, y_test) = synthetic_data();

    for p_xo in [0.0, 0.5] {
        let cfg = GsgpConfig {
            p_xo,
            seed: 42,
            ..base_fast_config()
        };
        let r1 = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();
        let r2 = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();

        assert_eq!(r1.fitness, r2.fitness);
        assert_eq!(r1.test_fitness, r2.test_fitness);
        assert_eq!(r1.nodes, r2.nodes);
        assert_eq!(r1.depth, r2.depth);
        assert_eq!(r1.predict(&x_test).unwrap(), r2.predict(&x_test).unwrap());
    }
}

#[test]
fn test_gsgp_reconstruct_false_returns_prediction_unavailable() {
    let (x_train, y_train, x_test, y_test) = synthetic_data();

    for elitism in [true, false] {
        let cfg = GsgpConfig {
            reconstruct: false,
            elitism,
            p_xo: 0.3,
            ..base_fast_config()
        };
        let elite = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();
        assert!(elite.structure.is_none());
        assert_eq!(elite.dag_node_count(), 0);
        assert!(matches!(
            elite.predict(&x_test),
            Err(SlimError::PredictionUnavailable(_))
        ));
    }
}

#[test]
fn test_gsgp_n_jobs_parallelism_matches_single_threaded_exactly() {
    let (x_train, y_train, x_test, y_test) = synthetic_data();

    for p_xo in [0.0, 0.5] {
        let cfg_single = GsgpConfig {
            p_xo,
            n_jobs: 1,
            seed: 99,
            ..base_fast_config()
        };
        let cfg_parallel = GsgpConfig {
            n_jobs: 4,
            ..cfg_single.clone()
        };

        let r1 = gsgp(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_single,
        )
        .unwrap();
        let r4 = gsgp(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_parallel,
        )
        .unwrap();

        assert_eq!(r1.fitness, r4.fitness);
        assert_eq!(r1.test_fitness, r4.test_fitness);
        assert_eq!(r1.nodes, r4.nodes);
        assert_eq!(r1.depth, r4.depth);
        assert_eq!(r1.train_semantics, r4.train_semantics);
        assert_eq!(r1.test_semantics, r4.test_semantics);
        assert_eq!(r1.predict(&x_test).unwrap(), r4.predict(&x_test).unwrap());
    }
}

#[test]
fn test_gsgp_all_mutators_and_crossover_predict_matches_semantics() {
    let (x_train, y_train, x_test, y_test) = synthetic_data();
    let mutators = [
        GsgpMutator::StandardTwoTrees,
        GsgpMutator::StandardOneTree,
        GsgpMutator::ProductTwoTrees,
        GsgpMutator::ProductOneTree,
    ];

    for mutator in mutators {
        for p_xo in [0.0, 0.5] {
            let cfg = GsgpConfig {
                pop_size: 24,
                n_iter: 12,
                p_xo,
                mutator,
                init_depth: 4,
                ms_lower: 0.0,
                ms_upper: 0.5,
                reconstruct: true,
                seed: 123,
                ..GsgpConfig::default()
            };

            let elite = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();
            let pred_train = elite.predict(&x_train).unwrap();
            let pred_test = elite.predict(&x_test).unwrap();

            let label = format!("{mutator:?} (p_xo={p_xo})");
            assert_slices_close(
                &pred_train,
                &elite.train_semantics,
                1e-10,
                &format!("{label} train"),
            );
            assert_slices_close(
                &pred_test,
                elite.test_semantics.as_deref().unwrap(),
                1e-10,
                &format!("{label} test"),
            );

            let recomputed_test_rmse = rmse(&y_test, &pred_test);
            let stored_test_rmse = elite.test_fitness.unwrap();
            assert!(
                (recomputed_test_rmse - stored_test_rmse).abs() <= 1e-10,
                "{label}: test_fitness mismatch ({recomputed_test_rmse} vs {stored_test_rmse})"
            );
        }
    }
}

#[test]
fn test_gsgp_pure_crossover_dag_avoids_exponential_blowup() {
    let (x_train, y_train, x_test, y_test) = synthetic_data();
    let cfg = GsgpConfig {
        pop_size: 16,
        n_iter: 25,
        p_xo: 1.0,
        elitism: false,
        init_depth: 3,
        reconstruct: true,
        seed: 7,
        ..GsgpConfig::default()
    };

    let elite = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();
    // 25 generations * 16 pop_size = at most 16 * 26 = 416 unique DAG nodes, while symbolic
    // tree node count grows exponentially (~2^25).
    assert!(
        elite.dag_node_count() <= 16 * 26,
        "unexpected DAG node count: {}",
        elite.dag_node_count()
    );
    assert!(
        elite.nodes > elite.dag_node_count() * 100,
        "expected large symbolic count ({}) vs compact DAG ({})",
        elite.nodes,
        elite.dag_node_count()
    );

    assert_slices_close(
        &elite.predict(&x_train).unwrap(),
        &elite.train_semantics,
        1e-10,
        "pure crossover train",
    );
    assert_slices_close(
        &elite.predict(&x_test).unwrap(),
        elite.test_semantics.as_deref().unwrap(),
        1e-10,
        "pure crossover test",
    );
}

#[test]
fn test_gsgp_dag_save_and_load_roundtrip() {
    let (x_train, y_train, x_test, y_test) = synthetic_data();
    let dir = temp_dir("save_load");
    let model_path = dir.join("nested").join("gsgp_model.json");

    let cfg = GsgpConfig {
        pop_size: 20,
        n_iter: 20,
        p_xo: 0.5,
        mutator: GsgpMutator::ProductOneTree,
        init_depth: 4,
        reconstruct: true,
        seed: 314,
        ..GsgpConfig::default()
    };

    let elite = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();
    let expected_preds = elite.predict(&x_test).unwrap();

    elite.save_to_file(&model_path).unwrap();
    let json_len = fs::metadata(&model_path).unwrap().len();
    assert!(
        json_len < 500_000,
        "DAG-flattened JSON should stay compact, got {json_len} bytes"
    );

    let mut loaded = GsgpTree::load_from_file(&model_path).unwrap();
    assert_eq!(loaded.nodes, elite.nodes);
    assert_eq!(loaded.depth, elite.depth);
    assert!((loaded.fitness.unwrap() - elite.fitness.unwrap()).abs() <= 1e-12);
    assert!((loaded.test_fitness.unwrap() - elite.test_fitness.unwrap()).abs() <= 1e-12);
    assert_eq!(loaded.dag_node_count(), elite.dag_node_count());
    assert_slices_close(
        &loaded.predict(&x_test).unwrap(),
        &expected_preds,
        1e-12,
        "loaded roundtrip",
    );

    // Calling evaluate() on a deserialized tree (where cached semantics were skipped)
    // must return PredictionUnavailable instead of a misleading ShapeMismatch.
    let metric = FitnessMetric::Builtin(FitnessKind::Rmse);
    assert!(matches!(
        loaded.evaluate(&metric, &y_train, false),
        Err(SlimError::PredictionUnavailable(_))
    ));
    assert!(matches!(
        loaded.evaluate(&metric, &y_test, true),
        Err(SlimError::PredictionUnavailable(_))
    ));

    // Non-reconstructed tree roundtrip preserves unavailable prediction error.
    let no_recon_path = dir.join("no_reconstruct.json");
    let no_recon_cfg = GsgpConfig {
        reconstruct: false,
        n_iter: 3,
        ..cfg
    };
    let no_recon = gsgp(&x_train, &y_train, None, None, &no_recon_cfg).unwrap();
    no_recon.save_to_file(&no_recon_path).unwrap();
    let loaded_no_recon = GsgpTree::load_from_file(&no_recon_path).unwrap();
    assert!(matches!(
        loaded_no_recon.predict(&x_test),
        Err(SlimError::PredictionUnavailable(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_gsgp_csv_logging_levels_0_to_4() {
    let (x_train, y_train, x_test, y_test) = synthetic_data();
    let dir = temp_dir("logging");
    let n_iter = 4;

    // Level 0 with a log path writes neither CSV nor settings CSV.
    let l0_path = dir.join("level0.csv");
    let cfg_l0 = GsgpConfig {
        pop_size: 12,
        n_iter,
        init_depth: 3,
        log_level: LogLevel::None,
        log_path: Some(l0_path.clone()),
        seed: 11,
        ..GsgpConfig::default()
    };
    gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_l0).unwrap();
    assert!(!l0_path.exists());
    assert!(!dir.join("level0_settings.csv").exists());

    // Levels 1..=4 write exact row & column counts plus sibling *_settings.csv.
    let cases = [
        (LogLevel::Basic, 11usize, "level1"),
        (LogLevel::Diversity, 13usize, "level2"),
        (LogLevel::Population, 13usize, "level3"),
        (LogLevel::Full, 15usize, "level4"),
    ];

    for (level, expected_cols, stem) in cases {
        let log_path = dir.join(format!("{stem}.csv"));
        let settings_path = dir.join(format!("{stem}_settings.csv"));
        let cfg = GsgpConfig {
            dataset_name: "synthetic".to_string(),
            pop_size: 12,
            n_iter,
            init_depth: 3,
            p_xo: 0.25,
            log_level: level,
            log_path: Some(log_path.clone()),
            seed: 11,
            ..GsgpConfig::default()
        };
        gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();

        let csv_content = fs::read_to_string(&log_path).unwrap();
        let lines: Vec<&str> = csv_content.lines().collect();
        assert_eq!(
            lines.len(),
            n_iter + 1,
            "{stem}: expected gen 0..=n_iter rows"
        );

        let mut run_id = String::new();
        for (gen, line) in lines.iter().enumerate() {
            let cols: Vec<&str> = line.split(',').collect();
            assert_eq!(
                cols.len(),
                expected_cols,
                "{stem} gen {gen}: unexpected column count in '{line}'"
            );
            assert_eq!(cols[0], "StandardGSGP");
            if gen == 0 {
                run_id = cols[1].to_string();
            } else {
                assert_eq!(cols[1], run_id);
            }
            assert_eq!(cols[2], "synthetic");
            assert_eq!(cols[3], "11");
            assert_eq!(cols[4], gen.to_string());
            assert_eq!(*cols.last().unwrap(), level.as_u8().to_string());
        }

        let settings_content = fs::read_to_string(&settings_path).unwrap();
        let settings_lines: Vec<&str> = settings_content.lines().collect();
        assert_eq!(settings_lines.len(), 1);
        assert!(settings_lines[0].starts_with(&format!("{run_id},")));
        assert!(settings_lines[0].contains("StandardGSGP"));
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_gsgp_modes_maximization_custom_metric_initializers_and_pop_size_1() {
    let (x_train, y_train, x_test, y_test) = synthetic_data();

    // Maximization with R2.
    let r2_cfg = GsgpConfig {
        fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
        minimization: false,
        ..base_fast_config()
    };
    let r2_elite = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &r2_cfg).unwrap();
    assert!(r2_elite.fitness.unwrap().is_finite());

    // Custom fitness metric.
    let custom_cfg = GsgpConfig {
        fitness_function: FitnessMetric::custom("max_abs_err", |yt, yp| {
            yt.iter()
                .zip(yp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
        }),
        ..base_fast_config()
    };
    let custom_elite = gsgp(&x_train, &y_train, None, None, &custom_cfg).unwrap();
    assert!(custom_elite.fitness.unwrap().is_finite());
    assert!(custom_elite.test_fitness.is_none());

    // All three initializers.
    for initializer in [
        InitializerKind::Rhh,
        InitializerKind::Grow,
        InitializerKind::Full,
    ] {
        let init_cfg = GsgpConfig {
            initializer,
            ..base_fast_config()
        };
        let elite = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &init_cfg).unwrap();
        assert_slices_close(
            &elite.predict(&x_train).unwrap(),
            &elite.train_semantics,
            1e-10,
            initializer.name(),
        );
    }

    // pop_size = 1 with p_xo = 1.0 must terminate cleanly without hanging on distinct-parent retry.
    let tiny_cfg = GsgpConfig {
        pop_size: 1,
        n_iter: 4,
        p_xo: 1.0,
        elitism: false,
        init_depth: 3,
        reconstruct: true,
        ..GsgpConfig::default()
    };
    let tiny = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &tiny_cfg).unwrap();
    assert_slices_close(
        &tiny.predict(&x_test).unwrap(),
        tiny.test_semantics.as_deref().unwrap(),
        1e-10,
        "pop_size=1 crossover",
    );
}

#[test]
fn test_exported_semantic_helpers_exact_math() {
    let t1 = [1.0, -2.0, 3.0];
    let t2 = [5.0, 4.0, -1.0];
    let r1 = [0.2, 0.8, 0.5];
    let r2 = [0.7, 0.3, 0.5];
    let raw = [0.0, -3.0, 1.0];

    assert_slices_close(
        &geometric_crossover_semantics(&t1, &t2, &r1),
        &[4.2, -0.8, 1.0],
        1e-12,
        "xo helper",
    );
    assert_slices_close(
        &standard_geometric_mutation_semantics(&t1, &r1, &r2, 2.0),
        &[0.0, -1.0, 3.0],
        1e-12,
        "std2 helper",
    );
    assert_slices_close(
        &standard_one_tree_mutation_semantics(&t1, &raw, 2.0),
        &[-1.0, -1.0, 3.0],
        1e-12,
        "std1 helper",
    );
    assert_slices_close(
        &product_two_trees_mutation_semantics(&t1, &r1, &r2, 2.0),
        &[0.0, -4.0, 3.0],
        1e-12,
        "prod2 helper",
    );
    assert_slices_close(
        &product_one_tree_mutation_semantics(&t1, &raw, 2.0),
        &[-1.0, -4.0, 3.0],
        1e-12,
        "prod1 helper",
    );
}

#[cfg(feature = "datasets")]
#[test]
fn test_gsgp_ppb_sanity_and_reproducibility() {
    use slim_gsgp::datasets::load_ppb;
    use slim_gsgp::utils::train_test_split;

    let dataset = load_ppb().unwrap();
    let (x_train, x_temp, y_train, y_temp) =
        train_test_split(&dataset.x, &dataset.y, 0.4, true, 0).unwrap();
    let (x_val, x_test, y_val, y_test) = train_test_split(&x_temp, &y_temp, 0.5, true, 0).unwrap();

    let cfg = GsgpConfig {
        dataset_name: "ppb".to_string(),
        pop_size: 50,
        n_iter: 10,
        p_xo: 0.0,
        init_depth: 6,
        ms_lower: 0.0,
        ms_upper: 1.0,
        reconstruct: true,
        seed: 74,
        ..GsgpConfig::default()
    };

    let tree1 = gsgp(&x_train, &y_train, Some(&x_val), Some(&y_val), &cfg).unwrap();
    let tree2 = gsgp(&x_train, &y_train, Some(&x_val), Some(&y_val), &cfg).unwrap();

    let pred_val = tree1.predict(&x_val).unwrap();
    let pred_test1 = tree1.predict(&x_test).unwrap();
    let pred_test2 = tree2.predict(&x_test).unwrap();

    assert_eq!(pred_test1, pred_test2);
    let val_rmse = rmse(&y_val, &pred_val);
    let test_rmse = rmse(&y_test, &pred_test1);
    assert!((val_rmse - tree1.test_fitness.unwrap()).abs() <= 1e-10);
    assert!(test_rmse.is_finite() && test_rmse > 0.0);
}

#[test]
fn test_gsgp_regressions_extreme_ms_depth_growth_predict_io_and_settings_schema() {
    let (x_train, y_train, _, _) = synthetic_data();
    let dir = temp_dir("regressions");

    // (a) Extreme finite ms bounds whose difference overflows f64 do not panic.
    let extreme_ms_cfg = GsgpConfig {
        pop_size: 8,
        n_iter: 3,
        init_depth: 3,
        p_xo: 0.0,
        ms_lower: -1e308,
        ms_upper: 1e308,
        reconstruct: false,
        seed: 5,
        ..GsgpConfig::default()
    };
    let extreme_elite = gsgp(&x_train, &y_train, None, None, &extreme_ms_cfg)
        .expect("extreme ms bounds should not panic");
    assert!(extreme_elite.fitness.is_some());

    // (b) Pure mutation grows symbolic elite.depth past init_depth and logs canonical settings.
    let log_path = dir.join("pure_mut.csv");
    let settings_path = dir.join("pure_mut_settings.csv");
    let pure_mut_cfg = GsgpConfig {
        dataset_name: "gsgp_reg".to_string(),
        pop_size: 10,
        n_iter: 4,
        init_depth: 3,
        p_xo: 0.0,
        elitism: false,
        n_elites: 0,
        reconstruct: true,
        log_path: Some(log_path),
        log_level: LogLevel::Basic,
        verbose: false,
        seed: 19,
        ..GsgpConfig::default()
    };
    let elite = gsgp(&x_train, &y_train, None, None, &pure_mut_cfg).unwrap();
    assert!(
        elite.depth > pure_mut_cfg.init_depth,
        "expected pure mutation depth {} > init_depth {}",
        elite.depth,
        pure_mut_cfg.init_depth
    );

    // (c) Trained elite rejects feature matrices with mismatched column count.
    let wider_x = Matrix::from_rows(&[vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0]]).unwrap();
    assert_eq!(elite.n_features, Some(3));
    assert!(matches!(
        elite.predict(&wider_x),
        Err(SlimError::ShapeMismatch { .. })
    ));

    // (d) load_from_file rejects missing files and corrupt JSON.
    let missing_path = dir.join("missing.json");
    assert!(matches!(
        GsgpTree::load_from_file(&missing_path),
        Err(SlimError::Io(_))
    ));
    let corrupt_path = dir.join("corrupt.json");
    fs::write(&corrupt_path, "{ not valid json").unwrap();
    assert!(matches!(
        GsgpTree::load_from_file(&corrupt_path),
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
    assert!(json_raw.contains(r#""algo":"StandardGSGP""#));
    let parsed: serde_json::Value = serde_json::from_str(&json_raw).unwrap();
    assert_eq!(parsed["algo"], "StandardGSGP");
    assert_eq!(parsed["verbose"], false);
    assert_eq!(parsed["log_level"].as_u64(), Some(1));
    assert_eq!(parsed["initializer"], "rhh");
    assert_eq!(
        parsed["tree_functions"],
        serde_json::json!(["add", "subtract", "multiply", "divide"])
    );

    let _ = fs::remove_dir_all(&dir);
}
