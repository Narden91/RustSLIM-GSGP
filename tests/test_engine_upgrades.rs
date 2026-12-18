//! Integration tests covering engine upgrades across SLIM-GSGP, GP, and GSGP:
//! - shallow `max_depth` opt-in (`allow_shallow_max_depth`),
//! - binary target validation wired into all config validators,
//! - sigmoid `sigma` propagation into evolution fitness loops and settings JSON,
//! - `O(N)` incremental additive deflate accuracy and 1t/4t determinism,
//! - bounded per-block cached SLIM test semantics bit-exactness,
//! - unified generation snapshots and `gp_with_observer` / `gsgp_with_observer` / `slim_with_observer`.

use slim_gsgp::logger::settings_log_path;
use slim_gsgp::{
    balanced_sigmoid_rmse, evaluate_fitness, gp, gp_with_observer, gsgp, gsgp_with_observer,
    sigmoid_rmse, slim, slim_with_observer, validate_binary_labels, validate_fitness_targets,
    FitnessKind, FitnessMetric, GpConfig, GpGenerationSnapshot, GsgpConfig, GsgpGenerationSnapshot,
    GsgpMutator, LogLevel, Matrix, SlimConfig, SlimError, SlimGenerationSnapshot, SlimVersion,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "slim_gsgp_engine_upgrades_{label}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn synthetic_regression_data(
    n_train: usize,
    n_test: usize,
) -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let make = |offset: usize, n: usize| -> (Matrix, Vec<f64>) {
        let mut rows = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let t = (offset + i) as f64 * 0.17 - 3.0;
            let x0 = t;
            let x1 = t * 0.5 + 1.0;
            let x2 = (t * 0.7).sin();
            let x3 = (t * 0.3).cos() + 0.5;
            rows.push(vec![x0, x1, x2, x3]);
            y.push(1.5 * x0 - 0.75 * x1 + 0.5 * x2 * x3 + 1.25);
        }
        (Matrix::from_rows(&rows).unwrap(), y)
    };
    let (x_train, y_train) = make(0, n_train);
    let (x_test, y_test) = make(n_train, n_test);
    (x_train, y_train, x_test, y_test)
}

fn synthetic_binary_data(n_train: usize, n_test: usize) -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let make = |offset: usize, n: usize| -> (Matrix, Vec<f64>) {
        let mut rows = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let t = (offset + i) as f64 * 0.23 - 2.5;
            let x0 = t;
            let x1 = (t * 0.9).sin() * 2.0;
            let x2 = (t * 0.4).cos() - 0.3;
            let score = x0 + 0.8 * x1 - 0.5 * x2;
            rows.push(vec![x0, x1, x2]);
            y.push(if score >= 0.0 { 1.0 } else { 0.0 });
        }
        // Guarantee both classes appear in every split.
        if !y.is_empty() {
            y[0] = 0.0;
        }
        if y.len() > 1 {
            y[1] = 1.0;
        }
        (Matrix::from_rows(&rows).unwrap(), y)
    };
    let (x_train, y_train) = make(0, n_train);
    let (x_test, y_test) = make(n_train, n_test);
    (x_train, y_train, x_test, y_test)
}

fn assert_slice_bit_exact(a: &[f64], b: &[f64], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: index {i} differed ({x} vs {y})"
        );
    }
}

fn parse_first_settings_json(log_path: &Path) -> serde_json::Value {
    let settings_path = settings_log_path(log_path);
    let line = fs::read_to_string(&settings_path)
        .expect("settings CSV exists")
        .lines()
        .next()
        .expect("settings CSV row present")
        .to_string();
    let (_, json_csv) = line.split_once(',').expect("run_id,json");
    let json_raw = json_csv
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .expect("quoted JSON field")
        .replace("\"\"", "\"");
    serde_json::from_str(&json_raw).expect("valid settings JSON")
}

#[test]
fn test_slim_shallow_max_depth_validation_and_execution() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data(24, 8);

    // Default (`allow_shallow_max_depth == false`) rejects (init_depth=6, max_depth=10).
    let default_shallow = SlimConfig {
        pop_size: 16,
        n_iter: 6,
        init_depth: 6,
        max_depth: Some(10),
        p_inflate: 0.6,
        seed: 42,
        ..SlimConfig::default()
    };
    assert!(!default_shallow.allow_shallow_max_depth);
    assert!(matches!(
        default_shallow.validate(&x_train, &y_train, Some(&x_test), Some(&y_test)),
        Err(SlimError::InvalidConfig(_))
    ));
    assert!(matches!(
        slim(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &default_shallow
        ),
        Err(SlimError::InvalidConfig(_))
    ));

    // Even with `allow_shallow_max_depth = true`, `max_depth < init_depth` is rejected.
    let below_init = SlimConfig {
        init_depth: 5,
        max_depth: Some(4),
        allow_shallow_max_depth: true,
        ..default_shallow.clone()
    };
    assert!(matches!(
        below_init.validate(&x_train, &y_train, None, None),
        Err(SlimError::InvalidConfig(_))
    ));
    assert!(matches!(
        slim(&x_train, &y_train, None, None, &below_init),
        Err(SlimError::InvalidConfig(_))
    ));

    // `allow_shallow_max_depth = true` succeeds safely without panic/underflow for
    // (2, 2), (5, 5), and (6, 10) across copy_parent modes and variants.
    for (init_depth, max_depth) in [(2usize, 2usize), (5, 5), (6, 10)] {
        for version in [SlimVersion::PlusSig2, SlimVersion::MulAbs] {
            for copy_parent in [true, false] {
                let cfg = SlimConfig {
                    slim_version: version,
                    pop_size: 18,
                    n_iter: 10,
                    init_depth,
                    max_depth: Some(max_depth),
                    allow_shallow_max_depth: true,
                    p_inflate: 0.7,
                    copy_parent,
                    seed: 101,
                    ..SlimConfig::default()
                };
                let elite = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg)
                    .unwrap_or_else(|err| {
                        panic!(
                            "shallow ({init_depth}, {max_depth}) {version} copy_parent={copy_parent} failed: {err}"
                        )
                    });
                assert!(
                    elite.depth <= max_depth,
                    "({init_depth}, {max_depth}) {version} copy_parent={copy_parent}: depth {} > {max_depth}",
                    elite.depth
                );
                assert!(elite.fitness.is_some_and(f64::is_finite));
                assert!(elite.test_fitness.is_some_and(f64::is_finite));
                assert_eq!(elite.predict(&x_test).unwrap().len(), x_test.n_rows());
            }
        }
    }
}

#[test]
fn test_binary_target_validation_wired_into_slim_gsgp_and_gp() {
    let (x_train, y_bin_train, x_test, y_bin_test) = synthetic_binary_data(12, 4);
    let y_non_binary = vec![0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    let y_all_zeros = vec![0.0; 12];
    let y_all_ones = vec![1.0; 12];
    let y_test_non_binary = vec![0.0, 0.5, 1.0, 0.0];
    let y_test_single_class = vec![1.0; 4];

    // Confirm root re-exports are wired and behave consistently.
    assert!(validate_binary_labels("y", &y_bin_train, true).is_ok());
    assert!(validate_binary_labels("y", &y_non_binary, false).is_err());
    assert!(sigmoid_rmse(&y_bin_train, &y_bin_train, 1.0).is_finite());
    assert!(balanced_sigmoid_rmse(&y_bin_train, &y_bin_train, 1.0).is_finite());

    for metric in [
        FitnessMetric::SigmoidRmse { sigma: 1.0 },
        FitnessMetric::BalancedSigmoidRmse { sigma: 1.0 },
    ] {
        assert!(
            validate_fitness_targets(&metric, &y_bin_train, Some(&y_test_single_class)).is_ok()
        );
        assert!(validate_fitness_targets(&metric, &y_non_binary, None).is_err());

        let slim_cfg = SlimConfig {
            pop_size: 8,
            n_iter: 2,
            init_depth: 3,
            max_depth: Some(9),
            fitness_function: metric.clone(),
            ..SlimConfig::default()
        };
        let gsgp_cfg = GsgpConfig {
            pop_size: 8,
            n_iter: 2,
            init_depth: 3,
            fitness_function: metric.clone(),
            ..GsgpConfig::default()
        };
        let gp_cfg = GpConfig {
            pop_size: 8,
            n_iter: 2,
            init_depth: 3,
            max_depth: Some(6),
            fitness_function: metric,
            ..GpConfig::default()
        };

        for bad_train in [&y_non_binary, &y_all_zeros, &y_all_ones] {
            assert!(matches!(
                slim_cfg.validate(&x_train, bad_train, None, None),
                Err(SlimError::InvalidInput(_))
            ));
            assert!(matches!(
                slim(&x_train, bad_train, None, None, &slim_cfg),
                Err(SlimError::InvalidInput(_))
            ));
            assert!(matches!(
                gsgp_cfg.validate(&x_train, bad_train, None, None),
                Err(SlimError::InvalidInput(_))
            ));
            assert!(matches!(
                gsgp(&x_train, bad_train, None, None, &gsgp_cfg),
                Err(SlimError::InvalidInput(_))
            ));
            assert!(matches!(
                gp_cfg.validate(&x_train, bad_train, None, None),
                Err(SlimError::InvalidInput(_))
            ));
            assert!(matches!(
                gp(&x_train, bad_train, None, None, &gp_cfg),
                Err(SlimError::InvalidInput(_))
            ));
        }

        // Non-binary y_test rejected by all three.
        assert!(matches!(
            slim_cfg.validate(
                &x_train,
                &y_bin_train,
                Some(&x_test),
                Some(&y_test_non_binary)
            ),
            Err(SlimError::InvalidInput(_))
        ));
        assert!(matches!(
            gsgp_cfg.validate(
                &x_train,
                &y_bin_train,
                Some(&x_test),
                Some(&y_test_non_binary)
            ),
            Err(SlimError::InvalidInput(_))
        ));
        assert!(matches!(
            gp_cfg.validate(
                &x_train,
                &y_bin_train,
                Some(&x_test),
                Some(&y_test_non_binary)
            ),
            Err(SlimError::InvalidInput(_))
        ));

        // Valid binary y_train with single-class or two-class y_test accepted by all three.
        assert!(slim_cfg
            .validate(
                &x_train,
                &y_bin_train,
                Some(&x_test),
                Some(&y_test_single_class)
            )
            .is_ok());
        assert!(gsgp_cfg
            .validate(
                &x_train,
                &y_bin_train,
                Some(&x_test),
                Some(&y_test_single_class)
            )
            .is_ok());
        assert!(gp_cfg
            .validate(
                &x_train,
                &y_bin_train,
                Some(&x_test),
                Some(&y_test_single_class)
            )
            .is_ok());
        assert!(slim_cfg
            .validate(&x_train, &y_bin_train, Some(&x_test), Some(&y_bin_test))
            .is_ok());
    }
}

#[test]
fn test_sigma_reaches_fitness_loop_and_settings_json_for_slim_gsgp_and_gp() {
    let (x_train, y_train, x_test, y_test) = synthetic_binary_data(28, 10);
    let dir = temp_dir("sigma_propagation");

    for (tag, mk_metric) in [
        (
            "sig",
            (|s| FitnessMetric::SigmoidRmse { sigma: s }) as fn(f64) -> FitnessMetric,
        ),
        (
            "bal",
            (|s| FitnessMetric::BalancedSigmoidRmse { sigma: s }) as fn(f64) -> FitnessMetric,
        ),
    ] {
        let m_small = mk_metric(0.001);
        let m_large = mk_metric(1.0);

        // 1. SLIM
        let slim_log_small = dir.join(format!("slim_{tag}_small.csv"));
        let slim_log_large = dir.join(format!("slim_{tag}_large.csv"));
        let slim_base = SlimConfig {
            pop_size: 20,
            n_iter: 8,
            init_depth: 3,
            max_depth: Some(10),
            allow_shallow_max_depth: true,
            p_inflate: 0.5,
            seed: 55,
            log_level: LogLevel::Basic,
            ..SlimConfig::default()
        };
        let slim_small = slim(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &SlimConfig {
                fitness_function: m_small.clone(),
                log_path: Some(slim_log_small.clone()),
                ..slim_base.clone()
            },
        )
        .unwrap();
        let slim_large = slim(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &SlimConfig {
                fitness_function: m_large.clone(),
                log_path: Some(slim_log_large.clone()),
                ..slim_base
            },
        )
        .unwrap();
        assert_ne!(
            slim_small.fitness.unwrap().to_bits(),
            slim_large.fitness.unwrap().to_bits(),
            "SLIM ({tag}): fitness must differ between sigma=0.001 and sigma=1.0"
        );
        let slim_json_small = parse_first_settings_json(&slim_log_small);
        let slim_json_large = parse_first_settings_json(&slim_log_large);
        assert_eq!(slim_json_small["fitness_sigma"], 0.001);
        assert_eq!(slim_json_large["fitness_sigma"], 1.0);
        assert_eq!(slim_json_small["allow_shallow_max_depth"], true);

        // 2. GSGP
        let gsgp_log_small = dir.join(format!("gsgp_{tag}_small.csv"));
        let gsgp_log_large = dir.join(format!("gsgp_{tag}_large.csv"));
        let gsgp_base = GsgpConfig {
            pop_size: 20,
            n_iter: 8,
            init_depth: 3,
            p_xo: 0.3,
            reconstruct: true,
            seed: 55,
            log_level: LogLevel::Basic,
            ..GsgpConfig::default()
        };
        let gsgp_small = gsgp(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &GsgpConfig {
                fitness_function: m_small.clone(),
                log_path: Some(gsgp_log_small.clone()),
                ..gsgp_base.clone()
            },
        )
        .unwrap();
        let gsgp_large = gsgp(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &GsgpConfig {
                fitness_function: m_large.clone(),
                log_path: Some(gsgp_log_large.clone()),
                ..gsgp_base
            },
        )
        .unwrap();
        assert_ne!(
            gsgp_small.fitness.unwrap().to_bits(),
            gsgp_large.fitness.unwrap().to_bits(),
            "GSGP ({tag}): fitness must differ between sigma=0.001 and sigma=1.0"
        );
        assert_eq!(
            parse_first_settings_json(&gsgp_log_small)["fitness_sigma"],
            0.001
        );
        assert_eq!(
            parse_first_settings_json(&gsgp_log_large)["fitness_sigma"],
            1.0
        );

        // 3. GP
        let gp_log_small = dir.join(format!("gp_{tag}_small.csv"));
        let gp_log_large = dir.join(format!("gp_{tag}_large.csv"));
        let gp_base = GpConfig {
            pop_size: 20,
            n_iter: 8,
            init_depth: 3,
            max_depth: Some(7),
            seed: 55,
            log_level: LogLevel::Basic,
            ..GpConfig::default()
        };
        let gp_small = gp(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &GpConfig {
                fitness_function: m_small,
                log_path: Some(gp_log_small.clone()),
                ..gp_base.clone()
            },
        )
        .unwrap();
        let gp_large = gp(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &GpConfig {
                fitness_function: m_large,
                log_path: Some(gp_log_large.clone()),
                ..gp_base
            },
        )
        .unwrap();
        assert_ne!(
            gp_small.fitness.unwrap().to_bits(),
            gp_large.fitness.unwrap().to_bits(),
            "GP ({tag}): fitness must differ between sigma=0.001 and sigma=1.0"
        );
        assert_eq!(
            parse_first_settings_json(&gp_log_small)["fitness_sigma"],
            0.001
        );
        assert_eq!(
            parse_first_settings_json(&gp_log_large)["fitness_sigma"],
            1.0
        );
    }

    // Regression objective logs `fitness_sigma: null`.
    let rmse_log = dir.join("slim_rmse.csv");
    let rmse_cfg = SlimConfig {
        pop_size: 8,
        n_iter: 2,
        init_depth: 3,
        max_depth: Some(9),
        fitness_function: FitnessMetric::Builtin(FitnessKind::Rmse),
        log_path: Some(rmse_log.clone()),
        log_level: LogLevel::Basic,
        ..SlimConfig::default()
    };
    slim(&x_train, &y_train, None, None, &rmse_cfg).unwrap();
    let rmse_json = parse_first_settings_json(&rmse_log);
    assert!(rmse_json["fitness_sigma"].is_null());
    assert_eq!(rmse_json["allow_shallow_max_depth"], false);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_slim_unbounded_additive_fast_deflate_accuracy_and_parallel_parity() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data(48, 12);

    let cfg_1t = SlimConfig {
        slim_version: SlimVersion::PlusSig2,
        pop_size: 64,
        n_iter: 120,
        init_depth: 3,
        max_depth: None,
        p_inflate: 0.7,
        reconstruct: true,
        test_elite: true,
        n_jobs: 1,
        seed: 42,
        ..SlimConfig::default()
    };
    let cfg_4t = SlimConfig {
        n_jobs: 4,
        ..cfg_1t.clone()
    };

    let mut max_size_seen = 0usize;
    let mut prev_size = 0usize;
    let mut observed_elite_deflates_above_4 = 0usize;

    let elite_1t = slim_with_observer(
        &x_train,
        &y_train,
        Some(&x_test),
        Some(&y_test),
        &cfg_1t,
        true,
        |snap: SlimGenerationSnapshot<'_>| {
            max_size_seen = max_size_seen.max(snap.elite.size);
            if prev_size > 4 && snap.elite.size < prev_size {
                observed_elite_deflates_above_4 += 1;
            }
            prev_size = snap.elite.size;
        },
    )
    .unwrap();

    let elite_4t = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_4t).unwrap();

    // Unbounded p_inflate=0.7 over 120 generations grows far past size 4, exercising fast deflate.
    assert!(
        max_size_seen > 10,
        "expected unbounded SLIM+SIG2 to grow well past size 4, got max_size={max_size_seen}"
    );
    assert!(
        elite_1t.size > 4,
        "expected final elite size > 4, got {}",
        elite_1t.size
    );

    let pred_train = elite_1t.predict(&x_train).unwrap();
    let cached_train = elite_1t.aggregated_train_semantics().unwrap();
    assert_eq!(pred_train.len(), cached_train.len());
    let max_abs_err = pred_train
        .iter()
        .zip(cached_train.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_abs_err < 1e-11,
        "fast additive deflate drift exceeded 1e-11: max_abs_err={max_abs_err:e} (elite deflates above 4={observed_elite_deflates_above_4})"
    );
    let exact_fit = evaluate_fitness(&cfg_1t.fitness_function, &y_train, &pred_train);
    assert!(
        (exact_fit - elite_1t.fitness.unwrap()).abs() < 1e-11,
        "train fitness drift exceeded 1e-11: {} vs {}",
        exact_fit,
        elite_1t.fitness.unwrap()
    );

    // 1-thread vs 4-thread must be bit-identical across fitness, blocks, and semantics.
    assert_eq!(
        elite_1t.fitness.unwrap().to_bits(),
        elite_4t.fitness.unwrap().to_bits()
    );
    assert_eq!(
        elite_1t.test_fitness.unwrap().to_bits(),
        elite_4t.test_fitness.unwrap().to_bits()
    );
    assert_eq!(elite_1t.blocks, elite_4t.blocks);
    assert_slice_bit_exact(
        &cached_train,
        &elite_4t.aggregated_train_semantics().unwrap(),
        "unbounded SLIM+SIG2 1t vs 4t train semantics",
    );

    // Also run with elitism=false and p_inflate=0.55 so the observed elite itself visibly deflates
    // while size > 4 and confirm accuracy stays < 1e-11.
    let deflate_heavy_cfg = SlimConfig {
        slim_version: SlimVersion::PlusSig2,
        pop_size: 32,
        n_iter: 60,
        init_depth: 3,
        max_depth: None,
        p_inflate: 0.55,
        elitism: false,
        seed: 7,
        ..SlimConfig::default()
    };
    let mut prev_sz = 0usize;
    let mut shrink_events = 0usize;
    let heavy_elite = slim_with_observer(
        &x_train,
        &y_train,
        None,
        None,
        &deflate_heavy_cfg,
        false,
        |snap| {
            if prev_sz > 4 && snap.elite.size < prev_sz {
                shrink_events += 1;
            }
            prev_sz = snap.elite.size;
        },
    )
    .unwrap();
    assert!(
        shrink_events > 0,
        "expected visible elite shrink events from size > 4 with elitism=false"
    );
    let heavy_pred = heavy_elite.predict(&x_train).unwrap();
    let heavy_cached = heavy_elite.aggregated_train_semantics().unwrap();
    for (i, (a, b)) in heavy_pred.iter().zip(heavy_cached.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-11,
            "deflate-heavy elite drift at index {i}: {a} vs {b}"
        );
    }
}

#[test]
fn test_slim_cached_test_semantics_matches_predict_bit_for_bit() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data(30, 12);

    let cases = [
        ("PlusSig2_max10", SlimVersion::PlusSig2, Some(10usize), true),
        ("PlusSig2_unbounded", SlimVersion::PlusSig2, None, true),
        ("PlusSig2_no_elitism", SlimVersion::PlusSig2, None, false),
        ("MulSig2_max10", SlimVersion::MulSig2, Some(10usize), true),
        ("MulSig2_unbounded", SlimVersion::MulSig2, None, true),
    ];

    for (label, version, max_depth, elitism) in cases {
        let cfg = SlimConfig {
            slim_version: version,
            pop_size: 20,
            n_iter: 16,
            init_depth: 3,
            max_depth,
            p_inflate: 0.65,
            elitism,
            reconstruct: true,
            test_elite: true,
            seed: 91,
            ..SlimConfig::default()
        };

        let mut recon_preds: Vec<Vec<f64>> = Vec::with_capacity(cfg.n_iter + 1);
        let mut gens = Vec::with_capacity(cfg.n_iter + 1);

        let elite_recon = slim_with_observer(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg,
            true,
            |snap: SlimGenerationSnapshot<'_>| {
                gens.push(snap.generation);
                assert_eq!(snap.pop_size, cfg.pop_size);
                assert!(snap.pop_nodes > 0);
                assert!(snap.elapsed_secs >= 0.0 && snap.elapsed_secs.is_finite());

                let preds = snap
                    .elite_test_predictions
                    .expect("elite_test_predictions populated when test_pair active");
                let direct = snap.elite.predict(&x_test).unwrap();
                assert_slice_bit_exact(
                    preds,
                    &direct,
                    &format!("{label} gen {} cached vs predict", snap.generation),
                );
                let expected_fit = evaluate_fitness(&cfg.fitness_function, &y_test, preds);
                assert_eq!(
                    snap.elite_test_fitness.unwrap().to_bits(),
                    expected_fit.to_bits(),
                    "{label} gen {} test fitness mismatch",
                    snap.generation
                );
                recon_preds.push(preds.to_vec());
            },
        )
        .unwrap();

        assert_eq!(gens, (0..=cfg.n_iter).collect::<Vec<_>>());

        // Verify `reconstruct = false` also populates bit-identical `elite_test_predictions`.
        let cfg_no_recon = SlimConfig {
            reconstruct: false,
            ..cfg.clone()
        };
        let mut no_recon_preds: Vec<Vec<f64>> = Vec::with_capacity(cfg.n_iter + 1);
        let elite_no_recon = slim_with_observer(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_no_recon,
            true,
            |snap| {
                let preds = snap
                    .elite_test_predictions
                    .expect("reconstruct=false still populates elite_test_predictions");
                no_recon_preds.push(preds.to_vec());
            },
        )
        .unwrap();

        assert_eq!(recon_preds.len(), no_recon_preds.len());
        for (g, (a, b)) in recon_preds.iter().zip(no_recon_preds.iter()).enumerate() {
            assert_slice_bit_exact(a, b, &format!("{label} gen {g} recon vs no_recon"));
        }
        assert_eq!(
            elite_recon.test_fitness.unwrap().to_bits(),
            elite_no_recon.test_fitness.unwrap().to_bits()
        );
    }
}

#[test]
fn test_gp_with_observer_parity_parallel_and_snapshots() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data(24, 10);

    for elitism in [true, false] {
        let cfg_1t = GpConfig {
            pop_size: 20,
            n_iter: 10,
            init_depth: 3,
            max_depth: Some(7),
            p_xo: 0.7,
            elitism,
            n_jobs: 1,
            seed: 123,
            test_elite: true,
            ..GpConfig::default()
        };
        let cfg_4t = GpConfig {
            n_jobs: 4,
            ..cfg_1t.clone()
        };

        let base = gp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_1t).unwrap();

        let mut snaps_1t = Vec::new();
        let obs_1t = gp_with_observer(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_1t,
            |snap: GpGenerationSnapshot<'_>| {
                assert_eq!(snap.pop_size, cfg_1t.pop_size);
                assert!(snap.pop_nodes > 0);
                assert!(snap.elapsed_secs >= 0.0 && snap.elapsed_secs.is_finite());

                let preds = snap
                    .elite_test_predictions
                    .expect("gp_with_observer populates elite_test_predictions");
                let direct = snap.elite.predict(&x_test).unwrap();
                assert_slice_bit_exact(
                    preds,
                    &direct,
                    &format!("GP elitism={elitism} gen {} preds", snap.generation),
                );
                let expected_fit = evaluate_fitness(&cfg_1t.fitness_function, &y_test, preds);
                assert_eq!(
                    snap.elite_test_fitness.unwrap().to_bits(),
                    expected_fit.to_bits()
                );

                snaps_1t.push((
                    snap.generation,
                    snap.elite.fitness.unwrap().to_bits(),
                    snap.elite_test_fitness.map(f64::to_bits),
                    preds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    snap.pop_nodes,
                    snap.pop_size,
                    snap.elite.expr.clone(),
                ));
            },
        )
        .unwrap();

        let mut snaps_4t = Vec::new();
        let obs_4t = gp_with_observer(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_4t,
            |snap| {
                let preds = snap.elite_test_predictions.unwrap();
                snaps_4t.push((
                    snap.generation,
                    snap.elite.fitness.unwrap().to_bits(),
                    snap.elite_test_fitness.map(f64::to_bits),
                    preds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    snap.pop_nodes,
                    snap.pop_size,
                    snap.elite.expr.clone(),
                ));
            },
        )
        .unwrap();

        let gens: Vec<usize> = snaps_1t.iter().map(|s| s.0).collect();
        assert_eq!(gens, (0..=cfg_1t.n_iter).collect::<Vec<_>>());
        assert_eq!(snaps_1t, snaps_4t, "GP 1t vs 4t snapshots mismatch");

        for (tag, other) in [("obs_1t", &obs_1t), ("obs_4t", &obs_4t)] {
            assert_eq!(base.expr, other.expr, "GP {tag} expr mismatch");
            assert_eq!(base.n_features, other.n_features);
            assert_eq!(
                base.fitness.unwrap().to_bits(),
                other.fitness.unwrap().to_bits(),
                "GP {tag} train fitness mismatch"
            );
            assert_eq!(
                base.test_fitness.unwrap().to_bits(),
                other.test_fitness.unwrap().to_bits(),
                "GP {tag} test fitness mismatch"
            );
        }
    }

    // Without test data, test fields are None.
    let cfg_no_test = GpConfig {
        pop_size: 10,
        n_iter: 4,
        init_depth: 3,
        max_depth: Some(6),
        seed: 7,
        ..GpConfig::default()
    };
    let mut count = 0usize;
    gp_with_observer(&x_train, &y_train, None, None, &cfg_no_test, |snap| {
        assert!(snap.elite_test_fitness.is_none());
        assert!(snap.elite_test_predictions.is_none());
        count += 1;
    })
    .unwrap();
    assert_eq!(count, cfg_no_test.n_iter + 1);
}

#[test]
fn test_gsgp_with_observer_parity_parallel_and_reconstruct_modes() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data(24, 10);

    for (mutator, p_xo) in [
        (GsgpMutator::StandardTwoTrees, 0.0),
        (GsgpMutator::ProductOneTree, 0.4),
    ] {
        let cfg_1t = GsgpConfig {
            pop_size: 20,
            n_iter: 10,
            init_depth: 3,
            p_xo,
            mutator,
            reconstruct: true,
            test_elite: true,
            n_jobs: 1,
            seed: 321,
            ..GsgpConfig::default()
        };
        let cfg_4t = GsgpConfig {
            n_jobs: 4,
            ..cfg_1t.clone()
        };
        let cfg_no_recon = GsgpConfig {
            reconstruct: false,
            ..cfg_1t.clone()
        };

        let base = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_1t).unwrap();

        let mut snaps_1t = Vec::new();
        let obs_1t = gsgp_with_observer(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_1t,
            |snap: GsgpGenerationSnapshot<'_>| {
                assert_eq!(snap.pop_size, cfg_1t.pop_size);
                assert!(snap.pop_nodes > 0);
                assert!(snap.elapsed_secs >= 0.0 && snap.elapsed_secs.is_finite());

                let preds = snap
                    .elite_test_predictions
                    .expect("gsgp_with_observer populates elite_test_predictions");
                let direct = snap.elite.predict(&x_test).unwrap();
                assert_slice_bit_exact(
                    preds,
                    &direct,
                    &format!("GSGP {mutator:?} gen {} preds", snap.generation),
                );
                let expected_fit = evaluate_fitness(&cfg_1t.fitness_function, &y_test, preds);
                assert_eq!(
                    snap.elite_test_fitness.unwrap().to_bits(),
                    expected_fit.to_bits()
                );

                snaps_1t.push((
                    snap.generation,
                    snap.elite.fitness.unwrap().to_bits(),
                    snap.elite_test_fitness.map(f64::to_bits),
                    preds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    snap.pop_nodes,
                    snap.pop_size,
                ));
            },
        )
        .unwrap();

        let mut snaps_4t = Vec::new();
        let obs_4t = gsgp_with_observer(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_4t,
            |snap| {
                let preds = snap.elite_test_predictions.unwrap();
                snaps_4t.push((
                    snap.generation,
                    snap.elite.fitness.unwrap().to_bits(),
                    snap.elite_test_fitness.map(f64::to_bits),
                    preds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    snap.pop_nodes,
                    snap.pop_size,
                ));
            },
        )
        .unwrap();

        let mut snaps_no_recon = Vec::new();
        let obs_no_recon = gsgp_with_observer(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_no_recon,
            |snap| {
                assert!(snap.elite.structure.is_none());
                let preds = snap.elite_test_predictions.expect(
                    "gsgp_with_observer with reconstruct=false still populates Some(preds)",
                );
                snaps_no_recon.push((
                    snap.generation,
                    snap.elite.fitness.unwrap().to_bits(),
                    snap.elite_test_fitness.map(f64::to_bits),
                    preds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    snap.pop_nodes,
                    snap.pop_size,
                ));
            },
        )
        .unwrap();

        let gens: Vec<usize> = snaps_1t.iter().map(|s| s.0).collect();
        assert_eq!(gens, (0..=cfg_1t.n_iter).collect::<Vec<_>>());
        assert_eq!(snaps_1t, snaps_4t, "GSGP {mutator:?} 1t vs 4t snapshots");
        assert_eq!(
            snaps_1t, snaps_no_recon,
            "GSGP {mutator:?} reconstruct=true vs false snapshots"
        );

        for (tag, other) in [
            ("obs_1t", &obs_1t),
            ("obs_4t", &obs_4t),
            ("obs_no_recon", &obs_no_recon),
        ] {
            assert_eq!(base.nodes, other.nodes, "GSGP {tag} nodes mismatch");
            assert_eq!(base.depth, other.depth, "GSGP {tag} depth mismatch");
            assert_eq!(base.n_features, other.n_features);
            assert_eq!(
                base.fitness.unwrap().to_bits(),
                other.fitness.unwrap().to_bits(),
                "GSGP {tag} train fitness mismatch"
            );
            assert_eq!(
                base.test_fitness.unwrap().to_bits(),
                other.test_fitness.unwrap().to_bits(),
                "GSGP {tag} test fitness mismatch"
            );
            assert_slice_bit_exact(
                &base.train_semantics,
                &other.train_semantics,
                &format!("GSGP {tag} train_semantics"),
            );
            assert_slice_bit_exact(
                base.test_semantics.as_deref().unwrap(),
                other.test_semantics.as_deref().unwrap(),
                &format!("GSGP {tag} test_semantics"),
            );
        }
    }

    // Without test data, test fields are None.
    let cfg_no_test = GsgpConfig {
        pop_size: 10,
        n_iter: 4,
        init_depth: 3,
        seed: 7,
        ..GsgpConfig::default()
    };
    let mut count = 0usize;
    gsgp_with_observer(&x_train, &y_train, None, None, &cfg_no_test, |snap| {
        assert!(snap.elite_test_fitness.is_none());
        assert!(snap.elite_test_predictions.is_none());
        count += 1;
    })
    .unwrap();
    assert_eq!(count, cfg_no_test.n_iter + 1);
}

#[test]
fn test_gsgp_with_observer_cached_dag_100_gens_bit_exact() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data(36, 14);

    for (label, mutator, p_xo) in [
        ("std2_pure_mut", GsgpMutator::StandardTwoTrees, 0.0),
        ("prod2_with_xo", GsgpMutator::ProductTwoTrees, 0.35),
    ] {
        let cfg_1t = GsgpConfig {
            pop_size: 32,
            n_iter: 100,
            init_depth: 3,
            p_xo,
            mutator,
            reconstruct: true,
            test_elite: true,
            n_jobs: 1,
            seed: 42,
            ..GsgpConfig::default()
        };
        let cfg_4t = GsgpConfig {
            n_jobs: 4,
            ..cfg_1t.clone()
        };
        let cfg_no_recon = GsgpConfig {
            reconstruct: false,
            ..cfg_1t.clone()
        };

        let mut snaps_1t: Vec<(usize, u64, Vec<u64>)> = Vec::with_capacity(cfg_1t.n_iter + 1);
        let elite_1t = gsgp_with_observer(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_1t,
            |snap: GsgpGenerationSnapshot<'_>| {
                let preds = snap
                    .elite_test_predictions
                    .expect("cached DAG observer must populate elite_test_predictions");
                let direct = snap.elite.predict(&x_test).unwrap();
                assert_slice_bit_exact(
                    preds,
                    &direct,
                    &format!("{label} gen {} cached vs predict", snap.generation),
                );
                let expected_fit = evaluate_fitness(&cfg_1t.fitness_function, &y_test, preds);
                assert_eq!(
                    snap.elite_test_fitness.unwrap().to_bits(),
                    expected_fit.to_bits(),
                    "{label} gen {} test fitness mismatch",
                    snap.generation
                );
                snaps_1t.push((
                    snap.generation,
                    snap.elite_test_fitness.unwrap().to_bits(),
                    preds.iter().map(|v| v.to_bits()).collect(),
                ));
            },
        )
        .unwrap();

        assert_eq!(snaps_1t.len(), cfg_1t.n_iter + 1);
        assert_eq!(
            snaps_1t.iter().map(|s| s.0).collect::<Vec<_>>(),
            (0..=cfg_1t.n_iter).collect::<Vec<_>>()
        );

        let mut snaps_4t: Vec<(usize, u64, Vec<u64>)> = Vec::with_capacity(cfg_1t.n_iter + 1);
        let elite_4t = gsgp_with_observer(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_4t,
            |snap| {
                let preds = snap.elite_test_predictions.unwrap();
                snaps_4t.push((
                    snap.generation,
                    snap.elite_test_fitness.unwrap().to_bits(),
                    preds.iter().map(|v| v.to_bits()).collect(),
                ));
            },
        )
        .unwrap();

        let mut snaps_no_recon: Vec<(usize, u64, Vec<u64>)> = Vec::with_capacity(cfg_1t.n_iter + 1);
        let elite_no_recon = gsgp_with_observer(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_no_recon,
            |snap| {
                let preds = snap.elite_test_predictions.unwrap();
                snaps_no_recon.push((
                    snap.generation,
                    snap.elite_test_fitness.unwrap().to_bits(),
                    preds.iter().map(|v| v.to_bits()).collect(),
                ));
            },
        )
        .unwrap();

        assert_eq!(snaps_1t, snaps_4t, "{label}: 1t vs 4t snapshots");
        assert_eq!(
            snaps_1t, snaps_no_recon,
            "{label}: reconstruct=true vs false snapshots"
        );
        assert_eq!(
            elite_1t.fitness.unwrap().to_bits(),
            elite_4t.fitness.unwrap().to_bits()
        );
        assert_eq!(
            elite_1t.test_fitness.unwrap().to_bits(),
            elite_no_recon.test_fitness.unwrap().to_bits()
        );
    }
}
