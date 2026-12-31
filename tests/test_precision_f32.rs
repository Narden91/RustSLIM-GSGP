use slim_gsgp::{
    estimate_gsgp_memory, estimate_slim_memory, gp, gsgp, slim, EarlyStoppingConfig, FitnessKind,
    FitnessMetric, GpConfig, GsgpConfig, GsgpMutator, Matrix, Precision, SingleRunConfig,
    SlimConfig, SlimStepStrategy, SlimVersion,
};
use std::sync::Arc;

fn make_regression_data(n: usize, d: usize) -> (Matrix, Vec<f64>) {
    let mut cols = vec![0.0_f64; n * d];
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let t = (i as f64) * 0.031_25 - 2.0;
        for c in 0..d {
            cols[c * n + i] = ((t + (c as f64) * 0.7).sin()) * 1.5;
        }
        let x0 = cols[i];
        let x1 = cols[n + i];
        let x2 = cols[2 * n + i];
        y[i] = 1.4 * x0 * x1 - 0.7 * x2 + 0.25 * x0 * x0;
    }
    (Matrix::from_col_major(n, d, cols).unwrap(), y)
}

fn make_binary_data(n: usize, d: usize) -> (Matrix, Vec<f64>) {
    let (x, y_cont) = make_regression_data(n, d);
    let y = y_cont
        .into_iter()
        .map(|v| if v >= 0.0 { 1.0 } else { 0.0 })
        .collect();
    (x, y)
}

#[test]
fn precision_serde_and_memory_estimator_defaults() {
    assert_eq!(Precision::default(), Precision::F64);
    assert!(Precision::F64.is_default());
    assert!(!Precision::F32.is_default());

    let tpl = SingleRunConfig::regression_template("concrete", "data", "out");
    let json_default = serde_json::to_string(&tpl).unwrap();
    assert!(
        !json_default.contains("\"precision\""),
        "default f64 must omit precision for v0.6.0 JSON parity: {json_default}"
    );
    let parsed_default = SingleRunConfig::from_json_str(&json_default).unwrap();
    assert_eq!(parsed_default.precision, Precision::F64);

    let mut tpl32 = tpl.clone();
    tpl32.precision = Precision::F32;
    let json32 = serde_json::to_string(&tpl32).unwrap();
    assert!(json32.contains("\"precision\":\"f32\""));
    let parsed32 = SingleRunConfig::from_json_str(&json32).unwrap();
    assert_eq!(parsed32.precision, Precision::F32);
    assert_eq!(parsed32.to_slim_config().unwrap().precision, Precision::F32);
    assert_ne!(
        tpl.execution_params_hash().unwrap(),
        tpl32.execution_params_hash().unwrap(),
        "f64 and f32 execution hashes must differ to prevent campaign resume collision"
    );

    let slim64 = SlimConfig::default();
    let slim32 = SlimConfig {
        precision: Precision::F32,
        ..SlimConfig::default()
    };
    let m64 = estimate_slim_memory(&slim64, 50_000, 0, 15, 6);
    let m32 = estimate_slim_memory(&slim32, 50_000, 0, 15, 6);
    assert!(m32.total_estimated_bytes < m64.total_estimated_bytes);

    let gsgp64 = GsgpConfig::default();
    let gsgp32 = GsgpConfig {
        precision: Precision::F32,
        ..GsgpConfig::default()
    };
    let gm64 = estimate_gsgp_memory(&gsgp64, 50_000, 0, 15);
    let gm32 = estimate_gsgp_memory(&gsgp32, 50_000, 0, 15);
    assert!(gm32.total_estimated_bytes < gm64.total_estimated_bytes);
}

#[test]
fn gp_f32_is_thread_deterministic_and_supports_all_metrics() {
    let (x, y) = make_regression_data(320, 4);
    let (x_cls, y_cls) = make_binary_data(320, 4);

    let metrics = [
        (FitnessMetric::Builtin(FitnessKind::Rmse), true, false),
        (FitnessMetric::Builtin(FitnessKind::Mse), true, false),
        (FitnessMetric::Builtin(FitnessKind::Mae), true, false),
        (FitnessMetric::Builtin(FitnessKind::MaeInt), true, false),
        (FitnessMetric::Builtin(FitnessKind::R2), false, false),
        (FitnessMetric::SigmoidRmse { sigma: 1.0 }, true, true),
        (
            FitnessMetric::BalancedSigmoidRmse { sigma: 1.0 },
            true,
            true,
        ),
        (FitnessMetric::LogLoss { sigma: 1.0 }, true, true),
        (FitnessMetric::BalancedLogLoss { sigma: 1.0 }, true, true),
        (
            FitnessMetric::Custom {
                name: "custom_l1".into(),
                func: Arc::new(|yt: &[f64], yp: &[f64]| {
                    yt.iter().zip(yp).map(|(a, b)| (a - b).abs()).sum::<f64>() / (yt.len() as f64)
                }),
            },
            true,
            false,
        ),
    ];

    for (metric, minimization, is_cls) in metrics {
        let (dx, dy) = if is_cls { (&x_cls, &y_cls) } else { (&x, &y) };
        let cfg1 = GpConfig {
            pop_size: 24,
            n_iter: 6,
            seed: 19,
            n_jobs: 1,
            minimization,
            fitness_function: metric.clone(),
            precision: Precision::F32,
            ..GpConfig::default()
        };
        let cfg4 = GpConfig {
            n_jobs: 4,
            ..cfg1.clone()
        };
        let e1 = gp(dx, dy, None, None, &cfg1).unwrap();
        let e4 = gp(dx, dy, None, None, &cfg4).unwrap();
        assert_eq!(e1.fitness.unwrap().to_bits(), e4.fitness.unwrap().to_bits());
        assert_eq!(e1.expr, e4.expr);
        assert!(e1.fitness.unwrap().is_finite());
        assert_eq!(e1.predict(dx).unwrap().len(), dx.n_rows());
    }
}

#[test]
fn gsgp_f32_all_mutators_crossover_and_thread_determinism() {
    let (x_tr, y_tr) = make_regression_data(300, 4);
    let (x_te, y_te) = make_regression_data(80, 4);

    for mutator in [
        GsgpMutator::StandardTwoTrees,
        GsgpMutator::StandardOneTree,
        GsgpMutator::ProductTwoTrees,
        GsgpMutator::ProductOneTree,
    ] {
        for &(p_xo, reconstruct, clamp) in
            &[(0.0, true, true), (0.5, true, true), (0.3, false, false)]
        {
            let cfg1 = GsgpConfig {
                pop_size: 20,
                n_iter: 8,
                p_xo,
                mutator,
                reconstruct,
                clamp_semantics: clamp,
                n_jobs: 1,
                seed: 77,
                precision: Precision::F32,
                ..GsgpConfig::default()
            };
            let cfg4 = GsgpConfig {
                n_jobs: 4,
                ..cfg1.clone()
            };
            let e1 = gsgp(&x_tr, &y_tr, Some(&x_te), Some(&y_te), &cfg1).unwrap();
            let e4 = gsgp(&x_tr, &y_tr, Some(&x_te), Some(&y_te), &cfg4).unwrap();
            assert_eq!(e1.fitness.unwrap().to_bits(), e4.fitness.unwrap().to_bits());
            assert_eq!(
                e1.test_fitness.unwrap().to_bits(),
                e4.test_fitness.unwrap().to_bits()
            );
            if reconstruct {
                let p1 = e1.predict(&x_te).unwrap();
                let p4 = e4.predict(&x_te).unwrap();
                assert_eq!(p1, p4);
                let recomputed =
                    slim_gsgp::GsgpTree::from_node(e1.structure.clone().unwrap(), e1.n_features);
                assert_eq!(
                    (e1.nodes, e1.depth),
                    (recomputed.nodes, recomputed.depth),
                    "f32 GSGP nodes/depth must match compute_dag_size for serde round-trip parity"
                );
            }
        }
    }
}

#[test]
fn slim_f32_all_versions_strategies_thread_determinism_and_deflate_drift() {
    let (x_tr, y_tr) = make_regression_data(360, 4);
    let (x_te, y_te) = make_regression_data(80, 4);

    for version in [
        SlimVersion::PlusSig2,
        SlimVersion::MulSig2,
        SlimVersion::PlusSig1,
        SlimVersion::MulSig1,
        SlimVersion::PlusAbs,
        SlimVersion::MulAbs,
    ] {
        let cfg1 = SlimConfig {
            slim_version: version,
            pop_size: 24,
            n_iter: 10,
            p_inflate: 0.5,
            n_jobs: 1,
            seed: 51,
            reconstruct: true,
            precision: Precision::F32,
            ..SlimConfig::default()
        };
        let cfg4 = SlimConfig {
            n_jobs: 4,
            ..cfg1.clone()
        };
        let e1 = slim(&x_tr, &y_tr, Some(&x_te), Some(&y_te), &cfg1).unwrap();
        let e4 = slim(&x_tr, &y_tr, Some(&x_te), Some(&y_te), &cfg4).unwrap();
        assert_eq!(e1.fitness.unwrap().to_bits(), e4.fitness.unwrap().to_bits());
        assert_eq!(e1.predict(&x_te).unwrap(), e4.predict(&x_te).unwrap());
    }

    // Fitted + FittedWithReplacement + informed_deflate + p_inflate=1.0 + early stopping
    for (strategy, informed, p_inflate) in [
        (SlimStepStrategy::Fitted, false, 0.5),
        (SlimStepStrategy::FittedWithReplacement, true, 0.5),
        (SlimStepStrategy::Uniform, false, 1.0),
    ] {
        let cfg1 = SlimConfig {
            slim_version: SlimVersion::PlusSig2,
            pop_size: 24,
            n_iter: 10,
            p_inflate,
            step_strategy: strategy,
            informed_deflate: informed,
            n_jobs: 1,
            seed: 33,
            reconstruct: true,
            early_stopping: EarlyStoppingConfig {
                validation_fraction: Some(0.2),
                patience: Some(5),
                min_delta: 0.0,
                target_fitness: None,
            },
            precision: Precision::F32,
            ..SlimConfig::default()
        };
        let cfg4 = SlimConfig {
            n_jobs: 4,
            ..cfg1.clone()
        };
        let e1 = slim(&x_tr, &y_tr, Some(&x_te), Some(&y_te), &cfg1).unwrap();
        let e4 = slim(&x_tr, &y_tr, Some(&x_te), Some(&y_te), &cfg4).unwrap();
        assert_eq!(e1.fitness.unwrap().to_bits(), e4.fitness.unwrap().to_bits());
    }

    // Heavy deflation drift check (gate <= 1e-4 * std(y))
    let drift_cfg = SlimConfig {
        slim_version: SlimVersion::PlusSig2,
        pop_size: 40,
        n_iter: 80,
        p_inflate: 0.2,
        n_jobs: 4,
        seed: 11,
        reconstruct: true,
        precision: Precision::F32,
        ..SlimConfig::default()
    };
    let elite = slim(&x_tr, &y_tr, None, None, &drift_cfg).unwrap();
    let pred_f64 = elite.predict(&x_tr).unwrap();
    let cached_fit = elite.fitness.unwrap();
    let exact_fit = slim_gsgp::rmse(&y_tr, &pred_f64);
    let y_mean = y_tr.iter().sum::<f64>() / (y_tr.len() as f64);
    let y_std =
        (y_tr.iter().map(|v| (v - y_mean).powi(2)).sum::<f64>() / (y_tr.len() as f64)).sqrt();
    let rel_drift = (exact_fit - cached_fit).abs() / y_std;
    assert!(
        rel_drift <= 1e-4,
        "f32 SLIM deflate drift too high: exact={exact_fit} cached={cached_fit} rel={rel_drift:.3e}"
    );
}
