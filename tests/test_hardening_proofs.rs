use flora::classification::{
    evaluate_binary_classification, evaluate_binary_classification_at_threshold, log_loss_scores,
    optimal_threshold_youden, predict_binary_from_scores_at_threshold, validate_run_metrics,
    validate_run_metrics_at_threshold, RunValidationInput, StandardScaler,
};
use flora::gp::{gp, GpConfig};
use flora::gsgp::{gsgp, GsgpConfig};
use flora::run_config::{AlgorithmConfig, CampaignConfig, MethodKind, SingleRunConfig};
use flora::slim::{slim, slim_run, SlimConfig, SlimStepStrategy};
use flora::tree::{create_grow_random_tree_with_options, TreeGrowOptions, TreeSpec};
use flora::utils::std_dev;
use flora::{
    balanced_log_loss, friedman_test, log_loss, FitnessKind, FitnessMetric, FunctionOp,
    InitializerKind, Matrix, RunOptions, RunOutcome, SlimError, SlimVersion,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[test]
fn friedman_anova_bounds_tie_cancellation_and_randomized_invariants() {
    // 1. Exact B=2, k=8 `[6 tied, 2 tied]` previously overshot B*(k-1)=14.0 by 1 ULP.
    let tied_2x8 = vec![
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
    ];
    let r = friedman_test(&tied_2x8, false).unwrap();
    assert!(
        r.chi2_stat <= 14.0,
        "chi2 exceeded B*(k-1): {}",
        r.chi2_stat
    );
    assert_eq!(r.chi2_stat, 14.0);
    assert!(r.iman_davenport_f.is_infinite() && r.iman_davenport_f.is_sign_positive());
    assert_eq!(r.p_value_f, 0.0);

    // 2. Heavy-tie cancellation stress: 1,999 all-tied blocks + 1 `[k-1 tied, 1 unique]` block.
    // Analytical chi2_F = k - 1 = 199.0 (old subtraction denom lost precision here).
    let b_heavy = 2_000usize;
    let k_heavy = 200usize;
    let mut heavy_blocks = vec![vec![0.0_f64; k_heavy]; b_heavy];
    heavy_blocks[0][k_heavy - 1] = 1.0;
    let heavy_res = friedman_test(&heavy_blocks, false).unwrap();
    let expected_chi2 = (k_heavy - 1) as f64;
    assert!(
        (heavy_res.chi2_stat - expected_chi2).abs() < 1e-11,
        "chi2={} expected={expected_chi2}",
        heavy_res.chi2_stat
    );
    assert!(heavy_res.iman_davenport_f.is_finite());

    // 3. Single adjacent swap in B=2, k=5000 must yield finite F_ID (no false +Inf).
    let k_swap = 5_000usize;
    let row0: Vec<f64> = (0..k_swap).map(|i| i as f64).collect();
    let mut row1 = row0.clone();
    row1.swap(0, 1);
    let swap_res = friedman_test(&[row0, row1], false).unwrap();
    assert!(
        swap_res.iman_davenport_f.is_finite() && swap_res.iman_davenport_f > 0.0,
        "expected finite F_ID for single adjacent swap, got {}",
        swap_res.iman_davenport_f
    );
    assert!(swap_res.chi2_stat <= (2 * (k_swap - 1)) as f64);

    // 4. Randomized fuzz across 120 matrices: bounds, rank-sum, permutation/monotone invariance.
    let mut rng = ChaCha8Rng::seed_from_u64(0xF1ED_0001);
    for trial in 0..120usize {
        let b = rng.gen_range(2..=12);
        let k = rng.gen_range(2..=12);
        let mode = trial % 4;
        let blocks: Vec<Vec<f64>> = (0..b)
            .map(|_| {
                (0..k)
                    .map(|_| match mode {
                        0 => rng.gen_range(-100.0..100.0),
                        1 => rng.gen_range(0..=2) as f64, // heavy ties
                        2 => {
                            let s = if rng.gen::<bool>() { 1.0 } else { -1.0 };
                            s * 10.0_f64.powi(rng.gen_range(-200..=200))
                        }
                        _ => {
                            if rng.gen::<bool>() {
                                -0.0
                            } else {
                                0.0
                            }
                        }
                    })
                    .collect()
            })
            .collect();

        for higher_is_better in [false, true] {
            let res = friedman_test(&blocks, higher_is_better).unwrap();
            let max_chi2 = (b * (k - 1)) as f64;
            assert!(
                res.chi2_stat.is_finite() && res.chi2_stat >= 0.0 && res.chi2_stat <= max_chi2,
                "trial {trial}: chi2={} out of [0, {max_chi2}]",
                res.chi2_stat
            );
            assert!(
                res.p_value_chi2.is_finite() && (0.0..=1.0).contains(&res.p_value_chi2),
                "trial {trial}: p_chi2={}",
                res.p_value_chi2
            );
            assert!(
                res.p_value_f.is_finite() && (0.0..=1.0).contains(&res.p_value_f),
                "trial {trial}: p_f={}",
                res.p_value_f
            );
            assert!(
                !res.iman_davenport_f.is_nan() && res.iman_davenport_f >= 0.0,
                "trial {trial}: F_ID={}",
                res.iman_davenport_f
            );
            let expected_rank_sum = (k * (k + 1)) as f64 * 0.5;
            let actual_rank_sum: f64 = res.avg_ranks.iter().sum();
            assert!(
                (actual_rank_sum - expected_rank_sum).abs() < 1e-10,
                "trial {trial}: rank sum {actual_rank_sum} != {expected_rank_sum}"
            );

            // JSON roundtrip preserves finite and +Infinity values losslessly.
            let json = serde_json::to_string(&res).unwrap();
            let back: flora::FriedmanResult = serde_json::from_str(&json).unwrap();
            assert_eq!(res.chi2_stat.to_bits(), back.chi2_stat.to_bits());
            assert_eq!(
                res.iman_davenport_f.to_bits(),
                back.iman_davenport_f.to_bits()
            );
        }

        // Row-order permutation invariance.
        let mut rev_blocks = blocks.clone();
        rev_blocks.reverse();
        let fwd = friedman_test(&blocks, false).unwrap();
        let rev = friedman_test(&rev_blocks, false).unwrap();
        assert!((fwd.chi2_stat - rev.chi2_stat).abs() <= 1e-10 * fwd.chi2_stat.max(1.0));
        assert_eq!(
            fwd.iman_davenport_f.is_infinite(),
            rev.iman_davenport_f.is_infinite()
        );
    }
}

#[test]
fn log_loss_binary_target_validation_overflow_safety_and_crate_root_exports() {
    // Crate-root exports exist and reject non-binary targets with NaN.
    for bad_y in [0.5, -1.0, 2.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            log_loss(&[bad_y], &[1.0], 1.0).is_nan(),
            "log_loss accepted non-binary y={bad_y}"
        );
        assert!(
            balanced_log_loss(&[bad_y, 1.0], &[1.0, 1.0], 1.0).is_nan(),
            "balanced_log_loss accepted non-binary y={bad_y}"
        );
    }

    // Overflow-safe mean when individual losses are finite (~1e308) but their sum overflows.
    let y_same = [0.0, 0.0];
    let z_huge = [1.0e308, 1.0e308];
    let ll_huge = log_loss(&y_same, &z_huge, 1.0);
    assert!(ll_huge.is_finite() && (ll_huge - 1.0e308).abs() <= 1.0e294);
    let ll_scores_huge = log_loss_scores(&y_same, &z_huge, 1.0).unwrap();
    assert!(ll_scores_huge.is_finite() && (ll_scores_huge - 1.0e308).abs() <= 1.0e294);

    let y_bal = [0.0, 1.0];
    let z_bal = [1.0e308, -1.0e308];
    let bll_huge = balanced_log_loss(&y_bal, &z_bal, 1.0);
    assert!(bll_huge.is_finite() && (bll_huge - 1.0e308).abs() <= 1.0e294);
}

#[test]
fn youden_max_margin_symmetry_fuzz_and_validation_consistency() {
    // 1. Separable and saturated cases center the threshold cleanly at 0.5 (not 0.0 or 4.5e-5).
    assert!(
        (optimal_threshold_youden(&[0.0, 1.0], &[-10.0, 10.0], 1.0).unwrap() - 0.5).abs() < 1e-12
    );
    assert_eq!(
        optimal_threshold_youden(&[0.0, 1.0], &[-1000.0, 1000.0], 1.0).unwrap(),
        0.5
    );
    for c in [-1000.0, -1.0, 0.0, 1.0, 1000.0] {
        assert_eq!(
            optimal_threshold_youden(&[0.0, 1.0], &[c, c], 1.0).unwrap(),
            0.5,
            "constant score {c} should return 0.5"
        );
    }

    // 2. Sign/label-flip anti-symmetry: t(1-y, -s) == 1 - t(y, s).
    let y = [0.0, 0.0, 1.0, 1.0];
    let s = [-2.0, -0.5, 0.8, 3.0];
    let y_flip: Vec<f64> = y.iter().map(|&v| 1.0 - v).collect();
    let s_flip: Vec<f64> = s.iter().map(|&v| -v).collect();
    let t1 = optimal_threshold_youden(&y, &s, 1.0).unwrap();
    let t2 = optimal_threshold_youden(&y_flip, &s_flip, 1.0).unwrap();
    assert!((t1 + t2 - 1.0).abs() < 1e-12, "t1={t1} t2={t2}");

    // 3. Randomized fuzz (150 trials): Youden threshold matches global optimum of J over all cuts.
    let mut rng = ChaCha8Rng::seed_from_u64(0x700D_E100);
    for _ in 0..150 {
        let n = rng.gen_range(2..=40);
        let mut y_f = vec![0.0_f64; n];
        y_f[0] = 0.0;
        y_f[1] = 1.0;
        for slot in &mut y_f[2..] {
            *slot = if rng.gen::<bool>() { 1.0 } else { 0.0 };
        }
        let s_f: Vec<f64> = (0..n).map(|_| rng.gen_range(-8.0..8.0)).collect();
        let sigma = rng.gen_range(0.1..5.0);
        let t = optimal_threshold_youden(&y_f, &s_f, sigma).unwrap();
        assert!((0.0..=1.0).contains(&t));
        let (m_opt, _) = evaluate_binary_classification_at_threshold(&y_f, &s_f, sigma, t).unwrap();
        let j_opt = m_opt.sensitivity + m_opt.specificity - 1.0;
        // Compare against brute-force scan of every unique sigmoid(sigma*s) and endpoints.
        let mut best_brute = f64::NEG_INFINITY;
        for &sc in &s_f {
            let p = 1.0 / (1.0 + (-sigma * sc).exp());
            for cand in [0.0, p, 0.5, 1.0] {
                let (m, _) =
                    evaluate_binary_classification_at_threshold(&y_f, &s_f, sigma, cand).unwrap();
                best_brute = best_brute.max(m.sensitivity + m.specificity - 1.0);
            }
        }
        assert!(
            j_opt + 1e-12 >= best_brute,
            "optimal_threshold_youden J={j_opt} < brute={best_brute} (t={t})"
        );
    }

    // 4. validate_run_metrics rejects truncated raw_scores and mismatched confusion vs saved_preds.
    let y_v = [0.0, 0.0, 1.0, 1.0];
    let s_v = [-2.0, -0.5, 0.5, 2.0];
    let (m_half, _) = evaluate_binary_classification(&y_v, &s_v, 1.0).unwrap();

    // Truncated raw_scores (len 0) with n_test = 4 must fail validation.
    let trunc_rep = validate_run_metrics(&RunValidationInput {
        metrics: &m_half,
        raw_scores: &[],
        saved_predictions: &[],
        n_test: 4,
        reloaded_predictions: None,
        last_generation: Some(5),
        expected_generations: Some(5),
        early_stopped: false,
    });
    assert!(!trunc_rep.valid, "empty raw_scores with n_test=4 must fail");

    // Stale BinaryMetrics (threshold 0.5 -> 2 positives) paired with threshold 0.15 predictions (3 positives).
    let preds_low = predict_binary_from_scores_at_threshold(&s_v, 1.0, 0.15).unwrap();
    let stale_rep = validate_run_metrics_at_threshold(
        &RunValidationInput {
            metrics: &m_half,
            raw_scores: &s_v,
            saved_predictions: &preds_low,
            n_test: 4,
            reloaded_predictions: Some(&preds_low),
            last_generation: Some(5),
            expected_generations: Some(5),
            early_stopped: false,
        },
        1.0,
        0.15,
    );
    assert!(
        !stale_rep.valid,
        "stale confusion metrics from threshold 0.5 must fail under threshold 0.15"
    );
}

#[test]
fn std_dev_and_standard_scaler_handle_tiny_underflow_scales() {
    let tiny = [1.0e-200, 2.0e-200];
    let sd = std_dev(&tiny);
    assert!(
        (sd - 5.0e-201).abs() <= 1.0e-213,
        "expected 5e-201, got {sd:e}"
    );
    let sub_tiny = [1.0e-300, 2.0e-300];
    let sd_sub = std_dev(&sub_tiny);
    assert!(
        (sd_sub - 5.0e-301).abs() <= 1.0e-313,
        "expected 5e-301, got {sd_sub:e}"
    );

    let x_tiny = Matrix::from_rows(&[vec![1.0e-200], vec![2.0e-200], vec![3.0e-200]]).unwrap();
    let scaler = StandardScaler::fit(&x_tiny).unwrap();
    let transformed = scaler.transform(&x_tiny).unwrap();
    assert!((transformed.col(0)[0] + 1.224_744_871_391_589).abs() < 1e-10);
    assert!(transformed.col(0)[1].abs() < 1e-12);
    assert!((transformed.col(0)[2] - 1.224_744_871_391_589).abs() < 1e-10);
}

#[test]
fn empty_tree_constants_with_erc_and_legacy_grow_terminal_prob_work_end_to_end() {
    let x = Matrix::from_rows(&[
        vec![1.0, 2.0],
        vec![2.0, -1.0],
        vec![-1.0, 3.0],
        vec![0.5, 1.5],
        vec![-2.0, -0.5],
        vec![3.0, 0.5],
    ])
    .unwrap();
    let y = vec![3.0, 1.0, 2.0, 2.0, -2.5, 3.5];

    // GP, GSGP, and SLIM all accept tree_constants = [] when erc_range is Some.
    let gp_cfg = GpConfig {
        pop_size: 8,
        n_iter: 3,
        init_depth: 3,
        prob_const: 0.5,
        tree_constants: vec![],
        erc_range: Some((-2.0, 2.0)),
        covariant_parsimony: true,
        p_const_mutate: 0.3,
        seed: 11,
        ..GpConfig::default()
    };
    assert!(gp(&x, &y, None, None, &gp_cfg).is_ok());

    let gsgp_cfg = GsgpConfig {
        pop_size: 8,
        n_iter: 3,
        init_depth: 3,
        prob_const: 0.5,
        tree_constants: vec![],
        erc_range: Some((-2.0, 2.0)),
        seed: 12,
        ..GsgpConfig::default()
    };
    assert!(gsgp(&x, &y, None, None, &gsgp_cfg).is_ok());

    let slim_cfg = SlimConfig {
        pop_size: 8,
        n_iter: 3,
        init_depth: 3,
        prob_const: 0.5,
        tree_constants: vec![],
        erc_range: Some((-2.0, 2.0)),
        step_strategy: SlimStepStrategy::FittedWithReplacement,
        seed: 13,
        ..SlimConfig::default()
    };
    assert!(slim(&x, &y, None, None, &slim_cfg).is_ok());

    // Legacy Grow with erc_range=Some should not inflate terminal probability using 200 unused constants.
    let funcs = FunctionOp::default_set();
    let huge_unused_consts: Vec<f64> = (0..200).map(|i| i as f64).collect();
    let spec = TreeSpec {
        functions: &funcs,
        n_features: 2,
        constants: &huge_unused_consts,
        prob_const: 0.5,
    };
    let opts = TreeGrowOptions {
        grow_terminal_prob: None,
        erc_range: Some((-1.0, 1.0)),
    };
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let deep_count = (0..100)
        .filter(|_| {
            create_grow_random_tree_with_options(5, &spec, true, opts, &mut rng).depth() >= 4
        })
        .count();
    assert!(
        deep_count >= 15,
        "expected ERC legacy Grow to build deep trees instead of collapsing from unused constants, got {deep_count}/100"
    );

    // High-dimensional D=626 balanced Grow prevents depth-2 3-node stump collapse while
    // TreeGrowOptions::default() stays bit-identical to legacy Grow.
    let spec_d626 = TreeSpec {
        functions: &funcs,
        n_features: 626,
        constants: &[-1.0, 2.0, 3.0, 4.0, 5.0],
        prob_const: 0.2,
    };
    let spec_d2 = TreeSpec {
        n_features: 2,
        ..spec_d626
    };
    let bal = TreeGrowOptions {
        grow_terminal_prob: Some(0.5),
        erc_range: None,
    };
    let mut r_leg = ChaCha8Rng::seed_from_u64(101);
    let mut r_def = ChaCha8Rng::seed_from_u64(101);
    let mut r_hi = ChaCha8Rng::seed_from_u64(101);
    let mut r_lo = ChaCha8Rng::seed_from_u64(101);
    let (mut leg_nodes, mut hi_nodes, mut hi_depth, mut lo_depth) =
        (0usize, 0usize, 0usize, 0usize);
    for _ in 0..200 {
        let t_leg = flora::tree::create_grow_random_tree(6, &spec_d626, true, &mut r_leg);
        let t_def = create_grow_random_tree_with_options(
            6,
            &spec_d626,
            true,
            TreeGrowOptions::default(),
            &mut r_def,
        );
        assert_eq!(t_leg, t_def);
        let t_hi = create_grow_random_tree_with_options(6, &spec_d626, true, bal, &mut r_hi);
        let t_lo = create_grow_random_tree_with_options(6, &spec_d2, true, bal, &mut r_lo);
        leg_nodes += t_leg.node_count();
        hi_nodes += t_hi.node_count();
        hi_depth += t_hi.depth();
        lo_depth += t_lo.depth();
    }
    assert!((leg_nodes as f64) / 200.0 < 3.2);
    assert!((hi_nodes as f64) / 200.0 > 10.0);
    assert!(((hi_depth as f64) - (lo_depth as f64)).abs() / 200.0 < 0.75);
}

#[test]
fn slim_and_gp_randomized_stress_matrix_never_panics_and_stays_thread_deterministic() {
    let x = Matrix::from_rows(&[
        vec![1.0, -0.5, 0.25],
        vec![-1.5, 2.0, 0.5],
        vec![0.0, 1.0, -1.0],
        vec![2.5, -1.5, 1.5],
        vec![-0.5, 0.5, 2.0],
        vec![1.2, 0.8, -0.4],
    ])
    .unwrap();
    let y = vec![1.5, -2.0, 0.5, 4.0, 1.0, 2.2];

    // Sweep all 6 SLIM versions, reconstruct modes, copy_parent modes, informed_deflate, and step strategies.
    for version in [
        SlimVersion::PlusSig2,
        SlimVersion::PlusSig1,
        SlimVersion::PlusAbs,
        SlimVersion::MulSig2,
        SlimVersion::MulSig1,
        SlimVersion::MulAbs,
    ] {
        let strategies: &[SlimStepStrategy] = if version.operator() == flora::SlimOperator::Sum {
            &[
                SlimStepStrategy::Uniform,
                SlimStepStrategy::Fitted,
                SlimStepStrategy::FittedWithReplacement,
            ]
        } else {
            &[SlimStepStrategy::Uniform]
        };

        for &strategy in strategies {
            for reconstruct in [true, false] {
                for informed_deflate in [false, true] {
                    let cfg1 = SlimConfig {
                        slim_version: version,
                        pop_size: 8,
                        n_iter: 5,
                        init_depth: 3,
                        max_depth: Some(5),
                        allow_shallow_max_depth: true,
                        p_inflate: 0.6,
                        ms_lower: -2.0,
                        ms_upper: 2.0,
                        copy_parent: !informed_deflate,
                        reconstruct,
                        step_strategy: strategy,
                        informed_deflate,
                        grow_terminal_prob: Some(0.5),
                        erc_range: Some((-1.5, 1.5)),
                        prob_const: 0.3,
                        initializer: InitializerKind::Rhh,
                        fitness_function: FitnessMetric::Builtin(FitnessKind::Rmse),
                        seed: 77,
                        n_jobs: 1,
                        ..SlimConfig::default()
                    };
                    let cfg4 = SlimConfig {
                        n_jobs: 4,
                        ..cfg1.clone()
                    };
                    let RunOutcome {
                        model: e1,
                        stats: s1,
                    } = slim_run(&x, &y, &cfg1, RunOptions::new().with_test(&x, &y)).unwrap();
                    let RunOutcome {
                        model: e4,
                        stats: s4,
                    } = slim_run(&x, &y, &cfg4, RunOptions::new().with_test(&x, &y)).unwrap();
                    assert_eq!(e1.fitness.unwrap().to_bits(), e4.fitness.unwrap().to_bits());
                    assert_eq!(
                        e1.test_fitness.unwrap().to_bits(),
                        e4.test_fitness.unwrap().to_bits()
                    );
                    assert_eq!(s1.total_evaluations(), s4.total_evaluations());
                    assert_eq!(s1.total_copies(), s4.total_copies());
                    assert_eq!(s1.total_fallbacks(), s4.total_fallbacks());
                    if reconstruct {
                        let p1 = e1.predict(&x).unwrap();
                        let c1 = e1.aggregated_train_semantics().unwrap();
                        assert_eq!(
                            p1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            c1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "predict vs cached mismatch for {version:?} {strategy:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn single_run_cross_algorithm_validation_and_mixed_campaign_gating() {
    // SingleRunConfig rejects SLIM-only options on GP/GSGP and GP-only options on SLIM/GSGP.
    let mut bad_slim = SingleRunConfig::regression_template("housing", "data", "out");
    bad_slim.gp_covariant_parsimony = true;
    assert!(matches!(
        bad_slim.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad_gp = SingleRunConfig::regression_template("housing", "data", "out");
    bad_gp.algorithm = AlgorithmConfig::gp_default();
    bad_gp.slim_step_strategy = SlimStepStrategy::Fitted;
    assert!(matches!(
        bad_gp.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad_gp2 = SingleRunConfig::regression_template("housing", "data", "out");
    bad_gp2.algorithm = AlgorithmConfig::gp_default();
    bad_gp2.slim_informed_deflate = true;
    assert!(matches!(
        bad_gp2.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    let mut bad_gsgp = SingleRunConfig::regression_template("housing", "data", "out");
    bad_gsgp.algorithm = AlgorithmConfig::gsgp_default();
    bad_gsgp.gp_covariant_parsimony = true;
    assert!(matches!(
        bad_gsgp.validate(),
        Err(SlimError::InvalidConfig(_))
    ));

    // Mixed-method CampaignConfig with shared defaults gates SLIM/GP options cleanly per run.
    let camp = CampaignConfig::from_json_str(
        r#"{
            "campaign_name": "mixed_v05_gating",
            "task": "regression",
            "data_dir": "data",
            "output_dir": "out",
            "defaults": {
                "gp_covariant_parsimony": true,
                "slim_step_strategy": "fitted",
                "slim_informed_deflate": true,
                "grow_terminal_prob": 0.5,
                "erc_range": [-2.0, 2.0]
            },
            "experiments": [
                {
                    "id": "slim_exp",
                    "method": "slim",
                    "datasets": ["housing"],
                    "objectives": ["rmse"],
                    "slim_variants": ["SLIM+SIG2"],
                    "split_seeds": [42],
                    "model_seeds": [1]
                },
                {
                    "id": "gp_exp",
                    "method": "gp",
                    "datasets": ["housing"],
                    "objectives": ["rmse"],
                    "split_seeds": [42],
                    "model_seeds": [1]
                },
                {
                    "id": "gsgp_exp",
                    "method": "gsgp",
                    "datasets": ["housing"],
                    "objectives": ["rmse"],
                    "split_seeds": [42],
                    "model_seeds": [1]
                }
            ]
        }"#,
    )
    .unwrap();
    let (specs, _) = camp.expand_runs().unwrap();
    assert_eq!(specs.len(), 3);
    for spec in &specs {
        spec.config.validate().unwrap();
        match spec.key.method {
            MethodKind::Slim => {
                assert_eq!(spec.config.slim_step_strategy, SlimStepStrategy::Fitted);
                assert!(spec.config.slim_informed_deflate);
                assert!(!spec.config.gp_covariant_parsimony);
            }
            MethodKind::Gp => {
                assert!(spec.config.gp_covariant_parsimony);
                assert_eq!(spec.config.slim_step_strategy, SlimStepStrategy::Uniform);
                assert!(!spec.config.slim_informed_deflate);
            }
            MethodKind::Gsgp => {
                assert!(!spec.config.gp_covariant_parsimony);
                assert_eq!(spec.config.slim_step_strategy, SlimStepStrategy::Uniform);
                assert!(!spec.config.slim_informed_deflate);
            }
        }
    }

    // CampaignConfig allows empty tree_constants when defaults.erc_range is set.
    let erc_camp = CampaignConfig::from_json_str(
        r#"{
            "campaign_name": "erc_empty_consts",
            "task": "regression",
            "data_dir": "data",
            "output_dir": "out",
            "defaults": {
                "tree_constants": [],
                "erc_range": [-2.0, 2.0],
                "prob_const": 0.4
            },
            "experiments": [
                {
                    "id": "slim_erc",
                    "method": "slim",
                    "datasets": ["housing"],
                    "objectives": ["rmse"],
                    "slim_variants": ["SLIM+SIG2"],
                    "split_seeds": [42],
                    "model_seeds": [1]
                }
            ]
        }"#,
    )
    .unwrap();
    let (erc_specs, _) = erc_camp.expand_runs().unwrap();
    assert_eq!(erc_specs.len(), 1);
    erc_specs[0].config.validate().unwrap();
}

#[test]
fn stats_observers_control_flow_break_and_memory_estimators_hold() {
    use flora::{
        estimate_gp_memory, estimate_gsgp_memory, estimate_slim_memory, gp_run, gsgp_run,
        GpIndividual, GsgpTree, SlimIndividual, StopReason,
    };
    use std::ops::ControlFlow;

    let x = Matrix::from_rows(&[
        vec![1.0, 2.0],
        vec![2.0, -1.0],
        vec![-1.0, 3.0],
        vec![0.5, 1.5],
        vec![-2.0, -0.5],
        vec![3.0, 0.5],
    ])
    .unwrap();
    let y = vec![3.0, 1.0, 2.0, 2.0, -2.5, 3.5];

    // 1. gp_run observer captures every generation 0..=n_iter.
    let gp_cfg = GpConfig {
        pop_size: 8,
        n_iter: 5,
        init_depth: 3,
        seed: 42,
        ..GpConfig::default()
    };
    let mut gp_gens = Vec::new();
    let _ = gp_run(
        &x,
        &y,
        &gp_cfg,
        RunOptions::<GpIndividual>::new()
            .with_test(&x, &y)
            .with_record_test(true)
            .with_observer(&mut |snap, _| {
                gp_gens.push(snap.generation);
                ControlFlow::Continue(())
            }),
    )
    .unwrap();
    assert_eq!(gp_gens, vec![0, 1, 2, 3, 4, 5]);

    // 2. ControlFlow::Break(()) stops GP, GSGP, and SLIM cleanly at generation 2 with accurate RunStats.
    let gp_stats = gp_run(
        &x,
        &y,
        &gp_cfg,
        RunOptions::<GpIndividual>::new()
            .with_test(&x, &y)
            .with_record_test(true)
            .with_observer(&mut |snap, _| {
                if snap.generation >= 2 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            }),
    )
    .unwrap()
    .stats;
    assert_eq!(gp_stats.generations.len(), 3);
    assert_eq!(gp_stats.generations.last().unwrap().generation, 2);
    assert_eq!(gp_stats.stop_reason, StopReason::Completed);
    assert!(gp_stats.total_evaluations() >= 8);

    let gsgp_cfg = GsgpConfig {
        pop_size: 8,
        n_iter: 5,
        init_depth: 3,
        seed: 42,
        ..GsgpConfig::default()
    };
    let RunOutcome {
        model: gsgp_full,
        stats: gsgp_full_stats,
    } = gsgp_run(&x, &y, &gsgp_cfg, RunOptions::new().with_test(&x, &y)).unwrap();
    assert!(gsgp_full.fitness.unwrap().is_finite());
    assert_eq!(gsgp_full_stats.generations.len(), 6);
    assert_eq!(gsgp_full_stats.stop_reason, StopReason::Completed);
    let gsgp_break_stats = gsgp_run(
        &x,
        &y,
        &gsgp_cfg,
        RunOptions::<GsgpTree>::new()
            .with_test(&x, &y)
            .with_record_test(true)
            .with_observer(&mut |snap, _| {
                if snap.generation >= 2 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            }),
    )
    .unwrap()
    .stats;
    assert_eq!(gsgp_break_stats.generations.len(), 3);
    assert_eq!(gsgp_break_stats.generations.last().unwrap().generation, 2);
    assert_eq!(gsgp_break_stats.stop_reason, StopReason::Completed);

    let slim_cfg = SlimConfig {
        pop_size: 8,
        n_iter: 5,
        init_depth: 3,
        seed: 42,
        ..SlimConfig::default()
    };
    let slim_break_stats = slim_run(
        &x,
        &y,
        &slim_cfg,
        RunOptions::<SlimIndividual>::new()
            .with_test(&x, &y)
            .with_record_test(false)
            .with_observer(&mut |snap, _| {
                if snap.generation >= 2 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            }),
    )
    .unwrap()
    .stats;
    assert_eq!(slim_break_stats.generations.len(), 3);
    assert_eq!(slim_break_stats.generations.last().unwrap().generation, 2);
    assert_eq!(slim_break_stats.stop_reason, StopReason::Completed);

    // 3. Memory estimators return positive bounded breakdowns for GP, GSGP, and SLIM.
    let m_gp = estimate_gp_memory(&gp_cfg, x.n_rows(), x.n_rows(), 15);
    let m_gsgp = estimate_gsgp_memory(&gsgp_cfg, x.n_rows(), x.n_rows(), 15);
    let m_slim = estimate_slim_memory(&slim_cfg, x.n_rows(), x.n_rows(), 15, 4);
    assert!(m_gp.total_estimated_bytes > 0 && m_gp.baseline_8pn_bytes > 0);
    assert!(m_gsgp.total_estimated_bytes > 0 && m_gsgp.baseline_8pn_bytes > 0);
    assert!(m_slim.total_estimated_bytes > 0 && m_slim.baseline_8pn_bytes > 0);
}

#[test]
fn scalers_treat_rounding_noise_as_constant() {
    use flora::classification::TargetScaler;
    let noisy = [0.1 + 0.2, 0.3, 0.3];
    let scaler =
        StandardScaler::fit(&Matrix::from_col_major(3, 1, noisy.to_vec()).unwrap()).unwrap();
    assert_eq!(scaler.stds, vec![1.0]);
    let out = scaler
        .transform(&Matrix::from_col_major(1, 1, vec![0.31]).unwrap())
        .unwrap();
    assert!((out.col(0)[0] - 0.01).abs() < 1e-12);
    assert_eq!(TargetScaler::fit(&noisy).unwrap().std, 1.0);

    // Small but real spread is still scaled.
    let tiny = TargetScaler::fit(&[1e-200, 2e-200]).unwrap();
    assert!((tiny.std / 5e-201 - 1.0).abs() < 1e-9);
    let close = TargetScaler::fit(&[1.0, 1.0 + 1e-12]).unwrap();
    assert!((close.std / 5e-13 - 1.0).abs() < 1e-3);
}

#[test]
fn error_metrics_survive_extreme_magnitudes() {
    use flora::diversity::gsgp_pop_div_from_vectors;
    use flora::fitness::{mae, mae_int, rmse};
    let big = [1e308; 4];
    let zero = [0.0; 4];
    for value in [mae(&big, &zero), mae_int(&big, &zero)] {
        assert!((value / 1e308 - 1.0).abs() < 1e-12, "{value}");
    }
    assert!(mae(&[f64::INFINITY, 1.0], &[0.0, 0.0]).is_infinite());
    assert!((rmse(&[1e-170; 5], &[0.0; 5]) / 1e-170 - 1.0).abs() < 1e-12);
    assert_eq!(rmse(&big, &big), 0.0);
    let div = gsgp_pop_div_from_vectors(&[&[0.0], &[1e-200]]);
    assert!((div / 5e-201 - 1.0).abs() < 1e-12, "{div}");
}

#[test]
fn oversized_population_and_grid_are_config_errors() {
    let x = Matrix::from_col_major(3, 1, vec![1.0, 2.0, 3.0]).unwrap();
    let y = [1.0, 2.0, 3.0];
    let gp_cfg = GpConfig {
        pop_size: usize::MAX,
        ..GpConfig::default()
    };
    let gsgp_cfg = GsgpConfig {
        pop_size: usize::MAX,
        ..GsgpConfig::default()
    };
    let slim_cfg = SlimConfig {
        pop_size: usize::MAX,
        ..SlimConfig::default()
    };
    let is_config_err = |e: Option<SlimError>| matches!(e, Some(SlimError::InvalidConfig(_)));
    assert!(is_config_err(gp(&x, &y, None, None, &gp_cfg).err()));
    assert!(is_config_err(gsgp(&x, &y, None, None, &gsgp_cfg).err()));
    assert!(is_config_err(slim(&x, &y, None, None, &slim_cfg).err()));

    let mut campaign = CampaignConfig::regression_sweep_template("data", "out");
    campaign.experiments[0].split_seeds = (0..4_000).collect();
    campaign.experiments[0].model_seeds = (0..4_000).collect();
    let err = campaign.expand_runs().unwrap_err();
    assert!(err.to_string().contains("more than the maximum"), "{err}");
}

#[test]
fn accepted_block_replacements_are_not_fallbacks() {
    let n = 40;
    let x0: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).sin() * 3.0).collect();
    let y: Vec<f64> = x0.iter().map(|v| v * v + 2.0 * v).collect();
    let x = Matrix::from_col_major(n, 1, x0).unwrap();
    let cfg = SlimConfig {
        pop_size: 40,
        n_iter: 30,
        init_depth: 2,
        max_depth: Some(8),
        p_inflate: 1.0,
        step_strategy: SlimStepStrategy::FittedWithReplacement,
        slim_version: SlimVersion::PlusSig2,
        ..SlimConfig::default()
    };
    let stats = slim_run(&x, &y, &cfg, RunOptions::new()).unwrap().stats;
    // With this strategy every fallback copies its parent, so copies bound the fallbacks.
    assert!(stats.total_fallbacks() > 0);
    for g in &stats.generations {
        assert!(g.fallbacks <= g.copies, "{g:?}");
    }
}
