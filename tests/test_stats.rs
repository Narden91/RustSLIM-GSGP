use slim_gsgp::stats::{
    holm_bonferroni, summarize_sample, wilcoxon_signed_rank, GroupMetricSummary,
    PairwiseComparison, SampleSummary, WilcoxonResult,
};
use slim_gsgp::types::SlimError;

fn erfc_ref_approx(x: f64) -> f64 {
    // Independent Abramowitz & Stegun 7.1.26 approximation (max error ~1.5e-7) to cross-check.
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let r = poly * (-z * z).exp();
    if x >= 0.0 {
        r
    } else {
        2.0 - r
    }
}

#[test]
fn summarize_sample_rejects_empty_and_non_finite_inputs() {
    assert!(matches!(
        summarize_sample(&[]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        summarize_sample(&[1.0, f64::NAN, 2.0]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        summarize_sample(&[1.0, f64::INFINITY]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        summarize_sample(&[f64::NEG_INFINITY, 2.0]),
        Err(SlimError::InvalidInput(_))
    ));
}

#[test]
fn summarize_sample_handles_n1_constant_and_exact_student_t_ci() {
    // n = 1: std_sample and CI bounds must be NaN and roundtrip cleanly through JSON.
    let s1 = summarize_sample(&[42.5]).unwrap();
    assert_eq!(s1.n, 1);
    assert_eq!(s1.min, 42.5);
    assert_eq!(s1.median, 42.5);
    assert_eq!(s1.max, 42.5);
    assert_eq!(s1.mean, 42.5);
    assert_eq!(s1.iqr, 0.0);
    assert!(s1.std_sample.is_nan());
    assert!(s1.ci95_low.is_nan());
    assert!(s1.ci95_high.is_nan());

    let json = serde_json::to_string(&s1).unwrap();
    assert!(
        !json.contains("null"),
        "NaN must not serialize as null: {json}"
    );
    let decoded: SampleSummary = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.n, 1);
    assert_eq!(decoded.mean, 42.5);
    assert!(decoded.std_sample.is_nan());
    assert!(decoded.ci95_low.is_nan());
    assert!(decoded.ci95_high.is_nan());

    // Constant sample n >= 2: zero spread, degenerate CI == mean.
    let s_const = summarize_sample(&[3.5, 3.5, 3.5]).unwrap();
    assert_eq!(s_const.std_sample, 0.0);
    assert_eq!(s_const.iqr, 0.0);
    assert_eq!(s_const.ci95_low, 3.5);
    assert_eq!(s_const.ci95_high, 3.5);

    // n = 5: exact analytical ddof=1 std, type-7 IQR, and df=4 Student-t 95% CI.
    let s5 = summarize_sample(&[18.0, 10.0, 20.0, 12.0, 15.0]).unwrap();
    assert_eq!(s5.n, 5);
    assert_eq!(s5.min, 10.0);
    assert_eq!(s5.median, 15.0);
    assert_eq!(s5.max, 20.0);
    assert!((s5.mean - 15.0).abs() < 1e-14);
    let expected_std = 17.0_f64.sqrt();
    assert!((s5.std_sample - expected_std).abs() < 1e-14);
    assert!((s5.iqr - 6.0).abs() < 1e-14);

    let t_crit_df4 = 2.776_445_105_197_798_7_f64;
    let half_width = t_crit_df4 * expected_std / 5.0_f64.sqrt();
    assert!((s5.ci95_low - (15.0 - half_width)).abs() < 1e-12);
    assert!((s5.ci95_high - (15.0 + half_width)).abs() < 1e-12);

    // n = 4 type-7 interpolation check: Q1 = 1.75, Q3 = 3.25 -> IQR = 1.5.
    let s4 = summarize_sample(&[4.0, 1.0, 3.0, 2.0]).unwrap();
    assert!((s4.median - 2.5).abs() < 1e-14);
    assert!((s4.iqr - 1.5).abs() < 1e-14);
}

#[test]
fn summarize_sample_is_overflow_safe_on_extreme_finite_magnitudes() {
    let big = summarize_sample(&[1e307, 2e307, 3e307]).unwrap();
    assert!(big.mean.is_finite());
    assert!(big.std_sample.is_finite());
    assert!(big.ci95_low.is_finite());
    assert!(big.ci95_high.is_finite());
    assert!((big.mean - 2e307).abs() / 2e307 < 1e-14);
    assert!((big.std_sample - 1e307).abs() / 1e307 < 1e-14);
}

#[test]
fn summarize_sample_and_wilcoxon_quantiles_avoid_overflow_on_opposite_sign_extremes() {
    let s2 = summarize_sample(&[-1e308, 1e308]).unwrap();
    assert!(
        s2.median.is_finite() && s2.median.abs() <= 1e294,
        "expected finite median ~0.0, got {}",
        s2.median
    );
    assert!(
        s2.iqr.is_finite() && (s2.iqr - 1e308).abs() / 1e308 < 1e-12,
        "expected finite iqr ~1e308, got {}",
        s2.iqr
    );

    let s4 = summarize_sample(&[-1e308, 1e308, 1e308, 1e308]).unwrap();
    assert!(
        s4.iqr.is_finite() && (s4.iqr - 5e307).abs() / 5e307 < 1e-12,
        "expected finite iqr ~5e307, got {}",
        s4.iqr
    );

    let w = wilcoxon_signed_rank(&[1e308, 0.0], &[0.0, 1e308]).unwrap();
    assert!(
        w.median_diff.is_finite() && w.median_diff.abs() <= 1e294,
        "expected finite median_diff ~0.0, got {}",
        w.median_diff
    );
}

#[test]
fn wilcoxon_signed_rank_rejects_invalid_inputs() {
    assert!(matches!(
        wilcoxon_signed_rank(&[], &[]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        wilcoxon_signed_rank(&[1.0, 2.0], &[1.0]),
        Err(SlimError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        wilcoxon_signed_rank(&[1.0, f64::NAN], &[1.0, 2.0]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        wilcoxon_signed_rank(&[1.0, 2.0], &[1.0, f64::INFINITY]),
        Err(SlimError::InvalidInput(_))
    ));
}

#[test]
fn wilcoxon_signed_rank_exact_handles_zero_diffs_ties_and_symmetry() {
    // All zero differences.
    let z = wilcoxon_signed_rank(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(z.n_pairs, 3);
    assert_eq!(z.n_nonzero, 0);
    assert_eq!(z.w_stat, 0.0);
    assert_eq!(z.p_value, 1.0);
    assert_eq!(z.rank_biserial, 0.0);
    assert_eq!(z.median_diff, 0.0);

    // One zero difference dropped, 3 positive diffs -> n_nonzero = 3, p = 2 / 8 = 0.25.
    let r3 = wilcoxon_signed_rank(&[5.0, 2.0, 3.0, 4.0], &[5.0, 1.0, 1.0, 1.0]).unwrap();
    assert_eq!(r3.n_pairs, 4);
    assert_eq!(r3.n_nonzero, 3);
    assert_eq!(r3.w_stat, 0.0);
    assert!((r3.p_value - 0.25).abs() < 1e-15);
    assert!((r3.rank_biserial - 1.0).abs() < 1e-15);
    assert!((r3.median_diff - 1.5).abs() < 1e-15);

    // Half-integer ties: diffs = [+1.0, -1.0, +3.0], ranks = [1.5, 1.5, 3.0].
    // Subsets of {1.5, 1.5, 3.0} with sum <= 1.5: {}, {1.5}, {1.5} -> 3 / 8 * 2 = 0.75.
    let ties_half = wilcoxon_signed_rank(&[2.0, 0.0, 4.0], &[1.0, 1.0, 1.0]).unwrap();
    assert_eq!(ties_half.n_nonzero, 3);
    assert!((ties_half.w_stat - 1.5).abs() < 1e-15);
    assert!((ties_half.p_value - 0.75).abs() < 1e-15);
    assert!((ties_half.rank_biserial - 0.5).abs() < 1e-15);

    // 3-way tie: diffs = [+1.0, +1.0, -1.0, +4.0], ranks = [2.0, 2.0, 2.0, 4.0].
    // W+ = 8, W- = 2, W = 2; subsets <= 2: {}, {2}, {2}, {2} -> 4/16 * 2 = 0.5.
    let ties_three = wilcoxon_signed_rank(&[2.0, 2.0, 0.0, 5.0], &[1.0, 1.0, 1.0, 1.0]).unwrap();
    assert_eq!(ties_three.n_nonzero, 4);
    assert!((ties_three.w_stat - 2.0).abs() < 1e-15);
    assert!((ties_three.p_value - 0.5).abs() < 1e-15);
    assert!((ties_three.rank_biserial - 0.6).abs() < 1e-15);

    // Swapping (a, b) preserves w_stat and p_value and negates rank_biserial and median_diff.
    let swapped = wilcoxon_signed_rank(&[1.0, 1.0, 1.0, 1.0], &[2.0, 2.0, 0.0, 5.0]).unwrap();
    assert_eq!(swapped.w_stat, ties_three.w_stat);
    assert_eq!(swapped.p_value, ties_three.p_value);
    assert!((swapped.rank_biserial + ties_three.rank_biserial).abs() < 1e-15);
    assert!((swapped.median_diff + ties_three.median_diff).abs() < 1e-15);

    // Exact cutoff n_nonzero = 20: all positive -> 2 / 2^20.
    let a20: Vec<f64> = (1..=20).map(|i| i as f64).collect();
    let b20 = vec![0.0; 20];
    let r20 = wilcoxon_signed_rank(&a20, &b20).unwrap();
    assert_eq!(r20.n_nonzero, 20);
    assert_eq!(r20.w_stat, 0.0);
    assert!((r20.p_value - (2.0 / f64::from(1u32 << 20))).abs() < 1e-15);
    assert!((r20.rank_biserial - 1.0).abs() < 1e-15);
}

#[test]
fn wilcoxon_signed_rank_asymptotic_matches_tie_and_continuity_corrected_normal() {
    // n = 25 with ties: 15 items with |d| = 1.0 (10 pos, 5 neg) and 10 items with |d| = 2.0 (all pos).
    let mut a = Vec::with_capacity(25);
    let mut b = Vec::with_capacity(25);
    for _ in 0..10 {
        a.push(1.0);
        b.push(0.0);
    }
    for _ in 0..5 {
        a.push(0.0);
        b.push(1.0);
    }
    for _ in 0..10 {
        a.push(2.0);
        b.push(0.0);
    }

    let res = wilcoxon_signed_rank(&a, &b).unwrap();
    assert_eq!(res.n_pairs, 25);
    assert_eq!(res.n_nonzero, 25);

    // Tie group 1 (|d|=1, size 15): average rank = 8.0; 10 pos, 5 neg.
    // Tie group 2 (|d|=2, size 10): average rank = 20.5; 10 pos, 0 neg.
    // W+ = 10 * 8.0 + 10 * 20.5 = 285.0; W- = 5 * 8.0 = 40.0; W = 40.0.
    let expected_w = 40.0;
    let expected_rb = (285.0 - 40.0) / 325.0;
    assert!((res.w_stat - expected_w).abs() < 1e-12);
    assert!((res.rank_biserial - expected_rb).abs() < 1e-12);
    assert!((-1.0..=1.0).contains(&res.rank_biserial));

    let n = 25.0_f64;
    let mu = n * (n + 1.0) / 4.0;
    let tie_corr = (15.0_f64.powi(3) - 15.0) + (10.0_f64.powi(3) - 10.0);
    let var = n * (n + 1.0) * (2.0 * n + 1.0) / 24.0 - tie_corr / 48.0;
    let z = ((285.0 - mu).abs() - 0.5) / var.sqrt();
    let expected_p = erfc_ref_approx(z / std::f64::consts::SQRT_2);
    assert!((res.p_value - expected_p).abs() < 1e-6);

    // Balanced n = 24 case (W+ == W- == mu): p_value == 1.0 and rank_biserial == 0.0.
    let mut a_bal = Vec::with_capacity(24);
    let mut b_bal = Vec::with_capacity(24);
    for i in 1..=12 {
        a_bal.push(i as f64);
        b_bal.push(0.0);
        a_bal.push(0.0);
        b_bal.push(i as f64);
    }
    let bal = wilcoxon_signed_rank(&a_bal, &b_bal).unwrap();
    assert_eq!(bal.p_value, 1.0);
    assert_eq!(bal.rank_biserial, 0.0);
}

#[test]
fn holm_bonferroni_matches_textbook_step_down_and_preserves_order() {
    assert!(holm_bonferroni(&[]).is_empty());

    let adj = holm_bonferroni(&[0.01, 0.04, 0.03, 0.005]);
    let expected = [0.03, 0.06, 0.06, 0.02];
    for (got, exp) in adj.iter().zip(expected.iter()) {
        assert!((got - exp).abs() < 1e-15, "got {got}, expected {exp}");
    }

    let clamped = holm_bonferroni(&[0.2, 0.6, 0.8]);
    assert!((clamped[0] - 0.6).abs() < 1e-15);
    assert!((clamped[1] - 1.0).abs() < 1e-15);
    assert!((clamped[2] - 1.0).abs() < 1e-15);

    let with_nan = holm_bonferroni(&[0.01, f64::NAN, 0.04]);
    assert!((with_nan[0] - 0.02).abs() < 1e-15);
    assert!(with_nan[1].is_nan());
    assert!((with_nan[2] - 0.04).abs() < 1e-15);

    let with_neg_nan_single = holm_bonferroni(&[-f64::NAN, 0.01]);
    assert!(with_neg_nan_single[0].is_nan());
    assert!((with_neg_nan_single[1] - 0.01).abs() < 1e-15);

    let with_neg_nan_multi = holm_bonferroni(&[-f64::NAN, (-1.0_f64).sqrt(), 0.01]);
    assert!(with_neg_nan_multi[0].is_nan());
    assert!(with_neg_nan_multi[1].is_nan());
    assert!((with_neg_nan_multi[2] - 0.01).abs() < 1e-15);

    let all_nan = holm_bonferroni(&[-f64::NAN, f64::NAN]);
    assert!(all_nan.iter().all(|v| v.is_nan()));
}

#[test]
fn stats_structs_roundtrip_json_cleanly() {
    let summary = summarize_sample(&[1.0, 2.0, 3.0]).unwrap();
    let group_summary = GroupMetricSummary {
        group: "slim".to_string(),
        metric: "test_rmse".to_string(),
        summary,
    };
    let gs_json = serde_json::to_string(&group_summary).unwrap();
    let gs_back: GroupMetricSummary = serde_json::from_str(&gs_json).unwrap();
    assert_eq!(gs_back, group_summary);

    let wilcoxon = wilcoxon_signed_rank(&[1.0, 2.0, 3.0], &[0.5, 1.5, 2.5]).unwrap();
    let cmp = PairwiseComparison {
        group_a: "slim".to_string(),
        group_b: "gp".to_string(),
        metric: "test_rmse".to_string(),
        n_pairs: 3,
        higher_is_better: false,
        wilcoxon,
        p_adjusted: 0.25,
        significant_05: false,
    };
    let cmp_json = serde_json::to_string(&cmp).unwrap();
    let cmp_back: PairwiseComparison = serde_json::from_str(&cmp_json).unwrap();
    assert_eq!(cmp_back, cmp);

    let _unused: WilcoxonResult = cmp_back.wilcoxon;
}

#[test]
fn friedman_test_matches_analytical_and_demsar_references_handles_ties_and_roundtrips() {
    use slim_gsgp::{friedman_test, FriedmanResult};

    // 1. Textbook untied 4-block x 3-method example (canonical strict ordering per block).
    // Ranks in every block are [1, 2, 3], mean ranks [1, 2, 3], chi2_F = 2 * B = 8.0,
    // B*(k-1) - chi2_F = 8 - 8 = 0 => iman_davenport_f = +Infinity, p_value_f = 0.0.
    let perfect_blocks = vec![
        vec![1.0, 2.0, 3.0],
        vec![10.0, 20.0, 30.0],
        vec![0.1, 0.2, 0.3],
        vec![5.0, 6.0, 7.0],
    ];
    let res_perf = friedman_test(&perfect_blocks, false).unwrap();
    assert_eq!(res_perf.n_blocks, 4);
    assert_eq!(res_perf.n_methods, 3);
    assert_eq!(res_perf.avg_ranks, vec![1.0, 2.0, 3.0]);
    assert!((res_perf.chi2_stat - 8.0).abs() < 1e-12);
    assert!(
        res_perf.iman_davenport_f.is_infinite() && res_perf.iman_davenport_f.is_sign_positive()
    );
    assert_eq!(res_perf.p_value_f, 0.0);
    // Demsar (2006) Table 5(a): q_0.05(k=3) = 2.343, CD = 2.343 * sqrt(3*4 / (6*4)) = 2.343 / sqrt(2).
    let expected_cd3 = 2.343 * (3.0_f64 * 4.0 / (6.0 * 4.0)).sqrt();
    assert!((res_perf.nemenyi_cd_05 - expected_cd3).abs() < 1e-12);

    // JSON round-trip preserves +Infinity via f64_serde without producing `null`.
    let json = serde_json::to_string(&res_perf).unwrap();
    assert!(
        !json.contains("null"),
        "Inf must not serialize as null: {json}"
    );
    let back: FriedmanResult = serde_json::from_str(&json).unwrap();
    assert_eq!(back, res_perf);

    // 2. General untied + tied analytical check (B = 5, k = 4, higher_is_better = true).
    // Block 0: [10, 8, 8, 4] -> ranks (1=highest): [1.0, 2.5, 2.5, 4.0], T_0 = 2^3 - 2 = 6
    // Block 1: [9, 7, 5, 3]  -> ranks: [1.0, 2.0, 3.0, 4.0], T_1 = 0
    // Block 2: [6, 8, 4, 2]  -> ranks: [2.0, 1.0, 3.0, 4.0], T_2 = 0
    // Block 3: [12, 6, 9, 3] -> ranks: [1.0, 3.0, 2.0, 4.0], T_3 = 0
    // Block 4: [7, 7, 7, 1]  -> ranks: [2.0, 2.0, 2.0, 4.0], T_4 = 3^3 - 3 = 24
    let mixed_blocks = vec![
        vec![10.0, 8.0, 8.0, 4.0],
        vec![9.0, 7.0, 5.0, 3.0],
        vec![6.0, 8.0, 4.0, 2.0],
        vec![12.0, 6.0, 9.0, 3.0],
        vec![7.0, 7.0, 7.0, 1.0],
    ];
    let res_mix = friedman_test(&mixed_blocks, true).unwrap();
    let expected_ranks = [1.4, 2.1, 2.5, 4.0];
    for (g, e) in res_mix.avg_ranks.iter().zip(expected_ranks.iter()) {
        assert!((g - e).abs() < 1e-12, "got {g}, expected {e}");
    }
    let rank_sum: f64 = res_mix.avg_ranks.iter().sum();
    assert!((rank_sum - 10.0).abs() < 1e-12); // k*(k+1)/2 = 10
    let sum_t = 30.0_f64;
    let denom = 4.0 * 5.0 - sum_t / (5.0 * 3.0);
    let ss_r = expected_ranks.iter().map(|r| r * r).sum::<f64>() - 4.0 * 25.0 / 4.0;
    let expected_chi2 = (12.0 * 5.0 / denom) * ss_r;
    let expected_f = (4.0 * expected_chi2) / (5.0 * 3.0 - expected_chi2);
    assert!((res_mix.chi2_stat - expected_chi2).abs() < 1e-11);
    assert!((res_mix.iman_davenport_f - expected_f).abs() < 1e-11);
    assert!(res_mix.p_value_chi2 > 0.0 && res_mix.p_value_chi2 < 0.05);
    assert!(res_mix.p_value_f > 0.0 && res_mix.p_value_f < 0.05);
    let expected_cd4 = 2.569 * (4.0_f64 * 5.0 / (6.0 * 5.0)).sqrt();
    assert!((res_mix.nemenyi_cd_05 - expected_cd4).abs() < 1e-12);

    // 3. All-tied blocks return chi2 = 0, F = 0, p = 1.0.
    let all_tied = vec![vec![5.0, 5.0, 5.0], vec![2.0, 2.0, 2.0]];
    let res_tied = friedman_test(&all_tied, false).unwrap();
    assert_eq!(res_tied.chi2_stat, 0.0);
    assert_eq!(res_tied.iman_davenport_f, 0.0);
    assert_eq!(res_tied.p_value_chi2, 1.0);
    assert_eq!(res_tied.p_value_f, 1.0);

    // 4. Error handling.
    assert!(matches!(
        friedman_test(&[vec![1.0, 2.0]], false),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        friedman_test(&[vec![1.0], vec![2.0]], false),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        friedman_test(&[vec![1.0, 2.0], vec![1.0, 2.0, 3.0]], false),
        Err(SlimError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        friedman_test(&[vec![1.0, f64::NAN], vec![2.0, 3.0]], false),
        Err(SlimError::InvalidInput(_))
    ));
}
