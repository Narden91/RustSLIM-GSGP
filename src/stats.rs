//! Pure-Rust descriptive and inferential statistics for experiment and campaign analysis.
//!
//! Provides sample distribution summaries with exact Student-$t$ 95% confidence intervals,
//! two-sided Wilcoxon signed-rank tests (exact permutation DP for `n_nonzero <= 20` and
//! tie- and continuity-corrected normal approximation for `n_nonzero > 20`), rank-biserial
//! effect sizes, and step-down Holm-Bonferroni $p$-value adjustment.

use crate::types::{Result, SlimError};
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, SQRT_2};

/// Exact DP cutoff for the two-sided Wilcoxon signed-rank test (`2^20 = 1,048,576` states).
const WILCOXON_EXACT_MAX_N: usize = 20;

/// Descriptive and inferential summary statistics for a finite numeric sample.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampleSummary {
    /// Number of observations (`>= 1`).
    pub n: usize,
    /// Minimum observed value.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub min: f64,
    /// Sample median (type-7 linear interpolation).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub median: f64,
    /// Maximum observed value.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub max: f64,
    /// Arithmetic sample mean.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub mean: f64,
    /// Unbiased sample standard deviation (`ddof = 1`, or `NaN` when `n < 2`).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub std_sample: f64,
    /// Interquartile range (`Q3 - Q1` using type-7 linear interpolation).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub iqr: f64,
    /// Lower bound of the two-sided Student-$t$ 95% confidence interval (`NaN` when `n < 2`).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub ci95_low: f64,
    /// Upper bound of the two-sided Student-$t$ 95% confidence interval (`NaN` when `n < 2`).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub ci95_high: f64,
}

/// Result of a two-sided paired Wilcoxon signed-rank test comparing `a` minus `b`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WilcoxonResult {
    /// Total number of input pairs (`a.len() == b.len()`).
    pub n_pairs: usize,
    /// Number of non-zero paired differences (`a_i != b_i`).
    pub n_nonzero: usize,
    /// Two-sided Wilcoxon test statistic `min(W+, W-)`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub w_stat: f64,
    /// Two-sided $p$-value (exact DP for `n_nonzero <= 20`, continuity/tie-corrected normal otherwise).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub p_value: f64,
    /// Matched-pairs rank-biserial correlation `(W+ - W-) / (W+ + W-) in [-1, 1]`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub rank_biserial: f64,
    /// Median of paired differences `a_i - b_i` across all `n_pairs` observations.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub median_diff: f64,
}

/// Pairwise inferential comparison between two method groups on a single metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairwiseComparison {
    /// First group identifier (`a` in `a - b`).
    pub group_a: String,
    /// Second group identifier (`b` in `a - b`).
    pub group_b: String,
    /// Metric identifier being compared (for example, `"test_rmse"`).
    pub metric: String,
    /// Number of paired observations (`wilcoxon.n_pairs`).
    pub n_pairs: usize,
    /// Whether larger metric values are better.
    pub higher_is_better: bool,
    /// Unadjusted Wilcoxon signed-rank result.
    pub wilcoxon: WilcoxonResult,
    /// Holm-Bonferroni family-wise adjusted $p$-value.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub p_adjusted: f64,
    /// Whether `p_adjusted < 0.05`.
    pub significant_05: bool,
}

/// Grouped descriptive summary for a single method/group and metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupMetricSummary {
    /// Method or experiment group label.
    pub group: String,
    /// Metric identifier (for example, `"rmse"` or `"test_rmse"`).
    pub metric: String,
    /// Sample distribution summary across finite runs in this group.
    pub summary: SampleSummary,
}

/// Computes descriptive statistics and a two-sided Student-$t$ 95% CI for `values`.
///
/// Uses type-7 linear interpolation for quantiles (`median`, `iqr`), unbiased `ddof = 1`
/// sample standard deviation, and exact Student-$t$ critical values $t_{0.975,\, n-1}$.
/// When `values.len() < 2`, `std_sample`, `ci95_low`, and `ci95_high` are `f64::NAN`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `values` is empty or contains any non-finite (`NaN` or
/// `±Infinity`) entry.
pub fn summarize_sample(values: &[f64]) -> Result<SampleSummary> {
    if values.is_empty() {
        return Err(SlimError::InvalidInput(
            "cannot summarize an empty sample".into(),
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(SlimError::InvalidInput(
            "sample contains non-finite values".into(),
        ));
    }

    let n = values.len();
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);

    let min = sorted[0];
    let max = sorted[n - 1];
    let median = quantile_type7(&sorted, 0.5);
    let q1 = quantile_type7(&sorted, 0.25);
    let q3 = quantile_type7(&sorted, 0.75);
    let iqr = (q3 - q1).max(0.0);

    let (mean, std_sample) = mean_and_sample_std(values, min, max);
    let (ci95_low, ci95_high) = if n < 2 {
        (f64::NAN, f64::NAN)
    } else if std_sample == 0.0 {
        (mean, mean)
    } else {
        let t_crit = student_t_crit_975(n - 1);
        let half_width = t_crit * (std_sample / (n as f64).sqrt());
        (mean - half_width, mean + half_width)
    };

    Ok(SampleSummary {
        n,
        min,
        median,
        max,
        mean,
        std_sample,
        iqr,
        ci95_low,
        ci95_high,
    })
}

/// Performs a two-sided paired Wilcoxon signed-rank test on `a` minus `b`.
///
/// Zero differences (`a_i == b_i`) are excluded before ranking (`n_nonzero`), and ties in
/// `|a_i - b_i|` receive average ranks. For `n_nonzero == 0`, returns `w_stat = 0.0`,
/// `p_value = 1.0`, `rank_biserial = 0.0`, and `median_diff = 0.0`. For `1 <= n_nonzero <= 20`,
/// computes the exact two-sided permutation $p$-value via dynamic programming over integer
/// half-ranks (`2 * r_i`). For `n_nonzero > 20`, uses the tie- and continuity-corrected normal
/// approximation.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `a` or `b` is empty, if any element or paired
/// difference is non-finite, or [`SlimError::ShapeMismatch`] if `a.len() != b.len()`.
pub fn wilcoxon_signed_rank(a: &[f64], b: &[f64]) -> Result<WilcoxonResult> {
    if a.is_empty() || b.is_empty() {
        return Err(SlimError::InvalidInput(
            "wilcoxon_signed_rank requires non-empty input slices".into(),
        ));
    }
    if a.len() != b.len() {
        return Err(SlimError::ShapeMismatch {
            expected: format!("slice of length {}", a.len()),
            actual: format!("slice of length {}", b.len()),
        });
    }
    if a.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
        return Err(SlimError::InvalidInput(
            "wilcoxon_signed_rank inputs must contain only finite values".into(),
        ));
    }

    let n_pairs = a.len();
    let mut diffs = Vec::with_capacity(n_pairs);
    let mut nonzero: Vec<(f64, bool)> = Vec::with_capacity(n_pairs);

    for (&va, &vb) in a.iter().zip(b.iter()) {
        let d = va - vb;
        if !d.is_finite() {
            return Err(SlimError::InvalidInput(
                "paired difference overflowed finite f64 range".into(),
            ));
        }
        diffs.push(d);
        if d != 0.0 {
            nonzero.push((d.abs(), d > 0.0));
        }
    }

    diffs.sort_by(f64::total_cmp);
    let median_diff = quantile_type7(&diffs, 0.5);
    let n_nonzero = nonzero.len();

    if n_nonzero == 0 {
        return Ok(WilcoxonResult {
            n_pairs,
            n_nonzero: 0,
            w_stat: 0.0,
            p_value: 1.0,
            rank_biserial: 0.0,
            median_diff: 0.0,
        });
    }

    nonzero.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));

    // Scaled integer half-ranks (2 * r_i) are exact integers even in the presence of ties.
    let mut two_ranks = Vec::with_capacity(n_nonzero);
    let mut two_w_plus: usize = 0;
    let mut idx = 0;
    while idx < n_nonzero {
        let mag = nonzero[idx].0;
        let mut end = idx + 1;
        while end < n_nonzero && nonzero[end].0 == mag {
            end += 1;
        }
        let two_r = idx + 1 + end;
        for item in &nonzero[idx..end] {
            two_ranks.push(two_r);
            if item.1 {
                two_w_plus += two_r;
            }
        }
        idx = end;
    }

    let two_total = n_nonzero * (n_nonzero + 1);
    let two_w_minus = two_total - two_w_plus;
    let two_w_min = two_w_plus.min(two_w_minus);

    let w_plus = two_w_plus as f64 * 0.5;
    let w_minus = two_w_minus as f64 * 0.5;
    let w_stat = two_w_min as f64 * 0.5;
    let rank_biserial = ((w_plus - w_minus) / (w_plus + w_minus)).clamp(-1.0, 1.0);

    let p_value = if n_nonzero <= WILCOXON_EXACT_MAX_N {
        wilcoxon_exact_two_sided(&two_ranks, two_total, two_w_min, n_nonzero)
    } else {
        wilcoxon_asymptotic_two_sided(&two_ranks, two_total, w_plus)
    };

    Ok(WilcoxonResult {
        n_pairs,
        n_nonzero,
        w_stat,
        p_value,
        rank_biserial,
        median_diff,
    })
}

/// Applies step-down Holm-Bonferroni multiple-comparison adjustment to `p_values`.
///
/// Returned values are clamped to `[0.0, 1.0]`, respect monotonicity across sorted rank order,
/// and preserve the original slice ordering. Any `NaN` entry remains `NaN`.
#[must_use]
pub fn holm_bonferroni(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    if m == 0 {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..m).filter(|&i| !p_values[i].is_nan()).collect();
    order.sort_by(|&i, &j| p_values[i].total_cmp(&p_values[j]));

    let non_nan_count = order.len();
    let mut adjusted = vec![f64::NAN; m];
    let mut running_max = 0.0_f64;

    for (rank, &idx) in order.iter().enumerate() {
        let p = p_values[idx];
        let factor = (non_nan_count - rank) as f64;
        let raw = (p.clamp(0.0, 1.0) * factor).min(1.0);
        running_max = running_max.max(raw);
        adjusted[idx] = running_max;
    }

    adjusted
}

fn quantile_type7(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let h = (n - 1) as f64 * p;
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (h.ceil() as usize).min(n - 1);
    let frac = h - (lo as f64);
    if lo == hi || frac == 0.0 || sorted[lo] == sorted[hi] {
        sorted[lo]
    } else if frac == 1.0 {
        sorted[hi]
    } else {
        // Convex combination avoids `(sorted[hi] - sorted[lo])` overflow on opposite-sign extremes.
        ((1.0 - frac) * sorted[lo] + frac * sorted[hi]).clamp(sorted[lo], sorted[hi])
    }
}

fn mean_and_sample_std(values: &[f64], min: f64, max: f64) -> (f64, f64) {
    let n = values.len();
    let max_abs = min.abs().max(max.abs());
    if max_abs == 0.0 {
        return (0.0, if n < 2 { f64::NAN } else { 0.0 });
    }

    // Scale inputs by max_abs so Welford's sum-of-squares never overflows on huge finite values.
    let mut mean_scaled = 0.0_f64;
    let mut m2_scaled = 0.0_f64;
    for (i, &x) in values.iter().enumerate() {
        let xs = x / max_abs;
        let k = (i + 1) as f64;
        let delta = xs - mean_scaled;
        mean_scaled += delta / k;
        let delta2 = xs - mean_scaled;
        m2_scaled += delta * delta2;
    }

    let mean = mean_scaled * max_abs;
    let std_sample = if n < 2 {
        f64::NAN
    } else {
        let var_scaled = (m2_scaled.max(0.0)) / ((n - 1) as f64);
        var_scaled.sqrt() * max_abs
    };
    (mean, std_sample)
}

fn wilcoxon_exact_two_sided(
    two_ranks: &[usize],
    two_total: usize,
    two_w_min: usize,
    n_nonzero: usize,
) -> f64 {
    if 2 * two_w_min == two_total {
        return 1.0;
    }

    let mut dp = vec![0u64; two_total + 1];
    dp[0] = 1;
    let mut max_sum = 0usize;
    for &two_r in two_ranks {
        max_sum += two_r;
        for s in (two_r..=max_sum).rev() {
            dp[s] += dp[s - two_r];
        }
    }

    let tail_count: u64 = dp[..=two_w_min].iter().sum::<u64>() * 2;
    let total_outcomes = (1u64 << n_nonzero) as f64;
    (tail_count as f64 / total_outcomes).clamp(0.0, 1.0)
}

fn wilcoxon_asymptotic_two_sided(two_ranks: &[usize], two_total: usize, w_plus: f64) -> f64 {
    let mu = two_total as f64 * 0.25;
    // Var(W+) = 0.25 * sum(r_i^2) = (1/16) * sum((2*r_i)^2), algebraically identical to
    // n(n+1)(2n+1)/24 - sum(t_k^3 - t_k)/48 without catastrophic cancellation under heavy ties.
    let sum_two_r_sq: f64 = two_ranks
        .iter()
        .map(|&tr| {
            let f = tr as f64;
            f * f
        })
        .sum();
    let sigma = (sum_two_r_sq / 16.0).sqrt();
    if sigma == 0.0 || !sigma.is_finite() {
        return 1.0;
    }
    let diff = (w_plus - mu).abs();
    let z = (diff - 0.5).max(0.0) / sigma;
    erfc(z / SQRT_2).clamp(0.0, 1.0)
}

/// Complementary error function `erfc(x)` accurate across all real `x`.
fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x == 0.0 {
        return 1.0;
    }
    if x > 27.5 {
        return 0.0;
    }
    if x < 1.5 {
        // Positive-term power series for erf(x) avoids cancellation for small/moderate x.
        let x2 = x * x;
        let two_x2 = 2.0 * x2;
        let mut term = 1.0_f64;
        let mut sum = 1.0_f64;
        for k in 1..=100 {
            term *= two_x2 / ((2 * k + 1) as f64);
            sum += term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        let erf_x = (2.0 * x * (-x2).exp() * sum) / PI.sqrt();
        return (1.0 - erf_x).clamp(0.0, 1.0);
    }

    // Continued fraction G(x) = x + 0.5/(x + 1/(x + 1.5/(x + ...))) with strictly positive terms.
    let mut f = x;
    let mut c = f;
    let mut d = 0.0_f64;
    for k in 1..=200 {
        let a = 0.5 * (k as f64);
        d = 1.0 / (x + a * d);
        c = x + a / c;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    ((-x * x).exp() / (PI.sqrt() * f)).clamp(0.0, 1.0)
}

/// Exact two-sided Student-$t$ 97.5% quantile $t_{0.975,\, df}$ for all $df \ge 1$.
fn student_t_crit_975(df: usize) -> f64 {
    if df == 1 {
        return 1.0 / (0.025 * PI).tan();
    }
    if df == 2 {
        return (2.0 * 0.9025 / 0.0975_f64).sqrt();
    }
    if df > 100_000 {
        // 4-term Cornish-Fisher expansion around z_0.975 achieves < 1e-16 error for df > 1e5
        // while avoiding ln_gamma subtraction cancellation at extreme degrees of freedom.
        let z = 1.959_963_984_540_054_f64;
        let z2 = z * z;
        let z3 = z2 * z;
        let z5 = z3 * z2;
        let z7 = z5 * z2;
        let nu = df as f64;
        return z
            + (z3 + z) / (4.0 * nu)
            + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * nu * nu)
            + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * nu * nu * nu);
    }

    let nu = df as f64;
    let a = 0.5 * nu;
    let b = 0.5_f64;
    let ln_b = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);

    // Solve I_x(df/2, 1/2) = 0.05 for x = df / (df + t^2) via bracketed Newton-bisection.
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut x = nu / (nu + 4.0);

    for _ in 0..80 {
        let f = beta_inc_with_ln_beta(a, b, x, ln_b) - 0.05;
        if f.abs() <= 1e-15 {
            break;
        }
        if f < 0.0 {
            lo = x;
        } else {
            hi = x;
        }

        let df_dx = ((a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln() - ln_b).exp();
        let next = if df_dx > 0.0 && df_dx.is_finite() {
            let cand = x - f / df_dx;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        x = next;
        if (hi - lo) <= 1e-15 * x.max(1e-15) {
            break;
        }
    }

    (nu * (1.0 - x) / x).sqrt()
}

/// Lanczos log-gamma function `ln(Gamma(z))` for `z > 0`.
fn ln_gamma(z: f64) -> f64 {
    const LANCZOS_G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];

    if z < 0.5 {
        return PI.ln() - (PI * z).sin().ln() - ln_gamma(1.0 - z);
    }
    let z_m1 = z - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z_m1 + i as f64);
    }
    let t = z_m1 + LANCZOS_G + 0.5;
    0.5 * (2.0 * PI).ln() + (z_m1 + 0.5) * t.ln() - t + sum.ln()
}

fn beta_inc_with_ln_beta(a: f64, b: f64, x: f64, ln_b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (a * x.ln() + b * (1.0 - x).ln() - ln_b).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * beta_cf(a, b, x) / a
    } else {
        1.0 - bt * beta_cf(b, a, 1.0 - x) / b
    }
}

fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 300;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_IT {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;

        let aa = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }

    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erfc_matches_reference_values() {
        assert!((erfc(0.0) - 1.0).abs() < 1e-15);
        assert!((erfc(0.5) - 0.479_500_122_186_953_4).abs() < 1e-14);
        assert!((erfc(1.0) - 0.157_299_207_050_285_1).abs() < 1e-14);
        assert!((erfc(1.49) - 0.035_102_135_156_795_79).abs() < 1e-14);
        assert!((erfc(1.5) - 0.033_894_853_524_689_274).abs() < 1e-14);
        assert!((erfc(3.0) - 2.209_049_699_858_544e-5).abs() < 1e-16);
        assert!((erfc(-1.0) - (2.0 - erfc(1.0))).abs() < 1e-14);
        assert_eq!(erfc(30.0), 0.0);
    }

    #[test]
    fn student_t_critical_values_match_reference_table() {
        assert!((student_t_crit_975(1) - 12.706_204_736_174_707).abs() < 1e-12);
        assert!((student_t_crit_975(2) - 4.302_652_729_749_464).abs() < 1e-12);
        assert!((student_t_crit_975(4) - 2.776_445_105_197_798_7).abs() < 1e-12);
        assert!((student_t_crit_975(10) - 2.228_138_851_986_275_3).abs() < 1e-12);
        assert!((student_t_crit_975(30) - 2.042_272_456_301_237_3).abs() < 1e-12);
        assert!((student_t_crit_975(1_000_000) - 1.959_966_356_814_106_6).abs() < 1e-12);

        for df in [3_usize, 5, 10, 25, 100, 10_000] {
            let t = student_t_crit_975(df);
            let nu = df as f64;
            let a = 0.5 * nu;
            let b = 0.5;
            let ln_b = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
            let x = nu / (nu + t * t);
            let p_two_tail = beta_inc_with_ln_beta(a, b, x, ln_b);
            assert!(
                (p_two_tail - 0.05).abs() < 1e-13,
                "df={df} residual={}",
                (p_two_tail - 0.05).abs()
            );
        }
    }
}
