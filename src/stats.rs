//! Pure-Rust descriptive and inferential statistics for experiment and campaign analysis.
//!
//! Provides sample distribution summaries with exact Student-$t$ 95% confidence intervals,
//! two-sided Wilcoxon signed-rank tests (exact permutation DP for `n_nonzero <= 20` and
//! tie- and continuity-corrected normal approximation for `n_nonzero > 20`), rank-biserial
//! effect sizes, step-down Holm-Bonferroni $p$-value adjustment, and Friedman omnibus tests
//! with Iman-Davenport $F$ correction and Nemenyi $\alpha = 0.05$ critical differences.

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

/// Result of a Friedman omnibus rank test with Iman-Davenport $F$ correction and
/// Nemenyi $\alpha = 0.05$ critical difference across matched blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FriedmanResult {
    /// Number of matched blocks (`>= 2`).
    pub n_blocks: usize,
    /// Number of compared methods (`>= 2`).
    pub n_methods: usize,
    /// Tie-corrected Friedman $\chi^2_F$ statistic.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub chi2_stat: f64,
    /// Iman-Davenport $F_{ID}$ statistic (or `+Infinity` when $B(k - 1) - \chi^2_F \le 0$).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub iman_davenport_f: f64,
    /// Upper-tail $\chi^2_{k-1}$ $p$-value for [`Self::chi2_stat`].
    #[serde(with = "crate::fs_io::f64_serde")]
    pub p_value_chi2: f64,
    /// Upper-tail $F_{k-1,\,(k-1)(B-1)}$ $p$-value for [`Self::iman_davenport_f`].
    #[serde(with = "crate::fs_io::f64_serde")]
    pub p_value_f: f64,
    /// Mean within-block rank for each method (`1` = best, sums to `k * (k + 1) / 2`).
    pub avg_ranks: Vec<f64>,
    /// Nemenyi post-hoc critical difference at $\alpha = 0.05$.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub nemenyi_cd_05: f64,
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

fn for_each_rank_tie_group(
    row: &[f64],
    higher_is_better: bool,
    order: &mut Vec<usize>,
    mut visit: impl FnMut(&[usize], f64),
) {
    let n_methods = row.len();
    order.clear();
    order.extend(0..n_methods);
    order.sort_by(|&i, &j| {
        // All values are finite; partial_cmp treats -0.0 and +0.0 as equal.
        let ord = if higher_is_better {
            row[j].partial_cmp(&row[i])
        } else {
            row[i].partial_cmp(&row[j])
        };
        ord.unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut idx = 0;
    while idx < n_methods {
        let val = row[order[idx]];
        let mut end = idx + 1;
        while end < n_methods && row[order[end]] == val {
            end += 1;
        }
        let midrank = 0.5 * ((idx + 1 + end) as f64);
        visit(&order[idx..end], midrank);
        idx = end;
    }
}

/// Performs a tie-corrected Friedman omnibus rank test with Iman-Davenport $F$ correction and
/// Nemenyi $\alpha = 0.05$ post-hoc critical difference across matched blocks.
///
/// Each element of `blocks` represents one matched block (e.g., a dataset or `(dataset, split)`)
/// containing one finite observation per method. Within each block, methods receive midranks in
/// `[1, k]` where `1` is best (largest when `higher_is_better`, smallest otherwise).
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `blocks.len() < 2`, `blocks[0].len() < 2`, or any
/// entry is non-finite, and [`SlimError::ShapeMismatch`] if rows have unequal lengths.
pub fn friedman_test(blocks: &[Vec<f64>], higher_is_better: bool) -> Result<FriedmanResult> {
    let n_blocks = blocks.len();
    if n_blocks < 2 {
        return Err(SlimError::InvalidInput(
            "friedman_test requires at least 2 blocks".into(),
        ));
    }
    let n_methods = blocks[0].len();
    if n_methods < 2 {
        return Err(SlimError::InvalidInput(
            "friedman_test requires at least 2 methods".into(),
        ));
    }
    for (b, row) in blocks.iter().enumerate() {
        if row.len() != n_methods {
            return Err(SlimError::ShapeMismatch {
                expected: format!("{n_methods} methods in block {b}"),
                actual: format!("{} methods", row.len()),
            });
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(SlimError::InvalidInput(format!(
                "friedman_test block {b} contains non-finite values"
            )));
        }
    }

    let b_f = n_blocks as f64;
    let k_f = n_methods as f64;
    let mean_rank = 0.5 * (k_f + 1.0);
    let nemenyi_cd_05 = nemenyi_q_05(n_methods) * ((k_f * (k_f + 1.0)) / (6.0 * b_f)).sqrt();

    let mut rank_dev_sums = vec![0.0_f64; n_methods];
    let mut ss_tot = 0.0_f64;
    let mut any_untied = false;
    let mut all_blocks_equal = true;
    let mut order: Vec<usize> = Vec::with_capacity(n_methods);
    let mut first_ranks: Vec<f64> = vec![0.0_f64; n_methods];
    let mut curr_ranks: Vec<f64> = vec![0.0_f64; n_methods];

    for (b_idx, row) in blocks.iter().enumerate() {
        for_each_rank_tie_group(row, higher_is_better, &mut order, |group, midrank| {
            if group.len() < n_methods {
                any_untied = true;
            }
            let dev = midrank - mean_rank;
            // Accumulate centered rank deviations and within-block rank variance directly so
            // all-tied blocks contribute exact 0.0 with zero catastrophic cancellation.
            ss_tot += (group.len() as f64) * dev * dev;
            for &m_idx in group {
                rank_dev_sums[m_idx] += dev;
                curr_ranks[m_idx] = midrank;
            }
        });
        if b_idx == 0 {
            first_ranks.copy_from_slice(&curr_ranks);
        } else if all_blocks_equal && curr_ranks != first_ranks {
            all_blocks_equal = false;
        }
    }

    let avg_devs: Vec<f64> = rank_dev_sums.iter().map(|&s| s / b_f).collect();
    let avg_ranks: Vec<f64> = avg_devs.iter().map(|&d| mean_rank + d).collect();
    if !any_untied || ss_tot <= 0.0 {
        return Ok(FriedmanResult {
            n_blocks,
            n_methods,
            chi2_stat: 0.0,
            iman_davenport_f: 0.0,
            p_value_chi2: 1.0,
            p_value_f: 1.0,
            avg_ranks,
            nemenyi_cd_05,
        });
    }

    let ss_treat: f64 = rank_dev_sums.iter().map(|&s| s * s).sum::<f64>() / b_f;
    let df1 = k_f - 1.0;
    let df2 = df1 * (b_f - 1.0);
    let max_chi2 = b_f * df1;

    // Algebraically identical to tie-corrected Friedman chi^2_F = 12*B*sum((R_j - r_bar)^2) / denom
    // since ss_tot = B*(k-1)/12 * denom, while remaining strictly bounded in [0, B*(k-1)].
    let chi2_stat = if all_blocks_equal {
        max_chi2
    } else {
        (max_chi2 * (ss_treat / ss_tot)).clamp(0.0, max_chi2)
    };
    if chi2_stat <= 0.0 {
        return Ok(FriedmanResult {
            n_blocks,
            n_methods,
            chi2_stat: 0.0,
            iman_davenport_f: 0.0,
            p_value_chi2: 1.0,
            p_value_f: 1.0,
            avg_ranks,
            nemenyi_cd_05,
        });
    }

    let p_value_chi2 = gamma_q(0.5 * df1, 0.5 * chi2_stat).clamp(0.0, 1.0);

    // Exact ANOVA identity: F_ID = (B-1)*chi^2_F / (B*(k-1) - chi^2_F) = (B-1)*SS_treat / SS_err.
    // Recompute SS_err directly as non-negative squares whenever SS_tot - SS_treat could lose bits.
    let (iman_davenport_f, p_value_f) = if all_blocks_equal {
        (f64::INFINITY, 0.0)
    } else {
        let mut ss_err = ss_tot - ss_treat;
        if ss_err <= 0.25 * ss_tot {
            ss_err = 0.0;
            for row in blocks {
                for_each_rank_tie_group(row, higher_is_better, &mut order, |group, midrank| {
                    let dev = midrank - mean_rank;
                    for &m_idx in group {
                        let d = dev - avg_devs[m_idx];
                        ss_err += d * d;
                    }
                });
            }
        }
        if ss_err <= 0.0 {
            (f64::INFINITY, 0.0)
        } else {
            let f_id = ((b_f - 1.0) * ss_treat) / ss_err;
            if !f_id.is_finite() {
                (f64::INFINITY, 0.0)
            } else {
                let x = 1.0 / (1.0 + (df1 / df2) * f_id);
                let a = 0.5 * df2;
                let b = 0.5 * df1;
                let ln_b = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
                let p_f = beta_inc_with_ln_beta(a, b, x, ln_b).clamp(0.0, 1.0);
                (f_id, p_f)
            }
        }
    };

    Ok(FriedmanResult {
        n_blocks,
        n_methods,
        chi2_stat,
        iman_davenport_f,
        p_value_chi2,
        p_value_f,
        avg_ranks,
        nemenyi_cd_05,
    })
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
    const MAX_IT: usize = 2_000;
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

/// Upper-tail regularized incomplete gamma function $Q(a, x) = \Gamma(a, x) / \Gamma(a)$
/// for `a > 0` and `x >= 0`.
fn gamma_q(a: f64, x: f64) -> f64 {
    if a.is_nan() || a <= 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    if !x.is_finite() {
        return 0.0;
    }
    if x < a + 1.0 {
        (1.0 - gamma_p_series(a, x)).clamp(0.0, 1.0)
    } else {
        gamma_q_cf(a, x)
    }
}

fn gamma_p_series(a: f64, x: f64) -> f64 {
    const MAX_IT: usize = 20_000;
    const EPS: f64 = 1.0e-15;
    let log_pref = -x + a * x.ln() - ln_gamma(a);
    if log_pref < -745.0 {
        return 0.0;
    }
    let mut ap = a;
    let mut sum = 1.0 / a;
    let mut del = sum;
    for _ in 0..MAX_IT {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() <= sum.abs() * EPS {
            break;
        }
    }
    (sum * log_pref.exp()).clamp(0.0, 1.0)
}

fn gamma_q_cf(a: f64, x: f64) -> f64 {
    const MAX_IT: usize = 20_000;
    const EPS: f64 = 1.0e-15;
    const FPMIN: f64 = 1.0e-300;
    let log_pref = -x + a * x.ln() - ln_gamma(a);
    if log_pref < -745.0 {
        return 0.0;
    }
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = if b.abs() < FPMIN {
        1.0 / FPMIN
    } else {
        1.0 / b
    };
    let mut h = d;
    for i in 1..=MAX_IT {
        let i_f = i as f64;
        let an = -i_f * (i_f - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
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
    (log_pref.exp() * h).clamp(0.0, 1.0)
}

/// Demšar (2006) Table 5(a) Nemenyi critical value $q_{0.05, k} = q_{\text{tukey}}(0.05, k, \infty)/\sqrt{2}$
/// for `k = 2..=10`, extended with exact Studentized range quantiles for `k = 11..=20` and
/// monotonic Bonferroni probit $\Phi^{-1}(1 - 0.05 / (k(k-1)))$ for `k > 20`.
fn nemenyi_q_05(n_methods: usize) -> f64 {
    const TABLE_2_TO_20: [f64; 19] = [
        // Demšar (2006) Table 5(a), k = 2..=10 (already divided by sqrt(2))
        1.960, 2.343, 2.569, 2.728, 2.850, 2.949, 3.031, 3.102, 3.164,
        // Tabulated q_tukey(0.05, k, inf) / sqrt(2) for k = 11..=20
        3.218_654, 3.268_004, 3.312_739, 3.353_618, 3.391_230, 3.426_041, 3.458_425, 3.488_685,
        3.517_073, 3.543_799,
    ];
    if (2..=20).contains(&n_methods) {
        return TABLE_2_TO_20[n_methods - 2];
    }
    let k = n_methods as f64;
    let q_tail = 0.05 / (k * (k - 1.0));
    normal_quantile_upper_tail(q_tail).max(TABLE_2_TO_20[TABLE_2_TO_20.len() - 1])
}

/// Standard normal upper-tail quantile $\Phi^{-1}(1 - q_{\text{tail}})$ for `q_tail in (0, 0.5)`.
fn normal_quantile_upper_tail(q_tail: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.02425;

    let mut z = if q_tail < P_LOW {
        let q = (-2.0 * q_tail.ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else {
        let q = 0.5 - q_tail;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    };

    let target = 2.0 * q_tail;
    let two_over_sqrt_pi = 2.0 / PI.sqrt();
    for _ in 0..2 {
        let err = erfc(z / SQRT_2) - target;
        let deriv = -two_over_sqrt_pi * (-0.5 * z * z).exp() / SQRT_2;
        if deriv != 0.0 && deriv.is_finite() {
            z -= err / deriv;
        }
    }
    z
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

    #[test]
    fn friedman_test_rejects_invalid_inputs() {
        assert!(matches!(
            friedman_test(&[], false),
            Err(SlimError::InvalidInput(_))
        ));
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
            friedman_test(&[vec![1.0, f64::NAN], vec![1.0, 2.0]], false),
            Err(SlimError::InvalidInput(_))
        ));
        assert!(matches!(
            friedman_test(&[vec![1.0, 2.0], vec![f64::INFINITY, 2.0]], true),
            Err(SlimError::InvalidInput(_))
        ));
    }

    #[test]
    fn friedman_test_matches_untied_and_tied_reference_values() {
        // Untied B=6, k=4 (lower is better).
        let untied = vec![
            vec![0.10, 0.20, 0.30, 0.40],
            vec![0.15, 0.12, 0.35, 0.25],
            vec![0.08, 0.18, 0.22, 0.45],
            vec![0.20, 0.25, 0.19, 0.30],
            vec![0.11, 0.16, 0.28, 0.32],
            vec![0.09, 0.14, 0.21, 0.38],
        ];
        let res = friedman_test(&untied, false).unwrap();
        assert_eq!(res.n_blocks, 6);
        assert_eq!(res.n_methods, 4);
        assert!((res.avg_ranks[0] - 8.0 / 6.0).abs() < 1e-12);
        assert!((res.avg_ranks[1] - 2.0).abs() < 1e-12);
        assert!((res.avg_ranks[2] - 17.0 / 6.0).abs() < 1e-12);
        assert!((res.avg_ranks[3] - 23.0 / 6.0).abs() < 1e-12);
        assert!((res.chi2_stat - 12.6).abs() < 1e-10);
        assert!((res.p_value_chi2 - 5.586_546_097_302_377e-3).abs() < 1e-10);
        assert!((res.iman_davenport_f - (35.0 / 3.0)).abs() < 1e-10);
        assert!((res.p_value_f - 3.329_088_783_463_473e-4).abs() < 1e-10);
        let expected_cd_untied = 2.569 * (20.0_f64 / 36.0).sqrt();
        assert!((res.nemenyi_cd_05 - expected_cd_untied).abs() < 1e-12);

        // Tied B=5, k=4 (higher is better).
        let tied = vec![
            vec![0.90, 0.90, 0.80, 0.70],
            vec![0.85, 0.75, 0.75, 0.75],
            vec![0.95, 0.85, 0.80, 0.80],
            vec![0.88, 0.88, 0.88, 0.60],
            vec![0.92, 0.81, 0.79, 0.72],
        ];
        let res_t = friedman_test(&tied, true).unwrap();
        assert_eq!(res_t.n_blocks, 5);
        assert_eq!(res_t.n_methods, 4);
        assert!((res_t.avg_ranks[0] - 1.3).abs() < 1e-12);
        assert!((res_t.avg_ranks[1] - 2.1).abs() < 1e-12);
        assert!((res_t.avg_ranks[2] - 2.9).abs() < 1e-12);
        assert!((res_t.avg_ranks[3] - 3.7).abs() < 1e-12);
        assert!((res_t.chi2_stat - 12.0).abs() < 1e-10);
        assert!((res_t.p_value_chi2 - 7.383_160_505_359_8e-3).abs() < 1e-10);
        assert!((res_t.iman_davenport_f - 16.0).abs() < 1e-10);
        assert!((res_t.p_value_f - 1.708_255_310_810_37e-4).abs() < 1e-10);
        let expected_cd_tied = 2.569 * (20.0_f64 / 30.0).sqrt();
        assert!((res_t.nemenyi_cd_05 - expected_cd_tied).abs() < 1e-12);
    }

    #[test]
    fn friedman_test_handles_all_tied_and_consistent_ordering_and_json_roundtrip() {
        // All tied (including -0.0 vs +0.0).
        let all_tied = vec![
            vec![-0.0, 0.0, 0.0, 0.0],
            vec![3.5, 3.5, 3.5, 3.5],
            vec![-2.0, -2.0, -2.0, -2.0],
        ];
        let res_tied = friedman_test(&all_tied, false).unwrap();
        assert_eq!(res_tied.chi2_stat, 0.0);
        assert_eq!(res_tied.iman_davenport_f, 0.0);
        assert_eq!(res_tied.p_value_chi2, 1.0);
        assert_eq!(res_tied.p_value_f, 1.0);
        assert_eq!(res_tied.avg_ranks, vec![2.5, 2.5, 2.5, 2.5]);

        // Consistent strict ordering across all blocks -> F_ID = +inf, p_value_f = 0.0.
        let consistent = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
            vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
        ];
        let res_cons = friedman_test(&consistent, false).unwrap();
        assert!((res_cons.chi2_stat - 30.0).abs() < 1e-12);
        assert_eq!(res_cons.iman_davenport_f, f64::INFINITY);
        assert_eq!(res_cons.p_value_f, 0.0);

        // JSON round-trip preserves +Infinity via f64_serde (never serializes as null).
        let json = serde_json::to_string(&res_cons).unwrap();
        assert!(
            !json.contains("null"),
            "Infinity must not serialize as null: {json}"
        );
        assert!(json.contains("\"Infinity\""));
        let decoded: FriedmanResult = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, res_cons);

        // Consistent partially-tied ordering across all blocks -> chi2 = B*(k-1), F_ID = +inf.
        let partial_cons = vec![
            vec![1.0, 1.0, 2.0],
            vec![2.0, 2.0, 5.0],
            vec![0.0, 0.0, 1.0],
        ];
        let res_pcons = friedman_test(&partial_cons, false).unwrap();
        assert!((res_pcons.chi2_stat - 6.0).abs() < 1e-12);
        assert_eq!(res_pcons.iman_davenport_f, f64::INFINITY);
        assert_eq!(res_pcons.p_value_f, 0.0);
    }

    #[test]
    fn friedman_rank_sum_invariant_and_nemenyi_cd_monotonicity() {
        let mut prev_cd = 0.0_f64;
        for k in 2..=25 {
            let mut blocks = Vec::with_capacity(10);
            for b in 0..10 {
                let row: Vec<f64> = (0..k)
                    .map(|j| {
                        // Mix ties and varying positions across blocks.
                        if b % 3 == 0 && j < 2 {
                            1.0
                        } else {
                            ((j + b) % k) as f64
                        }
                    })
                    .collect();
                blocks.push(row);
            }
            for higher_is_better in [false, true] {
                let res = friedman_test(&blocks, higher_is_better).unwrap();
                let rank_sum: f64 = res.avg_ranks.iter().sum();
                let expected_sum = (k * (k + 1)) as f64 * 0.5;
                assert!(
                    (rank_sum - expected_sum).abs() < 1e-11,
                    "k={k} sum={rank_sum} expected={expected_sum}"
                );
                assert!(res.p_value_chi2.is_finite() && (0.0..=1.0).contains(&res.p_value_chi2));
                assert!(res.p_value_f.is_finite() && (0.0..=1.0).contains(&res.p_value_f));
                if !higher_is_better {
                    assert!(
                        res.nemenyi_cd_05 > prev_cd,
                        "k={k} cd={} <= prev={prev_cd}",
                        res.nemenyi_cd_05
                    );
                    prev_cd = res.nemenyi_cd_05;
                }
            }
        }

        // Verify upper-tail normal quantile helper against erfc for both Acklam branches.
        for q_tail in [0.025, 0.03, 0.001, 1e-5, 1e-8] {
            let z = normal_quantile_upper_tail(q_tail);
            let actual_two_tail = erfc(z / SQRT_2);
            assert!(
                (actual_two_tail - 2.0 * q_tail).abs() < 1e-14,
                "q_tail={q_tail} z={z} diff={}",
                (actual_two_tail - 2.0 * q_tail).abs()
            );
        }
    }

    #[test]
    fn gamma_q_matches_reference_across_small_medium_large_df() {
        let cases: &[(f64, f64, f64)] = &[
            (1.0, 0.5, 4.795_001_221_869_534e-1),
            (1.0, 1.0, 3.173_105_078_629_112e-1),
            (1.0, 1.5, 2.206_713_619_198_432e-1),
            (1.0, 3.0, 8.326_451_666_355_043e-2),
            (2.0, 1.0, 6.065_306_597_126_334e-1),
            (2.0, 2.0, 3.678_794_411_714_424e-1),
            (2.0, 3.0, 2.231_301_601_484_298e-1),
            (2.0, 6.0, 4.978_706_836_786_395e-2),
            (5.0, 2.5, 7.764_950_711_233_227e-1),
            (5.0, 5.0, 4.158_801_869_955_079e-1),
            (5.0, 7.5, 1.860_298_336_028_67e-1),
            (5.0, 15.0, 1.036_233_791_578_643e-2),
            (20.0, 10.0, 9.681_719_426_937_951e-1),
            (20.0, 20.0, 4.579_297_144_718_523e-1),
            (20.0, 30.0, 6.985_366_069_940_986e-2),
            (20.0, 60.0, 7.121_750_862_815_593e-6),
            (100.0, 50.0, 9.999_930_466_947_524e-1),
            (100.0, 100.0, 4.811_916_845_279_567e-1),
            (100.0, 150.0, 9.039_320_423_540_184e-4),
            (100.0, 300.0, 7.412_100_857_323_018e-22),
            (500.0, 250.0, 1.0),
            (500.0, 500.0, 4.915_893_730_310_09e-1),
            (500.0, 750.0, 2.684_721_828_497_316e-12),
            (500.0, 1500.0, 1.708_213_829_539_429e-100),
        ];
        for &(df, x, expected) in cases {
            let actual = gamma_q(0.5 * df, 0.5 * x);
            let tol = 1e-12_f64.max(expected * 1e-11);
            assert!(
                (actual - expected).abs() <= tol,
                "df={df} x={x} actual={actual:e} expected={expected:e} diff={:e}",
                (actual - expected).abs()
            );
        }
        assert_eq!(gamma_q(1.5, 0.0), 1.0);
        assert_eq!(gamma_q(1.5, f64::INFINITY), 0.0);
        assert!(gamma_q(1.5, f64::NAN).is_nan());
        assert!(gamma_q(f64::NAN, 1.0).is_nan());
        assert!(gamma_q(0.0, 1.0).is_nan());
    }
}
