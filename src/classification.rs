//! Binary classification and regression metrics, train-only preprocessing, deterministic
//! splits, SHA-256 hashing, run validity checks, and raw feature occurrence counters.

use crate::algorithms::gp::GpIndividual;
use crate::algorithms::slim::{SlimBlock, SlimIndividual};
use crate::fitness::{mae, mae_int, mse, r2_score, rmse};
use crate::fs_io::{load_json, save_json_atomic};
use crate::functions::sigmoid;
use crate::tree::ExprNode;
use crate::types::{Matrix, Result, SlimError};
use crate::utils::{check_matching_samples, std_dev};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

// ---------------------------------------------------------------------------
// 1. Pure-Rust FIPS 180-4 SHA-256 & Deterministic Seed Derivation
// ---------------------------------------------------------------------------

pub use crate::hash::{derive_model_seed_31bit, sha256_bytes, sha256_hex};

// ---------------------------------------------------------------------------
// 2. Binary Classification Metrics & Diagnostics
// ---------------------------------------------------------------------------

/// Validates binary labels in `{0.0, 1.0}`, returning `(n_neg, n_pos)`.
fn validate_binary_targets(
    name: &str,
    y_true: &[f64],
    require_both_classes: bool,
) -> Result<(usize, usize)> {
    if y_true.is_empty() {
        return Err(SlimError::InvalidInput(format!("{name} must be non-empty")));
    }
    let mut n_neg = 0usize;
    let mut n_pos = 0usize;
    for (idx, &v) in y_true.iter().enumerate() {
        if v == 0.0 {
            n_neg += 1;
        } else if v == 1.0 {
            n_pos += 1;
        } else {
            return Err(SlimError::InvalidInput(format!(
                "{name} must contain only binary labels {{0, 1}}, found {v} at index {idx}"
            )));
        }
    }
    if require_both_classes && (n_neg == 0 || n_pos == 0) {
        return Err(SlimError::InvalidInput(format!(
            "{name} must contain both classes 0 and 1 (got n_neg={n_neg}, n_pos={n_pos})"
        )));
    }
    Ok((n_neg, n_pos))
}

fn validate_scores_layout(
    y_true: &[f64],
    scores: &[f64],
    require_both_classes: bool,
) -> Result<(usize, usize)> {
    if y_true.len() != scores.len() {
        return Err(SlimError::InvalidInput(format!(
            "length mismatch: y_true has {} elements, scores has {} elements",
            y_true.len(),
            scores.len()
        )));
    }
    validate_binary_targets("y_true", y_true, require_both_classes)
}

fn validate_scores_match(
    y_true: &[f64],
    scores: &[f64],
    require_both_classes: bool,
) -> Result<(usize, usize)> {
    let counts = validate_scores_layout(y_true, scores, require_both_classes)?;
    if let Some((idx, &s)) = scores.iter().enumerate().find(|(_, s)| !s.is_finite()) {
        return Err(SlimError::InvalidInput(format!(
            "scores must contain only finite numbers, found {s} at index {idx}"
        )));
    }
    Ok(counts)
}

fn validate_sigma(sigma: f64) -> Result<()> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(SlimError::InvalidInput(format!(
            "sigma must be finite and strictly positive, got {sigma}"
        )));
    }
    Ok(())
}

fn validate_threshold(threshold: f64) -> Result<()> {
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(SlimError::InvalidInput(format!(
            "threshold must be finite and in [0.0, 1.0], got {threshold}"
        )));
    }
    Ok(())
}

/// Binary confusion matrix with positive class `1` and negative class `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfusionMatrix {
    /// True positives (`y_true == 1` and `y_pred == 1`).
    pub tp: usize,
    /// True negatives (`y_true == 0` and `y_pred == 0`).
    pub tn: usize,
    /// False positives (`y_true == 0` and `y_pred == 1`).
    pub fp: usize,
    /// False negatives (`y_true == 1` and `y_pred == 0`).
    pub fn_: usize,
}

impl ConfusionMatrix {
    /// Returns the total number of evaluated instances (`tp + tn + fp + fn_`).
    #[inline]
    #[must_use]
    pub const fn total(&self) -> usize {
        self.tp
            .saturating_add(self.tn)
            .saturating_add(self.fp)
            .saturating_add(self.fn_)
    }

    /// Returns positive-class recall / sensitivity (`tp / (tp + fn_)`), or `0.0` if undefined.
    #[inline]
    #[must_use]
    pub fn sensitivity(&self) -> f64 {
        let denom = self.tp as f64 + self.fn_ as f64;
        if denom == 0.0 {
            0.0
        } else {
            self.tp as f64 / denom
        }
    }

    /// Returns negative-class recall / specificity (`tn / (tn + fp)`), or `0.0` if undefined.
    #[inline]
    #[must_use]
    pub fn specificity(&self) -> f64 {
        let denom = self.tn as f64 + self.fp as f64;
        if denom == 0.0 {
            0.0
        } else {
            self.tn as f64 / denom
        }
    }

    /// Returns positive predictive value / precision (`tp / (tp + fp)`), or `0.0` if undefined.
    #[inline]
    #[must_use]
    pub fn precision(&self) -> f64 {
        let denom = self.tp as f64 + self.fp as f64;
        if denom == 0.0 {
            0.0
        } else {
            self.tp as f64 / denom
        }
    }

    /// Returns overall classification accuracy (`(tp + tn) / total`), or `0.0` if empty.
    #[inline]
    #[must_use]
    pub fn accuracy(&self) -> f64 {
        let total = self.total() as f64;
        if total == 0.0 {
            0.0
        } else {
            (self.tp as f64 + self.tn as f64) / total
        }
    }

    /// Returns balanced accuracy (`0.5 * (sensitivity + specificity)`).
    #[inline]
    #[must_use]
    pub fn balanced_accuracy(&self) -> f64 {
        0.5 * (self.sensitivity() + self.specificity())
    }

    /// Returns positive-class F1 score (`2 * tp / (2 * tp + fp + fn_)`), or `0.0` if undefined.
    #[inline]
    #[must_use]
    pub fn f1(&self) -> f64 {
        let tp = self.tp as f64;
        let denom = 2.0 * tp + self.fp as f64 + self.fn_ as f64;
        if denom == 0.0 {
            0.0
        } else {
            (2.0 * tp) / denom
        }
    }

    /// Returns unweighted macro-averaged F1 across class `1` and class `0`.
    #[inline]
    #[must_use]
    pub fn macro_f1(&self) -> f64 {
        let tn = self.tn as f64;
        let denom_neg = 2.0 * tn + self.fn_ as f64 + self.fp as f64;
        let f1_neg = if denom_neg == 0.0 {
            0.0
        } else {
            (2.0 * tn) / denom_neg
        };
        0.5 * (self.f1() + f1_neg)
    }

    /// Returns the Matthews correlation coefficient in `[-1.0, 1.0]`, or `0.0` when degenerate.
    #[inline]
    #[must_use]
    pub fn mcc(&self) -> f64 {
        let tp = self.tp as f64;
        let tn = self.tn as f64;
        let fp = self.fp as f64;
        let fn_ = self.fn_ as f64;

        let d1 = tp + fp;
        let d2 = tp + fn_;
        let d3 = tn + fp;
        let d4 = tn + fn_;
        if d1 == 0.0 || d2 == 0.0 || d3 == 0.0 || d4 == 0.0 {
            return 0.0;
        }
        let denom = (d1 * d2).sqrt() * (d3 * d4).sqrt();
        if denom == 0.0 {
            0.0
        } else {
            ((tp * tn - fp * fn_) / denom).clamp(-1.0, 1.0)
        }
    }
}

/// Converts raw real-valued scores to binary predictions using strict `score > 0.0` thresholding.
///
/// Exact `0.0` (and `-0.0`) maps to `0u8`, matching `P(x) > 0`.
#[must_use]
pub fn predict_binary_from_scores(scores: &[f64]) -> Vec<u8> {
    scores.iter().map(|&s| u8::from(s > 0.0)).collect()
}

/// Converts raw real-valued scores to binary predictions using strict
/// `sigmoid(sigma * score) > threshold` thresholding.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `sigma` is non-finite or `<= 0.0`, or if
/// `threshold` is non-finite or outside `[0.0, 1.0]`.
pub fn predict_binary_from_scores_at_threshold(
    scores: &[f64],
    sigma: f64,
    threshold: f64,
) -> Result<Vec<u8>> {
    validate_sigma(sigma)?;
    validate_threshold(threshold)?;
    Ok(scores
        .iter()
        .map(|&s| u8::from(sigmoid(sigma * s) > threshold))
        .collect())
}

/// Computes the exact ROC AUC using Mann-Whitney U / midrank tie handling.
///
/// Matches `sklearn.metrics.roc_auc_score` to within `1e-12`, including exact tie groups
/// and `-0.0`/`+0.0` equivalence.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] on length mismatch, empty inputs, non-finite scores,
/// non-binary labels outside `{0.0, 1.0}`, or single-class `y_true`.
pub fn roc_auc_score(y_true: &[f64], scores: &[f64]) -> Result<f64> {
    let (n_neg, n_pos) = validate_scores_match(y_true, scores, true)?;

    let mut pairs: Vec<(f64, bool)> = scores
        .iter()
        .zip(y_true.iter())
        .map(|(&s, &y)| (s, y == 1.0))
        .collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    // Exact 2 * U accumulation in u128 eliminates floating-point cancellation for large n.
    let mut two_u: u128 = 0;
    let mut cum_neg: u128 = 0;
    let mut idx = 0usize;
    while idx < pairs.len() {
        let group_score = pairs[idx].0;
        let mut group_pos: u128 = 0;
        let mut group_neg: u128 = 0;
        while idx < pairs.len() && pairs[idx].0 == group_score {
            if pairs[idx].1 {
                group_pos += 1;
            } else {
                group_neg += 1;
            }
            idx += 1;
        }
        two_u += 2 * group_pos * cum_neg + group_pos * group_neg;
        cum_neg += group_neg;
    }

    let denom = 2.0 * (n_pos as f64) * (n_neg as f64);
    Ok((two_u as f64) / denom)
}

/// Computes exact average precision (`sum_k (R_k - R_{k-1}) * P_k`) over descending unique scores.
///
/// Ties are grouped at their shared threshold before computing precision and recall, matching
/// `sklearn.metrics.average_precision_score` to within `1e-12`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] on length mismatch, empty inputs, non-finite scores,
/// non-binary labels outside `{0.0, 1.0}`, or single-class `y_true`.
pub fn average_precision_score(y_true: &[f64], scores: &[f64]) -> Result<f64> {
    let (_, n_pos) = validate_scores_match(y_true, scores, true)?;

    let mut pairs: Vec<(f64, bool)> = scores
        .iter()
        .zip(y_true.iter())
        .map(|(&s, &y)| (s, y == 1.0))
        .collect();
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let mut cum_tp = 0usize;
    let mut cum_total = 0usize;
    let mut ap_numer = 0.0_f64;
    let mut idx = 0usize;
    while idx < pairs.len() {
        let group_score = pairs[idx].0;
        let mut group_pos = 0usize;
        let mut group_count = 0usize;
        while idx < pairs.len() && pairs[idx].0 == group_score {
            if pairs[idx].1 {
                group_pos += 1;
            }
            group_count += 1;
            idx += 1;
        }
        cum_tp += group_pos;
        cum_total += group_count;
        if group_pos > 0 {
            let precision = (cum_tp as f64) / (cum_total as f64);
            ap_numer += (group_pos as f64) * precision;
        }
    }

    Ok(ap_numer / (n_pos as f64))
}

/// Computes ordinary sigmoid RMSE `sqrt(mean((sigmoid(sigma * s_i) - y_i)^2))`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `sigma` is non-finite or `<= 0.0`, inputs are empty
/// or mismatched in length, `y_true` contains values outside `{0.0, 1.0}`, or `raw_scores`
/// contains non-finite values.
pub fn ordinary_sigmoid_rmse_scores(y_true: &[f64], raw_scores: &[f64], sigma: f64) -> Result<f64> {
    brier_score_scores(y_true, raw_scores, sigma).map(f64::sqrt)
}

/// Computes class-balanced sigmoid RMSE `sqrt(0.5 * (MSE_1 + MSE_0))` at scale `sigma`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `sigma` is non-finite or `<= 0.0`, inputs are empty
/// or mismatched in length, `y_true` contains values outside `{0.0, 1.0}`, `y_true` lacks either
/// class, or `raw_scores` contains non-finite values.
pub fn balanced_sigmoid_rmse_scores(y_true: &[f64], raw_scores: &[f64], sigma: f64) -> Result<f64> {
    validate_sigma(sigma)?;
    let (n_neg, n_pos) = validate_scores_match(y_true, raw_scores, true)?;

    let mut sum_sq_neg = 0.0_f64;
    let mut sum_sq_pos = 0.0_f64;
    for (&y, &s) in y_true.iter().zip(raw_scores.iter()) {
        let p = sigmoid(sigma * s);
        if y == 1.0 {
            let d = p - 1.0;
            sum_sq_pos += d * d;
        } else {
            sum_sq_neg += p * p;
        }
    }
    let mse_neg = sum_sq_neg / (n_neg as f64);
    let mse_pos = sum_sq_pos / (n_pos as f64);
    Ok((0.5 * (mse_pos + mse_neg)).sqrt())
}

/// Computes mean binary cross-entropy (log-loss) at scale `sigma` using numerically stable
/// `softplus` branching without `0.0 * Inf` `NaN` artifacts.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `sigma` is non-finite or `<= 0.0`, inputs are empty
/// or mismatched in length, `y_true` contains values outside `{0.0, 1.0}`, or `raw_scores`
/// contains non-finite values.
pub fn log_loss_scores(y_true: &[f64], raw_scores: &[f64], sigma: f64) -> Result<f64> {
    validate_sigma(sigma)?;
    let _ = validate_scores_match(y_true, raw_scores, false)?;

    let mut total = 0.0_f64;
    for (&y, &s) in y_true.iter().zip(raw_scores.iter()) {
        let z = sigma * s;
        total += if y == 1.0 {
            crate::fitness::softplus_stable(-z)
        } else {
            crate::fitness::softplus_stable(z)
        };
    }
    let n = y_true.len() as f64;
    if total.is_finite() {
        return Ok(total / n);
    }
    let mut mean = 0.0_f64;
    for (&y, &s) in y_true.iter().zip(raw_scores.iter()) {
        let z = sigma * s;
        let term = if y == 1.0 {
            crate::fitness::softplus_stable(-z)
        } else {
            crate::fitness::softplus_stable(z)
        };
        mean += term / n;
    }
    Ok(mean)
}

/// Computes mean Brier score `mean((sigmoid(sigma * s_i) - y_i)^2)` at scale `sigma`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `sigma` is non-finite or `<= 0.0`, inputs are empty
/// or mismatched in length, `y_true` contains values outside `{0.0, 1.0}`, or `raw_scores`
/// contains non-finite values.
pub fn brier_score_scores(y_true: &[f64], raw_scores: &[f64], sigma: f64) -> Result<f64> {
    validate_sigma(sigma)?;
    let _ = validate_scores_match(y_true, raw_scores, false)?;

    let mut sum_sq = 0.0_f64;
    for (&y, &s) in y_true.iter().zip(raw_scores.iter()) {
        let p = sigmoid(sigma * s);
        let d = p - y;
        sum_sq += d * d;
    }
    Ok(sum_sq / (y_true.len() as f64))
}

/// Finds the deterministic probability threshold in `[0.0, 1.0]` maximizing Youden's
/// `J = TPR - FPR` under strict `sigmoid(sigma * score) > threshold` classification.
///
/// Evaluates every distinct probability plateau `[p_k, p_{k+1})` using its maximum-margin
/// midpoint (or `0.5` on trivial `J == 0` constant-prediction plateaus containing `0.5`),
/// breaking ties by closest distance to `0.5` and then by the smaller threshold. Callers must
/// pass only training or validation data (never test data) to avoid threshold-selection leakage.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `sigma` is non-finite or `<= 0.0`, inputs are empty
/// or mismatched in length, `raw_scores` contains non-finite values, or `y_true` does not
/// contain both binary classes `{0.0, 1.0}`.
pub fn optimal_threshold_youden(y_true: &[f64], raw_scores: &[f64], sigma: f64) -> Result<f64> {
    validate_sigma(sigma)?;
    let (n_neg, n_pos) = validate_scores_match(y_true, raw_scores, true)?;

    let mut pairs: Vec<(f64, bool)> = raw_scores
        .iter()
        .zip(y_true.iter())
        .map(|(&s, &y)| (sigmoid(sigma * s), y == 1.0))
        .collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut best_j_num = i128::MIN;
    let mut best_t = 0.5_f64;

    let mut consider = |tp: usize, fp: usize, t: f64| {
        let j_num = (tp as i128) * (n_neg as i128) - (fp as i128) * (n_pos as i128);
        let dist = (t - 0.5).abs();
        let best_dist = (best_t - 0.5).abs();
        let better = if j_num != best_j_num {
            j_num > best_j_num
        } else {
            match dist.total_cmp(&best_dist) {
                std::cmp::Ordering::Less => true,
                std::cmp::Ordering::Greater => false,
                std::cmp::Ordering::Equal => t.total_cmp(&best_t) == std::cmp::Ordering::Less,
            }
        };
        if better {
            best_j_num = j_num;
            best_t = t;
        }
    };

    // Plateau [0.0, p_0): every threshold predicts all positive (J = 0).
    let first_p = pairs[0].0;
    if first_p > 0.0 {
        let cand = if 0.5 < first_p {
            0.5
        } else {
            let mid = 0.5 * first_p;
            if mid < first_p {
                mid
            } else {
                0.0
            }
        };
        consider(n_pos, n_neg, cand);
    }

    let mut remaining_tp = n_pos;
    let mut remaining_fp = n_neg;
    let mut idx = 0usize;
    while idx < pairs.len() {
        let group_p = pairs[idx].0;
        while idx < pairs.len() && pairs[idx].0 == group_p {
            if pairs[idx].1 {
                remaining_tp -= 1;
            } else {
                remaining_fp -= 1;
            }
            idx += 1;
        }
        if idx < pairs.len() {
            // Interior plateau [group_p, next_p): midpoint centers the decision margin while
            // strictly preserving `sigmoid(sigma * s) > cand` for all samples >= next_p.
            let next_p = pairs[idx].0;
            let mid = 0.5 * (group_p + next_p);
            let cand = if mid < next_p { mid } else { group_p };
            consider(remaining_tp, remaining_fp, cand);
        } else {
            // Top plateau [last_p, 1.0]: every threshold predicts all negative (J = 0).
            let cand = if group_p <= 0.5 { 0.5 } else { group_p };
            consider(remaining_tp, remaining_fp, cand);
        }
    }

    Ok(best_t)
}

/// Full suite of thresholded, ranking, and sigmoid-loss binary classification metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BinaryMetrics {
    /// Balanced accuracy: `0.5 * (sensitivity + specificity)`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub balanced_accuracy: f64,
    /// Overall accuracy: `(tp + tn) / total`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub accuracy: f64,
    /// Area under the ROC curve.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub roc_auc: f64,
    /// Average precision (step-function PR-AUC).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub average_precision: f64,
    /// Positive-class F1 score.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub f1: f64,
    /// Macro-averaged F1 across both classes.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub macro_f1: f64,
    /// Matthews correlation coefficient.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub mcc: f64,
    /// Positive-class recall (true positive rate).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub sensitivity: f64,
    /// Negative-class recall (true negative rate).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub specificity: f64,
    /// Positive predictive value (`tp / (tp + fp)`).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub precision: f64,
    /// Confusion matrix under strict `score > 0.0` thresholding (or `prob > threshold` when custom).
    pub confusion: ConfusionMatrix,
    /// Ordinary sigmoid RMSE evaluated at scale `sigma`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub ordinary_rmse: f64,
    /// Class-balanced sigmoid RMSE evaluated at scale `sigma`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub balanced_rmse: f64,
    /// Mean binary cross-entropy (log-loss) evaluated at scale `sigma`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub log_loss: f64,
    /// Mean Brier score evaluated at scale `sigma`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub brier_score: f64,
}

/// Returns `true` when all predictions fall in one class. Zero sensitivity alone does not
/// imply this: a model can miss every positive while still predicting both labels.
fn predicts_one_class(c: &ConfusionMatrix) -> bool {
    c.tp + c.fp == 0 || c.tn + c.fn_ == 0
}

/// Diagnostic indicators accompanying [`BinaryMetrics`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClassificationDiagnostics {
    /// `true` when every predicted label is the same class (`tp + fp == 0 || tn + fn_ == 0`).
    pub single_class: bool,
    /// Fraction of instances whose scaled score saturates the sigmoid (`|sigma * score| > 10.0`).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub sigmoid_saturation_share: f64,
}

#[derive(Debug, Clone, Copy)]
enum DecisionRule {
    ZeroScore,
    Prob { sigma: f64, threshold: f64 },
}

impl DecisionRule {
    #[inline]
    fn predicts_positive(self, score: f64) -> bool {
        match self {
            Self::ZeroScore => score > 0.0,
            Self::Prob { sigma, threshold } => sigmoid(sigma * score) > threshold,
        }
    }

    fn check_into(self, failures: &mut Vec<String>) -> bool {
        match self {
            Self::ZeroScore => true,
            Self::Prob { sigma, threshold } => {
                let prev = failures.len();
                if let Err(err) = validate_sigma(sigma) {
                    failures.push(err.to_string());
                }
                if let Err(err) = validate_threshold(threshold) {
                    failures.push(err.to_string());
                }
                failures.len() == prev
            }
        }
    }
}

impl std::fmt::Display for DecisionRule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::ZeroScore => f.write_str("(score > 0.0)"),
            Self::Prob { sigma, threshold } => {
                write!(f, "(sigmoid({sigma} * score) > {threshold})")
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum NonFinitePolicy {
    Reject,
    YieldNan,
}

fn evaluate_binary_classification_inner(
    y_true: &[f64],
    raw_scores: &[f64],
    sigma: f64,
    rule: DecisionRule,
    policy: NonFinitePolicy,
) -> Result<(BinaryMetrics, ClassificationDiagnostics)> {
    validate_sigma(sigma)?;
    if let DecisionRule::Prob { threshold, .. } = rule {
        validate_threshold(threshold)?;
    }
    let all_finite = match policy {
        NonFinitePolicy::Reject => {
            let _ = validate_scores_match(y_true, raw_scores, true)?;
            true
        }
        NonFinitePolicy::YieldNan => {
            let _ = validate_scores_layout(y_true, raw_scores, true)?;
            raw_scores.iter().all(|s| s.is_finite())
        }
    };

    let (mut tp, mut tn, mut fp, mut fn_, mut saturated) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for (&y, &score) in y_true.iter().zip(raw_scores.iter()) {
        match (y == 1.0, rule.predicts_positive(score)) {
            (true, true) => tp += 1,
            (false, false) => tn += 1,
            (false, true) => fp += 1,
            (true, false) => fn_ += 1,
        }
        if all_finite && (sigma * score).abs() > 10.0 {
            saturated += 1;
        }
    }

    let confusion = ConfusionMatrix { tp, tn, fp, fn_ };
    let [roc_auc, average_precision, ordinary_rmse, balanced_rmse, log_loss, brier_score, sigmoid_saturation_share] =
        if all_finite {
            [
                roc_auc_score(y_true, raw_scores)?,
                average_precision_score(y_true, raw_scores)?,
                ordinary_sigmoid_rmse_scores(y_true, raw_scores, sigma)?,
                balanced_sigmoid_rmse_scores(y_true, raw_scores, sigma)?,
                log_loss_scores(y_true, raw_scores, sigma)?,
                brier_score_scores(y_true, raw_scores, sigma)?,
                (saturated as f64) / (raw_scores.len() as f64),
            ]
        } else {
            [f64::NAN; 7]
        };

    let metrics = BinaryMetrics {
        balanced_accuracy: confusion.balanced_accuracy(),
        accuracy: confusion.accuracy(),
        roc_auc,
        average_precision,
        f1: confusion.f1(),
        macro_f1: confusion.macro_f1(),
        mcc: confusion.mcc(),
        sensitivity: confusion.sensitivity(),
        specificity: confusion.specificity(),
        precision: confusion.precision(),
        confusion,
        ordinary_rmse,
        balanced_rmse,
        log_loss,
        brier_score,
    };
    let diagnostics = ClassificationDiagnostics {
        single_class: predicts_one_class(&confusion),
        sigmoid_saturation_share,
    };

    Ok((metrics, diagnostics))
}

/// Evaluates all binary classification metrics and diagnostics using strict
/// `sigmoid(sigma * score) > threshold` classification.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `sigma` is non-finite or `<= 0.0`, `threshold` is
/// non-finite or outside `[0.0, 1.0]`, lengths mismatch, `raw_scores` contains non-finite
/// values, or `y_true` is not a two-class `{0.0, 1.0}` slice.
pub fn evaluate_binary_classification_at_threshold(
    y_true: &[f64],
    raw_scores: &[f64],
    sigma: f64,
    threshold: f64,
) -> Result<(BinaryMetrics, ClassificationDiagnostics)> {
    evaluate_binary_classification_inner(
        y_true,
        raw_scores,
        sigma,
        DecisionRule::Prob { sigma, threshold },
        NonFinitePolicy::Reject,
    )
}

/// Like [`evaluate_binary_classification_at_threshold`], but tolerates non-finite `raw_scores`
/// by computing thresholded confusion metrics and filling score-sensitive metrics with `NaN`.
pub(crate) fn evaluate_binary_classification_at_threshold_allow_nonfinite(
    y_true: &[f64],
    raw_scores: &[f64],
    sigma: f64,
    threshold: f64,
) -> Result<(BinaryMetrics, ClassificationDiagnostics)> {
    evaluate_binary_classification_inner(
        y_true,
        raw_scores,
        sigma,
        DecisionRule::Prob { sigma, threshold },
        NonFinitePolicy::YieldNan,
    )
}

/// Evaluates all binary classification metrics and diagnostics from raw scores at scale `sigma`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `sigma` is non-finite or `<= 0.0`, lengths mismatch,
/// `raw_scores` contains non-finite values, or `y_true` is not a two-class `{0.0, 1.0}` slice.
pub fn evaluate_binary_classification(
    y_true: &[f64],
    raw_scores: &[f64],
    sigma: f64,
) -> Result<(BinaryMetrics, ClassificationDiagnostics)> {
    evaluate_binary_classification_inner(
        y_true,
        raw_scores,
        sigma,
        DecisionRule::ZeroScore,
        NonFinitePolicy::Reject,
    )
}

/// Evaluates binary classification metrics and diagnostics, tolerating non-finite `raw_scores`
/// so callers can persist artifacts and route the run through [`validate_run_metrics`] /
/// [`validate_full_run_metrics`] as `INVALID_METRICS`.
///
/// When all elements of `raw_scores` are finite, returns the exact same result as
/// [`evaluate_binary_classification`]. When any element of `raw_scores` is `NaN` or `±Inf`,
/// computes thresholded confusion-matrix metrics under strict `score > 0.0` and sets
/// non-finite-sensitive fields (`roc_auc`, `average_precision`, `ordinary_rmse`, `balanced_rmse`,
/// and `sigmoid_saturation_share`) to `f64::NAN`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `sigma` is non-finite or `<= 0.0`, `y_true` and
/// `raw_scores` differ in length, or `y_true` is not a non-empty two-class `{0.0, 1.0}` slice.
pub fn evaluate_binary_classification_allow_nonfinite(
    y_true: &[f64],
    raw_scores: &[f64],
    sigma: f64,
) -> Result<(BinaryMetrics, ClassificationDiagnostics)> {
    evaluate_binary_classification_inner(
        y_true,
        raw_scores,
        sigma,
        DecisionRule::ZeroScore,
        NonFinitePolicy::YieldNan,
    )
}

/// Scalar regression evaluation metrics computed over continuous predictions and targets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegressionMetrics {
    /// Root mean squared error.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub rmse: f64,
    /// Mean squared error.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub mse: f64,
    /// Mean absolute error.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub mae: f64,
    /// Mean absolute error after round-half-to-even integer rounding.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub mae_int: f64,
    /// Coefficient of determination (`R^2`).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub r2: f64,
}

/// Evaluates all scalar regression metrics, tolerating non-finite `y_pred` values so callers
/// can persist artifacts and route the run through [`validate_regression_run_metrics`] as
/// `INVALID_METRICS`.
///
/// When any element of `y_pred` is non-finite (`NaN` or `±Inf`), every metric field is set
/// to `f64::NAN`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `y_true` and `y_pred` are empty, differ in length,
/// or if `y_true` contains any non-finite value.
pub fn evaluate_regression_allow_nonfinite(
    y_true: &[f64],
    y_pred: &[f64],
) -> Result<RegressionMetrics> {
    if y_true.len() != y_pred.len() {
        return Err(SlimError::InvalidInput(format!(
            "length mismatch: y_true has {} elements, y_pred has {} elements",
            y_true.len(),
            y_pred.len()
        )));
    }
    if y_true.is_empty() {
        return Err(SlimError::InvalidInput("y_true must be non-empty".into()));
    }
    for (idx, &y) in y_true.iter().enumerate() {
        if !y.is_finite() {
            return Err(SlimError::InvalidInput(format!(
                "y_true must contain only finite numbers, found {y} at index {idx}"
            )));
        }
    }

    if !y_pred.iter().all(|v| v.is_finite()) {
        return Ok(RegressionMetrics {
            rmse: f64::NAN,
            mse: f64::NAN,
            mae: f64::NAN,
            mae_int: f64::NAN,
            r2: f64::NAN,
        });
    }

    Ok(RegressionMetrics {
        rmse: rmse(y_true, y_pred),
        mse: mse(y_true, y_pred),
        mae: mae(y_true, y_pred),
        mae_int: mae_int(y_true, y_pred),
        r2: r2_score(y_true, y_pred),
    })
}

// ---------------------------------------------------------------------------
// 3. Section 9 Run Validity Checker (INVALID_METRICS)
// ---------------------------------------------------------------------------

/// Borrowed inputs checked by [`validate_run_metrics`] for Section 9 run validity invariants.
#[derive(Debug, Clone, Copy)]
pub struct RunValidationInput<'a> {
    /// Reported test-set binary classification metrics.
    pub metrics: &'a BinaryMetrics,
    /// Raw real-valued test-set model scores.
    pub raw_scores: &'a [f64],
    /// Saved binary predictions (`0u8` or `1u8`) corresponding to `raw_scores`.
    pub saved_predictions: &'a [u8],
    /// Expected number of test instances.
    pub n_test: usize,
    /// Optional predictions re-computed from a reloaded serialized model artifact.
    pub reloaded_predictions: Option<&'a [u8]>,
    /// Optional final generation number observed in the run trajectory.
    pub last_generation: Option<usize>,
    /// Optional expected final generation count.
    pub expected_generations: Option<usize>,
    /// Whether the run terminated via early stopping (`0 <= last_generation <= expected_generations`).
    pub early_stopped: bool,
}

/// Result of [`validate_run_metrics`] summarizing Section 9 validity and any invariant failures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunValidationReport {
    /// `true` iff every checked invariant passed (`failures.is_empty()`).
    pub valid: bool,
    /// Human-readable descriptions of every violated invariant.
    pub failures: Vec<String>,
}

impl RunValidationReport {
    fn from_failures(failures: Vec<String>) -> Self {
        Self {
            valid: failures.is_empty(),
            failures,
        }
    }
}

fn count_mismatches<T>(iter: impl Iterator<Item = T>) -> Option<(usize, T)> {
    let mut count = 0usize;
    let mut first = None;
    for item in iter {
        count += 1;
        first.get_or_insert(item);
    }
    first.map(|f| (count, f))
}

fn check_named_finite(prefix: &str, fields: &[(&str, f64)], failures: &mut Vec<String>) {
    for &(field, val) in fields {
        if !val.is_finite() {
            failures.push(format!("{prefix} '{field}' is non-finite ({val})"));
        }
    }
}

fn check_binary_metrics_finite(prefix: &str, m: &BinaryMetrics, failures: &mut Vec<String>) {
    check_named_finite(
        prefix,
        &[
            ("balanced_accuracy", m.balanced_accuracy),
            ("accuracy", m.accuracy),
            ("roc_auc", m.roc_auc),
            ("average_precision", m.average_precision),
            ("f1", m.f1),
            ("macro_f1", m.macro_f1),
            ("mcc", m.mcc),
            ("sensitivity", m.sensitivity),
            ("specificity", m.specificity),
            ("precision", m.precision),
            ("ordinary_rmse", m.ordinary_rmse),
            ("balanced_rmse", m.balanced_rmse),
            ("log_loss", m.log_loss),
            ("brier_score", m.brier_score),
        ],
        failures,
    );
}

fn check_regression_metrics_finite(
    prefix: &str,
    m: &RegressionMetrics,
    failures: &mut Vec<String>,
) {
    check_named_finite(
        prefix,
        &[
            ("rmse", m.rmse),
            ("mse", m.mse),
            ("mae", m.mae),
            ("mae_int", m.mae_int),
            ("r2", m.r2),
        ],
        failures,
    );
}

fn check_scores_finite(name: &str, scores: &[f64], failures: &mut Vec<String>) {
    if let Some((count, first_idx)) = count_mismatches(
        scores
            .iter()
            .enumerate()
            .filter_map(|(idx, &s)| (!s.is_finite()).then_some(idx)),
    ) {
        failures.push(format!(
            "{name} contains {count} non-finite value(s) (first at index {first_idx})"
        ));
    }
}

fn check_generation_bounds(
    last_generation: Option<usize>,
    expected_generations: Option<usize>,
    early_stopped: bool,
    failures: &mut Vec<String>,
) {
    if let Some(exp) = expected_generations {
        if early_stopped {
            if !last_generation.is_some_and(|lg| lg <= exp) {
                failures.push(format!(
                    "last_generation ({last_generation:?}) must be <= expected_generations ({exp}) for early-stopped run"
                ));
            }
        } else if last_generation != Some(exp) {
            failures.push(format!(
                "last_generation ({last_generation:?}) does not equal expected_generations ({exp})"
            ));
        }
    }
}

fn check_per_gen_finite(per_gen_finite: Option<bool>, failures: &mut Vec<String>) {
    if per_gen_finite == Some(false) {
        failures.push("per_gen log contains non-finite values".into());
    }
}

fn validate_binary_run_inner(
    input: &RunValidationInput<'_>,
    train_metrics: Option<&BinaryMetrics>,
    train_scores: Option<&[f64]>,
    per_gen_finite: Option<bool>,
    per_gen_row_count: Option<usize>,
    rule: DecisionRule,
) -> RunValidationReport {
    let mut failures = Vec::new();
    let m = input.metrics;

    // 1. All metrics and raw scores are finite.
    check_binary_metrics_finite("metric", m, &mut failures);
    check_scores_finite("raw_scores", input.raw_scores, &mut failures);

    // 2. confusion.total() == n_test and raw_scores.len() == n_test.
    let total = m.confusion.total();
    if total != input.n_test || input.raw_scores.len() != input.n_test {
        failures.push(format!(
            "confusion.total() ({total}) or raw_scores.len() ({}) does not equal n_test ({})",
            input.raw_scores.len(),
            input.n_test
        ));
    }

    // 3. |balanced_accuracy - 0.5 * (sensitivity + specificity)| <= 1e-12.
    let expected_ba = 0.5 * (m.sensitivity + m.specificity);
    let ba_diff = (m.balanced_accuracy - expected_ba).abs();
    if !ba_diff.is_finite() || ba_diff > 1e-12 {
        failures.push(format!(
            "balanced_accuracy ({}) disagrees with 0.5*(sensitivity+specificity) ({expected_ba}) by {ba_diff:e} (> 1e-12)",
            m.balanced_accuracy
        ));
    }

    // 4. saved_predictions matches either `score > 0.0` or `sigmoid(sigma * score) > threshold`.
    let valid_rule = rule.check_into(&mut failures);
    if input.saved_predictions.len() != input.raw_scores.len() {
        failures.push(format!(
            "saved_predictions length ({}) does not match raw_scores length ({})",
            input.saved_predictions.len(),
            input.raw_scores.len()
        ));
    } else if valid_rule {
        let mismatch = count_mismatches(
            input
                .raw_scores
                .iter()
                .zip(input.saved_predictions.iter())
                .enumerate()
                .filter_map(|(idx, (&score, &pred))| {
                    let expected = u8::from(rule.predicts_positive(score));
                    (pred != expected).then_some((idx, score, pred, expected))
                }),
        );
        if let Some((mismatch_count, (idx, score, pred, expected))) = mismatch {
            failures.push(format!(
                "saved_predictions differs from {rule} at {mismatch_count} index(es) (first at index {idx}: score={score}, saved={pred}, expected={expected})"
            ));
        } else if total == input.n_test && input.raw_scores.len() == input.n_test {
            let saved_pos_count = input.saved_predictions.iter().filter(|&&p| p == 1).count();
            let conf_pos = m.confusion.tp.saturating_add(m.confusion.fp);
            if conf_pos != saved_pos_count {
                failures.push(format!(
                    "confusion predicted positives (tp+fp={conf_pos}) disagrees with saved_predictions positive count ({saved_pos_count})"
                ));
            }
        }
    }

    // 5. If reloaded_predictions is Some(rp), rp == saved_predictions.
    if let Some(reloaded) = input.reloaded_predictions {
        if reloaded != input.saved_predictions {
            failures.push(format!(
                "reloaded_predictions (len {}) does not match saved_predictions (len {})",
                reloaded.len(),
                input.saved_predictions.len()
            ));
        }
    }

    // 6. Generation bounds, optional training metrics/scores, and per-generation log checks.
    check_generation_bounds(
        input.last_generation,
        input.expected_generations,
        input.early_stopped,
        &mut failures,
    );
    if let Some(tm) = train_metrics {
        check_binary_metrics_finite("train_metrics", tm, &mut failures);
    }
    if let Some(ts) = train_scores {
        check_scores_finite("train_scores", ts, &mut failures);
    }
    check_per_gen_finite(per_gen_finite, &mut failures);
    if let (Some(row_count), Some(exp)) = (per_gen_row_count, input.expected_generations) {
        let expected_rows = if input.early_stopped {
            input
                .last_generation
                .filter(|&lg| lg <= exp)
                .map(|lg| lg.saturating_add(1))
        } else {
            Some(exp.saturating_add(1))
        };
        if let Some(expected_rows) = expected_rows {
            if row_count != expected_rows {
                failures.push(format!(
                    "per_gen_row_count ({row_count}) does not equal expected rows ({expected_rows})"
                ));
            }
        }
    }

    RunValidationReport::from_failures(failures)
}

/// Verifies all six Section 9 `INVALID_METRICS` invariants for a completed classification run.
///
/// Checks:
/// 1. All scalar fields in `metrics` and every score in `raw_scores` are finite.
/// 2. `metrics.confusion.total() == n_test`.
/// 3. `|balanced_accuracy - 0.5 * (sensitivity + specificity)| <= 1e-12`.
/// 4. `saved_predictions` matches strict `score > 0.0` at every index.
/// 5. If `reloaded_predictions` is `Some(rp)`, `rp == saved_predictions`.
/// 6. If `expected_generations` is `Some(exp)`, `last_generation == Some(exp)` when
///    `early_stopped == false`, or `last_generation <= Some(exp)` when `early_stopped == true`.
#[must_use]
pub fn validate_run_metrics(input: &RunValidationInput<'_>) -> RunValidationReport {
    validate_binary_run_inner(input, None, None, None, None, DecisionRule::ZeroScore)
}

/// Verifies all Section 9 `INVALID_METRICS` invariants for a completed classification run
/// using strict `sigmoid(sigma * score) > threshold` thresholding.
#[must_use]
pub fn validate_run_metrics_at_threshold(
    input: &RunValidationInput<'_>,
    sigma: f64,
    threshold: f64,
) -> RunValidationReport {
    validate_binary_run_inner(
        input,
        None,
        None,
        None,
        None,
        DecisionRule::Prob { sigma, threshold },
    )
}

/// Runs [`validate_run_metrics`] on `test_input` and additionally checks optional training
/// metrics/scores and per-generation log invariants for full Section 9 coverage.
///
/// Additional checks when supplied:
/// - `train_metrics`: all 14 scalar fields are finite.
/// - `train_scores`: every score is finite.
/// - `per_gen_finite`: must be `Some(true)`.
/// - `per_gen_row_count`: when `test_input.expected_generations` is `Some(exp)`, must equal
///   `exp + 1` (or `last_generation + 1` when `test_input.early_stopped` is `true`).
#[must_use]
pub fn validate_full_run_metrics(
    test_input: &RunValidationInput<'_>,
    train_metrics: Option<&BinaryMetrics>,
    train_scores: Option<&[f64]>,
    per_gen_finite: Option<bool>,
    per_gen_row_count: Option<usize>,
) -> RunValidationReport {
    validate_binary_run_inner(
        test_input,
        train_metrics,
        train_scores,
        per_gen_finite,
        per_gen_row_count,
        DecisionRule::ZeroScore,
    )
}

/// Runs [`validate_run_metrics_at_threshold`] on `test_input` and additionally checks optional
/// training metrics/scores and per-generation log invariants under
/// `sigmoid(sigma * score) > threshold`.
#[must_use]
pub fn validate_full_run_metrics_at_threshold(
    test_input: &RunValidationInput<'_>,
    train_metrics: Option<&BinaryMetrics>,
    train_scores: Option<&[f64]>,
    per_gen_finite: Option<bool>,
    per_gen_row_count: Option<usize>,
    sigma: f64,
    threshold: f64,
) -> RunValidationReport {
    validate_binary_run_inner(
        test_input,
        train_metrics,
        train_scores,
        per_gen_finite,
        per_gen_row_count,
        DecisionRule::Prob { sigma, threshold },
    )
}

/// Verifies validity invariants for a completed regression run.
///
/// Checks:
/// - All five scalar fields of `test_metrics` (and optional `train_metrics`) are finite.
/// - `test_preds.len() == n_test` and every prediction in `test_preds` (and optional `train_preds`)
///   is finite.
/// - If `reloaded_preds` is `Some(rp)`, it matches `test_preds` bit-for-bit (`to_bits`).
/// - If `expected_generations` is `Some(exp)`, `last_generation == Some(exp)` when
///   `early_stopped == false`, or `last_generation <= Some(exp)` when `early_stopped == true`.
/// - If `per_gen_finite` is `Some(flag)`, `flag` is `true`.
/// - If `expected_per_gen_rows` is `Some(exp)`, `per_gen_row_count == Some(exp)`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn validate_regression_run_metrics(
    test_metrics: &RegressionMetrics,
    train_metrics: Option<&RegressionMetrics>,
    test_preds: &[f64],
    train_preds: Option<&[f64]>,
    n_test: usize,
    reloaded_preds: Option<&[f64]>,
    last_generation: Option<usize>,
    expected_generations: Option<usize>,
    per_gen_finite: Option<bool>,
    per_gen_row_count: Option<usize>,
    expected_per_gen_rows: Option<usize>,
    early_stopped: bool,
) -> RunValidationReport {
    let mut failures = Vec::new();

    check_regression_metrics_finite("metric", test_metrics, &mut failures);
    if let Some(tm) = train_metrics {
        check_regression_metrics_finite("train_metrics", tm, &mut failures);
    }

    if test_preds.len() != n_test {
        failures.push(format!(
            "test_preds length ({}) does not equal n_test ({n_test})",
            test_preds.len()
        ));
    }
    check_scores_finite("test_preds", test_preds, &mut failures);
    if let Some(tp) = train_preds {
        check_scores_finite("train_preds", tp, &mut failures);
    }

    if let Some(reloaded) = reloaded_preds {
        if reloaded.len() != test_preds.len() {
            failures.push(format!(
                "reloaded_preds length ({}) does not match test_preds length ({})",
                reloaded.len(),
                test_preds.len()
            ));
        } else if let Some((mismatch_count, (idx, expected, actual))) = count_mismatches(
            test_preds
                .iter()
                .zip(reloaded.iter())
                .enumerate()
                .filter_map(|(idx, (&a, &b))| (a.to_bits() != b.to_bits()).then_some((idx, a, b))),
        ) {
            failures.push(format!(
                "reloaded_preds differs bit-for-bit from test_preds at {mismatch_count} index(es) (first at index {idx}: test={expected}, reloaded={actual})"
            ));
        }
    }

    check_generation_bounds(
        last_generation,
        expected_generations,
        early_stopped,
        &mut failures,
    );
    check_per_gen_finite(per_gen_finite, &mut failures);
    if let Some(exp_rows) = expected_per_gen_rows {
        if per_gen_row_count != Some(exp_rows) {
            failures.push(format!(
                "per_gen_row_count ({per_gen_row_count:?}) does not equal expected_per_gen_rows ({exp_rows})"
            ));
        }
    }

    RunValidationReport::from_failures(failures)
}

// ---------------------------------------------------------------------------
// 4. Data Preprocessing (Zero Leakage)
// ---------------------------------------------------------------------------

/// Metadata recording how raw binary labels were mapped so the minority class is encoded as `1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinorityEncoding {
    /// Original label (`0` or `1`) that became encoded class `1.0`.
    pub original_minority_label: i64,
    /// Original label (`0` or `1`) that became encoded class `0.0`.
    pub original_majority_label: i64,
    /// `true` if original labels `0` and `1` were swapped so class `0` became `1.0`.
    pub flipped: bool,
    /// Number of instances in the encoded minority (`1.0`) class.
    pub n_minority: usize,
    /// Number of instances in the encoded majority (`0.0`) class.
    pub n_majority: usize,
}

/// Encodes binary `{0, 1}` targets so the strictly smaller class is `1.0` and majority is `0.0`.
///
/// On an exact class count tie (`n_0 == n_1`), original label `1` remains `1.0` (`flipped = false`).
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `y_raw` is empty, contains values outside `{0.0, 1.0}`,
/// or contains only one class.
pub fn encode_minority_as_one(y_raw: &[f64]) -> Result<(Vec<f64>, MinorityEncoding)> {
    let (n0, n1) = validate_binary_targets("y_raw", y_raw, true)?;

    let flipped = n0 < n1;
    let (original_minority_label, original_majority_label, n_minority, n_majority) = if flipped {
        (0, 1, n0, n1)
    } else {
        (1, 0, n1, n0)
    };

    let encoded = if flipped {
        y_raw
            .iter()
            .map(|&v| if v == 0.0 { 1.0 } else { 0.0 })
            .collect()
    } else {
        y_raw
            .iter()
            .map(|&v| if v == 1.0 { 1.0 } else { 0.0 })
            .collect()
    };

    Ok((
        encoded,
        MinorityEncoding {
            original_minority_label,
            original_majority_label,
            flipped,
            n_minority,
            n_majority,
        },
    ))
}

#[derive(Serialize)]
struct CanonicalSplitIndices<'a> {
    test_indices: &'a [usize],
    train_indices: &'a [usize],
}

fn compute_split_hash(train_indices: &[usize], test_indices: &[usize]) -> Result<String> {
    let payload = CanonicalSplitIndices {
        test_indices,
        train_indices,
    };
    let canonical_json = serde_json::to_string(&payload)?;
    Ok(sha256_hex(canonical_json.as_bytes()))
}

/// Reproducible stratified train/test index split with canonical SHA-256 fingerprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StratifiedSplit {
    /// Dataset name associated with this split.
    pub dataset: String,
    /// Deterministic RNG seed used to shuffle each class stratum.
    pub split_seed: u64,
    /// Total number of samples in the full dataset.
    pub n_samples: usize,
    /// Row indices belonging to the training partition.
    pub train_indices: Vec<usize>,
    /// Row indices belonging to the test partition.
    pub test_indices: Vec<usize>,
    /// Lowercase SHA-256 hex digest of canonical JSON encoding `test_indices` and `train_indices`.
    pub split_hash: String,
}

impl StratifiedSplit {
    /// Verifies that `train_indices` and `test_indices` are non-empty, in-bounds, pairwise
    /// disjoint, their union is exactly `0..self.n_samples`, and `self.split_hash` matches
    /// the canonical SHA-256 digest of the indices.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if any index is out of bounds, duplicated, shared
    /// between train and test, missing from `0..n_samples`, either partition is empty, or
    /// `split_hash` does not match the canonical hash of `train_indices` and `test_indices`.
    pub fn verify_split(&self) -> Result<()> {
        if self.train_indices.is_empty() || self.test_indices.is_empty() {
            return Err(SlimError::InvalidInput(
                "train_indices and test_indices must both be non-empty".into(),
            ));
        }
        // A partition of 0..n_samples has exactly n_samples indices. Checking this first keeps a
        // corrupt `n_samples` from driving a huge allocation below.
        if self
            .train_indices
            .len()
            .checked_add(self.test_indices.len())
            != Some(self.n_samples)
        {
            return Err(SlimError::InvalidInput(format!(
                "train ({}) and test ({}) index counts do not sum to n_samples={}",
                self.train_indices.len(),
                self.test_indices.len(),
                self.n_samples
            )));
        }
        let mut seen = vec![false; self.n_samples];
        for &idx in &self.train_indices {
            if idx >= self.n_samples {
                return Err(SlimError::InvalidInput(format!(
                    "train index {idx} out of bounds for n_samples={}",
                    self.n_samples
                )));
            }
            if seen[idx] {
                return Err(SlimError::InvalidInput(format!(
                    "duplicate train index {idx}"
                )));
            }
            seen[idx] = true;
        }
        for &idx in &self.test_indices {
            if idx >= self.n_samples {
                return Err(SlimError::InvalidInput(format!(
                    "test index {idx} out of bounds for n_samples={}",
                    self.n_samples
                )));
            }
            if seen[idx] {
                return Err(SlimError::InvalidInput(format!(
                    "index {idx} appears multiple times or overlaps between train and test"
                )));
            }
            seen[idx] = true;
        }
        if let Some(missing) = seen.iter().position(|&flag| !flag) {
            return Err(SlimError::InvalidInput(format!(
                "split union does not cover 0..{} (first missing index: {missing})",
                self.n_samples
            )));
        }
        let expected_hash = compute_split_hash(&self.train_indices, &self.test_indices)?;
        if self.split_hash != expected_hash {
            return Err(SlimError::InvalidInput(format!(
                "split_hash mismatch: expected {expected_hash}, got {}",
                self.split_hash
            )));
        }
        Ok(())
    }

    /// Validates this split and writes it atomically as pretty JSON to `path`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if [`Self::verify_split`] fails,
    /// [`SlimError::Serialization`] on JSON encoding failure, or [`SlimError::Io`] on I/O failure.
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        self.verify_split()?;
        save_json_atomic(path, self)
    }

    /// Loads a [`StratifiedSplit`] from JSON at `path` and validates its partition invariants.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Io`] on filesystem errors, [`SlimError::Serialization`] on malformed
    /// JSON, or [`SlimError::InvalidInput`] if the file exceeds size bounds or fails
    /// [`Self::verify_split`].
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let split: Self = load_json(path)?;
        split.verify_split()?;
        Ok(split)
    }
}

fn validate_test_fraction(test_fraction: f64) -> Result<()> {
    if !test_fraction.is_finite() || test_fraction <= 0.0 || test_fraction >= 1.0 {
        return Err(SlimError::InvalidInput(format!(
            "test_fraction must be strictly between 0 and 1, got {test_fraction}"
        )));
    }
    Ok(())
}

fn finalize_split(
    dataset: &str,
    split_seed: u64,
    n_samples: usize,
    mut train_indices: Vec<usize>,
    mut test_indices: Vec<usize>,
) -> Result<StratifiedSplit> {
    train_indices.sort_unstable();
    test_indices.sort_unstable();
    let split_hash = compute_split_hash(&train_indices, &test_indices)?;
    let split = StratifiedSplit {
        dataset: dataset.to_owned(),
        split_seed,
        n_samples,
        train_indices,
        test_indices,
        split_hash,
    };
    split.verify_split()?;
    Ok(split)
}

/// Builds a deterministic stratified train/test split for binary `{0, 1}` targets.
///
/// Shuffles class-0 and class-1 indices independently using `ChaCha8Rng::seed_from_u64(split_seed)`,
/// allocates `round(n_c * test_fraction).clamp(1, n_c - 1)` samples per class to test so both
/// classes appear in both partitions, and records a canonical SHA-256 `split_hash`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `test_fraction` is not strictly in `(0.0, 1.0)`,
/// `y` contains values outside `{0.0, 1.0}`, or either class has fewer than 2 samples.
pub fn stratified_train_test_split(
    dataset: &str,
    y: &[f64],
    test_fraction: f64,
    split_seed: u64,
) -> Result<StratifiedSplit> {
    validate_test_fraction(test_fraction)?;
    let _ = validate_binary_targets("y", y, true)?;

    let mut class0 = Vec::new();
    let mut class1 = Vec::new();
    for (idx, &label) in y.iter().enumerate() {
        if label == 0.0 {
            class0.push(idx);
        } else {
            class1.push(idx);
        }
    }

    if class0.len() < 2 || class1.len() < 2 {
        return Err(SlimError::InvalidInput(format!(
            "stratified split requires at least 2 samples per class (got class0={}, class1={})",
            class0.len(),
            class1.len()
        )));
    }

    let mut rng = ChaCha8Rng::seed_from_u64(split_seed);
    class0.shuffle(&mut rng);
    class1.shuffle(&mut rng);

    let n_test_0 = ((class0.len() as f64) * test_fraction)
        .round()
        .clamp(1.0, (class0.len() - 1) as f64) as usize;
    let n_test_1 = ((class1.len() as f64) * test_fraction)
        .round()
        .clamp(1.0, (class1.len() - 1) as f64) as usize;

    let mut test_indices = Vec::with_capacity(n_test_0 + n_test_1);
    test_indices.extend_from_slice(&class0[..n_test_0]);
    test_indices.extend_from_slice(&class1[..n_test_1]);

    let mut train_indices = Vec::with_capacity(y.len() - test_indices.len());
    train_indices.extend_from_slice(&class0[n_test_0..]);
    train_indices.extend_from_slice(&class1[n_test_1..]);

    finalize_split(dataset, split_seed, y.len(), train_indices, test_indices)
}

/// Builds a deterministic unstratified random train/test index split for general datasets.
///
/// Shuffles `0..n_samples` using `ChaCha8Rng::seed_from_u64(split_seed)`, allocates
/// `round(n_samples * test_fraction).clamp(1, n_samples - 1)` indices to the test partition,
/// sorts both partitions in ascending order, and records a canonical SHA-256 `split_hash`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `dataset` is empty or whitespace-only, `n_samples < 2`,
/// or `test_fraction` is non-finite or not strictly in `(0.0, 1.0)`.
pub fn random_train_test_split(
    dataset: &str,
    n_samples: usize,
    test_fraction: f64,
    split_seed: u64,
) -> Result<StratifiedSplit> {
    if dataset.trim().is_empty() {
        return Err(SlimError::InvalidInput("dataset must be non-empty".into()));
    }
    if n_samples < 2 {
        return Err(SlimError::InvalidInput(format!(
            "n_samples must be at least 2, got {n_samples}"
        )));
    }
    validate_test_fraction(test_fraction)?;

    let n_test = (((n_samples as f64) * test_fraction)
        .round()
        .clamp(1.0, (n_samples - 1) as f64) as usize)
        .clamp(1, n_samples - 1);

    let mut indices: Vec<usize> = (0..n_samples).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(split_seed);
    indices.shuffle(&mut rng);

    finalize_split(
        dataset,
        split_seed,
        n_samples,
        indices[n_test..].to_vec(),
        indices[..n_test].to_vec(),
    )
}

/// Fits population `(mean, std)` (`ddof = 0`) on a non-empty 1D slice, assigning `std = 1.0`
/// when all values are identical or within rounding error of the mean (`n * eps * |mean|`, the
/// constant-feature bound of scikit-learn).
fn fit_zscore_1d(values: &[f64], label: impl FnOnce() -> String) -> Result<(f64, f64)> {
    if !values.iter().all(|v| v.is_finite()) {
        return Err(SlimError::InvalidInput(format!(
            "{} contains non-finite values",
            label()
        )));
    }
    let first = values[0];
    if values.iter().all(|&v| v == first) {
        return Ok((first, 1.0));
    }
    let n_f = values.len() as f64;
    let raw_mean = values.iter().sum::<f64>() / n_f;
    let mean = if raw_mean.is_finite() {
        raw_mean
    } else {
        values.iter().map(|&v| v / n_f).sum::<f64>()
    };
    let sigma = std_dev(values);
    if !mean.is_finite() || !sigma.is_finite() {
        return Err(SlimError::InvalidInput(format!(
            "failed to compute finite statistics for {}",
            label()
        )));
    }
    let std = if sigma <= n_f * f64::EPSILON * mean.abs() {
        1.0
    } else {
        sigma
    };
    Ok((mean, std))
}

#[derive(Clone, Copy)]
enum ZScoreMode {
    Column(usize),
    TargetForward,
    TargetInverse,
}

/// Validates `(mean, std)` and applies `(v - mean) / std` (or `mean + std * v` for
/// [`ZScoreMode::TargetInverse`]) across finite elements into `out`.
fn transform_zscore_1d(
    values: &[f64],
    mean: f64,
    std: f64,
    mode: ZScoreMode,
    out: &mut Vec<f64>,
) -> Result<()> {
    if !mean.is_finite() || !std.is_finite() || std <= 0.0 {
        let msg = match mode {
            ZScoreMode::Column(c) => {
                format!("invalid StandardScaler parameters at column {c} (mean={mean}, std={std})")
            }
            ZScoreMode::TargetForward | ZScoreMode::TargetInverse => {
                format!("invalid TargetScaler parameters (mean={mean}, std={std})")
            }
        };
        return Err(SlimError::InvalidInput(msg));
    }
    let (in_label, out_label) = match mode {
        ZScoreMode::Column(_) => ("input matrix", "standardized output"),
        ZScoreMode::TargetForward => ("target vector", "standardized target"),
        ZScoreMode::TargetInverse => ("standardized prediction", "inverse-transformed prediction"),
    };
    let fmt_loc = |i| match mode {
        ZScoreMode::Column(c) => format!("({i}, {c})"),
        ZScoreMode::TargetForward | ZScoreMode::TargetInverse => format!("index {i}"),
    };
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(SlimError::InvalidInput(format!(
                "{in_label} contains non-finite value {v} at {}",
                fmt_loc(i)
            )));
        }
        let mapped = match mode {
            ZScoreMode::Column(_) | ZScoreMode::TargetForward => (v - mean) / std,
            ZScoreMode::TargetInverse => mean + std * v,
        };
        if !mapped.is_finite() {
            return Err(SlimError::InvalidInput(format!(
                "{out_label} is non-finite ({mapped}) at {}",
                fmt_loc(i)
            )));
        }
        out.push(mapped);
    }
    Ok(())
}

/// Zero-leakage per-feature z-score standardizer (`(x - mean) / std`, population `ddof = 0`).
///
/// Follows `sklearn.preprocessing.StandardScaler`: columns whose spread is zero or within
/// rounding error of the mean receive `std = 1.0`, so constant features map to about `0.0`.
/// Unlike scikit-learn, columns with a tiny mean and tiny spread (such as `1e-200`) are scaled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StandardScaler {
    /// Per-feature training means.
    pub means: Vec<f64>,
    /// Per-feature training population standard deviations (`1.0` for constant columns).
    pub stds: Vec<f64>,
}

impl StandardScaler {
    /// Fits column means and population standard deviations (`ddof = 0`) strictly on `x_train`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if `x_train` contains any non-finite value.
    pub fn fit(x_train: &Matrix) -> Result<Self> {
        let n_cols = x_train.n_cols();
        let mut means = Vec::with_capacity(n_cols);
        let mut stds = Vec::with_capacity(n_cols);

        for c in 0..n_cols {
            let (mean, sigma) = fit_zscore_1d(x_train.col(c), || format!("x_train column {c}"))?;
            means.push(mean);
            stds.push(sigma);
        }

        Ok(Self { means, stds })
    }

    /// Transforms feature matrix `x` using the stored training `means` and `stds`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::ShapeMismatch`] if `x.n_cols()` differs from `means.len()` (or if
    /// `means.len() != stds.len()`), or [`SlimError::InvalidInput`] if scaler parameters are
    /// invalid (`!mean.is_finite()`, `!std.is_finite()`, or `std <= 0.0`), if `x` has non-finite
    /// entries, or if any transformed entry overflows to non-finite.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        if self.means.len() != self.stds.len() {
            return Err(SlimError::ShapeMismatch {
                expected: format!("stds length {} matching means", self.means.len()),
                actual: format!("stds length {}", self.stds.len()),
            });
        }
        if x.n_cols() != self.means.len() {
            return Err(SlimError::ShapeMismatch {
                expected: format!("{} features", self.means.len()),
                actual: format!("{} features", x.n_cols()),
            });
        }

        let n_rows = x.n_rows();
        let n_cols = x.n_cols();
        let total = n_rows
            .checked_mul(n_cols)
            .ok_or_else(|| SlimError::InvalidInput("matrix dimensions overflow usize".into()))?;
        let mut data = Vec::with_capacity(total);

        for c in 0..n_cols {
            transform_zscore_1d(
                x.col(c),
                self.means[c],
                self.stds[c],
                ZScoreMode::Column(c),
                &mut data,
            )?;
        }

        Matrix::from_col_major(n_rows, n_cols, data)
    }
}

/// Zero-leakage regression target standardization (`z = (y - mean) / std`, inverse `y = mean + std * z`).
///
/// Mirrors [`StandardScaler`]: fits training mean and population standard deviation (`ddof = 0`)
/// strictly on training targets and assigns `std = 1.0` when all training targets are identical
/// or differ only by rounding error, so constant targets map to about `0.0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TargetScaler {
    /// Training target mean.
    pub mean: f64,
    /// Training target population standard deviation (`1.0` for constant targets).
    pub std: f64,
}

impl TargetScaler {
    /// Fits mean and population standard deviation (`ddof = 0`) strictly on `y_train`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if `y_train` is empty, contains any non-finite value,
    /// or overflows finite statistics.
    pub fn fit(y_train: &[f64]) -> Result<Self> {
        if y_train.is_empty() {
            return Err(SlimError::InvalidInput(
                "TargetScaler::fit requires a non-empty y_train slice".into(),
            ));
        }
        let (mean, std) = fit_zscore_1d(y_train, || "y_train".into())?;
        Ok(Self { mean, std })
    }

    /// Standardizes target values `y` via `(v - mean) / std`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if scaler parameters are invalid, if `y` has any
    /// non-finite entry, or if any standardized value overflows to non-finite.
    pub fn transform(&self, y: &[f64]) -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(y.len());
        transform_zscore_1d(y, self.mean, self.std, ZScoreMode::TargetForward, &mut out)?;
        Ok(out)
    }

    /// Maps standardized predictions back to original target units via `mean + std * z`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if scaler parameters are invalid or any input/output
    /// value is non-finite.
    pub fn inverse_transform(&self, z: &[f64]) -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(z.len());
        transform_zscore_1d(z, self.mean, self.std, ZScoreMode::TargetInverse, &mut out)?;
        Ok(out)
    }

    /// Maps standardized predictions back to original target units without failing on non-finite
    /// entries so downstream run validation can record `INVALID_METRICS` cleanly.
    #[must_use]
    pub fn inverse_transform_allow_nonfinite(&self, z: &[f64]) -> Vec<f64> {
        z.iter().map(|&v| self.mean + self.std * v).collect()
    }
}

/// Configuration for deterministic training-only SMOTE minority oversampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmoteConfig {
    /// Requested number of minority nearest neighbors (clamped to `1..=(n_minority - 1)`).
    pub k_neighbors: usize,
    /// Deterministic seed for `ChaCha8Rng`.
    pub seed: u64,
}

impl Default for SmoteConfig {
    fn default() -> Self {
        Self {
            k_neighbors: 5,
            seed: 0,
        }
    }
}

fn euclidean_distance_key(a: &[f64], b: &[f64]) -> (u8, f64) {
    let mut sum_sq = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        sum_sq += d * d;
    }
    if sum_sq.is_finite() {
        return (0u8, sum_sq);
    }
    // Overflow-safe rescaled L2 fallback for extreme finite feature magnitudes.
    // Tier 1 (||a - b||_2 > sqrt(f64::MAX)) strictly outranks every finite squared distance in Tier 0.
    let mut max_half = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        max_half = max_half.max((x * 0.5 - y * 0.5).abs());
    }
    if max_half == 0.0 {
        return (0u8, 0.0);
    }
    let mut scaled_sq = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let r = (x * 0.5 - y * 0.5) / max_half;
        scaled_sq += r * r;
    }
    let rescaled_l2 = (max_half * scaled_sq.sqrt()) * 2.0;
    if rescaled_l2.is_finite() {
        (1u8, rescaled_l2)
    } else {
        // Tier 2 (||a - b||_2 > f64::MAX): log-scale preserves strict monotonicity without overflow.
        (2u8, max_half.ln() + 0.5 * scaled_sq.ln())
    }
}

/// Oversamples the minority class in `(x_train, y_train)` to match the majority count via SMOTE.
///
/// Uses Euclidean k-nearest neighbors within the minority class (`effective_k =
/// cfg.k_neighbors.min(n_minority - 1).max(1)`) and uniform linear interpolation driven by
/// `ChaCha8Rng::seed_from_u64(cfg.seed)`. Must only be called on training partitions.
///
/// # Errors
///
/// Returns [`SlimError::ShapeMismatch`] if `x_train.n_rows() != y_train.len()`, or
/// [`SlimError::InvalidInput`] if `x_train` contains non-finite values, `y_train` is not a
/// two-class `{0.0, 1.0}` slice, or the minority class has fewer than 2 samples.
pub fn fit_resample_smote(
    x_train: &Matrix,
    y_train: &[f64],
    cfg: SmoteConfig,
) -> Result<(Matrix, Vec<f64>)> {
    check_matching_samples(x_train, y_train)?;
    for c in 0..x_train.n_cols() {
        if !x_train.col(c).iter().all(|v| v.is_finite()) {
            return Err(SlimError::InvalidInput(format!(
                "x_train column {c} contains non-finite values"
            )));
        }
    }
    let (n0, n1) = validate_binary_targets("y_train", y_train, true)?;

    let (minority_label, n_minority, n_majority) = if n1 <= n0 {
        (1.0, n1, n0)
    } else {
        (0.0, n0, n1)
    };
    if n_minority < 2 {
        return Err(SlimError::InvalidInput(format!(
            "SMOTE requires at least 2 minority samples, got {n_minority}"
        )));
    }

    let n_to_generate = n_majority - n_minority;
    let normalized_y: Vec<f64> = y_train
        .iter()
        .map(|&v| if v == 1.0 { 1.0 } else { 0.0 })
        .collect();
    if n_to_generate == 0 {
        return Ok((x_train.clone(), normalized_y));
    }

    let n_cols = x_train.n_cols();
    let minority_rows: Vec<usize> = normalized_y
        .iter()
        .enumerate()
        .filter_map(|(i, &y)| (y == minority_label).then_some(i))
        .collect();

    let min_vecs: Vec<Vec<f64>> = minority_rows
        .iter()
        .map(|&r| (0..n_cols).map(|c| x_train.get(r, c)).collect())
        .collect();

    let effective_k = cfg.k_neighbors.min(n_minority - 1).max(1);
    // Each row's neighbour list depends only on the data and the total order below (ties
    // broken by index), so computing rows in parallel gives the same lists. No RNG is drawn here.
    let neighbors: Vec<Vec<usize>> = (0..n_minority)
        .into_par_iter()
        .map_init(
            || Vec::with_capacity(n_minority - 1),
            |dists: &mut Vec<((u8, f64), usize)>, i| {
                dists.clear();
                for j in 0..n_minority {
                    if j != i {
                        dists.push((euclidean_distance_key(&min_vecs[i], &min_vecs[j]), j));
                    }
                }
                let cmp = |a: &((u8, f64), usize), b: &((u8, f64), usize)| {
                    a.0 .0
                        .cmp(&b.0 .0)
                        .then_with(|| a.0 .1.total_cmp(&b.0 .1))
                        .then_with(|| a.1.cmp(&b.1))
                };
                if effective_k < dists.len() {
                    dists.select_nth_unstable_by(effective_k - 1, cmp);
                    dists.truncate(effective_k);
                }
                dists.sort_unstable_by(cmp);
                dists.iter().map(|&(_, j)| j).collect()
            },
        )
        .collect();

    let n_orig = x_train.n_rows();
    let n_out = n_orig
        .checked_add(n_to_generate)
        .ok_or_else(|| SlimError::InvalidInput("SMOTE output row count overflows usize".into()))?;
    let total_elems = n_out
        .checked_mul(n_cols)
        .ok_or_else(|| SlimError::InvalidInput("SMOTE output matrix overflows usize".into()))?;

    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let mut synthetic_cols: Vec<Vec<f64>> = (0..n_cols)
        .map(|_| Vec::with_capacity(n_to_generate))
        .collect();

    for _ in 0..n_to_generate {
        let base_idx = rng.gen_range(0..n_minority);
        let nn_slot = rng.gen_range(0..effective_k);
        let nn_idx = neighbors[base_idx][nn_slot];
        let alpha: f64 = rng.gen();

        let base = &min_vecs[base_idx];
        let neighbor = &min_vecs[nn_idx];
        for c in 0..n_cols {
            let x0 = base[c];
            let x1 = neighbor[c];
            let lo = x0.min(x1);
            let hi = x0.max(x1);
            let diff = x1 - x0;
            let raw = if diff.is_finite() {
                x0 + alpha * diff
            } else {
                x0 * (1.0 - alpha) + x1 * alpha
            };
            synthetic_cols[c].push(raw.clamp(lo, hi));
        }
    }

    let mut data = Vec::with_capacity(total_elems);
    for (c, synth_col) in synthetic_cols.iter().enumerate() {
        data.extend_from_slice(x_train.col(c));
        data.extend_from_slice(synth_col);
    }
    let x_resampled = Matrix::from_col_major(n_out, n_cols, data)?;

    let mut y_resampled = Vec::with_capacity(n_out);
    y_resampled.extend_from_slice(&normalized_y);
    y_resampled.resize(n_out, minority_label);

    Ok((x_resampled, y_resampled))
}

// ---------------------------------------------------------------------------
// 5. Fast Raw Feature Occurrence Counters (No Algebraic Simplification)
// ---------------------------------------------------------------------------

fn accumulate_expr_features(expr: &ExprNode, counts: &mut [usize]) -> Result<()> {
    let n_features = counts.len();
    let mut stack = vec![expr];
    while let Some(node) = stack.pop() {
        match node {
            ExprNode::Terminal(idx) => {
                if *idx >= n_features {
                    return Err(SlimError::InvalidInput(format!(
                        "feature terminal index {idx} out of bounds for {n_features} features"
                    )));
                }
                counts[*idx] += 1;
            }
            ExprNode::Constant(_) => {}
            ExprNode::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
        }
    }
    Ok(())
}

/// Counts raw terminal occurrences of each feature `0..n_features` in `expr`.
///
/// Uses an explicit heap stack so arbitrarily deep expression trees never overflow the call stack.
/// Performs no algebraic simplification.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if any [`ExprNode::Terminal`] index is `>= n_features`.
pub fn count_expr_features(expr: &ExprNode, n_features: usize) -> Result<Vec<usize>> {
    let mut counts = vec![0usize; n_features];
    accumulate_expr_features(expr, &mut counts)?;
    Ok(counts)
}

/// Counts raw terminal occurrences of each feature `0..n_features` across all blocks of a [`SlimIndividual`].
///
/// Performs no algebraic simplification.
///
/// # Errors
///
/// Returns [`SlimError::PredictionUnavailable`] if `ind.blocks` is `None` (`reconstruct == false`),
/// or [`SlimError::InvalidInput`] if any terminal index is `>= n_features`.
pub fn count_slim_features(ind: &SlimIndividual, n_features: usize) -> Result<Vec<usize>> {
    let Some(blocks) = &ind.blocks else {
        return Err(SlimError::PredictionUnavailable(
            "reconstruct was set to false; count_slim_features() is unavailable",
        ));
    };
    let mut counts = vec![0usize; n_features];
    for block in blocks {
        match block.as_ref() {
            SlimBlock::Base(expr) => accumulate_expr_features(expr, &mut counts)?,
            SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
                accumulate_expr_features(tree1, &mut counts)?;
                accumulate_expr_features(tree2, &mut counts)?;
            }
            SlimBlock::OneTreeDelta { tree, .. } => {
                accumulate_expr_features(tree, &mut counts)?;
            }
        }
    }
    Ok(counts)
}

/// Counts raw terminal occurrences of each feature `0..n_features` in a [`GpIndividual`].
///
/// Performs no algebraic simplification.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if any terminal index is `>= n_features`.
pub fn count_gp_features(ind: &GpIndividual, n_features: usize) -> Result<Vec<usize>> {
    count_expr_features(&ind.expr, n_features)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predict_binary_from_scores_at_threshold_matches_expected_cutoffs_and_half_parity() {
        let scores = [-2.0, -0.5, 0.0, 0.5, 2.0];
        let sigma = 1.5;

        // Parity with score > 0.0 at threshold = 0.5 for finite scores.
        assert_eq!(
            predict_binary_from_scores_at_threshold(&scores, sigma, 0.5).unwrap(),
            predict_binary_from_scores(&scores)
        );

        // Non-0.5 thresholds shift boundary predictions cleanly.
        let p_low = predict_binary_from_scores_at_threshold(&scores, sigma, 0.25).unwrap();
        assert_eq!(p_low, vec![0, 1, 1, 1, 1]);

        let p_high = predict_binary_from_scores_at_threshold(&scores, sigma, 0.75).unwrap();
        assert_eq!(p_high, vec![0, 0, 0, 0, 1]);

        // Endpoint thresholds [0.0, 1.0] and non-finite scores.
        let nonfinite = [f64::NEG_INFINITY, 0.0, f64::INFINITY, f64::NAN];
        assert_eq!(
            predict_binary_from_scores_at_threshold(&nonfinite, 1.0, 0.0).unwrap(),
            vec![0, 1, 1, 0]
        );
        assert_eq!(
            predict_binary_from_scores_at_threshold(&nonfinite, 1.0, 1.0).unwrap(),
            vec![0, 0, 0, 0]
        );

        // Rejects invalid sigma or threshold.
        for bad_sigma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                predict_binary_from_scores_at_threshold(&scores, bad_sigma, 0.5),
                Err(SlimError::InvalidInput(_))
            ));
        }
        for bad_t in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                predict_binary_from_scores_at_threshold(&scores, 1.0, bad_t),
                Err(SlimError::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn evaluate_binary_classification_at_threshold_allow_nonfinite_handles_finite_and_nonfinite() {
        let y = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        let scores = [-2.0, -0.4, -0.2, 0.8, 0.1, 2.5];
        let sigma = 1.25;

        // Parity with evaluate_binary_classification_allow_nonfinite at threshold = 0.5.
        let (m_def, d_def) =
            evaluate_binary_classification_allow_nonfinite(&y, &scores, sigma).unwrap();
        let (m_half, d_half) =
            evaluate_binary_classification_at_threshold_allow_nonfinite(&y, &scores, sigma, 0.5)
                .unwrap();
        assert_eq!(m_half, m_def);
        assert_eq!(d_half, d_def);

        // Non-0.5 threshold matches evaluate_binary_classification_at_threshold bit-for-bit.
        let threshold = 0.35;
        let (m_fin, d_fin) =
            evaluate_binary_classification_at_threshold(&y, &scores, sigma, threshold).unwrap();
        let (m_allow, d_allow) = evaluate_binary_classification_at_threshold_allow_nonfinite(
            &y, &scores, sigma, threshold,
        )
        .unwrap();
        assert_eq!(m_allow, m_fin);
        assert_eq!(d_allow, d_fin);
        assert_eq!(
            m_allow.confusion,
            ConfusionMatrix {
                tp: 3,
                tn: 1,
                fp: 2,
                fn_: 0
            }
        );

        // Non-finite score triggers NaN ranking/loss fields while computing thresholded confusion.
        let scores_nf = [-2.0, -0.4, f64::NAN, 0.8, f64::INFINITY, f64::NEG_INFINITY];
        let (m_nf, d_nf) = evaluate_binary_classification_at_threshold_allow_nonfinite(
            &y, &scores_nf, sigma, 0.35,
        )
        .unwrap();
        assert_eq!(
            m_nf.confusion,
            ConfusionMatrix {
                tp: 1,
                tn: 1,
                fp: 2,
                fn_: 2
            }
        );
        assert!(m_nf.roc_auc.is_nan());
        assert!(m_nf.average_precision.is_nan());
        assert!(m_nf.ordinary_rmse.is_nan());
        assert!(m_nf.balanced_rmse.is_nan());
        assert!(m_nf.log_loss.is_nan());
        assert!(m_nf.brier_score.is_nan());
        assert!(d_nf.sigmoid_saturation_share.is_nan());
        assert!(!d_nf.single_class);
    }

    #[test]
    fn validate_full_run_metrics_at_threshold_checks_predictions_and_parity() {
        let y_train = [0.0, 0.0, 1.0, 1.0];
        let train_scores = [-1.5, -0.3, -0.1, 1.2];
        let y_test = [0.0, 0.0, 1.0, 1.0];
        let test_scores = [-1.2, -0.2, 0.1, 1.8];
        let sigma = 1.0;

        // Parity at threshold = 0.5 with validate_full_run_metrics.
        let (train_m_half, _) = evaluate_binary_classification_at_threshold_allow_nonfinite(
            &y_train,
            &train_scores,
            sigma,
            0.5,
        )
        .unwrap();
        let (test_m_half, _) = evaluate_binary_classification_at_threshold_allow_nonfinite(
            &y_test,
            &test_scores,
            sigma,
            0.5,
        )
        .unwrap();
        let preds_half = predict_binary_from_scores_at_threshold(&test_scores, sigma, 0.5).unwrap();
        let input_half = RunValidationInput {
            metrics: &test_m_half,
            raw_scores: &test_scores,
            saved_predictions: &preds_half,
            n_test: y_test.len(),
            reloaded_predictions: Some(&preds_half),
            last_generation: Some(5),
            expected_generations: Some(5),
            early_stopped: false,
        };
        assert!(
            validate_full_run_metrics(
                &input_half,
                Some(&train_m_half),
                Some(&train_scores),
                Some(true),
                Some(6),
            )
            .valid
        );
        assert!(
            validate_full_run_metrics_at_threshold(
                &input_half,
                Some(&train_m_half),
                Some(&train_scores),
                Some(true),
                Some(6),
                sigma,
                0.5,
            )
            .valid
        );

        // Non-0.5 threshold validation passes with matching predictions and fails on score > 0.0 mismatch.
        let thr = 0.35;
        let (train_m, _) = evaluate_binary_classification_at_threshold_allow_nonfinite(
            &y_train,
            &train_scores,
            sigma,
            thr,
        )
        .unwrap();
        let (test_m, _) = evaluate_binary_classification_at_threshold_allow_nonfinite(
            &y_test,
            &test_scores,
            sigma,
            thr,
        )
        .unwrap();
        let preds_thr = predict_binary_from_scores_at_threshold(&test_scores, sigma, thr).unwrap();
        assert_ne!(preds_thr, preds_half);

        let input_ok = RunValidationInput {
            metrics: &test_m,
            raw_scores: &test_scores,
            saved_predictions: &preds_thr,
            n_test: y_test.len(),
            reloaded_predictions: Some(&preds_thr),
            last_generation: Some(5),
            expected_generations: Some(5),
            early_stopped: false,
        };
        let ok_report = validate_full_run_metrics_at_threshold(
            &input_ok,
            Some(&train_m),
            Some(&train_scores),
            Some(true),
            Some(6),
            sigma,
            thr,
        );
        assert!(
            ok_report.valid,
            "unexpected failures: {:?}",
            ok_report.failures
        );

        // Wrong predictions (0.5 cutoff instead of 0.35) must fail thresholded validation.
        let input_bad_preds = RunValidationInput {
            saved_predictions: &preds_half,
            reloaded_predictions: Some(&preds_half),
            ..input_ok
        };
        let bad_report = validate_full_run_metrics_at_threshold(
            &input_bad_preds,
            Some(&train_m),
            Some(&train_scores),
            Some(true),
            Some(6),
            sigma,
            thr,
        );
        assert!(!bad_report.valid);
        assert!(bad_report
            .failures
            .iter()
            .any(|f| f.contains("saved_predictions differs from")));

        // Invalid threshold / sigma in validator marks invalid cleanly.
        let bad_thr_report = validate_run_metrics_at_threshold(&input_ok, sigma, 1.5);
        assert!(!bad_thr_report.valid);
    }
}
