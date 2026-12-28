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

const SHA256_INIT: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

#[inline]
fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, chunk) in block.chunks_exact(4).enumerate() {
        w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    for i in 16..64 {
        let w15 = w[i - 15];
        let w2 = w[i - 2];
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Computes the FIPS 180-4 SHA-256 digest of `data` as a 32-byte array.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_INIT;
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let mut block = [0u8; 64];
        block.copy_from_slice(chunk);
        sha256_compress(&mut state, &block);
    }

    let rem = chunks.remainder();
    let mut block = [0u8; 64];
    block[..rem.len()].copy_from_slice(rem);
    block[rem.len()] = 0x80;

    if rem.len() >= 56 {
        sha256_compress(&mut state, &block);
        block = [0u8; 64];
    }

    let bit_len = (data.len() as u64).wrapping_mul(8);
    block[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &block);

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Computes the FIPS 180-4 SHA-256 digest of `data` as a 64-character lowercase hexadecimal string.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha256_bytes(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Derives a deterministic 31-bit seed from `canonical_json` using SHA-256.
///
/// Computes `h = sha256_bytes(canonical_json.as_bytes())` and extracts the most-significant
/// 31 bits of the first four big-endian digest bytes:
/// `u64::from(u32::from_be_bytes([h[0], h[1], h[2], h[3]]) >> 1)`.
/// The returned value is always in `0..=(2^31 - 1)` (`0..=2_147_483_647`).
#[must_use]
pub fn derive_model_seed_31bit(canonical_json: &str) -> u64 {
    let h = sha256_bytes(canonical_json.as_bytes());
    u64::from(u32::from_be_bytes([h[0], h[1], h[2], h[3]]) >> 1)
}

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

fn validate_scores_match(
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
    let counts = validate_binary_targets("y_true", y_true, require_both_classes)?;
    for (idx, &s) in scores.iter().enumerate() {
        if !s.is_finite() {
            return Err(SlimError::InvalidInput(format!(
                "scores must contain only finite numbers, found {s} at index {idx}"
            )));
        }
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
    validate_sigma(sigma)?;
    let _ = validate_scores_match(y_true, raw_scores, false)?;

    let mut sum_sq = 0.0_f64;
    for (&y, &s) in y_true.iter().zip(raw_scores.iter()) {
        let p = sigmoid(sigma * s);
        let d = p - y;
        sum_sq += d * d;
    }
    Ok((sum_sq / (y_true.len() as f64)).sqrt())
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

fn build_binary_metrics_and_diagnostics(
    y_true: &[f64],
    raw_scores: &[f64],
    sigma: f64,
    confusion: ConfusionMatrix,
    saturated: usize,
) -> Result<(BinaryMetrics, ClassificationDiagnostics)> {
    let sensitivity = confusion.sensitivity();
    let specificity = confusion.specificity();
    let precision = confusion.precision();
    let accuracy = confusion.accuracy();
    let balanced_accuracy = confusion.balanced_accuracy();
    let f1 = confusion.f1();
    let macro_f1 = confusion.macro_f1();
    let mcc = confusion.mcc();

    let roc_auc = roc_auc_score(y_true, raw_scores)?;
    let average_precision = average_precision_score(y_true, raw_scores)?;
    let ordinary_rmse = ordinary_sigmoid_rmse_scores(y_true, raw_scores, sigma)?;
    let balanced_rmse = balanced_sigmoid_rmse_scores(y_true, raw_scores, sigma)?;
    let log_loss = log_loss_scores(y_true, raw_scores, sigma)?;
    let brier_score = brier_score_scores(y_true, raw_scores, sigma)?;

    let metrics = BinaryMetrics {
        balanced_accuracy,
        accuracy,
        roc_auc,
        average_precision,
        f1,
        macro_f1,
        mcc,
        sensitivity,
        specificity,
        precision,
        confusion,
        ordinary_rmse,
        balanced_rmse,
        log_loss,
        brier_score,
    };

    let diagnostics = ClassificationDiagnostics {
        single_class: predicts_one_class(&confusion),
        sigmoid_saturation_share: (saturated as f64) / (raw_scores.len() as f64),
    };

    Ok((metrics, diagnostics))
}

fn evaluate_binary_classification_finite(
    y_true: &[f64],
    raw_scores: &[f64],
    sigma: f64,
) -> Result<(BinaryMetrics, ClassificationDiagnostics)> {
    let mut tp = 0usize;
    let mut tn = 0usize;
    let mut fp = 0usize;
    let mut fn_ = 0usize;
    let mut saturated = 0usize;

    for (&y, &score) in y_true.iter().zip(raw_scores.iter()) {
        let pred_pos = score > 0.0;
        let true_pos = y == 1.0;
        match (true_pos, pred_pos) {
            (true, true) => tp += 1,
            (false, false) => tn += 1,
            (false, true) => fp += 1,
            (true, false) => fn_ += 1,
        }
        if (sigma * score).abs() > 10.0 {
            saturated += 1;
        }
    }

    let confusion = ConfusionMatrix { tp, tn, fp, fn_ };
    build_binary_metrics_and_diagnostics(y_true, raw_scores, sigma, confusion, saturated)
}

fn evaluate_binary_classification_at_threshold_finite(
    y_true: &[f64],
    raw_scores: &[f64],
    sigma: f64,
    threshold: f64,
) -> Result<(BinaryMetrics, ClassificationDiagnostics)> {
    let mut tp = 0usize;
    let mut tn = 0usize;
    let mut fp = 0usize;
    let mut fn_ = 0usize;
    let mut saturated = 0usize;

    for (&y, &score) in y_true.iter().zip(raw_scores.iter()) {
        let pred_pos = sigmoid(sigma * score) > threshold;
        let true_pos = y == 1.0;
        match (true_pos, pred_pos) {
            (true, true) => tp += 1,
            (false, false) => tn += 1,
            (false, true) => fp += 1,
            (true, false) => fn_ += 1,
        }
        if (sigma * score).abs() > 10.0 {
            saturated += 1;
        }
    }

    let confusion = ConfusionMatrix { tp, tn, fp, fn_ };
    build_binary_metrics_and_diagnostics(y_true, raw_scores, sigma, confusion, saturated)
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
    validate_sigma(sigma)?;
    let _ = validate_scores_match(y_true, raw_scores, true)?;
    validate_threshold(threshold)?;
    evaluate_binary_classification_at_threshold_finite(y_true, raw_scores, sigma, threshold)
}

/// Evaluates binary classification metrics and diagnostics using strict
/// `sigmoid(sigma * score) > threshold` classification, tolerating non-finite `raw_scores`
/// so callers can persist artifacts and route the run through
/// [`validate_run_metrics_at_threshold`] / [`validate_full_run_metrics_at_threshold`] as
/// `INVALID_METRICS`.
///
/// When all elements of `raw_scores` are finite, returns the exact same result as
/// [`evaluate_binary_classification_at_threshold`]. When any element of `raw_scores` is
/// `NaN` or `±Inf`, computes thresholded confusion-matrix metrics under
/// `sigmoid(sigma * score) > threshold` and sets non-finite-sensitive fields (`roc_auc`,
/// `average_precision`, `ordinary_rmse`, `balanced_rmse`, `log_loss`, `brier_score`, and
/// `sigmoid_saturation_share`) to `f64::NAN`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `sigma` is non-finite or `<= 0.0`, `threshold` is
/// non-finite or outside `[0.0, 1.0]`, `y_true` and `raw_scores` differ in length, or
/// `y_true` is not a non-empty two-class `{0.0, 1.0}` slice.
pub fn evaluate_binary_classification_at_threshold_allow_nonfinite(
    y_true: &[f64],
    raw_scores: &[f64],
    sigma: f64,
    threshold: f64,
) -> Result<(BinaryMetrics, ClassificationDiagnostics)> {
    validate_sigma(sigma)?;
    validate_threshold(threshold)?;
    if y_true.len() != raw_scores.len() {
        return Err(SlimError::InvalidInput(format!(
            "length mismatch: y_true has {} elements, scores has {} elements",
            y_true.len(),
            raw_scores.len()
        )));
    }
    let _ = validate_binary_targets("y_true", y_true, true)?;

    if raw_scores.iter().all(|s| s.is_finite()) {
        return evaluate_binary_classification_at_threshold_finite(
            y_true, raw_scores, sigma, threshold,
        );
    }

    let mut tp = 0usize;
    let mut tn = 0usize;
    let mut fp = 0usize;
    let mut fn_ = 0usize;

    for (&y, &score) in y_true.iter().zip(raw_scores.iter()) {
        let pred_pos = sigmoid(sigma * score) > threshold;
        let true_pos = y == 1.0;
        match (true_pos, pred_pos) {
            (true, true) => tp += 1,
            (false, false) => tn += 1,
            (false, true) => fp += 1,
            (true, false) => fn_ += 1,
        }
    }

    let confusion = ConfusionMatrix { tp, tn, fp, fn_ };
    let metrics = BinaryMetrics {
        balanced_accuracy: confusion.balanced_accuracy(),
        accuracy: confusion.accuracy(),
        roc_auc: f64::NAN,
        average_precision: f64::NAN,
        f1: confusion.f1(),
        macro_f1: confusion.macro_f1(),
        mcc: confusion.mcc(),
        sensitivity: confusion.sensitivity(),
        specificity: confusion.specificity(),
        precision: confusion.precision(),
        confusion,
        ordinary_rmse: f64::NAN,
        balanced_rmse: f64::NAN,
        log_loss: f64::NAN,
        brier_score: f64::NAN,
    };

    let diagnostics = ClassificationDiagnostics {
        single_class: predicts_one_class(&confusion),
        sigmoid_saturation_share: f64::NAN,
    };

    Ok((metrics, diagnostics))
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
    validate_sigma(sigma)?;
    let _ = validate_scores_match(y_true, raw_scores, true)?;
    evaluate_binary_classification_finite(y_true, raw_scores, sigma)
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
    validate_sigma(sigma)?;
    if y_true.len() != raw_scores.len() {
        return Err(SlimError::InvalidInput(format!(
            "length mismatch: y_true has {} elements, scores has {} elements",
            y_true.len(),
            raw_scores.len()
        )));
    }
    let _ = validate_binary_targets("y_true", y_true, true)?;

    if raw_scores.iter().all(|s| s.is_finite()) {
        return evaluate_binary_classification_finite(y_true, raw_scores, sigma);
    }

    let mut tp = 0usize;
    let mut tn = 0usize;
    let mut fp = 0usize;
    let mut fn_ = 0usize;

    for (&y, &score) in y_true.iter().zip(raw_scores.iter()) {
        let pred_pos = score > 0.0;
        let true_pos = y == 1.0;
        match (true_pos, pred_pos) {
            (true, true) => tp += 1,
            (false, false) => tn += 1,
            (false, true) => fp += 1,
            (true, false) => fn_ += 1,
        }
    }

    let confusion = ConfusionMatrix { tp, tn, fp, fn_ };
    let sensitivity = confusion.sensitivity();
    let specificity = confusion.specificity();
    let precision = confusion.precision();
    let accuracy = confusion.accuracy();
    let balanced_accuracy = confusion.balanced_accuracy();
    let f1 = confusion.f1();
    let macro_f1 = confusion.macro_f1();
    let mcc = confusion.mcc();

    let metrics = BinaryMetrics {
        balanced_accuracy,
        accuracy,
        roc_auc: f64::NAN,
        average_precision: f64::NAN,
        f1,
        macro_f1,
        mcc,
        sensitivity,
        specificity,
        precision,
        confusion,
        ordinary_rmse: f64::NAN,
        balanced_rmse: f64::NAN,
        log_loss: f64::NAN,
        brier_score: f64::NAN,
    };

    let diagnostics = ClassificationDiagnostics {
        single_class: predicts_one_class(&confusion),
        sigmoid_saturation_share: f64::NAN,
    };

    Ok((metrics, diagnostics))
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

fn check_metrics_finite(prefix: &str, m: &BinaryMetrics, failures: &mut Vec<String>) {
    let metric_fields = [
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
    ];
    for (field, val) in metric_fields {
        if !val.is_finite() {
            failures.push(format!("{prefix} '{field}' is non-finite ({val})"));
        }
    }
}

fn check_scores_finite(name: &str, scores: &[f64], failures: &mut Vec<String>) {
    let mut non_finite_scores = 0usize;
    let mut first_non_finite_idx = None;
    for (idx, &s) in scores.iter().enumerate() {
        if !s.is_finite() {
            non_finite_scores += 1;
            if first_non_finite_idx.is_none() {
                first_non_finite_idx = Some(idx);
            }
        }
    }
    if let Some(first_idx) = first_non_finite_idx {
        failures.push(format!(
            "{name} contains {non_finite_scores} non-finite value(s) (first at index {first_idx})"
        ));
    }
}

fn validate_run_metrics_inner(
    input: &RunValidationInput<'_>,
    threshold_rule: Option<(f64, f64)>,
) -> RunValidationReport {
    let mut failures = Vec::new();
    let m = input.metrics;

    // 1. All metrics and raw scores are finite.
    check_metrics_finite("metric", m, &mut failures);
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
    let valid_threshold_rule = match threshold_rule {
        Some((sigma, threshold)) => {
            let mut ok = true;
            if let Err(err) = validate_sigma(sigma) {
                failures.push(err.to_string());
                ok = false;
            }
            if let Err(err) = validate_threshold(threshold) {
                failures.push(err.to_string());
                ok = false;
            }
            ok
        }
        None => true,
    };
    if input.saved_predictions.len() != input.raw_scores.len() {
        failures.push(format!(
            "saved_predictions length ({}) does not match raw_scores length ({})",
            input.saved_predictions.len(),
            input.raw_scores.len()
        ));
    } else if valid_threshold_rule {
        let mut mismatch_count = 0usize;
        let mut first_mismatch = None;
        let mut saved_pos_count = 0usize;
        for (idx, (&score, &pred)) in input
            .raw_scores
            .iter()
            .zip(input.saved_predictions.iter())
            .enumerate()
        {
            if pred == 1 {
                saved_pos_count += 1;
            }
            let expected = match threshold_rule {
                Some((sigma, threshold)) => u8::from(sigmoid(sigma * score) > threshold),
                None => u8::from(score > 0.0),
            };
            if pred != expected {
                mismatch_count += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some((idx, score, pred, expected));
                }
            }
        }
        if let Some((idx, score, pred, expected)) = first_mismatch {
            match threshold_rule {
                Some((sigma, threshold)) => failures.push(format!(
                    "saved_predictions differs from (sigmoid({sigma} * score) > {threshold}) at {mismatch_count} index(es) (first at index {idx}: score={score}, saved={pred}, expected={expected})"
                )),
                None => failures.push(format!(
                    "saved_predictions differs from (score > 0.0) at {mismatch_count} index(es) (first at index {idx}: score={score}, saved={pred}, expected={expected})"
                )),
            }
        } else if total == input.n_test && input.raw_scores.len() == input.n_test {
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

    // 6. If expected_generations is Some(exp), check last_generation against exp (or <= exp on early stop).
    if let Some(exp) = input.expected_generations {
        if input.early_stopped {
            match input.last_generation {
                Some(last) if last <= exp => {}
                _ => failures.push(format!(
                    "last_generation ({:?}) must be <= expected_generations ({exp}) for early-stopped run",
                    input.last_generation
                )),
            }
        } else if input.last_generation != Some(exp) {
            failures.push(format!(
                "last_generation ({:?}) does not equal expected_generations ({exp})",
                input.last_generation
            ));
        }
    }

    RunValidationReport {
        valid: failures.is_empty(),
        failures,
    }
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
    validate_run_metrics_inner(input, None)
}

/// Verifies all Section 9 `INVALID_METRICS` invariants for a completed classification run
/// using strict `sigmoid(sigma * score) > threshold` thresholding.
#[must_use]
pub fn validate_run_metrics_at_threshold(
    input: &RunValidationInput<'_>,
    sigma: f64,
    threshold: f64,
) -> RunValidationReport {
    validate_run_metrics_inner(input, Some((sigma, threshold)))
}

fn validate_full_run_metrics_inner(
    test_input: &RunValidationInput<'_>,
    train_metrics: Option<&BinaryMetrics>,
    train_scores: Option<&[f64]>,
    per_gen_finite: Option<bool>,
    per_gen_row_count: Option<usize>,
    threshold_rule: Option<(f64, f64)>,
) -> RunValidationReport {
    let mut report = validate_run_metrics_inner(test_input, threshold_rule);

    if let Some(tm) = train_metrics {
        check_metrics_finite("train_metrics", tm, &mut report.failures);
    }
    if let Some(ts) = train_scores {
        check_scores_finite("train_scores", ts, &mut report.failures);
    }
    if let Some(finite) = per_gen_finite {
        if !finite {
            report
                .failures
                .push("per_gen log contains non-finite values".into());
        }
    }
    if let (Some(row_count), Some(exp)) = (per_gen_row_count, test_input.expected_generations) {
        let expected_rows = if test_input.early_stopped {
            test_input
                .last_generation
                .filter(|&lg| lg <= exp)
                .map(|lg| lg.saturating_add(1))
        } else {
            Some(exp.saturating_add(1))
        };
        if let Some(expected_rows) = expected_rows {
            if row_count != expected_rows {
                report.failures.push(format!(
                    "per_gen_row_count ({row_count}) does not equal expected rows ({expected_rows})"
                ));
            }
        }
    }

    report.valid = report.failures.is_empty();
    report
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
    validate_full_run_metrics_inner(
        test_input,
        train_metrics,
        train_scores,
        per_gen_finite,
        per_gen_row_count,
        None,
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
    validate_full_run_metrics_inner(
        test_input,
        train_metrics,
        train_scores,
        per_gen_finite,
        per_gen_row_count,
        Some((sigma, threshold)),
    )
}

fn check_regression_metrics_finite(
    prefix: &str,
    m: &RegressionMetrics,
    failures: &mut Vec<String>,
) {
    let metric_fields = [
        ("rmse", m.rmse),
        ("mse", m.mse),
        ("mae", m.mae),
        ("mae_int", m.mae_int),
        ("r2", m.r2),
    ];
    for (field, val) in metric_fields {
        if !val.is_finite() {
            failures.push(format!("{prefix} '{field}' is non-finite ({val})"));
        }
    }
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
        } else {
            let mut mismatch_count = 0usize;
            let mut first_mismatch = None;
            for (idx, (&a, &b)) in test_preds.iter().zip(reloaded.iter()).enumerate() {
                if a.to_bits() != b.to_bits() {
                    mismatch_count += 1;
                    if first_mismatch.is_none() {
                        first_mismatch = Some((idx, a, b));
                    }
                }
            }
            if let Some((idx, expected, actual)) = first_mismatch {
                failures.push(format!(
                    "reloaded_preds differs bit-for-bit from test_preds at {mismatch_count} index(es) (first at index {idx}: test={expected}, reloaded={actual})"
                ));
            }
        }
    }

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

    if let Some(finite) = per_gen_finite {
        if !finite {
            failures.push("per_gen log contains non-finite values".into());
        }
    }

    if let Some(exp_rows) = expected_per_gen_rows {
        if per_gen_row_count != Some(exp_rows) {
            failures.push(format!(
                "per_gen_row_count ({per_gen_row_count:?}) does not equal expected_per_gen_rows ({exp_rows})"
            ));
        }
    }

    RunValidationReport {
        valid: failures.is_empty(),
        failures,
    }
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
    if !test_fraction.is_finite() || test_fraction <= 0.0 || test_fraction >= 1.0 {
        return Err(SlimError::InvalidInput(format!(
            "test_fraction must be strictly between 0 and 1, got {test_fraction}"
        )));
    }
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
    test_indices.sort_unstable();

    let mut train_indices = Vec::with_capacity(y.len() - test_indices.len());
    train_indices.extend_from_slice(&class0[n_test_0..]);
    train_indices.extend_from_slice(&class1[n_test_1..]);
    train_indices.sort_unstable();

    let split_hash = compute_split_hash(&train_indices, &test_indices)?;
    let split = StratifiedSplit {
        dataset: dataset.to_owned(),
        split_seed,
        n_samples: y.len(),
        train_indices,
        test_indices,
        split_hash,
    };
    split.verify_split()?;
    Ok(split)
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
    if !test_fraction.is_finite() || test_fraction <= 0.0 || test_fraction >= 1.0 {
        return Err(SlimError::InvalidInput(format!(
            "test_fraction must be strictly between 0 and 1, got {test_fraction}"
        )));
    }

    let n_test = (((n_samples as f64) * test_fraction)
        .round()
        .clamp(1.0, (n_samples - 1) as f64) as usize)
        .clamp(1, n_samples - 1);

    let mut indices: Vec<usize> = (0..n_samples).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(split_seed);
    indices.shuffle(&mut rng);

    let mut test_indices = indices[..n_test].to_vec();
    test_indices.sort_unstable();

    let mut train_indices = indices[n_test..].to_vec();
    train_indices.sort_unstable();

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

/// Returns the scale for a fitted column: `1.0` when `sigma` is within the rounding error of
/// the mean (`n * eps * |mean|`, the constant-feature bound of scikit-learn), else `sigma`.
fn scale_or_one(sigma: f64, mean: f64, n: f64) -> f64 {
    if sigma <= n * f64::EPSILON * mean.abs() {
        1.0
    } else {
        sigma
    }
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
        let n_rows_f = x_train.n_rows() as f64;
        let mut means = Vec::with_capacity(n_cols);
        let mut stds = Vec::with_capacity(n_cols);

        for c in 0..n_cols {
            let col = x_train.col(c);
            if !col.iter().all(|v| v.is_finite()) {
                return Err(SlimError::InvalidInput(format!(
                    "x_train column {c} contains non-finite values"
                )));
            }
            let first = col[0];
            if col.iter().all(|&v| v == first) {
                means.push(first);
                stds.push(1.0);
                continue;
            }
            let raw_mean = col.iter().sum::<f64>() / n_rows_f;
            let mean = if raw_mean.is_finite() {
                raw_mean
            } else {
                col.iter().map(|&v| v / n_rows_f).sum::<f64>()
            };
            let sigma = std_dev(col);
            if !mean.is_finite() || !sigma.is_finite() {
                return Err(SlimError::InvalidInput(format!(
                    "failed to compute finite statistics for column {c}"
                )));
            }
            means.push(mean);
            stds.push(scale_or_one(sigma, mean, n_rows_f));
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
            let mean = self.means[c];
            let sigma = self.stds[c];
            if !mean.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
                return Err(SlimError::InvalidInput(format!(
                    "invalid StandardScaler parameters at column {c} (mean={mean}, std={sigma})"
                )));
            }
            for (r, &v) in x.col(c).iter().enumerate() {
                if !v.is_finite() {
                    return Err(SlimError::InvalidInput(format!(
                        "input matrix contains non-finite value {v} at ({r}, {c})"
                    )));
                }
                let scaled = (v - mean) / sigma;
                if !scaled.is_finite() {
                    return Err(SlimError::InvalidInput(format!(
                        "standardized output is non-finite ({scaled}) at ({r}, {c})"
                    )));
                }
                data.push(scaled);
            }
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
        if !y_train.iter().all(|v| v.is_finite()) {
            return Err(SlimError::InvalidInput(
                "y_train contains non-finite values".into(),
            ));
        }
        let first = y_train[0];
        if y_train.iter().all(|&v| v == first) {
            return Ok(Self {
                mean: first,
                std: 1.0,
            });
        }
        let n_f = y_train.len() as f64;
        let raw_mean = y_train.iter().sum::<f64>() / n_f;
        let mean = if raw_mean.is_finite() {
            raw_mean
        } else {
            y_train.iter().map(|&v| v / n_f).sum::<f64>()
        };
        let sigma = std_dev(y_train);
        if !mean.is_finite() || !sigma.is_finite() {
            return Err(SlimError::InvalidInput(
                "failed to compute finite statistics for y_train".into(),
            ));
        }
        Ok(Self {
            mean,
            std: scale_or_one(sigma, mean, n_f),
        })
    }

    fn validate_params(&self) -> Result<()> {
        if !self.mean.is_finite() || !self.std.is_finite() || self.std <= 0.0 {
            return Err(SlimError::InvalidInput(format!(
                "invalid TargetScaler parameters (mean={}, std={})",
                self.mean, self.std
            )));
        }
        Ok(())
    }

    /// Standardizes target values `y` via `(v - mean) / std`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if scaler parameters are invalid, if `y` has any
    /// non-finite entry, or if any standardized value overflows to non-finite.
    pub fn transform(&self, y: &[f64]) -> Result<Vec<f64>> {
        self.validate_params()?;
        let mut out = Vec::with_capacity(y.len());
        for (i, &v) in y.iter().enumerate() {
            if !v.is_finite() {
                return Err(SlimError::InvalidInput(format!(
                    "target vector contains non-finite value {v} at index {i}"
                )));
            }
            let scaled = (v - self.mean) / self.std;
            if !scaled.is_finite() {
                return Err(SlimError::InvalidInput(format!(
                    "standardized target is non-finite ({scaled}) at index {i}"
                )));
            }
            out.push(scaled);
        }
        Ok(out)
    }

    /// Maps standardized predictions back to original target units via `mean + std * z`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if scaler parameters are invalid or any input/output
    /// value is non-finite.
    pub fn inverse_transform(&self, z: &[f64]) -> Result<Vec<f64>> {
        self.validate_params()?;
        let mut out = Vec::with_capacity(z.len());
        for (i, &v) in z.iter().enumerate() {
            if !v.is_finite() {
                return Err(SlimError::InvalidInput(format!(
                    "standardized prediction contains non-finite value {v} at index {i}"
                )));
            }
            let orig = self.mean + self.std * v;
            if !orig.is_finite() {
                return Err(SlimError::InvalidInput(format!(
                    "inverse-transformed prediction is non-finite ({orig}) at index {i}"
                )));
            }
            out.push(orig);
        }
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
