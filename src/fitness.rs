//! Built-in scalar fitness metrics, precomputed metric evaluators, and tiled accumulators.

use crate::types::{CustomFitnessFn, FitnessKind, FitnessMetric, CLAMP_MAX, CLAMP_MIN};

#[inline(always)]
fn maybe_clamp<const CLAMP: bool>(v: f64) -> f64 {
    if CLAMP {
        v.clamp(CLAMP_MIN, CLAMP_MAX)
    } else {
        v
    }
}

#[inline]
fn assert_matching_len(name: &str, y_true: &[f64], y_pred: &[f64]) {
    assert_eq!(
        y_true.len(),
        y_pred.len(),
        "{name} requires equal slice lengths ({} != {})",
        y_true.len(),
        y_pred.len()
    );
}

#[inline]
fn reduce4(acc: [f64; 4], tail: f64) -> f64 {
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + tail
}

#[inline]
fn acc_sq_diff<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    let t_chunks = y_true.chunks_exact(4);
    let p_chunks = y_pred.chunks_exact(4);
    let t_rem = t_chunks.remainder();
    let p_rem = p_chunks.remainder();
    for (tc, pc) in t_chunks.zip(p_chunks) {
        let d0 = tc[0] - maybe_clamp::<CLAMP>(pc[0]);
        let d1 = tc[1] - maybe_clamp::<CLAMP>(pc[1]);
        let d2 = tc[2] - maybe_clamp::<CLAMP>(pc[2]);
        let d3 = tc[3] - maybe_clamp::<CLAMP>(pc[3]);
        acc[0] += d0 * d0;
        acc[1] += d1 * d1;
        acc[2] += d2 * d2;
        acc[3] += d3 * d3;
    }
    for (&yt, &yp) in t_rem.iter().zip(p_rem.iter()) {
        let d = yt - maybe_clamp::<CLAMP>(yp);
        *tail += d * d;
    }
}

#[inline]
fn sum_sq_diff(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let mut acc = [0.0_f64; 4];
    let mut tail = 0.0_f64;
    acc_sq_diff::<false>(&mut acc, &mut tail, y_true, y_pred);
    reduce4(acc, tail)
}

#[inline]
fn acc_abs_diff<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    let t_chunks = y_true.chunks_exact(4);
    let p_chunks = y_pred.chunks_exact(4);
    let t_rem = t_chunks.remainder();
    let p_rem = p_chunks.remainder();
    for (tc, pc) in t_chunks.zip(p_chunks) {
        acc[0] += (tc[0] - maybe_clamp::<CLAMP>(pc[0])).abs();
        acc[1] += (tc[1] - maybe_clamp::<CLAMP>(pc[1])).abs();
        acc[2] += (tc[2] - maybe_clamp::<CLAMP>(pc[2])).abs();
        acc[3] += (tc[3] - maybe_clamp::<CLAMP>(pc[3])).abs();
    }
    for (&yt, &yp) in t_rem.iter().zip(p_rem.iter()) {
        *tail += (yt - maybe_clamp::<CLAMP>(yp)).abs();
    }
}

#[inline]
fn acc_abs_diff_int_scalar<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    let t_chunks = y_true.chunks_exact(4);
    let p_chunks = y_pred.chunks_exact(4);
    let t_rem = t_chunks.remainder();
    let p_rem = p_chunks.remainder();
    for (tc, pc) in t_chunks.zip(p_chunks) {
        acc[0] += (tc[0] - maybe_clamp::<CLAMP>(pc[0]).round_ties_even()).abs();
        acc[1] += (tc[1] - maybe_clamp::<CLAMP>(pc[1]).round_ties_even()).abs();
        acc[2] += (tc[2] - maybe_clamp::<CLAMP>(pc[2]).round_ties_even()).abs();
        acc[3] += (tc[3] - maybe_clamp::<CLAMP>(pc[3]).round_ties_even()).abs();
    }
    for (&yt, &yp) in t_rem.iter().zip(p_rem.iter()) {
        *tail += (yt - maybe_clamp::<CLAMP>(yp).round_ties_even()).abs();
    }
}

/// SSE4.1 hardware-rounded `mae_int` accumulation (compiles `round_ties_even` to `roundpd`/`roundsd`).
///
/// # Safety
///
/// Caller must ensure the current CPU supports SSE4.1 instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn acc_abs_diff_int_sse41<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    let t_chunks = y_true.chunks_exact(4);
    let p_chunks = y_pred.chunks_exact(4);
    let t_rem = t_chunks.remainder();
    let p_rem = p_chunks.remainder();
    for (tc, pc) in t_chunks.zip(p_chunks) {
        acc[0] += (tc[0] - maybe_clamp::<CLAMP>(pc[0]).round_ties_even()).abs();
        acc[1] += (tc[1] - maybe_clamp::<CLAMP>(pc[1]).round_ties_even()).abs();
        acc[2] += (tc[2] - maybe_clamp::<CLAMP>(pc[2]).round_ties_even()).abs();
        acc[3] += (tc[3] - maybe_clamp::<CLAMP>(pc[3]).round_ties_even()).abs();
    }
    for (&yt, &yp) in t_rem.iter().zip(p_rem.iter()) {
        *tail += (yt - maybe_clamp::<CLAMP>(yp).round_ties_even()).abs();
    }
}

#[inline]
fn acc_abs_diff_int<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime CPU feature detection confirmed SSE4.1 support.
            unsafe {
                acc_abs_diff_int_sse41::<CLAMP>(acc, tail, y_true, y_pred);
            }
            return;
        }
    }
    acc_abs_diff_int_scalar::<CLAMP>(acc, tail, y_true, y_pred);
}

#[inline]
fn sum_slice_4lane(vals: &[f64]) -> f64 {
    let mut acc = [0.0_f64; 4];
    let chunks = vals.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        acc[0] += c[0];
        acc[1] += c[1];
        acc[2] += c[2];
        acc[3] += c[3];
    }
    let mut tail = 0.0_f64;
    for &v in rem {
        tail += v;
    }
    reduce4(acc, tail)
}

#[inline]
fn sum_sq_dev_4lane(vals: &[f64], mean: f64) -> f64 {
    let mut acc = [0.0_f64; 4];
    let chunks = vals.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        let d0 = c[0] - mean;
        let d1 = c[1] - mean;
        let d2 = c[2] - mean;
        let d3 = c[3] - mean;
        acc[0] += d0 * d0;
        acc[1] += d1 * d1;
        acc[2] += d2 * d2;
        acc[3] += d3 * d3;
    }
    let mut tail = 0.0_f64;
    for &v in rem {
        let d = v - mean;
        tail += d * d;
    }
    reduce4(acc, tail)
}

#[inline]
fn safe_mean_nonempty(y_true: &[f64]) -> f64 {
    let mean = sum_slice_4lane(y_true) / (y_true.len() as f64);
    if mean.is_finite() {
        return mean;
    }
    if y_true.iter().all(|v| v.is_finite()) {
        let inv_n = 1.0 / (y_true.len() as f64);
        let mut acc = [0.0_f64; 4];
        let chunks = y_true.chunks_exact(4);
        let rem = chunks.remainder();
        for c in chunks {
            acc[0] += c[0] * inv_n;
            acc[1] += c[1] * inv_n;
            acc[2] += c[2] * inv_n;
            acc[3] += c[3] * inv_n;
        }
        let mut tail = 0.0_f64;
        for &v in rem {
            tail += v * inv_n;
        }
        reduce4(acc, tail)
    } else {
        mean
    }
}

#[cold]
fn scaled_rmse_fallback(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let mut has_inf = false;
    for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
        if yt.is_nan() || yp.is_nan() || (yt - yp).is_nan() {
            return f64::NAN;
        }
        if !yt.is_finite() || !yp.is_finite() {
            has_inf = true;
        }
    }
    if has_inf {
        return f64::INFINITY;
    }

    // All inputs are finite; halving guarantees finite differences even near +/-f64::MAX.
    let mut max_half = 0.0_f64;
    for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
        let half_d = (yt * 0.5 - yp * 0.5).abs();
        if half_d > max_half {
            max_half = half_d;
        }
    }
    if max_half == 0.0 {
        return 0.0;
    }

    let mut scaled_sum_sq = 0.0_f64;
    for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
        let r = (yt * 0.5 - yp * 0.5) / max_half;
        scaled_sum_sq += r * r;
    }
    let rms_ratio = (scaled_sum_sq / (y_true.len() as f64)).sqrt();
    (max_half * rms_ratio) * 2.0
}

#[inline]
fn r2_constant_target(target: f64, y_pred: &[f64]) -> f64 {
    let mut exact = true;
    for &yp in y_pred {
        if yp.is_nan() {
            return f64::NAN;
        }
        if yp != target {
            exact = false;
        }
    }
    if exact {
        1.0
    } else {
        f64::NEG_INFINITY
    }
}

#[cold]
fn r2_scaled_fallback(y_true: &[f64], y_pred: &[f64], mean: f64) -> f64 {
    if !mean.is_finite() || y_true.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let mut pred_has_inf = false;
    for &yp in y_pred {
        if yp.is_nan() {
            return f64::NAN;
        }
        if !yp.is_finite() {
            pred_has_inf = true;
        }
    }
    if pred_has_inf {
        return f64::NEG_INFINITY;
    }

    let needs_half = y_true
        .iter()
        .zip(y_pred.iter())
        .any(|(&yt, &yp)| !(yt - yp).is_finite() || !(yt - mean).is_finite());

    let mut s_res = 0.0_f64;
    let mut s_tot = 0.0_f64;
    if needs_half {
        let half_mean = mean * 0.5;
        for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
            let half_yt = yt * 0.5;
            s_res = s_res.max((half_yt - yp * 0.5).abs());
            s_tot = s_tot.max((half_yt - half_mean).abs());
        }
    } else {
        for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
            s_res = s_res.max((yt - yp).abs());
            s_tot = s_tot.max((yt - mean).abs());
        }
    }

    if s_tot == 0.0 {
        return if s_res == 0.0 { 1.0 } else { f64::NEG_INFINITY };
    }
    if s_res == 0.0 {
        return 1.0;
    }

    let mut sum_res = 0.0_f64;
    let mut sum_tot = 0.0_f64;
    if needs_half {
        let half_mean = mean * 0.5;
        for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
            let half_yt = yt * 0.5;
            let r = (half_yt - yp * 0.5) / s_res;
            let d = (half_yt - half_mean) / s_tot;
            sum_res += r * r;
            sum_tot += d * d;
        }
    } else {
        for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
            let r = (yt - yp) / s_res;
            let d = (yt - mean) / s_tot;
            sum_res += r * r;
            sum_tot += d * d;
        }
    }

    let sr = s_res / s_tot;
    1.0 - (sr * sr) * (sum_res / sum_tot)
}

/// Mean Squared Error (MSE), returning `NaN` on empty slices.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
#[must_use]
pub fn mse(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_matching_len("mse", y_true, y_pred);
    if y_true.is_empty() {
        return f64::NAN;
    }
    sum_sq_diff(y_true, y_pred) / (y_true.len() as f64)
}

/// Root Mean Squared Error (RMSE), returning `NaN` on empty slices.
///
/// Uses overflow-safe rescaling when finite residuals exceed `sqrt(f64::MAX)` so large
/// finite predictions retain a finite RMSE gradient instead of overflowing to `+inf`.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
#[must_use]
pub fn rmse(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_matching_len("rmse", y_true, y_pred);
    if y_true.is_empty() {
        return f64::NAN;
    }
    let sum_sq = sum_sq_diff(y_true, y_pred);
    if sum_sq.is_finite() {
        (sum_sq / (y_true.len() as f64)).sqrt()
    } else {
        scaled_rmse_fallback(y_true, y_pred)
    }
}

/// Mean Absolute Error (MAE), returning `NaN` on empty slices.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
#[must_use]
pub fn mae(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_matching_len("mae", y_true, y_pred);
    if y_true.is_empty() {
        return f64::NAN;
    }
    let mut acc = [0.0_f64; 4];
    let mut tail = 0.0_f64;
    acc_abs_diff::<false>(&mut acc, &mut tail, y_true, y_pred);
    reduce4(acc, tail) / (y_true.len() as f64)
}

/// Mean Absolute Error after rounding predictions with round-half-to-even,
/// matching PyTorch `torch.round`.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
#[must_use]
pub fn mae_int(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_matching_len("mae_int", y_true, y_pred);
    if y_true.is_empty() {
        return f64::NAN;
    }
    let mut acc = [0.0_f64; 4];
    let mut tail = 0.0_f64;
    acc_abs_diff_int::<false>(&mut acc, &mut tail, y_true, y_pred);
    reduce4(acc, tail) / (y_true.len() as f64)
}

/// Elementwise signed errors `y_true[i] - y_pred[i]`.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
#[must_use]
pub fn signed_errors(y_true: &[f64], y_pred: &[f64]) -> Vec<f64> {
    assert_matching_len("signed_errors", y_true, y_pred);
    y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&yt, &yp)| yt - yp)
        .collect()
}

/// Coefficient of determination (`R^2 = 1 - ss_res / ss_tot`).
///
/// Returns `NaN` on empty slices. When all targets in `y_true` are finite and identical
/// (zero variance), returns `1.0` for an exact prediction (`y_pred == y_true`, matching
/// scikit-learn and preventing `-inf > NaN` selection inversion), `NaN` if any prediction
/// is `NaN`, and `-inf` otherwise. Falls back to overflow-safe rescaling when finite
/// squared sums overflow `f64::MAX`.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
#[must_use]
pub fn r2_score(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_matching_len("r2_score", y_true, y_pred);
    if y_true.is_empty() {
        return f64::NAN;
    }

    let first = y_true[0];
    if first.is_finite() && y_true.iter().all(|&v| v == first) {
        return r2_constant_target(first, y_pred);
    }

    let mean = safe_mean_nonempty(y_true);
    let mut acc_res = [0.0_f64; 4];
    let mut acc_tot = [0.0_f64; 4];
    let t_chunks = y_true.chunks_exact(4);
    let p_chunks = y_pred.chunks_exact(4);
    let t_rem = t_chunks.remainder();
    let p_rem = p_chunks.remainder();
    for (tc, pc) in t_chunks.zip(p_chunks) {
        let e0 = tc[0] - pc[0];
        let e1 = tc[1] - pc[1];
        let e2 = tc[2] - pc[2];
        let e3 = tc[3] - pc[3];
        acc_res[0] += e0 * e0;
        acc_res[1] += e1 * e1;
        acc_res[2] += e2 * e2;
        acc_res[3] += e3 * e3;

        let d0 = tc[0] - mean;
        let d1 = tc[1] - mean;
        let d2 = tc[2] - mean;
        let d3 = tc[3] - mean;
        acc_tot[0] += d0 * d0;
        acc_tot[1] += d1 * d1;
        acc_tot[2] += d2 * d2;
        acc_tot[3] += d3 * d3;
    }
    let mut tail_res = 0.0_f64;
    let mut tail_tot = 0.0_f64;
    for (&yt, &yp) in t_rem.iter().zip(p_rem.iter()) {
        let e = yt - yp;
        let d = yt - mean;
        tail_res += e * e;
        tail_tot += d * d;
    }
    let ss_res = reduce4(acc_res, tail_res);
    let ss_tot = reduce4(acc_tot, tail_tot);
    if ss_res.is_finite() && ss_tot.is_finite() && ss_tot > 0.0 {
        1.0 - (ss_res / ss_tot)
    } else {
        r2_scaled_fallback(y_true, y_pred, mean)
    }
}

/// Dispatches evaluation to a built-in metric or user-provided custom callback.
///
/// # Panics
///
/// Built-in metrics panic if `y_true.len() != y_pred.len()`.
#[must_use]
pub fn evaluate_fitness(metric: &FitnessMetric, y_true: &[f64], y_pred: &[f64]) -> f64 {
    match metric {
        FitnessMetric::Builtin(FitnessKind::Rmse) => rmse(y_true, y_pred),
        FitnessMetric::Builtin(FitnessKind::Mse) => mse(y_true, y_pred),
        FitnessMetric::Builtin(FitnessKind::Mae) => mae(y_true, y_pred),
        FitnessMetric::Builtin(FitnessKind::MaeInt) => mae_int(y_true, y_pred),
        FitnessMetric::Builtin(FitnessKind::R2) => r2_score(y_true, y_pred),
        FitnessMetric::Custom { func, .. } => func(y_true, y_pred),
    }
}

/// Fitness metric with target-side invariants (e.g. `R2` `mean` and `ss_tot`) precomputed once
/// per target vector so repeated population evaluations avoid redundant scans of `y_true`.
#[derive(Clone, Copy)]
pub(crate) enum PreparedMetric<'a> {
    Rmse,
    Mse,
    Mae,
    MaeInt,
    R2 {
        mean: f64,
        ss_tot: f64,
        is_constant: bool,
    },
    Custom(&'a CustomFitnessFn),
}

impl<'a> PreparedMetric<'a> {
    /// Precomputes target statistics for `metric` against `y_true`.
    #[must_use]
    pub(crate) fn prepare(metric: &'a FitnessMetric, y_true: &[f64]) -> Self {
        match metric {
            FitnessMetric::Builtin(FitnessKind::Rmse) => Self::Rmse,
            FitnessMetric::Builtin(FitnessKind::Mse) => Self::Mse,
            FitnessMetric::Builtin(FitnessKind::Mae) => Self::Mae,
            FitnessMetric::Builtin(FitnessKind::MaeInt) => Self::MaeInt,
            FitnessMetric::Builtin(FitnessKind::R2) => {
                if y_true.is_empty() {
                    return Self::R2 {
                        mean: f64::NAN,
                        ss_tot: f64::NAN,
                        is_constant: false,
                    };
                }
                let first = y_true[0];
                if first.is_finite() && y_true.iter().all(|&v| v == first) {
                    return Self::R2 {
                        mean: first,
                        ss_tot: 0.0,
                        is_constant: true,
                    };
                }
                let mean = safe_mean_nonempty(y_true);
                let ss_tot_raw = sum_sq_dev_4lane(y_true, mean);
                let ss_tot = if ss_tot_raw.is_finite() {
                    ss_tot_raw
                } else if mean.is_finite() && y_true.iter().all(|v| v.is_finite()) {
                    // Signal overflow-safe rescaling fallback to `evaluate` / `TiledFitnessAcc`.
                    f64::INFINITY
                } else {
                    f64::NAN
                };
                Self::R2 {
                    mean,
                    ss_tot,
                    is_constant: false,
                }
            }
            FitnessMetric::Custom { func, .. } => Self::Custom(func),
        }
    }

    /// Evaluates the prepared metric against `y_true` and `y_pred`.
    #[must_use]
    pub(crate) fn evaluate(&self, y_true: &[f64], y_pred: &[f64]) -> f64 {
        match *self {
            Self::Rmse => rmse(y_true, y_pred),
            Self::Mse => mse(y_true, y_pred),
            Self::Mae => mae(y_true, y_pred),
            Self::MaeInt => mae_int(y_true, y_pred),
            Self::R2 {
                mean,
                ss_tot,
                is_constant,
            } => {
                assert_matching_len("r2_score", y_true, y_pred);
                if y_true.is_empty() {
                    return f64::NAN;
                }
                if is_constant {
                    return r2_constant_target(mean, y_pred);
                }
                if ss_tot.is_finite() && ss_tot > 0.0 {
                    let ss_res = sum_sq_diff(y_true, y_pred);
                    if ss_res.is_finite() {
                        return 1.0 - (ss_res / ss_tot);
                    }
                }
                r2_scaled_fallback(y_true, y_pred, mean)
            }
            Self::Custom(func) => func(y_true, y_pred),
        }
    }

    /// Returns `true` when this metric can be accumulated incrementally over L1-resident tiles.
    #[must_use]
    pub(crate) fn supports_tiled_eval(&self) -> bool {
        !matches!(self, Self::Custom(_))
    }
}

#[derive(Debug, Clone)]
enum TiledAccState {
    Rmse {
        acc: [f64; 4],
        tail: f64,
    },
    Mse {
        acc: [f64; 4],
        tail: f64,
    },
    Mae {
        acc: [f64; 4],
        tail: f64,
    },
    MaeInt {
        acc: [f64; 4],
        tail: f64,
    },
    R2Constant {
        target: f64,
        has_nan: bool,
        all_exact: bool,
    },
    R2 {
        ss_tot: f64,
        acc: [f64; 4],
        tail: f64,
    },
    Unsupported,
}

/// Streaming 4-lane SIMD accumulator for fused L1-tiled fitness evaluation.
///
/// For any multiple-of-4 tile size (such as `TILE = 256`), accumulates in the exact same
/// 4-lane order as the full-slice built-in metrics, preserving bit-for-bit parity.
#[derive(Debug, Clone)]
pub(crate) struct TiledFitnessAcc {
    state: TiledAccState,
}

impl TiledFitnessAcc {
    /// Creates a zero-initialized accumulator matching `metric`.
    #[must_use]
    pub(crate) fn new(metric: &PreparedMetric<'_>) -> Self {
        let state = match *metric {
            PreparedMetric::Rmse => TiledAccState::Rmse {
                acc: [0.0; 4],
                tail: 0.0,
            },
            PreparedMetric::Mse => TiledAccState::Mse {
                acc: [0.0; 4],
                tail: 0.0,
            },
            PreparedMetric::Mae => TiledAccState::Mae {
                acc: [0.0; 4],
                tail: 0.0,
            },
            PreparedMetric::MaeInt => TiledAccState::MaeInt {
                acc: [0.0; 4],
                tail: 0.0,
            },
            PreparedMetric::R2 {
                mean,
                ss_tot,
                is_constant,
            } => {
                if is_constant {
                    TiledAccState::R2Constant {
                        target: mean,
                        has_nan: false,
                        all_exact: true,
                    }
                } else {
                    TiledAccState::R2 {
                        ss_tot,
                        acc: [0.0; 4],
                        tail: 0.0,
                    }
                }
            }
            PreparedMetric::Custom(_) => TiledAccState::Unsupported,
        };
        Self { state }
    }

    #[inline]
    fn push_tile_impl<const CLAMP: bool>(&mut self, name: &str, y_true: &[f64], y_pred: &[f64]) {
        assert_matching_len(name, y_true, y_pred);
        match &mut self.state {
            TiledAccState::Rmse { acc, tail }
            | TiledAccState::Mse { acc, tail }
            | TiledAccState::R2 { acc, tail, .. } => {
                acc_sq_diff::<CLAMP>(acc, tail, y_true, y_pred);
            }
            TiledAccState::Mae { acc, tail } => {
                acc_abs_diff::<CLAMP>(acc, tail, y_true, y_pred);
            }
            TiledAccState::MaeInt { acc, tail } => {
                acc_abs_diff_int::<CLAMP>(acc, tail, y_true, y_pred);
            }
            TiledAccState::R2Constant {
                target,
                has_nan,
                all_exact,
            } => {
                for &yp in y_pred {
                    let v = maybe_clamp::<CLAMP>(yp);
                    if v.is_nan() {
                        *has_nan = true;
                    } else if v != *target {
                        *all_exact = false;
                    }
                }
            }
            TiledAccState::Unsupported => {}
        }
    }

    /// Accumulates one matching slice tile `(y_true, y_pred)` into this accumulator.
    #[inline]
    pub(crate) fn push_tile(&mut self, y_true: &[f64], y_pred: &[f64]) {
        self.push_tile_impl::<false>("TiledFitnessAcc::push_tile", y_true, y_pred);
    }

    /// Accumulates one matching slice tile after clamping each prediction in registers to
    /// `[CLAMP_MIN, CLAMP_MAX]`.
    ///
    /// Numerically bit-identical to clamping `unclamped_pred` into a temporary buffer and calling
    /// [`Self::push_tile`], without temporary buffer allocation or stack zero-initialization.
    #[inline]
    pub(crate) fn push_clamped_tile(&mut self, y_true: &[f64], unclamped_pred: &[f64]) {
        self.push_tile_impl::<true>("TiledFitnessAcc::push_clamped_tile", y_true, unclamped_pred);
    }

    /// Finalizes the accumulated metric over `n` total samples.
    ///
    /// Returns `None` if the metric is unsupported or requires overflow/non-finite fallback
    /// via [`PreparedMetric::evaluate`] over the full slices.
    #[must_use]
    pub(crate) fn finish(self, n: usize) -> Option<f64> {
        if matches!(self.state, TiledAccState::Unsupported) {
            return None;
        }
        if n == 0 {
            return Some(f64::NAN);
        }
        match self.state {
            TiledAccState::Mse { acc, tail } => Some(reduce4(acc, tail) / (n as f64)),
            TiledAccState::Rmse { acc, tail } => {
                let sum_sq = reduce4(acc, tail);
                if sum_sq.is_finite() {
                    Some((sum_sq / (n as f64)).sqrt())
                } else {
                    None
                }
            }
            TiledAccState::Mae { acc, tail } | TiledAccState::MaeInt { acc, tail } => {
                Some(reduce4(acc, tail) / (n as f64))
            }
            TiledAccState::R2Constant {
                has_nan, all_exact, ..
            } => {
                if has_nan {
                    Some(f64::NAN)
                } else if all_exact {
                    Some(1.0)
                } else {
                    Some(f64::NEG_INFINITY)
                }
            }
            TiledAccState::R2 { ss_tot, acc, tail } => {
                let ss_res = reduce4(acc, tail);
                if ss_tot.is_finite() && ss_tot > 0.0 && ss_res.is_finite() {
                    Some(1.0 - (ss_res / ss_tot))
                } else {
                    None
                }
            }
            TiledAccState::Unsupported => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mse_rmse_mae_match_exact_values() {
        let y_true = [1.0, 2.0, 3.0, 4.0];
        let y_pred = [1.0, 3.0, 1.0, 4.0];
        // Errors: 0, -1, 2, 0 -> sq: 0, 1, 4, 0 -> mse = 1.25, mae = 0.75
        assert!((mse(&y_true, &y_pred) - 1.25).abs() < 1e-12);
        assert!((rmse(&y_true, &y_pred) - 1.25_f64.sqrt()).abs() < 1e-12);
        assert!((mae(&y_true, &y_pred) - 0.75).abs() < 1e-12);
        assert_eq!(signed_errors(&y_true, &y_pred), vec![0.0, -1.0, 2.0, 0.0]);
    }

    #[test]
    fn rmse_is_overflow_safe_and_preserves_non_finite_semantics() {
        assert!((rmse(&[0.0], &[1e200]) - 1e200).abs() <= 1e186);
        assert!((rmse(&[0.0, 0.0], &[3e200, 4e200]) - (5e200 / 2.0_f64.sqrt())).abs() <= 1e186);
        assert!((rmse(&[1e308, 0.0, 0.0, 0.0], &[-1e308, 0.0, 0.0, 0.0]) - 1e308).abs() <= 1e294);
        assert!(rmse(&[f64::INFINITY, 0.0], &[f64::INFINITY, 0.0]).is_nan());
        assert!(rmse(&[0.0, 1.0], &[f64::NAN, 1.0]).is_nan());
        assert_eq!(rmse(&[f64::INFINITY, 0.0], &[0.0, 0.0]), f64::INFINITY);
    }

    #[test]
    fn mae_int_uses_bankers_rounding() {
        // 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -1.5 -> -2
        let y_true = [0.0, 2.0, 2.0, -2.0];
        let y_pred = [0.5, 1.5, 2.5, -1.5];
        assert_eq!(mae_int(&y_true, &y_pred), 0.0);

        // Compare against naive half-away-from-zero where 2.5 would round to 3.0
        let y_true2 = [3.0];
        let y_pred2 = [2.5];
        assert_eq!(mae_int(&y_true2, &y_pred2), 1.0);

        // Verify parity across SIMD chunks + tail
        let yt_long = [0.0, 2.0, 2.0, -2.0, 3.0, -4.0, 0.0];
        let yp_long = [0.5, 1.5, 2.5, -1.5, 2.5, -3.5, -0.5];
        assert!((mae_int(&yt_long, &yp_long) - 1.0 / 7.0).abs() < 1e-15);
    }

    #[test]
    fn r2_score_handles_perfect_mean_and_worse_predictions() {
        let y_true = [1.0, 2.0, 3.0, 4.0];
        assert!((r2_score(&y_true, &y_true) - 1.0).abs() < 1e-12);
        assert!(r2_score(&y_true, &[2.5, 2.5, 2.5, 2.5]).abs() < 1e-12);
        assert!(r2_score(&y_true, &[4.0, 3.0, 2.0, 1.0]) < 0.0);

        // Exact constant target follows scikit-learn convention: 1.0 for perfect fit, -inf otherwise, NaN on NaN pred.
        let constant = [3.0, 3.0, 3.0];
        assert_eq!(r2_score(&constant, &constant), 1.0);
        assert_eq!(r2_score(&constant, &[3.0, 4.0, 3.0]), f64::NEG_INFINITY);
        assert!(r2_score(&constant, &[3.0, f64::NAN, 4.0]).is_nan());

        // Non-binary-exact constant target must not suffer ULP drift in ss_tot.
        let tenth = [0.1, 0.1, 0.1];
        assert_eq!(r2_score(&tenth, &tenth), 1.0);
        assert_eq!(r2_score(&tenth, &[0.2, 0.1, 0.1]), f64::NEG_INFINITY);

        // Overflow-safe R2 on large finite targets/predictions.
        let big_t = [1e200, 2e200, 3e200];
        let big_p = [1e200, 2.5e200, 3e200];
        assert!((r2_score(&big_t, &big_p) - 0.875).abs() < 1e-12);
        assert_eq!(r2_score(&big_t, &big_t), 1.0);
        assert_eq!(r2_score(&big_t, &[1e200, f64::INFINITY, 3e200]), f64::NEG_INFINITY);
        assert!(r2_score(&big_t, &[1e200, f64::NAN, 3e200]).is_nan());

        // Extreme opposite-sign targets where yt - yp overflows f64::MAX.
        assert!((r2_score(&[1e308, -1e308], &[-1e308, 1e308]) - (-3.0)).abs() < 1e-12);
    }

    #[test]
    fn empty_slices_return_nan_or_empty() {
        assert!(mse(&[], &[]).is_nan());
        assert!(rmse(&[], &[]).is_nan());
        assert!(mae(&[], &[]).is_nan());
        assert!(mae_int(&[], &[]).is_nan());
        assert!(r2_score(&[], &[]).is_nan());
        assert!(signed_errors(&[], &[]).is_empty());
    }

    #[test]
    fn evaluate_fitness_dispatches_builtin_and_custom() {
        let y_true = [2.0, 4.0];
        let y_pred = [1.0, 2.0];
        assert_eq!(
            evaluate_fitness(&FitnessMetric::from(FitnessKind::Mse), &y_true, &y_pred),
            mse(&y_true, &y_pred)
        );
        assert_eq!(
            evaluate_fitness(&FitnessMetric::from(FitnessKind::Rmse), &y_true, &y_pred),
            rmse(&y_true, &y_pred)
        );
        assert_eq!(
            evaluate_fitness(&FitnessMetric::from(FitnessKind::Mae), &y_true, &y_pred),
            mae(&y_true, &y_pred)
        );
        assert_eq!(
            evaluate_fitness(&FitnessMetric::from(FitnessKind::MaeInt), &y_true, &y_pred),
            mae_int(&y_true, &y_pred)
        );
        assert_eq!(
            evaluate_fitness(&FitnessMetric::from(FitnessKind::R2), &y_true, &y_pred),
            r2_score(&y_true, &y_pred)
        );

        let custom = FitnessMetric::custom("max_abs", |yt, yp| {
            yt.iter()
                .zip(yp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
        });
        assert_eq!(evaluate_fitness(&custom, &y_true, &y_pred), 2.0);
    }

    #[test]
    fn prepared_metric_and_tiled_acc_match_builtins_bit_for_bit() {
        let n = 519usize;
        let y_true: Vec<f64> = (0..n).map(|i| (i as f64) * 0.37 - 50.0).collect();
        let y_pred: Vec<f64> = (0..n)
            .map(|i| (i as f64) * 0.35 - 48.5 + if i % 3 == 0 { 0.5 } else { -0.25 })
            .collect();

        for kind in [
            FitnessKind::Rmse,
            FitnessKind::Mse,
            FitnessKind::Mae,
            FitnessKind::MaeInt,
            FitnessKind::R2,
        ] {
            let metric = FitnessMetric::from(kind);
            let prepared = PreparedMetric::prepare(&metric, &y_true);
            assert!(prepared.supports_tiled_eval());

            let full = evaluate_fitness(&metric, &y_true, &y_pred);
            let prep_val = prepared.evaluate(&y_true, &y_pred);
            assert_eq!(
                full.to_bits(),
                prep_val.to_bits(),
                "PreparedMetric::evaluate bit mismatch for {kind:?}"
            );

            let mut acc = TiledFitnessAcc::new(&prepared);
            for (tc, pc) in y_true.chunks(256).zip(y_pred.chunks(256)) {
                acc.push_tile(tc, pc);
            }
            let tiled = acc.finish(n).expect("finite inputs must finish tiled");
            assert_eq!(
                full.to_bits(),
                tiled.to_bits(),
                "TiledFitnessAcc bit mismatch for {kind:?}"
            );
        }

        // Overflow fallback triggers `None` on TiledFitnessAcc for RMSE and R2, then `evaluate` recovers exact value.
        let big_t = [1e200, 2e200, 3e200];
        let big_p = [1e200, 2.5e200, 3e200];
        for kind in [FitnessKind::Rmse, FitnessKind::R2] {
            let metric = FitnessMetric::from(kind);
            let prepared = PreparedMetric::prepare(&metric, &big_t);
            let mut acc = TiledFitnessAcc::new(&prepared);
            acc.push_tile(&big_t, &big_p);
            assert!(acc.finish(big_t.len()).is_none());
            assert_eq!(
                prepared.evaluate(&big_t, &big_p).to_bits(),
                evaluate_fitness(&metric, &big_t, &big_p).to_bits()
            );
        }

        // Constant target works directly in TiledFitnessAcc without fallback.
        let const_t = [0.1, 0.1, 0.1, 0.1, 0.1];
        let r2_metric = FitnessMetric::from(FitnessKind::R2);
        let prep_const = PreparedMetric::prepare(&r2_metric, &const_t);
        let mut acc_ok = TiledFitnessAcc::new(&prep_const);
        acc_ok.push_tile(&const_t, &const_t);
        assert_eq!(acc_ok.finish(const_t.len()), Some(1.0));
        let mut acc_bad = TiledFitnessAcc::new(&prep_const);
        acc_bad.push_tile(&const_t, &[0.1, 0.2, 0.1, 0.1, 0.1]);
        assert_eq!(acc_bad.finish(const_t.len()), Some(f64::NEG_INFINITY));

        // Custom metric disables tiled evaluation cleanly.
        let custom = FitnessMetric::custom("sum", |yt, yp| {
            yt.iter().zip(yp.iter()).map(|(a, b)| a + b).sum()
        });
        let prep_custom = PreparedMetric::prepare(&custom, &y_true);
        assert!(!prep_custom.supports_tiled_eval());
        assert_eq!(prep_custom.evaluate(&[1.0, 2.0], &[3.0, 4.0]), 10.0);
        let acc_custom = TiledFitnessAcc::new(&prep_custom);
        assert!(acc_custom.finish(2).is_none());
    }

    #[test]
    fn push_clamped_tile_matches_preclamped_push_tile_bit_for_bit() {
        let n = 519usize;
        let y_true: Vec<f64> = (0..n).map(|i| (i as f64) * 1.5 - 200.0).collect();
        let unclamped: Vec<f64> = (0..n)
            .map(|i| match i % 7 {
                0 => 5e14,
                1 => -5e14,
                2 => f64::INFINITY,
                3 => f64::NEG_INFINITY,
                4 => (i as f64) + 0.5,
                5 => -(i as f64) - 0.5,
                _ => (i as f64) * 0.75 - 100.0,
            })
            .collect();
        let clamped: Vec<f64> = unclamped
            .iter()
            .map(|&v| v.clamp(CLAMP_MIN, CLAMP_MAX))
            .collect();

        for kind in [
            FitnessKind::Rmse,
            FitnessKind::Mse,
            FitnessKind::Mae,
            FitnessKind::MaeInt,
            FitnessKind::R2,
        ] {
            let metric = FitnessMetric::from(kind);
            let prepared = PreparedMetric::prepare(&metric, &y_true);

            let mut acc_pre = TiledFitnessAcc::new(&prepared);
            let mut acc_fused = TiledFitnessAcc::new(&prepared);
            for ((tc, cc), uc) in y_true
                .chunks(256)
                .zip(clamped.chunks(256))
                .zip(unclamped.chunks(256))
            {
                acc_pre.push_tile(tc, cc);
                acc_fused.push_clamped_tile(tc, uc);
            }

            let expected = acc_pre.finish(n).expect("clamped finite tile finishes");
            let actual = acc_fused.finish(n).expect("fused clamped tile finishes");
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "push_clamped_tile bit mismatch for {kind:?}"
            );
        }

        // Verify constant-target R2 with clamping (including +Inf -> CLAMP_MAX and NaN propagation).
        let const_max = [CLAMP_MAX; 5];
        let r2_metric = FitnessMetric::from(FitnessKind::R2);
        let r2_const = PreparedMetric::prepare(&r2_metric, &const_max);
        let mut acc_exact = TiledFitnessAcc::new(&r2_const);
        acc_exact.push_clamped_tile(&const_max, &[CLAMP_MAX, 2e12, 1e30, f64::INFINITY, CLAMP_MAX]);
        assert_eq!(acc_exact.finish(const_max.len()), Some(1.0));

        let mut acc_nan = TiledFitnessAcc::new(&r2_const);
        acc_nan.push_clamped_tile(&const_max, &[CLAMP_MAX, f64::NAN, CLAMP_MAX, CLAMP_MAX, CLAMP_MAX]);
        assert!(acc_nan.finish(const_max.len()).unwrap().is_nan());

        // Verify NaN propagation through clamped MaeInt / Mse.
        let mae_int_metric = FitnessMetric::from(FitnessKind::MaeInt);
        let mae_int_prep = PreparedMetric::prepare(&mae_int_metric, &y_true[..5]);
        let mut acc_mi = TiledFitnessAcc::new(&mae_int_prep);
        acc_mi.push_clamped_tile(&y_true[..5], &[1.5, f64::INFINITY, f64::NAN, -2e12, 0.5]);
        assert!(acc_mi.finish(5).unwrap().is_nan());
    }
}
