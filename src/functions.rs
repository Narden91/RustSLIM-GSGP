use crate::types::FunctionOp;

/// Denominator magnitude threshold below which protected division returns `1.0`.
pub const PROTECTED_DIV_THRESHOLD: f64 = 0.001;

/// Protected scalar division matching Python `slim_gsgp.utils.utils.protected_div`.
///
/// Returns `x1 / x2` when `|x2| > 0.001`, otherwise `1.0`.
#[inline]
pub fn protected_div_scalar(x1: f64, x2: f64) -> f64 {
    if x2.abs() > PROTECTED_DIV_THRESHOLD {
        x1 / x2
    } else {
        1.0
    }
}

/// Applies a binary GP operator to two scalars without clamping.
#[inline]
pub fn apply_op_scalar(op: FunctionOp, x1: f64, x2: f64) -> f64 {
    match op {
        FunctionOp::Add => x1 + x2,
        FunctionOp::Subtract => x1 - x2,
        FunctionOp::Multiply => x1 * x2,
        FunctionOp::Divide => protected_div_scalar(x1, x2),
    }
}

/// Clamps a scalar value to `[lower, upper]`, propagating `NaN`.
///
/// # Panics
///
/// Panics if `lower > upper` or if either bound is `NaN`.
#[inline]
pub fn bound_value(val: f64, lower: f64, upper: f64) -> f64 {
    val.clamp(lower, upper)
}

/// Clamps every element of `vals` in place to `[lower, upper]`.
///
/// # Panics
///
/// Panics if `lower > upper` or if either bound is `NaN`.
#[inline]
pub fn clamp_slice_in_place(vals: &mut [f64], lower: f64, upper: f64) {
    assert!(
        lower <= upper,
        "clamp bounds must satisfy lower <= upper and not be NaN (got {lower}, {upper})"
    );
    for v in vals {
        *v = v.clamp(lower, upper);
    }
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))`.
///
/// Short-circuits inputs where IEEE-754 `f64` saturates bit-identically to `1.0` (`x >= 37.0`)
/// or underflows to `0.0` (`x <= -746.0`), avoiding costly libm `exp` calls on clamped extremes.
#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 37.0 {
        1.0
    } else if x <= -746.0 {
        0.0
    } else if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Elementwise arithmetic mean `(x1[i] + x2[i]) / 2.0`, matching Python `mean_`.
///
/// # Panics
///
/// Panics if `x1.len() != x2.len()`.
pub fn mean_slice(x1: &[f64], x2: &[f64]) -> Vec<f64> {
    assert_eq!(
        x1.len(),
        x2.len(),
        "mean_slice requires equal slice lengths ({} != {})",
        x1.len(),
        x2.len()
    );
    x1.iter()
        .zip(x2.iter())
        .map(|(&a, &b)| (a + b) * 0.5)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CLAMP_MAX, CLAMP_MIN};

    #[test]
    fn protected_div_respects_threshold_and_signs() {
        assert!((protected_div_scalar(6.0, 2.0) - 3.0).abs() < 1e-12);
        assert!((protected_div_scalar(6.0, -2.0) + 3.0).abs() < 1e-12);
        assert_eq!(protected_div_scalar(5.0, 0.0), 1.0);
        assert_eq!(protected_div_scalar(5.0, 0.001), 1.0);
        assert_eq!(protected_div_scalar(5.0, -0.001), 1.0);
        assert_eq!(protected_div_scalar(5.0, 0.0005), 1.0);
        assert_eq!(protected_div_scalar(5.0, f64::NAN), 1.0);
        assert!((protected_div_scalar(1.0, 0.002) - 500.0).abs() < 1e-12);
    }

    #[test]
    fn apply_op_scalar_covers_all_ops() {
        assert_eq!(apply_op_scalar(FunctionOp::Add, 2.0, 3.0), 5.0);
        assert_eq!(apply_op_scalar(FunctionOp::Subtract, 2.0, 3.0), -1.0);
        assert_eq!(apply_op_scalar(FunctionOp::Multiply, 2.0, 3.0), 6.0);
        assert_eq!(apply_op_scalar(FunctionOp::Divide, 6.0, 3.0), 2.0);
        assert_eq!(apply_op_scalar(FunctionOp::Divide, 6.0, 0.0), 1.0);
    }

    #[test]
    fn bound_and_clamp_handle_infinities_and_nan() {
        assert_eq!(bound_value(f64::INFINITY, CLAMP_MIN, CLAMP_MAX), CLAMP_MAX);
        assert_eq!(
            bound_value(f64::NEG_INFINITY, CLAMP_MIN, CLAMP_MAX),
            CLAMP_MIN
        );
        assert!(bound_value(f64::NAN, CLAMP_MIN, CLAMP_MAX).is_nan());

        let mut vals = [-5.0, 0.5, 10.0, f64::INFINITY, f64::NAN];
        clamp_slice_in_place(&mut vals, -1.0, 2.0);
        assert_eq!(vals[..4], [-1.0, 0.5, 2.0, 2.0]);
        assert!(vals[4].is_nan());
    }

    #[test]
    fn sigmoid_is_stable_at_extremes() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-15);
        assert!((sigmoid(1.0) + sigmoid(-1.0) - 1.0).abs() < 1e-15);
        assert_eq!(sigmoid(1000.0), 1.0);
        assert_eq!(sigmoid(-1000.0), 0.0);
        assert_eq!(sigmoid(f64::INFINITY), 1.0);
        assert_eq!(sigmoid(f64::NEG_INFINITY), 0.0);
        assert!(sigmoid(f64::NAN).is_nan());

        // Verify bit-for-bit IEEE-754 parity with the unguarded formula across saturation edges.
        for x in [
            -1e12_f64, -746.0, -745.5, -745.0, -37.0, -1.0, -0.0, 0.0, 1.0, 36.5, 36.73, 37.0,
            37.5, 1e12,
        ] {
            let reference = if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                let e = x.exp();
                e / (1.0 + e)
            };
            assert_eq!(
                sigmoid(x).to_bits(),
                reference.to_bits(),
                "sigmoid bit mismatch at x={x}"
            );
        }
    }

    #[test]
    fn mean_slice_computes_elementwise_average() {
        assert_eq!(mean_slice(&[1.0, -4.0, 10.0], &[3.0, 4.0, 0.0]), vec![2.0, 0.0, 5.0]);
        assert!(mean_slice(&[], &[]).is_empty());
    }
}
