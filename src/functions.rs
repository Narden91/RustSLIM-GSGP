//! Scalar and vectorized mathematical primitives used by GP, GSGP, and SLIM-GSGP.

use crate::types::{FunctionOp, CLAMP_MAX, CLAMP_MIN};

/// Denominator magnitude threshold below which protected division returns `1.0`.
pub const PROTECTED_DIV_THRESHOLD: f64 = 0.001;

/// Returns `true` when protected division divides by `x2` instead of returning `1.0`.
///
/// A `NaN` denominator is not safe, because `NaN > threshold` is `false`.
#[inline(always)]
pub(crate) fn is_safe_divisor(x2: f64) -> bool {
    x2.abs() > PROTECTED_DIV_THRESHOLD
}

/// Protected scalar division.
///
/// Returns `x1 / x2` when `|x2| > 0.001`, otherwise `1.0` (including when `x2` is `NaN`).
#[inline]
#[must_use]
pub fn protected_div_scalar(x1: f64, x2: f64) -> f64 {
    let ok = is_safe_divisor(x2);
    let num = if ok { x1 } else { 1.0 };
    let den = if ok { x2 } else { 1.0 };
    num / den
}

/// Applies a binary GP operator to two scalars without clamping.
#[inline]
#[must_use]
pub fn apply_op_scalar(op: FunctionOp, x1: f64, x2: f64) -> f64 {
    match op {
        FunctionOp::Add => x1 + x2,
        FunctionOp::Subtract => x1 - x2,
        FunctionOp::Multiply => x1 * x2,
        FunctionOp::Divide => protected_div_scalar(x1, x2),
    }
}

/// Applies a binary GP operator to two scalars and clamps like `ExprNode::eval`.
#[inline]
pub(crate) fn apply_op_scalar_clamped(op: FunctionOp, x1: f64, x2: f64) -> f64 {
    apply_op_scalar(op, x1, x2).clamp(CLAMP_MIN, CLAMP_MAX)
}

/// Clamps a scalar value to `[lower, upper]`, propagating `NaN`.
///
/// # Panics
///
/// Panics if `lower > upper` or if either bound is `NaN`.
#[inline]
#[must_use]
pub fn bound_value(val: f64, lower: f64, upper: f64) -> f64 {
    val.clamp(lower, upper)
}

/// Returns `true` on `x86_64` CPUs supporting both AVX2 and FMA3 at runtime.
#[inline(always)]
pub(crate) fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Bit-exact IEEE-754 clamp on 4 `f64` lanes (`x.clamp(lo, hi)`).
///
/// Places `x` in the second operand of both `_mm256_min_pd` and `_mm256_max_pd` so `NaN`
/// propagates as `NaN` and `-0.0`/`+0.0` sign bits match Rust's `f64::clamp` identically.
///
/// # Safety
///
/// Caller must ensure the current CPU supports `avx2` and `fma`, and `lo <= hi` (neither `NaN`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn clamp_vec_avx2(
    x: std::arch::x86_64::__m256d,
    lo: std::arch::x86_64::__m256d,
    hi: std::arch::x86_64::__m256d,
) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::{_mm256_max_pd, _mm256_min_pd};
    _mm256_max_pd(lo, _mm256_min_pd(hi, x))
}

/// AVX2+FMA 2x-unrolled in-place slice clamp (`vals[i] = vals[i].clamp(lower, upper)`).
///
/// # Safety
///
/// Caller must ensure the current CPU supports `avx2` and `fma`, and `lower <= upper` (neither `NaN`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn clamp_slice_in_place_avx2(vals: &mut [f64], lower: f64, upper: f64) {
    use std::arch::x86_64::{_mm256_loadu_pd, _mm256_set1_pd, _mm256_storeu_pd};
    let n = vals.len();
    let ptr = vals.as_mut_ptr();
    let lo = _mm256_set1_pd(lower);
    let hi = _mm256_set1_pd(upper);
    let mut i = 0usize;
    while i + 8 <= n {
        let x0 = _mm256_loadu_pd(ptr.add(i));
        let x1 = _mm256_loadu_pd(ptr.add(i + 4));
        _mm256_storeu_pd(ptr.add(i), clamp_vec_avx2(x0, lo, hi));
        _mm256_storeu_pd(ptr.add(i + 4), clamp_vec_avx2(x1, lo, hi));
        i += 8;
    }
    while i + 4 <= n {
        let x0 = _mm256_loadu_pd(ptr.add(i));
        _mm256_storeu_pd(ptr.add(i), clamp_vec_avx2(x0, lo, hi));
        i += 4;
    }
    while i < n {
        *ptr.add(i) = (*ptr.add(i)).clamp(lower, upper);
        i += 1;
    }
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
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support, and
            // the assertion above verified `lower <= upper` (neither NaN).
            unsafe {
                clamp_slice_in_place_avx2(vals, lower, upper);
            }
            return;
        }
    }
    for v in vals {
        *v = v.clamp(lower, upper);
    }
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))`.
///
/// Short-circuits inputs where IEEE-754 `f64` saturates bit-identically to `1.0` (`x >= 37.0`)
/// or underflows to `0.0` (`x <= -746.0`), avoiding costly libm `exp` calls on clamped extremes.
#[inline]
#[must_use]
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

/// Applies the logistic sigmoid `1 / (1 + exp(-x))` to every element of `vals` in place.
///
/// Uses a branchless AVX2+FMA 4-wide Cody-Waite + Estrin polynomial kernel on `x86_64` when
/// supported at runtime (max absolute error `<= 2e-15`). Lanes with `x >= 37.0` saturate to
/// `1.0`, lanes with `x <= -708.0` flush to `0.0` (max error `<= 3.31e-308`), and `NaN`
/// propagates as `NaN`. The result for an element depends only on its own value, not on its
/// position or its neighbours, so it is the same for any slice length, tiling or thread count.
/// It can differ by a few ulp between CPUs with and without AVX2+FMA, because the fallback is
/// the scalar [`sigmoid`].
#[inline]
pub fn sigmoid_slice_in_place(vals: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
            unsafe {
                sigmoid_slice_avx2_fma(vals);
            }
            return;
        }
    }
    for v in vals {
        *v = sigmoid(*v);
    }
}

/// Computes `sigmoid(maybe_clamp(src[i]) * sigma)` into `dst` using the vectorized sigmoid kernel.
///
/// When `CLAMP` is `true`, each element of `src` is clamped to `[CLAMP_MIN, CLAMP_MAX]` before
/// scaling by `sigma`, matching register-clamped tiled fitness evaluation.
///
/// # Panics
///
/// Panics if `src.len() != dst.len()`.
#[inline]
pub(crate) fn scaled_sigmoid_clamped_into<const CLAMP: bool>(
    src: &[f64],
    sigma: f64,
    dst: &mut [f64],
) {
    assert_eq!(
        src.len(),
        dst.len(),
        "scaled_sigmoid_clamped_into requires equal slice lengths ({} != {})",
        src.len(),
        dst.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support, and
            // `src.len() == dst.len()` was just asserted.
            unsafe {
                scaled_sigmoid_clamped_into_avx2::<CLAMP>(src, sigma, dst);
            }
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let v = if CLAMP {
            s.clamp(CLAMP_MIN, CLAMP_MAX)
        } else {
            s
        };
        *d = sigmoid(v * sigma);
    }
}

/// Computes `sigmoid(src[i] * sigma)` into `dst` using the vectorized sigmoid kernel.
///
/// # Panics
///
/// Panics if `src.len() != dst.len()`.
#[inline]
pub(crate) fn scaled_sigmoid_slice_into(src: &[f64], sigma: f64, dst: &mut [f64]) {
    scaled_sigmoid_clamped_into::<false>(src, sigma, dst);
}

/// Branchless AVX2+FMA 4-wide logistic sigmoid over one `__m256d` register.
///
/// Matches the degree-12 Estrin fast path bit-for-bit on `(-708.0, 37.0)`, saturates `x >= 37.0`
/// (including `+Inf`) to `1.0`, flushes `x <= -708.0` (including `-Inf`) to `+0.0`, and
/// propagates `NaN`.
///
/// # Safety
///
/// Caller must ensure the current CPU supports both `avx2` and `fma` instructions.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn sigmoid_vec_avx2(x: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_andnot_pd, _mm256_blendv_pd, _mm256_castsi256_pd, _mm256_cmp_pd,
        _mm256_cvtepi32_epi64, _mm256_cvtpd_epi32, _mm256_div_pd, _mm256_fmadd_pd,
        _mm256_fnmadd_pd, _mm256_mul_pd, _mm256_round_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_slli_epi64, _mm256_sub_pd, _mm_add_epi32, _mm_set1_epi32, _CMP_GE_OQ, _CMP_LE_OQ,
        _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
    };

    const INV_LN2: f64 = std::f64::consts::LOG2_E;
    // Two-part Cody-Waite split of ln(2): ln2_hi + ln2_lo = ln(2) to ~110 bits.
    // Computed at runtime via f64::from_bits for MSRV 1.80 compatibility.
    const LN2_HI_BITS: u64 = 0x3fe6_2e42_fefa_39ef;
    const LN2_LO_BITS: u64 = 0x3c7a_bc9e_3b39_803f;

    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let lo_bound = _mm256_set1_pd(-708.0);
    let hi_bound = _mm256_set1_pd(37.0);
    let ln2_hi = _mm256_set1_pd(f64::from_bits(LN2_HI_BITS));
    let ln2_lo = _mm256_set1_pd(f64::from_bits(LN2_LO_BITS));
    let bias = _mm_set1_epi32(1023);

    let z = _mm256_sub_pd(zero, x);
    let k = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_pd(
        z,
        _mm256_set1_pd(INV_LN2),
    ));
    let r = _mm256_fnmadd_pd(k, ln2_lo, _mm256_fnmadd_pd(k, ln2_hi, z));

    // Estrin degree-12 polynomial evaluation for exp(r) on |r| <= ln(2)/2 (trunc <= 1.7e-16).
    let r2 = _mm256_mul_pd(r, r);
    let r4 = _mm256_mul_pd(r2, r2);
    let r8 = _mm256_mul_pd(r4, r4);

    let p01 = _mm256_add_pd(one, r);
    let p23 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 6.0), r, _mm256_set1_pd(0.5));
    let p45 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 120.0), r, _mm256_set1_pd(1.0 / 24.0));
    let p67 = _mm256_fmadd_pd(
        _mm256_set1_pd(1.0 / 5_040.0),
        r,
        _mm256_set1_pd(1.0 / 720.0),
    );
    let p89 = _mm256_fmadd_pd(
        _mm256_set1_pd(1.0 / 362_880.0),
        r,
        _mm256_set1_pd(1.0 / 40_320.0),
    );
    let p1011 = _mm256_fmadd_pd(
        _mm256_set1_pd(1.0 / 39_916_800.0),
        r,
        _mm256_set1_pd(1.0 / 3_628_800.0),
    );

    let p03 = _mm256_fmadd_pd(p23, r2, p01);
    let p47 = _mm256_fmadd_pd(p67, r2, p45);
    let p1012 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 479_001_600.0), r2, p1011);

    let p07 = _mm256_fmadd_pd(p47, r4, p03);
    let p812 = _mm256_fmadd_pd(p1012, r2, p89);
    let poly = _mm256_fmadd_pd(p812, r8, p07);

    let ki = _mm256_cvtpd_epi32(k);
    let exp_i64 = _mm256_cvtepi32_epi64(_mm_add_epi32(ki, bias));
    let pow2k = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(exp_i64));

    let exp_neg_x = _mm256_mul_pd(poly, pow2k);
    let sig = _mm256_div_pd(one, _mm256_add_pd(one, exp_neg_x));

    // Branchless endpoint saturation eliminates TAGE branch mispredict cliffs on extreme tree outputs.
    let is_hi = _mm256_cmp_pd::<_CMP_GE_OQ>(x, hi_bound);
    let is_lo = _mm256_cmp_pd::<_CMP_LE_OQ>(x, lo_bound);
    _mm256_andnot_pd(is_lo, _mm256_blendv_pd(sig, one, is_hi))
}

/// Branchless AVX2+FMA 4-wide logistic sigmoid kernel over `vals` in place.
///
/// # Safety
///
/// Caller must ensure the current CPU supports both `avx2` and `fma` instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn sigmoid_slice_avx2_fma(vals: &mut [f64]) {
    use std::arch::x86_64::{_mm256_loadu_pd, _mm256_storeu_pd};

    let n = vals.len();
    let ptr = vals.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        let s = sigmoid_vec_avx2(_mm256_loadu_pd(ptr.add(i)));
        _mm256_storeu_pd(ptr.add(i), s);
        i += 4;
    }
    if i < n {
        let rem = n - i;
        let mut pad = [0.0_f64; 4];
        pad[..rem].copy_from_slice(&vals[i..]);
        let s = sigmoid_vec_avx2(_mm256_loadu_pd(pad.as_ptr()));
        _mm256_storeu_pd(pad.as_mut_ptr(), s);
        vals[i..].copy_from_slice(&pad[..rem]);
    }
}

/// Single-pass AVX2+FMA `dst[i] = sigmoid(maybe_clamp(src[i]) * sigma)` with zero intermediate write.
///
/// # Safety
///
/// Caller must ensure the current CPU supports both `avx2` and `fma`, and `src.len() == dst.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn scaled_sigmoid_clamped_into_avx2<const CLAMP: bool>(
    src: &[f64],
    sigma: f64,
    dst: &mut [f64],
) {
    use std::arch::x86_64::{_mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd};

    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let vs = _mm256_set1_pd(sigma);
    let mut i = 0usize;
    while i + 4 <= n {
        let mut x = _mm256_loadu_pd(sp.add(i));
        if CLAMP {
            x = clamp_vec_avx2(x, lo, hi);
        }
        let s = sigmoid_vec_avx2(_mm256_mul_pd(x, vs));
        _mm256_storeu_pd(dp.add(i), s);
        i += 4;
    }
    if i < n {
        let rem = n - i;
        let mut pad = [0.0_f64; 4];
        pad[..rem].copy_from_slice(&src[i..]);
        let mut x = _mm256_loadu_pd(pad.as_ptr());
        if CLAMP {
            x = clamp_vec_avx2(x, lo, hi);
        }
        let s = sigmoid_vec_avx2(_mm256_mul_pd(x, vs));
        _mm256_storeu_pd(pad.as_mut_ptr(), s);
        dst[i..].copy_from_slice(&pad[..rem]);
    }
}

/// Elementwise arithmetic mean `(x1[i] + x2[i]) / 2.0`.
///
/// Computes `a * 0.5 + b * 0.5` to avoid intermediate overflow when `|a + b| > f64::MAX`.
///
/// # Panics
///
/// Panics if `x1.len() != x2.len()`.
#[must_use]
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
        .map(|(&a, &b)| a * 0.5 + b * 0.5)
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
        assert_eq!(protected_div_scalar(5.0, -0.0), 1.0);
        assert_eq!(protected_div_scalar(5.0, 0.001), 1.0);
        assert_eq!(protected_div_scalar(5.0, -0.001), 1.0);
        assert_eq!(protected_div_scalar(5.0, 0.0005), 1.0);
        assert_eq!(protected_div_scalar(5.0, f64::NAN), 1.0);
        assert_eq!(protected_div_scalar(f64::NAN, 0.0), 1.0);
        assert_eq!(protected_div_scalar(f64::INFINITY, 0.0), 1.0);
        assert!(protected_div_scalar(f64::NAN, 2.0).is_nan());
        assert_eq!(protected_div_scalar(5.0, f64::INFINITY), 0.0);
        assert_eq!(
            protected_div_scalar(5.0, f64::NEG_INFINITY).to_bits(),
            (-0.0_f64).to_bits()
        );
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
    fn sigmoid_slice_in_place_matches_scalar_grid_and_edges() {
        let grid_len = 10_001usize;
        let mut inputs: Vec<f64> = (0..grid_len)
            .map(|i| -800.0 + (1600.0 * (i as f64)) / ((grid_len - 1) as f64))
            .collect();
        inputs.extend_from_slice(&[
            f64::NEG_INFINITY,
            -1e12,
            -746.0,
            -745.5,
            -708.5,
            -708.0,
            -707.5,
            -1.0,
            -0.346_573_590_279_972_64,
            -0.0,
            0.0,
            0.346_573_590_279_972_64,
            1.0,
            36.999_999_999_999_99,
            37.0,
            37.5,
            1e12,
            f64::INFINITY,
            f64::NAN,
        ]);

        let expected: Vec<f64> = inputs.iter().map(|&x| sigmoid(x)).collect();
        let mut run1 = inputs.clone();
        let mut run2 = inputs.clone();
        sigmoid_slice_in_place(&mut run1);
        sigmoid_slice_in_place(&mut run2);

        for ((&x, &a1), (&a2, &e)) in inputs
            .iter()
            .zip(run1.iter())
            .zip(run2.iter().zip(expected.iter()))
        {
            if e.is_nan() {
                assert!(a1.is_nan(), "expected NaN at x={x}");
                assert!(a2.is_nan());
            } else {
                assert_eq!(a1.to_bits(), a2.to_bits(), "nondeterminism at x={x}");
                let err = (a1 - e).abs();
                assert!(
                    err <= 2e-15,
                    "sigmoid_slice_in_place error {err:e} > 2e-15 at x={x} (actual={a1:?}, expected={e:?})"
                );
            }
        }

        // Exact edge values across all 4 SIMD lane alignments.
        for pad in 0..4 {
            let mut buf = vec![0.25; pad];
            buf.extend_from_slice(&[
                -746.0,
                f64::NEG_INFINITY,
                0.0,
                -0.0,
                37.0,
                f64::INFINITY,
                f64::NAN,
            ]);
            sigmoid_slice_in_place(&mut buf);
            assert_eq!(buf[pad], 0.0);
            assert_eq!(buf[pad + 1], 0.0);
            assert_eq!(buf[pad + 2], 0.5);
            assert_eq!(buf[pad + 3], 0.5);
            assert_eq!(buf[pad + 4], 1.0);
            assert_eq!(buf[pad + 5], 1.0);
            assert!(buf[pad + 6].is_nan());
        }

        // Element-wise: an in-range value gives the same bits alone, in the tail, or next to an
        // out-of-range neighbour in its 4-lane group.
        for &x in &[0.123_456_789, -3.7, 12.5, -650.0] {
            let mut alone = [x];
            sigmoid_slice_in_place(&mut alone);
            for neighbour in [0.5, 1e6, f64::NAN] {
                for pos in 0..7 {
                    let mut buf = vec![neighbour; 7];
                    buf[pos] = x;
                    sigmoid_slice_in_place(&mut buf);
                    assert_eq!(buf[pos].to_bits(), alone[0].to_bits(), "x={x} pos={pos}");
                }
            }
        }

        // Vectorized fast path (all 4 lanes strictly inside (-708.0, 37.0)) gives exact 0.5 at 0.0.
        let mut zeros = [0.0, -0.0, 0.0, 0.0];
        sigmoid_slice_in_place(&mut zeros);
        assert_eq!(zeros, [0.5, 0.5, 0.5, 0.5]);
    }

    #[test]
    fn mean_slice_computes_elementwise_average_without_overflow() {
        assert_eq!(
            mean_slice(&[1.0, -4.0, 10.0], &[3.0, 4.0, 0.0]),
            vec![2.0, 0.0, 5.0]
        );
        assert!(mean_slice(&[], &[]).is_empty());
        assert_eq!(
            mean_slice(&[1e308, -1e308], &[1e308, -1e308]),
            vec![1e308, -1e308]
        );
    }

    #[test]
    fn scaled_sigmoid_into_matches_scalar_and_clamping() {
        let inputs = [
            f64::NEG_INFINITY,
            -5e14,
            -1e12,
            -50.0,
            -1.25,
            0.0,
            0.75,
            12.0,
            1e12,
            5e14,
            f64::INFINITY,
            f64::NAN,
            3.5,
        ];

        for sigma in [1e-13, 0.001, 1.0, 4.0] {
            let mut out = vec![0.0; inputs.len()];
            scaled_sigmoid_slice_into(&inputs, sigma, &mut out);
            for (&x, &actual) in inputs.iter().zip(out.iter()) {
                let expected = sigmoid(x * sigma);
                if expected.is_nan() {
                    assert!(actual.is_nan(), "expected NaN for x={x}, sigma={sigma}");
                } else {
                    assert!(
                        (actual - expected).abs() <= 2e-15,
                        "mismatch at x={x}, sigma={sigma}: actual={actual}, expected={expected}"
                    );
                }
            }

            let mut clamped_out = vec![0.0; inputs.len()];
            scaled_sigmoid_clamped_into::<true>(&inputs, sigma, &mut clamped_out);
            for (&x, &actual) in inputs.iter().zip(clamped_out.iter()) {
                let expected = sigmoid(x.clamp(CLAMP_MIN, CLAMP_MAX) * sigma);
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert!(
                        (actual - expected).abs() <= 2e-15,
                        "clamped mismatch at x={x}, sigma={sigma}: actual={actual}, expected={expected}"
                    );
                }
            }
        }

        // Clamping before scaling visibly changes huge inputs when sigma is tiny.
        let mut unclamped = [0.0; 2];
        let mut clamped = [0.0; 2];
        scaled_sigmoid_clamped_into::<false>(&[5e14, -5e14], 1e-13, &mut unclamped);
        scaled_sigmoid_clamped_into::<true>(&[5e14, -5e14], 1e-13, &mut clamped);
        assert_eq!(unclamped[0], 1.0);
        assert!((unclamped[1] - sigmoid(-50.0)).abs() <= 2e-15);
        assert!((clamped[0] - sigmoid(0.1)).abs() <= 2e-15);
        assert!((clamped[1] - sigmoid(-0.1)).abs() <= 2e-15);
        assert!((unclamped[0] - clamped[0]).abs() > 0.4);
        assert!((clamped[1] - unclamped[1]).abs() > 0.4);

        let mut empty = [];
        scaled_sigmoid_slice_into(&[], 1.0, &mut empty);
    }

    #[test]
    fn clamp_slice_in_place_matches_scalar_signed_zero_nan_inf_all_lengths() {
        let edges = [
            f64::NAN,
            f64::NEG_INFINITY,
            -1e300,
            -1e12,
            -2.0,
            -0.0,
            0.0,
            0.5,
            1e12,
            1e300,
            f64::INFINITY,
            -1e-310,
            1e-310,
            -5.0,
            5.0,
            f64::NAN,
            -0.0,
            0.0,
            42.0,
        ];
        for (lo, hi) in [
            (CLAMP_MIN, CLAMP_MAX),
            (-0.0, 0.0),
            (0.0, -0.0),
            (-1.0, 1.0),
        ] {
            for len in 0..=edges.len() {
                let mut actual = edges[..len].to_vec();
                clamp_slice_in_place(&mut actual, lo, hi);
                for (idx, (&x, &got)) in edges[..len].iter().zip(actual.iter()).enumerate() {
                    let want = x.clamp(lo, hi);
                    if want.is_nan() {
                        assert!(got.is_nan(), "expected NaN at len={len}, idx={idx}, x={x}");
                    } else {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "bit mismatch at len={len}, idx={idx}, x={x}, lo={lo}, hi={hi}"
                        );
                    }
                }
            }
        }
    }
}
