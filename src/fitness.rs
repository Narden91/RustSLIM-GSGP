//! Built-in scalar fitness metrics, precomputed metric evaluators, and tiled accumulators.

use crate::functions::{has_avx2_fma, scaled_sigmoid_clamped_into, scaled_sigmoid_slice_into};
use crate::types::{CustomFitnessFn, FitnessKind, FitnessMetric, CLAMP_MAX, CLAMP_MIN};

/// Shared L1 tile size (rows per tile) used across expression evaluation, semantic fusion,
/// and streaming 4-lane fitness accumulation.
pub(crate) const EVAL_TILE: usize = 256;
const _: () = assert!(EVAL_TILE % 4 == 0);

const SIGMOID_TILE: usize = EVAL_TILE;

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

/// Below this sum of squares, squared residuals may have underflowed, so RMSE is rescaled.
const MIN_RELIABLE_SUM_SQ: f64 = 1e-280;

#[inline]
fn is_reliable_sum_sq(sum_sq: f64) -> bool {
    sum_sq.is_finite() && sum_sq >= MIN_RELIABLE_SUM_SQ
}

#[inline]
fn reduce4(acc: [f64; 4], tail: f64) -> f64 {
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + tail
}

#[inline(always)]
fn acc_sq_diff_scalar<const CLAMP: bool>(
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

/// Bit-exact 4-lane AVX2 squared-difference accumulation (0 ULP diff vs scalar).
///
/// # Safety
///
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn acc_sq_diff_avx2<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    use crate::functions::clamp_vec_avx2;
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
        _mm256_sub_pd,
    };
    let n = y_true.len().min(y_pred.len());
    let (tp, pp) = (y_true.as_ptr(), y_pred.as_ptr());
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let mut a = _mm256_loadu_pd(acc.as_ptr());
    let mut i = 0usize;
    while i + 4 <= n {
        let vt = _mm256_loadu_pd(tp.add(i));
        let mut vp = _mm256_loadu_pd(pp.add(i));
        if CLAMP {
            vp = clamp_vec_avx2(vp, lo, hi);
        }
        let vd = _mm256_sub_pd(vt, vp);
        a = _mm256_add_pd(a, _mm256_mul_pd(vd, vd));
        i += 4;
    }
    _mm256_storeu_pd(acc.as_mut_ptr(), a);
    while i < n {
        let d = *tp.add(i) - maybe_clamp::<CLAMP>(*pp.add(i));
        *tail += d * d;
        i += 1;
    }
}

#[inline]
fn acc_sq_diff<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
            unsafe {
                acc_sq_diff_avx2::<CLAMP>(acc, tail, y_true, y_pred);
            }
            return;
        }
    }
    acc_sq_diff_scalar::<CLAMP>(acc, tail, y_true, y_pred);
}

#[inline]
fn sum_sq_diff(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let mut acc = [0.0_f64; 4];
    let mut tail = 0.0_f64;
    acc_sq_diff::<false>(&mut acc, &mut tail, y_true, y_pred);
    reduce4(acc, tail)
}

#[inline]
fn fill_scaled_sigmoid<const CLAMP: bool>(src: &[f64], sigma: f64, dst: &mut [f64]) {
    if CLAMP {
        scaled_sigmoid_clamped_into::<true>(src, sigma, dst);
    } else {
        scaled_sigmoid_slice_into(src, sigma, dst);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn fill_scaled_sigmoid_uninit_avx2<'a, const CLAMP: bool>(
    src: &[f64],
    sigma: f64,
    dst: &'a mut [std::mem::MaybeUninit<f64>],
) -> &'a [f64] {
    use crate::functions::{clamp_vec_avx2, sigmoid_vec_avx2};
    use std::arch::x86_64::{_mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd};

    let n = src.len();
    debug_assert!(n <= dst.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr() as *mut f64;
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
        std::ptr::copy_nonoverlapping(pad.as_ptr(), dp.add(i), rem);
    }
    std::slice::from_raw_parts(dst.as_ptr() as *const f64, n)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn acc_sigmoid_sq_diff_avx2<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    sigma: f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    let mut buf = [std::mem::MaybeUninit::<f64>::uninit(); SIGMOID_TILE];
    for (tc, pc) in y_true.chunks(SIGMOID_TILE).zip(y_pred.chunks(SIGMOID_TILE)) {
        let probs = fill_scaled_sigmoid_uninit_avx2::<CLAMP>(pc, sigma, &mut buf);
        acc_sq_diff_avx2::<false>(acc, tail, tc, probs);
    }
}

#[inline]
fn acc_sigmoid_sq_diff<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    sigma: f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
            unsafe {
                acc_sigmoid_sq_diff_avx2::<CLAMP>(acc, tail, sigma, y_true, y_pred);
            }
            return;
        }
    }
    let mut buf = [0.0_f64; SIGMOID_TILE];
    for (tc, pc) in y_true.chunks(SIGMOID_TILE).zip(y_pred.chunks(SIGMOID_TILE)) {
        let dst = &mut buf[..tc.len()];
        fill_scaled_sigmoid::<CLAMP>(pc, sigma, dst);
        acc_sq_diff_scalar::<false>(acc, tail, tc, dst);
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct BalancedAcc {
    acc0: [f64; 4],
    tail0: f64,
    acc1: [f64; 4],
    tail1: f64,
}

impl BalancedAcc {
    #[inline]
    fn finalize(self, n0: usize, n1: usize) -> f64 {
        let mse0 = reduce4(self.acc0, self.tail0) / (n0 as f64);
        let mse1 = reduce4(self.acc1, self.tail1) / (n1 as f64);
        (0.5 * (mse1 + mse0)).sqrt()
    }

    #[inline]
    fn finalize_mean(self, n0: usize, n1: usize) -> f64 {
        let loss0 = reduce4(self.acc0, self.tail0) / (n0 as f64);
        let loss1 = reduce4(self.acc1, self.tail1) / (n1 as f64);
        0.5 * loss1 + 0.5 * loss0
    }
}

#[inline]
fn count_binary_classes(y_true: &[f64]) -> (usize, usize, bool) {
    let mut n0 = 0usize;
    let mut n1 = 0usize;
    for &y in y_true {
        if y == 0.0 {
            n0 += 1;
        } else if y == 1.0 {
            n1 += 1;
        } else {
            return (n0, n1, false);
        }
    }
    (n0, n1, true)
}

#[inline(always)]
fn acc_balanced_sq_diff_scalar(acc: &mut BalancedAcc, y_true: &[f64], probs: &[f64]) {
    // Targets are pre-validated to exact 0.0 or 1.0, and sigmoid outputs are either NaN
    // or finite in [0.0, 1.0], so branchless masking preserves exact zero terms and NaN propagation.
    let t_chunks = y_true.chunks_exact(4);
    let p_chunks = probs.chunks_exact(4);
    let t_rem = t_chunks.remainder();
    let p_rem = p_chunks.remainder();
    for (tc, pc) in t_chunks.zip(p_chunks) {
        let y0 = tc[0];
        let y1 = tc[1];
        let y2 = tc[2];
        let y3 = tc[3];
        let d0 = pc[0] - y0;
        let d1 = pc[1] - y1;
        let d2 = pc[2] - y2;
        let d3 = pc[3] - y3;
        let s0 = d0 * d0;
        let s1 = d1 * d1;
        let s2 = d2 * d2;
        let s3 = d3 * d3;
        acc.acc1[0] += y0 * s0;
        acc.acc1[1] += y1 * s1;
        acc.acc1[2] += y2 * s2;
        acc.acc1[3] += y3 * s3;
        acc.acc0[0] += (1.0 - y0) * s0;
        acc.acc0[1] += (1.0 - y1) * s1;
        acc.acc0[2] += (1.0 - y2) * s2;
        acc.acc0[3] += (1.0 - y3) * s3;
    }
    for (&yt, &p) in t_rem.iter().zip(p_rem.iter()) {
        let d = p - yt;
        let s = d * d;
        acc.tail1 += yt * s;
        acc.tail0 += (1.0 - yt) * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn acc_balanced_sq_diff_avx2(acc: &mut BalancedAcc, y_true: &[f64], probs: &[f64]) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
        _mm256_sub_pd,
    };
    let n = y_true.len().min(probs.len());
    let (tp, pp) = (y_true.as_ptr(), probs.as_ptr());
    let vone = _mm256_set1_pd(1.0);
    let mut a0 = _mm256_loadu_pd(acc.acc0.as_ptr());
    let mut a1 = _mm256_loadu_pd(acc.acc1.as_ptr());
    let mut i = 0usize;
    while i + 4 <= n {
        let vy = _mm256_loadu_pd(tp.add(i));
        let vp = _mm256_loadu_pd(pp.add(i));
        let vd = _mm256_sub_pd(vp, vy);
        let vs = _mm256_mul_pd(vd, vd);
        a1 = _mm256_add_pd(a1, _mm256_mul_pd(vy, vs));
        a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_sub_pd(vone, vy), vs));
        i += 4;
    }
    _mm256_storeu_pd(acc.acc0.as_mut_ptr(), a0);
    _mm256_storeu_pd(acc.acc1.as_mut_ptr(), a1);
    while i < n {
        let yt = *tp.add(i);
        let d = *pp.add(i) - yt;
        let s = d * d;
        acc.tail1 += yt * s;
        acc.tail0 += (1.0 - yt) * s;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn acc_balanced_sigmoid_sq_diff_avx2<const CLAMP: bool>(
    acc: &mut BalancedAcc,
    sigma: f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    let mut buf = [std::mem::MaybeUninit::<f64>::uninit(); SIGMOID_TILE];
    for (tc, pc) in y_true.chunks(SIGMOID_TILE).zip(y_pred.chunks(SIGMOID_TILE)) {
        let probs = fill_scaled_sigmoid_uninit_avx2::<CLAMP>(pc, sigma, &mut buf);
        acc_balanced_sq_diff_avx2(acc, tc, probs);
    }
}

#[inline]
fn acc_balanced_sigmoid_sq_diff<const CLAMP: bool>(
    acc: &mut BalancedAcc,
    sigma: f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
            unsafe {
                acc_balanced_sigmoid_sq_diff_avx2::<CLAMP>(acc, sigma, y_true, y_pred);
            }
            return;
        }
    }
    let mut buf = [0.0_f64; SIGMOID_TILE];
    for (tc, pc) in y_true.chunks(SIGMOID_TILE).zip(y_pred.chunks(SIGMOID_TILE)) {
        let dst = &mut buf[..tc.len()];
        fill_scaled_sigmoid::<CLAMP>(pc, sigma, dst);
        acc_balanced_sq_diff_scalar(acc, tc, dst);
    }
}

#[inline]
fn balanced_sigmoid_rmse_with_counts(
    y_true: &[f64],
    y_pred: &[f64],
    sigma: f64,
    n0: usize,
    n1: usize,
) -> f64 {
    let mut acc = BalancedAcc::default();
    acc_balanced_sigmoid_sq_diff::<false>(&mut acc, sigma, y_true, y_pred);
    acc.finalize(n0, n1)
}

/// Numerically stable `softplus(u) = ln(1 + exp(u))` without overflow or `0.0 * Inf` `NaN`.
#[inline]
pub(crate) fn softplus_stable(u: f64) -> f64 {
    u.max(0.0) + (-u.abs()).exp().ln_1p()
}

/// Branchless AVX2+FMA `softplus(u) = max(u, 0) + ln(1 + exp(-|u|))` (max abs err <= 4.44e-16).
///
/// # Safety
///
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn softplus_vec_avx2(u: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_and_pd, _mm256_andnot_pd, _mm256_blendv_pd, _mm256_castsi256_pd,
        _mm256_cmp_pd, _mm256_cvtepi32_epi64, _mm256_cvtpd_epi32, _mm256_div_pd, _mm256_fmadd_pd,
        _mm256_fnmadd_pd, _mm256_max_pd, _mm256_mul_pd, _mm256_round_pd, _mm256_set1_pd,
        _mm256_setzero_pd, _mm256_slli_epi64, _mm256_sub_pd, _mm_add_epi32, _mm_set1_epi32,
        _CMP_GT_OQ, _CMP_LT_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
    };
    const INV_LN2: f64 = std::f64::consts::LOG2_E;
    const LN2_HI_BITS: u64 = 0x3fe6_2e42_fefa_39ef;
    const LN2_LO_BITS: u64 = 0x3c7a_bc9e_3b39_803f;
    const SQRT2_M1: f64 = 0.414_213_562_373_095_03;

    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let ln2_hi = _mm256_set1_pd(f64::from_bits(LN2_HI_BITS));
    let ln2_lo = _mm256_set1_pd(f64::from_bits(LN2_LO_BITS));
    let bias = _mm_set1_epi32(1023);

    // `u` in second operand preserves NaN, +Inf -> +Inf, -Inf -> 0.0.
    let u_pos = _mm256_max_pd(zero, u);
    let a = _mm256_andnot_pd(_mm256_set1_pd(-0.0_f64), u);
    let in_range = _mm256_cmp_pd::<_CMP_LT_OQ>(a, _mm256_set1_pd(40.0));
    let z = _mm256_sub_pd(zero, _mm256_and_pd(a, in_range));

    // Step 1: t = exp(z) on z in (-40, 0] via Cody-Waite + Estrin degree-12.
    let k = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_pd(
        z,
        _mm256_set1_pd(INV_LN2),
    ));
    let r = _mm256_fnmadd_pd(k, ln2_lo, _mm256_fnmadd_pd(k, ln2_hi, z));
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
    let poly = _mm256_fmadd_pd(
        _mm256_fmadd_pd(p1012, r2, p89),
        r8,
        _mm256_fmadd_pd(p47, r4, p03),
    );
    let pow2k = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_cvtepi32_epi64(
        _mm_add_epi32(_mm256_cvtpd_epi32(k), bias),
    )));
    let t = _mm256_mul_pd(poly, pow2k);

    // Step 2: ln(1 + t) on t in [0, 1] with single branchless split at sqrt(2) - 1.
    let gt = _mm256_cmp_pd::<_CMP_GT_OQ>(t, _mm256_set1_pd(SQRT2_M1));
    let num = _mm256_blendv_pd(t, _mm256_sub_pd(t, one), gt);
    let den = _mm256_blendv_pd(
        _mm256_add_pd(t, _mm256_set1_pd(2.0)),
        _mm256_add_pd(t, _mm256_set1_pd(3.0)),
        gt,
    );
    let s = _mm256_div_pd(num, den);
    let w = _mm256_mul_pd(s, s);
    let w2 = _mm256_mul_pd(w, w);
    let w4 = _mm256_mul_pd(w2, w2);
    let q01 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 5.0), w, _mm256_set1_pd(1.0 / 3.0));
    let q23 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 9.0), w, _mm256_set1_pd(1.0 / 7.0));
    let q45 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 13.0), w, _mm256_set1_pd(1.0 / 11.0));
    let q67 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 17.0), w, _mm256_set1_pd(1.0 / 15.0));
    let q89 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 21.0), w, _mm256_set1_pd(1.0 / 19.0));
    let q07 = _mm256_fmadd_pd(
        _mm256_fmadd_pd(q67, w2, q45),
        w4,
        _mm256_fmadd_pd(q23, w2, q01),
    );
    let q = _mm256_fmadd_pd(q89, _mm256_mul_pd(w4, w4), q07);

    let s2 = _mm256_add_pd(s, s);
    let tail_ln = _mm256_fmadd_pd(_mm256_mul_pd(s2, w), q, _mm256_and_pd(gt, ln2_lo));
    let ln1p_t = _mm256_add_pd(_mm256_and_pd(gt, ln2_hi), _mm256_add_pd(s2, tail_ln));
    _mm256_add_pd(u_pos, _mm256_and_pd(ln1p_t, in_range))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn acc_log_loss_avx2<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    sigma: f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    use crate::functions::clamp_vec_avx2;
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_and_pd, _mm256_cmp_pd, _mm256_loadu_pd, _mm256_mul_pd,
        _mm256_set1_pd, _mm256_storeu_pd, _mm256_xor_pd, _CMP_EQ_OQ,
    };
    let n = y_true.len().min(y_pred.len());
    let (tp, pp) = (y_true.as_ptr(), y_pred.as_ptr());
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let vs = _mm256_set1_pd(sigma);
    let vone = _mm256_set1_pd(1.0);
    let sign_mask = _mm256_set1_pd(-0.0_f64);
    let mut a = _mm256_loadu_pd(acc.as_ptr());
    let mut i = 0usize;
    while i + 4 <= n {
        let vy = _mm256_loadu_pd(tp.add(i));
        let mut vp = _mm256_loadu_pd(pp.add(i));
        if CLAMP {
            vp = clamp_vec_avx2(vp, lo, hi);
        }
        let sz = _mm256_mul_pd(vs, vp);
        let flip = _mm256_and_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(vy, vone), sign_mask);
        let u = _mm256_xor_pd(sz, flip);
        a = _mm256_add_pd(a, softplus_vec_avx2(u));
        i += 4;
    }
    _mm256_storeu_pd(acc.as_mut_ptr(), a);
    while i < n {
        let sz = sigma * maybe_clamp::<CLAMP>(*pp.add(i));
        let yt = *tp.add(i);
        *tail += softplus_stable(if yt == 1.0 { -sz } else { sz });
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn acc_balanced_log_loss_avx2<const CLAMP: bool>(
    acc: &mut BalancedAcc,
    sigma: f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    use crate::functions::clamp_vec_avx2;
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_and_pd, _mm256_andnot_pd, _mm256_cmp_pd, _mm256_loadu_pd,
        _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd, _mm256_xor_pd, _CMP_EQ_OQ,
    };
    let n = y_true.len().min(y_pred.len());
    let (tp, pp) = (y_true.as_ptr(), y_pred.as_ptr());
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let vs = _mm256_set1_pd(sigma);
    let vone = _mm256_set1_pd(1.0);
    let sign_mask = _mm256_set1_pd(-0.0_f64);
    let mut a0 = _mm256_loadu_pd(acc.acc0.as_ptr());
    let mut a1 = _mm256_loadu_pd(acc.acc1.as_ptr());
    let mut i = 0usize;
    while i + 4 <= n {
        let vy = _mm256_loadu_pd(tp.add(i));
        let mut vp = _mm256_loadu_pd(pp.add(i));
        if CLAMP {
            vp = clamp_vec_avx2(vp, lo, hi);
        }
        let sz = _mm256_mul_pd(vs, vp);
        let m1 = _mm256_cmp_pd::<_CMP_EQ_OQ>(vy, vone);
        let u = _mm256_xor_pd(sz, _mm256_and_pd(m1, sign_mask));
        let loss = softplus_vec_avx2(u);
        // Bitwise mask avoids 0.0 * Inf = NaN when the opposite class has +Inf or NaN.
        a1 = _mm256_add_pd(a1, _mm256_and_pd(loss, m1));
        a0 = _mm256_add_pd(a0, _mm256_andnot_pd(m1, loss));
        i += 4;
    }
    _mm256_storeu_pd(acc.acc0.as_mut_ptr(), a0);
    _mm256_storeu_pd(acc.acc1.as_mut_ptr(), a1);
    while i < n {
        let sz = sigma * maybe_clamp::<CLAMP>(*pp.add(i));
        if *tp.add(i) == 1.0 {
            acc.tail1 += softplus_stable(-sz);
        } else {
            acc.tail0 += softplus_stable(sz);
        }
        i += 1;
    }
}

#[inline]
fn acc_log_loss<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    sigma: f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
            unsafe {
                acc_log_loss_avx2::<CLAMP>(acc, tail, sigma, y_true, y_pred);
            }
            return;
        }
    }
    // Targets are pre-validated to exact 0.0 or 1.0. Branch on class to avoid `0.0 * Inf`
    // and ensure sign symmetry with `acc_balanced_log_loss`.
    let t_chunks = y_true.chunks_exact(4);
    let p_chunks = y_pred.chunks_exact(4);
    let t_rem = t_chunks.remainder();
    let p_rem = p_chunks.remainder();
    for (tc, pc) in t_chunks.zip(p_chunks) {
        let sz0 = sigma * maybe_clamp::<CLAMP>(pc[0]);
        let sz1 = sigma * maybe_clamp::<CLAMP>(pc[1]);
        let sz2 = sigma * maybe_clamp::<CLAMP>(pc[2]);
        let sz3 = sigma * maybe_clamp::<CLAMP>(pc[3]);
        acc[0] += softplus_stable(if tc[0] == 1.0 { -sz0 } else { sz0 });
        acc[1] += softplus_stable(if tc[1] == 1.0 { -sz1 } else { sz1 });
        acc[2] += softplus_stable(if tc[2] == 1.0 { -sz2 } else { sz2 });
        acc[3] += softplus_stable(if tc[3] == 1.0 { -sz3 } else { sz3 });
    }
    for (&yt, &yp) in t_rem.iter().zip(p_rem.iter()) {
        let sz = sigma * maybe_clamp::<CLAMP>(yp);
        *tail += softplus_stable(if yt == 1.0 { -sz } else { sz });
    }
}

#[inline]
fn acc_balanced_log_loss<const CLAMP: bool>(
    acc: &mut BalancedAcc,
    sigma: f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
            unsafe {
                acc_balanced_log_loss_avx2::<CLAMP>(acc, sigma, y_true, y_pred);
            }
            return;
        }
    }
    // Targets are pre-validated to exact 0.0 or 1.0. Branch on class rather than
    // multiplying by `0.0` so `softplus(+Inf)` on one class never yields `0.0 * Inf = NaN`
    // in the opposite class accumulator.
    let t_chunks = y_true.chunks_exact(4);
    let p_chunks = y_pred.chunks_exact(4);
    let t_rem = t_chunks.remainder();
    let p_rem = p_chunks.remainder();
    for (tc, pc) in t_chunks.zip(p_chunks) {
        let sz0 = sigma * maybe_clamp::<CLAMP>(pc[0]);
        let sz1 = sigma * maybe_clamp::<CLAMP>(pc[1]);
        let sz2 = sigma * maybe_clamp::<CLAMP>(pc[2]);
        let sz3 = sigma * maybe_clamp::<CLAMP>(pc[3]);
        if tc[0] == 1.0 {
            acc.acc1[0] += softplus_stable(-sz0);
        } else {
            acc.acc0[0] += softplus_stable(sz0);
        }
        if tc[1] == 1.0 {
            acc.acc1[1] += softplus_stable(-sz1);
        } else {
            acc.acc0[1] += softplus_stable(sz1);
        }
        if tc[2] == 1.0 {
            acc.acc1[2] += softplus_stable(-sz2);
        } else {
            acc.acc0[2] += softplus_stable(sz2);
        }
        if tc[3] == 1.0 {
            acc.acc1[3] += softplus_stable(-sz3);
        } else {
            acc.acc0[3] += softplus_stable(sz3);
        }
    }
    for (&yt, &yp) in t_rem.iter().zip(p_rem.iter()) {
        let sz = sigma * maybe_clamp::<CLAMP>(yp);
        if yt == 1.0 {
            acc.tail1 += softplus_stable(-sz);
        } else {
            acc.tail0 += softplus_stable(sz);
        }
    }
}

#[inline]
fn log_loss_with_valid(y_true: &[f64], y_pred: &[f64], sigma: f64) -> f64 {
    let mut acc = [0.0_f64; 4];
    let mut tail = 0.0_f64;
    acc_log_loss::<false>(&mut acc, &mut tail, sigma, y_true, y_pred);
    let sum = reduce4(acc, tail);
    let n = y_true.len() as f64;
    if sum.is_finite() {
        return sum / n;
    }
    // Overflow-safe fallback when individual terms are finite but their sum overflows f64::MAX.
    let mut mean = 0.0_f64;
    for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
        let sz = sigma * yp;
        let term = softplus_stable(if yt == 1.0 { -sz } else { sz });
        mean += term / n;
    }
    mean
}

#[inline]
fn balanced_log_loss_with_counts(
    y_true: &[f64],
    y_pred: &[f64],
    sigma: f64,
    n0: usize,
    n1: usize,
) -> f64 {
    let mut acc = BalancedAcc::default();
    acc_balanced_log_loss::<false>(&mut acc, sigma, y_true, y_pred);
    let sum0 = reduce4(acc.acc0, acc.tail0);
    let sum1 = reduce4(acc.acc1, acc.tail1);
    let n0_f = n0 as f64;
    let n1_f = n1 as f64;
    if sum0.is_finite() && sum1.is_finite() {
        return 0.5 * (sum1 / n1_f) + 0.5 * (sum0 / n0_f);
    }
    // Overflow-safe fallback when class sums overflow while per-class means remain finite.
    let mut mean0 = 0.0_f64;
    let mut mean1 = 0.0_f64;
    for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
        let sz = sigma * yp;
        if yt == 1.0 {
            mean1 += softplus_stable(-sz) / n1_f;
        } else {
            mean0 += softplus_stable(sz) / n0_f;
        }
    }
    0.5 * mean1 + 0.5 * mean0
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn acc_abs_diff_avx2<const CLAMP: bool, const ROUND: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    use crate::functions::clamp_vec_avx2;
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_andnot_pd, _mm256_loadu_pd, _mm256_round_pd, _mm256_set1_pd,
        _mm256_storeu_pd, _mm256_sub_pd, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
    };
    let n = y_true.len().min(y_pred.len());
    let (tp, pp) = (y_true.as_ptr(), y_pred.as_ptr());
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let sign_mask = _mm256_set1_pd(-0.0_f64);
    let mut a = _mm256_loadu_pd(acc.as_ptr());
    let mut i = 0usize;
    while i + 4 <= n {
        let vt = _mm256_loadu_pd(tp.add(i));
        let mut vp = _mm256_loadu_pd(pp.add(i));
        if CLAMP {
            vp = clamp_vec_avx2(vp, lo, hi);
        }
        if ROUND {
            vp = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(vp);
        }
        a = _mm256_add_pd(a, _mm256_andnot_pd(sign_mask, _mm256_sub_pd(vt, vp)));
        i += 4;
    }
    _mm256_storeu_pd(acc.as_mut_ptr(), a);
    while i < n {
        let mut pv = maybe_clamp::<CLAMP>(*pp.add(i));
        if ROUND {
            pv = pv.round_ties_even();
        }
        *tail += (*tp.add(i) - pv).abs();
        i += 1;
    }
}

#[inline]
fn acc_abs_diff<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
            unsafe {
                acc_abs_diff_avx2::<CLAMP, false>(acc, tail, y_true, y_pred);
            }
            return;
        }
    }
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

#[inline(always)]
fn acc_abs_diff_int_scalar<const CLAMP: bool>(
    acc: &mut [f64; 4],
    tail: &mut f64,
    y_true: &[f64],
    y_pred: &[f64],
) {
    // Inlined into the SSE4.1 wrapper below so `round_ties_even` compiles to hardware rounding there.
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
    acc_abs_diff_int_scalar::<CLAMP>(acc, tail, y_true, y_pred);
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
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
            unsafe {
                acc_abs_diff_avx2::<CLAMP, true>(acc, tail, y_true, y_pred);
            }
            return;
        }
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

#[cold]
fn scaled_mse_fallback(y_true: &[f64], y_pred: &[f64]) -> f64 {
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
    let mean_sq_ratio = scaled_sum_sq / (y_true.len() as f64);
    ((mean_sq_ratio * max_half) * 4.0) * max_half
}

/// Computes MAE from halved, pre-divided residuals so the sum cannot overflow before the mean.
#[cold]
fn scaled_mae_fallback(y_true: &[f64], y_pred: &[f64], round_pred: bool) -> f64 {
    let n = y_true.len() as f64;
    let half_mean: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&yt, &yp)| {
            let yp = if round_pred { yp.round_ties_even() } else { yp };
            (yt * 0.5 - yp * 0.5).abs() / n
        })
        .sum();
    half_mean * 2.0
}

/// Mean Squared Error (MSE), returning `NaN` on empty slices.
///
/// Uses overflow-safe rescaling when `sum_sq` overflows `f64::MAX` while true MSE remains
/// finite in `f64`, returning `+inf` only when true MSE genuinely exceeds `f64::MAX`.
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
    let sum_sq = sum_sq_diff(y_true, y_pred);
    if sum_sq.is_finite() {
        sum_sq / (y_true.len() as f64)
    } else {
        scaled_mse_fallback(y_true, y_pred)
    }
}

/// Root Mean Squared Error (RMSE), returning `NaN` on empty slices.
///
/// Rescales residuals when their squares overflow or underflow, so finite predictions keep a
/// finite RMSE and tiny nonzero residuals do not report a perfect fit.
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
    if is_reliable_sum_sq(sum_sq) {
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
    let sum = reduce4(acc, tail);
    if sum.is_infinite() {
        return scaled_mae_fallback(y_true, y_pred, false);
    }
    sum / (y_true.len() as f64)
}

/// Mean absolute error after rounding predictions to the nearest integer, ties to even.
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
    let sum = reduce4(acc, tail);
    if sum.is_infinite() {
        return scaled_mae_fallback(y_true, y_pred, true);
    }
    sum / (y_true.len() as f64)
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
/// (zero variance), returns `1.0` for an exact prediction, `NaN` if any prediction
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

/// Ordinary sigmoid RMSE: `sqrt(mean((S_sigma(y_pred) - y_true)^2))`
/// where `S_sigma(z) = 1 / (1 + exp(-sigma * z))`.
///
/// Returns `NaN` when slices are empty or `sigma` is non-finite or `<= 0.0`.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
#[must_use]
pub fn sigmoid_rmse(y_true: &[f64], y_pred: &[f64], sigma: f64) -> f64 {
    assert_matching_len("sigmoid_rmse", y_true, y_pred);
    if y_true.is_empty() || !sigma.is_finite() || sigma <= 0.0 {
        return f64::NAN;
    }
    let mut acc = [0.0_f64; 4];
    let mut tail = 0.0_f64;
    acc_sigmoid_sq_diff::<false>(&mut acc, &mut tail, sigma, y_true, y_pred);
    (reduce4(acc, tail) / (y_true.len() as f64)).sqrt()
}

/// Class-balanced sigmoid RMSE: `sqrt(0.5 * (MSE_1 + MSE_0))` where `MSE_c` is mean
/// `(S_sigma(y_pred) - y_true)^2` over instances of binary class `c in {0, 1}`.
///
/// Returns `NaN` when slices are empty, `sigma` is non-finite or `<= 0.0`, either class
/// has count `0`, or any label in `y_true` is not `0.0` or `1.0`.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
#[must_use]
pub fn balanced_sigmoid_rmse(y_true: &[f64], y_pred: &[f64], sigma: f64) -> f64 {
    assert_matching_len("balanced_sigmoid_rmse", y_true, y_pred);
    if y_true.is_empty() || !sigma.is_finite() || sigma <= 0.0 {
        return f64::NAN;
    }
    let (n0, n1, valid_binary) = count_binary_classes(y_true);
    if !valid_binary || n0 == 0 || n1 == 0 {
        return f64::NAN;
    }
    balanced_sigmoid_rmse_with_counts(y_true, y_pred, sigma, n0, n1)
}

/// Binary cross-entropy (log-loss): `mean(softplus((1 - 2 * y_true) * sigma * y_pred))`
/// where `softplus(u) = max(u, 0.0) + ln(1 + exp(-|u|))`.
///
/// Returns `NaN` when slices are empty, `sigma` is non-finite or `<= 0.0`, or any label in
/// `y_true` is not `0.0` or `1.0`.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
#[must_use]
pub fn log_loss(y_true: &[f64], y_pred: &[f64], sigma: f64) -> f64 {
    assert_matching_len("log_loss", y_true, y_pred);
    if y_true.is_empty() || !sigma.is_finite() || sigma <= 0.0 {
        return f64::NAN;
    }
    let (_, _, valid_binary) = count_binary_classes(y_true);
    if !valid_binary {
        return f64::NAN;
    }
    log_loss_with_valid(y_true, y_pred, sigma)
}

/// Class-balanced binary cross-entropy (log-loss): `0.5 * (BCE_1 + BCE_0)` where `BCE_c`
/// is mean log-loss over instances of binary class `c in {0, 1}`.
///
/// Returns `NaN` when slices are empty, `sigma` is non-finite or `<= 0.0`, either class
/// has count `0`, or any label in `y_true` is not `0.0` or `1.0`.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
#[must_use]
pub fn balanced_log_loss(y_true: &[f64], y_pred: &[f64], sigma: f64) -> f64 {
    assert_matching_len("balanced_log_loss", y_true, y_pred);
    if y_true.is_empty() || !sigma.is_finite() || sigma <= 0.0 {
        return f64::NAN;
    }
    let (n0, n1, valid_binary) = count_binary_classes(y_true);
    if !valid_binary || n0 == 0 || n1 == 0 {
        return f64::NAN;
    }
    balanced_log_loss_with_counts(y_true, y_pred, sigma, n0, n1)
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
        FitnessMetric::SigmoidRmse { sigma } => sigmoid_rmse(y_true, y_pred, *sigma),
        FitnessMetric::BalancedSigmoidRmse { sigma } => {
            balanced_sigmoid_rmse(y_true, y_pred, *sigma)
        }
        FitnessMetric::LogLoss { sigma } => log_loss(y_true, y_pred, *sigma),
        FitnessMetric::BalancedLogLoss { sigma } => balanced_log_loss(y_true, y_pred, *sigma),
        FitnessMetric::Custom { func, .. } => func(y_true, y_pred),
    }
}

/// Fitness metric with target-side invariants (e.g. `R2` `mean` and `ss_tot`, or
/// `BalancedSigmoidRmse` / `BalancedLogLoss` class counts) precomputed once per target vector so
/// repeated population evaluations avoid redundant scans of `y_true`.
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
    SigmoidRmse {
        sigma: f64,
    },
    BalancedSigmoidRmse {
        sigma: f64,
        n0: usize,
        n1: usize,
        valid_binary: bool,
    },
    LogLoss {
        sigma: f64,
        valid_binary: bool,
    },
    BalancedLogLoss {
        sigma: f64,
        n0: usize,
        n1: usize,
        valid_binary: bool,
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
            FitnessMetric::SigmoidRmse { sigma } => Self::SigmoidRmse { sigma: *sigma },
            FitnessMetric::BalancedSigmoidRmse { sigma } => {
                let (n0, n1, valid_binary) = count_binary_classes(y_true);
                Self::BalancedSigmoidRmse {
                    sigma: *sigma,
                    n0,
                    n1,
                    valid_binary,
                }
            }
            FitnessMetric::LogLoss { sigma } => {
                let (_, _, valid_binary) = count_binary_classes(y_true);
                Self::LogLoss {
                    sigma: *sigma,
                    valid_binary,
                }
            }
            FitnessMetric::BalancedLogLoss { sigma } => {
                let (n0, n1, valid_binary) = count_binary_classes(y_true);
                Self::BalancedLogLoss {
                    sigma: *sigma,
                    n0,
                    n1,
                    valid_binary,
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
            Self::SigmoidRmse { sigma } => sigmoid_rmse(y_true, y_pred, sigma),
            Self::BalancedSigmoidRmse {
                sigma,
                n0,
                n1,
                valid_binary,
            } => {
                assert_matching_len("balanced_sigmoid_rmse", y_true, y_pred);
                if y_true.is_empty()
                    || !sigma.is_finite()
                    || sigma <= 0.0
                    || !valid_binary
                    || n0 == 0
                    || n1 == 0
                {
                    return f64::NAN;
                }
                balanced_sigmoid_rmse_with_counts(y_true, y_pred, sigma, n0, n1)
            }
            Self::LogLoss {
                sigma,
                valid_binary,
            } => {
                assert_matching_len("log_loss", y_true, y_pred);
                if y_true.is_empty() || !sigma.is_finite() || sigma <= 0.0 || !valid_binary {
                    return f64::NAN;
                }
                log_loss_with_valid(y_true, y_pred, sigma)
            }
            Self::BalancedLogLoss {
                sigma,
                n0,
                n1,
                valid_binary,
            } => {
                assert_matching_len("balanced_log_loss", y_true, y_pred);
                if y_true.is_empty()
                    || !sigma.is_finite()
                    || sigma <= 0.0
                    || !valid_binary
                    || n0 == 0
                    || n1 == 0
                {
                    return f64::NAN;
                }
                balanced_log_loss_with_counts(y_true, y_pred, sigma, n0, n1)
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
    SigmoidRmse {
        sigma: f64,
        acc: [f64; 4],
        tail: f64,
    },
    BalancedSigmoidRmse {
        sigma: f64,
        n0: usize,
        n1: usize,
        valid: bool,
        acc: BalancedAcc,
    },
    LogLoss {
        sigma: f64,
        valid: bool,
        acc: [f64; 4],
        tail: f64,
    },
    BalancedLogLoss {
        sigma: f64,
        n0: usize,
        n1: usize,
        valid: bool,
        acc: BalancedAcc,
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
            PreparedMetric::SigmoidRmse { sigma } => TiledAccState::SigmoidRmse {
                sigma,
                acc: [0.0; 4],
                tail: 0.0,
            },
            PreparedMetric::BalancedSigmoidRmse {
                sigma,
                n0,
                n1,
                valid_binary,
            } => TiledAccState::BalancedSigmoidRmse {
                sigma,
                n0,
                n1,
                valid: valid_binary && n0 > 0 && n1 > 0 && sigma.is_finite() && sigma > 0.0,
                acc: BalancedAcc::default(),
            },
            PreparedMetric::LogLoss {
                sigma,
                valid_binary,
            } => TiledAccState::LogLoss {
                sigma,
                valid: valid_binary && sigma.is_finite() && sigma > 0.0,
                acc: [0.0; 4],
                tail: 0.0,
            },
            PreparedMetric::BalancedLogLoss {
                sigma,
                n0,
                n1,
                valid_binary,
            } => TiledAccState::BalancedLogLoss {
                sigma,
                n0,
                n1,
                valid: valid_binary && n0 > 0 && n1 > 0 && sigma.is_finite() && sigma > 0.0,
                acc: BalancedAcc::default(),
            },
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
            TiledAccState::SigmoidRmse { sigma, acc, tail } => {
                if sigma.is_finite() && *sigma > 0.0 {
                    acc_sigmoid_sq_diff::<CLAMP>(acc, tail, *sigma, y_true, y_pred);
                }
            }
            TiledAccState::BalancedSigmoidRmse {
                sigma, valid, acc, ..
            } => {
                if *valid {
                    acc_balanced_sigmoid_sq_diff::<CLAMP>(acc, *sigma, y_true, y_pred);
                }
            }
            TiledAccState::LogLoss {
                sigma,
                valid,
                acc,
                tail,
            } => {
                if *valid {
                    acc_log_loss::<CLAMP>(acc, tail, *sigma, y_true, y_pred);
                }
            }
            TiledAccState::BalancedLogLoss {
                sigma, valid, acc, ..
            } => {
                if *valid {
                    acc_balanced_log_loss::<CLAMP>(acc, *sigma, y_true, y_pred);
                }
            }
            TiledAccState::Unsupported => {}
        }
    }

    /// Accumulates one matching slice tile `(y_true, y_pred)` inside an already-dispatched
    /// AVX2+FMA region without per-tile CPU feature checks or `vzeroupper` transitions.
    ///
    /// # Safety
    ///
    /// Caller must ensure the current CPU supports `avx2` and `fma`.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn push_tile_avx2<const CLAMP: bool>(
        &mut self,
        y_true: &[f64],
        y_pred: &[f64],
    ) {
        assert_matching_len("TiledFitnessAcc::push_tile_avx2", y_true, y_pred);
        match &mut self.state {
            TiledAccState::Rmse { acc, tail }
            | TiledAccState::Mse { acc, tail }
            | TiledAccState::R2 { acc, tail, .. } => {
                acc_sq_diff_avx2::<CLAMP>(acc, tail, y_true, y_pred);
            }
            TiledAccState::Mae { acc, tail } => {
                acc_abs_diff_avx2::<CLAMP, false>(acc, tail, y_true, y_pred);
            }
            TiledAccState::MaeInt { acc, tail } => {
                acc_abs_diff_avx2::<CLAMP, true>(acc, tail, y_true, y_pred);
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
            TiledAccState::SigmoidRmse { sigma, acc, tail } => {
                if sigma.is_finite() && *sigma > 0.0 {
                    acc_sigmoid_sq_diff_avx2::<CLAMP>(acc, tail, *sigma, y_true, y_pred);
                }
            }
            TiledAccState::BalancedSigmoidRmse {
                sigma, valid, acc, ..
            } => {
                if *valid {
                    acc_balanced_sigmoid_sq_diff_avx2::<CLAMP>(acc, *sigma, y_true, y_pred);
                }
            }
            TiledAccState::LogLoss {
                sigma,
                valid,
                acc,
                tail,
            } => {
                if *valid {
                    acc_log_loss_avx2::<CLAMP>(acc, tail, *sigma, y_true, y_pred);
                }
            }
            TiledAccState::BalancedLogLoss {
                sigma, valid, acc, ..
            } => {
                if *valid {
                    acc_balanced_log_loss_avx2::<CLAMP>(acc, *sigma, y_true, y_pred);
                }
            }
            TiledAccState::Unsupported => {}
        }
    }

    /// Returns `true` when this metric accumulates plain squared residuals (`Rmse`, `Mse`, or
    /// non-constant `R2`), enabling single-pass fused SIMD loops to update `(acc, tail)` directly.
    #[inline]
    pub(crate) fn is_sq_diff(&self) -> bool {
        matches!(
            self.state,
            TiledAccState::Rmse { .. } | TiledAccState::Mse { .. } | TiledAccState::R2 { .. }
        )
    }

    /// Adds pre-accumulated 4-lane squared-residual lanes `(lanes, tail)` directly into an
    /// `Rmse`/`Mse`/`R2` accumulator (preserves exact 4-lane order).
    #[inline]
    pub(crate) fn add_sq_diff_lanes(&mut self, lanes: [f64; 4], extra_tail: f64) {
        match &mut self.state {
            TiledAccState::Rmse { acc, tail }
            | TiledAccState::Mse { acc, tail }
            | TiledAccState::R2 { acc, tail, .. } => {
                acc[0] += lanes[0];
                acc[1] += lanes[1];
                acc[2] += lanes[2];
                acc[3] += lanes[3];
                *tail += extra_tail;
            }
            _ => unreachable!("add_sq_diff_lanes requires is_sq_diff() == true"),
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
            TiledAccState::Mse { acc, tail } => {
                let sum_sq = reduce4(acc, tail);
                if sum_sq.is_finite() {
                    Some(sum_sq / (n as f64))
                } else {
                    None
                }
            }
            TiledAccState::Rmse { acc, tail } => {
                let sum_sq = reduce4(acc, tail);
                if is_reliable_sum_sq(sum_sq) {
                    Some((sum_sq / (n as f64)).sqrt())
                } else {
                    None
                }
            }
            TiledAccState::Mae { acc, tail } | TiledAccState::MaeInt { acc, tail } => {
                let sum = reduce4(acc, tail);
                (!sum.is_infinite()).then(|| sum / (n as f64))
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
            TiledAccState::SigmoidRmse { sigma, acc, tail } => {
                if !sigma.is_finite() || sigma <= 0.0 {
                    return Some(f64::NAN);
                }
                Some((reduce4(acc, tail) / (n as f64)).sqrt())
            }
            TiledAccState::BalancedSigmoidRmse {
                n0, n1, valid, acc, ..
            } => {
                if !valid {
                    return Some(f64::NAN);
                }
                Some(acc.finalize(n0, n1))
            }
            TiledAccState::LogLoss {
                valid, acc, tail, ..
            } => {
                if !valid {
                    return Some(f64::NAN);
                }
                let sum = reduce4(acc, tail);
                if sum.is_finite() || sum.is_nan() {
                    Some(sum / (n as f64))
                } else {
                    None
                }
            }
            TiledAccState::BalancedLogLoss {
                n0, n1, valid, acc, ..
            } => {
                if !valid {
                    return Some(f64::NAN);
                }
                let sum0 = reduce4(acc.acc0, acc.tail0);
                let sum1 = reduce4(acc.acc1, acc.tail1);
                if (sum0.is_finite() || sum0.is_nan()) && (sum1.is_finite() || sum1.is_nan()) {
                    Some(acc.finalize_mean(n0, n1))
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
    fn mse_and_tiled_acc_are_overflow_safe_and_preserve_non_finite_semantics() {
        // sum_sq = 1e308 + 1e308 = +Inf, while true MSE = 1e308 <= f64::MAX.
        let yt = [0.0, 0.0];
        let yp = [1e154, 1e154];
        let val = mse(&yt, &yp);
        assert!(val.is_finite(), "expected finite MSE, got {val}");
        assert!((val - 1e308).abs() <= 1e294);

        // TiledFitnessAcc::finish returns None on overflow, routing into fallback cleanly.
        let mse_metric = FitnessMetric::from(FitnessKind::Mse);
        let prepared = PreparedMetric::prepare(&mse_metric, &yt);
        let mut acc = TiledFitnessAcc::new(&prepared);
        acc.push_tile(&yt, &yp);
        assert!(acc.finish(yt.len()).is_none());
        assert_eq!(prepared.evaluate(&yt, &yp).to_bits(), val.to_bits());

        // Opposite-sign extreme finite inputs whose true MSE genuinely exceeds f64::MAX -> +Inf.
        assert_eq!(mse(&[1e308, -1e308], &[-1e308, 1e308]), f64::INFINITY);
        // Same inputs equal -> exact 0.0 even when raw sum_sq hits fallback? Wait: check non-finite cases too.
        assert!(mse(&[f64::INFINITY, 0.0], &[f64::INFINITY, 0.0]).is_nan());
        assert!(mse(&[0.0, 1.0], &[f64::NAN, 1.0]).is_nan());
        assert_eq!(mse(&[f64::INFINITY, 0.0], &[0.0, 0.0]), f64::INFINITY);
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
        assert_eq!(
            r2_score(&big_t, &[1e200, f64::INFINITY, 3e200]),
            f64::NEG_INFINITY
        );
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
        acc_exact.push_clamped_tile(
            &const_max,
            &[CLAMP_MAX, 2e12, 1e30, f64::INFINITY, CLAMP_MAX],
        );
        assert_eq!(acc_exact.finish(const_max.len()), Some(1.0));

        let mut acc_nan = TiledFitnessAcc::new(&r2_const);
        acc_nan.push_clamped_tile(
            &const_max,
            &[CLAMP_MAX, f64::NAN, CLAMP_MAX, CLAMP_MAX, CLAMP_MAX],
        );
        assert!(acc_nan.finish(const_max.len()).unwrap().is_nan());

        // Verify NaN propagation through clamped MaeInt / Mse.
        let mae_int_metric = FitnessMetric::from(FitnessKind::MaeInt);
        let mae_int_prep = PreparedMetric::prepare(&mae_int_metric, &y_true[..5]);
        let mut acc_mi = TiledFitnessAcc::new(&mae_int_prep);
        acc_mi.push_clamped_tile(&y_true[..5], &[1.5, f64::INFINITY, f64::NAN, -2e12, 0.5]);
        assert!(acc_mi.finish(5).unwrap().is_nan());
    }

    fn scalar_ref_sigmoid_rmse(y_true: &[f64], y_pred: &[f64], sigma: f64) -> f64 {
        let sum: f64 = y_true
            .iter()
            .zip(y_pred.iter())
            .map(|(&y, &z)| {
                let d = crate::functions::sigmoid(sigma * z) - y;
                d * d
            })
            .sum();
        (sum / (y_true.len() as f64)).sqrt()
    }

    fn scalar_ref_balanced_sigmoid_rmse(y_true: &[f64], y_pred: &[f64], sigma: f64) -> f64 {
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut n0 = 0usize;
        let mut n1 = 0usize;
        for (&y, &z) in y_true.iter().zip(y_pred.iter()) {
            let d = crate::functions::sigmoid(sigma * z) - y;
            if y == 0.0 {
                s0 += d * d;
                n0 += 1;
            } else {
                s1 += d * d;
                n1 += 1;
            }
        }
        (0.5 * (s1 / (n1 as f64) + s0 / (n0 as f64))).sqrt()
    }

    #[test]
    fn sigmoid_and_balanced_sigmoid_rmse_edge_cases_return_nan() {
        // Empty slices
        assert!(sigmoid_rmse(&[], &[], 1.0).is_nan());
        assert!(balanced_sigmoid_rmse(&[], &[], 1.0).is_nan());

        // Invalid sigma values
        let y = [0.0, 1.0, 0.0, 1.0];
        let z = [-1.0, 1.0, -0.5, 0.5];
        for bad_sigma in [0.0, -0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(sigmoid_rmse(&y, &z, bad_sigma).is_nan());
            assert!(balanced_sigmoid_rmse(&y, &z, bad_sigma).is_nan());

            let m_ord = FitnessMetric::SigmoidRmse { sigma: bad_sigma };
            let m_bal = FitnessMetric::BalancedSigmoidRmse { sigma: bad_sigma };
            for metric in [&m_ord, &m_bal] {
                let prepared = PreparedMetric::prepare(metric, &y);
                assert!(prepared.evaluate(&y, &z).is_nan());
                let mut acc = TiledFitnessAcc::new(&prepared);
                acc.push_tile(&y, &z);
                assert!(acc.finish(y.len()).unwrap().is_nan());
            }
        }

        // Single-class targets return NaN for balanced_sigmoid_rmse (and tiled/prepared).
        for single in [&[0.0, 0.0, 0.0, 0.0][..], &[1.0, 1.0, 1.0, 1.0][..]] {
            assert!(balanced_sigmoid_rmse(single, &z, 1.0).is_nan());
            let m_bal = FitnessMetric::balanced_sigmoid_rmse(1.0).unwrap();
            let prep = PreparedMetric::prepare(&m_bal, single);
            assert!(prep.evaluate(single, &z).is_nan());
            let mut acc = TiledFitnessAcc::new(&prep);
            acc.push_tile(single, &z);
            assert!(acc.finish(single.len()).unwrap().is_nan());
        }

        // Non-binary labels return NaN for balanced_sigmoid_rmse.
        for bad_y in [
            [0.0, 0.5, 1.0, 0.0],
            [0.0, -1.0, 1.0, 0.0],
            [0.0, 2.0, 1.0, 0.0],
            [0.0, f64::NAN, 1.0, 0.0],
            [0.0, f64::INFINITY, 1.0, 0.0],
        ] {
            assert!(balanced_sigmoid_rmse(&bad_y, &z, 1.0).is_nan());
            let m_bal = FitnessMetric::balanced_sigmoid_rmse(1.0).unwrap();
            let prep = PreparedMetric::prepare(&m_bal, &bad_y);
            assert!(prep.evaluate(&bad_y, &z).is_nan());
            let mut acc = TiledFitnessAcc::new(&prep);
            acc.push_tile(&bad_y, &z);
            assert!(acc.finish(bad_y.len()).unwrap().is_nan());
        }

        // NaN prediction propagates cleanly through both metrics and tiled accumulators.
        let z_nan = [-1.0, f64::NAN, 0.5, 1.0];
        assert!(sigmoid_rmse(&y, &z_nan, 1.0).is_nan());
        assert!(balanced_sigmoid_rmse(&y, &z_nan, 1.0).is_nan());
        for metric in [
            FitnessMetric::sigmoid_rmse(1.0).unwrap(),
            FitnessMetric::balanced_sigmoid_rmse(1.0).unwrap(),
        ] {
            let prep = PreparedMetric::prepare(&metric, &y);
            let mut acc = TiledFitnessAcc::new(&prep);
            acc.push_tile(&y, &z_nan);
            assert!(acc.finish(y.len()).unwrap().is_nan());
        }

        // Exact extremes: sigmoid(+inf) = 1.0, sigmoid(-inf) = 0.0 -> zero error.
        let z_inf = [
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
        ];
        assert_eq!(sigmoid_rmse(&y, &z_inf, 1.0), 0.0);
        assert_eq!(balanced_sigmoid_rmse(&y, &z_inf, 1.0), 0.0);
    }

    #[test]
    fn balanced_equals_ordinary_when_class_counts_are_equal() {
        for n_per_class in [3usize, 128, 260] {
            let n = 2 * n_per_class;
            let y: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
            let z: Vec<f64> = (0..n)
                .map(|i| ((i as f64) * 0.137).sin() * 4.5 - 0.3)
                .collect();

            for sigma in [0.001, 0.1, 1.0, 5.0] {
                let ord = sigmoid_rmse(&y, &z, sigma);
                let bal = balanced_sigmoid_rmse(&y, &z, sigma);
                assert!(
                    (bal - ord).abs() <= 1e-15,
                    "equal-class mismatch for n={n}, sigma={sigma}: bal={bal}, ord={ord}"
                );
            }
        }
    }

    #[test]
    fn balanced_sigmoid_rmse_is_invariant_under_class_replication() {
        let base_n = 60usize;
        let base_y: Vec<f64> = (0..base_n)
            .map(|i| if i < 17 { 1.0 } else { 0.0 })
            .collect();
        let base_z: Vec<f64> = (0..base_n)
            .map(|i| ((i as f64) * 0.29 - 4.0) * 0.7)
            .collect();

        for sigma in [0.01, 1.0, 3.0] {
            let base_bal = balanced_sigmoid_rmse(&base_y, &base_z, sigma);
            let base_ord = sigmoid_rmse(&base_y, &base_z, sigma);

            for k in [2usize, 5, 10] {
                for replicated_class in [0.0_f64, 1.0_f64] {
                    let mut rep_y = Vec::new();
                    let mut rep_z = Vec::new();
                    for (&y, &z) in base_y.iter().zip(base_z.iter()) {
                        let copies = if y == replicated_class { k } else { 1 };
                        for _ in 0..copies {
                            rep_y.push(y);
                            rep_z.push(z);
                        }
                    }

                    let rep_bal = balanced_sigmoid_rmse(&rep_y, &rep_z, sigma);
                    assert!(
                        (rep_bal - base_bal).abs() <= 1e-14,
                        "replication invariance failed (sigma={sigma}, k={k}, class={replicated_class}): base={base_bal}, rep={rep_bal}"
                    );

                    // Also verify via TiledFitnessAcc over multiple tiles.
                    let metric = FitnessMetric::balanced_sigmoid_rmse(sigma).unwrap();
                    let prep = PreparedMetric::prepare(&metric, &rep_y);
                    let mut acc = TiledFitnessAcc::new(&prep);
                    for (tc, pc) in rep_y.chunks(256).zip(rep_z.chunks(256)) {
                        acc.push_tile(tc, pc);
                    }
                    let tiled_bal = acc.finish(rep_y.len()).unwrap();
                    assert!(
                        (tiled_bal - base_bal).abs() <= 1e-14,
                        "tiled replication invariance failed (sigma={sigma}, k={k}, class={replicated_class})"
                    );

                    // Ordinary sigmoid RMSE must shift when one class is replicated.
                    let rep_ord = sigmoid_rmse(&rep_y, &rep_z, sigma);
                    assert!(
                        (rep_ord - base_ord).abs() > 1e-4,
                        "expected ordinary sigmoid RMSE to change under class replication"
                    );
                }
            }
        }
    }

    #[test]
    fn sigmoid_objectives_depend_substantially_on_sigma() {
        let y = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let z = [-3.0, -2.5, -4.0, 3.0, 2.5, -1.5, 4.0, -2.0, 3.5, -3.5];

        let ord_small = sigmoid_rmse(&y, &z, 0.001);
        let ord_unit = sigmoid_rmse(&y, &z, 1.0);
        assert!(
            (ord_small - ord_unit).abs() > 0.3,
            "expected substantial sigma sensitivity in sigmoid_rmse: small={ord_small}, unit={ord_unit}"
        );

        let bal_small = balanced_sigmoid_rmse(&y, &z, 0.001);
        let bal_unit = balanced_sigmoid_rmse(&y, &z, 1.0);
        assert!(
            (bal_small - bal_unit).abs() > 0.3,
            "expected substantial sigma sensitivity in balanced_sigmoid_rmse: small={bal_small}, unit={bal_unit}"
        );

        // Verify dispatch through evaluate_fitness and TiledFitnessAcc respects sigma too.
        let m_small = FitnessMetric::balanced_sigmoid_rmse(0.001).unwrap();
        let m_unit = FitnessMetric::balanced_sigmoid_rmse(1.0).unwrap();
        assert_eq!(
            evaluate_fitness(&m_small, &y, &z).to_bits(),
            bal_small.to_bits()
        );
        assert_eq!(
            evaluate_fitness(&m_unit, &y, &z).to_bits(),
            bal_unit.to_bits()
        );
    }

    #[test]
    fn sigmoid_population_batched_tiled_and_multithreaded_parity() {
        use rayon::prelude::*;

        let n = 519usize;
        let y_true: Vec<f64> = (0..n).map(|i| if i % 5 == 0 { 1.0 } else { 0.0 }).collect();
        let pop: Vec<Vec<f64>> = (0..16usize)
            .map(|ind| {
                (0..n)
                    .map(|i| {
                        let base = (((i * 7 + ind * 13) as f64) * 0.071).cos() * 6.0;
                        if i % 37 == ind % 37 {
                            base * 1e13
                        } else {
                            base
                        }
                    })
                    .collect()
            })
            .collect();

        for metric in [
            FitnessMetric::sigmoid_rmse(0.001).unwrap(),
            FitnessMetric::sigmoid_rmse(1.0).unwrap(),
            FitnessMetric::balanced_sigmoid_rmse(0.001).unwrap(),
            FitnessMetric::balanced_sigmoid_rmse(1.0).unwrap(),
        ] {
            let sigma = metric.sigma().unwrap();
            let prepared = PreparedMetric::prepare(&metric, &y_true);
            assert!(prepared.supports_tiled_eval());

            // Sequential per-individual evaluation + parity against scalar reference & multiple tile shapes.
            let seq_scores: Vec<f64> = pop
                .iter()
                .map(|preds| {
                    let full = evaluate_fitness(&metric, &y_true, preds);
                    let prep = prepared.evaluate(&y_true, preds);
                    assert_eq!(full.to_bits(), prep.to_bits());

                    let scalar_ref = match metric {
                        FitnessMetric::SigmoidRmse { .. } => {
                            scalar_ref_sigmoid_rmse(&y_true, preds, sigma)
                        }
                        FitnessMetric::BalancedSigmoidRmse { .. } => {
                            scalar_ref_balanced_sigmoid_rmse(&y_true, preds, sigma)
                        }
                        _ => unreachable!(),
                    };
                    assert!(
                        (full - scalar_ref).abs() <= 2e-15,
                        "SIMD vs scalar diff {:e} > 2e-15 for {metric:?}",
                        (full - scalar_ref).abs()
                    );

                    // 256-tile chunks: bit-exact parity with full-slice.
                    let mut acc256 = TiledFitnessAcc::new(&prepared);
                    for (tc, pc) in y_true.chunks(256).zip(preds.chunks(256)) {
                        acc256.push_tile(tc, pc);
                    }
                    let tiled256 = acc256.finish(n).unwrap();
                    assert_eq!(full.to_bits(), tiled256.to_bits());

                    // Oversized single tile (> 256) and non-multiple-of-4 tiles (137): <= 2e-15.
                    let mut acc_big = TiledFitnessAcc::new(&prepared);
                    acc_big.push_tile(&y_true, preds);
                    let tiled_big = acc_big.finish(n).unwrap();
                    assert_eq!(full.to_bits(), tiled_big.to_bits());

                    let mut acc137 = TiledFitnessAcc::new(&prepared);
                    for (tc, pc) in y_true.chunks(137).zip(preds.chunks(137)) {
                        acc137.push_tile(tc, pc);
                    }
                    let tiled137 = acc137.finish(n).unwrap();
                    assert!(
                        (full - tiled137).abs() <= 2e-15,
                        "137-tile mismatch {:e} > 2e-15 for {metric:?}",
                        (full - tiled137).abs()
                    );

                    // Clamped tile matches pre-clamped push_tile bit-for-bit.
                    let clamped: Vec<f64> = preds
                        .iter()
                        .map(|&v| v.clamp(CLAMP_MIN, CLAMP_MAX))
                        .collect();
                    let mut acc_pre = TiledFitnessAcc::new(&prepared);
                    let mut acc_fused = TiledFitnessAcc::new(&prepared);
                    for ((tc, cc), uc) in y_true
                        .chunks(256)
                        .zip(clamped.chunks(256))
                        .zip(preds.chunks(256))
                    {
                        acc_pre.push_tile(tc, cc);
                        acc_fused.push_clamped_tile(tc, uc);
                    }
                    assert_eq!(
                        acc_fused.finish(n).unwrap().to_bits(),
                        acc_pre.finish(n).unwrap().to_bits()
                    );

                    tiled256
                })
                .collect();

            // Multi-threaded 4-thread population evaluation must be bit-exact with 1-thread.
            let pool4 = crate::utils::cached_thread_pool(4)
                .unwrap()
                .expect("expected 4-thread pool");
            let par_scores: Vec<f64> = pool4.install(|| {
                pop.par_iter()
                    .map(|preds| {
                        let mut acc = TiledFitnessAcc::new(&prepared);
                        for (tc, pc) in y_true.chunks(256).zip(preds.chunks(256)) {
                            acc.push_tile(tc, pc);
                        }
                        acc.finish(n).unwrap()
                    })
                    .collect()
            });

            assert_eq!(seq_scores.len(), par_scores.len());
            for (idx, (&s1, &s4)) in seq_scores.iter().zip(par_scores.iter()).enumerate() {
                assert_eq!(
                    s1.to_bits(),
                    s4.to_bits(),
                    "1t vs 4t bit mismatch for individual {idx} on {metric:?}"
                );
            }
        }

        // Tiny sigma (1e-13) where pre-clamping 5e14 -> 1e12 materially changes the sigmoid output.
        let y_small = [0.0, 1.0, 0.0, 1.0, 1.0];
        let unclamped = [5e14, -5e14, f64::INFINITY, f64::NEG_INFINITY, 0.0];
        let clamped: Vec<f64> = unclamped
            .iter()
            .map(|&v| v.clamp(CLAMP_MIN, CLAMP_MAX))
            .collect();
        for metric in [
            FitnessMetric::sigmoid_rmse(1e-13).unwrap(),
            FitnessMetric::balanced_sigmoid_rmse(1e-13).unwrap(),
        ] {
            let prep = PreparedMetric::prepare(&metric, &y_small);
            let mut acc_pre = TiledFitnessAcc::new(&prep);
            acc_pre.push_tile(&y_small, &clamped);
            let mut acc_fused = TiledFitnessAcc::new(&prep);
            acc_fused.push_clamped_tile(&y_small, &unclamped);
            assert_eq!(
                acc_fused.finish(y_small.len()).unwrap().to_bits(),
                acc_pre.finish(y_small.len()).unwrap().to_bits()
            );
        }
    }

    #[test]
    fn log_loss_and_balanced_log_loss_edge_cases_and_extreme_stability() {
        assert!(log_loss(&[], &[], 1.0).is_nan());
        assert!(balanced_log_loss(&[], &[], 1.0).is_nan());

        let y = [0.0, 1.0, 0.0, 1.0];
        let z = [-1.0, 1.0, -0.5, 0.5];
        for bad_sigma in [0.0, -0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(log_loss(&y, &z, bad_sigma).is_nan());
            assert!(balanced_log_loss(&y, &z, bad_sigma).is_nan());

            let m_ord = FitnessMetric::LogLoss { sigma: bad_sigma };
            let m_bal = FitnessMetric::BalancedLogLoss { sigma: bad_sigma };
            for metric in [&m_ord, &m_bal] {
                let prepared = PreparedMetric::prepare(metric, &y);
                assert!(prepared.evaluate(&y, &z).is_nan());
                let mut acc = TiledFitnessAcc::new(&prepared);
                acc.push_tile(&y, &z);
                assert!(acc.finish(y.len()).unwrap().is_nan());
            }
        }

        // Single-class and non-binary targets return NaN for balanced_log_loss.
        for single in [&[0.0, 0.0, 0.0, 0.0][..], &[1.0, 1.0, 1.0, 1.0][..]] {
            assert!(balanced_log_loss(single, &z, 1.0).is_nan());
            let m_bal = FitnessMetric::balanced_log_loss(1.0).unwrap();
            let prep = PreparedMetric::prepare(&m_bal, single);
            assert!(prep.evaluate(single, &z).is_nan());
            let mut acc = TiledFitnessAcc::new(&prep);
            acc.push_tile(single, &z);
            assert!(acc.finish(single.len()).unwrap().is_nan());
        }

        for bad_y in [
            [0.0, 0.5, 1.0, 0.0],
            [0.0, -1.0, 1.0, 0.0],
            [0.0, 2.0, 1.0, 0.0],
            [0.0, f64::NAN, 1.0, 0.0],
            [0.0, f64::INFINITY, 1.0, 0.0],
        ] {
            assert!(balanced_log_loss(&bad_y, &z, 1.0).is_nan());
            let m_bal = FitnessMetric::balanced_log_loss(1.0).unwrap();
            let prep = PreparedMetric::prepare(&m_bal, &bad_y);
            assert!(prep.evaluate(&bad_y, &z).is_nan());
            let mut acc = TiledFitnessAcc::new(&prep);
            acc.push_tile(&bad_y, &z);
            assert!(acc.finish(bad_y.len()).unwrap().is_nan());
        }

        // Large-magnitude ±1e6 finite scores: confident correct -> ~0, confident wrong -> ~1e6.
        let z_large_ok = [-1e6, 1e6, -1e6, 1e6];
        assert_eq!(log_loss(&y, &z_large_ok, 1.0), 0.0);
        assert_eq!(balanced_log_loss(&y, &z_large_ok, 1.0), 0.0);

        let z_large_bad = [1e6, -1e6, 1e6, -1e6];
        assert!((log_loss(&y, &z_large_bad, 1.0) - 1e6).abs() < 1e-9);
        assert!((balanced_log_loss(&y, &z_large_bad, 1.0) - 1e6).abs() < 1e-9);

        // ±Inf stability without 0.0 * Inf = NaN.
        let z_inf_ok = [
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
        ];
        assert_eq!(log_loss(&y, &z_inf_ok, 1.0), 0.0);
        assert_eq!(balanced_log_loss(&y, &z_inf_ok, 1.0), 0.0);

        let z_inf_bad = [f64::INFINITY, 1.0, -1.0, f64::INFINITY];
        assert_eq!(log_loss(&y, &z_inf_bad, 1.0), f64::INFINITY);
        assert_eq!(balanced_log_loss(&y, &z_inf_bad, 1.0), f64::INFINITY);

        // NaN propagation.
        let z_nan = [-1.0, f64::NAN, 0.5, 1.0];
        assert!(log_loss(&y, &z_nan, 1.0).is_nan());
        assert!(balanced_log_loss(&y, &z_nan, 1.0).is_nan());
        for metric in [
            FitnessMetric::log_loss(1.0).unwrap(),
            FitnessMetric::balanced_log_loss(1.0).unwrap(),
        ] {
            let prep = PreparedMetric::prepare(&metric, &y);
            let mut acc = TiledFitnessAcc::new(&prep);
            acc.push_tile(&y, &z_nan);
            assert!(acc.finish(y.len()).unwrap().is_nan());
        }
    }

    #[test]
    fn log_loss_tiled_parity_with_prepared_and_classification_reference() {
        let n = 519usize;
        let y_true: Vec<f64> = (0..n).map(|i| if i % 5 == 0 { 1.0 } else { 0.0 }).collect();
        let preds: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.137).cos() * 6.0 - 0.4)
            .collect();

        for sigma in [0.001, 0.25, 1.0, 3.0] {
            let m_ll = FitnessMetric::log_loss(sigma).unwrap();
            let prep_ll = PreparedMetric::prepare(&m_ll, &y_true);
            assert!(prep_ll.supports_tiled_eval());

            let full = evaluate_fitness(&m_ll, &y_true, &preds);
            let prep_val = prep_ll.evaluate(&y_true, &preds);
            assert_eq!(full.to_bits(), prep_val.to_bits());

            let ref_ll = crate::classification::log_loss_scores(&y_true, &preds, sigma).unwrap();
            assert!(
                (full - ref_ll).abs() <= 1e-14,
                "log_loss vs log_loss_scores diff {:e} > 1e-14",
                (full - ref_ll).abs()
            );

            // TILE = 256 unclamped bit-exact parity.
            let mut acc256 = TiledFitnessAcc::new(&prep_ll);
            for (tc, pc) in y_true.chunks(256).zip(preds.chunks(256)) {
                acc256.push_tile(tc, pc);
            }
            assert_eq!(full.to_bits(), acc256.finish(n).unwrap().to_bits());

            // BalancedLogLoss TILE = 256 unclamped bit-exact parity.
            let m_bll = FitnessMetric::balanced_log_loss(sigma).unwrap();
            let prep_bll = PreparedMetric::prepare(&m_bll, &y_true);
            let full_bal = evaluate_fitness(&m_bll, &y_true, &preds);
            assert_eq!(
                full_bal.to_bits(),
                prep_bll.evaluate(&y_true, &preds).to_bits()
            );

            let mut acc_bal = TiledFitnessAcc::new(&prep_bll);
            for (tc, pc) in y_true.chunks(256).zip(preds.chunks(256)) {
                acc_bal.push_tile(tc, pc);
            }
            assert_eq!(full_bal.to_bits(), acc_bal.finish(n).unwrap().to_bits());
        }

        // Clamped TILE = 256 bit-exact parity with pre-clamped evaluation on extreme scores.
        let unclamped: Vec<f64> = (0..n)
            .map(|i| match i % 5 {
                0 => 5e14,
                1 => -5e14,
                2 => f64::INFINITY,
                3 => f64::NEG_INFINITY,
                _ => ((i as f64) * 0.21).sin() * 3.0,
            })
            .collect();
        let clamped: Vec<f64> = unclamped
            .iter()
            .map(|&v| v.clamp(CLAMP_MIN, CLAMP_MAX))
            .collect();

        for metric in [
            FitnessMetric::log_loss(1e-13).unwrap(),
            FitnessMetric::balanced_log_loss(1e-13).unwrap(),
            FitnessMetric::log_loss(1.0).unwrap(),
            FitnessMetric::balanced_log_loss(1.0).unwrap(),
        ] {
            let prep = PreparedMetric::prepare(&metric, &y_true);
            let expected = prep.evaluate(&y_true, &clamped);
            let mut acc_pre = TiledFitnessAcc::new(&prep);
            let mut acc_fused = TiledFitnessAcc::new(&prep);
            for ((tc, cc), uc) in y_true
                .chunks(256)
                .zip(clamped.chunks(256))
                .zip(unclamped.chunks(256))
            {
                acc_pre.push_tile(tc, cc);
                acc_fused.push_clamped_tile(tc, uc);
            }
            assert_eq!(
                acc_pre.finish(n).unwrap().to_bits(),
                expected.to_bits(),
                "pre-clamped tiled mismatch for {metric:?}"
            );
            assert_eq!(
                acc_fused.finish(n).unwrap().to_bits(),
                expected.to_bits(),
                "fused clamped tiled mismatch for {metric:?}"
            );
        }
    }

    #[test]
    fn balanced_log_loss_equals_log_loss_when_balanced_and_is_replication_invariant() {
        let n = 60usize;
        let y_eq: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
        let z_eq: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin() * 4.0).collect();
        for sigma in [0.01, 1.0, 2.5] {
            let ll = log_loss(&y_eq, &z_eq, sigma);
            let bll = balanced_log_loss(&y_eq, &z_eq, sigma);
            assert!(
                (ll - bll).abs() <= 1e-15,
                "equal-class mismatch at sigma={sigma}: ll={ll}, bll={bll}"
            );
        }

        let base_y: Vec<f64> = (0..n).map(|i| if i < 17 { 1.0 } else { 0.0 }).collect();
        let base_z: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29 - 4.0) * 0.7).collect();
        for sigma in [0.01, 1.0, 3.0] {
            let base_bll = balanced_log_loss(&base_y, &base_z, sigma);
            let base_ll = log_loss(&base_y, &base_z, sigma);

            for k in [2usize, 5, 10] {
                for replicated_class in [0.0_f64, 1.0_f64] {
                    let mut rep_y = Vec::new();
                    let mut rep_z = Vec::new();
                    for (&y, &z) in base_y.iter().zip(base_z.iter()) {
                        let copies = if y == replicated_class { k } else { 1 };
                        for _ in 0..copies {
                            rep_y.push(y);
                            rep_z.push(z);
                        }
                    }
                    let rep_bll = balanced_log_loss(&rep_y, &rep_z, sigma);
                    assert!(
                        (rep_bll - base_bll).abs() <= 1e-14,
                        "replication invariance failed (sigma={sigma}, k={k}, class={replicated_class}): base={base_bll}, rep={rep_bll}"
                    );
                    let rep_ll = log_loss(&rep_y, &rep_z, sigma);
                    assert!(
                        (rep_ll - base_ll).abs() > 1e-4,
                        "expected ordinary log_loss to shift under class replication"
                    );
                }
            }
        }
    }
}
