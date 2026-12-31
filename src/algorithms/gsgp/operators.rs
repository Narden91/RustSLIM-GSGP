use crate::fitness::{PreparedMetric, TiledFitnessAcc, EVAL_TILE};
#[cfg(target_arch = "x86_64")]
use crate::functions::{clamp_vec_avx2, sigmoid_slice_avx2_fma};
use crate::functions::{has_avx2_fma, sigmoid_slice_in_place};
#[cfg(target_arch = "x86_64")]
use crate::tree::eval_compiled_slice_into_tile_avx2;
use crate::tree::{
    eval_compiled_slice_into_tile, AlignedTile, CompiledSlice, EvalScratch, ExprKey, ExprNode,
    RpnOp,
};
use crate::types::{Matrix, Result, CLAMP_MAX, CLAMP_MIN};

const FUSED_TILE: usize = EVAL_TILE;

#[inline(always)]
fn maybe_clamp<const CLAMP: bool>(v: f64) -> f64 {
    if CLAMP {
        v.clamp(CLAMP_MIN, CLAMP_MAX)
    } else {
        v
    }
}

fn assert_same_len(op_name: &str, expected: usize, actual: usize, label: &str) {
    assert_eq!(
        expected, actual,
        "{op_name}: {label} length ({actual}) does not match expected length ({expected})"
    );
}

#[inline(always)]
fn mix_crossover(p1: f64, p2: f64, r: f64) -> f64 {
    if r == 0.0 {
        p2
    } else if r == 1.0 {
        p1
    } else {
        p1 * r + (1.0 - r) * p2
    }
}

#[inline(always)]
fn std_two_tree_step(p: f64, r1: f64, r2: f64, ms: f64) -> f64 {
    p + ms * (r1 - r2)
}

#[inline(always)]
fn prod_two_tree_step(p: f64, r1: f64, r2: f64, ms: f64) -> f64 {
    p * (1.0 + ms * (r1 - r2))
}

#[inline(always)]
fn std_one_tree_step(p: f64, r: f64, ms: f64) -> f64 {
    p + ms * (1.0 - 2.0 / (1.0 + r.abs()))
}

#[inline(always)]
fn prod_one_tree_step(p: f64, r: f64, ms: f64) -> f64 {
    p * (1.0 + ms * (1.0 - 2.0 / (1.0 + r.abs())))
}

/// Bit-exact branchless AVX2 geometric crossover: `r == 0.0 => p2`, `r == 1.0 => p1`,
/// else `p1 * r + (1.0 - r) * p2` (non-FMA for 0.0 ULP parity with scalar `mix_crossover`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn mix_crossover_vec_avx2(
    p1: std::arch::x86_64::__m256d,
    p2: std::arch::x86_64::__m256d,
    r: std::arch::x86_64::__m256d,
    zero: std::arch::x86_64::__m256d,
    one: std::arch::x86_64::__m256d,
) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_blendv_pd, _mm256_cmp_pd, _mm256_mul_pd, _mm256_sub_pd, _CMP_EQ_OQ,
    };
    let is_r0 = _mm256_cmp_pd::<_CMP_EQ_OQ>(r, zero);
    let is_r1 = _mm256_cmp_pd::<_CMP_EQ_OQ>(r, one);
    let mixed = _mm256_add_pd(
        _mm256_mul_pd(p1, r),
        _mm256_mul_pd(_mm256_sub_pd(one, r), p2),
    );
    _mm256_blendv_pd(_mm256_blendv_pd(mixed, p2, is_r0), p1, is_r1)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn crossover_tile_avx2<const CLAMP: bool>(
    p1: *const f64,
    p2: *const f64,
    r: *const f64,
    dst: *mut f64,
    len: usize,
) {
    use std::arch::x86_64::{_mm256_loadu_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd};
    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let mut i = 0usize;
    while i + 4 <= len {
        let mut v = mix_crossover_vec_avx2(
            _mm256_loadu_pd(p1.add(i)),
            _mm256_loadu_pd(p2.add(i)),
            _mm256_loadu_pd(r.add(i)),
            zero,
            one,
        );
        if CLAMP {
            v = clamp_vec_avx2(v, lo, hi);
        }
        _mm256_storeu_pd(dst.add(i), v);
        i += 4;
    }
    while i < len {
        dst.add(i).write(maybe_clamp::<CLAMP>(mix_crossover(
            *p1.add(i),
            *p2.add(i),
            *r.add(i),
        )));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn crossover_tile_sq_diff_avx2<const CLAMP: bool>(
    p1: *const f64,
    p2: *const f64,
    r: *const f64,
    y: *const f64,
    dst: *mut f64,
    len: usize,
    acc: &mut [f64; 4],
    tail: &mut f64,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd, _mm256_sub_pd,
    };
    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let mut va = _mm256_loadu_pd(acc.as_ptr());
    let mut i = 0usize;
    while i + 4 <= len {
        let mut v = mix_crossover_vec_avx2(
            _mm256_loadu_pd(p1.add(i)),
            _mm256_loadu_pd(p2.add(i)),
            _mm256_loadu_pd(r.add(i)),
            zero,
            one,
        );
        if CLAMP {
            v = clamp_vec_avx2(v, lo, hi);
        }
        _mm256_storeu_pd(dst.add(i), v);
        let d = _mm256_sub_pd(_mm256_loadu_pd(y.add(i)), v);
        va = _mm256_add_pd(va, _mm256_mul_pd(d, d));
        i += 4;
    }
    _mm256_storeu_pd(acc.as_mut_ptr(), va);
    while i < len {
        let v = maybe_clamp::<CLAMP>(mix_crossover(*p1.add(i), *p2.add(i), *r.add(i)));
        dst.add(i).write(v);
        let d = *y.add(i) - v;
        *tail += d * d;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn two_tree_tile_avx2<const PRODUCT: bool, const CLAMP: bool>(
    p: *const f64,
    r1: *const f64,
    r2: *const f64,
    ms: f64,
    dst: *mut f64,
    len: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
        _mm256_sub_pd,
    };
    let vms = _mm256_set1_pd(ms);
    let one = _mm256_set1_pd(1.0);
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let mut i = 0usize;
    while i + 4 <= len {
        let vp = _mm256_loadu_pd(p.add(i));
        let scaled = _mm256_mul_pd(
            vms,
            _mm256_sub_pd(_mm256_loadu_pd(r1.add(i)), _mm256_loadu_pd(r2.add(i))),
        );
        let mut v = if PRODUCT {
            _mm256_mul_pd(vp, _mm256_add_pd(one, scaled))
        } else {
            _mm256_add_pd(vp, scaled)
        };
        if CLAMP {
            v = clamp_vec_avx2(v, lo, hi);
        }
        _mm256_storeu_pd(dst.add(i), v);
        i += 4;
    }
    while i < len {
        let raw = if PRODUCT {
            prod_two_tree_step(*p.add(i), *r1.add(i), *r2.add(i), ms)
        } else {
            std_two_tree_step(*p.add(i), *r1.add(i), *r2.add(i), ms)
        };
        dst.add(i).write(maybe_clamp::<CLAMP>(raw));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn two_tree_tile_sq_diff_avx2<const PRODUCT: bool, const CLAMP: bool>(
    p: *const f64,
    r1: *const f64,
    r2: *const f64,
    y: *const f64,
    ms: f64,
    dst: *mut f64,
    len: usize,
    acc: &mut [f64; 4],
    tail: &mut f64,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
        _mm256_sub_pd,
    };
    let vms = _mm256_set1_pd(ms);
    let one = _mm256_set1_pd(1.0);
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let mut va = _mm256_loadu_pd(acc.as_ptr());
    let mut i = 0usize;
    while i + 4 <= len {
        let vp = _mm256_loadu_pd(p.add(i));
        let scaled = _mm256_mul_pd(
            vms,
            _mm256_sub_pd(_mm256_loadu_pd(r1.add(i)), _mm256_loadu_pd(r2.add(i))),
        );
        let mut v = if PRODUCT {
            _mm256_mul_pd(vp, _mm256_add_pd(one, scaled))
        } else {
            _mm256_add_pd(vp, scaled)
        };
        if CLAMP {
            v = clamp_vec_avx2(v, lo, hi);
        }
        _mm256_storeu_pd(dst.add(i), v);
        let d = _mm256_sub_pd(_mm256_loadu_pd(y.add(i)), v);
        va = _mm256_add_pd(va, _mm256_mul_pd(d, d));
        i += 4;
    }
    _mm256_storeu_pd(acc.as_mut_ptr(), va);
    while i < len {
        let raw = if PRODUCT {
            prod_two_tree_step(*p.add(i), *r1.add(i), *r2.add(i), ms)
        } else {
            std_two_tree_step(*p.add(i), *r1.add(i), *r2.add(i), ms)
        };
        let v = maybe_clamp::<CLAMP>(raw);
        dst.add(i).write(v);
        let d = *y.add(i) - v;
        *tail += d * d;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn one_tree_tile_avx2<const PRODUCT: bool, const CLAMP: bool>(
    p: *const f64,
    r1: *const f64,
    ms: f64,
    dst: *mut f64,
    len: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_andnot_pd, _mm256_div_pd, _mm256_loadu_pd, _mm256_mul_pd,
        _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };
    let sign = _mm256_set1_pd(-0.0_f64);
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let vms = _mm256_set1_pd(ms);
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let mut i = 0usize;
    while i + 8 <= len {
        let a0 = _mm256_andnot_pd(sign, _mm256_loadu_pd(r1.add(i)));
        let a1 = _mm256_andnot_pd(sign, _mm256_loadu_pd(r1.add(i + 4)));
        let q0 = _mm256_div_pd(two, _mm256_add_pd(one, a0));
        let q1 = _mm256_div_pd(two, _mm256_add_pd(one, a1));
        let s0 = _mm256_mul_pd(vms, _mm256_sub_pd(one, q0));
        let s1 = _mm256_mul_pd(vms, _mm256_sub_pd(one, q1));
        let vp0 = _mm256_loadu_pd(p.add(i));
        let vp1 = _mm256_loadu_pd(p.add(i + 4));
        let mut v0 = if PRODUCT {
            _mm256_mul_pd(vp0, _mm256_add_pd(one, s0))
        } else {
            _mm256_add_pd(vp0, s0)
        };
        let mut v1 = if PRODUCT {
            _mm256_mul_pd(vp1, _mm256_add_pd(one, s1))
        } else {
            _mm256_add_pd(vp1, s1)
        };
        if CLAMP {
            v0 = clamp_vec_avx2(v0, lo, hi);
            v1 = clamp_vec_avx2(v1, lo, hi);
        }
        _mm256_storeu_pd(dst.add(i), v0);
        _mm256_storeu_pd(dst.add(i + 4), v1);
        i += 8;
    }
    while i + 4 <= len {
        let a0 = _mm256_andnot_pd(sign, _mm256_loadu_pd(r1.add(i)));
        let q0 = _mm256_div_pd(two, _mm256_add_pd(one, a0));
        let s0 = _mm256_mul_pd(vms, _mm256_sub_pd(one, q0));
        let vp0 = _mm256_loadu_pd(p.add(i));
        let mut v0 = if PRODUCT {
            _mm256_mul_pd(vp0, _mm256_add_pd(one, s0))
        } else {
            _mm256_add_pd(vp0, s0)
        };
        if CLAMP {
            v0 = clamp_vec_avx2(v0, lo, hi);
        }
        _mm256_storeu_pd(dst.add(i), v0);
        i += 4;
    }
    while i < len {
        let raw = if PRODUCT {
            prod_one_tree_step(*p.add(i), *r1.add(i), ms)
        } else {
            std_one_tree_step(*p.add(i), *r1.add(i), ms)
        };
        dst.add(i).write(maybe_clamp::<CLAMP>(raw));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn one_tree_tile_sq_diff_avx2<const PRODUCT: bool, const CLAMP: bool>(
    p: *const f64,
    r1: *const f64,
    y: *const f64,
    ms: f64,
    dst: *mut f64,
    len: usize,
    acc: &mut [f64; 4],
    tail: &mut f64,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_andnot_pd, _mm256_div_pd, _mm256_loadu_pd, _mm256_mul_pd,
        _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };
    let sign = _mm256_set1_pd(-0.0_f64);
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let vms = _mm256_set1_pd(ms);
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let mut va = _mm256_loadu_pd(acc.as_ptr());
    let mut i = 0usize;
    while i + 8 <= len {
        let a0 = _mm256_andnot_pd(sign, _mm256_loadu_pd(r1.add(i)));
        let a1 = _mm256_andnot_pd(sign, _mm256_loadu_pd(r1.add(i + 4)));
        let q0 = _mm256_div_pd(two, _mm256_add_pd(one, a0));
        let q1 = _mm256_div_pd(two, _mm256_add_pd(one, a1));
        let s0 = _mm256_mul_pd(vms, _mm256_sub_pd(one, q0));
        let s1 = _mm256_mul_pd(vms, _mm256_sub_pd(one, q1));
        let vp0 = _mm256_loadu_pd(p.add(i));
        let vp1 = _mm256_loadu_pd(p.add(i + 4));
        let mut v0 = if PRODUCT {
            _mm256_mul_pd(vp0, _mm256_add_pd(one, s0))
        } else {
            _mm256_add_pd(vp0, s0)
        };
        let mut v1 = if PRODUCT {
            _mm256_mul_pd(vp1, _mm256_add_pd(one, s1))
        } else {
            _mm256_add_pd(vp1, s1)
        };
        if CLAMP {
            v0 = clamp_vec_avx2(v0, lo, hi);
            v1 = clamp_vec_avx2(v1, lo, hi);
        }
        _mm256_storeu_pd(dst.add(i), v0);
        _mm256_storeu_pd(dst.add(i + 4), v1);
        let d0 = _mm256_sub_pd(_mm256_loadu_pd(y.add(i)), v0);
        let d1 = _mm256_sub_pd(_mm256_loadu_pd(y.add(i + 4)), v1);
        va = _mm256_add_pd(va, _mm256_mul_pd(d0, d0));
        va = _mm256_add_pd(va, _mm256_mul_pd(d1, d1));
        i += 8;
    }
    while i + 4 <= len {
        let a0 = _mm256_andnot_pd(sign, _mm256_loadu_pd(r1.add(i)));
        let q0 = _mm256_div_pd(two, _mm256_add_pd(one, a0));
        let s0 = _mm256_mul_pd(vms, _mm256_sub_pd(one, q0));
        let vp0 = _mm256_loadu_pd(p.add(i));
        let mut v0 = if PRODUCT {
            _mm256_mul_pd(vp0, _mm256_add_pd(one, s0))
        } else {
            _mm256_add_pd(vp0, s0)
        };
        if CLAMP {
            v0 = clamp_vec_avx2(v0, lo, hi);
        }
        _mm256_storeu_pd(dst.add(i), v0);
        let d0 = _mm256_sub_pd(_mm256_loadu_pd(y.add(i)), v0);
        va = _mm256_add_pd(va, _mm256_mul_pd(d0, d0));
        i += 4;
    }
    _mm256_storeu_pd(acc.as_mut_ptr(), va);
    while i < len {
        let raw = if PRODUCT {
            prod_one_tree_step(*p.add(i), *r1.add(i), ms)
        } else {
            std_one_tree_step(*p.add(i), *r1.add(i), ms)
        };
        let v = maybe_clamp::<CLAMP>(raw);
        dst.add(i).write(v);
        let d = *y.add(i) - v;
        *tail += d * d;
        i += 1;
    }
}

/// Target buffer strategy for GSGP single-parent mutation (recycled out-of-place or in-place).
pub(super) enum GsgpTarget<'a> {
    OutOfPlace { parent: &'a [f64], out: Vec<f64> },
    InPlace(Vec<f64>),
}

/// Target buffer strategy for GSGP two-parent crossover (recycled out-of-place or in-place).
pub(super) enum GsgpCrossoverTarget<'a> {
    OutOfPlace {
        p1: &'a [f64],
        p2: &'a [f64],
        out: Vec<f64>,
    },
    InPlaceP1 {
        p1: Vec<f64>,
        p2: &'a [f64],
    },
    InPlaceP2 {
        p1: &'a [f64],
        p2: Vec<f64>,
    },
    InPlaceSelf(Vec<f64>),
}

/// Source for a random tree inside fused GSGP evaluation.
#[derive(Clone, Copy)]
pub(super) enum GsgpTreeSource<'a> {
    Cached(&'a [f64]),
    Expr(&'a ExprNode),
}

#[derive(Clone, Copy)]
enum CompiledGsgpSource<'a> {
    Cached(&'a [f64]),
    Compiled(CompiledSlice),
}

impl<'a> CompiledGsgpSource<'a> {
    #[inline]
    fn stack_slots(self) -> usize {
        match self {
            Self::Cached(_) => 1,
            Self::Compiled(s) => s.stack_slots(),
        }
    }
}

#[inline]
fn eval_gsgp_src_tile_scalar<'a>(
    src: CompiledGsgpSource<'a>,
    logistic: bool,
    ops: &[RpnOp],
    x: &Matrix,
    start: usize,
    len: usize,
    stack: &'a mut [AlignedTile],
) -> &'a [f64] {
    match src {
        CompiledGsgpSource::Cached(s) => &s[start..start + len],
        CompiledGsgpSource::Compiled(cs) => {
            let t = eval_compiled_slice_into_tile(cs, ops, x, start, len, stack);
            if logistic && !matches!(cs, CompiledSlice::Const(_)) {
                sigmoid_slice_in_place(t);
            }
            &stack[0].0[..len]
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_gsgp_src_tile_avx2<'a>(
    src: CompiledGsgpSource<'a>,
    logistic: bool,
    ops: &[RpnOp],
    x: &Matrix,
    start: usize,
    len: usize,
    stack: &'a mut [AlignedTile],
) -> &'a [f64] {
    match src {
        CompiledGsgpSource::Cached(s) => &s[start..start + len],
        CompiledGsgpSource::Compiled(cs) => {
            let t = eval_compiled_slice_into_tile_avx2(cs, ops, x, start, len, stack);
            if logistic && !matches!(cs, CompiledSlice::Const(_)) {
                sigmoid_slice_avx2_fma(t);
            }
            &stack[0].0[..len]
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fused_crossover_loop_avx2<const CLAMP: bool>(
    p1_ptr: *const f64,
    p2_ptr: *const f64,
    dst_ptr: *mut f64,
    r_src: CompiledGsgpSource<'_>,
    ops: &[RpnOp],
    x: &Matrix,
    y_opt: Option<&[f64]>,
    mut acc_opt: Option<&mut TiledFitnessAcc>,
    stack: &mut [AlignedTile],
) {
    let n = x.n_rows();
    let use_sq_diff = acc_opt.as_ref().is_some_and(|a| a.is_sq_diff());
    let mut sq_lanes = [0.0_f64; 4];
    let mut sq_tail = 0.0_f64;
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(FUSED_TILE);
        let end = start + len;
        let r_tile = eval_gsgp_src_tile_avx2(r_src, true, ops, x, start, len, stack);
        if use_sq_diff {
            let y_ptr = y_opt.expect("y required when scoring").as_ptr();
            crossover_tile_sq_diff_avx2::<CLAMP>(
                p1_ptr.add(start),
                p2_ptr.add(start),
                r_tile.as_ptr(),
                y_ptr.add(start),
                dst_ptr.add(start),
                len,
                &mut sq_lanes,
                &mut sq_tail,
            );
        } else {
            crossover_tile_avx2::<CLAMP>(
                p1_ptr.add(start),
                p2_ptr.add(start),
                r_tile.as_ptr(),
                dst_ptr.add(start),
                len,
            );
            if let Some(ref mut acc) = acc_opt {
                let y = y_opt.expect("y required when scoring");
                let written = std::slice::from_raw_parts(dst_ptr.add(start), len);
                acc.push_tile_avx2::<false>(&y[start..end], written);
            }
        }
        start = end;
    }
    if use_sq_diff {
        if let Some(acc) = acc_opt {
            acc.add_sq_diff_lanes(sq_lanes, sq_tail);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fused_two_tree_loop_avx2<const PRODUCT: bool, const CLAMP: bool>(
    p_ptr: *const f64,
    dst_ptr: *mut f64,
    c1: CompiledGsgpSource<'_>,
    c2: CompiledGsgpSource<'_>,
    same_expr: bool,
    ms: f64,
    ops: &[RpnOp],
    x: &Matrix,
    y_opt: Option<&[f64]>,
    mut acc_opt: Option<&mut TiledFitnessAcc>,
    stack: &mut [AlignedTile],
) {
    let n = x.n_rows();
    let use_sq_diff = acc_opt.as_ref().is_some_and(|a| a.is_sq_diff());
    let mut sq_lanes = [0.0_f64; 4];
    let mut sq_tail = 0.0_f64;
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(FUSED_TILE);
        let end = start + len;
        let (r1_ptr, r2_ptr): (*const f64, *const f64) = if same_expr {
            let t1 = eval_gsgp_src_tile_avx2(c1, true, ops, x, start, len, stack);
            (t1.as_ptr(), t1.as_ptr())
        } else {
            match (c1, c2) {
                (CompiledGsgpSource::Cached(s1), CompiledGsgpSource::Cached(s2)) => {
                    (s1.as_ptr().add(start), s2.as_ptr().add(start))
                }
                (CompiledGsgpSource::Cached(s1), CompiledGsgpSource::Compiled(cs2)) => {
                    let t2 = eval_compiled_slice_into_tile_avx2(cs2, ops, x, start, len, stack);
                    if !matches!(cs2, CompiledSlice::Const(_)) {
                        sigmoid_slice_avx2_fma(t2);
                    }
                    (s1.as_ptr().add(start), stack[0].0.as_ptr())
                }
                (CompiledGsgpSource::Compiled(cs1), CompiledGsgpSource::Cached(s2)) => {
                    let t1 = eval_compiled_slice_into_tile_avx2(cs1, ops, x, start, len, stack);
                    if !matches!(cs1, CompiledSlice::Const(_)) {
                        sigmoid_slice_avx2_fma(t1);
                    }
                    (stack[0].0.as_ptr(), s2.as_ptr().add(start))
                }
                (CompiledGsgpSource::Compiled(cs1), CompiledGsgpSource::Compiled(cs2)) => {
                    {
                        let t1 = eval_compiled_slice_into_tile_avx2(cs1, ops, x, start, len, stack);
                        if !matches!(cs1, CompiledSlice::Const(_)) {
                            sigmoid_slice_avx2_fma(t1);
                        }
                    }
                    let (slot0, rest) = stack.split_at_mut(1);
                    let t2 = eval_compiled_slice_into_tile_avx2(cs2, ops, x, start, len, rest);
                    if !matches!(cs2, CompiledSlice::Const(_)) {
                        sigmoid_slice_avx2_fma(t2);
                    }
                    (slot0[0].0.as_ptr(), rest[0].0.as_ptr())
                }
            }
        };

        if use_sq_diff {
            let y_ptr = y_opt.expect("y required when scoring").as_ptr();
            two_tree_tile_sq_diff_avx2::<PRODUCT, CLAMP>(
                p_ptr.add(start),
                r1_ptr,
                r2_ptr,
                y_ptr.add(start),
                ms,
                dst_ptr.add(start),
                len,
                &mut sq_lanes,
                &mut sq_tail,
            );
        } else {
            two_tree_tile_avx2::<PRODUCT, CLAMP>(
                p_ptr.add(start),
                r1_ptr,
                r2_ptr,
                ms,
                dst_ptr.add(start),
                len,
            );
            if let Some(ref mut acc) = acc_opt {
                let y = y_opt.expect("y required when scoring");
                let written = std::slice::from_raw_parts(dst_ptr.add(start), len);
                acc.push_tile_avx2::<false>(&y[start..end], written);
            }
        }
        start = end;
    }
    if use_sq_diff {
        if let Some(acc) = acc_opt {
            acc.add_sq_diff_lanes(sq_lanes, sq_tail);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fused_one_tree_loop_avx2<const PRODUCT: bool, const CLAMP: bool>(
    p_ptr: *const f64,
    dst_ptr: *mut f64,
    c1: CompiledGsgpSource<'_>,
    ms: f64,
    ops: &[RpnOp],
    x: &Matrix,
    y_opt: Option<&[f64]>,
    mut acc_opt: Option<&mut TiledFitnessAcc>,
    stack: &mut [AlignedTile],
) {
    let n = x.n_rows();
    let use_sq_diff = acc_opt.as_ref().is_some_and(|a| a.is_sq_diff());
    let mut sq_lanes = [0.0_f64; 4];
    let mut sq_tail = 0.0_f64;
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(FUSED_TILE);
        let end = start + len;
        let r1_tile = eval_gsgp_src_tile_avx2(c1, false, ops, x, start, len, stack);
        if use_sq_diff {
            let y_ptr = y_opt.expect("y required when scoring").as_ptr();
            one_tree_tile_sq_diff_avx2::<PRODUCT, CLAMP>(
                p_ptr.add(start),
                r1_tile.as_ptr(),
                y_ptr.add(start),
                ms,
                dst_ptr.add(start),
                len,
                &mut sq_lanes,
                &mut sq_tail,
            );
        } else {
            one_tree_tile_avx2::<PRODUCT, CLAMP>(
                p_ptr.add(start),
                r1_tile.as_ptr(),
                ms,
                dst_ptr.add(start),
                len,
            );
            if let Some(ref mut acc) = acc_opt {
                let y = y_opt.expect("y required when scoring");
                let written = std::slice::from_raw_parts(dst_ptr.add(start), len);
                acc.push_tile_avx2::<false>(&y[start..end], written);
            }
        }
        start = end;
    }
    if use_sq_diff {
        if let Some(acc) = acc_opt {
            acc.add_sq_diff_lanes(sq_lanes, sq_tail);
        }
    }
}

/// Single-pass L1-tiled fused GSGP geometric crossover + optional clamp + training fitness.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_and_crossover_fused(
    target: GsgpCrossoverTarget<'_>,
    r_src: GsgpTreeSource<'_>,
    x_train: &Matrix,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp: bool,
    scratch: &mut EvalScratch,
) -> Result<(Vec<f64>, f64)> {
    let n = x_train.n_rows();
    assert_same_len("eval_and_crossover_fused", n, y_true.len(), "y_true");
    scratch.clear_ops();
    let cr = match r_src {
        GsgpTreeSource::Cached(s) => CompiledGsgpSource::Cached(s),
        GsgpTreeSource::Expr(e) => {
            CompiledGsgpSource::Compiled(scratch.compile_append(e, x_train.n_cols(), true)?)
        }
    };
    scratch.ensure_tile_stack_pub(cr.stack_slots().max(1));
    let (ops, stack) = scratch.ops_and_stack();

    let supports_tiled = metric.supports_tiled_eval();
    let mut acc = TiledFitnessAcc::new(metric);

    let (mut out_buf, in_place, p1_slice_opt, p2_slice_opt) = match target {
        GsgpCrossoverTarget::OutOfPlace { p1, p2, mut out } => {
            assert_same_len("eval_and_crossover_fused", n, p1.len(), "p1");
            assert_same_len("eval_and_crossover_fused", n, p2.len(), "p2");
            out.clear();
            out.reserve(n);
            (out, 0, Some(p1), Some(p2))
        }
        GsgpCrossoverTarget::InPlaceP1 { p1, p2 } => {
            assert_same_len("eval_and_crossover_fused", n, p1.len(), "p1");
            assert_same_len("eval_and_crossover_fused", n, p2.len(), "p2");
            (p1, 1, None, Some(p2))
        }
        GsgpCrossoverTarget::InPlaceP2 { p1, p2 } => {
            assert_same_len("eval_and_crossover_fused", n, p1.len(), "p1");
            assert_same_len("eval_and_crossover_fused", n, p2.len(), "p2");
            (p2, 2, Some(p1), None)
        }
        GsgpCrossoverTarget::InPlaceSelf(p) => {
            assert_same_len("eval_and_crossover_fused", n, p.len(), "p");
            (p, 3, None, None)
        }
    };

    #[cfg(target_arch = "x86_64")]
    let done_avx2 = if has_avx2_fma() {
        let dst_ptr = out_buf.as_mut_ptr();
        let p1_ptr = match p1_slice_opt {
            Some(s) => s.as_ptr(),
            None => dst_ptr as *const f64,
        };
        let p2_ptr = match p2_slice_opt {
            Some(s) => s.as_ptr(),
            None => dst_ptr as *const f64,
        };
        // SAFETY: Runtime feature detection confirmed AVX2+FMA; out_buf has capacity >= n
        // (and len == n when in-place).
        unsafe {
            if clamp {
                fused_crossover_loop_avx2::<true>(
                    p1_ptr,
                    p2_ptr,
                    dst_ptr,
                    cr,
                    ops,
                    x_train,
                    Some(y_true),
                    supports_tiled.then_some(&mut acc),
                    stack,
                );
            } else {
                fused_crossover_loop_avx2::<false>(
                    p1_ptr,
                    p2_ptr,
                    dst_ptr,
                    cr,
                    ops,
                    x_train,
                    Some(y_true),
                    supports_tiled.then_some(&mut acc),
                    stack,
                );
            }
            if in_place == 0 {
                out_buf.set_len(n);
            }
        }
        true
    } else {
        false
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done_avx2 = false;

    if !done_avx2 {
        let mut start = 0usize;
        while start < n {
            let len = (n - start).min(FUSED_TILE);
            let end = start + len;
            let r_tile = eval_gsgp_src_tile_scalar(cr, true, ops, x_train, start, len, stack);
            match in_place {
                0 => {
                    let s1 = &p1_slice_opt.unwrap()[start..end];
                    let s2 = &p2_slice_opt.unwrap()[start..end];
                    if clamp {
                        out_buf.extend(
                            s1.iter()
                                .zip(s2)
                                .zip(r_tile)
                                .map(|((&a, &b), &r)| maybe_clamp::<true>(mix_crossover(a, b, r))),
                        );
                    } else {
                        out_buf.extend(
                            s1.iter()
                                .zip(s2)
                                .zip(r_tile)
                                .map(|((&a, &b), &r)| mix_crossover(a, b, r)),
                        );
                    }
                }
                1 => {
                    let s2 = &p2_slice_opt.unwrap()[start..end];
                    for ((a, &b), &r) in out_buf[start..end].iter_mut().zip(s2).zip(r_tile) {
                        let v = mix_crossover(*a, b, r);
                        *a = if clamp {
                            v.clamp(CLAMP_MIN, CLAMP_MAX)
                        } else {
                            v
                        };
                    }
                }
                2 => {
                    let s1 = &p1_slice_opt.unwrap()[start..end];
                    for ((b, &a), &r) in out_buf[start..end].iter_mut().zip(s1).zip(r_tile) {
                        let v = mix_crossover(a, *b, r);
                        *b = if clamp {
                            v.clamp(CLAMP_MIN, CLAMP_MAX)
                        } else {
                            v
                        };
                    }
                }
                _ => {
                    for (a, &r) in out_buf[start..end].iter_mut().zip(r_tile) {
                        let v = mix_crossover(*a, *a, r);
                        *a = if clamp {
                            v.clamp(CLAMP_MIN, CLAMP_MAX)
                        } else {
                            v
                        };
                    }
                }
            }
            if supports_tiled {
                acc.push_tile(&y_true[start..end], &out_buf[start..end]);
            }
            start = end;
        }
    }

    let fit = if supports_tiled {
        acc.finish(n)
            .unwrap_or_else(|| metric.evaluate(y_true, &out_buf))
    } else {
        metric.evaluate(y_true, &out_buf)
    };
    Ok((out_buf, fit))
}

/// Single-pass L1-tiled fused GSGP two-tree mutation + optional clamp + training fitness.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_and_two_tree_fused(
    target: GsgpTarget<'_>,
    r1_src: GsgpTreeSource<'_>,
    r2_src: GsgpTreeSource<'_>,
    ms: f64,
    product: bool,
    x_train: &Matrix,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp: bool,
    scratch: &mut EvalScratch,
) -> Result<(Vec<f64>, f64)> {
    let n = x_train.n_rows();
    assert_same_len("eval_and_two_tree_fused", n, y_true.len(), "y_true");
    scratch.clear_ops();
    let c1 = match r1_src {
        GsgpTreeSource::Cached(s) => {
            assert_same_len("eval_and_two_tree_fused", n, s.len(), "r1_cached");
            CompiledGsgpSource::Cached(s)
        }
        GsgpTreeSource::Expr(e) => {
            CompiledGsgpSource::Compiled(scratch.compile_append(e, x_train.n_cols(), true)?)
        }
    };
    let same_expr = match (r1_src, r2_src) {
        (GsgpTreeSource::Expr(e1), GsgpTreeSource::Expr(e2)) => {
            ExprKey::from_ref(e1) == ExprKey::from_ref(e2)
        }
        _ => false,
    };
    let c2 = if same_expr {
        c1
    } else {
        match r2_src {
            GsgpTreeSource::Cached(s) => {
                assert_same_len("eval_and_two_tree_fused", n, s.len(), "r2_cached");
                CompiledGsgpSource::Cached(s)
            }
            GsgpTreeSource::Expr(e) => {
                CompiledGsgpSource::Compiled(scratch.compile_append(e, x_train.n_cols(), true)?)
            }
        }
    };
    let slots = c1.stack_slots().max(c2.stack_slots() + 1).max(2);
    scratch.ensure_tile_stack_pub(slots);
    let (ops, stack) = scratch.ops_and_stack();

    let supports_tiled = metric.supports_tiled_eval();
    let mut acc = TiledFitnessAcc::new(metric);

    let (mut out_buf, parent_opt) = match target {
        GsgpTarget::OutOfPlace { parent, mut out } => {
            assert_same_len("eval_and_two_tree_fused", n, parent.len(), "parent");
            out.clear();
            out.reserve(n);
            (out, Some(parent))
        }
        GsgpTarget::InPlace(p) => {
            assert_same_len("eval_and_two_tree_fused", n, p.len(), "parent");
            (p, None)
        }
    };

    #[cfg(target_arch = "x86_64")]
    let done_avx2 = if has_avx2_fma() {
        let dst_ptr = out_buf.as_mut_ptr();
        let p_ptr = match parent_opt {
            Some(p) => p.as_ptr(),
            None => dst_ptr as *const f64,
        };
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            match (product, clamp) {
                (true, true) => fused_two_tree_loop_avx2::<true, true>(
                    p_ptr,
                    dst_ptr,
                    c1,
                    c2,
                    same_expr,
                    ms,
                    ops,
                    x_train,
                    Some(y_true),
                    supports_tiled.then_some(&mut acc),
                    stack,
                ),
                (true, false) => fused_two_tree_loop_avx2::<true, false>(
                    p_ptr,
                    dst_ptr,
                    c1,
                    c2,
                    same_expr,
                    ms,
                    ops,
                    x_train,
                    Some(y_true),
                    supports_tiled.then_some(&mut acc),
                    stack,
                ),
                (false, true) => fused_two_tree_loop_avx2::<false, true>(
                    p_ptr,
                    dst_ptr,
                    c1,
                    c2,
                    same_expr,
                    ms,
                    ops,
                    x_train,
                    Some(y_true),
                    supports_tiled.then_some(&mut acc),
                    stack,
                ),
                (false, false) => fused_two_tree_loop_avx2::<false, false>(
                    p_ptr,
                    dst_ptr,
                    c1,
                    c2,
                    same_expr,
                    ms,
                    ops,
                    x_train,
                    Some(y_true),
                    supports_tiled.then_some(&mut acc),
                    stack,
                ),
            }
            if parent_opt.is_some() {
                out_buf.set_len(n);
            }
        }
        true
    } else {
        false
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done_avx2 = false;

    if !done_avx2 {
        let mut start = 0usize;
        while start < n {
            let len = (n - start).min(FUSED_TILE);
            let end = start + len;
            let (r1_tile, r2_tile): (&[f64], &[f64]) = if same_expr {
                let t = eval_gsgp_src_tile_scalar(c1, true, ops, x_train, start, len, stack);
                (t, t)
            } else {
                match (c1, c2) {
                    (CompiledGsgpSource::Cached(s1), CompiledGsgpSource::Cached(s2)) => {
                        (&s1[start..end], &s2[start..end])
                    }
                    (CompiledGsgpSource::Cached(s1), CompiledGsgpSource::Compiled(cs2)) => {
                        let t2 =
                            eval_compiled_slice_into_tile(cs2, ops, x_train, start, len, stack);
                        if !matches!(cs2, CompiledSlice::Const(_)) {
                            sigmoid_slice_in_place(t2);
                        }
                        (&s1[start..end], &stack[0].0[..len])
                    }
                    (CompiledGsgpSource::Compiled(cs1), CompiledGsgpSource::Cached(s2)) => {
                        let t1 =
                            eval_compiled_slice_into_tile(cs1, ops, x_train, start, len, stack);
                        if !matches!(cs1, CompiledSlice::Const(_)) {
                            sigmoid_slice_in_place(t1);
                        }
                        (&stack[0].0[..len], &s2[start..end])
                    }
                    (CompiledGsgpSource::Compiled(cs1), CompiledGsgpSource::Compiled(cs2)) => {
                        {
                            let t1 =
                                eval_compiled_slice_into_tile(cs1, ops, x_train, start, len, stack);
                            if !matches!(cs1, CompiledSlice::Const(_)) {
                                sigmoid_slice_in_place(t1);
                            }
                        }
                        let (slot0, rest) = stack.split_at_mut(1);
                        let t2 = eval_compiled_slice_into_tile(cs2, ops, x_train, start, len, rest);
                        if !matches!(cs2, CompiledSlice::Const(_)) {
                            sigmoid_slice_in_place(t2);
                        }
                        (&slot0[0].0[..len], &rest[0].0[..len])
                    }
                }
            };
            if let Some(parent) = parent_opt {
                let p_s = &parent[start..end];
                for ((&p, &a), &b) in p_s.iter().zip(r1_tile).zip(r2_tile) {
                    let raw = if product {
                        prod_two_tree_step(p, a, b, ms)
                    } else {
                        std_two_tree_step(p, a, b, ms)
                    };
                    out_buf.push(if clamp {
                        raw.clamp(CLAMP_MIN, CLAMP_MAX)
                    } else {
                        raw
                    });
                }
            } else {
                for ((p, &a), &b) in out_buf[start..end].iter_mut().zip(r1_tile).zip(r2_tile) {
                    let raw = if product {
                        prod_two_tree_step(*p, a, b, ms)
                    } else {
                        std_two_tree_step(*p, a, b, ms)
                    };
                    *p = if clamp {
                        raw.clamp(CLAMP_MIN, CLAMP_MAX)
                    } else {
                        raw
                    };
                }
            }
            if supports_tiled {
                acc.push_tile(&y_true[start..end], &out_buf[start..end]);
            }
            start = end;
        }
    }

    let fit = if supports_tiled {
        acc.finish(n)
            .unwrap_or_else(|| metric.evaluate(y_true, &out_buf))
    } else {
        metric.evaluate(y_true, &out_buf)
    };
    Ok((out_buf, fit))
}

/// Single-pass L1-tiled fused GSGP one-tree mutation + optional clamp + training fitness.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_and_one_tree_fused(
    target: GsgpTarget<'_>,
    r1_src: GsgpTreeSource<'_>,
    ms: f64,
    product: bool,
    x_train: &Matrix,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp: bool,
    scratch: &mut EvalScratch,
) -> Result<(Vec<f64>, f64)> {
    let n = x_train.n_rows();
    assert_same_len("eval_and_one_tree_fused", n, y_true.len(), "y_true");
    scratch.clear_ops();
    let c1 = match r1_src {
        GsgpTreeSource::Cached(s) => CompiledGsgpSource::Cached(s),
        GsgpTreeSource::Expr(e) => {
            CompiledGsgpSource::Compiled(scratch.compile_append(e, x_train.n_cols(), false)?)
        }
    };
    scratch.ensure_tile_stack_pub(c1.stack_slots().max(1));
    let (ops, stack) = scratch.ops_and_stack();

    let supports_tiled = metric.supports_tiled_eval();
    let mut acc = TiledFitnessAcc::new(metric);

    let (mut out_buf, parent_opt) = match target {
        GsgpTarget::OutOfPlace { parent, mut out } => {
            assert_same_len("eval_and_one_tree_fused", n, parent.len(), "parent");
            out.clear();
            out.reserve(n);
            (out, Some(parent))
        }
        GsgpTarget::InPlace(p) => {
            assert_same_len("eval_and_one_tree_fused", n, p.len(), "parent");
            (p, None)
        }
    };

    #[cfg(target_arch = "x86_64")]
    let done_avx2 = if has_avx2_fma() {
        let dst_ptr = out_buf.as_mut_ptr();
        let p_ptr = match parent_opt {
            Some(p) => p.as_ptr(),
            None => dst_ptr as *const f64,
        };
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            match (product, clamp) {
                (true, true) => fused_one_tree_loop_avx2::<true, true>(
                    p_ptr,
                    dst_ptr,
                    c1,
                    ms,
                    ops,
                    x_train,
                    Some(y_true),
                    supports_tiled.then_some(&mut acc),
                    stack,
                ),
                (true, false) => fused_one_tree_loop_avx2::<true, false>(
                    p_ptr,
                    dst_ptr,
                    c1,
                    ms,
                    ops,
                    x_train,
                    Some(y_true),
                    supports_tiled.then_some(&mut acc),
                    stack,
                ),
                (false, true) => fused_one_tree_loop_avx2::<false, true>(
                    p_ptr,
                    dst_ptr,
                    c1,
                    ms,
                    ops,
                    x_train,
                    Some(y_true),
                    supports_tiled.then_some(&mut acc),
                    stack,
                ),
                (false, false) => fused_one_tree_loop_avx2::<false, false>(
                    p_ptr,
                    dst_ptr,
                    c1,
                    ms,
                    ops,
                    x_train,
                    Some(y_true),
                    supports_tiled.then_some(&mut acc),
                    stack,
                ),
            }
            if parent_opt.is_some() {
                out_buf.set_len(n);
            }
        }
        true
    } else {
        false
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done_avx2 = false;

    if !done_avx2 {
        let mut start = 0usize;
        while start < n {
            let len = (n - start).min(FUSED_TILE);
            let end = start + len;
            let r1_tile = eval_gsgp_src_tile_scalar(c1, false, ops, x_train, start, len, stack);
            if let Some(parent) = parent_opt {
                for (&p, &r) in parent[start..end].iter().zip(r1_tile) {
                    let raw = if product {
                        prod_one_tree_step(p, r, ms)
                    } else {
                        std_one_tree_step(p, r, ms)
                    };
                    out_buf.push(if clamp {
                        raw.clamp(CLAMP_MIN, CLAMP_MAX)
                    } else {
                        raw
                    });
                }
            } else {
                for (p, &r) in out_buf[start..end].iter_mut().zip(r1_tile) {
                    let raw = if product {
                        prod_one_tree_step(*p, r, ms)
                    } else {
                        std_one_tree_step(*p, r, ms)
                    };
                    *p = if clamp {
                        raw.clamp(CLAMP_MIN, CLAMP_MAX)
                    } else {
                        raw
                    };
                }
            }
            if supports_tiled {
                acc.push_tile(&y_true[start..end], &out_buf[start..end]);
            }
            start = end;
        }
    }

    let fit = if supports_tiled {
        acc.finish(n)
            .unwrap_or_else(|| metric.evaluate(y_true, &out_buf))
    } else {
        metric.evaluate(y_true, &out_buf)
    };
    Ok((out_buf, fit))
}

/// Single-pass L1-tiled fused GSGP crossover into `out` without fitness scoring (eager test / DAG).
pub(super) fn eval_and_crossover_only(
    p1: &[f64],
    p2: &[f64],
    r_src: GsgpTreeSource<'_>,
    x: &Matrix,
    clamp: bool,
    scratch: &mut EvalScratch,
    out: &mut Vec<f64>,
) -> Result<()> {
    let n = x.n_rows();
    assert_same_len("eval_and_crossover_only", n, p1.len(), "p1");
    assert_same_len("eval_and_crossover_only", n, p2.len(), "p2");
    scratch.clear_ops();
    let cr = match r_src {
        GsgpTreeSource::Cached(s) => CompiledGsgpSource::Cached(s),
        GsgpTreeSource::Expr(e) => {
            CompiledGsgpSource::Compiled(scratch.compile_append(e, x.n_cols(), true)?)
        }
    };
    scratch.ensure_tile_stack_pub(cr.stack_slots().max(1));
    let (ops, stack) = scratch.ops_and_stack();
    out.clear();
    out.reserve(n);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime feature detection confirmed AVX2+FMA; capacity >= n.
        unsafe {
            if clamp {
                fused_crossover_loop_avx2::<true>(
                    p1.as_ptr(),
                    p2.as_ptr(),
                    out.as_mut_ptr(),
                    cr,
                    ops,
                    x,
                    None,
                    None,
                    stack,
                );
            } else {
                fused_crossover_loop_avx2::<false>(
                    p1.as_ptr(),
                    p2.as_ptr(),
                    out.as_mut_ptr(),
                    cr,
                    ops,
                    x,
                    None,
                    None,
                    stack,
                );
            }
            out.set_len(n);
        }
        return Ok(());
    }
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(FUSED_TILE);
        let end = start + len;
        let r_tile = eval_gsgp_src_tile_scalar(cr, true, ops, x, start, len, stack);
        for ((&a, &b), &r) in p1[start..end].iter().zip(&p2[start..end]).zip(r_tile) {
            let v = mix_crossover(a, b, r);
            out.push(if clamp {
                v.clamp(CLAMP_MIN, CLAMP_MAX)
            } else {
                v
            });
        }
        start = end;
    }
    Ok(())
}

/// Single-pass L1-tiled fused GSGP two-tree mutation into `out` without fitness scoring.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_and_two_tree_only(
    parent: &[f64],
    r1_src: GsgpTreeSource<'_>,
    r2_src: GsgpTreeSource<'_>,
    ms: f64,
    product: bool,
    x: &Matrix,
    clamp: bool,
    scratch: &mut EvalScratch,
    out: &mut Vec<f64>,
) -> Result<()> {
    let n = x.n_rows();
    assert_same_len("eval_and_two_tree_only", n, parent.len(), "parent");
    scratch.clear_ops();
    let c1 = match r1_src {
        GsgpTreeSource::Cached(s) => {
            assert_same_len("eval_and_two_tree_only", n, s.len(), "r1_cached");
            CompiledGsgpSource::Cached(s)
        }
        GsgpTreeSource::Expr(e) => {
            CompiledGsgpSource::Compiled(scratch.compile_append(e, x.n_cols(), true)?)
        }
    };
    let same_expr = match (r1_src, r2_src) {
        (GsgpTreeSource::Expr(e1), GsgpTreeSource::Expr(e2)) => {
            ExprKey::from_ref(e1) == ExprKey::from_ref(e2)
        }
        _ => false,
    };
    let c2 = if same_expr {
        c1
    } else {
        match r2_src {
            GsgpTreeSource::Cached(s) => {
                assert_same_len("eval_and_two_tree_only", n, s.len(), "r2_cached");
                CompiledGsgpSource::Cached(s)
            }
            GsgpTreeSource::Expr(e) => {
                CompiledGsgpSource::Compiled(scratch.compile_append(e, x.n_cols(), true)?)
            }
        }
    };
    let slots = c1.stack_slots().max(c2.stack_slots() + 1).max(2);
    scratch.ensure_tile_stack_pub(slots);
    let (ops, stack) = scratch.ops_and_stack();
    out.clear();
    out.reserve(n);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime feature detection confirmed AVX2+FMA; capacity >= n.
        unsafe {
            match (product, clamp) {
                (true, true) => fused_two_tree_loop_avx2::<true, true>(
                    parent.as_ptr(),
                    out.as_mut_ptr(),
                    c1,
                    c2,
                    same_expr,
                    ms,
                    ops,
                    x,
                    None,
                    None,
                    stack,
                ),
                (true, false) => fused_two_tree_loop_avx2::<true, false>(
                    parent.as_ptr(),
                    out.as_mut_ptr(),
                    c1,
                    c2,
                    same_expr,
                    ms,
                    ops,
                    x,
                    None,
                    None,
                    stack,
                ),
                (false, true) => fused_two_tree_loop_avx2::<false, true>(
                    parent.as_ptr(),
                    out.as_mut_ptr(),
                    c1,
                    c2,
                    same_expr,
                    ms,
                    ops,
                    x,
                    None,
                    None,
                    stack,
                ),
                (false, false) => fused_two_tree_loop_avx2::<false, false>(
                    parent.as_ptr(),
                    out.as_mut_ptr(),
                    c1,
                    c2,
                    same_expr,
                    ms,
                    ops,
                    x,
                    None,
                    None,
                    stack,
                ),
            }
            out.set_len(n);
        }
        return Ok(());
    }
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(FUSED_TILE);
        let end = start + len;
        let (r1_tile, r2_tile): (&[f64], &[f64]) = if same_expr {
            let t = eval_gsgp_src_tile_scalar(c1, true, ops, x, start, len, stack);
            (t, t)
        } else {
            match (c1, c2) {
                (CompiledGsgpSource::Cached(s1), CompiledGsgpSource::Cached(s2)) => {
                    (&s1[start..end], &s2[start..end])
                }
                (CompiledGsgpSource::Cached(s1), CompiledGsgpSource::Compiled(cs2)) => {
                    let t2 = eval_compiled_slice_into_tile(cs2, ops, x, start, len, stack);
                    if !matches!(cs2, CompiledSlice::Const(_)) {
                        sigmoid_slice_in_place(t2);
                    }
                    (&s1[start..end], &stack[0].0[..len])
                }
                (CompiledGsgpSource::Compiled(cs1), CompiledGsgpSource::Cached(s2)) => {
                    let t1 = eval_compiled_slice_into_tile(cs1, ops, x, start, len, stack);
                    if !matches!(cs1, CompiledSlice::Const(_)) {
                        sigmoid_slice_in_place(t1);
                    }
                    (&stack[0].0[..len], &s2[start..end])
                }
                (CompiledGsgpSource::Compiled(cs1), CompiledGsgpSource::Compiled(cs2)) => {
                    {
                        let t1 = eval_compiled_slice_into_tile(cs1, ops, x, start, len, stack);
                        if !matches!(cs1, CompiledSlice::Const(_)) {
                            sigmoid_slice_in_place(t1);
                        }
                    }
                    let (slot0, rest) = stack.split_at_mut(1);
                    let t2 = eval_compiled_slice_into_tile(cs2, ops, x, start, len, rest);
                    if !matches!(cs2, CompiledSlice::Const(_)) {
                        sigmoid_slice_in_place(t2);
                    }
                    (&slot0[0].0[..len], &rest[0].0[..len])
                }
            }
        };
        for ((&p, &a), &b) in parent[start..end].iter().zip(r1_tile).zip(r2_tile) {
            let raw = if product {
                prod_two_tree_step(p, a, b, ms)
            } else {
                std_two_tree_step(p, a, b, ms)
            };
            out.push(if clamp {
                raw.clamp(CLAMP_MIN, CLAMP_MAX)
            } else {
                raw
            });
        }
        start = end;
    }
    Ok(())
}

/// Single-pass L1-tiled fused GSGP one-tree mutation into `out` without fitness scoring.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_and_one_tree_only(
    parent: &[f64],
    r1_src: GsgpTreeSource<'_>,
    ms: f64,
    product: bool,
    x: &Matrix,
    clamp: bool,
    scratch: &mut EvalScratch,
    out: &mut Vec<f64>,
) -> Result<()> {
    let n = x.n_rows();
    assert_same_len("eval_and_one_tree_only", n, parent.len(), "parent");
    scratch.clear_ops();
    let c1 = match r1_src {
        GsgpTreeSource::Cached(s) => CompiledGsgpSource::Cached(s),
        GsgpTreeSource::Expr(e) => {
            CompiledGsgpSource::Compiled(scratch.compile_append(e, x.n_cols(), false)?)
        }
    };
    scratch.ensure_tile_stack_pub(c1.stack_slots().max(1));
    let (ops, stack) = scratch.ops_and_stack();
    out.clear();
    out.reserve(n);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime feature detection confirmed AVX2+FMA; capacity >= n.
        unsafe {
            match (product, clamp) {
                (true, true) => fused_one_tree_loop_avx2::<true, true>(
                    parent.as_ptr(),
                    out.as_mut_ptr(),
                    c1,
                    ms,
                    ops,
                    x,
                    None,
                    None,
                    stack,
                ),
                (true, false) => fused_one_tree_loop_avx2::<true, false>(
                    parent.as_ptr(),
                    out.as_mut_ptr(),
                    c1,
                    ms,
                    ops,
                    x,
                    None,
                    None,
                    stack,
                ),
                (false, true) => fused_one_tree_loop_avx2::<false, true>(
                    parent.as_ptr(),
                    out.as_mut_ptr(),
                    c1,
                    ms,
                    ops,
                    x,
                    None,
                    None,
                    stack,
                ),
                (false, false) => fused_one_tree_loop_avx2::<false, false>(
                    parent.as_ptr(),
                    out.as_mut_ptr(),
                    c1,
                    ms,
                    ops,
                    x,
                    None,
                    None,
                    stack,
                ),
            }
            out.set_len(n);
        }
        return Ok(());
    }
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(FUSED_TILE);
        let end = start + len;
        let r1_tile = eval_gsgp_src_tile_scalar(c1, false, ops, x, start, len, stack);
        for (&p, &r) in parent[start..end].iter().zip(r1_tile) {
            let raw = if product {
                prod_one_tree_step(p, r, ms)
            } else {
                std_one_tree_step(p, r, ms)
            };
            out.push(if clamp {
                raw.clamp(CLAMP_MIN, CLAMP_MAX)
            } else {
                raw
            });
        }
        start = end;
    }
    Ok(())
}

pub(super) fn geometric_crossover_semantics_into(
    parent1: &[f64],
    parent2: &[f64],
    random_tree_logistic: &[f64],
    out: &mut Vec<f64>,
) {
    let len = parent1.len();
    assert_same_len(
        "geometric_crossover_semantics",
        len,
        parent2.len(),
        "parent2",
    );
    assert_same_len(
        "geometric_crossover_semantics",
        len,
        random_tree_logistic.len(),
        "random_tree_logistic",
    );
    out.clear();
    out.reserve(len);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA; capacity >= len.
        unsafe {
            crossover_tile_avx2::<false>(
                parent1.as_ptr(),
                parent2.as_ptr(),
                random_tree_logistic.as_ptr(),
                out.as_mut_ptr(),
                len,
            );
            out.set_len(len);
        }
        return;
    }
    out.extend(
        parent1
            .iter()
            .zip(parent2)
            .zip(random_tree_logistic)
            .map(|((&p1, &p2), &r)| mix_crossover(p1, p2, r)),
    );
}

/// Geometric crossover semantics: `parent1 * r + (1 - r) * parent2`, where `r` is the
/// sigmoid-transformed random-tree semantics.
///
/// Exact endpoints (`r == 0.0` returning `parent2`, `r == 1.0` returning `parent1`) avoid
/// `Inf * 0.0 = NaN` when an unselected parent overflowed.
///
/// # Panics
///
/// Panics if `parent1`, `parent2`, and `random_tree_logistic` do not have identical lengths.
#[must_use]
pub fn geometric_crossover_semantics(
    parent1: &[f64],
    parent2: &[f64],
    random_tree_logistic: &[f64],
) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent1.len());
    geometric_crossover_semantics_into(parent1, parent2, random_tree_logistic, &mut out);
    out
}

fn standard_geometric_mutation_semantics_into(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
    out: &mut Vec<f64>,
) {
    let len = parent.len();
    assert_same_len(
        "standard_geometric_mutation_semantics",
        len,
        r1_logistic.len(),
        "r1_logistic",
    );
    assert_same_len(
        "standard_geometric_mutation_semantics",
        len,
        r2_logistic.len(),
        "r2_logistic",
    );
    out.clear();
    out.extend(
        parent
            .iter()
            .zip(r1_logistic)
            .zip(r2_logistic)
            .map(|((&p, &r1), &r2)| std_two_tree_step(p, r1, r2, ms)),
    );
}

/// Standard two-tree geometric mutation semantics: `parent + ms * (r1 - r2)`, where `r1` and `r2`
/// are sigmoid-transformed random-tree semantics.
///
/// # Panics
///
/// Panics if `parent`, `r1_logistic`, and `r2_logistic` do not have identical lengths.
#[must_use]
pub fn standard_geometric_mutation_semantics(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    standard_geometric_mutation_semantics_into(parent, r1_logistic, r2_logistic, ms, &mut out);
    out
}

fn standard_one_tree_mutation_semantics_into(
    parent: &[f64],
    r1: &[f64],
    ms: f64,
    out: &mut Vec<f64>,
) {
    let len = parent.len();
    assert_same_len("standard_one_tree_mutation_semantics", len, r1.len(), "r1");
    out.clear();
    out.extend(
        parent
            .iter()
            .zip(r1)
            .map(|(&p, &r)| std_one_tree_step(p, r, ms)),
    );
}

/// Standard one-tree geometric mutation semantics: `parent + ms * (1 - 2 / (1 + |r1|))`
/// using raw `r1` semantics.
///
/// # Panics
///
/// Panics if `parent` and `r1` do not have identical lengths.
#[must_use]
pub fn standard_one_tree_mutation_semantics(parent: &[f64], r1: &[f64], ms: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    standard_one_tree_mutation_semantics_into(parent, r1, ms, &mut out);
    out
}

fn product_two_trees_mutation_semantics_into(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
    out: &mut Vec<f64>,
) {
    let len = parent.len();
    assert_same_len(
        "product_two_trees_mutation_semantics",
        len,
        r1_logistic.len(),
        "r1_logistic",
    );
    assert_same_len(
        "product_two_trees_mutation_semantics",
        len,
        r2_logistic.len(),
        "r2_logistic",
    );
    out.clear();
    out.extend(
        parent
            .iter()
            .zip(r1_logistic)
            .zip(r2_logistic)
            .map(|((&p, &r1), &r2)| prod_two_tree_step(p, r1, r2, ms)),
    );
}

/// Product two-tree geometric mutation semantics: `parent * (1 + ms * (r1 - r2))`, where `r1`
/// and `r2` are sigmoid-transformed semantics.
///
/// # Panics
///
/// Panics if `parent`, `r1_logistic`, and `r2_logistic` do not have identical lengths.
#[must_use]
pub fn product_two_trees_mutation_semantics(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    product_two_trees_mutation_semantics_into(parent, r1_logistic, r2_logistic, ms, &mut out);
    out
}

fn product_one_tree_mutation_semantics_into(
    parent: &[f64],
    r1: &[f64],
    ms: f64,
    out: &mut Vec<f64>,
) {
    let len = parent.len();
    assert_same_len("product_one_tree_mutation_semantics", len, r1.len(), "r1");
    out.clear();
    out.extend(
        parent
            .iter()
            .zip(r1)
            .map(|(&p, &r)| prod_one_tree_step(p, r, ms)),
    );
}

/// Product one-tree geometric mutation semantics: `parent * (1 + ms * (1 - 2 / (1 + |r1|)))`
/// using raw `r1` semantics.
///
/// # Panics
///
/// Panics if `parent` and `r1` do not have identical lengths.
#[must_use]
pub fn product_one_tree_mutation_semantics(parent: &[f64], r1: &[f64], ms: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    product_one_tree_mutation_semantics_into(parent, r1, ms, &mut out);
    out
}

#[cfg(test)]
pub(super) fn apply_two_tree_mutation_into(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
    product: bool,
    out: &mut Vec<f64>,
) {
    if product {
        product_two_trees_mutation_semantics_into(parent, r1_logistic, r2_logistic, ms, out);
    } else {
        standard_geometric_mutation_semantics_into(parent, r1_logistic, r2_logistic, ms, out);
    }
}

#[cfg(test)]
#[must_use]
pub(super) fn apply_two_tree_mutation(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
    product: bool,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    apply_two_tree_mutation_into(parent, r1_logistic, r2_logistic, ms, product, &mut out);
    out
}

#[cfg(test)]
pub(super) fn apply_one_tree_mutation_into(
    parent: &[f64],
    r1: &[f64],
    ms: f64,
    product: bool,
    out: &mut Vec<f64>,
) {
    if product {
        product_one_tree_mutation_semantics_into(parent, r1, ms, out);
    } else {
        standard_one_tree_mutation_semantics_into(parent, r1, ms, out);
    }
}

#[cfg(test)]
#[must_use]
pub(super) fn apply_one_tree_mutation(
    parent: &[f64],
    r1: &[f64],
    ms: f64,
    product: bool,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    apply_one_tree_mutation_into(parent, r1, ms, product, &mut out);
    out
}

/// Applies geometric crossover in place on one single-consumer parent buffer.
#[cfg(test)]
pub(super) fn apply_crossover_in_place(
    dst: &mut [f64],
    other: &[f64],
    random_tree_logistic: &[f64],
    dst_is_parent1: bool,
) {
    let len = dst.len();
    assert_same_len("apply_crossover_in_place", len, other.len(), "other");
    assert_same_len(
        "apply_crossover_in_place",
        len,
        random_tree_logistic.len(),
        "random_tree_logistic",
    );
    if dst_is_parent1 {
        for ((p1, &p2), &r) in dst.iter_mut().zip(other).zip(random_tree_logistic) {
            *p1 = mix_crossover(*p1, p2, r);
        }
    } else {
        for ((p2, &p1), &r) in dst.iter_mut().zip(other).zip(random_tree_logistic) {
            *p2 = mix_crossover(p1, *p2, r);
        }
    }
}

/// Applies two-tree geometric mutation in place on a single-consumer parent buffer.
#[cfg(test)]
pub(super) fn apply_two_tree_in_place(
    parent: &mut [f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
    product: bool,
) {
    let len = parent.len();
    assert_same_len(
        "apply_two_tree_in_place",
        len,
        r1_logistic.len(),
        "r1_logistic",
    );
    assert_same_len(
        "apply_two_tree_in_place",
        len,
        r2_logistic.len(),
        "r2_logistic",
    );
    if product {
        for ((p, &r1), &r2) in parent.iter_mut().zip(r1_logistic).zip(r2_logistic) {
            *p = prod_two_tree_step(*p, r1, r2, ms);
        }
    } else {
        for ((p, &r1), &r2) in parent.iter_mut().zip(r1_logistic).zip(r2_logistic) {
            *p = std_two_tree_step(*p, r1, r2, ms);
        }
    }
}

/// Applies one-tree geometric mutation in place on a single-consumer parent buffer.
#[cfg(test)]
pub(super) fn apply_one_tree_in_place(parent: &mut [f64], r1: &[f64], ms: f64, product: bool) {
    assert_same_len("apply_one_tree_in_place", parent.len(), r1.len(), "r1");
    if product {
        for (p, &r) in parent.iter_mut().zip(r1) {
            *p = prod_one_tree_step(*p, r, ms);
        }
    } else {
        for (p, &r) in parent.iter_mut().zip(r1) {
            *p = std_one_tree_step(*p, r, ms);
        }
    }
}

#[cfg(test)]
#[inline]
fn eval_tiled_output<F>(
    len: usize,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    mut fill_chunk: F,
) -> (Vec<f64>, f64)
where
    F: FnMut(usize, usize, &mut Vec<f64>),
{
    assert_same_len("fused_operator_eval", len, y_true.len(), "y_true");
    let mut out = Vec::with_capacity(len);
    if !metric.supports_tiled_eval() {
        fill_chunk(0, len, &mut out);
        let fit = metric.evaluate(y_true, &out);
        return (out, fit);
    }

    let mut acc = TiledFitnessAcc::new(metric);
    let mut start = 0;
    while start < len {
        let end = (start + FUSED_TILE).min(len);
        fill_chunk(start, end, &mut out);
        acc.push_tile(&y_true[start..end], &out[start..end]);
        start = end;
    }
    let fit = acc
        .finish(len)
        .unwrap_or_else(|| metric.evaluate(y_true, &out));
    (out, fit)
}

/// Computes geometric crossover semantics and evaluates training fitness in a single L1-tiled pass.
#[cfg(test)]
#[must_use]
pub(super) fn apply_crossover_and_eval(
    parent1: &[f64],
    parent2: &[f64],
    random_tree_logistic: &[f64],
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp: bool,
) -> (Vec<f64>, f64) {
    let len = parent1.len();
    assert_same_len("apply_crossover_and_eval", len, parent2.len(), "parent2");
    assert_same_len(
        "apply_crossover_and_eval",
        len,
        random_tree_logistic.len(),
        "random_tree_logistic",
    );
    if clamp {
        eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent1[start..end]
                    .iter()
                    .zip(&parent2[start..end])
                    .zip(&random_tree_logistic[start..end])
                    .map(|((&p1, &p2), &r)| maybe_clamp::<true>(mix_crossover(p1, p2, r))),
            );
        })
    } else {
        eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent1[start..end]
                    .iter()
                    .zip(&parent2[start..end])
                    .zip(&random_tree_logistic[start..end])
                    .map(|((&p1, &p2), &r)| maybe_clamp::<false>(mix_crossover(p1, p2, r))),
            );
        })
    }
}

/// Computes two-tree geometric mutation semantics and evaluates training fitness in one L1-tiled pass.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(super) fn apply_two_tree_and_eval(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
    product: bool,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp: bool,
) -> (Vec<f64>, f64) {
    let len = parent.len();
    assert_same_len(
        "apply_two_tree_and_eval",
        len,
        r1_logistic.len(),
        "r1_logistic",
    );
    assert_same_len(
        "apply_two_tree_and_eval",
        len,
        r2_logistic.len(),
        "r2_logistic",
    );
    match (product, clamp) {
        (true, true) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1_logistic[start..end])
                    .zip(&r2_logistic[start..end])
                    .map(|((&p, &r1), &r2)| maybe_clamp::<true>(prod_two_tree_step(p, r1, r2, ms))),
            );
        }),
        (true, false) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1_logistic[start..end])
                    .zip(&r2_logistic[start..end])
                    .map(|((&p, &r1), &r2)| {
                        maybe_clamp::<false>(prod_two_tree_step(p, r1, r2, ms))
                    }),
            );
        }),
        (false, true) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1_logistic[start..end])
                    .zip(&r2_logistic[start..end])
                    .map(|((&p, &r1), &r2)| maybe_clamp::<true>(std_two_tree_step(p, r1, r2, ms))),
            );
        }),
        (false, false) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1_logistic[start..end])
                    .zip(&r2_logistic[start..end])
                    .map(|((&p, &r1), &r2)| maybe_clamp::<false>(std_two_tree_step(p, r1, r2, ms))),
            );
        }),
    }
}

/// Computes one-tree geometric mutation semantics and evaluates training fitness in one L1-tiled pass.
#[cfg(test)]
#[must_use]
pub(super) fn apply_one_tree_and_eval(
    parent: &[f64],
    r1: &[f64],
    ms: f64,
    product: bool,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp: bool,
) -> (Vec<f64>, f64) {
    let len = parent.len();
    assert_same_len("apply_one_tree_and_eval", len, r1.len(), "r1");
    match (product, clamp) {
        (true, true) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1[start..end])
                    .map(|(&p, &r)| maybe_clamp::<true>(prod_one_tree_step(p, r, ms))),
            );
        }),
        (true, false) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1[start..end])
                    .map(|(&p, &r)| maybe_clamp::<false>(prod_one_tree_step(p, r, ms))),
            );
        }),
        (false, true) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1[start..end])
                    .map(|(&p, &r)| maybe_clamp::<true>(std_one_tree_step(p, r, ms))),
            );
        }),
        (false, false) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1[start..end])
                    .map(|(&p, &r)| maybe_clamp::<false>(std_one_tree_step(p, r, ms))),
            );
        }),
    }
}

/// Computes symbolic `(nodes, depth)` for geometric crossover offspring.
///
/// In `p1 * sig(r) + p2 * (1 - sig(r))`, both sigmoid calls count even
/// though the evaluator shares their value. The input sizes describe raw trees.
#[must_use]
pub(super) fn crossover_size(
    p1_nodes: usize,
    p1_depth: usize,
    p2_nodes: usize,
    p2_depth: usize,
    r_nodes: usize,
    r_depth: usize,
) -> (usize, usize) {
    let nodes = p1_nodes
        .saturating_add(p2_nodes)
        .saturating_add(r_nodes.saturating_mul(2))
        .saturating_add(7);
    let depth = p1_depth
        .saturating_add(2)
        .max(p2_depth.saturating_add(2))
        .max(r_depth.saturating_add(4));
    (nodes, depth)
}

/// Computes exact symbolic `(nodes, depth)` for two-tree geometric mutation offspring.
///
/// - Standard (`product == false`): `parent + (ms * (sig(r1) - sig(r2)))` adds 6 nodes
///   (`+`, `*`, `ms`, `-`, `sig`, `sig`) and depths `max(parent + 1, r1 + 4, r2 + 4)`.
/// - Product (`product == true`): `parent * (1 + (ms * (sig(r1) - sig(r2))))` adds 8 nodes
///   (`*`, `+`, `1`, `*`, `ms`, `-`, `sig`, `sig`) and depths `max(parent + 1, r1 + 5, r2 + 5)`.
#[must_use]
pub(super) fn two_tree_mutation_size(
    parent_nodes: usize,
    parent_depth: usize,
    r1_nodes: usize,
    r1_depth: usize,
    r2_nodes: usize,
    r2_depth: usize,
    product: bool,
) -> (usize, usize) {
    let (extra_nodes, r_depth_offset) = if product { (8, 5) } else { (6, 4) };
    let nodes = parent_nodes
        .saturating_add(r1_nodes)
        .saturating_add(r2_nodes)
        .saturating_add(extra_nodes);
    let depth = parent_depth
        .saturating_add(1)
        .max(r1_depth.saturating_add(r_depth_offset))
        .max(r2_depth.saturating_add(r_depth_offset));
    (nodes, depth)
}

/// Computes exact symbolic `(nodes, depth)` for one-tree geometric mutation offspring.
///
/// Counts every operator and constant of the evaluated formula, as
/// [`two_tree_mutation_size`] does:
/// - Standard (`product == false`): `parent + ms * (1 - 2 / (1 + |r1|))` adds 10 nodes
///   (`+`, `*`, `ms`, `-`, `1`, `/`, `2`, `+`, `1`, `abs`) and depths
///   `max(parent + 1, r1 + 6)`.
/// - Product (`product == true`): `parent * (1 + ms * (1 - 2 / (1 + |r1|)))` adds 12 nodes
///   (the standard 10 with the outer `+` replaced by `*`, plus `+` and `1`) and depths
///   `max(parent + 1, r1 + 7)`.
#[must_use]
pub(super) fn one_tree_mutation_size(
    parent_nodes: usize,
    parent_depth: usize,
    r1_nodes: usize,
    r1_depth: usize,
    product: bool,
) -> (usize, usize) {
    let (extra_nodes, r_depth_offset) = if product { (12, 7) } else { (10, 6) };
    let nodes = parent_nodes
        .saturating_add(r1_nodes)
        .saturating_add(extra_nodes);
    let depth = parent_depth
        .saturating_add(1)
        .max(r1_depth.saturating_add(r_depth_offset));
    (nodes, depth)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitness::evaluate_fitness;
    use crate::types::{FitnessKind, FitnessMetric};

    fn approx_eq_slice(a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len(), "slice length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= tol,
                "index {i}: {x} vs {y} (diff = {})",
                (x - y).abs()
            );
        }
    }

    fn assert_bit_exact(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "index {i}: {x} vs {y}");
        }
    }

    #[test]
    fn pure_semantic_operators_match_exact_formulas() {
        let p1 = [2.0, -3.0, 0.5];
        let p2 = [4.0, 1.0, -1.5];
        let r1_sig = [0.25, 0.75, 0.5];
        let r2_sig = [0.6, 0.25, 0.1];
        let r1_raw = [0.0, 3.0, -1.0];
        let ms = 0.5;

        let xo = geometric_crossover_semantics(&p1, &p2, &r1_sig);
        approx_eq_slice(
            &xo,
            &[
                2.0 * 0.25 + 0.75 * 4.0,
                -3.0 * 0.75 + 0.25 * 1.0,
                0.5 * 0.5 + 0.5 * -1.5,
            ],
            1e-12,
        );

        let std2 = standard_geometric_mutation_semantics(&p1, &r1_sig, &r2_sig, ms);
        approx_eq_slice(
            &std2,
            &[
                2.0 + 0.5 * (0.25 - 0.6),
                -3.0 + 0.5 * (0.75 - 0.25),
                0.5 + 0.5 * (0.5 - 0.1),
            ],
            1e-12,
        );

        // 1 - 2/(1 + |r1|) for [0, 3, -1] => [-1.0, 0.5, 0.0]
        let std1 = standard_one_tree_mutation_semantics(&p1, &r1_raw, ms);
        approx_eq_slice(&std1, &[2.0 - 0.5, -3.0 + 0.25, 0.5], 1e-12);

        let prod2 = product_two_trees_mutation_semantics(&p1, &r1_sig, &r2_sig, ms);
        approx_eq_slice(
            &prod2,
            &[
                2.0 * (1.0 + 0.5 * (0.25 - 0.6)),
                -3.0 * (1.0 + 0.5 * (0.75 - 0.25)),
                0.5 * (1.0 + 0.5 * (0.5 - 0.1)),
            ],
            1e-12,
        );

        let prod1 = product_one_tree_mutation_semantics(&p1, &r1_raw, ms);
        approx_eq_slice(
            &prod1,
            &[2.0 * (1.0 - 0.5), -3.0 * (1.0 + 0.25), 0.5 * 1.0],
            1e-12,
        );
    }

    #[test]
    fn geometric_crossover_handles_inf_at_exact_endpoints_without_nan() {
        let p1 = [f64::INFINITY, f64::NEG_INFINITY, 3.0, -7.0];
        let p2 = [5.0, -2.0, f64::INFINITY, f64::NEG_INFINITY];
        let r = [0.0, 0.0, 1.0, 1.0];

        let out = geometric_crossover_semantics(&p1, &p2, &r);
        assert_eq!(out, vec![5.0, -2.0, 3.0, -7.0]);

        let mut in_place_p1 = p1.to_vec();
        apply_crossover_in_place(&mut in_place_p1, &p2, &r, true);
        assert_bit_exact(&in_place_p1, &out);

        let mut in_place_p2 = p2.to_vec();
        apply_crossover_in_place(&mut in_place_p2, &p1, &r, false);
        assert_bit_exact(&in_place_p2, &out);
    }

    #[test]
    fn fused_and_in_place_helpers_match_reference_bit_exact() {
        let n = 523usize;
        let p1: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() * 10.0).collect();
        let p2: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).cos() * 7.0).collect();
        let r1: Vec<f64> = (0..n)
            .map(|i| match i % 17 {
                0 => 0.0,
                1 => 1.0,
                _ => ((i as f64) * 0.07).sin() * 0.4 + 0.5,
            })
            .collect();
        let r2: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.11).cos() * 0.4 + 0.5)
            .collect();
        let y: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.05).sin() * 5.0).collect();
        let ms = 0.37;

        let metrics = [
            FitnessMetric::Builtin(FitnessKind::Rmse),
            FitnessMetric::Builtin(FitnessKind::Mse),
            FitnessMetric::Builtin(FitnessKind::Mae),
            FitnessMetric::Builtin(FitnessKind::MaeInt),
            FitnessMetric::Builtin(FitnessKind::R2),
            FitnessMetric::custom("max_abs", |yt, yp| {
                yt.iter()
                    .zip(yp)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max)
            }),
        ];

        for metric in &metrics {
            let prep = PreparedMetric::prepare(metric, &y);

            let ref_xo = geometric_crossover_semantics(&p1, &p2, &r1);
            let (fused_xo, fit_xo) = apply_crossover_and_eval(&p1, &p2, &r1, &y, &prep, false);
            assert_bit_exact(&fused_xo, &ref_xo);
            assert_eq!(
                fit_xo.to_bits(),
                evaluate_fitness(metric, &y, &ref_xo).to_bits()
            );

            for product in [false, true] {
                let ref_2 = apply_two_tree_mutation(&p1, &r1, &r2, ms, product);
                let (fused_2, fit_2) =
                    apply_two_tree_and_eval(&p1, &r1, &r2, ms, product, &y, &prep, false);
                assert_bit_exact(&fused_2, &ref_2);
                assert_eq!(
                    fit_2.to_bits(),
                    evaluate_fitness(metric, &y, &ref_2).to_bits()
                );

                let mut ip_2 = p1.clone();
                apply_two_tree_in_place(&mut ip_2, &r1, &r2, ms, product);
                assert_bit_exact(&ip_2, &ref_2);

                let ref_1 = apply_one_tree_mutation(&p1, &r1, ms, product);
                let (fused_1, fit_1) =
                    apply_one_tree_and_eval(&p1, &r1, ms, product, &y, &prep, false);
                assert_bit_exact(&fused_1, &ref_1);
                assert_eq!(
                    fit_1.to_bits(),
                    evaluate_fitness(metric, &y, &ref_1).to_bits()
                );

                let mut ip_1 = p1.clone();
                apply_one_tree_in_place(&mut ip_1, &r1, ms, product);
                assert_bit_exact(&ip_1, &ref_1);
            }
        }
    }

    #[test]
    fn size_calculators_match_expected_and_saturate() {
        assert_eq!(crossover_size(3, 2, 5, 4, 7, 3), (29, 7));
        assert_eq!(crossover_size(3, 2, 5, 2, 7, 5), (29, 9));
        assert_eq!(crossover_size(9, 5, 1, 1, 1, 1), (19, 7));
        assert_eq!(
            crossover_size(usize::MAX, usize::MAX, 1, 1, 1, 1),
            (usize::MAX, usize::MAX)
        );
        // StandardTwoTrees: +6 nodes, max(p+1, r1+4, r2+4)
        assert_eq!(
            two_tree_mutation_size(10, 3, 4, 5, 2, 4, false),
            (10 + 4 + 2 + 6, 9)
        );
        assert_eq!(two_tree_mutation_size(10, 12, 4, 2, 2, 3, false), (22, 13));
        // ProductTwoTrees: +8 nodes, max(p+1, r1+5, r2+5)
        assert_eq!(
            two_tree_mutation_size(10, 3, 4, 5, 2, 4, true),
            (10 + 4 + 2 + 8, 10)
        );
        // StandardOneTree: +10 nodes, max(p+1, r1+6)
        assert_eq!(one_tree_mutation_size(10, 3, 4, 5, false), (24, 11));
        assert_eq!(one_tree_mutation_size(10, 9, 4, 2, false), (24, 10));
        // ProductOneTree: +12 nodes, max(p+1, r1+7)
        assert_eq!(one_tree_mutation_size(10, 3, 4, 5, true), (26, 12));
        // Saturation at usize::MAX
        assert_eq!(
            two_tree_mutation_size(usize::MAX, usize::MAX, 1, 1, 1, 1, true),
            (usize::MAX, usize::MAX)
        );
        assert_eq!(
            one_tree_mutation_size(usize::MAX, usize::MAX, 1, 1, true),
            (usize::MAX, usize::MAX)
        );
    }
}
