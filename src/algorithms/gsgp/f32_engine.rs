//! Mixed-precision `f32` Standard GSGP backend (`Precision::F32`).
//!
//! Stores population semantic vectors in `Vec<f32>` (halving semantic memory bandwidth and RSS),
//! executes all crossover and 1-/2-tree additive/multiplicative mutation kernels in single-pass
//! 8-wide AVX2+FMA L1-tiled loops (with portable scalar fallbacks), accumulates fitness in `f64`,
//! and guarantees bit-exact `n_jobs = 1` vs `n_jobs = k` determinism.

use super::engine::{
    count_parent_reads, reclaim_arc_buffers, reclaim_dead_parents, select_crossover_target,
    select_mut_target, CrossoverTargetPlan, GsgpBackend, GsgpPlanCounts, GsgpRunContext,
    MutTargetPlan, RawOffspringPlan,
};
use super::operators::{crossover_size, one_tree_mutation_size, two_tree_mutation_size};
use super::tree::{GsgpNode, GsgpStructure, GsgpTree};
use crate::algorithms::common::{BufferPool, ScratchPool, LARGE_N_FINE_GRAIN_ROWS};
use crate::diversity::gsgp_pop_div_from_vectors_clamped_with_pool;
use crate::fitness::PreparedMetric;
use crate::selection::tournament_select_index;
use crate::tree::f32_eval::{
    clamp_f32, eval_expr_into_and_score_f32, eval_expr_into_f32, eval_slice_f32_scalar,
    score_f32_slice, sigmoid_slice_f32_scalar, EvalScratchF32, MatrixF32, SliceF32,
    TiledFitnessAccF32, TILE_F32,
};
#[cfg(target_arch = "x86_64")]
use crate::tree::f32_eval::{
    clamp_vec_f32_avx2, eval_slice_f32_avx2, has_avx2_fma, sigmoid_slice_f32_avx2, CLAMP_MAX_F32,
    CLAMP_MIN_F32,
};
use crate::tree::{EvalScratch, ExprKey, ExprNode};
use crate::types::{Result, CLAMP_MAX, CLAMP_MIN};
use rand::Rng;
use std::sync::Arc;

#[inline(always)]
fn maybe_clamp_f32<const CLAMP: bool>(v: f32) -> f32 {
    if CLAMP {
        clamp_f32(v)
    } else {
        v
    }
}

#[inline(always)]
fn mix_crossover_f32_scalar(p1: f32, p2: f32, r: f32) -> f32 {
    if r == 0.0_f32 {
        p2
    } else if r == 1.0_f32 {
        p1
    } else {
        r * p1 + (1.0_f32 - r) * p2
    }
}

#[inline(always)]
fn apply_delta_f32<const CLAMP: bool, const PRODUCT: bool>(pv: f32, delta: f32, ms: f32) -> f32 {
    let sc_d = ms * delta;
    let v = if PRODUCT {
        pv * (1.0_f32 + sc_d)
    } else {
        pv + sc_d
    };
    maybe_clamp_f32::<CLAMP>(v)
}

macro_rules! dispatch_clamp_f32 {
    ($clamp:expr, $f:ident, $($arg:expr),+ $(,)?) => {
        if $clamp {
            $f::<true>($($arg),+)
        } else {
            $f::<false>($($arg),+)
        }
    };
}

macro_rules! dispatch_clamp_prod_f32 {
    ($clamp:expr, $product:expr, $f:ident, $($arg:expr),+ $(,)?) => {
        match ($clamp, $product) {
            (true, true) => $f::<true, true>($($arg),+),
            (true, false) => $f::<true, false>($($arg),+),
            (false, true) => $f::<false, true>($($arg),+),
            (false, false) => $f::<false, false>($($arg),+),
        }
    };
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn mix_crossover_vec_f32_avx2(
    p1: std::arch::x86_64::__m256,
    p2: std::arch::x86_64::__m256,
    r: std::arch::x86_64::__m256,
    zero: std::arch::x86_64::__m256,
    one: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_blendv_ps, _mm256_cmp_ps, _mm256_mul_ps, _mm256_sub_ps, _CMP_EQ_OQ,
    };
    let blended = _mm256_add_ps(
        _mm256_mul_ps(r, p1),
        _mm256_mul_ps(_mm256_sub_ps(one, r), p2),
    );
    let eq0 = _mm256_cmp_ps::<_CMP_EQ_OQ>(r, zero);
    let eq1 = _mm256_cmp_ps::<_CMP_EQ_OQ>(r, one);
    _mm256_blendv_ps(_mm256_blendv_ps(blended, p2, eq0), p1, eq1)
}

#[inline]
fn finish_f32_score(
    y_opt: Option<(&[f64], &PreparedMetric<'_>)>,
    acc: Option<TiledFitnessAccF32>,
    out: &[f32],
    n: usize,
    f64_buf: &mut Vec<f64>,
) -> f64 {
    match y_opt {
        Some((y, m)) => acc
            .as_ref()
            .and_then(|a| a.finish_fast(n))
            .unwrap_or_else(|| score_f32_slice(out, y, m, false, f64_buf)),
        None => 0.0,
    }
}

#[inline]
fn prepare_unary_f32_buf(
    op_name: &str,
    n: usize,
    parent_opt: Option<&[f32]>,
    out: &mut Vec<f32>,
    y_opt: Option<(&[f64], &PreparedMetric<'_>)>,
) {
    if let Some(p) = parent_opt {
        assert_eq!(p.len(), n, "{op_name}: parent len mismatch");
        out.clear();
        out.reserve(n);
    } else {
        assert_eq!(out.len(), n, "{op_name}: in-place out len mismatch");
    }
    if let Some((y, _)) = y_opt {
        assert_eq!(y.len(), n, "{op_name}: y len mismatch");
    }
}

// ---------------------------------------------------------------------------
// Fused L1-tiled f32 GSGP operators (AVX2+FMA + scalar fallback)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn eval_gsgp_crossover_f32<const CLAMP: bool>(
    p1_opt: Option<&[f32]>,
    p2_opt: Option<&[f32]>,
    out: &mut Vec<f32>,
    r_expr: &ExprNode,
    x: &MatrixF32,
    y_opt: Option<(&[f64], &PreparedMetric<'_>)>,
    sc: &mut EvalScratchF32,
) -> Result<f64> {
    let n = x.n_rows();
    if let Some(p1) = p1_opt {
        assert_eq!(p1.len(), n, "eval_gsgp_crossover_f32: p1 len mismatch");
    }
    if let Some(p2) = p2_opt {
        assert_eq!(p2.len(), n, "eval_gsgp_crossover_f32: p2 len mismatch");
    }
    if let Some((y, _)) = y_opt {
        assert_eq!(y.len(), n, "eval_gsgp_crossover_f32: y len mismatch");
    }
    sc.clear_ops();
    let cr = sc.compile_append(r_expr, x.n_cols(), true)?;
    sc.ensure_stack(cr.stack_slots().max(1));
    let in_place = p1_opt.is_none() || p2_opt.is_none();
    if in_place {
        assert_eq!(
            out.len(),
            n,
            "eval_gsgp_crossover_f32: in-place out len mismatch"
        );
    } else {
        out.clear();
        out.reserve(n);
    }

    let tiled_metric = y_opt.and_then(|(y, m)| m.supports_tiled_eval().then_some((y, m)));
    let mut acc = tiled_metric.map(|(_, m)| TiledFitnessAccF32::new(m));
    let (ops, stack) = sc.ops_and_stack();

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA; lengths were asserted
        // equal to `n`, `out` has capacity >= `n` (len == `n` if in-place), and all in-place
        // pointers derive from the single `out.as_mut_ptr()` call inside the kernel.
        unsafe {
            eval_gsgp_crossover_f32_avx2::<CLAMP>(
                p1_opt,
                p2_opt,
                out,
                cr,
                ops,
                x,
                tiled_metric.map(|(y, _)| y),
                acc.as_mut(),
                stack,
            );
        }
        return Ok(finish_f32_score(y_opt, acc, out, n, &mut sc.f64_buf));
    }

    let dp = out.as_mut_ptr();
    let p1p = match p1_opt {
        Some(s) => s.as_ptr(),
        None => dp as *const f32,
    };
    let p2p = match p2_opt {
        Some(s) => s.as_ptr(),
        None => dp as *const f32,
    };
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        let _ = eval_slice_f32_scalar(cr, ops, x, start, len, stack, false);
        if !matches!(cr, SliceF32::Const(_)) {
            sigmoid_slice_f32_scalar(&mut stack[0].0[..len]);
        }
        let r_tile = &stack[0].0[..len];
        // SAFETY: `p1p`, `p2p`, `dp` point to buffers of length/capacity >= n; in-place
        // pointers derive from the single `out.as_mut_ptr()` call above.
        unsafe {
            let dst = dp.add(start);
            for (i, &rv) in r_tile.iter().enumerate() {
                let v = mix_crossover_f32_scalar(*p1p.add(start + i), *p2p.add(start + i), rv);
                dst.add(i).write(maybe_clamp_f32::<CLAMP>(v));
            }
            if let (Some((y, _)), Some(ref mut a)) = (tiled_metric, &mut acc) {
                let written = std::slice::from_raw_parts(dst, len);
                a.push_tile_scalar::<false>(&y[start..start + len], written);
            }
        }
        start += len;
    }
    if !in_place {
        // SAFETY: All `n` elements were written above.
        unsafe {
            out.set_len(n);
        }
    }
    Ok(finish_f32_score(y_opt, acc, out, n, &mut sc.f64_buf))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_gsgp_crossover_f32_avx2<const CLAMP: bool>(
    p1_opt: Option<&[f32]>,
    p2_opt: Option<&[f32]>,
    out: &mut Vec<f32>,
    cr: SliceF32,
    ops: &[crate::tree::f32_eval::OpF32],
    x: &MatrixF32,
    y_opt: Option<&[f64]>,
    mut acc: Option<&mut TiledFitnessAccF32>,
    stack: &mut [crate::tree::f32_eval::AlignedTileF32],
) {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps};
    let n = x.n_rows();
    let in_place = p1_opt.is_none() || p2_opt.is_none();
    let dp = out.as_mut_ptr();
    let p1p = match p1_opt {
        Some(s) => s.as_ptr(),
        None => dp as *const f32,
    };
    let p2p = match p2_opt {
        Some(s) => s.as_ptr(),
        None => dp as *const f32,
    };
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0_f32);
    let lo = _mm256_set1_ps(CLAMP_MIN_F32);
    let hi = _mm256_set1_ps(CLAMP_MAX_F32);
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        let _ = eval_slice_f32_avx2(cr, ops, x, start, len, stack, false);
        if !matches!(cr, SliceF32::Const(_)) {
            sigmoid_slice_f32_avx2(&mut stack[0].0[..len]);
        }
        let rp = stack[0].0.as_ptr();
        let dst = dp.add(start);
        let q1 = p1p.add(start);
        let q2 = p2p.add(start);
        let mut i = 0usize;
        while i + 8 <= len {
            let mut v = mix_crossover_vec_f32_avx2(
                _mm256_loadu_ps(q1.add(i)),
                _mm256_loadu_ps(q2.add(i)),
                _mm256_loadu_ps(rp.add(i)),
                zero,
                one,
            );
            if CLAMP {
                v = clamp_vec_f32_avx2(v, lo, hi);
            }
            _mm256_storeu_ps(dst.add(i), v);
            i += 8;
        }
        while i < len {
            let v = mix_crossover_f32_scalar(*q1.add(i), *q2.add(i), *rp.add(i));
            dst.add(i).write(maybe_clamp_f32::<CLAMP>(v));
            i += 1;
        }
        if let (Some(y), Some(ref mut a)) = (y_opt, &mut acc) {
            let written = std::slice::from_raw_parts(dst, len);
            a.push_tile_avx2::<false>(&y[start..start + len], written);
        }
        start += len;
    }
    if !in_place {
        out.set_len(n);
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_gsgp_two_tree_f32<const CLAMP: bool, const PRODUCT: bool>(
    parent_opt: Option<&[f32]>,
    out: &mut Vec<f32>,
    r1: &ExprNode,
    r2: &ExprNode,
    ms: f32,
    x: &MatrixF32,
    y_opt: Option<(&[f64], &PreparedMetric<'_>)>,
    sc: &mut EvalScratchF32,
) -> Result<f64> {
    let n = x.n_rows();
    sc.clear_ops();
    let c1 = sc.compile_append(r1, x.n_cols(), true)?;
    let same = ExprKey::from_ref(r1) == ExprKey::from_ref(r2);
    let c2 = if same {
        c1
    } else {
        sc.compile_append(r2, x.n_cols(), true)?
    };
    sc.ensure_stack(c1.stack_slots().max(c2.stack_slots() + 1).max(2));
    prepare_unary_f32_buf("eval_gsgp_two_tree_f32", n, parent_opt, out, y_opt);

    let tiled_metric = y_opt.and_then(|(y, m)| m.supports_tiled_eval().then_some((y, m)));
    let mut acc = tiled_metric.map(|(_, m)| TiledFitnessAccF32::new(m));
    let (ops, stack) = sc.ops_and_stack();

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA; buffer lengths/capacities
        // were validated in `prepare_unary_f32_buf`.
        unsafe {
            eval_gsgp_two_tree_f32_avx2::<CLAMP, PRODUCT>(
                parent_opt,
                out,
                c1,
                c2,
                same,
                ms,
                ops,
                x,
                tiled_metric.map(|(y, _)| y),
                acc.as_mut(),
                stack,
            );
        }
        return Ok(finish_f32_score(y_opt, acc, out, n, &mut sc.f64_buf));
    }

    let dp = out.as_mut_ptr();
    let pp = match parent_opt {
        Some(p) => p.as_ptr(),
        None => dp as *const f32,
    };
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        let _ = eval_slice_f32_scalar(c1, ops, x, start, len, stack, false);
        if !matches!(c1, SliceF32::Const(_)) {
            sigmoid_slice_f32_scalar(&mut stack[0].0[..len]);
        }
        if !same {
            let (_, rest) = stack.split_at_mut(1);
            let _ = eval_slice_f32_scalar(c2, ops, x, start, len, rest, false);
            if !matches!(c2, SliceF32::Const(_)) {
                sigmoid_slice_f32_scalar(&mut rest[0].0[..len]);
            }
        }
        // SAFETY: Buffers have validated length/capacity >= n; in-place pointer derives
        // from the single `out.as_mut_ptr()` call above.
        unsafe {
            let dst = dp.add(start);
            let par = pp.add(start);
            let s1 = &stack[0].0[..len];
            if same {
                for (i, &v1) in s1.iter().enumerate() {
                    let diff = if v1.is_finite() { 0.0_f32 } else { f32::NAN };
                    dst.add(i)
                        .write(apply_delta_f32::<CLAMP, PRODUCT>(*par.add(i), diff, ms));
                }
            } else {
                let s2 = &stack[1].0[..len];
                for i in 0..len {
                    dst.add(i).write(apply_delta_f32::<CLAMP, PRODUCT>(
                        *par.add(i),
                        s1[i] - s2[i],
                        ms,
                    ));
                }
            }
            if let (Some((y, _)), Some(ref mut a)) = (tiled_metric, &mut acc) {
                let written = std::slice::from_raw_parts(dst, len);
                a.push_tile_scalar::<false>(&y[start..start + len], written);
            }
        }
        start += len;
    }
    if parent_opt.is_some() {
        // SAFETY: All `n` elements were written above.
        unsafe {
            out.set_len(n);
        }
    }
    Ok(finish_f32_score(y_opt, acc, out, n, &mut sc.f64_buf))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_gsgp_two_tree_f32_avx2<const CLAMP: bool, const PRODUCT: bool>(
    parent_opt: Option<&[f32]>,
    out: &mut Vec<f32>,
    c1: SliceF32,
    c2: SliceF32,
    same: bool,
    ms: f32,
    ops: &[crate::tree::f32_eval::OpF32],
    x: &MatrixF32,
    y_opt: Option<&[f64]>,
    mut acc: Option<&mut TiledFitnessAccF32>,
    stack: &mut [crate::tree::f32_eval::AlignedTileF32],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };
    let n = x.n_rows();
    let dp = out.as_mut_ptr();
    let pp = match parent_opt {
        Some(p) => p.as_ptr(),
        None => dp as *const f32,
    };
    let vms = _mm256_set1_ps(ms);
    let vone = _mm256_set1_ps(1.0_f32);
    let lo = _mm256_set1_ps(CLAMP_MIN_F32);
    let hi = _mm256_set1_ps(CLAMP_MAX_F32);
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        let _ = eval_slice_f32_avx2(c1, ops, x, start, len, stack, false);
        if !matches!(c1, SliceF32::Const(_)) {
            sigmoid_slice_f32_avx2(&mut stack[0].0[..len]);
        }
        let dst = dp.add(start);
        let par = pp.add(start);
        if same {
            let s1 = &stack[0].0[..len];
            for (i, &v1) in s1.iter().enumerate() {
                let diff = if v1.is_finite() { 0.0_f32 } else { f32::NAN };
                dst.add(i)
                    .write(apply_delta_f32::<CLAMP, PRODUCT>(*par.add(i), diff, ms));
            }
        } else {
            let (s0, rest) = stack.split_at_mut(1);
            let _ = eval_slice_f32_avx2(c2, ops, x, start, len, rest, false);
            if !matches!(c2, SliceF32::Const(_)) {
                sigmoid_slice_f32_avx2(&mut rest[0].0[..len]);
            }
            let p1 = s0[0].0.as_ptr();
            let p2 = rest[0].0.as_ptr();
            let mut i = 0usize;
            while i + 8 <= len {
                let diff = _mm256_sub_ps(_mm256_loadu_ps(p1.add(i)), _mm256_loadu_ps(p2.add(i)));
                let sc_v = _mm256_mul_ps(vms, diff);
                let vp = _mm256_loadu_ps(par.add(i));
                let mut v = if PRODUCT {
                    _mm256_mul_ps(vp, _mm256_add_ps(vone, sc_v))
                } else {
                    _mm256_add_ps(vp, sc_v)
                };
                if CLAMP {
                    v = clamp_vec_f32_avx2(v, lo, hi);
                }
                _mm256_storeu_ps(dst.add(i), v);
                i += 8;
            }
            while i < len {
                dst.add(i).write(apply_delta_f32::<CLAMP, PRODUCT>(
                    *par.add(i),
                    *p1.add(i) - *p2.add(i),
                    ms,
                ));
                i += 1;
            }
        }
        if let (Some(y), Some(ref mut a)) = (y_opt, &mut acc) {
            let written = std::slice::from_raw_parts(dst, len);
            a.push_tile_avx2::<false>(&y[start..start + len], written);
        }
        start += len;
    }
    if parent_opt.is_some() {
        out.set_len(n);
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_gsgp_one_tree_f32<const CLAMP: bool, const PRODUCT: bool>(
    parent_opt: Option<&[f32]>,
    out: &mut Vec<f32>,
    r1: &ExprNode,
    ms: f32,
    x: &MatrixF32,
    y_opt: Option<(&[f64], &PreparedMetric<'_>)>,
    sc: &mut EvalScratchF32,
) -> Result<f64> {
    let n = x.n_rows();
    sc.clear_ops();
    let c1 = sc.compile_append(r1, x.n_cols(), false)?;
    sc.ensure_stack(c1.stack_slots().max(1));
    prepare_unary_f32_buf("eval_gsgp_one_tree_f32", n, parent_opt, out, y_opt);

    let tiled_metric = y_opt.and_then(|(y, m)| m.supports_tiled_eval().then_some((y, m)));
    let mut acc = tiled_metric.map(|(_, m)| TiledFitnessAccF32::new(m));
    let (ops, stack) = sc.ops_and_stack();

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA; buffer lengths/capacities
        // were validated in `prepare_unary_f32_buf`.
        unsafe {
            eval_gsgp_one_tree_f32_avx2::<CLAMP, PRODUCT>(
                parent_opt,
                out,
                c1,
                ms,
                ops,
                x,
                tiled_metric.map(|(y, _)| y),
                acc.as_mut(),
                stack,
            );
        }
        return Ok(finish_f32_score(y_opt, acc, out, n, &mut sc.f64_buf));
    }

    let dp = out.as_mut_ptr();
    let pp = match parent_opt {
        Some(p) => p.as_ptr(),
        None => dp as *const f32,
    };
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        let s1 = eval_slice_f32_scalar(c1, ops, x, start, len, stack, true);
        // SAFETY: Buffers have validated length/capacity >= n; in-place pointer derives
        // from the single `out.as_mut_ptr()` call above.
        unsafe {
            let dst = dp.add(start);
            let par = pp.add(start);
            for (i, &r1v) in s1.iter().enumerate() {
                let delta = 1.0_f32 - 2.0_f32 / (1.0_f32 + r1v.abs());
                dst.add(i)
                    .write(apply_delta_f32::<CLAMP, PRODUCT>(*par.add(i), delta, ms));
            }
            if let (Some((y, _)), Some(ref mut a)) = (tiled_metric, &mut acc) {
                let written = std::slice::from_raw_parts(dst, len);
                a.push_tile_scalar::<false>(&y[start..start + len], written);
            }
        }
        start += len;
    }
    if parent_opt.is_some() {
        // SAFETY: All `n` elements were written above.
        unsafe {
            out.set_len(n);
        }
    }
    Ok(finish_f32_score(y_opt, acc, out, n, &mut sc.f64_buf))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_gsgp_one_tree_f32_avx2<const CLAMP: bool, const PRODUCT: bool>(
    parent_opt: Option<&[f32]>,
    out: &mut Vec<f32>,
    c1: SliceF32,
    ms: f32,
    ops: &[crate::tree::f32_eval::OpF32],
    x: &MatrixF32,
    y_opt: Option<&[f64]>,
    mut acc: Option<&mut TiledFitnessAccF32>,
    stack: &mut [crate::tree::f32_eval::AlignedTileF32],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_andnot_ps, _mm256_div_ps, _mm256_loadu_ps, _mm256_mul_ps,
        _mm256_set1_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };
    let n = x.n_rows();
    let dp = out.as_mut_ptr();
    let pp = match parent_opt {
        Some(p) => p.as_ptr(),
        None => dp as *const f32,
    };
    let vms = _mm256_set1_ps(ms);
    let vone = _mm256_set1_ps(1.0_f32);
    let vtwo = _mm256_set1_ps(2.0_f32);
    let sign = _mm256_set1_ps(-0.0_f32);
    let lo = _mm256_set1_ps(CLAMP_MIN_F32);
    let hi = _mm256_set1_ps(CLAMP_MAX_F32);
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        let s1 = eval_slice_f32_avx2(c1, ops, x, start, len, stack, true);
        let p1 = s1.as_ptr();
        let dst = dp.add(start);
        let par = pp.add(start);
        let mut i = 0usize;
        while i + 8 <= len {
            let av = _mm256_andnot_ps(sign, _mm256_loadu_ps(p1.add(i)));
            let delta = _mm256_sub_ps(vone, _mm256_div_ps(vtwo, _mm256_add_ps(vone, av)));
            let sc_v = _mm256_mul_ps(vms, delta);
            let vp = _mm256_loadu_ps(par.add(i));
            let mut v = if PRODUCT {
                _mm256_mul_ps(vp, _mm256_add_ps(vone, sc_v))
            } else {
                _mm256_add_ps(vp, sc_v)
            };
            if CLAMP {
                v = clamp_vec_f32_avx2(v, lo, hi);
            }
            _mm256_storeu_ps(dst.add(i), v);
            i += 8;
        }
        while i < len {
            let delta = 1.0_f32 - 2.0_f32 / (1.0_f32 + (*p1.add(i)).abs());
            dst.add(i)
                .write(apply_delta_f32::<CLAMP, PRODUCT>(*par.add(i), delta, ms));
            i += 1;
        }
        if let (Some(y), Some(ref mut a)) = (y_opt, &mut acc) {
            let written = std::slice::from_raw_parts(dst, len);
            a.push_tile_avx2::<false>(&y[start..start + len], written);
        }
        start += len;
    }
    if parent_opt.is_some() {
        out.set_len(n);
    }
}

// ---------------------------------------------------------------------------
// Precision::F32 GSGP backend state & GsgpBackend implementation
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(super) struct GsgpIndF32 {
    structure: Option<GsgpStructure>,
    train_sem: Arc<Vec<f32>>,
    test_sem: Option<Arc<Vec<f32>>>,
    nodes: usize,
    depth: usize,
    fitness: f64,
    test_fitness: Option<f64>,
}

impl GsgpIndF32 {
    fn to_gsgp_tree(&self, n_features: usize, clamped: bool, copy_train_sem: bool) -> GsgpTree {
        let train_semantics = if copy_train_sem {
            Arc::new(self.train_sem.iter().map(|&v| f64::from(v)).collect())
        } else {
            Arc::new(Vec::new())
        };
        let test_semantics = self
            .test_sem
            .as_ref()
            .map(|s| Arc::new(s.iter().map(|&v| f64::from(v)).collect()));
        GsgpTree {
            structure: self.structure.clone(),
            train_semantics,
            test_semantics,
            nodes: self.nodes,
            depth: self.depth,
            fitness: Some(self.fitness),
            test_fitness: self.test_fitness,
            n_features: Some(n_features),
            clamped,
        }
    }
}

enum TrainTargetF32 {
    Crossover(CrossoverTargetPlan<f32>),
    Mut(MutTargetPlan<f32>),
}

pub(super) struct F32GsgpBackend {
    x_train_f32: MatrixF32,
    eager_x_test_f32: Option<MatrixF32>,
    scratch_pool: ScratchPool<EvalScratchF32>,
    buf_pool: BufferPool<f32>,
    test_scratch: EvalScratch,
    val_scratch: EvalScratch,
    last_test_preds: Vec<f64>,
}

impl F32GsgpBackend {
    pub(super) fn new(ctx: &GsgpRunContext<'_>) -> Self {
        let eager_x_test_f32 = ctx.eager_x_test().map(MatrixF32::from_f64);
        let n_test_eager = eager_x_test_f32.as_ref().map_or(0, MatrixF32::n_rows);
        let buf_cap = ctx.offspring_buffer_cap();
        Self {
            x_train_f32: MatrixF32::from_f64(ctx.x_train),
            eager_x_test_f32,
            scratch_pool: ScratchPool::new(),
            buf_pool: BufferPool::new(
                ctx.x_train.n_rows(),
                n_test_eager,
                buf_cap,
                if n_test_eager > 0 { buf_cap } else { 0 },
            ),
            test_scratch: EvalScratch::new(),
            val_scratch: EvalScratch::new(),
            last_test_preds: Vec::new(),
        }
    }
}

impl GsgpBackend for F32GsgpBackend {
    type Individual = GsgpIndF32;

    fn select_crossover_parents<R: Rng>(
        fits: &[f64],
        tournament_size: usize,
        minimization: bool,
        rng: &mut R,
    ) -> (usize, usize) {
        let p1 = tournament_select_index(fits, tournament_size, minimization, rng);
        let p2 = tournament_select_index(fits, tournament_size, minimization, rng);
        (p1, p2)
    }

    fn init_population(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        base_trees: Vec<ExprNode>,
        unique_indices: Vec<usize>,
        tree_to_unique: Vec<usize>,
    ) -> Result<(Vec<Self::Individual>, Vec<f64>)> {
        let n_train = ctx.x_train.n_rows();
        let reconstruct = ctx.config.reconstruct;
        let max_len = (n_train >= LARGE_N_FINE_GRAIN_ROWS).then_some(1);
        let unique_refs: Vec<&ExprNode> = unique_indices.iter().map(|&i| &base_trees[i]).collect();
        let x_train_f32 = &self.x_train_f32;
        let eval_xt_f32 = self.eager_x_test_f32.as_ref();

        type G0Res = (Arc<Vec<f32>>, Option<Arc<Vec<f32>>>, f64, usize, usize);
        let evaluated_g0: Vec<G0Res> = self.scratch_pool.try_map_with_max_len(
            unique_refs,
            ctx.pool,
            max_len,
            EvalScratchF32::new,
            |sc, expr| {
                let mut tr = Vec::with_capacity(n_train);
                let fit = eval_expr_into_and_score_f32(
                    expr,
                    x_train_f32,
                    ctx.y_train,
                    &ctx.train_metric,
                    false,
                    sc,
                    &mut tr,
                )?;
                let te = match eval_xt_f32 {
                    Some(xt) => {
                        let mut v = Vec::with_capacity(xt.n_rows());
                        eval_expr_into_f32(expr, xt, false, sc, &mut v)?;
                        Some(Arc::new(v))
                    }
                    None => None,
                };
                let (depth, nodes) = expr.depth_and_node_count();
                Ok((Arc::new(tr), te, fit, nodes, depth))
            },
        )?;

        let mut population = Vec::with_capacity(base_trees.len());
        let mut fits = Vec::with_capacity(base_trees.len());
        for (expr, uid) in base_trees.into_iter().zip(tree_to_unique) {
            let (ref tr, ref te, fit, nodes, depth) = evaluated_g0[uid];
            population.push(GsgpIndF32 {
                structure: reconstruct.then(|| Arc::new(GsgpNode::Base(expr))),
                train_sem: Arc::clone(tr),
                test_sem: te.clone(),
                nodes,
                depth,
                fitness: fit,
                test_fitness: None,
            });
            fits.push(fit);
        }
        Ok((population, fits))
    }

    fn breed_generation(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        mut population: Vec<Self::Individual>,
        elites: Vec<Self::Individual>,
        plans: Vec<RawOffspringPlan>,
    ) -> Result<(Vec<Self::Individual>, Vec<f64>, GsgpPlanCounts)> {
        if plans.is_empty() {
            for old in population {
                reclaim_arc_buffers(old.train_sem, old.test_sem, &mut self.buf_pool);
            }
            let fits = elites.iter().map(|i| i.fitness).collect();
            return Ok((elites, fits, GsgpPlanCounts::default()));
        }

        let n_off = plans.len();
        let read_count = count_parent_reads(&plans, population.len());

        // Reclaim dead parents (read_count == 0) before Phase 2 buffer allocation.
        reclaim_dead_parents(&mut population, &read_count, &mut self.buf_pool, |ind| {
            (&mut ind.train_sem, &mut ind.test_sem)
        });

        let eager_test = ctx.eager_test;
        let exec_plans: Vec<(RawOffspringPlan, TrainTargetF32, Option<Vec<f32>>)> = plans
            .into_iter()
            .map(|plan| {
                let target = match &plan {
                    RawOffspringPlan::Crossover { p1_idx, p2_idx, .. } => {
                        TrainTargetF32::Crossover(select_crossover_target(
                            &mut population,
                            &read_count,
                            *p1_idx,
                            *p2_idx,
                            &mut self.buf_pool,
                            |ind| &mut ind.train_sem,
                        ))
                    }
                    RawOffspringPlan::MutationTwoTrees { parent_idx, .. }
                    | RawOffspringPlan::MutationOneTree { parent_idx, .. } => {
                        TrainTargetF32::Mut(select_mut_target(
                            &mut population,
                            &read_count,
                            *parent_idx,
                            &mut self.buf_pool,
                            |ind| &mut ind.train_sem,
                        ))
                    }
                };
                let out_te = eager_test.then(|| self.buf_pool.take_test());
                (plan, target, out_te)
            })
            .collect();

        // Phase 2: parallel fused L1-tiled f32 offspring evaluation.
        let clamped = ctx.config.clamp_semantics;
        let reconstruct = ctx.config.reconstruct;
        let max_len = (ctx.x_train.n_rows() >= LARGE_N_FINE_GRAIN_ROWS).then_some(1);
        let parents_ref = population.as_slice();
        let x_train_f32 = &self.x_train_f32;
        let eval_xt_f32 = self.eager_x_test_f32.as_ref();
        let train_y = Some((ctx.y_train, &ctx.train_metric));

        let built = self.scratch_pool.try_map_with_max_len(
            exec_plans,
            ctx.pool,
            max_len,
            EvalScratchF32::new,
            |sc, (plan, target, mut out_te)| {
                let (structure, out_tr, test_sem, (nodes, depth), fitness) = match (plan, target) {
                    (
                        RawOffspringPlan::Crossover {
                            p1_idx,
                            p2_idx,
                            r,
                            r_nodes,
                            r_depth,
                        },
                        TrainTargetF32::Crossover(train_target),
                    ) => {
                        let par1 = &parents_ref[p1_idx];
                        let par2 = &parents_ref[p2_idx];
                        let (p1_opt, p2_opt, mut out_tr) = match train_target {
                            CrossoverTargetPlan::OutOfPlace(buf) => (
                                Some(par1.train_sem.as_slice()),
                                Some(par2.train_sem.as_slice()),
                                buf,
                            ),
                            CrossoverTargetPlan::InPlaceP1(buf) => {
                                (None, Some(par2.train_sem.as_slice()), buf)
                            }
                            CrossoverTargetPlan::InPlaceP2(buf) => {
                                (Some(par1.train_sem.as_slice()), None, buf)
                            }
                            CrossoverTargetPlan::InPlaceSelf(buf) => (None, None, buf),
                        };
                        let fit = dispatch_clamp_f32!(
                            clamped,
                            eval_gsgp_crossover_f32,
                            p1_opt,
                            p2_opt,
                            &mut out_tr,
                            &r,
                            x_train_f32,
                            train_y,
                            sc,
                        )?;
                        let test_sem = match (
                            eval_xt_f32,
                            par1.test_sem.as_deref(),
                            par2.test_sem.as_deref(),
                            out_te.as_mut(),
                        ) {
                            (Some(xt), Some(t1), Some(t2), Some(buf)) => {
                                dispatch_clamp_f32!(
                                    clamped,
                                    eval_gsgp_crossover_f32,
                                    Some(t1),
                                    Some(t2),
                                    buf,
                                    &r,
                                    xt,
                                    None,
                                    sc,
                                )?;
                                out_te.map(Arc::new)
                            }
                            _ => None,
                        };
                        let size = crossover_size(
                            par1.nodes, par1.depth, par2.nodes, par2.depth, r_nodes, r_depth,
                        );
                        let structure = reconstruct.then(|| {
                            Arc::new(GsgpNode::Crossover {
                                parent1: Arc::clone(par1.structure.as_ref().expect("dag")),
                                parent2: Arc::clone(par2.structure.as_ref().expect("dag")),
                                random_tree: r,
                            })
                        });
                        (structure, out_tr, test_sem, size, fit)
                    }
                    (
                        RawOffspringPlan::MutationTwoTrees {
                            parent_idx,
                            r1,
                            r1_nodes,
                            r1_depth,
                            r2,
                            r2_nodes,
                            r2_depth,
                            ms,
                            product,
                        },
                        TrainTargetF32::Mut(train_target),
                    ) => {
                        let par = &parents_ref[parent_idx];
                        let (p_opt, mut out_tr) = match train_target {
                            MutTargetPlan::OutOfPlace(buf) => (Some(par.train_sem.as_slice()), buf),
                            MutTargetPlan::InPlace(buf) => (None, buf),
                        };
                        let ms32 = ms as f32;
                        let fit = dispatch_clamp_prod_f32!(
                            clamped,
                            product,
                            eval_gsgp_two_tree_f32,
                            p_opt,
                            &mut out_tr,
                            &r1,
                            &r2,
                            ms32,
                            x_train_f32,
                            train_y,
                            sc,
                        )?;
                        let test_sem = match (eval_xt_f32, par.test_sem.as_deref(), out_te.as_mut())
                        {
                            (Some(xt), Some(pt), Some(buf)) => {
                                dispatch_clamp_prod_f32!(
                                    clamped,
                                    product,
                                    eval_gsgp_two_tree_f32,
                                    Some(pt),
                                    buf,
                                    &r1,
                                    &r2,
                                    ms32,
                                    xt,
                                    None,
                                    sc,
                                )?;
                                out_te.map(Arc::new)
                            }
                            _ => None,
                        };
                        let size = two_tree_mutation_size(
                            par.nodes, par.depth, r1_nodes, r1_depth, r2_nodes, r2_depth, product,
                        );
                        let structure = reconstruct.then(|| {
                            Arc::new(GsgpNode::MutationTwoTrees {
                                parent: Arc::clone(par.structure.as_ref().expect("dag")),
                                r1,
                                r2,
                                ms,
                                product,
                            })
                        });
                        (structure, out_tr, test_sem, size, fit)
                    }
                    (
                        RawOffspringPlan::MutationOneTree {
                            parent_idx,
                            r1,
                            r1_nodes,
                            r1_depth,
                            ms,
                            product,
                        },
                        TrainTargetF32::Mut(train_target),
                    ) => {
                        let par = &parents_ref[parent_idx];
                        let (p_opt, mut out_tr) = match train_target {
                            MutTargetPlan::OutOfPlace(buf) => (Some(par.train_sem.as_slice()), buf),
                            MutTargetPlan::InPlace(buf) => (None, buf),
                        };
                        let ms32 = ms as f32;
                        let fit = dispatch_clamp_prod_f32!(
                            clamped,
                            product,
                            eval_gsgp_one_tree_f32,
                            p_opt,
                            &mut out_tr,
                            &r1,
                            ms32,
                            x_train_f32,
                            train_y,
                            sc,
                        )?;
                        let test_sem = match (eval_xt_f32, par.test_sem.as_deref(), out_te.as_mut())
                        {
                            (Some(xt), Some(pt), Some(buf)) => {
                                dispatch_clamp_prod_f32!(
                                    clamped,
                                    product,
                                    eval_gsgp_one_tree_f32,
                                    Some(pt),
                                    buf,
                                    &r1,
                                    ms32,
                                    xt,
                                    None,
                                    sc,
                                )?;
                                out_te.map(Arc::new)
                            }
                            _ => None,
                        };
                        let size = one_tree_mutation_size(
                            par.nodes, par.depth, r1_nodes, r1_depth, product,
                        );
                        let structure = reconstruct.then(|| {
                            Arc::new(GsgpNode::MutationOneTree {
                                parent: Arc::clone(par.structure.as_ref().expect("dag")),
                                r1,
                                ms,
                                product,
                            })
                        });
                        (structure, out_tr, test_sem, size, fit)
                    }
                    _ => unreachable!("TrainTargetF32 variant matches RawOffspringPlan variant"),
                };
                Ok(GsgpIndF32 {
                    structure,
                    train_sem: Arc::new(out_tr),
                    test_sem,
                    nodes,
                    depth,
                    fitness,
                    test_fitness: None,
                })
            },
        )?;

        let mut next_pop = Vec::with_capacity(ctx.config.pop_size);
        next_pop.extend(elites);
        next_pop.extend(built);
        for old in population {
            reclaim_arc_buffers(old.train_sem, old.test_sem, &mut self.buf_pool);
        }
        let next_fits = next_pop.iter().map(|i| i.fitness).collect();
        Ok((
            next_pop,
            next_fits,
            GsgpPlanCounts {
                evaluations: n_off,
                cache_hits: 0,
                duplicate_candidates: 0,
            },
        ))
    }

    fn eval_validation_candidate(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        population: &[Self::Individual],
        best_idx: usize,
    ) -> Result<(f64, GsgpTree)> {
        let (xv, yv) = ctx.val_pair.expect("validation pair present");
        let vm = ctx.val_metric.as_ref().expect("validation metric present");
        let cand = population[best_idx].to_gsgp_tree(
            ctx.x_train.n_cols(),
            ctx.config.clamp_semantics,
            false,
        );
        let preds = cand.predict_with_pool(xv, &mut self.val_scratch, ctx.pool)?;
        let vf = vm.evaluate(yv, &preds);
        Ok((vf, cand))
    }

    fn snapshot_elite(
        &self,
        ctx: &GsgpRunContext<'_>,
        population: &[Self::Individual],
        best_idx: usize,
    ) -> GsgpTree {
        population[best_idx].to_gsgp_tree(ctx.x_train.n_cols(), ctx.config.clamp_semantics, false)
    }

    fn eval_per_gen_elite_test(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        ind: &mut Self::Individual,
        elite_tree: &mut GsgpTree,
    ) -> Result<()> {
        if let (Some((xt, yt)), Some(tm)) = (ctx.test_pair, ctx.test_metric.as_ref()) {
            if ctx.config.reconstruct {
                let preds = elite_tree.predict_with_pool(xt, &mut self.test_scratch, ctx.pool)?;
                let tf = tm.evaluate(yt, &preds);
                ind.test_fitness = Some(tf);
                elite_tree.test_fitness = Some(tf);
                if ctx.record_test {
                    self.last_test_preds = preds;
                }
            } else if let Some(ref te) = ind.test_sem {
                let mut f64_buf: Vec<f64> = te.iter().map(|&v| f64::from(v)).collect();
                let tf = tm.evaluate(yt, &f64_buf);
                ind.test_fitness = Some(tf);
                elite_tree.test_fitness = Some(tf);
                if ctx.record_test {
                    std::mem::swap(&mut self.last_test_preds, &mut f64_buf);
                }
            }
        }
        Ok(())
    }

    fn finalize_elite(
        &mut self,
        ctx: &GsgpRunContext<'_>,
        best_val_elite: Option<GsgpTree>,
        _elite_opt: Option<GsgpTree>,
        population: &[Self::Individual],
        best_idx: usize,
    ) -> Result<GsgpTree> {
        let mut final_elite = match best_val_elite {
            Some(e) => e,
            None => population[best_idx].to_gsgp_tree(
                ctx.x_train.n_cols(),
                ctx.config.clamp_semantics,
                true,
            ),
        };
        if !ctx.needs_per_gen_test {
            if let (Some((xt, yt)), Some(tm)) = (ctx.test_pair, ctx.test_metric.as_ref()) {
                if ctx.config.reconstruct {
                    let preds =
                        final_elite.predict_with_pool(xt, &mut self.test_scratch, ctx.pool)?;
                    final_elite.test_fitness = Some(tm.evaluate(yt, &preds));
                } else if let Some(ref te) = final_elite.test_semantics {
                    final_elite.test_fitness = Some(tm.evaluate(yt, te));
                }
            }
        }
        Ok(final_elite)
    }

    fn elite_test_predictions<'a>(
        &'a self,
        ctx: &GsgpRunContext<'_>,
        _reported_elite: &'a GsgpTree,
    ) -> Option<&'a [f64]> {
        (ctx.record_test && ctx.test_pair.is_some() && !self.last_test_preds.is_empty())
            .then_some(self.last_test_preds.as_slice())
    }

    fn individual_nodes(ind: &Self::Individual) -> usize {
        ind.nodes
    }

    fn semantic_diversity(&self, ctx: &GsgpRunContext<'_>, population: &[Self::Individual]) -> f64 {
        let vecs: Vec<Vec<f64>> = population
            .iter()
            .map(|i| i.train_sem.iter().map(|&v| f64::from(v)).collect())
            .collect();
        let slices: Vec<&[f64]> = vecs.iter().map(Vec::as_slice).collect();
        gsgp_pop_div_from_vectors_clamped_with_pool(&slices, CLAMP_MIN, CLAMP_MAX, ctx.pool)
    }

    fn cache_stats(&self, _ctx: &GsgpRunContext<'_>) -> (usize, usize, bool) {
        (0, 0, false)
    }
}
