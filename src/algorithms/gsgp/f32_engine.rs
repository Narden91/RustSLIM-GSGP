//! Mixed-precision `f32` Standard GSGP engine (`Precision::F32`).
//!
//! Stores population semantic vectors in `Vec<f32>` (halving semantic memory bandwidth and RSS),
//! executes all crossover and 1-/2-tree additive/multiplicative mutation kernels in single-pass
//! 8-wide AVX2+FMA L1-tiled loops (with portable scalar fallbacks), accumulates fitness in `f64`,
//! and guarantees bit-exact `n_jobs = 1` vs `n_jobs = k` determinism.

use super::config::{settings_summary, GsgpConfig, GsgpMutator, ALGO_NAME};
use super::engine::GsgpGenerationSnapshot;
use super::operators::{crossover_size, one_tree_mutation_size, two_tree_mutation_size};
use super::tree::{GsgpNode, GsgpStructure, GsgpTree};
use crate::algorithms::common::{
    active_log_path, effective_elites, report_generation, resolve_test_pair,
    write_settings_if_logged, BufferPool, EarlyStoppingState, FxHasher, GenerationReport,
    GenerationStats, ReportConfig, RunStats, ScratchPool, LARGE_N_FINE_GRAIN_ROWS,
};
use crate::diversity::gsgp_pop_div_from_vectors_clamped_with_pool;
use crate::fitness::PreparedMetric;
use crate::logger::{GenerationLogWriter, RunInfo};
use crate::selection::{get_best_indices, tournament_select_index};
use crate::tree::f32_eval::{
    clamp_f32, eval_expr_into_and_score_f32, eval_expr_into_f32, eval_slice_f32_scalar,
    score_f32_slice, sigmoid_slice_f32_scalar, EvalScratchF32, MatrixF32, SliceF32,
    TiledFitnessAccF32, CLAMP_MAX_F32, CLAMP_MIN_F32, TILE_F32,
};
#[cfg(target_arch = "x86_64")]
use crate::tree::f32_eval::{
    clamp_vec_f32_avx2, eval_slice_f32_avx2, has_avx2_fma, sigmoid_slice_f32_avx2,
};
use crate::tree::{
    create_grow_random_tree_with_options, initialize_trees_with_options, EvalScratch, ExprKey,
    ExprNode, TreeSpec,
};
use crate::types::{Matrix, Result, CLAMP_MAX, CLAMP_MIN};
use crate::utils::{cached_thread_pool, new_run_id, sample_uniform};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Instant;

type FxBuildHasher = BuildHasherDefault<FxHasher>;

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

#[derive(Clone)]
struct GsgpIndF32 {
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
            Arc::new(self.train_sem.iter().map(|&v| v as f64).collect())
        } else {
            Arc::new(Vec::new())
        };
        let test_semantics = self
            .test_sem
            .as_ref()
            .map(|s| Arc::new(s.iter().map(|&v| v as f64).collect()));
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

    fn reclaim_buffers(self, pool: &mut BufferPool<f32>) {
        if let Ok(buf) = Arc::try_unwrap(self.train_sem) {
            pool.reclaim_train(buf);
        }
        if let Some(te) = self.test_sem {
            if let Ok(buf) = Arc::try_unwrap(te) {
                pool.reclaim_test(buf);
            }
        }
    }
}

struct WorkerScratchF32 {
    eval: EvalScratchF32,
}

impl WorkerScratchF32 {
    fn new() -> Self {
        Self {
            eval: EvalScratchF32::new(),
        }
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
    let used_avx2 = if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA; buffers have capacity >= n.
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
        true
    } else {
        false
    };
    #[cfg(not(target_arch = "x86_64"))]
    let used_avx2 = false;

    if !used_avx2 {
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
            {
                let _ = eval_slice_f32_scalar(cr, ops, x, start, len, stack, false);
                if !matches!(cr, SliceF32::Const(_)) {
                    sigmoid_slice_f32_scalar(&mut stack[0].0[..len]);
                }
            }
            let r_tile = &stack[0].0[..len];
            // SAFETY: `p1p`, `p2p`, `dp` point to buffers of length/capacity >= n.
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
    }

    if let Some((y, m)) = y_opt {
        if let Some(score) = acc.as_ref().and_then(|a| a.finish_fast(n)) {
            return Ok(score);
        }
        return Ok(score_f32_slice(out, y, m, false, &mut sc.f64_buf));
    }
    Ok(0.0)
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
        {
            let _ = eval_slice_f32_avx2(cr, ops, x, start, len, stack, false);
            if !matches!(cr, SliceF32::Const(_)) {
                sigmoid_slice_f32_avx2(&mut stack[0].0[..len]);
            }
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
    if let Some(p) = parent_opt {
        assert_eq!(p.len(), n, "eval_gsgp_two_tree_f32: parent len mismatch");
    } else {
        assert_eq!(
            out.len(),
            n,
            "eval_gsgp_two_tree_f32: in-place out len mismatch"
        );
    }
    if let Some((y, _)) = y_opt {
        assert_eq!(y.len(), n, "eval_gsgp_two_tree_f32: y len mismatch");
    }
    sc.clear_ops();
    let c1 = sc.compile_append(r1, x.n_cols(), true)?;
    let same = ExprKey::from_ref(r1) == ExprKey::from_ref(r2);
    let c2 = if same {
        c1
    } else {
        sc.compile_append(r2, x.n_cols(), true)?
    };
    sc.ensure_stack(c1.stack_slots().max(c2.stack_slots() + 1).max(2));
    if parent_opt.is_some() {
        out.clear();
        out.reserve(n);
    }

    let tiled_metric = y_opt.and_then(|(y, m)| m.supports_tiled_eval().then_some((y, m)));
    let mut acc = tiled_metric.map(|(_, m)| TiledFitnessAccF32::new(m));
    let (ops, stack) = sc.ops_and_stack();

    #[cfg(target_arch = "x86_64")]
    let used_avx2 = if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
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
        true
    } else {
        false
    };
    #[cfg(not(target_arch = "x86_64"))]
    let used_avx2 = false;

    if !used_avx2 {
        let dp = out.as_mut_ptr();
        let pp = match parent_opt {
            Some(p) => p.as_ptr(),
            None => dp as *const f32,
        };
        let mut start = 0usize;
        while start < n {
            let len = (n - start).min(TILE_F32);
            {
                let _ = eval_slice_f32_scalar(c1, ops, x, start, len, stack, false);
                if !matches!(c1, SliceF32::Const(_)) {
                    sigmoid_slice_f32_scalar(&mut stack[0].0[..len]);
                }
            }
            if !same {
                let (_, rest) = stack.split_at_mut(1);
                let _ = eval_slice_f32_scalar(c2, ops, x, start, len, rest, false);
                if !matches!(c2, SliceF32::Const(_)) {
                    sigmoid_slice_f32_scalar(&mut rest[0].0[..len]);
                }
            }
            // SAFETY: Buffers have capacity >= n.
            unsafe {
                let dst = dp.add(start);
                let par = pp.add(start);
                let s1 = &stack[0].0[..len];
                if same {
                    for (i, &v1) in s1.iter().enumerate() {
                        let diff = if v1.is_finite() { 0.0_f32 } else { f32::NAN };
                        let sc_d = ms * diff;
                        let pv = *par.add(i);
                        let v = if PRODUCT {
                            pv * (1.0_f32 + sc_d)
                        } else {
                            pv + sc_d
                        };
                        dst.add(i).write(maybe_clamp_f32::<CLAMP>(v));
                    }
                } else {
                    let s2 = &stack[1].0[..len];
                    for i in 0..len {
                        let sc_d = ms * (s1[i] - s2[i]);
                        let pv = *par.add(i);
                        let v = if PRODUCT {
                            pv * (1.0_f32 + sc_d)
                        } else {
                            pv + sc_d
                        };
                        dst.add(i).write(maybe_clamp_f32::<CLAMP>(v));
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
    }

    if let Some((y, m)) = y_opt {
        if let Some(score) = acc.as_ref().and_then(|a| a.finish_fast(n)) {
            return Ok(score);
        }
        return Ok(score_f32_slice(out, y, m, false, &mut sc.f64_buf));
    }
    Ok(0.0)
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
        {
            let _ = eval_slice_f32_avx2(c1, ops, x, start, len, stack, false);
            if !matches!(c1, SliceF32::Const(_)) {
                sigmoid_slice_f32_avx2(&mut stack[0].0[..len]);
            }
        }
        let dst = dp.add(start);
        let par = pp.add(start);
        if same {
            let s1 = &stack[0].0[..len];
            for (i, &v1) in s1.iter().enumerate() {
                let diff = if v1.is_finite() { 0.0_f32 } else { f32::NAN };
                let sc_d = ms * diff;
                let pv = *par.add(i);
                let v = if PRODUCT {
                    pv * (1.0_f32 + sc_d)
                } else {
                    pv + sc_d
                };
                dst.add(i).write(maybe_clamp_f32::<CLAMP>(v));
            }
        } else {
            let (s0, rest) = stack.split_at_mut(1);
            {
                let _ = eval_slice_f32_avx2(c2, ops, x, start, len, rest, false);
                if !matches!(c2, SliceF32::Const(_)) {
                    sigmoid_slice_f32_avx2(&mut rest[0].0[..len]);
                }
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
                let sc_d = ms * (*p1.add(i) - *p2.add(i));
                let pv = *par.add(i);
                let v = if PRODUCT {
                    pv * (1.0_f32 + sc_d)
                } else {
                    pv + sc_d
                };
                dst.add(i).write(maybe_clamp_f32::<CLAMP>(v));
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
    if let Some(p) = parent_opt {
        assert_eq!(p.len(), n, "eval_gsgp_one_tree_f32: parent len mismatch");
    } else {
        assert_eq!(
            out.len(),
            n,
            "eval_gsgp_one_tree_f32: in-place out len mismatch"
        );
    }
    if let Some((y, _)) = y_opt {
        assert_eq!(y.len(), n, "eval_gsgp_one_tree_f32: y len mismatch");
    }
    sc.clear_ops();
    let c1 = sc.compile_append(r1, x.n_cols(), false)?;
    sc.ensure_stack(c1.stack_slots().max(1));
    if parent_opt.is_some() {
        out.clear();
        out.reserve(n);
    }

    let tiled_metric = y_opt.and_then(|(y, m)| m.supports_tiled_eval().then_some((y, m)));
    let mut acc = tiled_metric.map(|(_, m)| TiledFitnessAccF32::new(m));
    let (ops, stack) = sc.ops_and_stack();

    #[cfg(target_arch = "x86_64")]
    let used_avx2 = if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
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
        true
    } else {
        false
    };
    #[cfg(not(target_arch = "x86_64"))]
    let used_avx2 = false;

    if !used_avx2 {
        let dp = out.as_mut_ptr();
        let pp = match parent_opt {
            Some(p) => p.as_ptr(),
            None => dp as *const f32,
        };
        let mut start = 0usize;
        while start < n {
            let len = (n - start).min(TILE_F32);
            let s1 = eval_slice_f32_scalar(c1, ops, x, start, len, stack, true);
            // SAFETY: Buffers have capacity >= n.
            unsafe {
                let dst = dp.add(start);
                let par = pp.add(start);
                for (i, &r1v) in s1.iter().enumerate() {
                    let sc_d = ms * (1.0_f32 - 2.0_f32 / (1.0_f32 + r1v.abs()));
                    let pv = *par.add(i);
                    let v = if PRODUCT {
                        pv * (1.0_f32 + sc_d)
                    } else {
                        pv + sc_d
                    };
                    dst.add(i).write(maybe_clamp_f32::<CLAMP>(v));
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
    }

    if let Some((y, m)) = y_opt {
        if let Some(score) = acc.as_ref().and_then(|a| a.finish_fast(n)) {
            return Ok(score);
        }
        return Ok(score_f32_slice(out, y, m, false, &mut sc.f64_buf));
    }
    Ok(0.0)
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
            let sc_d = ms * (1.0_f32 - 2.0_f32 / (1.0_f32 + (*p1.add(i)).abs()));
            let pv = *par.add(i);
            let v = if PRODUCT {
                pv * (1.0_f32 + sc_d)
            } else {
                pv + sc_d
            };
            dst.add(i).write(maybe_clamp_f32::<CLAMP>(v));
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

enum PlanF32 {
    Crossover {
        p1: usize,
        p2: usize,
        r: ExprNode,
        r_nodes: usize,
        r_depth: usize,
    },
    MutTwo {
        p: usize,
        r1: ExprNode,
        r1_nodes: usize,
        r1_depth: usize,
        r2: ExprNode,
        r2_nodes: usize,
        r2_depth: usize,
        ms: f64,
        product: bool,
    },
    MutOne {
        p: usize,
        r1: ExprNode,
        r1_nodes: usize,
        r1_depth: usize,
        ms: f64,
        product: bool,
    },
}

enum ExecPlanF32 {
    Crossover {
        p1: usize,
        p2: usize,
        r: ExprNode,
        r_nodes: usize,
        r_depth: usize,
        out_tr: Vec<f32>,
        in_place_mode: u8, // 0=out, 1=in_place_p1, 2=in_place_p2
        out_te: Option<Vec<f32>>,
    },
    MutTwo {
        p: usize,
        r1: ExprNode,
        r1_nodes: usize,
        r1_depth: usize,
        r2: ExprNode,
        r2_nodes: usize,
        r2_depth: usize,
        ms: f64,
        product: bool,
        out_tr: Vec<f32>,
        in_place: bool,
        out_te: Option<Vec<f32>>,
    },
    MutOne {
        p: usize,
        r1: ExprNode,
        r1_nodes: usize,
        r1_depth: usize,
        ms: f64,
        product: bool,
        out_tr: Vec<f32>,
        in_place: bool,
        out_te: Option<Vec<f32>>,
    },
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gsgp_f32_inner<F>(
    x_train: &Matrix,
    y_train: &[f64],
    val_pair: Option<(&Matrix, &[f64])>,
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GsgpConfig,
    record_test: bool,
    collect_stats: bool,
    mut observer: F,
) -> Result<(GsgpTree, RunStats)>
where
    F: FnMut(GsgpGenerationSnapshot<'_>, &GenerationStats) -> ControlFlow<()>,
{
    let n_train = x_train.n_rows();
    let n_features = x_train.n_cols();
    let test_pair = resolve_test_pair(config.test_elite, x_test, y_test);
    let eager_test = test_pair.is_some() && !config.reconstruct;
    let eager_x_test_f32 = eager_test
        .then(|| test_pair.map(|(xt, _)| MatrixF32::from_f64(xt)))
        .flatten();
    let n_test_eager = eager_x_test_f32.as_ref().map_or(0, MatrixF32::n_rows);

    let x_train_f32 = MatrixF32::from_f64(x_train);
    let train_metric = PreparedMetric::prepare(&config.fitness_function, y_train);
    let test_metric =
        test_pair.map(|(_, yt)| PreparedMetric::prepare(&config.fitness_function, yt));
    let val_metric = val_pair.map(|(_, yv)| PreparedMetric::prepare(&config.fitness_function, yv));

    let pool = cached_thread_pool(config.n_jobs)?;
    let pool_ref = pool.as_deref();
    let log_path = active_log_path(config.log_path.as_deref(), config.log_level);
    let needs_per_gen_test =
        test_pair.is_some() && (config.verbose || log_path.is_some() || record_test);
    let collect_test_preds = test_pair.is_some() && record_test;
    let effective_n_elites = effective_elites(config.elitism, config.n_elites);
    let run_info = RunInfo {
        algo: ALGO_NAME.to_string(),
        run_id: new_run_id(config.seed),
        dataset_name: config.dataset_name.clone(),
    };
    let mut log_writer = match log_path {
        Some(path) => GenerationLogWriter::open(path, config.log_level)?,
        None => None,
    };
    let mut es_state = EarlyStoppingState::new(
        &config.early_stopping,
        config.minimization,
        val_pair.is_some(),
    );

    let spec = TreeSpec {
        functions: &config.tree_functions,
        n_features,
        constants: &config.tree_constants,
        prob_const: config.prob_const,
    };
    let grow_opts = config.grow_options();
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut scratch_pool = ScratchPool::<WorkerScratchF32>::new();
    let n_off_max = config.pop_size.saturating_sub(effective_n_elites);
    let mut buf_pool = BufferPool::<f32>::new(
        n_train,
        n_test_eager,
        n_off_max.saturating_add(16),
        if n_test_eager > 0 {
            n_off_max.saturating_add(16)
        } else {
            0
        },
    );
    let max_len = (n_train >= LARGE_N_FINE_GRAIN_ROWS).then_some(1);
    let clamped = config.clamp_semantics;
    let reconstruct = config.reconstruct;

    // Gen 0
    let g0_start = Instant::now();
    let base_trees = initialize_trees_with_options(
        config.initializer,
        config.pop_size,
        config.init_depth,
        &spec,
        grow_opts,
        &mut rng,
    );
    let mut unique_indices: Vec<usize> = Vec::with_capacity(base_trees.len());
    let mut tree_to_uid: Vec<usize> = Vec::with_capacity(base_trees.len());
    {
        let mut seen: HashMap<&ExprKey, usize, FxBuildHasher> =
            HashMap::with_capacity_and_hasher(base_trees.len(), FxBuildHasher::default());
        for (idx, expr) in base_trees.iter().enumerate() {
            let key = ExprKey::from_ref(expr);
            let uid = if let Some(&u) = seen.get(key) {
                u
            } else {
                let u = unique_indices.len();
                seen.insert(key, u);
                unique_indices.push(idx);
                u
            };
            tree_to_uid.push(uid);
        }
    }
    let n_unique_g0 = unique_indices.len();
    let unique_refs: Vec<&ExprNode> = unique_indices.iter().map(|&i| &base_trees[i]).collect();
    let eval_xt_f32 = eager_x_test_f32.as_ref();
    type G0Res = (Arc<Vec<f32>>, Option<Arc<Vec<f32>>>, f64, usize, usize);
    let evaluated_g0: Vec<G0Res> = scratch_pool.try_map_with_max_len(
        unique_refs,
        pool_ref,
        max_len,
        WorkerScratchF32::new,
        |sc, expr| {
            let mut tr = Vec::with_capacity(n_train);
            let fit = eval_expr_into_and_score_f32(
                expr,
                &x_train_f32,
                y_train,
                &train_metric,
                false,
                &mut sc.eval,
                &mut tr,
            )?;
            let te = match eval_xt_f32 {
                Some(xt) => {
                    let mut v = Vec::with_capacity(xt.n_rows());
                    eval_expr_into_f32(expr, xt, false, &mut sc.eval, &mut v)?;
                    Some(Arc::new(v))
                }
                None => None,
            };
            let (depth, nodes) = expr.depth_and_node_count();
            Ok((Arc::new(tr), te, fit, nodes, depth))
        },
    )?;

    let mut population: Vec<GsgpIndF32> = Vec::with_capacity(base_trees.len());
    let mut fits: Vec<f64> = Vec::with_capacity(base_trees.len());
    for (expr, uid) in base_trees.into_iter().zip(tree_to_uid) {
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
    let g0_elapsed = g0_start.elapsed().as_secs_f64();

    let mut test_scratch = EvalScratch::new();
    let mut val_scratch = EvalScratch::new();
    let mut last_test_preds: Vec<f64> = Vec::new();
    let mut best_val_elite: Option<GsgpTree> = None;
    let mut run_stats = RunStats::default();
    let empty_stats = GenerationStats::default();

    let eval_elite_test = |ind: &mut GsgpIndF32,
                           tree_out: &mut GsgpTree,
                           test_scratch: &mut EvalScratch,
                           preds_out: &mut Vec<f64>|
     -> Result<()> {
        if let (Some((xt, yt)), Some(tm)) = (test_pair, test_metric.as_ref()) {
            if reconstruct {
                let preds = tree_out.predict_with_pool(xt, test_scratch, pool_ref)?;
                let tf = tm.evaluate(yt, &preds);
                ind.test_fitness = Some(tf);
                tree_out.test_fitness = Some(tf);
                if collect_test_preds {
                    *preds_out = preds;
                }
            } else if let Some(ref te) = ind.test_sem {
                let mut f64_buf: Vec<f64> = te.iter().map(|&v| v as f64).collect();
                let tf = tm.evaluate(yt, &f64_buf);
                ind.test_fitness = Some(tf);
                tree_out.test_fitness = Some(tf);
                if collect_test_preds {
                    std::mem::swap(preds_out, &mut f64_buf);
                }
            }
        }
        Ok(())
    };

    let (mut elite_indices, mut best_idx) =
        get_best_indices(&fits, effective_n_elites, config.minimization);
    let mut elite_tree = population[best_idx].to_gsgp_tree(n_features, clamped, false);
    if needs_per_gen_test {
        eval_elite_test(
            &mut population[best_idx],
            &mut elite_tree,
            &mut test_scratch,
            &mut last_test_preds,
        )?;
    }

    let should_stop_g0 = if let (Some((xv, yv)), Some(vm)) = (val_pair, val_metric.as_ref()) {
        let preds = elite_tree.predict_with_pool(xv, &mut val_scratch, pool_ref)?;
        let vf = vm.evaluate(yv, &preds);
        let (_, stop) = es_state.record_generation(0, vf);
        best_val_elite = Some(elite_tree.clone());
        stop
    } else {
        es_state.record_generation(0, fits[best_idx]).1
    };

    let pop_nodes_g0 = population
        .iter()
        .fold(0usize, |a, i| a.saturating_add(i.nodes));
    if log_path.is_some() || config.verbose {
        let rep_cfg = ReportConfig {
            log_path,
            log_level: config.log_level,
            verbose: config.verbose,
            seed: config.seed,
            run_info: &run_info,
        };
        let rep_elite = best_val_elite.as_ref().unwrap_or(&elite_tree);
        report_generation(
            &rep_cfg,
            log_writer.as_mut(),
            GenerationReport {
                generation: 0,
                timing: g0_elapsed,
                elite_fit: rep_elite.fitness.unwrap_or(f64::NAN),
                elite_test_fit: rep_elite.test_fitness,
                elite_nodes: rep_elite.nodes,
                pop_nodes: pop_nodes_g0,
            },
            &fits,
            |_| {
                let vecs: Vec<Vec<f64>> = population
                    .iter()
                    .map(|i| i.train_sem.iter().map(|&v| v as f64).collect())
                    .collect();
                let slices: Vec<&[f64]> = vecs.iter().map(Vec::as_slice).collect();
                gsgp_pop_div_from_vectors_clamped_with_pool(&slices, CLAMP_MIN, CLAMP_MAX, pool_ref)
            },
            || population.iter().map(|i| i.nodes).collect(),
        )?;
    }
    let rep_elite_g0 = best_val_elite.as_ref().unwrap_or(&elite_tree);
    let stats_g0 = collect_stats.then(|| {
        let s = GenerationStats {
            generation: 0,
            nominal_slots: config.pop_size,
            generated_candidates: config.pop_size,
            evaluations: n_unique_g0,
            sample_cases: n_unique_g0.saturating_mul(n_train),
            cache_hits: 0,
            duplicate_candidates: config.pop_size.saturating_sub(n_unique_g0),
            copies: 0,
            retries: 0,
            fallbacks: 0,
            unique_graph_nodes: if reconstruct {
                rep_elite_g0.dag_node_count()
            } else {
                0
            },
            expanded_nodes: rep_elite_g0.nodes,
            pop_nodes: pop_nodes_g0,
            cache_entries: 0,
            cache_bytes: 0,
            cache_saturated: false,
            elapsed_secs: g0_elapsed,
        };
        run_stats.generations.push(s.clone());
        s
    });
    let mut flow = observer(
        GsgpGenerationSnapshot {
            generation: 0,
            elite: rep_elite_g0,
            elite_test_fitness: rep_elite_g0.test_fitness,
            elite_test_predictions: (collect_test_preds && !last_test_preds.is_empty())
                .then_some(last_test_preds.as_slice()),
            pop_nodes: pop_nodes_g0,
            pop_size: population.len(),
            elapsed_secs: g0_elapsed,
        },
        stats_g0.as_ref().unwrap_or(&empty_stats),
    );

    if !should_stop_g0 && flow.is_continue() {
        for generation in 1..=config.n_iter {
            let gen_start = Instant::now();
            let elites_to_keep: Vec<GsgpIndF32> = if config.elitism {
                elite_indices
                    .iter()
                    .map(|&idx| population[idx].clone())
                    .collect()
            } else {
                Vec::new()
            };
            let n_elites_kept = elites_to_keep.len();
            let n_off = config.pop_size.saturating_sub(n_elites_kept);

            // Phase 1: deterministic sequential RNG planning.
            let mut plans = Vec::with_capacity(n_off);
            let mut read_count = vec![0usize; population.len()];
            for _ in 0..n_off {
                if rng.gen::<f64>() < config.p_xo {
                    let p1 = tournament_select_index(
                        &fits,
                        config.tournament_size,
                        config.minimization,
                        &mut rng,
                    );
                    let p2 = tournament_select_index(
                        &fits,
                        config.tournament_size,
                        config.minimization,
                        &mut rng,
                    );
                    let r = create_grow_random_tree_with_options(
                        config.init_depth,
                        &spec,
                        true,
                        grow_opts,
                        &mut rng,
                    );
                    let (r_depth, r_nodes) = r.depth_and_node_count();
                    read_count[p1] += 1;
                    read_count[p2] += 1;
                    plans.push(PlanF32::Crossover {
                        p1,
                        p2,
                        r,
                        r_nodes,
                        r_depth,
                    });
                } else {
                    let p = tournament_select_index(
                        &fits,
                        config.tournament_size,
                        config.minimization,
                        &mut rng,
                    );
                    let ms = sample_uniform(config.ms_lower, config.ms_upper, &mut rng);
                    read_count[p] += 1;
                    match config.mutator {
                        GsgpMutator::StandardTwoTrees | GsgpMutator::ProductTwoTrees => {
                            let r1 = create_grow_random_tree_with_options(
                                config.init_depth,
                                &spec,
                                true,
                                grow_opts,
                                &mut rng,
                            );
                            let r2 = create_grow_random_tree_with_options(
                                config.init_depth,
                                &spec,
                                true,
                                grow_opts,
                                &mut rng,
                            );
                            let (r1_depth, r1_nodes) = r1.depth_and_node_count();
                            let (r2_depth, r2_nodes) = r2.depth_and_node_count();
                            plans.push(PlanF32::MutTwo {
                                p,
                                r1,
                                r1_nodes,
                                r1_depth,
                                r2,
                                r2_nodes,
                                r2_depth,
                                ms,
                                product: matches!(config.mutator, GsgpMutator::ProductTwoTrees),
                            });
                        }
                        GsgpMutator::StandardOneTree | GsgpMutator::ProductOneTree => {
                            let r1 = create_grow_random_tree_with_options(
                                config.init_depth,
                                &spec,
                                true,
                                grow_opts,
                                &mut rng,
                            );
                            let (r1_depth, r1_nodes) = r1.depth_and_node_count();
                            plans.push(PlanF32::MutOne {
                                p,
                                r1,
                                r1_nodes,
                                r1_depth,
                                ms,
                                product: matches!(config.mutator, GsgpMutator::ProductOneTree),
                            });
                        }
                    }
                }
            }

            // Reclaim dead parents (read_count == 0) before Phase 2 buffer allocation.
            for (idx, &rc) in read_count.iter().enumerate() {
                if rc == 0 {
                    let dead = std::mem::replace(
                        &mut population[idx],
                        GsgpIndF32 {
                            structure: None,
                            train_sem: Arc::new(Vec::new()),
                            test_sem: None,
                            nodes: 0,
                            depth: 0,
                            fitness: 0.0,
                            test_fitness: None,
                        },
                    );
                    dead.reclaim_buffers(&mut buf_pool);
                }
            }

            // Materialize ExecPlanF32 with single-consumer in-place handoff.
            let exec_plans: Vec<ExecPlanF32> = plans
                .into_iter()
                .map(|plan| match plan {
                    PlanF32::Crossover {
                        p1,
                        p2,
                        r,
                        r_nodes,
                        r_depth,
                    } => {
                        let (out_tr, mode) = if p1 != p2 && read_count[p1] == 1 {
                            let prev = std::mem::replace(
                                &mut population[p1].train_sem,
                                Arc::new(Vec::new()),
                            );
                            match Arc::try_unwrap(prev) {
                                Ok(b) => (b, 1u8),
                                Err(sh) => {
                                    population[p1].train_sem = sh;
                                    (buf_pool.take_train(), 0u8)
                                }
                            }
                        } else if p1 != p2 && read_count[p2] == 1 {
                            let prev = std::mem::replace(
                                &mut population[p2].train_sem,
                                Arc::new(Vec::new()),
                            );
                            match Arc::try_unwrap(prev) {
                                Ok(b) => (b, 2u8),
                                Err(sh) => {
                                    population[p2].train_sem = sh;
                                    (buf_pool.take_train(), 0u8)
                                }
                            }
                        } else {
                            (buf_pool.take_train(), 0u8)
                        };
                        let out_te = eager_test.then(|| buf_pool.take_test());
                        ExecPlanF32::Crossover {
                            p1,
                            p2,
                            r,
                            r_nodes,
                            r_depth,
                            out_tr,
                            in_place_mode: mode,
                            out_te,
                        }
                    }
                    PlanF32::MutTwo {
                        p,
                        r1,
                        r1_nodes,
                        r1_depth,
                        r2,
                        r2_nodes,
                        r2_depth,
                        ms,
                        product,
                    } => {
                        let (out_tr, in_place) = if read_count[p] == 1 {
                            let prev = std::mem::replace(
                                &mut population[p].train_sem,
                                Arc::new(Vec::new()),
                            );
                            match Arc::try_unwrap(prev) {
                                Ok(b) => (b, true),
                                Err(sh) => {
                                    population[p].train_sem = sh;
                                    (buf_pool.take_train(), false)
                                }
                            }
                        } else {
                            (buf_pool.take_train(), false)
                        };
                        let out_te = eager_test.then(|| buf_pool.take_test());
                        ExecPlanF32::MutTwo {
                            p,
                            r1,
                            r1_nodes,
                            r1_depth,
                            r2,
                            r2_nodes,
                            r2_depth,
                            ms,
                            product,
                            out_tr,
                            in_place,
                            out_te,
                        }
                    }
                    PlanF32::MutOne {
                        p,
                        r1,
                        r1_nodes,
                        r1_depth,
                        ms,
                        product,
                    } => {
                        let (out_tr, in_place) = if read_count[p] == 1 {
                            let prev = std::mem::replace(
                                &mut population[p].train_sem,
                                Arc::new(Vec::new()),
                            );
                            match Arc::try_unwrap(prev) {
                                Ok(b) => (b, true),
                                Err(sh) => {
                                    population[p].train_sem = sh;
                                    (buf_pool.take_train(), false)
                                }
                            }
                        } else {
                            (buf_pool.take_train(), false)
                        };
                        let out_te = eager_test.then(|| buf_pool.take_test());
                        ExecPlanF32::MutOne {
                            p,
                            r1,
                            r1_nodes,
                            r1_depth,
                            ms,
                            product,
                            out_tr,
                            in_place,
                            out_te,
                        }
                    }
                })
                .collect();

            // Phase 2: parallel fused L1-tiled f32 offspring evaluation.
            let parents_ref = population.as_slice();
            let built = scratch_pool.try_map_with_max_len(
                exec_plans,
                pool_ref,
                max_len,
                WorkerScratchF32::new,
                |sc, plan| match plan {
                    ExecPlanF32::Crossover {
                        p1,
                        p2,
                        r,
                        r_nodes,
                        r_depth,
                        mut out_tr,
                        in_place_mode,
                        mut out_te,
                    } => {
                        let par1 = &parents_ref[p1];
                        let par2 = &parents_ref[p2];
                        let p1_opt = (in_place_mode != 1).then_some(par1.train_sem.as_slice());
                        let p2_opt = (in_place_mode != 2).then_some(par2.train_sem.as_slice());
                        let fit = if clamped {
                            eval_gsgp_crossover_f32::<true>(
                                p1_opt,
                                p2_opt,
                                &mut out_tr,
                                &r,
                                &x_train_f32,
                                Some((y_train, &train_metric)),
                                &mut sc.eval,
                            )?
                        } else {
                            eval_gsgp_crossover_f32::<false>(
                                p1_opt,
                                p2_opt,
                                &mut out_tr,
                                &r,
                                &x_train_f32,
                                Some((y_train, &train_metric)),
                                &mut sc.eval,
                            )?
                        };
                        let test_sem = match (
                            eval_xt_f32,
                            par1.test_sem.as_deref(),
                            par2.test_sem.as_deref(),
                            out_te.as_mut(),
                        ) {
                            (Some(xt), Some(t1), Some(t2), Some(buf)) => {
                                if clamped {
                                    eval_gsgp_crossover_f32::<true>(
                                        Some(t1),
                                        Some(t2),
                                        buf,
                                        &r,
                                        xt,
                                        None,
                                        &mut sc.eval,
                                    )?;
                                } else {
                                    eval_gsgp_crossover_f32::<false>(
                                        Some(t1),
                                        Some(t2),
                                        buf,
                                        &r,
                                        xt,
                                        None,
                                        &mut sc.eval,
                                    )?;
                                }
                                out_te.map(Arc::new)
                            }
                            _ => None,
                        };
                        let (nodes, depth) = crossover_size(
                            par1.nodes, par1.depth, par2.nodes, par2.depth, r_nodes, r_depth,
                        );
                        let structure = if reconstruct {
                            Some(Arc::new(GsgpNode::Crossover {
                                parent1: Arc::clone(par1.structure.as_ref().expect("dag")),
                                parent2: Arc::clone(par2.structure.as_ref().expect("dag")),
                                random_tree: r,
                            }))
                        } else {
                            None
                        };
                        Ok(GsgpIndF32 {
                            structure,
                            train_sem: Arc::new(out_tr),
                            test_sem,
                            nodes,
                            depth,
                            fitness: fit,
                            test_fitness: None,
                        })
                    }
                    ExecPlanF32::MutTwo {
                        p,
                        r1,
                        r1_nodes,
                        r1_depth,
                        r2,
                        r2_nodes,
                        r2_depth,
                        ms,
                        product,
                        mut out_tr,
                        in_place,
                        mut out_te,
                    } => {
                        let par = &parents_ref[p];
                        let p_opt = (!in_place).then_some(par.train_sem.as_slice());
                        let ms32 = ms as f32;
                        let fit = match (clamped, product) {
                            (true, true) => eval_gsgp_two_tree_f32::<true, true>(
                                p_opt,
                                &mut out_tr,
                                &r1,
                                &r2,
                                ms32,
                                &x_train_f32,
                                Some((y_train, &train_metric)),
                                &mut sc.eval,
                            )?,
                            (true, false) => eval_gsgp_two_tree_f32::<true, false>(
                                p_opt,
                                &mut out_tr,
                                &r1,
                                &r2,
                                ms32,
                                &x_train_f32,
                                Some((y_train, &train_metric)),
                                &mut sc.eval,
                            )?,
                            (false, true) => eval_gsgp_two_tree_f32::<false, true>(
                                p_opt,
                                &mut out_tr,
                                &r1,
                                &r2,
                                ms32,
                                &x_train_f32,
                                Some((y_train, &train_metric)),
                                &mut sc.eval,
                            )?,
                            (false, false) => eval_gsgp_two_tree_f32::<false, false>(
                                p_opt,
                                &mut out_tr,
                                &r1,
                                &r2,
                                ms32,
                                &x_train_f32,
                                Some((y_train, &train_metric)),
                                &mut sc.eval,
                            )?,
                        };
                        let test_sem = match (eval_xt_f32, par.test_sem.as_deref(), out_te.as_mut())
                        {
                            (Some(xt), Some(pt), Some(buf)) => {
                                match (clamped, product) {
                                    (true, true) => eval_gsgp_two_tree_f32::<true, true>(
                                        Some(pt),
                                        buf,
                                        &r1,
                                        &r2,
                                        ms32,
                                        xt,
                                        None,
                                        &mut sc.eval,
                                    )?,
                                    (true, false) => eval_gsgp_two_tree_f32::<true, false>(
                                        Some(pt),
                                        buf,
                                        &r1,
                                        &r2,
                                        ms32,
                                        xt,
                                        None,
                                        &mut sc.eval,
                                    )?,
                                    (false, true) => eval_gsgp_two_tree_f32::<false, true>(
                                        Some(pt),
                                        buf,
                                        &r1,
                                        &r2,
                                        ms32,
                                        xt,
                                        None,
                                        &mut sc.eval,
                                    )?,
                                    (false, false) => eval_gsgp_two_tree_f32::<false, false>(
                                        Some(pt),
                                        buf,
                                        &r1,
                                        &r2,
                                        ms32,
                                        xt,
                                        None,
                                        &mut sc.eval,
                                    )?,
                                };
                                out_te.map(Arc::new)
                            }
                            _ => None,
                        };
                        let (nodes, depth) = two_tree_mutation_size(
                            par.nodes, par.depth, r1_nodes, r1_depth, r2_nodes, r2_depth, product,
                        );
                        let structure = if reconstruct {
                            Some(Arc::new(GsgpNode::MutationTwoTrees {
                                parent: Arc::clone(par.structure.as_ref().expect("dag")),
                                r1,
                                r2,
                                ms,
                                product,
                            }))
                        } else {
                            None
                        };
                        Ok(GsgpIndF32 {
                            structure,
                            train_sem: Arc::new(out_tr),
                            test_sem,
                            nodes,
                            depth,
                            fitness: fit,
                            test_fitness: None,
                        })
                    }
                    ExecPlanF32::MutOne {
                        p,
                        r1,
                        r1_nodes,
                        r1_depth,
                        ms,
                        product,
                        mut out_tr,
                        in_place,
                        mut out_te,
                    } => {
                        let par = &parents_ref[p];
                        let p_opt = (!in_place).then_some(par.train_sem.as_slice());
                        let ms32 = ms as f32;
                        let fit = match (clamped, product) {
                            (true, true) => eval_gsgp_one_tree_f32::<true, true>(
                                p_opt,
                                &mut out_tr,
                                &r1,
                                ms32,
                                &x_train_f32,
                                Some((y_train, &train_metric)),
                                &mut sc.eval,
                            )?,
                            (true, false) => eval_gsgp_one_tree_f32::<true, false>(
                                p_opt,
                                &mut out_tr,
                                &r1,
                                ms32,
                                &x_train_f32,
                                Some((y_train, &train_metric)),
                                &mut sc.eval,
                            )?,
                            (false, true) => eval_gsgp_one_tree_f32::<false, true>(
                                p_opt,
                                &mut out_tr,
                                &r1,
                                ms32,
                                &x_train_f32,
                                Some((y_train, &train_metric)),
                                &mut sc.eval,
                            )?,
                            (false, false) => eval_gsgp_one_tree_f32::<false, false>(
                                p_opt,
                                &mut out_tr,
                                &r1,
                                ms32,
                                &x_train_f32,
                                Some((y_train, &train_metric)),
                                &mut sc.eval,
                            )?,
                        };
                        let test_sem = match (eval_xt_f32, par.test_sem.as_deref(), out_te.as_mut())
                        {
                            (Some(xt), Some(pt), Some(buf)) => {
                                match (clamped, product) {
                                    (true, true) => eval_gsgp_one_tree_f32::<true, true>(
                                        Some(pt),
                                        buf,
                                        &r1,
                                        ms32,
                                        xt,
                                        None,
                                        &mut sc.eval,
                                    )?,
                                    (true, false) => eval_gsgp_one_tree_f32::<true, false>(
                                        Some(pt),
                                        buf,
                                        &r1,
                                        ms32,
                                        xt,
                                        None,
                                        &mut sc.eval,
                                    )?,
                                    (false, true) => eval_gsgp_one_tree_f32::<false, true>(
                                        Some(pt),
                                        buf,
                                        &r1,
                                        ms32,
                                        xt,
                                        None,
                                        &mut sc.eval,
                                    )?,
                                    (false, false) => eval_gsgp_one_tree_f32::<false, false>(
                                        Some(pt),
                                        buf,
                                        &r1,
                                        ms32,
                                        xt,
                                        None,
                                        &mut sc.eval,
                                    )?,
                                };
                                out_te.map(Arc::new)
                            }
                            _ => None,
                        };
                        let (nodes, depth) = one_tree_mutation_size(
                            par.nodes, par.depth, r1_nodes, r1_depth, product,
                        );
                        let structure = if reconstruct {
                            Some(Arc::new(GsgpNode::MutationOneTree {
                                parent: Arc::clone(par.structure.as_ref().expect("dag")),
                                r1,
                                ms,
                                product,
                            }))
                        } else {
                            None
                        };
                        Ok(GsgpIndF32 {
                            structure,
                            train_sem: Arc::new(out_tr),
                            test_sem,
                            nodes,
                            depth,
                            fitness: fit,
                            test_fitness: None,
                        })
                    }
                },
            )?;

            let mut next_pop = Vec::with_capacity(config.pop_size);
            next_pop.extend(elites_to_keep);
            next_pop.extend(built);
            for old in population {
                old.reclaim_buffers(&mut buf_pool);
            }
            population = next_pop;
            fits.clear();
            fits.extend(population.iter().map(|i| i.fitness));
            let gen_elapsed = gen_start.elapsed().as_secs_f64();

            let (next_elites, next_best) =
                get_best_indices(&fits, effective_n_elites, config.minimization);
            elite_indices = next_elites;
            best_idx = next_best;
            elite_tree = population[best_idx].to_gsgp_tree(n_features, clamped, false);
            let should_stop = if let (Some((xv, yv)), Some(vm)) = (val_pair, val_metric.as_ref()) {
                let preds = elite_tree.predict_with_pool(xv, &mut val_scratch, pool_ref)?;
                let vf = vm.evaluate(yv, &preds);
                let (is_new, stop) = es_state.record_generation(generation, vf);
                if is_new {
                    if needs_per_gen_test {
                        eval_elite_test(
                            &mut population[best_idx],
                            &mut elite_tree,
                            &mut test_scratch,
                            &mut last_test_preds,
                        )?;
                    }
                    best_val_elite = Some(elite_tree.clone());
                }
                stop
            } else {
                if needs_per_gen_test {
                    eval_elite_test(
                        &mut population[best_idx],
                        &mut elite_tree,
                        &mut test_scratch,
                        &mut last_test_preds,
                    )?;
                }
                es_state.record_generation(generation, fits[best_idx]).1
            };

            let pop_nodes = population
                .iter()
                .fold(0usize, |a, i| a.saturating_add(i.nodes));
            let rep_elite = best_val_elite.as_ref().unwrap_or(&elite_tree);
            if log_path.is_some() || config.verbose {
                let rep_cfg = ReportConfig {
                    log_path,
                    log_level: config.log_level,
                    verbose: config.verbose,
                    seed: config.seed,
                    run_info: &run_info,
                };
                report_generation(
                    &rep_cfg,
                    log_writer.as_mut(),
                    GenerationReport {
                        generation,
                        timing: gen_elapsed,
                        elite_fit: rep_elite.fitness.unwrap_or(f64::NAN),
                        elite_test_fit: rep_elite.test_fitness,
                        elite_nodes: rep_elite.nodes,
                        pop_nodes,
                    },
                    &fits,
                    |_| {
                        let vecs: Vec<Vec<f64>> = population
                            .iter()
                            .map(|i| i.train_sem.iter().map(|&v| v as f64).collect())
                            .collect();
                        let slices: Vec<&[f64]> = vecs.iter().map(Vec::as_slice).collect();
                        gsgp_pop_div_from_vectors_clamped_with_pool(
                            &slices, CLAMP_MIN, CLAMP_MAX, pool_ref,
                        )
                    },
                    || population.iter().map(|i| i.nodes).collect(),
                )?;
            }
            let stats_g = collect_stats.then(|| {
                let s = GenerationStats {
                    generation,
                    nominal_slots: n_off,
                    generated_candidates: n_off,
                    evaluations: n_off,
                    sample_cases: n_off.saturating_mul(n_train),
                    cache_hits: 0,
                    duplicate_candidates: 0,
                    copies: n_elites_kept,
                    retries: 0,
                    fallbacks: 0,
                    unique_graph_nodes: if reconstruct {
                        rep_elite.dag_node_count()
                    } else {
                        0
                    },
                    expanded_nodes: rep_elite.nodes,
                    pop_nodes,
                    cache_entries: 0,
                    cache_bytes: 0,
                    cache_saturated: false,
                    elapsed_secs: gen_elapsed,
                };
                run_stats.generations.push(s.clone());
                s
            });
            flow = observer(
                GsgpGenerationSnapshot {
                    generation,
                    elite: rep_elite,
                    elite_test_fitness: rep_elite.test_fitness,
                    elite_test_predictions: (collect_test_preds && !last_test_preds.is_empty())
                        .then_some(last_test_preds.as_slice()),
                    pop_nodes,
                    pop_size: population.len(),
                    elapsed_secs: gen_elapsed,
                },
                stats_g.as_ref().unwrap_or(&empty_stats),
            );
            if should_stop || flow.is_break() {
                break;
            }
        }
    }

    let mut final_elite = match best_val_elite {
        Some(e) => e,
        None => population[best_idx].to_gsgp_tree(n_features, clamped, true),
    };
    if !needs_per_gen_test && test_pair.is_some() {
        if let (Some((xt, yt)), Some(tm)) = (test_pair, test_metric.as_ref()) {
            if reconstruct {
                let preds = final_elite.predict_with_pool(xt, &mut test_scratch, pool_ref)?;
                final_elite.test_fitness = Some(tm.evaluate(yt, &preds));
            } else if let Some(ref te) = final_elite.test_semantics {
                final_elite.test_fitness = Some(tm.evaluate(yt, te));
            }
        }
    }

    if let Some(mut writer) = log_writer {
        writer.flush()?;
    }
    write_settings_if_logged(
        config.log_path.as_deref(),
        config.log_level,
        &run_info.run_id,
        &settings_summary(config, effective_n_elites, test_pair.is_some()),
    )?;
    es_state.apply_to_run_stats(&mut run_stats);
    Ok((final_elite, run_stats))
}
