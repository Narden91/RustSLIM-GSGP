//! Mixed-precision `f32` SLIM-GSGP backend (`Precision::F32`).
//!
//! Stores per-block and aggregated semantic vectors in `Vec<f32>` (cutting semantic RSS and memory
//! bandwidth in half), executes all six SLIM variants in single-pass 8-wide AVX2+FMA L1-tiled
//! loops, accumulates fitness and step fitting in `f64`, guards fast deflation against relative
//! cancellation (`|p - r| >= 0.01 * max(|p|, |r|)` and `MAX_DEFLATES_F32 = 8`) with automatic
//! exact left-fold refold, and preserves bit-exact `n_jobs = 1` vs `n_jobs = k` determinism.

use super::block::{dispatch_avx2, predict_blocks_tiled, SlimBlock};
use super::config::SlimStepStrategy;
use super::engine::{
    block_with_ms, BuiltSlot, ExecPlan, Gen0Item, PopState, SlimBackend, SlimInd, SlimIndMeta,
    SlimRunContext,
};
use super::individual::{
    clone_without, compute_individual_depth, compute_individual_nodes,
    predicted_depth_with_collection, predicted_depth_with_replaced_collection, SlimIndividual,
};
use crate::algorithms::common::BufferPool;
use crate::diversity::gsgp_pop_div_from_vectors_clamped_with_pool;
use crate::fitness::PreparedMetric;
use crate::selection::compare_best_first;
use crate::tree::f32_eval::{
    clamp_f32, eval_expr_into_and_score_f32, eval_expr_into_f32, eval_slice_f32_scalar,
    score_f32_slice, sigmoid_slice_f32_scalar, AlignedTileF32, EvalScratchF32, MatrixF32, OpF32,
    SliceF32, TiledFitnessAccF32, TILE_F32,
};
#[cfg(target_arch = "x86_64")]
use crate::tree::f32_eval::{eval_slice_f32_avx2, sigmoid_slice_f32_avx2};
use crate::tree::{EvalScratch, ExprKey, ExprNode};
use crate::types::{Matrix, Result, SlimError, SlimOperator, SlimVersion, CLAMP_MAX, CLAMP_MIN};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::sync::Arc;

const FAST_DEFLATE_MIN_SIZE_F32: usize = 5;
const MAX_DEFLATES_F32: u8 = 8;
const REL_CANCEL_GUARD_F32: f32 = 0.01_f32;
const MUL_DIV_GUARD_F32: f32 = 0.01_f32;
const MIN_DELTA_NORM_SQ_F64: f64 = 1e-24;

fn f32_arcs_to_f64(sems: &[Arc<Vec<f32>>]) -> Vec<Arc<Vec<f64>>> {
    sems.iter()
        .map(|s| Arc::new(s.iter().map(|&v| v as f64).collect()))
        .collect()
}

fn push_arc_cloned<T>(base: &[Arc<T>], item: T) -> Vec<Arc<T>> {
    let mut next = Vec::with_capacity(base.len() + 1);
    next.extend(base.iter().cloned());
    next.push(Arc::new(item));
    next
}

#[derive(Clone)]
pub(super) struct SlimIndF32 {
    version: SlimVersion,
    blocks: Option<Vec<Arc<SlimBlock>>>,
    size: usize,
    nodes_collection: Vec<usize>,
    nodes_count: usize,
    depth_collection: Vec<usize>,
    depth: usize,
    train_sems: Vec<Arc<Vec<f32>>>,
    train_agg: Arc<Vec<f32>>,
    test_sems: Option<Vec<Arc<Vec<f32>>>>,
    fitness: f64,
    test_fitness: Option<f64>,
    deflates: u8,
}

impl SlimInd for SlimIndF32 {
    type Scalar = f32;

    fn empty_placeholder(version: SlimVersion) -> Self {
        Self::from_parts(
            version,
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Arc::new(Vec::new()),
            None,
            0.0,
            0,
        )
    }

    #[inline]
    fn meta(&self) -> SlimIndMeta {
        SlimIndMeta {
            size: self.size,
            depth: self.depth,
            nodes_count: self.nodes_count,
            fitness: Some(self.fitness),
            test_fitness: self.test_fitness,
        }
    }

    #[inline]
    fn set_test_fitness(&mut self, tf: Option<f64>) {
        self.test_fitness = tf;
    }

    #[inline]
    fn predicted_depth_with(&self, block: &SlimBlock) -> usize {
        predicted_depth_with_collection(&self.depth_collection, block)
    }

    fn take_unique_train_agg(&mut self) -> Option<Vec<f32>> {
        let prev = std::mem::replace(&mut self.train_agg, Arc::new(Vec::new()));
        match Arc::try_unwrap(prev) {
            Ok(buf) => Some(buf),
            Err(shared) => {
                self.train_agg = shared;
                None
            }
        }
    }

    fn reclaim_buffers(self, pool: &mut BufferPool<f32>) {
        if let Ok(b) = Arc::try_unwrap(self.train_agg) {
            pool.reclaim_train(b);
        }
        for s in self.train_sems {
            if let Ok(b) = Arc::try_unwrap(s) {
                pool.reclaim_train(b);
            }
        }
        if let Some(tes) = self.test_sems {
            for s in tes {
                if let Ok(b) = Arc::try_unwrap(s) {
                    pool.reclaim_test(b);
                }
            }
        }
    }

    fn clone_as_offspring(&self, _reconstruct: bool) -> Self {
        self.clone()
    }

    fn to_slim_individual(&self, n_features: usize, copy_sems: bool) -> SlimIndividual {
        let train_semantics = if copy_sems {
            f32_arcs_to_f64(&self.train_sems)
        } else {
            Vec::new()
        };
        let train_agg = (copy_sems && !self.train_agg.is_empty())
            .then(|| Arc::new(self.train_agg.iter().map(|&v| v as f64).collect()));
        let test_semantics = copy_sems
            .then(|| self.test_sems.as_deref().map(f32_arcs_to_f64))
            .flatten();
        let mut ind = SlimIndividual::from_parts(
            self.version,
            self.blocks.clone(),
            self.nodes_collection.clone(),
            self.depth_collection.clone(),
            train_semantics,
            train_agg,
            test_semantics,
        );
        ind.n_features = Some(n_features);
        ind.fitness = Some(self.fitness);
        ind.test_fitness = self.test_fitness;
        ind
    }
}

impl SlimIndF32 {
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        version: SlimVersion,
        blocks: Option<Vec<Arc<SlimBlock>>>,
        nodes_collection: Vec<usize>,
        depth_collection: Vec<usize>,
        train_sems: Vec<Arc<Vec<f32>>>,
        train_agg: Arc<Vec<f32>>,
        test_sems: Option<Vec<Arc<Vec<f32>>>>,
        fitness: f64,
        deflates: u8,
    ) -> Self {
        Self {
            version,
            blocks,
            size: nodes_collection.len(),
            nodes_count: compute_individual_nodes(&nodes_collection),
            nodes_collection,
            depth: compute_individual_depth(&depth_collection),
            depth_collection,
            train_sems,
            train_agg,
            test_sems,
            fitness,
            test_fitness: None,
            deflates,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn with_appended_block(
        &self,
        block: SlimBlock,
        agg_buf: Vec<f32>,
        train_sems: Vec<Arc<Vec<f32>>>,
        test_sems: Option<Vec<Arc<Vec<f32>>>>,
        fitness: f64,
        reconstruct: bool,
    ) -> Self {
        let (bd, bn) = block.depth_and_node_count();
        let mut nc = Vec::with_capacity(self.nodes_collection.len() + 1);
        nc.extend_from_slice(&self.nodes_collection);
        nc.push(bn);
        let mut dc = Vec::with_capacity(self.depth_collection.len() + 1);
        dc.extend_from_slice(&self.depth_collection);
        dc.push(bd);
        let blocks = reconstruct
            .then(|| self.blocks.as_deref().map(|bs| push_arc_cloned(bs, block)))
            .flatten();
        Self::from_parts(
            self.version,
            blocks,
            nc,
            dc,
            train_sems,
            Arc::new(agg_buf),
            test_sems,
            fitness,
            self.deflates,
        )
    }

    fn with_deflated(
        &self,
        remove_idx: usize,
        train_sems: Vec<Arc<Vec<f32>>>,
        train_agg: Arc<Vec<f32>>,
        fitness: f64,
        deflates: u8,
    ) -> Self {
        Self::from_parts(
            self.version,
            self.blocks
                .as_deref()
                .map(|bs| clone_without(bs, remove_idx)),
            clone_without(&self.nodes_collection, remove_idx),
            clone_without(&self.depth_collection, remove_idx),
            train_sems,
            train_agg,
            self.test_sems
                .as_deref()
                .map(|ts| clone_without(ts, remove_idx)),
            fitness,
            deflates,
        )
    }
}

#[derive(Default)]
pub(super) struct SlimWorkerScratchF32 {
    eval: EvalScratchF32,
}

// ---------------------------------------------------------------------------
// Fused L1-tiled f32 SLIM delta block evaluation & inflation kernels
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CompiledDeltaF32 {
    c1: SliceF32,
    c2: Option<(SliceF32, bool)>,
    ms: f32,
    operator: SlimOperator,
    sigmoid: bool,
}

#[inline]
fn finish_tiled_or_score_f32(
    acc: Option<&TiledFitnessAccF32>,
    n: usize,
    agg: &[f32],
    y: &[f64],
    metric: &PreparedMetric<'_>,
    f64_buf: &mut Vec<f64>,
) -> f64 {
    acc.and_then(|a| a.finish_fast(n))
        .unwrap_or_else(|| score_f32_slice(agg, y, metric, true, f64_buf))
}

macro_rules! eval_block_delta_tile_body {
    ($delta:expr, $ops:expr, $x:expr, $start:expr, $len:expr, $stack:expr,
     eval: $eval:ident, sig: $sig:ident,
     two_diff: |$a:ident, $b:ident| $two_diff:expr,
     one_sig: |$s:ident| $one_sig:expr,
     one_abs: |$r:ident| $one_abs:expr) => {{
        let CompiledDeltaF32 {
            c1,
            c2,
            ms,
            operator,
            sigmoid,
        } = $delta;
        let is_mul = operator == SlimOperator::Mul;
        if let Some((c2_sl, same)) = c2 {
            let _ = $eval(c1, $ops, $x, $start, $len, $stack, false);
            if !matches!(c1, SliceF32::Const(_)) {
                $sig(&mut $stack[0].0[..$len]);
            }
            if same {
                for v in &mut $stack[0].0[..$len] {
                    let sc = ms * if v.is_finite() { 0.0_f32 } else { f32::NAN };
                    *v = if is_mul { 1.0_f32 + sc } else { sc };
                }
            } else {
                let (s0, rest) = $stack.split_at_mut(1);
                let _ = $eval(c2_sl, $ops, $x, $start, $len, rest, false);
                if !matches!(c2_sl, SliceF32::Const(_)) {
                    $sig(&mut rest[0].0[..$len]);
                }
                let $a = &mut s0[0].0[..$len];
                let $b = &rest[0].0[..$len];
                $two_diff;
            }
        } else {
            let _ = $eval(c1, $ops, $x, $start, $len, $stack, false);
            if sigmoid {
                if !matches!(c1, SliceF32::Const(_)) {
                    $sig(&mut $stack[0].0[..$len]);
                }
                let $s = &mut $stack[0].0[..$len];
                $one_sig;
            } else {
                let $r = &mut $stack[0].0[..$len];
                $one_abs;
            }
        }
        &$stack[0].0[..$len]
    }};
}

#[inline]
fn eval_block_delta_tile_scalar<'a>(
    delta: CompiledDeltaF32,
    ops: &[OpF32],
    x: &MatrixF32,
    start: usize,
    len: usize,
    stack: &'a mut [AlignedTileF32],
) -> &'a [f32] {
    let ms = delta.ms;
    let is_mul = delta.operator == SlimOperator::Mul;
    eval_block_delta_tile_body!(
        delta, ops, x, start, len, stack,
        eval: eval_slice_f32_scalar,
        sig: sigmoid_slice_f32_scalar,
        two_diff: |a, b| {
            for (av, &bv) in a.iter_mut().zip(b) {
                let sc = ms * (*av - bv);
                *av = if is_mul { 1.0_f32 + sc } else { sc };
            }
        },
        one_sig: |s| {
            for v in s {
                let sc = ms * (2.0_f32 * *v - 1.0_f32);
                *v = if is_mul { 1.0_f32 + sc } else { sc };
            }
        },
        one_abs: |r| {
            for v in r {
                let sc = ms * (1.0_f32 - 2.0_f32 / (1.0_f32 + v.abs()));
                *v = if is_mul { 1.0_f32 + sc } else { sc };
            }
        }
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_block_delta_tile_avx2<'a>(
    delta: CompiledDeltaF32,
    ops: &[OpF32],
    x: &MatrixF32,
    start: usize,
    len: usize,
    stack: &'a mut [AlignedTileF32],
) -> &'a [f32] {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_andnot_ps, _mm256_div_ps, _mm256_loadu_ps, _mm256_mul_ps,
        _mm256_set1_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };
    let ms = delta.ms;
    let is_mul = delta.operator == SlimOperator::Mul;
    let vms = _mm256_set1_ps(ms);
    let vone = _mm256_set1_ps(1.0_f32);
    let vtwo = _mm256_set1_ps(2.0_f32);
    eval_block_delta_tile_body!(
        delta, ops, x, start, len, stack,
        eval: eval_slice_f32_avx2,
        sig: sigmoid_slice_f32_avx2,
        two_diff: |a, b| {
            let (p1, p2) = (a.as_mut_ptr(), b.as_ptr());
            let mut i = 0usize;
            while i + 8 <= len {
                let mut d = _mm256_mul_ps(
                    vms,
                    _mm256_sub_ps(_mm256_loadu_ps(p1.add(i)), _mm256_loadu_ps(p2.add(i))),
                );
                if is_mul {
                    d = _mm256_add_ps(vone, d);
                }
                _mm256_storeu_ps(p1.add(i), d);
                i += 8;
            }
            while i < len {
                let sc = ms * (*p1.add(i) - *p2.add(i));
                *p1.add(i) = if is_mul { 1.0_f32 + sc } else { sc };
                i += 1;
            }
        },
        one_sig: |s| {
            // Derived after sigmoid_slice_f32_avx2 so Stacked/Tree Borrows provenance stays valid.
            let p1 = s.as_mut_ptr();
            let mut i = 0usize;
            while i + 8 <= len {
                let v = _mm256_loadu_ps(p1.add(i));
                let mut d = _mm256_mul_ps(vms, _mm256_sub_ps(_mm256_mul_ps(vtwo, v), vone));
                if is_mul {
                    d = _mm256_add_ps(vone, d);
                }
                _mm256_storeu_ps(p1.add(i), d);
                i += 8;
            }
            while i < len {
                let sc = ms * (2.0_f32 * *p1.add(i) - 1.0_f32);
                *p1.add(i) = if is_mul { 1.0_f32 + sc } else { sc };
                i += 1;
            }
        },
        one_abs: |r| {
            let p1 = r.as_mut_ptr();
            let sign = _mm256_set1_ps(-0.0_f32);
            let mut i = 0usize;
            while i + 8 <= len {
                let av = _mm256_andnot_ps(sign, _mm256_loadu_ps(p1.add(i)));
                let raw = _mm256_sub_ps(vone, _mm256_div_ps(vtwo, _mm256_add_ps(vone, av)));
                let mut d = _mm256_mul_ps(vms, raw);
                if is_mul {
                    d = _mm256_add_ps(vone, d);
                }
                _mm256_storeu_ps(p1.add(i), d);
                i += 8;
            }
            while i < len {
                let sc = ms * (1.0_f32 - 2.0_f32 / (1.0_f32 + (*p1.add(i)).abs()));
                *p1.add(i) = if is_mul { 1.0_f32 + sc } else { sc };
                i += 1;
            }
        }
    )
}

fn compile_delta_block(
    block: &SlimBlock,
    n_cols: usize,
    sc: &mut EvalScratchF32,
) -> Result<CompiledDeltaF32> {
    sc.clear_ops();
    match block {
        SlimBlock::TwoTreeDelta {
            tree1,
            tree2,
            ms,
            operator,
        } => {
            let c1 = sc.compile_append(tree1, n_cols, true)?;
            let same = ExprKey::from_ref(tree1) == ExprKey::from_ref(tree2);
            let c2 = if same {
                c1
            } else {
                sc.compile_append(tree2, n_cols, true)?
            };
            sc.ensure_stack(c1.stack_slots().max(c2.stack_slots() + 1).max(2));
            Ok(CompiledDeltaF32 {
                c1,
                c2: Some((c2, same)),
                ms: *ms as f32,
                operator: *operator,
                sigmoid: true,
            })
        }
        SlimBlock::OneTreeDelta {
            tree,
            ms,
            operator,
            sigmoid,
        } => {
            let c1 = sc.compile_append(tree, n_cols, *sigmoid)?;
            sc.ensure_stack(c1.stack_slots().max(1));
            Ok(CompiledDeltaF32 {
                c1,
                c2: None,
                ms: *ms as f32,
                operator: *operator,
                sigmoid: *sigmoid,
            })
        }
        SlimBlock::Base(e) => {
            let c1 = sc.compile_append(e, n_cols, false)?;
            sc.ensure_stack(c1.stack_slots().max(1));
            Ok(CompiledDeltaF32 {
                c1,
                c2: None,
                ms: 1.0_f32,
                operator: SlimOperator::Sum,
                sigmoid: false,
            })
        }
    }
}

fn eval_delta_block_into_f32(
    block: &SlimBlock,
    x: &MatrixF32,
    sc: &mut EvalScratchF32,
    out: &mut Vec<f32>,
) -> Result<()> {
    let n = x.n_rows();
    let delta = compile_delta_block(block, x.n_cols(), sc)?;
    let (ops, stack) = sc.ops_and_stack();
    out.clear();
    out.reserve(n);
    dispatch_avx2!(
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        avx2: unsafe { eval_delta_block_only_avx2(delta, ops, x, stack, out) },
        scalar: {
            let mut start = 0usize;
            while start < n {
                let len = (n - start).min(TILE_F32);
                out.extend_from_slice(eval_block_delta_tile_scalar(delta, ops, x, start, len, stack));
                start += len;
            }
        },
    );
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_delta_block_only_avx2(
    delta: CompiledDeltaF32,
    ops: &[OpF32],
    x: &MatrixF32,
    stack: &mut [AlignedTileF32],
    out: &mut Vec<f32>,
) {
    let n = x.n_rows();
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        out.extend_from_slice(eval_block_delta_tile_avx2(delta, ops, x, start, len, stack));
        start += len;
    }
}

macro_rules! inflate_f32_loop {
    ($compiled:expr, $ops:expr, $x:expr, $y:expr, $parent_agg_opt:expr, $out_agg:expr,
     $out_block:expr, $acc:expr, $stack:expr,
     tile_eval: $tile_eval:ident,
     combine: |$par:ident, $dptr:ident, $dst:ident, $len:ident| $combine:expr,
     push_acc: |$a:ident, $yt:ident, $written:ident| $push_acc:expr) => {{
        let n = $x.n_rows();
        let dp = $out_agg.as_mut_ptr();
        let pp = match $parent_agg_opt {
            Some(p) => p.as_ptr(),
            None => dp as *const f32,
        };
        let mut start = 0usize;
        while start < n {
            let $len = (n - start).min(TILE_F32);
            let delta = $tile_eval($compiled, $ops, $x, start, $len, $stack);
            if let Some(ref mut b) = $out_block {
                b.extend_from_slice(delta);
            }
            let ($dptr, $dst, $par) = (delta.as_ptr(), dp.add(start), pp.add(start));
            $combine;
            if let Some(ref mut $a) = $acc {
                let $yt = &$y[start..start + $len];
                let $written = std::slice::from_raw_parts($dst, $len);
                $push_acc;
            }
            start += $len;
        }
        if $parent_agg_opt.is_some() {
            $out_agg.set_len(n);
        }
    }};
}

#[allow(clippy::too_many_arguments)]
fn eval_block_and_inflate_f32(
    block: &SlimBlock,
    parent_agg_opt: Option<&[f32]>,
    out_agg: &mut Vec<f32>,
    mut out_block: Option<&mut Vec<f32>>,
    x: &MatrixF32,
    y: &[f64],
    metric: &PreparedMetric<'_>,
    sc: &mut EvalScratchF32,
) -> Result<f64> {
    let n = x.n_rows();
    assert_eq!(y.len(), n);
    if let Some(p) = parent_agg_opt {
        assert_eq!(p.len(), n);
        out_agg.clear();
        out_agg.reserve(n);
    } else {
        assert_eq!(out_agg.len(), n);
    }
    if let Some(ref mut b) = out_block {
        b.clear();
        b.reserve(n);
    }
    let compiled = compile_delta_block(block, x.n_cols(), sc)?;
    let mut acc = metric
        .supports_tiled_eval()
        .then(|| TiledFitnessAccF32::new(metric));
    let (ops, stack) = sc.ops_and_stack();

    dispatch_avx2!(
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA; all buffer lengths/capacities >= n.
        avx2: unsafe {
            eval_block_and_inflate_f32_avx2(
                compiled,
                ops,
                x,
                y,
                parent_agg_opt,
                out_agg,
                out_block.as_deref_mut(),
                acc.as_mut(),
                stack,
            );
        },
        scalar: {
            let is_mul = compiled.operator == SlimOperator::Mul;
            // SAFETY: Buffers have capacity >= n; `pp` derives from `dp` when in-place.
            unsafe {
                inflate_f32_loop!(
                    compiled, ops, x, y, parent_agg_opt, out_agg, out_block, acc, stack,
                    tile_eval: eval_block_delta_tile_scalar,
                    combine: |par, dptr, dst, len| {
                        for i in 0..len {
                            let (pv, dv) = (*par.add(i), *dptr.add(i));
                            dst.add(i).write(if is_mul { pv * dv } else { pv + dv });
                        }
                    },
                    push_acc: |a, yt, written| a.push_tile_scalar::<true>(yt, written)
                );
            }
        },
    );

    Ok(finish_tiled_or_score_f32(
        acc.as_ref(),
        n,
        out_agg,
        y,
        metric,
        &mut sc.f64_buf,
    ))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_block_and_inflate_f32_avx2(
    compiled: CompiledDeltaF32,
    ops: &[OpF32],
    x: &MatrixF32,
    y: &[f64],
    parent_agg_opt: Option<&[f32]>,
    out_agg: &mut Vec<f32>,
    mut out_block: Option<&mut Vec<f32>>,
    mut acc: Option<&mut TiledFitnessAccF32>,
    stack: &mut [AlignedTileF32],
) {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_storeu_ps};
    let is_mul = compiled.operator == SlimOperator::Mul;
    inflate_f32_loop!(
        compiled, ops, x, y, parent_agg_opt, out_agg, out_block, acc, stack,
        tile_eval: eval_block_delta_tile_avx2,
        combine: |par, dptr, dst, len| {
            let mut i = 0usize;
            while i + 8 <= len {
                let (vp, vd) = (_mm256_loadu_ps(par.add(i)), _mm256_loadu_ps(dptr.add(i)));
                let vout = if is_mul { _mm256_mul_ps(vp, vd) } else { _mm256_add_ps(vp, vd) };
                _mm256_storeu_ps(dst.add(i), vout);
                i += 8;
            }
            while i < len {
                let (pv, dv) = (*par.add(i), *dptr.add(i));
                dst.add(i).write(if is_mul { pv * dv } else { pv + dv });
                i += 1;
            }
        },
        push_acc: |a, yt, written| a.push_tile_avx2::<true>(yt, written)
    );
}

#[allow(clippy::too_many_arguments)]
fn eval_deflate_cand_f32(
    par: &SlimIndF32,
    rem: usize,
    buf: &mut Vec<f32>,
    in_place: bool,
    operator: SlimOperator,
    y_train: &[f64],
    train_metric: &PreparedMetric<'_>,
    f64_buf: &mut Vec<f64>,
) -> (f64, u8) {
    if par.size == 2 {
        let keep = usize::from(rem == 0);
        (
            score_f32_slice(&par.train_sems[keep], y_train, train_metric, true, f64_buf),
            0,
        )
    } else {
        let p_opt = (!in_place).then_some(par.train_agg.as_slice());
        deflate_f32(
            &par.train_sems,
            rem,
            p_opt,
            operator,
            par.deflates,
            buf,
            y_train,
            train_metric,
            f64_buf,
        )
    }
}

/// Deflates block `remove_idx` with relative cancellation guard and automatic exact left-fold refold.
#[allow(clippy::too_many_arguments)]
fn deflate_f32(
    parent_sems: &[Arc<Vec<f32>>],
    remove_idx: usize,
    parent_agg_opt: Option<&[f32]>,
    operator: SlimOperator,
    deflates: u8,
    out_agg: &mut Vec<f32>,
    y: &[f64],
    metric: &PreparedMetric<'_>,
    f64_buf: &mut Vec<f64>,
) -> (f64, u8) {
    let n = y.len();
    assert!(!parent_sems.is_empty() && remove_idx < parent_sems.len());
    for sem in parent_sems {
        assert_eq!(sem.len(), n);
    }
    if let Some(p) = parent_agg_opt {
        assert_eq!(p.len(), n);
    } else {
        assert_eq!(out_agg.len(), n);
    }
    let is_mul = operator == SlimOperator::Mul;

    if parent_sems.len() >= FAST_DEFLATE_MIN_SIZE_F32 && deflates < MAX_DEFLATES_F32 {
        let rem = parent_sems[remove_idx].as_slice();
        let in_place = parent_agg_opt.is_none();
        if !in_place {
            out_agg.clear();
            out_agg.reserve(n);
        }
        let dp = out_agg.as_mut_ptr();
        let pp = match parent_agg_opt {
            Some(p) => p.as_ptr(),
            None => dp as *const f32,
        };
        let mut acc = metric
            .supports_tiled_eval()
            .then(|| TiledFitnessAccF32::new(metric));
        let mut ok = true;
        let mut start = 0usize;
        while start < n {
            let len = (n - start).min(TILE_F32);
            // SAFETY: Buffers have capacity >= n; `pp` derives from `dp` when in-place.
            unsafe {
                let (dst, par) = (dp.add(start), pp.add(start));
                for i in 0..len {
                    let (p, r) = (*par.add(i), rem[start + i]);
                    let val = if is_mul {
                        if !p.is_finite() || !r.is_finite() || r.abs() < MUL_DIV_GUARD_F32 {
                            ok = false;
                            break;
                        }
                        let q = p / r;
                        if !q.is_finite() {
                            ok = false;
                            break;
                        }
                        q
                    } else {
                        let d = p - r;
                        let m = p.abs().max(r.abs());
                        if !d.is_finite() || (m > 0.0_f32 && d.abs() < REL_CANCEL_GUARD_F32 * m) {
                            ok = false;
                            break;
                        }
                        d
                    };
                    dst.add(i).write(val);
                }
                if !ok {
                    break;
                }
                if let Some(ref mut a) = acc {
                    a.push_tile::<true>(
                        &y[start..start + len],
                        std::slice::from_raw_parts(dst, len),
                    );
                }
            }
            start += len;
        }
        if ok {
            if !in_place {
                // SAFETY: All `n` elements were written above.
                unsafe {
                    out_agg.set_len(n);
                }
            }
            let score = finish_tiled_or_score_f32(acc.as_ref(), n, out_agg, y, metric, f64_buf);
            return (score, deflates.saturating_add(1));
        }
    }

    // Exact left-fold refold over remaining blocks in L1 tiles.
    out_agg.clear();
    out_agg.reserve(n);
    let mut acc = metric
        .supports_tiled_eval()
        .then(|| TiledFitnessAccF32::new(metric));
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        out_agg.extend_from_slice(&parent_sems[0][start..start + len]);
        let dst = &mut out_agg[start..start + len];
        for (b_idx, sem) in parent_sems.iter().enumerate().skip(1) {
            if b_idx == remove_idx {
                continue;
            }
            let s = &sem[start..start + len];
            if is_mul {
                for (dv, &sv) in dst.iter_mut().zip(s) {
                    *dv *= sv;
                }
            } else {
                for (dv, &sv) in dst.iter_mut().zip(s) {
                    *dv += sv;
                }
            }
        }
        if let Some(ref mut a) = acc {
            a.push_tile::<true>(&y[start..start + len], dst);
        }
        start += len;
    }
    let score = finish_tiled_or_score_f32(acc.as_ref(), n, out_agg, y, metric, f64_buf);
    (score, 0)
}

/// Fits bounded optimal step `a*` in `f64` from `(y_train, parent_agg: &[f32], h: &[f32])`.
fn fit_bounded_step_f32(
    y: &[f64],
    parent_agg: &[f32],
    h: &[f32],
    ms_lower: f64,
    ms_upper: f64,
) -> Option<f64> {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for ((&yi, &ai), &hi) in y.iter().zip(parent_agg.iter()).zip(h.iter()) {
        let ri = yi - (clamp_f32(ai) as f64);
        let hf = hi as f64;
        if !ri.is_finite() || !hf.is_finite() {
            return None;
        }
        num += ri * hf;
        den += hf * hf;
    }
    if !num.is_finite() || !den.is_finite() || den <= MIN_DELTA_NORM_SQ_F64 {
        return None;
    }
    let a_star = (num / den).clamp(ms_lower, ms_upper);
    (a_star.is_finite() && a_star != 0.0).then_some(a_star)
}

#[allow(clippy::too_many_arguments)]
fn combine_scaled_sum_f32(
    parent_agg: &[f32],
    h: &mut [f32],
    a_star: f32,
    scale_h_in_place: bool,
    out_agg: &mut Vec<f32>,
    y: &[f64],
    metric: &PreparedMetric<'_>,
    f64_buf: &mut Vec<f64>,
) -> f64 {
    out_agg.clear();
    out_agg.reserve(parent_agg.len());
    for (&p, hv) in parent_agg.iter().zip(h.iter_mut()) {
        let scaled = a_star * *hv;
        if scale_h_in_place {
            *hv = scaled;
        }
        out_agg.push(p + scaled);
    }
    score_f32_slice(out_agg, y, metric, true, f64_buf)
}

struct ReplaceOutcomeF32 {
    child: Option<SlimIndF32>,
    evals: usize,
    recycled: [Option<Vec<f32>>; 2],
}

#[allow(clippy::too_many_arguments)]
fn try_replace_f32(
    parent: &SlimIndF32,
    unit_block: &SlimBlock,
    mut h: Vec<f32>,
    mut agg_buf: Vec<f32>,
    cands: ([usize; 2], usize),
    y: &[f64],
    metric: &PreparedMetric<'_>,
    ms_bounds: (f64, f64),
    max_depth: Option<usize>,
    reconstruct: bool,
    eager_xt: Option<&MatrixF32>,
    sc: &mut EvalScratchF32,
) -> Result<ReplaceOutcomeF32> {
    let (cand_ids, n_cands) = cands;
    let mut best: Option<(usize, f64, f64)> = None;
    let mut base_wo = Vec::with_capacity(y.len());
    for &idx in &cand_ids[..n_cands] {
        if idx == 0 || idx >= parent.size || idx >= parent.train_sems.len() {
            continue;
        }
        if max_depth.is_some_and(|md| {
            predicted_depth_with_replaced_collection(&parent.depth_collection, idx, unit_block) > md
        }) {
            continue;
        }
        base_wo.clear();
        base_wo.extend(
            parent
                .train_agg
                .iter()
                .zip(parent.train_sems[idx].iter())
                .map(|(&p, &g)| p - g),
        );
        if let Some(a_j) = fit_bounded_step_f32(y, &base_wo, &h, ms_bounds.0, ms_bounds.1) {
            let cand_fit = combine_scaled_sum_f32(
                &base_wo,
                &mut h,
                a_j as f32,
                false,
                &mut agg_buf,
                y,
                metric,
                &mut sc.f64_buf,
            );
            if cand_fit.is_finite()
                && best.map_or(true, |(_, _, bf)| {
                    compare_best_first(cand_fit, bf, true) == Ordering::Less
                })
            {
                best = Some((idx, a_j, cand_fit));
            }
        }
    }
    let Some((rep_idx, a_star, best_fit)) = best else {
        return Ok(ReplaceOutcomeF32 {
            child: None,
            evals: 0,
            recycled: [Some(h), Some(agg_buf)],
        });
    };
    if compare_best_first(best_fit, parent.fitness, true) != Ordering::Less {
        return Ok(ReplaceOutcomeF32 {
            child: None,
            evals: n_cands,
            recycled: [Some(h), Some(agg_buf)],
        });
    }
    let rep_block = block_with_ms(unit_block, a_star);
    let a32 = a_star as f32;
    for v in &mut h {
        *v *= a32;
    }
    // Exact refold with replaced block so deflate drift stays zero.
    let mut new_sems = parent.train_sems.clone();
    new_sems[rep_idx] = Arc::new(h);
    agg_buf.clear();
    agg_buf.extend_from_slice(&new_sems[0]);
    for sem in new_sems.iter().skip(1) {
        for (d, &s) in agg_buf.iter_mut().zip(sem.iter()) {
            *d += s;
        }
    }
    let fit = score_f32_slice(&agg_buf, y, metric, true, &mut sc.f64_buf);
    if !fit.is_finite() || compare_best_first(fit, parent.fitness, true) != Ordering::Less {
        return Ok(ReplaceOutcomeF32 {
            child: None,
            evals: n_cands,
            recycled: [None, Some(agg_buf)],
        });
    }
    let (bd, bn) = rep_block.depth_and_node_count();
    let mut nc = parent.nodes_collection.clone();
    nc[rep_idx] = bn;
    let mut dc = parent.depth_collection.clone();
    dc[rep_idx] = bd;
    if max_depth.is_some_and(|md| compute_individual_depth(&dc) > md) {
        return Ok(ReplaceOutcomeF32 {
            child: None,
            evals: n_cands,
            recycled: [None, Some(agg_buf)],
        });
    }
    let blocks = reconstruct
        .then(|| {
            parent.blocks.as_ref().map(|bs| {
                let mut nb = bs.clone();
                nb[rep_idx] = Arc::new(rep_block.clone());
                nb
            })
        })
        .flatten();
    let test_sems = match (parent.test_sems.as_ref(), eager_xt) {
        (Some(pts), Some(xt)) => {
            let mut tb = Vec::with_capacity(xt.n_rows());
            eval_delta_block_into_f32(&rep_block, xt, sc, &mut tb)?;
            let mut nt = pts.clone();
            nt[rep_idx] = Arc::new(tb);
            Some(nt)
        }
        _ => None,
    };
    let child = SlimIndF32::from_parts(
        parent.version,
        blocks,
        nc,
        dc,
        new_sems,
        Arc::new(agg_buf),
        test_sems,
        fit,
        0,
    );
    Ok(ReplaceOutcomeF32 {
        child: Some(child),
        evals: n_cands,
        recycled: [None, None],
    })
}

fn fold_f32_test_sems_clamped(ts: &[Arc<Vec<f32>>], operator: SlimOperator) -> Vec<f64> {
    let mut acc_te: Vec<f64> = ts[0].iter().map(|&v| v as f64).collect();
    for block_s in ts.iter().skip(1) {
        if operator == SlimOperator::Mul {
            for (d, &s) in acc_te.iter_mut().zip(block_s.iter()) {
                *d *= s as f64;
            }
        } else {
            for (d, &s) in acc_te.iter_mut().zip(block_s.iter()) {
                *d += s as f64;
            }
        }
    }
    for v in &mut acc_te {
        *v = v.clamp(CLAMP_MIN, CLAMP_MAX);
    }
    acc_te
}

pub(super) struct F32Phase2 {
    x_train_f32: MatrixF32,
    eager_x_test_f32: Option<MatrixF32>,
    omit_block_sems: bool,
}

pub(super) struct F32SlimBackend {
    phase2: F32Phase2,
    test_scratch: EvalScratch,
    val_scratch: EvalScratch,
    elite_test_preds: Vec<f64>,
}

impl SlimBackend for F32SlimBackend {
    type Scalar = f32;
    type Individual = SlimIndF32;
    type WorkerScratch = SlimWorkerScratchF32;
    type PlanCache = ();
    type TreeSrc = ();
    type Phase2Data = F32Phase2;
    type SharedRun = ();

    const DRAW_SINGLE_NON_BASE_RNG: bool = true;

    fn new(ctx: &SlimRunContext<'_>) -> Self {
        let config = ctx.config;
        Self {
            phase2: F32Phase2 {
                x_train_f32: MatrixF32::from_f64(ctx.x_train),
                eager_x_test_f32: ctx.eager_x_test.map(MatrixF32::from_f64),
                omit_block_sems: config.p_inflate == 1.0
                    && config.step_strategy != SlimStepStrategy::FittedWithReplacement
                    && !config.informed_deflate
                    && config.copy_parent,
            },
            test_scratch: EvalScratch::new(),
            val_scratch: EvalScratch::new(),
            elite_test_preds: Vec::new(),
        }
    }

    fn buf_pool_limits(
        &self,
        _ctx: &SlimRunContext<'_>,
        n_off_max: usize,
        n_test: usize,
    ) -> (usize, usize) {
        (
            n_off_max.saturating_mul(2).saturating_add(16),
            if n_test > 0 {
                n_off_max.saturating_add(16)
            } else {
                0
            },
        )
    }

    #[inline]
    fn phase2_data(&self) -> &F32Phase2 {
        &self.phase2
    }

    #[inline]
    fn omit_block_train_semantics(&self) -> bool {
        self.phase2.omit_block_sems
    }

    #[inline]
    fn wants_inflate_test_buf(&self) -> bool {
        self.phase2.eager_x_test_f32.is_some()
    }

    fn eval_gen0_expr(
        data: &F32Phase2,
        ctx: &SlimRunContext<'_>,
        sc: &mut SlimWorkerScratchF32,
        expr: &ExprNode,
    ) -> Result<Gen0Item<f32>> {
        let mut tr = Vec::with_capacity(ctx.x_train.n_rows());
        let fitness = eval_expr_into_and_score_f32(
            expr,
            &data.x_train_f32,
            ctx.y_train,
            &ctx.train_metric,
            true,
            &mut sc.eval,
            &mut tr,
        )?;
        let test_sem = match data.eager_x_test_f32.as_ref() {
            Some(xt) => {
                let mut v = Vec::with_capacity(xt.n_rows());
                eval_expr_into_f32(expr, xt, false, &mut sc.eval, &mut v)?;
                Some(Arc::new(v))
            }
            None => None,
        };
        let (depth, nodes) = expr.depth_and_node_count();
        Ok(Gen0Item {
            train_agg: Arc::new(tr),
            test_sem,
            fitness,
            nodes,
            depth,
        })
    }

    fn build_gen0_ind(
        &self,
        ctx: &SlimRunContext<'_>,
        expr: ExprNode,
        item: &Gen0Item<f32>,
    ) -> SlimIndF32 {
        let train_sems = if self.phase2.omit_block_sems {
            Vec::new()
        } else {
            vec![Arc::clone(&item.train_agg)]
        };
        SlimIndF32::from_parts(
            ctx.config.slim_version,
            ctx.config
                .reconstruct
                .then(|| vec![Arc::new(SlimBlock::Base(expr))]),
            vec![item.nodes],
            vec![item.depth],
            train_sems,
            Arc::clone(&item.train_agg),
            item.test_sem.as_ref().map(|t| vec![Arc::clone(t)]),
            item.fitness,
            0,
        )
    }

    fn exec_plan(
        data: &F32Phase2,
        ctx: &SlimRunContext<'_>,
        parents: &[SlimIndF32],
        _shared_sems: &[Vec<f32>],
        sc: &mut SlimWorkerScratchF32,
        slot_idx: usize,
        plan: ExecPlan<f32, ()>,
    ) -> Result<BuiltSlot<SlimIndF32, f32>> {
        let cfg = ctx.config;
        let operator = cfg.slim_version.operator();
        let reconstruct = cfg.reconstruct;
        let y_train = ctx.y_train;
        let train_metric = &ctx.train_metric;

        match plan {
            ExecPlan::Copy(p_idx) => Ok(BuiltSlot::plain(
                slot_idx,
                parents[p_idx].clone(),
                [None, None],
            )),
            ExecPlan::Deflate {
                p_idx,
                remove_idx,
                mut agg_buf,
                in_place_agg,
            } => {
                let par = &parents[p_idx];
                let (fit, deflates) = eval_deflate_cand_f32(
                    par,
                    remove_idx,
                    &mut agg_buf,
                    in_place_agg,
                    operator,
                    y_train,
                    train_metric,
                    &mut sc.eval.f64_buf,
                );
                let sems = clone_without(&par.train_sems, remove_idx);
                let agg = if sems.len() == 1 {
                    Arc::clone(&sems[0])
                } else {
                    Arc::new(agg_buf)
                };
                Ok(BuiltSlot {
                    slot_idx,
                    child: par.with_deflated(remove_idx, sems, agg, fit, deflates),
                    extra_evals: 1,
                    extra_copies: 0,
                    extra_fallbacks: 0,
                    recycled: [None, None],
                })
            }
            ExecPlan::InformedDeflate {
                p_idx,
                cands,
                n_cands,
                mut buf0,
                mut buf1,
                in_place_single,
            } => {
                let par = &parents[p_idx];
                let (chosen_idx, chosen_buf, recycled, fit, deflates) = if n_cands == 1 {
                    let (f, d) = eval_deflate_cand_f32(
                        par,
                        cands[0],
                        &mut buf0,
                        in_place_single,
                        operator,
                        y_train,
                        train_metric,
                        &mut sc.eval.f64_buf,
                    );
                    (cands[0], buf0, None, f, d)
                } else {
                    let (f0, d0) = eval_deflate_cand_f32(
                        par,
                        cands[0],
                        &mut buf0,
                        false,
                        operator,
                        y_train,
                        train_metric,
                        &mut sc.eval.f64_buf,
                    );
                    let (f1, d1) = eval_deflate_cand_f32(
                        par,
                        cands[1],
                        &mut buf1,
                        false,
                        operator,
                        y_train,
                        train_metric,
                        &mut sc.eval.f64_buf,
                    );
                    if compare_best_first(f1, f0, cfg.minimization) == Ordering::Less {
                        (cands[1], buf1, Some(buf0), f1, d1)
                    } else {
                        (cands[0], buf0, Some(buf1), f0, d0)
                    }
                };
                let sems = clone_without(&par.train_sems, chosen_idx);
                let (agg, extra_rec) = if sems.len() == 1 {
                    (Arc::clone(&sems[0]), Some(chosen_buf))
                } else {
                    (Arc::new(chosen_buf), None)
                };
                Ok(BuiltSlot {
                    slot_idx,
                    child: par.with_deflated(chosen_idx, sems, agg, fit, deflates),
                    extra_evals: n_cands,
                    extra_copies: 0,
                    extra_fallbacks: 0,
                    recycled: [recycled, extra_rec],
                })
            }
            ExecPlan::Inflate {
                p_idx,
                block,
                mut agg_buf,
                in_place_agg,
                mut block_buf,
                test_buf,
                ..
            } => {
                let par = &parents[p_idx];
                let p_opt = (!in_place_agg).then_some(par.train_agg.as_slice());
                let fit = eval_block_and_inflate_f32(
                    &block,
                    p_opt,
                    &mut agg_buf,
                    block_buf.as_mut(),
                    &data.x_train_f32,
                    y_train,
                    train_metric,
                    &mut sc.eval,
                )?;
                let test_sems = match (
                    par.test_sems.as_deref(),
                    data.eager_x_test_f32.as_ref(),
                    test_buf,
                ) {
                    (Some(pts), Some(xt), Some(mut tb)) => {
                        eval_delta_block_into_f32(&block, xt, &mut sc.eval, &mut tb)?;
                        Some(push_arc_cloned(pts, tb))
                    }
                    _ => None,
                };
                let train_sems = match block_buf {
                    Some(b) => push_arc_cloned(&par.train_sems, b),
                    None => Vec::new(),
                };
                Ok(BuiltSlot {
                    slot_idx,
                    child: par.with_appended_block(
                        block,
                        agg_buf,
                        train_sems,
                        test_sems,
                        fit,
                        reconstruct,
                    ),
                    extra_evals: 1,
                    extra_copies: 0,
                    extra_fallbacks: 0,
                    recycled: [None, None],
                })
            }
            ExecPlan::FittedStep {
                p_idx,
                unit_block,
                try_inflate,
                replace_cands,
                mut h_buf,
                mut agg_buf,
                ..
            } => {
                let par = &parents[p_idx];
                eval_delta_block_into_f32(
                    &unit_block,
                    &data.x_train_f32,
                    &mut sc.eval,
                    &mut h_buf,
                )?;
                let mut evals = 0usize;
                if try_inflate {
                    if let Some(a_star) = fit_bounded_step_f32(
                        y_train,
                        &par.train_agg,
                        &h_buf,
                        cfg.ms_lower,
                        cfg.ms_upper,
                    ) {
                        let scale_now = replace_cands.is_none() && !data.omit_block_sems;
                        let score = combine_scaled_sum_f32(
                            &par.train_agg,
                            &mut h_buf,
                            a_star as f32,
                            scale_now,
                            &mut agg_buf,
                            y_train,
                            train_metric,
                            &mut sc.eval.f64_buf,
                        );
                        evals += 1;
                        if score.is_finite()
                            && compare_best_first(score, par.fitness, true) == Ordering::Less
                        {
                            let fitted_block = block_with_ms(&unit_block, a_star);
                            let (train_sems, rec_h) = if data.omit_block_sems {
                                (Vec::new(), Some(h_buf))
                            } else {
                                if !scale_now {
                                    let a32 = a_star as f32;
                                    for v in &mut h_buf {
                                        *v *= a32;
                                    }
                                }
                                (push_arc_cloned(&par.train_sems, h_buf), None)
                            };
                            let test_sems =
                                match (par.test_sems.as_deref(), data.eager_x_test_f32.as_ref()) {
                                    (Some(pts), Some(xt)) => {
                                        let mut tb = Vec::with_capacity(xt.n_rows());
                                        eval_delta_block_into_f32(
                                            &fitted_block,
                                            xt,
                                            &mut sc.eval,
                                            &mut tb,
                                        )?;
                                        Some(push_arc_cloned(pts, tb))
                                    }
                                    _ => None,
                                };
                            return Ok(BuiltSlot {
                                slot_idx,
                                child: par.with_appended_block(
                                    fitted_block,
                                    agg_buf,
                                    train_sems,
                                    test_sems,
                                    score,
                                    reconstruct,
                                ),
                                extra_evals: evals,
                                extra_copies: 0,
                                extra_fallbacks: 0,
                                recycled: [rec_h, None],
                            });
                        }
                    }
                }
                let (child, total_evals, is_fallback, recycled) = if let Some(rc) = replace_cands {
                    let rep = try_replace_f32(
                        par,
                        &unit_block,
                        h_buf,
                        agg_buf,
                        rc,
                        y_train,
                        train_metric,
                        (cfg.ms_lower, cfg.ms_upper),
                        cfg.max_depth,
                        reconstruct,
                        data.eager_x_test_f32.as_ref(),
                        &mut sc.eval,
                    )?;
                    let tot = evals + rep.evals;
                    match rep.child {
                        Some(c) => (c, tot, false, rep.recycled),
                        None => (par.clone(), tot, true, rep.recycled),
                    }
                } else {
                    (par.clone(), evals, true, [Some(h_buf), Some(agg_buf)])
                };
                Ok(BuiltSlot {
                    slot_idx,
                    child,
                    extra_evals: total_evals,
                    extra_copies: usize::from(is_fallback),
                    extra_fallbacks: usize::from(is_fallback),
                    recycled,
                })
            }
        }
    }

    fn pop_semantic_diversity(pop: &PopState<SlimIndF32>, pool: Option<&rayon::ThreadPool>) -> f64 {
        let vecs: Vec<Vec<f64>> = pop
            .individuals
            .iter()
            .map(|i| i.train_agg.iter().map(|&v| v as f64).collect())
            .collect();
        let slices: Vec<&[f64]> = vecs.iter().map(Vec::as_slice).collect();
        gsgp_pop_div_from_vectors_clamped_with_pool(&slices, CLAMP_MIN, CLAMP_MAX, pool)
    }

    fn eval_validation(
        &mut self,
        ctx: &SlimRunContext<'_>,
        pop: &PopState<SlimIndF32>,
        best_idx: usize,
        x_val: &Matrix,
        y_val: &[f64],
        val_metric: &PreparedMetric<'_>,
    ) -> Result<f64> {
        let ind = &pop.individuals[best_idx];
        let blocks = ind
            .blocks
            .as_deref()
            .ok_or(SlimError::PredictionUnavailable(
                "reconstruct was set to false; predict() is unavailable",
            ))?;
        if blocks.is_empty() {
            return Err(SlimError::InvalidInput(
                "cannot predict with an empty SLIM individual".into(),
            ));
        }
        let preds = predict_blocks_tiled(
            blocks,
            ind.version.operator(),
            x_val,
            &mut self.val_scratch,
            ctx.pool,
        )?;
        Ok(val_metric.evaluate(y_val, &preds))
    }

    fn eval_elite_test_on_pop(
        &mut self,
        ctx: &SlimRunContext<'_>,
        pop: &mut PopState<SlimIndF32>,
        best_idx: usize,
        xt: &Matrix,
        yt: &[f64],
        tm: &PreparedMetric<'_>,
    ) -> Result<(Option<f64>, bool)> {
        let ind = &mut pop.individuals[best_idx];
        let operator = ind.version.operator();
        let preds = if ctx.config.reconstruct {
            let Some(blocks) = ind.blocks.as_deref().filter(|b| !b.is_empty()) else {
                return Ok((ind.test_fitness, false));
            };
            predict_blocks_tiled(blocks, operator, xt, &mut self.test_scratch, ctx.pool)?
        } else if let Some(ref ts) = ind.test_sems {
            fold_f32_test_sems_clamped(ts, operator)
        } else {
            return Ok((ind.test_fitness, false));
        };
        let tf = tm.evaluate(yt, &preds);
        ind.test_fitness = Some(tf);
        if ctx.record_test {
            self.elite_test_preds = preds;
        }
        Ok((
            Some(tf),
            ctx.record_test && !self.elite_test_preds.is_empty(),
        ))
    }

    #[inline]
    fn elite_test_preds(&self) -> &[f64] {
        &self.elite_test_preds
    }

    fn snapshot_elite<'p>(
        ctx: &SlimRunContext<'_>,
        pop: &'p PopState<SlimIndF32>,
        _elites: &'p [SlimIndF32],
        best_idx: usize,
        test_fit: Option<f64>,
    ) -> Cow<'p, SlimIndividual> {
        let mut ind = pop.individuals[best_idx].to_slim_individual(ctx.x_train.n_cols(), false);
        ind.test_fitness = test_fit;
        Cow::Owned(ind)
    }

    fn finalize_elite_test(
        &mut self,
        ctx: &SlimRunContext<'_>,
        elite: &mut SlimIndividual,
    ) -> Result<()> {
        if ctx.needs_per_gen_test {
            return Ok(());
        }
        if let (Some((xt, yt)), Some(tm)) = (ctx.test_pair, ctx.test_metric.as_ref()) {
            if ctx.config.reconstruct {
                let preds = elite.predict_with_pool(xt, &mut self.test_scratch, ctx.pool)?;
                elite.test_fitness = Some(tm.evaluate(yt, &preds));
            } else {
                elite.evaluate_test_fitness(yt, tm);
            }
        }
        Ok(())
    }
}
