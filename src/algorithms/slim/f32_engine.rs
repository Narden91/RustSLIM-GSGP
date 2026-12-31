//! Mixed-precision `f32` SLIM-GSGP engine (`Precision::F32`).
//!
//! Stores per-block and aggregated semantic vectors in `Vec<f32>` (cutting semantic RSS and memory
//! bandwidth in half), executes all six SLIM variants in single-pass 8-wide AVX2+FMA L1-tiled
//! loops, accumulates fitness and step fitting in `f64`, guards fast deflation against relative
//! cancellation (`|p - r| >= 0.01 * max(|p|, |r|)` and `MAX_DEFLATES_F32 = 8`) with automatic
//! exact left-fold refold, and preserves bit-exact `n_jobs = 1` vs `n_jobs = k` determinism.

use super::block::SlimBlock;
use super::config::{SlimConfig, SlimStepStrategy};
use super::engine::SlimGenerationSnapshot;
use super::individual::{compute_individual_depth, compute_individual_nodes, SlimIndividual};
use crate::algorithms::common::{
    active_log_path, effective_elites, report_generation, resolve_test_pair,
    write_settings_if_logged, BufferPool, EarlyStoppingState, FxHasher, GenerationReport,
    GenerationStats, ReportConfig, RunStats, ScratchPool, LARGE_N_FINE_GRAIN_ROWS,
};
use crate::diversity::gsgp_pop_div_from_vectors_clamped_with_pool;
use crate::fitness::PreparedMetric;
use crate::logger::{GenerationLogWriter, RunInfo};
use crate::selection::{compare_best_first, get_best_indices, tournament_select_index};
use crate::tree::f32_eval::{
    clamp_f32, eval_expr_into_and_score_f32, eval_slice_f32_scalar, score_f32_slice,
    sigmoid_slice_f32_scalar, EvalScratchF32, MatrixF32, SliceF32, TiledFitnessAccF32, TILE_F32,
};
#[cfg(target_arch = "x86_64")]
use crate::tree::f32_eval::{eval_slice_f32_avx2, has_avx2_fma, sigmoid_slice_f32_avx2};
use crate::tree::{
    create_grow_random_tree_with_options, initialize_trees_with_options, EvalScratch, ExprKey,
    ExprNode, TreeGrowOptions, TreeSpec,
};
use crate::types::{Matrix, Result, SlimOperator, SlimVersion, CLAMP_MAX, CLAMP_MIN};
use crate::utils::{cached_thread_pool, new_run_id, sample_uniform};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Instant;

type FxBuildHasher = BuildHasherDefault<FxHasher>;

const FAST_DEFLATE_MIN_SIZE_F32: usize = 5;
const MAX_DEFLATES_F32: u8 = 8;
const REL_CANCEL_GUARD_F32: f32 = 0.01_f32;
const MUL_DIV_GUARD_F32: f32 = 0.01_f32;
const MIN_DELTA_NORM_SQ_F64: f64 = 1e-24;

#[derive(Clone)]
struct SlimIndF32 {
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

impl SlimIndF32 {
    fn empty_placeholder(version: SlimVersion) -> Self {
        Self {
            version,
            blocks: None,
            size: 0,
            nodes_collection: Vec::new(),
            nodes_count: 0,
            depth_collection: Vec::new(),
            depth: 0,
            train_sems: Vec::new(),
            train_agg: Arc::new(Vec::new()),
            test_sems: None,
            fitness: 0.0,
            test_fitness: None,
            deflates: 0,
        }
    }

    fn predicted_depth_with(&self, block: &SlimBlock) -> usize {
        let mut dc = Vec::with_capacity(self.depth_collection.len() + 1);
        dc.extend_from_slice(&self.depth_collection);
        dc.push(block.depth());
        compute_individual_depth(&dc)
    }

    fn predicted_depth_with_replaced(&self, idx: usize, block: &SlimBlock) -> usize {
        let mut dc = self.depth_collection.clone();
        dc[idx] = block.depth();
        compute_individual_depth(&dc)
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

    fn to_slim_individual(&self, n_features: usize, copy_sems: bool) -> SlimIndividual {
        let train_semantics = if copy_sems {
            self.train_sems
                .iter()
                .map(|s| Arc::new(s.iter().map(|&v| v as f64).collect()))
                .collect()
        } else {
            Vec::new()
        };
        let train_agg = if copy_sems && !self.train_agg.is_empty() {
            Some(Arc::new(self.train_agg.iter().map(|&v| v as f64).collect()))
        } else {
            None
        };
        let test_semantics = if copy_sems {
            self.test_sems.as_ref().map(|ts| {
                ts.iter()
                    .map(|s| Arc::new(s.iter().map(|&v| v as f64).collect()))
                    .collect()
            })
        } else {
            None
        };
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

struct SlimWorkerScratchF32 {
    eval: EvalScratchF32,
}

impl SlimWorkerScratchF32 {
    fn new() -> Self {
        Self {
            eval: EvalScratchF32::new(),
        }
    }
}

fn clone_without<T: Clone>(slice: &[T], remove_idx: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(slice.len() - 1);
    out.extend_from_slice(&slice[..remove_idx]);
    out.extend_from_slice(&slice[remove_idx + 1..]);
    out
}

fn sample_delta_block<R: Rng>(
    version: SlimVersion,
    ms: f64,
    init_depth: usize,
    spec: &TreeSpec<'_>,
    grow_opts: TreeGrowOptions,
    rng: &mut R,
) -> SlimBlock {
    let operator = version.operator();
    if version.two_trees() {
        let tree1 = create_grow_random_tree_with_options(init_depth, spec, true, grow_opts, rng);
        let tree2 = create_grow_random_tree_with_options(init_depth, spec, true, grow_opts, rng);
        SlimBlock::TwoTreeDelta {
            tree1,
            tree2,
            ms,
            operator,
        }
    } else {
        let tree = create_grow_random_tree_with_options(init_depth, spec, true, grow_opts, rng);
        SlimBlock::OneTreeDelta {
            tree,
            ms,
            operator,
            sigmoid: version.uses_sigmoid(),
        }
    }
}

fn block_with_ms(block: &SlimBlock, ms: f64) -> SlimBlock {
    match block {
        SlimBlock::Base(e) => SlimBlock::Base(e.clone()),
        SlimBlock::TwoTreeDelta {
            tree1,
            tree2,
            operator,
            ..
        } => SlimBlock::TwoTreeDelta {
            tree1: tree1.clone(),
            tree2: tree2.clone(),
            ms,
            operator: *operator,
        },
        SlimBlock::OneTreeDelta {
            tree,
            operator,
            sigmoid,
            ..
        } => SlimBlock::OneTreeDelta {
            tree: tree.clone(),
            ms,
            operator: *operator,
            sigmoid: *sigmoid,
        },
    }
}

fn draw_distinct_non_base_candidates<R: Rng>(size: usize, rng: &mut R) -> ([usize; 2], usize) {
    let non_base = size.saturating_sub(1);
    if non_base == 0 {
        return ([0, 0], 0);
    }
    let first = rng.gen_range(1..size);
    if non_base == 1 {
        return ([first, 0], 1);
    }
    let raw_second = rng.gen_range(1..size - 1);
    let second = if raw_second >= first {
        raw_second + 1
    } else {
        raw_second
    };
    ([first, second], 2)
}

// ---------------------------------------------------------------------------
// Fused L1-tiled f32 SLIM delta block evaluation & inflation kernels
// ---------------------------------------------------------------------------

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_block_delta_tile_scalar<'a>(
    c1: SliceF32,
    c2: Option<(SliceF32, bool)>,
    ms: f32,
    operator: SlimOperator,
    sigmoid: bool,
    ops: &[crate::tree::f32_eval::OpF32],
    x: &MatrixF32,
    start: usize,
    len: usize,
    stack: &'a mut [crate::tree::f32_eval::AlignedTileF32],
) -> &'a [f32] {
    if let Some((c2_sl, same)) = c2 {
        {
            let _ = eval_slice_f32_scalar(c1, ops, x, start, len, stack, false);
            if !matches!(c1, SliceF32::Const(_)) {
                sigmoid_slice_f32_scalar(&mut stack[0].0[..len]);
            }
        }
        if same {
            for v in &mut stack[0].0[..len] {
                let diff = if v.is_finite() { 0.0_f32 } else { f32::NAN };
                let sc = ms * diff;
                *v = if operator == SlimOperator::Mul {
                    1.0_f32 + sc
                } else {
                    sc
                };
            }
        } else {
            let (s0, rest) = stack.split_at_mut(1);
            {
                let _ = eval_slice_f32_scalar(c2_sl, ops, x, start, len, rest, false);
                if !matches!(c2_sl, SliceF32::Const(_)) {
                    sigmoid_slice_f32_scalar(&mut rest[0].0[..len]);
                }
            }
            let a = &mut s0[0].0[..len];
            let b = &rest[0].0[..len];
            if operator == SlimOperator::Mul {
                for (av, &bv) in a.iter_mut().zip(b) {
                    *av = 1.0_f32 + ms * (*av - bv);
                }
            } else {
                for (av, &bv) in a.iter_mut().zip(b) {
                    *av = ms * (*av - bv);
                }
            }
        }
    } else {
        let _ = eval_slice_f32_scalar(c1, ops, x, start, len, stack, false);
        if sigmoid {
            if !matches!(c1, SliceF32::Const(_)) {
                sigmoid_slice_f32_scalar(&mut stack[0].0[..len]);
            }
            for v in &mut stack[0].0[..len] {
                let sc = ms * (2.0_f32 * *v - 1.0_f32);
                *v = if operator == SlimOperator::Mul {
                    1.0_f32 + sc
                } else {
                    sc
                };
            }
        } else {
            for v in &mut stack[0].0[..len] {
                let sc = ms * (1.0_f32 - 2.0_f32 / (1.0_f32 + v.abs()));
                *v = if operator == SlimOperator::Mul {
                    1.0_f32 + sc
                } else {
                    sc
                };
            }
        }
    }
    &stack[0].0[..len]
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_block_delta_tile_avx2<'a>(
    c1: SliceF32,
    c2: Option<(SliceF32, bool)>,
    ms: f32,
    operator: SlimOperator,
    sigmoid: bool,
    ops: &[crate::tree::f32_eval::OpF32],
    x: &MatrixF32,
    start: usize,
    len: usize,
    stack: &'a mut [crate::tree::f32_eval::AlignedTileF32],
) -> &'a [f32] {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_andnot_ps, _mm256_div_ps, _mm256_loadu_ps, _mm256_mul_ps,
        _mm256_set1_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };
    let vms = _mm256_set1_ps(ms);
    let vone = _mm256_set1_ps(1.0_f32);
    let vtwo = _mm256_set1_ps(2.0_f32);
    let is_mul = operator == SlimOperator::Mul;

    if let Some((c2_sl, same)) = c2 {
        {
            let _ = eval_slice_f32_avx2(c1, ops, x, start, len, stack, false);
            if !matches!(c1, SliceF32::Const(_)) {
                sigmoid_slice_f32_avx2(&mut stack[0].0[..len]);
            }
        }
        if same {
            for v in &mut stack[0].0[..len] {
                let diff = if v.is_finite() { 0.0_f32 } else { f32::NAN };
                let sc = ms * diff;
                *v = if is_mul { 1.0_f32 + sc } else { sc };
            }
        } else {
            let (s0, rest) = stack.split_at_mut(1);
            {
                let _ = eval_slice_f32_avx2(c2_sl, ops, x, start, len, rest, false);
                if !matches!(c2_sl, SliceF32::Const(_)) {
                    sigmoid_slice_f32_avx2(&mut rest[0].0[..len]);
                }
            }
            let p1 = s0[0].0.as_mut_ptr();
            let p2 = rest[0].0.as_ptr();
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
        }
    } else {
        let _ = eval_slice_f32_avx2(c1, ops, x, start, len, stack, false);
        let p1 = stack[0].0.as_mut_ptr();
        if sigmoid {
            if !matches!(c1, SliceF32::Const(_)) {
                sigmoid_slice_f32_avx2(&mut stack[0].0[..len]);
            }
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
        } else {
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
    }
    &stack[0].0[..len]
}

type CompiledDeltaF32 = (SliceF32, Option<(SliceF32, bool)>, f32, SlimOperator, bool);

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
            Ok((c1, Some((c2, same)), *ms as f32, *operator, true))
        }
        SlimBlock::OneTreeDelta {
            tree,
            ms,
            operator,
            sigmoid,
        } => {
            let c1 = sc.compile_append(tree, n_cols, *sigmoid)?;
            sc.ensure_stack(c1.stack_slots().max(1));
            Ok((c1, None, *ms as f32, *operator, *sigmoid))
        }
        SlimBlock::Base(e) => {
            let c1 = sc.compile_append(e, n_cols, false)?;
            sc.ensure_stack(c1.stack_slots().max(1));
            Ok((c1, None, 1.0_f32, SlimOperator::Sum, false))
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
    let (c1, c2, ms, operator, sigmoid) = compile_delta_block(block, x.n_cols(), sc)?;
    let (ops, stack) = sc.ops_and_stack();
    out.clear();
    out.reserve(n);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            eval_delta_block_only_avx2(c1, c2, ms, operator, sigmoid, ops, x, stack, out);
        }
        return Ok(());
    }
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        let d =
            eval_block_delta_tile_scalar(c1, c2, ms, operator, sigmoid, ops, x, start, len, stack);
        out.extend_from_slice(d);
        start += len;
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_delta_block_only_avx2(
    c1: SliceF32,
    c2: Option<(SliceF32, bool)>,
    ms: f32,
    operator: SlimOperator,
    sigmoid: bool,
    ops: &[crate::tree::f32_eval::OpF32],
    x: &MatrixF32,
    stack: &mut [crate::tree::f32_eval::AlignedTileF32],
    out: &mut Vec<f32>,
) {
    let n = x.n_rows();
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        let d =
            eval_block_delta_tile_avx2(c1, c2, ms, operator, sigmoid, ops, x, start, len, stack);
        out.extend_from_slice(d);
        start += len;
    }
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
    assert_eq!(y.len(), n, "eval_block_and_inflate_f32: y len mismatch");
    if let Some(p) = parent_agg_opt {
        assert_eq!(
            p.len(),
            n,
            "eval_block_and_inflate_f32: parent_agg len mismatch"
        );
    } else {
        assert_eq!(
            out_agg.len(),
            n,
            "eval_block_and_inflate_f32: in-place out_agg len mismatch"
        );
    }
    let (c1, c2, ms, operator, sigmoid) = compile_delta_block(block, x.n_cols(), sc)?;
    if parent_agg_opt.is_some() {
        out_agg.clear();
        out_agg.reserve(n);
    }
    if let Some(ref mut b) = out_block {
        b.clear();
        b.reserve(n);
    }

    let tiled_ok = metric.supports_tiled_eval();
    let mut acc = tiled_ok.then(|| TiledFitnessAccF32::new(metric));
    let (ops, stack) = sc.ops_and_stack();

    #[cfg(target_arch = "x86_64")]
    let used_avx2 = if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            eval_block_and_inflate_f32_avx2(
                c1,
                c2,
                ms,
                operator,
                sigmoid,
                ops,
                x,
                y,
                parent_agg_opt,
                out_agg,
                out_block.as_deref_mut(),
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
        let is_mul = operator == SlimOperator::Mul;
        let dp = out_agg.as_mut_ptr();
        let pp = match parent_agg_opt {
            Some(p) => p.as_ptr(),
            None => dp as *const f32,
        };
        let mut start = 0usize;
        while start < n {
            let len = (n - start).min(TILE_F32);
            let delta = eval_block_delta_tile_scalar(
                c1, c2, ms, operator, sigmoid, ops, x, start, len, stack,
            );
            if let Some(ref mut b) = out_block {
                b.extend_from_slice(delta);
            }
            // SAFETY: Buffers have capacity >= n.
            unsafe {
                let dst = dp.add(start);
                let par = pp.add(start);
                for (i, &dv) in delta.iter().enumerate() {
                    let pv = *par.add(i);
                    dst.add(i).write(if is_mul { pv * dv } else { pv + dv });
                }
                if let Some(ref mut a) = acc {
                    let written = std::slice::from_raw_parts(dst, len);
                    a.push_tile_scalar::<true>(&y[start..start + len], written);
                }
            }
            start += len;
        }
        if parent_agg_opt.is_some() {
            // SAFETY: All `n` elements were written above.
            unsafe {
                out_agg.set_len(n);
            }
        }
    }

    if let Some(score) = acc.as_ref().and_then(|a| a.finish_fast(n)) {
        return Ok(score);
    }
    Ok(score_f32_slice(out_agg, y, metric, true, &mut sc.f64_buf))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_block_and_inflate_f32_avx2(
    c1: SliceF32,
    c2: Option<(SliceF32, bool)>,
    ms: f32,
    operator: SlimOperator,
    sigmoid: bool,
    ops: &[crate::tree::f32_eval::OpF32],
    x: &MatrixF32,
    y: &[f64],
    parent_agg_opt: Option<&[f32]>,
    out_agg: &mut Vec<f32>,
    mut out_block: Option<&mut Vec<f32>>,
    mut acc: Option<&mut TiledFitnessAccF32>,
    stack: &mut [crate::tree::f32_eval::AlignedTileF32],
) {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_storeu_ps};
    let n = x.n_rows();
    let is_mul = operator == SlimOperator::Mul;
    let dp = out_agg.as_mut_ptr();
    let pp = match parent_agg_opt {
        Some(p) => p.as_ptr(),
        None => dp as *const f32,
    };
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        let delta =
            eval_block_delta_tile_avx2(c1, c2, ms, operator, sigmoid, ops, x, start, len, stack);
        if let Some(ref mut b) = out_block {
            b.extend_from_slice(delta);
        }
        let dptr = delta.as_ptr();
        let dst = dp.add(start);
        let par = pp.add(start);
        let mut i = 0usize;
        if is_mul {
            while i + 8 <= len {
                _mm256_storeu_ps(
                    dst.add(i),
                    _mm256_mul_ps(_mm256_loadu_ps(par.add(i)), _mm256_loadu_ps(dptr.add(i))),
                );
                i += 8;
            }
            while i < len {
                dst.add(i).write(*par.add(i) * *dptr.add(i));
                i += 1;
            }
        } else {
            while i + 8 <= len {
                _mm256_storeu_ps(
                    dst.add(i),
                    _mm256_add_ps(_mm256_loadu_ps(par.add(i)), _mm256_loadu_ps(dptr.add(i))),
                );
                i += 8;
            }
            while i < len {
                dst.add(i).write(*par.add(i) + *dptr.add(i));
                i += 1;
            }
        }
        if let Some(ref mut a) = acc {
            let written = std::slice::from_raw_parts(dst, len);
            a.push_tile_avx2::<true>(&y[start..start + len], written);
        }
        start += len;
    }
    if parent_agg_opt.is_some() {
        out_agg.set_len(n);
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
    assert!(
        !parent_sems.is_empty() && remove_idx < parent_sems.len(),
        "deflate_f32: invalid remove_idx {remove_idx} for {} blocks",
        parent_sems.len()
    );
    for sem in parent_sems {
        assert_eq!(sem.len(), n, "deflate_f32: block sem len mismatch");
    }
    if let Some(p) = parent_agg_opt {
        assert_eq!(p.len(), n, "deflate_f32: parent_agg len mismatch");
    } else {
        assert_eq!(
            out_agg.len(),
            n,
            "deflate_f32: in-place out_agg len mismatch"
        );
    }
    let is_mul = operator == SlimOperator::Mul;
    let try_fast = parent_sems.len() >= FAST_DEFLATE_MIN_SIZE_F32 && deflates < MAX_DEFLATES_F32;

    if try_fast {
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
            // SAFETY: Buffers have capacity >= n.
            unsafe {
                let dst = dp.add(start);
                let par = pp.add(start);
                for i in 0..len {
                    let p = *par.add(i);
                    let r = rem[start + i];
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
                    let written = std::slice::from_raw_parts(dst, len);
                    a.push_tile::<true>(&y[start..start + len], written);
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
            let score = acc
                .as_ref()
                .and_then(|a| a.finish_fast(n))
                .unwrap_or_else(|| score_f32_slice(out_agg, y, metric, true, f64_buf));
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
    let score = acc
        .as_ref()
        .and_then(|a| a.finish_fast(n))
        .unwrap_or_else(|| score_f32_slice(out_agg, y, metric, true, f64_buf));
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
    let n = parent_agg.len();
    out_agg.clear();
    out_agg.reserve(n);
    if scale_h_in_place {
        for (&p, hv) in parent_agg.iter().zip(h.iter_mut()) {
            let scaled = a_star * *hv;
            *hv = scaled;
            out_agg.push(p + scaled);
        }
    } else {
        for (&p, &hv) in parent_agg.iter().zip(h.iter()) {
            out_agg.push(p + a_star * hv);
        }
    }
    score_f32_slice(out_agg, y, metric, true, f64_buf)
}

type ReplaceOutcomeF32 = (Option<SlimIndF32>, usize, [Option<Vec<f32>>; 2]);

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
        if max_depth.is_some_and(|md| parent.predicted_depth_with_replaced(idx, unit_block) > md) {
            continue;
        }
        let g_j = parent.train_sems[idx].as_slice();
        base_wo.clear();
        base_wo.extend(
            parent
                .train_agg
                .iter()
                .zip(g_j.iter())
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
        return Ok((None, 0, [Some(h), Some(agg_buf)]));
    };
    if compare_best_first(best_fit, parent.fitness, true) != Ordering::Less {
        return Ok((None, n_cands, [Some(h), Some(agg_buf)]));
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
        return Ok((None, n_cands, [None, Some(agg_buf)]));
    }
    let (bd, bn) = rep_block.depth_and_node_count();
    let mut nc = parent.nodes_collection.clone();
    nc[rep_idx] = bn;
    let mut dc = parent.depth_collection.clone();
    dc[rep_idx] = bd;
    let depth = compute_individual_depth(&dc);
    if max_depth.is_some_and(|md| depth > md) {
        return Ok((None, n_cands, [None, Some(agg_buf)]));
    }
    let blocks = if reconstruct {
        parent.blocks.as_ref().map(|bs| {
            let mut nb = bs.clone();
            nb[rep_idx] = Arc::new(rep_block.clone());
            nb
        })
    } else {
        None
    };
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
    let child = SlimIndF32 {
        version: parent.version,
        blocks,
        size: parent.size,
        nodes_count: compute_individual_nodes(&nc),
        nodes_collection: nc,
        depth_collection: dc,
        depth,
        train_sems: new_sems,
        train_agg: Arc::new(agg_buf),
        test_sems,
        fitness: fit,
        test_fitness: None,
        deflates: 0,
    };
    Ok((Some(child), n_cands, [None, None]))
}

enum SlimPlanF32 {
    Copy(usize),
    Deflate {
        p_idx: usize,
        remove_idx: usize,
    },
    InformedDeflate {
        p_idx: usize,
        cands: [usize; 2],
        n_cands: usize,
    },
    Inflate {
        p_idx: usize,
        block: SlimBlock,
    },
    FittedInflate {
        p_idx: usize,
        unit_block: SlimBlock,
        replace_cands: Option<([usize; 2], usize)>,
    },
    ReplaceOnly {
        p_idx: usize,
        unit_block: SlimBlock,
        replace_cands: ([usize; 2], usize),
    },
}

enum SlimExecPlanF32 {
    Copy(usize),
    Deflate {
        p_idx: usize,
        remove_idx: usize,
        agg_buf: Vec<f32>,
        in_place: bool,
    },
    InformedDeflate {
        p_idx: usize,
        cands: [usize; 2],
        n_cands: usize,
        buf0: Vec<f32>,
        buf1: Vec<f32>,
        in_place_single: bool,
    },
    Inflate {
        p_idx: usize,
        block: SlimBlock,
        agg_buf: Vec<f32>,
        in_place: bool,
        block_buf: Option<Vec<f32>>,
        test_buf: Option<Vec<f32>>,
    },
    FittedInflate {
        p_idx: usize,
        unit_block: SlimBlock,
        replace_cands: Option<([usize; 2], usize)>,
        h_buf: Vec<f32>,
        agg_buf: Vec<f32>,
    },
    ReplaceOnly {
        p_idx: usize,
        unit_block: SlimBlock,
        replace_cands: ([usize; 2], usize),
        h_buf: Vec<f32>,
        agg_buf: Vec<f32>,
    },
}

fn slim_unique_graph_nodes_f32(ind: &SlimIndividual, reconstruct: bool) -> usize {
    if !reconstruct {
        return 0;
    }
    let Some(blocks) = ind.blocks.as_deref() else {
        return 0;
    };
    let mut seen: HashSet<usize, FxBuildHasher> = HashSet::with_hasher(FxBuildHasher::default());
    let mut total = 0usize;
    for b in blocks {
        if seen.insert(Arc::as_ptr(b) as usize) {
            total = total.saturating_add(b.depth_and_node_count().1);
        }
    }
    total
}

#[allow(clippy::too_many_arguments)]
pub(super) fn slim_f32_inner<F>(
    x_train: &Matrix,
    y_train: &[f64],
    val_pair: Option<(&Matrix, &[f64])>,
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &SlimConfig,
    record_test: bool,
    collect_stats: bool,
    mut on_generation: F,
    block_limit: usize,
) -> Result<(SlimIndividual, RunStats)>
where
    F: FnMut(SlimGenerationSnapshot<'_>, &GenerationStats) -> ControlFlow<()>,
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
        algo: config.slim_version.as_str().to_string(),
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
    let grow_opts = TreeGrowOptions {
        grow_terminal_prob: config.grow_terminal_prob,
        erc_range: config.erc_range,
    };
    let p_deflate = 1.0 - config.p_inflate;
    let omit_block_sems = config.p_inflate == 1.0
        && config.step_strategy != SlimStepStrategy::FittedWithReplacement
        && !config.informed_deflate
        && config.copy_parent;
    let reconstruct = config.reconstruct;
    let operator = config.slim_version.operator();
    let version = config.slim_version;

    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut scratch_pool = ScratchPool::<SlimWorkerScratchF32>::new();
    let n_off_max = config.pop_size.saturating_sub(effective_n_elites);
    let mut buf_pool = BufferPool::<f32>::new(
        n_train,
        n_test_eager,
        n_off_max.saturating_mul(2).saturating_add(16),
        if n_test_eager > 0 {
            n_off_max.saturating_add(16)
        } else {
            0
        },
    );
    let max_len = (n_train >= LARGE_N_FINE_GRAIN_ROWS).then_some(1);

    // Gen 0
    let g0_start = Instant::now();
    let init_trees = initialize_trees_with_options(
        config.initializer,
        config.pop_size,
        config.init_depth,
        &spec,
        grow_opts,
        &mut rng,
    );
    let mut unique_indices = Vec::with_capacity(init_trees.len());
    let mut tree_to_uid = Vec::with_capacity(init_trees.len());
    {
        let mut seen: HashMap<&ExprKey, usize, FxBuildHasher> =
            HashMap::with_capacity_and_hasher(init_trees.len(), FxBuildHasher::default());
        for (idx, expr) in init_trees.iter().enumerate() {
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
    let unique_refs: Vec<&ExprNode> = unique_indices.iter().map(|&i| &init_trees[i]).collect();
    let eval_xt_f32 = eager_x_test_f32.as_ref();
    type SlimG0Res = (Arc<Vec<f32>>, Option<Arc<Vec<f32>>>, f64, usize, usize);
    let evaluated_g0: Vec<SlimG0Res> = scratch_pool.try_map_with_max_len(
        unique_refs,
        pool_ref,
        max_len,
        SlimWorkerScratchF32::new,
        |sc, expr| {
            let mut tr = Vec::with_capacity(n_train);
            let fit = eval_expr_into_and_score_f32(
                expr,
                &x_train_f32,
                y_train,
                &train_metric,
                true,
                &mut sc.eval,
                &mut tr,
            )?;
            let te = match eval_xt_f32 {
                Some(xt) => {
                    let mut v = Vec::with_capacity(xt.n_rows());
                    crate::tree::f32_eval::eval_expr_into_f32(
                        expr,
                        xt,
                        false,
                        &mut sc.eval,
                        &mut v,
                    )?;
                    Some(Arc::new(v))
                }
                None => None,
            };
            let (depth, nodes) = expr.depth_and_node_count();
            Ok((Arc::new(tr), te, fit, nodes, depth))
        },
    )?;

    let mut population: Vec<SlimIndF32> = Vec::with_capacity(init_trees.len());
    let mut fits: Vec<f64> = Vec::with_capacity(init_trees.len());
    for (expr, uid) in init_trees.into_iter().zip(tree_to_uid) {
        let (ref agg, ref te, fit, nodes, depth) = evaluated_g0[uid];
        let train_sems = if omit_block_sems {
            Vec::new()
        } else {
            vec![Arc::clone(agg)]
        };
        let test_sems = te.as_ref().map(|t| vec![Arc::clone(t)]);
        population.push(SlimIndF32 {
            version,
            blocks: reconstruct.then(|| vec![Arc::new(SlimBlock::Base(expr))]),
            size: 1,
            nodes_collection: vec![nodes],
            nodes_count: nodes,
            depth_collection: vec![depth],
            depth,
            train_sems,
            train_agg: Arc::clone(agg),
            test_sems,
            fitness: fit,
            test_fitness: None,
            deflates: 0,
        });
        fits.push(fit);
    }
    let g0_elapsed = g0_start.elapsed().as_secs_f64();

    let mut test_scratch = EvalScratch::new();
    let mut val_scratch = EvalScratch::new();
    let mut last_test_preds: Vec<f64> = Vec::new();
    let mut best_val_elite: Option<SlimIndividual> = None;
    let mut run_stats = RunStats::default();
    let empty_stats = GenerationStats::default();

    let eval_elite_test = |ind: &mut SlimIndF32,
                           slim_out: &mut SlimIndividual,
                           test_scratch: &mut EvalScratch,
                           preds_out: &mut Vec<f64>|
     -> Result<()> {
        if let (Some((xt, yt)), Some(tm)) = (test_pair, test_metric.as_ref()) {
            if reconstruct {
                let preds = slim_out.predict_with_pool(xt, test_scratch, pool_ref)?;
                let tf = tm.evaluate(yt, &preds);
                ind.test_fitness = Some(tf);
                slim_out.test_fitness = Some(tf);
                if collect_test_preds {
                    *preds_out = preds;
                }
            } else if let Some(ref ts) = ind.test_sems {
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
                let tf = tm.evaluate(yt, &acc_te);
                ind.test_fitness = Some(tf);
                slim_out.test_fitness = Some(tf);
                if collect_test_preds {
                    *preds_out = acc_te;
                }
            }
        }
        Ok(())
    };

    let (mut elite_indices, mut best_idx) =
        get_best_indices(&fits, effective_n_elites, config.minimization);
    let mut elite_ind = population[best_idx].to_slim_individual(n_features, false);
    if needs_per_gen_test {
        eval_elite_test(
            &mut population[best_idx],
            &mut elite_ind,
            &mut test_scratch,
            &mut last_test_preds,
        )?;
    }

    let should_stop_g0 = if let (Some((xv, yv)), Some(vm)) = (val_pair, val_metric.as_ref()) {
        let preds = elite_ind.predict_with_pool(xv, &mut val_scratch, pool_ref)?;
        let vf = vm.evaluate(yv, &preds);
        let (_, stop) = es_state.record_generation(0, vf);
        best_val_elite = Some(elite_ind.clone());
        stop
    } else {
        es_state.record_generation(0, fits[best_idx]).1
    };

    let pop_nodes_g0 = population
        .iter()
        .fold(0usize, |a, i| a.saturating_add(i.nodes_count));
    let rep_elite_g0 = best_val_elite.as_ref().unwrap_or(&elite_ind);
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
                generation: 0,
                timing: g0_elapsed,
                elite_fit: rep_elite_g0.fitness.unwrap_or(f64::NAN),
                elite_test_fit: rep_elite_g0.test_fitness,
                elite_nodes: rep_elite_g0.nodes_count,
                pop_nodes: pop_nodes_g0,
            },
            &fits,
            |_| {
                let vecs: Vec<Vec<f64>> = population
                    .iter()
                    .map(|i| i.train_agg.iter().map(|&v| v as f64).collect())
                    .collect();
                let slices: Vec<&[f64]> = vecs.iter().map(Vec::as_slice).collect();
                gsgp_pop_div_from_vectors_clamped_with_pool(&slices, CLAMP_MIN, CLAMP_MAX, pool_ref)
            },
            || population.iter().map(|i| i.nodes_count).collect(),
        )?;
    }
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
            unique_graph_nodes: slim_unique_graph_nodes_f32(rep_elite_g0, reconstruct),
            expanded_nodes: rep_elite_g0.nodes_count,
            pop_nodes: pop_nodes_g0,
            cache_entries: 0,
            cache_bytes: 0,
            cache_saturated: false,
            elapsed_secs: g0_elapsed,
        };
        run_stats.generations.push(s.clone());
        s
    });
    let mut flow = on_generation(
        SlimGenerationSnapshot {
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
            let elites_to_keep: Vec<SlimIndF32> = if config.elitism {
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
            let mut fallbacks = 0usize;

            let plan_deflate_non_base =
                |p_idx: usize, parent: &SlimIndF32, rng: &mut ChaCha8Rng| {
                    if config.informed_deflate {
                        let (cands, n_cands) = draw_distinct_non_base_candidates(parent.size, rng);
                        SlimPlanF32::InformedDeflate {
                            p_idx,
                            cands,
                            n_cands,
                        }
                    } else {
                        let remove_idx = rng.gen_range(1..parent.size);
                        SlimPlanF32::Deflate { p_idx, remove_idx }
                    }
                };
            let plan_fallback = |p_idx: usize, parent: &SlimIndF32, rng: &mut ChaCha8Rng| {
                if config.copy_parent || parent.size == 1 {
                    SlimPlanF32::Copy(p_idx)
                } else {
                    plan_deflate_non_base(p_idx, parent, rng)
                }
            };
            let plan_inflate_for_parent = |p_idx: usize,
                                           parent: &SlimIndF32,
                                           rng: &mut ChaCha8Rng|
             -> (SlimPlanF32, bool) {
                if config.step_strategy == SlimStepStrategy::Uniform {
                    let ms = sample_uniform(config.ms_lower, config.ms_upper, rng);
                    if parent.size >= block_limit
                        || config.max_depth.is_some_and(|md| parent.depth >= md)
                    {
                        return (plan_fallback(p_idx, parent, rng), true);
                    }
                    let block =
                        sample_delta_block(version, ms, config.init_depth, &spec, grow_opts, rng);
                    if config
                        .max_depth
                        .is_some_and(|md| parent.predicted_depth_with(&block) > md)
                    {
                        return (plan_fallback(p_idx, parent, rng), true);
                    }
                    return (SlimPlanF32::Inflate { p_idx, block }, false);
                }
                let allow_replace = config.step_strategy == SlimStepStrategy::FittedWithReplacement;
                let blocked = parent.size >= block_limit
                    || config.max_depth.is_some_and(|md| parent.depth >= md);
                if blocked {
                    if allow_replace && parent.size >= 2 {
                        let unit_block = sample_delta_block(
                            version,
                            1.0,
                            config.init_depth,
                            &spec,
                            grow_opts,
                            rng,
                        );
                        let replace_cands = draw_distinct_non_base_candidates(parent.size, rng);
                        return (
                            SlimPlanF32::ReplaceOnly {
                                p_idx,
                                unit_block,
                                replace_cands,
                            },
                            false,
                        );
                    }
                    return (plan_fallback(p_idx, parent, rng), true);
                }
                let unit_block =
                    sample_delta_block(version, 1.0, config.init_depth, &spec, grow_opts, rng);
                if config
                    .max_depth
                    .is_some_and(|md| parent.predicted_depth_with(&unit_block) > md)
                {
                    if allow_replace && parent.size >= 2 {
                        let replace_cands = draw_distinct_non_base_candidates(parent.size, rng);
                        return (
                            SlimPlanF32::ReplaceOnly {
                                p_idx,
                                unit_block,
                                replace_cands,
                            },
                            false,
                        );
                    }
                    return (plan_fallback(p_idx, parent, rng), true);
                }
                let replace_cands = (allow_replace && parent.size >= 2)
                    .then(|| draw_distinct_non_base_candidates(parent.size, rng));
                (
                    SlimPlanF32::FittedInflate {
                        p_idx,
                        unit_block,
                        replace_cands,
                    },
                    false,
                )
            };

            for _ in 0..n_off {
                let (plan, fb) = if rng.gen::<f64>() < p_deflate {
                    let p_idx = tournament_select_index(
                        &fits,
                        config.tournament_size,
                        config.minimization,
                        &mut rng,
                    );
                    let parent = &population[p_idx];
                    if parent.size == 1 {
                        if config.step_strategy != SlimStepStrategy::Uniform {
                            if block_limit > 1 {
                                plan_inflate_for_parent(p_idx, parent, &mut rng)
                            } else {
                                (SlimPlanF32::Copy(p_idx), true)
                            }
                        } else if config.copy_parent || block_limit == 1 {
                            (SlimPlanF32::Copy(p_idx), true)
                        } else {
                            let ms = sample_uniform(config.ms_lower, config.ms_upper, &mut rng);
                            let block = sample_delta_block(
                                version,
                                ms,
                                config.init_depth,
                                &spec,
                                grow_opts,
                                &mut rng,
                            );
                            if config
                                .max_depth
                                .is_some_and(|md| parent.predicted_depth_with(&block) > md)
                            {
                                (SlimPlanF32::Copy(p_idx), true)
                            } else {
                                (SlimPlanF32::Inflate { p_idx, block }, false)
                            }
                        }
                    } else {
                        (plan_deflate_non_base(p_idx, parent, &mut rng), false)
                    }
                } else {
                    let p_idx = tournament_select_index(
                        &fits,
                        config.tournament_size,
                        config.minimization,
                        &mut rng,
                    );
                    let parent = &population[p_idx];
                    plan_inflate_for_parent(p_idx, parent, &mut rng)
                };
                if fb {
                    fallbacks += 1;
                }
                let p_idx = match &plan {
                    SlimPlanF32::Copy(i)
                    | SlimPlanF32::Deflate { p_idx: i, .. }
                    | SlimPlanF32::InformedDeflate { p_idx: i, .. }
                    | SlimPlanF32::Inflate { p_idx: i, .. }
                    | SlimPlanF32::FittedInflate { p_idx: i, .. }
                    | SlimPlanF32::ReplaceOnly { p_idx: i, .. } => *i,
                };
                read_count[p_idx] += 1;
                plans.push(plan);
            }

            // Reclaim dead parents before Phase 2 allocations.
            for (idx, &rc) in read_count.iter().enumerate() {
                if rc == 0 {
                    let dead = std::mem::replace(
                        &mut population[idx],
                        SlimIndF32::empty_placeholder(version),
                    );
                    dead.reclaim_buffers(&mut buf_pool);
                }
            }

            // Materialize ExecPlans with single-consumer in-place handoff.
            let exec_plans: Vec<SlimExecPlanF32> = plans
                .into_iter()
                .map(|plan| match plan {
                    SlimPlanF32::Copy(p_idx) => SlimExecPlanF32::Copy(p_idx),
                    SlimPlanF32::Deflate { p_idx, remove_idx } => {
                        let (agg_buf, in_place) = if population[p_idx].size > 2 {
                            if read_count[p_idx] == 1 {
                                let prev = std::mem::replace(
                                    &mut population[p_idx].train_agg,
                                    Arc::new(Vec::new()),
                                );
                                match Arc::try_unwrap(prev) {
                                    Ok(b) => (b, true),
                                    Err(sh) => {
                                        population[p_idx].train_agg = sh;
                                        (buf_pool.take_train(), false)
                                    }
                                }
                            } else {
                                (buf_pool.take_train(), false)
                            }
                        } else {
                            (Vec::new(), false)
                        };
                        SlimExecPlanF32::Deflate {
                            p_idx,
                            remove_idx,
                            agg_buf,
                            in_place,
                        }
                    }
                    SlimPlanF32::InformedDeflate {
                        p_idx,
                        cands,
                        n_cands,
                    } => {
                        let psize = population[p_idx].size;
                        let (buf0, buf1, in_place_single) = if n_cands == 2 && psize > 2 {
                            (buf_pool.take_train(), buf_pool.take_train(), false)
                        } else if n_cands == 1 && psize > 2 {
                            if read_count[p_idx] == 1 {
                                let prev = std::mem::replace(
                                    &mut population[p_idx].train_agg,
                                    Arc::new(Vec::new()),
                                );
                                match Arc::try_unwrap(prev) {
                                    Ok(b) => (b, Vec::new(), true),
                                    Err(sh) => {
                                        population[p_idx].train_agg = sh;
                                        (buf_pool.take_train(), Vec::new(), false)
                                    }
                                }
                            } else {
                                (buf_pool.take_train(), Vec::new(), false)
                            }
                        } else {
                            (Vec::new(), Vec::new(), false)
                        };
                        SlimExecPlanF32::InformedDeflate {
                            p_idx,
                            cands,
                            n_cands,
                            buf0,
                            buf1,
                            in_place_single,
                        }
                    }
                    SlimPlanF32::Inflate { p_idx, block } => {
                        let (agg_buf, in_place) = if read_count[p_idx] == 1 {
                            let prev = std::mem::replace(
                                &mut population[p_idx].train_agg,
                                Arc::new(Vec::new()),
                            );
                            match Arc::try_unwrap(prev) {
                                Ok(b) => (b, true),
                                Err(sh) => {
                                    population[p_idx].train_agg = sh;
                                    (buf_pool.take_train(), false)
                                }
                            }
                        } else {
                            (buf_pool.take_train(), false)
                        };
                        let block_buf = (!omit_block_sems).then(|| buf_pool.take_train());
                        let test_buf = eager_test.then(|| buf_pool.take_test());
                        SlimExecPlanF32::Inflate {
                            p_idx,
                            block,
                            agg_buf,
                            in_place,
                            block_buf,
                            test_buf,
                        }
                    }
                    SlimPlanF32::FittedInflate {
                        p_idx,
                        unit_block,
                        replace_cands,
                    } => SlimExecPlanF32::FittedInflate {
                        p_idx,
                        unit_block,
                        replace_cands,
                        h_buf: buf_pool.take_train(),
                        agg_buf: buf_pool.take_train(),
                    },
                    SlimPlanF32::ReplaceOnly {
                        p_idx,
                        unit_block,
                        replace_cands,
                    } => SlimExecPlanF32::ReplaceOnly {
                        p_idx,
                        unit_block,
                        replace_cands,
                        h_buf: buf_pool.take_train(),
                        agg_buf: buf_pool.take_train(),
                    },
                })
                .collect();

            // Phase 2: parallel fused L1-tiled f32 execution.
            let parents_ref = population.as_slice();
            let ms_bounds = (config.ms_lower, config.ms_upper);
            let max_depth = config.max_depth;
            let minimization = config.minimization;
            type BuiltItem = (SlimIndF32, usize, usize, [Option<Vec<f32>>; 2]);
            let built: Vec<BuiltItem> = scratch_pool.try_map_with_max_len(
                exec_plans,
                pool_ref,
                max_len,
                SlimWorkerScratchF32::new,
                |sc, plan| match plan {
                    SlimExecPlanF32::Copy(p_idx) => {
                        Ok((parents_ref[p_idx].clone(), 0, 0, [None, None]))
                    }
                    SlimExecPlanF32::Deflate {
                        p_idx,
                        remove_idx,
                        mut agg_buf,
                        in_place,
                    } => {
                        let par = &parents_ref[p_idx];
                        let blocks = par.blocks.as_ref().map(|bs| clone_without(bs, remove_idx));
                        let nc = clone_without(&par.nodes_collection, remove_idx);
                        let dc = clone_without(&par.depth_collection, remove_idx);
                        let sems = clone_without(&par.train_sems, remove_idx);
                        let test_sems = par
                            .test_sems
                            .as_ref()
                            .map(|ts| clone_without(ts, remove_idx));
                        let (agg, fit, deflates) = if sems.len() == 1 {
                            let f = score_f32_slice(
                                &sems[0],
                                y_train,
                                &train_metric,
                                true,
                                &mut sc.eval.f64_buf,
                            );
                            (Arc::clone(&sems[0]), f, 0u8)
                        } else {
                            let p_opt = (!in_place).then_some(par.train_agg.as_slice());
                            let (f, d) = deflate_f32(
                                &par.train_sems,
                                remove_idx,
                                p_opt,
                                operator,
                                par.deflates,
                                &mut agg_buf,
                                y_train,
                                &train_metric,
                                &mut sc.eval.f64_buf,
                            );
                            (Arc::new(agg_buf), f, d)
                        };
                        Ok((
                            SlimIndF32 {
                                version,
                                blocks,
                                size: nc.len(),
                                nodes_count: compute_individual_nodes(&nc),
                                nodes_collection: nc,
                                depth: compute_individual_depth(&dc),
                                depth_collection: dc,
                                train_sems: sems,
                                train_agg: agg,
                                test_sems,
                                fitness: fit,
                                test_fitness: None,
                                deflates,
                            },
                            1,
                            0,
                            [None, None],
                        ))
                    }
                    SlimExecPlanF32::InformedDeflate {
                        p_idx,
                        cands,
                        n_cands,
                        mut buf0,
                        mut buf1,
                        in_place_single,
                    } => {
                        let par = &parents_ref[p_idx];
                        let eval_cand = |rem: usize,
                                         buf: &mut Vec<f32>,
                                         in_place: bool,
                                         f64_buf: &mut Vec<f64>|
                         -> (f64, u8) {
                            if par.size == 2 {
                                let keep = if rem == 0 { 1 } else { 0 };
                                let f = score_f32_slice(
                                    &par.train_sems[keep],
                                    y_train,
                                    &train_metric,
                                    true,
                                    f64_buf,
                                );
                                (f, 0)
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
                                    &train_metric,
                                    f64_buf,
                                )
                            }
                        };
                        let (chosen_idx, chosen_buf, recycled, fit, deflates) = if n_cands == 1 {
                            let (f, d) = eval_cand(
                                cands[0],
                                &mut buf0,
                                in_place_single,
                                &mut sc.eval.f64_buf,
                            );
                            (cands[0], buf0, None, f, d)
                        } else {
                            let (f0, d0) =
                                eval_cand(cands[0], &mut buf0, false, &mut sc.eval.f64_buf);
                            let (f1, d1) =
                                eval_cand(cands[1], &mut buf1, false, &mut sc.eval.f64_buf);
                            if compare_best_first(f1, f0, minimization) == Ordering::Less {
                                (cands[1], buf1, Some(buf0), f1, d1)
                            } else {
                                (cands[0], buf0, Some(buf1), f0, d0)
                            }
                        };
                        let blocks = par.blocks.as_ref().map(|bs| clone_without(bs, chosen_idx));
                        let nc = clone_without(&par.nodes_collection, chosen_idx);
                        let dc = clone_without(&par.depth_collection, chosen_idx);
                        let sems = clone_without(&par.train_sems, chosen_idx);
                        let test_sems = par
                            .test_sems
                            .as_ref()
                            .map(|ts| clone_without(ts, chosen_idx));
                        let (agg, extra_rec) = if sems.len() == 1 {
                            (Arc::clone(&sems[0]), Some(chosen_buf))
                        } else {
                            (Arc::new(chosen_buf), None)
                        };
                        Ok((
                            SlimIndF32 {
                                version,
                                blocks,
                                size: nc.len(),
                                nodes_count: compute_individual_nodes(&nc),
                                nodes_collection: nc,
                                depth: compute_individual_depth(&dc),
                                depth_collection: dc,
                                train_sems: sems,
                                train_agg: agg,
                                test_sems,
                                fitness: fit,
                                test_fitness: None,
                                deflates,
                            },
                            n_cands,
                            0,
                            [recycled, extra_rec],
                        ))
                    }
                    SlimExecPlanF32::Inflate {
                        p_idx,
                        block,
                        mut agg_buf,
                        in_place,
                        mut block_buf,
                        mut test_buf,
                    } => {
                        let par = &parents_ref[p_idx];
                        let p_opt = (!in_place).then_some(par.train_agg.as_slice());
                        let fit = eval_block_and_inflate_f32(
                            &block,
                            p_opt,
                            &mut agg_buf,
                            block_buf.as_mut(),
                            &x_train_f32,
                            y_train,
                            &train_metric,
                            &mut sc.eval,
                        )?;
                        let test_sems =
                            match (par.test_sems.as_ref(), eval_xt_f32, test_buf.as_mut()) {
                                (Some(pts), Some(xt), Some(tb)) => {
                                    eval_delta_block_into_f32(&block, xt, &mut sc.eval, tb)?;
                                    let mut nt = Vec::with_capacity(pts.len() + 1);
                                    nt.extend(pts.iter().cloned());
                                    nt.push(Arc::new(test_buf.unwrap()));
                                    Some(nt)
                                }
                                _ => None,
                            };
                        let (bd, bn) = block.depth_and_node_count();
                        let mut nc = Vec::with_capacity(par.nodes_collection.len() + 1);
                        nc.extend_from_slice(&par.nodes_collection);
                        nc.push(bn);
                        let mut dc = Vec::with_capacity(par.depth_collection.len() + 1);
                        dc.extend_from_slice(&par.depth_collection);
                        dc.push(bd);
                        let blocks = if reconstruct {
                            par.blocks.as_ref().map(|bs| {
                                let mut nb = Vec::with_capacity(bs.len() + 1);
                                nb.extend(bs.iter().cloned());
                                nb.push(Arc::new(block));
                                nb
                            })
                        } else {
                            None
                        };
                        let train_sems = match block_buf {
                            Some(b) => {
                                let mut ns = Vec::with_capacity(par.train_sems.len() + 1);
                                ns.extend(par.train_sems.iter().cloned());
                                ns.push(Arc::new(b));
                                ns
                            }
                            None => Vec::new(),
                        };
                        Ok((
                            SlimIndF32 {
                                version,
                                blocks,
                                size: nc.len(),
                                nodes_count: compute_individual_nodes(&nc),
                                nodes_collection: nc,
                                depth: compute_individual_depth(&dc),
                                depth_collection: dc,
                                train_sems,
                                train_agg: Arc::new(agg_buf),
                                test_sems,
                                fitness: fit,
                                test_fitness: None,
                                deflates: par.deflates,
                            },
                            1,
                            0,
                            [None, None],
                        ))
                    }
                    SlimExecPlanF32::FittedInflate {
                        p_idx,
                        unit_block,
                        replace_cands,
                        mut h_buf,
                        mut agg_buf,
                    } => {
                        let par = &parents_ref[p_idx];
                        eval_delta_block_into_f32(
                            &unit_block,
                            &x_train_f32,
                            &mut sc.eval,
                            &mut h_buf,
                        )?;
                        let mut evals = 0usize;
                        if let Some(a_star) = fit_bounded_step_f32(
                            y_train,
                            &par.train_agg,
                            &h_buf,
                            ms_bounds.0,
                            ms_bounds.1,
                        ) {
                            let scale_now = replace_cands.is_none() && !omit_block_sems;
                            let score = combine_scaled_sum_f32(
                                &par.train_agg,
                                &mut h_buf,
                                a_star as f32,
                                scale_now,
                                &mut agg_buf,
                                y_train,
                                &train_metric,
                                &mut sc.eval.f64_buf,
                            );
                            evals += 1;
                            if score.is_finite()
                                && compare_best_first(score, par.fitness, true) == Ordering::Less
                            {
                                let fitted_block = block_with_ms(&unit_block, a_star);
                                let (train_sems, rec_h) = if omit_block_sems {
                                    (Vec::new(), Some(h_buf))
                                } else {
                                    if !scale_now {
                                        let a32 = a_star as f32;
                                        for v in &mut h_buf {
                                            *v *= a32;
                                        }
                                    }
                                    let mut ns = Vec::with_capacity(par.train_sems.len() + 1);
                                    ns.extend(par.train_sems.iter().cloned());
                                    ns.push(Arc::new(h_buf));
                                    (ns, None)
                                };
                                let test_sems = match (par.test_sems.as_ref(), eval_xt_f32) {
                                    (Some(pts), Some(xt)) => {
                                        let mut tb = Vec::with_capacity(xt.n_rows());
                                        eval_delta_block_into_f32(
                                            &fitted_block,
                                            xt,
                                            &mut sc.eval,
                                            &mut tb,
                                        )?;
                                        let mut nt = Vec::with_capacity(pts.len() + 1);
                                        nt.extend(pts.iter().cloned());
                                        nt.push(Arc::new(tb));
                                        Some(nt)
                                    }
                                    _ => None,
                                };
                                let (bd, bn) = fitted_block.depth_and_node_count();
                                let mut nc = Vec::with_capacity(par.nodes_collection.len() + 1);
                                nc.extend_from_slice(&par.nodes_collection);
                                nc.push(bn);
                                let mut dc = Vec::with_capacity(par.depth_collection.len() + 1);
                                dc.extend_from_slice(&par.depth_collection);
                                dc.push(bd);
                                let blocks = if reconstruct {
                                    par.blocks.as_ref().map(|bs| {
                                        let mut nb = Vec::with_capacity(bs.len() + 1);
                                        nb.extend(bs.iter().cloned());
                                        nb.push(Arc::new(fitted_block));
                                        nb
                                    })
                                } else {
                                    None
                                };
                                return Ok((
                                    SlimIndF32 {
                                        version,
                                        blocks,
                                        size: nc.len(),
                                        nodes_count: compute_individual_nodes(&nc),
                                        nodes_collection: nc,
                                        depth: compute_individual_depth(&dc),
                                        depth_collection: dc,
                                        train_sems,
                                        train_agg: Arc::new(agg_buf),
                                        test_sems,
                                        fitness: score,
                                        test_fitness: None,
                                        deflates: par.deflates,
                                    },
                                    evals,
                                    0,
                                    [rec_h, None],
                                ));
                            }
                        }
                        if let Some(rc) = replace_cands {
                            let (rep_opt, rep_evals, rec) = try_replace_f32(
                                par,
                                &unit_block,
                                h_buf,
                                agg_buf,
                                rc,
                                y_train,
                                &train_metric,
                                ms_bounds,
                                max_depth,
                                reconstruct,
                                eval_xt_f32,
                                &mut sc.eval,
                            )?;
                            evals += rep_evals;
                            if let Some(child) = rep_opt {
                                return Ok((child, evals, 0, rec));
                            }
                            return Ok((par.clone(), evals, 1, rec));
                        }
                        Ok((par.clone(), evals, 1, [Some(h_buf), Some(agg_buf)]))
                    }
                    SlimExecPlanF32::ReplaceOnly {
                        p_idx,
                        unit_block,
                        replace_cands,
                        mut h_buf,
                        agg_buf,
                    } => {
                        let par = &parents_ref[p_idx];
                        eval_delta_block_into_f32(
                            &unit_block,
                            &x_train_f32,
                            &mut sc.eval,
                            &mut h_buf,
                        )?;
                        let (rep_opt, rep_evals, rec) = try_replace_f32(
                            par,
                            &unit_block,
                            h_buf,
                            agg_buf,
                            replace_cands,
                            y_train,
                            &train_metric,
                            ms_bounds,
                            max_depth,
                            reconstruct,
                            eval_xt_f32,
                            &mut sc.eval,
                        )?;
                        if let Some(child) = rep_opt {
                            Ok((child, rep_evals, 0, rec))
                        } else {
                            Ok((par.clone(), rep_evals, 1, rec))
                        }
                    }
                },
            )?;

            let mut next_pop = Vec::with_capacity(config.pop_size);
            next_pop.extend(elites_to_keep);
            let mut gen_evals = 0usize;
            for (child, ev, extra_fb, rec) in built {
                next_pop.push(child);
                gen_evals += ev;
                fallbacks += extra_fb;
                for b in rec.into_iter().flatten() {
                    buf_pool.reclaim_train(b);
                }
            }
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
            elite_ind = population[best_idx].to_slim_individual(n_features, false);
            let should_stop = if let (Some((xv, yv)), Some(vm)) = (val_pair, val_metric.as_ref()) {
                let preds = elite_ind.predict_with_pool(xv, &mut val_scratch, pool_ref)?;
                let vf = vm.evaluate(yv, &preds);
                let (is_new, stop) = es_state.record_generation(generation, vf);
                if is_new {
                    if needs_per_gen_test {
                        eval_elite_test(
                            &mut population[best_idx],
                            &mut elite_ind,
                            &mut test_scratch,
                            &mut last_test_preds,
                        )?;
                    }
                    best_val_elite = Some(elite_ind.clone());
                }
                stop
            } else {
                if needs_per_gen_test {
                    eval_elite_test(
                        &mut population[best_idx],
                        &mut elite_ind,
                        &mut test_scratch,
                        &mut last_test_preds,
                    )?;
                }
                es_state.record_generation(generation, fits[best_idx]).1
            };

            let pop_nodes = population
                .iter()
                .fold(0usize, |a, i| a.saturating_add(i.nodes_count));
            let rep_elite = best_val_elite.as_ref().unwrap_or(&elite_ind);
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
                        elite_nodes: rep_elite.nodes_count,
                        pop_nodes,
                    },
                    &fits,
                    |_| {
                        let vecs: Vec<Vec<f64>> = population
                            .iter()
                            .map(|i| i.train_agg.iter().map(|&v| v as f64).collect())
                            .collect();
                        let slices: Vec<&[f64]> = vecs.iter().map(Vec::as_slice).collect();
                        gsgp_pop_div_from_vectors_clamped_with_pool(
                            &slices, CLAMP_MIN, CLAMP_MAX, pool_ref,
                        )
                    },
                    || population.iter().map(|i| i.nodes_count).collect(),
                )?;
            }
            let stats_g = collect_stats.then(|| {
                let s = GenerationStats {
                    generation,
                    nominal_slots: n_off,
                    generated_candidates: n_off,
                    evaluations: gen_evals,
                    sample_cases: gen_evals.saturating_mul(n_train),
                    cache_hits: 0,
                    duplicate_candidates: 0,
                    copies: n_elites_kept.saturating_add(fallbacks),
                    retries: 0,
                    fallbacks,
                    unique_graph_nodes: slim_unique_graph_nodes_f32(rep_elite, reconstruct),
                    expanded_nodes: rep_elite.nodes_count,
                    pop_nodes,
                    cache_entries: 0,
                    cache_bytes: 0,
                    cache_saturated: false,
                    elapsed_secs: gen_elapsed,
                };
                run_stats.generations.push(s.clone());
                s
            });
            flow = on_generation(
                SlimGenerationSnapshot {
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
        None => population[best_idx].to_slim_individual(n_features, true),
    };
    if !needs_per_gen_test && test_pair.is_some() {
        if let (Some((xt, yt)), Some(tm)) = (test_pair, test_metric.as_ref()) {
            if reconstruct {
                let preds = final_elite.predict_with_pool(xt, &mut test_scratch, pool_ref)?;
                final_elite.test_fitness = Some(tm.evaluate(yt, &preds));
            } else if let Some(ts) = final_elite.test_semantics() {
                let mut acc_te = ts[0].as_ref().clone();
                for b in ts.iter().skip(1) {
                    super::block::accumulate_slice_in_place(&mut acc_te, b, operator);
                }
                for v in &mut acc_te {
                    *v = v.clamp(CLAMP_MIN, CLAMP_MAX);
                }
                final_elite.test_fitness = Some(tm.evaluate(yt, &acc_te));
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
        &config.settings_snapshot(test_pair.is_some()),
    )?;
    es_state.apply_to_run_stats(&mut run_stats);
    Ok((final_elite, run_stats))
}
