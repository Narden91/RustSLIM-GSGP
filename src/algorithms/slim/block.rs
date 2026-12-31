use crate::fitness::{PreparedMetric, TiledFitnessAcc, EVAL_TILE};
#[cfg(target_arch = "x86_64")]
use crate::functions::sigmoid_slice_avx2_fma;
use crate::functions::{clamp_slice_in_place, has_avx2_fma, sigmoid_slice_in_place};
use crate::tree::{
    eval_compiled_slice_into_tile, eval_compiled_slice_readonly, AlignedTile, CompiledSlice,
    EvalScratch, ExprKey, ExprNode, RpnOp,
};
#[cfg(target_arch = "x86_64")]
use crate::tree::{eval_compiled_slice_into_tile_avx2, eval_compiled_slice_readonly_avx2};
use crate::types::{Matrix, Result, SlimOperator, CLAMP_MAX, CLAMP_MIN};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const TILE: usize = EVAL_TILE;
const PARALLEL_PREDICT_MIN_ROWS: usize = 32_768;
const PARALLEL_PREDICT_CHUNK: usize = 4_096;

/// Maximum depth overhead added by any SLIM delta block over its inner tree (`SLIM*ABS` adds 5).
pub(super) const MAX_DELTA_DEPTH_OVERHEAD: usize = 5;

/// Maximum absolute value permitted for incremental additive deflate (`parent_agg[i] - removed[i]`)
/// before falling back to an exact left-fold to avoid catastrophic cancellation.
pub(super) const FAST_DEFLATE_MAX_ABS: f64 = 1e8;

mod finite_f64_serde {
    use serde::{de, ser, Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S>(value: &f64, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if !value.is_finite() {
            return Err(ser::Error::custom(format!(
                "mutation step ms must be finite, got {value}"
            )));
        }
        serializer.serialize_f64(*value)
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> std::result::Result<f64, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = f64::deserialize(deserializer)?;
        if !value.is_finite() {
            return Err(de::Error::custom(format!(
                "mutation step ms must be finite, got {value}"
            )));
        }
        Ok(value)
    }
}

/// A single structural block in a [`SlimIndividual`](super::SlimIndividual).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SlimBlock {
    /// Initial GP expression tree (block 0).
    Base(ExprNode),
    /// Two-tree semantic delta block (`SLIM+SIG2` / `SLIM*SIG2`).
    TwoTreeDelta {
        /// First random expression tree passed through the logistic sigmoid.
        tree1: ExprNode,
        /// Second random expression tree passed through the logistic sigmoid.
        tree2: ExprNode,
        /// Finite mutation step weight scaling the semantic delta.
        #[serde(with = "finite_f64_serde")]
        ms: f64,
        /// Aggregation operator (`Sum` or `Mul`) applied by this block.
        operator: SlimOperator,
    },
    /// One-tree semantic delta block (`SLIM+SIG1` / `SLIM*SIG1` / `SLIM+ABS` / `SLIM*ABS`).
    OneTreeDelta {
        /// Random expression tree generating the semantic perturbation.
        tree: ExprNode,
        /// Finite mutation step weight scaling the semantic delta.
        #[serde(with = "finite_f64_serde")]
        ms: f64,
        /// Aggregation operator (`Sum` or `Mul`) applied by this block.
        operator: SlimOperator,
        /// Whether to normalize `tree` with the logistic sigmoid (`true`) or `1 / (1 + |x|)` (`false`).
        sigmoid: bool,
    },
}

impl SlimBlock {
    /// Returns `(depth, node_count)` in a single traversal per inner tree, using saturating
    /// arithmetic so pathological depths or sizes never overflow.
    #[must_use]
    pub(super) fn depth_and_node_count(&self) -> (usize, usize) {
        match self {
            Self::Base(expr) => expr.depth_and_node_count(),
            Self::TwoTreeDelta {
                tree1,
                tree2,
                operator,
                ..
            } => {
                let (d1, n1) = tree1.depth_and_node_count();
                let (d2, n2) = tree2.depth_and_node_count();
                let (extra_d, extra_n) = match operator {
                    SlimOperator::Sum => (2usize, 4usize),
                    SlimOperator::Mul => (3usize, 6usize),
                };
                let depth = d1.saturating_add(extra_d).max(d2.saturating_add(extra_d));
                let nodes = n1.saturating_add(n2).saturating_add(extra_n);
                (depth, nodes)
            }
            Self::OneTreeDelta {
                tree,
                operator,
                sigmoid,
                ..
            } => {
                let (d, n) = tree.depth_and_node_count();
                let (extra_d, extra_n) = match (operator, sigmoid) {
                    (SlimOperator::Sum, true) => (3usize, 7usize),
                    (SlimOperator::Sum, false) | (SlimOperator::Mul, true) => (4usize, 9usize),
                    (SlimOperator::Mul, false) => (MAX_DELTA_DEPTH_OVERHEAD, 11usize),
                };
                (d.saturating_add(extra_d), n.saturating_add(extra_n))
            }
        }
    }

    /// Returns the block's depth matching `GSGP.representations.tree_utils.nested_depth_calculator`.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.depth_and_node_count().0
    }

    /// Returns the block's node count matching `GSGP.representations.tree_utils.nested_nodes_calculator`.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.depth_and_node_count().1
    }

    /// Evaluates this block's semantic vector on feature matrix `x`.
    pub fn eval(&self, x: &Matrix) -> Result<Vec<f64>> {
        let mut scratch = EvalScratch::new();
        let mut tmp_buf = Vec::new();
        self.eval_with_scratch(x, &mut scratch, &mut tmp_buf)
    }

    /// Evaluates this block into a freshly owned vector, recycling intermediate buffers through
    /// `scratch` and `tmp_buf` so delta variants allocate only one output buffer.
    pub(super) fn eval_with_scratch(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
        tmp_buf: &mut Vec<f64>,
    ) -> Result<Vec<f64>> {
        let mut out = Vec::new();
        self.eval_into(x, scratch, &mut out, tmp_buf)?;
        Ok(out)
    }

    /// Evaluates this block directly into `out`, reusing `scratch` with single-pass L1 tiling
    /// (zero intermediate full-`N` `tmp_buf` passes or allocations after warmup).
    pub(super) fn eval_into(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
        out: &mut Vec<f64>,
        _tmp_buf: &mut Vec<f64>,
    ) -> Result<()> {
        let n = x.n_rows();
        match self {
            Self::Base(expr) => expr.eval_into(x, scratch, out),
            Self::TwoTreeDelta {
                tree1,
                tree2,
                ms,
                operator,
            } => {
                let n_cols = x.n_cols();
                scratch.clear_ops();
                let c1 = scratch.compile_append(tree1, n_cols, true)?;
                let same = ExprKey::from_ref(tree1) == ExprKey::from_ref(tree2);
                let c2 = if same {
                    c1
                } else {
                    scratch.compile_append(tree2, n_cols, true)?
                };
                let slots = c1.stack_slots().max(c2.stack_slots() + 1).max(2);
                scratch.ensure_tile_stack_pub(slots);
                let (ops, stack) = scratch.ops_and_stack();
                out.clear();
                out.reserve(n);
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma() {
                    // SAFETY: Runtime feature check confirmed AVX2+FMA.
                    unsafe {
                        eval_two_tree_delta_tiled_avx2(
                            c1, c2, same, *ms, *operator, ops, x, n, stack, out,
                        );
                    }
                    return Ok(());
                }
                let mut start = 0;
                while start < n {
                    let len = (n - start).min(TILE);
                    let delta = eval_two_tree_delta_tile_scalar(
                        c1, c2, same, *ms, *operator, ops, x, start, len, stack,
                    );
                    out.extend_from_slice(delta);
                    start += len;
                }
                Ok(())
            }
            Self::OneTreeDelta {
                tree,
                ms,
                operator,
                sigmoid,
            } => {
                let n_cols = x.n_cols();
                scratch.clear_ops();
                let c1 = scratch.compile_append(tree, n_cols, *sigmoid)?;
                scratch.ensure_tile_stack_pub(c1.stack_slots().max(1));
                let (ops, stack) = scratch.ops_and_stack();
                out.clear();
                out.reserve(n);
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma() {
                    // SAFETY: Runtime feature check confirmed AVX2+FMA.
                    unsafe {
                        eval_one_tree_delta_tiled_avx2(
                            c1, *ms, *operator, *sigmoid, ops, x, n, stack, out,
                        );
                    }
                    return Ok(());
                }
                let mut start = 0;
                while start < n {
                    let len = (n - start).min(TILE);
                    let delta = eval_one_tree_delta_tile_scalar(
                        c1, *ms, *operator, *sigmoid, ops, x, start, len, stack,
                    );
                    out.extend_from_slice(delta);
                    start += len;
                }
                Ok(())
            }
        }
    }

    pub(super) fn format_block(&self) -> String {
        match self {
            Self::Base(expr) => expr.format_tuple(),
            Self::OneTreeDelta { tree, .. } => format!("f({})", tree.format_tuple()),
            Self::TwoTreeDelta { tree1, tree2, .. } => {
                format!("f({} - {})", tree1.format_tuple(), tree2.format_tuple())
            }
        }
    }
}

/// Target buffer strategy for incremental aggregate updates (either recycled out-of-place
/// or single-consumer in-place mutation of a uniquely owned parent buffer).
pub(super) enum AggTarget<'a> {
    OutOfPlace { parent: &'a [f64], out: Vec<f64> },
    InPlace(Vec<f64>),
}

/// Source for one tree inside a fused SLIM delta evaluation (either cached semantics or
/// an expression evaluated inline inside the L1 tile).
#[derive(Clone, Copy)]
pub(super) enum DeltaTreeSource<'a> {
    Cached(&'a [f64]),
    Expr(&'a ExprNode),
}

#[derive(Clone, Copy)]
enum CompiledDeltaSource<'a> {
    Cached(&'a [f64]),
    Compiled(CompiledSlice),
}

impl<'a> CompiledDeltaSource<'a> {
    #[inline]
    fn stack_slots(self) -> usize {
        match self {
            Self::Cached(_) => 1,
            Self::Compiled(s) => s.stack_slots(),
        }
    }
}

#[inline(always)]
fn accumulate_slice_in_place_inner(acc: &mut [f64], rhs: &[f64], operator: SlimOperator) {
    debug_assert_eq!(acc.len(), rhs.len());
    match operator {
        SlimOperator::Sum => {
            for (a, &b) in acc.iter_mut().zip(rhs.iter()) {
                *a += b;
            }
        }
        SlimOperator::Mul => {
            for (a, &b) in acc.iter_mut().zip(rhs.iter()) {
                *a *= b;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn accumulate_slice_in_place_avx2(acc: &mut [f64], rhs: &[f64], operator: SlimOperator) {
    accumulate_slice_in_place_inner(acc, rhs, operator);
}

/// Applies `acc[i] = acc[i] op rhs[i]` elementwise for [`SlimOperator::Sum`] or [`SlimOperator::Mul`].
#[inline]
pub(crate) fn accumulate_slice_in_place(acc: &mut [f64], rhs: &[f64], operator: SlimOperator) {
    debug_assert_eq!(acc.len(), rhs.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            accumulate_slice_in_place_avx2(acc, rhs, operator);
        }
        return;
    }
    accumulate_slice_in_place_inner(acc, rhs, operator);
}

#[inline(always)]
fn combine_two_sigs_lhs_mut_inner(sig1: &mut [f64], sig2: &[f64], ms: f64, operator: SlimOperator) {
    debug_assert_eq!(sig1.len(), sig2.len());
    match operator {
        SlimOperator::Sum => {
            for (a, &b) in sig1.iter_mut().zip(sig2.iter()) {
                *a = ms * (*a - b);
            }
        }
        SlimOperator::Mul => {
            for (a, &b) in sig1.iter_mut().zip(sig2.iter()) {
                *a = 1.0 + ms * (*a - b);
            }
        }
    }
}

/// Non-FMA AVX2 `sig1[i] = (1.0 +) ms * (sig1[i] - sig2[i])` preserving 0-bit parity with scalar.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn combine_two_sigs_lhs_mut_avx2(
    sig1: &mut [f64],
    sig2: &[f64],
    ms: f64,
    operator: SlimOperator,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
        _mm256_sub_pd,
    };
    let n = sig1.len().min(sig2.len());
    let (p1, p2) = (sig1.as_mut_ptr(), sig2.as_ptr());
    let vms = _mm256_set1_pd(ms);
    let vone = _mm256_set1_pd(1.0);
    let is_mul = operator == SlimOperator::Mul;
    let mut i = 0usize;
    while i + 4 <= n {
        let diff = _mm256_sub_pd(_mm256_loadu_pd(p1.add(i)), _mm256_loadu_pd(p2.add(i)));
        let scaled = _mm256_mul_pd(vms, diff);
        let out = if is_mul {
            _mm256_add_pd(vone, scaled)
        } else {
            scaled
        };
        _mm256_storeu_pd(p1.add(i), out);
        i += 4;
    }
    while i < n {
        let scaled = ms * (*p1.add(i) - *p2.add(i));
        *p1.add(i) = if is_mul { 1.0 + scaled } else { scaled };
        i += 1;
    }
}

#[inline]
pub(super) fn combine_two_sigs_lhs_mut(
    sig1: &mut [f64],
    sig2: &[f64],
    ms: f64,
    operator: SlimOperator,
) {
    debug_assert_eq!(sig1.len(), sig2.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            combine_two_sigs_lhs_mut_avx2(sig1, sig2, ms, operator);
        }
        return;
    }
    combine_two_sigs_lhs_mut_inner(sig1, sig2, ms, operator);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn combine_two_sigs_into_ptr_avx2(
    p1: *const f64,
    p2: *const f64,
    dp: *mut f64,
    n: usize,
    ms: f64,
    operator: SlimOperator,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
        _mm256_sub_pd,
    };
    let vms = _mm256_set1_pd(ms);
    let vone = _mm256_set1_pd(1.0);
    let is_mul = operator == SlimOperator::Mul;
    let mut i = 0usize;
    while i + 4 <= n {
        let diff = _mm256_sub_pd(_mm256_loadu_pd(p1.add(i)), _mm256_loadu_pd(p2.add(i)));
        let scaled = _mm256_mul_pd(vms, diff);
        let out = if is_mul {
            _mm256_add_pd(vone, scaled)
        } else {
            scaled
        };
        _mm256_storeu_pd(dp.add(i), out);
        i += 4;
    }
    while i < n {
        let scaled = ms * (*p1.add(i) - *p2.add(i));
        dp.add(i).write(if is_mul { 1.0 + scaled } else { scaled });
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn combine_two_sigs_rhs_mut_avx2(
    sig1: &[f64],
    sig2: &mut [f64],
    ms: f64,
    operator: SlimOperator,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
        _mm256_sub_pd,
    };
    let n = sig1.len().min(sig2.len());
    let (p1, p2) = (sig1.as_ptr(), sig2.as_mut_ptr());
    let vms = _mm256_set1_pd(ms);
    let vone = _mm256_set1_pd(1.0);
    let is_mul = operator == SlimOperator::Mul;
    let mut i = 0usize;
    while i + 4 <= n {
        let diff = _mm256_sub_pd(_mm256_loadu_pd(p1.add(i)), _mm256_loadu_pd(p2.add(i)));
        let scaled = _mm256_mul_pd(vms, diff);
        let out = if is_mul {
            _mm256_add_pd(vone, scaled)
        } else {
            scaled
        };
        _mm256_storeu_pd(p2.add(i), out);
        i += 4;
    }
    while i < n {
        let scaled = ms * (*p1.add(i) - *p2.add(i));
        *p2.add(i) = if is_mul { 1.0 + scaled } else { scaled };
        i += 1;
    }
}

#[inline]
pub(super) fn combine_two_sigs_rhs_mut(
    sig1: &[f64],
    sig2: &mut [f64],
    ms: f64,
    operator: SlimOperator,
) {
    debug_assert_eq!(sig1.len(), sig2.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            combine_two_sigs_rhs_mut_avx2(sig1, sig2, ms, operator);
        }
        return;
    }
    match operator {
        SlimOperator::Sum => {
            for (&a, b) in sig1.iter().zip(sig2.iter_mut()) {
                *b = ms * (a - *b);
            }
        }
        SlimOperator::Mul => {
            for (&a, b) in sig1.iter().zip(sig2.iter_mut()) {
                *b = 1.0 + ms * (a - *b);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn apply_one_sig_delta_in_place_avx2(sig: &mut [f64], ms: f64, operator: SlimOperator) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
        _mm256_sub_pd,
    };
    let n = sig.len();
    let ptr = sig.as_mut_ptr();
    let vtwo = _mm256_set1_pd(2.0);
    let vone = _mm256_set1_pd(1.0);
    let vms = _mm256_set1_pd(ms);
    let is_mul = operator == SlimOperator::Mul;
    let mut i = 0usize;
    while i + 4 <= n {
        let v = _mm256_loadu_pd(ptr.add(i));
        let scaled = _mm256_mul_pd(vms, _mm256_sub_pd(_mm256_mul_pd(vtwo, v), vone));
        let out = if is_mul {
            _mm256_add_pd(vone, scaled)
        } else {
            scaled
        };
        _mm256_storeu_pd(ptr.add(i), out);
        i += 4;
    }
    while i < n {
        let scaled = ms * (2.0 * *ptr.add(i) - 1.0);
        *ptr.add(i) = if is_mul { 1.0 + scaled } else { scaled };
        i += 1;
    }
}

#[inline]
fn apply_one_sig_delta_in_place(sig: &mut [f64], ms: f64, operator: SlimOperator) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            apply_one_sig_delta_in_place_avx2(sig, ms, operator);
        }
        return;
    }
    match operator {
        SlimOperator::Sum => {
            for v in sig {
                *v = ms * (2.0 * *v - 1.0);
            }
        }
        SlimOperator::Mul => {
            for v in sig {
                *v = 1.0 + ms * (2.0 * *v - 1.0);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn apply_one_abs_delta_in_place_avx2(raw: &mut [f64], ms: f64, operator: SlimOperator) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_andnot_pd, _mm256_div_pd, _mm256_loadu_pd, _mm256_mul_pd,
        _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };
    let n = raw.len();
    let ptr = raw.as_mut_ptr();
    let sign_mask = _mm256_set1_pd(-0.0_f64);
    let vone = _mm256_set1_pd(1.0);
    let vtwo = _mm256_set1_pd(2.0);
    let vms = _mm256_set1_pd(ms);
    let is_mul = operator == SlimOperator::Mul;
    let mut i = 0usize;
    while i + 8 <= n {
        let a0 = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(ptr.add(i)));
        let a1 = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(ptr.add(i + 4)));
        let q0 = _mm256_div_pd(vtwo, _mm256_add_pd(vone, a0));
        let q1 = _mm256_div_pd(vtwo, _mm256_add_pd(vone, a1));
        let s0 = _mm256_mul_pd(vms, _mm256_sub_pd(vone, q0));
        let s1 = _mm256_mul_pd(vms, _mm256_sub_pd(vone, q1));
        if is_mul {
            _mm256_storeu_pd(ptr.add(i), _mm256_add_pd(vone, s0));
            _mm256_storeu_pd(ptr.add(i + 4), _mm256_add_pd(vone, s1));
        } else {
            _mm256_storeu_pd(ptr.add(i), s0);
            _mm256_storeu_pd(ptr.add(i + 4), s1);
        }
        i += 8;
    }
    while i + 4 <= n {
        let a0 = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(ptr.add(i)));
        let q0 = _mm256_div_pd(vtwo, _mm256_add_pd(vone, a0));
        let s0 = _mm256_mul_pd(vms, _mm256_sub_pd(vone, q0));
        _mm256_storeu_pd(
            ptr.add(i),
            if is_mul { _mm256_add_pd(vone, s0) } else { s0 },
        );
        i += 4;
    }
    while i < n {
        let v = *ptr.add(i);
        let s = ms * (1.0 - 2.0 / (1.0 + v.abs()));
        *ptr.add(i) = if is_mul { 1.0 + s } else { s };
        i += 1;
    }
}

#[inline]
fn apply_one_abs_delta_in_place(raw: &mut [f64], ms: f64, operator: SlimOperator) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            apply_one_abs_delta_in_place_avx2(raw, ms, operator);
        }
        return;
    }
    match operator {
        SlimOperator::Sum => {
            for v in raw {
                *v = ms * (1.0 - 2.0 / (1.0 + v.abs()));
            }
        }
        SlimOperator::Mul => {
            for v in raw {
                *v = 1.0 + ms * (1.0 - 2.0 / (1.0 + v.abs()));
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_two_tree_delta_tile_scalar<'a>(
    c1: CompiledSlice,
    c2: CompiledSlice,
    same: bool,
    ms: f64,
    operator: SlimOperator,
    ops: &[RpnOp],
    x: &Matrix,
    start: usize,
    len: usize,
    stack: &'a mut [AlignedTile],
) -> &'a [f64] {
    {
        let s1 = eval_compiled_slice_into_tile(c1, ops, x, start, len, stack);
        if !matches!(c1, CompiledSlice::Const(_)) {
            sigmoid_slice_in_place(s1);
        }
    }
    if same {
        let s1 = &mut stack[0].0[..len];
        for v in s1.iter_mut() {
            let diff = if v.is_finite() { 0.0 } else { f64::NAN };
            let scaled = ms * diff;
            *v = if operator == SlimOperator::Mul {
                1.0 + scaled
            } else {
                scaled
            };
        }
    } else {
        let (slot0, rest) = stack.split_at_mut(1);
        let s2 = eval_compiled_slice_into_tile(c2, ops, x, start, len, rest);
        if !matches!(c2, CompiledSlice::Const(_)) {
            sigmoid_slice_in_place(s2);
        }
        combine_two_sigs_lhs_mut_inner(&mut slot0[0].0[..len], &rest[0].0[..len], ms, operator);
    }
    &stack[0].0[..len]
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_two_tree_delta_tile_avx2<'a>(
    c1: CompiledSlice,
    c2: CompiledSlice,
    same: bool,
    ms: f64,
    operator: SlimOperator,
    ops: &[RpnOp],
    x: &Matrix,
    start: usize,
    len: usize,
    stack: &'a mut [AlignedTile],
) -> &'a [f64] {
    // Evaluate tree1 directly using all of `stack`, then tree2 using `stack[1..]` so slot 0 holds s1.
    {
        let s1 = eval_compiled_slice_into_tile_avx2(c1, ops, x, start, len, stack);
        if !matches!(c1, CompiledSlice::Const(_)) {
            sigmoid_slice_avx2_fma(s1);
        }
    }
    if same {
        let s1 = &mut stack[0].0[..len];
        for v in s1.iter_mut() {
            let diff = if v.is_finite() { 0.0 } else { f64::NAN };
            let scaled = ms * diff;
            *v = if operator == SlimOperator::Mul {
                1.0 + scaled
            } else {
                scaled
            };
        }
    } else {
        let (slot0, rest) = stack.split_at_mut(1);
        let s2 = eval_compiled_slice_into_tile_avx2(c2, ops, x, start, len, rest);
        if !matches!(c2, CompiledSlice::Const(_)) {
            sigmoid_slice_avx2_fma(s2);
        }
        combine_two_sigs_lhs_mut_avx2(&mut slot0[0].0[..len], &rest[0].0[..len], ms, operator);
    }
    &stack[0].0[..len]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_two_tree_delta_tiled_avx2(
    c1: CompiledSlice,
    c2: CompiledSlice,
    same: bool,
    ms: f64,
    operator: SlimOperator,
    ops: &[RpnOp],
    x: &Matrix,
    n: usize,
    stack: &mut [AlignedTile],
    out: &mut Vec<f64>,
) {
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        let delta =
            eval_two_tree_delta_tile_avx2(c1, c2, same, ms, operator, ops, x, start, len, stack);
        out.extend_from_slice(delta);
        start += len;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_one_tree_delta_tile_scalar<'a>(
    c1: CompiledSlice,
    ms: f64,
    operator: SlimOperator,
    sigmoid: bool,
    ops: &[RpnOp],
    x: &Matrix,
    start: usize,
    len: usize,
    stack: &'a mut [AlignedTile],
) -> &'a [f64] {
    let tile = eval_compiled_slice_into_tile(c1, ops, x, start, len, stack);
    if sigmoid {
        if !matches!(c1, CompiledSlice::Const(_)) {
            sigmoid_slice_in_place(tile);
        }
        apply_one_sig_delta_in_place(tile, ms, operator);
    } else {
        apply_one_abs_delta_in_place(tile, ms, operator);
    }
    &stack[0].0[..len]
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_one_tree_delta_tile_avx2<'a>(
    c1: CompiledSlice,
    ms: f64,
    operator: SlimOperator,
    sigmoid: bool,
    ops: &[RpnOp],
    x: &Matrix,
    start: usize,
    len: usize,
    stack: &'a mut [AlignedTile],
) -> &'a [f64] {
    let tile = eval_compiled_slice_into_tile_avx2(c1, ops, x, start, len, stack);
    if sigmoid {
        if !matches!(c1, CompiledSlice::Const(_)) {
            sigmoid_slice_avx2_fma(tile);
        }
        apply_one_sig_delta_in_place_avx2(tile, ms, operator);
    } else {
        apply_one_abs_delta_in_place_avx2(tile, ms, operator);
    }
    &stack[0].0[..len]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_one_tree_delta_tiled_avx2(
    c1: CompiledSlice,
    ms: f64,
    operator: SlimOperator,
    sigmoid: bool,
    ops: &[RpnOp],
    x: &Matrix,
    n: usize,
    stack: &mut [AlignedTile],
    out: &mut Vec<f64>,
) {
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        let delta =
            eval_one_tree_delta_tile_avx2(c1, ms, operator, sigmoid, ops, x, start, len, stack);
        out.extend_from_slice(delta);
        start += len;
    }
}

/// Computes the two-tree SLIM delta vector from raw (pre-sigmoid) tree evaluations.
///
/// Applies the vectorized logistic sigmoid kernel to both inputs internally:
/// - `SlimOperator::Sum`: `ms * (sigmoid(t1) - sigmoid(t2))`
/// - `SlimOperator::Mul`: `1.0 + ms * (sigmoid(t1) - sigmoid(t2))`
///
/// # Panics
///
/// Panics if `t1_raw.len() != t2_raw.len()`.
#[must_use]
pub fn two_trees_delta(
    t1_raw: &[f64],
    t2_raw: &[f64],
    ms: f64,
    operator: SlimOperator,
) -> Vec<f64> {
    assert_eq!(
        t1_raw.len(),
        t2_raw.len(),
        "two_trees_delta requires equal slice lengths ({} != {})",
        t1_raw.len(),
        t2_raw.len()
    );
    let n = t1_raw.len();
    let mut out = Vec::with_capacity(n);
    let mut s1_tile = [0.0_f64; TILE];
    let mut s2_tile = [0.0_f64; TILE];
    for start in (0..n).step_by(TILE) {
        let len = (n - start).min(TILE);
        let end = start + len;
        let s1 = &mut s1_tile[..len];
        let s2 = &mut s2_tile[..len];
        s1.copy_from_slice(&t1_raw[start..end]);
        s2.copy_from_slice(&t2_raw[start..end]);
        sigmoid_slice_in_place(s1);
        sigmoid_slice_in_place(s2);
        combine_two_sigs_lhs_mut(s1, s2, ms, operator);
        out.extend_from_slice(s1);
    }
    out
}

/// Computes the two-tree SLIM delta vector from pre-sigmoided tree evaluations.
///
/// Bit-exact to [`two_trees_delta`] when `sig1` and `sig2` are produced via
/// `sigmoid_slice_in_place` / `eval_logistic_into`.
#[cfg(test)]
pub(super) fn two_trees_delta_from_sigmoid(
    sig1: &[f64],
    sig2: &[f64],
    ms: f64,
    operator: SlimOperator,
) -> Vec<f64> {
    assert_eq!(
        sig1.len(),
        sig2.len(),
        "two_trees_delta_from_sigmoid requires equal slice lengths ({} != {})",
        sig1.len(),
        sig2.len()
    );
    match operator {
        SlimOperator::Sum => sig1
            .iter()
            .zip(sig2.iter())
            .map(|(&s1, &s2)| ms * (s1 - s2))
            .collect(),
        SlimOperator::Mul => sig1
            .iter()
            .zip(sig2.iter())
            .map(|(&s1, &s2)| 1.0 + ms * (s1 - s2))
            .collect(),
    }
}

/// Computes the one-tree SLIM delta vector from raw (pre-sigmoid) tree evaluations.
///
/// - When `use_sigmoid` is `true` (`SLIM+SIG1` / `SLIM*SIG1`):
///   `scaled = ms * (2.0 * sigmoid(t1) - 1.0)` (using the vectorized logistic sigmoid kernel).
/// - When `use_sigmoid` is `false` (`SLIM+ABS` / `SLIM*ABS`):
///   `scaled = ms * (1.0 - 2.0 / (1.0 + |t1|))`.
/// - `SlimOperator::Sum` returns `scaled`; `SlimOperator::Mul` returns `1.0 + scaled`.
#[must_use]
pub fn one_tree_delta(
    t1_raw: &[f64],
    ms: f64,
    operator: SlimOperator,
    use_sigmoid: bool,
) -> Vec<f64> {
    let mut out = t1_raw.to_vec();
    if use_sigmoid {
        sigmoid_slice_in_place(&mut out);
        apply_one_sig_delta_in_place(&mut out, ms, operator);
    } else {
        apply_one_abs_delta_in_place(&mut out, ms, operator);
    }
    out
}

/// Computes the one-tree sigmoid SLIM delta vector from pre-sigmoided tree evaluations.
///
/// Bit-exact to [`one_tree_delta`] with `use_sigmoid = true` when `sig` is produced via
/// `sigmoid_slice_in_place` / `eval_logistic_into`.
#[cfg(test)]
pub(super) fn one_tree_delta_from_sigmoid(
    sig: &[f64],
    ms: f64,
    operator: SlimOperator,
) -> Vec<f64> {
    match operator {
        SlimOperator::Sum => sig.iter().map(|&s| ms * (2.0 * s - 1.0)).collect(),
        SlimOperator::Mul => sig.iter().map(|&s| 1.0 + ms * (2.0 * s - 1.0)).collect(),
    }
}

/// Reduces per-block semantic vectors across blocks (`Sum` or `Mul`) and clamps to
/// `[CLAMP_MIN, CLAMP_MAX]`.
///
/// Returns an empty vector if `blocks` is empty.
///
/// # Panics
///
/// Panics if any block in `blocks` has a different length from `blocks[0]`.
#[must_use]
pub fn aggregate_slim_semantics(blocks: &[&[f64]], operator: SlimOperator) -> Vec<f64> {
    let Some((&first, rest)) = blocks.split_first() else {
        return Vec::new();
    };
    let n = first.len();
    let mut acc = first.to_vec();
    for &block in rest {
        assert_eq!(
            block.len(),
            n,
            "aggregate_slim_semantics requires equal block lengths ({} != {})",
            block.len(),
            n
        );
        accumulate_slice_in_place(&mut acc, block, operator);
    }
    clamp_slice_in_place(&mut acc, CLAMP_MIN, CLAMP_MAX);
    acc
}

/// Reduces `Arc`-backed per-block semantic vectors with an exact unclamped left-fold.
pub(super) fn aggregate_unclamped_arc(
    blocks: &[Arc<Vec<f64>>],
    operator: SlimOperator,
) -> Vec<f64> {
    let Some((first, rest)) = blocks.split_first() else {
        return Vec::new();
    };
    let n = first.len();
    let mut acc = first.as_ref().clone();
    for block in rest {
        assert_eq!(
            block.len(),
            n,
            "aggregate_unclamped_arc requires equal block lengths ({} != {})",
            block.len(),
            n
        );
        accumulate_slice_in_place(&mut acc, block, operator);
    }
    acc
}

/// Writes `src` clamped to `[CLAMP_MIN, CLAMP_MAX]` into `dst`, reusing `dst`'s allocation.
#[inline]
pub(super) fn clamp_into(src: &[f64], dst: &mut Vec<f64>) {
    dst.clear();
    dst.extend_from_slice(src);
    clamp_slice_in_place(dst, CLAMP_MIN, CLAMP_MAX);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_clamped_slice_avx2(src: &[f64], y_true: &[f64], acc: &mut TiledFitnessAcc) {
    for (yt_chunk, pred_chunk) in y_true.chunks(TILE).zip(src.chunks(TILE)) {
        acc.push_tile_avx2::<true>(yt_chunk, pred_chunk);
    }
}

/// Evaluates `metric` against `src` clamped to `[CLAMP_MIN, CLAMP_MAX]`, streaming built-in
/// metrics directly through [`TiledFitnessAcc::push_clamped_tile`] with register clamping
/// and zero temporary tile buffers.
pub(super) fn eval_clamped_slice(
    src: &[f64],
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp_buf: &mut Vec<f64>,
) -> f64 {
    assert_eq!(
        src.len(),
        y_true.len(),
        "eval_clamped_slice requires equal slice lengths ({} != {})",
        src.len(),
        y_true.len()
    );
    let n = src.len();
    if metric.supports_tiled_eval() {
        let mut acc = TiledFitnessAcc::new(metric);
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
            unsafe {
                eval_clamped_slice_avx2(src, y_true, &mut acc);
            }
            if let Some(score) = acc.finish(n) {
                return score;
            }
            clamp_into(src, clamp_buf);
            return metric.evaluate(y_true, clamp_buf);
        }
        for (yt_chunk, pred_chunk) in y_true.chunks(TILE).zip(src.chunks(TILE)) {
            acc.push_clamped_tile(yt_chunk, pred_chunk);
        }
        if let Some(score) = acc.finish(n) {
            return score;
        }
    }
    clamp_into(src, clamp_buf);
    metric.evaluate(y_true, clamp_buf)
}

/// Single-pass 0-bit-exact AVX2 fused `next_agg = parent op block` + register clamp + sq_diff.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn combine_tile_sq_diff_avx2(
    parent: *const f64,
    block: *const f64,
    y_true: *const f64,
    dst: *mut f64,
    len: usize,
    is_mul: bool,
    acc: &mut [f64; 4],
    tail: &mut f64,
) {
    use crate::functions::clamp_vec_avx2;
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
        _mm256_sub_pd,
    };
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let mut a = _mm256_loadu_pd(acc.as_ptr());
    let mut i = 0usize;
    while i + 4 <= len {
        let vp = _mm256_loadu_pd(parent.add(i));
        let vb = _mm256_loadu_pd(block.add(i));
        let vnext = if is_mul {
            _mm256_mul_pd(vp, vb)
        } else {
            _mm256_add_pd(vp, vb)
        };
        _mm256_storeu_pd(dst.add(i), vnext);
        let vd = _mm256_sub_pd(
            _mm256_loadu_pd(y_true.add(i)),
            clamp_vec_avx2(vnext, lo, hi),
        );
        a = _mm256_add_pd(a, _mm256_mul_pd(vd, vd));
        i += 4;
    }
    _mm256_storeu_pd(acc.as_mut_ptr(), a);
    while i < len {
        let s = if is_mul {
            *parent.add(i) * *block.add(i)
        } else {
            *parent.add(i) + *block.add(i)
        };
        dst.add(i).write(s);
        let d = *y_true.add(i) - s.clamp(CLAMP_MIN, CLAMP_MAX);
        *tail += d * d;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn combine_tile_write_avx2(
    parent: *const f64,
    block: *const f64,
    dst: *mut f64,
    len: usize,
    is_mul: bool,
) {
    use std::arch::x86_64::{_mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_storeu_pd};
    let mut i = 0usize;
    while i + 4 <= len {
        let vp = _mm256_loadu_pd(parent.add(i));
        let vb = _mm256_loadu_pd(block.add(i));
        let vnext = if is_mul {
            _mm256_mul_pd(vp, vb)
        } else {
            _mm256_add_pd(vp, vb)
        };
        _mm256_storeu_pd(dst.add(i), vnext);
        i += 4;
    }
    while i < len {
        let s = if is_mul {
            *parent.add(i) * *block.add(i)
        } else {
            *parent.add(i) + *block.add(i)
        };
        dst.add(i).write(s);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn combine_unclamped_and_eval_avx2(
    parent_agg: &[f64],
    block_sem: &[f64],
    operator: SlimOperator,
    y_true: &[f64],
    acc: &mut TiledFitnessAcc,
    next_agg: &mut Vec<f64>,
) {
    let n = parent_agg.len();
    let is_mul = operator == SlimOperator::Mul;
    next_agg.clear();
    next_agg.reserve(n);
    let dp = next_agg.as_mut_ptr();
    if acc.is_sq_diff() {
        let mut lanes = [0.0_f64; 4];
        let mut tail = 0.0_f64;
        combine_tile_sq_diff_avx2(
            parent_agg.as_ptr(),
            block_sem.as_ptr(),
            y_true.as_ptr(),
            dp,
            n,
            is_mul,
            &mut lanes,
            &mut tail,
        );
        next_agg.set_len(n);
        acc.add_sq_diff_lanes(lanes, tail);
        return;
    }
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        let end = start + len;
        combine_tile_write_avx2(
            parent_agg.as_ptr().add(start),
            block_sem.as_ptr().add(start),
            dp.add(start),
            len,
            is_mul,
        );
        let written = std::slice::from_raw_parts(dp.add(start), len);
        acc.push_tile_avx2::<true>(&y_true[start..end], written);
        start = end;
    }
    next_agg.set_len(n);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn combine_in_place_and_eval_avx2(
    agg: &mut [f64],
    block_sem: &[f64],
    operator: SlimOperator,
    y_true: &[f64],
    acc: &mut TiledFitnessAcc,
) {
    let n = agg.len();
    let is_mul = operator == SlimOperator::Mul;
    let ap = agg.as_mut_ptr();
    if acc.is_sq_diff() {
        let mut lanes = [0.0_f64; 4];
        let mut tail = 0.0_f64;
        combine_tile_sq_diff_avx2(
            ap,
            block_sem.as_ptr(),
            y_true.as_ptr(),
            ap,
            n,
            is_mul,
            &mut lanes,
            &mut tail,
        );
        acc.add_sq_diff_lanes(lanes, tail);
        return;
    }
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        let end = start + len;
        let tile_ptr = ap.add(start);
        combine_tile_write_avx2(
            tile_ptr,
            block_sem.as_ptr().add(start),
            tile_ptr,
            len,
            is_mul,
        );
        // Derive the read-only slice from `ap` so Stacked/Tree Borrows keeps `ap` valid for subsequent tiles.
        let written = std::slice::from_raw_parts(tile_ptr, len);
        acc.push_tile_avx2::<true>(&y_true[start..end], written);
        start = end;
    }
}

/// Incremental left-fold step writing into a recycled or in-place [`AggTarget`].
pub(super) fn combine_unclamped_and_eval_into(
    target: AggTarget<'_>,
    block_sem: &[f64],
    operator: SlimOperator,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp_buf: &mut Vec<f64>,
) -> (Vec<f64>, f64) {
    let n = block_sem.len();
    assert_eq!(
        n,
        y_true.len(),
        "combine_unclamped_and_eval requires matching target length ({} != {})",
        n,
        y_true.len()
    );

    match target {
        AggTarget::InPlace(mut agg) => {
            assert_eq!(
                agg.len(),
                n,
                "combine_unclamped_and_eval requires equal slice lengths ({} != {})",
                agg.len(),
                n
            );
            if metric.supports_tiled_eval() {
                let mut acc = TiledFitnessAcc::new(metric);
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma() {
                    // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
                    unsafe {
                        combine_in_place_and_eval_avx2(
                            &mut agg, block_sem, operator, y_true, &mut acc,
                        );
                    }
                    let score = acc.finish(n).unwrap_or_else(|| {
                        clamp_into(&agg, clamp_buf);
                        metric.evaluate(y_true, clamp_buf)
                    });
                    return (agg, score);
                }
                for chunk_start in (0..n).step_by(TILE) {
                    let end = (chunk_start + TILE).min(n);
                    accumulate_slice_in_place_inner(
                        &mut agg[chunk_start..end],
                        &block_sem[chunk_start..end],
                        operator,
                    );
                    acc.push_clamped_tile(&y_true[chunk_start..end], &agg[chunk_start..end]);
                }
                let score = acc.finish(n).unwrap_or_else(|| {
                    clamp_into(&agg, clamp_buf);
                    metric.evaluate(y_true, clamp_buf)
                });
                return (agg, score);
            }
            accumulate_slice_in_place(&mut agg, block_sem, operator);
            clamp_into(&agg, clamp_buf);
            let score = metric.evaluate(y_true, clamp_buf);
            (agg, score)
        }
        AggTarget::OutOfPlace {
            parent: parent_agg,
            out: mut next_agg,
        } => {
            assert_eq!(
                parent_agg.len(),
                n,
                "combine_unclamped_and_eval requires equal slice lengths ({} != {})",
                parent_agg.len(),
                n
            );
            if metric.supports_tiled_eval() {
                let mut acc = TiledFitnessAcc::new(metric);
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma() {
                    // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
                    unsafe {
                        combine_unclamped_and_eval_avx2(
                            parent_agg,
                            block_sem,
                            operator,
                            y_true,
                            &mut acc,
                            &mut next_agg,
                        );
                    }
                    let score = acc.finish(n).unwrap_or_else(|| {
                        clamp_into(&next_agg, clamp_buf);
                        metric.evaluate(y_true, clamp_buf)
                    });
                    return (next_agg, score);
                }
                next_agg.clear();
                next_agg.reserve(n);
                for chunk_start in (0..n).step_by(TILE) {
                    let end = (chunk_start + TILE).min(n);
                    let p_slice = &parent_agg[chunk_start..end];
                    let b_slice = &block_sem[chunk_start..end];
                    match operator {
                        SlimOperator::Sum => {
                            next_agg
                                .extend(p_slice.iter().zip(b_slice.iter()).map(|(&p, &b)| p + b));
                        }
                        SlimOperator::Mul => {
                            next_agg
                                .extend(p_slice.iter().zip(b_slice.iter()).map(|(&p, &b)| p * b));
                        }
                    }
                    acc.push_clamped_tile(&y_true[chunk_start..end], &next_agg[chunk_start..end]);
                }
                let score = acc.finish(n).unwrap_or_else(|| {
                    clamp_into(&next_agg, clamp_buf);
                    metric.evaluate(y_true, clamp_buf)
                });
                return (next_agg, score);
            }
            next_agg.clear();
            next_agg.reserve(n);
            match operator {
                SlimOperator::Sum => {
                    next_agg.extend(
                        parent_agg
                            .iter()
                            .zip(block_sem.iter())
                            .map(|(&p, &b)| p + b),
                    );
                }
                SlimOperator::Mul => {
                    next_agg.extend(
                        parent_agg
                            .iter()
                            .zip(block_sem.iter())
                            .map(|(&p, &b)| p * b),
                    );
                }
            }
            clamp_into(&next_agg, clamp_buf);
            let score = metric.evaluate(y_true, clamp_buf);
            (next_agg, score)
        }
    }
}

/// Performs one incremental left-fold step `parent_agg[i] op block_sem[i]` and evaluates
/// `metric` on the clamped predictions in L1-hot chunks.
pub(super) fn combine_unclamped_and_eval(
    parent_agg: &[f64],
    block_sem: &[f64],
    operator: SlimOperator,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp_buf: &mut Vec<f64>,
) -> (Vec<f64>, f64) {
    let out = Vec::with_capacity(parent_agg.len());
    combine_unclamped_and_eval_into(
        AggTarget::OutOfPlace {
            parent: parent_agg,
            out,
        },
        block_sem,
        operator,
        y_true,
        metric,
        clamp_buf,
    )
}

/// Single-pass L1-tiled fused SLIM block evaluation + optional `block_sem` materialization +
/// `parent_agg` combination (out-of-place recycled or single-consumer in-place) + fitness scoring.
///
/// Eliminates full-`N` `sig1`/`sig2`/`tmp_buf` DRAM round-trips on cache misses while preserving
/// 0.0 ULP bit-exact parity with separate evaluation.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_block_and_inflate_fused(
    block: &SlimBlock,
    t1_src: DeltaTreeSource<'_>,
    t2_src: Option<DeltaTreeSource<'_>>,
    x_train: &Matrix,
    y_train: &[f64],
    metric: &PreparedMetric<'_>,
    target: AggTarget<'_>,
    mut out_block_sem: Option<Vec<f64>>,
    scratch: &mut EvalScratch,
    clamp_buf: &mut Vec<f64>,
) -> Result<(Vec<f64>, Option<Vec<f64>>, f64)> {
    let n = x_train.n_rows();
    let n_cols = x_train.n_cols();
    assert_eq!(n, y_train.len(), "y_train length must match x_train rows");

    let (ms, operator, is_two_tree, use_sigmoid, c1, c2, same_expr) = match block {
        SlimBlock::TwoTreeDelta {
            tree1,
            tree2,
            ms,
            operator,
        } => {
            scratch.clear_ops();
            let c1 = match t1_src {
                DeltaTreeSource::Cached(s) => CompiledDeltaSource::Cached(s),
                DeltaTreeSource::Expr(e) => {
                    CompiledDeltaSource::Compiled(scratch.compile_append(e, n_cols, true)?)
                }
            };
            let same_expr = matches!(
                (t1_src, t2_src),
                (DeltaTreeSource::Expr(_), Some(DeltaTreeSource::Expr(_)))
            ) && ExprKey::from_ref(tree1) == ExprKey::from_ref(tree2);
            let c2 = if same_expr {
                c1
            } else {
                match t2_src.expect("TwoTreeDelta requires t2_src") {
                    DeltaTreeSource::Cached(s) => CompiledDeltaSource::Cached(s),
                    DeltaTreeSource::Expr(e) => {
                        CompiledDeltaSource::Compiled(scratch.compile_append(e, n_cols, true)?)
                    }
                }
            };
            let slots = c1.stack_slots().max(c2.stack_slots() + 1).max(2);
            scratch.ensure_tile_stack_pub(slots);
            (*ms, *operator, true, true, c1, Some(c2), same_expr)
        }
        SlimBlock::OneTreeDelta {
            ms,
            operator,
            sigmoid,
            ..
        } => {
            scratch.clear_ops();
            let c1 = match t1_src {
                DeltaTreeSource::Cached(s) => CompiledDeltaSource::Cached(s),
                DeltaTreeSource::Expr(e) => {
                    CompiledDeltaSource::Compiled(scratch.compile_append(e, n_cols, *sigmoid)?)
                }
            };
            scratch.ensure_tile_stack_pub(c1.stack_slots().max(1));
            (*ms, *operator, false, *sigmoid, c1, None, false)
        }
        SlimBlock::Base(_) => {
            unreachable!("eval_block_and_inflate_fused is only called for delta blocks")
        }
    };

    if let Some(ref mut b_out) = out_block_sem {
        b_out.clear();
        b_out.reserve(n);
    }

    let (ops, stack) = scratch.ops_and_stack();
    let supports_tiled = metric.supports_tiled_eval();
    let mut acc = TiledFitnessAcc::new(metric);

    let next_agg = match target {
        AggTarget::InPlace(mut agg) => {
            assert_eq!(agg.len(), n);
            #[cfg(target_arch = "x86_64")]
            let done_avx2 = if has_avx2_fma() {
                // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
                unsafe {
                    run_fused_inflate_loop_avx2(
                        c1,
                        c2,
                        same_expr,
                        is_two_tree,
                        use_sigmoid,
                        ms,
                        operator,
                        ops,
                        x_train,
                        y_train,
                        None,
                        &mut agg,
                        out_block_sem.as_mut(),
                        supports_tiled.then_some(&mut acc),
                        stack,
                    );
                }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done_avx2 = false;

            if !done_avx2 {
                run_fused_inflate_loop_scalar(
                    c1,
                    c2,
                    same_expr,
                    is_two_tree,
                    use_sigmoid,
                    ms,
                    operator,
                    ops,
                    x_train,
                    y_train,
                    None,
                    &mut agg,
                    out_block_sem.as_mut(),
                    supports_tiled.then_some(&mut acc),
                    stack,
                );
            }
            agg
        }
        AggTarget::OutOfPlace {
            parent,
            out: mut out_agg,
        } => {
            assert_eq!(parent.len(), n);
            out_agg.clear();
            out_agg.reserve(n);
            #[cfg(target_arch = "x86_64")]
            let done_avx2 = if has_avx2_fma() {
                // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
                unsafe {
                    run_fused_inflate_loop_avx2(
                        c1,
                        c2,
                        same_expr,
                        is_two_tree,
                        use_sigmoid,
                        ms,
                        operator,
                        ops,
                        x_train,
                        y_train,
                        Some(parent),
                        &mut out_agg,
                        out_block_sem.as_mut(),
                        supports_tiled.then_some(&mut acc),
                        stack,
                    );
                }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done_avx2 = false;

            if !done_avx2 {
                run_fused_inflate_loop_scalar(
                    c1,
                    c2,
                    same_expr,
                    is_two_tree,
                    use_sigmoid,
                    ms,
                    operator,
                    ops,
                    x_train,
                    y_train,
                    Some(parent),
                    &mut out_agg,
                    out_block_sem.as_mut(),
                    supports_tiled.then_some(&mut acc),
                    stack,
                );
            }
            out_agg
        }
    };

    let score = if supports_tiled {
        acc.finish(n).unwrap_or_else(|| {
            clamp_into(&next_agg, clamp_buf);
            metric.evaluate(y_train, clamp_buf)
        })
    } else {
        clamp_into(&next_agg, clamp_buf);
        metric.evaluate(y_train, clamp_buf)
    };
    Ok((next_agg, out_block_sem, score))
}

#[allow(clippy::too_many_arguments)]
fn run_fused_inflate_loop_scalar(
    c1: CompiledDeltaSource<'_>,
    c2: Option<CompiledDeltaSource<'_>>,
    same_expr: bool,
    is_two_tree: bool,
    use_sigmoid: bool,
    ms: f64,
    operator: SlimOperator,
    ops: &[RpnOp],
    x: &Matrix,
    y_true: &[f64],
    parent_opt: Option<&[f64]>,
    out_agg: &mut Vec<f64>,
    mut out_block_sem: Option<&mut Vec<f64>>,
    mut acc_opt: Option<&mut TiledFitnessAcc>,
    stack: &mut [AlignedTile],
) {
    let n = x.n_rows();
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        let end = start + len;
        let delta: &[f64] = if is_two_tree {
            match (c1, c2.expect("two tree c2")) {
                (CompiledDeltaSource::Cached(s1), CompiledDeltaSource::Cached(s2)) => {
                    let dst = &mut stack[0].0[..len];
                    for i in 0..len {
                        let sc = ms * (s1[start + i] - s2[start + i]);
                        dst[i] = if operator == SlimOperator::Mul {
                            1.0 + sc
                        } else {
                            sc
                        };
                    }
                    &stack[0].0[..len]
                }
                (CompiledDeltaSource::Cached(s1), CompiledDeltaSource::Compiled(cs2)) => {
                    let t2 = eval_compiled_slice_into_tile(cs2, ops, x, start, len, stack);
                    if !matches!(cs2, CompiledSlice::Const(_)) {
                        sigmoid_slice_in_place(t2);
                    }
                    combine_two_sigs_rhs_mut(&s1[start..end], t2, ms, operator);
                    &stack[0].0[..len]
                }
                (CompiledDeltaSource::Compiled(cs1), CompiledDeltaSource::Cached(s2)) => {
                    let t1 = eval_compiled_slice_into_tile(cs1, ops, x, start, len, stack);
                    if !matches!(cs1, CompiledSlice::Const(_)) {
                        sigmoid_slice_in_place(t1);
                    }
                    combine_two_sigs_lhs_mut_inner(t1, &s2[start..end], ms, operator);
                    &stack[0].0[..len]
                }
                (CompiledDeltaSource::Compiled(cs1), CompiledDeltaSource::Compiled(cs2)) => {
                    eval_two_tree_delta_tile_scalar(
                        cs1, cs2, same_expr, ms, operator, ops, x, start, len, stack,
                    )
                }
            }
        } else {
            match c1 {
                CompiledDeltaSource::Cached(s1) => {
                    let dst = &mut stack[0].0[..len];
                    dst.copy_from_slice(&s1[start..end]);
                    if use_sigmoid {
                        apply_one_sig_delta_in_place(dst, ms, operator);
                    } else {
                        apply_one_abs_delta_in_place(dst, ms, operator);
                    }
                    &stack[0].0[..len]
                }
                CompiledDeltaSource::Compiled(cs1) => eval_one_tree_delta_tile_scalar(
                    cs1,
                    ms,
                    operator,
                    use_sigmoid,
                    ops,
                    x,
                    start,
                    len,
                    stack,
                ),
            }
        };

        if let Some(ref mut b_out) = out_block_sem {
            b_out.extend_from_slice(delta);
        }

        if let Some(parent) = parent_opt {
            let p_slice = &parent[start..end];
            match operator {
                SlimOperator::Sum => {
                    out_agg.extend(p_slice.iter().zip(delta.iter()).map(|(&p, &d)| p + d));
                }
                SlimOperator::Mul => {
                    out_agg.extend(p_slice.iter().zip(delta.iter()).map(|(&p, &d)| p * d));
                }
            }
        } else {
            accumulate_slice_in_place_inner(&mut out_agg[start..end], delta, operator);
        }
        if let Some(ref mut acc) = acc_opt {
            acc.push_clamped_tile(&y_true[start..end], &out_agg[start..end]);
        }
        start = end;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_fused_inflate_loop_avx2(
    c1: CompiledDeltaSource<'_>,
    c2: Option<CompiledDeltaSource<'_>>,
    same_expr: bool,
    is_two_tree: bool,
    use_sigmoid: bool,
    ms: f64,
    operator: SlimOperator,
    ops: &[RpnOp],
    x: &Matrix,
    y_true: &[f64],
    parent_opt: Option<&[f64]>,
    out_agg: &mut Vec<f64>,
    mut out_block_sem: Option<&mut Vec<f64>>,
    mut acc_opt: Option<&mut TiledFitnessAcc>,
    stack: &mut [AlignedTile],
) {
    let n = x.n_rows();
    let is_mul = operator == SlimOperator::Mul;
    let use_sq_diff = acc_opt.as_ref().is_some_and(|a| a.is_sq_diff());
    let mut sq_lanes = [0.0_f64; 4];
    let mut sq_tail = 0.0_f64;

    let out_ptr = out_agg.as_mut_ptr();
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        let end = start + len;
        let delta: &[f64] = if is_two_tree {
            match (c1, c2.expect("two tree c2")) {
                (CompiledDeltaSource::Cached(s1), CompiledDeltaSource::Cached(s2)) => {
                    combine_two_sigs_into_ptr_avx2(
                        s1[start..end].as_ptr(),
                        s2[start..end].as_ptr(),
                        stack[0].0.as_mut_ptr(),
                        len,
                        ms,
                        operator,
                    );
                    &stack[0].0[..len]
                }
                (CompiledDeltaSource::Cached(s1), CompiledDeltaSource::Compiled(cs2)) => {
                    let t2 = eval_compiled_slice_into_tile_avx2(cs2, ops, x, start, len, stack);
                    if !matches!(cs2, CompiledSlice::Const(_)) {
                        sigmoid_slice_avx2_fma(t2);
                    }
                    combine_two_sigs_rhs_mut_avx2(&s1[start..end], t2, ms, operator);
                    &stack[0].0[..len]
                }
                (CompiledDeltaSource::Compiled(cs1), CompiledDeltaSource::Cached(s2)) => {
                    let t1 = eval_compiled_slice_into_tile_avx2(cs1, ops, x, start, len, stack);
                    if !matches!(cs1, CompiledSlice::Const(_)) {
                        sigmoid_slice_avx2_fma(t1);
                    }
                    combine_two_sigs_lhs_mut_avx2(t1, &s2[start..end], ms, operator);
                    &stack[0].0[..len]
                }
                (CompiledDeltaSource::Compiled(cs1), CompiledDeltaSource::Compiled(cs2)) => {
                    eval_two_tree_delta_tile_avx2(
                        cs1, cs2, same_expr, ms, operator, ops, x, start, len, stack,
                    )
                }
            }
        } else {
            match c1 {
                CompiledDeltaSource::Cached(s1) => {
                    let dst = &mut stack[0].0[..len];
                    dst.copy_from_slice(&s1[start..end]);
                    if use_sigmoid {
                        apply_one_sig_delta_in_place_avx2(dst, ms, operator);
                    } else {
                        apply_one_abs_delta_in_place_avx2(dst, ms, operator);
                    }
                    &stack[0].0[..len]
                }
                CompiledDeltaSource::Compiled(cs1) => eval_one_tree_delta_tile_avx2(
                    cs1,
                    ms,
                    operator,
                    use_sigmoid,
                    ops,
                    x,
                    start,
                    len,
                    stack,
                ),
            }
        };

        if let Some(ref mut b_out) = out_block_sem {
            b_out.extend_from_slice(delta);
        }

        let parent_ptr = match parent_opt {
            Some(p) => p.as_ptr().add(start),
            None => out_ptr.add(start) as *const f64,
        };
        let dst_ptr = out_ptr.add(start);
        if use_sq_diff {
            combine_tile_sq_diff_avx2(
                parent_ptr,
                delta.as_ptr(),
                y_true.as_ptr().add(start),
                dst_ptr,
                len,
                is_mul,
                &mut sq_lanes,
                &mut sq_tail,
            );
        } else {
            combine_tile_write_avx2(parent_ptr, delta.as_ptr(), dst_ptr, len, is_mul);
            if let Some(ref mut acc) = acc_opt {
                let written = std::slice::from_raw_parts(dst_ptr, len);
                acc.push_tile_avx2::<true>(&y_true[start..end], written);
            }
        }
        start = end;
    }
    if parent_opt.is_some() {
        out_agg.set_len(n);
    }
    if use_sq_diff {
        if let Some(acc) = acc_opt {
            acc.add_sq_diff_lanes(sq_lanes, sq_tail);
        }
    }
}

/// Evaluates a SLIM delta block into recycled `out` using pre-resolved cached/shared tree
/// semantics where available and L1-tiled inline evaluation on misses.
pub(super) fn eval_delta_block_from_sources_into(
    block: &SlimBlock,
    t1_src: DeltaTreeSource<'_>,
    t2_src: Option<DeltaTreeSource<'_>>,
    x_train: &Matrix,
    scratch: &mut EvalScratch,
    out: &mut Vec<f64>,
) -> Result<()> {
    let n = x_train.n_rows();
    let mut dummy_tmp = Vec::new();
    match block {
        SlimBlock::TwoTreeDelta {
            tree1,
            tree2,
            ms,
            operator,
        } => match (t1_src, t2_src.expect("TwoTreeDelta requires t2_src")) {
            (DeltaTreeSource::Cached(s1), DeltaTreeSource::Cached(s2)) => {
                assert_eq!(
                    s1.len(),
                    n,
                    "eval_delta_block_from_sources_into: s1 length ({}) != x rows ({n})",
                    s1.len()
                );
                assert_eq!(
                    s2.len(),
                    n,
                    "eval_delta_block_from_sources_into: s2 length ({}) != x rows ({n})",
                    s2.len()
                );
                out.clear();
                out.reserve(n);
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma() {
                    // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA; s1.len() == s2.len() == n
                    // and out.capacity() >= n; combine_two_sigs_into_ptr_avx2 initializes all n slots via raw pointer.
                    unsafe {
                        combine_two_sigs_into_ptr_avx2(
                            s1.as_ptr(),
                            s2.as_ptr(),
                            out.as_mut_ptr(),
                            n,
                            *ms,
                            *operator,
                        );
                        out.set_len(n);
                    }
                    return Ok(());
                }
                match operator {
                    SlimOperator::Sum => {
                        out.extend(s1.iter().zip(s2.iter()).map(|(&a, &b)| *ms * (a - b)));
                    }
                    SlimOperator::Mul => {
                        out.extend(s1.iter().zip(s2.iter()).map(|(&a, &b)| 1.0 + *ms * (a - b)));
                    }
                }
                Ok(())
            }
            (DeltaTreeSource::Cached(s1), DeltaTreeSource::Expr(_)) => {
                tree2.eval_logistic_into(x_train, scratch, out)?;
                combine_two_sigs_rhs_mut(s1, out, *ms, *operator);
                Ok(())
            }
            (DeltaTreeSource::Expr(_), DeltaTreeSource::Cached(s2)) => {
                tree1.eval_logistic_into(x_train, scratch, out)?;
                combine_two_sigs_lhs_mut(out, s2, *ms, *operator);
                Ok(())
            }
            (DeltaTreeSource::Expr(_), DeltaTreeSource::Expr(_)) => {
                block.eval_into(x_train, scratch, out, &mut dummy_tmp)
            }
        },
        SlimBlock::OneTreeDelta {
            ms,
            operator,
            sigmoid,
            ..
        } => match t1_src {
            DeltaTreeSource::Cached(s1) => {
                out.clear();
                out.extend_from_slice(s1);
                if *sigmoid {
                    apply_one_sig_delta_in_place(out, *ms, *operator);
                } else {
                    apply_one_abs_delta_in_place(out, *ms, *operator);
                }
                Ok(())
            }
            DeltaTreeSource::Expr(_) => block.eval_into(x_train, scratch, out, &mut dummy_tmp),
        },
        SlimBlock::Base(_) => block.eval_into(x_train, scratch, out, &mut dummy_tmp),
    }
}

/// Single-pass 0-bit-exact AVX2 fused `s = a_star * h; next_agg = parent_agg + s` + clamped
/// squared-error accumulation (used by `FittedInflate` to eliminate `scaled_sem` allocation).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn combine_scaled_sum_and_eval_avx2(
    parent_agg: &[f64],
    h: &mut [f64],
    a_star: f64,
    scale_h_in_place: bool,
    y_true: &[f64],
    acc: &mut TiledFitnessAcc,
    out_agg: &mut Vec<f64>,
) {
    use crate::functions::clamp_vec_avx2;
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd, _mm256_sub_pd,
    };
    let n = parent_agg.len();
    out_agg.clear();
    out_agg.reserve(n);
    let pp = parent_agg.as_ptr();
    let hp = h.as_mut_ptr();
    let yp = y_true.as_ptr();
    let dp = out_agg.as_mut_ptr();
    let va = _mm256_set1_pd(a_star);
    if acc.is_sq_diff() {
        let lo = _mm256_set1_pd(CLAMP_MIN);
        let hi = _mm256_set1_pd(CLAMP_MAX);
        let mut sum = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 4 <= n {
            let vh = _mm256_loadu_pd(hp.add(i));
            let vs = _mm256_mul_pd(va, vh);
            if scale_h_in_place {
                _mm256_storeu_pd(hp.add(i), vs);
            }
            let vnext = _mm256_add_pd(_mm256_loadu_pd(pp.add(i)), vs);
            _mm256_storeu_pd(dp.add(i), vnext);
            let vd = _mm256_sub_pd(_mm256_loadu_pd(yp.add(i)), clamp_vec_avx2(vnext, lo, hi));
            sum = _mm256_add_pd(sum, _mm256_mul_pd(vd, vd));
            i += 4;
        }
        let mut lanes = [0.0_f64; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), sum);
        let mut tail = 0.0_f64;
        while i < n {
            let s = a_star * *hp.add(i);
            if scale_h_in_place {
                *hp.add(i) = s;
            }
            let next = *pp.add(i) + s;
            dp.add(i).write(next);
            let d = *yp.add(i) - next.clamp(CLAMP_MIN, CLAMP_MAX);
            tail += d * d;
            i += 1;
        }
        out_agg.set_len(n);
        acc.add_sq_diff_lanes(lanes, tail);
        return;
    }
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        let end = start + len;
        let mut i = start;
        while i + 4 <= end {
            let vh = _mm256_loadu_pd(hp.add(i));
            let vs = _mm256_mul_pd(va, vh);
            if scale_h_in_place {
                _mm256_storeu_pd(hp.add(i), vs);
            }
            _mm256_storeu_pd(dp.add(i), _mm256_add_pd(_mm256_loadu_pd(pp.add(i)), vs));
            i += 4;
        }
        while i < end {
            let s = a_star * *hp.add(i);
            if scale_h_in_place {
                *hp.add(i) = s;
            }
            dp.add(i).write(*pp.add(i) + s);
            i += 1;
        }
        let written = std::slice::from_raw_parts(dp.add(start), len);
        acc.push_tile_avx2::<true>(&y_true[start..end], written);
        start = end;
    }
    out_agg.set_len(n);
}

/// Fused additive step application `out_agg[i] = parent_agg[i] + a_star * h[i]` with optional
/// in-place scaling of `h` and L1-tiled clamped fitness scoring (0.0 ULP bit-exact).
#[allow(clippy::too_many_arguments)]
pub(super) fn combine_scaled_sum_and_eval_into(
    parent_agg: &[f64],
    h: &mut [f64],
    a_star: f64,
    scale_h_in_place: bool,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    out_agg: &mut Vec<f64>,
    clamp_buf: &mut Vec<f64>,
) -> f64 {
    let n = parent_agg.len();
    assert_eq!(n, h.len());
    assert_eq!(n, y_true.len());
    if metric.supports_tiled_eval() {
        let mut acc = TiledFitnessAcc::new(metric);
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
            unsafe {
                combine_scaled_sum_and_eval_avx2(
                    parent_agg,
                    h,
                    a_star,
                    scale_h_in_place,
                    y_true,
                    &mut acc,
                    out_agg,
                );
            }
            return acc.finish(n).unwrap_or_else(|| {
                clamp_into(out_agg, clamp_buf);
                metric.evaluate(y_true, clamp_buf)
            });
        }
        out_agg.clear();
        out_agg.reserve(n);
        for chunk_start in (0..n).step_by(TILE) {
            let end = (chunk_start + TILE).min(n);
            for i in chunk_start..end {
                let s = a_star * h[i];
                if scale_h_in_place {
                    h[i] = s;
                }
                out_agg.push(parent_agg[i] + s);
            }
            acc.push_clamped_tile(&y_true[chunk_start..end], &out_agg[chunk_start..end]);
        }
        return acc.finish(n).unwrap_or_else(|| {
            clamp_into(out_agg, clamp_buf);
            metric.evaluate(y_true, clamp_buf)
        });
    }
    out_agg.clear();
    out_agg.reserve(n);
    for i in 0..n {
        let s = a_star * h[i];
        if scale_h_in_place {
            h[i] = s;
        }
        out_agg.push(parent_agg[i] + s);
    }
    clamp_into(out_agg, clamp_buf);
    metric.evaluate(y_true, clamp_buf)
}

/// Scales `slice` in place by `factor` (`v = factor * v`).
#[inline]
pub(super) fn scale_slice_in_place(slice: &mut [f64], factor: f64) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            scale_slice_in_place_avx2(slice, factor);
        }
        return;
    }
    for v in slice {
        *v *= factor;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn scale_slice_in_place_avx2(slice: &mut [f64], factor: f64) {
    use std::arch::x86_64::{_mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd};
    let n = slice.len();
    let ptr = slice.as_mut_ptr();
    let vf = _mm256_set1_pd(factor);
    let mut i = 0usize;
    while i + 4 <= n {
        _mm256_storeu_pd(ptr.add(i), _mm256_mul_pd(vf, _mm256_loadu_pd(ptr.add(i))));
        i += 4;
    }
    while i < n {
        *ptr.add(i) = factor * *ptr.add(i);
        i += 1;
    }
}

/// Single-pass 0-bit-exact AVX2 guarded deflate `d = p - r` + sq_diff (omits no-op clamp since
/// `|p| <= 1e8 && |r| <= 1e8 => |p - r| <= 2e8 << CLAMP_MAX`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn subtract_guarded_and_eval_avx2(
    parent_ptr: *const f64,
    removed_ptr: *const f64,
    y_true: &[f64],
    dst_ptr: *mut f64,
    n: usize,
    acc_opt: Option<&mut TiledFitnessAcc>,
) -> bool {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_and_pd, _mm256_andnot_pd, _mm256_cmp_pd, _mm256_loadu_pd,
        _mm256_movemask_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd,
        _mm256_sub_pd, _CMP_EQ_OQ, _CMP_LE_OQ,
    };
    let sign_mask = _mm256_set1_pd(-0.0_f64);
    let max_abs = _mm256_set1_pd(FAST_DEFLATE_MAX_ABS);
    let all_ones = _mm256_cmp_pd::<_CMP_EQ_OQ>(max_abs, max_abs);

    if let Some(acc) = acc_opt {
        if acc.is_sq_diff() {
            let yp = y_true.as_ptr();
            let mut ok = all_ones;
            let mut va = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 4 <= n {
                let vp = _mm256_loadu_pd(parent_ptr.add(i));
                let vr = _mm256_loadu_pd(removed_ptr.add(i));
                let ok_v = _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_andnot_pd(sign_mask, vp), max_abs),
                    _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_andnot_pd(sign_mask, vr), max_abs),
                );
                ok = _mm256_and_pd(ok, ok_v);
                let d = _mm256_sub_pd(vp, vr);
                _mm256_storeu_pd(dst_ptr.add(i), d);
                let e = _mm256_sub_pd(_mm256_loadu_pd(yp.add(i)), d);
                va = _mm256_add_pd(va, _mm256_mul_pd(e, e));
                i += 4;
            }
            if _mm256_movemask_pd(ok) != 0xF {
                return false;
            }
            let mut lanes = [0.0_f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), va);
            let mut tail = 0.0_f64;
            while i < n {
                let (p, r) = (*parent_ptr.add(i), *removed_ptr.add(i));
                if !(p.abs() <= FAST_DEFLATE_MAX_ABS && r.abs() <= FAST_DEFLATE_MAX_ABS) {
                    return false;
                }
                let d = p - r;
                dst_ptr.add(i).write(d);
                let e = *yp.add(i) - d;
                tail += e * e;
                i += 1;
            }
            acc.add_sq_diff_lanes(lanes, tail);
            return true;
        }
        let mut start = 0;
        while start < n {
            let len = (n - start).min(TILE);
            let end = start + len;
            let mut ok = all_ones;
            let mut i = start;
            while i + 4 <= end {
                let vp = _mm256_loadu_pd(parent_ptr.add(i));
                let vr = _mm256_loadu_pd(removed_ptr.add(i));
                let ok_v = _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_andnot_pd(sign_mask, vp), max_abs),
                    _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_andnot_pd(sign_mask, vr), max_abs),
                );
                ok = _mm256_and_pd(ok, ok_v);
                _mm256_storeu_pd(dst_ptr.add(i), _mm256_sub_pd(vp, vr));
                i += 4;
            }
            if _mm256_movemask_pd(ok) != 0xF {
                return false;
            }
            while i < end {
                let (p, r) = (*parent_ptr.add(i), *removed_ptr.add(i));
                if !(p.abs() <= FAST_DEFLATE_MAX_ABS && r.abs() <= FAST_DEFLATE_MAX_ABS) {
                    return false;
                }
                dst_ptr.add(i).write(p - r);
                i += 1;
            }
            let written = std::slice::from_raw_parts(dst_ptr.add(start), len);
            acc.push_tile_avx2::<false>(&y_true[start..end], written);
            start = end;
        }
        return true;
    }

    let mut ok = all_ones;
    let mut i = 0usize;
    while i + 4 <= n {
        let vp = _mm256_loadu_pd(parent_ptr.add(i));
        let vr = _mm256_loadu_pd(removed_ptr.add(i));
        let ok_v = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_andnot_pd(sign_mask, vp), max_abs),
            _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_andnot_pd(sign_mask, vr), max_abs),
        );
        ok = _mm256_and_pd(ok, ok_v);
        _mm256_storeu_pd(dst_ptr.add(i), _mm256_sub_pd(vp, vr));
        i += 4;
    }
    if _mm256_movemask_pd(ok) != 0xF {
        return false;
    }
    while i < n {
        let (p, r) = (*parent_ptr.add(i), *removed_ptr.add(i));
        if !(p.abs() <= FAST_DEFLATE_MAX_ABS && r.abs() <= FAST_DEFLATE_MAX_ABS) {
            return false;
        }
        dst_ptr.add(i).write(p - r);
        i += 1;
    }
    true
}

/// Incremental additive deflate writing into a recycled or in-place [`AggTarget`].
///
/// On guard failure, returns `Err(reusable_buf)` so the caller can immediately reuse the exact
/// same buffer for [`aggregate_unclamped_and_eval_into`] with zero extra allocation!
pub(super) fn subtract_unclamped_and_eval_into(
    target: AggTarget<'_>,
    removed_sem: &[f64],
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp_buf: &mut Vec<f64>,
) -> std::result::Result<(Vec<f64>, f64), Vec<f64>> {
    let n = removed_sem.len();
    assert_eq!(
        n,
        y_true.len(),
        "subtract_unclamped_and_eval requires matching target length ({} != {})",
        n,
        y_true.len()
    );
    let supports_tiled = metric.supports_tiled_eval();
    let mut acc = TiledFitnessAcc::new(metric);

    let (ok, next_agg) = match target {
        AggTarget::InPlace(mut agg) => {
            assert_eq!(
                agg.len(),
                n,
                "subtract_unclamped_and_eval requires equal slice lengths ({} != {})",
                agg.len(),
                n
            );
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA; derive both pointers
                // from a single `as_mut_ptr()` to satisfy Stacked/Tree Borrows aliasing rules.
                let agg_ptr = agg.as_mut_ptr();
                let ok = unsafe {
                    subtract_guarded_and_eval_avx2(
                        agg_ptr as *const f64,
                        removed_sem.as_ptr(),
                        y_true,
                        agg_ptr,
                        n,
                        supports_tiled.then_some(&mut acc),
                    )
                };
                (ok, agg)
            } else {
                let mut ok = true;
                for chunk_start in (0..n).step_by(TILE) {
                    let end = (chunk_start + TILE).min(n);
                    let mut tile_ok = true;
                    for (p, &r) in agg[chunk_start..end]
                        .iter_mut()
                        .zip(&removed_sem[chunk_start..end])
                    {
                        let pv = *p;
                        if !(pv.abs() <= FAST_DEFLATE_MAX_ABS && r.abs() <= FAST_DEFLATE_MAX_ABS) {
                            tile_ok = false;
                        }
                        *p = pv - r;
                    }
                    if !tile_ok {
                        ok = false;
                        break;
                    }
                    if supports_tiled {
                        acc.push_clamped_tile(&y_true[chunk_start..end], &agg[chunk_start..end]);
                    }
                }
                (ok, agg)
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut ok = true;
                for chunk_start in (0..n).step_by(TILE) {
                    let end = (chunk_start + TILE).min(n);
                    let mut tile_ok = true;
                    for (p, &r) in agg[chunk_start..end]
                        .iter_mut()
                        .zip(&removed_sem[chunk_start..end])
                    {
                        let pv = *p;
                        if !(pv.abs() <= FAST_DEFLATE_MAX_ABS && r.abs() <= FAST_DEFLATE_MAX_ABS) {
                            tile_ok = false;
                        }
                        *p = pv - r;
                    }
                    if !tile_ok {
                        ok = false;
                        break;
                    }
                    if supports_tiled {
                        acc.push_clamped_tile(&y_true[chunk_start..end], &agg[chunk_start..end]);
                    }
                }
                (ok, agg)
            }
        }
        AggTarget::OutOfPlace {
            parent: parent_agg,
            out: mut out_agg,
        } => {
            assert_eq!(
                parent_agg.len(),
                n,
                "subtract_unclamped_and_eval requires equal slice lengths ({} != {})",
                parent_agg.len(),
                n
            );
            out_agg.clear();
            out_agg.reserve(n);
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA; `set_len(n)` is only
                // called when `ok == true` (all `n` elements were written).
                let ok = unsafe {
                    let ok = subtract_guarded_and_eval_avx2(
                        parent_agg.as_ptr(),
                        removed_sem.as_ptr(),
                        y_true,
                        out_agg.as_mut_ptr(),
                        n,
                        supports_tiled.then_some(&mut acc),
                    );
                    if ok {
                        out_agg.set_len(n);
                    }
                    ok
                };
                (ok, out_agg)
            } else {
                let mut ok = true;
                for chunk_start in (0..n).step_by(TILE) {
                    let end = (chunk_start + TILE).min(n);
                    let mut tile_ok = true;
                    out_agg.extend(
                        parent_agg[chunk_start..end]
                            .iter()
                            .zip(&removed_sem[chunk_start..end])
                            .map(|(&p, &r)| {
                                if !(p.abs() <= FAST_DEFLATE_MAX_ABS
                                    && r.abs() <= FAST_DEFLATE_MAX_ABS)
                                {
                                    tile_ok = false;
                                }
                                p - r
                            }),
                    );
                    if !tile_ok {
                        ok = false;
                        break;
                    }
                    if supports_tiled {
                        acc.push_clamped_tile(
                            &y_true[chunk_start..end],
                            &out_agg[chunk_start..end],
                        );
                    }
                }
                (ok, out_agg)
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut ok = true;
                for chunk_start in (0..n).step_by(TILE) {
                    let end = (chunk_start + TILE).min(n);
                    let mut tile_ok = true;
                    out_agg.extend(
                        parent_agg[chunk_start..end]
                            .iter()
                            .zip(&removed_sem[chunk_start..end])
                            .map(|(&p, &r)| {
                                if !(p.abs() <= FAST_DEFLATE_MAX_ABS
                                    && r.abs() <= FAST_DEFLATE_MAX_ABS)
                                {
                                    tile_ok = false;
                                }
                                p - r
                            }),
                    );
                    if !tile_ok {
                        ok = false;
                        break;
                    }
                    if supports_tiled {
                        acc.push_clamped_tile(
                            &y_true[chunk_start..end],
                            &out_agg[chunk_start..end],
                        );
                    }
                }
                (ok, out_agg)
            }
        }
    };

    if !ok {
        return Err(next_agg);
    }
    let score = if supports_tiled {
        acc.finish(n).unwrap_or_else(|| {
            clamp_into(&next_agg, clamp_buf);
            metric.evaluate(y_true, clamp_buf)
        })
    } else {
        clamp_into(&next_agg, clamp_buf);
        metric.evaluate(y_true, clamp_buf)
    };
    Ok((next_agg, score))
}

/// Performs one incremental additive deflate step `parent_agg[i] - removed_sem[i]` and evaluates
/// `metric` on the clamped predictions in L1-hot `TILE = 256` chunks.
///
/// Returns `None` if any element of `parent_agg` or `removed_sem` is non-finite or has
/// `abs() > FAST_DEFLATE_MAX_ABS`, or if any difference is non-finite, signaling the caller to
/// fall back to [`aggregate_unclamped_and_eval`].
#[cfg(test)]
pub(super) fn subtract_unclamped_and_eval(
    parent_agg: &[f64],
    removed_sem: &[f64],
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp_buf: &mut Vec<f64>,
) -> Option<(Vec<f64>, f64)> {
    let out = Vec::with_capacity(parent_agg.len());
    subtract_unclamped_and_eval_into(
        AggTarget::OutOfPlace {
            parent: parent_agg,
            out,
        },
        removed_sem,
        y_true,
        metric,
        clamp_buf,
    )
    .ok()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn aggregate_unclamped_and_eval_avx2(
    first: &[f64],
    rest: &[Arc<Vec<f64>>],
    operator: SlimOperator,
    y_true: &[f64],
    acc: &mut TiledFitnessAcc,
    next_agg: &mut Vec<f64>,
) {
    let n = first.len();
    next_agg.clear();
    next_agg.reserve(n);
    for chunk_start in (0..n).step_by(TILE) {
        let end = (chunk_start + TILE).min(n);
        next_agg.extend_from_slice(&first[chunk_start..end]);
        let tile = &mut next_agg[chunk_start..end];
        for block in rest {
            accumulate_slice_in_place_avx2(tile, &block[chunk_start..end], operator);
        }
        acc.push_tile_avx2::<true>(&y_true[chunk_start..end], tile);
    }
}

/// Exact left-fold writing into a caller-supplied recycled `next_agg` buffer.
pub(super) fn aggregate_unclamped_and_eval_into(
    blocks: &[Arc<Vec<f64>>],
    operator: SlimOperator,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    mut next_agg: Vec<f64>,
    clamp_buf: &mut Vec<f64>,
) -> (Vec<f64>, f64) {
    let Some((first, rest)) = blocks.split_first() else {
        next_agg.clear();
        return (next_agg, metric.evaluate(y_true, &[]));
    };
    let n = first.len();
    for block in rest {
        assert_eq!(
            block.len(),
            n,
            "aggregate_unclamped_and_eval requires equal block lengths ({} != {})",
            block.len(),
            n
        );
    }
    assert_eq!(
        y_true.len(),
        n,
        "aggregate_unclamped_and_eval requires matching target length ({} != {})",
        y_true.len(),
        n
    );

    next_agg.clear();
    next_agg.reserve(n);

    if metric.supports_tiled_eval() {
        let mut acc = TiledFitnessAcc::new(metric);
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
            unsafe {
                aggregate_unclamped_and_eval_avx2(
                    first,
                    rest,
                    operator,
                    y_true,
                    &mut acc,
                    &mut next_agg,
                );
            }
            let score = acc.finish(n).unwrap_or_else(|| {
                clamp_into(&next_agg, clamp_buf);
                metric.evaluate(y_true, clamp_buf)
            });
            return (next_agg, score);
        }
        for chunk_start in (0..n).step_by(TILE) {
            let end = (chunk_start + TILE).min(n);
            next_agg.extend_from_slice(&first[chunk_start..end]);
            let tile = &mut next_agg[chunk_start..end];
            for block in rest {
                accumulate_slice_in_place_inner(tile, &block[chunk_start..end], operator);
            }
            acc.push_clamped_tile(&y_true[chunk_start..end], tile);
        }
        let score = acc.finish(n).unwrap_or_else(|| {
            clamp_into(&next_agg, clamp_buf);
            metric.evaluate(y_true, clamp_buf)
        });
        return (next_agg, score);
    }

    clamp_buf.clear();
    clamp_buf.reserve(n);
    for chunk_start in (0..n).step_by(TILE) {
        let end = (chunk_start + TILE).min(n);
        next_agg.extend_from_slice(&first[chunk_start..end]);
        let tile = &mut next_agg[chunk_start..end];
        for block in rest {
            accumulate_slice_in_place(tile, &block[chunk_start..end], operator);
        }
        clamp_buf.extend(tile.iter().map(|&v| v.clamp(CLAMP_MIN, CLAMP_MAX)));
    }
    let score = metric.evaluate(y_true, clamp_buf);
    (next_agg, score)
}

/// Reduces `Arc`-backed per-block semantic vectors with an exact unclamped left-fold directly
/// into `next_agg` in L1-hot `TILE = 256` chunks while simultaneously evaluating `metric`.
#[cfg(test)]
pub(super) fn aggregate_unclamped_and_eval(
    blocks: &[Arc<Vec<f64>>],
    operator: SlimOperator,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp_buf: &mut Vec<f64>,
) -> (Vec<f64>, f64) {
    let n = blocks.first().map_or(0, |b| b.len());
    aggregate_unclamped_and_eval_into(
        blocks,
        operator,
        y_true,
        metric,
        Vec::with_capacity(n),
        clamp_buf,
    )
}

/// Single-pass L1-tiled dual left-fold for `InformedDeflate` with two distinct removal indices
/// `c0 != c1`. Reads every block slice ONCE from DRAM into two L1 tiles (`tile0`, `tile1`),
/// writing both candidate aggregates into recycled `out0`/`out1` buffers while scoring both
/// bit-for-bit identically to two separate exact left-folds.
#[allow(clippy::too_many_arguments)]
pub(super) fn dual_aggregate_without_and_eval(
    blocks: &[Arc<Vec<f64>>],
    c0: usize,
    c1: usize,
    operator: SlimOperator,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    mut out0: Vec<f64>,
    mut out1: Vec<f64>,
    clamp_buf: &mut Vec<f64>,
) -> ((Vec<f64>, f64), (Vec<f64>, f64)) {
    let n = blocks[0].len();
    out0.clear();
    out0.reserve(n);
    out1.clear();
    out1.reserve(n);
    let supports_tiled = metric.supports_tiled_eval();
    let mut acc0 = TiledFitnessAcc::new(metric);
    let mut acc1 = TiledFitnessAcc::new(metric);
    let first = &blocks[0];

    #[cfg(target_arch = "x86_64")]
    let done_avx2 = if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            dual_aggregate_without_avx2(
                first,
                blocks,
                c0,
                c1,
                operator,
                y_true,
                supports_tiled.then_some((&mut acc0, &mut acc1)),
                &mut out0,
                &mut out1,
            );
        }
        true
    } else {
        false
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done_avx2 = false;

    if !done_avx2 {
        for chunk_start in (0..n).step_by(TILE) {
            let end = (chunk_start + TILE).min(n);
            out0.extend_from_slice(&first[chunk_start..end]);
            out1.extend_from_slice(&first[chunk_start..end]);
            let t0 = &mut out0[chunk_start..end];
            let t1 = &mut out1[chunk_start..end];
            for (b, sem) in blocks.iter().enumerate().skip(1) {
                let s = &sem[chunk_start..end];
                if b != c0 {
                    accumulate_slice_in_place_inner(t0, s, operator);
                }
                if b != c1 {
                    accumulate_slice_in_place_inner(t1, s, operator);
                }
            }
            if supports_tiled {
                acc0.push_clamped_tile(&y_true[chunk_start..end], t0);
                acc1.push_clamped_tile(&y_true[chunk_start..end], t1);
            }
        }
    }

    let s0 = if supports_tiled {
        acc0.finish(n).unwrap_or_else(|| {
            clamp_into(&out0, clamp_buf);
            metric.evaluate(y_true, clamp_buf)
        })
    } else {
        clamp_into(&out0, clamp_buf);
        metric.evaluate(y_true, clamp_buf)
    };
    let s1 = if supports_tiled {
        acc1.finish(n).unwrap_or_else(|| {
            clamp_into(&out1, clamp_buf);
            metric.evaluate(y_true, clamp_buf)
        })
    } else {
        clamp_into(&out1, clamp_buf);
        metric.evaluate(y_true, clamp_buf)
    };
    ((out0, s0), (out1, s1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dual_aggregate_without_avx2(
    first: &[f64],
    blocks: &[Arc<Vec<f64>>],
    c0: usize,
    c1: usize,
    operator: SlimOperator,
    y_true: &[f64],
    mut accs: Option<(&mut TiledFitnessAcc, &mut TiledFitnessAcc)>,
    out0: &mut Vec<f64>,
    out1: &mut Vec<f64>,
) {
    let n = first.len();
    for chunk_start in (0..n).step_by(TILE) {
        let end = (chunk_start + TILE).min(n);
        out0.extend_from_slice(&first[chunk_start..end]);
        out1.extend_from_slice(&first[chunk_start..end]);
        let t0 = &mut out0[chunk_start..end];
        let t1 = &mut out1[chunk_start..end];
        for (b, sem) in blocks.iter().enumerate().skip(1) {
            let s = &sem[chunk_start..end];
            if b != c0 {
                accumulate_slice_in_place_avx2(t0, s, operator);
            }
            if b != c1 {
                accumulate_slice_in_place_avx2(t1, s, operator);
            }
        }
        if let Some((ref mut a0, ref mut a1)) = accs {
            a0.push_tile_avx2::<true>(&y_true[chunk_start..end], t0);
            a1.push_tile_avx2::<true>(&y_true[chunk_start..end], t1);
        }
    }
}

/// Pre-compiled representation of one SLIM block for L1-tiled multi-block `predict()`.
#[derive(Clone, Copy)]
enum CompiledPredictBlock {
    Base(CompiledSlice),
    TwoTree {
        c1: CompiledSlice,
        c2: CompiledSlice,
        same: bool,
        ms: f64,
    },
    OneTree {
        c1: CompiledSlice,
        ms: f64,
        sigmoid: bool,
    },
}

fn compile_predict_blocks(
    blocks: &[Arc<SlimBlock>],
    n_cols: usize,
    scratch: &mut EvalScratch,
) -> Result<(Vec<CompiledPredictBlock>, usize)> {
    scratch.clear_ops();
    let mut compiled = Vec::with_capacity(blocks.len());
    let mut max_slots = 2usize;
    for block in blocks {
        match block.as_ref() {
            SlimBlock::Base(expr) => {
                let c = scratch.compile_append(expr, n_cols, false)?;
                max_slots = max_slots.max(c.stack_slots());
                compiled.push(CompiledPredictBlock::Base(c));
            }
            SlimBlock::TwoTreeDelta {
                tree1, tree2, ms, ..
            } => {
                let c1 = scratch.compile_append(tree1, n_cols, true)?;
                let same = ExprKey::from_ref(tree1) == ExprKey::from_ref(tree2);
                let c2 = if same {
                    c1
                } else {
                    scratch.compile_append(tree2, n_cols, true)?
                };
                max_slots = max_slots.max(c1.stack_slots()).max(c2.stack_slots() + 1);
                compiled.push(CompiledPredictBlock::TwoTree {
                    c1,
                    c2,
                    same,
                    ms: *ms,
                });
            }
            SlimBlock::OneTreeDelta {
                tree, ms, sigmoid, ..
            } => {
                let c1 = scratch.compile_append(tree, n_cols, *sigmoid)?;
                max_slots = max_slots.max(c1.stack_slots());
                compiled.push(CompiledPredictBlock::OneTree {
                    c1,
                    ms: *ms,
                    sigmoid: *sigmoid,
                });
            }
        }
    }
    Ok((compiled, max_slots))
}

fn eval_predict_range_scalar(
    compiled: &[CompiledPredictBlock],
    operator: SlimOperator,
    ops: &[RpnOp],
    x: &Matrix,
    row_start: usize,
    dst: &mut [f64],
    stack: &mut [AlignedTile],
) {
    let mut acc_tile = AlignedTile([0.0; TILE]);
    let mut offset = 0usize;
    while offset < dst.len() {
        let len = (dst.len() - offset).min(TILE);
        let start = row_start + offset;
        let acc = &mut acc_tile.0[..len];
        match compiled[0] {
            CompiledPredictBlock::Base(c) => {
                let base = eval_compiled_slice_readonly(c, ops, x, start, len, stack);
                acc.copy_from_slice(base);
            }
            _ => unreachable!("block 0 must be Base"),
        }
        for &blk in &compiled[1..] {
            let delta = match blk {
                CompiledPredictBlock::TwoTree { c1, c2, same, ms } => {
                    eval_two_tree_delta_tile_scalar(
                        c1, c2, same, ms, operator, ops, x, start, len, stack,
                    )
                }
                CompiledPredictBlock::OneTree { c1, ms, sigmoid } => {
                    eval_one_tree_delta_tile_scalar(
                        c1, ms, operator, sigmoid, ops, x, start, len, stack,
                    )
                }
                CompiledPredictBlock::Base(c) => {
                    eval_compiled_slice_readonly(c, ops, x, start, len, stack)
                }
            };
            accumulate_slice_in_place_inner(acc, delta, operator);
        }
        for i in 0..len {
            dst[offset + i] = acc[i].clamp(CLAMP_MIN, CLAMP_MAX);
        }
        offset += len;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_predict_range_avx2(
    compiled: &[CompiledPredictBlock],
    operator: SlimOperator,
    ops: &[RpnOp],
    x: &Matrix,
    row_start: usize,
    dst: &mut [f64],
    stack: &mut [AlignedTile],
) {
    use crate::functions::clamp_vec_avx2;
    use std::arch::x86_64::{_mm256_loadu_pd, _mm256_set1_pd, _mm256_storeu_pd};

    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let mut acc_tile = AlignedTile([0.0; TILE]);
    let mut offset = 0usize;
    while offset < dst.len() {
        let len = (dst.len() - offset).min(TILE);
        let start = row_start + offset;
        let acc = &mut acc_tile.0[..len];
        match compiled[0] {
            CompiledPredictBlock::Base(c) => {
                let base = eval_compiled_slice_readonly_avx2(c, ops, x, start, len, stack);
                acc.copy_from_slice(base);
            }
            _ => unreachable!("block 0 must be Base"),
        }
        for &blk in &compiled[1..] {
            let delta = match blk {
                CompiledPredictBlock::TwoTree { c1, c2, same, ms } => {
                    eval_two_tree_delta_tile_avx2(
                        c1, c2, same, ms, operator, ops, x, start, len, stack,
                    )
                }
                CompiledPredictBlock::OneTree { c1, ms, sigmoid } => eval_one_tree_delta_tile_avx2(
                    c1, ms, operator, sigmoid, ops, x, start, len, stack,
                ),
                CompiledPredictBlock::Base(c) => {
                    eval_compiled_slice_readonly_avx2(c, ops, x, start, len, stack)
                }
            };
            accumulate_slice_in_place_avx2(acc, delta, operator);
        }
        let ap = acc.as_ptr();
        let dp = dst.as_mut_ptr().add(offset);
        let mut i = 0usize;
        while i + 4 <= len {
            _mm256_storeu_pd(
                dp.add(i),
                clamp_vec_avx2(_mm256_loadu_pd(ap.add(i)), lo, hi),
            );
            i += 4;
        }
        while i < len {
            *dp.add(i) = (*ap.add(i)).clamp(CLAMP_MIN, CLAMP_MAX);
            i += 1;
        }
        offset += len;
    }
}

/// Evaluates an entire SLIM block chain in a single L1-tiled sweep (and parallel row chunks
/// when `pool` is provided and `x.n_rows() >= 32_768`), reducing non-X DRAM traffic from
/// `(8K - 5)B` down to `1B` write with 0.0 ULP bit-exact parity.
pub(super) fn predict_blocks_tiled(
    blocks: &[Arc<SlimBlock>],
    operator: SlimOperator,
    x: &Matrix,
    scratch: &mut EvalScratch,
    pool: Option<&rayon::ThreadPool>,
) -> Result<Vec<f64>> {
    let n = x.n_rows();
    let (compiled, max_slots) = compile_predict_blocks(blocks, x.n_cols(), scratch)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0.0_f64; n];

    if let Some(tp) = pool {
        if n >= PARALLEL_PREDICT_MIN_ROWS {
            scratch.ensure_tile_stack_pub(max_slots);
            let (ops, _) = scratch.ops_and_stack();
            let use_avx2 = has_avx2_fma();
            tp.install(|| {
                out.par_chunks_mut(PARALLEL_PREDICT_CHUNK)
                    .enumerate()
                    .for_each_init(
                        || vec![AlignedTile([0.0; TILE]); max_slots],
                        |local_stack, (chunk_idx, chunk)| {
                            let row_start = chunk_idx * PARALLEL_PREDICT_CHUNK;
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 {
                                // SAFETY: Runtime feature check confirmed AVX2+FMA.
                                unsafe {
                                    eval_predict_range_avx2(
                                        &compiled,
                                        operator,
                                        ops,
                                        x,
                                        row_start,
                                        chunk,
                                        local_stack,
                                    );
                                }
                                return;
                            }
                            let _ = use_avx2;
                            eval_predict_range_scalar(
                                &compiled,
                                operator,
                                ops,
                                x,
                                row_start,
                                chunk,
                                local_stack,
                            );
                        },
                    );
            });
            return Ok(out);
        }
    }

    scratch.ensure_tile_stack_pub(max_slots);
    let (ops, stack) = scratch.ops_and_stack();
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            eval_predict_range_avx2(&compiled, operator, ops, x, 0, &mut out, stack);
        }
        return Ok(out);
    }
    eval_predict_range_scalar(&compiled, operator, ops, x, 0, &mut out, stack);
    Ok(out)
}

pub(super) fn aggregate_arc_semantics(
    blocks: &[Arc<Vec<f64>>],
    operator: SlimOperator,
) -> Vec<f64> {
    let mut acc = aggregate_unclamped_arc(blocks, operator);
    clamp_slice_in_place(&mut acc, CLAMP_MIN, CLAMP_MAX);
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitness::{evaluate_fitness, rmse};
    use crate::functions::sigmoid;
    use crate::types::{FitnessKind, FitnessMetric, FunctionOp};

    fn bin(op: FunctionOp, left: ExprNode, right: ExprNode) -> ExprNode {
        ExprNode::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    #[test]
    fn delta_helpers_match_exact_formulas() {
        let raw1 = [-2.0, 0.0, 3.0];
        let raw2 = [1.0, -1.0, 3.0];
        let ms = 0.5;

        let tt_sum = two_trees_delta(&raw1, &raw2, ms, SlimOperator::Sum);
        let tt_mul = two_trees_delta(&raw1, &raw2, ms, SlimOperator::Mul);
        for i in 0..raw1.len() {
            let expected = ms * (sigmoid(raw1[i]) - sigmoid(raw2[i]));
            assert!((tt_sum[i] - expected).abs() < 1e-15);
            assert!((tt_mul[i] - (1.0 + expected)).abs() < 1e-15);
        }

        let ot_sig_sum = one_tree_delta(&raw1, ms, SlimOperator::Sum, true);
        let ot_sig_mul = one_tree_delta(&raw1, ms, SlimOperator::Mul, true);
        for i in 0..raw1.len() {
            let expected = ms * (2.0 * sigmoid(raw1[i]) - 1.0);
            assert!((ot_sig_sum[i] - expected).abs() < 1e-15);
            assert!((ot_sig_mul[i] - (1.0 + expected)).abs() < 1e-15);
        }

        let ot_abs_sum = one_tree_delta(&raw1, ms, SlimOperator::Sum, false);
        let ot_abs_mul = one_tree_delta(&raw1, ms, SlimOperator::Mul, false);
        for i in 0..raw1.len() {
            let expected = ms * (1.0 - 2.0 / (1.0 + raw1[i].abs()));
            assert!((ot_abs_sum[i] - expected).abs() < 1e-15);
            assert!((ot_abs_mul[i] - (1.0 + expected)).abs() < 1e-15);
        }
    }

    #[test]
    fn aggregate_semantics_reduces_and_clamps() {
        let b0 = [1e11, -1e11, 2.0];
        let b1 = [20.0, 20.0, -3.0];
        let sum = aggregate_slim_semantics(&[&b0, &b1], SlimOperator::Sum);
        assert_eq!(sum, vec![1e11 + 20.0, -1e11 + 20.0, -1.0]);

        let mul = aggregate_slim_semantics(&[&b0, &b1], SlimOperator::Mul);
        assert_eq!(mul, vec![CLAMP_MAX, CLAMP_MIN, -6.0]);

        assert!(aggregate_slim_semantics(&[], SlimOperator::Sum).is_empty());
    }

    #[test]
    fn block_depth_and_nodes_match_all_six_variants() {
        // t1: depth 2, nodes 3; t2: depth 3, nodes 5
        let t1 = bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Constant(2.0),
        );
        let t2 = bin(
            FunctionOp::Multiply,
            bin(
                FunctionOp::Subtract,
                ExprNode::Terminal(1),
                ExprNode::Terminal(0),
            ),
            ExprNode::Constant(3.0),
        );
        assert_eq!((t1.depth(), t1.node_count()), (2, 3));
        assert_eq!((t2.depth(), t2.node_count()), (3, 5));

        let base = SlimBlock::Base(t1.clone());
        assert_eq!((base.depth(), base.node_count()), (2, 3));

        // SLIM+SIG2: depth max(2+2, 3+2)=5, nodes 3+5+4=12
        let plus_sig2 = SlimBlock::TwoTreeDelta {
            tree1: t1.clone(),
            tree2: t2.clone(),
            ms: 0.4,
            operator: SlimOperator::Sum,
        };
        assert_eq!((plus_sig2.depth(), plus_sig2.node_count()), (5, 12));

        // SLIM*SIG2: depth max(2+3, 3+3)=6, nodes 3+5+6=14
        let mul_sig2 = SlimBlock::TwoTreeDelta {
            tree1: t1.clone(),
            tree2: t2.clone(),
            ms: 0.4,
            operator: SlimOperator::Mul,
        };
        assert_eq!((mul_sig2.depth(), mul_sig2.node_count()), (6, 14));

        // SLIM+SIG1: depth 2+3=5, nodes 3+7=10
        let plus_sig1 = SlimBlock::OneTreeDelta {
            tree: t1.clone(),
            ms: 0.4,
            operator: SlimOperator::Sum,
            sigmoid: true,
        };
        assert_eq!((plus_sig1.depth(), plus_sig1.node_count()), (5, 10));

        // SLIM+ABS: depth 2+4=6, nodes 3+9=12
        let plus_abs = SlimBlock::OneTreeDelta {
            tree: t1.clone(),
            ms: 0.4,
            operator: SlimOperator::Sum,
            sigmoid: false,
        };
        assert_eq!((plus_abs.depth(), plus_abs.node_count()), (6, 12));

        // SLIM*SIG1: depth 2+4=6, nodes 3+9=12
        let mul_sig1 = SlimBlock::OneTreeDelta {
            tree: t1.clone(),
            ms: 0.4,
            operator: SlimOperator::Mul,
            sigmoid: true,
        };
        assert_eq!((mul_sig1.depth(), mul_sig1.node_count()), (6, 12));

        // SLIM*ABS: depth 2+5=7, nodes 3+11=14
        let mul_abs = SlimBlock::OneTreeDelta {
            tree: t1,
            ms: 0.4,
            operator: SlimOperator::Mul,
            sigmoid: false,
        };
        assert_eq!((mul_abs.depth(), mul_abs.node_count()), (7, 14));
    }

    #[test]
    fn slim_block_serde_rejects_non_finite_ms_on_serialize_and_deserialize() {
        for bad_ms in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let two = SlimBlock::TwoTreeDelta {
                tree1: ExprNode::Terminal(0),
                tree2: ExprNode::Constant(1.0),
                ms: bad_ms,
                operator: SlimOperator::Sum,
            };
            assert!(serde_json::to_string(&two).is_err());

            let one = SlimBlock::OneTreeDelta {
                tree: ExprNode::Terminal(0),
                ms: bad_ms,
                operator: SlimOperator::Mul,
                sigmoid: true,
            };
            assert!(serde_json::to_string(&one).is_err());
        }

        // Valid block roundtrips; mutating only `ms` to null or non-numeric string must fail.
        let valid_one = SlimBlock::OneTreeDelta {
            tree: ExprNode::Terminal(0),
            ms: 0.5,
            operator: SlimOperator::Sum,
            sigmoid: true,
        };
        let mut val = serde_json::to_value(&valid_one).unwrap();
        assert_eq!(
            serde_json::from_value::<SlimBlock>(val.clone()).unwrap(),
            valid_one
        );

        val["OneTreeDelta"]["ms"] = serde_json::json!(null);
        assert!(serde_json::from_value::<SlimBlock>(val.clone()).is_err());

        val["OneTreeDelta"]["ms"] = serde_json::json!("NaN");
        assert!(serde_json::from_value::<SlimBlock>(val).is_err());

        let valid_two = SlimBlock::TwoTreeDelta {
            tree1: ExprNode::Terminal(0),
            tree2: ExprNode::Constant(1.0),
            ms: 0.25,
            operator: SlimOperator::Mul,
        };
        let mut val_two = serde_json::to_value(&valid_two).unwrap();
        assert_eq!(
            serde_json::from_value::<SlimBlock>(val_two.clone()).unwrap(),
            valid_two
        );
        val_two["TwoTreeDelta"]["ms"] = serde_json::json!(null);
        assert!(serde_json::from_value::<SlimBlock>(val_two).is_err());
    }

    #[test]
    fn fast_block_kernels_are_bit_exact_to_reference_helpers() {
        // Span multiple 256-element tiles + partial tail and include extremes/zeros.
        let n = 523usize;
        let mut raw1 = Vec::with_capacity(n);
        let mut raw2 = Vec::with_capacity(n);
        let mut y_true = Vec::with_capacity(n);
        let edges = [-100.0, -2.5, -0.0, 0.0, 1.25, 50.0, 1e11];
        for i in 0..n {
            if i < edges.len() {
                raw1.push(edges[i]);
                raw2.push(edges[edges.len() - 1 - i]);
            } else {
                raw1.push(((i as f64) * 0.13).sin() * 12.0);
                raw2.push(((i as f64) * 0.07).cos() * 15.0);
            }
            y_true.push(((i as f64) * 0.19).sin() * 5.0 + 1.0);
        }
        let mut sig1 = raw1.clone();
        sigmoid_slice_in_place(&mut sig1);
        let mut sig2 = raw2.clone();
        sigmoid_slice_in_place(&mut sig2);
        let ms = 0.37;

        let bits = |v: &[f64]| -> Vec<u64> { v.iter().map(|x| x.to_bits()).collect() };

        for op in [SlimOperator::Sum, SlimOperator::Mul] {
            let ref_two = two_trees_delta(&raw1, &raw2, ms, op);
            let from_sig = two_trees_delta_from_sigmoid(&sig1, &sig2, ms, op);
            assert_eq!(bits(&from_sig), bits(&ref_two));

            let mut rhs_buf = sig2.clone();
            combine_two_sigs_rhs_mut(&sig1, &mut rhs_buf, ms, op);
            assert_eq!(bits(&rhs_buf), bits(&ref_two));

            let mut lhs_buf = sig1.clone();
            combine_two_sigs_lhs_mut(&mut lhs_buf, &sig2, ms, op);
            assert_eq!(bits(&lhs_buf), bits(&ref_two));

            let ref_one_sig = one_tree_delta(&raw1, ms, op, true);
            let one_from_sig = one_tree_delta_from_sigmoid(&sig1, ms, op);
            assert_eq!(bits(&one_from_sig), bits(&ref_one_sig));

            // Fused inflate (`combine_unclamped_and_eval`) and deflate (`aggregate_unclamped_and_eval`)
            // must be bit-exact across all built-in metrics and custom callbacks, including clamping.
            let mut b0_vec = vec![0.0; n];
            let mut b1_vec = vec![0.0; n];
            let mut b2_vec = vec![0.0; n];
            for i in 0..n {
                b0_vec[i] = if i % 53 == 0 {
                    1e11
                } else if i % 53 == 1 {
                    -1e11
                } else {
                    raw1[i]
                };
                b1_vec[i] = if i % 53 <= 1 {
                    20.0
                } else {
                    raw2[i] * 0.25 + 1.0
                };
                b2_vec[i] = if i % 53 <= 1 {
                    0.25
                } else {
                    0.5 + (i % 7) as f64 * 0.1
                };
            }
            let b0 = Arc::new(b0_vec);
            let b1 = Arc::new(b1_vec);
            let b2 = Arc::new(b2_vec);

            let metrics = [
                FitnessMetric::Builtin(FitnessKind::Rmse),
                FitnessMetric::Builtin(FitnessKind::Mse),
                FitnessMetric::Builtin(FitnessKind::Mae),
                FitnessMetric::Builtin(FitnessKind::MaeInt),
                FitnessMetric::Builtin(FitnessKind::R2),
                FitnessMetric::custom("custom_rmse", rmse),
            ];
            let mut clamp_buf = Vec::new();
            let expected_clamped_2 = aggregate_slim_semantics(&[&b0, &b1], op);
            let expected_unclamped_3 =
                aggregate_unclamped_arc(&[b0.clone(), b1.clone(), b2.clone()], op);
            let expected_clamped_3 = aggregate_slim_semantics(&[&b0, &b1, &b2], op);

            for metric in &metrics {
                let prepared = PreparedMetric::prepare(metric, &y_true);
                let (agg1, fit1) =
                    combine_unclamped_and_eval(&b0, &b1, op, &y_true, &prepared, &mut clamp_buf);
                assert_eq!(
                    fit1.to_bits(),
                    evaluate_fitness(metric, &y_true, &expected_clamped_2).to_bits(),
                    "{op:?} {metric:?} combine step 1 fitness mismatch"
                );
                let (agg2, fit2) =
                    combine_unclamped_and_eval(&agg1, &b2, op, &y_true, &prepared, &mut clamp_buf);
                assert_eq!(bits(&agg2), bits(&expected_unclamped_3));
                assert_eq!(
                    fit2.to_bits(),
                    evaluate_fitness(metric, &y_true, &expected_clamped_3).to_bits(),
                    "{op:?} {metric:?} combine step 2 fitness mismatch"
                );

                let (agg_fold, fit_fold) = aggregate_unclamped_and_eval(
                    &[b0.clone(), b1.clone(), b2.clone()],
                    op,
                    &y_true,
                    &prepared,
                    &mut clamp_buf,
                );
                assert_eq!(bits(&agg_fold), bits(&expected_unclamped_3));
                assert_eq!(
                    fit_fold.to_bits(),
                    evaluate_fitness(metric, &y_true, &expected_clamped_3).to_bits(),
                    "{op:?} {metric:?} aggregate_unclamped_and_eval fitness mismatch"
                );
            }
        }
    }

    #[test]
    fn subtract_unclamped_and_eval_matches_reference_and_enforces_guard() {
        let n = 523usize;
        let parent: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() * 25.0).collect();
        let removed: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.07).cos() * 4.0).collect();
        let y_bin: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 1.0 } else { 0.0 }).collect();
        let expected_diff: Vec<f64> = parent
            .iter()
            .zip(removed.iter())
            .map(|(&p, &r)| p - r)
            .collect();

        let metrics = [
            FitnessMetric::Builtin(FitnessKind::Rmse),
            FitnessMetric::Builtin(FitnessKind::Mse),
            FitnessMetric::Builtin(FitnessKind::Mae),
            FitnessMetric::Builtin(FitnessKind::MaeInt),
            FitnessMetric::Builtin(FitnessKind::R2),
            FitnessMetric::SigmoidRmse { sigma: 0.5 },
            FitnessMetric::BalancedSigmoidRmse { sigma: 0.5 },
            FitnessMetric::custom("custom_rmse", rmse),
        ];
        let mut clamp_buf = Vec::new();
        for metric in &metrics {
            let prep = PreparedMetric::prepare(metric, &y_bin);
            let (diff, score) =
                subtract_unclamped_and_eval(&parent, &removed, &y_bin, &prep, &mut clamp_buf)
                    .expect("bounded finite inputs must pass guard");
            assert_eq!(diff, expected_diff);
            assert_eq!(
                score.to_bits(),
                evaluate_fitness(metric, &y_bin, &expected_diff).to_bits(),
                "{metric:?} subtract_unclamped_and_eval score mismatch"
            );
        }

        // Exact boundary 1e8 passes; exceeding 1e8 or non-finite values trip the guard.
        let prep_rmse = PreparedMetric::prepare(&FitnessMetric::Builtin(FitnessKind::Rmse), &y_bin);
        let mut at_bound = parent.clone();
        at_bound[300] = FAST_DEFLATE_MAX_ABS;
        at_bound[301] = -FAST_DEFLATE_MAX_ABS;
        assert!(subtract_unclamped_and_eval(
            &at_bound,
            &removed,
            &y_bin,
            &prep_rmse,
            &mut clamp_buf
        )
        .is_some());

        for bad in [
            FAST_DEFLATE_MAX_ABS + 1.0,
            -(FAST_DEFLATE_MAX_ABS + 1.0),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            let mut bad_parent = parent.clone();
            bad_parent[257] = bad;
            assert!(subtract_unclamped_and_eval(
                &bad_parent,
                &removed,
                &y_bin,
                &prep_rmse,
                &mut clamp_buf
            )
            .is_none());

            let mut bad_removed = removed.clone();
            bad_removed[10] = bad;
            assert!(subtract_unclamped_and_eval(
                &parent,
                &bad_removed,
                &y_bin,
                &prep_rmse,
                &mut clamp_buf
            )
            .is_none());
        }
    }
}
