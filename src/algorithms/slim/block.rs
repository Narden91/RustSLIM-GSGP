use crate::fitness::{PreparedMetric, TiledFitnessAcc};
use crate::functions::{clamp_slice_in_place, sigmoid_slice_in_place};
use crate::tree::{EvalScratch, ExprNode};
use crate::types::{Matrix, Result, SlimOperator, CLAMP_MAX, CLAMP_MIN};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const TILE: usize = 256;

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

    /// Evaluates this block directly into `out`, reusing `scratch`, `out`, and `tmp_buf`
    /// without per-block heap allocations after warmup.
    pub(super) fn eval_into(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
        out: &mut Vec<f64>,
        tmp_buf: &mut Vec<f64>,
    ) -> Result<()> {
        match self {
            Self::Base(expr) => expr.eval_into(x, scratch, out),
            Self::TwoTreeDelta {
                tree1,
                tree2,
                ms,
                operator,
            } => {
                tree1.eval_logistic_into(x, scratch, out)?;
                tree2.eval_logistic_into(x, scratch, tmp_buf)?;
                combine_two_sigs_lhs_mut(out, tmp_buf, *ms, *operator);
                Ok(())
            }
            Self::OneTreeDelta {
                tree,
                ms,
                operator,
                sigmoid: true,
            } => {
                tree.eval_logistic_into(x, scratch, out)?;
                apply_one_sig_delta_in_place(out, *ms, *operator);
                Ok(())
            }
            Self::OneTreeDelta {
                tree,
                ms,
                operator,
                sigmoid: false,
            } => {
                tree.eval_into(x, scratch, out)?;
                apply_one_abs_delta_in_place(out, *ms, *operator);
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

/// Applies `acc[i] = acc[i] op rhs[i]` elementwise for [`SlimOperator::Sum`] or [`SlimOperator::Mul`].
#[inline]
pub(crate) fn accumulate_slice_in_place(acc: &mut [f64], rhs: &[f64], operator: SlimOperator) {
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

#[inline]
pub(super) fn combine_two_sigs_lhs_mut(
    sig1: &mut [f64],
    sig2: &[f64],
    ms: f64,
    operator: SlimOperator,
) {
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

#[inline]
pub(super) fn combine_two_sigs_rhs_mut(
    sig1: &[f64],
    sig2: &mut [f64],
    ms: f64,
    operator: SlimOperator,
) {
    debug_assert_eq!(sig1.len(), sig2.len());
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

#[inline]
fn apply_one_sig_delta_in_place(sig: &mut [f64], ms: f64, operator: SlimOperator) {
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

#[inline]
fn apply_one_abs_delta_in_place(raw: &mut [f64], ms: f64, operator: SlimOperator) {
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
    dst.extend(src.iter().map(|&v| v.clamp(CLAMP_MIN, CLAMP_MAX)));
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

/// Performs one incremental left-fold step `parent_agg[i] op block_sem[i]` and evaluates
/// `metric` on the clamped predictions in L1-hot chunks with zero dead zero-fill and zero
/// temporary tile buffers.
pub(super) fn combine_unclamped_and_eval(
    parent_agg: &[f64],
    block_sem: &[f64],
    operator: SlimOperator,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp_buf: &mut Vec<f64>,
) -> (Vec<f64>, f64) {
    assert_eq!(
        parent_agg.len(),
        block_sem.len(),
        "combine_unclamped_and_eval requires equal slice lengths ({} != {})",
        parent_agg.len(),
        block_sem.len()
    );
    assert_eq!(
        parent_agg.len(),
        y_true.len(),
        "combine_unclamped_and_eval requires matching target length ({} != {})",
        parent_agg.len(),
        y_true.len()
    );
    let n = parent_agg.len();
    let mut next_agg = Vec::with_capacity(n);

    if metric.supports_tiled_eval() {
        let mut acc = TiledFitnessAcc::new(metric);
        for chunk_start in (0..n).step_by(TILE) {
            let end = (chunk_start + TILE).min(n);
            let p_slice = &parent_agg[chunk_start..end];
            let b_slice = &block_sem[chunk_start..end];
            match operator {
                SlimOperator::Sum => {
                    next_agg.extend(p_slice.iter().zip(b_slice.iter()).map(|(&p, &b)| p + b));
                }
                SlimOperator::Mul => {
                    next_agg.extend(p_slice.iter().zip(b_slice.iter()).map(|(&p, &b)| p * b));
                }
            }
            acc.push_clamped_tile(&y_true[chunk_start..end], &next_agg[chunk_start..end]);
        }
        let score = match acc.finish(n) {
            Some(s) => s,
            None => {
                clamp_into(&next_agg, clamp_buf);
                metric.evaluate(y_true, clamp_buf)
            }
        };
        return (next_agg, score);
    }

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

/// Performs one incremental additive deflate step `parent_agg[i] - removed_sem[i]` and evaluates
/// `metric` on the clamped predictions in L1-hot `TILE = 256` chunks.
///
/// Returns `None` if any element of `parent_agg` or `removed_sem` is non-finite or has
/// `abs() > FAST_DEFLATE_MAX_ABS`, or if any difference is non-finite, signaling the caller to
/// fall back to [`aggregate_unclamped_and_eval`].
pub(super) fn subtract_unclamped_and_eval(
    parent_agg: &[f64],
    removed_sem: &[f64],
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp_buf: &mut Vec<f64>,
) -> Option<(Vec<f64>, f64)> {
    assert_eq!(
        parent_agg.len(),
        removed_sem.len(),
        "subtract_unclamped_and_eval requires equal slice lengths ({} != {})",
        parent_agg.len(),
        removed_sem.len()
    );
    assert_eq!(
        parent_agg.len(),
        y_true.len(),
        "subtract_unclamped_and_eval requires matching target length ({} != {})",
        parent_agg.len(),
        y_true.len()
    );
    let n = parent_agg.len();
    let mut next_agg = Vec::with_capacity(n);

    if metric.supports_tiled_eval() {
        let mut acc = TiledFitnessAcc::new(metric);
        for chunk_start in (0..n).step_by(TILE) {
            let end = (chunk_start + TILE).min(n);
            let p_slice = &parent_agg[chunk_start..end];
            let r_slice = &removed_sem[chunk_start..end];
            let mut tile_ok = true;
            next_agg.extend(p_slice.iter().zip(r_slice.iter()).map(|(&p, &r)| {
                let d = p - r;
                if !(p.is_finite()
                    && r.is_finite()
                    && p.abs() <= FAST_DEFLATE_MAX_ABS
                    && r.abs() <= FAST_DEFLATE_MAX_ABS
                    && d.is_finite())
                {
                    tile_ok = false;
                }
                d
            }));
            if !tile_ok {
                return None;
            }
            acc.push_clamped_tile(&y_true[chunk_start..end], &next_agg[chunk_start..end]);
        }
        let score = match acc.finish(n) {
            Some(s) => s,
            None => {
                clamp_into(&next_agg, clamp_buf);
                metric.evaluate(y_true, clamp_buf)
            }
        };
        return Some((next_agg, score));
    }

    for chunk_start in (0..n).step_by(TILE) {
        let end = (chunk_start + TILE).min(n);
        let p_slice = &parent_agg[chunk_start..end];
        let r_slice = &removed_sem[chunk_start..end];
        let mut tile_ok = true;
        next_agg.extend(p_slice.iter().zip(r_slice.iter()).map(|(&p, &r)| {
            let d = p - r;
            if !(p.is_finite()
                && r.is_finite()
                && p.abs() <= FAST_DEFLATE_MAX_ABS
                && r.abs() <= FAST_DEFLATE_MAX_ABS
                && d.is_finite())
            {
                tile_ok = false;
            }
            d
        }));
        if !tile_ok {
            return None;
        }
    }
    clamp_into(&next_agg, clamp_buf);
    let score = metric.evaluate(y_true, clamp_buf);
    Some((next_agg, score))
}

/// Reduces `Arc`-backed per-block semantic vectors with an exact unclamped left-fold directly
/// into `next_agg` in L1-hot `TILE = 256` chunks while simultaneously evaluating `metric`
/// via register-clamped [`TiledFitnessAcc::push_clamped_tile`].
pub(super) fn aggregate_unclamped_and_eval(
    blocks: &[Arc<Vec<f64>>],
    operator: SlimOperator,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp_buf: &mut Vec<f64>,
) -> (Vec<f64>, f64) {
    let Some((first, rest)) = blocks.split_first() else {
        return (Vec::new(), metric.evaluate(y_true, &[]));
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

    let mut next_agg = Vec::with_capacity(n);

    if metric.supports_tiled_eval() {
        let mut acc = TiledFitnessAcc::new(metric);
        for chunk_start in (0..n).step_by(TILE) {
            let end = (chunk_start + TILE).min(n);
            next_agg.extend_from_slice(&first[chunk_start..end]);
            let tile = &mut next_agg[chunk_start..end];
            for block in rest {
                accumulate_slice_in_place(tile, &block[chunk_start..end], operator);
            }
            acc.push_clamped_tile(&y_true[chunk_start..end], tile);
        }
        let score = match acc.finish(n) {
            Some(s) => s,
            None => {
                clamp_into(&next_agg, clamp_buf);
                metric.evaluate(y_true, clamp_buf)
            }
        };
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
