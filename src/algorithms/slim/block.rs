use crate::functions::{clamp_slice_in_place, sigmoid};
use crate::tree::{EvalScratch, ExprNode};
use crate::types::{Matrix, Result, SlimOperator, CLAMP_MAX, CLAMP_MIN};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// A single structural block in a [`SlimIndividual`](super::SlimIndividual).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SlimBlock {
    /// Initial GP expression tree (block 0).
    Base(ExprNode),
    /// Two-tree semantic delta block (`SLIM+SIG2` / `SLIM*SIG2`).
    TwoTreeDelta {
        tree1: ExprNode,
        tree2: ExprNode,
        ms: f64,
        operator: SlimOperator,
    },
    /// One-tree semantic delta block (`SLIM+SIG1` / `SLIM*SIG1` / `SLIM+ABS` / `SLIM*ABS`).
    OneTreeDelta {
        tree: ExprNode,
        ms: f64,
        operator: SlimOperator,
        sigmoid: bool,
    },
}

impl SlimBlock {
    /// Returns the block's depth matching `GSGP.representations.tree_utils.nested_depth_calculator`.
    pub fn depth(&self) -> usize {
        match self {
            Self::Base(expr) => expr.depth(),
            Self::TwoTreeDelta {
                tree1,
                tree2,
                operator,
                ..
            } => {
                let extra = match operator {
                    SlimOperator::Sum => 2,
                    SlimOperator::Mul => 3,
                };
                (tree1.depth() + extra).max(tree2.depth() + extra)
            }
            Self::OneTreeDelta {
                tree,
                operator,
                sigmoid,
                ..
            } => {
                let extra = match (operator, sigmoid) {
                    (SlimOperator::Sum, true) => 3,
                    (SlimOperator::Sum, false) | (SlimOperator::Mul, true) => 4,
                    (SlimOperator::Mul, false) => 5,
                };
                tree.depth() + extra
            }
        }
    }

    /// Returns the block's node count matching `GSGP.representations.tree_utils.nested_nodes_calculator`.
    pub fn node_count(&self) -> usize {
        match self {
            Self::Base(expr) => expr.node_count(),
            Self::TwoTreeDelta {
                tree1,
                tree2,
                operator,
                ..
            } => {
                let extra = match operator {
                    SlimOperator::Sum => 4,
                    SlimOperator::Mul => 6,
                };
                tree1.node_count() + tree2.node_count() + extra
            }
            Self::OneTreeDelta {
                tree,
                operator,
                sigmoid,
                ..
            } => {
                let extra = match (operator, sigmoid) {
                    (SlimOperator::Sum, true) => 7,
                    (SlimOperator::Sum, false) | (SlimOperator::Mul, true) => 9,
                    (SlimOperator::Mul, false) => 11,
                };
                tree.node_count() + extra
            }
        }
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
        match self {
            Self::Base(expr) => expr.eval_with_scratch(x, scratch),
            Self::TwoTreeDelta {
                tree1,
                tree2,
                ms,
                operator,
            } => {
                let mut sig1 = tree1.eval_logistic_with_scratch(x, scratch)?;
                tree2.eval_logistic_into(x, scratch, tmp_buf)?;
                combine_two_sigs_lhs_mut(&mut sig1, tmp_buf, *ms, *operator);
                Ok(sig1)
            }
            Self::OneTreeDelta {
                tree,
                ms,
                operator,
                sigmoid: true,
            } => {
                let mut sig = tree.eval_logistic_with_scratch(x, scratch)?;
                apply_one_sig_delta_in_place(&mut sig, *ms, *operator);
                Ok(sig)
            }
            Self::OneTreeDelta {
                tree,
                ms,
                operator,
                sigmoid: false,
            } => {
                let mut raw = tree.eval_with_scratch(x, scratch)?;
                apply_one_abs_delta_in_place(&mut raw, *ms, *operator);
                Ok(raw)
            }
        }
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
/// Applies `sigmoid` to both inputs internally:
/// - `SlimOperator::Sum`: `ms * (sigmoid(t1) - sigmoid(t2))`
/// - `SlimOperator::Mul`: `1.0 + ms * (sigmoid(t1) - sigmoid(t2))`
///
/// # Panics
///
/// Panics if `t1_raw.len() != t2_raw.len()`.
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
    match operator {
        SlimOperator::Sum => t1_raw
            .iter()
            .zip(t2_raw.iter())
            .map(|(&a, &b)| ms * (sigmoid(a) - sigmoid(b)))
            .collect(),
        SlimOperator::Mul => t1_raw
            .iter()
            .zip(t2_raw.iter())
            .map(|(&a, &b)| 1.0 + ms * (sigmoid(a) - sigmoid(b)))
            .collect(),
    }
}

/// Computes the two-tree SLIM delta vector from pre-sigmoided tree evaluations.
///
/// Bit-exact to [`two_trees_delta`] when `sig1[i] == sigmoid(t1_raw[i])` and
/// `sig2[i] == sigmoid(t2_raw[i])`.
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
///   `scaled = ms * (2.0 * sigmoid(t1) - 1.0)`
/// - When `use_sigmoid` is `false` (`SLIM+ABS` / `SLIM*ABS`):
///   `scaled = ms * (1.0 - 2.0 / (1.0 + |t1|))`
/// - `SlimOperator::Sum` returns `scaled`; `SlimOperator::Mul` returns `1.0 + scaled`.
pub fn one_tree_delta(
    t1_raw: &[f64],
    ms: f64,
    operator: SlimOperator,
    use_sigmoid: bool,
) -> Vec<f64> {
    match (operator, use_sigmoid) {
        (SlimOperator::Sum, true) => t1_raw
            .iter()
            .map(|&v| ms * (2.0 * sigmoid(v) - 1.0))
            .collect(),
        (SlimOperator::Mul, true) => t1_raw
            .iter()
            .map(|&v| 1.0 + ms * (2.0 * sigmoid(v) - 1.0))
            .collect(),
        (SlimOperator::Sum, false) => t1_raw
            .iter()
            .map(|&v| ms * (1.0 - 2.0 / (1.0 + v.abs())))
            .collect(),
        (SlimOperator::Mul, false) => t1_raw
            .iter()
            .map(|&v| 1.0 + ms * (1.0 - 2.0 / (1.0 + v.abs())))
            .collect(),
    }
}

/// Computes the one-tree sigmoid SLIM delta vector from pre-sigmoided tree evaluations.
///
/// Bit-exact to [`one_tree_delta`] with `use_sigmoid = true` when `sig[i] == sigmoid(t1_raw[i])`.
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
        match operator {
            SlimOperator::Sum => {
                for (a, &b) in acc.iter_mut().zip(block.iter()) {
                    *a += b;
                }
            }
            SlimOperator::Mul => {
                for (a, &b) in acc.iter_mut().zip(block.iter()) {
                    *a *= b;
                }
            }
        }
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
        match operator {
            SlimOperator::Sum => {
                for (a, &b) in acc.iter_mut().zip(block.iter()) {
                    *a += b;
                }
            }
            SlimOperator::Mul => {
                for (a, &b) in acc.iter_mut().zip(block.iter()) {
                    *a *= b;
                }
            }
        }
    }
    acc
}

/// Writes `src` clamped to `[CLAMP_MIN, CLAMP_MAX]` into `dst`, reusing `dst`'s allocation.
#[inline]
pub(super) fn clamp_into(src: &[f64], dst: &mut Vec<f64>) {
    dst.clear();
    dst.extend(src.iter().map(|&v| v.clamp(CLAMP_MIN, CLAMP_MAX)));
}

/// Performs one incremental left-fold step `parent_agg[i] op block_sem[i]`, returning the exact
/// unclamped aggregate while simultaneously writing the clamped result into `clamp_out`.
pub(super) fn combine_unclamped_and_clamp(
    parent_agg: &[f64],
    block_sem: &[f64],
    operator: SlimOperator,
    clamp_out: &mut Vec<f64>,
) -> Vec<f64> {
    assert_eq!(
        parent_agg.len(),
        block_sem.len(),
        "combine_unclamped_and_clamp requires equal slice lengths ({} != {})",
        parent_agg.len(),
        block_sem.len()
    );
    let n = parent_agg.len();
    let mut next_agg = vec![0.0; n];
    clamp_out.resize(n, 0.0);
    match operator {
        SlimOperator::Sum => {
            for (((&p, &b), agg_slot), clamp_slot) in parent_agg
                .iter()
                .zip(block_sem.iter())
                .zip(next_agg.iter_mut())
                .zip(clamp_out.iter_mut())
            {
                let val = p + b;
                *agg_slot = val;
                *clamp_slot = val.clamp(CLAMP_MIN, CLAMP_MAX);
            }
        }
        SlimOperator::Mul => {
            for (((&p, &b), agg_slot), clamp_slot) in parent_agg
                .iter()
                .zip(block_sem.iter())
                .zip(next_agg.iter_mut())
                .zip(clamp_out.iter_mut())
            {
                let val = p * b;
                *agg_slot = val;
                *clamp_slot = val.clamp(CLAMP_MIN, CLAMP_MAX);
            }
        }
    }
    next_agg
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
    use crate::types::FunctionOp;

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
        let t1 = bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Constant(2.0));
        let t2 = bin(
            FunctionOp::Multiply,
            bin(FunctionOp::Subtract, ExprNode::Terminal(1), ExprNode::Terminal(0)),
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
    fn fast_block_kernels_are_bit_exact_to_reference_helpers() {
        let raw1 = [-100.0, -2.5, -0.0, 0.0, 1.25, 50.0, 1e11];
        let raw2 = [50.0, -1.0, 0.0, -0.0, 3.75, -100.0, -1e11];
        let sig1: Vec<f64> = raw1.iter().map(|&v| sigmoid(v)).collect();
        let sig2: Vec<f64> = raw2.iter().map(|&v| sigmoid(v)).collect();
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

            // Test combine_unclamped_and_clamp across extreme values past CLAMP_MAX/CLAMP_MIN.
            let b0 = Arc::new(vec![1e11, -1e11, 2.5, 0.0]);
            let b1 = Arc::new(vec![20.0, 20.0, -3.5, 1e13]);
            let b2 = Arc::new(vec![0.25, 0.25, 4.0, 0.5]);
            let mut clamp_buf = Vec::new();
            let agg1 = combine_unclamped_and_clamp(&b0, &b1, op, &mut clamp_buf);
            assert_eq!(
                bits(&clamp_buf),
                bits(&aggregate_slim_semantics(&[&b0, &b1], op))
            );
            let agg2 = combine_unclamped_and_clamp(&agg1, &b2, op, &mut clamp_buf);
            assert_eq!(
                bits(&agg2),
                bits(&aggregate_unclamped_arc(&[b0.clone(), b1.clone(), b2.clone()], op))
            );
            assert_eq!(
                bits(&clamp_buf),
                bits(&aggregate_slim_semantics(&[&b0, &b1, &b2], op))
            );
        }
    }
}
