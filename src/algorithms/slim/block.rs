use crate::functions::{clamp_slice_in_place, sigmoid};
use crate::tree::ExprNode;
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
        match self {
            Self::Base(expr) => expr.eval(x),
            Self::TwoTreeDelta {
                tree1,
                tree2,
                ms,
                operator,
            } => {
                let raw1 = tree1.eval(x)?;
                let raw2 = tree2.eval(x)?;
                Ok(two_trees_delta(&raw1, &raw2, *ms, *operator))
            }
            Self::OneTreeDelta {
                tree,
                ms,
                operator,
                sigmoid,
            } => {
                let raw = tree.eval(x)?;
                Ok(one_tree_delta(&raw, *ms, *operator, *sigmoid))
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
    t1_raw
        .iter()
        .zip(t2_raw.iter())
        .map(|(&a, &b)| {
            let scaled = ms * (sigmoid(a) - sigmoid(b));
            match operator {
                SlimOperator::Sum => scaled,
                SlimOperator::Mul => 1.0 + scaled,
            }
        })
        .collect()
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
    t1_raw
        .iter()
        .map(|&v| {
            let core = if use_sigmoid {
                2.0 * sigmoid(v) - 1.0
            } else {
                1.0 - 2.0 / (1.0 + v.abs())
            };
            let scaled = ms * core;
            match operator {
                SlimOperator::Sum => scaled,
                SlimOperator::Mul => 1.0 + scaled,
            }
        })
        .collect()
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

pub(super) fn aggregate_arc_semantics(
    blocks: &[Arc<Vec<f64>>],
    operator: SlimOperator,
) -> Vec<f64> {
    let refs: Vec<&[f64]> = blocks.iter().map(|b| b.as_slice()).collect();
    aggregate_slim_semantics(&refs, operator)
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
}
