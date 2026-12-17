//! Canonical STN location encoders and exact SLIM structural transition classification.

use super::trajectory::{TrajectoryEvent, TransitionKind};
use crate::algorithms::slim::SlimBlock;
use crate::tree::ExprNode;
use crate::types::{
    FunctionOp, Result, SlimError, SlimOperator, SlimVersion, CLAMP_MAX, CLAMP_MIN,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::Arc;

/// Mapping from an elite SLIM state onto a canonical Search Trajectory Network node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum LocationMode {
    /// Exact canonical SLIM genotype: `(version, [block_0_prefix, ..., block_{M-1}_prefix])`
    /// with `-0.0` normalized to `+0.0` and exact `f64::to_bits()` hex encoding.
    #[default]
    Genotype,
    /// Variant-agnostic phenotype location: clamped aggregated training semantics
    /// rounded to `sig_digits` significant digits (clamped to `1..=12`).
    ///
    /// Follows Hu, Ochoa & Banzhaf (2023) to allow valid cross-variant merging.
    Phenotype {
        /// Number of significant digits retained per training sample (clamped to `1..=12`).
        sig_digits: u8,
    },
    /// Variant-tagged structural block skeleton:
    /// `(version, n_blocks, depth_bin_2, base_features_set, delta_features_set, operator_mask)`.
    ///
    /// Variant-tagged so additive and multiplicative variants never merge into one node.
    Structural,
}

#[inline]
fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else if value.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

#[inline]
fn operator_tag(op: SlimOperator) -> char {
    match op {
        SlimOperator::Sum => '+',
        SlimOperator::Mul => '*',
    }
}

#[inline]
fn function_op_bit(op: FunctionOp) -> u8 {
    match op {
        FunctionOp::Add => 1 << 0,
        FunctionOp::Subtract => 1 << 1,
        FunctionOp::Multiply => 1 << 2,
        FunctionOp::Divide => 1 << 3,
    }
}

/// Iteratively compares two expression trees for exact structural and canonical-bit equality.
fn expr_exact_eq(a: &ExprNode, b: &ExprNode) -> bool {
    let mut stack = vec![(a, b)];
    while let Some((lhs, rhs)) = stack.pop() {
        match (lhs, rhs) {
            (ExprNode::Terminal(i), ExprNode::Terminal(j)) => {
                if i != j {
                    return false;
                }
            }
            (ExprNode::Constant(x), ExprNode::Constant(y)) => {
                if canonical_f64_bits(*x) != canonical_f64_bits(*y) {
                    return false;
                }
            }
            (
                ExprNode::Binary {
                    op: op1,
                    left: l1,
                    right: r1,
                },
                ExprNode::Binary {
                    op: op2,
                    left: l2,
                    right: r2,
                },
            ) => {
                if op1 != op2 {
                    return false;
                }
                stack.push((r1.as_ref(), r2.as_ref()));
                stack.push((l1.as_ref(), l2.as_ref()));
            }
            _ => return false,
        }
    }
    true
}

/// Returns `true` when two SLIM blocks are structurally equal with identical canonical
/// IEEE-754 bit patterns (`-0.0` normalized to `+0.0`).
pub(crate) fn block_exact_eq(a: &SlimBlock, b: &SlimBlock) -> bool {
    match (a, b) {
        (SlimBlock::Base(e1), SlimBlock::Base(e2)) => expr_exact_eq(e1, e2),
        (
            SlimBlock::TwoTreeDelta {
                tree1: t1a,
                tree2: t2a,
                ms: msa,
                operator: opa,
            },
            SlimBlock::TwoTreeDelta {
                tree1: t1b,
                tree2: t2b,
                ms: msb,
                operator: opb,
            },
        ) => {
            opa == opb
                && canonical_f64_bits(*msa) == canonical_f64_bits(*msb)
                && expr_exact_eq(t1a, t1b)
                && expr_exact_eq(t2a, t2b)
        }
        (
            SlimBlock::OneTreeDelta {
                tree: ta,
                ms: msa,
                operator: opa,
                sigmoid: siga,
            },
            SlimBlock::OneTreeDelta {
                tree: tb,
                ms: msb,
                operator: opb,
                sigmoid: sigb,
            },
        ) => {
            opa == opb
                && siga == sigb
                && canonical_f64_bits(*msa) == canonical_f64_bits(*msb)
                && expr_exact_eq(ta, tb)
        }
        _ => false,
    }
}

#[inline]
fn arc_block_eq(a: &Arc<SlimBlock>, b: &Arc<SlimBlock>) -> bool {
    Arc::ptr_eq(a, b) || block_exact_eq(a, b)
}

/// Returns `true` when two ordered SLIM block chains match element-for-element.
pub(crate) fn blocks_exact_eq(a: &[Arc<SlimBlock>], b: &[Arc<SlimBlock>]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(lhs, rhs)| arc_block_eq(lhs, rhs))
}

/// Returns `true` if `curr` equals `prev` with exactly one delta block (`index >= 1`) removed.
fn is_single_delta_deletion(prev: &[Arc<SlimBlock>], curr: &[Arc<SlimBlock>]) -> bool {
    debug_assert_eq!(prev.len(), curr.len() + 1);
    debug_assert!(!curr.is_empty());

    let prefix_match = prev[1..]
        .iter()
        .zip(curr[1..].iter())
        .take_while(|(a, b)| arc_block_eq(a, b))
        .count();
    let mismatch = 1 + prefix_match;
    prev[mismatch + 1..]
        .iter()
        .zip(curr[mismatch..].iter())
        .all(|(a, b)| arc_block_eq(a, b))
}

/// Classifies the structural transition between two consecutive SLIM block chains.
///
/// - [`TransitionKind::Inflate`]: `curr` appends exactly one block to `prev`.
/// - [`TransitionKind::Deflate`]: `curr` removes exactly one delta block (`index >= 1`) from `prev`
///   while preserving the base tree (block 0).
/// - [`TransitionKind::BranchSwitch`]: `prev` and `curr` share the same base tree (block 0) but
///   differ in any other way.
/// - [`TransitionKind::BaseChange`]: the base tree (block 0) changed (or either slice is empty).
#[must_use]
pub fn classify_transition(prev: &[Arc<SlimBlock>], curr: &[Arc<SlimBlock>]) -> TransitionKind {
    let (Some(prev_base), Some(curr_base)) = (prev.first(), curr.first()) else {
        return TransitionKind::BaseChange;
    };
    if !arc_block_eq(prev_base, curr_base) {
        return TransitionKind::BaseChange;
    }
    if curr.len() == prev.len() + 1 && blocks_exact_eq(prev, &curr[..prev.len()]) {
        return TransitionKind::Inflate;
    }
    if prev.len() == curr.len() + 1 && is_single_delta_deletion(prev, curr) {
        return TransitionKind::Deflate;
    }
    TransitionKind::BranchSwitch
}

/// Writes an injective iterative prefix encoding of `expr` into `out`.
fn write_expr_prefix(expr: &ExprNode, out: &mut String) {
    let mut stack = vec![expr];
    let mut first = true;
    while let Some(node) = stack.pop() {
        if !first {
            out.push(' ');
        }
        first = false;
        match node {
            ExprNode::Terminal(idx) => {
                let _ = write!(out, "x{idx}");
            }
            ExprNode::Constant(c) => {
                let _ = write!(out, "c{:016x}", canonical_f64_bits(*c));
            }
            ExprNode::Binary { op, left, right } => {
                out.push(match op {
                    FunctionOp::Add => '+',
                    FunctionOp::Subtract => '-',
                    FunctionOp::Multiply => '*',
                    FunctionOp::Divide => '/',
                });
                stack.push(right.as_ref());
                stack.push(left.as_ref());
            }
        }
    }
}

/// Iteratively collects terminal feature indices and binary operator bits from `expr`.
fn collect_features_and_ops(expr: &ExprNode, features: &mut BTreeSet<usize>, op_mask: &mut u8) {
    let mut stack = vec![expr];
    while let Some(node) = stack.pop() {
        match node {
            ExprNode::Terminal(idx) => {
                features.insert(*idx);
            }
            ExprNode::Constant(_) => {}
            ExprNode::Binary { op, left, right } => {
                *op_mask |= function_op_bit(*op);
                stack.push(right.as_ref());
                stack.push(left.as_ref());
            }
        }
    }
}

/// Formats a compact human-readable scalar for node labels and DOT exports.
pub(super) fn write_compact_f64(value: f64, out: &mut String) {
    if value.is_nan() {
        out.push_str("NaN");
    } else if value.is_infinite() {
        if value.is_sign_positive() {
            out.push_str("+Inf");
        } else {
            out.push_str("-Inf");
        }
    } else if value == 0.0 {
        out.push_str("0.0000");
    } else if value.abs() >= 1e4 || value.abs() < 1e-3 {
        let _ = write!(out, "{value:.3e}");
    } else {
        let _ = write!(out, "{value:.4}");
    }
}

fn write_phenotype_sample(value: f64, digits: usize, out: &mut String) {
    if value.is_nan() {
        out.push_str("NaN");
        return;
    }
    if value.is_infinite() {
        if value.is_sign_positive() {
            out.push_str("+Inf");
        } else {
            out.push_str("-Inf");
        }
        return;
    }
    let clamped = value.clamp(CLAMP_MIN, CLAMP_MAX);
    let normalized = if clamped == 0.0 { 0.0 } else { clamped };
    let prec = digits.saturating_sub(1);
    let _ = write!(out, "{normalized:.prec$e}");
}

fn write_usize_set(set: &BTreeSet<usize>, out: &mut String) {
    out.push('[');
    for (i, idx) in set.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{idx}");
    }
    out.push(']');
}

fn encode_genotype(version: SlimVersion, event: &TrajectoryEvent) -> (String, String) {
    let mut key = String::with_capacity(64 + event.blocks.len() * 32);
    let _ = write!(key, "G:{}|{}", version.as_str(), event.blocks.len());
    for block in &event.blocks {
        match block.as_ref() {
            SlimBlock::Base(expr) => {
                key.push_str("|B(");
                write_expr_prefix(expr, &mut key);
                key.push(')');
            }
            SlimBlock::TwoTreeDelta {
                tree1,
                tree2,
                ms,
                operator,
            } => {
                let _ = write!(
                    key,
                    "|D2({},{:016x},",
                    operator_tag(*operator),
                    canonical_f64_bits(*ms)
                );
                write_expr_prefix(tree1, &mut key);
                key.push(',');
                write_expr_prefix(tree2, &mut key);
                key.push(')');
            }
            SlimBlock::OneTreeDelta {
                tree,
                ms,
                operator,
                sigmoid,
            } => {
                let act = if *sigmoid { 'S' } else { 'A' };
                let _ = write!(
                    key,
                    "|D1({},{act},{:016x},",
                    operator_tag(*operator),
                    canonical_f64_bits(*ms)
                );
                write_expr_prefix(tree, &mut key);
                key.push(')');
            }
        }
    }

    let label = format!(
        "{}[M={},n={},d={}]",
        version.as_str(),
        event.size,
        event.nodes_count,
        event.depth
    );
    (key, label)
}

fn encode_phenotype(sig_digits: u8, event: &TrajectoryEvent) -> Result<(String, String)> {
    let Some(semantics) = event.train_semantics.as_deref() else {
        return Err(SlimError::InvalidInput(
            "LocationMode::Phenotype requires train_semantics on every trajectory event".into(),
        ));
    };
    if semantics.is_empty() {
        return Err(SlimError::InvalidInput(
            "LocationMode::Phenotype requires non-empty train_semantics on every trajectory event"
                .into(),
        ));
    }

    let digits = usize::from(sig_digits.clamp(1, 12));
    let mut key = String::with_capacity(8 + semantics.len() * (digits + 6));
    let _ = write!(key, "P{digits}:");
    for (i, &sample) in semantics.iter().enumerate() {
        if i > 0 {
            key.push(',');
        }
        write_phenotype_sample(sample, digits, &mut key);
    }

    let mut label = String::with_capacity(32);
    label.push_str("Pheno[fit=");
    write_compact_f64(event.train_fitness, &mut label);
    let _ = write!(label, ",M={}]", event.size);
    Ok((key, label))
}

fn encode_structural(version: SlimVersion, event: &TrajectoryEvent) -> (String, String) {
    let mut base_features = BTreeSet::new();
    let mut delta_features = BTreeSet::new();
    let mut op_mask = 0u8;

    for block in &event.blocks {
        match block.as_ref() {
            SlimBlock::Base(expr) => {
                collect_features_and_ops(expr, &mut base_features, &mut op_mask);
            }
            SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
                collect_features_and_ops(tree1, &mut delta_features, &mut op_mask);
                collect_features_and_ops(tree2, &mut delta_features, &mut op_mask);
            }
            SlimBlock::OneTreeDelta { tree, .. } => {
                collect_features_and_ops(tree, &mut delta_features, &mut op_mask);
            }
        }
    }

    let depth_bin = event.depth / 2;
    let total_features = base_features.union(&delta_features).count();

    let mut key = String::with_capacity(64);
    let _ = write!(
        key,
        "S:{}|M={}|D={depth_bin}|B=",
        version.as_str(),
        event.size
    );
    write_usize_set(&base_features, &mut key);
    key.push_str("|T=");
    write_usize_set(&delta_features, &mut key);
    let _ = write!(key, "|O={op_mask:x}");

    let d_lo = depth_bin.saturating_mul(2);
    let d_hi = d_lo.saturating_add(1);
    let label = format!(
        "{}[M={},d={d_lo}..{d_hi},F={total_features}]",
        version.as_str(),
        event.size
    );
    (key, label)
}

/// Encodes a trajectory event into `(canonical_key, display_label)` under `mode`.
pub(crate) fn encode_location(
    mode: LocationMode,
    version: SlimVersion,
    event: &TrajectoryEvent,
) -> Result<(String, String)> {
    match mode {
        LocationMode::Genotype => Ok(encode_genotype(version, event)),
        LocationMode::Phenotype { sig_digits } => encode_phenotype(sig_digits, event),
        LocationMode::Structural => Ok(encode_structural(version, event)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bin(op: FunctionOp, left: ExprNode, right: ExprNode) -> ExprNode {
        ExprNode::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    #[test]
    fn canonical_block_eq_normalizes_signed_zero() {
        let b_pos = SlimBlock::Base(bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Constant(0.0),
        ));
        let b_neg = SlimBlock::Base(bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Constant(-0.0),
        ));
        assert!(block_exact_eq(&b_pos, &b_neg));

        let d_pos = SlimBlock::OneTreeDelta {
            tree: ExprNode::Terminal(1),
            ms: 0.0,
            operator: SlimOperator::Sum,
            sigmoid: true,
        };
        let d_neg = SlimBlock::OneTreeDelta {
            tree: ExprNode::Terminal(1),
            ms: -0.0,
            operator: SlimOperator::Sum,
            sigmoid: true,
        };
        assert!(block_exact_eq(&d_pos, &d_neg));
    }

    #[test]
    fn genotype_encoding_is_iterative_on_deep_trees() {
        let mut expr = ExprNode::Terminal(0);
        for _ in 0..1_000 {
            expr = bin(FunctionOp::Add, expr, ExprNode::Constant(1.0));
        }
        let block = Arc::new(SlimBlock::Base(expr));
        let event = TrajectoryEvent {
            first_gen: 0,
            hold_len: 1,
            blocks: vec![Arc::clone(&block)],
            size: 1,
            nodes_count: 2_001,
            depth: 1_001,
            train_fitness: 1.0,
            test_fitness: None,
            train_semantics: None,
        };
        let (key, label) = encode_location(LocationMode::Genotype, SlimVersion::PlusSig2, &event)
            .expect("deep genotype encoding");
        assert!(key.starts_with("G:SLIM+SIG2|1|B("));
        assert_eq!(label, "SLIM+SIG2[M=1,n=2001,d=1001]");
        assert!(blocks_exact_eq(&[Arc::clone(&block)], &[block]));
    }
}
