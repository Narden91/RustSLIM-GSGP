//! Human-readable formatting, Graphviz DOT export, and quantitative ablation for SLIM-GSGP models.

use super::expr::{
    expr_features, expr_node_count, expr_node_label, feature_name, format_expr_infix_raw,
    format_expr_latex_raw, format_float, format_float_latex, has_top_level_add_sub, simplify_expr,
    write_expr_tree_indented,
};
use super::{escape_dot_label, FormatOptions, SimplifyMode};
use crate::algorithms::slim::{
    accumulate_slice_in_place, aggregate_slim_semantics, SlimBlock, SlimIndividual,
};
use crate::fitness::evaluate_fitness;
use crate::fs_io::save_json_atomic;
use crate::functions::clamp_slice_in_place;
use crate::tree::{ExprKey, ExprNode};
use crate::types::{
    FitnessMetric, Matrix, Result, SlimError, SlimOperator, SlimVersion, CLAMP_MAX, CLAMP_MIN,
};
use crate::utils::{check_matching_samples, check_n_features};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

const LEGEND_UNICODE: &str =
    "Legend: ⊘ = protected division (|b| <= 0.001 => 1); final output clamped to [-1e12, 1e12]";
const LEGEND_ASCII: &str =
    "Legend: pdiv(a, b) = protected division (|b| <= 0.001 => 1); final output clamped to [-1e12, 1e12]";

/// Structural complexity summary of a [`SlimIndividual`].
///
/// `simplified_expr_nodes` and `redundancy_ratio` are always computed under
/// [`SimplifyMode::Algebraic`] so structural complexity remains invariant to display
/// [`FormatOptions::simplify`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlimComplexity {
    /// SLIM-GSGP variant of the individual.
    pub version: SlimVersion,
    /// Total number of blocks (`1 + n_delta_blocks`).
    pub n_blocks: usize,
    /// Number of semantic delta blocks (`n_blocks - 1`).
    pub n_delta_blocks: usize,
    /// Total SLIM structural node count (`SlimIndividual::nodes_count`).
    pub total_nodes: usize,
    /// Sum of raw inner expression-tree node counts across all blocks.
    pub raw_expr_nodes: usize,
    /// Sum of inner expression-tree node counts after [`SimplifyMode::Algebraic`] simplification.
    pub simplified_expr_nodes: usize,
    /// Fraction of raw inner expression nodes eliminated by algebraic simplification (`0.0` if empty).
    pub redundancy_ratio: f64,
    /// Effective SLIM tree depth (`SlimIndividual::depth`).
    pub depth: usize,
    /// Sorted unique feature column indices referenced across all blocks.
    pub unique_features: Vec<usize>,
}

/// Occurrence statistics for one input feature across a SLIM model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureUsage {
    /// Zero-based feature column index.
    pub feature_index: usize,
    /// Display name from [`FormatOptions::feature_names`] or fallback `x{feature_index}`.
    pub feature_name: String,
    /// Number of terminal occurrences in block 0 (`Base`).
    pub base_count: usize,
    /// Number of terminal occurrences across all delta blocks (`1..n_blocks`).
    pub delta_count: usize,
    /// Total terminal occurrences (`base_count + delta_count`).
    pub total_count: usize,
    /// Number of terminal occurrences remaining after [`SimplifyMode::Algebraic`] simplification.
    #[serde(default)]
    pub effective_count: usize,
    /// Sorted block indices in which this feature appears at least once.
    pub blocks_present: Vec<usize>,
    /// Share of all feature-terminal occurrences across the model.
    pub usage_share: f64,
}

/// Data-evaluated semantic and fitness contribution of a single SLIM block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockContribution {
    /// Fitness of the cumulative prefix model `blocks[0..=k]`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub cumulative_fitness: f64,
    /// Signed improvement gained by adding block `k` over `blocks[0..k]` (`None` for block 0).
    ///
    /// Positive values indicate that adding this block improved fitness
    /// (`prev - curr` when minimizing, `curr - prev` when maximizing).
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub marginal_improvement: Option<f64>,
    /// RMS prediction magnitude of block 0 (`rms(y_hat_0)`) or incremental prediction shift
    /// (`rms(y_hat_k - y_hat_{k-1})`) for delta blocks `k >= 1`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub step_output_rms: f64,
    /// Exact leave-one-block-out fitness with delta block `k` removed (`None` for block 0).
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub loo_fitness: Option<f64>,
    /// Signed fitness degradation caused by removing delta block `k` (`None` for block 0).
    ///
    /// Positive values indicate that removing this block worsens fitness (the block helps):
    /// `loo_fitness - full_fitness` when minimizing, `full_fitness - loo_fitness` when maximizing.
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub loo_fitness_degradation: Option<f64>,
}

/// Structural and optional data-evaluated explanation of one SLIM block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockExplanation {
    /// Zero-based block position (`0` is the base tree; `>= 1` are delta blocks).
    pub index: usize,
    /// Block kind label (`"Base"`, `"SIG2"`, `"SIG1"`, or `"ABS"`).
    pub kind: String,
    /// Mutation step weight `ms` (`None` for block 0).
    pub ms: Option<f64>,
    /// SLIM block structural node count (`SlimBlock::node_count`).
    pub nodes: usize,
    /// SLIM block structural depth (`SlimBlock::depth`).
    pub depth: usize,
    /// Sum of raw inner expression-tree node counts for this block.
    pub raw_expr_nodes: usize,
    /// Sum of inner expression-tree node counts after [`SimplifyMode::Algebraic`].
    pub simplified_expr_nodes: usize,
    /// `true` when `ms == 0.0`, a `TwoTreeDelta` block has algebraically identical inner trees,
    /// or a `OneTreeDelta` sigmoid block simplifies algebraically to `0.0`.
    pub is_degenerate: bool,
    /// Sorted unique feature column indices referenced in this block.
    pub features: Vec<usize>,
    /// Human-readable mathematical formula for this block.
    pub formula: String,
    /// LaTeX mathematical expression for this block.
    pub latex: String,
    /// Formatted inner expression-tree formulas (`[expr]` or `[t1, t2]`).
    pub inner_formulas: Vec<String>,
    /// Optional data-evaluated contribution and exact LOO ablation metrics.
    pub contribution: Option<BlockContribution>,
}

/// Complete structural and optional data-evaluated explanation of a [`SlimIndividual`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlimExplanation {
    /// SLIM-GSGP variant of the explained model.
    pub version: SlimVersion,
    /// Full human-readable mathematical formula of the model.
    pub formula: String,
    /// Full LaTeX mathematical expression of the model.
    pub latex: String,
    /// Structural complexity summary (invariant to [`FormatOptions::simplify`]).
    pub complexity: SlimComplexity,
    /// Per-feature usage sorted by `total_count` descending, then `feature_index` ascending.
    pub features: Vec<FeatureUsage>,
    /// Ordered per-block explanations matching `SlimIndividual::blocks`.
    pub blocks: Vec<BlockExplanation>,
    /// Fitness metric name when produced by [`explain_slim_on_data`].
    pub metric_name: Option<String>,
    /// Optimization direction (`true` = minimize) when produced by [`explain_slim_on_data`].
    pub minimization: Option<bool>,
    /// Full-model fitness when produced by [`explain_slim_on_data`].
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub full_fitness: Option<f64>,
    /// Number of samples evaluated when produced by [`explain_slim_on_data`].
    pub n_samples: Option<usize>,
}

impl SlimExplanation {
    /// Renders a concise multi-line report with summary metrics, legend, formula, block table,
    /// and feature usage breakdown.
    #[must_use]
    pub fn format_report(&self, unicode: bool) -> String {
        let mut out = String::new();
        let arrow = if unicode { "→" } else { "->" };
        let delta_prefix = if unicode { "Δ" } else { "D" };
        let legend = if unicode {
            LEGEND_UNICODE
        } else {
            LEGEND_ASCII
        };

        let _ = writeln!(out, "SLIM-GSGP Explanation ({})", self.version);
        let _ = writeln!(
            out,
            "Structure: blocks={} (1 base + {} delta) | total_nodes={} | depth={} | expr_nodes={} {} {} ({:.1}% redundant)",
            self.complexity.n_blocks,
            self.complexity.n_delta_blocks,
            self.complexity.total_nodes,
            self.complexity.depth,
            self.complexity.raw_expr_nodes,
            arrow,
            self.complexity.simplified_expr_nodes,
            self.complexity.redundancy_ratio * 100.0,
        );
        if let (Some(metric), Some(min), Some(fit), Some(n)) = (
            self.metric_name.as_deref(),
            self.minimization,
            self.full_fitness,
            self.n_samples,
        ) {
            let dir = if min { "minimize" } else { "maximize" };
            let _ = writeln!(
                out,
                "Evaluation: metric={metric} ({dir}) | full_fitness={} | n_samples={n}",
                format_float(fit, 6),
            );
        }
        let _ = writeln!(out, "{legend}");
        let _ = writeln!(out, "Formula: {}", self.formula);
        let _ = writeln!(out);

        let has_data = self.blocks.iter().any(|b| b.contribution.is_some());
        if has_data {
            let _ = writeln!(
                out,
                "{:<6} {:<5} {:>9} {:>5} {:>5} {:>11} {:>11} {:>10} {:>11} {:>11}  Status",
                "Block",
                "Kind",
                "ms",
                "Nodes",
                "Depth",
                "CumFit",
                "MargImp",
                "StepRMS",
                "LOOFit",
                "LOODegr",
            );
        } else {
            let _ = writeln!(
                out,
                "{:<6} {:<5} {:>9} {:>5} {:>5} {:>14}  Status",
                "Block", "Kind", "ms", "Nodes", "Depth", "Expr(raw/alg)",
            );
        }

        for b in &self.blocks {
            let tag = if b.index == 0 {
                "B0".to_string()
            } else {
                format!("{delta_prefix}{}", b.index)
            };
            let ms_str = b.ms.map_or_else(|| "-".to_string(), |v| format_float(v, 4));
            let status = if b.is_degenerate {
                "degenerate"
            } else {
                "active"
            };
            if has_data {
                let (cum, marg, rms, loo, degr) = match &b.contribution {
                    Some(c) => (
                        format_float(c.cumulative_fitness, 4),
                        c.marginal_improvement
                            .map_or_else(|| "-".to_string(), |v| format_signed_float(v, 4)),
                        format_float(c.step_output_rms, 4),
                        c.loo_fitness
                            .map_or_else(|| "-".to_string(), |v| format_float(v, 4)),
                        c.loo_fitness_degradation
                            .map_or_else(|| "-".to_string(), |v| format_signed_float(v, 4)),
                    ),
                    None => (
                        "-".to_string(),
                        "-".to_string(),
                        "-".to_string(),
                        "-".to_string(),
                        "-".to_string(),
                    ),
                };
                let _ = writeln!(
                    out,
                    "{tag:<6} {:<5} {ms_str:>9} {:>5} {:>5} {cum:>11} {marg:>11} {rms:>10} {loo:>11} {degr:>11}  {status}",
                    b.kind, b.nodes, b.depth,
                );
            } else {
                let expr_span = format!("{}/{}", b.raw_expr_nodes, b.simplified_expr_nodes);
                let _ = writeln!(
                    out,
                    "{tag:<6} {:<5} {ms_str:>9} {:>5} {:>5} {expr_span:>14}  {status}",
                    b.kind, b.nodes, b.depth,
                );
            }
        }

        if !self.features.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "Features ({} unique):", self.features.len());
            for f in &self.features {
                let _ = writeln!(
                    out,
                    "  {} (x{}): total={} (base={}, delta={}, effective={}), share={:.1}%, blocks={:?}",
                    f.feature_name,
                    f.feature_index,
                    f.total_count,
                    f.base_count,
                    f.delta_count,
                    f.effective_count,
                    f.usage_share * 100.0,
                    f.blocks_present,
                );
            }
        }

        // Trim single trailing newline for consistency with other format_* outputs.
        if out.ends_with('\n') {
            out.pop();
        }
        out
    }

    /// Serializes this explanation as a pretty-printed JSON string.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Serialization`] if JSON serialization fails.
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Atomically writes this explanation as pretty-printed JSON to `path`.
    ///
    /// Parent directories are created automatically if needed.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Serialization`] if encoding fails or [`SlimError::Io`] on
    /// filesystem errors.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        save_json_atomic(path, self)
    }
}

fn format_signed_float(val: f64, precision: usize) -> String {
    let s = format_float(val, precision);
    if val.is_finite() && val > 0.0 {
        format!("+{s}")
    } else {
        s
    }
}

fn require_blocks(ind: &SlimIndividual) -> Result<&[Arc<SlimBlock>]> {
    let Some(blocks) = ind.blocks.as_deref() else {
        return Err(SlimError::PredictionUnavailable(
            "reconstruct was set to false; SLIM explanation is unavailable",
        ));
    };
    if blocks.is_empty() {
        return Err(SlimError::InvalidInput(
            "cannot explain an empty SLIM individual".into(),
        ));
    }
    Ok(blocks)
}

/// Picks the block to render for `mode`, reusing `alg` (the algebraic simplification of `raw`).
fn display_block<'a>(
    raw: &'a SlimBlock,
    alg: &'a SlimBlock,
    mode: SimplifyMode,
) -> Cow<'a, SlimBlock> {
    match mode {
        SimplifyMode::None => Cow::Borrowed(raw),
        SimplifyMode::Algebraic => Cow::Borrowed(alg),
        SimplifyMode::Exact => Cow::Owned(simplify_slim_block(raw, SimplifyMode::Exact)),
    }
}

/// Simplifies all inner expression trees of a [`SlimBlock`] using `mode`.
#[must_use]
pub fn simplify_slim_block(block: &SlimBlock, mode: SimplifyMode) -> SlimBlock {
    match block {
        SlimBlock::Base(expr) => SlimBlock::Base(simplify_expr(expr, mode)),
        SlimBlock::TwoTreeDelta {
            tree1,
            tree2,
            ms,
            operator,
        } => SlimBlock::TwoTreeDelta {
            tree1: simplify_expr(tree1, mode),
            tree2: simplify_expr(tree2, mode),
            ms: *ms,
            operator: *operator,
        },
        SlimBlock::OneTreeDelta {
            tree,
            ms,
            operator,
            sigmoid,
        } => SlimBlock::OneTreeDelta {
            tree: simplify_expr(tree, mode),
            ms: *ms,
            operator: *operator,
            sigmoid: *sigmoid,
        },
    }
}

fn block_kind(block: &SlimBlock) -> &'static str {
    match block {
        SlimBlock::Base(_) => "Base",
        SlimBlock::TwoTreeDelta { .. } => "SIG2",
        SlimBlock::OneTreeDelta { sigmoid: true, .. } => "SIG1",
        SlimBlock::OneTreeDelta { sigmoid: false, .. } => "ABS",
    }
}

fn block_ms(block: &SlimBlock) -> Option<f64> {
    match block {
        SlimBlock::Base(_) => None,
        SlimBlock::TwoTreeDelta { ms, .. } | SlimBlock::OneTreeDelta { ms, .. } => Some(*ms),
    }
}

fn block_expr_node_count(block: &SlimBlock) -> usize {
    match block {
        SlimBlock::Base(expr) | SlimBlock::OneTreeDelta { tree: expr, .. } => expr_node_count(expr),
        SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
            expr_node_count(tree1).saturating_add(expr_node_count(tree2))
        }
    }
}

fn block_feature_counts(block: &SlimBlock) -> BTreeMap<usize, usize> {
    match block {
        SlimBlock::Base(expr) | SlimBlock::OneTreeDelta { tree: expr, .. } => expr_features(expr),
        SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
            let mut counts = expr_features(tree1);
            for (feat, count) in expr_features(tree2) {
                *counts.entry(feat).or_insert(0) += count;
            }
            counts
        }
    }
}

fn is_block_degenerate(raw: &SlimBlock, alg_simplified: &SlimBlock) -> bool {
    match (raw, alg_simplified) {
        (SlimBlock::Base(_), _) => false,
        (SlimBlock::TwoTreeDelta { ms, .. }, SlimBlock::TwoTreeDelta { tree1, tree2, .. }) => {
            *ms == 0.0 || ExprKey::from_ref(tree1) == ExprKey::from_ref(tree2)
        }
        (
            SlimBlock::OneTreeDelta {
                ms, sigmoid: true, ..
            },
            SlimBlock::OneTreeDelta { tree, .. },
        ) => *ms == 0.0 || matches!(tree, ExprNode::Constant(c) if *c == 0.0),
        (SlimBlock::OneTreeDelta { ms, .. }, _) => *ms == 0.0,
        _ => false,
    }
}

fn format_delta_core_infix(block: &SlimBlock, opts: &FormatOptions<'_>) -> String {
    match block {
        SlimBlock::Base(expr) => format_expr_infix_raw(expr, opts),
        SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
            let t1 = format_expr_infix_raw(tree1, opts);
            let t2 = format_expr_infix_raw(tree2, opts);
            if opts.unicode {
                format!("(σ({t1}) - σ({t2}))")
            } else {
                format!("(sigmoid({t1}) - sigmoid({t2}))")
            }
        }
        SlimBlock::OneTreeDelta {
            tree,
            sigmoid: true,
            ..
        } => {
            let t = format_expr_infix_raw(tree, opts);
            if opts.unicode {
                format!("(2·σ({t}) - 1)")
            } else {
                format!("(2*sigmoid({t}) - 1)")
            }
        }
        SlimBlock::OneTreeDelta {
            tree,
            sigmoid: false,
            ..
        } => {
            // Exact standard division: denominator `1 + |T|` is always >= 1.
            let t = format_expr_infix_raw(tree, opts);
            format!("(1 - 2 / (1 + |{t}|))")
        }
    }
}

fn format_delta_core_latex(block: &SlimBlock, opts: &FormatOptions<'_>) -> String {
    match block {
        SlimBlock::Base(expr) => format_expr_latex_raw(expr, opts),
        SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
            let t1 = format_expr_latex_raw(tree1, opts);
            let t2 = format_expr_latex_raw(tree2, opts);
            format!("(\\sigma({t1}) - \\sigma({t2}))")
        }
        SlimBlock::OneTreeDelta {
            tree,
            sigmoid: true,
            ..
        } => {
            let t = format_expr_latex_raw(tree, opts);
            format!("(2\\sigma({t}) - 1)")
        }
        SlimBlock::OneTreeDelta {
            tree,
            sigmoid: false,
            ..
        } => {
            let t = format_expr_latex_raw(tree, opts);
            format!("\\left(1 - \\frac{{2}}{{1 + |{t}|}}\\right)")
        }
    }
}

fn format_block_standalone_infix(block: &SlimBlock, opts: &FormatOptions<'_>) -> String {
    let mul = if opts.unicode { "·" } else { "*" };
    match block {
        SlimBlock::Base(expr) => format_expr_infix_raw(expr, opts),
        SlimBlock::TwoTreeDelta { ms, operator, .. }
        | SlimBlock::OneTreeDelta { ms, operator, .. } => {
            let core = format_delta_core_infix(block, opts);
            let abs_ms = format_float(ms.abs(), opts.precision);
            let neg = *ms < 0.0;
            match operator {
                SlimOperator::Sum => {
                    if neg {
                        format!("-{abs_ms} {mul} {core}")
                    } else {
                        format!("{abs_ms} {mul} {core}")
                    }
                }
                SlimOperator::Mul => {
                    if neg {
                        format!("(1 - {abs_ms} {mul} {core})")
                    } else {
                        format!("(1 + {abs_ms} {mul} {core})")
                    }
                }
            }
        }
    }
}

fn format_block_standalone_latex(block: &SlimBlock, opts: &FormatOptions<'_>) -> String {
    match block {
        SlimBlock::Base(expr) => format_expr_latex_raw(expr, opts),
        SlimBlock::TwoTreeDelta { ms, operator, .. }
        | SlimBlock::OneTreeDelta { ms, operator, .. } => {
            let core = format_delta_core_latex(block, opts);
            let abs_ms = format_float_latex(ms.abs(), opts.precision);
            let neg = *ms < 0.0;
            match operator {
                SlimOperator::Sum => {
                    if neg {
                        format!("-{abs_ms} \\cdot {core}")
                    } else {
                        format!("{abs_ms} \\cdot {core}")
                    }
                }
                SlimOperator::Mul => {
                    if neg {
                        format!("(1 - {abs_ms} \\cdot {core})")
                    } else {
                        format!("(1 + {abs_ms} \\cdot {core})")
                    }
                }
            }
        }
    }
}

fn append_joined_block_infix(
    out: &mut String,
    index: usize,
    n_blocks: usize,
    model_op: SlimOperator,
    block: &SlimBlock,
    opts: &FormatOptions<'_>,
) {
    let mul = if opts.unicode { "·" } else { "*" };
    if index == 0 {
        match block {
            SlimBlock::Base(expr) => {
                let s = format_expr_infix_raw(expr, opts);
                if model_op == SlimOperator::Mul && n_blocks > 1 && has_top_level_add_sub(expr) {
                    let _ = write!(out, "({s})");
                } else {
                    out.push_str(&s);
                }
            }
            _ => out.push_str(&format_block_standalone_infix(block, opts)),
        }
        return;
    }

    match block {
        SlimBlock::Base(expr) => {
            let s = format_expr_infix_raw(expr, opts);
            match model_op {
                SlimOperator::Sum => {
                    let _ = write!(out, " + {s}");
                }
                SlimOperator::Mul => {
                    if has_top_level_add_sub(expr) {
                        let _ = write!(out, " {mul} ({s})");
                    } else {
                        let _ = write!(out, " {mul} {s}");
                    }
                }
            }
        }
        SlimBlock::TwoTreeDelta { ms, .. } | SlimBlock::OneTreeDelta { ms, .. } => {
            let core = format_delta_core_infix(block, opts);
            let abs_ms = format_float(ms.abs(), opts.precision);
            let neg = *ms < 0.0;
            match model_op {
                SlimOperator::Sum => {
                    let sign = if neg { "-" } else { "+" };
                    let _ = write!(out, " {sign} {abs_ms} {mul} {core}");
                }
                SlimOperator::Mul => {
                    let sign = if neg { "-" } else { "+" };
                    let _ = write!(out, " {mul} (1 {sign} {abs_ms} {mul} {core})");
                }
            }
        }
    }
}

fn append_joined_block_latex(
    out: &mut String,
    index: usize,
    n_blocks: usize,
    model_op: SlimOperator,
    block: &SlimBlock,
    opts: &FormatOptions<'_>,
) {
    if index == 0 {
        match block {
            SlimBlock::Base(expr) => {
                let s = format_expr_latex_raw(expr, opts);
                if model_op == SlimOperator::Mul && n_blocks > 1 && has_top_level_add_sub(expr) {
                    let _ = write!(out, "({s})");
                } else {
                    out.push_str(&s);
                }
            }
            _ => out.push_str(&format_block_standalone_latex(block, opts)),
        }
        return;
    }

    match block {
        SlimBlock::Base(expr) => {
            let s = format_expr_latex_raw(expr, opts);
            match model_op {
                SlimOperator::Sum => {
                    let _ = write!(out, " + {s}");
                }
                SlimOperator::Mul => {
                    if has_top_level_add_sub(expr) {
                        let _ = write!(out, " \\cdot ({s})");
                    } else {
                        let _ = write!(out, " \\cdot {s}");
                    }
                }
            }
        }
        SlimBlock::TwoTreeDelta { ms, .. } | SlimBlock::OneTreeDelta { ms, .. } => {
            let core = format_delta_core_latex(block, opts);
            let abs_ms = format_float_latex(ms.abs(), opts.precision);
            let neg = *ms < 0.0;
            match model_op {
                SlimOperator::Sum => {
                    let sign = if neg { "-" } else { "+" };
                    let _ = write!(out, " {sign} {abs_ms} \\cdot {core}");
                }
                SlimOperator::Mul => {
                    let sign = if neg { "-" } else { "+" };
                    let _ = write!(out, " \\cdot (1 {sign} {abs_ms} \\cdot {core})");
                }
            }
        }
    }
}

fn format_block_inner_formulas(block: &SlimBlock, opts: &FormatOptions<'_>) -> Vec<String> {
    match block {
        SlimBlock::Base(expr) | SlimBlock::OneTreeDelta { tree: expr, .. } => {
            vec![format_expr_infix_raw(expr, opts)]
        }
        SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
            vec![
                format_expr_infix_raw(tree1, opts),
                format_expr_infix_raw(tree2, opts),
            ]
        }
    }
}

fn format_feature_list(features: &[usize], opts: &FormatOptions<'_>) -> String {
    if features.is_empty() {
        return "none".to_string();
    }
    let mut out = String::new();
    for (i, &idx) in features.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&feature_name(idx, opts));
    }
    out
}

/// Formats a [`SlimIndividual`] as an exact human-readable mathematical formula across all
/// six SLIM variants (`SLIM+SIG2`, `SLIM*SIG2`, `SLIM+SIG1`, `SLIM*SIG1`, `SLIM+ABS`, `SLIM*ABS`).
///
/// # Errors
///
/// Returns [`SlimError::PredictionUnavailable`] if `ind.blocks` is `None` (`reconstruct = false`),
/// or [`SlimError::InvalidInput`] if `blocks` is empty.
pub fn format_slim_formula(ind: &SlimIndividual, opts: &FormatOptions<'_>) -> Result<String> {
    let blocks = require_blocks(ind)?;
    let model_op = ind.version.operator();
    let n_blocks = blocks.len();
    let mut out = String::new();

    for (idx, block) in blocks.iter().enumerate() {
        if opts.simplify == SimplifyMode::None {
            append_joined_block_infix(&mut out, idx, n_blocks, model_op, block, opts);
        } else {
            let simplified = simplify_slim_block(block, opts.simplify);
            append_joined_block_infix(&mut out, idx, n_blocks, model_op, &simplified, opts);
        }
    }

    Ok(out)
}

/// Formats a [`SlimIndividual`] as an exact LaTeX mathematical expression.
///
/// # Errors
///
/// Returns [`SlimError::PredictionUnavailable`] if `ind.blocks` is `None` (`reconstruct = false`),
/// or [`SlimError::InvalidInput`] if `blocks` is empty.
pub fn format_slim_latex(ind: &SlimIndividual, opts: &FormatOptions<'_>) -> Result<String> {
    let blocks = require_blocks(ind)?;
    let model_op = ind.version.operator();
    let n_blocks = blocks.len();
    let mut out = String::new();

    for (idx, block) in blocks.iter().enumerate() {
        if opts.simplify == SimplifyMode::None {
            append_joined_block_latex(&mut out, idx, n_blocks, model_op, block, opts);
        } else {
            let simplified = simplify_slim_block(block, opts.simplify);
            append_joined_block_latex(&mut out, idx, n_blocks, model_op, &simplified, opts);
        }
    }

    Ok(out)
}

/// Formats a [`SlimIndividual`] as an intuitive hierarchical tree showing the model header,
/// protected-division and clamping legend, base block, each delta block with its metadata and
/// formula, and expanded inner expression trees.
///
/// # Errors
///
/// Returns [`SlimError::PredictionUnavailable`] if `ind.blocks` is `None` (`reconstruct = false`),
/// or [`SlimError::InvalidInput`] if `blocks` is empty.
pub fn format_slim_tree(ind: &SlimIndividual, opts: &FormatOptions<'_>) -> Result<String> {
    let blocks = require_blocks(ind)?;
    let mut out = String::new();

    let combiner = match ind.version.operator() {
        SlimOperator::Sum => "+",
        SlimOperator::Mul => {
            if opts.unicode {
                "·"
            } else {
                "*"
            }
        }
    };
    let legend = if opts.unicode {
        LEGEND_UNICODE
    } else {
        LEGEND_ASCII
    };
    let (branch_mid, branch_last, cont_mid, cont_last, delta_sym) = if opts.unicode {
        ("├── ", "└── ", "│   ", "    ", "Δ")
    } else {
        ("|-- ", "\\-- ", "|   ", "    ", "D")
    };

    let _ = writeln!(
        out,
        "SLIM-GSGP Model ({}) | combiner: {combiner} | blocks: {} | nodes: {} | depth: {}",
        ind.version,
        blocks.len(),
        ind.nodes_count,
        ind.depth,
    );
    let _ = write!(out, "{legend}");

    let n_blocks = blocks.len();
    for (idx, raw_block) in blocks.iter().enumerate() {
        let is_last = idx + 1 == n_blocks;
        let branch = if is_last { branch_last } else { branch_mid };
        let child_prefix = if is_last { cont_last } else { cont_mid };

        let alg_block = simplify_slim_block(raw_block, SimplifyMode::Algebraic);
        let degenerate = is_block_degenerate(raw_block, &alg_block);
        let disp_block = display_block(raw_block, &alg_block, opts.simplify);

        let feats: Vec<usize> = block_feature_counts(raw_block).into_keys().collect();
        let feat_str = format_feature_list(&feats, opts);
        let kind = block_kind(raw_block);
        let deg_tag = if degenerate { " [degenerate]" } else { "" };

        if idx == 0 {
            let _ = write!(
                out,
                "\n{branch}B0 [{kind}]{deg_tag} (nodes={}, depth={}, features={{{feat_str}}})",
                raw_block.node_count(),
                raw_block.depth(),
            );
        } else {
            let ms_part = match block_ms(raw_block) {
                Some(ms) => format!("ms={}, ", format_float(ms, opts.precision)),
                None => String::new(),
            };
            let _ = write!(
                out,
                "\n{branch}{delta_sym}{idx} [{kind}]{deg_tag} ({ms_part}nodes={}, depth={}, features={{{feat_str}}})",
                raw_block.node_count(),
                raw_block.depth(),
            );
        }

        let formula = format_block_standalone_infix(&disp_block, opts);
        let _ = write!(out, "\n{child_prefix}formula: {formula}");

        match &*disp_block {
            SlimBlock::Base(expr) => {
                let _ = write!(out, "\n{child_prefix}tree:\n");
                write_expr_tree_indented(&mut out, expr, child_prefix, opts);
            }
            SlimBlock::OneTreeDelta { tree, .. } => {
                let _ = write!(out, "\n{child_prefix}T:\n");
                write_expr_tree_indented(&mut out, tree, child_prefix, opts);
            }
            SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
                let _ = write!(out, "\n{child_prefix}T1:\n");
                write_expr_tree_indented(&mut out, tree1, child_prefix, opts);
                let _ = write!(out, "\n{child_prefix}T2:\n");
                write_expr_tree_indented(&mut out, tree2, child_prefix, opts);
            }
        }
    }

    Ok(out)
}

fn write_dot_expr_tree(
    out: &mut String,
    parent_id: &str,
    edge_label: &str,
    prefix: &str,
    expr: &ExprNode,
    opts: &FormatOptions<'_>,
) {
    let mut next_id = 0usize;
    let root_id = format!("{prefix}_n{next_id}");
    next_id += 1;

    let _ = writeln!(
        out,
        "  {parent_id} -> {root_id} [label=\"{}\", style=dashed];",
        escape_dot_label(edge_label),
    );

    let mut stack: Vec<(String, &ExprNode)> = Vec::with_capacity(64);
    stack.push((root_id, expr));

    while let Some((node_id, node)) = stack.pop() {
        let label = escape_dot_label(&expr_node_label(node, opts));
        let fill = match node {
            ExprNode::Terminal(_) => "#E6F2F6",
            ExprNode::Constant(_) => "#F5F5F5",
            ExprNode::Binary { .. } => "#FFFFFF",
        };
        let _ = writeln!(
            out,
            "  {node_id} [label=\"{label}\", shape=ellipse, style=filled, fillcolor=\"{fill}\"];",
        );
        if let ExprNode::Binary { left, right, .. } = node {
            let left_id = format!("{prefix}_n{next_id}");
            next_id += 1;
            let right_id = format!("{prefix}_n{next_id}");
            next_id += 1;
            let _ = writeln!(out, "  {node_id} -> {left_id};");
            let _ = writeln!(out, "  {node_id} -> {right_id};");
            stack.push((right_id, right));
            stack.push((left_id, left));
        }
    }
}

/// Exports a [`SlimIndividual`] to Graphviz DOT format.
///
/// When `expand_inner_trees` is `true`, each block's inner expression tree(s) are emitted
/// iteratively as child AST nodes connected with dashed edges. All dynamic labels are escaped
/// safely for Graphviz quoted strings.
///
/// # Errors
///
/// Returns [`SlimError::PredictionUnavailable`] if `ind.blocks` is `None` (`reconstruct = false`),
/// or [`SlimError::InvalidInput`] if `blocks` is empty.
pub fn to_slim_dot(
    ind: &SlimIndividual,
    opts: &FormatOptions<'_>,
    expand_inner_trees: bool,
) -> Result<String> {
    let blocks = require_blocks(ind)?;
    let mut out = String::new();
    let op_sym = match ind.version.operator() {
        SlimOperator::Sum => "+",
        SlimOperator::Mul => {
            if opts.unicode {
                "·"
            } else {
                "*"
            }
        }
    };
    let delta_sym = if opts.unicode { "Δ" } else { "D" };

    let _ = writeln!(out, "digraph slim_model {{");
    let _ = writeln!(out, "  rankdir=TB;");
    let _ = writeln!(out, "  node [fontname=\"Helvetica\"];");
    let _ = writeln!(
        out,
        "  root [label=\"{}\\ncombiner: {} | blocks: {} | nodes: {} | depth: {}\\nclamp [-1e12, 1e12]\", shape=box, style=\"rounded,filled\", fillcolor=\"#46788E\", fontcolor=\"white\"];",
        escape_dot_label(ind.version.as_str()),
        escape_dot_label(op_sym),
        blocks.len(),
        ind.nodes_count,
        ind.depth,
    );

    for (idx, raw_block) in blocks.iter().enumerate() {
        let alg_block = simplify_slim_block(raw_block, SimplifyMode::Algebraic);
        let degenerate = is_block_degenerate(raw_block, &alg_block);
        let disp_block = display_block(raw_block, &alg_block, opts.simplify);

        let block_id = format!("b{idx}");
        let header = if idx == 0 {
            format!("B0 [{}]", block_kind(raw_block))
        } else {
            let ms_str = block_ms(raw_block).map_or_else(String::new, |m| {
                format!(", ms={}", format_float(m, opts.precision))
            });
            let deg_str = if degenerate { " [degenerate]" } else { "" };
            format!(
                "{delta_sym}{idx} [{}{ms_str}]{deg_str}",
                block_kind(raw_block)
            )
        };
        let formula = format_block_standalone_infix(&disp_block, opts);
        let fill = if idx == 0 {
            "#78B7C9"
        } else if degenerate {
            "#BDBDBD"
        } else {
            "#F6E093"
        };

        let _ = writeln!(
            out,
            "  {block_id} [label=\"{}\\n{}\", shape=box, style=\"rounded,filled\", fillcolor=\"{fill}\"];",
            escape_dot_label(&header),
            escape_dot_label(&formula),
        );
        let _ = writeln!(out, "  root -> {block_id};");

        if expand_inner_trees {
            match &*disp_block {
                SlimBlock::Base(expr) => {
                    write_dot_expr_tree(
                        &mut out,
                        &block_id,
                        "expr",
                        &format!("b{idx}_t0"),
                        expr,
                        opts,
                    );
                }
                SlimBlock::OneTreeDelta { tree, .. } => {
                    write_dot_expr_tree(
                        &mut out,
                        &block_id,
                        "T",
                        &format!("b{idx}_t0"),
                        tree,
                        opts,
                    );
                }
                SlimBlock::TwoTreeDelta { tree1, tree2, .. } => {
                    write_dot_expr_tree(
                        &mut out,
                        &block_id,
                        "T1",
                        &format!("b{idx}_t0"),
                        tree1,
                        opts,
                    );
                    write_dot_expr_tree(
                        &mut out,
                        &block_id,
                        "T2",
                        &format!("b{idx}_t1"),
                        tree2,
                        opts,
                    );
                }
            }
        }
    }

    let _ = write!(out, "}}");
    Ok(out)
}

/// Builds a structural explanation of `ind` without requiring dataset evaluation.
///
/// Structural complexity (`SlimComplexity`) and per-feature usage (`FeatureUsage`) are
/// computed deterministically and independently of [`FormatOptions::simplify`].
///
/// # Errors
///
/// Returns [`SlimError::PredictionUnavailable`] if `ind.blocks` is `None` (`reconstruct = false`),
/// or [`SlimError::InvalidInput`] if `blocks` is empty.
pub fn explain_slim(ind: &SlimIndividual, opts: &FormatOptions<'_>) -> Result<SlimExplanation> {
    let blocks = require_blocks(ind)?;
    let n_blocks = blocks.len();
    let model_op = ind.version.operator();

    let mut full_formula = String::new();
    let mut full_latex = String::new();
    let mut block_exps = Vec::with_capacity(n_blocks);
    let mut total_raw_expr_nodes = 0usize;
    let mut total_simplified_expr_nodes = 0usize;

    // feature_index -> (base_count, delta_count, effective_count, blocks_present)
    let mut feature_acc: BTreeMap<usize, (usize, usize, usize, Vec<usize>)> = BTreeMap::new();

    for (idx, raw_block) in blocks.iter().enumerate() {
        let alg_block = simplify_slim_block(raw_block, SimplifyMode::Algebraic);
        let disp_block = display_block(raw_block, &alg_block, opts.simplify);

        let raw_expr_nodes = block_expr_node_count(raw_block);
        let simplified_expr_nodes = block_expr_node_count(&alg_block);
        total_raw_expr_nodes = total_raw_expr_nodes.saturating_add(raw_expr_nodes);
        total_simplified_expr_nodes =
            total_simplified_expr_nodes.saturating_add(simplified_expr_nodes);

        let local_features = block_feature_counts(raw_block);
        let alg_features = block_feature_counts(&alg_block);
        let block_feat_indices: Vec<usize> = local_features.keys().copied().collect();
        for (feat_idx, count) in local_features {
            let entry = feature_acc.entry(feat_idx).or_insert((0, 0, 0, Vec::new()));
            if idx == 0 {
                entry.0 = entry.0.saturating_add(count);
            } else {
                entry.1 = entry.1.saturating_add(count);
            }
            entry.2 = entry
                .2
                .saturating_add(alg_features.get(&feat_idx).copied().unwrap_or(0));
            entry.3.push(idx);
        }

        append_joined_block_infix(
            &mut full_formula,
            idx,
            n_blocks,
            model_op,
            &disp_block,
            opts,
        );
        append_joined_block_latex(&mut full_latex, idx, n_blocks, model_op, &disp_block, opts);

        block_exps.push(BlockExplanation {
            index: idx,
            kind: block_kind(raw_block).to_string(),
            ms: block_ms(raw_block),
            nodes: raw_block.node_count(),
            depth: raw_block.depth(),
            raw_expr_nodes,
            simplified_expr_nodes,
            is_degenerate: is_block_degenerate(raw_block, &alg_block),
            features: block_feat_indices,
            formula: format_block_standalone_infix(&disp_block, opts),
            latex: format_block_standalone_latex(&disp_block, opts),
            inner_formulas: format_block_inner_formulas(&disp_block, opts),
            contribution: None,
        });
    }

    let unique_features: Vec<usize> = feature_acc.keys().copied().collect();
    let grand_total_features: usize = feature_acc.values().fold(0usize, |acc, (b, d, _, _)| {
        acc.saturating_add(*b).saturating_add(*d)
    });

    let mut features: Vec<FeatureUsage> = feature_acc
        .into_iter()
        .map(
            |(feature_index, (base_count, delta_count, effective_count, blocks_present))| {
                let total_count = base_count.saturating_add(delta_count);
                let usage_share = if grand_total_features == 0 {
                    0.0
                } else {
                    (total_count as f64) / (grand_total_features as f64)
                };
                FeatureUsage {
                    feature_index,
                    feature_name: feature_name(feature_index, opts).into_owned(),
                    base_count,
                    delta_count,
                    total_count,
                    effective_count,
                    blocks_present,
                    usage_share,
                }
            },
        )
        .collect();

    features.sort_by(|a, b| {
        b.total_count
            .cmp(&a.total_count)
            .then_with(|| a.feature_index.cmp(&b.feature_index))
    });

    let redundancy_ratio = if total_raw_expr_nodes == 0 {
        0.0
    } else {
        (total_raw_expr_nodes.saturating_sub(total_simplified_expr_nodes) as f64)
            / (total_raw_expr_nodes as f64)
    };

    let complexity = SlimComplexity {
        version: ind.version,
        n_blocks,
        n_delta_blocks: n_blocks.saturating_sub(1),
        total_nodes: ind.nodes_count,
        raw_expr_nodes: total_raw_expr_nodes,
        simplified_expr_nodes: total_simplified_expr_nodes,
        redundancy_ratio,
        depth: ind.depth,
        unique_features,
    };

    Ok(SlimExplanation {
        version: ind.version,
        formula: full_formula,
        latex: full_latex,
        complexity,
        features,
        blocks: block_exps,
        metric_name: None,
        minimization: None,
        full_fitness: None,
        n_samples: None,
    })
}

fn rms_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = vals.iter().map(|&v| v * v).sum();
    (sum_sq / (vals.len() as f64)).sqrt()
}

fn rms_diff(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum();
    (sum_sq / (a.len() as f64)).sqrt()
}

/// Builds a complete structural and data-evaluated explanation of `ind` on `(x, y)`.
///
/// Evaluates each block once via [`SlimBlock::eval`], aggregates cumulative prefix
/// predictions `y_hat_k` via [`aggregate_slim_semantics`] (bit-exact to
/// [`SlimIndividual::predict`]), and computes exact leave-one-block-out ablation for every
/// delta block `k = 1..n_blocks`.
///
/// # Errors
///
/// Returns [`SlimError::PredictionUnavailable`] if `ind.blocks` is `None`,
/// [`SlimError::ShapeMismatch`] if `x.n_rows() != y.len()` or `ind.n_features` mismatches
/// `x.n_cols()`, [`SlimError::InvalidInput`] if `blocks` is empty or any expression tree
/// references an out-of-bounds feature column, or [`SlimError::InvalidConfig`] if
/// `minimization` contradicts a built-in `metric` (for example RMSE with maximization).
pub fn explain_slim_on_data(
    ind: &SlimIndividual,
    x: &Matrix,
    y: &[f64],
    metric: &FitnessMetric,
    minimization: bool,
    opts: &FormatOptions<'_>,
) -> Result<SlimExplanation> {
    crate::utils::validate_fitness_direction(metric, minimization)?;
    let blocks = require_blocks(ind)?;
    check_matching_samples(x, y)?;
    check_n_features(ind.n_features, x)?;

    let mut block_sems: Vec<Vec<f64>> = Vec::with_capacity(blocks.len());
    for block in blocks {
        block_sems.push(block.eval(x)?);
    }

    let mut explanation = explain_slim(ind, opts)?;
    let operator = ind.version.operator();
    let refs: Vec<&[f64]> = block_sems.iter().map(Vec::as_slice).collect();
    let n_blocks = refs.len();

    let mut cum_fitnesses = Vec::with_capacity(n_blocks);
    let mut step_rms = Vec::with_capacity(n_blocks);
    let mut prev_pred: Option<Vec<f64>> = None;
    // Running unclamped left fold: the same operation order as `aggregate_slim_semantics` on
    // each prefix, so every `y_hat` is bit-identical, at O(B * N) instead of O(B^2 * N).
    let mut prefix_acc = refs[0].to_vec();

    for (k, &block_sem) in refs.iter().enumerate() {
        if k > 0 {
            accumulate_slice_in_place(&mut prefix_acc, block_sem, operator);
        }
        let mut y_hat = prefix_acc.clone();
        clamp_slice_in_place(&mut y_hat, CLAMP_MIN, CLAMP_MAX);
        let fit = evaluate_fitness(metric, y, &y_hat);
        let rms = match &prev_pred {
            None => rms_slice(&y_hat),
            Some(prev) => rms_diff(&y_hat, prev),
        };
        cum_fitnesses.push(fit);
        step_rms.push(rms);
        prev_pred = Some(y_hat);
    }

    let full_fitness = cum_fitnesses[n_blocks - 1];
    let mut loo_refs: Vec<&[f64]> = Vec::with_capacity(n_blocks.saturating_sub(1));

    for (k, block_exp) in explanation.blocks.iter_mut().enumerate() {
        let cumulative_fitness = cum_fitnesses[k];
        let marginal_improvement = if k == 0 {
            None
        } else {
            let prev = cum_fitnesses[k - 1];
            Some(if minimization {
                prev - cumulative_fitness
            } else {
                cumulative_fitness - prev
            })
        };

        let (loo_fitness, loo_fitness_degradation) = if k == 0 {
            (None, None)
        } else {
            loo_refs.clear();
            loo_refs.extend_from_slice(&refs[..k]);
            loo_refs.extend_from_slice(&refs[k + 1..]);
            let y_loo = aggregate_slim_semantics(&loo_refs, operator);
            let fit_loo = evaluate_fitness(metric, y, &y_loo);
            let degradation = if minimization {
                fit_loo - full_fitness
            } else {
                full_fitness - fit_loo
            };
            (Some(fit_loo), Some(degradation))
        };

        block_exp.contribution = Some(BlockContribution {
            cumulative_fitness,
            marginal_improvement,
            step_output_rms: step_rms[k],
            loo_fitness,
            loo_fitness_degradation,
        });
    }

    explanation.metric_name = Some(metric.name().to_string());
    explanation.minimization = Some(minimization);
    explanation.full_fitness = Some(full_fitness);
    explanation.n_samples = Some(y.len());

    Ok(explanation)
}
