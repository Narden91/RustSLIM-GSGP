//! Human-readable formatting, Graphviz DOT export, and quantitative explainability for Standard GP models.

use super::expr::{
    expr_features, expr_node_label, feature_name, format_expr_infix, format_expr_infix_raw,
    format_expr_latex, format_expr_latex_raw, format_expr_tree, format_float, simplify_expr,
};
use super::{escape_dot_label, FormatOptions, SimplifyMode};
use crate::algorithms::gp::GpIndividual;
use crate::fitness::evaluate_fitness;
use crate::fs_io::save_json_atomic;
use crate::tree::ExprNode;
use crate::types::{FitnessMetric, Matrix, Result, SlimError};
use crate::utils::{check_matching_samples, std_dev, validate_fitness_direction};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::fmt::Write as _;
use std::path::Path;

/// Structural complexity summary of a Standard GP [`ExprNode`] tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpComplexity {
    /// Total number of nodes in the expression tree.
    pub nodes: usize,
    /// Maximum depth of the expression tree (a single leaf has depth `1`).
    pub depth: usize,
    /// Number of feature terminal leaves (`ExprNode::Terminal`).
    pub terminals: usize,
    /// Number of numeric constant leaves (`ExprNode::Constant`).
    pub constants: usize,
    /// Number of distinct feature columns referenced in the explained tree.
    pub active_features: usize,
}

/// Occurrence statistics for one input feature in a Standard GP expression tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpFeatureUsage {
    /// Zero-based feature column index.
    pub feature_index: usize,
    /// Display name from [`FormatOptions::feature_names`] or fallback `x{feature_index}`.
    pub feature_name: String,
    /// Number of terminal occurrences in the unsimplified expression tree.
    pub raw_count: usize,
    /// Number of terminal occurrences remaining after [`SimplifyMode::Algebraic`] simplification.
    #[serde(default)]
    pub effective_count: usize,
    /// Share of raw feature-terminal occurrences across the tree.
    pub usage_share: f64,
}

/// Complete structural explanation of a Standard GP [`ExprNode`] tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpExplanation {
    /// Unsimplified human-readable mathematical formula.
    pub formula: String,
    /// Unsimplified LaTeX mathematical expression.
    pub latex: String,
    /// Human-readable formula after applying the requested [`SimplifyMode`].
    pub simplified_formula: String,
    /// LaTeX expression after applying the requested [`SimplifyMode`].
    pub simplified_latex: String,
    /// Hierarchical pure-ASCII tree view after applying the requested [`SimplifyMode`].
    pub tree_ascii: String,
    /// Graphviz DOT representation after applying the requested [`SimplifyMode`].
    pub dot: String,
    /// Structural complexity metrics for the simplified tree.
    pub complexity: GpComplexity,
    /// Per-feature usage sorted by `raw_count` descending, then `feature_index` ascending.
    pub features: Vec<GpFeatureUsage>,
}

/// Data-evaluated explanation of a Standard GP [`ExprNode`] tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpDataExplanation {
    /// Structural GP explanation.
    pub explanation: GpExplanation,
    /// Number of evaluated samples (`x_data.n_rows()`).
    pub n_samples: usize,
    /// Root mean square of model predictions on `x_data`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub prediction_rms: f64,
    /// Mean of model predictions on `x_data`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub prediction_mean: f64,
    /// Population standard deviation (`ddof = 0`) of model predictions on `x_data`.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub prediction_std: f64,
    /// Minimum model prediction on `x_data` (`NaN` if any prediction is `NaN`).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub prediction_min: f64,
    /// Maximum model prediction on `x_data` (`NaN` if any prediction is `NaN`).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub prediction_max: f64,
    /// Fitness metric name when `metric` was provided.
    pub metric_name: Option<String>,
    /// Optimization direction (`true` = minimize) when `metric` has a known direction.
    pub minimization: Option<bool>,
    /// Evaluated fitness value when `y_true` and `metric` were provided.
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub fitness: Option<f64>,
}

impl GpExplanation {
    /// Renders a concise multi-line structural report for this GP expression tree.
    #[must_use]
    pub fn format_report(&self, unicode: bool) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "GP Explanation");
        let _ = writeln!(
            out,
            "Structure: nodes={} | depth={} | terminals={} | constants={} | active_features={}",
            self.complexity.nodes,
            self.complexity.depth,
            self.complexity.terminals,
            self.complexity.constants,
            self.complexity.active_features,
        );
        let arrow = if unicode { "→" } else { "->" };
        let _ = writeln!(out, "Raw Formula: {}", self.formula);
        let _ = writeln!(out, "Simplified ({arrow}): {}", self.simplified_formula);
        if !self.features.is_empty() {
            let _ = writeln!(out, "Features ({} distinct raw):", self.features.len());
            for f in &self.features {
                let _ = writeln!(
                    out,
                    "  {} (x{}): raw={}, effective={}, share={:.1}%",
                    f.feature_name,
                    f.feature_index,
                    f.raw_count,
                    f.effective_count,
                    f.usage_share * 100.0,
                );
            }
        }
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

impl GpDataExplanation {
    /// Renders a concise multi-line structural and prediction summary report.
    #[must_use]
    pub fn format_report(&self, unicode: bool) -> String {
        let mut out = self.explanation.format_report(unicode);
        let _ = write!(
            out,
            "\nPredictions (n_samples={}): mean={} | std={} | rms={} | min={} | max={}",
            self.n_samples,
            format_float(self.prediction_mean, 6),
            format_float(self.prediction_std, 6),
            format_float(self.prediction_rms, 6),
            format_float(self.prediction_min, 6),
            format_float(self.prediction_max, 6),
        );
        if let (Some(metric), Some(fit)) = (self.metric_name.as_deref(), self.fitness) {
            let dir_str = match self.minimization {
                Some(true) => " (minimize)",
                Some(false) => " (maximize)",
                None => "",
            };
            let _ = write!(
                out,
                "\nEvaluation: metric={metric}{dir_str} | fitness={}",
                format_float(fit, 6),
            );
        }
        out
    }

    /// Serializes this data explanation as a pretty-printed JSON string.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Serialization`] if JSON serialization fails.
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Atomically writes this data explanation as pretty-printed JSON to `path`.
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

/// Formats a [`GpIndividual`]'s expression tree as a human-readable infix formula.
///
/// Applies [`FormatOptions::simplify`] before rendering and formats protected division
/// explicitly as `⊘` (when `opts.unicode` is `true`) or `pdiv(a, b)` (when `false`).
#[must_use]
pub fn format_gp_formula(ind: &GpIndividual, opts: &FormatOptions<'_>) -> String {
    format_expr_infix(&ind.expr, opts)
}

/// Formats a [`GpIndividual`]'s expression tree as a LaTeX math expression.
///
/// Applies [`FormatOptions::simplify`] before rendering and formats protected division
/// explicitly as infix `\oslash`.
#[must_use]
pub fn format_gp_latex(ind: &GpIndividual, opts: &FormatOptions<'_>) -> String {
    format_expr_latex(&ind.expr, opts)
}

/// Formats an [`ExprNode`] iteratively as an indented Unicode or ASCII tree hierarchy.
///
/// Applies [`FormatOptions::simplify`] before rendering.
#[must_use]
pub fn format_gp_tree(node: &ExprNode, opts: &FormatOptions<'_>) -> String {
    format_expr_tree(node, opts)
}

/// Exports an [`ExprNode`] to Graphviz DOT format iteratively (stack-safe for deep trees).
///
/// Applies [`FormatOptions::simplify`] before emitting nodes and escapes all dynamic labels
/// safely for Graphviz quoted strings.
#[must_use]
pub fn to_gp_dot(node: &ExprNode, opts: &FormatOptions<'_>) -> String {
    let simplified = if opts.simplify == SimplifyMode::None {
        Cow::Borrowed(node)
    } else {
        Cow::Owned(simplify_expr(node, opts.simplify))
    };

    let mut out = String::new();
    let _ = writeln!(out, "digraph gp_tree {{");
    let _ = writeln!(out, "  rankdir=TB;");
    let _ = writeln!(out, "  node [fontname=\"Helvetica\"];");

    let mut next_id = 0usize;
    let root_id = format!("n{next_id}");
    next_id += 1;

    let mut stack: Vec<(String, &ExprNode)> = Vec::with_capacity(64);
    stack.push((root_id, simplified.as_ref()));

    while let Some((node_id, cur)) = stack.pop() {
        let label = escape_dot_label(&expr_node_label(cur, opts));
        let fill = match cur {
            ExprNode::Terminal(_) => "#E6F2F6",
            ExprNode::Constant(_) => "#F5F5F5",
            ExprNode::Binary { .. } => "#FFFFFF",
        };
        let _ = writeln!(
            out,
            "  {node_id} [label=\"{label}\", shape=ellipse, style=filled, fillcolor=\"{fill}\"];",
        );
        if let ExprNode::Binary { left, right, .. } = cur {
            let left_id = format!("n{next_id}");
            next_id += 1;
            let right_id = format!("n{next_id}");
            next_id += 1;
            let _ = writeln!(out, "  {node_id} -> {left_id};");
            let _ = writeln!(out, "  {node_id} -> {right_id};");
            stack.push((right_id, right));
            stack.push((left_id, left));
        }
    }

    let _ = write!(out, "}}");
    out
}

/// Computes `(nodes, depth, terminals, constants)` iteratively for `expr`.
fn expr_stats(expr: &ExprNode) -> (usize, usize, usize, usize) {
    let mut nodes = 0usize;
    let mut max_depth = 0usize;
    let mut terminals = 0usize;
    let mut constants = 0usize;
    let mut stack: Vec<(&ExprNode, usize)> = Vec::with_capacity(64);
    stack.push((expr, 1));

    while let Some((node, depth)) = stack.pop() {
        nodes += 1;
        if depth > max_depth {
            max_depth = depth;
        }
        match node {
            ExprNode::Terminal(_) => terminals += 1,
            ExprNode::Constant(_) => constants += 1,
            ExprNode::Binary { left, right, .. } => {
                let next_depth = depth + 1;
                stack.push((right, next_depth));
                stack.push((left, next_depth));
            }
        }
    }

    (nodes, max_depth, terminals, constants)
}

/// Builds a complete structural explanation of `node` without requiring dataset evaluation.
///
/// `formula` and `latex` preserve the unsimplified expression; `simplified_formula`,
/// `simplified_latex`, `tree_ascii`, `dot`, and `complexity` reflect `simplify`.
/// `GpFeatureUsage::effective_count` always counts terminal occurrences after
/// [`SimplifyMode::Algebraic`] simplification (excluding algebraic introns such as `x1 - x1`),
/// while `usage_share` is computed over `raw_count`.
#[must_use]
pub fn explain_gp(
    node: &ExprNode,
    simplify: SimplifyMode,
    opts: &FormatOptions<'_>,
) -> GpExplanation {
    let formula = format_expr_infix_raw(node, opts);
    let latex = format_expr_latex_raw(node, opts);

    let simplified_node = if simplify == SimplifyMode::None {
        Cow::Borrowed(node)
    } else {
        Cow::Owned(simplify_expr(node, simplify))
    };

    let simplified_formula = format_expr_infix_raw(&simplified_node, opts);
    let simplified_latex = format_expr_latex_raw(&simplified_node, opts);

    let ascii_opts = FormatOptions {
        feature_names: opts.feature_names,
        simplify: SimplifyMode::None,
        precision: opts.precision,
        unicode: false,
    };
    let tree_ascii = format_expr_tree(&simplified_node, &ascii_opts);

    let dot_opts = FormatOptions {
        feature_names: opts.feature_names,
        simplify: SimplifyMode::None,
        precision: opts.precision,
        unicode: opts.unicode,
    };
    let dot = to_gp_dot(&simplified_node, &dot_opts);

    let (nodes, depth, terminals, constants) = expr_stats(&simplified_node);
    let simplified_features = expr_features(&simplified_node);

    let alg_node = if simplify == SimplifyMode::Algebraic {
        Cow::Borrowed(simplified_node.as_ref())
    } else {
        Cow::Owned(simplify_expr(node, SimplifyMode::Algebraic))
    };
    let alg_features = expr_features(&alg_node);
    let raw_features = expr_features(node);
    let grand_total_raw: usize = raw_features.values().copied().sum();

    let mut features: Vec<GpFeatureUsage> = raw_features
        .into_iter()
        .map(|(feature_index, raw_count)| {
            let effective_count = alg_features.get(&feature_index).copied().unwrap_or(0);
            let usage_share = if grand_total_raw == 0 {
                0.0
            } else {
                (raw_count as f64) / (grand_total_raw as f64)
            };
            GpFeatureUsage {
                feature_index,
                feature_name: feature_name(feature_index, opts).into_owned(),
                raw_count,
                effective_count,
                usage_share,
            }
        })
        .collect();

    features.sort_by(|a, b| {
        b.raw_count
            .cmp(&a.raw_count)
            .then_with(|| a.feature_index.cmp(&b.feature_index))
    });

    let complexity = GpComplexity {
        nodes,
        depth,
        terminals,
        constants,
        active_features: simplified_features.len(),
    };

    GpExplanation {
        formula,
        latex,
        simplified_formula,
        simplified_latex,
        tree_ascii,
        dot,
        complexity,
        features,
    }
}

fn summarize_predictions(preds: &[f64]) -> (f64, f64, f64, f64, f64) {
    let Some(&first) = preds.first() else {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    };

    let n = preds.len() as f64;
    let sum: f64 = preds.iter().sum();
    let mean = sum / n;
    let std = std_dev(preds);

    let max_abs = preds.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let rms = if !preds.iter().all(|v| v.is_finite()) {
        let sum_sq: f64 = preds.iter().map(|&v| v * v).sum();
        (sum_sq / n).sqrt()
    } else if max_abs == 0.0 {
        0.0
    } else {
        let scaled_sum_sq: f64 = preds
            .iter()
            .map(|&v| {
                let r = v / max_abs;
                r * r
            })
            .sum();
        max_abs * (scaled_sum_sq / n).sqrt()
    };

    let mut min_val = first;
    let mut max_val = first;
    for &v in preds.iter().skip(1) {
        if v.is_nan() || min_val.is_nan() {
            min_val = f64::NAN;
        } else if v < min_val {
            min_val = v;
        }
        if v.is_nan() || max_val.is_nan() {
            max_val = f64::NAN;
        } else if v > max_val {
            max_val = v;
        }
    }

    (rms, mean, std, min_val, max_val)
}

/// Builds a structural and data-evaluated explanation of `node` on `x_data` and optional `y_true`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if any expression terminal index exceeds `x_data.n_cols()`,
/// or if `metric` is `Some(_)` while `y_true` is `None`.
/// Returns [`SlimError::ShapeMismatch`] if `y_true` is `Some(y)` with `y.len() != x_data.n_rows()`.
/// Returns [`SlimError::InvalidConfig`] if `metric` has invalid parameters (such as non-positive
/// sigmoid `sigma`).
pub fn explain_gp_on_data(
    node: &ExprNode,
    x_data: &Matrix,
    y_true: Option<&[f64]>,
    metric: Option<FitnessMetric>,
    simplify: SimplifyMode,
    opts: &FormatOptions<'_>,
) -> Result<GpDataExplanation> {
    if y_true.is_none() && metric.is_some() {
        return Err(SlimError::InvalidInput(
            "cannot evaluate fitness metric without y_true targets".into(),
        ));
    }

    if let Some(y) = y_true {
        check_matching_samples(x_data, y)?;
    }

    if let Some(ref m) = metric {
        validate_fitness_direction(m, m.default_minimization().unwrap_or(true))?;
    }

    let predictions = node.eval(x_data)?;
    let (prediction_rms, prediction_mean, prediction_std, prediction_min, prediction_max) =
        summarize_predictions(&predictions);

    let (metric_name, minimization, fitness) = match (y_true, metric) {
        (Some(y), Some(ref m)) => {
            let fit = evaluate_fitness(m, y, &predictions);
            (
                Some(m.name().to_string()),
                m.default_minimization(),
                Some(fit),
            )
        }
        _ => (None, None, None),
    };

    let explanation = explain_gp(node, simplify, opts);

    Ok(GpDataExplanation {
        explanation,
        n_samples: x_data.n_rows(),
        prediction_rms,
        prediction_mean,
        prediction_std,
        prediction_min,
        prediction_max,
        metric_name,
        minimization,
        fitness,
    })
}
