//! Human-readable and quantitative explainability for SLIM-GSGP and GP models.
//!
//! This module provides iterative, stack-safe utilities for inspecting evolved models:
//! - Expression simplification ([`crate::explain::simplify_expr`],
//!   [`crate::explain::simplify_slim_block`]) with explicit exactness guarantees via
//!   [`SimplifyMode`].
//! - Precedence-aware mathematical infix formulas, LaTeX expressions, and hierarchical
//!   Unicode/ASCII trees for [`ExprNode`](crate::tree::ExprNode),
//!   [`GpIndividual`](crate::algorithms::gp::GpIndividual), and
//!   [`SlimIndividual`](crate::algorithms::slim::SlimIndividual).
//! - Graphviz DOT export ([`to_slim_dot`], [`to_gp_dot`]) for SLIM block structures and
//!   GP expression trees.
//! - Quantitative structural complexity, feature usage, cumulative block trajectory, and
//!   exact leave-one-block-out ablation ([`explain_slim`], [`explain_slim_on_data`],
//!   [`explain_gp`], [`explain_gp_on_data`]).
//!
//! # Numerical Conventions
//!
//! - Protected division ([`FunctionOp::Divide`](crate::types::FunctionOp::Divide)) returns
//!   `1.0` whenever `|b| <= 0.001` (or `b` is `NaN`). It is never rendered as bare `/`:
//!   it appears as `⊘` in Unicode infix, `pdiv(a, b)` in ASCII infix, and `\oslash` in LaTeX.
//! - Every binary expression node and every aggregated SLIM prediction is clamped to
//!   `[CLAMP_MIN, CLAMP_MAX]` (`[-1e12, 1e12]`).

mod expr;
mod gp;
mod slim;

use crate::fs_io::write_dot_escaped;
use serde::{Deserialize, Serialize};

pub use expr::{format_expr_infix, format_expr_latex, format_expr_tree, simplify_expr};
pub use gp::{
    explain_gp, explain_gp_on_data, format_gp_formula, format_gp_latex, format_gp_tree, to_gp_dot,
    GpComplexity, GpDataExplanation, GpExplanation, GpFeatureUsage,
};
pub use slim::{
    explain_slim, explain_slim_on_data, format_slim_formula, format_slim_latex, format_slim_tree,
    simplify_slim_block, to_slim_dot, BlockContribution, BlockExplanation, FeatureUsage,
    SlimComplexity, SlimExplanation,
};

/// Simplification level applied to expression trees before formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SimplifyMode {
    /// Keep the expression tree verbatim without rewriting.
    None,
    /// Apply only rules that are value-exact on all inputs, including `|x| > 1e12`,
    /// `±Infinity`, and `NaN` (up to `-0.0 + 0.0 -> +0.0` sign-bit normalization).
    Exact,
    /// Apply [`Self::Exact`] rules plus identities on terminals, zero annihilation, and
    /// structural self-cancellation (`e - e -> 0`, `e / e -> 1`) that are value-exact on
    /// all finite inputs in `[CLAMP_MIN, CLAMP_MAX]`.
    #[default]
    Algebraic,
}

/// Formatting options shared across expression, GP, and SLIM renderers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatOptions<'a> {
    /// Optional human-readable names for feature columns `0..n_features`.
    ///
    /// Indices without a non-empty entry fall back to `x{index}`.
    pub feature_names: Option<&'a [&'a str]>,
    /// Simplification mode applied before rendering formulas and trees.
    pub simplify: SimplifyMode,
    /// Maximum number of fractional digits printed for floating-point literals.
    pub precision: usize,
    /// Render Unicode math and box-drawing glyphs (`·`, `⊘`, `σ`, `├──`) when `true`,
    /// or pure ASCII (`*`, `pdiv(...)`, `sigmoid(...)`, `|--`) when `false`.
    pub unicode: bool,
}

impl Default for FormatOptions<'_> {
    fn default() -> Self {
        Self {
            feature_names: None,
            simplify: SimplifyMode::Algebraic,
            precision: 4,
            unicode: true,
        }
    }
}

pub(super) fn escape_dot_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    write_dot_escaped(s, &mut out, true);
    out
}
