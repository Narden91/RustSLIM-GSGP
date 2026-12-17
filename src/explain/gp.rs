//! Human-readable formula and LaTeX formatting for Standard GP individuals.

use super::expr::{format_expr_infix, format_expr_latex};
use super::FormatOptions;
use crate::algorithms::gp::GpIndividual;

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
