//! Iterative simplification, formatting, and structural analysis for [`ExprNode`] trees.

use super::{escape_dot_label, FormatOptions, SimplifyMode};
use crate::functions::{apply_op_scalar_clamped, is_safe_divisor};
use crate::tree::{ExprKey, ExprNode};
use crate::types::{FunctionOp, CLAMP_MAX, CLAMP_MIN};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Target mathematical syntax shared by expression and SLIM formula renderers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RenderSyntax {
    Unicode,
    Ascii,
    Latex,
}

impl RenderSyntax {
    #[inline]
    pub(super) const fn from_opts(opts: &FormatOptions<'_>, latex: bool) -> Self {
        if latex {
            Self::Latex
        } else if opts.unicode {
            Self::Unicode
        } else {
            Self::Ascii
        }
    }

    #[inline]
    pub(super) const fn mul_op(self) -> &'static str {
        match self {
            Self::Unicode => "·",
            Self::Ascii => "*",
            Self::Latex => "\\cdot",
        }
    }
}

#[inline]
fn is_already_clamped(node: &ExprNode) -> bool {
    match node {
        ExprNode::Binary { .. } => true,
        ExprNode::Constant(c) => c.is_finite() && (CLAMP_MIN..=CLAMP_MAX).contains(c),
        ExprNode::Terminal(_) => false,
    }
}

fn simplify_binary(
    op: FunctionOp,
    left: ExprNode,
    right: ExprNode,
    left_non_finite: bool,
    right_non_finite: bool,
    mode: SimplifyMode,
) -> (ExprNode, bool) {
    // 1. Exact constant folding (bit-exact with `ExprNode::eval`).
    if let (ExprNode::Constant(a), ExprNode::Constant(b)) = (&left, &right) {
        let folded = apply_op_scalar_clamped(op, *a, *b);
        return (ExprNode::Constant(folded), !folded.is_finite());
    }

    // 2. Protected division by |c| <= 0.001 or NaN always yields 1.0 for every left operand.
    if op == FunctionOp::Divide && matches!(right, ExprNode::Constant(c) if !is_safe_divisor(c)) {
        return (ExprNode::Constant(1.0), false);
    }

    let algebraic = mode == SimplifyMode::Algebraic;
    let one_bits = 1.0_f64.to_bits();

    // 3. Identity elimination: unrestricted in Algebraic; restricted to already-clamped nodes in Exact.
    match op {
        FunctionOp::Add => {
            if matches!(right, ExprNode::Constant(c) if c == 0.0)
                && (algebraic || is_already_clamped(&left))
            {
                return (left, left_non_finite);
            }
            if matches!(left, ExprNode::Constant(c) if c == 0.0)
                && (algebraic || is_already_clamped(&right))
            {
                return (right, right_non_finite);
            }
        }
        FunctionOp::Subtract => {
            if matches!(right, ExprNode::Constant(c) if c == 0.0)
                && (algebraic || is_already_clamped(&left))
            {
                return (left, left_non_finite);
            }
        }
        FunctionOp::Multiply => {
            if matches!(right, ExprNode::Constant(c) if c.to_bits() == one_bits)
                && (algebraic || is_already_clamped(&left))
            {
                return (left, left_non_finite);
            }
            if matches!(left, ExprNode::Constant(c) if c.to_bits() == one_bits)
                && (algebraic || is_already_clamped(&right))
            {
                return (right, right_non_finite);
            }
        }
        FunctionOp::Divide => {
            if matches!(right, ExprNode::Constant(c) if c.to_bits() == one_bits)
                && (algebraic || is_already_clamped(&left))
            {
                return (left, left_non_finite);
            }
        }
    }

    // 4. Algebraic-only rules (value-exact on all finite inputs in [CLAMP_MIN, CLAMP_MAX]).
    //    Never simplify `0 / e -> 0` (false when |e| <= 0.001) and never reassociate floats.
    if algebraic {
        match op {
            FunctionOp::Multiply => {
                if matches!(right, ExprNode::Constant(c) if c == 0.0) && !left_non_finite {
                    return (ExprNode::Constant(0.0), false);
                }
                if matches!(left, ExprNode::Constant(c) if c == 0.0) && !right_non_finite {
                    return (ExprNode::Constant(0.0), false);
                }
            }
            FunctionOp::Subtract => {
                if !left_non_finite
                    && !right_non_finite
                    && ExprKey::from_ref(&left) == ExprKey::from_ref(&right)
                {
                    return (ExprNode::Constant(0.0), false);
                }
            }
            FunctionOp::Divide => {
                if !left_non_finite
                    && !right_non_finite
                    && ExprKey::from_ref(&left) == ExprKey::from_ref(&right)
                {
                    return (ExprNode::Constant(1.0), false);
                }
            }
            FunctionOp::Add => {}
        }
    }

    (
        ExprNode::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        },
        left_non_finite || right_non_finite,
    )
}

/// Simplifies an [`ExprNode`] iteratively in post-order according to `mode`.
///
/// - [`SimplifyMode::None`]: returns an exact clone without rewriting.
/// - [`SimplifyMode::Exact`]: applies constant folding (with `[CLAMP_MIN, CLAMP_MAX]` clamping
///   and protected division), `e / c -> 1.0` for `!(|c| > 0.001)`, and identity elimination
///   (`+0`, `-0`, `*1`, `/1`) only when the surviving operand is already clamped (`Binary` or
///   finite `Constant` within `[CLAMP_MIN, CLAMP_MAX]`). Preserves evaluated values on all
///   inputs including `|x| > 1e12`, `±Infinity`, and `NaN` (note that `-0.0 + 0.0` normalizes
///   the IEEE-754 zero sign bit to `+0.0`).
/// - [`SimplifyMode::Algebraic`]: adds identity elimination on terminals, zero annihilation
///   (`e * 0 -> 0`, `0 * e -> 0`), and structural self-cancellation (`e - e -> 0`, `e / e -> 1`)
///   for finite subtrees. Never simplifies `0 / e -> 0` (invalid when `|e| <= 0.001`) and never
///   reassociates floating-point operations.
#[must_use]
pub fn simplify_expr(expr: &ExprNode, mode: SimplifyMode) -> ExprNode {
    if mode == SimplifyMode::None {
        return expr.clone();
    }

    enum Frame<'a> {
        Visit(&'a ExprNode),
        Combine(FunctionOp),
    }

    let mut frames = Vec::with_capacity(64);
    let mut values: Vec<(ExprNode, bool)> = Vec::with_capacity(64);
    frames.push(Frame::Visit(expr));

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Visit(node) => match node {
                ExprNode::Terminal(idx) => values.push((ExprNode::Terminal(*idx), false)),
                ExprNode::Constant(c) => values.push((ExprNode::Constant(*c), !c.is_finite())),
                ExprNode::Binary { op, left, right } => {
                    frames.push(Frame::Combine(*op));
                    frames.push(Frame::Visit(right));
                    frames.push(Frame::Visit(left));
                }
            },
            Frame::Combine(op) => {
                if let (Some((right, right_nf)), Some((left, left_nf))) =
                    (values.pop(), values.pop())
                {
                    values.push(simplify_binary(op, left, right, left_nf, right_nf, mode));
                }
            }
        }
    }

    values.pop().map_or_else(|| expr.clone(), |(node, _)| node)
}

fn trim_decimal_zeros(s: &mut String) {
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
}

fn format_scientific(val: f64, precision: usize) -> String {
    let raw = format!("{val:.precision$e}");
    if let Some((mantissa, exp)) = raw.split_once('e') {
        let mut m = mantissa.to_string();
        trim_decimal_zeros(&mut m);
        if m == "-0" {
            m = "0".to_string();
        }
        format!("{m}e{exp}")
    } else {
        raw
    }
}

/// Formats a floating-point literal with up to `precision` fractional digits, trimming
/// trailing zeros and switching to scientific notation for extreme magnitudes or non-zero
/// values that would otherwise round to `0`.
pub(super) fn format_float(val: f64, precision: usize) -> String {
    if val.is_nan() {
        return "NaN".to_string();
    }
    if val.is_infinite() {
        return if val.is_sign_positive() {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }
    if val == 0.0 {
        return "0".to_string();
    }
    if val.abs() >= 1e9 {
        return format_scientific(val, precision);
    }
    let mut s = format!("{val:.precision$}");
    trim_decimal_zeros(&mut s);
    if s == "0" || s == "-0" {
        return format_scientific(val, precision);
    }
    s
}

/// Formats a formula constant like [`format_float`], but prints every digit when rounding would
/// move it across the protected-division threshold and so change the value of the formula.
fn format_constant(val: f64, precision: usize) -> String {
    let s = format_float(val, precision);
    if s.parse::<f64>().is_ok_and(is_safe_divisor) == is_safe_divisor(val) {
        s
    } else {
        val.to_string()
    }
}

/// Formats a floating-point literal for LaTeX math mode.
pub(super) fn format_float_latex(val: f64, precision: usize) -> String {
    if val.is_nan() {
        return "\\mathrm{NaN}".to_string();
    }
    if val.is_infinite() {
        return if val.is_sign_positive() {
            "\\infty".to_string()
        } else {
            "-\\infty".to_string()
        };
    }
    let s = format_constant(val, precision);
    if let Some((mantissa, exp)) = s.split_once('e') {
        format!("{mantissa} \\times 10^{{{exp}}}")
    } else {
        s
    }
}

/// Returns the user-supplied name for feature `idx`, ignoring missing or empty entries.
fn named_feature<'a>(idx: usize, opts: &FormatOptions<'a>) -> Option<&'a str> {
    opts.feature_names
        .and_then(|names| names.get(idx))
        .copied()
        .filter(|name| !name.is_empty())
}

/// Returns the display name for feature `idx`, falling back to `x{idx}`.
pub(super) fn feature_name<'a>(idx: usize, opts: &FormatOptions<'a>) -> Cow<'a, str> {
    if let Some(name) = named_feature(idx, opts) {
        return Cow::Borrowed(name);
    }
    Cow::Owned(format!("x{idx}"))
}

fn escape_latex_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\textbackslash{}"),
            '{' => out.push_str("\\{"),
            '}' => out.push_str("\\}"),
            '_' => out.push_str("\\_"),
            '^' => out.push_str("\\^{}"),
            '%' => out.push_str("\\%"),
            '&' => out.push_str("\\&"),
            '#' => out.push_str("\\#"),
            '$' => out.push_str("\\$"),
            '~' => out.push_str("\\~{}"),
            _ => out.push(ch),
        }
    }
    out
}

/// Returns the LaTeX math representation for feature `idx`.
fn feature_name_latex(idx: usize, opts: &FormatOptions<'_>) -> String {
    if let Some(name) = named_feature(idx, opts) {
        return format!("\\mathrm{{{}}}", escape_latex_text(name));
    }
    if idx < 10 {
        format!("x_{idx}")
    } else {
        format!("x_{{{idx}}}")
    }
}

#[inline]
fn op_precedence(op: FunctionOp, infix_div: bool) -> u8 {
    match op {
        FunctionOp::Add | FunctionOp::Subtract => 1,
        FunctionOp::Multiply => 2,
        FunctionOp::Divide => {
            if infix_div {
                2
            } else {
                3
            }
        }
    }
}

#[inline]
fn node_precedence(node: &ExprNode, infix_div: bool) -> u8 {
    match node {
        ExprNode::Terminal(_) | ExprNode::Constant(_) => 3,
        ExprNode::Binary { op, .. } => op_precedence(*op, infix_div),
    }
}

fn needs_parens_left(parent_op: FunctionOp, left: &ExprNode, infix_div: bool) -> bool {
    node_precedence(left, infix_div) < op_precedence(parent_op, infix_div)
}

fn needs_parens_right(
    parent_op: FunctionOp,
    right: &ExprNode,
    syntax: RenderSyntax,
    precision: usize,
) -> bool {
    let infix_div = syntax != RenderSyntax::Ascii;
    match right {
        ExprNode::Constant(c) => {
            if *c < 0.0 {
                return true;
            }
            if syntax == RenderSyntax::Latex
                && parent_op == FunctionOp::Divide
                && format_constant(*c, precision).contains('e')
            {
                return true;
            }
            false
        }
        ExprNode::Terminal(_) => false,
        ExprNode::Binary { op: child_op, .. } => {
            let p_parent = op_precedence(parent_op, infix_div);
            let p_child = op_precedence(*child_op, infix_div);
            match p_child.cmp(&p_parent) {
                std::cmp::Ordering::Less => true,
                std::cmp::Ordering::Equal => {
                    // Protected division is not associative with multiplication: `a * (b ⊘ c) != (a * b) ⊘ c`.
                    matches!(parent_op, FunctionOp::Subtract | FunctionOp::Divide)
                        || (parent_op == FunctionOp::Multiply && *child_op == FunctionOp::Divide)
                }
                std::cmp::Ordering::Greater => false,
            }
        }
    }
}

/// Formats an already-simplified [`ExprNode`] as a precedence-aware infix string.
pub(super) fn format_expr_infix_raw(expr: &ExprNode, opts: &FormatOptions<'_>) -> String {
    format_expr_raw(expr, opts, RenderSyntax::from_opts(opts, false))
}

/// Shared paren-stack traversal parameterized by [`RenderSyntax`].
pub(super) fn format_expr_raw(
    expr: &ExprNode,
    opts: &FormatOptions<'_>,
    syntax: RenderSyntax,
) -> String {
    enum Step<'a> {
        Node(&'a ExprNode),
        Lit(&'static str),
    }

    // LaTeX and Unicode use infix division precedence; ASCII renders `pdiv(a, b)`.
    let infix_div = syntax != RenderSyntax::Ascii;
    let mut out = String::new();
    let mut stack = Vec::with_capacity(64);
    stack.push(Step::Node(expr));

    while let Some(step) = stack.pop() {
        match step {
            Step::Lit(s) => out.push_str(s),
            Step::Node(node) => match node {
                ExprNode::Terminal(idx) => match syntax {
                    RenderSyntax::Latex => out.push_str(&feature_name_latex(*idx, opts)),
                    RenderSyntax::Unicode | RenderSyntax::Ascii => {
                        out.push_str(&feature_name(*idx, opts));
                    }
                },
                ExprNode::Constant(c) => match syntax {
                    RenderSyntax::Latex => out.push_str(&format_float_latex(*c, opts.precision)),
                    RenderSyntax::Unicode | RenderSyntax::Ascii => {
                        out.push_str(&format_constant(*c, opts.precision));
                    }
                },
                ExprNode::Binary { op, left, right } => {
                    let op_str = match (*op, syntax) {
                        (FunctionOp::Divide, RenderSyntax::Ascii) => {
                            out.push_str("pdiv(");
                            stack.push(Step::Lit(")"));
                            stack.push(Step::Node(right));
                            stack.push(Step::Lit(", "));
                            stack.push(Step::Node(left));
                            continue;
                        }
                        (FunctionOp::Add, _) => " + ",
                        (FunctionOp::Subtract, _) => " - ",
                        (FunctionOp::Multiply, RenderSyntax::Latex) => " \\cdot ",
                        (FunctionOp::Multiply, RenderSyntax::Unicode) => " · ",
                        (FunctionOp::Multiply, RenderSyntax::Ascii) => " * ",
                        (FunctionOp::Divide, RenderSyntax::Latex) => " \\oslash ",
                        (FunctionOp::Divide, RenderSyntax::Unicode) => " ⊘ ",
                    };
                    let wrap_left = needs_parens_left(*op, left, infix_div);
                    let wrap_right = needs_parens_right(*op, right, syntax, opts.precision);

                    if wrap_right {
                        stack.push(Step::Lit(")"));
                    }
                    stack.push(Step::Node(right));
                    if wrap_right {
                        stack.push(Step::Lit("("));
                    }
                    stack.push(Step::Lit(op_str));
                    if wrap_left {
                        stack.push(Step::Lit(")"));
                    }
                    stack.push(Step::Node(left));
                    if wrap_left {
                        stack.push(Step::Lit("("));
                    }
                }
            },
        }
    }

    out
}

/// Formats an [`ExprNode`] iteratively as a human-readable infix mathematical formula.
///
/// Applies [`FormatOptions::simplify`] before rendering. Protected division is rendered as
/// `⊘` when `opts.unicode` is `true` and as `pdiv(a, b)` when `opts.unicode` is `false`.
#[must_use]
pub fn format_expr_infix(expr: &ExprNode, opts: &FormatOptions<'_>) -> String {
    if opts.simplify == SimplifyMode::None {
        format_expr_infix_raw(expr, opts)
    } else {
        let simplified = simplify_expr(expr, opts.simplify);
        format_expr_infix_raw(&simplified, opts)
    }
}

/// Formats an already-simplified [`ExprNode`] as a LaTeX math expression.
pub(super) fn format_expr_latex_raw(expr: &ExprNode, opts: &FormatOptions<'_>) -> String {
    format_expr_raw(expr, opts, RenderSyntax::Latex)
}

/// Formats an [`ExprNode`] iteratively as a LaTeX mathematical expression.
///
/// Applies [`FormatOptions::simplify`] before rendering. Protected division is rendered
/// explicitly as infix `\oslash` with proper precedence.
#[must_use]
pub fn format_expr_latex(expr: &ExprNode, opts: &FormatOptions<'_>) -> String {
    if opts.simplify == SimplifyMode::None {
        format_expr_latex_raw(expr, opts)
    } else {
        let simplified = simplify_expr(expr, opts.simplify);
        format_expr_latex_raw(&simplified, opts)
    }
}

/// Returns the short node label used in hierarchical tree and DOT views.
fn expr_node_label(node: &ExprNode, opts: &FormatOptions<'_>) -> String {
    match node {
        ExprNode::Terminal(idx) => feature_name(*idx, opts).into_owned(),
        ExprNode::Constant(c) => format_constant(*c, opts.precision),
        ExprNode::Binary { op, .. } => match op {
            FunctionOp::Add => "+".to_string(),
            FunctionOp::Subtract => "-".to_string(),
            FunctionOp::Multiply => {
                if opts.unicode {
                    "·".to_string()
                } else {
                    "*".to_string()
                }
            }
            FunctionOp::Divide => {
                if opts.unicode {
                    "⊘".to_string()
                } else {
                    "pdiv".to_string()
                }
            }
        },
    }
}

/// Writes an already-simplified [`ExprNode`] as a hierarchical Unicode/ASCII tree prefixed
/// by `base_prefix` on every line.
pub(super) fn write_expr_tree_indented(
    out: &mut String,
    expr: &ExprNode,
    base_prefix: &str,
    opts: &FormatOptions<'_>,
) {
    enum Step<'a> {
        Root(&'a ExprNode),
        Child { node: &'a ExprNode, is_last: bool },
        PopGuide,
    }

    let (branch_mid, branch_last, pipe_cont, empty_cont) = if opts.unicode {
        ("├── ", "└── ", "│   ", "    ")
    } else {
        ("|-- ", "\\-- ", "|   ", "    ")
    };

    let mut guides: Vec<bool> = Vec::with_capacity(64);
    let mut stack: Vec<Step<'_>> = Vec::with_capacity(64);
    stack.push(Step::Root(expr));

    while let Some(step) = stack.pop() {
        match step {
            Step::PopGuide => {
                guides.pop();
            }
            Step::Root(node) => {
                out.push_str(base_prefix);
                out.push_str(&expr_node_label(node, opts));
                if let ExprNode::Binary { left, right, .. } = node {
                    stack.push(Step::Child {
                        node: right,
                        is_last: true,
                    });
                    stack.push(Step::Child {
                        node: left,
                        is_last: false,
                    });
                }
            }
            Step::Child { node, is_last } => {
                out.push('\n');
                out.push_str(base_prefix);
                for &has_sibling in &guides {
                    out.push_str(if has_sibling { pipe_cont } else { empty_cont });
                }
                out.push_str(if is_last { branch_last } else { branch_mid });
                out.push_str(&expr_node_label(node, opts));

                if let ExprNode::Binary { left, right, .. } = node {
                    guides.push(!is_last);
                    stack.push(Step::PopGuide);
                    stack.push(Step::Child {
                        node: right,
                        is_last: true,
                    });
                    stack.push(Step::Child {
                        node: left,
                        is_last: false,
                    });
                }
            }
        }
    }
}

/// Formats an [`ExprNode`] iteratively as an indented Unicode or ASCII tree hierarchy.
///
/// Applies [`FormatOptions::simplify`] before rendering.
#[must_use]
pub fn format_expr_tree(expr: &ExprNode, opts: &FormatOptions<'_>) -> String {
    let mut out = String::new();
    if opts.simplify == SimplifyMode::None {
        write_expr_tree_indented(&mut out, expr, "", opts);
    } else {
        let simplified = simplify_expr(expr, opts.simplify);
        write_expr_tree_indented(&mut out, &simplified, "", opts);
    }
    out
}

/// Returns `true` if `expr`'s root is an addition or subtraction binary node.
#[inline]
pub(super) fn has_top_level_add_sub(expr: &ExprNode) -> bool {
    matches!(
        expr,
        ExprNode::Binary {
            op: FunctionOp::Add | FunctionOp::Subtract,
            ..
        }
    )
}

/// Counts terminal occurrences per feature index in `expr` iteratively in deterministic order.
pub(super) fn expr_features(expr: &ExprNode) -> BTreeMap<usize, usize> {
    let mut counts = BTreeMap::new();
    let mut stack = Vec::with_capacity(64);
    stack.push(expr);

    while let Some(node) = stack.pop() {
        match node {
            ExprNode::Terminal(idx) => {
                *counts.entry(*idx).or_insert(0) += 1;
            }
            ExprNode::Constant(_) => {}
            ExprNode::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
        }
    }

    counts
}

/// Emits an iterative Graphviz DOT AST subtree for `expr` with node IDs `{id_prefix}n0`,
/// `{id_prefix}n1`, ..., returning the root node ID.
pub(super) fn write_dot_expr_subtree(
    out: &mut String,
    id_prefix: &str,
    expr: &ExprNode,
    opts: &FormatOptions<'_>,
) -> String {
    let mut next_id = 0usize;
    let root_id = format!("{id_prefix}n{next_id}");
    next_id += 1;

    let mut stack: Vec<(String, &ExprNode)> = Vec::with_capacity(64);
    stack.push((root_id.clone(), expr));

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
            let left_id = format!("{id_prefix}n{next_id}");
            next_id += 1;
            let right_id = format!("{id_prefix}n{next_id}");
            next_id += 1;
            let _ = writeln!(out, "  {node_id} -> {left_id};");
            let _ = writeln!(out, "  {node_id} -> {right_id};");
            stack.push((right_id, right));
            stack.push((left_id, left));
        }
    }

    root_id
}
