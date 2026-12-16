use crate::functions::{apply_op_scalar, bound_value, sigmoid, PROTECTED_DIV_THRESHOLD};
use crate::types::{FunctionOp, Matrix, Result, SlimError, CLAMP_MAX, CLAMP_MIN};
use std::fmt::{self, Write as _};
use std::hash::{Hash, Hasher};

const MAX_SCRATCH_POOL: usize = 32;

/// Reusable per-thread scratch buffer pool for zero-allocation expression evaluation.
///
/// Pass a thread-local `EvalScratch` to [`ExprNode::eval_into`],
/// [`ExprNode::eval_with_scratch`], or [`ExprNode::eval_logistic_with_scratch`] to recycle
/// intermediate sample buffers across evaluations.
#[derive(Debug, Default)]
pub struct EvalScratch {
    pool: Vec<Vec<f64>>,
}

impl EvalScratch {
    /// Creates an empty scratch buffer pool.
    #[inline]
    pub fn new() -> Self {
        Self { pool: Vec::new() }
    }

    #[inline]
    fn take(&mut self, len: usize) -> Vec<f64> {
        match self.pool.pop() {
            Some(mut buf) => {
                buf.resize(len, 0.0);
                buf
            }
            None => vec![0.0; len],
        }
    }

    #[inline]
    fn recycle(&mut self, buf: Vec<f64>) {
        if self.pool.len() < MAX_SCRATCH_POOL && buf.capacity() > 0 {
            self.pool.push(buf);
        }
    }
}

/// Exact structural wrapper around [`ExprNode`] implementing [`Eq`] and [`Hash`].
///
/// Constant leaves are compared and hashed by raw IEEE-754 `f64::to_bits()`, preserving exact
/// bit identity (including `-0.0` vs `+0.0` and equal `NaN` bit patterns) while avoiding
/// recursive stack overflow on arbitrarily deep trees.
#[derive(Debug, Clone)]
#[repr(transparent)]
pub struct ExprKey(pub ExprNode);

impl ExprKey {
    /// Reinterprets a borrowed [`ExprNode`] as an [`ExprKey`] without cloning.
    #[inline]
    pub fn from_ref(node: &ExprNode) -> &Self {
        // SAFETY: `ExprKey` is `#[repr(transparent)]` over `ExprNode`.
        unsafe { &*(node as *const ExprNode as *const Self) }
    }
}

impl PartialEq for ExprKey {
    fn eq(&self, other: &Self) -> bool {
        let (mut a, mut b, first_right) = match (&self.0, &other.0) {
            (ExprNode::Terminal(i), ExprNode::Terminal(j)) => return i == j,
            (ExprNode::Constant(x), ExprNode::Constant(y)) => {
                return x.to_bits() == y.to_bits();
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
            ) if op1 == op2 => (l1.as_ref(), l2.as_ref(), (r1.as_ref(), r2.as_ref())),
            _ => return false,
        };

        let mut small = [first_right; 32];
        let mut small_len = 1usize;
        let mut overflow: Vec<(&ExprNode, &ExprNode)> = Vec::new();

        loop {
            match (a, b) {
                (ExprNode::Terminal(i), ExprNode::Terminal(j)) if i == j => {}
                (ExprNode::Constant(x), ExprNode::Constant(y))
                    if x.to_bits() == y.to_bits() => {}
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
                ) if op1 == op2 => {
                    if small_len < small.len() {
                        small[small_len] = (r1, r2);
                        small_len += 1;
                    } else {
                        overflow.push((r1, r2));
                    }
                    a = l1;
                    b = l2;
                    continue;
                }
                _ => return false,
            }

            if let Some((na, nb)) = overflow.pop() {
                a = na;
                b = nb;
            } else if small_len > 0 {
                small_len -= 1;
                (a, b) = small[small_len];
            } else {
                return true;
            }
        }
    }
}

impl Eq for ExprKey {}

impl Hash for ExprKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let (mut cur, first_right) = match &self.0 {
            ExprNode::Terminal(idx) => {
                0u8.hash(state);
                idx.hash(state);
                return;
            }
            ExprNode::Constant(c) => {
                1u8.hash(state);
                c.to_bits().hash(state);
                return;
            }
            ExprNode::Binary { op, left, right } => {
                2u8.hash(state);
                op.hash(state);
                (left.as_ref(), right.as_ref())
            }
        };

        let mut small = [first_right; 32];
        let mut small_len = 1usize;
        let mut overflow: Vec<&ExprNode> = Vec::new();

        loop {
            match cur {
                ExprNode::Terminal(idx) => {
                    0u8.hash(state);
                    idx.hash(state);
                }
                ExprNode::Constant(c) => {
                    1u8.hash(state);
                    c.to_bits().hash(state);
                }
                ExprNode::Binary { op, left, right } => {
                    2u8.hash(state);
                    op.hash(state);
                    if small_len < small.len() {
                        small[small_len] = right;
                        small_len += 1;
                    } else {
                        overflow.push(right);
                    }
                    cur = left;
                    continue;
                }
            }

            if let Some(next) = overflow.pop() {
                cur = next;
            } else if small_len > 0 {
                small_len -= 1;
                cur = small[small_len];
            } else {
                break;
            }
        }
    }
}

enum EvalVal<'a> {
    Scalar(f64),
    Slice(&'a [f64]),
    Owned(Vec<f64>),
}

/// Expression tree node used by GP, GSGP, and SLIM-GSGP.
///
/// Serializes iteratively as a flat prefix token stream so arbitrarily deep trees (e.g.
/// produced by GP with `max_depth: None`) avoid JSON parser recursion limits, and drops
/// iteratively so deep trees never overflow the call stack.
#[derive(Debug, Clone, PartialEq)]
pub enum ExprNode {
    /// Feature terminal at column index `0..n_features`, formatted as `"x{i}"`.
    Terminal(usize),
    /// Numeric constant leaf.
    Constant(f64),
    /// Binary function application.
    Binary {
        op: FunctionOp,
        left: Box<ExprNode>,
        right: Box<ExprNode>,
    },
}

impl Drop for ExprNode {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        push_compound_children(self, &mut stack);
        while let Some(mut node) = stack.pop() {
            push_compound_children(&mut node, &mut stack);
        }
    }
}

impl ExprNode {
    /// Returns tree depth (leaf = 1, binary = `1 + max(left.depth(), right.depth())`).
    pub fn depth(&self) -> usize {
        match self {
            Self::Terminal(_) | Self::Constant(_) => 1,
            Self::Binary { left, right, .. } => 1 + left.depth().max(right.depth()),
        }
    }

    /// Returns total number of nodes in the tree (matching `len(list(flatten(repr_)))`).
    pub fn node_count(&self) -> usize {
        match self {
            Self::Terminal(_) | Self::Constant(_) => 1,
            Self::Binary { left, right, .. } => 1 + left.node_count() + right.node_count(),
        }
    }

    /// Returns `true` if this node is a binary function node rather than a leaf.
    #[inline]
    pub fn is_compound(&self) -> bool {
        matches!(self, Self::Binary { .. })
    }

    /// Evaluates the expression tree over feature matrix `x`.
    ///
    /// Terminal indices are validated against `x.n_cols()`. Every binary node output is
    /// clamped to `[CLAMP_MIN, CLAMP_MAX]` (`±1e12`), matching Python `GP._execute_tree`
    /// and harmonizing the asymmetric `1e13` upper-bound typo in Python
    /// `GSGP/representations/tree_utils.py`.
    pub fn eval(&self, x: &Matrix) -> Result<Vec<f64>> {
        let mut scratch = EvalScratch::new();
        self.eval_with_scratch(x, &mut scratch)
    }

    /// Evaluates the expression tree over `x`, writing the result directly into `out` and
    /// recycling intermediate allocations through `scratch`.
    pub fn eval_into(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
        out: &mut Vec<f64>,
    ) -> Result<()> {
        let n = x.n_rows();
        match self.eval_val(x, scratch)? {
            EvalVal::Scalar(c) => {
                out.clear();
                out.resize(n, c);
            }
            EvalVal::Slice(s) => {
                out.clear();
                out.extend_from_slice(s);
            }
            EvalVal::Owned(buf) => {
                let old = std::mem::replace(out, buf);
                scratch.recycle(old);
            }
        }
        Ok(())
    }

    /// Evaluates the expression tree over `x`, recycling intermediate buffers through
    /// `scratch` and returning an owned result vector.
    pub fn eval_with_scratch(&self, x: &Matrix, scratch: &mut EvalScratch) -> Result<Vec<f64>> {
        match self.eval_val(x, scratch)? {
            EvalVal::Scalar(c) => Ok(vec![c; x.n_rows()]),
            EvalVal::Slice(s) => Ok(s.to_vec()),
            EvalVal::Owned(mut buf) => {
                if buf.capacity() > buf.len().saturating_mul(2) {
                    buf.shrink_to_fit();
                }
                Ok(buf)
            }
        }
    }

    /// Evaluates the tree using `scratch`, applies [`crate::functions::sigmoid`] elementwise,
    /// and writes the result directly into `out` while recycling intermediate allocations.
    pub fn eval_logistic_into(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
        out: &mut Vec<f64>,
    ) -> Result<()> {
        let n = x.n_rows();
        match self.eval_val(x, scratch)? {
            EvalVal::Scalar(c) => {
                out.clear();
                out.resize(n, sigmoid(c));
            }
            EvalVal::Slice(s) => {
                out.clear();
                out.extend(s.iter().map(|&v| sigmoid(v)));
            }
            EvalVal::Owned(mut buf) => {
                for v in &mut buf {
                    *v = sigmoid(*v);
                }
                let old = std::mem::replace(out, buf);
                scratch.recycle(old);
            }
        }
        Ok(())
    }

    /// Evaluates the tree using `scratch` and applies the logistic sigmoid elementwise via
    /// [`crate::functions::sigmoid`].
    pub fn eval_logistic_with_scratch(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
    ) -> Result<Vec<f64>> {
        match self.eval_val(x, scratch)? {
            EvalVal::Scalar(c) => Ok(vec![sigmoid(c); x.n_rows()]),
            EvalVal::Slice(s) => Ok(s.iter().map(|&v| sigmoid(v)).collect()),
            EvalVal::Owned(mut buf) => {
                for v in &mut buf {
                    *v = sigmoid(*v);
                }
                if buf.capacity() > buf.len().saturating_mul(2) {
                    buf.shrink_to_fit();
                }
                Ok(buf)
            }
        }
    }

    /// Evaluates the tree and applies the logistic sigmoid elementwise via [`crate::functions::sigmoid`].
    pub fn eval_logistic(&self, x: &Matrix) -> Result<Vec<f64>> {
        let mut scratch = EvalScratch::new();
        self.eval_logistic_with_scratch(x, &mut scratch)
    }

    /// Formats the tree as Python's nested tuple representation, e.g. `('add', 'x0', 'constant_2')`.
    pub fn format_tuple(&self) -> String {
        self.to_string()
    }

    /// Formats the tree with indentation matching `GP.Tree.get_tree_representation(indent)`.
    pub fn format_indented(&self, indent: &str) -> String {
        let mut out = String::new();
        self.write_indented(indent, &mut out);
        out
    }

    fn eval_val<'a>(&self, x: &'a Matrix, scratch: &mut EvalScratch) -> Result<EvalVal<'a>> {
        match self {
            Self::Terminal(idx) => {
                if *idx >= x.n_cols() {
                    return Err(SlimError::InvalidInput(format!(
                        "terminal index x{idx} out of bounds for matrix with {} columns",
                        x.n_cols()
                    )));
                }
                Ok(EvalVal::Slice(x.col(*idx)))
            }
            Self::Constant(c) => Ok(EvalVal::Scalar(*c)),
            Self::Binary { op, left, right } => {
                let lhs = left.eval_val(x, scratch)?;
                let rhs = match right.eval_val(x, scratch) {
                    Ok(val) => val,
                    Err(err) => {
                        if let EvalVal::Owned(buf) = lhs {
                            scratch.recycle(buf);
                        }
                        return Err(err);
                    }
                };
                Ok(apply_binary_val(*op, lhs, rhs, x.n_rows(), scratch))
            }
        }
    }

    fn fmt_tuple(&self, f: &mut fmt::Formatter<'_>, quote_leaf: bool) -> fmt::Result {
        match self {
            Self::Terminal(idx) => {
                if quote_leaf {
                    write!(f, "'x{idx}'")
                } else {
                    write!(f, "x{idx}")
                }
            }
            Self::Constant(c) => {
                let name = format_constant(*c);
                if quote_leaf {
                    write!(f, "'{name}'")
                } else {
                    f.write_str(&name)
                }
            }
            Self::Binary { op, left, right } => {
                write!(f, "('{}', ", op.name())?;
                left.fmt_tuple(f, true)?;
                f.write_str(", ")?;
                right.fmt_tuple(f, true)?;
                f.write_str(")")
            }
        }
    }

    fn write_indented(&self, indent: &str, out: &mut String) {
        match self {
            Self::Terminal(idx) => {
                let _ = writeln!(out, "{indent}x{idx}");
            }
            Self::Constant(c) => {
                let _ = writeln!(out, "{indent}{}", format_constant(*c));
            }
            Self::Binary { op, left, right } => {
                let _ = writeln!(out, "{indent}{}(", op.name());
                let child_indent = format!("{indent}  ");
                left.write_indented(&child_indent, out);
                right.write_indented(&child_indent, out);
                let _ = writeln!(out, "{indent})");
            }
        }
    }
}

impl fmt::Display for ExprNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_tuple(f, false)
    }
}

fn push_compound_children(node: &mut ExprNode, stack: &mut Vec<ExprNode>) {
    if let ExprNode::Binary { left, right, .. } = node {
        if left.is_compound() {
            stack.push(std::mem::replace(left.as_mut(), ExprNode::Terminal(0)));
        }
        if right.is_compound() {
            stack.push(std::mem::replace(right.as_mut(), ExprNode::Terminal(0)));
        }
    }
}

#[inline]
fn clamped_op(op: FunctionOp, a: f64, b: f64) -> f64 {
    bound_value(apply_op_scalar(op, a, b), CLAMP_MIN, CLAMP_MAX)
}

#[inline(always)]
fn clamp_add(a: f64, b: f64) -> f64 {
    (a + b).clamp(CLAMP_MIN, CLAMP_MAX)
}

#[inline(always)]
fn clamp_sub(a: f64, b: f64) -> f64 {
    (a - b).clamp(CLAMP_MIN, CLAMP_MAX)
}

#[inline(always)]
fn clamp_mul(a: f64, b: f64) -> f64 {
    (a * b).clamp(CLAMP_MIN, CLAMP_MAX)
}

#[inline(always)]
fn clamp_div(a: f64, b: f64) -> f64 {
    let raw = if b.abs() > PROTECTED_DIV_THRESHOLD {
        a / b
    } else {
        1.0
    };
    raw.clamp(CLAMP_MIN, CLAMP_MAX)
}

#[inline(always)]
fn clamp_div_valid_rhs(a: f64, b: f64) -> f64 {
    debug_assert!(b.abs() > PROTECTED_DIV_THRESHOLD);
    (a / b).clamp(CLAMP_MIN, CLAMP_MAX)
}

#[inline(always)]
fn map_lhs_mut_rhs_slice(lhs: &mut [f64], rhs: &[f64], f: impl Fn(f64, f64) -> f64) {
    let n = lhs.len().min(rhs.len());
    let lhs = &mut lhs[..n];
    let rhs = &rhs[..n];
    for i in 0..n {
        lhs[i] = f(lhs[i], rhs[i]);
    }
}

#[inline(always)]
fn map_lhs_slice_rhs_mut(lhs: &[f64], rhs: &mut [f64], f: impl Fn(f64, f64) -> f64) {
    let n = lhs.len().min(rhs.len());
    let lhs = &lhs[..n];
    let rhs = &mut rhs[..n];
    for i in 0..n {
        rhs[i] = f(lhs[i], rhs[i]);
    }
}

#[inline(always)]
fn map_slice_slice_into(
    lhs: &[f64],
    rhs: &[f64],
    out: &mut [f64],
    f: impl Fn(f64, f64) -> f64,
) {
    let n = out.len().min(lhs.len()).min(rhs.len());
    let lhs = &lhs[..n];
    let rhs = &rhs[..n];
    let out = &mut out[..n];
    for i in 0..n {
        out[i] = f(lhs[i], rhs[i]);
    }
}

#[inline(always)]
fn map_slice_mut(vals: &mut [f64], f: impl Fn(f64) -> f64) {
    for v in vals {
        *v = f(*v);
    }
}

#[inline(always)]
fn map_slice_into(src: &[f64], out: &mut [f64], f: impl Fn(f64) -> f64) {
    let n = out.len().min(src.len());
    let src = &src[..n];
    let out = &mut out[..n];
    for i in 0..n {
        out[i] = f(src[i]);
    }
}

fn apply_lhs_mut_rhs_slice(op: FunctionOp, lhs: &mut [f64], rhs: &[f64]) {
    match op {
        FunctionOp::Add => map_lhs_mut_rhs_slice(lhs, rhs, clamp_add),
        FunctionOp::Subtract => map_lhs_mut_rhs_slice(lhs, rhs, clamp_sub),
        FunctionOp::Multiply => map_lhs_mut_rhs_slice(lhs, rhs, clamp_mul),
        FunctionOp::Divide => map_lhs_mut_rhs_slice(lhs, rhs, clamp_div),
    }
}

fn apply_lhs_slice_rhs_mut(op: FunctionOp, lhs: &[f64], rhs: &mut [f64]) {
    match op {
        FunctionOp::Add => map_lhs_slice_rhs_mut(lhs, rhs, clamp_add),
        FunctionOp::Subtract => map_lhs_slice_rhs_mut(lhs, rhs, clamp_sub),
        FunctionOp::Multiply => map_lhs_slice_rhs_mut(lhs, rhs, clamp_mul),
        FunctionOp::Divide => map_lhs_slice_rhs_mut(lhs, rhs, clamp_div),
    }
}

fn apply_slice_slice_into(op: FunctionOp, lhs: &[f64], rhs: &[f64], out: &mut [f64]) {
    match op {
        FunctionOp::Add => map_slice_slice_into(lhs, rhs, out, clamp_add),
        FunctionOp::Subtract => map_slice_slice_into(lhs, rhs, out, clamp_sub),
        FunctionOp::Multiply => map_slice_slice_into(lhs, rhs, out, clamp_mul),
        FunctionOp::Divide => map_slice_slice_into(lhs, rhs, out, clamp_div),
    }
}

fn apply_vec_scalar_mut(op: FunctionOp, lhs: &mut [f64], rhs: f64) {
    match op {
        FunctionOp::Add => map_slice_mut(lhs, |a| clamp_add(a, rhs)),
        FunctionOp::Subtract => map_slice_mut(lhs, |a| clamp_sub(a, rhs)),
        FunctionOp::Multiply => map_slice_mut(lhs, |a| clamp_mul(a, rhs)),
        FunctionOp::Divide => map_slice_mut(lhs, |a| clamp_div_valid_rhs(a, rhs)),
    }
}

fn apply_scalar_vec_mut(op: FunctionOp, lhs: f64, rhs: &mut [f64]) {
    match op {
        FunctionOp::Add => map_slice_mut(rhs, |b| clamp_add(lhs, b)),
        FunctionOp::Subtract => map_slice_mut(rhs, |b| clamp_sub(lhs, b)),
        FunctionOp::Multiply => map_slice_mut(rhs, |b| clamp_mul(lhs, b)),
        FunctionOp::Divide => map_slice_mut(rhs, |b| clamp_div(lhs, b)),
    }
}

fn apply_slice_scalar_into(op: FunctionOp, lhs: &[f64], rhs: f64, out: &mut [f64]) {
    match op {
        FunctionOp::Add => map_slice_into(lhs, out, |a| clamp_add(a, rhs)),
        FunctionOp::Subtract => map_slice_into(lhs, out, |a| clamp_sub(a, rhs)),
        FunctionOp::Multiply => map_slice_into(lhs, out, |a| clamp_mul(a, rhs)),
        FunctionOp::Divide => map_slice_into(lhs, out, |a| clamp_div_valid_rhs(a, rhs)),
    }
}

fn apply_scalar_slice_into(op: FunctionOp, lhs: f64, rhs: &[f64], out: &mut [f64]) {
    match op {
        FunctionOp::Add => map_slice_into(rhs, out, |b| clamp_add(lhs, b)),
        FunctionOp::Subtract => map_slice_into(rhs, out, |b| clamp_sub(lhs, b)),
        FunctionOp::Multiply => map_slice_into(rhs, out, |b| clamp_mul(lhs, b)),
        FunctionOp::Divide => map_slice_into(rhs, out, |b| clamp_div(lhs, b)),
    }
}

fn apply_binary_val<'a>(
    op: FunctionOp,
    lhs: EvalVal<'a>,
    rhs: EvalVal<'a>,
    n: usize,
    scratch: &mut EvalScratch,
) -> EvalVal<'a> {
    match (lhs, rhs) {
        (EvalVal::Scalar(a), EvalVal::Scalar(b)) => EvalVal::Scalar(clamped_op(op, a, b)),
        (EvalVal::Owned(mut a), EvalVal::Scalar(b)) => {
            if op == FunctionOp::Divide && !(b.abs() > PROTECTED_DIV_THRESHOLD) {
                scratch.recycle(a);
                return EvalVal::Scalar(1.0);
            }
            apply_vec_scalar_mut(op, &mut a, b);
            EvalVal::Owned(a)
        }
        (EvalVal::Scalar(a), EvalVal::Owned(mut b)) => {
            apply_scalar_vec_mut(op, a, &mut b);
            EvalVal::Owned(b)
        }
        (EvalVal::Slice(a), EvalVal::Scalar(b)) => {
            if op == FunctionOp::Divide && !(b.abs() > PROTECTED_DIV_THRESHOLD) {
                return EvalVal::Scalar(1.0);
            }
            let mut out = scratch.take(n);
            apply_slice_scalar_into(op, a, b, &mut out);
            EvalVal::Owned(out)
        }
        (EvalVal::Scalar(a), EvalVal::Slice(b)) => {
            let mut out = scratch.take(n);
            apply_scalar_slice_into(op, a, b, &mut out);
            EvalVal::Owned(out)
        }
        (EvalVal::Owned(mut a), EvalVal::Owned(b)) => {
            apply_lhs_mut_rhs_slice(op, &mut a, &b);
            scratch.recycle(b);
            EvalVal::Owned(a)
        }
        (EvalVal::Owned(mut a), EvalVal::Slice(b)) => {
            apply_lhs_mut_rhs_slice(op, &mut a, b);
            EvalVal::Owned(a)
        }
        (EvalVal::Slice(a), EvalVal::Owned(mut b)) => {
            apply_lhs_slice_rhs_mut(op, a, &mut b);
            EvalVal::Owned(b)
        }
        (EvalVal::Slice(a), EvalVal::Slice(b)) => {
            let mut out = scratch.take(n);
            apply_slice_slice_into(op, a, b, &mut out);
            EvalVal::Owned(out)
        }
    }
}

fn format_constant(c: f64) -> String {
    let normalized = if c == 0.0 { 0.0 } else { c };
    let text = normalized.to_string().replace('-', "_");
    format!("constant_{text}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::test_helpers::bin;

    fn sample_matrix() -> Matrix {
        Matrix::from_rows(&[vec![2.0, 4.0], vec![-3.0, 0.0], vec![10.0, 0.0005]]).unwrap()
    }

    #[test]
    fn depth_node_count_and_is_compound() {
        let leaf_t = ExprNode::Terminal(0);
        let leaf_c = ExprNode::Constant(2.0);
        assert_eq!(leaf_t.depth(), 1);
        assert_eq!(leaf_t.node_count(), 1);
        assert!(!leaf_t.is_compound());
        assert_eq!(leaf_c.depth(), 1);
        assert_eq!(leaf_c.node_count(), 1);
        assert!(!leaf_c.is_compound());

        let nested = bin(
            FunctionOp::Add,
            bin(FunctionOp::Multiply, ExprNode::Terminal(0), ExprNode::Terminal(1)),
            ExprNode::Constant(-1.0),
        );
        assert_eq!(nested.depth(), 3);
        assert_eq!(nested.node_count(), 5);
        assert!(nested.is_compound());
    }

    #[test]
    fn eval_arithmetic_and_protected_div() {
        let x = sample_matrix();

        assert_eq!(ExprNode::Terminal(0).eval(&x).unwrap(), vec![2.0, -3.0, 10.0]);
        assert_eq!(ExprNode::Constant(5.0).eval(&x).unwrap(), vec![5.0, 5.0, 5.0]);

        let add = bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Terminal(1));
        assert_eq!(add.eval(&x).unwrap(), vec![6.0, -3.0, 10.0005]);

        let sub = bin(FunctionOp::Subtract, ExprNode::Terminal(0), ExprNode::Constant(1.0));
        assert_eq!(sub.eval(&x).unwrap(), vec![1.0, -4.0, 9.0]);

        // Ensure all Cow combinations preserve operand order for non-commutative ops.
        let sub_borrowed_owned = bin(
            FunctionOp::Subtract,
            ExprNode::Terminal(0),
            bin(FunctionOp::Add, ExprNode::Terminal(1), ExprNode::Constant(1.0)),
        );
        assert_eq!(sub_borrowed_owned.eval(&x).unwrap(), vec![-3.0, -4.0, 8.9995]);

        let div_owned_borrowed = bin(
            FunctionOp::Divide,
            bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Constant(2.0)),
            ExprNode::Terminal(1),
        );
        assert_eq!(div_owned_borrowed.eval(&x).unwrap(), vec![1.0, 1.0, 1.0]);

        let div_borrowed_owned = bin(
            FunctionOp::Divide,
            ExprNode::Terminal(0),
            bin(FunctionOp::Add, ExprNode::Terminal(1), ExprNode::Constant(2.0)),
        );
        assert_eq!(
            div_borrowed_owned.eval(&x).unwrap(),
            vec![2.0 / 6.0, -3.0 / 2.0, 10.0 / 2.0005]
        );

        // Protected division: |rhs| > 0.001 divides; <= 0.001 yields 1.0.
        let div = bin(FunctionOp::Divide, ExprNode::Terminal(0), ExprNode::Terminal(1));
        assert_eq!(div.eval(&x).unwrap(), vec![0.5, 1.0, 1.0]);

        // Exact boundary |rhs| == 0.001 must yield 1.0.
        let x_boundary =
            Matrix::from_rows(&[vec![5.0, 0.001], vec![5.0, -0.001], vec![5.0, 0.002]]).unwrap();
        assert_eq!(div.eval(&x_boundary).unwrap(), vec![1.0, 1.0, 2500.0]);
    }

    #[test]
    fn eval_out_of_bounds_terminal_errors() {
        let x = sample_matrix();
        let bad = bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Terminal(2));
        assert!(matches!(bad.eval(&x), Err(SlimError::InvalidInput(_))));
    }

    #[test]
    fn eval_clamps_every_binary_node() {
        let x = Matrix::from_rows(&[vec![1e9, -1e9]]).unwrap();
        // 1e9 * 1e9 = 1e18 -> clamped at intermediate node to 1e12, then - 1e12 = 0.0.
        let mul = bin(FunctionOp::Multiply, ExprNode::Terminal(0), ExprNode::Terminal(0));
        assert_eq!(mul.eval(&x).unwrap(), vec![CLAMP_MAX]);

        let sub_back = bin(FunctionOp::Subtract, mul, ExprNode::Constant(CLAMP_MAX));
        assert_eq!(sub_back.eval(&x).unwrap(), vec![0.0]);

        let neg_mul = bin(FunctionOp::Multiply, ExprNode::Terminal(0), ExprNode::Terminal(1));
        assert_eq!(neg_mul.eval(&x).unwrap(), vec![CLAMP_MIN]);
    }

    #[test]
    fn eval_logistic_matches_functions_sigmoid() {
        let x = Matrix::from_rows(&[vec![0.0], vec![1e12], vec![-1e12], vec![2.0], vec![-800.0]])
            .unwrap();
        let vals = ExprNode::Terminal(0).eval_logistic(&x).unwrap();
        assert!((vals[0] - 0.5).abs() < 1e-12);
        assert_eq!(vals[1], 1.0);
        assert_eq!(vals[2], 0.0);
        assert!((vals[3] - sigmoid(2.0)).abs() < 1e-15);
        assert_eq!(vals[4], sigmoid(-800.0));
    }

    #[test]
    fn format_tuple_indented_and_display() {
        let tree = bin(
            FunctionOp::Multiply,
            bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Constant(2.0)),
            ExprNode::Constant(-1.0),
        );
        assert_eq!(
            tree.format_tuple(),
            "('multiply', ('add', 'x0', 'constant_2'), 'constant__1')"
        );
        assert_eq!(tree.to_string(), tree.format_tuple());
        assert_eq!(ExprNode::Terminal(3).format_tuple(), "x3");
        assert_eq!(ExprNode::Constant(-0.0).format_tuple(), "constant_0");
        assert_eq!(ExprNode::Constant(2.5).format_tuple(), "constant_2.5");
        assert_eq!(ExprNode::Constant(-0.5).format_tuple(), "constant__0.5");

        let expected_indented = concat!(
            "multiply(\n",
            "  add(\n",
            "    x0\n",
            "    constant_2\n",
            "  )\n",
            "  constant__1\n",
            ")\n",
        );
        assert_eq!(tree.format_indented(""), expected_indented);
        let expected_prefixed = concat!(
            "  multiply(\n",
            "    add(\n",
            "      x0\n",
            "      constant_2\n",
            "    )\n",
            "    constant__1\n",
            "  )\n",
        );
        assert_eq!(tree.format_indented("  "), expected_prefixed);
        assert_eq!(ExprNode::Terminal(1).format_indented("  "), "  x1\n");
    }

    #[test]
    fn drop_deep_tree_iteratively() {
        let mut deep = ExprNode::Terminal(0);
        for _ in 1..5000 {
            deep = bin(FunctionOp::Add, deep, ExprNode::Constant(1.0));
        }
        drop(deep);
    }

    fn reference_eval_scalar(node: &ExprNode, x: &Matrix, row: usize) -> f64 {
        match node {
            ExprNode::Terminal(idx) => x.get(row, *idx),
            ExprNode::Constant(c) => *c,
            ExprNode::Binary { op, left, right } => {
                let a = reference_eval_scalar(left, x, row);
                let b = reference_eval_scalar(right, x, row);
                bound_value(apply_op_scalar(*op, a, b), CLAMP_MIN, CLAMP_MAX)
            }
        }
    }

    fn assert_bits_eq(actual: &[f64], expected: &[f64], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
            if a.is_nan() && b.is_nan() {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}[{i}]: {a} (0x{:016x}) != {b} (0x{:016x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }

    #[test]
    fn eval_all_operand_combinations_and_ieee754_parity() {
        // Matrix exercising normal values, zero, -0.0, protected-div boundary, inf, NaN, clamp.
        let x = Matrix::from_rows(&[
            vec![2.0, 4.0],
            vec![-3.0, 0.0],
            vec![10.0, 0.001],
            vec![10.0, -0.001],
            vec![10.0, 0.002],
            vec![1e9, -1e9],
            vec![f64::INFINITY, f64::NEG_INFINITY],
            vec![f64::NAN, 2.0],
            vec![-0.0, -2.0],
        ])
        .unwrap();

        let owned_l = || bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Constant(1.5));
        let owned_r = || bin(FunctionOp::Multiply, ExprNode::Terminal(1), ExprNode::Constant(2.0));
        let scalar_a = || bin(FunctionOp::Subtract, ExprNode::Constant(7.0), ExprNode::Constant(2.0));
        let scalar_small = || ExprNode::Constant(0.0005);
        let scalar_neg_zero = || ExprNode::Constant(-0.0);
        let scalar_nan = || ExprNode::Constant(f64::NAN);

        let ops = FunctionOp::default_set();
        let mut scratch = EvalScratch::new();
        let mut out = Vec::new();

        for &op in &ops {
            let cases = [
                ("Scalar op Scalar", bin(op, scalar_a(), ExprNode::Constant(3.0))),
                ("Scalar op SmallScalar", bin(op, scalar_a(), scalar_small())),
                ("Scalar op NegZero", bin(op, ExprNode::Constant(1.0), scalar_neg_zero())),
                ("Scalar op NaN", bin(op, ExprNode::Constant(1.0), scalar_nan())),
                ("Scalar op Slice", bin(op, scalar_a(), ExprNode::Terminal(1))),
                ("Slice op Scalar", bin(op, ExprNode::Terminal(0), ExprNode::Constant(3.0))),
                ("Slice op SmallScalar", bin(op, ExprNode::Terminal(0), scalar_small())),
                ("Slice op NaN", bin(op, ExprNode::Terminal(0), scalar_nan())),
                ("Scalar op Owned", bin(op, scalar_a(), owned_r())),
                ("Owned op Scalar", bin(op, owned_l(), ExprNode::Constant(3.0))),
                ("Owned op SmallScalar", bin(op, owned_l(), scalar_small())),
                ("Owned op NaN", bin(op, owned_l(), scalar_nan())),
                ("Slice op Slice", bin(op, ExprNode::Terminal(0), ExprNode::Terminal(1))),
                ("Owned op Slice", bin(op, owned_l(), ExprNode::Terminal(1))),
                ("Slice op Owned", bin(op, ExprNode::Terminal(0), owned_r())),
                ("Owned op Owned", bin(op, owned_l(), owned_r())),
            ];

            for (name, tree) in cases {
                let label = format!("{op} ({name})");
                let expected: Vec<f64> = (0..x.n_rows())
                    .map(|r| reference_eval_scalar(&tree, &x, r))
                    .collect();
                let expected_log: Vec<f64> = expected.iter().map(|&v| sigmoid(v)).collect();

                let via_eval = tree.eval(&x).unwrap();
                let via_scratch = tree.eval_with_scratch(&x, &mut scratch).unwrap();
                tree.eval_into(&x, &mut scratch, &mut out).unwrap();
                let via_log = tree.eval_logistic(&x).unwrap();
                let via_log_scratch = tree.eval_logistic_with_scratch(&x, &mut scratch).unwrap();

                assert_bits_eq(&via_eval, &expected, &format!("{label} eval"));
                assert_bits_eq(&via_scratch, &expected, &format!("{label} eval_with_scratch"));
                assert_bits_eq(&out, &expected, &format!("{label} eval_into"));
                assert_bits_eq(&via_log, &expected_log, &format!("{label} eval_logistic"));
                assert_bits_eq(
                    &via_log_scratch,
                    &expected_log,
                    &format!("{label} eval_logistic_with_scratch"),
                );
            }
        }

        // Verify constant folding on pure-constant trees produces Scalar without allocating.
        let const_tree = bin(
            FunctionOp::Multiply,
            bin(FunctionOp::Add, ExprNode::Constant(1e9), ExprNode::Constant(1e9)),
            ExprNode::Constant(1e9),
        );
        let mut fold_scratch = EvalScratch::new();
        assert!(matches!(
            const_tree.eval_val(&x, &mut fold_scratch).unwrap(),
            EvalVal::Scalar(v) if v == CLAMP_MAX
        ));
        assert!(fold_scratch.pool.is_empty());
    }

    #[test]
    fn eval_scratch_reuses_buffers_across_evaluations() {
        let x = sample_matrix();
        let tree = bin(
            FunctionOp::Subtract,
            bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Terminal(1)),
            bin(FunctionOp::Multiply, ExprNode::Terminal(0), ExprNode::Constant(2.0)),
        );

        let mut scratch = EvalScratch::new();
        let mut out = Vec::new();
        tree.eval_into(&x, &mut scratch, &mut out).unwrap();
        let first_result = out.clone();
        assert!(!scratch.pool.is_empty());
        let ptr_after_first = out.as_ptr();

        // Subsequent calls cycle existing pool buffers with no growth beyond tree depth.
        let pool_len_before = scratch.pool.len();
        let mut saw_same_or_pooled = false;
        for _ in 0..20 {
            tree.eval_into(&x, &mut scratch, &mut out).unwrap();
            assert_eq!(out, first_result);
            if out.as_ptr() == ptr_after_first {
                saw_same_or_pooled = true;
            }
        }
        assert!(saw_same_or_pooled);
        assert!(scratch.pool.len() <= pool_len_before + 1);
        assert!(scratch.pool.len() <= MAX_SCRATCH_POOL);

        // Switching to Scalar and Slice leaves still overwrites `out` cleanly.
        ExprNode::Constant(9.0)
            .eval_into(&x, &mut scratch, &mut out)
            .unwrap();
        assert_eq!(out, vec![9.0, 9.0, 9.0]);
        ExprNode::Terminal(0)
            .eval_into(&x, &mut scratch, &mut out)
            .unwrap();
        assert_eq!(out, vec![2.0, -3.0, 10.0]);
    }

    #[test]
    fn expr_key_hash_and_eq_handle_nan_signed_zero_and_deep_trees() {
        use std::collections::hash_map::DefaultHasher;
        use std::collections::HashMap;

        fn hash_of(k: &ExprKey) -> u64 {
            let mut h = DefaultHasher::new();
            k.hash(&mut h);
            h.finish()
        }

        let k_nan_1 = ExprKey(ExprNode::Constant(f64::NAN));
        let k_nan_2 = ExprKey(ExprNode::Constant(f64::NAN));
        assert_eq!(k_nan_1, k_nan_2);
        assert_eq!(hash_of(&k_nan_1), hash_of(&k_nan_2));

        let k_pos_zero = ExprKey(ExprNode::Constant(0.0));
        let k_neg_zero = ExprKey(ExprNode::Constant(-0.0));
        assert_ne!(k_pos_zero, k_neg_zero);

        let k_neg = ExprKey(bin(
            FunctionOp::Subtract,
            ExprNode::Terminal(0),
            ExprNode::Constant(-2.5),
        ));
        let k_neg_same = k_neg.clone();
        let k_neg_swapped = ExprKey(bin(
            FunctionOp::Subtract,
            ExprNode::Constant(-2.5),
            ExprNode::Terminal(0),
        ));
        assert_eq!(k_neg, k_neg_same);
        assert_eq!(hash_of(&k_neg), hash_of(&k_neg_same));
        assert_ne!(k_neg, k_neg_swapped);

        let mut map = HashMap::new();
        map.insert(k_nan_1, "nan");
        map.insert(k_pos_zero, "+0");
        map.insert(k_neg_zero, "-0");
        map.insert(k_neg, "sub");
        assert_eq!(map.get(&k_nan_2), Some(&"nan"));
        assert_eq!(map.get(&ExprKey(ExprNode::Constant(0.0))), Some(&"+0"));
        assert_eq!(map.get(&ExprKey(ExprNode::Constant(-0.0))), Some(&"-0"));
        assert_eq!(map.get(&k_neg_same), Some(&"sub"));
        assert_eq!(map.get(&k_neg_swapped), None);

        // Deep left-skewed tree (> 32 inline stack limit) hashes and compares without overflow.
        let mut deep_a = ExprNode::Terminal(0);
        let mut deep_b = ExprNode::Terminal(0);
        let mut deep_diff_overflow = ExprNode::Terminal(0);
        let mut deep_diff_small = ExprNode::Terminal(0);
        for i in 0..200 {
            deep_a = bin(FunctionOp::Add, deep_a, ExprNode::Constant(i as f64));
            deep_b = bin(FunctionOp::Add, deep_b, ExprNode::Constant(i as f64));
            let c_overflow = if i == 0 { -1.0 } else { i as f64 };
            let c_small = if i == 199 { -1.0 } else { i as f64 };
            deep_diff_overflow =
                bin(FunctionOp::Add, deep_diff_overflow, ExprNode::Constant(c_overflow));
            deep_diff_small = bin(FunctionOp::Add, deep_diff_small, ExprNode::Constant(c_small));
        }
        let ka = ExprKey(deep_a);
        let kb = ExprKey(deep_b);
        assert_eq!(ka, kb);
        assert_eq!(hash_of(&ka), hash_of(&kb));
        assert_ne!(ka, ExprKey(deep_diff_overflow));
        assert_ne!(ka, ExprKey(deep_diff_small));
    }
}
