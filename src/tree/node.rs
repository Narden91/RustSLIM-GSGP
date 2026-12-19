use crate::fitness::{PreparedMetric, TiledFitnessAcc};
use crate::functions::{apply_op_scalar_clamped, is_safe_divisor, sigmoid_slice_in_place};
use crate::types::{FunctionOp, Matrix, Result, SlimError, CLAMP_MAX, CLAMP_MIN};
use std::fmt::{self, Write as _};
use std::hash::{Hash, Hasher};

const TILE: usize = 256;

/// Sigmoid of one value through the slice kernel, so a constant tree gives exactly the value a
/// non-constant tree gives for the same input.
fn kernel_sigmoid(x: f64) -> f64 {
    let mut v = [x];
    sigmoid_slice_in_place(&mut v);
    v[0]
}
/// Recursion depth after which tree walkers switch to an explicit heap stack.
pub(super) const RECURSIVE_DEPTH_LIMIT: usize = 32;

#[derive(Debug, Clone, Copy)]
enum FastEval {
    Const(f64),
    Col(usize),
    ColCol(FunctionOp, usize, usize),
    ColConst(FunctionOp, usize, f64),
    ConstCol(FunctionOp, f64, usize),
}

#[derive(Debug, Clone, Copy)]
enum RpnOp {
    ColCol(FunctionOp, usize, usize),
    ColConst(FunctionOp, usize, f64),
    ConstCol(FunctionOp, f64, usize),
    BinColR(FunctionOp, usize),
    BinColL(FunctionOp, usize),
    BinConstR(FunctionOp, f64),
    BinConstL(FunctionOp, f64),
    Bin(FunctionOp),
}

#[derive(Debug, Clone, Copy)]
enum CompileVal {
    Const(f64),
    Col(usize),
    Stack { ops_start: usize },
}

#[derive(Debug, Clone, Copy)]
enum CompileStep<'a> {
    Visit(&'a ExprNode),
    Combine(FunctionOp),
}

#[derive(Debug, Clone, Copy)]
enum CompiledPlan {
    Const(f64),
    Col(usize),
    Program { max_stack: usize },
}

/// Reusable per-worker scratch workspace for iterative, L1-tiled expression evaluation.
///
/// Pass a reusable `EvalScratch` to [`ExprNode::eval_into`], [`ExprNode::eval_with_scratch`],
/// [`ExprNode::eval_logistic_into`], or [`ExprNode::eval_logistic_with_scratch`] to recycle
/// the compiled postorder program and L1-resident tile stack across evaluations without
/// reallocating or shrinking between differently sized matrices.
#[derive(Debug, Default)]
pub struct EvalScratch {
    ops: Vec<RpnOp>,
    compile_vals: Vec<CompileVal>,
    tile_stack: Vec<[f64; TILE]>,
}

impl EvalScratch {
    /// Creates an empty evaluation scratch workspace.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an evaluation scratch workspace with pre-reserved compiled program capacity.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            ops: Vec::with_capacity(capacity),
            compile_vals: Vec::with_capacity(capacity.min(64)),
            tile_stack: Vec::new(),
        }
    }

    #[inline]
    fn ensure_tile_stack(&mut self, slots: usize) {
        if self.tile_stack.len() < slots {
            self.tile_stack.resize(slots, [0.0; TILE]);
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
pub struct ExprKey(
    /// Underlying expression tree compared and hashed structurally by bit pattern.
    pub ExprNode,
);

impl ExprKey {
    /// Reinterprets a borrowed [`ExprNode`] as an [`ExprKey`] without cloning.
    #[inline]
    #[must_use]
    pub fn from_ref(node: &ExprNode) -> &Self {
        // SAFETY: `ExprKey` is `#[repr(transparent)]` over `ExprNode`.
        unsafe { &*std::ptr::from_ref(node).cast::<Self>() }
    }
}

impl PartialEq for ExprKey {
    fn eq(&self, other: &Self) -> bool {
        expr_eq(&self.0, &other.0, |x, y| x.to_bits() == y.to_bits())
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
                    if overflow.is_empty() && small_len < small.len() {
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

/// Expression tree node used by GP, GSGP, and SLIM-GSGP.
///
/// All traversals (`Clone`, `PartialEq`, `Debug`, `Display`, `Drop`, metadata queries,
/// evaluation, and flat prefix-token JSON serialization) are iterative so arbitrarily deep
/// trees (e.g. produced by GP with `max_depth: None`) never overflow the call stack.
pub enum ExprNode {
    /// Feature terminal at column index `0..n_features`, formatted as `"x{i}"`.
    Terminal(usize),
    /// Numeric constant leaf.
    Constant(f64),
    /// Binary function application.
    Binary {
        /// Binary arithmetic operator applied to `left` and `right`.
        op: FunctionOp,
        /// Left operand subtree.
        left: Box<ExprNode>,
        /// Right operand subtree.
        right: Box<ExprNode>,
    },
}

impl Clone for ExprNode {
    #[inline]
    fn clone(&self) -> Self {
        self.clone_bounded(0)
    }
}

impl ExprNode {
    fn clone_bounded(&self, depth: usize) -> Self {
        match self {
            Self::Terminal(i) => Self::Terminal(*i),
            Self::Constant(c) => Self::Constant(*c),
            Self::Binary { op, left, right } => {
                if depth >= RECURSIVE_DEPTH_LIMIT {
                    return self.clone_iterative();
                }
                let next = depth + 1;
                Self::Binary {
                    op: *op,
                    left: Box::new(left.clone_bounded(next)),
                    right: Box::new(right.clone_bounded(next)),
                }
            }
        }
    }

    /// Pops two built children (right on top) and pushes their `op` parent, for iterative rebuilds.
    pub(super) fn push_built_binary(values: &mut Vec<Self>, op: FunctionOp) {
        let right = values.pop().expect("right child built");
        let left = values.pop().expect("left child built");
        values.push(Self::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        });
    }

    #[cold]
    fn clone_iterative(&self) -> Self {
        enum Frame<'a> {
            Visit(&'a ExprNode),
            Build(FunctionOp),
        }

        let mut frames = Vec::with_capacity(64);
        let mut values: Vec<Self> = Vec::with_capacity(64);
        frames.push(Frame::Visit(self));

        while let Some(frame) = frames.pop() {
            match frame {
                Frame::Visit(node) => match node {
                    Self::Terminal(i) => values.push(Self::Terminal(*i)),
                    Self::Constant(c) => values.push(Self::Constant(*c)),
                    Self::Binary { op, left, right } => {
                        frames.push(Frame::Build(*op));
                        frames.push(Frame::Visit(right));
                        frames.push(Frame::Visit(left));
                    }
                },
                Frame::Build(op) => Self::push_built_binary(&mut values, op),
            }
        }

        values.pop().expect("cloned root node")
    }
}

impl PartialEq for ExprNode {
    fn eq(&self, other: &Self) -> bool {
        expr_eq(self, other, |x, y| x == y)
    }
}

impl fmt::Debug for ExprNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        enum Step<'a> {
            Node(&'a ExprNode, usize),
            Field(&'static str, usize),
            Close(usize),
        }

        fn write_spaces(f: &mut fmt::Formatter<'_>, levels: usize) -> fmt::Result {
            for _ in 0..levels {
                f.write_str("    ")?;
            }
            Ok(())
        }

        let pretty = f.alternate();
        let mut stack = vec![Step::Node(self, 0)];

        while let Some(step) = stack.pop() {
            match step {
                Step::Field(name, indent) => {
                    if pretty {
                        f.write_str(",\n")?;
                        write_spaces(f, indent)?;
                        write!(f, "{name}: ")?;
                    } else {
                        write!(f, ", {name}: ")?;
                    }
                }
                Step::Close(indent) => {
                    if pretty {
                        f.write_str(",\n")?;
                        write_spaces(f, indent)?;
                        f.write_str("}")?;
                    } else {
                        f.write_str(" }")?;
                    }
                }
                Step::Node(node, indent) => match node {
                    Self::Terminal(idx) => {
                        if pretty {
                            f.write_str("Terminal(\n")?;
                            write_spaces(f, indent + 1)?;
                            writeln!(f, "{idx:?},")?;
                            write_spaces(f, indent)?;
                            f.write_str(")")?;
                        } else {
                            write!(f, "Terminal({idx:?})")?;
                        }
                    }
                    Self::Constant(c) => {
                        if pretty {
                            f.write_str("Constant(\n")?;
                            write_spaces(f, indent + 1)?;
                            writeln!(f, "{c:?},")?;
                            write_spaces(f, indent)?;
                            f.write_str(")")?;
                        } else {
                            write!(f, "Constant({c:?})")?;
                        }
                    }
                    Self::Binary { op, left, right } => {
                        let child_indent = indent + 1;
                        if pretty {
                            f.write_str("Binary {\n")?;
                            write_spaces(f, child_indent)?;
                            write!(f, "op: {op:?}")?;
                        } else {
                            write!(f, "Binary {{ op: {op:?}")?;
                        }
                        stack.push(Step::Close(indent));
                        stack.push(Step::Node(right, child_indent));
                        stack.push(Step::Field("right", child_indent));
                        stack.push(Step::Node(left, child_indent));
                        stack.push(Step::Field("left", child_indent));
                    }
                },
            }
        }
        Ok(())
    }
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
    /// Returns `(depth, node_count)` in a single iterative traversal.
    ///
    /// Leaf nodes have depth `1` and node count `1`.
    #[must_use]
    pub fn depth_and_node_count(&self) -> (usize, usize) {
        let mut cur = self;
        let mut cur_depth = 1usize;
        let mut max_depth = 1usize;
        let mut count = 0usize;

        let mut small = [(self, 1usize); 32];
        let mut small_len = 0usize;
        let mut overflow: Vec<(&ExprNode, usize)> = Vec::new();

        loop {
            count += 1;
            if cur_depth > max_depth {
                max_depth = cur_depth;
            }
            if let Self::Binary { left, right, .. } = cur {
                let next_depth = cur_depth + 1;
                if overflow.is_empty() && small_len < small.len() {
                    small[small_len] = (right, next_depth);
                    small_len += 1;
                } else {
                    overflow.push((right, next_depth));
                }
                cur = left;
                cur_depth = next_depth;
                continue;
            }

            if let Some((next, d)) = overflow.pop() {
                cur = next;
                cur_depth = d;
            } else if small_len > 0 {
                small_len -= 1;
                (cur, cur_depth) = small[small_len];
            } else {
                return (max_depth, count);
            }
        }
    }

    /// Returns tree depth (leaf = 1, binary = `1 + max(left.depth(), right.depth())`).
    #[must_use]
    pub fn depth(&self) -> usize {
        self.depth_and_node_count().0
    }

    /// Returns total number of nodes in the tree (matching `len(list(flatten(repr_)))`).
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.depth_and_node_count().1
    }

    /// Estimates heap memory used by this expression tree in bytes.
    #[must_use]
    pub(crate) fn estimated_heap_bytes(&self) -> usize {
        self.node_count()
            .saturating_mul(std::mem::size_of::<Self>())
    }

    /// Returns `true` if this node is a binary function node rather than a leaf.
    #[inline]
    #[must_use]
    pub fn is_compound(&self) -> bool {
        matches!(self, Self::Binary { .. })
    }

    /// Evaluates the expression tree over feature matrix `x`.
    ///
    /// Terminal indices are validated against `x.n_cols()`. Every binary node output is
    /// clamped to `[CLAMP_MIN, CLAMP_MAX]` (`±1e12`).
    pub fn eval(&self, x: &Matrix) -> Result<Vec<f64>> {
        let mut scratch = EvalScratch::new();
        self.eval_with_scratch(x, &mut scratch)
    }

    /// Evaluates the expression tree over `x`, writing the result directly into `out` and
    /// recycling compiled program and L1 tile buffers through `scratch`.
    pub fn eval_into(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
        out: &mut Vec<f64>,
    ) -> Result<()> {
        let n = x.n_rows();
        if let Some(fast) = try_fast_eval(self, x.n_cols())? {
            match fast {
                FastEval::Const(c) => {
                    out.clear();
                    out.resize(n, c);
                }
                FastEval::Col(col) => {
                    out.clear();
                    out.extend_from_slice(x.col(col));
                }
                FastEval::ColCol(..) | FastEval::ColConst(..) | FastEval::ConstCol(..) => {
                    out.clear();
                    eval_fast_extend_range(fast, x, 0, n, out);
                }
            }
            return Ok(());
        }

        match compile_program(self, x.n_cols(), scratch)? {
            CompiledPlan::Const(c) => {
                out.clear();
                out.resize(n, c);
            }
            CompiledPlan::Col(col) => {
                out.clear();
                out.extend_from_slice(x.col(col));
            }
            CompiledPlan::Program { max_stack } => {
                scratch.ensure_tile_stack(max_stack);
                out.clear();
                out.reserve(n);
                let mut start = 0;
                while start < n {
                    let len = (n - start).min(TILE);
                    eval_tile(&scratch.ops, x, start, len, &mut scratch.tile_stack);
                    out.extend_from_slice(&scratch.tile_stack[0][..len]);
                    start += len;
                }
            }
        }
        Ok(())
    }

    /// Evaluates the expression tree over `x`, recycling intermediate workspace through
    /// `scratch` and returning an owned result vector.
    pub fn eval_with_scratch(&self, x: &Matrix, scratch: &mut EvalScratch) -> Result<Vec<f64>> {
        let mut out = Vec::new();
        self.eval_into(x, scratch, &mut out)?;
        Ok(out)
    }

    /// Evaluates the tree using `scratch`, applies the logistic sigmoid elementwise per L1
    /// tile, and writes the result directly into `out`.
    pub fn eval_logistic_into(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
        out: &mut Vec<f64>,
    ) -> Result<()> {
        let n = x.n_rows();
        if let Some(fast) = try_fast_eval(self, x.n_cols())? {
            match fast {
                FastEval::Const(c) => {
                    out.clear();
                    out.resize(n, kernel_sigmoid(c));
                }
                FastEval::Col(col) => {
                    out.clear();
                    out.extend_from_slice(x.col(col));
                    sigmoid_slice_in_place(out);
                }
                FastEval::ColCol(..) | FastEval::ColConst(..) | FastEval::ConstCol(..) => {
                    out.clear();
                    out.reserve(n);
                    let mut start = 0;
                    while start < n {
                        let len = (n - start).min(TILE);
                        let end = start + len;
                        let base = out.len();
                        eval_fast_extend_range(fast, x, start, end, out);
                        sigmoid_slice_in_place(&mut out[base..base + len]);
                        start = end;
                    }
                }
            }
            return Ok(());
        }

        match compile_program(self, x.n_cols(), scratch)? {
            CompiledPlan::Const(c) => {
                out.clear();
                out.resize(n, kernel_sigmoid(c));
            }
            CompiledPlan::Col(col) => {
                out.clear();
                out.extend_from_slice(x.col(col));
                sigmoid_slice_in_place(out);
            }
            CompiledPlan::Program { max_stack } => {
                scratch.ensure_tile_stack(max_stack);
                out.clear();
                out.reserve(n);
                let mut start = 0;
                while start < n {
                    let len = (n - start).min(TILE);
                    eval_tile(&scratch.ops, x, start, len, &mut scratch.tile_stack);
                    let tile = &mut scratch.tile_stack[0][..len];
                    sigmoid_slice_in_place(tile);
                    out.extend_from_slice(tile);
                    start += len;
                }
            }
        }
        Ok(())
    }

    /// Evaluates the tree using `scratch` and applies the logistic sigmoid elementwise.
    pub fn eval_logistic_with_scratch(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
    ) -> Result<Vec<f64>> {
        let mut out = Vec::new();
        self.eval_logistic_into(x, scratch, &mut out)?;
        Ok(out)
    }

    /// Evaluates the tree and applies the logistic sigmoid elementwise.
    pub fn eval_logistic(&self, x: &Matrix) -> Result<Vec<f64>> {
        let mut scratch = EvalScratch::new();
        self.eval_logistic_with_scratch(x, &mut scratch)
    }

    /// Evaluates the tree over `x` and scores predictions against `y_true` using `metric`,
    /// fusing built-in fitness accumulation directly over L1-resident tiles without writing
    /// a full-dataset prediction vector.
    pub(crate) fn eval_prepared_fitness(
        &self,
        x: &Matrix,
        y_true: &[f64],
        metric: &PreparedMetric<'_>,
        scratch: &mut EvalScratch,
        pred_buf: &mut Vec<f64>,
    ) -> Result<f64> {
        let n = x.n_rows();
        if y_true.len() != n {
            return Err(SlimError::ShapeMismatch {
                expected: format!("y length {n} matching x rows"),
                actual: format!("y length {}", y_true.len()),
            });
        }
        if !metric.supports_tiled_eval() {
            self.eval_into(x, scratch, pred_buf)?;
            return Ok(metric.evaluate(y_true, pred_buf));
        }

        if let Some(fast) = try_fast_eval(self, x.n_cols())? {
            return match fast {
                FastEval::Col(col) => Ok(metric.evaluate(y_true, x.col(col))),
                FastEval::Const(c) => Ok(eval_const_prepared_fitness(
                    c, y_true, metric, scratch, pred_buf,
                )),
                FastEval::ColCol(..) | FastEval::ColConst(..) | FastEval::ConstCol(..) => {
                    scratch.ensure_tile_stack(1);
                    let mut acc = TiledFitnessAcc::new(metric);
                    let mut start = 0;
                    while start < n {
                        let len = (n - start).min(TILE);
                        let end = start + len;
                        let dst = &mut scratch.tile_stack[0][..len];
                        eval_fast_into_tile(fast, x, start, end, dst);
                        acc.push_tile(&y_true[start..end], dst);
                        start = end;
                    }
                    if let Some(score) = acc.finish(n) {
                        return Ok(score);
                    }
                    pred_buf.clear();
                    eval_fast_extend_range(fast, x, 0, n, pred_buf);
                    Ok(metric.evaluate(y_true, pred_buf))
                }
            };
        }

        match compile_program(self, x.n_cols(), scratch)? {
            CompiledPlan::Col(col) => Ok(metric.evaluate(y_true, x.col(col))),
            CompiledPlan::Const(c) => Ok(eval_const_prepared_fitness(
                c, y_true, metric, scratch, pred_buf,
            )),
            CompiledPlan::Program { max_stack } => {
                scratch.ensure_tile_stack(max_stack);
                let mut acc = TiledFitnessAcc::new(metric);
                let mut start = 0;
                while start < n {
                    let len = (n - start).min(TILE);
                    eval_tile(&scratch.ops, x, start, len, &mut scratch.tile_stack);
                    acc.push_tile(&y_true[start..start + len], &scratch.tile_stack[0][..len]);
                    start += len;
                }
                if let Some(score) = acc.finish(n) {
                    return Ok(score);
                }
                // Overflow fallback: materialize already-compiled program for scaled evaluation.
                pred_buf.clear();
                pred_buf.reserve(n);
                let mut start = 0;
                while start < n {
                    let len = (n - start).min(TILE);
                    eval_tile(&scratch.ops, x, start, len, &mut scratch.tile_stack);
                    pred_buf.extend_from_slice(&scratch.tile_stack[0][..len]);
                    start += len;
                }
                Ok(metric.evaluate(y_true, pred_buf))
            }
        }
    }

    /// Formats the tree as nested tuples, e.g. `('add', 'x0', 'constant_2')`.
    #[must_use]
    pub fn format_tuple(&self) -> String {
        self.to_string()
    }

    /// Formats the tree with indentation matching `GP.Tree.get_tree_representation(indent)`.
    #[must_use]
    pub fn format_indented(&self, indent: &str) -> String {
        let mut out = String::new();
        self.write_indented(indent, &mut out);
        out
    }

    fn fmt_tuple(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        enum Step<'a> {
            Node(&'a ExprNode, bool),
            Str(&'static str),
        }

        let mut stack = vec![Step::Node(self, false)];
        while let Some(step) = stack.pop() {
            match step {
                Step::Str(s) => f.write_str(s)?,
                Step::Node(node, quote_leaf) => match node {
                    Self::Terminal(idx) => {
                        if quote_leaf {
                            write!(f, "'x{idx}'")?;
                        } else {
                            write!(f, "x{idx}")?;
                        }
                    }
                    Self::Constant(c) => {
                        let name = format_constant(*c);
                        if quote_leaf {
                            write!(f, "'{name}'")?;
                        } else {
                            f.write_str(&name)?;
                        }
                    }
                    Self::Binary { op, left, right } => {
                        write!(f, "('{}', ", op.name())?;
                        stack.push(Step::Str(")"));
                        stack.push(Step::Node(right, true));
                        stack.push(Step::Str(", "));
                        stack.push(Step::Node(left, true));
                    }
                },
            }
        }
        Ok(())
    }

    fn write_indented(&self, base_indent: &str, out: &mut String) {
        enum Step<'a> {
            Node(&'a ExprNode, usize),
            Close(usize),
        }

        fn push_indent(out: &mut String, base: &str, level: usize) {
            out.push_str(base);
            for _ in 0..level {
                out.push_str("  ");
            }
        }

        let mut stack = vec![Step::Node(self, 0)];
        while let Some(step) = stack.pop() {
            match step {
                Step::Close(level) => {
                    push_indent(out, base_indent, level);
                    out.push_str(")\n");
                }
                Step::Node(node, level) => match node {
                    Self::Terminal(idx) => {
                        push_indent(out, base_indent, level);
                        let _ = writeln!(out, "x{idx}");
                    }
                    Self::Constant(c) => {
                        push_indent(out, base_indent, level);
                        let _ = writeln!(out, "{}", format_constant(*c));
                    }
                    Self::Binary { op, left, right } => {
                        push_indent(out, base_indent, level);
                        let _ = writeln!(out, "{}(", op.name());
                        stack.push(Step::Close(level));
                        stack.push(Step::Node(right, level + 1));
                        stack.push(Step::Node(left, level + 1));
                    }
                },
            }
        }
    }
}

impl fmt::Display for ExprNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_tuple(f)
    }
}

fn expr_eq(a: &ExprNode, b: &ExprNode, const_eq: impl Fn(f64, f64) -> bool) -> bool {
    let (mut a, mut b, first_right) = match (a, b) {
        (ExprNode::Terminal(i), ExprNode::Terminal(j)) => return i == j,
        (ExprNode::Constant(x), ExprNode::Constant(y)) => return const_eq(*x, *y),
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
            (ExprNode::Constant(x), ExprNode::Constant(y)) if const_eq(*x, *y) => {}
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
                if overflow.is_empty() && small_len < small.len() {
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
fn validate_terminal(idx: usize, n_cols: usize) -> Result<()> {
    if idx >= n_cols {
        return Err(SlimError::InvalidInput(format!(
            "terminal index x{idx} out of bounds for matrix with {n_cols} columns"
        )));
    }
    Ok(())
}

#[inline]
fn try_fast_eval(node: &ExprNode, n_cols: usize) -> Result<Option<FastEval>> {
    match node {
        ExprNode::Constant(c) => Ok(Some(FastEval::Const(*c))),
        ExprNode::Terminal(idx) => {
            validate_terminal(*idx, n_cols)?;
            Ok(Some(FastEval::Col(*idx)))
        }
        ExprNode::Binary { op, left, right } => match (left.as_ref(), right.as_ref()) {
            (ExprNode::Constant(a), ExprNode::Constant(b)) => {
                Ok(Some(FastEval::Const(apply_op_scalar_clamped(*op, *a, *b))))
            }
            (ExprNode::Terminal(c), ExprNode::Constant(b)) => {
                validate_terminal(*c, n_cols)?;
                if *op == FunctionOp::Divide && !is_safe_divisor(*b) {
                    Ok(Some(FastEval::Const(1.0)))
                } else {
                    Ok(Some(FastEval::ColConst(*op, *c, *b)))
                }
            }
            (ExprNode::Constant(a), ExprNode::Terminal(c)) => {
                validate_terminal(*c, n_cols)?;
                Ok(Some(FastEval::ConstCol(*op, *a, *c)))
            }
            (ExprNode::Terminal(c1), ExprNode::Terminal(c2)) => {
                validate_terminal(*c1, n_cols)?;
                validate_terminal(*c2, n_cols)?;
                Ok(Some(FastEval::ColCol(*op, *c1, *c2)))
            }
            _ => Ok(None),
        },
    }
}

#[inline]
fn eval_fast_extend_range(
    fast: FastEval,
    x: &Matrix,
    start: usize,
    end: usize,
    out: &mut Vec<f64>,
) {
    match fast {
        FastEval::ColCol(op, c1, c2) => {
            let a = &x.col(c1)[start..end];
            let b = &x.col(c2)[start..end];
            extend_slice_slice(op, a, b, out);
        }
        FastEval::ColConst(op, c, val) => {
            let a = &x.col(c)[start..end];
            extend_slice_scalar(op, a, val, out);
        }
        FastEval::ConstCol(op, val, c) => {
            let b = &x.col(c)[start..end];
            extend_scalar_slice(op, val, b, out);
        }
        FastEval::Const(c) => out.resize(out.len() + (end - start), c),
        FastEval::Col(col) => out.extend_from_slice(&x.col(col)[start..end]),
    }
}

#[inline]
fn eval_fast_into_tile(fast: FastEval, x: &Matrix, start: usize, end: usize, dst: &mut [f64]) {
    match fast {
        FastEval::ColCol(op, c1, c2) => {
            apply_slice_slice_into(op, &x.col(c1)[start..end], &x.col(c2)[start..end], dst);
        }
        FastEval::ColConst(op, c, val) => {
            apply_slice_scalar_into(op, &x.col(c)[start..end], val, dst);
        }
        FastEval::ConstCol(op, val, c) => {
            apply_scalar_slice_into(op, val, &x.col(c)[start..end], dst);
        }
        FastEval::Const(c) => dst.fill(c),
        FastEval::Col(col) => dst.copy_from_slice(&x.col(col)[start..end]),
    }
}

fn eval_const_prepared_fitness(
    c: f64,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    scratch: &mut EvalScratch,
    pred_buf: &mut Vec<f64>,
) -> f64 {
    let n = y_true.len();
    scratch.ensure_tile_stack(1);
    let fill_len = n.min(TILE);
    scratch.tile_stack[0][..fill_len].fill(c);
    let const_tile = &scratch.tile_stack[0][..fill_len];

    let mut acc = TiledFitnessAcc::new(metric);
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        acc.push_tile(&y_true[start..start + len], &const_tile[..len]);
        start += len;
    }
    if let Some(score) = acc.finish(n) {
        return score;
    }
    pred_buf.clear();
    pred_buf.resize(n, c);
    metric.evaluate(y_true, pred_buf)
}

fn compile_program(
    root: &ExprNode,
    n_cols: usize,
    scratch: &mut EvalScratch,
) -> Result<CompiledPlan> {
    match root {
        ExprNode::Constant(c) => return Ok(CompiledPlan::Const(*c)),
        ExprNode::Terminal(idx) => {
            validate_terminal(*idx, n_cols)?;
            return Ok(CompiledPlan::Col(*idx));
        }
        ExprNode::Binary { .. } => {}
    }

    scratch.ops.clear();
    let root_val =
        compile_node_bounded(root, n_cols, 0, &mut scratch.ops, &mut scratch.compile_vals)?;

    match root_val {
        CompileVal::Const(c) => Ok(CompiledPlan::Const(c)),
        CompileVal::Col(c) => Ok(CompiledPlan::Col(c)),
        CompileVal::Stack { .. } => Ok(CompiledPlan::Program {
            max_stack: compute_max_stack(&scratch.ops),
        }),
    }
}

fn compile_node_bounded(
    node: &ExprNode,
    n_cols: usize,
    depth: usize,
    ops: &mut Vec<RpnOp>,
    compile_vals: &mut Vec<CompileVal>,
) -> Result<CompileVal> {
    match node {
        ExprNode::Constant(c) => Ok(CompileVal::Const(*c)),
        ExprNode::Terminal(idx) => {
            validate_terminal(*idx, n_cols)?;
            Ok(CompileVal::Col(*idx))
        }
        ExprNode::Binary { op, left, right } => {
            if depth >= RECURSIVE_DEPTH_LIMIT {
                return compile_node_iterative(node, n_cols, ops, compile_vals);
            }
            let next = depth + 1;
            let lhs = compile_node_bounded(left, n_cols, next, ops, compile_vals)?;
            let rhs = compile_node_bounded(right, n_cols, next, ops, compile_vals)?;
            Ok(combine_compiled(*op, lhs, rhs, ops))
        }
    }
}

#[cold]
fn compile_node_iterative(
    root: &ExprNode,
    n_cols: usize,
    ops: &mut Vec<RpnOp>,
    compile_vals: &mut Vec<CompileVal>,
) -> Result<CompileVal> {
    compile_vals.clear();
    let mut steps = Vec::with_capacity(64);
    steps.push(CompileStep::Visit(root));

    while let Some(step) = steps.pop() {
        match step {
            CompileStep::Visit(node) => match node {
                ExprNode::Constant(c) => compile_vals.push(CompileVal::Const(*c)),
                ExprNode::Terminal(idx) => {
                    validate_terminal(*idx, n_cols)?;
                    compile_vals.push(CompileVal::Col(*idx));
                }
                ExprNode::Binary { op, left, right } => {
                    steps.push(CompileStep::Combine(*op));
                    steps.push(CompileStep::Visit(right));
                    steps.push(CompileStep::Visit(left));
                }
            },
            CompileStep::Combine(op) => {
                let rhs = compile_vals.pop().expect("compiled rhs");
                let lhs = compile_vals.pop().expect("compiled lhs");
                let combined = combine_compiled(op, lhs, rhs, ops);
                compile_vals.push(combined);
            }
        }
    }

    Ok(compile_vals.pop().expect("compiled subtree value"))
}

fn combine_compiled(
    op: FunctionOp,
    lhs: CompileVal,
    rhs: CompileVal,
    ops: &mut Vec<RpnOp>,
) -> CompileVal {
    match (lhs, rhs) {
        (CompileVal::Const(a), CompileVal::Const(b)) => {
            CompileVal::Const(apply_op_scalar_clamped(op, a, b))
        }
        (CompileVal::Col(c), CompileVal::Const(b)) => {
            if op == FunctionOp::Divide && !is_safe_divisor(b) {
                return CompileVal::Const(1.0);
            }
            let ops_start = ops.len();
            ops.push(RpnOp::ColConst(op, c, b));
            CompileVal::Stack { ops_start }
        }
        (CompileVal::Const(a), CompileVal::Col(c)) => {
            let ops_start = ops.len();
            ops.push(RpnOp::ConstCol(op, a, c));
            CompileVal::Stack { ops_start }
        }
        (CompileVal::Col(c1), CompileVal::Col(c2)) => {
            let ops_start = ops.len();
            ops.push(RpnOp::ColCol(op, c1, c2));
            CompileVal::Stack { ops_start }
        }
        (CompileVal::Stack { ops_start }, CompileVal::Const(b)) => {
            if op == FunctionOp::Divide && !is_safe_divisor(b) {
                ops.truncate(ops_start);
                return CompileVal::Const(1.0);
            }
            ops.push(RpnOp::BinConstR(op, b));
            CompileVal::Stack { ops_start }
        }
        (CompileVal::Const(a), CompileVal::Stack { ops_start }) => {
            ops.push(RpnOp::BinConstL(op, a));
            CompileVal::Stack { ops_start }
        }
        (CompileVal::Stack { ops_start }, CompileVal::Col(c)) => {
            ops.push(RpnOp::BinColR(op, c));
            CompileVal::Stack { ops_start }
        }
        (CompileVal::Col(c), CompileVal::Stack { ops_start }) => {
            ops.push(RpnOp::BinColL(op, c));
            CompileVal::Stack { ops_start }
        }
        (CompileVal::Stack { ops_start }, CompileVal::Stack { .. }) => {
            ops.push(RpnOp::Bin(op));
            CompileVal::Stack { ops_start }
        }
    }
}

fn compute_max_stack(ops: &[RpnOp]) -> usize {
    let mut depth = 0usize;
    let mut max_stack = 0usize;
    for &inst in ops {
        match inst {
            RpnOp::ColCol(..) | RpnOp::ColConst(..) | RpnOp::ConstCol(..) => {
                depth += 1;
                if depth > max_stack {
                    max_stack = depth;
                }
            }
            RpnOp::BinColR(..)
            | RpnOp::BinColL(..)
            | RpnOp::BinConstR(..)
            | RpnOp::BinConstL(..) => {}
            RpnOp::Bin(_) => {
                debug_assert!(depth >= 2);
                depth -= 1;
            }
        }
    }
    debug_assert_eq!(depth, 1);
    max_stack
}

fn eval_tile(ops: &[RpnOp], x: &Matrix, start: usize, len: usize, tile_stack: &mut [[f64; TILE]]) {
    debug_assert!(len <= TILE);
    let end = start + len;
    let mut sp = 0usize;

    for &inst in ops {
        match inst {
            RpnOp::ColCol(op, c1, c2) => {
                let a = &x.col(c1)[start..end];
                let b = &x.col(c2)[start..end];
                let dst = &mut tile_stack[sp][..len];
                apply_slice_slice_into(op, a, b, dst);
                sp += 1;
            }
            RpnOp::ColConst(op, c, val) => {
                let a = &x.col(c)[start..end];
                let dst = &mut tile_stack[sp][..len];
                apply_slice_scalar_into(op, a, val, dst);
                sp += 1;
            }
            RpnOp::ConstCol(op, val, c) => {
                let b = &x.col(c)[start..end];
                let dst = &mut tile_stack[sp][..len];
                apply_scalar_slice_into(op, val, b, dst);
                sp += 1;
            }
            RpnOp::BinColR(op, c) => {
                let b = &x.col(c)[start..end];
                let dst = &mut tile_stack[sp - 1][..len];
                apply_lhs_mut_rhs_slice(op, dst, b);
            }
            RpnOp::BinColL(op, c) => {
                let a = &x.col(c)[start..end];
                let dst = &mut tile_stack[sp - 1][..len];
                apply_lhs_slice_rhs_mut(op, a, dst);
            }
            RpnOp::BinConstR(op, val) => {
                let dst = &mut tile_stack[sp - 1][..len];
                apply_vec_scalar_mut(op, dst, val);
            }
            RpnOp::BinConstL(op, val) => {
                let dst = &mut tile_stack[sp - 1][..len];
                apply_scalar_vec_mut(op, val, dst);
            }
            RpnOp::Bin(op) => {
                sp -= 1;
                let (below, top_and_rest) = tile_stack.split_at_mut(sp);
                let lhs = &mut below[sp - 1][..len];
                let rhs = &top_and_rest[0][..len];
                apply_lhs_mut_rhs_slice(op, lhs, rhs);
            }
        }
    }
    debug_assert_eq!(sp, 1);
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

/// Branchless protected division with clamping so LLVM auto-vectorizes into packed `divpd`/`vdivpd`.
#[inline(always)]
fn clamp_div(a: f64, b: f64) -> f64 {
    let ok = is_safe_divisor(b);
    let num = if ok { a } else { 1.0 };
    let den = if ok { b } else { 1.0 };
    (num / den).clamp(CLAMP_MIN, CLAMP_MAX)
}

#[inline(always)]
fn clamp_div_valid_rhs(a: f64, b: f64) -> f64 {
    debug_assert!(is_safe_divisor(b));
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
fn map_slice_slice_into(lhs: &[f64], rhs: &[f64], out: &mut [f64], f: impl Fn(f64, f64) -> f64) {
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

#[inline(always)]
fn extend_slice_slice_with(
    lhs: &[f64],
    rhs: &[f64],
    out: &mut Vec<f64>,
    f: impl Fn(f64, f64) -> f64,
) {
    out.extend(lhs.iter().zip(rhs.iter()).map(|(&a, &b)| f(a, b)));
}

#[inline(always)]
fn extend_slice_with(src: &[f64], out: &mut Vec<f64>, f: impl Fn(f64) -> f64) {
    out.extend(src.iter().map(|&v| f(v)));
}

fn extend_slice_slice(op: FunctionOp, lhs: &[f64], rhs: &[f64], out: &mut Vec<f64>) {
    match op {
        FunctionOp::Add => extend_slice_slice_with(lhs, rhs, out, clamp_add),
        FunctionOp::Subtract => extend_slice_slice_with(lhs, rhs, out, clamp_sub),
        FunctionOp::Multiply => extend_slice_slice_with(lhs, rhs, out, clamp_mul),
        FunctionOp::Divide => extend_slice_slice_with(lhs, rhs, out, clamp_div),
    }
}

fn extend_slice_scalar(op: FunctionOp, lhs: &[f64], rhs: f64, out: &mut Vec<f64>) {
    match op {
        FunctionOp::Add => extend_slice_with(lhs, out, |a| clamp_add(a, rhs)),
        FunctionOp::Subtract => extend_slice_with(lhs, out, |a| clamp_sub(a, rhs)),
        FunctionOp::Multiply => extend_slice_with(lhs, out, |a| clamp_mul(a, rhs)),
        FunctionOp::Divide => extend_slice_with(lhs, out, |a| clamp_div_valid_rhs(a, rhs)),
    }
}

fn extend_scalar_slice(op: FunctionOp, lhs: f64, rhs: &[f64], out: &mut Vec<f64>) {
    match op {
        FunctionOp::Add => extend_slice_with(rhs, out, |b| clamp_add(lhs, b)),
        FunctionOp::Subtract => extend_slice_with(rhs, out, |b| clamp_sub(lhs, b)),
        FunctionOp::Multiply => extend_slice_with(rhs, out, |b| clamp_mul(lhs, b)),
        FunctionOp::Divide => extend_slice_with(rhs, out, |b| clamp_div(lhs, b)),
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
    use crate::fitness::{evaluate_fitness, PreparedMetric};
    use crate::functions::{apply_op_scalar, bound_value, sigmoid};
    use crate::tree::test_helpers::bin;
    use crate::types::{FitnessKind, FitnessMetric};

    fn sample_matrix() -> Matrix {
        Matrix::from_rows(&[vec![2.0, 4.0], vec![-3.0, 0.0], vec![10.0, 0.0005]]).unwrap()
    }

    #[test]
    fn depth_node_count_and_is_compound() {
        let leaf_t = ExprNode::Terminal(0);
        let leaf_c = ExprNode::Constant(2.0);
        assert_eq!(leaf_t.depth_and_node_count(), (1, 1));
        assert_eq!(leaf_t.depth(), 1);
        assert_eq!(leaf_t.node_count(), 1);
        assert!(!leaf_t.is_compound());
        assert_eq!(leaf_c.depth_and_node_count(), (1, 1));
        assert_eq!(leaf_c.depth(), 1);
        assert_eq!(leaf_c.node_count(), 1);
        assert!(!leaf_c.is_compound());

        let nested = bin(
            FunctionOp::Add,
            bin(
                FunctionOp::Multiply,
                ExprNode::Terminal(0),
                ExprNode::Terminal(1),
            ),
            ExprNode::Constant(-1.0),
        );
        assert_eq!(nested.depth_and_node_count(), (3, 5));
        assert_eq!(nested.depth(), 3);
        assert_eq!(nested.node_count(), 5);
        assert_eq!(
            nested.estimated_heap_bytes(),
            5 * std::mem::size_of::<ExprNode>()
        );
        assert!(nested.is_compound());
    }

    #[test]
    fn eval_arithmetic_and_protected_div() {
        let x = sample_matrix();

        assert_eq!(
            ExprNode::Terminal(0).eval(&x).unwrap(),
            vec![2.0, -3.0, 10.0]
        );
        assert_eq!(
            ExprNode::Constant(5.0).eval(&x).unwrap(),
            vec![5.0, 5.0, 5.0]
        );

        let add = bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Terminal(1),
        );
        assert_eq!(add.eval(&x).unwrap(), vec![6.0, -3.0, 10.0005]);

        let sub = bin(
            FunctionOp::Subtract,
            ExprNode::Terminal(0),
            ExprNode::Constant(1.0),
        );
        assert_eq!(sub.eval(&x).unwrap(), vec![1.0, -4.0, 9.0]);

        // Ensure all operand combinations preserve operand order for non-commutative ops.
        let sub_borrowed_owned = bin(
            FunctionOp::Subtract,
            ExprNode::Terminal(0),
            bin(
                FunctionOp::Add,
                ExprNode::Terminal(1),
                ExprNode::Constant(1.0),
            ),
        );
        assert_eq!(
            sub_borrowed_owned.eval(&x).unwrap(),
            vec![-3.0, -4.0, 8.9995]
        );

        let div_owned_borrowed = bin(
            FunctionOp::Divide,
            bin(
                FunctionOp::Add,
                ExprNode::Terminal(0),
                ExprNode::Constant(2.0),
            ),
            ExprNode::Terminal(1),
        );
        assert_eq!(div_owned_borrowed.eval(&x).unwrap(), vec![1.0, 1.0, 1.0]);

        let div_borrowed_owned = bin(
            FunctionOp::Divide,
            ExprNode::Terminal(0),
            bin(
                FunctionOp::Add,
                ExprNode::Terminal(1),
                ExprNode::Constant(2.0),
            ),
        );
        assert_eq!(
            div_borrowed_owned.eval(&x).unwrap(),
            vec![2.0 / 6.0, -3.0 / 2.0, 10.0 / 2.0005]
        );

        // Protected division: |rhs| > 0.001 divides; <= 0.001 yields 1.0.
        let div = bin(
            FunctionOp::Divide,
            ExprNode::Terminal(0),
            ExprNode::Terminal(1),
        );
        assert_eq!(div.eval(&x).unwrap(), vec![0.5, 1.0, 1.0]);

        // Exact boundary |rhs| == 0.001 must yield 1.0.
        let x_boundary =
            Matrix::from_rows(&[vec![5.0, 0.001], vec![5.0, -0.001], vec![5.0, 0.002]]).unwrap();
        assert_eq!(div.eval(&x_boundary).unwrap(), vec![1.0, 1.0, 2500.0]);
    }

    #[test]
    fn eval_out_of_bounds_terminal_errors() {
        let x = sample_matrix();
        let bad = bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Terminal(2),
        );
        assert!(matches!(bad.eval(&x), Err(SlimError::InvalidInput(_))));

        // Even inside a constant-folded protected division, OOB terminals must still error.
        let bad_folded = bin(
            FunctionOp::Divide,
            ExprNode::Terminal(9),
            ExprNode::Constant(0.0),
        );
        assert!(matches!(
            bad_folded.eval(&x),
            Err(SlimError::InvalidInput(_))
        ));
    }

    #[test]
    fn eval_clamps_every_binary_node() {
        let x = Matrix::from_rows(&[vec![1e9, -1e9]]).unwrap();
        // 1e9 * 1e9 = 1e18 -> clamped at intermediate node to 1e12, then - 1e12 = 0.0.
        let mul = bin(
            FunctionOp::Multiply,
            ExprNode::Terminal(0),
            ExprNode::Terminal(0),
        );
        assert_eq!(mul.eval(&x).unwrap(), vec![CLAMP_MAX]);

        let sub_back = bin(FunctionOp::Subtract, mul, ExprNode::Constant(CLAMP_MAX));
        assert_eq!(sub_back.eval(&x).unwrap(), vec![0.0]);

        let neg_mul = bin(
            FunctionOp::Multiply,
            ExprNode::Terminal(0),
            ExprNode::Terminal(1),
        );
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
        assert!((vals[3] - sigmoid(2.0)).abs() <= 2e-15);
        assert_eq!(vals[4], sigmoid(-800.0));
    }

    #[test]
    fn format_tuple_indented_debug_and_display() {
        let tree = bin(
            FunctionOp::Multiply,
            bin(
                FunctionOp::Add,
                ExprNode::Terminal(0),
                ExprNode::Constant(2.0),
            ),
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

        assert_eq!(
            format!("{tree:?}"),
            "Binary { op: Multiply, left: Binary { op: Add, left: Terminal(0), right: Constant(2.0) }, right: Constant(-1.0) }"
        );
        let expected_pretty_debug = concat!(
            "Binary {\n",
            "    op: Multiply,\n",
            "    left: Binary {\n",
            "        op: Add,\n",
            "        left: Terminal(\n",
            "            0,\n",
            "        ),\n",
            "        right: Constant(\n",
            "            2.0,\n",
            "        ),\n",
            "    },\n",
            "    right: Constant(\n",
            "        -1.0,\n",
            "    ),\n",
            "}",
        );
        assert_eq!(format!("{tree:#?}"), expected_pretty_debug);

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
    fn deep_trees_never_overflow_stack_on_any_operation() {
        let mut left_deep = ExprNode::Terminal(0);
        let mut right_deep = ExprNode::Terminal(0);
        for _ in 1..6000 {
            left_deep = bin(FunctionOp::Add, left_deep, ExprNode::Constant(1.0));
            right_deep = bin(FunctionOp::Add, ExprNode::Constant(1.0), right_deep);
        }

        assert_eq!(left_deep.depth_and_node_count(), (6000, 11999));
        assert_eq!(right_deep.depth_and_node_count(), (6000, 11999));

        let cloned_left = left_deep.clone();
        let cloned_right = right_deep.clone();
        assert_eq!(left_deep, cloned_left);
        assert_eq!(right_deep, cloned_right);
        assert_ne!(left_deep, right_deep);

        // Display, Debug, and indented formatting are iterative.
        let disp = left_deep.format_tuple();
        assert!(disp.starts_with("('add', "));
        let dbg = format!("{left_deep:?}");
        assert!(dbg.starts_with("Binary { op: Add, "));
        let ind = left_deep.format_indented("");
        assert!(ind.starts_with("add(\n"));

        // Evaluation over multiple tiles works iteratively without stack overflow.
        let rows: Vec<Vec<f64>> = (0..300).map(|i| vec![i as f64]).collect();
        let x = Matrix::from_rows(&rows).unwrap();
        let res_left = left_deep.eval(&x).unwrap();
        let res_right = right_deep.eval(&x).unwrap();
        assert_eq!(res_left.len(), 300);
        assert_eq!(res_left[0], 5999.0);
        assert_eq!(res_left[299], 6298.0);
        assert_eq!(res_left, res_right);

        drop(cloned_left);
        drop(cloned_right);
        drop(left_deep);
        drop(right_deep);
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

    fn assert_close_or_nan(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
            if a.is_nan() && b.is_nan() {
                continue;
            }
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: {a} != {b} (diff = {}, tol = {tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn eval_all_operand_combinations_and_ieee754_parity() {
        // Matrix exercising normal values, zero, -0.0, protected-div boundary, inf, NaN, clamp,
        // and spanning more than one 256-row L1 tile.
        let base_rows = [
            vec![2.0, 4.0],
            vec![-3.0, 0.0],
            vec![10.0, 0.001],
            vec![10.0, -0.001],
            vec![10.0, 0.002],
            vec![1e9, -1e9],
            vec![f64::INFINITY, f64::NEG_INFINITY],
            vec![f64::NAN, 2.0],
            vec![-0.0, -2.0],
        ];
        let mut rows = Vec::with_capacity(270);
        for rep in 0..30 {
            for r in &base_rows {
                let scale = if rep == 0 {
                    1.0
                } else {
                    1.0 + rep as f64 * 0.01
                };
                rows.push(vec![r[0] * scale, r[1]]);
            }
        }
        let x = Matrix::from_rows(&rows).unwrap();

        let owned_l = || {
            bin(
                FunctionOp::Add,
                ExprNode::Terminal(0),
                ExprNode::Constant(1.5),
            )
        };
        let owned_r = || {
            bin(
                FunctionOp::Multiply,
                ExprNode::Terminal(1),
                ExprNode::Constant(2.0),
            )
        };
        let scalar_a = || {
            bin(
                FunctionOp::Subtract,
                ExprNode::Constant(7.0),
                ExprNode::Constant(2.0),
            )
        };
        let scalar_small = || ExprNode::Constant(0.0005);
        let scalar_neg_zero = || ExprNode::Constant(-0.0);
        let scalar_nan = || ExprNode::Constant(f64::NAN);

        let ops = FunctionOp::default_set();
        let mut scratch = EvalScratch::with_capacity(16);
        let mut out = Vec::new();
        let mut out_log = Vec::new();

        for &op in &ops {
            let cases = [
                (
                    "Scalar op Scalar",
                    bin(op, scalar_a(), ExprNode::Constant(3.0)),
                ),
                ("Scalar op SmallScalar", bin(op, scalar_a(), scalar_small())),
                (
                    "Scalar op NegZero",
                    bin(op, ExprNode::Constant(1.0), scalar_neg_zero()),
                ),
                (
                    "Scalar op NaN",
                    bin(op, ExprNode::Constant(1.0), scalar_nan()),
                ),
                (
                    "Scalar op Slice",
                    bin(op, scalar_a(), ExprNode::Terminal(1)),
                ),
                (
                    "Const op Slice (3-node)",
                    bin(op, ExprNode::Constant(5.0), ExprNode::Terminal(1)),
                ),
                (
                    "Slice op Scalar",
                    bin(op, ExprNode::Terminal(0), ExprNode::Constant(3.0)),
                ),
                (
                    "Slice op SmallScalar",
                    bin(op, ExprNode::Terminal(0), scalar_small()),
                ),
                ("Slice op NaN", bin(op, ExprNode::Terminal(0), scalar_nan())),
                ("Scalar op Owned", bin(op, scalar_a(), owned_r())),
                (
                    "Owned op Scalar",
                    bin(op, owned_l(), ExprNode::Constant(3.0)),
                ),
                ("Owned op SmallScalar", bin(op, owned_l(), scalar_small())),
                ("Owned op NaN", bin(op, owned_l(), scalar_nan())),
                (
                    "Slice op Slice",
                    bin(op, ExprNode::Terminal(0), ExprNode::Terminal(1)),
                ),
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
                tree.eval_logistic_into(&x, &mut scratch, &mut out_log)
                    .unwrap();

                assert_bits_eq(&via_eval, &expected, &format!("{label} eval"));
                assert_bits_eq(
                    &via_scratch,
                    &expected,
                    &format!("{label} eval_with_scratch"),
                );
                assert_bits_eq(&out, &expected, &format!("{label} eval_into"));
                assert_bits_eq(&via_log, &via_log_scratch, &format!("{label} log parity"));
                assert_bits_eq(&via_log, &out_log, &format!("{label} log_into parity"));
                assert_close_or_nan(
                    &via_log,
                    &expected_log,
                    2e-15,
                    &format!("{label} eval_logistic"),
                );
            }
        }

        // Verify constant folding on pure-constant trees compiles to Const without touching tiles.
        let const_tree = bin(
            FunctionOp::Multiply,
            bin(
                FunctionOp::Add,
                ExprNode::Constant(1e9),
                ExprNode::Constant(1e9),
            ),
            ExprNode::Constant(1e9),
        );
        let mut fold_scratch = EvalScratch::new();
        assert!(matches!(
            compile_program(&const_tree, x.n_cols(), &mut fold_scratch).unwrap(),
            CompiledPlan::Const(v) if v == CLAMP_MAX
        ));
        assert!(fold_scratch.tile_stack.is_empty());
    }

    #[test]
    fn eval_scratch_reuses_buffers_across_evaluations() {
        let x = sample_matrix();
        let tree = bin(
            FunctionOp::Subtract,
            bin(
                FunctionOp::Add,
                ExprNode::Terminal(0),
                ExprNode::Terminal(1),
            ),
            bin(
                FunctionOp::Multiply,
                ExprNode::Terminal(0),
                ExprNode::Constant(2.0),
            ),
        );

        let mut scratch = EvalScratch::new();
        let mut out = Vec::new();
        tree.eval_into(&x, &mut scratch, &mut out).unwrap();
        let first_result = out.clone();
        assert!(!scratch.tile_stack.is_empty());
        let ptr_after_first = out.as_ptr();
        let tile_slots_before = scratch.tile_stack.len();

        for _ in 0..20 {
            tree.eval_into(&x, &mut scratch, &mut out).unwrap();
            assert_eq!(out, first_result);
            assert_eq!(out.as_ptr(), ptr_after_first);
        }
        assert_eq!(scratch.tile_stack.len(), tile_slots_before);

        // Switching to Const and Col leaves still overwrites `out` cleanly.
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
    fn eval_prepared_fitness_matches_full_eval_across_all_metrics() {
        let rows: Vec<Vec<f64>> = (0..530)
            .map(|i| vec![(i as f64) * 0.1 - 15.0, ((i % 7) as f64) - 3.0])
            .collect();
        let x = Matrix::from_rows(&rows).unwrap();
        let y: Vec<f64> = rows.iter().map(|r| 2.0 * r[0] - r[1] + 1.5).collect();

        let trees = [
            ExprNode::Constant(3.25),
            ExprNode::Terminal(0),
            bin(
                FunctionOp::Add,
                ExprNode::Terminal(0),
                ExprNode::Terminal(1),
            ),
            bin(
                FunctionOp::Multiply,
                ExprNode::Terminal(0),
                ExprNode::Constant(2.0),
            ),
            bin(
                FunctionOp::Subtract,
                ExprNode::Constant(4.5),
                ExprNode::Terminal(1),
            ),
            bin(
                FunctionOp::Subtract,
                bin(
                    FunctionOp::Multiply,
                    ExprNode::Terminal(0),
                    ExprNode::Constant(2.0),
                ),
                ExprNode::Terminal(1),
            ),
        ];
        let metrics = [
            FitnessMetric::from(FitnessKind::Rmse),
            FitnessMetric::from(FitnessKind::Mse),
            FitnessMetric::from(FitnessKind::Mae),
            FitnessMetric::from(FitnessKind::MaeInt),
            FitnessMetric::from(FitnessKind::R2),
            FitnessMetric::custom("max_abs", |yt, yp| {
                yt.iter()
                    .zip(yp.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max)
            }),
        ];

        let mut scratch = EvalScratch::new();
        let mut pred_buf = Vec::new();
        for metric in &metrics {
            let prepared = PreparedMetric::prepare(metric, &y);
            for tree in &trees {
                let preds = tree.eval(&x).unwrap();
                let expected = evaluate_fitness(metric, &y, &preds);
                let tiled = tree
                    .eval_prepared_fitness(&x, &y, &prepared, &mut scratch, &mut pred_buf)
                    .unwrap();
                assert!(
                    (tiled - expected).abs() <= 1e-12,
                    "metric {}: tiled={tiled} != expected={expected}",
                    metric.name()
                );
            }
        }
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
        // ExprNode PartialEq still obeys IEEE-754 NaN != NaN and -0.0 == +0.0.
        assert_ne!(ExprNode::Constant(f64::NAN), ExprNode::Constant(f64::NAN));
        assert_eq!(ExprNode::Constant(0.0), ExprNode::Constant(-0.0));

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
            deep_diff_overflow = bin(
                FunctionOp::Add,
                deep_diff_overflow,
                ExprNode::Constant(c_overflow),
            );
            deep_diff_small = bin(
                FunctionOp::Add,
                deep_diff_small,
                ExprNode::Constant(c_small),
            );
        }
        let ka = ExprKey(deep_a);
        let kb = ExprKey(deep_b);
        assert_eq!(ka, kb);
        assert_eq!(hash_of(&ka), hash_of(&kb));
        assert_ne!(ka, ExprKey(deep_diff_overflow));
        assert_ne!(ka, ExprKey(deep_diff_small));
    }
}
