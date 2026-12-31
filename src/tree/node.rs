use crate::fitness::{PreparedMetric, TiledFitnessAcc, EVAL_TILE};
#[cfg(target_arch = "x86_64")]
use crate::functions::has_avx2_fma;
use crate::functions::{apply_op_scalar_clamped, is_safe_divisor, sigmoid_slice_in_place};
use crate::types::{FunctionOp, Matrix, Result, SlimError, CLAMP_MAX, CLAMP_MIN};
use std::fmt::{self, Write as _};
use std::hash::{Hash, Hasher};

const TILE: usize = EVAL_TILE;

macro_rules! dispatch_avx2 {
    ($avx2_call:expr, $scalar:expr) => {{
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
            unsafe { $avx2_call }
        } else {
            $scalar
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            $scalar
        }
    }};
}

/// Scalar element policy for unified `f64`/`f32` L1-tiled RPN compilation and scratch buffers.
pub(crate) trait EvalScalar: Copy {
    const ZERO: Self;
    fn from_const_f64(v: f64) -> Self;
    fn finalize_const(c: Self, logistic_const: bool) -> Self;
    #[inline]
    fn try_fast(
        _node: &ExprNode,
        _n_cols: usize,
        _logistic_const: bool,
    ) -> Result<Option<CompiledSlice<Self>>> {
        Ok(None)
    }
    fn combine_const_const(op: FunctionOp, a: Self, b: Self) -> Self;
    fn combine_col_const(
        op: FunctionOp,
        col: u32,
        b: Self,
        ops: &mut Vec<RpnOp<Self>>,
    ) -> CompileVal<Self>;
    fn combine_stack_const(
        op: FunctionOp,
        ops_start: usize,
        b: Self,
        ops: &mut Vec<RpnOp<Self>>,
    ) -> CompileVal<Self>;
    fn combine_const_stack(
        op: FunctionOp,
        a: Self,
        ops_start: usize,
        ops: &mut Vec<RpnOp<Self>>,
    ) -> CompileVal<Self>;
}

impl EvalScalar for f64 {
    const ZERO: Self = 0.0_f64;

    #[inline(always)]
    fn from_const_f64(v: f64) -> Self {
        v
    }

    #[inline]
    fn finalize_const(c: Self, logistic_const: bool) -> Self {
        if logistic_const {
            kernel_sigmoid(c)
        } else {
            c
        }
    }

    #[inline]
    fn try_fast(
        node: &ExprNode,
        n_cols: usize,
        logistic_const: bool,
    ) -> Result<Option<CompiledSlice<Self>>> {
        try_fast_eval(node, n_cols, logistic_const)
    }

    #[inline(always)]
    fn combine_const_const(op: FunctionOp, a: Self, b: Self) -> Self {
        apply_op_scalar_clamped(op, a, b)
    }

    #[inline]
    fn combine_col_const(
        op: FunctionOp,
        col: u32,
        b: Self,
        ops: &mut Vec<RpnOp<Self>>,
    ) -> CompileVal<Self> {
        if op == FunctionOp::Divide {
            if !is_safe_divisor(b) {
                return CompileVal::Const(1.0);
            }
            if let Some(recip) = try_pow2_recip(b) {
                let ops_start = ops.len();
                ops.push(RpnOp::ColConst(FunctionOp::Multiply, col, recip));
                return CompileVal::Stack { ops_start };
            }
        }
        let ops_start = ops.len();
        ops.push(RpnOp::ColConst(op, col, b));
        CompileVal::Stack { ops_start }
    }

    #[inline]
    fn combine_stack_const(
        op: FunctionOp,
        ops_start: usize,
        b: Self,
        ops: &mut Vec<RpnOp<Self>>,
    ) -> CompileVal<Self> {
        if op == FunctionOp::Divide {
            if !is_safe_divisor(b) {
                ops.truncate(ops_start);
                return CompileVal::Const(1.0);
            }
            if b == 1.0 {
                // Stack value is already clamped to [-1e12, 1e12]; `x / 1.0` preserves NaN and -0.0.
                return CompileVal::Stack { ops_start };
            }
            if let Some(recip) = try_pow2_recip(b) {
                ops.push(RpnOp::BinConstR(FunctionOp::Multiply, recip));
                return CompileVal::Stack { ops_start };
            }
        } else if op == FunctionOp::Multiply && b == 1.0 {
            // Stack value is already clamped; `x * 1.0` preserves NaN and -0.0 bit-identically.
            return CompileVal::Stack { ops_start };
        }
        ops.push(RpnOp::BinConstR(op, b));
        CompileVal::Stack { ops_start }
    }

    #[inline]
    fn combine_const_stack(
        op: FunctionOp,
        a: Self,
        ops_start: usize,
        ops: &mut Vec<RpnOp<Self>>,
    ) -> CompileVal<Self> {
        if op == FunctionOp::Multiply && a == 1.0 {
            return CompileVal::Stack { ops_start };
        }
        ops.push(RpnOp::BinConstL(op, a));
        CompileVal::Stack { ops_start }
    }
}

/// 64-byte cache-line aligned L1 tile buffer (zero split-line loads/stores).
#[repr(C, align(64))]
#[derive(Debug, Clone)]
pub(crate) struct AlignedTile<T = f64>(pub(crate) [T; TILE]);

impl<T: EvalScalar> AlignedTile<T> {
    pub(crate) const ZERO: Self = Self([T::ZERO; TILE]);
}

/// Sigmoid of one value through the slice kernel, so a constant tree gives exactly the value a
/// non-constant tree gives for the same input.
#[inline]
fn kernel_sigmoid(x: f64) -> f64 {
    let mut v = [x];
    sigmoid_slice_in_place(&mut v);
    v[0]
}

/// Returns `Some(1.0 / b)` when `b` is a safe exact IEEE-754 power of two whose reciprocal is
/// normal (`±2^k`, e.g., `2.0`, `4.0`, `-1.0` — 60% of default constants).
///
/// Multiplication by an exact normal power of two is bit-for-bit identical (0 ULP) to IEEE-754
/// division across all normals, subnormals, signed zeros, infinities, and `NaN`, replacing
/// `vdivpd` with `vmulpd`.
#[inline(always)]
fn try_pow2_recip(b: f64) -> Option<f64> {
    if is_safe_divisor(b) && b.is_finite() && (b.to_bits() & ((1u64 << 52) - 1)) == 0 {
        let r = 1.0 / b;
        if r.is_normal() {
            return Some(r);
        }
    }
    None
}

/// Recursion depth after which tree walkers switch to an explicit heap stack.
pub(super) const RECURSIVE_DEPTH_LIMIT: usize = 32;

#[derive(Debug, Clone, Copy)]
pub(crate) enum RpnOp<T = f64> {
    ColCol(FunctionOp, u32, u32),
    ColConst(FunctionOp, u32, T),
    ConstCol(FunctionOp, T, u32),
    BinColR(FunctionOp, u32),
    BinColL(FunctionOp, u32),
    BinConstR(FunctionOp, T),
    BinConstL(FunctionOp, T),
    Bin(FunctionOp),
}

const _: () = assert!(std::mem::size_of::<RpnOp<f64>>() == 16);

#[derive(Debug, Clone, Copy)]
pub(crate) enum CompileVal<T> {
    Const(T),
    Col(u32),
    Stack { ops_start: usize },
}

#[derive(Debug, Clone, Copy)]
enum CompileStep<'a> {
    Visit(&'a ExprNode),
    Combine(FunctionOp),
}

/// Handle to one compiled tree stored inside an [`EvalScratchBuf`]'s shared `ops` buffer,
/// enabling zero-allocation multi-tree compilation for fused L1-tiled SLIM/GSGP evaluation
/// and GP X-tile batching.
#[derive(Debug, Clone, Copy)]
pub(crate) enum CompiledSlice<T = f64> {
    Const(T),
    Col(u32),
    Fast(RpnOp<T>),
    Ops {
        start: usize,
        end: usize,
        max_stack: usize,
    },
}

impl<T: Copy> CompiledSlice<T> {
    /// Minimum number of `AlignedTile` stack slots needed to evaluate this compiled slice.
    #[inline]
    pub(crate) const fn stack_slots(self) -> usize {
        match self {
            Self::Ops { max_stack, .. } => {
                if max_stack == 0 {
                    1
                } else {
                    max_stack
                }
            }
            Self::Const(_) | Self::Col(_) | Self::Fast(_) => 1,
        }
    }
}

/// Reusable per-worker scratch workspace for iterative, L1-tiled expression evaluation.
///
/// Recycled across evaluations via [`ExprNode::eval_into`], [`ExprNode::eval_with_scratch`],
/// [`ExprNode::eval_logistic_into`], and multi-tree compiled slice evaluators without
/// reallocating between differently sized matrices.
#[derive(Debug)]
pub(crate) struct EvalScratchBuf<T> {
    pub(crate) ops: Vec<RpnOp<T>>,
    pub(super) compile_vals: Vec<CompileVal<T>>,
    pub(crate) stack: Vec<AlignedTile<T>>,
    pub(crate) f64_buf: Vec<f64>,
}

/// `f64` L1-tiled evaluation scratch workspace.
pub(crate) type EvalScratch = EvalScratchBuf<f64>;

impl<T> Default for EvalScratchBuf<T> {
    fn default() -> Self {
        Self {
            ops: Vec::new(),
            compile_vals: Vec::new(),
            stack: Vec::new(),
            f64_buf: Vec::new(),
        }
    }
}

impl<T: EvalScalar> EvalScratchBuf<T> {
    #[inline]
    pub(crate) fn clear_ops(&mut self) {
        self.ops.clear();
    }

    #[inline]
    pub(crate) fn ensure_stack(&mut self, slots: usize) {
        if self.stack.len() < slots {
            self.stack.resize(slots, AlignedTile::ZERO);
        }
    }

    #[inline]
    pub(crate) fn ops_and_stack(&mut self) -> (&[RpnOp<T>], &mut [AlignedTile<T>]) {
        (&self.ops, &mut self.stack)
    }

    /// Appends `root`'s compiled instructions onto `self.ops`, returning a lightweight
    /// [`CompiledSlice`] handle. When `logistic_const` is `true`, constant outputs are
    /// pre-transformed through the sigmoid once before the tile loop.
    pub(crate) fn compile_append(
        &mut self,
        root: &ExprNode,
        n_cols: usize,
        logistic_const: bool,
    ) -> Result<CompiledSlice<T>> {
        if let Some(fast) = T::try_fast(root, n_cols, logistic_const)? {
            return Ok(fast);
        }
        self.compile_append_general(root, n_cols, logistic_const)
    }

    fn compile_append_general(
        &mut self,
        root: &ExprNode,
        n_cols: usize,
        logistic_const: bool,
    ) -> Result<CompiledSlice<T>> {
        let start = self.ops.len();
        let root_val =
            compile_node_bounded(root, n_cols, 0, &mut self.ops, &mut self.compile_vals)?;
        match root_val {
            CompileVal::Const(c) => {
                self.ops.truncate(start);
                Ok(CompiledSlice::Const(T::finalize_const(c, logistic_const)))
            }
            CompileVal::Col(c) => {
                self.ops.truncate(start);
                Ok(CompiledSlice::Col(c))
            }
            CompileVal::Stack { .. } => {
                let end = self.ops.len();
                if end == start + 1 {
                    let single = self.ops.pop().expect("single fast op");
                    Ok(CompiledSlice::Fast(single))
                } else {
                    let max_stack = compute_max_stack(&self.ops[start..end]);
                    Ok(CompiledSlice::Ops {
                        start,
                        end,
                        max_stack: max_stack.max(1),
                    })
                }
            }
        }
    }
}

impl EvalScratchBuf<f64> {
    /// Creates an empty evaluation scratch workspace.
    #[inline]
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Estimated heap bytes held by one warm `EvalScratch` for trees of `avg_nodes` nodes.
    #[inline]
    #[must_use]
    pub(crate) fn estimated_bytes(avg_nodes: usize) -> usize {
        let est_stack_slots = avg_nodes.max(1).div_ceil(2).clamp(2, 16);
        let tile_stack_bytes = est_stack_slots.saturating_mul(std::mem::size_of::<AlignedTile>());
        let ops_bytes = avg_nodes.saturating_mul(std::mem::size_of::<RpnOp>());
        tile_stack_bytes.saturating_add(ops_bytes)
    }

    #[inline]
    pub(crate) fn ensure_tile_stack_pub(&mut self, slots: usize) {
        self.ensure_stack(slots);
    }
}

/// Exact structural wrapper around [`ExprNode`] implementing [`Eq`] and [`Hash`].
///
/// Constant leaves are compared and hashed by raw IEEE-754 `f64::to_bits()`, preserving exact
/// bit identity (including `-0.0` vs `+0.0` and equal `NaN` bit patterns) while avoiding
/// recursive stack overflow on arbitrarily deep trees.
#[derive(Debug, Clone)]
#[repr(transparent)]
pub(crate) struct ExprKey(
    /// Underlying expression tree compared and hashed structurally by bit pattern.
    pub(crate) ExprNode,
);

impl ExprKey {
    /// Reinterprets a borrowed [`ExprNode`] as an [`ExprKey`] without cloning.
    #[inline]
    #[must_use]
    pub(crate) fn from_ref(node: &ExprNode) -> &Self {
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
    pub(crate) fn eval_into(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
        out: &mut Vec<f64>,
    ) -> Result<()> {
        let n = x.n_rows();
        match compile_single(self, x.n_cols(), scratch)? {
            CompiledSlice::Const(c) => {
                out.clear();
                out.resize(n, c);
            }
            CompiledSlice::Col(col) => {
                out.clear();
                out.extend_from_slice(x.col(col as usize));
            }
            CompiledSlice::Fast(op) => {
                out.clear();
                dispatch_avx2!(
                    eval_fast_extend_range_avx2(op, x, 0, n, out),
                    eval_fast_extend_range(op, x, 0, n, out)
                );
            }
            CompiledSlice::Ops {
                start,
                end,
                max_stack,
            } => {
                scratch.ensure_stack(max_stack);
                let (ops, stack) = scratch.ops_and_stack();
                eval_program_into_dispatch(&ops[start..end], x, n, stack, out);
            }
        }
        Ok(())
    }

    /// Evaluates the expression tree over `x`, recycling intermediate workspace through
    /// `scratch` and returning an owned result vector.
    pub(crate) fn eval_with_scratch(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
    ) -> Result<Vec<f64>> {
        let mut out = Vec::new();
        self.eval_into(x, scratch, &mut out)?;
        Ok(out)
    }

    /// Evaluates the tree into `out` AND accumulates `metric` against `y_true` in a single
    /// L1-tiled pass (used by SLIM/GSGP Gen-0 initialization to avoid a second DRAM read).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_into_and_score(
        &self,
        x: &Matrix,
        y_true: &[f64],
        metric: &PreparedMetric<'_>,
        clamp_score: bool,
        scratch: &mut EvalScratch,
        out: &mut Vec<f64>,
        clamp_buf: &mut Vec<f64>,
    ) -> Result<f64> {
        let n = x.n_rows();
        if y_true.len() != n {
            return Err(SlimError::ShapeMismatch {
                expected: format!("y length {n} matching x rows"),
                actual: format!("y length {}", y_true.len()),
            });
        }
        if !metric.supports_tiled_eval() {
            self.eval_into(x, scratch, out)?;
            return if clamp_score {
                clamp_buf.clear();
                clamp_buf.extend(out.iter().map(|&v| v.clamp(CLAMP_MIN, CLAMP_MAX)));
                Ok(metric.evaluate(y_true, clamp_buf))
            } else {
                Ok(metric.evaluate(y_true, out))
            };
        }

        scratch.clear_ops();
        let compiled = scratch.compile_append(self, x.n_cols(), false)?;
        scratch.ensure_stack(compiled.stack_slots());
        out.clear();
        out.reserve(n);

        let mut acc = TiledFitnessAcc::new(metric);
        let (ops, stack) = scratch.ops_and_stack();
        dispatch_avx2!(
            if clamp_score {
                eval_slice_into_and_score_avx2::<true>(
                    compiled, ops, x, y_true, &mut acc, stack, out,
                );
            } else {
                eval_slice_into_and_score_avx2::<false>(
                    compiled, ops, x, y_true, &mut acc, stack, out,
                );
            },
            {
                let mut start = 0;
                while start < n {
                    let len = (n - start).min(TILE);
                    let end = start + len;
                    let tile = eval_compiled_slice_readonly(compiled, ops, x, start, len, stack);
                    out.extend_from_slice(tile);
                    if clamp_score {
                        acc.push_clamped_tile(&y_true[start..end], tile);
                    } else {
                        acc.push_tile(&y_true[start..end], tile);
                    }
                    start = end;
                }
            }
        );

        if let Some(score) = acc.finish(n) {
            return Ok(score);
        }
        if clamp_score {
            clamp_buf.clear();
            clamp_buf.extend(out.iter().map(|&v| v.clamp(CLAMP_MIN, CLAMP_MAX)));
            Ok(metric.evaluate(y_true, clamp_buf))
        } else {
            Ok(metric.evaluate(y_true, out))
        }
    }

    /// Evaluates the tree using `scratch`, applies the logistic sigmoid elementwise per L1
    /// tile, and writes the result directly into `out`.
    pub(crate) fn eval_logistic_into(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
        out: &mut Vec<f64>,
    ) -> Result<()> {
        let n = x.n_rows();
        match compile_single(self, x.n_cols(), scratch)? {
            CompiledSlice::Const(c) => {
                out.clear();
                out.resize(n, kernel_sigmoid(c));
            }
            CompiledSlice::Col(col) => {
                out.clear();
                out.extend_from_slice(x.col(col as usize));
                sigmoid_slice_in_place(out);
            }
            CompiledSlice::Fast(op) => {
                dispatch_avx2!(eval_fast_logistic_into_avx2(op, x, n, out), {
                    out.clear();
                    out.reserve(n);
                    let mut start = 0;
                    while start < n {
                        let len = (n - start).min(TILE);
                        let end = start + len;
                        let base = out.len();
                        eval_fast_extend_range(op, x, start, end, out);
                        sigmoid_slice_in_place(&mut out[base..base + len]);
                        start = end;
                    }
                });
            }
            CompiledSlice::Ops {
                start,
                end,
                max_stack,
            } => {
                scratch.ensure_stack(max_stack);
                let (ops, stack) = scratch.ops_and_stack();
                let slice_ops = &ops[start..end];
                dispatch_avx2!(
                    eval_program_logistic_into_avx2(slice_ops, x, n, stack, out),
                    {
                        out.clear();
                        out.reserve(n);
                        let mut s = 0;
                        while s < n {
                            let len = (n - s).min(TILE);
                            eval_tile(slice_ops, x, s, len, stack);
                            let tile = &mut stack[0].0[..len];
                            sigmoid_slice_in_place(tile);
                            out.extend_from_slice(tile);
                            s += len;
                        }
                    }
                );
            }
        }
        Ok(())
    }

    /// Evaluates the tree using `scratch` and applies the logistic sigmoid elementwise.
    #[cfg(test)]
    pub(crate) fn eval_logistic_with_scratch(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
    ) -> Result<Vec<f64>> {
        let mut out = Vec::new();
        self.eval_logistic_into(x, scratch, &mut out)?;
        Ok(out)
    }

    /// Evaluates the tree and applies the logistic sigmoid elementwise.
    #[cfg(test)]
    pub(crate) fn eval_logistic(&self, x: &Matrix) -> Result<Vec<f64>> {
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

        match compile_single(self, x.n_cols(), scratch)? {
            CompiledSlice::Col(col) => Ok(metric.evaluate(y_true, x.col(col as usize))),
            CompiledSlice::Const(c) => Ok(eval_const_prepared_fitness(
                c, y_true, metric, scratch, pred_buf,
            )),
            CompiledSlice::Fast(op) => {
                scratch.ensure_stack(1);
                let mut acc = TiledFitnessAcc::new(metric);
                dispatch_avx2!(
                    eval_fast_prepared_fitness_avx2(
                        op,
                        x,
                        y_true,
                        &mut acc,
                        &mut scratch.stack[0].0
                    ),
                    {
                        let mut start = 0;
                        while start < n {
                            let len = (n - start).min(TILE);
                            let end = start + len;
                            let dst = &mut scratch.stack[0].0[..len];
                            eval_fast_op_into_tile(op, x, start, end, dst);
                            acc.push_tile(&y_true[start..end], dst);
                            start = end;
                        }
                    }
                );
                if let Some(score) = acc.finish(n) {
                    return Ok(score);
                }
                pred_buf.clear();
                dispatch_avx2!(
                    eval_fast_extend_range_avx2(op, x, 0, n, pred_buf),
                    eval_fast_extend_range(op, x, 0, n, pred_buf)
                );
                Ok(metric.evaluate(y_true, pred_buf))
            }
            CompiledSlice::Ops {
                start,
                end,
                max_stack,
            } => {
                scratch.ensure_stack(max_stack);
                let mut acc = TiledFitnessAcc::new(metric);
                let (ops, stack) = scratch.ops_and_stack();
                let slice_ops = &ops[start..end];
                dispatch_avx2!(
                    eval_program_prepared_fitness_avx2(slice_ops, x, y_true, &mut acc, stack),
                    {
                        let mut s = 0;
                        while s < n {
                            let len = (n - s).min(TILE);
                            eval_tile(slice_ops, x, s, len, stack);
                            acc.push_tile(&y_true[s..s + len], &stack[0].0[..len]);
                            s += len;
                        }
                    }
                );
                if let Some(score) = acc.finish(n) {
                    return Ok(score);
                }
                // Overflow fallback: materialize already-compiled program for scaled evaluation.
                eval_program_into_dispatch(slice_ops, x, n, stack, pred_buf);
                Ok(metric.evaluate(y_true, pred_buf))
            }
        }
    }

    /// Formats the tree as nested tuples, e.g. `('add', 'x0', 'constant_2')`.
    #[must_use]
    pub(crate) fn format_tuple(&self) -> String {
        self.to_string()
    }

    /// Formats the tree with indentation matching `GP.Tree.get_tree_representation(indent)`.
    #[must_use]
    pub(crate) fn format_indented(&self, indent: &str) -> String {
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
fn validate_terminal(idx: usize, n_cols: usize) -> Result<u32> {
    if idx >= n_cols {
        return Err(SlimError::InvalidInput(format!(
            "terminal index x{idx} out of bounds for matrix with {n_cols} columns"
        )));
    }
    u32::try_from(idx)
        .map_err(|_| SlimError::InvalidInput(format!("terminal index x{idx} exceeds u32::MAX")))
}

#[inline]
fn try_fast_eval(
    node: &ExprNode,
    n_cols: usize,
    logistic_const: bool,
) -> Result<Option<CompiledSlice>> {
    match node {
        ExprNode::Constant(c) => Ok(Some(CompiledSlice::Const(f64::finalize_const(
            *c,
            logistic_const,
        )))),
        ExprNode::Terminal(idx) => {
            let c = validate_terminal(*idx, n_cols)?;
            Ok(Some(CompiledSlice::Col(c)))
        }
        ExprNode::Binary { op, left, right } => match (left.as_ref(), right.as_ref()) {
            (ExprNode::Constant(a), ExprNode::Constant(b)) => Ok(Some(CompiledSlice::Const(
                f64::finalize_const(apply_op_scalar_clamped(*op, *a, *b), logistic_const),
            ))),
            (ExprNode::Terminal(idx), ExprNode::Constant(b)) => {
                let c = validate_terminal(*idx, n_cols)?;
                if *op == FunctionOp::Divide {
                    if !is_safe_divisor(*b) {
                        return Ok(Some(CompiledSlice::Const(f64::finalize_const(
                            1.0,
                            logistic_const,
                        ))));
                    }
                    if let Some(recip) = try_pow2_recip(*b) {
                        return Ok(Some(CompiledSlice::Fast(RpnOp::ColConst(
                            FunctionOp::Multiply,
                            c,
                            recip,
                        ))));
                    }
                }
                Ok(Some(CompiledSlice::Fast(RpnOp::ColConst(*op, c, *b))))
            }
            (ExprNode::Constant(a), ExprNode::Terminal(idx)) => {
                let c = validate_terminal(*idx, n_cols)?;
                Ok(Some(CompiledSlice::Fast(RpnOp::ConstCol(*op, *a, c))))
            }
            (ExprNode::Terminal(i1), ExprNode::Terminal(i2)) => {
                let c1 = validate_terminal(*i1, n_cols)?;
                let c2 = validate_terminal(*i2, n_cols)?;
                Ok(Some(CompiledSlice::Fast(RpnOp::ColCol(*op, c1, c2))))
            }
            _ => Ok(None),
        },
    }
}

#[inline]
fn compile_single(
    root: &ExprNode,
    n_cols: usize,
    scratch: &mut EvalScratch,
) -> Result<CompiledSlice> {
    if let Some(fast) = try_fast_eval(root, n_cols, false)? {
        return Ok(fast);
    }
    scratch.clear_ops();
    scratch.compile_append_general(root, n_cols, false)
}

#[inline]
fn eval_fast_extend_range(op: RpnOp, x: &Matrix, start: usize, end: usize, out: &mut Vec<f64>) {
    match op {
        RpnOp::ColCol(fop, c1, c2) => {
            extend_slice_slice(
                fop,
                &x.col(c1 as usize)[start..end],
                &x.col(c2 as usize)[start..end],
                out,
            );
        }
        RpnOp::ColConst(fop, c, val) => {
            extend_slice_scalar(fop, &x.col(c as usize)[start..end], val, out);
        }
        RpnOp::ConstCol(fop, val, c) => {
            extend_scalar_slice(fop, val, &x.col(c as usize)[start..end], out);
        }
        _ => unreachable!("Fast slice only holds binary leaf ops"),
    }
}

#[inline(always)]
fn eval_fast_op_into_tile(op: RpnOp, x: &Matrix, start: usize, end: usize, dst: &mut [f64]) {
    match op {
        RpnOp::ColCol(fop, c1, c2) => {
            apply_slice_slice_into_inline(
                fop,
                &x.col(c1 as usize)[start..end],
                &x.col(c2 as usize)[start..end],
                dst,
            );
        }
        RpnOp::ColConst(fop, c, val) => {
            apply_slice_scalar_into_inline(fop, &x.col(c as usize)[start..end], val, dst);
        }
        RpnOp::ConstCol(fop, val, c) => {
            apply_scalar_slice_into_inline(fop, val, &x.col(c as usize)[start..end], dst);
        }
        _ => unreachable!("Fast slice only holds binary leaf ops"),
    }
}

fn eval_program_into_dispatch(
    ops: &[RpnOp],
    x: &Matrix,
    n: usize,
    tile_stack: &mut [AlignedTile],
    out: &mut Vec<f64>,
) {
    dispatch_avx2!(eval_program_into_avx2(ops, x, n, tile_stack, out), {
        out.clear();
        out.reserve(n);
        let mut start = 0;
        while start < n {
            let len = (n - start).min(TILE);
            eval_tile(ops, x, start, len, tile_stack);
            out.extend_from_slice(&tile_stack[0].0[..len]);
            start += len;
        }
    });
}

fn eval_const_prepared_fitness(
    c: f64,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    scratch: &mut EvalScratch,
    pred_buf: &mut Vec<f64>,
) -> f64 {
    let n = y_true.len();
    scratch.ensure_stack(1);
    let fill_len = n.min(TILE);
    scratch.stack[0].0[..fill_len].fill(c);
    let const_tile = &scratch.stack[0].0[..fill_len];

    let mut acc = TiledFitnessAcc::new(metric);
    dispatch_avx2!(eval_const_tile_acc_avx2(y_true, const_tile, &mut acc), {
        let mut start = 0;
        while start < n {
            let len = (n - start).min(TILE);
            acc.push_tile(&y_true[start..start + len], &const_tile[..len]);
            start += len;
        }
    });
    if let Some(score) = acc.finish(n) {
        return score;
    }
    pred_buf.clear();
    pred_buf.resize(n, c);
    metric.evaluate(y_true, pred_buf)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_const_tile_acc_avx2(y_true: &[f64], const_tile: &[f64], acc: &mut TiledFitnessAcc) {
    let n = y_true.len();
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        acc.push_tile_avx2::<false>(&y_true[start..start + len], &const_tile[..len]);
        start += len;
    }
}

fn compile_node_bounded<T: EvalScalar>(
    node: &ExprNode,
    n_cols: usize,
    depth: usize,
    ops: &mut Vec<RpnOp<T>>,
    compile_vals: &mut Vec<CompileVal<T>>,
) -> Result<CompileVal<T>> {
    match node {
        ExprNode::Constant(c) => Ok(CompileVal::Const(T::from_const_f64(*c))),
        ExprNode::Terminal(idx) => {
            let c = validate_terminal(*idx, n_cols)?;
            Ok(CompileVal::Col(c))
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
fn compile_node_iterative<T: EvalScalar>(
    root: &ExprNode,
    n_cols: usize,
    ops: &mut Vec<RpnOp<T>>,
    compile_vals: &mut Vec<CompileVal<T>>,
) -> Result<CompileVal<T>> {
    compile_vals.clear();
    let mut steps = Vec::with_capacity(64);
    steps.push(CompileStep::Visit(root));

    while let Some(step) = steps.pop() {
        match step {
            CompileStep::Visit(node) => match node {
                ExprNode::Constant(c) => {
                    compile_vals.push(CompileVal::Const(T::from_const_f64(*c)))
                }
                ExprNode::Terminal(idx) => {
                    let c = validate_terminal(*idx, n_cols)?;
                    compile_vals.push(CompileVal::Col(c));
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

fn combine_compiled<T: EvalScalar>(
    op: FunctionOp,
    lhs: CompileVal<T>,
    rhs: CompileVal<T>,
    ops: &mut Vec<RpnOp<T>>,
) -> CompileVal<T> {
    match (lhs, rhs) {
        (CompileVal::Const(a), CompileVal::Const(b)) => {
            CompileVal::Const(T::combine_const_const(op, a, b))
        }
        (CompileVal::Col(c), CompileVal::Const(b)) => T::combine_col_const(op, c, b, ops),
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
            T::combine_stack_const(op, ops_start, b, ops)
        }
        (CompileVal::Const(a), CompileVal::Stack { ops_start }) => {
            T::combine_const_stack(op, a, ops_start, ops)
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

fn compute_max_stack<T>(ops: &[RpnOp<T>]) -> usize {
    let mut depth = 0usize;
    let mut max_stack = 0usize;
    for inst in ops {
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

fn eval_tile(ops: &[RpnOp], x: &Matrix, start: usize, len: usize, tile_stack: &mut [AlignedTile]) {
    debug_assert!(len <= TILE);
    let end = start + len;
    let mut sp = 0usize;

    for &inst in ops {
        match inst {
            RpnOp::ColCol(..) | RpnOp::ColConst(..) | RpnOp::ConstCol(..) => {
                eval_fast_op_into_tile(inst, x, start, end, &mut tile_stack[sp].0[..len]);
                sp += 1;
            }
            RpnOp::BinColR(op, c) => {
                let b = &x.col(c as usize)[start..end];
                apply_lhs_mut_rhs_slice_inline(op, &mut tile_stack[sp - 1].0[..len], b);
            }
            RpnOp::BinColL(op, c) => {
                let a = &x.col(c as usize)[start..end];
                apply_lhs_slice_rhs_mut_inline(op, a, &mut tile_stack[sp - 1].0[..len]);
            }
            RpnOp::BinConstR(op, val) => {
                apply_vec_scalar_mut_inline(op, &mut tile_stack[sp - 1].0[..len], val);
            }
            RpnOp::BinConstL(op, val) => {
                apply_scalar_vec_mut_inline(op, val, &mut tile_stack[sp - 1].0[..len]);
            }
            RpnOp::Bin(op) => {
                sp -= 1;
                let (below, top_and_rest) = tile_stack.split_at_mut(sp);
                let lhs = &mut below[sp - 1].0[..len];
                let rhs = &top_and_rest[0].0[..len];
                apply_lhs_mut_rhs_slice_inline(op, lhs, rhs);
            }
        }
    }
    debug_assert_eq!(sp, 1);
}

/// Evaluates `slice` into `tile_stack[0].0[..len]` (scalar path), ready for in-place transforms.
#[inline]
pub(crate) fn eval_compiled_slice_into_tile<'a>(
    slice: CompiledSlice,
    ops: &[RpnOp],
    x: &Matrix,
    start: usize,
    len: usize,
    tile_stack: &'a mut [AlignedTile],
) -> &'a mut [f64] {
    let end = start + len;
    match slice {
        CompiledSlice::Const(c) => tile_stack[0].0[..len].fill(c),
        CompiledSlice::Col(c) => {
            tile_stack[0].0[..len].copy_from_slice(&x.col(c as usize)[start..end])
        }
        CompiledSlice::Fast(op) => {
            eval_fast_op_into_tile(op, x, start, end, &mut tile_stack[0].0[..len])
        }
        CompiledSlice::Ops {
            start: os, end: oe, ..
        } => {
            eval_tile(&ops[os..oe], x, start, len, tile_stack);
        }
    }
    &mut tile_stack[0].0[..len]
}

/// Evaluates `slice` and returns a read-only slice (zero-copy when `CompiledSlice::Col`).
#[inline]
pub(crate) fn eval_compiled_slice_readonly<'a>(
    slice: CompiledSlice,
    ops: &[RpnOp],
    x: &'a Matrix,
    start: usize,
    len: usize,
    tile_stack: &'a mut [AlignedTile],
) -> &'a [f64] {
    if let CompiledSlice::Col(c) = slice {
        return &x.col(c as usize)[start..start + len];
    }
    eval_compiled_slice_into_tile(slice, ops, x, start, len, tile_stack)
}

#[cfg(target_arch = "x86_64")]
macro_rules! avx2_protected_div_2x {
    ($b:expr, $dst:expr, $len:expr, |$i:ident| ($a0:expr, $a1:expr, $a_s:expr)) => {{
        use crate::functions::clamp_vec_avx2;
        use std::arch::x86_64::{
            _mm256_andnot_pd, _mm256_blendv_pd, _mm256_cmp_pd, _mm256_div_pd, _mm256_loadu_pd,
            _mm256_set1_pd, _mm256_storeu_pd, _CMP_GT_OQ,
        };
        let sign_mask = _mm256_set1_pd(-0.0_f64);
        let thresh = _mm256_set1_pd(crate::functions::PROTECTED_DIV_THRESHOLD);
        let one = _mm256_set1_pd(1.0);
        let lo = _mm256_set1_pd(CLAMP_MIN);
        let hi = _mm256_set1_pd(CLAMP_MAX);
        let mut $i = 0usize;
        while $i + 8 <= $len {
            let b0 = _mm256_loadu_pd($b.add($i));
            let b1 = _mm256_loadu_pd($b.add($i + 4));
            let ok0 = _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_andnot_pd(sign_mask, b0), thresh);
            let ok1 = _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_andnot_pd(sign_mask, b1), thresh);
            let q0 = _mm256_div_pd(
                _mm256_blendv_pd(one, $a0, ok0),
                _mm256_blendv_pd(one, b0, ok0),
            );
            let q1 = _mm256_div_pd(
                _mm256_blendv_pd(one, $a1, ok1),
                _mm256_blendv_pd(one, b1, ok1),
            );
            _mm256_storeu_pd($dst.add($i), clamp_vec_avx2(q0, lo, hi));
            _mm256_storeu_pd($dst.add($i + 4), clamp_vec_avx2(q1, lo, hi));
            $i += 8;
        }
        while $i + 4 <= $len {
            let b0 = _mm256_loadu_pd($b.add($i));
            let ok0 = _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_andnot_pd(sign_mask, b0), thresh);
            let q0 = _mm256_div_pd(
                _mm256_blendv_pd(one, $a0, ok0),
                _mm256_blendv_pd(one, b0, ok0),
            );
            _mm256_storeu_pd($dst.add($i), clamp_vec_avx2(q0, lo, hi));
            $i += 4;
        }
        while $i < $len {
            $dst.add($i).write(clamp_div($a_s, *$b.add($i)));
            $i += 1;
        }
    }};
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn div_slice_2x_avx2(a: *const f64, b: *const f64, dst: *mut f64, len: usize) {
    avx2_protected_div_2x!(b, dst, len, |i| (
        _mm256_loadu_pd(a.add(i)),
        _mm256_loadu_pd(a.add(i + 4)),
        *a.add(i)
    ));
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn div_scalar_slice_2x_avx2(a_val: f64, b: *const f64, dst: *mut f64, len: usize) {
    use std::arch::x86_64::_mm256_set1_pd;
    let va = _mm256_set1_pd(a_val);
    avx2_protected_div_2x!(b, dst, len, |i| (va, va, a_val));
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn div_slice_valid_scalar_2x_avx2(a: *const f64, b_val: f64, dst: *mut f64, len: usize) {
    use crate::functions::clamp_vec_avx2;
    use std::arch::x86_64::{_mm256_div_pd, _mm256_loadu_pd, _mm256_set1_pd, _mm256_storeu_pd};
    debug_assert!(is_safe_divisor(b_val));
    let vb = _mm256_set1_pd(b_val);
    let lo = _mm256_set1_pd(CLAMP_MIN);
    let hi = _mm256_set1_pd(CLAMP_MAX);
    let mut i = 0usize;
    while i + 8 <= len {
        let q0 = _mm256_div_pd(_mm256_loadu_pd(a.add(i)), vb);
        let q1 = _mm256_div_pd(_mm256_loadu_pd(a.add(i + 4)), vb);
        _mm256_storeu_pd(dst.add(i), clamp_vec_avx2(q0, lo, hi));
        _mm256_storeu_pd(dst.add(i + 4), clamp_vec_avx2(q1, lo, hi));
        i += 8;
    }
    while i + 4 <= len {
        let q0 = _mm256_div_pd(_mm256_loadu_pd(a.add(i)), vb);
        _mm256_storeu_pd(dst.add(i), clamp_vec_avx2(q0, lo, hi));
        i += 4;
    }
    while i < len {
        dst.add(i).write(clamp_div_valid_rhs(*a.add(i), b_val));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! match_leaf_ops_avx2 {
    ($inst:expr, $x:expr, $start:expr, $end:expr, $len:expr, $dst:expr $(, after: $after_leaf:expr)?; $($rest:tt)*) => {
        match $inst {
            RpnOp::ColCol(FunctionOp::Divide, c1, c2) => {
                let dst: &mut [f64] = $dst;
                div_slice_2x_avx2(
                    $x.col(c1 as usize)[$start..$end].as_ptr(),
                    $x.col(c2 as usize)[$start..$end].as_ptr(),
                    dst.as_mut_ptr(),
                    $len,
                );
                $($after_leaf;)?
            }
            RpnOp::ColConst(FunctionOp::Divide, c, val) => {
                let dst: &mut [f64] = $dst;
                div_slice_valid_scalar_2x_avx2(
                    $x.col(c as usize)[$start..$end].as_ptr(),
                    val,
                    dst.as_mut_ptr(),
                    $len,
                );
                $($after_leaf;)?
            }
            RpnOp::ConstCol(FunctionOp::Divide, val, c) => {
                let dst: &mut [f64] = $dst;
                div_scalar_slice_2x_avx2(
                    val,
                    $x.col(c as usize)[$start..$end].as_ptr(),
                    dst.as_mut_ptr(),
                    $len,
                );
                $($after_leaf;)?
            }
            RpnOp::ColCol(fop, c1, c2) => {
                apply_slice_slice_into_inline(
                    fop,
                    &$x.col(c1 as usize)[$start..$end],
                    &$x.col(c2 as usize)[$start..$end],
                    $dst,
                );
                $($after_leaf;)?
            }
            RpnOp::ColConst(fop, c, val) => {
                apply_slice_scalar_into_inline(
                    fop,
                    &$x.col(c as usize)[$start..$end],
                    val,
                    $dst,
                );
                $($after_leaf;)?
            }
            RpnOp::ConstCol(fop, val, c) => {
                apply_scalar_slice_into_inline(
                    fop,
                    val,
                    &$x.col(c as usize)[$start..$end],
                    $dst,
                );
                $($after_leaf;)?
            }
            $($rest)*
        }
    };
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_fast_op_into_tile_avx2(
    op: RpnOp,
    x: &Matrix,
    start: usize,
    end: usize,
    dst: &mut [f64],
) {
    let len = end - start;
    assert_eq!(dst.len(), len);
    match_leaf_ops_avx2!(op, x, start, end, len, dst;
        _ => unreachable!("Fast slice only holds binary leaf ops"),
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_fast_extend_range_avx2(
    op: RpnOp,
    x: &Matrix,
    start: usize,
    end: usize,
    out: &mut Vec<f64>,
) {
    let len = end - start;
    out.reserve(len);
    let base = out.len();
    let dst_ptr = out.as_mut_ptr().add(base);
    match op {
        RpnOp::ColCol(FunctionOp::Divide, c1, c2) => {
            div_slice_2x_avx2(
                x.col(c1 as usize)[start..end].as_ptr(),
                x.col(c2 as usize)[start..end].as_ptr(),
                dst_ptr,
                len,
            );
        }
        RpnOp::ColConst(FunctionOp::Divide, c, val) => {
            div_slice_valid_scalar_2x_avx2(
                x.col(c as usize)[start..end].as_ptr(),
                val,
                dst_ptr,
                len,
            );
        }
        RpnOp::ConstCol(FunctionOp::Divide, val, c) => {
            div_scalar_slice_2x_avx2(val, x.col(c as usize)[start..end].as_ptr(), dst_ptr, len);
        }
        RpnOp::ColCol(fop, c1, c2) => {
            write_slice_slice_inline(
                fop,
                &x.col(c1 as usize)[start..end],
                &x.col(c2 as usize)[start..end],
                dst_ptr,
                len,
            );
        }
        RpnOp::ColConst(fop, c, val) => {
            write_slice_scalar_inline(fop, &x.col(c as usize)[start..end], val, dst_ptr, len);
        }
        RpnOp::ConstCol(fop, val, c) => {
            write_scalar_slice_inline(fop, val, &x.col(c as usize)[start..end], dst_ptr, len);
        }
        _ => unreachable!("Fast slice only holds binary leaf ops"),
    }
    out.set_len(base + len);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_fast_logistic_into_avx2(op: RpnOp, x: &Matrix, n: usize, out: &mut Vec<f64>) {
    use crate::functions::sigmoid_slice_avx2_fma;
    out.clear();
    out.reserve(n);
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        let end = start + len;
        let base = out.len();
        eval_fast_extend_range_avx2(op, x, start, end, out);
        sigmoid_slice_avx2_fma(&mut out[base..base + len]);
        start = end;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_fast_prepared_fitness_avx2(
    op: RpnOp,
    x: &Matrix,
    y_true: &[f64],
    acc: &mut TiledFitnessAcc,
    tile: &mut [f64; TILE],
) {
    let n = x.n_rows();
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        let end = start + len;
        let dst = &mut tile[..len];
        eval_fast_op_into_tile_avx2(op, x, start, end, dst);
        acc.push_tile_avx2::<false>(&y_true[start..end], dst);
        start = end;
    }
}

/// Evaluates one `len <= TILE` tile inside an already-dispatched AVX2+FMA region.
///
/// # Safety
///
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_tile_avx2(
    ops: &[RpnOp],
    x: &Matrix,
    start: usize,
    len: usize,
    tile_stack: &mut [AlignedTile],
) {
    assert!(len <= TILE);
    let end = start + len;
    let mut sp = 0usize;

    for &inst in ops {
        match_leaf_ops_avx2!(inst, x, start, end, len, &mut tile_stack[sp].0[..len], after: sp += 1;
            RpnOp::BinColR(FunctionOp::Divide, c) => {
                let dst_ptr = tile_stack[sp - 1].0.as_mut_ptr();
                div_slice_2x_avx2(
                    dst_ptr,
                    x.col(c as usize)[start..end].as_ptr(),
                    dst_ptr,
                    len,
                );
            }
            RpnOp::BinColR(op, c) => {
                let b = &x.col(c as usize)[start..end];
                apply_lhs_mut_rhs_slice_inline(op, &mut tile_stack[sp - 1].0[..len], b);
            }
            RpnOp::BinColL(FunctionOp::Divide, c) => {
                let dst_ptr = tile_stack[sp - 1].0.as_mut_ptr();
                div_slice_2x_avx2(
                    x.col(c as usize)[start..end].as_ptr(),
                    dst_ptr,
                    dst_ptr,
                    len,
                );
            }
            RpnOp::BinColL(op, c) => {
                let a = &x.col(c as usize)[start..end];
                apply_lhs_slice_rhs_mut_inline(op, a, &mut tile_stack[sp - 1].0[..len]);
            }
            RpnOp::BinConstR(FunctionOp::Divide, val) => {
                let dst_ptr = tile_stack[sp - 1].0.as_mut_ptr();
                div_slice_valid_scalar_2x_avx2(dst_ptr, val, dst_ptr, len);
            }
            RpnOp::BinConstR(op, val) => {
                apply_vec_scalar_mut_inline(op, &mut tile_stack[sp - 1].0[..len], val);
            }
            RpnOp::BinConstL(FunctionOp::Divide, val) => {
                let dst_ptr = tile_stack[sp - 1].0.as_mut_ptr();
                div_scalar_slice_2x_avx2(val, dst_ptr, dst_ptr, len);
            }
            RpnOp::BinConstL(op, val) => {
                apply_scalar_vec_mut_inline(op, val, &mut tile_stack[sp - 1].0[..len]);
            }
            RpnOp::Bin(FunctionOp::Divide) => {
                sp -= 1;
                let (below, top_and_rest) = tile_stack.split_at_mut(sp);
                let lhs_ptr = below[sp - 1].0.as_mut_ptr();
                let rhs_ptr = top_and_rest[0].0.as_ptr();
                div_slice_2x_avx2(lhs_ptr, rhs_ptr, lhs_ptr, len);
            }
            RpnOp::Bin(op) => {
                sp -= 1;
                let (below, top_and_rest) = tile_stack.split_at_mut(sp);
                let lhs = &mut below[sp - 1].0[..len];
                let rhs = &top_and_rest[0].0[..len];
                apply_lhs_mut_rhs_slice_inline(op, lhs, rhs);
            }
        );
    }
    debug_assert_eq!(sp, 1);
}

/// Evaluates `slice` into `tile_stack[0].0[..len]` inside an already-dispatched AVX2+FMA region.
///
/// # Safety
///
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn eval_compiled_slice_into_tile_avx2<'a>(
    slice: CompiledSlice,
    ops: &[RpnOp],
    x: &Matrix,
    start: usize,
    len: usize,
    tile_stack: &'a mut [AlignedTile],
) -> &'a mut [f64] {
    let end = start + len;
    match slice {
        CompiledSlice::Const(c) => tile_stack[0].0[..len].fill(c),
        CompiledSlice::Col(c) => {
            tile_stack[0].0[..len].copy_from_slice(&x.col(c as usize)[start..end])
        }
        CompiledSlice::Fast(op) => {
            eval_fast_op_into_tile_avx2(op, x, start, end, &mut tile_stack[0].0[..len]);
        }
        CompiledSlice::Ops {
            start: os, end: oe, ..
        } => {
            eval_tile_avx2(&ops[os..oe], x, start, len, tile_stack);
        }
    }
    &mut tile_stack[0].0[..len]
}

/// Evaluates `slice` inside an AVX2+FMA region and returns a read-only slice (zero-copy for `Col`).
///
/// # Safety
///
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn eval_compiled_slice_readonly_avx2<'a>(
    slice: CompiledSlice,
    ops: &[RpnOp],
    x: &'a Matrix,
    start: usize,
    len: usize,
    tile_stack: &'a mut [AlignedTile],
) -> &'a [f64] {
    if let CompiledSlice::Col(c) = slice {
        return &x.col(c as usize)[start..start + len];
    }
    eval_compiled_slice_into_tile_avx2(slice, ops, x, start, len, tile_stack)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_program_into_avx2(
    ops: &[RpnOp],
    x: &Matrix,
    n: usize,
    tile_stack: &mut [AlignedTile],
    out: &mut Vec<f64>,
) {
    out.clear();
    out.reserve(n);
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        eval_tile_avx2(ops, x, start, len, tile_stack);
        out.extend_from_slice(&tile_stack[0].0[..len]);
        start += len;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_program_logistic_into_avx2(
    ops: &[RpnOp],
    x: &Matrix,
    n: usize,
    tile_stack: &mut [AlignedTile],
    out: &mut Vec<f64>,
) {
    use crate::functions::sigmoid_slice_avx2_fma;
    out.clear();
    out.reserve(n);
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        eval_tile_avx2(ops, x, start, len, tile_stack);
        let tile = &mut tile_stack[0].0[..len];
        sigmoid_slice_avx2_fma(tile);
        out.extend_from_slice(tile);
        start += len;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_program_prepared_fitness_avx2(
    ops: &[RpnOp],
    x: &Matrix,
    y_true: &[f64],
    acc: &mut TiledFitnessAcc,
    tile_stack: &mut [AlignedTile],
) {
    let n = x.n_rows();
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        eval_tile_avx2(ops, x, start, len, tile_stack);
        acc.push_tile_avx2::<false>(&y_true[start..start + len], &tile_stack[0].0[..len]);
        start += len;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_slice_into_and_score_avx2<const CLAMP: bool>(
    slice: CompiledSlice,
    ops: &[RpnOp],
    x: &Matrix,
    y_true: &[f64],
    acc: &mut TiledFitnessAcc,
    tile_stack: &mut [AlignedTile],
    out: &mut Vec<f64>,
) {
    let n = x.n_rows();
    let mut start = 0;
    while start < n {
        let len = (n - start).min(TILE);
        let end = start + len;
        let tile = eval_compiled_slice_readonly_avx2(slice, ops, x, start, len, tile_stack);
        out.extend_from_slice(tile);
        acc.push_tile_avx2::<CLAMP>(&y_true[start..end], tile);
        start = end;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_batch_prepared_fitness_avx2(
    compiled: &[CompiledSlice],
    ops: &[RpnOp],
    x: &Matrix,
    y_true: &[f64],
    batch_rows: usize,
    accs: &mut [TiledFitnessAcc],
    tile_stack: &mut [AlignedTile],
) {
    let n = x.n_rows();
    let mut block_start = 0usize;
    while block_start < n {
        let block_end = (block_start + batch_rows).min(n);
        for (&slice, acc) in compiled.iter().zip(accs.iter_mut()) {
            let mut tile_start = block_start;
            while tile_start < block_end {
                let len = (block_end - tile_start).min(TILE);
                let pred =
                    eval_compiled_slice_readonly_avx2(slice, ops, x, tile_start, len, tile_stack);
                acc.push_tile_avx2::<false>(&y_true[tile_start..tile_start + len], pred);
                tile_start += len;
            }
        }
        block_start = block_end;
    }
}

/// Evaluates a batch of GP expression trees sharing L1/L2-resident `X` and `y_true` row blocks.
///
/// Bit-exact (`0.0` ULP) to calling [`ExprNode::eval_prepared_fitness`] on each tree independently,
/// while cutting `X`/`y` DRAM/L3 reads by `K`x (up to 32x on sequential runs and 3-7x on parallel).
pub(crate) fn eval_batch_prepared_fitness(
    trees: &[&ExprNode],
    x: &Matrix,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    scratch: &mut EvalScratch,
    pred_buf: &mut Vec<f64>,
) -> Result<Vec<f64>> {
    let n = x.n_rows();
    if y_true.len() != n {
        return Err(SlimError::ShapeMismatch {
            expected: format!("y length {n} matching x rows"),
            actual: format!("y length {}", y_true.len()),
        });
    }
    if trees.is_empty() {
        return Ok(Vec::new());
    }
    if !metric.supports_tiled_eval() || trees.len() == 1 {
        let mut out = Vec::with_capacity(trees.len());
        for &tree in trees {
            out.push(tree.eval_prepared_fitness(x, y_true, metric, scratch, pred_buf)?);
        }
        return Ok(out);
    }

    let n_cols = x.n_cols();
    scratch.clear_ops();
    let mut compiled = Vec::with_capacity(trees.len());
    let mut max_slots = 1usize;
    for &tree in trees {
        let slice = scratch.compile_append(tree, n_cols, false)?;
        max_slots = max_slots.max(slice.stack_slots());
        compiled.push(slice);
    }
    scratch.ensure_stack(max_slots);

    // Adaptive row-block width (always a multiple of TILE = 256):
    // - d <= 16: 256 rows -> <= 34 KiB (L1d resident across all K trees)
    // - 16 < d <= 128: 1024 rows -> <= 1 MiB (L2 resident with long sequential bursts)
    // - d > 128: 256 rows -> keeps even d = 500 (~1 MiB) cleanly inside L2
    let batch_rows = if n_cols <= 16 || n_cols > 128 {
        TILE
    } else {
        4 * TILE
    };

    let mut accs: Vec<TiledFitnessAcc> = (0..trees.len())
        .map(|_| TiledFitnessAcc::new(metric))
        .collect();
    {
        let (ops, tile_stack) = scratch.ops_and_stack();
        dispatch_avx2!(
            eval_batch_prepared_fitness_avx2(
                &compiled, ops, x, y_true, batch_rows, &mut accs, tile_stack,
            ),
            {
                let mut block_start = 0usize;
                while block_start < n {
                    let block_end = (block_start + batch_rows).min(n);
                    for (&slice, acc) in compiled.iter().zip(accs.iter_mut()) {
                        let mut tile_start = block_start;
                        while tile_start < block_end {
                            let len = (block_end - tile_start).min(TILE);
                            let pred = eval_compiled_slice_readonly(
                                slice, ops, x, tile_start, len, tile_stack,
                            );
                            acc.push_tile(&y_true[tile_start..tile_start + len], pred);
                            tile_start += len;
                        }
                    }
                    block_start = block_end;
                }
            }
        );
    }

    let mut scores = Vec::with_capacity(trees.len());
    for (acc, &tree) in accs.into_iter().zip(trees.iter()) {
        match acc.finish(n) {
            Some(score) => scores.push(score),
            None => scores.push(tree.eval_prepared_fitness(x, y_true, metric, scratch, pred_buf)?),
        }
    }
    Ok(scores)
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

macro_rules! dispatch_clamp_2 {
    ($op:expr, $helper:ident, ($($args:expr),*)) => {
        match $op {
            FunctionOp::Add => $helper($($args),*, clamp_add),
            FunctionOp::Subtract => $helper($($args),*, clamp_sub),
            FunctionOp::Multiply => $helper($($args),*, clamp_mul),
            FunctionOp::Divide => $helper($($args),*, clamp_div),
        }
    };
}

macro_rules! dispatch_clamp_rhs {
    ($op:expr, $rhs:expr, $helper:ident, ($($args:expr),*)) => {
        match $op {
            FunctionOp::Add => $helper($($args),*, |a| clamp_add(a, $rhs)),
            FunctionOp::Subtract => $helper($($args),*, |a| clamp_sub(a, $rhs)),
            FunctionOp::Multiply => $helper($($args),*, |a| clamp_mul(a, $rhs)),
            FunctionOp::Divide => $helper($($args),*, |a| clamp_div_valid_rhs(a, $rhs)),
        }
    };
}

macro_rules! dispatch_clamp_lhs {
    ($op:expr, $lhs:expr, $helper:ident, ($($args:expr),*)) => {
        match $op {
            FunctionOp::Add => $helper($($args),*, |b| clamp_add($lhs, b)),
            FunctionOp::Subtract => $helper($($args),*, |b| clamp_sub($lhs, b)),
            FunctionOp::Multiply => $helper($($args),*, |b| clamp_mul($lhs, b)),
            FunctionOp::Divide => $helper($($args),*, |b| clamp_div($lhs, b)),
        }
    };
}

#[inline(always)]
fn apply_lhs_mut_rhs_slice_inline(op: FunctionOp, lhs: &mut [f64], rhs: &[f64]) {
    dispatch_clamp_2!(op, map_lhs_mut_rhs_slice, (lhs, rhs));
}

#[inline(always)]
fn apply_lhs_slice_rhs_mut_inline(op: FunctionOp, lhs: &[f64], rhs: &mut [f64]) {
    dispatch_clamp_2!(op, map_lhs_slice_rhs_mut, (lhs, rhs));
}

#[inline(always)]
fn apply_slice_slice_into_inline(op: FunctionOp, lhs: &[f64], rhs: &[f64], out: &mut [f64]) {
    dispatch_clamp_2!(op, map_slice_slice_into, (lhs, rhs, out));
}

#[inline(always)]
fn apply_vec_scalar_mut_inline(op: FunctionOp, lhs: &mut [f64], rhs: f64) {
    dispatch_clamp_rhs!(op, rhs, map_slice_mut, (lhs));
}

#[inline(always)]
fn apply_scalar_vec_mut_inline(op: FunctionOp, lhs: f64, rhs: &mut [f64]) {
    dispatch_clamp_lhs!(op, lhs, map_slice_mut, (rhs));
}

#[inline(always)]
fn apply_slice_scalar_into_inline(op: FunctionOp, lhs: &[f64], rhs: f64, out: &mut [f64]) {
    dispatch_clamp_rhs!(op, rhs, map_slice_into, (lhs, out));
}

#[inline(always)]
fn apply_scalar_slice_into_inline(op: FunctionOp, lhs: f64, rhs: &[f64], out: &mut [f64]) {
    dispatch_clamp_lhs!(op, lhs, map_slice_into, (rhs, out));
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn write_slice_slice_with(
    lhs: &[f64],
    rhs: &[f64],
    dst: *mut f64,
    len: usize,
    f: impl Fn(f64, f64) -> f64,
) {
    let a = &lhs[..len];
    let b = &rhs[..len];
    for i in 0..len {
        dst.add(i).write(f(a[i], b[i]));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn write_slice_with(src: &[f64], dst: *mut f64, len: usize, f: impl Fn(f64) -> f64) {
    for (i, &v) in src[..len].iter().enumerate() {
        dst.add(i).write(f(v));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn write_slice_slice_inline(
    op: FunctionOp,
    lhs: &[f64],
    rhs: &[f64],
    dst: *mut f64,
    len: usize,
) {
    dispatch_clamp_2!(op, write_slice_slice_with, (lhs, rhs, dst, len));
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn write_slice_scalar_inline(
    op: FunctionOp,
    lhs: &[f64],
    rhs: f64,
    dst: *mut f64,
    len: usize,
) {
    dispatch_clamp_rhs!(op, rhs, write_slice_with, (lhs, dst, len));
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn write_scalar_slice_inline(
    op: FunctionOp,
    lhs: f64,
    rhs: &[f64],
    dst: *mut f64,
    len: usize,
) {
    dispatch_clamp_lhs!(op, lhs, write_slice_with, (rhs, dst, len));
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
    dispatch_clamp_2!(op, extend_slice_slice_with, (lhs, rhs, out));
}

fn extend_slice_scalar(op: FunctionOp, lhs: &[f64], rhs: f64, out: &mut Vec<f64>) {
    dispatch_clamp_rhs!(op, rhs, extend_slice_with, (lhs, out));
}

fn extend_scalar_slice(op: FunctionOp, lhs: f64, rhs: &[f64], out: &mut Vec<f64>) {
    dispatch_clamp_lhs!(op, lhs, extend_slice_with, (rhs, out));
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
        let mut scratch = EvalScratch::new();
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
            fold_scratch
                .compile_append(&const_tree, x.n_cols(), false)
                .unwrap(),
            CompiledSlice::Const(v) if v == CLAMP_MAX
        ));
        assert!(fold_scratch.stack.is_empty());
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
        assert!(!scratch.stack.is_empty());
        let ptr_after_first = out.as_ptr();
        let tile_slots_before = scratch.stack.len();

        for _ in 0..20 {
            tree.eval_into(&x, &mut scratch, &mut out).unwrap();
            assert_eq!(out, first_result);
            assert_eq!(out.as_ptr(), ptr_after_first);
        }
        assert_eq!(scratch.stack.len(), tile_slots_before);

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
