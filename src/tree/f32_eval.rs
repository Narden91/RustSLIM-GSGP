//! Mixed-precision `f32` expression evaluator and `f64`-accumulating tiled fitness kernels.
//!
//! Used exclusively when `Precision::F32` is selected. Evaluates expression trees in 8-wide
//! runtime-dispatched AVX2+FMA `f32` (with exact portable scalar fallbacks) while accumulating
//! all fitness reductions in `f64` to preserve ranking stability and `1t == kt` determinism.

use crate::fitness::PreparedMetric;
use crate::tree::ExprNode;
use crate::types::{FunctionOp, Matrix, Result, SlimError};

pub(crate) const TILE_F32: usize = 256;
pub(crate) const CLAMP_MIN_F32: f32 = -1e12_f32;
pub(crate) const CLAMP_MAX_F32: f32 = 1e12_f32;
pub(crate) const DIV_THRESH_F32: f32 = 0.001_f32;

/// 64-byte aligned L1-resident working tile for `f32` expression evaluation.
#[repr(C, align(64))]
#[derive(Clone)]
pub(crate) struct AlignedTileF32(pub(crate) [f32; TILE_F32]);

impl AlignedTileF32 {
    pub(crate) const ZERO: Self = Self([0.0_f32; TILE_F32]);
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// Column-major dense `f32` view of an input [`Matrix`], converted once per evolutionary run.
pub(crate) struct MatrixF32 {
    n_rows: usize,
    n_cols: usize,
    cols: Vec<f32>,
}

impl MatrixF32 {
    /// Converts a column-major `f64` [`Matrix`] into a contiguous column-major `f32` buffer.
    pub(crate) fn from_f64(m: &Matrix) -> Self {
        let n_rows = m.n_rows();
        let n_cols = m.n_cols();
        let total = n_rows.saturating_mul(n_cols);
        let mut cols = vec![0.0_f32; total];
        for c in 0..n_cols {
            let src = m.col(c);
            let dst = &mut cols[c * n_rows..(c + 1) * n_rows];
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA and lengths match.
                unsafe {
                    convert_f64_to_f32_avx2(src, dst);
                }
                continue;
            }
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s as f32;
            }
        }
        Self {
            n_rows,
            n_cols,
            cols,
        }
    }

    #[inline]
    pub(crate) const fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[inline]
    pub(crate) const fn n_cols(&self) -> usize {
        self.n_cols
    }

    #[inline]
    pub(crate) fn col(&self, c: usize) -> &[f32] {
        let off = c * self.n_rows;
        &self.cols[off..off + self.n_rows]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn convert_f64_to_f32_avx2(src: &[f64], dst: &mut [f32]) {
    use std::arch::x86_64::{_mm256_cvtpd_ps, _mm256_loadu_pd, _mm_storeu_ps};
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        let v = _mm256_cvtpd_ps(_mm256_loadu_pd(sp.add(i)));
        _mm_storeu_ps(dp.add(i), v);
        i += 4;
    }
    while i < n {
        *dp.add(i) = *sp.add(i) as f32;
        i += 1;
    }
}

#[inline(always)]
pub(crate) fn clamp_f32(v: f32) -> f32 {
    v.clamp(CLAMP_MIN_F32, CLAMP_MAX_F32)
}

#[inline(always)]
fn is_safe_divisor_f32(b: f32) -> bool {
    b.abs() > DIV_THRESH_F32
}

#[inline(always)]
pub(crate) fn apply_op_f32_scalar(op: FunctionOp, a: f32, b: f32) -> f32 {
    let raw = match op {
        FunctionOp::Add => a + b,
        FunctionOp::Subtract => a - b,
        FunctionOp::Multiply => a * b,
        FunctionOp::Divide => {
            if is_safe_divisor_f32(b) {
                a / b
            } else {
                1.0_f32
            }
        }
    };
    clamp_f32(raw)
}

#[inline(always)]
pub(crate) fn sigmoid_scalar_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= 0.0 {
        1.0_f32 / (1.0_f32 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0_f32 + e)
    }
}

#[inline(always)]
fn softplus_f64(u: f64) -> f64 {
    if u.is_nan() {
        return f64::NAN;
    }
    if u > 0.0 {
        u + (-u).exp().ln_1p()
    } else {
        u.exp().ln_1p()
    }
}

/// Compact `f32` RPN instruction matching `RpnOp` fusion rules.
#[derive(Clone, Copy)]
pub(crate) enum OpF32 {
    ColCol(FunctionOp, u32, u32),
    ColConst(FunctionOp, u32, f32),
    ConstCol(FunctionOp, f32, u32),
    BinStack(FunctionOp),
    BinColR(FunctionOp, u32),
    BinColL(FunctionOp, u32),
    BinConstR(FunctionOp, f32),
    BinConstL(FunctionOp, f32),
}

/// Compiled handle into an [`EvalScratchF32`] instruction buffer.
#[derive(Clone, Copy)]
pub(crate) enum SliceF32 {
    Const(f32),
    Col(u32),
    Fast(OpF32),
    Ops {
        start: usize,
        end: usize,
        max_stack: usize,
    },
}

impl SliceF32 {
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
            _ => 1,
        }
    }
}

/// Reusable per-worker `f32` expression compilation and L1-tile evaluation scratch.
pub(crate) struct EvalScratchF32 {
    pub(crate) ops: Vec<OpF32>,
    pub(crate) stack: Vec<AlignedTileF32>,
    pub(crate) f64_buf: Vec<f64>,
}

impl EvalScratchF32 {
    pub(crate) fn new() -> Self {
        Self {
            ops: Vec::with_capacity(64),
            stack: vec![AlignedTileF32::ZERO; 12],
            f64_buf: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn clear_ops(&mut self) {
        self.ops.clear();
    }

    #[inline]
    pub(crate) fn ensure_stack(&mut self, slots: usize) {
        if self.stack.len() < slots {
            self.stack.resize(slots, AlignedTileF32::ZERO);
        }
    }

    #[inline]
    pub(crate) fn ops_and_stack(&mut self) -> (&[OpF32], &mut [AlignedTileF32]) {
        (&self.ops, &mut self.stack)
    }

    /// Compiles `expr` and appends any generated `OpF32` instructions to `self.ops`.
    pub(crate) fn compile_append(
        &mut self,
        expr: &ExprNode,
        n_cols: usize,
        apply_sigmoid_on_const: bool,
    ) -> Result<SliceF32> {
        compile_f32_into(expr, n_cols, apply_sigmoid_on_const, &mut self.ops)
    }
}

enum CompValF32 {
    Const(f32),
    Col(u32),
    Stack,
}

fn compile_f32_into(
    expr: &ExprNode,
    n_cols: usize,
    apply_sigmoid_on_const: bool,
    ops: &mut Vec<OpF32>,
) -> Result<SliceF32> {
    let start = ops.len();
    enum Frame<'a> {
        Visit(&'a ExprNode),
        Emit(FunctionOp),
    }
    let mut work = Vec::with_capacity(32);
    let mut vals: Vec<CompValF32> = Vec::with_capacity(16);
    work.push(Frame::Visit(expr));
    let mut cur_stack = 0usize;
    let mut max_stack = 0usize;

    while let Some(fr) = work.pop() {
        match fr {
            Frame::Visit(ExprNode::Constant(v)) => vals.push(CompValF32::Const(*v as f32)),
            Frame::Visit(ExprNode::Terminal(c)) => {
                if *c >= n_cols {
                    return Err(SlimError::InvalidInput(format!(
                        "terminal feature index {c} out of bounds for matrix with {n_cols} columns"
                    )));
                }
                vals.push(CompValF32::Col(*c as u32));
            }
            Frame::Visit(ExprNode::Binary { op, left, right }) => {
                work.push(Frame::Emit(*op));
                work.push(Frame::Visit(right));
                work.push(Frame::Visit(left));
            }
            Frame::Emit(op) => {
                let r = vals.pop().expect("rhs value");
                let l = vals.pop().expect("lhs value");
                match (l, r) {
                    (CompValF32::Const(a), CompValF32::Const(b)) => {
                        vals.push(CompValF32::Const(apply_op_f32_scalar(op, a, b)));
                    }
                    (CompValF32::Col(a), CompValF32::Col(b)) => {
                        ops.push(OpF32::ColCol(op, a, b));
                        cur_stack += 1;
                        max_stack = max_stack.max(cur_stack);
                        vals.push(CompValF32::Stack);
                    }
                    (CompValF32::Col(a), CompValF32::Const(b)) => {
                        if op == FunctionOp::Divide && !is_safe_divisor_f32(b) {
                            vals.push(CompValF32::Const(1.0_f32));
                        } else {
                            ops.push(OpF32::ColConst(op, a, b));
                            cur_stack += 1;
                            max_stack = max_stack.max(cur_stack);
                            vals.push(CompValF32::Stack);
                        }
                    }
                    (CompValF32::Const(a), CompValF32::Col(b)) => {
                        ops.push(OpF32::ConstCol(op, a, b));
                        cur_stack += 1;
                        max_stack = max_stack.max(cur_stack);
                        vals.push(CompValF32::Stack);
                    }
                    (CompValF32::Stack, CompValF32::Col(b)) => {
                        ops.push(OpF32::BinColR(op, b));
                        vals.push(CompValF32::Stack);
                    }
                    (CompValF32::Col(a), CompValF32::Stack) => {
                        ops.push(OpF32::BinColL(op, a));
                        vals.push(CompValF32::Stack);
                    }
                    (CompValF32::Stack, CompValF32::Const(b)) => {
                        if op == FunctionOp::Divide && !is_safe_divisor_f32(b) {
                            // Protected division with small/zero constant yields 1.0 everywhere.
                            ops.push(OpF32::BinConstR(FunctionOp::Multiply, 0.0_f32));
                            ops.push(OpF32::BinConstR(FunctionOp::Add, 1.0_f32));
                        } else {
                            ops.push(OpF32::BinConstR(op, b));
                        }
                        vals.push(CompValF32::Stack);
                    }
                    (CompValF32::Const(a), CompValF32::Stack) => {
                        ops.push(OpF32::BinConstL(op, a));
                        vals.push(CompValF32::Stack);
                    }
                    (CompValF32::Stack, CompValF32::Stack) => {
                        ops.push(OpF32::BinStack(op));
                        cur_stack -= 1;
                        vals.push(CompValF32::Stack);
                    }
                }
            }
        }
    }
    match vals.pop().expect("root value") {
        CompValF32::Const(c) => {
            let v = if apply_sigmoid_on_const {
                sigmoid_scalar_f32(c)
            } else {
                clamp_f32(c)
            };
            Ok(SliceF32::Const(v))
        }
        CompValF32::Col(c) => Ok(SliceF32::Col(c)),
        CompValF32::Stack => {
            let end = ops.len();
            if end == start + 1 {
                let single = ops.pop().expect("single fast op");
                Ok(SliceF32::Fast(single))
            } else {
                Ok(SliceF32::Ops {
                    start,
                    end,
                    max_stack: max_stack.max(1),
                })
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2+FMA 8-wide f32 kernels (runtime-dispatched) + portable scalar fallbacks
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn clamp_vec_f32_avx2(
    v: std::arch::x86_64::__m256,
    lo: std::arch::x86_64::__m256,
    hi: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::{_mm256_max_ps, _mm256_min_ps};
    _mm256_max_ps(lo, _mm256_min_ps(hi, v))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn sigmoid_vec_f32_avx2(
    x: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::{
        _mm256_add_epi32, _mm256_add_ps, _mm256_and_ps, _mm256_andnot_ps, _mm256_blendv_ps,
        _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_cvtps_epi32, _mm256_div_ps, _mm256_fmadd_ps,
        _mm256_fnmadd_ps, _mm256_mul_ps, _mm256_round_ps, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_slli_epi32, _mm256_sub_ps, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LT_OQ,
        _CMP_NEQ_UQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
    };
    let sign = _mm256_set1_ps(-0.0_f32);
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0_f32);
    let ax = _mm256_andnot_ps(sign, x);
    let in_range = _mm256_cmp_ps::<_CMP_LT_OQ>(ax, _mm256_set1_ps(18.0_f32));
    let z = _mm256_sub_ps(zero, _mm256_and_ps(ax, in_range));

    let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        z,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
    ));
    let ln2_hi = _mm256_set1_ps(0.693_145_75_f32);
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6_f32);
    let r = _mm256_fnmadd_ps(k, ln2_lo, _mm256_fnmadd_ps(k, ln2_hi, z));

    let r2 = _mm256_mul_ps(r, r);
    let r4 = _mm256_mul_ps(r2, r2);
    let p01 = _mm256_add_ps(one, r);
    let p23 = _mm256_fmadd_ps(
        r,
        _mm256_set1_ps(1.666_666_7e-1_f32),
        _mm256_set1_ps(0.5_f32),
    );
    let p45 = _mm256_fmadd_ps(
        r,
        _mm256_set1_ps(8.333_334e-3_f32),
        _mm256_set1_ps(4.166_666_8e-2_f32),
    );
    let p67 = _mm256_fmadd_ps(
        r,
        _mm256_set1_ps(1.984_127e-4_f32),
        _mm256_set1_ps(1.388_888_9e-3_f32),
    );
    let poly = _mm256_fmadd_ps(
        r4,
        _mm256_fmadd_ps(r2, p67, p45),
        _mm256_fmadd_ps(r2, p23, p01),
    );

    let ki = _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127));
    let scale = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(ki));
    let exp_neg_ax = _mm256_and_ps(_mm256_mul_ps(poly, scale), in_range);
    let denom = _mm256_add_ps(one, exp_neg_ax);
    let is_neg = _mm256_cmp_ps::<_CMP_LT_OQ>(x, zero);
    let num = _mm256_blendv_ps(one, exp_neg_ax, is_neg);
    let mut res = _mm256_div_ps(num, denom);
    let is_pos_sat = _mm256_cmp_ps::<_CMP_GE_OQ>(x, _mm256_set1_ps(18.0_f32));
    let is_neg_sat = _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_sub_ps(zero, x), _mm256_set1_ps(18.0_f32));
    res = _mm256_blendv_ps(res, one, is_pos_sat);
    res = _mm256_blendv_ps(res, zero, is_neg_sat);
    let is_nan = _mm256_cmp_ps::<_CMP_NEQ_UQ>(x, x);
    _mm256_blendv_ps(res, x, is_nan)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn sigmoid_slice_f32_avx2(s: &mut [f32]) {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_storeu_ps};
    let n = s.len();
    let p = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = sigmoid_vec_f32_avx2(_mm256_loadu_ps(p.add(i)));
        _mm256_storeu_ps(p.add(i), v);
        i += 8;
    }
    while i < n {
        *p.add(i) = sigmoid_scalar_f32(*p.add(i));
        i += 1;
    }
}

#[inline]
pub(crate) fn sigmoid_slice_f32_scalar(s: &mut [f32]) {
    for v in s {
        *v = sigmoid_scalar_f32(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn bin_slice_f32_avx2(
    op: FunctionOp,
    a: *const f32,
    b: *const f32,
    dst: *mut f32,
    len: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_andnot_ps, _mm256_blendv_ps, _mm256_cmp_ps, _mm256_div_ps,
        _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps, _mm256_sub_ps,
        _CMP_GT_OQ,
    };
    let lo = _mm256_set1_ps(CLAMP_MIN_F32);
    let hi = _mm256_set1_ps(CLAMP_MAX_F32);
    let mut i = 0usize;
    match op {
        FunctionOp::Add => {
            while i + 8 <= len {
                let r = _mm256_add_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
                _mm256_storeu_ps(dst.add(i), clamp_vec_f32_avx2(r, lo, hi));
                i += 8;
            }
        }
        FunctionOp::Subtract => {
            while i + 8 <= len {
                let r = _mm256_sub_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
                _mm256_storeu_ps(dst.add(i), clamp_vec_f32_avx2(r, lo, hi));
                i += 8;
            }
        }
        FunctionOp::Multiply => {
            while i + 8 <= len {
                let r = _mm256_mul_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
                _mm256_storeu_ps(dst.add(i), clamp_vec_f32_avx2(r, lo, hi));
                i += 8;
            }
        }
        FunctionOp::Divide => {
            let sign = _mm256_set1_ps(-0.0_f32);
            let thr = _mm256_set1_ps(DIV_THRESH_F32);
            let one = _mm256_set1_ps(1.0_f32);
            while i + 8 <= len {
                let va = _mm256_loadu_ps(a.add(i));
                let vb = _mm256_loadu_ps(b.add(i));
                let ok = _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_andnot_ps(sign, vb), thr);
                let q = _mm256_div_ps(_mm256_blendv_ps(one, va, ok), _mm256_blendv_ps(one, vb, ok));
                _mm256_storeu_ps(dst.add(i), clamp_vec_f32_avx2(q, lo, hi));
                i += 8;
            }
        }
    }
    while i < len {
        dst.add(i)
            .write(apply_op_f32_scalar(op, *a.add(i), *b.add(i)));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn bin_slice_const_f32_avx2(
    op: FunctionOp,
    a: *const f32,
    b: f32,
    dst: *mut f32,
    len: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_div_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_storeu_ps, _mm256_sub_ps,
    };
    let lo = _mm256_set1_ps(CLAMP_MIN_F32);
    let hi = _mm256_set1_ps(CLAMP_MAX_F32);
    let vb = _mm256_set1_ps(b);
    let mut i = 0usize;
    match op {
        FunctionOp::Add => {
            while i + 8 <= len {
                _mm256_storeu_ps(
                    dst.add(i),
                    clamp_vec_f32_avx2(_mm256_add_ps(_mm256_loadu_ps(a.add(i)), vb), lo, hi),
                );
                i += 8;
            }
        }
        FunctionOp::Subtract => {
            while i + 8 <= len {
                _mm256_storeu_ps(
                    dst.add(i),
                    clamp_vec_f32_avx2(_mm256_sub_ps(_mm256_loadu_ps(a.add(i)), vb), lo, hi),
                );
                i += 8;
            }
        }
        FunctionOp::Multiply => {
            while i + 8 <= len {
                _mm256_storeu_ps(
                    dst.add(i),
                    clamp_vec_f32_avx2(_mm256_mul_ps(_mm256_loadu_ps(a.add(i)), vb), lo, hi),
                );
                i += 8;
            }
        }
        FunctionOp::Divide => {
            while i + 8 <= len {
                _mm256_storeu_ps(
                    dst.add(i),
                    clamp_vec_f32_avx2(_mm256_div_ps(_mm256_loadu_ps(a.add(i)), vb), lo, hi),
                );
                i += 8;
            }
        }
    }
    while i < len {
        dst.add(i).write(apply_op_f32_scalar(op, *a.add(i), b));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn bin_const_slice_f32_avx2(
    op: FunctionOp,
    a: f32,
    b: *const f32,
    dst: *mut f32,
    len: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_andnot_ps, _mm256_blendv_ps, _mm256_cmp_ps, _mm256_div_ps,
        _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps, _mm256_sub_ps,
        _CMP_GT_OQ,
    };
    let lo = _mm256_set1_ps(CLAMP_MIN_F32);
    let hi = _mm256_set1_ps(CLAMP_MAX_F32);
    let va = _mm256_set1_ps(a);
    let mut i = 0usize;
    match op {
        FunctionOp::Add => {
            while i + 8 <= len {
                _mm256_storeu_ps(
                    dst.add(i),
                    clamp_vec_f32_avx2(_mm256_add_ps(va, _mm256_loadu_ps(b.add(i))), lo, hi),
                );
                i += 8;
            }
        }
        FunctionOp::Subtract => {
            while i + 8 <= len {
                _mm256_storeu_ps(
                    dst.add(i),
                    clamp_vec_f32_avx2(_mm256_sub_ps(va, _mm256_loadu_ps(b.add(i))), lo, hi),
                );
                i += 8;
            }
        }
        FunctionOp::Multiply => {
            while i + 8 <= len {
                _mm256_storeu_ps(
                    dst.add(i),
                    clamp_vec_f32_avx2(_mm256_mul_ps(va, _mm256_loadu_ps(b.add(i))), lo, hi),
                );
                i += 8;
            }
        }
        FunctionOp::Divide => {
            let sign = _mm256_set1_ps(-0.0_f32);
            let thr = _mm256_set1_ps(DIV_THRESH_F32);
            let one = _mm256_set1_ps(1.0_f32);
            while i + 8 <= len {
                let vb = _mm256_loadu_ps(b.add(i));
                let ok = _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_andnot_ps(sign, vb), thr);
                let q = _mm256_div_ps(_mm256_blendv_ps(one, va, ok), _mm256_blendv_ps(one, vb, ok));
                _mm256_storeu_ps(dst.add(i), clamp_vec_f32_avx2(q, lo, hi));
                i += 8;
            }
        }
    }
    while i < len {
        dst.add(i).write(apply_op_f32_scalar(op, a, *b.add(i)));
        i += 1;
    }
}

/// Evaluates `slice` over `[start..start+len)` using AVX2+FMA.
/// When `allow_readonly_col` is `true`, a bare column returns a direct slice borrow into `x`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn eval_slice_f32_avx2<'a>(
    slice: SliceF32,
    ops: &[OpF32],
    x: &'a MatrixF32,
    start: usize,
    len: usize,
    stack: &'a mut [AlignedTileF32],
    allow_readonly_col: bool,
) -> &'a [f32] {
    match slice {
        SliceF32::Const(c) => {
            stack[0].0[..len].fill(c);
            &stack[0].0[..len]
        }
        SliceF32::Col(c) => {
            let col = &x.col(c as usize)[start..start + len];
            if allow_readonly_col {
                col
            } else {
                stack[0].0[..len].copy_from_slice(col);
                &stack[0].0[..len]
            }
        }
        SliceF32::Fast(op) => {
            let dst = stack[0].0.as_mut_ptr();
            match op {
                OpF32::ColCol(fop, c1, c2) => bin_slice_f32_avx2(
                    fop,
                    x.col(c1 as usize).as_ptr().add(start),
                    x.col(c2 as usize).as_ptr().add(start),
                    dst,
                    len,
                ),
                OpF32::ColConst(fop, c, v) => bin_slice_const_f32_avx2(
                    fop,
                    x.col(c as usize).as_ptr().add(start),
                    v,
                    dst,
                    len,
                ),
                OpF32::ConstCol(fop, v, c) => bin_const_slice_f32_avx2(
                    fop,
                    v,
                    x.col(c as usize).as_ptr().add(start),
                    dst,
                    len,
                ),
                _ => unreachable!("Fast only holds binary leaf ops"),
            }
            &stack[0].0[..len]
        }
        SliceF32::Ops {
            start: os, end: oe, ..
        } => {
            let mut sp = 0usize;
            for &op in &ops[os..oe] {
                match op {
                    OpF32::ColCol(fop, c1, c2) => {
                        bin_slice_f32_avx2(
                            fop,
                            x.col(c1 as usize).as_ptr().add(start),
                            x.col(c2 as usize).as_ptr().add(start),
                            stack[sp].0.as_mut_ptr(),
                            len,
                        );
                        sp += 1;
                    }
                    OpF32::ColConst(fop, c, v) => {
                        bin_slice_const_f32_avx2(
                            fop,
                            x.col(c as usize).as_ptr().add(start),
                            v,
                            stack[sp].0.as_mut_ptr(),
                            len,
                        );
                        sp += 1;
                    }
                    OpF32::ConstCol(fop, v, c) => {
                        bin_const_slice_f32_avx2(
                            fop,
                            v,
                            x.col(c as usize).as_ptr().add(start),
                            stack[sp].0.as_mut_ptr(),
                            len,
                        );
                        sp += 1;
                    }
                    OpF32::BinStack(fop) => {
                        sp -= 1;
                        let (l, r) = stack.split_at_mut(sp);
                        let p = l[sp - 1].0.as_mut_ptr();
                        bin_slice_f32_avx2(fop, p, r[0].0.as_ptr(), p, len);
                    }
                    OpF32::BinColR(fop, c) => {
                        let p = stack[sp - 1].0.as_mut_ptr();
                        bin_slice_f32_avx2(fop, p, x.col(c as usize).as_ptr().add(start), p, len);
                    }
                    OpF32::BinColL(fop, c) => {
                        let p = stack[sp - 1].0.as_mut_ptr();
                        bin_slice_f32_avx2(fop, x.col(c as usize).as_ptr().add(start), p, p, len);
                    }
                    OpF32::BinConstR(fop, v) => {
                        let p = stack[sp - 1].0.as_mut_ptr();
                        bin_slice_const_f32_avx2(fop, p, v, p, len);
                    }
                    OpF32::BinConstL(fop, v) => {
                        let p = stack[sp - 1].0.as_mut_ptr();
                        bin_const_slice_f32_avx2(fop, v, p, p, len);
                    }
                }
            }
            &stack[0].0[..len]
        }
    }
}

/// Portable scalar tile evaluator for non-AVX2 platforms.
pub(crate) fn eval_slice_f32_scalar<'a>(
    slice: SliceF32,
    ops: &[OpF32],
    x: &'a MatrixF32,
    start: usize,
    len: usize,
    stack: &'a mut [AlignedTileF32],
    allow_readonly_col: bool,
) -> &'a [f32] {
    match slice {
        SliceF32::Const(c) => {
            stack[0].0[..len].fill(c);
            &stack[0].0[..len]
        }
        SliceF32::Col(c) => {
            let col = &x.col(c as usize)[start..start + len];
            if allow_readonly_col {
                col
            } else {
                stack[0].0[..len].copy_from_slice(col);
                &stack[0].0[..len]
            }
        }
        SliceF32::Fast(op) => {
            let dst = &mut stack[0].0[..len];
            match op {
                OpF32::ColCol(fop, c1, c2) => {
                    let a = &x.col(c1 as usize)[start..start + len];
                    let b = &x.col(c2 as usize)[start..start + len];
                    for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                        *d = apply_op_f32_scalar(fop, av, bv);
                    }
                }
                OpF32::ColConst(fop, c, v) => {
                    let a = &x.col(c as usize)[start..start + len];
                    for (d, &av) in dst.iter_mut().zip(a) {
                        *d = apply_op_f32_scalar(fop, av, v);
                    }
                }
                OpF32::ConstCol(fop, v, c) => {
                    let b = &x.col(c as usize)[start..start + len];
                    for (d, &bv) in dst.iter_mut().zip(b) {
                        *d = apply_op_f32_scalar(fop, v, bv);
                    }
                }
                _ => unreachable!("Fast only holds binary leaf ops"),
            }
            &stack[0].0[..len]
        }
        SliceF32::Ops {
            start: os, end: oe, ..
        } => {
            let mut sp = 0usize;
            for &op in &ops[os..oe] {
                match op {
                    OpF32::ColCol(fop, c1, c2) => {
                        let a = &x.col(c1 as usize)[start..start + len];
                        let b = &x.col(c2 as usize)[start..start + len];
                        for ((d, &av), &bv) in stack[sp].0[..len].iter_mut().zip(a).zip(b) {
                            *d = apply_op_f32_scalar(fop, av, bv);
                        }
                        sp += 1;
                    }
                    OpF32::ColConst(fop, c, v) => {
                        let a = &x.col(c as usize)[start..start + len];
                        for (d, &av) in stack[sp].0[..len].iter_mut().zip(a) {
                            *d = apply_op_f32_scalar(fop, av, v);
                        }
                        sp += 1;
                    }
                    OpF32::ConstCol(fop, v, c) => {
                        let b = &x.col(c as usize)[start..start + len];
                        for (d, &bv) in stack[sp].0[..len].iter_mut().zip(b) {
                            *d = apply_op_f32_scalar(fop, v, bv);
                        }
                        sp += 1;
                    }
                    OpF32::BinStack(fop) => {
                        sp -= 1;
                        let (l, r) = stack.split_at_mut(sp);
                        let lhs = &mut l[sp - 1].0[..len];
                        let rhs = &r[0].0[..len];
                        for (lv, &rv) in lhs.iter_mut().zip(rhs) {
                            *lv = apply_op_f32_scalar(fop, *lv, rv);
                        }
                    }
                    OpF32::BinColR(fop, c) => {
                        let b = &x.col(c as usize)[start..start + len];
                        for (lv, &bv) in stack[sp - 1].0[..len].iter_mut().zip(b) {
                            *lv = apply_op_f32_scalar(fop, *lv, bv);
                        }
                    }
                    OpF32::BinColL(fop, c) => {
                        let a = &x.col(c as usize)[start..start + len];
                        for (rv, &av) in stack[sp - 1].0[..len].iter_mut().zip(a) {
                            *rv = apply_op_f32_scalar(fop, av, *rv);
                        }
                    }
                    OpF32::BinConstR(fop, v) => {
                        for lv in &mut stack[sp - 1].0[..len] {
                            *lv = apply_op_f32_scalar(fop, *lv, v);
                        }
                    }
                    OpF32::BinConstL(fop, v) => {
                        for rv in &mut stack[sp - 1].0[..len] {
                            *rv = apply_op_f32_scalar(fop, v, *rv);
                        }
                    }
                }
            }
            &stack[0].0[..len]
        }
    }
}

/// Evaluates `expr` over `x` into `out`, optionally applying logistic sigmoid (`logistic = true`).
pub(crate) fn eval_expr_into_f32(
    expr: &ExprNode,
    x: &MatrixF32,
    logistic: bool,
    scratch: &mut EvalScratchF32,
    out: &mut Vec<f32>,
) -> Result<()> {
    let n = x.n_rows();
    scratch.clear_ops();
    let slice = scratch.compile_append(expr, x.n_cols(), logistic)?;
    scratch.ensure_stack(slice.stack_slots());
    let (ops, stack) = scratch.ops_and_stack();
    out.clear();
    out.reserve(n);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            eval_slice_into_vec_avx2(slice, ops, x, logistic, stack, out);
        }
        return Ok(());
    }
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        let p = eval_slice_f32_scalar(slice, ops, x, start, len, stack, !logistic);
        if logistic && !matches!(slice, SliceF32::Const(_)) {
            sigmoid_slice_f32_scalar(&mut stack[0].0[..len]);
            out.extend_from_slice(&stack[0].0[..len]);
        } else {
            out.extend_from_slice(p);
        }
        start += len;
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_slice_into_vec_avx2(
    slice: SliceF32,
    ops: &[OpF32],
    x: &MatrixF32,
    logistic: bool,
    stack: &mut [AlignedTileF32],
    out: &mut Vec<f32>,
) {
    let n = x.n_rows();
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        let p = eval_slice_f32_avx2(slice, ops, x, start, len, stack, !logistic);
        if logistic && !matches!(slice, SliceF32::Const(_)) {
            sigmoid_slice_f32_avx2(&mut stack[0].0[..len]);
            out.extend_from_slice(&stack[0].0[..len]);
        } else {
            out.extend_from_slice(p);
        }
        start += len;
    }
}

// ---------------------------------------------------------------------------
// Mixed-precision f32 -> f64 Tiled Fitness Accumulator (all PreparedMetrics)
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum AccKindF32 {
    Rmse,
    Mse,
    Mae,
    MaeInt,
    R2Constant {
        target: f64,
        has_nan: bool,
        all_exact: bool,
    },
    R2 {
        ss_tot: f64,
    },
    SigmoidRmse {
        sigma: f64,
    },
    BalancedSigmoidRmse {
        sigma: f64,
        n0: usize,
        n1: usize,
        valid: bool,
    },
    LogLoss {
        sigma: f64,
        valid: bool,
    },
    BalancedLogLoss {
        sigma: f64,
        n0: usize,
        n1: usize,
        valid: bool,
    },
    Unsupported,
}

/// Accumulates any built-in [`PreparedMetric`] from `f32` tiles directly into `f64` lanes.
#[derive(Clone)]
pub(crate) struct TiledFitnessAccF32 {
    kind: AccKindF32,
    a0: [f64; 4],
    a1: [f64; 4],
    b0: [f64; 4],
    b1: [f64; 4],
    t0: f64,
    t1: f64,
}

impl TiledFitnessAccF32 {
    pub(crate) fn new(metric: &PreparedMetric<'_>) -> Self {
        let kind = match *metric {
            PreparedMetric::Rmse => AccKindF32::Rmse,
            PreparedMetric::Mse => AccKindF32::Mse,
            PreparedMetric::Mae => AccKindF32::Mae,
            PreparedMetric::MaeInt => AccKindF32::MaeInt,
            PreparedMetric::R2 {
                mean,
                ss_tot,
                is_constant,
            } => {
                if is_constant {
                    AccKindF32::R2Constant {
                        target: mean,
                        has_nan: false,
                        all_exact: true,
                    }
                } else {
                    AccKindF32::R2 { ss_tot }
                }
            }
            PreparedMetric::SigmoidRmse { sigma } => AccKindF32::SigmoidRmse { sigma },
            PreparedMetric::BalancedSigmoidRmse {
                sigma,
                n0,
                n1,
                valid_binary,
            } => AccKindF32::BalancedSigmoidRmse {
                sigma,
                n0,
                n1,
                valid: valid_binary,
            },
            PreparedMetric::LogLoss {
                sigma,
                valid_binary,
            } => AccKindF32::LogLoss {
                sigma,
                valid: valid_binary,
            },
            PreparedMetric::BalancedLogLoss {
                sigma,
                n0,
                n1,
                valid_binary,
            } => AccKindF32::BalancedLogLoss {
                sigma,
                n0,
                n1,
                valid: valid_binary,
            },
            PreparedMetric::Custom(_) => AccKindF32::Unsupported,
        };
        Self {
            kind,
            a0: [0.0; 4],
            a1: [0.0; 4],
            b0: [0.0; 4],
            b1: [0.0; 4],
            t0: 0.0,
            t1: 0.0,
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn push_tile_avx2<const CLAMP: bool>(
        &mut self,
        y_true: &[f64],
        pred: &[f32],
    ) {
        assert_eq!(
            y_true.len(),
            pred.len(),
            "TiledFitnessAccF32::push_tile_avx2: y_true len ({}) != pred len ({})",
            y_true.len(),
            pred.len()
        );
        match &mut self.kind {
            AccKindF32::Rmse | AccKindF32::Mse | AccKindF32::R2 { .. } => {
                acc_sq_diff_f32_to_f64_avx2::<CLAMP>(
                    y_true.as_ptr(),
                    pred.as_ptr(),
                    pred.len(),
                    &mut self.a0,
                    &mut self.a1,
                    &mut self.t0,
                );
            }
            AccKindF32::SigmoidRmse { sigma } => {
                let sig = *sigma;
                if sig.is_finite() && sig > 0.0 {
                    acc_sig_sq_f32_to_f64_avx2::<CLAMP>(
                        y_true.as_ptr(),
                        pred.as_ptr(),
                        pred.len(),
                        sig as f32,
                        &mut self.a0,
                        &mut self.a1,
                        &mut self.t0,
                    );
                }
            }
            AccKindF32::BalancedSigmoidRmse { sigma, valid, .. } => {
                let sig = *sigma;
                if *valid && sig.is_finite() && sig > 0.0 {
                    acc_bal_sig_sq_f32_to_f64_avx2::<CLAMP>(
                        y_true.as_ptr(),
                        pred.as_ptr(),
                        pred.len(),
                        sig as f32,
                        &mut self.a0,
                        &mut self.a1,
                        &mut self.b0,
                        &mut self.b1,
                        &mut self.t0,
                        &mut self.t1,
                    );
                }
            }
            _ => self.push_tile_scalar::<CLAMP>(y_true, pred),
        }
    }

    #[inline]
    pub(crate) fn push_tile_scalar<const CLAMP: bool>(&mut self, y_true: &[f64], pred: &[f32]) {
        assert_eq!(
            y_true.len(),
            pred.len(),
            "TiledFitnessAccF32::push_tile_scalar: y_true len ({}) != pred len ({})",
            y_true.len(),
            pred.len()
        );
        match &mut self.kind {
            AccKindF32::Rmse | AccKindF32::Mse | AccKindF32::R2 { .. } => {
                let mut i = 0usize;
                let n = pred.len();
                while i + 4 <= n {
                    for k in 0..4 {
                        let pv = if CLAMP {
                            clamp_f32(pred[i + k])
                        } else {
                            pred[i + k]
                        };
                        let d = y_true[i + k] - (pv as f64);
                        self.a0[k] += d * d;
                    }
                    i += 4;
                }
                while i < n {
                    let pv = if CLAMP { clamp_f32(pred[i]) } else { pred[i] };
                    let d = y_true[i] - (pv as f64);
                    self.t0 += d * d;
                    i += 1;
                }
            }
            AccKindF32::Mae => {
                for (&yt, &yp) in y_true.iter().zip(pred.iter()) {
                    let pv = if CLAMP { clamp_f32(yp) } else { yp };
                    self.t0 += (yt - (pv as f64)).abs();
                }
            }
            AccKindF32::MaeInt => {
                for (&yt, &yp) in y_true.iter().zip(pred.iter()) {
                    let pv = if CLAMP { clamp_f32(yp) } else { yp };
                    self.t0 += (yt - (pv as f64).round_ties_even()).abs();
                }
            }
            AccKindF32::R2Constant {
                target,
                has_nan,
                all_exact,
            } => {
                for &yp in pred {
                    let pv = (if CLAMP { clamp_f32(yp) } else { yp }) as f64;
                    if pv.is_nan() {
                        *has_nan = true;
                    } else if pv != *target {
                        *all_exact = false;
                    }
                }
            }
            AccKindF32::SigmoidRmse { sigma } => {
                let sig = *sigma as f32;
                if sigma.is_finite() && *sigma > 0.0 {
                    for (&yt, &yp) in y_true.iter().zip(pred.iter()) {
                        let pv = if CLAMP { clamp_f32(yp) } else { yp };
                        let pr = sigmoid_scalar_f32(sig * pv) as f64;
                        let d = pr - yt;
                        self.t0 += d * d;
                    }
                }
            }
            AccKindF32::BalancedSigmoidRmse { sigma, valid, .. } => {
                let sig = *sigma as f32;
                if *valid && sigma.is_finite() && *sigma > 0.0 {
                    for (&yt, &yp) in y_true.iter().zip(pred.iter()) {
                        let pv = if CLAMP { clamp_f32(yp) } else { yp };
                        let pr = sigmoid_scalar_f32(sig * pv) as f64;
                        let d = pr - yt;
                        let s = d * d;
                        if yt == 1.0 {
                            self.t1 += s;
                        } else {
                            self.t0 += s;
                        }
                    }
                }
            }
            AccKindF32::LogLoss { sigma, valid } => {
                let sig = *sigma;
                if *valid && sig.is_finite() && sig > 0.0 {
                    for (&yt, &yp) in y_true.iter().zip(pred.iter()) {
                        let pv = (if CLAMP { clamp_f32(yp) } else { yp }) as f64;
                        let u = (1.0 - 2.0 * yt) * sig * pv;
                        self.t0 += softplus_f64(u);
                    }
                }
            }
            AccKindF32::BalancedLogLoss { sigma, valid, .. } => {
                let sig = *sigma;
                if *valid && sig.is_finite() && sig > 0.0 {
                    for (&yt, &yp) in y_true.iter().zip(pred.iter()) {
                        let pv = (if CLAMP { clamp_f32(yp) } else { yp }) as f64;
                        let u = (1.0 - 2.0 * yt) * sig * pv;
                        let sp = softplus_f64(u);
                        if yt == 1.0 {
                            self.t1 += sp;
                        } else {
                            self.t0 += sp;
                        }
                    }
                }
            }
            AccKindF32::Unsupported => {}
        }
    }

    #[inline]
    pub(crate) fn push_tile<const CLAMP: bool>(&mut self, y_true: &[f64], pred: &[f32]) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
            unsafe {
                self.push_tile_avx2::<CLAMP>(y_true, pred);
            }
            return;
        }
        self.push_tile_scalar::<CLAMP>(y_true, pred);
    }

    #[inline]
    fn sum0(&self) -> f64 {
        ((self.a0[0] + self.a0[1]) + (self.a0[2] + self.a0[3]))
            + ((self.a1[0] + self.a1[1]) + (self.a1[2] + self.a1[3]))
            + self.t0
    }

    #[inline]
    fn sum1(&self) -> f64 {
        ((self.b0[0] + self.b0[1]) + (self.b0[2] + self.b0[3]))
            + ((self.b1[0] + self.b1[1]) + (self.b1[2] + self.b1[3]))
            + self.t1
    }

    /// Finalizes the accumulated metric over `n` rows; returns `None` if an overflow/underflow
    /// rescaling fallback on materialized `f64` predictions is needed.
    #[must_use]
    pub(crate) fn finish_fast(&self, n: usize) -> Option<f64> {
        if n == 0 {
            return Some(f64::NAN);
        }
        let nf = n as f64;
        match self.kind {
            AccKindF32::Rmse => {
                let s = self.sum0();
                if s.is_finite() {
                    Some((s / nf).sqrt())
                } else {
                    None
                }
            }
            AccKindF32::Mse => {
                let s = self.sum0();
                if s.is_finite() {
                    Some(s / nf)
                } else {
                    None
                }
            }
            AccKindF32::Mae | AccKindF32::MaeInt => {
                let s = self.sum0();
                if s.is_infinite() {
                    None
                } else {
                    Some(s / nf)
                }
            }
            AccKindF32::R2Constant {
                has_nan, all_exact, ..
            } => {
                if has_nan {
                    Some(f64::NAN)
                } else if all_exact {
                    Some(1.0)
                } else {
                    Some(f64::NEG_INFINITY)
                }
            }
            AccKindF32::R2 { ss_tot } => {
                let ss_res = self.sum0();
                if ss_res.is_finite() && ss_tot.is_finite() && ss_tot > 0.0 {
                    Some(1.0 - ss_res / ss_tot)
                } else {
                    None
                }
            }
            AccKindF32::SigmoidRmse { sigma } => {
                if !sigma.is_finite() || sigma <= 0.0 {
                    Some(f64::NAN)
                } else {
                    Some((self.sum0() / nf).sqrt())
                }
            }
            AccKindF32::BalancedSigmoidRmse {
                sigma,
                n0,
                n1,
                valid,
            } => {
                if !valid || !sigma.is_finite() || sigma <= 0.0 || n0 == 0 || n1 == 0 {
                    Some(f64::NAN)
                } else {
                    Some((0.5 * (self.sum1() / (n1 as f64) + self.sum0() / (n0 as f64))).sqrt())
                }
            }
            AccKindF32::LogLoss { sigma, valid } => {
                if !valid || !sigma.is_finite() || sigma <= 0.0 {
                    Some(f64::NAN)
                } else {
                    Some(self.sum0() / nf)
                }
            }
            AccKindF32::BalancedLogLoss {
                sigma,
                n0,
                n1,
                valid,
            } => {
                if !valid || !sigma.is_finite() || sigma <= 0.0 || n0 == 0 || n1 == 0 {
                    Some(f64::NAN)
                } else {
                    Some(0.5 * (self.sum1() / (n1 as f64) + self.sum0() / (n0 as f64)))
                }
            }
            AccKindF32::Unsupported => None,
        }
    }
}

/// Evaluates `metric` over an `f32` prediction slice (clamping when `clamp_pred == true`),
/// using AVX2 `f32 -> f64` reduction on built-in metrics and falling back to `f64_buf` for
/// custom callbacks or extreme-scale rescaling.
pub(crate) fn score_f32_slice(
    pred: &[f32],
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp_pred: bool,
    f64_buf: &mut Vec<f64>,
) -> f64 {
    if metric.supports_tiled_eval() {
        let mut acc = TiledFitnessAccF32::new(metric);
        if clamp_pred {
            acc.push_tile::<true>(y_true, pred);
        } else {
            acc.push_tile::<false>(y_true, pred);
        }
        if let Some(score) = acc.finish_fast(y_true.len()) {
            return score;
        }
    }
    f64_buf.clear();
    f64_buf.reserve(pred.len());
    if clamp_pred {
        f64_buf.extend(pred.iter().map(|&v| clamp_f32(v) as f64));
    } else {
        f64_buf.extend(pred.iter().map(|&v| v as f64));
    }
    metric.evaluate(y_true, f64_buf)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn acc_sq_diff_f32_to_f64_avx2<const CLAMP: bool>(
    y_true: *const f64,
    y_pred: *const f32,
    len: usize,
    a0: &mut [f64; 4],
    a1: &mut [f64; 4],
    tail: &mut f64,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_castps256_ps128, _mm256_cvtps_pd, _mm256_extractf128_ps,
        _mm256_loadu_pd, _mm256_loadu_ps, _mm256_mul_pd, _mm256_set1_ps, _mm256_storeu_pd,
        _mm256_sub_pd,
    };
    let lo = _mm256_set1_ps(CLAMP_MIN_F32);
    let hi = _mm256_set1_ps(CLAMP_MAX_F32);
    let mut v0 = _mm256_loadu_pd(a0.as_ptr());
    let mut v1 = _mm256_loadu_pd(a1.as_ptr());
    let mut i = 0usize;
    while i + 8 <= len {
        let mut vp = _mm256_loadu_ps(y_pred.add(i));
        if CLAMP {
            vp = clamp_vec_f32_avx2(vp, lo, hi);
        }
        let d0 = _mm256_sub_pd(
            _mm256_loadu_pd(y_true.add(i)),
            _mm256_cvtps_pd(_mm256_castps256_ps128(vp)),
        );
        let d1 = _mm256_sub_pd(
            _mm256_loadu_pd(y_true.add(i + 4)),
            _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(vp)),
        );
        v0 = _mm256_add_pd(v0, _mm256_mul_pd(d0, d0));
        v1 = _mm256_add_pd(v1, _mm256_mul_pd(d1, d1));
        i += 8;
    }
    _mm256_storeu_pd(a0.as_mut_ptr(), v0);
    _mm256_storeu_pd(a1.as_mut_ptr(), v1);
    while i < len {
        let pv = if CLAMP {
            clamp_f32(*y_pred.add(i))
        } else {
            *y_pred.add(i)
        };
        let d = *y_true.add(i) - (pv as f64);
        *tail += d * d;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn acc_sig_sq_f32_to_f64_avx2<const CLAMP: bool>(
    y_true: *const f64,
    y_pred: *const f32,
    len: usize,
    sigma: f32,
    a0: &mut [f64; 4],
    a1: &mut [f64; 4],
    tail: &mut f64,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_castps256_ps128, _mm256_cvtps_pd, _mm256_extractf128_ps,
        _mm256_loadu_pd, _mm256_loadu_ps, _mm256_mul_pd, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_storeu_pd, _mm256_sub_pd,
    };
    let lo = _mm256_set1_ps(CLAMP_MIN_F32);
    let hi = _mm256_set1_ps(CLAMP_MAX_F32);
    let vsig = _mm256_set1_ps(sigma);
    let mut v0 = _mm256_loadu_pd(a0.as_ptr());
    let mut v1 = _mm256_loadu_pd(a1.as_ptr());
    let mut i = 0usize;
    while i + 8 <= len {
        let mut vp = _mm256_loadu_ps(y_pred.add(i));
        if CLAMP {
            vp = clamp_vec_f32_avx2(vp, lo, hi);
        }
        let vs = sigmoid_vec_f32_avx2(_mm256_mul_ps(vsig, vp));
        let d0 = _mm256_sub_pd(
            _mm256_cvtps_pd(_mm256_castps256_ps128(vs)),
            _mm256_loadu_pd(y_true.add(i)),
        );
        let d1 = _mm256_sub_pd(
            _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(vs)),
            _mm256_loadu_pd(y_true.add(i + 4)),
        );
        v0 = _mm256_add_pd(v0, _mm256_mul_pd(d0, d0));
        v1 = _mm256_add_pd(v1, _mm256_mul_pd(d1, d1));
        i += 8;
    }
    _mm256_storeu_pd(a0.as_mut_ptr(), v0);
    _mm256_storeu_pd(a1.as_mut_ptr(), v1);
    while i < len {
        let pv = if CLAMP {
            clamp_f32(*y_pred.add(i))
        } else {
            *y_pred.add(i)
        };
        let d = (sigmoid_scalar_f32(sigma * pv) as f64) - *y_true.add(i);
        *tail += d * d;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn acc_bal_sig_sq_f32_to_f64_avx2<const CLAMP: bool>(
    y_true: *const f64,
    y_pred: *const f32,
    len: usize,
    sigma: f32,
    a0: &mut [f64; 4],
    a1: &mut [f64; 4],
    b0: &mut [f64; 4],
    b1: &mut [f64; 4],
    t0: &mut f64,
    t1: &mut f64,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_castps256_ps128, _mm256_cvtps_pd, _mm256_extractf128_ps,
        _mm256_loadu_pd, _mm256_loadu_ps, _mm256_mul_pd, _mm256_mul_ps, _mm256_set1_pd,
        _mm256_set1_ps, _mm256_storeu_pd, _mm256_sub_pd,
    };
    let lo = _mm256_set1_ps(CLAMP_MIN_F32);
    let hi = _mm256_set1_ps(CLAMP_MAX_F32);
    let vsig = _mm256_set1_ps(sigma);
    let vone = _mm256_set1_pd(1.0);
    let mut u0 = _mm256_loadu_pd(a0.as_ptr());
    let mut u1 = _mm256_loadu_pd(a1.as_ptr());
    let mut w0 = _mm256_loadu_pd(b0.as_ptr());
    let mut w1 = _mm256_loadu_pd(b1.as_ptr());
    let mut i = 0usize;
    while i + 8 <= len {
        let mut vp = _mm256_loadu_ps(y_pred.add(i));
        if CLAMP {
            vp = clamp_vec_f32_avx2(vp, lo, hi);
        }
        let vs = sigmoid_vec_f32_avx2(_mm256_mul_ps(vsig, vp));
        let p0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vs));
        let p1 = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(vs));
        let y0 = _mm256_loadu_pd(y_true.add(i));
        let y1 = _mm256_loadu_pd(y_true.add(i + 4));
        let d0 = _mm256_sub_pd(p0, y0);
        let d1 = _mm256_sub_pd(p1, y1);
        let s0 = _mm256_mul_pd(d0, d0);
        let s1 = _mm256_mul_pd(d1, d1);
        w0 = _mm256_add_pd(w0, _mm256_mul_pd(y0, s0));
        w1 = _mm256_add_pd(w1, _mm256_mul_pd(y1, s1));
        u0 = _mm256_add_pd(u0, _mm256_mul_pd(_mm256_sub_pd(vone, y0), s0));
        u1 = _mm256_add_pd(u1, _mm256_mul_pd(_mm256_sub_pd(vone, y1), s1));
        i += 8;
    }
    _mm256_storeu_pd(a0.as_mut_ptr(), u0);
    _mm256_storeu_pd(a1.as_mut_ptr(), u1);
    _mm256_storeu_pd(b0.as_mut_ptr(), w0);
    _mm256_storeu_pd(b1.as_mut_ptr(), w1);
    while i < len {
        let pv = if CLAMP {
            clamp_f32(*y_pred.add(i))
        } else {
            *y_pred.add(i)
        };
        let pr = sigmoid_scalar_f32(sigma * pv) as f64;
        let yt = *y_true.add(i);
        let d = pr - yt;
        let s = d * d;
        *t1 += yt * s;
        *t0 += (1.0 - yt) * s;
        i += 1;
    }
}

/// Evaluates `expr` into `out` (f32) and scores against `y_true` (f64) in a single L1-tiled pass.
pub(crate) fn eval_expr_into_and_score_f32(
    expr: &ExprNode,
    x: &MatrixF32,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp_score: bool,
    scratch: &mut EvalScratchF32,
    out: &mut Vec<f32>,
) -> Result<f64> {
    let n = x.n_rows();
    scratch.clear_ops();
    let slice = scratch.compile_append(expr, x.n_cols(), false)?;
    scratch.ensure_stack(slice.stack_slots());
    out.clear();
    out.reserve(n);

    if !metric.supports_tiled_eval() {
        eval_expr_into_f32(expr, x, false, scratch, out)?;
        return Ok(score_f32_slice(
            out,
            y_true,
            metric,
            clamp_score,
            &mut scratch.f64_buf,
        ));
    }

    let mut acc = TiledFitnessAccF32::new(metric);
    let (ops, stack) = scratch.ops_and_stack();
    #[cfg(target_arch = "x86_64")]
    let used_avx2 = if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            eval_into_and_score_avx2(slice, ops, x, y_true, clamp_score, &mut acc, stack, out);
        }
        true
    } else {
        false
    };
    #[cfg(not(target_arch = "x86_64"))]
    let used_avx2 = false;

    if !used_avx2 {
        let mut start = 0usize;
        while start < n {
            let len = (n - start).min(TILE_F32);
            let p = eval_slice_f32_scalar(slice, ops, x, start, len, stack, true);
            out.extend_from_slice(p);
            if clamp_score {
                acc.push_tile_scalar::<true>(&y_true[start..start + len], p);
            } else {
                acc.push_tile_scalar::<false>(&y_true[start..start + len], p);
            }
            start += len;
        }
    }
    if let Some(score) = acc.finish_fast(n) {
        return Ok(score);
    }
    Ok(score_f32_slice(
        out,
        y_true,
        metric,
        clamp_score,
        &mut scratch.f64_buf,
    ))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_into_and_score_avx2(
    slice: SliceF32,
    ops: &[OpF32],
    x: &MatrixF32,
    y_true: &[f64],
    clamp_score: bool,
    acc: &mut TiledFitnessAccF32,
    stack: &mut [AlignedTileF32],
    out: &mut Vec<f32>,
) {
    let n = x.n_rows();
    let mut start = 0usize;
    while start < n {
        let len = (n - start).min(TILE_F32);
        let p = eval_slice_f32_avx2(slice, ops, x, start, len, stack, true);
        out.extend_from_slice(p);
        if clamp_score {
            acc.push_tile_avx2::<true>(&y_true[start..start + len], p);
        } else {
            acc.push_tile_avx2::<false>(&y_true[start..start + len], p);
        }
        start += len;
    }
}

/// Multi-tree X-tile batched `f32` GP fitness evaluator (with `f64` reduction).
pub(crate) fn eval_batch_prepared_fitness_f32(
    exprs: &[&ExprNode],
    x: &MatrixF32,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    scratch: &mut EvalScratchF32,
) -> Result<Vec<f64>> {
    let n = x.n_rows();
    let n_cols = x.n_cols();
    let mut out = vec![0.0_f64; exprs.len()];
    if exprs.is_empty() {
        return Ok(out);
    }

    if !metric.supports_tiled_eval() {
        let mut pred_f32 = Vec::with_capacity(n);
        for (idx, expr) in exprs.iter().enumerate() {
            eval_expr_into_f32(expr, x, false, scratch, &mut pred_f32)?;
            out[idx] = score_f32_slice(&pred_f32, y_true, metric, false, &mut scratch.f64_buf);
        }
        return Ok(out);
    }

    scratch.clear_ops();
    let mut compiled = Vec::with_capacity(exprs.len());
    let mut max_slots = 1usize;
    for expr in exprs {
        let sl = scratch.compile_append(expr, n_cols, false)?;
        max_slots = max_slots.max(sl.stack_slots());
        compiled.push(sl);
    }
    scratch.ensure_stack(max_slots);

    let mut accs: Vec<TiledFitnessAccF32> = (0..compiled.len())
        .map(|_| TiledFitnessAccF32::new(metric))
        .collect();
    let batch_rows = if n >= 4_096 { 2_048 } else { TILE_F32 };

    let (ops, stack) = scratch.ops_and_stack();
    #[cfg(target_arch = "x86_64")]
    let used_avx2 = if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            eval_batch_f32_avx2(&compiled, ops, x, y_true, batch_rows, &mut accs, stack);
        }
        true
    } else {
        false
    };
    #[cfg(not(target_arch = "x86_64"))]
    let used_avx2 = false;

    if !used_avx2 {
        let mut b_start = 0usize;
        while b_start < n {
            let b_end = (b_start + batch_rows).min(n);
            for (&sl, acc) in compiled.iter().zip(accs.iter_mut()) {
                let mut t = b_start;
                while t < b_end {
                    let len = (b_end - t).min(TILE_F32);
                    let pred = eval_slice_f32_scalar(sl, ops, x, t, len, stack, true);
                    acc.push_tile_scalar::<false>(&y_true[t..t + len], pred);
                    t += len;
                }
            }
            b_start = b_end;
        }
    }

    let mut pred_fallback: Vec<f32> = Vec::new();
    for (idx, acc) in accs.iter().enumerate() {
        if let Some(score) = acc.finish_fast(n) {
            out[idx] = score;
        } else {
            eval_expr_into_f32(exprs[idx], x, false, scratch, &mut pred_fallback)?;
            out[idx] = score_f32_slice(&pred_fallback, y_true, metric, false, &mut scratch.f64_buf);
        }
    }
    Ok(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_batch_f32_avx2(
    compiled: &[SliceF32],
    ops: &[OpF32],
    x: &MatrixF32,
    y_true: &[f64],
    batch_rows: usize,
    accs: &mut [TiledFitnessAccF32],
    stack: &mut [AlignedTileF32],
) {
    let n = x.n_rows();
    let mut b_start = 0usize;
    while b_start < n {
        let b_end = (b_start + batch_rows).min(n);
        for (&sl, acc) in compiled.iter().zip(accs.iter_mut()) {
            let mut t = b_start;
            while t < b_end {
                let len = (b_end - t).min(TILE_F32);
                let pred = eval_slice_f32_avx2(sl, ops, x, t, len, stack, true);
                acc.push_tile_avx2::<false>(&y_true[t..t + len], pred);
                t += len;
            }
        }
        b_start = b_end;
    }
}
