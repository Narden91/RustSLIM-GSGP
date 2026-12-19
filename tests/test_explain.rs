use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use slim_gsgp::explain::{
    explain_slim, explain_slim_on_data, format_expr_infix, format_expr_latex, format_expr_tree,
    format_gp_formula, format_gp_latex, format_slim_formula, format_slim_latex, format_slim_tree,
    simplify_expr, simplify_slim_block, to_slim_dot, FormatOptions, SimplifyMode, SlimExplanation,
};
use slim_gsgp::functions::sigmoid;
use slim_gsgp::gp::GpIndividual;
use slim_gsgp::slim::{slim, SlimBlock, SlimConfig, SlimIndividual};
use slim_gsgp::tree::{create_grow_random_tree, ExprNode, TreeSpec};
use slim_gsgp::types::{
    FitnessKind, FitnessMetric, FunctionOp, Matrix, SlimError, SlimOperator, SlimVersion,
    CLAMP_MAX, CLAMP_MIN,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_json_path(label: &str) -> PathBuf {
    let seq = TEST_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "slim_gsgp_explain_test_{label}_{}_{}.json",
        std::process::id(),
        seq
    ))
}

fn bin(op: FunctionOp, left: ExprNode, right: ExprNode) -> ExprNode {
    ExprNode::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
    }
}

fn assert_values_equal(actual: &[f64], expected: &[f64], ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{ctx}: row {i} expected NaN, got {a:?}");
        } else if e.is_infinite() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{ctx}: row {i} infinity mismatch: actual={a:?}, expected={e:?}"
            );
        } else {
            assert!(
                (a - e).abs() == 0.0,
                "{ctx}: row {i} value mismatch: actual={a:?}, expected={e:?}"
            );
        }
    }
}

fn count_unescaped_quotes(line: &str) -> usize {
    let mut escaped = false;
    let mut count = 0usize;
    for ch in line.chars() {
        if escaped {
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            count += 1;
        }
    }
    count
}

#[test]
fn test_simplify_expr_exact_and_algebraic_adversarial_equivalence() {
    let x0 = ExprNode::Terminal(0);
    let x1 = ExprNode::Terminal(1);

    // 0 / x0 must NEVER be simplified to 0 because |x0| <= 0.001 yields 1.0 under protected div.
    let zero_div_x0 = bin(FunctionOp::Divide, ExprNode::Constant(0.0), x0.clone());
    assert_eq!(
        simplify_expr(&zero_div_x0, SimplifyMode::Exact),
        zero_div_x0
    );
    assert_eq!(
        simplify_expr(&zero_div_x0, SimplifyMode::Algebraic),
        zero_div_x0
    );

    // x0 / c with !(c.abs() > 0.001) simplifies to 1.0 in BOTH Exact and Algebraic (incl. NaN).
    for small in [0.0, -0.0, 0.0005, -0.0005, 0.001, -0.001, f64::NAN] {
        let expr = bin(FunctionOp::Divide, x0.clone(), ExprNode::Constant(small));
        assert_eq!(
            simplify_expr(&expr, SimplifyMode::Exact),
            ExprNode::Constant(1.0)
        );
        assert_eq!(
            simplify_expr(&expr, SimplifyMode::Algebraic),
            ExprNode::Constant(1.0)
        );
    }

    // x0 - x0 -> 0.0 and x0 / x0 -> 1.0 in Algebraic only (exact on all finite inputs).
    let sub_self = bin(FunctionOp::Subtract, x0.clone(), x0.clone());
    assert_eq!(simplify_expr(&sub_self, SimplifyMode::Exact), sub_self);
    assert_eq!(
        simplify_expr(&sub_self, SimplifyMode::Algebraic),
        ExprNode::Constant(0.0)
    );

    let div_self = bin(FunctionOp::Divide, x0.clone(), x0.clone());
    assert_eq!(simplify_expr(&div_self, SimplifyMode::Exact), div_self);
    assert_eq!(
        simplify_expr(&div_self, SimplifyMode::Algebraic),
        ExprNode::Constant(1.0)
    );

    // Zero annihilation in Algebraic only.
    let mul_zero_r = bin(FunctionOp::Multiply, x0.clone(), ExprNode::Constant(0.0));
    let mul_zero_l = bin(FunctionOp::Multiply, ExprNode::Constant(0.0), x0.clone());
    assert_eq!(simplify_expr(&mul_zero_r, SimplifyMode::Exact), mul_zero_r);
    assert_eq!(
        simplify_expr(&mul_zero_r, SimplifyMode::Algebraic),
        ExprNode::Constant(0.0)
    );
    assert_eq!(
        simplify_expr(&mul_zero_l, SimplifyMode::Algebraic),
        ExprNode::Constant(0.0)
    );

    // Exact vs Algebraic on x0 + 0 with |x0| > 1e12:
    // eval(x0 + 0) clamps 1e15 to 1e12, whereas eval(x0) returns 1e15.
    let x0_plus_zero = bin(FunctionOp::Add, x0.clone(), ExprNode::Constant(0.0));
    let exact_x0_plus_zero = simplify_expr(&x0_plus_zero, SimplifyMode::Exact);
    let alg_x0_plus_zero = simplify_expr(&x0_plus_zero, SimplifyMode::Algebraic);
    assert_eq!(exact_x0_plus_zero, x0_plus_zero);
    assert_eq!(alg_x0_plus_zero, x0);

    let x_huge = Matrix::from_rows(&[vec![1e15, -1e15]]).unwrap();
    let orig_huge = x0_plus_zero.eval(&x_huge).unwrap();
    let exact_huge = exact_x0_plus_zero.eval(&x_huge).unwrap();
    let alg_huge = alg_x0_plus_zero.eval(&x_huge).unwrap();
    assert_eq!(orig_huge[0].to_bits(), CLAMP_MAX.to_bits());
    assert_eq!(exact_huge[0].to_bits(), CLAMP_MAX.to_bits());
    assert_eq!(alg_huge[0].to_bits(), 1e15_f64.to_bits());

    // Already-clamped Binary child DOES simplify in Exact mode.
    let sum_plus_zero = bin(
        FunctionOp::Add,
        bin(FunctionOp::Add, x0.clone(), x1.clone()),
        ExprNode::Constant(0.0),
    );
    assert_eq!(
        simplify_expr(&sum_plus_zero, SimplifyMode::Exact),
        bin(FunctionOp::Add, x0.clone(), x1.clone())
    );

    // Non-finite subtree (x0 + NaN) - (x0 + NaN) must not falsely collapse to 0.0.
    let nan_term = bin(FunctionOp::Add, x0.clone(), ExprNode::Constant(f64::NAN));
    let nan_self_sub = bin(FunctionOp::Subtract, nan_term.clone(), nan_term);
    let nan_simp = simplify_expr(&nan_self_sub, SimplifyMode::Algebraic);
    let x_one = Matrix::from_rows(&[vec![1.0, 2.0]]).unwrap();
    assert!(nan_self_sub.eval(&x_one).unwrap()[0].is_nan());
    assert!(nan_simp.eval(&x_one).unwrap()[0].is_nan());

    // Constant folding matches clamped scalar semantics (overflow -> CLAMP_MAX, NaN preserved).
    let overflow_const = bin(
        FunctionOp::Multiply,
        ExprNode::Constant(1e12),
        ExprNode::Constant(10.0),
    );
    assert_eq!(
        simplify_expr(&overflow_const, SimplifyMode::Exact),
        ExprNode::Constant(CLAMP_MAX)
    );
    let nan_const = bin(
        FunctionOp::Add,
        ExprNode::Constant(f64::NAN),
        ExprNode::Constant(1.0),
    );
    assert!(matches!(
        simplify_expr(&nan_const, SimplifyMode::Exact),
        ExprNode::Constant(c) if c.is_nan()
    ));

    // Randomized equivalence across 100 trees on finite + adversarial inputs.
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let funcs = FunctionOp::default_set();
    let consts = [0.0, -0.0, 1.0, -1.0, 0.0005, 0.001, 2.0, -0.5, 1e12];
    let spec = TreeSpec {
        functions: &funcs,
        n_features: 3,
        constants: &consts,
        prob_const: 0.45,
    };

    let mut finite_rows = vec![
        vec![0.0, 0.0, 0.0],
        vec![-0.0, 0.0005, -0.001],
        vec![0.001, 0.002, -0.002],
        vec![1.0, -1.0, 0.5],
        vec![CLAMP_MAX, CLAMP_MIN, 0.0],
    ];
    for _ in 0..20 {
        finite_rows.push(vec![
            rng.gen_range(-100.0..100.0),
            rng.gen_range(-10.0..10.0),
            rng.gen_range(-1.0..1.0),
        ]);
    }
    let x_finite = Matrix::from_rows(&finite_rows).unwrap();

    let x_adv = Matrix::from_rows(&[
        vec![0.0, 0.0005, 1.0],
        vec![1e15, -1e15, 0.0],
        vec![f64::INFINITY, f64::NEG_INFINITY, 2.0],
        vec![f64::NAN, 0.0, -1.0],
        vec![-0.0, f64::NAN, f64::INFINITY],
    ])
    .unwrap();

    for i in 0..100 {
        let tree = create_grow_random_tree(5, &spec, true, &mut rng);
        let s_none = simplify_expr(&tree, SimplifyMode::None);
        let s_exact = simplify_expr(&tree, SimplifyMode::Exact);
        let s_alg = simplify_expr(&tree, SimplifyMode::Algebraic);
        assert_eq!(s_none, tree);

        let y_orig_fin = tree.eval(&x_finite).unwrap();
        let y_exact_fin = s_exact.eval(&x_finite).unwrap();
        let y_alg_fin = s_alg.eval(&x_finite).unwrap();
        assert_values_equal(&y_exact_fin, &y_orig_fin, &format!("tree {i} Exact finite"));
        assert_values_equal(
            &y_alg_fin,
            &y_orig_fin,
            &format!("tree {i} Algebraic finite"),
        );

        let y_orig_adv = tree.eval(&x_adv).unwrap();
        let y_exact_adv = s_exact.eval(&x_adv).unwrap();
        assert_values_equal(
            &y_exact_adv,
            &y_orig_adv,
            &format!("tree {i} Exact adversarial"),
        );
    }
}

#[test]
fn test_expr_formatting_precedence_pdiv_latex_and_tree() {
    let x0 = ExprNode::Terminal(0);
    let x1 = ExprNode::Terminal(1);
    let x2 = ExprNode::Terminal(2);
    let x12 = ExprNode::Terminal(12);

    let unicode_opts = FormatOptions::default();
    let ascii_opts = FormatOptions {
        unicode: false,
        ..FormatOptions::default()
    };

    // Protected division never renders as bare `/`.
    let div_expr = bin(FunctionOp::Divide, x0.clone(), x1.clone());
    assert_eq!(format_expr_infix(&div_expr, &unicode_opts), "x0 ⊘ x1");
    assert_eq!(format_expr_infix(&div_expr, &ascii_opts), "pdiv(x0, x1)");
    assert_eq!(
        format_expr_latex(&div_expr, &unicode_opts),
        "x_0 \\oslash x_1"
    );
    assert!(!format_expr_infix(&div_expr, &unicode_opts).contains('/'));
    assert!(!format_expr_infix(&div_expr, &ascii_opts).contains('/'));
    assert!(!format_expr_latex(&div_expr, &unicode_opts).contains('/'));

    // Negative constant RHS parenthesization and precedence.
    let mul_neg = bin(FunctionOp::Multiply, x0.clone(), ExprNode::Constant(-0.5));
    assert_eq!(format_expr_infix(&mul_neg, &unicode_opts), "x0 · (-0.5)");
    assert_eq!(format_expr_infix(&mul_neg, &ascii_opts), "x0 * (-0.5)");
    assert_eq!(
        format_expr_latex(&mul_neg, &unicode_opts),
        "x_0 \\cdot (-0.5)"
    );

    // Precedence: `(x0 + x1) · (x2 - x0)`, `x0 · (x1 ⊘ x2)`, `x0 - (x1 - x2)`.
    let prod_sums = bin(
        FunctionOp::Multiply,
        bin(FunctionOp::Add, x0.clone(), x1.clone()),
        bin(FunctionOp::Subtract, x2.clone(), x0.clone()),
    );
    assert_eq!(
        format_expr_infix(&prod_sums, &unicode_opts),
        "(x0 + x1) · (x2 - x0)"
    );

    let mul_div = bin(
        FunctionOp::Multiply,
        x0.clone(),
        bin(FunctionOp::Divide, x1.clone(), x2.clone()),
    );
    assert_eq!(format_expr_infix(&mul_div, &unicode_opts), "x0 · (x1 ⊘ x2)");
    assert_eq!(
        format_expr_infix(&mul_div, &ascii_opts),
        "x0 * pdiv(x1, x2)"
    );
    assert_eq!(
        format_expr_latex(&mul_div, &unicode_opts),
        "x_0 \\cdot (x_1 \\oslash x_2)"
    );

    let sub_right = bin(
        FunctionOp::Subtract,
        x0.clone(),
        bin(FunctionOp::Subtract, x1.clone(), x2.clone()),
    );
    assert_eq!(
        format_expr_infix(&sub_right, &unicode_opts),
        "x0 - (x1 - x2)"
    );

    // Multi-digit index and escaped custom feature names in LaTeX.
    assert_eq!(format_expr_latex(&x12, &unicode_opts), "x_{12}");
    let named_opts = FormatOptions {
        feature_names: Some(&["Cement", "water_ratio_%"]),
        ..FormatOptions::default()
    };
    let named_expr = bin(FunctionOp::Add, x0.clone(), x1.clone());
    assert_eq!(
        format_expr_infix(&named_expr, &named_opts),
        "Cement + water_ratio_%"
    );
    assert_eq!(
        format_expr_latex(&named_expr, &named_opts),
        "\\mathrm{Cement} + \\mathrm{water\\_ratio\\_\\%}"
    );

    // Hierarchical tree view in Unicode and ASCII.
    let tree_expr = bin(
        FunctionOp::Divide,
        bin(FunctionOp::Add, x0.clone(), ExprNode::Constant(2.5)),
        x1.clone(),
    );
    assert_eq!(
        format_expr_tree(&tree_expr, &unicode_opts),
        "⊘\n├── +\n│   ├── x0\n│   └── 2.5\n└── x1"
    );
    assert_eq!(
        format_expr_tree(&tree_expr, &ascii_opts),
        "pdiv\n|-- +\n|   |-- x0\n|   \\-- 2.5\n\\-- x1"
    );

    // GP formatting reuses expression formatters cleanly.
    let gp_ind = GpIndividual::from_expr(div_expr);
    assert_eq!(format_gp_formula(&gp_ind, &unicode_opts), "x0 ⊘ x1");
    assert_eq!(format_gp_formula(&gp_ind, &ascii_opts), "pdiv(x0, x1)");
    assert_eq!(format_gp_latex(&gp_ind, &unicode_opts), "x_0 \\oslash x_1");
}

#[test]
fn test_all_six_slim_variants_snapshots_and_numerical_wrapper_parity() {
    let base_expr = bin(
        FunctionOp::Add,
        ExprNode::Terminal(0),
        ExprNode::Constant(1.0),
    );
    let t1 = bin(
        FunctionOp::Divide,
        ExprNode::Terminal(0),
        ExprNode::Terminal(1),
    );
    let t2 = ExprNode::Terminal(1);

    let unicode_opts = FormatOptions::default();
    let ascii_opts = FormatOptions {
        unicode: false,
        ..FormatOptions::default()
    };
    let named_opts = FormatOptions {
        feature_names: Some(&["Cement", "Water_Ratio"]),
        ..FormatOptions::default()
    };

    let x = Matrix::from_rows(&[
        vec![2.0, 0.5],
        vec![-1.5, 0.0],
        vec![0.0, 0.0005],
        vec![3.5, -2.0],
    ])
    .unwrap();
    let t1_raw = t1.eval(&x).unwrap();
    let t2_raw = t2.eval(&x).unwrap();

    // 1. SLIM+SIG2 (positive & negative ms)
    let plus_sig2_block = SlimBlock::TwoTreeDelta {
        tree1: t1.clone(),
        tree2: t2.clone(),
        ms: 0.5,
        operator: SlimOperator::Sum,
    };
    let ind_plus_sig2 = SlimIndividual::try_from_blocks(
        SlimVersion::PlusSig2,
        vec![SlimBlock::Base(base_expr.clone()), plus_sig2_block.clone()],
    )
    .unwrap();
    assert_eq!(
        format_slim_formula(&ind_plus_sig2, &unicode_opts).unwrap(),
        "x0 + 1 + 0.5 · (σ(x0 ⊘ x1) - σ(x1))"
    );
    assert_eq!(
        format_slim_formula(&ind_plus_sig2, &ascii_opts).unwrap(),
        "x0 + 1 + 0.5 * (sigmoid(pdiv(x0, x1)) - sigmoid(x1))"
    );
    assert_eq!(
        format_slim_latex(&ind_plus_sig2, &named_opts).unwrap(),
        "\\mathrm{Cement} + 1 + 0.5 \\cdot (\\sigma(\\mathrm{Cement} \\oslash \\mathrm{Water\\_Ratio}) - \\sigma(\\mathrm{Water\\_Ratio}))"
    );

    let ind_plus_sig2_neg = SlimIndividual::try_from_blocks(
        SlimVersion::PlusSig2,
        vec![
            SlimBlock::Base(base_expr.clone()),
            SlimBlock::TwoTreeDelta {
                tree1: t1.clone(),
                tree2: t2.clone(),
                ms: -0.25,
                operator: SlimOperator::Sum,
            },
        ],
    )
    .unwrap();
    let neg_formula = format_slim_formula(&ind_plus_sig2_neg, &unicode_opts).unwrap();
    assert_eq!(neg_formula, "x0 + 1 - 0.25 · (σ(x0 ⊘ x1) - σ(x1))");
    assert!(!neg_formula.contains("+ -"));
    assert_eq!(
        format_slim_latex(&ind_plus_sig2_neg, &unicode_opts).unwrap(),
        "x_0 + 1 - 0.25 \\cdot (\\sigma(x_0 \\oslash x_1) - \\sigma(x_1))"
    );

    // 2. SLIM*SIG2 (base parenthesized when blocks.len() > 1, unparenthesized when blocks.len() == 1)
    let mul_sig2_base_only = SlimIndividual::try_from_blocks(
        SlimVersion::MulSig2,
        vec![SlimBlock::Base(base_expr.clone())],
    )
    .unwrap();
    assert_eq!(
        format_slim_formula(&mul_sig2_base_only, &unicode_opts).unwrap(),
        "x0 + 1"
    );

    let mul_sig2_block = SlimBlock::TwoTreeDelta {
        tree1: t1.clone(),
        tree2: t2.clone(),
        ms: -0.25,
        operator: SlimOperator::Mul,
    };
    let ind_mul_sig2 = SlimIndividual::try_from_blocks(
        SlimVersion::MulSig2,
        vec![SlimBlock::Base(base_expr.clone()), mul_sig2_block.clone()],
    )
    .unwrap();
    assert_eq!(
        format_slim_formula(&ind_mul_sig2, &unicode_opts).unwrap(),
        "(x0 + 1) · (1 - 0.25 · (σ(x0 ⊘ x1) - σ(x1)))"
    );
    assert_eq!(
        format_slim_latex(&ind_mul_sig2, &unicode_opts).unwrap(),
        "(x_0 + 1) \\cdot (1 - 0.25 \\cdot (\\sigma(x_0 \\oslash x_1) - \\sigma(x_1)))"
    );

    // 3. SLIM+SIG1
    let plus_sig1_block = SlimBlock::OneTreeDelta {
        tree: t1.clone(),
        ms: 0.5,
        operator: SlimOperator::Sum,
        sigmoid: true,
    };
    let ind_plus_sig1 = SlimIndividual::try_from_blocks(
        SlimVersion::PlusSig1,
        vec![SlimBlock::Base(base_expr.clone()), plus_sig1_block.clone()],
    )
    .unwrap();
    assert_eq!(
        format_slim_formula(&ind_plus_sig1, &unicode_opts).unwrap(),
        "x0 + 1 + 0.5 · (2·σ(x0 ⊘ x1) - 1)"
    );
    assert_eq!(
        format_slim_formula(&ind_plus_sig1, &ascii_opts).unwrap(),
        "x0 + 1 + 0.5 * (2*sigmoid(pdiv(x0, x1)) - 1)"
    );
    assert_eq!(
        format_slim_latex(&ind_plus_sig1, &unicode_opts).unwrap(),
        "x_0 + 1 + 0.5 \\cdot (2\\sigma(x_0 \\oslash x_1) - 1)"
    );

    // 4. SLIM*SIG1
    let mul_sig1_block = SlimBlock::OneTreeDelta {
        tree: t1.clone(),
        ms: 0.5,
        operator: SlimOperator::Mul,
        sigmoid: true,
    };
    let ind_mul_sig1 = SlimIndividual::try_from_blocks(
        SlimVersion::MulSig1,
        vec![SlimBlock::Base(base_expr.clone()), mul_sig1_block.clone()],
    )
    .unwrap();
    assert_eq!(
        format_slim_formula(&ind_mul_sig1, &unicode_opts).unwrap(),
        "(x0 + 1) · (1 + 0.5 · (2·σ(x0 ⊘ x1) - 1))"
    );
    assert_eq!(
        format_slim_latex(&ind_mul_sig1, &unicode_opts).unwrap(),
        "(x_0 + 1) \\cdot (1 + 0.5 \\cdot (2\\sigma(x_0 \\oslash x_1) - 1))"
    );

    // 5. SLIM+ABS (uses exact `/` for `2 / (1 + |T|)` while inner divide remains `⊘` / `pdiv`)
    let plus_abs_block = SlimBlock::OneTreeDelta {
        tree: t1.clone(),
        ms: 0.5,
        operator: SlimOperator::Sum,
        sigmoid: false,
    };
    let ind_plus_abs = SlimIndividual::try_from_blocks(
        SlimVersion::PlusAbs,
        vec![SlimBlock::Base(base_expr.clone()), plus_abs_block.clone()],
    )
    .unwrap();
    assert_eq!(
        format_slim_formula(&ind_plus_abs, &unicode_opts).unwrap(),
        "x0 + 1 + 0.5 · (1 - 2 / (1 + |x0 ⊘ x1|))"
    );
    assert_eq!(
        format_slim_formula(&ind_plus_abs, &ascii_opts).unwrap(),
        "x0 + 1 + 0.5 * (1 - 2 / (1 + |pdiv(x0, x1)|))"
    );
    assert_eq!(
        format_slim_latex(&ind_plus_abs, &unicode_opts).unwrap(),
        "x_0 + 1 + 0.5 \\cdot \\left(1 - \\frac{2}{1 + |x_0 \\oslash x_1|}\\right)"
    );

    // 6. SLIM*ABS
    let mul_abs_block = SlimBlock::OneTreeDelta {
        tree: t1,
        ms: -0.25,
        operator: SlimOperator::Mul,
        sigmoid: false,
    };
    let ind_mul_abs = SlimIndividual::try_from_blocks(
        SlimVersion::MulAbs,
        vec![SlimBlock::Base(base_expr), mul_abs_block.clone()],
    )
    .unwrap();
    assert_eq!(
        format_slim_formula(&ind_mul_abs, &unicode_opts).unwrap(),
        "(x0 + 1) · (1 - 0.25 · (1 - 2 / (1 + |x0 ⊘ x1|)))"
    );
    assert_eq!(
        format_slim_latex(&ind_mul_abs, &unicode_opts).unwrap(),
        "(x_0 + 1) \\cdot (1 - 0.25 \\cdot \\left(1 - \\frac{2}{1 + |x_0 \\oslash x_1|}\\right))"
    );

    // Numerical wrapper parity against SlimBlock::eval across all 6 variants + simplify_slim_block.
    let cases: [(&str, SlimBlock, Vec<f64>); 6] = [
        (
            "SLIM+SIG2",
            plus_sig2_block,
            t1_raw
                .iter()
                .zip(t2_raw.iter())
                .map(|(&a, &b)| 0.5 * (sigmoid(a) - sigmoid(b)))
                .collect(),
        ),
        (
            "SLIM*SIG2",
            mul_sig2_block,
            t1_raw
                .iter()
                .zip(t2_raw.iter())
                .map(|(&a, &b)| 1.0 - 0.25 * (sigmoid(a) - sigmoid(b)))
                .collect(),
        ),
        (
            "SLIM+SIG1",
            plus_sig1_block,
            t1_raw
                .iter()
                .map(|&a| 0.5 * (2.0 * sigmoid(a) - 1.0))
                .collect(),
        ),
        (
            "SLIM*SIG1",
            mul_sig1_block,
            t1_raw
                .iter()
                .map(|&a| 1.0 + 0.5 * (2.0 * sigmoid(a) - 1.0))
                .collect(),
        ),
        (
            "SLIM+ABS",
            plus_abs_block,
            t1_raw
                .iter()
                .map(|&a| 0.5 * (1.0 - 2.0 / (1.0 + a.abs())))
                .collect(),
        ),
        (
            "SLIM*ABS",
            mul_abs_block,
            t1_raw
                .iter()
                .map(|&a| 1.0 - 0.25 * (1.0 - 2.0 / (1.0 + a.abs())))
                .collect(),
        ),
    ];

    for (name, block, expected) in cases {
        let actual = block.eval(&x).unwrap();
        let simplified_eval = simplify_slim_block(&block, SimplifyMode::Algebraic)
            .eval(&x)
            .unwrap();
        for i in 0..expected.len() {
            assert!(
                (actual[i] - expected[i]).abs() < 1e-12,
                "{name} wrapper mismatch at row {i}: actual={}, expected={}",
                actual[i],
                expected[i]
            );
            assert_eq!(
                simplified_eval[i].to_bits(),
                actual[i].to_bits(),
                "{name} simplified eval mismatch at row {i}"
            );
        }
    }
}

#[test]
fn test_explain_slim_on_data_exact_loo_and_cumulative_parity() {
    let x = Matrix::from_rows(&[
        vec![1.0, 2.0, -1.0],
        vec![2.0, -1.0, 0.5],
        vec![3.0, 0.5, 2.0],
        vec![-1.5, 3.0, -0.5],
        vec![0.5, 1.5, 1.0],
        vec![-2.0, -0.5, 3.0],
    ])
    .unwrap();
    let y = vec![2.5, 1.0, 5.5, 0.2, 2.2, -1.5];

    let base = SlimBlock::Base(bin(
        FunctionOp::Add,
        ExprNode::Terminal(0),
        ExprNode::Constant(0.5),
    ));

    // Verify exact LOO and cumulative parity for both SLIM+SIG2 and SLIM*SIG2 (RMSE, minimize).
    for (version, op) in [
        (SlimVersion::PlusSig2, SlimOperator::Sum),
        (SlimVersion::MulSig2, SlimOperator::Mul),
    ] {
        let b1 = SlimBlock::TwoTreeDelta {
            tree1: ExprNode::Terminal(1),
            tree2: ExprNode::Terminal(2),
            ms: 0.8,
            operator: op,
        };
        // Algebraically degenerate delta: t1 = x0 + 0, t2 = x0 => identical after Algebraic simplify.
        let b2_deg = SlimBlock::TwoTreeDelta {
            tree1: bin(
                FunctionOp::Add,
                ExprNode::Terminal(0),
                ExprNode::Constant(0.0),
            ),
            tree2: ExprNode::Terminal(0),
            ms: 0.4,
            operator: op,
        };
        let b3 = SlimBlock::TwoTreeDelta {
            tree1: bin(
                FunctionOp::Multiply,
                ExprNode::Terminal(0),
                ExprNode::Terminal(2),
            ),
            tree2: ExprNode::Constant(0.25),
            ms: -0.35,
            operator: op,
        };
        let blocks = vec![base.clone(), b1, b2_deg, b3];
        let mut ind = SlimIndividual::try_from_blocks(version, blocks.clone()).unwrap();
        let metric = FitnessMetric::from(FitnessKind::Rmse);
        let opts = FormatOptions::default();

        let eval_fit = ind.evaluate(&metric, &x, &y, false).unwrap();
        let exp = explain_slim_on_data(&ind, &x, &y, &metric, true, &opts).unwrap();

        assert_eq!(exp.blocks.len(), 4);
        assert_eq!(exp.metric_name.as_deref(), Some("rmse"));
        assert_eq!(exp.minimization, Some(true));
        assert_eq!(exp.n_samples, Some(y.len()));

        // Last cumulative fitness and full_fitness are bit-exact with SlimIndividual::evaluate.
        let last_cum = exp.blocks[3]
            .contribution
            .as_ref()
            .unwrap()
            .cumulative_fitness;
        assert_eq!(last_cum.to_bits(), eval_fit.to_bits());
        assert_eq!(exp.full_fitness.unwrap().to_bits(), eval_fit.to_bits());

        // Block 0 has no marginal improvement or LOO.
        let c0 = exp.blocks[0].contribution.as_ref().unwrap();
        assert!(c0.marginal_improvement.is_none());
        assert!(c0.loo_fitness.is_none());
        assert!(c0.loo_fitness_degradation.is_none());
        assert!(c0.step_output_rms > 0.0);

        // Block 2 is degenerate: zero step shift and zero LOO degradation.
        assert!(exp.blocks[2].is_degenerate);
        let c2 = exp.blocks[2].contribution.as_ref().unwrap();
        assert_eq!(c2.step_output_rms.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            c2.loo_fitness_degradation.unwrap().to_bits(),
            0.0_f64.to_bits()
        );

        // Exact LOO bit-parity against SlimIndividual::from_blocks without block k.
        for k in 1..blocks.len() {
            let mut sub_blocks = Vec::with_capacity(blocks.len() - 1);
            sub_blocks.extend_from_slice(&blocks[..k]);
            sub_blocks.extend_from_slice(&blocks[k + 1..]);
            let mut sub_ind = SlimIndividual::from_blocks(version, sub_blocks);
            let expected_loo = sub_ind.evaluate(&metric, &x, &y, false).unwrap();

            let contrib = exp.blocks[k].contribution.as_ref().unwrap();
            assert_eq!(
                contrib.loo_fitness.unwrap().to_bits(),
                expected_loo.to_bits(),
                "{version} block {k} LOO fitness mismatch"
            );
            let expected_degr = expected_loo - eval_fit;
            assert_eq!(
                contrib.loo_fitness_degradation.unwrap().to_bits(),
                expected_degr.to_bits(),
                "{version} block {k} LOO degradation mismatch"
            );
        }

        // Verify FeatureUsage ordering and share sum.
        for pair in exp.features.windows(2) {
            assert!(
                pair[0].total_count > pair[1].total_count
                    || (pair[0].total_count == pair[1].total_count
                        && pair[0].feature_index < pair[1].feature_index)
            );
        }
        let share_sum: f64 = exp.features.iter().map(|f| f.usage_share).sum();
        assert!((share_sum - 1.0).abs() < 1e-12);
    }

    // Verify maximization direction signs (R^2, minimization = false) and ms == 0.0 degeneracy.
    let b_helpful = SlimBlock::OneTreeDelta {
        tree: ExprNode::Terminal(1),
        ms: 1.0,
        operator: SlimOperator::Sum,
        sigmoid: true,
    };
    let b_zero_ms = SlimBlock::OneTreeDelta {
        tree: ExprNode::Terminal(2),
        ms: 0.0,
        operator: SlimOperator::Sum,
        sigmoid: true,
    };
    let ind_r2 =
        SlimIndividual::try_from_blocks(SlimVersion::PlusSig1, vec![base, b_helpful, b_zero_ms])
            .unwrap();
    let r2_metric = FitnessMetric::from(FitnessKind::R2);
    let exp_r2 = explain_slim_on_data(
        &ind_r2,
        &x,
        &y,
        &r2_metric,
        false,
        &FormatOptions::default(),
    )
    .unwrap();
    // A contradictory direction would silently flip every improvement sign.
    for (metric, minimization) in [(FitnessKind::Rmse, false), (FitnessKind::R2, true)] {
        assert!(explain_slim_on_data(
            &ind_r2,
            &x,
            &y,
            &FitnessMetric::from(metric),
            minimization,
            &FormatOptions::default(),
        )
        .is_err());
    }
    let c0 = exp_r2.blocks[0].contribution.as_ref().unwrap();
    let c1 = exp_r2.blocks[1].contribution.as_ref().unwrap();
    assert_eq!(
        c1.marginal_improvement.unwrap().to_bits(),
        (c1.cumulative_fitness - c0.cumulative_fitness).to_bits()
    );
    assert_eq!(
        c1.loo_fitness_degradation.unwrap().to_bits(),
        (exp_r2.full_fitness.unwrap() - c1.loo_fitness.unwrap()).to_bits()
    );
    assert!(exp_r2.blocks[2].is_degenerate);
    assert_eq!(
        exp_r2.blocks[2]
            .contribution
            .as_ref()
            .unwrap()
            .step_output_rms
            .to_bits(),
        0.0_f64.to_bits()
    );

    // Evolved SLIM elite + report legend + tree legend + JSON roundtrip.
    let cfg = SlimConfig {
        slim_version: SlimVersion::PlusSig2,
        pop_size: 16,
        n_iter: 4,
        init_depth: 3,
        max_depth: Some(10),
        p_inflate: 0.7,
        seed: 7,
        ..SlimConfig::default()
    };
    let elite = slim(&x, &y, None, None, &cfg).unwrap();
    let exp_elite = explain_slim_on_data(
        &elite,
        &x,
        &y,
        &FitnessMetric::from(FitnessKind::Rmse),
        true,
        &FormatOptions::default(),
    )
    .unwrap();

    let report_u = exp_elite.format_report(true);
    let report_a = exp_elite.format_report(false);
    assert!(report_u.contains("0.001"));
    assert!(report_u.contains("[-1e12, 1e12]"));
    assert!(report_a.contains("pdiv"));
    assert!(report_a.contains("[-1e12, 1e12]"));

    let tree_u = format_slim_tree(&elite, &FormatOptions::default()).unwrap();
    let tree_a = format_slim_tree(
        &elite,
        &FormatOptions {
            unicode: false,
            ..FormatOptions::default()
        },
    )
    .unwrap();
    assert!(tree_u.contains("0.001") && tree_u.contains("[-1e12, 1e12]"));
    assert!(tree_a.contains("pdiv") && tree_a.contains("[-1e12, 1e12]"));
    assert!(tree_a.is_ascii());

    let pretty = exp_elite.to_json_pretty().unwrap();
    let parsed: SlimExplanation = serde_json::from_str(&pretty).unwrap();
    assert_eq!(parsed.version, exp_elite.version);
    assert_eq!(parsed.formula, exp_elite.formula);
    assert_eq!(parsed.latex, exp_elite.latex);
    assert_eq!(
        parsed.complexity.total_nodes,
        exp_elite.complexity.total_nodes
    );
    assert_eq!(parsed.blocks.len(), exp_elite.blocks.len());
    assert!(
        (parsed.full_fitness.unwrap() - exp_elite.full_fitness.unwrap()).abs() <= 1e-15,
        "JSON float roundtrip drifted: {:?} vs {:?}",
        parsed.full_fitness,
        exp_elite.full_fitness
    );

    let path = temp_json_path("roundtrip");
    exp_elite.save_json(&path).unwrap();
    let disk_json = fs::read_to_string(&path).unwrap();
    let _ = fs::remove_file(&path);
    let from_disk: SlimExplanation = serde_json::from_str(&disk_json).unwrap();
    assert_eq!(from_disk, parsed);
}

#[test]
fn test_complexity_invariance_across_simplify_modes() {
    let redundant_base = bin(
        FunctionOp::Add,
        bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Constant(0.0),
        ),
        bin(
            FunctionOp::Subtract,
            ExprNode::Terminal(1),
            ExprNode::Terminal(1),
        ),
    );
    let redundant_t = bin(
        FunctionOp::Multiply,
        bin(
            FunctionOp::Add,
            ExprNode::Constant(2.0),
            ExprNode::Constant(3.0),
        ),
        bin(
            FunctionOp::Multiply,
            ExprNode::Terminal(2),
            ExprNode::Constant(1.0),
        ),
    );
    let ind = SlimIndividual::try_from_blocks(
        SlimVersion::PlusSig1,
        vec![
            SlimBlock::Base(redundant_base),
            SlimBlock::OneTreeDelta {
                tree: redundant_t,
                ms: 0.5,
                operator: SlimOperator::Sum,
                sigmoid: true,
            },
        ],
    )
    .unwrap();

    let exp_none = explain_slim(
        &ind,
        &FormatOptions {
            simplify: SimplifyMode::None,
            ..FormatOptions::default()
        },
    )
    .unwrap();
    let exp_exact = explain_slim(
        &ind,
        &FormatOptions {
            simplify: SimplifyMode::Exact,
            ..FormatOptions::default()
        },
    )
    .unwrap();
    let exp_alg = explain_slim(
        &ind,
        &FormatOptions {
            simplify: SimplifyMode::Algebraic,
            ..FormatOptions::default()
        },
    )
    .unwrap();

    assert_eq!(exp_none.complexity, exp_exact.complexity);
    assert_eq!(exp_exact.complexity, exp_alg.complexity);
    assert_eq!(exp_none.features, exp_exact.features);
    assert_eq!(exp_exact.features, exp_alg.features);
    assert!(exp_alg.complexity.raw_expr_nodes > exp_alg.complexity.simplified_expr_nodes);
    assert!(exp_alg.complexity.redundancy_ratio > 0.0);
    assert_ne!(exp_none.formula, exp_alg.formula);
}

#[test]
fn test_depth_1000_linear_chain_stack_safety() {
    // Build a depth-1000 left-leaning chain and right-leaning chain iteratively.
    let mut left_chain = ExprNode::Terminal(0);
    let mut right_chain = ExprNode::Terminal(1);
    for step in 0..1000usize {
        let op = match step % 4 {
            0 => FunctionOp::Add,
            1 => FunctionOp::Subtract,
            2 => FunctionOp::Multiply,
            _ => FunctionOp::Divide,
        };
        left_chain = bin(op, left_chain, ExprNode::Constant(2.0));
        right_chain = bin(op, ExprNode::Constant(2.0), right_chain);
    }
    assert_eq!(left_chain.depth(), 1001);
    assert_eq!(right_chain.depth(), 1001);

    let unicode_opts = FormatOptions::default();
    let ascii_opts = FormatOptions {
        unicode: false,
        ..FormatOptions::default()
    };

    for chain in [&left_chain, &right_chain] {
        let s_none = simplify_expr(chain, SimplifyMode::None);
        let s_exact = simplify_expr(chain, SimplifyMode::Exact);
        let s_alg = simplify_expr(chain, SimplifyMode::Algebraic);
        assert_eq!(s_none.depth(), 1001);
        assert!(s_exact.depth() >= 1);
        assert!(s_alg.depth() >= 1);

        let infix_u = format_expr_infix(chain, &unicode_opts);
        let infix_a = format_expr_infix(chain, &ascii_opts);
        let latex = format_expr_latex(chain, &unicode_opts);
        let tree_u = format_expr_tree(chain, &unicode_opts);
        let tree_a = format_expr_tree(chain, &ascii_opts);
        assert!(!infix_u.is_empty());
        assert!(!infix_a.is_empty());
        assert!(!latex.is_empty());
        assert!(tree_u.lines().count() > 1000);
        assert!(tree_a.lines().count() > 1000);
    }

    let deep_ind = SlimIndividual::try_from_blocks(
        SlimVersion::PlusSig2,
        vec![
            SlimBlock::Base(left_chain),
            SlimBlock::TwoTreeDelta {
                tree1: right_chain,
                tree2: ExprNode::Terminal(0),
                ms: 0.25,
                operator: SlimOperator::Sum,
            },
        ],
    )
    .unwrap();

    assert!(!format_slim_formula(&deep_ind, &unicode_opts)
        .unwrap()
        .is_empty());
    assert!(!format_slim_latex(&deep_ind, &unicode_opts)
        .unwrap()
        .is_empty());
    assert!(!format_slim_tree(&deep_ind, &unicode_opts)
        .unwrap()
        .is_empty());
    assert!(!to_slim_dot(&deep_ind, &unicode_opts, true)
        .unwrap()
        .is_empty());
    let exp = explain_slim(&deep_ind, &unicode_opts).unwrap();
    assert_eq!(exp.complexity.n_blocks, 2);
}

#[test]
fn test_dot_adversarial_feature_name_escaping() {
    let names = ["a<b>c", "d\"e\\f", "g{h}|i&j\nk"];
    let opts = FormatOptions {
        feature_names: Some(&names),
        ..FormatOptions::default()
    };

    let base = bin(
        FunctionOp::Add,
        ExprNode::Terminal(0),
        bin(
            FunctionOp::Divide,
            ExprNode::Terminal(1),
            ExprNode::Terminal(2),
        ),
    );
    let ind = SlimIndividual::try_from_blocks(
        SlimVersion::PlusSig1,
        vec![
            SlimBlock::Base(base),
            SlimBlock::OneTreeDelta {
                tree: ExprNode::Terminal(2),
                ms: 0.5,
                operator: SlimOperator::Sum,
                sigmoid: true,
            },
        ],
    )
    .unwrap();

    for expand in [false, true] {
        let dot = to_slim_dot(&ind, &opts, expand).unwrap();
        assert!(dot.starts_with("digraph slim_model {"));
        assert!(dot.ends_with('}'));
        assert!(dot.contains("a\\<b\\>c"));
        assert!(dot.contains("d\\\"e\\\\f"));
        assert!(dot.contains("g\\{h\\}\\|i&j\\nk"));
        assert!(!dot.contains("a<b>c"));
        assert!(!dot.contains("d\"e\\f"));

        for (line_no, line) in dot.lines().enumerate() {
            assert_eq!(
                count_unescaped_quotes(line) % 2,
                0,
                "unbalanced quotes on DOT line {line_no}: {line}"
            );
        }
    }
}

#[test]
fn test_explain_error_handling() {
    let x = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]]).unwrap();
    let y = vec![3.0, 7.0, 11.0];
    let metric = FitnessMetric::from(FitnessKind::Rmse);
    let opts = FormatOptions::default();

    // 1. reconstruct = false -> SlimError::PredictionUnavailable across all SLIM entry points.
    let cfg = SlimConfig {
        pop_size: 8,
        n_iter: 2,
        init_depth: 2,
        max_depth: Some(8),
        reconstruct: false,
        seed: 11,
        ..SlimConfig::default()
    };
    let no_blocks = slim(&x, &y, None, None, &cfg).unwrap();
    assert!(no_blocks.blocks.is_none());
    assert!(matches!(
        format_slim_formula(&no_blocks, &opts),
        Err(SlimError::PredictionUnavailable(_))
    ));
    assert!(matches!(
        format_slim_latex(&no_blocks, &opts),
        Err(SlimError::PredictionUnavailable(_))
    ));
    assert!(matches!(
        format_slim_tree(&no_blocks, &opts),
        Err(SlimError::PredictionUnavailable(_))
    ));
    assert!(matches!(
        to_slim_dot(&no_blocks, &opts, false),
        Err(SlimError::PredictionUnavailable(_))
    ));
    assert!(matches!(
        explain_slim(&no_blocks, &opts),
        Err(SlimError::PredictionUnavailable(_))
    ));
    assert!(matches!(
        explain_slim_on_data(&no_blocks, &x, &y, &metric, true, &opts),
        Err(SlimError::PredictionUnavailable(_))
    ));

    // 2. Shape mismatch (x rows != y len).
    let ind = SlimIndividual::try_from_blocks(
        SlimVersion::PlusSig2,
        vec![SlimBlock::Base(ExprNode::Terminal(0))],
    )
    .unwrap()
    .with_n_features(2);
    assert!(matches!(
        explain_slim_on_data(&ind, &x, &[1.0], &metric, true, &opts),
        Err(SlimError::ShapeMismatch { .. })
    ));

    // 3. n_features mismatch matches SlimIndividual::predict error exactly.
    let x_wrong_cols = Matrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
    let pred_err = ind.predict(&x_wrong_cols).unwrap_err();
    let explain_err =
        explain_slim_on_data(&ind, &x_wrong_cols, &[1.0, 2.0], &metric, true, &opts).unwrap_err();
    assert_eq!(explain_err, pred_err);

    // 4. Out-of-bounds terminal index returns InvalidInput.
    let oob_ind = SlimIndividual::try_from_blocks(
        SlimVersion::PlusSig2,
        vec![SlimBlock::Base(ExprNode::Terminal(5))],
    )
    .unwrap();
    assert!(matches!(
        explain_slim_on_data(&oob_ind, &x, &y, &metric, true, &opts),
        Err(SlimError::InvalidInput(_))
    ));
}
