//! Numerical checks against fixed double-precision results.

use slim_gsgp::diversity::{gsgp_pop_div_from_vectors, niche_entropy};
use slim_gsgp::fitness::{mae, mae_int, mse, r2_score, rmse, signed_errors};
use slim_gsgp::gp::GpIndividual;
use slim_gsgp::gsgp::{
    geometric_crossover_semantics, product_one_tree_mutation_semantics,
    product_two_trees_mutation_semantics, standard_geometric_mutation_semantics,
    standard_one_tree_mutation_semantics, GsgpNode, GsgpTree,
};
use slim_gsgp::slim::{SlimBlock, SlimIndividual};
use slim_gsgp::{ExprNode, FunctionOp, Matrix, SlimOperator, SlimVersion};
use std::sync::Arc;

fn bin(op: FunctionOp, left: ExprNode, right: ExprNode) -> ExprNode {
    ExprNode::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
    }
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:?}, expected={expected:?}, diff={diff:e} > tol={tol:e}"
    );
}

fn assert_slice_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} != {})",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_close(a, e, tol, &format!("{label}[{i}]"));
    }
}

fn gsgp_slim_matrix() -> Matrix {
    Matrix::from_rows(&[
        vec![2.0, 4.0, -1.5],
        vec![-3.0, 0.0005, 2.5],
        vec![0.5, -2.0, 0.0],
        vec![1.25, 3.5, 1.0],
        vec![-1.0, 0.001, -2.0],
    ])
    .unwrap()
}

#[test]
fn test_parity_gp_tree_eval_clamping_metadata_and_representation() {
    let x_gp = Matrix::from_rows(&[
        vec![3.5, 4.0, 2.0],
        vec![-2.0, 7.0, 0.0],
        vec![1.5, 9.0, 0.001],
        vec![0.0, -5.0, -0.001],
        vec![-4.25, 3.0, -0.002],
        vec![2.25, -8.0, 0.0005],
    ])
    .unwrap();

    // ('add', ('multiply', ('subtract', 'x0', 'constant__1'), ('divide', 'x1', 'x2')), 'constant_2')
    let tree1 = bin(
        FunctionOp::Add,
        bin(
            FunctionOp::Multiply,
            bin(
                FunctionOp::Subtract,
                ExprNode::Terminal(0),
                ExprNode::Constant(-1.0),
            ),
            bin(
                FunctionOp::Divide,
                ExprNode::Terminal(1),
                ExprNode::Terminal(2),
            ),
        ),
        ExprNode::Constant(2.0),
    );
    let ind1 = GpIndividual::from_expr(tree1);

    let expected_eval1 = [11.0, 1.0, 4.5, 3.0, 4877.0, 5.25];
    assert_slice_close(
        &ind1.predict(&x_gp).unwrap(),
        &expected_eval1,
        1e-12,
        "gp_tree1",
    );
    assert_eq!(ind1.depth, 4);
    assert_eq!(ind1.node_count, 9);
    assert_eq!(
        ind1.get_tree_representation(),
        concat!(
            "add(\n",
            "  multiply(\n",
            "    subtract(\n",
            "      x0\n",
            "      constant__1\n",
            "    )\n",
            "    divide(\n",
            "      x1\n",
            "      x2\n",
            "    )\n",
            "  )\n",
            "  constant_2\n",
            ")\n",
        )
    );

    // Intermediate and root clamping to [-1e12, 1e12]
    let x_ovf = Matrix::from_rows(&[
        vec![1e8, 1e8, 1.0],
        vec![-1e8, 1e8, 2.0],
        vec![1e6, -1e6, -3.0],
        vec![2.0, 3.0, 4.0],
    ])
    .unwrap();

    let tree2 = bin(
        FunctionOp::Add,
        bin(
            FunctionOp::Multiply,
            ExprNode::Terminal(0),
            ExprNode::Terminal(1),
        ),
        ExprNode::Constant(3.0),
    );
    let ind2 = GpIndividual::from_expr(tree2);
    assert_slice_close(
        &ind2.predict(&x_ovf).unwrap(),
        &[1e12, -999_999_999_997.0, -999_999_999_997.0, 9.0],
        1e-12,
        "gp_tree2_overflow",
    );
    assert_eq!(ind2.depth, 3);
    assert_eq!(ind2.node_count, 5);
    assert_eq!(
        ind2.get_tree_representation(),
        "add(\n  multiply(\n    x0\n    x1\n  )\n  constant_3\n)\n"
    );

    let tree3 = bin(
        FunctionOp::Subtract,
        bin(
            FunctionOp::Multiply,
            ExprNode::Terminal(0),
            ExprNode::Terminal(1),
        ),
        ExprNode::Constant(5.0),
    );
    let ind3 = GpIndividual::from_expr(tree3);
    assert_slice_close(
        &ind3.predict(&x_ovf).unwrap(),
        &[999_999_999_995.0, -1e12, -1e12, 1.0],
        1e-12,
        "gp_tree3_overflow",
    );
    assert_eq!(ind3.depth, 3);
    assert_eq!(ind3.node_count, 5);
}

#[test]
fn test_parity_all_six_fitness_metrics() {
    // Includes half-integer values (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5) verifying ties-to-even.
    let y_true = [-3.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let y_pred = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.25];

    assert_close(rmse(&y_true, &y_pred), 0.5376453291901642, 1e-14, "rmse");
    assert_close(mse(&y_true, &y_pred), 0.2890625, 1e-14, "mse");
    assert_close(mae(&y_true, &y_pred), 0.53125, 1e-14, "mae");
    assert_close(mae_int(&y_true, &y_pred), 0.625, 1e-14, "mae_int");
    assert_slice_close(
        &signed_errors(&y_true, &y_pred),
        &[-0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.75],
        1e-14,
        "signed_errors",
    );
    assert_close(
        r2_score(&y_true, &y_pred),
        0.9536340852130326,
        1e-14,
        "r2_score",
    );
}

#[test]
fn test_parity_diversity_metrics() {
    let v0 = [1.0, -2.0, 3.5, 0.0];
    let v1 = [1.0, -2.0, 3.5, 0.0];
    let v2 = [-1.5, 4.0, 0.5, 2.25];
    let v3 = [0.0, 0.0, 0.0, 0.0];
    let v4 = [3.0, 1.0, -2.0, 5.5];

    let div = gsgp_pop_div_from_vectors(&[&v0, &v1, &v2, &v3, &v4]);
    assert_close(div, 4.7003606696012, 1e-12, "gsgp_pop_div_from_vectors");

    let counts = [1usize, 3, 5, 7, 9];
    // 4 bins over [1, 9] with stride 2: [1,3)->{1}, [3,5)->{3}, [5,7)->{5}, [7,9]->{7,9}
    // probabilities = [1/5, 1/5, 1/5, 2/5]
    let expected_entropy = -(3.0 * 0.2_f64 * 0.2_f64.ln() + 0.4_f64 * 0.4_f64.ln());
    assert_close(
        niche_entropy(&counts, 4),
        expected_entropy,
        1e-14,
        "niche_entropy",
    );
}

#[test]
fn test_parity_gsgp_mutators_and_crossover() {
    let x = gsgp_slim_matrix();
    let ms = 0.37_f64;

    let p1 = bin(
        FunctionOp::Add,
        ExprNode::Terminal(0),
        ExprNode::Constant(2.0),
    );
    let p2 = bin(
        FunctionOp::Multiply,
        ExprNode::Terminal(1),
        ExprNode::Constant(-1.0),
    );
    let r1 = bin(
        FunctionOp::Subtract,
        ExprNode::Terminal(2),
        ExprNode::Terminal(0),
    );
    let r2 = bin(
        FunctionOp::Divide,
        ExprNode::Terminal(0),
        ExprNode::Terminal(1),
    );

    let p1_sem = p1.eval(&x).unwrap();
    let p2_sem = p2.eval(&x).unwrap();
    let r1_log = r1.eval_logistic(&x).unwrap();
    let r2_log = r2.eval_logistic(&x).unwrap();
    let r1_raw = r1.eval(&x).unwrap();

    let p1_node = Arc::new(GsgpNode::Base(p1));
    let p2_node = Arc::new(GsgpNode::Base(p2));

    let make_tree = |node: GsgpNode, nodes: usize, depth: usize| GsgpTree {
        structure: Some(Arc::new(node)),
        train_semantics: Arc::new(Vec::new()),
        test_semantics: None,
        nodes,
        depth,
        fitness: None,
        test_fitness: None,
        n_features: None,
        clamped: false,
    };

    // Additive two-tree mutation.
    let expected_std2 = [
        3.7805355728333154,
        -0.9019976250479833,
        2.477695352783059,
        3.194305703490809,
        0.8290166518137964,
    ];
    let sem_std2 = standard_geometric_mutation_semantics(&p1_sem, &r1_log, &r2_log, ms);
    let tree_std2 = make_tree(
        GsgpNode::MutationTwoTrees {
            parent: Arc::clone(&p1_node),
            r1: r1.clone(),
            r2: r2.clone(),
            ms,
            product: false,
        },
        9,
        2,
    );
    assert_slice_close(&sem_std2, &expected_std2, 1e-12, "gsgp_std2_sem");
    assert_slice_close(
        &tree_std2.predict(&x).unwrap(),
        &expected_std2,
        1e-12,
        "gsgp_std2_predict",
    );

    // Additive one-tree mutation uses raw tree values during training and prediction.
    let expected_std1 = [
        4.205555555555556,
        -0.7438461538461538,
        2.3766666666666665,
        3.028,
        1.0,
    ];
    let sem_std1 = standard_one_tree_mutation_semantics(&p1_sem, &r1_raw, ms);
    let tree_std1 = make_tree(
        GsgpNode::MutationOneTree {
            parent: Arc::clone(&p1_node),
            r1: r1.clone(),
            ms,
            product: false,
        },
        6,
        2,
    );
    assert_slice_close(&sem_std1, &expected_std1, 1e-12, "gsgp_std1_sem");
    assert_slice_close(
        &tree_std1.predict(&x).unwrap(),
        &expected_std1,
        1e-12,
        "gsgp_std1_predict",
    );

    // Multiplicative two-tree mutation.
    let expected_prod2 = [
        3.1221422913332626,
        -1.0980023749520167,
        2.4442383819576476,
        3.0689935363451295,
        0.8290166518137964,
    ];
    let sem_prod2 = product_two_trees_mutation_semantics(&p1_sem, &r1_log, &r2_log, ms);
    let tree_prod2 = make_tree(
        GsgpNode::MutationTwoTrees {
            parent: Arc::clone(&p1_node),
            r1: r1.clone(),
            r2,
            ms,
            product: true,
        },
        9,
        2,
    );
    assert_slice_close(&sem_prod2, &expected_prod2, 1e-12, "gsgp_prod2_sem");
    assert_slice_close(
        &tree_prod2.predict(&x).unwrap(),
        &expected_prod2,
        1e-12,
        "gsgp_prod2_predict",
    );

    // Multiplicative one-tree mutation.
    let expected_prod1 = [
        4.822222222222222,
        -1.2561538461538462,
        2.191666666666667,
        2.5285,
        1.0,
    ];
    let sem_prod1 = product_one_tree_mutation_semantics(&p1_sem, &r1_raw, ms);
    let tree_prod1 = make_tree(
        GsgpNode::MutationOneTree {
            parent: Arc::clone(&p1_node),
            r1: r1.clone(),
            ms,
            product: true,
        },
        6,
        2,
    );
    assert_slice_close(&sem_prod1, &expected_prod1, 1e-12, "gsgp_prod1_sem");
    assert_slice_close(
        &tree_prod1.predict(&x).unwrap(),
        &expected_prod1,
        1e-12,
        "gsgp_prod1_predict",
    );

    // Geometric crossover.
    let expected_xo = [
        -3.765502153989149,
        -0.995931897352962,
        2.1887703343990728,
        -0.5446913809791369,
        0.2682103627913651,
    ];
    let sem_xo = geometric_crossover_semantics(&p1_sem, &p2_sem, &r1_log);
    let tree_xo = make_tree(
        GsgpNode::Crossover {
            parent1: p1_node,
            parent2: p2_node,
            random_tree: r1,
        },
        17,
        5,
    );
    assert_slice_close(&sem_xo, &expected_xo, 1e-12, "gsgp_xo_sem");
    assert_slice_close(
        &tree_xo.predict(&x).unwrap(),
        &expected_xo,
        1e-12,
        "gsgp_xo_predict",
    );
}

#[test]
fn test_parity_all_six_slim_variants() {
    // Base tree and two mutation blocks with steps 0.37 and 0.85.
    let x = gsgp_slim_matrix();
    let ms1 = 0.37_f64;
    let ms2 = 0.85_f64;

    let b0 = bin(
        FunctionOp::Add,
        bin(
            FunctionOp::Multiply,
            ExprNode::Terminal(0),
            ExprNode::Constant(2.0),
        ),
        ExprNode::Terminal(1),
    );
    let t1a = bin(
        FunctionOp::Subtract,
        ExprNode::Terminal(1),
        ExprNode::Terminal(2),
    );
    let t1b = bin(
        FunctionOp::Divide,
        ExprNode::Terminal(0),
        bin(
            FunctionOp::Add,
            ExprNode::Terminal(2),
            ExprNode::Constant(3.0),
        ),
    );
    let t2a = bin(
        FunctionOp::Multiply,
        bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Constant(-1.0),
        ),
        ExprNode::Terminal(2),
    );
    let t2b = bin(
        FunctionOp::Add,
        ExprNode::Terminal(1),
        ExprNode::Constant(4.0),
    );

    struct SlimGolden {
        version: SlimVersion,
        predict: [f64; 5],
        depth: usize,
        depth_collection: [usize; 3],
        nodes_count: usize,
        nodes_collection: [usize; 3],
        repr: &'static str,
    }

    let cases = [
        SlimGolden {
            version: SlimVersion::PlusSig2,
            predict: [
                7.381025947002054,
                -6.941860403014682,
                -1.4799535139232325,
                5.756579075867704,
                -1.772589580285049,
            ],
            depth: 7,
            depth_collection: [3, 5, 5],
            nodes_count: 31,
            nodes_collection: [5, 12, 12],
            repr: "('add', ('multiply', 'x0', 'constant_2'), 'x1') + f(('subtract', 'x1', 'x2') - ('divide', 'x0', ('add', 'x2', 'constant_3'))) + f(('multiply', ('add', 'x0', 'constant__1'), 'x2') - ('add', 'x1', 'constant_4'))",
        },
        SlimGolden {
            version: SlimVersion::MulSig2,
            predict: [
                2.6276411306916745,
                -0.8850331119715034,
                -0.5706295128479073,
                4.253446118119125,
                -2.4515876368982203,
            ],
            depth: 8,
            depth_collection: [3, 6, 6],
            nodes_count: 35,
            nodes_collection: [5, 14, 14],
            repr: "('add', ('multiply', 'x0', 'constant_2'), 'x1') * f(('subtract', 'x1', 'x2') - ('divide', 'x0', ('add', 'x2', 'constant_3'))) * f(('multiply', ('add', 'x0', 'constant__1'), 'x2') - ('add', 'x1', 'constant_4'))",
        },
        SlimGolden {
            version: SlimVersion::PlusSig1,
            predict: [
                7.675753080249533,
                -6.947902296871781,
                -0.9692378424195681,
                6.163046621743358,
                -1.3505599051217594,
            ],
            depth: 8,
            depth_collection: [3, 6, 6],
            nodes_count: 31,
            nodes_collection: [5, 12, 12],
            repr: "('add', ('multiply', 'x0', 'constant_2'), 'x1') + f(('divide', 'x0', ('add', 'x2', 'constant_3'))) + f(('multiply', ('add', 'x0', 'constant__1'), 'x2'))",
        },
        SlimGolden {
            version: SlimVersion::MulSig1,
            predict: [
                4.474717235343693,
                -0.8117182817758929,
                -1.030762157580432,
                7.014648943026874,
                -3.015156329670629,
            ],
            depth: 9,
            depth_collection: [3, 7, 7],
            nodes_count: 35,
            nodes_collection: [5, 14, 14],
            repr: "('add', ('multiply', 'x0', 'constant_2'), 'x1') * f(('divide', 'x0', ('add', 'x2', 'constant_3'))) * f(('multiply', ('add', 'x0', 'constant__1'), 'x2'))",
        },
        SlimGolden {
            version: SlimVersion::PlusAbs,
            predict: [
                8.222857142857142,
                -5.412868983957219,
                -2.1142857142857143,
                5.296190476190477,
                -1.489,
            ],
            depth: 9,
            depth_collection: [3, 7, 7],
            nodes_count: 35,
            nodes_collection: [5, 14, 14],
            repr: "('add', ('multiply', 'x0', 'constant_2'), 'x1') + f(('divide', 'x0', ('add', 'x2', 'constant_3'))) + f(('multiply', ('add', 'x0', 'constant__1'), 'x2'))",
        },
        SlimGolden {
            version: SlimVersion::MulAbs,
            predict: [
                9.854742857142858,
                -9.064939712566844,
                -0.11035714285714288,
                2.3702,
                -3.0184900000000003,
            ],
            depth: 10,
            depth_collection: [3, 8, 8],
            nodes_count: 39,
            nodes_collection: [5, 16, 16],
            repr: "('add', ('multiply', 'x0', 'constant_2'), 'x1') * f(('divide', 'x0', ('add', 'x2', 'constant_3'))) * f(('multiply', ('add', 'x0', 'constant__1'), 'x2'))",
        },
    ];

    for case in &cases {
        let op: SlimOperator = case.version.operator();
        let blocks = if case.version.two_trees() {
            vec![
                SlimBlock::Base(b0.clone()),
                SlimBlock::TwoTreeDelta {
                    tree1: t1a.clone(),
                    tree2: t1b.clone(),
                    ms: ms1,
                    operator: op,
                },
                SlimBlock::TwoTreeDelta {
                    tree1: t2a.clone(),
                    tree2: t2b.clone(),
                    ms: ms2,
                    operator: op,
                },
            ]
        } else {
            let sig = case.version.uses_sigmoid();
            vec![
                SlimBlock::Base(b0.clone()),
                SlimBlock::OneTreeDelta {
                    tree: t1b.clone(),
                    ms: ms1,
                    operator: op,
                    sigmoid: sig,
                },
                SlimBlock::OneTreeDelta {
                    tree: t2a.clone(),
                    ms: ms2,
                    operator: op,
                    sigmoid: sig,
                },
            ]
        };

        let ind = SlimIndividual::from_blocks(case.version, blocks);
        let preds = ind.predict(&x).unwrap();
        let label = case.version.as_str();

        assert_slice_close(&preds, &case.predict, 1e-12, label);
        assert_eq!(ind.depth, case.depth, "{label} depth mismatch");
        assert_eq!(
            ind.depth_collection, case.depth_collection,
            "{label} depth_collection mismatch"
        );
        assert_eq!(
            ind.nodes_count, case.nodes_count,
            "{label} nodes_count mismatch"
        );
        assert_eq!(
            ind.nodes_collection, case.nodes_collection,
            "{label} nodes_collection mismatch"
        );
        assert_eq!(
            ind.get_tree_representation().unwrap(),
            case.repr,
            "{label} representation mismatch"
        );
    }
}

#[cfg(feature = "datasets")]
#[test]
fn test_parity_all_16_benchmark_datasets() {
    use slim_gsgp::datasets::{load_benchmark, BenchmarkDataset};

    struct DatasetGolden {
        variant: BenchmarkDataset,
        n_samples: usize,
        n_features: usize,
        first_row_x0: f64,
        last_row_x_last: f64,
        y_sum: f64,
    }

    let expected = [
        DatasetGolden {
            variant: BenchmarkDataset::ResidBuildSalePrice,
            n_samples: 372,
            n_features: 107,
            first_row_x0: 86.0,
            last_row_x_last: 788018.3,
            y_sum: 86545.0,
        },
        DatasetGolden {
            variant: BenchmarkDataset::Istanbul,
            n_samples: 536,
            n_features: 7,
            first_row_x0: 0.00241066,
            last_row_x_last: -0.00449899,
            y_sum: 0.831992527,
        },
        DatasetGolden {
            variant: BenchmarkDataset::Airfoil,
            n_samples: 1503,
            n_features: 5,
            first_row_x0: 800.0,
            last_row_x_last: 0.0528487,
            y_sum: 187628.42200000002,
        },
        DatasetGolden {
            variant: BenchmarkDataset::BikeSharing,
            n_samples: 731,
            n_features: 13,
            first_row_x0: 1.0,
            last_row_x_last: 2290.0,
            y_sum: 3292679.0,
        },
        DatasetGolden {
            variant: BenchmarkDataset::Boston,
            n_samples: 506,
            n_features: 13,
            first_row_x0: 0.00632,
            last_row_x_last: 7.88,
            y_sum: 11401.600000000002,
        },
        DatasetGolden {
            variant: BenchmarkDataset::BreastCancer,
            n_samples: 569,
            n_features: 30,
            first_row_x0: 17.99,
            last_row_x_last: 0.07039,
            y_sum: 357.0,
        },
        DatasetGolden {
            variant: BenchmarkDataset::ConcreteSlump,
            n_samples: 103,
            n_features: 7,
            first_row_x0: 273.0,
            last_row_x_last: 758.1,
            y_sum: 1859.0,
        },
        DatasetGolden {
            variant: BenchmarkDataset::ConcreteStrength,
            n_samples: 1005,
            n_features: 8,
            first_row_x0: 540.0,
            last_row_x_last: 28.0,
            y_sum: 35426.52424061702,
        },
        DatasetGolden {
            variant: BenchmarkDataset::Diabetes,
            n_samples: 442,
            n_features: 10,
            first_row_x0: 0.0380759064334241,
            last_row_x_last: 0.0030644094143683,
            y_sum: 67243.0,
        },
        DatasetGolden {
            variant: BenchmarkDataset::EfficiencyHeating,
            n_samples: 768,
            n_features: 8,
            first_row_x0: 0.98,
            last_row_x_last: 5.0,
            y_sum: 17131.926,
        },
        DatasetGolden {
            variant: BenchmarkDataset::EfficiencyCooling,
            n_samples: 768,
            n_features: 8,
            first_row_x0: 0.98,
            last_row_x_last: 5.0,
            y_sum: 18883.4,
        },
        DatasetGolden {
            variant: BenchmarkDataset::ForestFires,
            n_samples: 513,
            n_features: 43,
            first_row_x0: 0.0,
            last_row_x_last: 0.0,
            y_sum: 571.0105213213676,
        },
        DatasetGolden {
            variant: BenchmarkDataset::ParkinsonUpdrs,
            n_samples: 5875,
            n_features: 19,
            first_row_x0: 72.0,
            last_row_x_last: 0.15336,
            y_sum: 170486.2859,
        },
        DatasetGolden {
            variant: BenchmarkDataset::Ld50,
            n_samples: 234,
            n_features: 626,
            first_row_x0: 151.18,
            last_row_x_last: 1.08,
            y_sum: 391418.034,
        },
        DatasetGolden {
            variant: BenchmarkDataset::Ppb,
            n_samples: 131,
            n_features: 626,
            first_row_x0: 35.0,
            last_row_x_last: 31.514,
            y_sum: 9318.029999999999,
        },
        DatasetGolden {
            variant: BenchmarkDataset::Bioav,
            n_samples: 358,
            n_features: 241,
            first_row_x0: 218.26,
            last_row_x_last: 0.0457543,
            y_sum: 23759.1,
        },
    ];

    assert_eq!(expected.len(), BenchmarkDataset::all().len());
    for exp in &expected {
        let name = exp.variant.name();
        let ds = load_benchmark(exp.variant).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(ds.n_samples(), exp.n_samples, "{name} n_samples");
        assert_eq!(ds.n_features(), exp.n_features, "{name} n_features");
        assert_close(
            ds.x.get(0, 0),
            exp.first_row_x0,
            1e-12,
            &format!("{name} first_row_x0"),
        );
        assert_close(
            ds.x.get(ds.n_samples() - 1, ds.n_features() - 1),
            exp.last_row_x_last,
            1e-12,
            &format!("{name} last_row_x_last"),
        );
        let y_sum: f64 = ds.y.iter().sum();
        let y_tol = 1e-10 * exp.y_sum.abs().max(1.0);
        assert_close(y_sum, exp.y_sum, y_tol, &format!("{name} y_sum"));
    }
}

#[test]
fn full_population_ties_and_numeric_boundaries() {
    use rand::SeedableRng;
    use slim_gsgp::functions::{bound_value, protected_div_scalar};
    use slim_gsgp::selection::get_best_indices;
    use slim_gsgp::{tree::initialize_trees, InitializerKind, TreeSpec, CLAMP_MAX, CLAMP_MIN};

    let spec = TreeSpec {
        functions: &[FunctionOp::Add],
        constants: &[2.0],
        n_features: 1,
        prob_const: 1.0,
    };
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    for n in [1, 7] {
        let trees = initialize_trees(InitializerKind::Full, n, 3, &spec, &mut rng);
        assert_eq!(trees.len(), n);
        assert!(trees.iter().all(|t| t.depth_and_node_count() == (3, 7)));
    }
    assert_eq!(get_best_indices(&[f64::NAN, 2., 2.], 1, true).1, 1);
    assert_eq!(r2_score(&[2., 2.], &[2., 2.]), 1.);
    assert_eq!(r2_score(&[2., 2.], &[2., 3.]), f64::NEG_INFINITY);
    for d in [0., -0.001, 0.001, f64::NAN] {
        assert_eq!(protected_div_scalar(9., d), 1.);
    }
    assert_eq!(protected_div_scalar(9., -0.5), -18.);
    for sign in [-1., 1.] {
        assert_eq!(
            bound_value(sign * f64::INFINITY, CLAMP_MIN, CLAMP_MAX),
            sign * 1e12
        );
    }
    assert!(bound_value(f64::NAN, CLAMP_MIN, CLAMP_MAX).is_nan());
    assert_close(niche_entropy(&[1, 2], 2), 2_f64.ln(), 1e-14, "top bin");
}

#[test]
fn reconstructed_mutations_count_expression_nodes_and_use_raw_input() {
    let x = Matrix::from_rows(&[vec![0.], vec![-3.]]).unwrap();
    for product in [false, true] {
        let parent = Arc::new(GsgpNode::Base(ExprNode::Constant(2.)));
        let one = GsgpNode::MutationOneTree {
            parent: Arc::clone(&parent),
            r1: ExprNode::Terminal(0),
            ms: 0.5,
            product,
        };
        let two = GsgpNode::MutationTwoTrees {
            parent,
            r1: ExprNode::Terminal(0),
            r2: ExprNode::Constant(0.),
            ms: 0.5,
            product,
        };
        let a = GsgpTree::from_node(Arc::new(one), Some(1));
        let b = GsgpTree::from_node(Arc::new(two), Some(1));
        assert_eq!((a.nodes, a.depth), if product { (14, 8) } else { (12, 7) });
        assert_eq!((b.nodes, b.depth), if product { (11, 6) } else { (9, 5) });
        let expected = if product { [1., 2.5] } else { [1.5, 2.25] };
        assert_eq!(a.predict(&x).unwrap(), expected);
    }
}

#[test]
fn test_parity_protected_div_threshold_and_nonfinite_inputs() {
    use slim_gsgp::functions::{protected_div_scalar, PROTECTED_DIV_THRESHOLD};

    let eps_above = 0.0010000000000000002_f64;
    assert_eq!(PROTECTED_DIV_THRESHOLD, 0.001);
    assert!(eps_above > PROTECTED_DIV_THRESHOLD);

    assert_eq!(protected_div_scalar(9.0, 0.001), 1.0);
    assert_eq!(protected_div_scalar(9.0, -0.001), 1.0);
    assert_eq!(protected_div_scalar(9.0, eps_above), 9.0 / eps_above);
    assert_eq!(protected_div_scalar(9.0, -eps_above), 9.0 / -eps_above);

    // NaN numerator: safe denominator divides to NaN; unsafe denominator returns 1.0.
    assert!(protected_div_scalar(f64::NAN, 2.0).is_nan());
    assert_eq!(protected_div_scalar(f64::NAN, 0.001), 1.0);
    assert_eq!(protected_div_scalar(f64::NAN, f64::NAN), 1.0);

    // ±inf denominator: |±inf| > 0.001, so division executes per IEEE-754.
    let pos_zero = protected_div_scalar(9.0, f64::INFINITY);
    let neg_zero = protected_div_scalar(9.0, f64::NEG_INFINITY);
    assert_eq!(pos_zero, 0.0);
    assert!(pos_zero.is_sign_positive());
    assert_eq!(neg_zero, 0.0);
    assert!(neg_zero.is_sign_negative());
    assert!(protected_div_scalar(f64::INFINITY, f64::INFINITY).is_nan());
}

#[test]
fn test_parity_nonfinite_propagation_gp_gsgp_slim_and_r2() {
    use slim_gsgp::{CLAMP_MAX, CLAMP_MIN};

    // 1. ExprNode::eval binary ops + clamping with NaN and ±inf.
    let x_nf = Matrix::from_rows(&[
        vec![f64::NAN, 2.0],
        vec![f64::INFINITY, 1.0],
        vec![f64::NEG_INFINITY, 0.0],
    ])
    .unwrap();
    for op in [
        FunctionOp::Add,
        FunctionOp::Subtract,
        FunctionOp::Multiply,
        FunctionOp::Divide,
    ] {
        let expr = bin(op, ExprNode::Terminal(0), ExprNode::Terminal(1));
        let out = expr.eval(&x_nf).unwrap();
        assert!(out[0].is_nan(), "{op:?}: NaN must propagate through clamp");
        match op {
            FunctionOp::Add | FunctionOp::Subtract | FunctionOp::Multiply => {
                assert_eq!(out[1], CLAMP_MAX, "{op:?}: +inf clamped to 1e12");
            }
            FunctionOp::Divide => {
                assert_eq!(out[1], CLAMP_MAX, "Divide: +inf / 1 clamped to 1e12");
            }
        }
        match op {
            FunctionOp::Add | FunctionOp::Subtract => {
                assert_eq!(out[2], CLAMP_MIN, "{op:?}: -inf ± 0 clamped to -1e12");
            }
            FunctionOp::Multiply => {
                assert!(out[2].is_nan(), "Multiply: -inf * 0 produces NaN");
            }
            FunctionOp::Divide => {
                assert_eq!(out[2], 1.0, "Divide: -inf / 0 uses protected fallback 1.0");
            }
        }
    }
    let inf_minus_inf = bin(
        FunctionOp::Subtract,
        ExprNode::Terminal(0),
        ExprNode::Terminal(0),
    );
    let sub_out = inf_minus_inf.eval(&x_nf).unwrap();
    assert!(sub_out[0].is_nan());
    assert!(sub_out[1].is_nan());
    assert!(sub_out[2].is_nan());

    // 2. GSGP semantic functions & GsgpTree::predict with NaN and ±inf.
    let p_nan = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 2.0];
    let p2_fin = [1.0, -2.0, 3.0, 4.0];
    let r_nan = [f64::NAN, 0.5, 0.5, f64::NAN];
    let r_unit = [0.0, 1.0, 0.5, 0.0];

    let mut1_sem = standard_one_tree_mutation_semantics(&p_nan, &r_nan, 0.5);
    assert!(mut1_sem[0].is_nan());
    assert_eq!(mut1_sem[1], f64::INFINITY);
    assert_eq!(mut1_sem[2], f64::NEG_INFINITY);
    assert!(mut1_sem[3].is_nan());

    let prod1_sem = product_one_tree_mutation_semantics(&p_nan, &r_nan, 0.5);
    assert!(prod1_sem[0].is_nan());
    assert!(prod1_sem[3].is_nan());

    let mut2_sem = standard_geometric_mutation_semantics(&p_nan, &r_nan, &r_unit, 0.5);
    assert!(mut2_sem[0].is_nan());
    assert_eq!(mut2_sem[1], f64::INFINITY);
    assert_eq!(mut2_sem[2], f64::NEG_INFINITY);
    assert!(mut2_sem[3].is_nan());

    let prod2_sem = product_two_trees_mutation_semantics(&p_nan, &r_nan, &r_unit, 0.5);
    assert!(prod2_sem[0].is_nan());
    assert!(prod2_sem[3].is_nan());

    // Crossover preserves exact endpoints r == 0.0 / r == 1.0 without NaN on ±inf,
    // and propagates NaN when active parent or random tree is NaN.
    let xo_sem = geometric_crossover_semantics(&p_nan, &p2_fin, &r_unit);
    assert_eq!(xo_sem[0], 1.0); // r == 0.0 selects p2
    assert_eq!(xo_sem[1], f64::INFINITY); // r == 1.0 selects p1
    assert_eq!(xo_sem[2], f64::NEG_INFINITY);
    assert_eq!(xo_sem[3], 4.0);
    let xo_nan = geometric_crossover_semantics(&p_nan, &p2_fin, &r_nan);
    assert!(xo_nan[0].is_nan());
    assert!(xo_nan[3].is_nan());

    let x_gsgp = Matrix::from_rows(&[
        vec![f64::NAN, 1.0],
        vec![f64::INFINITY, 0.0],
        vec![f64::NEG_INFINITY, 2.0],
    ])
    .unwrap();
    let base_x0 = Arc::new(GsgpNode::Base(ExprNode::Terminal(0)));
    let base_x1 = Arc::new(GsgpNode::Base(ExprNode::Terminal(1)));
    let one_tree = GsgpTree::from_node(
        Arc::new(GsgpNode::MutationOneTree {
            parent: Arc::clone(&base_x1),
            r1: ExprNode::Terminal(0),
            ms: 0.5,
            product: false,
        }),
        Some(2),
    );
    let one_preds = one_tree.predict(&x_gsgp).unwrap();
    assert!(one_preds[0].is_nan());
    assert_eq!(one_preds[1], 0.5); // 1 - 2/(1+|inf|) = 1, 0 + 0.5*1 = 0.5
    assert_eq!(one_preds[2], 2.5);

    let two_tree = GsgpTree::from_node(
        Arc::new(GsgpNode::MutationTwoTrees {
            parent: Arc::clone(&base_x0),
            r1: ExprNode::Terminal(0),
            r2: ExprNode::Terminal(1),
            ms: 0.5,
            product: false,
        }),
        Some(2),
    );
    let two_preds = two_tree.predict(&x_gsgp).unwrap();
    assert!(two_preds[0].is_nan());
    assert_eq!(two_preds[1], f64::INFINITY);
    assert_eq!(two_preds[2], f64::NEG_INFINITY);

    let xo_tree = GsgpTree::from_node(
        Arc::new(GsgpNode::Crossover {
            parent1: base_x0,
            parent2: base_x1,
            random_tree: ExprNode::Terminal(0),
        }),
        Some(2),
    );
    let xo_preds = xo_tree.predict(&x_gsgp).unwrap();
    assert!(xo_preds[0].is_nan());
    assert_eq!(xo_preds[1], f64::INFINITY); // sigmoid(+inf) == 1.0 -> p1
    assert_eq!(xo_preds[2], 2.0); // sigmoid(-inf) == 0.0 -> p2

    // 3. SLIM+ and SLIM* final clamping to [-1e12, 1e12] and NaN propagation.
    let x_slim = Matrix::from_rows(&[
        vec![2e12, 1.0],
        vec![-2e12, 1.0],
        vec![f64::INFINITY, 0.0],
        vec![f64::NAN, 1.0],
    ])
    .unwrap();
    for version in [SlimVersion::PlusSig2, SlimVersion::MulSig2] {
        let ind = SlimIndividual::from_blocks(
            version,
            vec![
                SlimBlock::Base(ExprNode::Terminal(0)),
                SlimBlock::TwoTreeDelta {
                    tree1: ExprNode::Terminal(1),
                    tree2: ExprNode::Constant(0.0),
                    ms: 0.5,
                    operator: version.operator(),
                },
            ],
        );
        let preds = ind.predict(&x_slim).unwrap();
        assert_eq!(preds[0], CLAMP_MAX, "{version} +2e12 clamped");
        assert_eq!(preds[1], CLAMP_MIN, "{version} -2e12 clamped");
        assert_eq!(preds[2], CLAMP_MAX, "{version} +inf clamped");
        assert!(preds[3].is_nan(), "{version} NaN must propagate");
    }

    // 4. r2_score with NaN prediction on constant target.
    assert!(r2_score(&[2.0, 2.0, 2.0], &[2.0, f64::NAN, 2.0]).is_nan());
}

#[test]
fn test_parity_selection_ties_signed_zeros_nan_inf_and_niche_entropy() {
    use rand::SeedableRng;
    use slim_gsgp::selection::{get_best_indices, tournament_select_index};

    // Signed zeros tie-break stably by earliest index under both minimization modes.
    let signed_zeros = [0.0_f64, -0.0_f64, 0.0_f64];
    for min in [true, false] {
        let (elites, best) = get_best_indices(&signed_zeros, 3, min);
        assert_eq!(best, 0);
        assert_eq!(elites, vec![0, 1, 2]);
    }
    let mixed_zero = [-0.0_f64, 1.0, 0.0_f64];
    assert_eq!(get_best_indices(&mixed_zero, 2, true), (vec![0, 2], 0));
    assert_eq!(get_best_indices(&mixed_zero, 3, false), (vec![1, 0, 2], 1));

    // All-NaN keeps earliest indices in both directions.
    let all_nan = [f64::NAN, f64::NAN, f64::NAN];
    for min in [true, false] {
        let (elites, best) = get_best_indices(&all_nan, 2, min);
        assert_eq!(best, 0);
        assert_eq!(elites, vec![0, 1]);
    }

    // ±inf with NaN and finite values under both minimization modes.
    let inf_cases = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        f64::NEG_INFINITY,
        f64::INFINITY,
    ];
    assert_eq!(get_best_indices(&inf_cases, 3, true), (vec![2, 4, 3], 2));
    assert_eq!(get_best_indices(&inf_cases, 3, false), (vec![1, 5, 3], 1));

    // tournament_select_index with signed zeros, all-NaN, and ±inf.
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(99);
    for min in [true, false] {
        let winner = tournament_select_index(&all_nan, 3, min, &mut rng);
        assert!(winner < all_nan.len());
    }
    // Check signed-zero tournament tie keeps the first drawn index.
    let sz_pair = [0.0_f64, -0.0_f64];
    let mut saw_first_zero = 0usize;
    let mut saw_first_neg_zero = 0usize;
    for seed in 0..32_u64 {
        let mut r_draw = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let first_draw = rand::Rng::gen_range(&mut r_draw, 0..2);
        let mut r_tour = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let winner = tournament_select_index(&sz_pair, 2, true, &mut r_tour);
        assert_eq!(winner, first_draw);
        if first_draw == 0 {
            saw_first_zero += 1;
        } else {
            saw_first_neg_zero += 1;
        }
        let mut r_tour_max = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        assert_eq!(
            tournament_select_index(&sz_pair, 2, false, &mut r_tour_max),
            first_draw
        );
    }
    assert!(saw_first_zero > 0 && saw_first_neg_zero > 0);

    // High pool pressure picks -inf for minimization=true and +inf for minimization=false.
    let inf_pool = [f64::NAN, 10.0, f64::INFINITY, f64::NEG_INFINITY];
    assert_eq!(tournament_select_index(&inf_pool, 64, true, &mut rng), 3);
    assert_eq!(tournament_select_index(&inf_pool, 64, false, &mut rng), 2);

    // niche_entropy degenerate, single-count, constant, and large-n_niches inputs.
    assert_eq!(niche_entropy(&[], 4), 0.0);
    assert_eq!(niche_entropy(&[5], 4), 0.0);
    assert_eq!(niche_entropy(&[7, 7, 7, 7], 4), 0.0);
    assert_eq!(niche_entropy(&[1, 3, 5], 0), 0.0);
    assert_eq!(niche_entropy(&[1, 3, 5], 1), 0.0);
    assert_close(
        niche_entropy(&[1, 3, 9], 100),
        3.0_f64.ln(),
        1e-14,
        "n_niches > len",
    );
}

#[test]
fn test_parity_gp_tight_depth_invariants() {
    use slim_gsgp::gp::{gp_with_stats, GpConfig};

    let x = gsgp_slim_matrix();
    let y = vec![1.0, -2.0, 0.5, 3.0, -1.5];
    for p_xo in [0.0, 0.5, 1.0] {
        let cfg = GpConfig {
            pop_size: 8,
            n_iter: 4,
            init_depth: 2,
            max_depth: Some(2),
            p_xo,
            elitism: true,
            n_elites: 2,
            test_elite: false,
            seed: 42,
            ..GpConfig::default()
        };
        let (elite, stats) = gp_with_stats(&x, &y, None, None, &cfg).unwrap();
        assert!(elite.depth <= 2);
        assert_eq!(stats.generations.len(), 5);
        for g in &stats.generations {
            // Valid GP configurations enforce max_depth >= init_depth >= 2 and use depth-budgeted
            // operators, so bounded crossover/mutation always succeed without exhausting retries.
            assert_eq!(g.retries, 0);
            assert_eq!(g.fallbacks, 0);
            if g.generation >= 1 {
                assert_eq!(g.copies, 2);
            }
        }
    }
}
