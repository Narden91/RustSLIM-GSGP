use slim_gsgp::slim::{slim, SlimBlock, SlimConfig, SlimIndividual};
use slim_gsgp::stn::{
    classify_transition, slim_with_trajectory, EdgeDirection, LocationMode, NodeRole,
    RunTrajectory, StnBuilder, StnGraph, TrajectoryEvent, TransitionCounts, TransitionKind,
};
use slim_gsgp::tree::ExprNode;
use slim_gsgp::types::{FunctionOp, Matrix, SlimError, SlimOperator, SlimVersion};
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "slim_gsgp_stn_test_{label}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn synthetic_regression_data() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let make = |offset: usize, n: usize| -> (Matrix, Vec<f64>) {
        let mut rows = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let t = (offset + i) as f64 * 0.25 - 2.0;
            let x0 = t;
            let x1 = t * 0.5 + 1.0;
            let x2 = (t * 0.7).sin();
            let x3 = (t * 0.3).cos() + 0.5;
            rows.push(vec![x0, x1, x2, x3]);
            y.push(2.0 * x0 - x1 + 0.5 * x2 * x3 + 1.5);
        }
        (Matrix::from_rows(&rows).unwrap(), y)
    };
    let (x_train, y_train) = make(0, 20);
    let (x_test, y_test) = make(20, 10);
    (x_train, y_train, x_test, y_test)
}

fn fast_config() -> SlimConfig {
    SlimConfig {
        pop_size: 16,
        n_iter: 8,
        init_depth: 3,
        max_depth: Some(12),
        p_inflate: 0.5,
        seed: 42,
        ..SlimConfig::default()
    }
}

fn bin(op: FunctionOp, left: ExprNode, right: ExprNode) -> ExprNode {
    ExprNode::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
    }
}

fn base_block(expr: ExprNode) -> Arc<SlimBlock> {
    Arc::new(SlimBlock::Base(expr))
}

fn two_tree_delta(t1: ExprNode, t2: ExprNode, ms: f64, operator: SlimOperator) -> Arc<SlimBlock> {
    Arc::new(SlimBlock::TwoTreeDelta {
        tree1: t1,
        tree2: t2,
        ms,
        operator,
    })
}

fn make_event(
    first_gen: usize,
    hold_len: usize,
    blocks: Vec<Arc<SlimBlock>>,
    train_fitness: f64,
    test_fitness: Option<f64>,
    train_semantics: Option<Vec<f64>>,
) -> TrajectoryEvent {
    let size = blocks.len();
    let nodes_count = blocks
        .iter()
        .map(|b| b.node_count())
        .sum::<usize>()
        .saturating_add(size.saturating_sub(1));
    let depth = blocks
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let d = b.depth();
            if i == 0 {
                d.saturating_add(size.saturating_sub(1))
            } else {
                d.saturating_add(size.saturating_sub(i))
            }
        })
        .max()
        .unwrap_or(0);
    TrajectoryEvent {
        first_gen,
        hold_len,
        blocks,
        size,
        nodes_count,
        depth,
        train_fitness,
        test_fitness,
        train_semantics,
    }
}

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{ctx}: expected {expected}, got {actual} (diff {})",
        (actual - expected).abs()
    );
}

fn assert_individuals_bit_identical(a: &SlimIndividual, b: &SlimIndividual, x: &Matrix) {
    assert_eq!(a.version, b.version);
    assert_eq!(a.size, b.size);
    assert_eq!(a.nodes_collection, b.nodes_collection);
    assert_eq!(a.nodes_count, b.nodes_count);
    assert_eq!(a.depth_collection, b.depth_collection);
    assert_eq!(a.depth, b.depth);
    assert_eq!(a.n_features, b.n_features);
    assert_eq!(a.blocks, b.blocks);
    assert_eq!(a.fitness.map(f64::to_bits), b.fitness.map(f64::to_bits));
    assert_eq!(
        a.test_fitness.map(f64::to_bits),
        b.test_fitness.map(f64::to_bits)
    );
    let pred_a = a.predict(x).unwrap();
    let pred_b = b.predict(x).unwrap();
    assert_eq!(
        pred_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        pred_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn test_slim_with_trajectory_matches_slim_and_n_jobs_bit_exactly() {
    let (x_train, y_train, x_test, y_test) = synthetic_regression_data();

    for (version, elitism) in [
        (SlimVersion::PlusSig2, true),
        (SlimVersion::MulAbs, true),
        (SlimVersion::PlusSig1, false),
    ] {
        let cfg_1 = SlimConfig {
            slim_version: version,
            elitism,
            n_jobs: 1,
            ..fast_config()
        };
        let cfg_4 = SlimConfig {
            n_jobs: 4,
            ..cfg_1.clone()
        };

        let baseline = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg_1).unwrap();
        let (elite_1, traj_1) = slim_with_trajectory(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_1,
            version.as_str(),
            "run_j1",
        )
        .unwrap();
        let (elite_4, traj_4) = slim_with_trajectory(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg_4,
            version.as_str(),
            "run_j1",
        )
        .unwrap();

        // Bit-identical final individuals vs `slim()` and across `n_jobs = 1` vs `4`.
        assert_individuals_bit_identical(&baseline, &elite_1, &x_test);
        assert_individuals_bit_identical(&elite_1, &elite_4, &x_test);

        // Trajectory invariants.
        assert_eq!(traj_1.total_generations, cfg_1.n_iter + 1);
        assert_eq!(traj_1.events.first().unwrap().first_gen, 0);
        let hold_sum: usize = traj_1.events.iter().map(|e| e.hold_len).sum();
        assert_eq!(hold_sum, traj_1.total_generations);
        for ev in &traj_1.events {
            assert!(ev.test_fitness.is_some());
            assert_eq!(
                ev.train_semantics.as_ref().map(Vec::len),
                Some(x_train.n_rows())
            );
        }

        // Bit-identical StnGraph JSON across n_jobs = 1 vs n_jobs = 4 for all 3 modes.
        for mode in [
            LocationMode::Genotype,
            LocationMode::Phenotype { sig_digits: 3 },
            LocationMode::Structural,
        ] {
            let mut b1 = StnBuilder::new(mode);
            b1.add_trajectory(&traj_1).unwrap();
            let g1 = b1.build().unwrap();

            let mut b4 = StnBuilder::new(mode);
            b4.add_trajectory(&traj_4).unwrap();
            let g4 = b4.build().unwrap();

            assert_eq!(g1.to_json_pretty().unwrap(), g4.to_json_pretty().unwrap());
        }
    }

    // Also verify parity when test sets are omitted.
    let cfg = fast_config();
    let baseline = slim(&x_train, &y_train, None, None, &cfg).unwrap();
    let (elite, traj) =
        slim_with_trajectory(&x_train, &y_train, None, None, &cfg, "g", "no_test").unwrap();
    assert_individuals_bit_identical(&baseline, &elite, &x_train);
    assert!(traj.events.iter().all(|e| e.test_fitness.is_none()));
}

#[test]
fn test_classify_transition_all_four_kinds() {
    let b0 = base_block(bin(
        FunctionOp::Add,
        ExprNode::Terminal(0),
        ExprNode::Constant(0.0),
    ));
    let b0_neg_zero = base_block(bin(
        FunctionOp::Add,
        ExprNode::Terminal(0),
        ExprNode::Constant(-0.0),
    ));
    let b1 = base_block(ExprNode::Terminal(1));
    let d1 = two_tree_delta(
        ExprNode::Terminal(0),
        ExprNode::Constant(1.0),
        0.5,
        SlimOperator::Sum,
    );
    let d1_clone = two_tree_delta(
        ExprNode::Terminal(0),
        ExprNode::Constant(1.0),
        0.5,
        SlimOperator::Sum,
    );
    let d2 = two_tree_delta(
        ExprNode::Terminal(1),
        ExprNode::Constant(2.0),
        0.25,
        SlimOperator::Sum,
    );
    let d3 = two_tree_delta(
        ExprNode::Terminal(2),
        ExprNode::Constant(3.0),
        0.75,
        SlimOperator::Sum,
    );

    // Inflate: exact single-block append (even across fresh Arcs and -0.0 normalization).
    assert_eq!(
        classify_transition(
            &[Arc::clone(&b0)],
            &[Arc::clone(&b0_neg_zero), Arc::clone(&d1)]
        ),
        TransitionKind::Inflate
    );
    assert_eq!(
        classify_transition(
            &[Arc::clone(&b0), Arc::clone(&d1)],
            &[Arc::clone(&b0), Arc::clone(&d1_clone), Arc::clone(&d2)]
        ),
        TransitionKind::Inflate
    );

    // Deflate: removing first, middle, last, or duplicate delta block.
    let chain = [
        Arc::clone(&b0),
        Arc::clone(&d1),
        Arc::clone(&d2),
        Arc::clone(&d3),
    ];
    assert_eq!(
        classify_transition(&chain, &[Arc::clone(&b0), Arc::clone(&d2), Arc::clone(&d3)]),
        TransitionKind::Deflate
    );
    assert_eq!(
        classify_transition(&chain, &[Arc::clone(&b0), Arc::clone(&d1), Arc::clone(&d3)]),
        TransitionKind::Deflate
    );
    assert_eq!(
        classify_transition(&chain, &[Arc::clone(&b0), Arc::clone(&d1), Arc::clone(&d2)]),
        TransitionKind::Deflate
    );
    assert_eq!(
        classify_transition(
            &[
                Arc::clone(&b0),
                Arc::clone(&d1),
                Arc::clone(&d1_clone),
                Arc::clone(&d2),
            ],
            &[Arc::clone(&b0), Arc::clone(&d1), Arc::clone(&d2)]
        ),
        TransitionKind::Deflate
    );

    // BranchSwitch: same base, neither exact append nor single-block remove.
    assert_eq!(
        classify_transition(
            &[Arc::clone(&b0), Arc::clone(&d1)],
            &[Arc::clone(&b0), Arc::clone(&d2)]
        ),
        TransitionKind::BranchSwitch
    );
    assert_eq!(
        classify_transition(
            &[Arc::clone(&b0)],
            &[Arc::clone(&b0), Arc::clone(&d1), Arc::clone(&d2)]
        ),
        TransitionKind::BranchSwitch
    );
    assert_eq!(
        classify_transition(
            &[Arc::clone(&b0), Arc::clone(&d1), Arc::clone(&d2)],
            &[Arc::clone(&b0)]
        ),
        TransitionKind::BranchSwitch
    );
    assert_eq!(
        classify_transition(
            &[Arc::clone(&b0), Arc::clone(&d1)],
            &[Arc::clone(&b0), Arc::clone(&d2), Arc::clone(&d3)]
        ),
        TransitionKind::BranchSwitch
    );
    assert_eq!(
        classify_transition(
            &[Arc::clone(&b0), Arc::clone(&d1), Arc::clone(&d2)],
            &[Arc::clone(&b0), Arc::clone(&d2), Arc::clone(&d1)]
        ),
        TransitionKind::BranchSwitch
    );

    // BaseChange: base tree differs or either slice is empty.
    assert_eq!(
        classify_transition(&[Arc::clone(&b0)], &[Arc::clone(&b1)]),
        TransitionKind::BaseChange
    );
    assert_eq!(
        classify_transition(
            &[Arc::clone(&b0), Arc::clone(&d1)],
            &[Arc::clone(&b1), Arc::clone(&d1)]
        ),
        TransitionKind::BaseChange
    );
    assert_eq!(
        classify_transition(&[], &[Arc::clone(&b0)]),
        TransitionKind::BaseChange
    );
}

#[test]
fn test_location_modes_cross_variant_merging_and_separation() {
    let base = base_block(bin(
        FunctionOp::Add,
        ExprNode::Terminal(0),
        ExprNode::Terminal(1),
    ));
    let delta_plus = two_tree_delta(
        ExprNode::Terminal(2),
        ExprNode::Constant(1.0),
        0.5,
        SlimOperator::Sum,
    );
    let delta_mul = two_tree_delta(
        ExprNode::Terminal(2),
        ExprNode::Constant(1.0),
        0.5,
        SlimOperator::Mul,
    );

    let traj_plus = RunTrajectory {
        run_label: "plus_run".into(),
        group: "SLIM+SIG2".into(),
        version: SlimVersion::PlusSig2,
        seed: 1,
        minimization: true,
        total_generations: 3,
        events: vec![make_event(
            0,
            3,
            vec![Arc::clone(&base), Arc::clone(&delta_plus)],
            0.5,
            Some(0.6),
            Some(vec![1.231, -0.0, 9.98, 2.0e15]),
        )],
    };
    let traj_mul = RunTrajectory {
        run_label: "mul_run".into(),
        group: "SLIM*SIG2".into(),
        version: SlimVersion::MulSig2,
        seed: 2,
        minimization: true,
        total_generations: 2,
        events: vec![make_event(
            0,
            2,
            vec![Arc::clone(&base), Arc::clone(&delta_mul)],
            0.5,
            Some(0.55),
            Some(vec![1.234, 0.0, 10.01, 1.0e12]),
        )],
    };

    // Phenotype { sig_digits: 2 } is variant-agnostic: both trajectories merge into 1 shared node!
    let mut pheno_builder = StnBuilder::new(LocationMode::Phenotype { sig_digits: 2 });
    pheno_builder.add_trajectory(&traj_plus).unwrap();
    pheno_builder.add_trajectory(&traj_mul).unwrap();
    let pheno = pheno_builder.build().unwrap();
    assert_eq!(pheno.metrics.n_nodes, 1);
    assert_eq!(pheno.metrics.n_shared, 1);
    assert!(pheno.nodes[0].is_shared);
    assert_eq!(pheno.nodes[0].run_count, 2);
    assert_eq!(pheno.nodes[0].visits, 5);
    assert!(pheno.nodes[0].label.starts_with("Pheno["));

    // Structural is variant-tagged: SLIM+SIG2 and SLIM*SIG2 never merge!
    let mut struct_builder = StnBuilder::new(LocationMode::Structural);
    struct_builder.add_trajectory(&traj_plus).unwrap();
    struct_builder.add_trajectory(&traj_mul).unwrap();
    let structural = struct_builder.build().unwrap();
    assert_eq!(structural.metrics.n_nodes, 2);
    assert_eq!(structural.metrics.n_shared, 0);
    assert!(structural.nodes[0].label.starts_with("SLIM+SIG2[M=2,"));
    assert!(structural.nodes[1].label.starts_with("SLIM*SIG2[M=2,"));

    // Genotype is variant-tagged and exact: SLIM+SIG2 and SLIM*SIG2 stay separate!
    let mut geno_builder = StnBuilder::new(LocationMode::Genotype);
    geno_builder.add_trajectory(&traj_plus).unwrap();
    geno_builder.add_trajectory(&traj_mul).unwrap();
    let genotype = geno_builder.build().unwrap();
    assert_eq!(genotype.metrics.n_nodes, 2);
    assert_eq!(genotype.metrics.n_shared, 0);
    assert_eq!(LocationMode::default(), LocationMode::Genotype);

    // Within the SAME variant, Structural merges distinct expressions sharing skeleton & depth bin.
    let base_alt = base_block(bin(
        FunctionOp::Add,
        ExprNode::Terminal(1),
        ExprNode::Terminal(0),
    ));
    let traj_plus_alt = RunTrajectory {
        run_label: "plus_alt".into(),
        group: "SLIM+SIG2".into(),
        version: SlimVersion::PlusSig2,
        seed: 3,
        minimization: true,
        total_generations: 2,
        events: vec![make_event(
            0,
            2,
            vec![base_alt, delta_plus],
            0.5,
            None,
            Some(vec![99.0, 99.0, 99.0, 99.0]),
        )],
    };
    let mut same_var_struct = StnBuilder::new(LocationMode::Structural);
    same_var_struct.add_trajectory(&traj_plus).unwrap();
    same_var_struct.add_trajectory(&traj_plus_alt).unwrap();
    let merged_struct = same_var_struct.build().unwrap();
    assert_eq!(merged_struct.metrics.n_nodes, 1);
    assert_eq!(merged_struct.metrics.n_shared, 1);
    assert_eq!(merged_struct.nodes[0].run_count, 2);
}

#[test]
fn test_synthetic_ochoa_metrics_dot_and_json_roundtrip() {
    let b0 = base_block(ExprNode::Terminal(0));
    let b1 = base_block(ExprNode::Terminal(1));
    let b2 = base_block(ExprNode::Terminal(2));
    let d1 = two_tree_delta(
        ExprNode::Terminal(0),
        ExprNode::Constant(1.0),
        0.5,
        SlimOperator::Sum,
    );
    let d2 = two_tree_delta(
        ExprNode::Terminal(1),
        ExprNode::Constant(2.0),
        0.25,
        SlimOperator::Sum,
    );

    // Run 1 (G1): A(10, hold=2) -> B(5, hold=3) -> C(1, hold=5); Inflate, Inflate.
    let run1 = RunTrajectory {
        run_label: "r1".into(),
        group: "G1".into(),
        version: SlimVersion::PlusSig2,
        seed: 1,
        minimization: true,
        total_generations: 10,
        events: vec![
            make_event(0, 2, vec![Arc::clone(&b0)], 10.0, Some(11.0), None),
            make_event(
                2,
                3,
                vec![Arc::clone(&b0), Arc::clone(&d1)],
                5.0,
                Some(6.0),
                None,
            ),
            make_event(
                5,
                5,
                vec![Arc::clone(&b0), Arc::clone(&d1), Arc::clone(&d2)],
                1.0,
                Some(1.5),
                None,
            ),
        ],
    };

    // Run 2 (G2): D(8, hold=1) -> B(5, hold=2) -> C(1, hold=2); BaseChange, Inflate.
    let run2 = RunTrajectory {
        run_label: "r2".into(),
        group: "G2".into(),
        version: SlimVersion::PlusSig2,
        seed: 2,
        minimization: true,
        total_generations: 5,
        events: vec![
            make_event(0, 1, vec![Arc::clone(&b1)], 8.0, Some(9.0), None),
            make_event(
                1,
                2,
                vec![Arc::clone(&b0), Arc::clone(&d1)],
                5.0,
                Some(5.5),
                None,
            ),
            make_event(
                3,
                2,
                vec![Arc::clone(&b0), Arc::clone(&d1), Arc::clone(&d2)],
                1.0,
                Some(1.2),
                None,
            ),
        ],
    };

    // Run 3 (G2): E(6, hold=2) -> F(4, hold=2); Deflate (separate connected component).
    let run3 = RunTrajectory {
        run_label: "r3".into(),
        group: "G2".into(),
        version: SlimVersion::PlusSig2,
        seed: 3,
        minimization: true,
        total_generations: 4,
        events: vec![
            make_event(
                0,
                2,
                vec![Arc::clone(&b2), Arc::clone(&d1)],
                6.0,
                None,
                None,
            ),
            make_event(2, 2, vec![Arc::clone(&b2)], 4.0, None, None),
        ],
    };

    let mut builder = StnBuilder::new(LocationMode::Genotype);
    builder.add_trajectory(&run1).unwrap();
    builder.add_trajectory(&run2).unwrap();
    builder.add_trajectory(&run3).unwrap();
    let graph = builder.build().unwrap();

    // Global metrics hand verification.
    let m = &graph.metrics;
    assert_eq!(m.n_runs, 3);
    assert_eq!(m.n_nodes, 6);
    assert_eq!(m.n_edges, 4);
    assert_eq!(m.n_shared, 2);
    assert_close(m.best_fitness, 1.0, 1e-12, "best_fitness");
    assert_eq!(m.best_in_degree, 1);
    assert_close(
        m.best_reach_fraction,
        2.0 / 3.0,
        1e-12,
        "best_reach_fraction",
    );
    assert_close(m.mean_path_length, 2.0, 1e-12, "mean_path_length");
    assert_eq!(m.n_components, 2);
    assert_close(m.transition_fractions.inflate, 0.6, 1e-12, "inflate frac");
    assert_close(m.transition_fractions.deflate, 0.2, 1e-12, "deflate frac");
    assert_close(
        m.transition_fractions.branch_switch,
        0.0,
        1e-12,
        "branch_switch frac",
    );
    assert_close(
        m.transition_fractions.base_change,
        0.2,
        1e-12,
        "base_change frac",
    );

    // Node IDs, roles, visits, shared flags, and degrees.
    assert_eq!(graph.nodes[0].id, "n0");
    assert_eq!(graph.nodes[0].role, NodeRole::Start);
    assert_eq!(graph.nodes[0].visits, 2);
    assert_eq!(graph.nodes[0].out_degree, 1);

    assert_eq!(graph.nodes[1].id, "n1");
    assert_eq!(graph.nodes[1].role, NodeRole::Shared);
    assert!(graph.nodes[1].is_shared);
    assert_eq!(graph.nodes[1].visits, 5);
    assert_eq!(graph.nodes[1].run_count, 2);
    assert_eq!(graph.nodes[1].in_degree, 2);
    assert_eq!(graph.nodes[1].in_weight, 2);
    assert_close(
        graph.nodes[1].best_test_fitness.unwrap(),
        5.5,
        1e-12,
        "shared node best_test_fitness",
    );

    assert_eq!(graph.nodes[2].id, "n2");
    assert_eq!(graph.nodes[2].role, NodeRole::Best);
    assert!(graph.nodes[2].is_best && graph.nodes[2].is_end && graph.nodes[2].is_shared);
    assert_eq!(graph.nodes[2].visits, 7);
    assert_eq!(graph.nodes[2].in_degree, 1);
    assert_eq!(graph.nodes[2].in_weight, 2);
    assert_close(
        graph.nodes[2].best_test_fitness.unwrap(),
        1.2,
        1e-12,
        "best node best_test_fitness",
    );

    assert_eq!(graph.nodes[5].id, "n5");
    assert_eq!(graph.nodes[5].role, NodeRole::End);
    assert!(!graph.nodes[5].is_best);

    // Edge B -> C (n1 -> n2) has weight 2, both groups, Improving, Inflate, mean delta -4.0.
    let e_bc = graph
        .edges
        .iter()
        .find(|e| e.source == "n1" && e.target == "n2")
        .expect("n1 -> n2 edge");
    assert_eq!(e_bc.weight, 2);
    assert_eq!(
        e_bc.groups,
        BTreeSet::from(["G1".to_string(), "G2".to_string()])
    );
    assert_eq!(e_bc.dominant_transition, TransitionKind::Inflate);
    assert_eq!(e_bc.dominant_direction, EdgeDirection::Improving);
    assert_close(e_bc.mean_fitness_delta, -4.0, 1e-12, "n1->n2 mean delta");

    // Per-run summaries.
    assert_eq!(m.per_run.len(), 3);
    assert_eq!(m.per_run[0].run_label, "r1");
    assert_eq!(m.per_run[0].n_unique_nodes, 3);
    assert_eq!(m.per_run[0].n_transitions, 2);
    assert_close(m.per_run[0].compression_ratio, 0.3, 1e-12, "r1 compression");
    assert!(m.per_run[0].reached_best);
    assert_eq!(m.per_run[0].path_length_to_best, Some(2));
    assert_eq!(
        m.per_run[0].transitions,
        TransitionCounts {
            inflate: 2,
            deflate: 0,
            branch_switch: 0,
            base_change: 0,
        }
    );

    assert_eq!(m.per_run[2].run_label, "r3");
    assert!(!m.per_run[2].reached_best);
    assert_eq!(m.per_run[2].path_length_to_best, None);
    assert_close(m.per_run[2].compression_ratio, 0.5, 1e-12, "r3 compression");
    assert_eq!(
        m.per_run[2].transitions,
        TransitionCounts {
            inflate: 0,
            deflate: 1,
            branch_switch: 0,
            base_change: 0,
        }
    );

    // DOT export checks Ochoa shapes and transition line styles.
    let dot = graph.to_dot();
    assert!(dot.starts_with("digraph stn {\n"));
    assert!(dot.contains("shape=star"));
    assert!(dot.contains("shape=triangle"));
    assert!(dot.contains("shape=box"));
    assert!(dot.contains("shape=diamond"));
    assert!(dot.contains("style=solid"));
    assert!(dot.contains("style=dashed"));
    assert!(dot.contains("style=dotted"));

    // JSON pretty serialization + atomic save_json roundtrip.
    let json = graph.to_json_pretty().unwrap();
    let parsed: StnGraph = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed, graph);

    let dir = temp_dir("save_json");
    let path = dir.join("nested").join("stn.json");
    graph.save_json(&path).unwrap();
    let disk_json = fs::read_to_string(&path).unwrap();
    assert_eq!(disk_json, json);
    let _ = fs::remove_dir_all(&dir);

    // Non-finite fitness values must survive a JSON roundtrip instead of failing on `null`.
    let mut non_finite = graph.clone();
    non_finite.nodes[0].best_train_fitness = f64::NAN;
    non_finite.nodes[0].mean_train_fitness = f64::NAN;
    non_finite.nodes[0].best_test_fitness = Some(f64::INFINITY);
    non_finite.edges[0].mean_fitness_delta = f64::NEG_INFINITY;
    non_finite.metrics.best_fitness = f64::NAN;
    non_finite.metrics.per_run[0].final_train_fitness = f64::INFINITY;
    let nf_json = non_finite.to_json_pretty().unwrap();
    let nf_parsed: StnGraph = serde_json::from_str(&nf_json).unwrap();
    assert!(nf_parsed.nodes[0].best_train_fitness.is_nan());
    assert!(nf_parsed.nodes[0].mean_train_fitness.is_nan());
    assert_eq!(nf_parsed.nodes[0].best_test_fitness, Some(f64::INFINITY));
    assert_eq!(nf_parsed.edges[0].mean_fitness_delta, f64::NEG_INFINITY);
    assert!(nf_parsed.metrics.best_fitness.is_nan());
    assert_eq!(
        nf_parsed.metrics.per_run[0].final_train_fitness,
        f64::INFINITY
    );
    assert_eq!(nf_parsed.to_json_pretty().unwrap(), nf_json);
}

#[test]
fn test_self_loops_and_maximization_mode() {
    let b0 = base_block(ExprNode::Terminal(0));
    let d1 = two_tree_delta(
        ExprNode::Terminal(1),
        ExprNode::Constant(1.0),
        0.5,
        SlimOperator::Sum,
    );

    // Two distinct genotypes that map to the same 2-sig-digit phenotype, then a better one,
    // then a worsening move (simulating non-elitist maximization, e.g. R²).
    let traj = RunTrajectory {
        run_label: "max_run".into(),
        group: "R2".into(),
        version: SlimVersion::PlusSig2,
        seed: 7,
        minimization: false,
        total_generations: 4,
        events: vec![
            make_event(
                0,
                1,
                vec![Arc::clone(&b0)],
                0.50,
                None,
                Some(vec![1.231, f64::NAN, f64::INFINITY]),
            ),
            make_event(
                1,
                1,
                vec![Arc::clone(&b0), Arc::clone(&d1)],
                0.55,
                None,
                Some(vec![1.234, f64::NAN, f64::INFINITY]),
            ),
            make_event(
                2,
                1,
                vec![Arc::clone(&b0)],
                0.90,
                None,
                Some(vec![2.50, 0.0, f64::NEG_INFINITY]),
            ),
            make_event(
                3,
                1,
                vec![Arc::clone(&b0), Arc::clone(&d1)],
                0.70,
                None,
                Some(vec![1.80, 0.0, f64::NEG_INFINITY]),
            ),
        ],
    };

    // Default: self-loops excluded from edges, counted on node.self_loops.
    let mut b_no_loops = StnBuilder::new(LocationMode::Phenotype { sig_digits: 2 });
    b_no_loops.add_trajectory(&traj).unwrap();
    let g_no_loops = b_no_loops.build().unwrap();
    assert_eq!(g_no_loops.nodes[0].self_loops, 1);
    assert_eq!(g_no_loops.metrics.n_edges, 2);
    assert_eq!(g_no_loops.metrics.per_run[0].path_length_to_best, Some(1));
    assert_close(g_no_loops.metrics.best_fitness, 0.90, 1e-12, "max best");
    assert!(g_no_loops.nodes[1].is_best);
    assert_eq!(
        g_no_loops.edges[0].dominant_direction,
        EdgeDirection::Improving
    );
    assert_eq!(
        g_no_loops.edges[1].dominant_direction,
        EdgeDirection::Worsening
    );

    // With include_self_loops = true: self-loop edge n0 -> n0 is emitted.
    let mut b_loops = StnBuilder::new(LocationMode::Phenotype { sig_digits: 2 })
        .with_include_self_loops(true)
        .with_best_rel_tol(1e-6);
    b_loops.add_trajectory(&traj).unwrap();
    let g_loops = b_loops.build().unwrap();
    assert_eq!(g_loops.metrics.n_edges, 3);
    assert!(g_loops
        .edges
        .iter()
        .any(|e| e.source == "n0" && e.target == "n0"));
    assert_eq!(g_loops.metrics.per_run[0].path_length_to_best, Some(2));
}

#[test]
fn test_stn_error_handling() {
    let (x_train, y_train, _, _) = synthetic_regression_data();

    // reconstruct = false rejected upfront.
    let bad_cfg = SlimConfig {
        reconstruct: false,
        ..fast_config()
    };
    assert!(matches!(
        slim_with_trajectory(&x_train, &y_train, None, None, &bad_cfg, "g", "r"),
        Err(SlimError::InvalidConfig(_))
    ));

    // Empty StnBuilder rejected.
    assert!(matches!(
        StnBuilder::new(LocationMode::Genotype).build(),
        Err(SlimError::InvalidInput(_))
    ));

    // Empty trajectory events rejected.
    let empty_traj = RunTrajectory {
        run_label: "empty".into(),
        group: "g".into(),
        version: SlimVersion::PlusSig2,
        seed: 0,
        minimization: true,
        total_generations: 0,
        events: Vec::new(),
    };
    let mut b = StnBuilder::new(LocationMode::Genotype);
    assert!(matches!(
        b.add_trajectory(&empty_traj),
        Err(SlimError::InvalidInput(_))
    ));

    // Zero hold_len rejected.
    let zero_hold = RunTrajectory {
        events: vec![make_event(
            0,
            0,
            vec![base_block(ExprNode::Terminal(0))],
            1.0,
            None,
            None,
        )],
        ..empty_traj.clone()
    };
    assert!(matches!(
        b.add_trajectory(&zero_hold),
        Err(SlimError::InvalidInput(_))
    ));

    // Mismatched minimization rejected atomically (builder remains usable for prior trajectory).
    let valid_min = RunTrajectory {
        run_label: "min".into(),
        group: "g".into(),
        version: SlimVersion::PlusSig2,
        seed: 1,
        minimization: true,
        total_generations: 1,
        events: vec![make_event(
            0,
            1,
            vec![base_block(ExprNode::Terminal(0))],
            1.0,
            None,
            None,
        )],
    };
    let valid_max = RunTrajectory {
        run_label: "max".into(),
        minimization: false,
        ..valid_min.clone()
    };
    b.add_trajectory(&valid_min).unwrap();
    assert!(matches!(
        b.add_trajectory(&valid_max),
        Err(SlimError::InvalidInput(_))
    ));
    let built = b.build().unwrap();
    assert_eq!(built.metrics.n_runs, 1);

    // Missing train_semantics rejected under Phenotype mode.
    let mut pb = StnBuilder::new(LocationMode::Phenotype { sig_digits: 2 });
    assert!(matches!(
        pb.add_trajectory(&valid_min),
        Err(SlimError::InvalidInput(_))
    ));

    // Invalid best_rel_tol rejected in build().
    let mut bad_tol = StnBuilder::new(LocationMode::Genotype).with_best_rel_tol(-1e-3);
    bad_tol.add_trajectory(&valid_min).unwrap();
    assert!(matches!(bad_tol.build(), Err(SlimError::InvalidConfig(_))));
}
