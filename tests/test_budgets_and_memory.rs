//! Hand-traced counter, early-stop, determinism, and memory-breakdown tests.

use slim_gsgp::algorithms::EarlyStoppingConfig;
use slim_gsgp::fitness::rmse;
use slim_gsgp::gp::{
    gp, gp_with_observer_and_stats, gp_with_stats, gp_with_validation_and_observer_and_stats,
    GpConfig,
};
use slim_gsgp::gsgp::{
    gsgp, gsgp_with_observer_and_stats, gsgp_with_stats, GsgpConfig, GsgpMutator,
};
use slim_gsgp::slim::{
    slim, slim_with_observer_and_stats, slim_with_stats,
    slim_with_validation_and_observer_and_stats, SlimConfig,
};
use slim_gsgp::{
    estimate_gp_memory, estimate_gsgp_memory, estimate_slim_memory, FunctionOp, GenerationStats,
    InitializerKind, Matrix, RunStats, SlimVersion,
};
use std::ops::ControlFlow;

fn linear_dataset(n_rows: usize, n_cols: usize) -> (Matrix, Vec<f64>) {
    let mut rows = Vec::with_capacity(n_rows);
    let mut y = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        let mut row = Vec::with_capacity(n_cols);
        let mut target = 0.5;
        for c in 0..n_cols {
            let val = ((r * 7 + c * 3) % 19) as f64 * 0.25 - 2.0;
            target += (c + 1) as f64 * val;
            row.push(val);
        }
        rows.push(row);
        y.push(target);
    }
    (Matrix::from_rows(&rows).unwrap(), y)
}

fn assert_stats_eq_ignoring_elapsed(a: &RunStats, b: &RunStats) {
    assert_eq!(a.generations.len(), b.generations.len());
    for (ga, gb) in a.generations.iter().zip(b.generations.iter()) {
        let a_norm = GenerationStats {
            elapsed_secs: 0.0,
            ..ga.clone()
        };
        let b_norm = GenerationStats {
            elapsed_secs: 0.0,
            ..gb.clone()
        };
        assert_eq!(
            a_norm, b_norm,
            "generation {} stats mismatch",
            ga.generation
        );
    }
}

fn assert_slices_bit_exact(a: &[f64], b: &[f64], label: &str) {
    assert_eq!(a.len(), b.len(), "{label} length mismatch");
    for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            va.to_bits(),
            vb.to_bits(),
            "{label}[{i}] bit mismatch: {va} vs {vb}"
        );
    }
}

#[test]
fn test_gp_hand_traced_counters_below_and_above_cache_cutoff() {
    let p = 10usize;
    let e = 2usize;
    let n_iter = 3usize;

    // 1. Below FIT_CACHE_MIN_ROWS (N < 128): cache disabled, no dedup, cache_saturated == true.
    let n_small = 16usize;
    let (x_small, y_small) = linear_dataset(n_small, 2);
    let cfg_small = GpConfig {
        pop_size: p,
        n_iter,
        init_depth: 2,
        max_depth: Some(2),
        p_xo: 0.5,
        elitism: true,
        n_elites: e,
        prob_const: 0.5,
        tree_functions: vec![FunctionOp::Add],
        tree_constants: vec![1.0],
        test_elite: false,
        seed: 7,
        ..GpConfig::default()
    };
    let mut snap_nodes = Vec::new();
    let (_elite, stats_small) =
        gp_with_observer_and_stats(&x_small, &y_small, None, None, &cfg_small, |snap, g| {
            snap_nodes.push((snap.elite.node_count, snap.pop_nodes));
            assert_eq!(g.unique_graph_nodes, snap.elite.node_count);
            assert_eq!(g.expanded_nodes, snap.elite.node_count);
            assert_eq!(g.pop_nodes, snap.pop_nodes);
            ControlFlow::Continue(())
        })
        .unwrap();

    assert_eq!(stats_small.generations.len(), n_iter + 1);
    for g in &stats_small.generations {
        assert_eq!(g.cache_hits, 0);
        assert_eq!(g.duplicate_candidates, 0);
        assert_eq!(g.cache_entries, 0);
        assert_eq!(g.cache_bytes, 0);
        assert!(g.cache_saturated);
        assert_eq!(g.retries, 0);
        assert_eq!(g.fallbacks, 0);
        if g.generation == 0 {
            assert_eq!(g.nominal_slots, p);
            assert_eq!(g.generated_candidates, p);
            assert_eq!(g.evaluations, p);
            assert_eq!(g.sample_cases, p * n_small);
            assert_eq!(g.copies, 0);
        } else {
            assert_eq!(g.nominal_slots, p - e);
            assert_eq!(g.generated_candidates, p - e);
            assert_eq!(g.evaluations, p - e);
            assert_eq!(g.sample_cases, (p - e) * n_small);
            assert_eq!(g.copies, e + g.fallbacks);
        }
    }
    assert_eq!(stats_small.total_nominal_slots(), p + n_iter * (p - e));
    assert_eq!(stats_small.total_evaluations(), p + n_iter * (p - e));
    assert_eq!(stats_small.total_cache_hits(), 0);
    assert_eq!(stats_small.total_duplicates(), 0);
    assert_eq!(stats_small.total_copies(), n_iter * e);

    // 2. At FIT_CACHE_MIN_ROWS (N >= 128): cache active, duplicates & cache hits guaranteed.
    let n_large = 128usize;
    let p_large = 12usize;
    let (x_large, y_large) = linear_dataset(n_large, 1);
    let cfg_large = GpConfig {
        pop_size: p_large,
        n_iter: 4,
        init_depth: 2,
        max_depth: Some(3),
        p_xo: 0.5,
        elitism: true,
        n_elites: e,
        prob_const: 0.5,
        tree_functions: vec![FunctionOp::Add],
        tree_constants: vec![1.0],
        test_elite: false,
        seed: 11,
        ..GpConfig::default()
    };
    let (_elite_large, stats_large) =
        gp_with_stats(&x_large, &y_large, None, None, &cfg_large).unwrap();
    assert_eq!(stats_large.generations.len(), 5);
    for g in &stats_large.generations {
        assert!(!g.cache_saturated);
        assert!(g.cache_entries > 0);
        assert!(g.cache_bytes > 0);
        assert_eq!(g.sample_cases, g.evaluations * n_large);
        assert_eq!(g.unique_graph_nodes, g.expanded_nodes);
        assert_eq!(g.retries, 0);
        assert_eq!(g.fallbacks, 0);
        if g.generation == 0 {
            assert_eq!(g.nominal_slots, p_large);
            assert_eq!(g.generated_candidates, p_large);
            assert_eq!(
                g.evaluations + g.cache_hits + g.duplicate_candidates,
                p_large
            );
            assert_eq!(g.cache_hits, 0);
            assert!(g.duplicate_candidates > 0);
            assert_eq!(g.copies, 0);
        } else {
            assert_eq!(g.nominal_slots, p_large - e);
            assert_eq!(g.generated_candidates, p_large - e);
            assert_eq!(
                p_large,
                e + g.evaluations + g.cache_hits + g.duplicate_candidates
            );
            assert_eq!(g.copies, e + g.fallbacks);
        }
    }
    assert!(stats_large.total_cache_hits() > 0);
    assert!(stats_large.total_duplicates() > 0);
    assert_eq!(
        stats_large.total_nominal_slots(),
        p_large + 4 * (p_large - e)
    );
    assert_eq!(stats_large.total_copies(), 4 * e);
    assert_eq!(stats_large.total_retries(), 0);
    assert_eq!(stats_large.total_fallbacks(), 0);
}

#[test]
fn test_gsgp_hand_traced_counters_across_mutators_crossover_and_reconstruct() {
    let n = 16usize;
    let p = 6usize;
    let e = 1usize;
    let (x, y) = linear_dataset(n, 1);

    // 1. Exact hand-traced TwoTreeMutation with a deterministic 1-tree grammar (Add(1.0, 1.0)).
    for reconstruct in [true, false] {
        let cfg = GsgpConfig {
            pop_size: p,
            n_iter: 2,
            init_depth: 2,
            p_xo: 0.0,
            mutator: GsgpMutator::StandardTwoTrees,
            elitism: true,
            n_elites: e,
            prob_const: 1.0,
            tree_functions: vec![FunctionOp::Add],
            tree_constants: vec![1.0],
            reconstruct,
            test_elite: false,
            seed: 5,
            ..GsgpConfig::default()
        };
        let mut dag_counts = Vec::new();
        let (_elite, stats) = gsgp_with_observer_and_stats(&x, &y, None, None, &cfg, |snap, g| {
            dag_counts.push((
                snap.elite.dag_node_count(),
                snap.elite.nodes,
                snap.pop_nodes,
            ));
            assert_eq!(
                g.unique_graph_nodes,
                if reconstruct {
                    snap.elite.dag_node_count()
                } else {
                    0
                }
            );
            assert_eq!(g.expanded_nodes, snap.elite.nodes);
            assert_eq!(g.pop_nodes, snap.pop_nodes);
            ControlFlow::Continue(())
        })
        .unwrap();

        let g0 = &stats.generations[0];
        assert_eq!(g0.nominal_slots, p);
        assert_eq!(g0.generated_candidates, p);
        assert_eq!(g0.evaluations, p);
        assert_eq!(g0.sample_cases, p * n);
        assert_eq!(g0.cache_hits, 0);
        assert_eq!(g0.duplicate_candidates, 0);
        assert_eq!(g0.copies, 0);
        assert_eq!(g0.cache_entries, 0);
        assert_eq!(g0.cache_bytes, 0);

        // Gen 1: all 2*(P-E)=10 random trees are Add(1,1); first misses, remaining 9 are intra-gen duplicates.
        let g1 = &stats.generations[1];
        assert_eq!(g1.nominal_slots, p - e);
        assert_eq!(g1.generated_candidates, p - e);
        assert_eq!(g1.evaluations, p - e);
        assert_eq!(g1.sample_cases, (p - e) * n);
        assert_eq!(g1.cache_hits, 0);
        assert_eq!(g1.duplicate_candidates, 2 * (p - e) - 1);
        assert_eq!(g1.copies, e);
        assert_eq!(g1.retries, 0);
        assert_eq!(g1.fallbacks, 0);
        assert_eq!(g1.cache_entries, 1);
        assert!(g1.cache_bytes > 0);
        assert!(!g1.cache_saturated);

        // Gen 2: Add(1,1) is now cached, so all 2*(P-E)=10 random trees hit the cache.
        let g2 = &stats.generations[2];
        assert_eq!(g2.evaluations, p - e);
        assert_eq!(g2.cache_hits, 2 * (p - e));
        assert_eq!(g2.duplicate_candidates, 0);
        assert_eq!(g2.copies, e);
        assert_eq!(g2.cache_entries, 1);
    }

    // 2. OneTreeMutation + Crossover (p_xo = 0.5) populates both raw and logistic caches.
    let cfg_mix = GsgpConfig {
        pop_size: 10,
        n_iter: 3,
        init_depth: 2,
        p_xo: 0.5,
        mutator: GsgpMutator::StandardOneTree,
        elitism: true,
        n_elites: 2,
        prob_const: 0.5,
        tree_functions: vec![FunctionOp::Add],
        tree_constants: vec![1.0],
        reconstruct: true,
        test_elite: false,
        seed: 19,
        ..GsgpConfig::default()
    };
    let (elite_mix, stats_mix) = gsgp_with_stats(&x, &y, None, None, &cfg_mix).unwrap();
    assert_eq!(stats_mix.generations.len(), 4);
    for g in &stats_mix.generations {
        assert_eq!(g.retries, 0);
        assert_eq!(g.fallbacks, 0);
        if g.generation >= 1 {
            assert_eq!(g.evaluations, 8);
            assert_eq!(g.sample_cases, 8 * n);
            assert_eq!(g.copies, 2);
            assert!(g.cache_entries > 0);
            assert!(g.cache_bytes > 0);
        }
    }
    assert_eq!(
        stats_mix.generations.last().unwrap().unique_graph_nodes,
        elite_mix.dag_node_count()
    );
    assert!(stats_mix.total_cache_hits() > 0);
}

#[test]
fn test_slim_hand_traced_counters_cache_dups_fallbacks_and_reconstruct() {
    let n = 16usize;
    let p = 6usize;
    let e = 1usize;
    let (x, y) = linear_dataset(n, 1);

    // 1. Hand-traced PlusSig2 and MulSig2 with deterministic 1-tree grammar (Add(1.0, 1.0)).
    for version in [SlimVersion::PlusSig2, SlimVersion::MulSig2] {
        for reconstruct in [true, false] {
            let cfg = SlimConfig {
                slim_version: version,
                pop_size: p,
                n_iter: 2,
                init_depth: 2,
                p_inflate: 1.0,
                max_depth: None,
                elitism: true,
                n_elites: e,
                prob_const: 1.0,
                tree_functions: vec![FunctionOp::Add],
                tree_constants: vec![1.0],
                reconstruct,
                test_elite: false,
                seed: 23,
                ..SlimConfig::default()
            };
            let (_elite, stats) =
                slim_with_observer_and_stats(&x, &y, None, None, &cfg, false, |snap, g| {
                    if reconstruct {
                        assert!(g.unique_graph_nodes > 0);
                        assert!(g.unique_graph_nodes <= g.expanded_nodes);
                    } else {
                        assert_eq!(g.unique_graph_nodes, 0);
                    }
                    assert_eq!(g.expanded_nodes, snap.elite.nodes_count);
                    assert_eq!(g.pop_nodes, snap.pop_nodes);
                    ControlFlow::Continue(())
                })
                .unwrap();

            let g0 = &stats.generations[0];
            assert_eq!(g0.nominal_slots, p);
            assert_eq!(g0.evaluations, p);
            assert_eq!(g0.sample_cases, p * n);
            assert_eq!(g0.copies, 0);
            assert_eq!(g0.retries, 0);
            assert_eq!(g0.fallbacks, 0);

            let g1 = &stats.generations[1];
            assert_eq!(g1.nominal_slots, p - e);
            assert_eq!(g1.generated_candidates, p - e);
            assert_eq!(g1.evaluations, p - e);
            assert_eq!(g1.sample_cases, (p - e) * n);
            assert_eq!(g1.cache_hits, 0);
            assert_eq!(g1.duplicate_candidates, 2 * (p - e) - 1);
            assert_eq!(g1.copies, e);
            assert_eq!(g1.retries, 0);
            assert_eq!(g1.fallbacks, 0);
            assert_eq!(g1.cache_entries, 1);

            let g2 = &stats.generations[2];
            assert_eq!(g2.evaluations, p - e);
            assert_eq!(g2.cache_hits, 2 * (p - e));
            assert_eq!(g2.duplicate_candidates, 0);
            assert_eq!(g2.copies, e);
            assert_eq!(g2.retries, 0);
            assert_eq!(g2.fallbacks, 0);
        }
    }

    // 2. Forced SLIM depth-cap fallbacks -> OffspringPlan::Copy, retries == 0, copies = E + fallbacks.
    for version in [SlimVersion::PlusSig2, SlimVersion::MulSig2] {
        let cfg_cap = SlimConfig {
            slim_version: version,
            pop_size: p,
            n_iter: 2,
            init_depth: 2,
            initializer: InitializerKind::Full,
            p_inflate: 1.0,
            max_depth: Some(2),
            allow_shallow_max_depth: true,
            copy_parent: true,
            elitism: true,
            n_elites: e,
            test_elite: false,
            seed: 29,
            ..SlimConfig::default()
        };
        let (_elite, stats) = slim_with_stats(&x, &y, None, None, &cfg_cap).unwrap();
        for g in &stats.generations[1..] {
            assert_eq!(g.retries, 0);
            assert_eq!(g.fallbacks, p - e);
            assert_eq!(g.copies, e + (p - e));
            assert_eq!(g.evaluations, 0);
            assert_eq!(g.sample_cases, 0);
        }
    }
}

#[test]
fn test_early_stop_control_flow_break_runs_test_eval_and_truncates_stats() {
    let (x_train, y_train) = linear_dataset(24, 3);
    let (x_test, y_test) = linear_dataset(10, 3);
    let stop_gen = 2usize;

    // GP early stop at gen 2.
    let gp_cfg = GpConfig {
        pop_size: 12,
        n_iter: 6,
        init_depth: 3,
        test_elite: true,
        seed: 42,
        ..GpConfig::default()
    };
    let mut gp_gen2_preds = None;
    let (gp_elite, gp_stats) = gp_with_observer_and_stats(
        &x_train,
        &y_train,
        Some(&x_test),
        Some(&y_test),
        &gp_cfg,
        |snap, _g| {
            if snap.generation == stop_gen {
                gp_gen2_preds = Some(snap.elite.predict(&x_test).unwrap());
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        },
    )
    .unwrap();
    assert_eq!(gp_stats.generations.len(), stop_gen + 1);
    assert_eq!(
        gp_stats
            .generations
            .iter()
            .map(|g| g.generation)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    let gp_final_preds = gp_elite.predict(&x_test).unwrap();
    assert_slices_bit_exact(&gp_final_preds, gp_gen2_preds.as_ref().unwrap(), "gp_break");
    assert_eq!(
        gp_elite.test_fitness.unwrap().to_bits(),
        rmse(&y_test, &gp_final_preds).to_bits()
    );

    // GSGP early stop at gen 2 (both reconstruct = true and false).
    for reconstruct in [true, false] {
        let gsgp_cfg = GsgpConfig {
            pop_size: 12,
            n_iter: 6,
            init_depth: 3,
            reconstruct,
            test_elite: true,
            seed: 42,
            ..GsgpConfig::default()
        };
        let mut captured_fit = None;
        let (gsgp_elite, gsgp_stats) = gsgp_with_observer_and_stats(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &gsgp_cfg,
            |snap, _g| {
                if snap.generation == stop_gen {
                    captured_fit = snap.elite.fitness;
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
        )
        .unwrap();
        assert_eq!(gsgp_stats.generations.len(), stop_gen + 1);
        assert_eq!(gsgp_elite.fitness, captured_fit);
        assert!(gsgp_elite.test_fitness.is_some());
        if reconstruct {
            let preds = gsgp_elite.predict(&x_test).unwrap();
            assert!((gsgp_elite.test_fitness.unwrap() - rmse(&y_test, &preds)).abs() < 1e-12);
        }
    }

    // SLIM early stop at gen 0 and gen 2.
    for break_at in [0usize, 2usize] {
        let slim_cfg = SlimConfig {
            slim_version: SlimVersion::PlusSig2,
            pop_size: 12,
            n_iter: 6,
            init_depth: 3,
            reconstruct: true,
            test_elite: true,
            seed: 42,
            ..SlimConfig::default()
        };
        let mut captured_preds = None;
        let (slim_elite, slim_stats) = slim_with_observer_and_stats(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &slim_cfg,
            false,
            |snap, _g| {
                if snap.generation == break_at {
                    captured_preds = Some(snap.elite.predict(&x_test).unwrap());
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
        )
        .unwrap();
        assert_eq!(slim_stats.generations.len(), break_at + 1);
        let preds = slim_elite.predict(&x_test).unwrap();
        assert_slices_bit_exact(&preds, captured_preds.as_ref().unwrap(), "slim_break");
        assert!((slim_elite.test_fitness.unwrap() - rmse(&y_test, &preds)).abs() < 1e-12);
    }
}

#[test]
fn test_stats_entrypoints_bit_exact_and_parallel_deterministic() {
    let (x_train, y_train) = linear_dataset(140, 4);
    let (x_test, y_test) = linear_dataset(20, 4);

    // GP equivalence + 1t vs 4t determinism.
    let gp_1 = GpConfig {
        pop_size: 16,
        n_iter: 4,
        init_depth: 3,
        max_depth: Some(5),
        n_jobs: 1,
        test_elite: true,
        seed: 77,
        ..GpConfig::default()
    };
    let gp_4 = GpConfig {
        n_jobs: 4,
        ..gp_1.clone()
    };
    let e_base = gp(&x_train, &y_train, Some(&x_test), Some(&y_test), &gp_1).unwrap();
    let (e_stat1, s_gp1) =
        gp_with_stats(&x_train, &y_train, Some(&x_test), Some(&y_test), &gp_1).unwrap();
    let (e_stat4, s_gp4) =
        gp_with_stats(&x_train, &y_train, Some(&x_test), Some(&y_test), &gp_4).unwrap();
    assert_eq!(e_base.expr, e_stat1.expr);
    assert_eq!(e_stat1.expr, e_stat4.expr);
    assert_slices_bit_exact(
        &e_base.predict(&x_test).unwrap(),
        &e_stat1.predict(&x_test).unwrap(),
        "gp_base_vs_stats",
    );
    assert_slices_bit_exact(
        &e_stat1.predict(&x_test).unwrap(),
        &e_stat4.predict(&x_test).unwrap(),
        "gp_1_vs_4",
    );
    assert_stats_eq_ignoring_elapsed(&s_gp1, &s_gp4);

    // GSGP equivalence + 1t vs 4t determinism.
    let gsgp_1 = GsgpConfig {
        pop_size: 16,
        n_iter: 4,
        init_depth: 3,
        p_xo: 0.4,
        mutator: GsgpMutator::StandardTwoTrees,
        n_jobs: 1,
        reconstruct: true,
        test_elite: true,
        seed: 77,
        ..GsgpConfig::default()
    };
    let gsgp_4 = GsgpConfig {
        n_jobs: 4,
        ..gsgp_1.clone()
    };
    let g_base = gsgp(&x_train, &y_train, Some(&x_test), Some(&y_test), &gsgp_1).unwrap();
    let (g_stat1, s_gsgp1) =
        gsgp_with_stats(&x_train, &y_train, Some(&x_test), Some(&y_test), &gsgp_1).unwrap();
    let (g_stat4, s_gsgp4) =
        gsgp_with_stats(&x_train, &y_train, Some(&x_test), Some(&y_test), &gsgp_4).unwrap();
    assert_eq!(
        g_base.fitness.unwrap().to_bits(),
        g_stat1.fitness.unwrap().to_bits()
    );
    assert_eq!(
        g_stat1.test_fitness.unwrap().to_bits(),
        g_stat4.test_fitness.unwrap().to_bits()
    );
    assert_slices_bit_exact(
        &g_base.predict(&x_test).unwrap(),
        &g_stat1.predict(&x_test).unwrap(),
        "gsgp_base_vs_stats",
    );
    assert_slices_bit_exact(
        &g_stat1.predict(&x_test).unwrap(),
        &g_stat4.predict(&x_test).unwrap(),
        "gsgp_1_vs_4",
    );
    assert_stats_eq_ignoring_elapsed(&s_gsgp1, &s_gsgp4);

    // SLIM equivalence + 1t vs 4t determinism for PlusSig2 and MulSig2.
    for version in [SlimVersion::PlusSig2, SlimVersion::MulSig2] {
        let slim_1 = SlimConfig {
            slim_version: version,
            pop_size: 16,
            n_iter: 4,
            init_depth: 3,
            p_inflate: 0.6,
            n_jobs: 1,
            reconstruct: true,
            test_elite: true,
            seed: 77,
            ..SlimConfig::default()
        };
        let slim_4 = SlimConfig {
            n_jobs: 4,
            ..slim_1.clone()
        };
        let l_base = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &slim_1).unwrap();
        let (l_stat1, s_slim1) =
            slim_with_stats(&x_train, &y_train, Some(&x_test), Some(&y_test), &slim_1).unwrap();
        let (l_stat4, s_slim4) =
            slim_with_stats(&x_train, &y_train, Some(&x_test), Some(&y_test), &slim_4).unwrap();
        assert_eq!(
            l_base.fitness.unwrap().to_bits(),
            l_stat1.fitness.unwrap().to_bits()
        );
        assert_eq!(
            l_stat1.test_fitness.unwrap().to_bits(),
            l_stat4.test_fitness.unwrap().to_bits()
        );
        assert_slices_bit_exact(
            &l_base.predict(&x_test).unwrap(),
            &l_stat1.predict(&x_test).unwrap(),
            "slim_base_vs_stats",
        );
        assert_slices_bit_exact(
            &l_stat1.predict(&x_test).unwrap(),
            &l_stat4.predict(&x_test).unwrap(),
            "slim_1_vs_4",
        );
        assert_stats_eq_ignoring_elapsed(&s_slim1, &s_slim4);
    }
}

#[test]
fn test_memory_estimators_invariants() {
    let assert_component_sum = |m: &slim_gsgp::MemoryBreakdown, p: usize, n_train: usize| {
        assert_eq!(m.baseline_8pn_bytes, 8 * p * n_train);
        assert_eq!(
            m.total_estimated_bytes,
            m.shared_blocks_bytes
                + m.parents_bytes
                + m.offspring_bytes
                + m.pending_caches_bytes
                + m.scratch_bytes
        );
    };

    // GP: n_train < 128 -> zero cache bytes; n_train >= 128 -> 4 MiB cache.
    let gp_cfg = GpConfig {
        pop_size: 40,
        n_elites: 2,
        test_elite: true,
        ..GpConfig::default()
    };
    let gp_127 = estimate_gp_memory(&gp_cfg, 127, 30, 10);
    let gp_128 = estimate_gp_memory(&gp_cfg, 128, 30, 10);
    assert_component_sum(&gp_127, 40, 127);
    assert_component_sum(&gp_128, 40, 128);
    assert_eq!(gp_127.pending_caches_bytes, 0);
    assert_eq!(gp_128.pending_caches_bytes, 4 * 1024 * 1024);

    // GSGP: TwoTree > OneTree cache; !reconstruct && test_elite includes eager n_test in pop semantics.
    let gsgp_eager_no_test = estimate_gsgp_memory(
        &GsgpConfig {
            pop_size: 40,
            n_elites: 2,
            reconstruct: false,
            test_elite: true,
            mutator: GsgpMutator::StandardTwoTrees,
            ..GsgpConfig::default()
        },
        200,
        0,
        10,
    );
    let gsgp_eager_with_test = estimate_gsgp_memory(
        &GsgpConfig {
            pop_size: 40,
            n_elites: 2,
            reconstruct: false,
            test_elite: true,
            mutator: GsgpMutator::StandardTwoTrees,
            ..GsgpConfig::default()
        },
        200,
        50,
        10,
    );
    let gsgp_one_tree = estimate_gsgp_memory(
        &GsgpConfig {
            pop_size: 40,
            n_elites: 2,
            reconstruct: true,
            test_elite: true,
            mutator: GsgpMutator::StandardOneTree,
            p_xo: 0.0,
            ..GsgpConfig::default()
        },
        200,
        50,
        10,
    );
    assert_component_sum(&gsgp_eager_no_test, 40, 200);
    assert_component_sum(&gsgp_eager_with_test, 40, 200);
    assert_component_sum(&gsgp_one_tree, 40, 200);
    assert!(gsgp_eager_with_test.parents_bytes > gsgp_eager_no_test.parents_bytes);
    assert!(gsgp_eager_with_test.offspring_bytes > gsgp_eager_no_test.offspring_bytes);
    assert!(gsgp_eager_with_test.pending_caches_bytes > gsgp_one_tree.pending_caches_bytes);

    // SLIM: train_agg accounted when avg_blocks > 1, eager n_test accounted when !reconstruct && test_elite,
    // and TwoTree (PlusSig2) > OneTree (PlusSig1) when reconstruct == true.
    let slim_plus_1block = estimate_slim_memory(
        &SlimConfig {
            slim_version: SlimVersion::PlusSig2,
            pop_size: 40,
            n_elites: 2,
            reconstruct: true,
            test_elite: true,
            ..SlimConfig::default()
        },
        200,
        50,
        10,
        1,
    );
    let slim_plus_4blocks = estimate_slim_memory(
        &SlimConfig {
            slim_version: SlimVersion::PlusSig2,
            pop_size: 40,
            n_elites: 2,
            reconstruct: true,
            test_elite: true,
            ..SlimConfig::default()
        },
        200,
        50,
        10,
        4,
    );
    let slim_plus_1tree = estimate_slim_memory(
        &SlimConfig {
            slim_version: SlimVersion::PlusSig1,
            pop_size: 40,
            n_elites: 2,
            reconstruct: true,
            test_elite: true,
            ..SlimConfig::default()
        },
        200,
        50,
        10,
        4,
    );
    let slim_eager_no_test = estimate_slim_memory(
        &SlimConfig {
            slim_version: SlimVersion::MulSig2,
            pop_size: 40,
            n_elites: 2,
            reconstruct: false,
            test_elite: false,
            ..SlimConfig::default()
        },
        200,
        50,
        10,
        4,
    );
    let slim_eager_with_test = estimate_slim_memory(
        &SlimConfig {
            slim_version: SlimVersion::MulSig2,
            pop_size: 40,
            n_elites: 2,
            reconstruct: false,
            test_elite: true,
            ..SlimConfig::default()
        },
        200,
        50,
        10,
        4,
    );
    for m in [
        &slim_plus_1block,
        &slim_plus_4blocks,
        &slim_plus_1tree,
        &slim_eager_no_test,
        &slim_eager_with_test,
    ] {
        assert_component_sum(m, 40, 200);
    }
    assert!(slim_plus_4blocks.parents_bytes > slim_plus_1block.parents_bytes);
    assert!(slim_plus_4blocks.offspring_bytes > slim_plus_1block.offspring_bytes);
    assert!(slim_plus_4blocks.shared_blocks_bytes > slim_plus_1tree.shared_blocks_bytes);
    assert!(slim_eager_with_test.shared_blocks_bytes > slim_eager_no_test.shared_blocks_bytes);
    assert!(slim_eager_with_test.parents_bytes > slim_eager_no_test.parents_bytes);
    assert!(slim_eager_with_test.offspring_bytes > slim_eager_no_test.offspring_bytes);
    let slim_eager_n0 = estimate_slim_memory(
        &SlimConfig {
            slim_version: SlimVersion::MulSig2,
            pop_size: 40,
            n_elites: 2,
            reconstruct: false,
            test_elite: true,
            ..SlimConfig::default()
        },
        200,
        0,
        10,
        4,
    );
    assert!(slim_eager_with_test.total_estimated_bytes > slim_eager_n0.total_estimated_bytes);
}

#[test]
fn test_early_stopping_run_stats_and_observer_parity() {
    let (x_train, y_train) = linear_dataset(24, 2);
    let (x_val, y_val) = linear_dataset(6, 2);
    let (x_test, y_test) = linear_dataset(6, 2);

    let gp_cfg = GpConfig {
        pop_size: 16,
        n_iter: 12,
        init_depth: 3,
        max_depth: Some(6),
        early_stopping: EarlyStoppingConfig {
            validation_fraction: Some(0.25),
            patience: Some(3),
            min_delta: 0.0,
            target_fitness: None,
        },
        seed: 51,
        n_jobs: 1,
        ..GpConfig::default()
    };
    let mut gp_last_gen = 0;
    let (gp_elite, gp_stats) = gp_with_validation_and_observer_and_stats(
        &x_train,
        &y_train,
        None,
        Some(&x_test),
        Some(&y_test),
        &gp_cfg,
        |snap, g| {
            gp_last_gen = snap.generation;
            assert_eq!(g.generation, snap.generation);
            assert_eq!(g.unique_graph_nodes, snap.elite.node_count);
            ControlFlow::Continue(())
        },
    )
    .unwrap();
    assert_eq!(gp_stats.generations.len(), gp_last_gen + 1);
    assert!(gp_stats.best_validation_fitness.is_some());
    assert!(gp_stats.best_generation <= gp_last_gen);
    assert!(gp_elite.test_fitness.is_some());

    let slim_cfg = SlimConfig {
        pop_size: 16,
        n_iter: 12,
        init_depth: 3,
        max_depth: Some(12),
        early_stopping: EarlyStoppingConfig {
            patience: Some(3),
            min_delta: 0.0,
            target_fitness: None,
            validation_fraction: None,
        },
        seed: 51,
        n_jobs: 1,
        ..SlimConfig::default()
    };
    let mut slim_last_gen = 0;
    let (slim_elite, slim_stats) = slim_with_validation_and_observer_and_stats(
        &x_train,
        &y_train,
        Some((&x_val, &y_val)),
        Some(&x_test),
        Some(&y_test),
        &slim_cfg,
        true,
        |snap, g| {
            slim_last_gen = snap.generation;
            assert_eq!(g.generation, snap.generation);
            assert_eq!(g.expanded_nodes, snap.elite.nodes_count);
            ControlFlow::Continue(())
        },
    )
    .unwrap();
    assert_eq!(slim_stats.generations.len(), slim_last_gen + 1);
    assert!(slim_stats.best_validation_fitness.is_some());
    assert!(slim_stats.best_generation <= slim_last_gen);
    assert!(slim_elite.test_fitness.is_some());
}
