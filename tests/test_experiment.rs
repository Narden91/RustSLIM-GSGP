use serde_json::json;
use slim_gsgp::experiment::{
    DatasetSummary, ExperimentDir, ExperimentManifest, MetricsSummary, EXPERIMENT_SCHEMA_VERSION,
};
use slim_gsgp::explain::{explain_slim_on_data, FormatOptions, SlimExplanation};
use slim_gsgp::slim::{slim, SlimBlock, SlimConfig, SlimIndividual};
use slim_gsgp::stn::{
    slim_with_trajectory, LocationMode, RunTrajectory, StnBuilder, StnGraph, TrajectoryEvent,
};
use slim_gsgp::tree::ExprNode;
use slim_gsgp::types::{
    FitnessKind, FitnessMetric, FunctionOp, LogLevel, Matrix, SlimError, SlimOperator, SlimVersion,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "slim_gsgp_experiment_test_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&path);
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn synthetic_data() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let make = |offset: usize, n: usize| -> (Matrix, Vec<f64>) {
        let mut rows = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let t = (offset + i) as f64 * 0.25 - 2.0;
            let x0 = t;
            let x1 = t * 0.5 + 1.0;
            let x2 = (t * 0.6).sin();
            rows.push(vec![x0, x1, x2]);
            y.push(1.5 * x0 - 0.8 * x1 + 0.4 * x2 + 2.0);
        }
        (Matrix::from_rows(&rows).unwrap(), y)
    };
    let (x_train, y_train) = make(0, 18);
    let (x_test, y_test) = make(18, 8);
    (x_train, y_train, x_test, y_test)
}

fn fast_config(seed: u64) -> SlimConfig {
    SlimConfig {
        pop_size: 14,
        n_iter: 6,
        init_depth: 3,
        max_depth: Some(12),
        p_inflate: 0.5,
        reconstruct: true,
        test_elite: true,
        log_level: LogLevel::None,
        verbose: false,
        seed,
        ..SlimConfig::default()
    }
}

fn make_event(
    first_gen: usize,
    hold_len: usize,
    blocks: Vec<Arc<SlimBlock>>,
    train_fitness: f64,
    test_fitness: Option<f64>,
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
        train_semantics: None,
    }
}

fn parse_csv_row(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else {
            match ch {
                ',' => {
                    fields.push(std::mem::take(&mut current));
                }
                '"' => in_quotes = true,
                _ => current.push(ch),
            }
        }
    }
    fields.push(current);
    fields
}

#[test]
fn experiment_dir_creates_subdirectories_and_normalizes_relative_paths() {
    let tmp = TempDir::new("dirs");
    let exp = ExperimentDir::create(tmp.path()).unwrap();

    assert_eq!(exp.root(), tmp.path());
    assert!(exp.metrics_dir().is_dir());
    assert!(exp.models_dir().is_dir());
    assert!(exp.stn_dir().is_dir());
    assert!(exp.plots_dir().is_dir());

    let nested = exp.metrics_dir().join("study_summary.csv");
    assert_eq!(exp.relative_path(&nested), "metrics/study_summary.csv");
    assert!(!exp.relative_path(&nested).contains('\\'));

    assert!(matches!(
        ExperimentDir::create(""),
        Err(SlimError::InvalidInput(_))
    ));
}

#[test]
fn save_slim_model_writes_all_five_artifacts_and_roundtrips() {
    let tmp = TempDir::new("model");
    let exp = ExperimentDir::create(tmp.path()).unwrap();
    let (x_train, y_train, x_test, y_test) = synthetic_data();

    let cfg = fast_config(42);
    let elite = slim(&x_train, &y_train, Some(&x_test), Some(&y_test), &cfg).unwrap();
    let names = ["f0", "f1", "f2"];
    let opts = FormatOptions {
        feature_names: Some(&names),
        ..FormatOptions::default()
    };
    let metric = FitnessMetric::Builtin(FitnessKind::Rmse);
    let train_exp = explain_slim_on_data(&elite, &x_train, &y_train, &metric, true, &opts).unwrap();
    let test_exp = explain_slim_on_data(&elite, &x_test, &y_test, &metric, true, &opts).unwrap();

    let paths = exp
        .save_slim_model(
            "synth_slim",
            &elite,
            Some(&train_exp),
            Some(&test_exp),
            &opts,
        )
        .unwrap();

    assert!(paths.model_json.is_file());
    assert!(paths.tree_txt.is_file());
    assert!(paths.tree_dot.is_file());
    let mut index = slim_gsgp::ArtifactIndex::default();
    exp.register_model(&mut index, &paths);
    assert_eq!(index.models.len(), 5);
    assert_eq!(index.models[0], exp.relative_path(&paths.model_json));
    let train_json_path = paths.explain_train_json.as_ref().unwrap();
    let test_json_path = paths.explain_test_json.as_ref().unwrap();
    assert!(train_json_path.is_file());
    assert!(test_json_path.is_file());

    let reloaded = SlimIndividual::load_from_file(&paths.model_json).unwrap();
    assert_eq!(
        reloaded.predict(&x_test).unwrap(),
        elite.predict(&x_test).unwrap()
    );

    let tree_txt = fs::read_to_string(&paths.tree_txt).unwrap();
    assert!(tree_txt.contains("SLIM-GSGP Model"));
    assert!(tree_txt.contains("SLIM-GSGP Explanation"));

    let tree_dot = fs::read_to_string(&paths.tree_dot).unwrap();
    assert!(tree_dot.trim_start().starts_with("digraph slim_model"));
    assert!(tree_dot.trim_end().ends_with('}'));

    let loaded_train: SlimExplanation =
        serde_json::from_str(&fs::read_to_string(train_json_path).unwrap()).unwrap();
    let loaded_test: SlimExplanation =
        serde_json::from_str(&fs::read_to_string(test_json_path).unwrap()).unwrap();
    assert_eq!(loaded_train.complexity, train_exp.complexity);
    assert_eq!(loaded_test.full_fitness, test_exp.full_fitness);

    let minimal = exp
        .save_slim_model("synth_minimal", &elite, None, None, &opts)
        .unwrap();
    assert!(minimal.model_json.is_file());
    assert!(minimal.tree_txt.is_file());
    assert!(minimal.tree_dot.is_file());
    assert!(minimal.explain_train_json.is_none());
    assert!(minimal.explain_test_json.is_none());
}

#[test]
fn save_stn_metrics_trajectories_and_manifest_roundtrip_with_csv_escaping() {
    let tmp = TempDir::new("bundle");
    let exp = ExperimentDir::create(tmp.path()).unwrap();

    let base = Arc::new(SlimBlock::Base(ExprNode::Binary {
        op: FunctionOp::Add,
        left: Box::new(ExprNode::Terminal(0)),
        right: Box::new(ExprNode::Constant(1.0)),
    }));
    let delta1 = Arc::new(SlimBlock::TwoTreeDelta {
        tree1: ExprNode::Terminal(1),
        tree2: ExprNode::Constant(0.5),
        ms: 0.75,
        operator: SlimOperator::Sum,
    });
    let delta2 = Arc::new(SlimBlock::TwoTreeDelta {
        tree1: ExprNode::Terminal(2),
        tree2: ExprNode::Terminal(0),
        ms: 0.25,
        operator: SlimOperator::Sum,
    });

    let traj_quoted = RunTrajectory {
        run_label: "run, \"1\"".to_string(),
        group: "SLIM+SIG2, \"high\"".to_string(),
        version: SlimVersion::PlusSig2,
        seed: 1,
        minimization: true,
        total_generations: 6,
        events: vec![
            make_event(0, 2, vec![Arc::clone(&base)], 10.0, Some(10.5)),
            make_event(
                2,
                3,
                vec![Arc::clone(&base), Arc::clone(&delta1)],
                6.0,
                Some(6.25),
            ),
            make_event(5, 1, vec![Arc::clone(&base)], 5.5, Some(5.75)),
        ],
    };
    let traj_plain = RunTrajectory {
        run_label: "run_2".to_string(),
        group: "SLIM+SIG2 (p=0.2)".to_string(),
        version: SlimVersion::PlusSig2,
        seed: 2,
        minimization: true,
        total_generations: 4,
        events: vec![
            make_event(0, 1, vec![Arc::clone(&base)], 9.0, None),
            make_event(
                1,
                2,
                vec![Arc::clone(&base), Arc::clone(&delta1)],
                7.0,
                None,
            ),
            make_event(
                3,
                1,
                vec![Arc::clone(&base), Arc::clone(&delta2)],
                4.5,
                None,
            ),
        ],
    };

    let trajectories = vec![traj_quoted, traj_plain];
    let mut builder = StnBuilder::new(LocationMode::Genotype);
    for traj in &trajectories {
        builder.add_trajectory(traj).unwrap();
    }
    let graph = builder.build().unwrap();

    let stn_paths = exp.save_stn("study_stn", &graph).unwrap();
    let loaded_graph: StnGraph =
        serde_json::from_str(&fs::read_to_string(&stn_paths.graph_json).unwrap()).unwrap();
    assert_eq!(loaded_graph.metrics.n_runs, 2);
    assert_eq!(loaded_graph.nodes.len(), graph.nodes.len());

    let stn_dot = fs::read_to_string(&stn_paths.graph_dot).unwrap();
    assert!(stn_dot.starts_with("digraph stn"));

    let runs_csv = fs::read_to_string(&stn_paths.runs_csv).unwrap();
    let runs_lines: Vec<&str> = runs_csv.lines().collect();
    assert_eq!(runs_lines.len(), 3);
    assert_eq!(
        runs_lines[0],
        "group,run_label,seed,n_unique_nodes,n_transitions,compression_ratio,reached_best,path_length_to_best,final_train_fitness,final_test_fitness,final_size,final_nodes_count,inflate,deflate,branch_switch,base_change"
    );
    let r1 = parse_csv_row(runs_lines[1]);
    assert_eq!(r1.len(), 16);
    assert_eq!(r1[0], "SLIM+SIG2, \"high\"");
    assert_eq!(r1[1], "run, \"1\"");
    assert_eq!(r1[12], "1");
    assert_eq!(r1[13], "1");
    let r2 = parse_csv_row(runs_lines[2]);
    assert_eq!(r2.len(), 16);
    assert_eq!(r2[9], "");
    assert_eq!(r2[14], "1");

    let summary =
        MetricsSummary::from_trajectories(&trajectories, "rmse", Some(12.0), Some(11.5)).unwrap();
    assert_eq!(summary.runs.len(), 2);
    assert_eq!(summary.runs[0].inflate_count, 1);
    assert_eq!(summary.runs[0].deflate_count, 1);
    assert!((summary.runs[0].deflate_share - 0.5).abs() < 1e-12);
    assert_eq!(summary.runs[1].inflate_count, 1);
    assert_eq!(summary.runs[1].deflate_count, 0);
    assert!((summary.runs[1].deflate_share - 0.0).abs() < 1e-12);

    let (summary_json, summary_csv) = exp.save_metrics_summary("study", &summary).unwrap();
    let loaded_summary: MetricsSummary =
        serde_json::from_str(&fs::read_to_string(&summary_json).unwrap()).unwrap();
    assert_metrics_summary_eq(&loaded_summary, &summary);

    let summary_text = fs::read_to_string(&summary_csv).unwrap();
    let summary_lines: Vec<&str> = summary_text.lines().collect();
    assert_eq!(summary_lines.len(), 3);
    assert_eq!(
        summary_lines[0],
        "group,run_label,seed,train_fitness,test_fitness,final_size,final_nodes,final_depth,inflate_count,deflate_count,deflate_share"
    );
    let s1 = parse_csv_row(summary_lines[1]);
    assert_eq!(s1.len(), 11);
    assert_eq!(s1[0], "SLIM+SIG2, \"high\"");
    assert_eq!(s1[1], "run, \"1\"");
    assert_eq!(s1[10], "0.5");
    let s2 = parse_csv_row(summary_lines[2]);
    assert_eq!(s2.len(), 11);
    assert_eq!(s2[4], "");

    let conv_csv = exp.save_trajectories_csv("study", &trajectories).unwrap();
    let conv_text = fs::read_to_string(&conv_csv).unwrap();
    let conv_lines: Vec<&str> = conv_text.lines().collect();
    assert_eq!(conv_lines.len(), 1 + 6 + 4);
    assert_eq!(
        conv_lines[0],
        "group,run_label,seed,generation,train_fitness,test_fitness,size,nodes_count,depth"
    );
    let c_gen0 = parse_csv_row(conv_lines[1]);
    assert_eq!(c_gen0[0], "SLIM+SIG2, \"high\"");
    assert_eq!(c_gen0[1], "run, \"1\"");
    assert_eq!(c_gen0[3], "0");
    assert_eq!(c_gen0[6], "1");
    let c_gen4 = parse_csv_row(conv_lines[5]);
    assert_eq!(c_gen4[3], "4");
    assert_eq!(c_gen4[6], "2");
    let c_gen5 = parse_csv_row(conv_lines[6]);
    assert_eq!(c_gen5[3], "5");
    assert_eq!(c_gen5[6], "1");
    let c_run2_last = parse_csv_row(conv_lines[10]);
    assert_eq!(c_run2_last[1], "run_2");
    assert_eq!(c_run2_last[3], "3");
    assert_eq!(c_run2_last[5], "");

    let mut invalid = trajectories.clone();
    invalid[1].events[0].hold_len = 0;
    assert!(exp.save_trajectories_csv("study", &invalid).is_err());
    assert_eq!(fs::read_to_string(&conv_csv).unwrap(), conv_text);
    assert!(fs::read_dir(exp.metrics_dir()).unwrap().all(|entry| !entry
        .unwrap()
        .path()
        .to_string_lossy()
        .ends_with(".tmp")));

    let mut manifest = ExperimentManifest::new("unit_bundle", "Synthetic experiment bundle test");
    manifest.datasets.insert(
        "synthetic".to_string(),
        DatasetSummary {
            dataset: "synthetic".to_string(),
            display_name: "Synthetic".to_string(),
            unit: "units".to_string(),
            split: "70/30".to_string(),
            n_train: 18,
            n_test: 8,
            train_mean: 1.0,
            train_mean_train_rmse: 12.0,
            train_mean_test_rmse: 11.5,
            config: BTreeMap::from([("n_iter".to_string(), json!(5))]),
        },
    );
    exp.register_stn(&mut manifest.artifacts, &stn_paths);
    assert_eq!(manifest.artifacts.metrics, ["metrics/study_stn_runs.csv"]);
    manifest
        .artifacts
        .metrics
        .push(exp.relative_path(&conv_csv));
    manifest
        .artifacts
        .metrics
        .push(exp.relative_path(&summary_json));

    exp.save_manifest(&manifest).unwrap();
    let (reader, loaded_manifest) = ExperimentDir::open(tmp.path()).unwrap();
    assert_eq!(
        loaded_manifest.summary_names().collect::<Vec<_>>(),
        ["study"]
    );
    assert_metrics_summary_eq(&reader.load_metrics_summary("study").unwrap(), &summary);
    assert!(reader.load_metrics_summary("../study").is_err());
    let mut unsupported = manifest.clone();
    unsupported.schema_version += 1;
    exp.save_manifest(&unsupported).unwrap();
    assert!(ExperimentDir::open(tmp.path()).is_err());

    assert_eq!(loaded_manifest.schema_version, EXPERIMENT_SCHEMA_VERSION);
    assert_eq!(loaded_manifest, manifest);
    assert_eq!(
        loaded_manifest.artifacts.stn,
        ["stn/study_stn.json", "stn/study_stn.dot"]
    );
}

#[test]
fn real_trajectories_expand_to_exact_total_generations_in_csv() {
    let tmp = TempDir::new("real_trajs");
    let exp = ExperimentDir::create(tmp.path()).unwrap();
    let (x_train, y_train, x_test, y_test) = synthetic_data();

    let mut trajs = Vec::new();
    for seed in 1..=2 {
        let cfg = fast_config(seed);
        let (_elite, traj) = slim_with_trajectory(
            &x_train,
            &y_train,
            Some(&x_test),
            Some(&y_test),
            &cfg,
            "SLIM+SIG2",
            format!("s{seed}"),
        )
        .unwrap();
        assert_eq!(traj.total_generations, cfg.n_iter + 1);
        trajs.push(traj);
    }

    let conv_csv = exp.save_trajectories_csv("real", &trajs).unwrap();
    let expected_rows: usize = trajs.iter().map(|t| t.total_generations).sum();
    let lines: Vec<String> = fs::read_to_string(&conv_csv)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(lines.len(), 1 + expected_rows);
}

#[test]
fn invalid_artifact_names_are_rejected_across_all_save_methods() {
    let tmp = TempDir::new("invalid_names");
    let exp = ExperimentDir::create(tmp.path()).unwrap();
    let (x_train, y_train, x_test, y_test) = synthetic_data();

    let cfg = fast_config(7);
    let (elite, traj) = slim_with_trajectory(
        &x_train,
        &y_train,
        Some(&x_test),
        Some(&y_test),
        &cfg,
        "SLIM+SIG2",
        "s7",
    )
    .unwrap();
    let mut builder = StnBuilder::new(LocationMode::Genotype);
    builder.add_trajectory(&traj).unwrap();
    let graph = builder.build().unwrap();
    let summary =
        MetricsSummary::from_trajectories(std::slice::from_ref(&traj), "rmse", None, None).unwrap();
    let opts = FormatOptions::default();

    for bad_name in ["", "../escape", "a/b", "a\\b"] {
        assert!(
            matches!(
                exp.save_slim_model(bad_name, &elite, None, None, &opts),
                Err(SlimError::InvalidInput(_))
            ),
            "save_slim_model accepted '{bad_name}'"
        );
        assert!(
            matches!(
                exp.save_stn(bad_name, &graph),
                Err(SlimError::InvalidInput(_))
            ),
            "save_stn accepted '{bad_name}'"
        );
        assert!(
            matches!(
                exp.save_metrics_summary(bad_name, &summary),
                Err(SlimError::InvalidInput(_))
            ),
            "save_metrics_summary accepted '{bad_name}'"
        );
        assert!(
            matches!(
                exp.save_trajectories_csv(bad_name, std::slice::from_ref(&traj)),
                Err(SlimError::InvalidInput(_))
            ),
            "save_trajectories_csv accepted '{bad_name}'"
        );
    }
}

#[test]
fn metrics_summary_rejects_empty_and_direction_mismatch() {
    assert!(matches!(
        MetricsSummary::from_trajectories(&[], "rmse", None, None),
        Err(SlimError::InvalidInput(_))
    ));

    let base = Arc::new(SlimBlock::Base(ExprNode::Terminal(0)));
    let min_traj = RunTrajectory {
        run_label: "r1".to_string(),
        group: "g".to_string(),
        version: SlimVersion::PlusSig2,
        seed: 1,
        minimization: true,
        total_generations: 1,
        events: vec![make_event(0, 1, vec![Arc::clone(&base)], 1.0, None)],
    };
    let max_traj = RunTrajectory {
        run_label: "r2".to_string(),
        group: "g".to_string(),
        version: SlimVersion::PlusSig2,
        seed: 2,
        minimization: false,
        total_generations: 1,
        events: vec![make_event(0, 1, vec![base], 1.0, None)],
    };

    assert!(matches!(
        MetricsSummary::from_trajectories(&[min_traj, max_traj], "rmse", None, None),
        Err(SlimError::InvalidInput(_))
    ));
}

fn assert_opt_f64_eq(lhs: Option<f64>, rhs: Option<f64>) {
    match (lhs, rhs) {
        (None, None) => {}
        (Some(a), Some(b)) if a.is_nan() && b.is_nan() => {}
        (Some(a), Some(b)) => assert_eq!(a, b),
        _ => panic!("mismatched Option<f64>: {lhs:?} vs {rhs:?}"),
    }
}

fn assert_f64_nan_eq(lhs: f64, rhs: f64) {
    if lhs.is_nan() && rhs.is_nan() {
        return;
    }
    assert_eq!(lhs, rhs);
}

fn assert_metrics_summary_eq(lhs: &MetricsSummary, rhs: &MetricsSummary) {
    assert_eq!(lhs.metric_name, rhs.metric_name);
    assert_eq!(lhs.minimization, rhs.minimization);
    assert_opt_f64_eq(lhs.baseline_train, rhs.baseline_train);
    assert_opt_f64_eq(lhs.baseline_test, rhs.baseline_test);
    assert_eq!(lhs.runs, rhs.runs);
    assert_eq!(lhs.group_stats.len(), rhs.group_stats.len());
    for (g_l, g_r) in lhs.group_stats.iter().zip(rhs.group_stats.iter()) {
        assert_eq!(g_l.group, g_r.group);
        assert_eq!(g_l.metric, g_r.metric);
        assert_eq!(g_l.summary.n, g_r.summary.n);
        assert_f64_nan_eq(g_l.summary.min, g_r.summary.min);
        assert_f64_nan_eq(g_l.summary.median, g_r.summary.median);
        assert_f64_nan_eq(g_l.summary.max, g_r.summary.max);
        assert_f64_nan_eq(g_l.summary.mean, g_r.summary.mean);
        assert_f64_nan_eq(g_l.summary.std_sample, g_r.summary.std_sample);
        assert_f64_nan_eq(g_l.summary.iqr, g_r.summary.iqr);
        assert_f64_nan_eq(g_l.summary.ci95_low, g_r.summary.ci95_low);
        assert_f64_nan_eq(g_l.summary.ci95_high, g_r.summary.ci95_high);
    }
}

#[test]
fn metrics_summary_computes_deterministic_group_stats_and_legacy_serde_compat() {
    let base = Arc::new(SlimBlock::Base(ExprNode::Terminal(0)));
    let make_traj = |group: &str, seed: u64, train: f64, test: Option<f64>| RunTrajectory {
        run_label: format!("{group}_s{seed}"),
        group: group.to_string(),
        version: SlimVersion::PlusSig2,
        seed,
        minimization: true,
        total_generations: 1,
        events: vec![make_event(0, 1, vec![Arc::clone(&base)], train, test)],
    };

    let trajs = vec![
        make_traj("B", 1, 10.0, Some(11.0)),
        make_traj("A", 1, 2.0, Some(3.0)),
        make_traj("B", 2, 14.0, Some(15.0)),
        make_traj("A", 2, 4.0, Some(5.0)),
        make_traj("A", 3, 6.0, None),
    ];

    let summary = MetricsSummary::from_trajectories(&trajs, "rmse", None, None).unwrap();
    // Deterministic BTreeMap group order: A (train, test), then B (train, test).
    assert_eq!(summary.group_stats.len(), 4);
    assert_eq!(summary.group_stats[0].group, "A");
    assert_eq!(summary.group_stats[0].metric, "rmse");
    assert_eq!(summary.group_stats[0].summary.n, 3);
    assert!((summary.group_stats[0].summary.mean - 4.0).abs() < 1e-14);
    assert!((summary.group_stats[0].summary.std_sample - 2.0).abs() < 1e-14);
    assert!(summary.group_stats[0].summary.ci95_low.is_finite());

    assert_eq!(summary.group_stats[1].group, "A");
    assert_eq!(summary.group_stats[1].metric, "test_rmse");
    assert_eq!(summary.group_stats[1].summary.n, 2);
    assert!((summary.group_stats[1].summary.mean - 4.0).abs() < 1e-14);

    assert_eq!(summary.group_stats[2].group, "B");
    assert_eq!(summary.group_stats[2].metric, "rmse");
    assert_eq!(summary.group_stats[2].summary.n, 2);
    assert!((summary.group_stats[2].summary.mean - 12.0).abs() < 1e-14);

    // JSON roundtrip preserves finite group_stats cleanly.
    let roundtrip: MetricsSummary =
        serde_json::from_str(&serde_json::to_string(&summary).unwrap()).unwrap();
    assert_metrics_summary_eq(&roundtrip, &summary);

    // Legacy v0.2.0 JSON without group_stats deserializes cleanly with empty group_stats.
    let legacy_json = json!({
        "metric_name": "rmse",
        "minimization": true,
        "baseline_train": null,
        "baseline_test": null,
        "runs": []
    })
    .to_string();
    let legacy: MetricsSummary = serde_json::from_str(&legacy_json).unwrap();
    assert!(legacy.group_stats.is_empty());
}
