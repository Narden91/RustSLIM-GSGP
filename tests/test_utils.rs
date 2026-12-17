use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use slim_gsgp::diversity::{gsgp_pop_div_from_vectors, niche_entropy};
use slim_gsgp::logger::{
    drop_experiment_from_logger, log_generation, log_settings, GenerationLog, RunInfo,
};
use slim_gsgp::selection::get_best_indices;
use slim_gsgp::utils::{train_test_split, train_test_split_indices};
use slim_gsgp::{LogLevel, Matrix, SlimError};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "slim_gsgp_test_utils_{label}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

#[test]
fn test_get_best_max_30_shuffles() {
    // Port of slim-main/tests/test_utils.py::test_get_best_max
    let mut fitnesses = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let mut rng = ChaCha8Rng::seed_from_u64(42);

    for _ in 0..30 {
        fitnesses.shuffle(&mut rng);
        let (elite_indices, best_idx) = get_best_indices(&fitnesses, 3, false);

        assert_eq!(elite_indices.len(), 3);
        let elite_vals: Vec<f64> = elite_indices.iter().map(|&i| fitnesses[i]).collect();
        assert_eq!(elite_vals, vec![5.0, 4.0, 3.0]);
        assert_eq!(fitnesses[best_idx], 5.0);
        assert_eq!(elite_indices[0], best_idx);
    }
}

#[test]
fn test_get_best_min_30_shuffles() {
    // Port of slim-main/tests/test_utils.py::test_get_best_min
    let mut fitnesses = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let mut rng = ChaCha8Rng::seed_from_u64(99);

    for _ in 0..30 {
        fitnesses.shuffle(&mut rng);
        let (elite_indices, best_idx) = get_best_indices(&fitnesses, 3, true);

        assert_eq!(elite_indices.len(), 3);
        let elite_vals: Vec<f64> = elite_indices.iter().map(|&i| fitnesses[i]).collect();
        assert_eq!(elite_vals, vec![1.0, 2.0, 3.0]);
        assert_eq!(fitnesses[best_idx], 1.0);
        assert_eq!(elite_indices[0], best_idx);
    }
}

#[test]
fn test_get_best_indices_edge_cases_and_nan() {
    let fitnesses = [f64::NAN, 4.0, 1.0, f64::NAN, 5.0];

    let (elites_min, best_min) = get_best_indices(&fitnesses, 3, true);
    assert_eq!(best_min, 2);
    assert_eq!(elites_min, vec![2, 1, 4]);

    let (elites_max, best_max) = get_best_indices(&fitnesses, 3, false);
    assert_eq!(best_max, 4);
    assert_eq!(elites_max, vec![4, 1, 2]);

    let (zero_elites, best_zero) = get_best_indices(&fitnesses, 0, true);
    assert!(zero_elites.is_empty());
    assert_eq!(best_zero, 2);

    let (clamped, best_clamped) = get_best_indices(&fitnesses, 20, false);
    assert_eq!(clamped.len(), fitnesses.len());
    assert_eq!(best_clamped, 4);
}

#[test]
fn test_train_test_split_indices_behavior() {
    let (tr1, te1) = train_test_split_indices(20, 0.25, true, 74).unwrap();
    let (tr2, te2) = train_test_split_indices(20, 0.25, true, 74).unwrap();
    assert_eq!(tr1, tr2);
    assert_eq!(te1, te2);
    assert_eq!(te1.len(), 5);
    assert_eq!(tr1.len(), 15);

    let mut combined = [tr1.clone(), te1.clone()].concat();
    combined.sort_unstable();
    assert_eq!(combined, (0..20).collect::<Vec<_>>());

    let (tr_other, te_other) = train_test_split_indices(20, 0.25, true, 75).unwrap();
    assert_ne!((tr1, te1), (tr_other, te_other));

    let (tr_seq, te_seq) = train_test_split_indices(10, 0.3, false, 0).unwrap();
    assert_eq!(te_seq, vec![0, 1, 2]);
    assert_eq!(tr_seq, vec![3, 4, 5, 6, 7, 8, 9]);

    for bad_p in [0.0, -0.1, 1.0, 1.2, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            train_test_split_indices(10, bad_p, true, 0),
            Err(SlimError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        train_test_split_indices(1, 0.5, true, 0),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        train_test_split_indices(10, 0.05, true, 0),
        Err(SlimError::InvalidInput(_))
    ));
}

#[test]
fn test_train_test_split_matrix_alignment_and_errors() {
    let rows: Vec<Vec<f64>> = (0..12)
        .map(|i| vec![i as f64, (i * 10) as f64, -(i as f64)])
        .collect();
    let x = Matrix::from_rows(&rows).unwrap();
    let y: Vec<f64> = (0..12).map(|i| (i * 100) as f64).collect();

    let (x_tr, x_te, y_tr, y_te) = train_test_split(&x, &y, 0.25, true, 7).unwrap();
    assert_eq!(x_tr.n_rows(), 9);
    assert_eq!(x_te.n_rows(), 3);
    assert_eq!(x_tr.n_cols(), 3);
    assert_eq!(x_te.n_cols(), 3);

    for (r, &yv) in y_tr.iter().enumerate() {
        let id = x_tr.get(r, 0);
        assert_eq!(x_tr.get(r, 1), id * 10.0);
        assert_eq!(x_tr.get(r, 2), -id);
        assert_eq!(yv, id * 100.0);
    }
    for (r, &yv) in y_te.iter().enumerate() {
        let id = x_te.get(r, 0);
        assert_eq!(x_te.get(r, 1), id * 10.0);
        assert_eq!(x_te.get(r, 2), -id);
        assert_eq!(yv, id * 100.0);
    }

    assert!(matches!(
        train_test_split(&x, &[1.0, 2.0], 0.25, true, 7),
        Err(SlimError::ShapeMismatch { .. })
    ));
}

#[test]
fn test_niche_entropy_properties() {
    assert_eq!(niche_entropy(&[], 10), 0.0);
    assert_eq!(niche_entropy(&[5], 10), 0.0);
    assert_eq!(niche_entropy(&[7, 7, 7, 7], 10), 0.0);
    assert_eq!(niche_entropy(&[1, 3, 5, 7], 0), 0.0);
    assert_eq!(niche_entropy(&[1, 3, 5, 7], 1), 0.0);

    // Equal mass in 2 niches -> ln(2)
    let h_two = niche_entropy(&[2, 2, 10, 10], 4);
    assert!((h_two - 2.0_f64.ln()).abs() < 1e-12);

    // Unequal split: [1, 1, 1, 9] with 4 niches -> p = [3/4, 1/4]
    let p1 = 0.75_f64;
    let p2 = 0.25_f64;
    let expected = -(p1 * p1.ln() + p2 * p2.ln());
    let h_skew = niche_entropy(&[1, 1, 1, 9], 4);
    assert!((h_skew - expected).abs() < 1e-12);

    // Maximum value is placed in the last closed bin [lo, max].
    let h_uniform4 = niche_entropy(&[0, 1, 2, 3], 4);
    assert!((h_uniform4 - 4.0_f64.ln()).abs() < 1e-12);
}

#[test]
fn test_gsgp_pop_div_from_vectors_properties() {
    assert_eq!(gsgp_pop_div_from_vectors(&[]), 0.0);
    let a = [1.0, 2.0];
    assert_eq!(gsgp_pop_div_from_vectors(&[&a]), 0.0);
    assert_eq!(gsgp_pop_div_from_vectors(&[&a, &a, &a]), 0.0);

    let v0 = [0.0, 0.0];
    let v1 = [3.0, 4.0]; // d(0,1) = 5
    let v2 = [0.0, 4.0]; // d(0,2) = 4, d(1,2) = 3
    let base = gsgp_pop_div_from_vectors(&[&v0, &v1, &v2]);
    assert!((base - 24.0 / 9.0).abs() < 1e-12);

    // Permutation invariance
    let permuted = gsgp_pop_div_from_vectors(&[&v2, &v0, &v1]);
    assert!((permuted - base).abs() < 1e-12);

    // Positive scaling homogeneity
    let s0 = [0.0, 0.0];
    let s1 = [9.0, 12.0];
    let s2 = [0.0, 12.0];
    let scaled = gsgp_pop_div_from_vectors(&[&s0, &s1, &s2]);
    assert!((scaled - 3.0 * base).abs() < 1e-12);
}

#[test]
fn test_logger_levels_settings_and_drop_experiment() {
    let dir = temp_dir("logger");
    let run_a = RunInfo {
        algo: "SLIM+SIG2".to_string(),
        run_id: "exp-a".to_string(),
        dataset_name: "airfoil".to_string(),
    };
    let run_b = RunInfo {
        algo: "SLIM+SIG2".to_string(),
        run_id: "exp-b".to_string(),
        dataset_name: "airfoil, v2".to_string(),
    };
    let run_c = RunInfo {
        algo: "StandardGP".to_string(),
        run_id: "exp-c".to_string(),
        dataset_name: "boston".to_string(),
    };

    let nodes = [5, 7, 9];
    let fits = [1.5, 2.0, 3.25];
    let entry = GenerationLog {
        seed: 74,
        generation: 0,
        elite_fit: 1.5,
        timing: 0.02,
        pop_nodes: 21,
        elite_test_fit: Some(1.75),
        elite_nodes: 5,
        diversity: Some(0.65),
        fit_std: Some(0.72),
        all_nodes: Some(&nodes),
        all_fits: Some(&fits),
    };

    // Level 0 must be a complete no-op
    let noop_path = dir.join("never_created").join("noop.csv");
    log_generation(&noop_path, LogLevel::None, &run_a, &entry).unwrap();
    assert!(!noop_path.exists());

    // Levels 1..=4 column layouts
    let expected_cols = [
        (LogLevel::Basic, 11usize, "1"),
        (LogLevel::Diversity, 13, "2"),
        (LogLevel::Population, 13, "3"),
        (LogLevel::Full, 15, "4"),
    ];
    for (level, n_cols, level_tag) in expected_cols {
        let p = dir.join(format!("level_{level_tag}.csv"));
        log_generation(&p, level, &run_a, &entry).unwrap();
        let line = fs::read_to_string(&p).unwrap();
        let cols: Vec<&str> = line.trim_end().split(',').collect();
        assert_eq!(cols.len(), n_cols, "unexpected col count for {level:?}");
        assert_eq!(cols[0], "SLIM+SIG2");
        assert_eq!(cols[1], "exp-a");
        assert_eq!(cols[2], "airfoil");
        assert_eq!(cols[n_cols - 1], level_tag);
    }

    // log_settings creates parent dirs and CSV-escapes JSON with commas and quotes
    let settings_path = dir.join("nested").join("run_settings.csv");
    let settings_json = r#"{"algo":"SLIM+SIG2","pop_size":50,"note":"a,b"}"#;
    log_settings(&settings_path, "exp-a", settings_json).unwrap();
    let settings_raw = fs::read_to_string(&settings_path).unwrap();
    assert!(settings_raw.starts_with("exp-a,\"{"));
    assert!(settings_raw.contains("\"\"algo\"\":\"\"SLIM+SIG2\"\""));

    // drop_experiment_from_logger: explicit id and None (drops last run_id)
    let log_path = dir.join("multi.csv");
    log_generation(&log_path, LogLevel::Basic, &run_a, &entry).unwrap();
    log_generation(&log_path, LogLevel::Basic, &run_b, &entry).unwrap();
    log_generation(&log_path, LogLevel::Basic, &run_b, &entry).unwrap();
    log_generation(&log_path, LogLevel::Basic, &run_c, &entry).unwrap();

    drop_experiment_from_logger(Some("exp-b"), &log_path).unwrap();
    let after_drop_b = fs::read_to_string(&log_path).unwrap();
    let lines_b: Vec<&str> = after_drop_b.lines().collect();
    assert_eq!(lines_b.len(), 2);
    assert!(lines_b[0].contains(",exp-a,"));
    assert!(lines_b[1].contains(",exp-c,"));

    drop_experiment_from_logger(None, &log_path).unwrap();
    let after_drop_last = fs::read_to_string(&log_path).unwrap();
    let lines_last: Vec<&str> = after_drop_last.lines().collect();
    assert_eq!(lines_last.len(), 1);
    assert!(lines_last[0].contains(",exp-a,"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_public_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<slim_gsgp::Matrix>();
    assert_send_sync::<slim_gsgp::Dataset>();
    assert_send_sync::<slim_gsgp::SlimError>();
    assert_send_sync::<slim_gsgp::GpConfig>();
    assert_send_sync::<slim_gsgp::GpIndividual>();
    assert_send_sync::<slim_gsgp::GpPopulation>();
    assert_send_sync::<slim_gsgp::GsgpConfig>();
    assert_send_sync::<slim_gsgp::GsgpTree>();
    assert_send_sync::<slim_gsgp::GsgpNode>();
    assert_send_sync::<slim_gsgp::SlimConfig>();
    assert_send_sync::<slim_gsgp::SlimIndividual>();
    assert_send_sync::<slim_gsgp::SlimPopulation>();
    assert_send_sync::<slim_gsgp::FitnessMetric>();
    assert_send_sync::<slim_gsgp::ExprNode>();
    assert_send_sync::<slim_gsgp::TreeSpec<'_>>();
}

#[test]
fn test_matrix_constructors_accessors_overflow_and_large_niche_entropy() {
    let zeros = Matrix::zeros(2, 3).unwrap();
    assert_eq!(zeros.n_rows(), 2);
    assert_eq!(zeros.n_cols(), 3);
    assert_eq!(
        zeros.to_rows(),
        vec![vec![0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0]]
    );
    assert!(matches!(
        Matrix::zeros(0, 3),
        Err(SlimError::InvalidInput(_))
    ));

    let rows = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
    let mat = Matrix::from_rows(&rows).unwrap();
    assert_eq!(mat.to_rows(), rows);
    assert_eq!(mat.try_col(0), Some(&[1.0, 4.0][..]));
    assert_eq!(mat.try_col(2), Some(&[3.0, 6.0][..]));
    assert_eq!(mat.try_col(3), None);
    assert_eq!(mat.try_get(1, 2), Some(6.0));
    assert_eq!(mat.try_get(2, 0), None);
    assert_eq!(mat.try_get(0, 3), None);

    let overflow_dim = 1usize << (usize::BITS / 2);
    assert!(matches!(
        Matrix::from_col_major(overflow_dim, overflow_dim, vec![]),
        Err(SlimError::InvalidInput(_))
    ));

    // Exact 128-bit integer binning keeps memory O(len) for huge n_niches
    // and avoids f64 precision collapse when min_val > 2^53.
    let huge_niches = 1_000_000_000usize;
    let h_huge_bins = niche_entropy(&[1, 1, 5, 5], huge_niches);
    assert!((h_huge_bins - 2.0_f64.ln()).abs() < 1e-12);

    #[cfg(target_pointer_width = "64")]
    {
        let base: usize = (1usize << 54) + 1;
        let h_large_min = niche_entropy(&[base, base + 1, base + 2, base + 3], 4);
        assert!((h_large_min - 4.0_f64.ln()).abs() < 1e-12);

        let h_large_and_huge = niche_entropy(&[base, base, base + 2, base + 2], huge_niches);
        assert!((h_large_and_huge - 2.0_f64.ln()).abs() < 1e-12);
    }
}
