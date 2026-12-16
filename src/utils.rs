use crate::types::{FunctionOp, Matrix, Result, SlimError};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static RUN_ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Splits `0..n_samples` into `(train_indices, test_indices)`.
///
/// Uses `ChaCha8Rng::seed_from_u64(seed)` when `shuffle` is true, with
/// `split = floor(p_test * n_samples)`, `test = indices[..split]`, and
/// `train = indices[split..]`, matching Python `slim_gsgp.utils.utils.train_test_split`.
pub fn train_test_split_indices(
    n_samples: usize,
    p_test: f64,
    shuffle: bool,
    seed: u64,
) -> Result<(Vec<usize>, Vec<usize>)> {
    if !p_test.is_finite() || p_test <= 0.0 || p_test >= 1.0 {
        return Err(SlimError::InvalidInput(format!(
            "p_test must be strictly between 0 and 1, got {p_test}"
        )));
    }
    if n_samples < 2 {
        return Err(SlimError::InvalidInput(format!(
            "n_samples must be at least 2 to split, got {n_samples}"
        )));
    }

    let split = (p_test * n_samples as f64).floor() as usize;
    if split == 0 || split >= n_samples {
        return Err(SlimError::InvalidInput(format!(
            "p_test={p_test} on {n_samples} samples produces an empty train or test split"
        )));
    }

    let mut indices: Vec<usize> = (0..n_samples).collect();
    if shuffle {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        indices.shuffle(&mut rng);
    }

    let test = indices[..split].to_vec();
    let train = indices[split..].to_vec();
    Ok((train, test))
}

/// Checks that feature matrix `x` and target slice `y` have the same number of samples.
pub fn check_matching_samples(x: &Matrix, y: &[f64]) -> Result<()> {
    if x.n_rows() != y.len() {
        return Err(SlimError::ShapeMismatch {
            expected: format!("y length {} matching x rows", x.n_rows()),
            actual: format!("y length {}", y.len()),
        });
    }
    Ok(())
}

/// Splits feature matrix `x` and targets `y` into `(x_train, x_test, y_train, y_test)`.
pub fn train_test_split(
    x: &Matrix,
    y: &[f64],
    p_test: f64,
    shuffle: bool,
    seed: u64,
) -> Result<(Matrix, Matrix, Vec<f64>, Vec<f64>)> {
    check_matching_samples(x, y)?;

    let (train_idx, test_idx) = train_test_split_indices(x.n_rows(), p_test, shuffle, seed)?;
    let x_train = x.select_rows(&train_idx)?;
    let x_test = x.select_rows(&test_idx)?;
    let y_train: Vec<f64> = train_idx.iter().map(|&i| y[i]).collect();
    let y_test: Vec<f64> = test_idx.iter().map(|&i| y[i]).collect();

    Ok((x_train, x_test, y_train, y_test))
}

/// Samples uniformly in `[lower, upper)`.
///
/// Safe when `lower == upper` (returns `lower`) and swaps bounds if `lower > upper`.
/// Returns `NaN` if either bound is non-finite.
pub fn sample_uniform<R: Rng>(lower: f64, upper: f64, rng: &mut R) -> f64 {
    if !lower.is_finite() || !upper.is_finite() {
        return f64::NAN;
    }
    let (lo, hi) = if lower <= upper {
        (lower, upper)
    } else {
        (upper, lower)
    };
    if lo == hi {
        return lo;
    }
    rng.gen_range(lo..hi)
}

/// Population standard deviation (`ddof = 0`), matching `numpy.std`.
///
/// Returns `0.0` for empty slices.
pub fn std_dev(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    var.sqrt()
}

/// Common algorithm parameters validated across GP, GSGP, and SLIM-GSGP entry points.
#[derive(Debug, Clone, Copy)]
pub struct CommonValidation<'a> {
    pub x_train: &'a Matrix,
    pub y_train: &'a [f64],
    pub x_test: Option<&'a Matrix>,
    pub y_test: Option<&'a [f64]>,
    pub pop_size: usize,
    pub n_iter: usize,
    pub elitism: bool,
    pub n_elites: usize,
    pub init_depth: usize,
    pub prob_const: f64,
    pub tree_functions: &'a [FunctionOp],
    pub tree_constants: &'a [f64],
    pub n_jobs: usize,
    pub tournament_size: usize,
}

/// Validates shared dataset shapes and hyperparameters across GP, GSGP, and SLIM-GSGP.
pub fn validate_common_inputs(v: &CommonValidation<'_>) -> Result<()> {
    if v.x_train.n_rows() != v.y_train.len() {
        return Err(SlimError::ShapeMismatch {
            expected: format!("y_train length {} matching x_train rows", v.x_train.n_rows()),
            actual: format!("y_train length {}", v.y_train.len()),
        });
    }

    match (v.x_test, v.y_test) {
        (Some(x_test), Some(y_test)) => {
            if x_test.n_cols() != v.x_train.n_cols() {
                return Err(SlimError::ShapeMismatch {
                    expected: format!(
                        "x_test with {} columns matching x_train",
                        v.x_train.n_cols()
                    ),
                    actual: format!("{} columns", x_test.n_cols()),
                });
            }
            if x_test.n_rows() != y_test.len() {
                return Err(SlimError::ShapeMismatch {
                    expected: format!("y_test length {} matching x_test rows", x_test.n_rows()),
                    actual: format!("y_test length {}", y_test.len()),
                });
            }
        }
        (Some(x_test), None) => {
            if x_test.n_cols() != v.x_train.n_cols() {
                return Err(SlimError::ShapeMismatch {
                    expected: format!(
                        "x_test with {} columns matching x_train",
                        v.x_train.n_cols()
                    ),
                    actual: format!("{} columns", x_test.n_cols()),
                });
            }
        }
        (None, Some(_)) => {
            return Err(SlimError::InvalidInput(
                "y_test cannot be provided without x_test".into(),
            ));
        }
        (None, None) => {}
    }

    if v.pop_size == 0 {
        return Err(SlimError::InvalidConfig(
            "pop_size must be at least 1".into(),
        ));
    }
    if v.n_iter == 0 {
        return Err(SlimError::InvalidConfig(
            "n_iter must be greater than 0".into(),
        ));
    }
    if v.init_depth < 2 {
        return Err(SlimError::InvalidConfig(
            "init_depth must be at least 2".into(),
        ));
    }
    if !v.prob_const.is_finite() || !(0.0..=1.0).contains(&v.prob_const) {
        return Err(SlimError::InvalidConfig(format!(
            "prob_const must be between 0 and 1, got {}",
            v.prob_const
        )));
    }
    if v.tree_functions.is_empty() {
        return Err(SlimError::InvalidConfig(
            "tree_functions must be non-empty".into(),
        ));
    }
    if v.tree_constants.is_empty() {
        return Err(SlimError::InvalidConfig(
            "tree_constants must be non-empty".into(),
        ));
    }
    if !v.tree_constants.iter().all(|c| c.is_finite()) {
        return Err(SlimError::InvalidConfig(
            "tree_constants must contain only finite numbers".into(),
        ));
    }
    if v.n_jobs == 0 {
        return Err(SlimError::InvalidConfig(
            "n_jobs must be at least 1".into(),
        ));
    }
    if v.tournament_size < 2 {
        return Err(SlimError::InvalidConfig(
            "tournament_size must be at least 2".into(),
        ));
    }
    if v.elitism {
        if v.n_elites == 0 {
            return Err(SlimError::InvalidConfig(
                "n_elites must be at least 1 when elitism is enabled".into(),
            ));
        }
        if v.n_elites > v.pop_size {
            return Err(SlimError::InvalidConfig(format!(
                "n_elites ({}) cannot exceed pop_size ({})",
                v.n_elites, v.pop_size
            )));
        }
    }

    Ok(())
}

/// Validates mutation step bounds `ms_lower <= ms_upper` (both finite).
pub fn validate_ms_bounds(ms_lower: f64, ms_upper: f64) -> Result<()> {
    if !ms_lower.is_finite() || !ms_upper.is_finite() {
        return Err(SlimError::InvalidConfig(
            "ms_lower and ms_upper must be finite numbers".into(),
        ));
    }
    if ms_lower > ms_upper {
        return Err(SlimError::InvalidConfig(format!(
            "ms_lower ({ms_lower}) must be <= ms_upper ({ms_upper})"
        )));
    }
    Ok(())
}

/// Generates a process-unique lowercase hex run identifier from timestamp, atomic counter, and seed.
pub fn new_run_id(seed: u64) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = RUN_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{nanos:016x}{seq:08x}{seed:08x}")
}

/// Builds a dedicated Rayon thread pool when `n_jobs > 1`, or returns `Ok(None)` for sequential execution.
pub fn build_thread_pool(n_jobs: usize) -> Result<Option<rayon::ThreadPool>> {
    if n_jobs <= 1 {
        return Ok(None);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(n_jobs)
        .build()
        .map(Some)
        .map_err(|err| {
            SlimError::InvalidConfig(format!("failed to build thread pool ({n_jobs} jobs): {err}"))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::default_constants;

    fn sample_matrix(rows: usize, cols: usize) -> Matrix {
        let data: Vec<Vec<f64>> = (0..rows)
            .map(|r| (0..cols).map(|c| (r * cols + c) as f64).collect())
            .collect();
        Matrix::from_rows(&data).unwrap()
    }

    #[test]
    fn train_test_split_indices_is_deterministic_and_disjoint() {
        let (tr1, te1) = train_test_split_indices(10, 0.3, true, 42).unwrap();
        let (tr2, te2) = train_test_split_indices(10, 0.3, true, 42).unwrap();
        assert_eq!(tr1, tr2);
        assert_eq!(te1, te2);
        assert_eq!(te1.len(), 3);
        assert_eq!(tr1.len(), 7);

        let mut all = [tr1, te1].concat();
        all.sort_unstable();
        assert_eq!(all, (0..10).collect::<Vec<_>>());
    }

    #[test]
    fn train_test_split_indices_no_shuffle_and_errors() {
        let (tr, te) = train_test_split_indices(10, 0.3, false, 0).unwrap();
        assert_eq!(te, vec![0, 1, 2]);
        assert_eq!(tr, vec![3, 4, 5, 6, 7, 8, 9]);

        assert!(train_test_split_indices(10, 0.0, true, 0).is_err());
        assert!(train_test_split_indices(10, 1.0, true, 0).is_err());
        assert!(train_test_split_indices(10, f64::NAN, true, 0).is_err());
        assert!(train_test_split_indices(1, 0.5, true, 0).is_err());
        assert!(train_test_split_indices(10, 0.05, true, 0).is_err());
    }

    #[test]
    fn train_test_split_preserves_row_target_alignment() {
        let x = sample_matrix(10, 2);
        let y: Vec<f64> = (0..10).map(|i| (i * 2) as f64).collect();
        let (x_tr, x_te, y_tr, y_te) = train_test_split(&x, &y, 0.2, true, 99).unwrap();

        assert_eq!(x_tr.n_rows(), 8);
        assert_eq!(x_te.n_rows(), 2);
        assert_eq!(y_tr.len(), 8);
        assert_eq!(y_te.len(), 2);

        // In sample_matrix(10, 2), col 0 equals row_idx * 2 == y[row_idx]
        for r in 0..x_tr.n_rows() {
            assert_eq!(x_tr.get(r, 0), y_tr[r]);
        }
        for r in 0..x_te.n_rows() {
            assert_eq!(x_te.get(r, 0), y_te[r]);
        }

        assert!(train_test_split(&x, &[1.0, 2.0], 0.2, true, 0).is_err());
    }

    #[test]
    fn sample_uniform_handles_equal_and_swapped_bounds() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        assert_eq!(sample_uniform(0.5, 0.5, &mut rng), 0.5);
        assert!(sample_uniform(f64::NAN, 1.0, &mut rng).is_nan());

        for _ in 0..50 {
            let v = sample_uniform(2.0, 5.0, &mut rng);
            assert!((2.0..5.0).contains(&v));
            let s = sample_uniform(5.0, 2.0, &mut rng);
            assert!((2.0..5.0).contains(&s));
        }
    }

    #[test]
    fn std_dev_matches_population_std() {
        assert_eq!(std_dev(&[]), 0.0);
        assert_eq!(std_dev(&[42.0]), 0.0);
        assert_eq!(std_dev(&[3.0, 3.0, 3.0]), 0.0);
        let vals = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert!((std_dev(&vals) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn validate_common_inputs_accepts_valid_and_rejects_invalid() {
        let x_tr = sample_matrix(4, 2);
        let y_tr = [1.0, 2.0, 3.0, 4.0];
        let x_te = sample_matrix(2, 2);
        let y_te = [5.0, 6.0];
        let funcs = FunctionOp::default_set();
        let consts = default_constants();

        let base = CommonValidation {
            x_train: &x_tr,
            y_train: &y_tr,
            x_test: Some(&x_te),
            y_test: Some(&y_te),
            pop_size: 10,
            n_iter: 5,
            elitism: true,
            n_elites: 2,
            init_depth: 3,
            prob_const: 0.2,
            tree_functions: &funcs,
            tree_constants: &consts,
            n_jobs: 1,
            tournament_size: 2,
        };
        assert!(validate_common_inputs(&base).is_ok());

        // Without elitism, default n_elites = 1 or 0 is allowed
        let mut no_elit = base;
        no_elit.elitism = false;
        no_elit.n_elites = 0;
        assert!(validate_common_inputs(&no_elit).is_ok());

        // Mismatched shapes
        let mut bad = base;
        bad.y_train = &[1.0, 2.0];
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::ShapeMismatch { .. })
        ));

        let x_bad_cols = sample_matrix(2, 3);
        let mut bad = base;
        bad.x_test = Some(&x_bad_cols);
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::ShapeMismatch { .. })
        ));

        let mut bad = base;
        bad.y_test = Some(&[1.0]);
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::ShapeMismatch { .. })
        ));

        let mut bad = base;
        bad.x_test = None;
        assert!(validate_common_inputs(&bad).is_err());

        // Invalid hyperparameters
        let mut bad = base;
        bad.pop_size = 0;
        assert!(validate_common_inputs(&bad).is_err());

        let mut bad = base;
        bad.n_iter = 0;
        assert!(validate_common_inputs(&bad).is_err());

        let mut bad = base;
        bad.init_depth = 1;
        assert!(validate_common_inputs(&bad).is_err());

        let mut bad = base;
        bad.prob_const = 1.5;
        assert!(validate_common_inputs(&bad).is_err());

        let mut bad = base;
        bad.prob_const = f64::NAN;
        assert!(validate_common_inputs(&bad).is_err());

        let mut bad = base;
        bad.tree_functions = &[];
        assert!(validate_common_inputs(&bad).is_err());

        let mut bad = base;
        bad.tree_constants = &[];
        assert!(validate_common_inputs(&bad).is_err());

        let nan_consts = [1.0, f64::INFINITY];
        let mut bad = base;
        bad.tree_constants = &nan_consts;
        assert!(validate_common_inputs(&bad).is_err());

        let mut bad = base;
        bad.n_jobs = 0;
        assert!(validate_common_inputs(&bad).is_err());

        let mut bad = base;
        bad.tournament_size = 1;
        assert!(validate_common_inputs(&bad).is_err());

        let mut bad = base;
        bad.n_elites = 0;
        assert!(validate_common_inputs(&bad).is_err());

        let mut bad = base;
        bad.n_elites = 11;
        assert!(validate_common_inputs(&bad).is_err());

        assert!(validate_ms_bounds(0.0, 1.0).is_ok());
        assert!(validate_ms_bounds(0.5, 0.5).is_ok());
        assert!(validate_ms_bounds(1.0, 0.0).is_err());
        assert!(validate_ms_bounds(0.0, f64::NAN).is_err());
    }

    #[test]
    fn new_run_id_is_unique_hex() {
        let a = new_run_id(74);
        let b = new_run_id(74);
        assert_ne!(a, b);
        assert!(!a.is_empty());
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(b.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn build_thread_pool_returns_none_for_sequential_and_some_for_parallel() {
        assert!(build_thread_pool(0).unwrap().is_none());
        assert!(build_thread_pool(1).unwrap().is_none());
        let pool = build_thread_pool(2).unwrap().expect("expected thread pool");
        assert_eq!(pool.current_num_threads(), 2);
    }

    #[test]
    fn check_matching_samples_accepts_equal_and_rejects_mismatch() {
        let x = sample_matrix(3, 2);
        assert!(check_matching_samples(&x, &[1.0, 2.0, 3.0]).is_ok());
        assert!(matches!(
            check_matching_samples(&x, &[1.0, 2.0]),
            Err(SlimError::ShapeMismatch { .. })
        ));
    }
}
