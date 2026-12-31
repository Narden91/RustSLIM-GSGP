use crate::types::{FitnessKind, FitnessMetric, FunctionOp, Matrix, Result, SlimError};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// Maximum permitted initial tree depth (`init_depth`), guarding against `2^d` OOM and overflow.
pub(crate) const MAX_INIT_DEPTH: usize = 20;

/// Maximum permitted tournament size, guarding against degenerate sampling loops.
pub(crate) const MAX_TOURNAMENT_SIZE: usize = 100_000;

/// Maximum permitted population size, so a mistyped value is an error and not an aborted allocation.
pub(crate) const MAX_POP_SIZE: usize = 10_000_000;

const MAX_CACHED_POOLS: usize = 16;

static RUN_ID_COUNTER: AtomicU64 = AtomicU64::new(0);
static THREAD_POOL_CACHE: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();

/// Splits `0..n_samples` into `(train_indices, test_indices)`.
///
/// Uses `ChaCha8Rng::seed_from_u64(seed)` when `shuffle` is true, with
/// `split = floor(p_test * n_samples)`, `test = indices[..split]`, and
/// `train = indices[split..]`.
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
pub(crate) fn check_matching_samples(x: &Matrix, y: &[f64]) -> Result<()> {
    if x.n_rows() != y.len() {
        return Err(SlimError::ShapeMismatch {
            expected: format!("y length {} matching x rows", x.n_rows()),
            actual: format!("y length {}", y.len()),
        });
    }
    Ok(())
}

/// Checks that feature matrix `x` has `expected` columns when a feature count is recorded.
pub(crate) fn check_n_features(expected: Option<usize>, x: &Matrix) -> Result<()> {
    if let Some(expected) = expected {
        if x.n_cols() != expected {
            return Err(SlimError::ShapeMismatch {
                expected: format!("{expected} features"),
                actual: format!("{} features", x.n_cols()),
            });
        }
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
/// Safe when `lower == upper` (returns `lower`), swaps bounds if `lower > upper`, and
/// avoids `gen_range` overflow panics when `upper - lower` overflows `f64`.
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
    if (hi - lo).is_finite() {
        rng.gen_range(lo..hi)
    } else {
        // Overflow of `hi - lo` implies `lo < 0.0 < hi`, so a convex combination
        // adds opposite-sign terms and never overflows `f64`.
        let u: f64 = rng.gen();
        (lo * (1.0 - u) + hi * u).clamp(lo, hi)
    }
}

/// Population standard deviation (`ddof = 0`).
///
/// Returns `0.0` for empty slices and exact `0.0` for finite constant slices.
/// Falls back to overflow-safe rescaling when large magnitudes would overflow squared deviations.
#[must_use]
pub fn std_dev(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let first = values[0];
    if first.is_finite() && values.iter().all(|&v| v == first) {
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
    // Guard against both overflow (!is_finite) and underflow into subnormals/zero on tiny
    // non-constant finite scales (e.g. [1e-200, 2e-200]).
    if (var.is_finite() && var >= 1e-280) || !values.iter().all(|v| v.is_finite()) {
        return var.sqrt();
    }

    if mean.is_finite() {
        let max_dev = values
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max((v - mean).abs()));
        if max_dev == 0.0 {
            return 0.0;
        }
        if max_dev.is_finite() {
            let scaled_var = values
                .iter()
                .map(|&v| {
                    let d = (v - mean) / max_dev;
                    d * d
                })
                .sum::<f64>()
                / n;
            return max_dev * scaled_var.sqrt();
        }
    }

    let max_abs = values.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 {
        return 0.0;
    }
    let scaled_mean = values.iter().map(|&v| v / max_abs).sum::<f64>() / n;
    let scaled_var = values
        .iter()
        .map(|&v| {
            let d = v / max_abs - scaled_mean;
            d * d
        })
        .sum::<f64>()
        / n;
    max_abs * scaled_var.sqrt()
}

/// Overflow-safe root mean square (`sqrt(mean(v^2))`) of `vals`.
///
/// Returns `0.0` for empty slices or all-zero slices, rescales finite inputs by `max_abs` to
/// prevent intermediate overflow/underflow, and propagates non-finite inputs (`NaN`, `±Inf`).
#[must_use]
pub(crate) fn rms_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let n = vals.len() as f64;
    if !vals.iter().all(|v| v.is_finite()) {
        let sum_sq: f64 = vals.iter().map(|&v| v * v).sum();
        return (sum_sq / n).sqrt();
    }
    let max_abs = vals.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 {
        return 0.0;
    }
    let scaled_sum_sq: f64 = vals
        .iter()
        .map(|&v| {
            let r = v / max_abs;
            r * r
        })
        .sum();
    max_abs * (scaled_sum_sq / n).sqrt()
}

/// Validates that a probability hyperparameter is finite and within `[0.0, 1.0]`.
pub(crate) fn validate_probability(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(SlimError::InvalidConfig(format!(
            "{name} must be between 0 and 1, got {value}"
        )));
    }
    Ok(())
}

/// Validates that every label in `y` is strictly binary (`0.0` or `1.0`), and optionally
/// requires that both classes (`0` and `1`) appear at least once.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if any element is outside `{0.0, 1.0}` (including `NaN`
/// or infinities), or if `require_both_classes` is `true` and either class has zero samples.
pub fn validate_binary_labels(name: &str, y: &[f64], require_both_classes: bool) -> Result<()> {
    let mut n0 = 0usize;
    let mut n1 = 0usize;
    for (idx, &v) in y.iter().enumerate() {
        if v == 0.0 {
            n0 += 1;
        } else if v == 1.0 {
            n1 += 1;
        } else {
            return Err(SlimError::InvalidInput(format!(
                "{name} must contain only binary labels 0.0 or 1.0, got {v} at index {idx}"
            )));
        }
    }
    if require_both_classes && (n0 == 0 || n1 == 0) {
        return Err(SlimError::InvalidInput(format!(
            "{name} must contain at least one sample of each binary class 0 and 1 (got {n0} zeros and {n1} ones)"
        )));
    }
    Ok(())
}

/// Rejects contradictory optimization directions and invalid metric parameters for built-in metrics.
pub(crate) fn validate_fitness_direction(metric: &FitnessMetric, minimization: bool) -> Result<()> {
    match metric {
        FitnessMetric::Builtin(FitnessKind::R2) if minimization => Err(SlimError::InvalidConfig(
            "R2 is a maximization metric; set minimization = false".into(),
        )),
        FitnessMetric::Builtin(
            kind @ (FitnessKind::Rmse | FitnessKind::Mse | FitnessKind::Mae | FitnessKind::MaeInt),
        ) if !minimization => Err(SlimError::InvalidConfig(format!(
            "{} is a minimization metric; set minimization = true",
            kind.name()
        ))),
        FitnessMetric::SigmoidRmse { sigma }
        | FitnessMetric::BalancedSigmoidRmse { sigma }
        | FitnessMetric::LogLoss { sigma }
        | FitnessMetric::BalancedLogLoss { sigma } => {
            if !sigma.is_finite() || *sigma <= 0.0 {
                return Err(SlimError::InvalidConfig(format!(
                    "{} requires a finite strictly positive sigma (> 0.0), got {sigma}",
                    metric.name()
                )));
            }
            if !minimization {
                return Err(SlimError::InvalidConfig(format!(
                    "{} is a minimization metric; set minimization = true",
                    metric.name()
                )));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Validates target vectors against metric-specific domain constraints.
///
/// For binary classification metrics (`SigmoidRmse`, `BalancedSigmoidRmse`, `LogLoss`, and
/// `BalancedLogLoss`), requires `y_train` to contain only `{0.0, 1.0}` labels with at least one
/// sample of each class, and requires any provided `y_test` to contain only `{0.0, 1.0}` labels
/// (allowing single-class test folds).
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if a classification objective receives non-binary targets
/// or a single-class training partition.
pub fn validate_fitness_targets(
    metric: &FitnessMetric,
    y_train: &[f64],
    y_test: Option<&[f64]>,
) -> Result<()> {
    if metric.is_binary_classification() {
        validate_binary_labels("y_train", y_train, true)?;
        if let Some(y_test) = y_test {
            validate_binary_labels("y_test", y_test, false)?;
        }
    }
    Ok(())
}

fn check_finite_matrix(name: &str, matrix: &Matrix) -> Result<()> {
    for c in 0..matrix.n_cols() {
        if !matrix.col(c).iter().all(|v| v.is_finite()) {
            return Err(SlimError::InvalidInput(format!(
                "{name} must contain only finite numbers (non-finite value in column {c})"
            )));
        }
    }
    Ok(())
}

fn check_finite_slice(name: &str, values: &[f64]) -> Result<()> {
    if !values.iter().all(|v| v.is_finite()) {
        return Err(SlimError::InvalidInput(format!(
            "{name} must contain only finite numbers"
        )));
    }
    Ok(())
}

/// Common algorithm parameters validated across GP, GSGP, and SLIM-GSGP entry points.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CommonValidation<'a> {
    /// Training feature matrix.
    pub(crate) x_train: &'a Matrix,
    /// Training target vector.
    pub(crate) y_train: &'a [f64],
    /// Optional test feature matrix.
    pub(crate) x_test: Option<&'a Matrix>,
    /// Optional test target vector.
    pub(crate) y_test: Option<&'a [f64]>,
    /// Population size (`>= 1`).
    pub(crate) pop_size: usize,
    /// Number of evolutionary generations (`>= 1`).
    pub(crate) n_iter: usize,
    /// Whether elite preservation is enabled.
    pub(crate) elitism: bool,
    /// Number of elites preserved per generation when `elitism` is `true`.
    pub(crate) n_elites: usize,
    /// Maximum initial tree depth (`2..=20`).
    pub(crate) init_depth: usize,
    /// Probability of sampling a constant rather than a feature terminal (`0.0..=1.0`).
    pub(crate) prob_const: f64,
    /// Non-empty slice of allowed binary tree operators.
    pub(crate) tree_functions: &'a [FunctionOp],
    /// Non-empty slice of finite constant terminals.
    pub(crate) tree_constants: &'a [f64],
    /// Number of worker threads (`>= 1`).
    pub(crate) n_jobs: usize,
    /// Tournament pool size (`2..=100_000`).
    pub(crate) tournament_size: usize,
}

/// Validates shared dataset shapes, finiteness, and hyperparameters across GP, GSGP, and SLIM-GSGP.
pub(crate) fn validate_common_inputs(v: &CommonValidation<'_>) -> Result<()> {
    check_matching_samples(v.x_train, v.y_train)?;
    check_finite_matrix("x_train", v.x_train)?;
    check_finite_slice("y_train", v.y_train)?;

    match (v.x_test, v.y_test) {
        (Some(x_test), y_test) => {
            if x_test.n_cols() != v.x_train.n_cols() {
                return Err(SlimError::ShapeMismatch {
                    expected: format!(
                        "x_test with {} columns matching x_train",
                        v.x_train.n_cols()
                    ),
                    actual: format!("{} columns", x_test.n_cols()),
                });
            }
            if let Some(y_test) = y_test {
                check_matching_samples(x_test, y_test)?;
            }
            check_finite_matrix("x_test", x_test)?;
            if let Some(y_test) = y_test {
                check_finite_slice("y_test", y_test)?;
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
    if v.pop_size > MAX_POP_SIZE {
        return Err(SlimError::InvalidConfig(format!(
            "pop_size must be at most {MAX_POP_SIZE}, got {}",
            v.pop_size
        )));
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
    if v.init_depth > MAX_INIT_DEPTH {
        return Err(SlimError::InvalidConfig(format!(
            "init_depth must be at most {MAX_INIT_DEPTH}, got {}",
            v.init_depth
        )));
    }
    validate_probability("prob_const", v.prob_const)?;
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
        return Err(SlimError::InvalidConfig("n_jobs must be at least 1".into()));
    }
    if v.tournament_size < 2 {
        return Err(SlimError::InvalidConfig(
            "tournament_size must be at least 2".into(),
        ));
    }
    if v.tournament_size > MAX_TOURNAMENT_SIZE {
        return Err(SlimError::InvalidConfig(format!(
            "tournament_size must be at most {MAX_TOURNAMENT_SIZE}, got {}",
            v.tournament_size
        )));
    }
    if v.elitism {
        if v.n_elites == 0 {
            return Err(SlimError::InvalidConfig(
                "n_elites must be at least 1 when elitism is enabled".into(),
            ));
        }
        // n_elites == pop_size leaves no offspring slots, so evolution would never move.
        if v.n_elites >= v.pop_size {
            return Err(SlimError::InvalidConfig(format!(
                "n_elites ({}) must be smaller than pop_size ({})",
                v.n_elites, v.pop_size
            )));
        }
    }

    Ok(())
}

/// Validates mutation step bounds `ms_lower <= ms_upper` (both finite).
pub(crate) fn validate_ms_bounds(ms_lower: f64, ms_upper: f64) -> Result<()> {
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
#[must_use]
pub(crate) fn new_run_id(seed: u64) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = RUN_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{nanos:016x}{seq:08x}{seed:08x}")
}

/// Returns a cached shared Rayon thread pool for `n_jobs > 1`, `Ok(None)` for `n_jobs == 1`,
/// or `Err(SlimError::InvalidConfig)` for `n_jobs == 0`.
pub(crate) fn cached_thread_pool(n_jobs: usize) -> Result<Option<Arc<rayon::ThreadPool>>> {
    if n_jobs == 0 {
        return Err(SlimError::InvalidConfig("n_jobs must be at least 1".into()));
    }
    if n_jobs == 1 {
        return Ok(None);
    }

    let cache = THREAD_POOL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let map = cache.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(pool) = map.get(&n_jobs) {
            return Ok(Some(Arc::clone(pool)));
        }
    }

    let built = rayon::ThreadPoolBuilder::new()
        .num_threads(n_jobs)
        .build()
        .map_err(|err| {
            SlimError::InvalidConfig(format!(
                "failed to build thread pool ({n_jobs} jobs): {err}"
            ))
        })?;
    let pool = Arc::new(built);

    let mut map = cache.lock().unwrap_or_else(|err| err.into_inner());
    if let Some(existing) = map.get(&n_jobs) {
        return Ok(Some(Arc::clone(existing)));
    }
    if map.len() < MAX_CACHED_POOLS {
        map.insert(n_jobs, Arc::clone(&pool));
    }
    Ok(Some(pool))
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
        for (r, &yv) in y_tr.iter().enumerate() {
            assert_eq!(x_tr.get(r, 0), yv);
        }
        for (r, &yv) in y_te.iter().enumerate() {
            assert_eq!(x_te.get(r, 0), yv);
        }

        assert!(train_test_split(&x, &[1.0, 2.0], 0.2, true, 0).is_err());
    }

    #[test]
    fn sample_uniform_handles_equal_swapped_and_huge_bounds() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        assert_eq!(sample_uniform(0.5, 0.5, &mut rng), 0.5);
        assert!(sample_uniform(f64::NAN, 1.0, &mut rng).is_nan());

        for _ in 0..50 {
            let v = sample_uniform(2.0, 5.0, &mut rng);
            assert!((2.0..5.0).contains(&v));
            let s = sample_uniform(5.0, 2.0, &mut rng);
            assert!((2.0..5.0).contains(&s));
        }

        // Huge finite span whose difference overflows f64 must not panic or overflow.
        let mut saw_neg = false;
        let mut saw_pos = false;
        for _ in 0..100 {
            let v = sample_uniform(-1e308, 1e308, &mut rng);
            assert!(v.is_finite());
            assert!((-1e308..=1e308).contains(&v));
            saw_neg |= v < 0.0;
            saw_pos |= v > 0.0;
        }
        assert!(saw_neg && saw_pos);
    }

    #[test]
    fn std_dev_matches_population_std_and_handles_constants_and_overflow() {
        assert_eq!(std_dev(&[]), 0.0);
        assert_eq!(std_dev(&[42.0]), 0.0);
        assert_eq!(std_dev(&[3.0, 3.0, 3.0]), 0.0);
        assert_eq!(std_dev(&[0.1, 0.1, 0.1]), 0.0);

        let vals = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert!((std_dev(&vals) - 2.0).abs() < 1e-12);

        let huge_close = std_dev(&[1e200, 1e200 + 1e190]);
        assert!(huge_close.is_finite());
        assert!((huge_close - 5e189).abs() / 5e189 < 1e-5);

        let huge_wide = std_dev(&[-1e308, 1e308]);
        assert!(huge_wide.is_finite());
        assert!((huge_wide - 1e308).abs() / 1e308 < 1e-12);

        assert!(std_dev(&[f64::INFINITY, f64::INFINITY]).is_nan());
    }

    #[test]
    fn validate_tournament_cap_ms_bounds_and_fitness_direction() {
        // Covers private MAX_TOURNAMENT_SIZE alongside validate_common_inputs boundary checks.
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

        // Exercise core validate_common_inputs rejection branches.
        let mut bad = base;
        bad.tournament_size = MAX_TOURNAMENT_SIZE + 1;
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidConfig(_))
        ));
        bad = base;
        bad.tournament_size = 1;
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidConfig(_))
        ));
        bad = base;
        bad.pop_size = 0;
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidConfig(_))
        ));
        bad = base;
        bad.n_iter = 0;
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidConfig(_))
        ));
        bad = base;
        bad.init_depth = 1;
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidConfig(_))
        ));
        bad = base;
        bad.init_depth = MAX_INIT_DEPTH + 1;
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidConfig(_))
        ));
        bad = base;
        bad.tree_functions = &[];
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidConfig(_))
        ));
        bad = base;
        bad.tree_constants = &[];
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidConfig(_))
        ));
        bad = base;
        bad.tree_constants = &[f64::NAN];
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidConfig(_))
        ));
        bad = base;
        bad.n_jobs = 0;
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidConfig(_))
        ));
        bad = base;
        bad.elitism = true;
        bad.n_elites = 10;
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidConfig(_))
        ));
        bad = base;
        bad.x_test = None;
        bad.y_test = Some(&y_te);
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidInput(_))
        ));
        let x_bad_cols = sample_matrix(2, 3);
        bad = base;
        bad.x_test = Some(&x_bad_cols);
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::ShapeMismatch { .. })
        ));
        let y_nan = [1.0, f64::NAN, 3.0, 4.0];
        bad = base;
        bad.y_train = &y_nan;
        assert!(matches!(
            validate_common_inputs(&bad),
            Err(SlimError::InvalidInput(_))
        ));

        assert!(validate_ms_bounds(0.0, 1.0).is_ok());
        assert!(validate_ms_bounds(0.5, 0.5).is_ok());
        assert!(validate_ms_bounds(1.0, 0.0).is_err());
        assert!(validate_ms_bounds(0.0, f64::NAN).is_err());

        assert!(
            validate_fitness_direction(&FitnessMetric::Builtin(FitnessKind::Rmse), true).is_ok()
        );
        assert!(
            validate_fitness_direction(&FitnessMetric::Builtin(FitnessKind::R2), false).is_ok()
        );
        assert!(matches!(
            validate_fitness_direction(&FitnessMetric::Builtin(FitnessKind::R2), true),
            Err(SlimError::InvalidConfig(_))
        ));
        assert!(validate_fitness_direction(&FitnessMetric::custom("c", |_, _| 0.0), true).is_ok());

        for metric in [
            FitnessMetric::sigmoid_rmse(1.0).unwrap(),
            FitnessMetric::balanced_sigmoid_rmse(0.01).unwrap(),
            FitnessMetric::log_loss(1.0).unwrap(),
            FitnessMetric::balanced_log_loss(0.01).unwrap(),
        ] {
            assert!(validate_fitness_direction(&metric, true).is_ok());
            assert!(matches!(
                validate_fitness_direction(&metric, false),
                Err(SlimError::InvalidConfig(_))
            ));
        }
        for bad_sigma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                validate_fitness_direction(&FitnessMetric::SigmoidRmse { sigma: bad_sigma }, true),
                Err(SlimError::InvalidConfig(_))
            ));
            assert!(matches!(
                validate_fitness_direction(
                    &FitnessMetric::BalancedSigmoidRmse { sigma: bad_sigma },
                    true
                ),
                Err(SlimError::InvalidConfig(_))
            ));
            assert!(matches!(
                validate_fitness_direction(&FitnessMetric::LogLoss { sigma: bad_sigma }, true),
                Err(SlimError::InvalidConfig(_))
            ));
            assert!(matches!(
                validate_fitness_direction(
                    &FitnessMetric::BalancedLogLoss { sigma: bad_sigma },
                    true
                ),
                Err(SlimError::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn validate_binary_labels_and_fitness_targets_enforce_binary_contracts() {
        assert!(validate_binary_labels("y_train", &[0.0, 1.0, -0.0, 1.0], true).is_ok());
        assert!(validate_binary_labels("y_test", &[0.0, 0.0], false).is_ok());
        assert!(validate_binary_labels("y_test", &[1.0, 1.0], false).is_ok());

        for bad in [
            &[0.0, 0.5, 1.0][..],
            &[-1.0, 1.0][..],
            &[0.0, 2.0][..],
            &[0.0, f64::NAN, 1.0][..],
            &[0.0, f64::INFINITY, 1.0][..],
        ] {
            assert!(matches!(
                validate_binary_labels("y_train", bad, true),
                Err(SlimError::InvalidInput(_))
            ));
            assert!(matches!(
                validate_binary_labels("y_test", bad, false),
                Err(SlimError::InvalidInput(_))
            ));
        }

        // Single-class or empty slices rejected when require_both_classes is true.
        for single in [&[][..], &[0.0, 0.0][..], &[1.0, 1.0][..]] {
            assert!(matches!(
                validate_binary_labels("y_train", single, true),
                Err(SlimError::InvalidInput(_))
            ));
        }

        let valid_train = [0.0, 1.0, 0.0, 1.0];
        let single_test = [0.0, 0.0];
        for metric in [
            FitnessMetric::sigmoid_rmse(1.0).unwrap(),
            FitnessMetric::balanced_sigmoid_rmse(0.5).unwrap(),
            FitnessMetric::log_loss(1.0).unwrap(),
            FitnessMetric::balanced_log_loss(0.5).unwrap(),
        ] {
            assert!(validate_fitness_targets(&metric, &valid_train, None).is_ok());
            assert!(validate_fitness_targets(&metric, &valid_train, Some(&[0.0, 1.0])).is_ok());
            // Tiny single-class test fold is accepted (balanced_sigmoid_rmse returns NaN at eval time).
            assert!(validate_fitness_targets(&metric, &valid_train, Some(&single_test)).is_ok());

            // Single-class training partition must be rejected.
            assert!(matches!(
                validate_fitness_targets(&metric, &[0.0, 0.0, 0.0], None),
                Err(SlimError::InvalidInput(_))
            ));
            assert!(matches!(
                validate_fitness_targets(&metric, &[1.0, 1.0, 1.0], None),
                Err(SlimError::InvalidInput(_))
            ));

            // Non-binary labels in train or test must be rejected.
            assert!(matches!(
                validate_fitness_targets(&metric, &[0.0, 0.5, 1.0], None),
                Err(SlimError::InvalidInput(_))
            ));
            assert!(matches!(
                validate_fitness_targets(&metric, &valid_train, Some(&[0.0, 2.0])),
                Err(SlimError::InvalidInput(_))
            ));
        }

        // Regression and custom metrics ignore binary-label requirements.
        assert!(validate_fitness_targets(
            &FitnessMetric::Builtin(FitnessKind::Rmse),
            &[1.5, -2.5, 3.5],
            Some(&[10.0])
        )
        .is_ok());
        assert!(validate_fitness_targets(
            &FitnessMetric::custom("c", |_, _| 0.0),
            &[0.5, 0.5],
            None
        )
        .is_ok());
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
    fn rms_slice_handles_empty_zeros_scaling_and_non_finite() {
        assert_eq!(rms_slice(&[]), 0.0);
        assert_eq!(rms_slice(&[0.0, -0.0]).to_bits(), 0.0_f64.to_bits());
        assert!((rms_slice(&[3.0, 4.0]) - (12.5_f64).sqrt()).abs() < 1e-12);

        let huge = rms_slice(&[1e308, -1e308]);
        assert!(huge.is_finite());
        assert!((huge - 1e308).abs() / 1e308 < 1e-12);

        let tiny = rms_slice(&[1e-200, -1e-200]);
        assert!(tiny.is_finite());
        assert!((tiny - 1e-200).abs() / 1e-200 < 1e-12);

        assert!(rms_slice(&[1.0, f64::NAN]).is_nan());
        assert_eq!(rms_slice(&[1.0, f64::INFINITY]), f64::INFINITY);
        assert_eq!(rms_slice(&[1.0, f64::NEG_INFINITY]), f64::INFINITY);
        assert!(rms_slice(&[f64::INFINITY, f64::NAN]).is_nan());
    }

    #[test]
    fn cached_thread_pool_behaves_consistently() {
        assert!(matches!(
            cached_thread_pool(0),
            Err(SlimError::InvalidConfig(_))
        ));
        assert!(cached_thread_pool(1).unwrap().is_none());
        let cached_a = cached_thread_pool(2)
            .unwrap()
            .expect("expected cached pool");
        let cached_b = cached_thread_pool(2)
            .unwrap()
            .expect("expected cached pool");
        assert_eq!(cached_a.current_num_threads(), 2);
        assert!(Arc::ptr_eq(&cached_a, &cached_b));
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
