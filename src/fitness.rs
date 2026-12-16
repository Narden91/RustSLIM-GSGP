use crate::types::{FitnessKind, FitnessMetric};

fn assert_matching_len(name: &str, y_true: &[f64], y_pred: &[f64]) {
    assert_eq!(
        y_true.len(),
        y_pred.len(),
        "{name} requires equal slice lengths ({} != {})",
        y_true.len(),
        y_pred.len()
    );
}

/// Mean Squared Error (MSE), returning `NaN` on empty slices.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
pub fn mse(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_matching_len("mse", y_true, y_pred);
    if y_true.is_empty() {
        return f64::NAN;
    }
    let sum_sq: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&yt, &yp)| {
            let diff = yt - yp;
            diff * diff
        })
        .sum();
    sum_sq / y_true.len() as f64
}

/// Root Mean Squared Error (RMSE), returning `NaN` on empty slices.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
pub fn rmse(y_true: &[f64], y_pred: &[f64]) -> f64 {
    mse(y_true, y_pred).sqrt()
}

/// Mean Absolute Error (MAE), returning `NaN` on empty slices.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
pub fn mae(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_matching_len("mae", y_true, y_pred);
    if y_true.is_empty() {
        return f64::NAN;
    }
    let sum_abs: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&yt, &yp)| (yt - yp).abs())
        .sum();
    sum_abs / y_true.len() as f64
}

/// Mean Absolute Error after rounding predictions with round-half-to-even,
/// matching PyTorch `torch.round`.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
pub fn mae_int(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_matching_len("mae_int", y_true, y_pred);
    if y_true.is_empty() {
        return f64::NAN;
    }
    let sum_abs: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&yt, &yp)| (yt - yp.round_ties_even()).abs())
        .sum();
    sum_abs / y_true.len() as f64
}

/// Elementwise signed errors `y_true[i] - y_pred[i]`.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
pub fn signed_errors(y_true: &[f64], y_pred: &[f64]) -> Vec<f64> {
    assert_matching_len("signed_errors", y_true, y_pred);
    y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&yt, &yp)| yt - yp)
        .collect()
}

/// Coefficient of determination (`R^2 = 1 - ss_res / ss_tot`).
///
/// When `y_true` is constant (`ss_tot == 0.0`), returns `NaN` for a perfect fit
/// (`ss_res == 0.0`) and `-inf` otherwise, matching PyTorch.
///
/// # Panics
///
/// Panics if `y_true.len() != y_pred.len()`.
pub fn r2_score(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_matching_len("r2_score", y_true, y_pred);
    if y_true.is_empty() {
        return f64::NAN;
    }
    let mean = y_true.iter().sum::<f64>() / y_true.len() as f64;
    let mut ss_res = 0.0;
    let mut ss_tot = 0.0;
    for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
        let err = yt - yp;
        let dev = yt - mean;
        ss_res += err * err;
        ss_tot += dev * dev;
    }
    1.0 - (ss_res / ss_tot)
}

/// Dispatches evaluation to a built-in metric or user-provided custom callback.
///
/// # Panics
///
/// Built-in metrics panic if `y_true.len() != y_pred.len()`.
pub fn evaluate_fitness(metric: &FitnessMetric, y_true: &[f64], y_pred: &[f64]) -> f64 {
    match metric {
        FitnessMetric::Builtin(FitnessKind::Rmse) => rmse(y_true, y_pred),
        FitnessMetric::Builtin(FitnessKind::Mse) => mse(y_true, y_pred),
        FitnessMetric::Builtin(FitnessKind::Mae) => mae(y_true, y_pred),
        FitnessMetric::Builtin(FitnessKind::MaeInt) => mae_int(y_true, y_pred),
        FitnessMetric::Builtin(FitnessKind::R2) => r2_score(y_true, y_pred),
        FitnessMetric::Custom { func, .. } => func(y_true, y_pred),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mse_rmse_mae_match_exact_values() {
        let y_true = [1.0, 2.0, 3.0, 4.0];
        let y_pred = [1.0, 3.0, 1.0, 4.0];
        // Errors: 0, -1, 2, 0 -> sq: 0, 1, 4, 0 -> mse = 1.25, mae = 0.75
        assert!((mse(&y_true, &y_pred) - 1.25).abs() < 1e-12);
        assert!((rmse(&y_true, &y_pred) - 1.25_f64.sqrt()).abs() < 1e-12);
        assert!((mae(&y_true, &y_pred) - 0.75).abs() < 1e-12);
        assert_eq!(signed_errors(&y_true, &y_pred), vec![0.0, -1.0, 2.0, 0.0]);
    }

    #[test]
    fn mae_int_uses_bankers_rounding() {
        // 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -1.5 -> -2
        let y_true = [0.0, 2.0, 2.0, -2.0];
        let y_pred = [0.5, 1.5, 2.5, -1.5];
        assert_eq!(mae_int(&y_true, &y_pred), 0.0);

        // Compare against naive half-away-from-zero where 2.5 would round to 3.0
        let y_true2 = [3.0];
        let y_pred2 = [2.5];
        assert_eq!(mae_int(&y_true2, &y_pred2), 1.0);
    }

    #[test]
    fn r2_score_handles_perfect_mean_and_worse_predictions() {
        let y_true = [1.0, 2.0, 3.0, 4.0];
        assert!((r2_score(&y_true, &y_true) - 1.0).abs() < 1e-12);
        assert!(r2_score(&y_true, &[2.5, 2.5, 2.5, 2.5]).abs() < 1e-12);
        assert!(r2_score(&y_true, &[4.0, 3.0, 2.0, 1.0]) < 0.0);

        let constant = [3.0, 3.0, 3.0];
        assert!(r2_score(&constant, &constant).is_nan());
        assert_eq!(r2_score(&constant, &[3.0, 4.0, 3.0]), f64::NEG_INFINITY);
    }

    #[test]
    fn empty_slices_return_nan_or_empty() {
        assert!(mse(&[], &[]).is_nan());
        assert!(rmse(&[], &[]).is_nan());
        assert!(mae(&[], &[]).is_nan());
        assert!(mae_int(&[], &[]).is_nan());
        assert!(r2_score(&[], &[]).is_nan());
        assert!(signed_errors(&[], &[]).is_empty());
    }

    #[test]
    fn evaluate_fitness_dispatches_builtin_and_custom() {
        let y_true = [2.0, 4.0];
        let y_pred = [1.0, 2.0];
        assert_eq!(
            evaluate_fitness(&FitnessMetric::from(FitnessKind::Mse), &y_true, &y_pred),
            mse(&y_true, &y_pred)
        );
        assert_eq!(
            evaluate_fitness(&FitnessMetric::from(FitnessKind::Rmse), &y_true, &y_pred),
            rmse(&y_true, &y_pred)
        );
        assert_eq!(
            evaluate_fitness(&FitnessMetric::from(FitnessKind::Mae), &y_true, &y_pred),
            mae(&y_true, &y_pred)
        );
        assert_eq!(
            evaluate_fitness(&FitnessMetric::from(FitnessKind::MaeInt), &y_true, &y_pred),
            mae_int(&y_true, &y_pred)
        );
        assert_eq!(
            evaluate_fitness(&FitnessMetric::from(FitnessKind::R2), &y_true, &y_pred),
            r2_score(&y_true, &y_pred)
        );

        let custom = FitnessMetric::custom("max_abs", |yt, yp| {
            yt.iter()
                .zip(yp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
        });
        assert_eq!(evaluate_fitness(&custom, &y_true, &y_pred), 2.0);
    }
}
