use rand::Rng;
use std::cmp::Ordering;

/// Orders fitness values best-first so `Ordering::Less` means `a` is better than `b`.
/// `NaN` always compares worse than any non-`NaN` value, and `-0.0` compares equal to `+0.0`
/// so earliest-index tie-breaking remains stable across signed zeros.
#[inline]
fn compare_best_first(a: f64, b: f64, minimization: bool) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if minimization {
                a.partial_cmp(&b).unwrap_or(Ordering::Equal)
            } else {
                b.partial_cmp(&a).unwrap_or(Ordering::Equal)
            }
        }
    }
}

/// Tournament selection with replacement over `fitnesses`.
///
/// Samples `pool_size` indices uniformly with replacement and returns the winning
/// index. Any finite/non-`NaN` candidate beats `NaN`, and ties keep the earlier draw.
///
/// # Panics
///
/// Panics if `fitnesses` is empty or `pool_size == 0`.
#[must_use]
pub fn tournament_select_index<R: Rng>(
    fitnesses: &[f64],
    pool_size: usize,
    minimization: bool,
    rng: &mut R,
) -> usize {
    assert!(!fitnesses.is_empty(), "fitnesses must not be empty");
    assert!(pool_size >= 1, "tournament pool_size must be at least 1");

    let n = fitnesses.len();
    let mut best_idx = rng.gen_range(0..n);
    let mut best_fit = fitnesses[best_idx];

    for _ in 1..pool_size {
        let candidate_idx = rng.gen_range(0..n);
        let candidate_fit = fitnesses[candidate_idx];
        if compare_best_first(candidate_fit, best_fit, minimization) == Ordering::Less {
            best_idx = candidate_idx;
            best_fit = candidate_fit;
        }
    }

    best_idx
}

/// Selects two distinct parent indices using tournament selection.
///
/// Redraws both `(p1, p2)` up to 16 times until `p1 != p2` (matching Python `GP`/`GSGP`
/// symmetric parent sampling), and falls back to `(p1, (p1 + offset) % len)` when retries
/// are exhausted. Returns `(0, 0)` when `fitnesses.len() == 1`.
///
/// # Panics
///
/// Panics if `fitnesses` is empty or `pool_size == 0`.
#[must_use]
pub fn select_distinct_parents<R: Rng>(
    fitnesses: &[f64],
    pool_size: usize,
    minimization: bool,
    rng: &mut R,
) -> (usize, usize) {
    assert!(!fitnesses.is_empty(), "fitnesses must not be empty");
    assert!(pool_size >= 1, "tournament pool_size must be at least 1");

    if fitnesses.len() == 1 {
        return (0, 0);
    }

    let mut p1 = 0;
    for _ in 0..17 {
        p1 = tournament_select_index(fitnesses, pool_size, minimization, rng);
        let p2 = tournament_select_index(fitnesses, pool_size, minimization, rng);
        if p1 != p2 {
            return (p1, p2);
        }
    }

    let offset = rng.gen_range(1..fitnesses.len());
    (p1, (p1 + offset) % fitnesses.len())
}

/// Returns `(elite_indices, best_index)` ordered best-first using `NaN`-safe ordering.
///
/// Matches Python `get_best_min` / `get_best_max`, additionally clamping `n_elites` to
/// `fitnesses.len()` and returning `(vec![], best_index)` when `n_elites == 0`.
///
/// # Panics
///
/// Panics if `fitnesses` is empty.
#[must_use]
pub fn get_best_indices(
    fitnesses: &[f64],
    n_elites: usize,
    minimization: bool,
) -> (Vec<usize>, usize) {
    assert!(!fitnesses.is_empty(), "fitnesses must not be empty");

    let k = n_elites.min(fitnesses.len());
    if k <= 1 {
        let mut best_idx = 0;
        let mut best_fit = fitnesses[0];
        for (i, &fit) in fitnesses.iter().enumerate().skip(1) {
            if compare_best_first(fit, best_fit, minimization) == Ordering::Less {
                best_idx = i;
                best_fit = fit;
            }
        }
        let elites = if k == 0 { Vec::new() } else { vec![best_idx] };
        return (elites, best_idx);
    }

    // Strict total order over distinct indices preserves the exact stable tie-breaking
    // (smaller index first) of a full stable sort while using O(P) partial selection.
    let cmp = |&i: &usize, &j: &usize| {
        compare_best_first(fitnesses[i], fitnesses[j], minimization).then_with(|| i.cmp(&j))
    };

    let mut order: Vec<usize> = (0..fitnesses.len()).collect();
    if k < fitnesses.len() {
        order.select_nth_unstable_by(k - 1, cmp);
        order[..k].sort_unstable_by(cmp);
        let best_idx = order[0];
        (order[..k].to_vec(), best_idx)
    } else {
        order.sort_unstable_by(cmp);
        let best_idx = order[0];
        (order, best_idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn tournament_prefers_non_nan_over_nan() {
        let fitnesses = [f64::NAN, 3.0, f64::NAN, 1.0];
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for minimization in [true, false] {
            for _ in 0..50 {
                let winner = tournament_select_index(&fitnesses, 16, minimization, &mut rng);
                assert!(!fitnesses[winner].is_nan());
            }
        }
    }

    #[test]
    fn tournament_all_nan_still_returns_valid_index() {
        let fitnesses = [f64::NAN, f64::NAN, f64::NAN];
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let idx = tournament_select_index(&fitnesses, 3, true, &mut rng);
        assert!(idx < fitnesses.len());
    }

    #[test]
    fn tournament_pressure_favors_best_candidate() {
        let fitnesses = [10.0, 5.0, 1.0, 8.0];
        let mut rng = ChaCha8Rng::seed_from_u64(123);

        let min_wins = (0..200)
            .filter(|_| tournament_select_index(&fitnesses, 4, true, &mut rng) == 2)
            .count();
        assert!(min_wins > 100);

        let max_wins = (0..200)
            .filter(|_| tournament_select_index(&fitnesses, 4, false, &mut rng) == 0)
            .count();
        assert!(max_wins > 100);
    }

    #[test]
    fn get_best_indices_min_and_max_order_and_edge_cases() {
        let fitnesses = [4.0, 1.0, 5.0, 2.0, 3.0];

        let (elites_min, best_min) = get_best_indices(&fitnesses, 3, true);
        assert_eq!(best_min, 1);
        assert_eq!(elites_min, vec![1, 3, 4]);

        let (elites_max, best_max) = get_best_indices(&fitnesses, 3, false);
        assert_eq!(best_max, 2);
        assert_eq!(elites_max, vec![2, 0, 4]);

        let (empty, best_zero) = get_best_indices(&fitnesses, 0, true);
        assert!(empty.is_empty());
        assert_eq!(best_zero, 1);

        let (clamped, best_clamped) = get_best_indices(&fitnesses, 99, true);
        assert_eq!(clamped.len(), fitnesses.len());
        assert_eq!(best_clamped, 1);
    }

    #[test]
    fn get_best_indices_ranks_nan_last_and_breaks_ties_stably() {
        let fitnesses = [f64::NAN, 2.0, 2.0, f64::NAN, 5.0];
        let (elites_min, best_min) = get_best_indices(&fitnesses, 3, true);
        assert_eq!(best_min, 1);
        assert_eq!(elites_min, vec![1, 2, 4]);

        let (elites_max, best_max) = get_best_indices(&fitnesses, 3, false);
        assert_eq!(best_max, 4);
        assert_eq!(elites_max, vec![4, 1, 2]);
    }

    #[test]
    fn select_distinct_parents_returns_distinct_when_possible() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        assert_eq!(select_distinct_parents(&[1.0], 2, true, &mut rng), (0, 0));

        // Even under extreme tournament pressure with a single dominant individual,
        // fallback must guarantee distinct indices.
        let fits = [0.0, 100.0, 100.0];
        for _ in 0..50 {
            let (p1, p2) = select_distinct_parents(&fits, 20, true, &mut rng);
            assert_ne!(p1, p2);
            assert!(p1 < fits.len() && p2 < fits.len());
        }
    }

    #[test]
    fn get_best_indices_matches_full_stable_sort_for_all_k_and_ties() {
        let reference = |fitnesses: &[f64], n_elites: usize, minimization: bool| {
            let mut order: Vec<usize> = (0..fitnesses.len()).collect();
            order.sort_by(|&i, &j| compare_best_first(fitnesses[i], fitnesses[j], minimization));
            let best = order[0];
            let k = n_elites.min(fitnesses.len());
            (order[..k].to_vec(), best)
        };

        let cases: &[&[f64]] = &[
            &[42.0],
            &[f64::NAN],
            &[f64::NAN, f64::NAN, f64::NAN],
            &[2.0, 2.0, 2.0, 2.0, 2.0],
            &[f64::NAN, 0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, 0.0],
            &[3.0, 1.0, 2.0, 1.0, f64::NAN, 2.0, 1.0, 4.0],
        ];

        for &case in cases {
            for minimization in [true, false] {
                for n_elites in 0..=case.len() + 2 {
                    assert_eq!(
                        get_best_indices(case, n_elites, minimization),
                        reference(case, n_elites, minimization),
                        "mismatch for case={case:?}, n_elites={n_elites}, min={minimization}"
                    );
                }
            }
        }

        // Shuffled populations with repeated values and NaNs
        let mut rng = ChaCha8Rng::seed_from_u64(2026);
        let mut pool = vec![
            1.0,
            1.0,
            2.0,
            2.0,
            2.0,
            3.0,
            4.0,
            4.0,
            5.0,
            -1.0,
            -1.0,
            f64::NAN,
            f64::NAN,
            0.0,
            -0.0,
        ];
        for _ in 0..25 {
            pool.shuffle(&mut rng);
            for minimization in [true, false] {
                for n_elites in [0, 1, 2, 3, 5, 10, pool.len(), pool.len() + 5] {
                    assert_eq!(
                        get_best_indices(&pool, n_elites, minimization),
                        reference(&pool, n_elites, minimization)
                    );
                }
            }
        }
    }

    #[test]
    fn signed_zeros_preserve_earliest_index_stability() {
        for minimization in [true, false] {
            let (elites, best) = get_best_indices(&[0.0, -0.0], 2, minimization);
            assert_eq!(best, 0);
            assert_eq!(elites, vec![0, 1]);

            let (elites_rev, best_rev) = get_best_indices(&[-0.0, 0.0], 2, minimization);
            assert_eq!(best_rev, 0);
            assert_eq!(elites_rev, vec![0, 1]);

            assert_eq!(compare_best_first(0.0, -0.0, minimization), Ordering::Equal);
            assert_eq!(compare_best_first(-0.0, 0.0, minimization), Ordering::Equal);
        }
    }
}
