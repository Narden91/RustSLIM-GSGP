/// Structural diversity via Rosca's niche entropy over population tree node counts.
///
/// Partitions `[min, max]` into `n_niches` uniform bins (half-open `[lo, hi)` for bins
/// `0..n_niches - 1` and closed `[lo, max]` for the final bin so maximum-size trees are
/// included) and returns the natural-log Shannon entropy `-sum(p * ln(p))`.
///
/// Note: upstream Python `GP/gp.py` passes nested `ind.repr_` tuples to `len(ind) - 1`,
/// whereas this function takes actual tree `node_counts` directly and returns `0.0` cleanly
/// for empty populations, `n_niches <= 1`, or degenerate `min == max`.
pub fn niche_entropy(node_counts: &[usize], n_niches: usize) -> f64 {
    if node_counts.is_empty() || n_niches <= 1 {
        return 0.0;
    }

    let (mut min_val, mut max_val) = (usize::MAX, 0usize);
    for &n in node_counts {
        min_val = min_val.min(n);
        max_val = max_val.max(n);
    }
    if min_val == max_val {
        return 0.0;
    }

    let min_f = min_val as f64;
    let stride = (max_val - min_val) as f64 / n_niches as f64;
    let pop_size = node_counts.len() as f64;

    let mut entropy = 0.0;
    for i in 0..n_niches {
        let lo = min_f + (i as f64) * stride;
        let hi = min_f + ((i + 1) as f64) * stride;
        let is_last = i + 1 == n_niches;

        let count = node_counts
            .iter()
            .filter(|&&n| {
                let x = n as f64;
                if is_last {
                    x >= lo
                } else {
                    (lo..hi).contains(&x)
                }
            })
            .count();

        if count > 0 {
            let p = count as f64 / pop_size;
            entropy -= p * p.ln();
        }
    }

    if entropy == 0.0 {
        0.0
    } else {
        entropy
    }
}

/// Semantic population diversity as average pairwise Euclidean distance:
/// `sum_{i, j} ||v_i - v_j||_2 / N^2`, matching `slim_gsgp.utils.diversity.gsgp_pop_div_from_vectors`.
///
/// Exploits symmetry of the distance matrix (`2 * sum_{i < j} d(i, j) / N^2`) and returns
/// `0.0` for empty or single-individual populations.
pub fn gsgp_pop_div_from_vectors(sem_vectors: &[&[f64]]) -> f64 {
    let n = sem_vectors.len();
    if n <= 1 {
        return 0.0;
    }

    let dim = sem_vectors[0].len();
    for (i, v) in sem_vectors.iter().enumerate().skip(1) {
        assert_eq!(
            v.len(),
            dim,
            "semantic vector {i} length ({}) differs from expected {dim}",
            v.len()
        );
    }

    let mut upper_sum = 0.0;
    for (i, &vi) in sem_vectors[..n - 1].iter().enumerate() {
        for &vj in &sem_vectors[i + 1..] {
            let mut sq_dist = 0.0;
            for (&a, &b) in vi.iter().zip(vj.iter()) {
                let d = a - b;
                sq_dist += d * d;
            }
            upper_sum += sq_dist.sqrt();
        }
    }

    (2.0 * upper_sum) / ((n * n) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn niche_entropy_handles_degenerate_cases() {
        assert_eq!(niche_entropy(&[], 10), 0.0);
        assert_eq!(niche_entropy(&[7], 10), 0.0);
        assert_eq!(niche_entropy(&[5, 5, 5, 5], 10), 0.0);
        assert_eq!(niche_entropy(&[1, 5, 9], 0), 0.0);
        assert_eq!(niche_entropy(&[1, 5, 9], 1), 0.0);
    }

    #[test]
    fn niche_entropy_matches_shannon_entropy_on_uniform_bins() {
        // Equal split into 2 extreme niches -> ln(2)
        let h2 = niche_entropy(&[1, 1, 10, 10], 10);
        assert!((h2 - 2.0_f64.ln()).abs() < 1e-12);

        // One item per niche across 4 bins -> ln(4)
        let h4 = niche_entropy(&[0, 1, 2, 3], 4);
        assert!((h4 - 4.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn gsgp_pop_div_handles_empty_single_and_identical() {
        assert_eq!(gsgp_pop_div_from_vectors(&[]), 0.0);
        let a = [1.0, 2.0, 3.0];
        assert_eq!(gsgp_pop_div_from_vectors(&[&a]), 0.0);
        assert_eq!(gsgp_pop_div_from_vectors(&[&a, &a, &a]), 0.0);
    }

    #[test]
    fn gsgp_pop_div_matches_full_cdist_matrix() {
        let v0 = [0.0, 0.0];
        let v1 = [3.0, 4.0]; // dist(0,1) = 5
        let v2 = [0.0, 4.0]; // dist(0,2) = 4, dist(1,2) = 3
        let vecs: [&[f64]; 3] = [&v0, &v1, &v2];

        // Full 3x3 distance sum = 2 * (5 + 4 + 3) = 24; divided by 9 = 8/3
        let div = gsgp_pop_div_from_vectors(&vecs);
        assert!((div - 24.0 / 9.0).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "semantic vector 2 length")]
    fn gsgp_pop_div_panics_on_mismatched_vector_lengths() {
        let v0 = [0.0, 0.0];
        let v1 = [1.0, 2.0];
        let v2 = [1.0, 2.0, 3.0];
        let _ = gsgp_pop_div_from_vectors(&[&v0, &v1, &v2]);
    }
}
