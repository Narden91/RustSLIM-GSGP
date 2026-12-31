//! Population semantic diversity metrics (plus crate-internal structural diversity helpers).

#[cfg(target_arch = "x86_64")]
use crate::functions::has_avx2_fma;
use rayon::prelude::*;
use std::collections::HashMap;

const K_TILE: usize = 256;
const J_TILE: usize = 64;
const PARALLEL_UNIQUE_THRESHOLD: usize = 16;

/// Structural diversity via Rosca's niche entropy over population tree node counts.
///
/// Partitions `[min, max]` into `n_niches` uniform bins (half-open `[lo, hi)` for bins
/// `0..n_niches - 1` and closed `[lo, max]` for the final bin so maximum-size trees are
/// included) and returns the natural-log Shannon entropy `-sum(p * ln(p))`.
///
/// Bin assignment uses exact 128-bit integer arithmetic over `n - min_val`, preventing
/// precision collapse when `min_val > 2^53`, and switches to an `O(len log len)` / `O(len)`
/// memory path when `n_niches > node_counts.len()` so large `n_niches` cannot exhaust memory.
///
/// Returns `0.0` for empty populations, `n_niches <= 1`, or equal node counts.
#[must_use]
pub(crate) fn niche_entropy(node_counts: &[usize], n_niches: usize) -> f64 {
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

    let span = (max_val - min_val) as u128;
    let niches_u128 = n_niches as u128;
    let last_bin = (n_niches - 1) as u128;
    let bin_of = |n: usize| -> usize {
        let offset = (n - min_val) as u128;
        ((offset * niches_u128) / span).min(last_bin) as usize
    };

    let pop_size = node_counts.len() as f64;
    let mut entropy = 0.0_f64;

    if n_niches <= node_counts.len() {
        let mut counts = vec![0usize; n_niches];
        for &n in node_counts {
            counts[bin_of(n)] += 1;
        }
        for count in counts {
            if count > 0 {
                let p = (count as f64) / pop_size;
                entropy -= p * p.ln();
            }
        }
    } else {
        // Keep memory O(len) even when caller passes huge `n_niches`.
        let mut bins: Vec<usize> = node_counts.iter().map(|&n| bin_of(n)).collect();
        bins.sort_unstable();
        let mut i = 0;
        while i < bins.len() {
            let b = bins[i];
            let start = i;
            while i < bins.len() && bins[i] == b {
                i += 1;
            }
            let p = ((i - start) as f64) / pop_size;
            entropy -= p * p.ln();
        }
    }

    if entropy == 0.0 {
        0.0
    } else {
        entropy
    }
}

#[inline(always)]
fn sum_sq_diff_1x1_inner(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0_f64; 4];
    let ac = a.chunks_exact(4);
    let bc = b.chunks_exact(4);
    let ar = ac.remainder();
    let br = bc.remainder();
    for (ca, cb) in ac.zip(bc) {
        let d0 = ca[0] - cb[0];
        let d1 = ca[1] - cb[1];
        let d2 = ca[2] - cb[2];
        let d3 = ca[3] - cb[3];
        s[0] += d0 * d0;
        s[1] += d1 * d1;
        s[2] += d2 * d2;
        s[3] += d3 * d3;
    }
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
    for (&x, &y) in ar.iter().zip(br.iter()) {
        let d = x - y;
        sum += d * d;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sum_sq_diff_1x1_avx2(a: &[f64], b: &[f64]) -> f64 {
    sum_sq_diff_1x1_inner(a, b)
}

#[inline]
fn sum_sq_diff_1x1(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        return unsafe { sum_sq_diff_1x1_avx2(a, b) };
    }
    sum_sq_diff_1x1_inner(a, b)
}

/// 4x2 register-tiled SIMD microkernel accumulating direct `(a - b)^2` differences
/// (avoiding Gram expansion to prevent catastrophic cancellation).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn add_sq_dist_4x2_inner(
    a0: &[f64],
    a1: &[f64],
    a2: &[f64],
    a3: &[f64],
    b0: &[f64],
    b1: &[f64],
    sq0: &mut [f64; 4],
    sq1: &mut [f64; 4],
) {
    let mut s00 = [0.0_f64; 4];
    let mut s10 = [0.0_f64; 4];
    let mut s20 = [0.0_f64; 4];
    let mut s30 = [0.0_f64; 4];
    let mut s01 = [0.0_f64; 4];
    let mut s11 = [0.0_f64; 4];
    let mut s21 = [0.0_f64; 4];
    let mut s31 = [0.0_f64; 4];

    let a0c = a0.chunks_exact(4);
    let a1c = a1.chunks_exact(4);
    let a2c = a2.chunks_exact(4);
    let a3c = a3.chunks_exact(4);
    let b0c = b0.chunks_exact(4);
    let b1c = b1.chunks_exact(4);
    let (a0r, a1r, a2r, a3r, b0r, b1r) = (
        a0c.remainder(),
        a1c.remainder(),
        a2c.remainder(),
        a3c.remainder(),
        b0c.remainder(),
        b1c.remainder(),
    );

    for (((((c0, c1), c2), c3), d0), d1) in a0c.zip(a1c).zip(a2c).zip(a3c).zip(b0c).zip(b1c) {
        for l in 0..4 {
            let x0 = c0[l];
            let x1 = c1[l];
            let x2 = c2[l];
            let x3 = c3[l];
            let y0 = d0[l];
            let y1 = d1[l];

            let t00 = x0 - y0;
            let t10 = x1 - y0;
            let t20 = x2 - y0;
            let t30 = x3 - y0;
            s00[l] += t00 * t00;
            s10[l] += t10 * t10;
            s20[l] += t20 * t20;
            s30[l] += t30 * t30;

            let t01 = x0 - y1;
            let t11 = x1 - y1;
            let t21 = x2 - y1;
            let t31 = x3 - y1;
            s01[l] += t01 * t01;
            s11[l] += t11 * t11;
            s21[l] += t21 * t21;
            s31[l] += t31 * t31;
        }
    }

    let mut r00 = (s00[0] + s00[1]) + (s00[2] + s00[3]);
    let mut r10 = (s10[0] + s10[1]) + (s10[2] + s10[3]);
    let mut r20 = (s20[0] + s20[1]) + (s20[2] + s20[3]);
    let mut r30 = (s30[0] + s30[1]) + (s30[2] + s30[3]);
    let mut r01 = (s01[0] + s01[1]) + (s01[2] + s01[3]);
    let mut r11 = (s11[0] + s11[1]) + (s11[2] + s11[3]);
    let mut r21 = (s21[0] + s21[1]) + (s21[2] + s21[3]);
    let mut r31 = (s31[0] + s31[1]) + (s31[2] + s31[3]);

    for (((((&x0, &x1), &x2), &x3), &y0), &y1) in a0r
        .iter()
        .zip(a1r.iter())
        .zip(a2r.iter())
        .zip(a3r.iter())
        .zip(b0r.iter())
        .zip(b1r.iter())
    {
        let t00 = x0 - y0;
        let t10 = x1 - y0;
        let t20 = x2 - y0;
        let t30 = x3 - y0;
        r00 += t00 * t00;
        r10 += t10 * t10;
        r20 += t20 * t20;
        r30 += t30 * t30;

        let t01 = x0 - y1;
        let t11 = x1 - y1;
        let t21 = x2 - y1;
        let t31 = x3 - y1;
        r01 += t01 * t01;
        r11 += t11 * t11;
        r21 += t21 * t21;
        r31 += t31 * t31;
    }

    sq0[0] += r00;
    sq0[1] += r10;
    sq0[2] += r20;
    sq0[3] += r30;
    sq1[0] += r01;
    sq1[1] += r11;
    sq1[2] += r21;
    sq1[3] += r31;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn add_sq_dist_4x2_avx2(
    a0: &[f64],
    a1: &[f64],
    a2: &[f64],
    a3: &[f64],
    b0: &[f64],
    b1: &[f64],
    sq0: &mut [f64; 4],
    sq1: &mut [f64; 4],
) {
    add_sq_dist_4x2_inner(a0, a1, a2, a3, b0, b1, sq0, sq1);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn add_sq_dist_4x2(
    a0: &[f64],
    a1: &[f64],
    a2: &[f64],
    a3: &[f64],
    b0: &[f64],
    b1: &[f64],
    sq0: &mut [f64; 4],
    sq1: &mut [f64; 4],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            add_sq_dist_4x2_avx2(a0, a1, a2, a3, b0, b1, sq0, sq1);
        }
        return;
    }
    add_sq_dist_4x2_inner(a0, a1, a2, a3, b0, b1, sq0, sq1);
}

#[cold]
fn scaled_euclid_dist(a: &[f64], b: &[f64]) -> f64 {
    let mut has_inf = false;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.is_nan() || y.is_nan() || (x - y).is_nan() {
            return f64::NAN;
        }
        if !x.is_finite() || !y.is_finite() {
            has_inf = true;
        }
    }
    if has_inf {
        return f64::INFINITY;
    }

    // All coordinates are finite; halving guarantees finite differences even near +/-f64::MAX.
    let mut max_half = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let half_d = (x * 0.5 - y * 0.5).abs();
        if half_d > max_half {
            max_half = half_d;
        }
    }
    if max_half == 0.0 {
        return 0.0;
    }

    let mut sum_sq = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let r = (x * 0.5 - y * 0.5) / max_half;
        sum_sq += r * r;
    }
    (max_half * sum_sq.sqrt()) * 2.0
}

#[inline]
fn finish_euclid(sq: f64, a: &[f64], b: &[f64]) -> f64 {
    // Below 1e-280 the squared differences may have underflowed.
    if sq.is_finite() && sq >= 1e-280 {
        sq.sqrt()
    } else {
        scaled_euclid_dist(a, b)
    }
}

fn compute_row_block(i0: usize, unique_vecs: &[&[f64]], weights: &[usize], dim: usize) -> f64 {
    let m = unique_vecs.len();
    let rb = (m - 1 - i0).min(4);
    let mut block_sum = 0.0_f64;

    // Intra-block upper triangle (at most 6 pairs).
    for r1 in 0..rb {
        let i = i0 + r1;
        let wi = weights[i] as f64;
        for r2 in (r1 + 1)..rb {
            let j = i0 + r2;
            let sq = sum_sq_diff_1x1(unique_vecs[i], unique_vecs[j]);
            let d = finish_euclid(sq, unique_vecs[i], unique_vecs[j]);
            block_sum += (wi * (weights[j] as f64)) * d;
        }
    }

    // Rectangular panel: rows `i0..i0+rb` against columns `i0+rb..m`, tiled in J and K.
    let mut j_start = i0 + rb;
    while j_start < m {
        let j_len = (m - j_start).min(J_TILE);
        let mut sq = [[0.0_f64; 4]; J_TILE];

        let mut k_start = 0;
        while k_start < dim {
            let k_end = (k_start + K_TILE).min(dim);
            if rb == 4 {
                let a0 = &unique_vecs[i0][k_start..k_end];
                let a1 = &unique_vecs[i0 + 1][k_start..k_end];
                let a2 = &unique_vecs[i0 + 2][k_start..k_end];
                let a3 = &unique_vecs[i0 + 3][k_start..k_end];

                let mut jj = 0;
                while jj + 1 < j_len {
                    let b0 = &unique_vecs[j_start + jj][k_start..k_end];
                    let b1 = &unique_vecs[j_start + jj + 1][k_start..k_end];
                    let (left, right) = sq.split_at_mut(jj + 1);
                    add_sq_dist_4x2(a0, a1, a2, a3, b0, b1, &mut left[jj], &mut right[0]);
                    jj += 2;
                }
                if jj < j_len {
                    let b0 = &unique_vecs[j_start + jj][k_start..k_end];
                    sq[jj][0] += sum_sq_diff_1x1(a0, b0);
                    sq[jj][1] += sum_sq_diff_1x1(a1, b0);
                    sq[jj][2] += sum_sq_diff_1x1(a2, b0);
                    sq[jj][3] += sum_sq_diff_1x1(a3, b0);
                }
            } else {
                for jj in 0..j_len {
                    let bj = &unique_vecs[j_start + jj][k_start..k_end];
                    for r in 0..rb {
                        sq[jj][r] += sum_sq_diff_1x1(&unique_vecs[i0 + r][k_start..k_end], bj);
                    }
                }
            }
            k_start = k_end;
        }

        for (jj, sq_j) in sq[..j_len].iter().enumerate() {
            let j = j_start + jj;
            let wj = weights[j] as f64;
            for (r, &sq_jr) in sq_j[..rb].iter().enumerate() {
                let i = i0 + r;
                let d = finish_euclid(sq_jr, unique_vecs[i], unique_vecs[j]);
                block_sum += ((weights[i] as f64) * wj) * d;
            }
        }
        j_start += j_len;
    }

    block_sum
}

/// Distinct semantic vectors, their multiplicities, and the shared vector length.
type DedupedVectors<'a> = (Vec<&'a [f64]>, Vec<usize>, usize);

fn dedup_sem_vectors<'a>(sem_vectors: &[&'a [f64]]) -> Option<DedupedVectors<'a>> {
    let n = sem_vectors.len();
    if n <= 1 {
        return None;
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
    if dim == 0 {
        return None;
    }

    // Pointer-deduplicate slices in deterministic first-seen order.
    let mut unique_vecs: Vec<&'a [f64]> = Vec::with_capacity(n);
    let mut weights: Vec<usize> = Vec::with_capacity(n);
    let mut seen: HashMap<(*const f64, usize), usize> = HashMap::with_capacity(n);
    for &v in sem_vectors {
        let key = (v.as_ptr(), v.len());
        if let Some(&idx) = seen.get(&key) {
            weights[idx] += 1;
        } else {
            let idx = unique_vecs.len();
            seen.insert(key, idx);
            unique_vecs.push(v);
            weights.push(1);
        }
    }

    Some((unique_vecs, weights, dim))
}

fn compute_diversity_from_unique(
    unique_vecs: &[&[f64]],
    weights: &[usize],
    n: usize,
    dim: usize,
    pool: Option<&rayon::ThreadPool>,
) -> f64 {
    // Preserve exact IEEE-754 `||v - v|| = NaN` when a duplicated vector contains NaN or Inf.
    for (&v, &w) in unique_vecs.iter().zip(weights.iter()) {
        if w > 1 && v.iter().any(|x| !x.is_finite()) {
            return f64::NAN;
        }
    }

    let m = unique_vecs.len();
    if m <= 1 {
        return 0.0;
    }

    let n_blocks = (m - 1).div_ceil(4);
    let upper_sum: f64 = if let Some(p) = pool.filter(|_| m >= PARALLEL_UNIQUE_THRESHOLD) {
        let block_sums: Vec<f64> = p.install(|| {
            (0..n_blocks)
                .into_par_iter()
                .map(|blk| compute_row_block(blk * 4, unique_vecs, weights, dim))
                .collect()
        });
        block_sums.into_iter().sum()
    } else {
        (0..n_blocks)
            .map(|blk| compute_row_block(blk * 4, unique_vecs, weights, dim))
            .sum()
    };

    let n_f = n as f64;
    (2.0 * upper_sum) / (n_f * n_f)
}

/// Semantic population diversity with optional Rayon thread-pool parallelization.
///
/// Deduplicates pointer-identical slices, computes direct `(a - b)^2` pairwise Euclidean
/// distances in cache-tiled 4x2 SIMD blocks with overflow-safe rescaling, and reduces row
/// blocks in fixed ascending order so parallel and sequential runs are bit-identical.
///
/// # Panics
///
/// Panics if any two semantic vectors have different lengths.
#[must_use]
pub(crate) fn gsgp_pop_div_from_vectors_with_pool(
    sem_vectors: &[&[f64]],
    pool: Option<&rayon::ThreadPool>,
) -> f64 {
    let Some((unique_vecs, weights, dim)) = dedup_sem_vectors(sem_vectors) else {
        return 0.0;
    };
    compute_diversity_from_unique(&unique_vecs, &weights, sem_vectors.len(), dim, pool)
}

/// Semantic population diversity with optional Rayon parallelization, lazily clamping any
/// out-of-range or `±Inf` slices to `[min, max]` after a single pointer-deduplication pass.
///
/// Slices whose entries already lie in `[min, max]` are borrowed zero-copy; only unique slices
/// containing out-of-range values (or `NaN`) are copied and clamped.
///
/// # Panics
///
/// Panics if `min > max`, either bound is `NaN`, or any two semantic vectors have different
/// lengths.
#[must_use]
pub(crate) fn gsgp_pop_div_from_vectors_clamped_with_pool(
    sem_vectors: &[&[f64]],
    min: f64,
    max: f64,
    pool: Option<&rayon::ThreadPool>,
) -> f64 {
    assert!(
        min <= max,
        "clamping bounds require min <= max and non-NaN, got [{min}, {max}]"
    );
    let Some((unique_vecs, weights, dim)) = dedup_sem_vectors(sem_vectors) else {
        return 0.0;
    };

    let mut clamped_store: Vec<Vec<f64>> = Vec::new();
    let mut clamped_slots: Vec<Option<usize>> = Vec::new();
    for (i, &v) in unique_vecs.iter().enumerate() {
        if !v.iter().all(|x| (min..=max).contains(x)) {
            if clamped_slots.is_empty() {
                clamped_slots.resize(unique_vecs.len(), None);
            }
            let idx = clamped_store.len();
            clamped_store.push(v.iter().map(|&x| x.clamp(min, max)).collect());
            clamped_slots[i] = Some(idx);
        }
    }

    if clamped_store.is_empty() {
        return compute_diversity_from_unique(&unique_vecs, &weights, sem_vectors.len(), dim, pool);
    }

    let effective_vecs: Vec<&[f64]> = unique_vecs
        .iter()
        .zip(&clamped_slots)
        .map(|(&v, slot)| match *slot {
            Some(idx) => clamped_store[idx].as_slice(),
            None => v,
        })
        .collect();
    compute_diversity_from_unique(&effective_vecs, &weights, sem_vectors.len(), dim, pool)
}

/// Semantic population diversity as average pairwise Euclidean distance:
/// `sum_{i, j} ||v_i - v_j||_2 / N^2`.
///
/// Exploits symmetry of the distance matrix (`2 * sum_{i < j} d(i, j) / N^2`), handles
/// overflow-safe Euclidean norms on large finite vectors, and returns `0.0` for empty or
/// single-individual populations.
///
/// # Panics
///
/// Panics if any two semantic vectors have different lengths.
#[must_use]
pub fn gsgp_pop_div_from_vectors(sem_vectors: &[&[f64]]) -> f64 {
    gsgp_pop_div_from_vectors_with_pool(sem_vectors, None)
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

        // Histogram path (n_niches <= len) with closed final bin [7, 9] -> {7, 9}
        let h_hist = niche_entropy(&[1, 3, 5, 7, 9], 4);
        let expected = -(3.0 * 0.2_f64 * 0.2_f64.ln() + 0.4_f64 * 0.4_f64.ln());
        assert!((h_hist - expected).abs() < 1e-14);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn niche_entropy_preserves_resolution_above_2_pow_53() {
        let base = 1usize << 54;
        let h = niche_entropy(&[base, base + 1], 10);
        assert!((h - 2.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn niche_entropy_handles_huge_n_niches_without_oom() {
        let h_big = niche_entropy(&[1, 1, 10, 10], 10_000_000);
        assert!((h_big - 2.0_f64.ln()).abs() < 1e-12);

        let h_max = niche_entropy(&[0, 1, 2], usize::MAX);
        assert!((h_max - 3.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn gsgp_pop_div_handles_empty_single_and_identical() {
        assert_eq!(gsgp_pop_div_from_vectors(&[]), 0.0);
        let a = [1.0, 2.0, 3.0];
        assert_eq!(gsgp_pop_div_from_vectors(&[&a]), 0.0);
        assert_eq!(gsgp_pop_div_from_vectors(&[&a, &a, &a]), 0.0);
        let empty: [f64; 0] = [];
        assert_eq!(gsgp_pop_div_from_vectors(&[&empty, &empty]), 0.0);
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
    fn gsgp_pop_div_is_overflow_safe_on_1e200_vectors() {
        let v0 = [0.0, 0.0];
        let v1 = [3e200, 4e200]; // dist = 5e200
        let div = gsgp_pop_div_from_vectors(&[&v0, &v1]);
        // 2 * 5e200 / 4 = 2.5e200
        assert!(div.is_finite());
        assert!((div - 2.5e200).abs() <= 1e186);
    }

    #[test]
    fn gsgp_pop_div_preserves_nan_and_inf_under_deduplication() {
        let inf_v = [f64::INFINITY, 1.0];
        let nan_v = [f64::NAN, 1.0];
        let fin_v = [0.0, 1.0];

        // Duplicated pointer containing Inf: ||inf_v - inf_v|| = NaN
        assert!(gsgp_pop_div_from_vectors(&[&inf_v, &inf_v]).is_nan());
        assert!(gsgp_pop_div_from_vectors(&[&inf_v, &inf_v, &fin_v]).is_nan());
        // Duplicated pointer containing NaN -> NaN
        assert!(gsgp_pop_div_from_vectors(&[&nan_v, &nan_v]).is_nan());
        // Distinct Inf and finite -> +Inf
        assert_eq!(gsgp_pop_div_from_vectors(&[&inf_v, &fin_v]), f64::INFINITY);
        // Distinct vectors both containing Inf at same index -> Inf - Inf = NaN
        let inf_v2 = [f64::INFINITY, 2.0];
        assert!(gsgp_pop_div_from_vectors(&[&inf_v, &inf_v2]).is_nan());
    }

    #[test]
    fn gsgp_pop_div_parallel_matches_sequential_bit_for_bit() {
        let dim = 307usize;
        let unique_count = 25usize;
        let owned: Vec<Vec<f64>> = (0..unique_count)
            .map(|i| {
                (0..dim)
                    .map(|k| ((i * 29 + k * 13) as f64 * 0.017).sin() * 42.0)
                    .collect()
            })
            .collect();

        // Include duplicate pointers to exercise weighted deduplication alongside parallel tiling.
        let mut refs: Vec<&[f64]> = owned.iter().map(|v| v.as_slice()).collect();
        refs.push(owned[0].as_slice());
        refs.push(owned[7].as_slice());
        refs.push(owned[7].as_slice());
        refs.push(owned[24].as_slice());

        let seq = gsgp_pop_div_from_vectors_with_pool(&refs, None);

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("test rayon pool");
        let par = gsgp_pop_div_from_vectors_with_pool(&refs, Some(&pool));
        assert_eq!(seq.to_bits(), par.to_bits());

        // Cross-check against reference naive O(N^2 * D) scalar formula.
        let n = refs.len();
        let mut upper = 0.0_f64;
        for i in 0..n - 1 {
            for j in (i + 1)..n {
                let sq: f64 = refs[i]
                    .iter()
                    .zip(refs[j].iter())
                    .map(|(&a, &b)| {
                        let d = a - b;
                        d * d
                    })
                    .sum();
                upper += sq.sqrt();
            }
        }
        let reference = (2.0 * upper) / ((n as f64) * (n as f64));
        assert!((seq - reference).abs() / reference < 1e-13);
    }

    #[test]
    fn gsgp_pop_div_clamped_matches_preclamped_bit_for_bit() {
        let (min, max) = (-100.0_f64, 100.0_f64);
        let dim = 29usize;
        let unique_count = 22usize;

        // Mix strictly in-range slices, out-of-range finite slices, and +/-Inf slices.
        let raw_unique: Vec<Vec<f64>> = (0..unique_count)
            .map(|i| {
                (0..dim)
                    .map(|k| match (i, k) {
                        (0, 0) => f64::INFINITY,
                        (1, 3) => f64::NEG_INFINITY,
                        (2, _) => ((k as f64) - 10.0) * 50.0,
                        _ if i % 4 == 0 => ((i * 19 + k * 7) as f64 * 0.13).sin() * 250.0,
                        _ => ((i * 17 + k * 11) as f64 * 0.09).cos() * 40.0,
                    })
                    .collect()
            })
            .collect();
        let preclamped_unique: Vec<Vec<f64>> = raw_unique
            .iter()
            .map(|v| v.iter().map(|&x| x.clamp(min, max)).collect())
            .collect();

        // Duplicate both in-range and +/-Inf pointers to exercise single-pass pointer dedup.
        let dup_indices = [0usize, 0, 1, 3, 3, 5, 19];
        let mut raw_refs: Vec<&[f64]> = raw_unique.iter().map(Vec::as_slice).collect();
        let mut pre_refs: Vec<&[f64]> = preclamped_unique.iter().map(Vec::as_slice).collect();
        for &idx in &dup_indices {
            raw_refs.push(raw_unique[idx].as_slice());
            pre_refs.push(preclamped_unique[idx].as_slice());
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("test rayon pool");

        let clamped_seq = gsgp_pop_div_from_vectors_clamped_with_pool(&raw_refs, min, max, None);
        let clamped_par =
            gsgp_pop_div_from_vectors_clamped_with_pool(&raw_refs, min, max, Some(&pool));
        let pre_seq = gsgp_pop_div_from_vectors_with_pool(&pre_refs, None);
        let pre_par = gsgp_pop_div_from_vectors_with_pool(&pre_refs, Some(&pool));

        assert!(clamped_seq.is_finite() && clamped_seq > 0.0);
        assert_eq!(clamped_seq.to_bits(), pre_seq.to_bits());
        assert_eq!(clamped_par.to_bits(), pre_par.to_bits());
        assert_eq!(clamped_seq.to_bits(), clamped_par.to_bits());

        // Fast zero-copy path when every vector already lies within [min, max].
        let fast_clamped =
            gsgp_pop_div_from_vectors_clamped_with_pool(&pre_refs, min, max, Some(&pool));
        assert_eq!(fast_clamped.to_bits(), pre_par.to_bits());

        // Clamping finite bounds turns duplicated +Inf into finite `max` (0.0), while NaN stays NaN.
        let inf_v = [f64::INFINITY, 1.0];
        let nan_v = [f64::NAN, 1.0];
        assert_eq!(
            gsgp_pop_div_from_vectors_clamped_with_pool(&[&inf_v, &inf_v], min, max, None),
            0.0
        );
        assert!(
            gsgp_pop_div_from_vectors_clamped_with_pool(&[&nan_v, &nan_v], min, max, None).is_nan()
        );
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
