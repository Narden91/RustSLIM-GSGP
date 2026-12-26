use crate::fitness::{PreparedMetric, TiledFitnessAcc};
use crate::types::{CLAMP_MAX, CLAMP_MIN};

const FUSED_TILE: usize = 256;

#[inline(always)]
fn maybe_clamp<const CLAMP: bool>(v: f64) -> f64 {
    if CLAMP {
        v.clamp(CLAMP_MIN, CLAMP_MAX)
    } else {
        v
    }
}

fn assert_same_len(op_name: &str, expected: usize, actual: usize, label: &str) {
    assert_eq!(
        expected, actual,
        "{op_name}: {label} length ({actual}) does not match expected length ({expected})"
    );
}

#[inline(always)]
fn mix_crossover(p1: f64, p2: f64, r: f64) -> f64 {
    if r == 0.0 {
        p2
    } else if r == 1.0 {
        p1
    } else {
        p1 * r + (1.0 - r) * p2
    }
}

#[inline(always)]
fn std_two_tree_step(p: f64, r1: f64, r2: f64, ms: f64) -> f64 {
    p + ms * (r1 - r2)
}

#[inline(always)]
fn prod_two_tree_step(p: f64, r1: f64, r2: f64, ms: f64) -> f64 {
    p * (1.0 + ms * (r1 - r2))
}

#[inline(always)]
fn std_one_tree_step(p: f64, r: f64, ms: f64) -> f64 {
    p + ms * (1.0 - 2.0 / (1.0 + r.abs()))
}

#[inline(always)]
fn prod_one_tree_step(p: f64, r: f64, ms: f64) -> f64 {
    p * (1.0 + ms * (1.0 - 2.0 / (1.0 + r.abs())))
}

pub(super) fn geometric_crossover_semantics_into(
    parent1: &[f64],
    parent2: &[f64],
    random_tree_logistic: &[f64],
    out: &mut Vec<f64>,
) {
    let len = parent1.len();
    assert_same_len(
        "geometric_crossover_semantics",
        len,
        parent2.len(),
        "parent2",
    );
    assert_same_len(
        "geometric_crossover_semantics",
        len,
        random_tree_logistic.len(),
        "random_tree_logistic",
    );
    out.clear();
    out.extend(
        parent1
            .iter()
            .zip(parent2)
            .zip(random_tree_logistic)
            .map(|((&p1, &p2), &r)| mix_crossover(p1, p2, r)),
    );
}

/// Geometric crossover semantics: `parent1 * r + (1 - r) * parent2`, where `r` is the
/// sigmoid-transformed random-tree semantics.
///
/// Exact endpoints (`r == 0.0` returning `parent2`, `r == 1.0` returning `parent1`) avoid
/// `Inf * 0.0 = NaN` when an unselected parent overflowed.
///
/// # Panics
///
/// Panics if `parent1`, `parent2`, and `random_tree_logistic` do not have identical lengths.
#[must_use]
pub fn geometric_crossover_semantics(
    parent1: &[f64],
    parent2: &[f64],
    random_tree_logistic: &[f64],
) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent1.len());
    geometric_crossover_semantics_into(parent1, parent2, random_tree_logistic, &mut out);
    out
}

fn standard_geometric_mutation_semantics_into(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
    out: &mut Vec<f64>,
) {
    let len = parent.len();
    assert_same_len(
        "standard_geometric_mutation_semantics",
        len,
        r1_logistic.len(),
        "r1_logistic",
    );
    assert_same_len(
        "standard_geometric_mutation_semantics",
        len,
        r2_logistic.len(),
        "r2_logistic",
    );
    out.clear();
    out.extend(
        parent
            .iter()
            .zip(r1_logistic)
            .zip(r2_logistic)
            .map(|((&p, &r1), &r2)| std_two_tree_step(p, r1, r2, ms)),
    );
}

/// Standard two-tree geometric mutation semantics: `parent + ms * (r1 - r2)`, where `r1` and `r2`
/// are sigmoid-transformed random-tree semantics.
///
/// # Panics
///
/// Panics if `parent`, `r1_logistic`, and `r2_logistic` do not have identical lengths.
#[must_use]
pub fn standard_geometric_mutation_semantics(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    standard_geometric_mutation_semantics_into(parent, r1_logistic, r2_logistic, ms, &mut out);
    out
}

fn standard_one_tree_mutation_semantics_into(
    parent: &[f64],
    r1: &[f64],
    ms: f64,
    out: &mut Vec<f64>,
) {
    let len = parent.len();
    assert_same_len("standard_one_tree_mutation_semantics", len, r1.len(), "r1");
    out.clear();
    out.extend(
        parent
            .iter()
            .zip(r1)
            .map(|(&p, &r)| std_one_tree_step(p, r, ms)),
    );
}

/// Standard one-tree geometric mutation semantics: `parent + ms * (1 - 2 / (1 + |r1|))`
/// using raw `r1` semantics.
///
/// # Panics
///
/// Panics if `parent` and `r1` do not have identical lengths.
#[must_use]
pub fn standard_one_tree_mutation_semantics(parent: &[f64], r1: &[f64], ms: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    standard_one_tree_mutation_semantics_into(parent, r1, ms, &mut out);
    out
}

fn product_two_trees_mutation_semantics_into(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
    out: &mut Vec<f64>,
) {
    let len = parent.len();
    assert_same_len(
        "product_two_trees_mutation_semantics",
        len,
        r1_logistic.len(),
        "r1_logistic",
    );
    assert_same_len(
        "product_two_trees_mutation_semantics",
        len,
        r2_logistic.len(),
        "r2_logistic",
    );
    out.clear();
    out.extend(
        parent
            .iter()
            .zip(r1_logistic)
            .zip(r2_logistic)
            .map(|((&p, &r1), &r2)| prod_two_tree_step(p, r1, r2, ms)),
    );
}

/// Product two-tree geometric mutation semantics: `parent * (1 + ms * (r1 - r2))`, where `r1`
/// and `r2` are sigmoid-transformed semantics.
///
/// # Panics
///
/// Panics if `parent`, `r1_logistic`, and `r2_logistic` do not have identical lengths.
#[must_use]
pub fn product_two_trees_mutation_semantics(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    product_two_trees_mutation_semantics_into(parent, r1_logistic, r2_logistic, ms, &mut out);
    out
}

fn product_one_tree_mutation_semantics_into(
    parent: &[f64],
    r1: &[f64],
    ms: f64,
    out: &mut Vec<f64>,
) {
    let len = parent.len();
    assert_same_len("product_one_tree_mutation_semantics", len, r1.len(), "r1");
    out.clear();
    out.extend(
        parent
            .iter()
            .zip(r1)
            .map(|(&p, &r)| prod_one_tree_step(p, r, ms)),
    );
}

/// Product one-tree geometric mutation semantics: `parent * (1 + ms * (1 - 2 / (1 + |r1|)))`
/// using raw `r1` semantics.
///
/// # Panics
///
/// Panics if `parent` and `r1` do not have identical lengths.
#[must_use]
pub fn product_one_tree_mutation_semantics(parent: &[f64], r1: &[f64], ms: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    product_one_tree_mutation_semantics_into(parent, r1, ms, &mut out);
    out
}

pub(super) fn apply_two_tree_mutation_into(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
    product: bool,
    out: &mut Vec<f64>,
) {
    if product {
        product_two_trees_mutation_semantics_into(parent, r1_logistic, r2_logistic, ms, out);
    } else {
        standard_geometric_mutation_semantics_into(parent, r1_logistic, r2_logistic, ms, out);
    }
}

#[must_use]
pub(super) fn apply_two_tree_mutation(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
    product: bool,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    apply_two_tree_mutation_into(parent, r1_logistic, r2_logistic, ms, product, &mut out);
    out
}

pub(super) fn apply_one_tree_mutation_into(
    parent: &[f64],
    r1: &[f64],
    ms: f64,
    product: bool,
    out: &mut Vec<f64>,
) {
    if product {
        product_one_tree_mutation_semantics_into(parent, r1, ms, out);
    } else {
        standard_one_tree_mutation_semantics_into(parent, r1, ms, out);
    }
}

#[must_use]
pub(super) fn apply_one_tree_mutation(
    parent: &[f64],
    r1: &[f64],
    ms: f64,
    product: bool,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    apply_one_tree_mutation_into(parent, r1, ms, product, &mut out);
    out
}

/// Applies geometric crossover in place on one single-consumer parent buffer.
pub(super) fn apply_crossover_in_place(
    dst: &mut [f64],
    other: &[f64],
    random_tree_logistic: &[f64],
    dst_is_parent1: bool,
) {
    let len = dst.len();
    assert_same_len("apply_crossover_in_place", len, other.len(), "other");
    assert_same_len(
        "apply_crossover_in_place",
        len,
        random_tree_logistic.len(),
        "random_tree_logistic",
    );
    if dst_is_parent1 {
        for ((p1, &p2), &r) in dst.iter_mut().zip(other).zip(random_tree_logistic) {
            *p1 = mix_crossover(*p1, p2, r);
        }
    } else {
        for ((p2, &p1), &r) in dst.iter_mut().zip(other).zip(random_tree_logistic) {
            *p2 = mix_crossover(p1, *p2, r);
        }
    }
}

/// Applies self-crossover (`parent1 == parent2`) in place, preserving bit-exact IEEE-754 rounding.
pub(super) fn apply_self_crossover_in_place(parent: &mut [f64], random_tree_logistic: &[f64]) {
    assert_same_len(
        "apply_self_crossover_in_place",
        parent.len(),
        random_tree_logistic.len(),
        "random_tree_logistic",
    );
    for (p, &r) in parent.iter_mut().zip(random_tree_logistic) {
        let v = *p;
        *p = mix_crossover(v, v, r);
    }
}

/// Applies two-tree geometric mutation in place on a single-consumer parent buffer.
pub(super) fn apply_two_tree_in_place(
    parent: &mut [f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
    product: bool,
) {
    let len = parent.len();
    assert_same_len(
        "apply_two_tree_in_place",
        len,
        r1_logistic.len(),
        "r1_logistic",
    );
    assert_same_len(
        "apply_two_tree_in_place",
        len,
        r2_logistic.len(),
        "r2_logistic",
    );
    if product {
        for ((p, &r1), &r2) in parent.iter_mut().zip(r1_logistic).zip(r2_logistic) {
            *p = prod_two_tree_step(*p, r1, r2, ms);
        }
    } else {
        for ((p, &r1), &r2) in parent.iter_mut().zip(r1_logistic).zip(r2_logistic) {
            *p = std_two_tree_step(*p, r1, r2, ms);
        }
    }
}

/// Applies one-tree geometric mutation in place on a single-consumer parent buffer.
pub(super) fn apply_one_tree_in_place(parent: &mut [f64], r1: &[f64], ms: f64, product: bool) {
    assert_same_len("apply_one_tree_in_place", parent.len(), r1.len(), "r1");
    if product {
        for (p, &r) in parent.iter_mut().zip(r1) {
            *p = prod_one_tree_step(*p, r, ms);
        }
    } else {
        for (p, &r) in parent.iter_mut().zip(r1) {
            *p = std_one_tree_step(*p, r, ms);
        }
    }
}

#[inline]
fn eval_tiled_output<F>(
    len: usize,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    mut fill_chunk: F,
) -> (Vec<f64>, f64)
where
    F: FnMut(usize, usize, &mut Vec<f64>),
{
    assert_same_len("fused_operator_eval", len, y_true.len(), "y_true");
    let mut out = Vec::with_capacity(len);
    if !metric.supports_tiled_eval() {
        fill_chunk(0, len, &mut out);
        let fit = metric.evaluate(y_true, &out);
        return (out, fit);
    }

    let mut acc = TiledFitnessAcc::new(metric);
    let mut start = 0;
    while start < len {
        let end = (start + FUSED_TILE).min(len);
        fill_chunk(start, end, &mut out);
        acc.push_tile(&y_true[start..end], &out[start..end]);
        start = end;
    }
    let fit = acc
        .finish(len)
        .unwrap_or_else(|| metric.evaluate(y_true, &out));
    (out, fit)
}

/// Computes geometric crossover semantics and evaluates training fitness in a single L1-tiled pass.
#[must_use]
pub(super) fn apply_crossover_and_eval(
    parent1: &[f64],
    parent2: &[f64],
    random_tree_logistic: &[f64],
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp: bool,
) -> (Vec<f64>, f64) {
    let len = parent1.len();
    assert_same_len("apply_crossover_and_eval", len, parent2.len(), "parent2");
    assert_same_len(
        "apply_crossover_and_eval",
        len,
        random_tree_logistic.len(),
        "random_tree_logistic",
    );
    if clamp {
        eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent1[start..end]
                    .iter()
                    .zip(&parent2[start..end])
                    .zip(&random_tree_logistic[start..end])
                    .map(|((&p1, &p2), &r)| maybe_clamp::<true>(mix_crossover(p1, p2, r))),
            );
        })
    } else {
        eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent1[start..end]
                    .iter()
                    .zip(&parent2[start..end])
                    .zip(&random_tree_logistic[start..end])
                    .map(|((&p1, &p2), &r)| maybe_clamp::<false>(mix_crossover(p1, p2, r))),
            );
        })
    }
}

/// Computes two-tree geometric mutation semantics and evaluates training fitness in one L1-tiled pass.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(super) fn apply_two_tree_and_eval(
    parent: &[f64],
    r1_logistic: &[f64],
    r2_logistic: &[f64],
    ms: f64,
    product: bool,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp: bool,
) -> (Vec<f64>, f64) {
    let len = parent.len();
    assert_same_len(
        "apply_two_tree_and_eval",
        len,
        r1_logistic.len(),
        "r1_logistic",
    );
    assert_same_len(
        "apply_two_tree_and_eval",
        len,
        r2_logistic.len(),
        "r2_logistic",
    );
    match (product, clamp) {
        (true, true) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1_logistic[start..end])
                    .zip(&r2_logistic[start..end])
                    .map(|((&p, &r1), &r2)| maybe_clamp::<true>(prod_two_tree_step(p, r1, r2, ms))),
            );
        }),
        (true, false) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1_logistic[start..end])
                    .zip(&r2_logistic[start..end])
                    .map(|((&p, &r1), &r2)| {
                        maybe_clamp::<false>(prod_two_tree_step(p, r1, r2, ms))
                    }),
            );
        }),
        (false, true) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1_logistic[start..end])
                    .zip(&r2_logistic[start..end])
                    .map(|((&p, &r1), &r2)| maybe_clamp::<true>(std_two_tree_step(p, r1, r2, ms))),
            );
        }),
        (false, false) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1_logistic[start..end])
                    .zip(&r2_logistic[start..end])
                    .map(|((&p, &r1), &r2)| maybe_clamp::<false>(std_two_tree_step(p, r1, r2, ms))),
            );
        }),
    }
}

/// Computes one-tree geometric mutation semantics and evaluates training fitness in one L1-tiled pass.
#[must_use]
pub(super) fn apply_one_tree_and_eval(
    parent: &[f64],
    r1: &[f64],
    ms: f64,
    product: bool,
    y_true: &[f64],
    metric: &PreparedMetric<'_>,
    clamp: bool,
) -> (Vec<f64>, f64) {
    let len = parent.len();
    assert_same_len("apply_one_tree_and_eval", len, r1.len(), "r1");
    match (product, clamp) {
        (true, true) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1[start..end])
                    .map(|(&p, &r)| maybe_clamp::<true>(prod_one_tree_step(p, r, ms))),
            );
        }),
        (true, false) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1[start..end])
                    .map(|(&p, &r)| maybe_clamp::<false>(prod_one_tree_step(p, r, ms))),
            );
        }),
        (false, true) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1[start..end])
                    .map(|(&p, &r)| maybe_clamp::<true>(std_one_tree_step(p, r, ms))),
            );
        }),
        (false, false) => eval_tiled_output(len, y_true, metric, |start, end, out| {
            out.extend(
                parent[start..end]
                    .iter()
                    .zip(&r1[start..end])
                    .map(|(&p, &r)| maybe_clamp::<false>(std_one_tree_step(p, r, ms))),
            );
        }),
    }
}

/// Computes symbolic `(nodes, depth)` for geometric crossover offspring.
///
/// In `p1 * sig(r) + p2 * (1 - sig(r))`, both sigmoid calls count even
/// though the evaluator shares their value. The input sizes describe raw trees.
#[must_use]
pub(super) fn crossover_size(
    p1_nodes: usize,
    p1_depth: usize,
    p2_nodes: usize,
    p2_depth: usize,
    r_nodes: usize,
    r_depth: usize,
) -> (usize, usize) {
    let nodes = p1_nodes
        .saturating_add(p2_nodes)
        .saturating_add(r_nodes.saturating_mul(2))
        .saturating_add(7);
    let depth = p1_depth
        .saturating_add(2)
        .max(p2_depth.saturating_add(2))
        .max(r_depth.saturating_add(4));
    (nodes, depth)
}

/// Computes exact symbolic `(nodes, depth)` for two-tree geometric mutation offspring.
///
/// - Standard (`product == false`): `parent + (ms * (sig(r1) - sig(r2)))` adds 6 nodes
///   (`+`, `*`, `ms`, `-`, `sig`, `sig`) and depths `max(parent + 1, r1 + 4, r2 + 4)`.
/// - Product (`product == true`): `parent * (1 + (ms * (sig(r1) - sig(r2))))` adds 8 nodes
///   (`*`, `+`, `1`, `*`, `ms`, `-`, `sig`, `sig`) and depths `max(parent + 1, r1 + 5, r2 + 5)`.
#[must_use]
pub(super) fn two_tree_mutation_size(
    parent_nodes: usize,
    parent_depth: usize,
    r1_nodes: usize,
    r1_depth: usize,
    r2_nodes: usize,
    r2_depth: usize,
    product: bool,
) -> (usize, usize) {
    let (extra_nodes, r_depth_offset) = if product { (8, 5) } else { (6, 4) };
    let nodes = parent_nodes
        .saturating_add(r1_nodes)
        .saturating_add(r2_nodes)
        .saturating_add(extra_nodes);
    let depth = parent_depth
        .saturating_add(1)
        .max(r1_depth.saturating_add(r_depth_offset))
        .max(r2_depth.saturating_add(r_depth_offset));
    (nodes, depth)
}

/// Computes exact symbolic `(nodes, depth)` for one-tree geometric mutation offspring.
///
/// Counts every operator and constant of the evaluated formula, as
/// [`two_tree_mutation_size`] does:
/// - Standard (`product == false`): `parent + ms * (1 - 2 / (1 + |r1|))` adds 10 nodes
///   (`+`, `*`, `ms`, `-`, `1`, `/`, `2`, `+`, `1`, `abs`) and depths
///   `max(parent + 1, r1 + 6)`.
/// - Product (`product == true`): `parent * (1 + ms * (1 - 2 / (1 + |r1|)))` adds 12 nodes
///   (the standard 10 with the outer `+` replaced by `*`, plus `+` and `1`) and depths
///   `max(parent + 1, r1 + 7)`.
#[must_use]
pub(super) fn one_tree_mutation_size(
    parent_nodes: usize,
    parent_depth: usize,
    r1_nodes: usize,
    r1_depth: usize,
    product: bool,
) -> (usize, usize) {
    let (extra_nodes, r_depth_offset) = if product { (12, 7) } else { (10, 6) };
    let nodes = parent_nodes
        .saturating_add(r1_nodes)
        .saturating_add(extra_nodes);
    let depth = parent_depth
        .saturating_add(1)
        .max(r1_depth.saturating_add(r_depth_offset));
    (nodes, depth)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitness::evaluate_fitness;
    use crate::types::{FitnessKind, FitnessMetric};

    fn approx_eq_slice(a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len(), "slice length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= tol,
                "index {i}: {x} vs {y} (diff = {})",
                (x - y).abs()
            );
        }
    }

    fn assert_bit_exact(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "index {i}: {x} vs {y}");
        }
    }

    #[test]
    fn pure_semantic_operators_match_exact_formulas() {
        let p1 = [2.0, -3.0, 0.5];
        let p2 = [4.0, 1.0, -1.5];
        let r1_sig = [0.25, 0.75, 0.5];
        let r2_sig = [0.6, 0.25, 0.1];
        let r1_raw = [0.0, 3.0, -1.0];
        let ms = 0.5;

        let xo = geometric_crossover_semantics(&p1, &p2, &r1_sig);
        approx_eq_slice(
            &xo,
            &[
                2.0 * 0.25 + 0.75 * 4.0,
                -3.0 * 0.75 + 0.25 * 1.0,
                0.5 * 0.5 + 0.5 * -1.5,
            ],
            1e-12,
        );

        let std2 = standard_geometric_mutation_semantics(&p1, &r1_sig, &r2_sig, ms);
        approx_eq_slice(
            &std2,
            &[
                2.0 + 0.5 * (0.25 - 0.6),
                -3.0 + 0.5 * (0.75 - 0.25),
                0.5 + 0.5 * (0.5 - 0.1),
            ],
            1e-12,
        );

        // 1 - 2/(1 + |r1|) for [0, 3, -1] => [-1.0, 0.5, 0.0]
        let std1 = standard_one_tree_mutation_semantics(&p1, &r1_raw, ms);
        approx_eq_slice(&std1, &[2.0 - 0.5, -3.0 + 0.25, 0.5], 1e-12);

        let prod2 = product_two_trees_mutation_semantics(&p1, &r1_sig, &r2_sig, ms);
        approx_eq_slice(
            &prod2,
            &[
                2.0 * (1.0 + 0.5 * (0.25 - 0.6)),
                -3.0 * (1.0 + 0.5 * (0.75 - 0.25)),
                0.5 * (1.0 + 0.5 * (0.5 - 0.1)),
            ],
            1e-12,
        );

        let prod1 = product_one_tree_mutation_semantics(&p1, &r1_raw, ms);
        approx_eq_slice(
            &prod1,
            &[2.0 * (1.0 - 0.5), -3.0 * (1.0 + 0.25), 0.5 * 1.0],
            1e-12,
        );
    }

    #[test]
    fn geometric_crossover_handles_inf_at_exact_endpoints_without_nan() {
        let p1 = [f64::INFINITY, f64::NEG_INFINITY, 3.0, -7.0];
        let p2 = [5.0, -2.0, f64::INFINITY, f64::NEG_INFINITY];
        let r = [0.0, 0.0, 1.0, 1.0];

        let out = geometric_crossover_semantics(&p1, &p2, &r);
        assert_eq!(out, vec![5.0, -2.0, 3.0, -7.0]);

        let mut in_place_p1 = p1.to_vec();
        apply_crossover_in_place(&mut in_place_p1, &p2, &r, true);
        assert_bit_exact(&in_place_p1, &out);

        let mut in_place_p2 = p2.to_vec();
        apply_crossover_in_place(&mut in_place_p2, &p1, &r, false);
        assert_bit_exact(&in_place_p2, &out);
    }

    #[test]
    fn fused_and_in_place_helpers_match_reference_bit_exact() {
        let n = 523usize;
        let p1: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() * 10.0).collect();
        let p2: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).cos() * 7.0).collect();
        let r1: Vec<f64> = (0..n)
            .map(|i| match i % 17 {
                0 => 0.0,
                1 => 1.0,
                _ => ((i as f64) * 0.07).sin() * 0.4 + 0.5,
            })
            .collect();
        let r2: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.11).cos() * 0.4 + 0.5)
            .collect();
        let y: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.05).sin() * 5.0).collect();
        let ms = 0.37;

        let metrics = [
            FitnessMetric::Builtin(FitnessKind::Rmse),
            FitnessMetric::Builtin(FitnessKind::Mse),
            FitnessMetric::Builtin(FitnessKind::Mae),
            FitnessMetric::Builtin(FitnessKind::MaeInt),
            FitnessMetric::Builtin(FitnessKind::R2),
            FitnessMetric::custom("max_abs", |yt, yp| {
                yt.iter()
                    .zip(yp)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max)
            }),
        ];

        for metric in &metrics {
            let prep = PreparedMetric::prepare(metric, &y);

            let ref_xo = geometric_crossover_semantics(&p1, &p2, &r1);
            let (fused_xo, fit_xo) = apply_crossover_and_eval(&p1, &p2, &r1, &y, &prep, false);
            assert_bit_exact(&fused_xo, &ref_xo);
            assert_eq!(
                fit_xo.to_bits(),
                evaluate_fitness(metric, &y, &ref_xo).to_bits()
            );

            for product in [false, true] {
                let ref_2 = apply_two_tree_mutation(&p1, &r1, &r2, ms, product);
                let (fused_2, fit_2) =
                    apply_two_tree_and_eval(&p1, &r1, &r2, ms, product, &y, &prep, false);
                assert_bit_exact(&fused_2, &ref_2);
                assert_eq!(
                    fit_2.to_bits(),
                    evaluate_fitness(metric, &y, &ref_2).to_bits()
                );

                let mut ip_2 = p1.clone();
                apply_two_tree_in_place(&mut ip_2, &r1, &r2, ms, product);
                assert_bit_exact(&ip_2, &ref_2);

                let ref_1 = apply_one_tree_mutation(&p1, &r1, ms, product);
                let (fused_1, fit_1) =
                    apply_one_tree_and_eval(&p1, &r1, ms, product, &y, &prep, false);
                assert_bit_exact(&fused_1, &ref_1);
                assert_eq!(
                    fit_1.to_bits(),
                    evaluate_fitness(metric, &y, &ref_1).to_bits()
                );

                let mut ip_1 = p1.clone();
                apply_one_tree_in_place(&mut ip_1, &r1, ms, product);
                assert_bit_exact(&ip_1, &ref_1);
            }
        }
    }

    #[test]
    fn size_calculators_match_expected_and_saturate() {
        assert_eq!(crossover_size(3, 2, 5, 4, 7, 3), (29, 7));
        assert_eq!(crossover_size(3, 2, 5, 2, 7, 5), (29, 9));
        assert_eq!(crossover_size(9, 5, 1, 1, 1, 1), (19, 7));
        assert_eq!(
            crossover_size(usize::MAX, usize::MAX, 1, 1, 1, 1),
            (usize::MAX, usize::MAX)
        );
        // StandardTwoTrees: +6 nodes, max(p+1, r1+4, r2+4)
        assert_eq!(
            two_tree_mutation_size(10, 3, 4, 5, 2, 4, false),
            (10 + 4 + 2 + 6, 9)
        );
        assert_eq!(two_tree_mutation_size(10, 12, 4, 2, 2, 3, false), (22, 13));
        // ProductTwoTrees: +8 nodes, max(p+1, r1+5, r2+5)
        assert_eq!(
            two_tree_mutation_size(10, 3, 4, 5, 2, 4, true),
            (10 + 4 + 2 + 8, 10)
        );
        // StandardOneTree: +10 nodes, max(p+1, r1+6)
        assert_eq!(one_tree_mutation_size(10, 3, 4, 5, false), (24, 11));
        assert_eq!(one_tree_mutation_size(10, 9, 4, 2, false), (24, 10));
        // ProductOneTree: +12 nodes, max(p+1, r1+7)
        assert_eq!(one_tree_mutation_size(10, 3, 4, 5, true), (26, 12));
        // Saturation at usize::MAX
        assert_eq!(
            two_tree_mutation_size(usize::MAX, usize::MAX, 1, 1, 1, 1, true),
            (usize::MAX, usize::MAX)
        );
        assert_eq!(
            one_tree_mutation_size(usize::MAX, usize::MAX, 1, 1, true),
            (usize::MAX, usize::MAX)
        );
    }
}
