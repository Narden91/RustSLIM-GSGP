fn assert_same_len(op_name: &str, expected: usize, actual: usize, label: &str) {
    assert_eq!(
        expected, actual,
        "{op_name}: {label} length ({actual}) does not match expected length ({expected})"
    );
}

pub(super) fn geometric_crossover_semantics_into(
    parent1: &[f64],
    parent2: &[f64],
    random_tree_logistic: &[f64],
    out: &mut Vec<f64>,
) {
    let len = parent1.len();
    assert_same_len("geometric_crossover_semantics", len, parent2.len(), "parent2");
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
            .map(|((&p1, &p2), &r)| p1 * r + (1.0 - r) * p2),
    );
}

/// Geometric crossover semantics: `parent1 * r + (1 - r) * parent2`, where `r` is the
/// sigmoid-transformed random-tree semantics (matching Python `geometric_crossover`).
///
/// # Panics
///
/// Panics if `parent1`, `parent2`, and `random_tree_logistic` do not have identical lengths.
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
            .map(|((&p, &r1), &r2)| p + ms * (r1 - r2)),
    );
}

/// Standard two-tree geometric mutation semantics: `parent + ms * (r1 - r2)`, where `r1` and `r2`
/// are sigmoid-transformed random-tree semantics (matching Python `standard_geometric_mutation`).
///
/// # Panics
///
/// Panics if `parent`, `r1_logistic`, and `r2_logistic` do not have identical lengths.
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
            .map(|(&p, &r)| p + ms * (1.0 - 2.0 / (1.0 + r.abs()))),
    );
}

/// Standard one-tree geometric mutation semantics: `parent + ms * (1 - 2 / (1 + |r1|))`
/// using raw `r1` semantics (matching Python `standard_one_tree_geometric_mutation`).
///
/// # Panics
///
/// Panics if `parent` and `r1` do not have identical lengths.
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
            .map(|((&p, &r1), &r2)| p * (1.0 + ms * (r1 - r2))),
    );
}

/// Product two-tree geometric mutation semantics: `parent * (1 + ms * (r1 - r2))`, where `r1`
/// and `r2` are sigmoid-transformed semantics (matching Python `product_two_trees_geometric_mutation`).
///
/// # Panics
///
/// Panics if `parent`, `r1_logistic`, and `r2_logistic` do not have identical lengths.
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
            .map(|(&p, &r)| p * (1.0 + ms * (1.0 - 2.0 / (1.0 + r.abs())))),
    );
}

/// Product one-tree geometric mutation semantics: `parent * (1 + ms * (1 - 2 / (1 + |r1|)))`
/// using raw `r1` semantics (matching Python `product_one_trees_geometric_mutation`).
///
/// # Panics
///
/// Panics if `parent` and `r1` do not have identical lengths.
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

pub(super) fn apply_one_tree_mutation(parent: &[f64], r1: &[f64], ms: f64, product: bool) -> Vec<f64> {
    let mut out = Vec::with_capacity(parent.len());
    apply_one_tree_mutation_into(parent, r1, ms, product, &mut out);
    out
}

/// Computes symbolic `(nodes, depth)` for geometric crossover offspring, matching Python
/// `nested_nodes_calculator` and `nested_depth_calculator`.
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
        .saturating_add(5);
    let depth = p1_depth
        .saturating_add(2)
        .max(p2_depth.saturating_add(2))
        .max(r_depth.saturating_add(3));
    (nodes, depth)
}

/// Computes symbolic `(nodes, depth)` for two-tree geometric mutation offspring.
pub(super) fn two_tree_mutation_size(
    parent_nodes: usize,
    parent_depth: usize,
    r1_nodes: usize,
    r1_depth: usize,
    r2_nodes: usize,
    r2_depth: usize,
) -> (usize, usize) {
    let nodes = parent_nodes
        .saturating_add(r1_nodes)
        .saturating_add(r2_nodes);
    let depth = parent_depth.max(r1_depth).max(r2_depth);
    (nodes, depth)
}

/// Computes symbolic `(nodes, depth)` for one-tree geometric mutation offspring.
pub(super) fn one_tree_mutation_size(
    parent_nodes: usize,
    parent_depth: usize,
    r1_nodes: usize,
    r1_depth: usize,
) -> (usize, usize) {
    (parent_nodes.saturating_add(r1_nodes), parent_depth.max(r1_depth))
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn size_calculators_match_expected_and_saturate() {
        assert_eq!(crossover_size(3, 2, 5, 4, 7, 3), (3 + 5 + 14 + 5, 6));
        assert_eq!(crossover_size(3, 2, 5, 2, 7, 5), (27, 8));
        assert_eq!(
            crossover_size(usize::MAX, usize::MAX, 1, 1, 1, 1),
            (usize::MAX, usize::MAX)
        );
        assert_eq!(two_tree_mutation_size(10, 3, 4, 5, 2, 4), (16, 5));
        assert_eq!(one_tree_mutation_size(10, 3, 4, 5), (14, 5));
    }
}
