use super::ExprNode;
use crate::types::{FunctionOp, InitializerKind};
use rand::Rng;

/// Grammar specification for generating and mutating expression trees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeSpec<'a> {
    /// Allowed binary function operators for internal nodes.
    pub functions: &'a [FunctionOp],
    /// Number of available input features (`x0..x{n_features - 1}`).
    pub n_features: usize,
    /// Pool of numeric constants sampled for constant leaves.
    pub constants: &'a [f64],
    /// Probability of sampling a constant rather than a feature when emitting a leaf.
    pub prob_const: f64,
}

/// Generates a random tree using the Grow method up to `depth`.
///
/// Mirrors Python `create_grow_random_tree`: when `first_call` is `true`, the root is forced
/// to be a function node (falling back to a leaf if `spec.functions` is empty); on recursive
/// calls, a leaf is chosen whenever `depth <= 1` or with probability `p_terminal`.
///
/// # Panics
///
/// Panics if `spec.n_features == 0` and `spec.constants` is empty.
#[must_use]
pub fn create_grow_random_tree<R: Rng>(
    depth: usize,
    spec: &TreeSpec<'_>,
    first_call: bool,
    rng: &mut R,
) -> ExprNode {
    if spec.functions.is_empty() {
        return random_leaf(spec, rng);
    }

    let n_leaf_symbols = if spec.prob_const > 0.0 {
        spec.n_features.saturating_add(spec.constants.len())
    } else {
        spec.n_features
    };
    let total_symbols = n_leaf_symbols.saturating_add(spec.functions.len());
    let p_terminal = n_leaf_symbols as f64 / total_symbols as f64;
    create_grow_random_tree_inner(depth, spec, first_call, p_terminal, rng)
}

fn create_grow_random_tree_inner<R: Rng>(
    depth: usize,
    spec: &TreeSpec<'_>,
    first_call: bool,
    p_terminal: f64,
    rng: &mut R,
) -> ExprNode {
    if !first_call && (depth <= 1 || rng.gen::<f64>() < p_terminal) {
        random_leaf(spec, rng)
    } else {
        let op = spec.functions[rng.gen_range(0..spec.functions.len())];
        let next_depth = depth.saturating_sub(1);
        ExprNode::Binary {
            op,
            left: Box::new(create_grow_random_tree_inner(
                next_depth,
                spec,
                false,
                p_terminal,
                rng,
            )),
            right: Box::new(create_grow_random_tree_inner(
                next_depth,
                spec,
                false,
                p_terminal,
                rng,
            )),
        }
    }
}

/// Generates a full random tree of exact `depth` (matching Python `create_full_random_tree`).
///
/// Falls back to a leaf when `depth <= 1` or `spec.functions` is empty.
///
/// # Panics
///
/// Panics if `spec.n_features == 0` and `spec.constants` is empty.
#[must_use]
pub fn create_full_random_tree<R: Rng>(
    depth: usize,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> ExprNode {
    if depth <= 1 || spec.functions.is_empty() {
        random_leaf(spec, rng)
    } else {
        let op = spec.functions[rng.gen_range(0..spec.functions.len())];
        ExprNode::Binary {
            op,
            left: Box::new(create_full_random_tree(depth - 1, spec, rng)),
            right: Box::new(create_full_random_tree(depth - 1, spec, rng)),
        }
    }
}

/// Initializes a population of `pop_size` trees using `Grow`, `Full`, or Ramped Half-and-Half.
///
/// For `InitializerKind::Full`, this produces exactly `pop_size` trees, fixing the upstream
/// Python `initializers.full` off-by-one bug (`range(2, init_pop_size + 1)` returning
/// `pop_size - 1` trees).
///
/// # Panics
///
/// Panics if `pop_size > 0` and `spec.n_features == 0` with empty `spec.constants`.
#[must_use]
pub fn initialize_trees<R: Rng>(
    kind: InitializerKind,
    pop_size: usize,
    init_depth: usize,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> Vec<ExprNode> {
    match kind {
        InitializerKind::Grow => (0..pop_size)
            .map(|_| create_grow_random_tree(init_depth, spec, true, rng))
            .collect(),
        InitializerKind::Full => (0..pop_size)
            .map(|_| create_full_random_tree(init_depth, spec, rng))
            .collect(),
        InitializerKind::Rhh => initialize_rhh_trees(pop_size, init_depth, spec, rng),
    }
}

fn initialize_rhh_trees<R: Rng>(
    pop_size: usize,
    init_depth: usize,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> Vec<ExprNode> {
    let mut population = Vec::with_capacity(pop_size);
    if init_depth >= 2 {
        let n_bins = init_depth - 1;
        let half_per_bin = n_bins
            .checked_mul(2)
            .map_or(0, |denom| pop_size / denom);
        if half_per_bin > 0 {
            for curr_depth in 2..=init_depth {
                for _ in 0..half_per_bin {
                    population.push(create_full_random_tree(curr_depth, spec, rng));
                }
                for _ in 0..half_per_bin {
                    population.push(create_grow_random_tree(curr_depth, spec, true, rng));
                }
            }
        }
    }
    while population.len() < pop_size {
        population.push(create_grow_random_tree(init_depth, spec, true, rng));
    }
    population
}

pub(super) fn random_leaf<R: Rng>(spec: &TreeSpec<'_>, rng: &mut R) -> ExprNode {
    let use_const = !spec.constants.is_empty()
        && (spec.n_features == 0 || rng.gen::<f64>() < spec.prob_const);
    if use_const {
        ExprNode::Constant(spec.constants[rng.gen_range(0..spec.constants.len())])
    } else {
        assert!(
            spec.n_features > 0,
            "TreeSpec must provide at least one feature or constant"
        );
        ExprNode::Terminal(rng.gen_range(0..spec.n_features))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::test_helpers::default_spec;
    use crate::types::default_constants;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn grow_and_full_tree_properties() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.3);
        let spec_copy: TreeSpec<'_> = spec;
        assert_eq!(spec, spec_copy);
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        for depth in 2..=5 {
            let full = create_full_random_tree(depth, &spec, &mut rng);
            assert_eq!(full.depth(), depth);
            assert_eq!(full.node_count(), (1usize << depth) - 1);

            for _ in 0..20 {
                let grow = create_grow_random_tree(depth, &spec, true, &mut rng);
                assert!(grow.is_compound());
                assert!((2..=depth).contains(&grow.depth()));
            }
        }

        // Depth 1 edge cases.
        let full_leaf = create_full_random_tree(1, &spec, &mut rng);
        assert_eq!(full_leaf.depth(), 1);
        let grow_non_first = create_grow_random_tree(1, &spec, false, &mut rng);
        assert_eq!(grow_non_first.depth(), 1);
        // first_call=true with depth=1 mirrors Python (forces binary root with leaf children).
        let grow_first = create_grow_random_tree(1, &spec, true, &mut rng);
        assert_eq!(grow_first.depth(), 2);

        // prob_const = 0.0 never emits constants.
        let no_const_spec = default_spec(&funcs, &consts, 0.0);
        for _ in 0..30 {
            let t = create_full_random_tree(4, &no_const_spec, &mut rng);
            assert!(!t.format_tuple().contains("constant_"));
        }
    }

    #[test]
    fn initialize_trees_counts_and_depths() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.25);
        let mut rng = ChaCha8Rng::seed_from_u64(7);

        let grow_pop = initialize_trees(InitializerKind::Grow, 25, 5, &spec, &mut rng);
        assert_eq!(grow_pop.len(), 25);
        assert!(grow_pop.iter().all(|t| (2..=5).contains(&t.depth())));

        // Full fixes Python's off-by-one bug and returns exact pop_size.
        let full_pop = initialize_trees(InitializerKind::Full, 25, 4, &spec, &mut rng);
        assert_eq!(full_pop.len(), 25);
        assert!(full_pop
            .iter()
            .all(|t| t.depth() == 4 && t.node_count() == 15));

        // RHH covers 2..=init_depth and handles remainder + init_depth <= 1 cleanly.
        let rhh_pop = initialize_trees(InitializerKind::Rhh, 33, 6, &spec, &mut rng);
        assert_eq!(rhh_pop.len(), 33);
        assert!(rhh_pop.iter().all(|t| (2..=6).contains(&t.depth())));
        assert!(rhh_pop.iter().any(|t| t.depth() == 2));
        assert!(rhh_pop.iter().any(|t| t.depth() == 6));

        let rhh_small_depth = initialize_trees(InitializerKind::Rhh, 5, 1, &spec, &mut rng);
        assert_eq!(rhh_small_depth.len(), 5);
        assert!(initialize_trees(InitializerKind::Rhh, 0, 4, &spec, &mut rng).is_empty());
        assert_eq!(
            initialize_trees(InitializerKind::Full, 4, 0, &spec, &mut rng).len(),
            4
        );

        // Extreme init_depth where `2 * (init_depth - 1)` overflows usize must not panic.
        let extreme_depth = (1usize << (usize::BITS - 1)) + 1;
        let high_leaf_funcs = [FunctionOp::Add];
        let high_leaf_spec = TreeSpec {
            functions: &high_leaf_funcs,
            n_features: 32,
            constants: &consts,
            prob_const: 0.2,
        };
        assert!(initialize_trees(
            InitializerKind::Rhh,
            0,
            extreme_depth,
            &high_leaf_spec,
            &mut rng
        )
        .is_empty());
        let extreme_pop = initialize_trees(
            InitializerKind::Rhh,
            3,
            extreme_depth,
            &high_leaf_spec,
            &mut rng,
        );
        assert_eq!(extreme_pop.len(), 3);
    }
}
