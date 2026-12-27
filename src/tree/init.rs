use super::ExprNode;
use crate::types::{FunctionOp, InitializerKind, Result, SlimError};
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

/// Optional controls for balanced `Grow` branching and continuous Ephemeral Random Constants (ERCs).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TreeGrowOptions {
    /// Override for the recursive terminal-selection probability in `Grow` trees.
    ///
    /// When `None`, preserves the legacy symbol-proportion probability
    /// `n_leaf_symbols / (n_leaf_symbols + functions.len())`. When `Some(p)`, requires
    /// `p.is_finite() && p > 0.0 && p < 1.0`.
    pub grow_terminal_prob: Option<f64>,
    /// Optional `[lo, hi)` range for sampling continuous Ephemeral Random Constants (ERCs).
    ///
    /// When `Some((lo, hi))`, constant leaves are sampled uniformly in `[lo, hi)` via
    /// [`crate::utils::sample_uniform`] instead of drawing from `TreeSpec::constants`.
    /// Requires `lo.is_finite() && hi.is_finite() && lo <= hi`.
    pub erc_range: Option<(f64, f64)>,
}

impl TreeGrowOptions {
    /// Validates `grow_terminal_prob` and `erc_range` bounds.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `grow_terminal_prob` is outside `(0.0, 1.0)` or
    /// non-finite, or if `erc_range` has non-finite endpoints or `lo > hi`.
    pub fn validate(&self) -> Result<()> {
        if let Some(p) = self.grow_terminal_prob {
            if !p.is_finite() || p <= 0.0 || p >= 1.0 {
                return Err(SlimError::InvalidConfig(format!(
                    "grow_terminal_prob must be finite and strictly between 0 and 1, got {p}"
                )));
            }
        }
        if let Some((lo, hi)) = self.erc_range {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(SlimError::InvalidConfig(format!(
                    "erc_range must have finite bounds with lo <= hi, got ({lo}, {hi})"
                )));
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn assert_valid(&self) {
        if let Err(err) = self.validate() {
            panic!("{err}");
        }
    }
}

/// Generates a random tree using the Grow method up to `depth`.
///
/// When `first_call` is `true`, the root is forced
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
    create_grow_random_tree_with_options(depth, spec, first_call, TreeGrowOptions::default(), rng)
}

/// Generates a random tree using the Grow method up to `depth` with explicit [`TreeGrowOptions`].
///
/// # Panics
///
/// Panics if `opts` is invalid, or if `spec.n_features == 0` with empty `spec.constants` and
/// `opts.erc_range.is_none()`.
#[must_use]
pub fn create_grow_random_tree_with_options<R: Rng>(
    depth: usize,
    spec: &TreeSpec<'_>,
    first_call: bool,
    opts: TreeGrowOptions,
    rng: &mut R,
) -> ExprNode {
    opts.assert_valid();
    create_grow_random_tree_with_options_unchecked(depth, spec, first_call, opts, rng)
}

fn create_grow_random_tree_with_options_unchecked<R: Rng>(
    depth: usize,
    spec: &TreeSpec<'_>,
    first_call: bool,
    opts: TreeGrowOptions,
    rng: &mut R,
) -> ExprNode {
    if spec.functions.is_empty() {
        return random_leaf_with_options(spec, opts, rng);
    }

    let p_terminal = match opts.grow_terminal_prob {
        Some(p) => p,
        None => {
            let n_const_symbols = if opts.erc_range.is_some() {
                1
            } else {
                spec.constants.len()
            };
            let n_leaf_symbols = if spec.n_features == 0 {
                n_const_symbols
            } else if spec.prob_const > 0.0 {
                spec.n_features.saturating_add(n_const_symbols)
            } else {
                spec.n_features
            };
            let total_symbols = n_leaf_symbols.saturating_add(spec.functions.len());
            n_leaf_symbols as f64 / total_symbols as f64
        }
    };
    create_grow_random_tree_inner(depth, spec, first_call, p_terminal, opts, rng)
}

fn create_grow_random_tree_inner<R: Rng>(
    depth: usize,
    spec: &TreeSpec<'_>,
    first_call: bool,
    p_terminal: f64,
    opts: TreeGrowOptions,
    rng: &mut R,
) -> ExprNode {
    if !first_call && (depth <= 1 || rng.gen::<f64>() < p_terminal) {
        random_leaf_with_options(spec, opts, rng)
    } else {
        let op = spec.functions[rng.gen_range(0..spec.functions.len())];
        let next_depth = depth.saturating_sub(1);
        ExprNode::Binary {
            op,
            left: Box::new(create_grow_random_tree_inner(
                next_depth, spec, false, p_terminal, opts, rng,
            )),
            right: Box::new(create_grow_random_tree_inner(
                next_depth, spec, false, p_terminal, opts, rng,
            )),
        }
    }
}

/// Generates a full random tree of exact `depth`.
///
/// Falls back to a leaf when `depth <= 1` or `spec.functions` is empty.
///
/// # Panics
///
/// Panics if `spec.n_features == 0` and `spec.constants` is empty.
#[must_use]
pub fn create_full_random_tree<R: Rng>(depth: usize, spec: &TreeSpec<'_>, rng: &mut R) -> ExprNode {
    create_full_random_tree_with_options(depth, spec, TreeGrowOptions::default(), rng)
}

/// Generates a full random tree of exact `depth` with explicit [`TreeGrowOptions`].
///
/// # Panics
///
/// Panics if `opts` is invalid, or if `spec.n_features == 0` with empty `spec.constants` and
/// `opts.erc_range.is_none()`.
#[must_use]
pub fn create_full_random_tree_with_options<R: Rng>(
    depth: usize,
    spec: &TreeSpec<'_>,
    opts: TreeGrowOptions,
    rng: &mut R,
) -> ExprNode {
    opts.assert_valid();
    create_full_random_tree_inner(depth, spec, opts, rng)
}

fn create_full_random_tree_inner<R: Rng>(
    depth: usize,
    spec: &TreeSpec<'_>,
    opts: TreeGrowOptions,
    rng: &mut R,
) -> ExprNode {
    if depth <= 1 || spec.functions.is_empty() {
        random_leaf_with_options(spec, opts, rng)
    } else {
        let op = spec.functions[rng.gen_range(0..spec.functions.len())];
        ExprNode::Binary {
            op,
            left: Box::new(create_full_random_tree_inner(depth - 1, spec, opts, rng)),
            right: Box::new(create_full_random_tree_inner(depth - 1, spec, opts, rng)),
        }
    }
}

/// Initializes a population of `pop_size` trees using `Grow`, `Full`, or Ramped Half-and-Half.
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
    initialize_trees_with_options(
        kind,
        pop_size,
        init_depth,
        spec,
        TreeGrowOptions::default(),
        rng,
    )
}

/// Initializes a population of `pop_size` trees using `Grow`, `Full`, or Ramped Half-and-Half
/// with explicit [`TreeGrowOptions`].
///
/// # Panics
///
/// Panics if `opts` is invalid, or if `pop_size > 0` and `spec.n_features == 0` with empty
/// `spec.constants` and `opts.erc_range.is_none()`.
#[must_use]
pub fn initialize_trees_with_options<R: Rng>(
    kind: InitializerKind,
    pop_size: usize,
    init_depth: usize,
    spec: &TreeSpec<'_>,
    opts: TreeGrowOptions,
    rng: &mut R,
) -> Vec<ExprNode> {
    opts.assert_valid();
    match kind {
        InitializerKind::Grow => (0..pop_size)
            .map(|_| {
                create_grow_random_tree_with_options_unchecked(init_depth, spec, true, opts, rng)
            })
            .collect(),
        InitializerKind::Full => (0..pop_size)
            .map(|_| create_full_random_tree_inner(init_depth, spec, opts, rng))
            .collect(),
        InitializerKind::Rhh => {
            initialize_rhh_trees_with_options(pop_size, init_depth, spec, opts, rng)
        }
    }
}

fn initialize_rhh_trees_with_options<R: Rng>(
    pop_size: usize,
    init_depth: usize,
    spec: &TreeSpec<'_>,
    opts: TreeGrowOptions,
    rng: &mut R,
) -> Vec<ExprNode> {
    let mut population = Vec::with_capacity(pop_size);
    if init_depth >= 2 {
        let n_bins = init_depth - 1;
        let half_per_bin = n_bins.checked_mul(2).map_or(0, |denom| pop_size / denom);
        if half_per_bin > 0 {
            for curr_depth in 2..=init_depth {
                for _ in 0..half_per_bin {
                    population.push(create_full_random_tree_inner(curr_depth, spec, opts, rng));
                }
                for _ in 0..half_per_bin {
                    population.push(create_grow_random_tree_with_options_unchecked(
                        curr_depth, spec, true, opts, rng,
                    ));
                }
            }
        }
    }
    while population.len() < pop_size {
        population.push(create_grow_random_tree_with_options_unchecked(
            init_depth, spec, true, opts, rng,
        ));
    }
    population
}

pub(super) fn random_leaf<R: Rng>(spec: &TreeSpec<'_>, rng: &mut R) -> ExprNode {
    random_leaf_with_options(spec, TreeGrowOptions::default(), rng)
}

pub(super) fn random_leaf_with_options<R: Rng>(
    spec: &TreeSpec<'_>,
    opts: TreeGrowOptions,
    rng: &mut R,
) -> ExprNode {
    let has_const = !spec.constants.is_empty() || opts.erc_range.is_some();
    let use_const = has_const && (spec.n_features == 0 || rng.gen::<f64>() < spec.prob_const);
    if use_const {
        if let Some((lo, hi)) = opts.erc_range {
            ExprNode::Constant(crate::utils::sample_uniform(lo, hi, rng))
        } else {
            ExprNode::Constant(spec.constants[rng.gen_range(0..spec.constants.len())])
        }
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
        // The first call forces a binary root even at depth 1.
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

    fn collect_constants(node: &ExprNode, out: &mut Vec<f64>) {
        match node {
            ExprNode::Constant(c) => out.push(*c),
            ExprNode::Terminal(_) => {}
            ExprNode::Binary { left, right, .. } => {
                collect_constants(left, out);
                collect_constants(right, out);
            }
        }
    }

    #[test]
    fn default_options_match_legacy_tree_builders_bit_exact() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.3);
        let default_opts = TreeGrowOptions::default();
        assert_eq!(default_opts.grow_terminal_prob, None);
        assert_eq!(default_opts.erc_range, None);
        assert!(default_opts.validate().is_ok());

        for seed in [1u64, 42, 2026] {
            for depth in [2usize, 4, 6] {
                let mut r1 = ChaCha8Rng::seed_from_u64(seed);
                let mut r2 = ChaCha8Rng::seed_from_u64(seed);
                let g1 = create_grow_random_tree(depth, &spec, true, &mut r1);
                let g2 =
                    create_grow_random_tree_with_options(depth, &spec, true, default_opts, &mut r2);
                assert_eq!(g1, g2);

                let f1 = create_full_random_tree(depth, &spec, &mut r1);
                let f2 = create_full_random_tree_with_options(depth, &spec, default_opts, &mut r2);
                assert_eq!(f1, f2);
            }

            for kind in [
                InitializerKind::Grow,
                InitializerKind::Full,
                InitializerKind::Rhh,
            ] {
                let mut r1 = ChaCha8Rng::seed_from_u64(seed);
                let mut r2 = ChaCha8Rng::seed_from_u64(seed);
                let p1 = initialize_trees(kind, 18, 5, &spec, &mut r1);
                let p2 = initialize_trees_with_options(kind, 18, 5, &spec, default_opts, &mut r2);
                assert_eq!(p1, p2);
            }
        }
    }

    #[test]
    fn balanced_grow_terminal_prob_is_dimension_invariant_at_d626() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let depth = 6usize;
        let n_trees = 400usize;

        let spec_d626 = TreeSpec {
            functions: &funcs,
            n_features: 626,
            constants: &consts,
            prob_const: 0.2,
        };
        let spec_d2 = TreeSpec {
            functions: &funcs,
            n_features: 2,
            constants: &consts,
            prob_const: 0.2,
        };

        // Legacy Grow collapses on high-D datasets (p_terminal = 631 / 635 = 0.9937).
        let mut legacy_rng = ChaCha8Rng::seed_from_u64(101);
        let legacy_trees = initialize_trees(
            InitializerKind::Grow,
            n_trees,
            depth,
            &spec_d626,
            &mut legacy_rng,
        );
        let legacy_stumps = legacy_trees.iter().filter(|t| t.node_count() == 3).count();
        assert!(
            legacy_stumps as f64 / n_trees as f64 > 0.95,
            "expected legacy D=626 Grow to collapse to 3-node stumps, got {legacy_stumps}/{n_trees}"
        );

        // Balanced Grow (`grow_terminal_prob = Some(0.5)`) avoids stump collapse and matches D=2.
        let bal_opts = TreeGrowOptions {
            grow_terminal_prob: Some(0.5),
            erc_range: None,
        };
        let mut rng_626 = ChaCha8Rng::seed_from_u64(101);
        let mut rng_2 = ChaCha8Rng::seed_from_u64(101);
        let bal_626 = initialize_trees_with_options(
            InitializerKind::Grow,
            n_trees,
            depth,
            &spec_d626,
            bal_opts,
            &mut rng_626,
        );
        let bal_2 = initialize_trees_with_options(
            InitializerKind::Grow,
            n_trees,
            depth,
            &spec_d2,
            bal_opts,
            &mut rng_2,
        );

        let stats = |trees: &[ExprNode]| -> (f64, f64, usize) {
            let mean_depth =
                trees.iter().map(|t| t.depth() as f64).sum::<f64>() / trees.len() as f64;
            let mean_internal = trees
                .iter()
                .map(|t| ((t.node_count() - 1) / 2) as f64)
                .sum::<f64>()
                / trees.len() as f64;
            let non_stumps = trees.iter().filter(|t| t.node_count() > 3).count();
            (mean_depth, mean_internal, non_stumps)
        };

        let (d_626, int_626, non_stump_626) = stats(&bal_626);
        let (d_2, int_2, _) = stats(&bal_2);
        assert!(
            non_stump_626 as f64 / n_trees as f64 > 0.65,
            "expected majority non-stumps with balanced grow, got {non_stump_626}/{n_trees}"
        );
        assert!(
            d_626 > 3.0,
            "mean depth at D=626 should exceed 3.0, got {d_626}"
        );
        assert!(
            (d_626 - d_2).abs() < 0.25,
            "mean depth should be dimension-invariant: D=626 ({d_626}) vs D=2 ({d_2})"
        );
        assert!(
            (int_626 - int_2).abs() < 1.5,
            "mean internal nodes should be dimension-invariant: D=626 ({int_626}) vs D=2 ({int_2})"
        );
    }

    #[test]
    fn erc_sampling_supports_empty_constants_equal_bounds_and_validation() {
        let funcs = FunctionOp::default_set();
        let empty_consts: [f64; 0] = [];

        // Empty constants + ERC range samples continuous floats strictly within [lo, hi].
        let spec_empty = TreeSpec {
            functions: &funcs,
            n_features: 4,
            constants: &empty_consts,
            prob_const: 0.5,
        };
        let erc_opts = TreeGrowOptions {
            grow_terminal_prob: Some(0.5),
            erc_range: Some((-2.5, 3.5)),
        };
        let mut rng = ChaCha8Rng::seed_from_u64(31415);
        let mut seen_consts = Vec::new();
        for _ in 0..80 {
            let tree =
                create_grow_random_tree_with_options(5, &spec_empty, true, erc_opts, &mut rng);
            collect_constants(&tree, &mut seen_consts);
        }
        assert!(seen_consts.len() > 20);
        assert!(seen_consts
            .iter()
            .all(|&c| c.is_finite() && (-2.5..=3.5).contains(&c)));
        assert!(
            seen_consts.iter().any(|&c| c.fract() != 0.0),
            "expected continuous non-integer ERC values"
        );

        // Equal bounds (lo == hi) with n_features == 0 and empty constants.
        let const_only_spec = TreeSpec {
            functions: &funcs,
            n_features: 0,
            constants: &empty_consts,
            prob_const: 1.0,
        };
        let degenerate_opts = TreeGrowOptions {
            grow_terminal_prob: None,
            erc_range: Some((1.25, 1.25)),
        };
        let full =
            create_full_random_tree_with_options(3, &const_only_spec, degenerate_opts, &mut rng);
        let mut deg_consts = Vec::new();
        collect_constants(&full, &mut deg_consts);
        assert_eq!(deg_consts, vec![1.25; 4]);

        let grow_const_only = create_grow_random_tree_with_options(
            4,
            &const_only_spec,
            true,
            degenerate_opts,
            &mut rng,
        );
        deg_consts.clear();
        collect_constants(&grow_const_only, &mut deg_consts);
        assert!(!deg_consts.is_empty());
        assert!(deg_consts.iter().all(|&c| c == 1.25));

        // Validation rejects invalid grow_terminal_prob and erc_range.
        for bad_prob in [0.0, -0.1, 1.0, 1.1, f64::NAN, f64::INFINITY] {
            let opts = TreeGrowOptions {
                grow_terminal_prob: Some(bad_prob),
                erc_range: None,
            };
            assert!(matches!(opts.validate(), Err(SlimError::InvalidConfig(_))));
        }
        for bad_range in [
            (2.0, 1.0),
            (f64::NAN, 1.0),
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, 0.0),
        ] {
            let opts = TreeGrowOptions {
                grow_terminal_prob: None,
                erc_range: Some(bad_range),
            };
            assert!(matches!(opts.validate(), Err(SlimError::InvalidConfig(_))));
        }
    }

    #[test]
    #[should_panic(expected = "grow_terminal_prob")]
    fn direct_grow_with_invalid_prob_panics() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.2);
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let _ = create_grow_random_tree_with_options(
            3,
            &spec,
            true,
            TreeGrowOptions {
                grow_terminal_prob: Some(1.0),
                erc_range: None,
            },
            &mut rng,
        );
    }

    #[test]
    #[should_panic(expected = "erc_range")]
    fn direct_full_with_invalid_erc_panics() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.2);
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let _ = create_full_random_tree_with_options(
            3,
            &spec,
            TreeGrowOptions {
                grow_terminal_prob: None,
                erc_range: Some((5.0, -1.0)),
            },
            &mut rng,
        );
    }
}
