use super::init::{create_grow_random_tree, random_leaf};
use super::{ExprNode, TreeSpec};
use crate::types::FunctionOp;
use rand::Rng;

/// Subtree crossover between two GP trees.
///
/// If either tree is a leaf, both trees are returned unchanged. Otherwise, one non-root
/// subtree is selected uniformly by preorder index from each tree and swapped at those exact
/// positions (intentionally fixing Python `random_subtree`'s right-subtree bias and
/// `substitute_subtree`'s duplicate-subtree aliasing).
pub fn crossover_trees<R: Rng>(
    t1: &ExprNode,
    t2: &ExprNode,
    rng: &mut R,
) -> (ExprNode, ExprNode) {
    if !t1.is_compound() || !t2.is_compound() {
        return (t1.clone(), t2.clone());
    }
    let idx1 = rng.gen_range(1..t1.node_count());
    let idx2 = rng.gen_range(1..t2.node_count());
    let sub1 = t1
        .subtree_at(idx1)
        .expect("non-root index within t1 bounds")
        .clone();
    let sub2 = t2
        .subtree_at(idx2)
        .expect("non-root index within t2 bounds")
        .clone();
    (
        t1.replace_subtree_at(idx1, sub2),
        t2.replace_subtree_at(idx2, sub1),
    )
}

/// Subtree mutation replacing one random non-root subtree with a grow tree.
///
/// If `tree` is a leaf, it is returned unchanged.
///
/// # Panics
///
/// Panics if `tree` is compound and `spec.n_features == 0` with empty `spec.constants`.
pub fn mutate_tree_subtree<R: Rng>(
    tree: &ExprNode,
    max_subtree_depth: usize,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> ExprNode {
    if !tree.is_compound() {
        return tree.clone();
    }
    let idx = rng.gen_range(1..tree.node_count());
    let new_subtree = create_grow_random_tree(max_subtree_depth, spec, true, rng);
    tree.replace_subtree_at(idx, new_subtree)
}

/// Recursive arity-preserving node mutation matching Python `GP/operators/mutators.py`.
///
/// When `max_depth <= 1` or `tree` is a leaf, returns a random terminal or constant. For a
/// binary node, picks uniformly among `{0, 1, 2}`:
/// - `0`: replaces the operator with a different same-arity operator (when available) and
///   recursively mutates both `left` and `right` with `max_depth - 1`.
/// - `1`: preserves the operator and `right`, recursively mutating `left` with `max_depth - 1`.
/// - `2`: preserves the operator and `left`, recursively mutating `right` with `max_depth - 1`.
///
/// # Panics
///
/// Panics if a leaf must be sampled and `spec.n_features == 0` with empty `spec.constants`.
pub fn mutate_tree_node<R: Rng>(
    tree: &ExprNode,
    max_depth: usize,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> ExprNode {
    let ExprNode::Binary { op, left, right } = tree else {
        return random_leaf(spec, rng);
    };
    if max_depth <= 1 {
        return random_leaf(spec, rng);
    }

    let next_depth = max_depth - 1;
    match rng.gen_range(0..3) {
        0 => ExprNode::Binary {
            op: mutate_op(*op, spec, rng),
            left: Box::new(mutate_tree_node(left, next_depth, spec, rng)),
            right: Box::new(mutate_tree_node(right, next_depth, spec, rng)),
        },
        1 => ExprNode::Binary {
            op: *op,
            left: Box::new(mutate_tree_node(left, next_depth, spec, rng)),
            right: right.clone(),
        },
        _ => ExprNode::Binary {
            op: *op,
            left: left.clone(),
            right: Box::new(mutate_tree_node(right, next_depth, spec, rng)),
        },
    }
}

/// Prunes all branches deeper than `target_depth` by replacing nodes at the cutoff with leaves.
///
/// # Panics
///
/// Panics if pruning replaces a binary node with a leaf while `spec.n_features == 0` and
/// `spec.constants` is empty.
pub fn prune_tree<R: Rng>(
    tree: &ExprNode,
    target_depth: usize,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> ExprNode {
    match tree {
        ExprNode::Terminal(_) | ExprNode::Constant(_) => tree.clone(),
        ExprNode::Binary { op, left, right } => {
            if target_depth <= 1 {
                random_leaf(spec, rng)
            } else {
                ExprNode::Binary {
                    op: *op,
                    left: Box::new(prune_tree(left, target_depth - 1, spec, rng)),
                    right: Box::new(prune_tree(right, target_depth - 1, spec, rng)),
                }
            }
        }
    }
}

impl ExprNode {
    fn subtree_at(&self, index: usize) -> Option<&Self> {
        let mut remaining = index;
        self.subtree_at_preorder(&mut remaining)
    }

    fn subtree_at_preorder(&self, remaining: &mut usize) -> Option<&Self> {
        if *remaining == 0 {
            return Some(self);
        }
        *remaining -= 1;
        match self {
            Self::Terminal(_) | Self::Constant(_) => None,
            Self::Binary { left, right, .. } => left
                .subtree_at_preorder(remaining)
                .or_else(|| right.subtree_at_preorder(remaining)),
        }
    }

    fn replace_subtree_at(&self, index: usize, replacement: Self) -> Self {
        let mut remaining = index;
        let mut replacement = Some(replacement);
        self.replace_subtree_preorder(&mut remaining, &mut replacement)
    }

    fn replace_subtree_preorder(
        &self,
        remaining: &mut usize,
        replacement: &mut Option<Self>,
    ) -> Self {
        if *remaining == 0 {
            if let Some(new_node) = replacement.take() {
                return new_node;
            }
            return self.clone();
        }
        *remaining -= 1;
        match self {
            Self::Terminal(_) | Self::Constant(_) => self.clone(),
            Self::Binary { op, left, right } => {
                let new_left = left.replace_subtree_preorder(remaining, replacement);
                let new_right = if replacement.is_some() {
                    Box::new(right.replace_subtree_preorder(remaining, replacement))
                } else {
                    right.clone()
                };
                Self::Binary {
                    op: *op,
                    left: Box::new(new_left),
                    right: new_right,
                }
            }
        }
    }
}

fn mutate_op<R: Rng>(current: FunctionOp, spec: &TreeSpec<'_>, rng: &mut R) -> FunctionOp {
    let count = spec
        .functions
        .iter()
        .filter(|&&f| f.arity() == current.arity() && f != current)
        .count();
    if count == 0 {
        current
    } else {
        let pick = rng.gen_range(0..count);
        spec.functions
            .iter()
            .copied()
            .filter(|&f| f.arity() == current.arity() && f != current)
            .nth(pick)
            .expect("pick within candidate count")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::init::create_full_random_tree;
    use crate::tree::test_helpers::{bin, default_spec};
    use crate::types::default_constants;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn crossover_preserves_total_nodes_and_avoids_aliasing() {
        let mut rng = ChaCha8Rng::seed_from_u64(123);

        // Leaf short-circuit.
        let leaf = ExprNode::Terminal(0);
        let compound = bin(FunctionOp::Add, ExprNode::Terminal(1), ExprNode::Terminal(2));
        assert_eq!(
            crossover_trees(&leaf, &compound, &mut rng),
            (leaf.clone(), compound.clone())
        );

        // Duplicate subtrees must not alias during swap.
        let dup1 = bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Terminal(0));
        let dup2 = bin(
            FunctionOp::Multiply,
            bin(FunctionOp::Subtract, ExprNode::Terminal(1), ExprNode::Constant(3.0)),
            ExprNode::Terminal(2),
        );
        let total = dup1.node_count() + dup2.node_count();
        for _ in 0..50 {
            let (c1, c2) = crossover_trees(&dup1, &dup2, &mut rng);
            assert!(c1.is_compound());
            assert!(c2.is_compound());
            assert_eq!(c1.node_count() + c2.node_count(), total);
            // Exactly one of the two duplicate `x0` children in `dup1` was replaced.
            if let ExprNode::Binary { left, right, .. } = &c1 {
                assert!(
                    **left == ExprNode::Terminal(0) || **right == ExprNode::Terminal(0),
                    "only one duplicate child should be swapped"
                );
            }
        }
    }

    #[test]
    fn subtree_and_node_mutation() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.3);
        let mut rng = ChaCha8Rng::seed_from_u64(99);

        // Leaf is unchanged by subtree mutation.
        let leaf = ExprNode::Constant(4.0);
        assert_eq!(mutate_tree_subtree(&leaf, 3, &spec, &mut rng), leaf);

        let base = create_full_random_tree(3, &spec, &mut rng);
        let mut changed_subtree = false;
        for _ in 0..20 {
            let mutated = mutate_tree_subtree(&base, 3, &spec, &mut rng);
            assert!(mutated.is_compound());
            assert!(mutated.depth() <= base.depth() + 2);
            if mutated != base {
                changed_subtree = true;
            }
        }
        assert!(changed_subtree);

        // Node mutation with max_depth >= base.depth() preserves shape and mutates nodes
        // (including root op + children simultaneously when branch 0 triggers).
        let mut saw_root_op_change = false;
        for _ in 0..40 {
            let mutated = mutate_tree_node(&base, 5, &spec, &mut rng);
            assert_eq!(mutated.depth(), base.depth());
            assert_eq!(mutated.node_count(), base.node_count());
            if let (
                ExprNode::Binary { op: op0, .. },
                ExprNode::Binary { op: op1, .. },
            ) = (&base, &mutated)
            {
                if op0 != op1 {
                    saw_root_op_change = true;
                }
            }
        }
        assert!(saw_root_op_change);

        // max_depth <= 1 replaces any tree with a leaf (matching Python mutators.py:108).
        assert!(!mutate_tree_node(&base, 1, &spec, &mut rng).is_compound());
        assert!(!mutate_tree_node(&base, 0, &spec, &mut rng).is_compound());

        // Tighter max_depth truncates mutated subtrees to leaves when cutoff is reached.
        let mut saw_truncation = false;
        for _ in 0..30 {
            let mutated = mutate_tree_node(&base, 2, &spec, &mut rng);
            assert!(mutated.node_count() < base.node_count());
            if mutated.depth() == 2 {
                saw_truncation = true;
            }
        }
        assert!(saw_truncation);

        // Node mutation on a leaf returns a leaf.
        let mutated_leaf = mutate_tree_node(&leaf, 4, &spec, &mut rng);
        assert_eq!(mutated_leaf.depth(), 1);
        assert!(!mutated_leaf.is_compound());

        // Single-function spec leaves op unchanged when branch 0 runs.
        let single_fn = [FunctionOp::Add];
        let single_spec = default_spec(&single_fn, &consts, 0.0);
        let small = bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Terminal(1));
        for _ in 0..20 {
            let mutated = mutate_tree_node(&small, 3, &single_spec, &mut rng);
            assert_eq!(mutated.depth(), 2);
            assert_eq!(mutated.node_count(), 3);
            assert!(matches!(
                mutated,
                ExprNode::Binary {
                    op: FunctionOp::Add,
                    ..
                }
            ));
        }
    }

    #[test]
    fn prune_tree_enforces_target_depth_and_preserves_shallow_trees() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.3);
        let mut rng = ChaCha8Rng::seed_from_u64(55);

        let deep = create_full_random_tree(5, &spec, &mut rng);
        assert_eq!(deep.depth(), 5);

        let pruned3 = prune_tree(&deep, 3, &spec, &mut rng);
        assert_eq!(pruned3.depth(), 3);
        assert_eq!(pruned3.node_count(), 7);

        let pruned1 = prune_tree(&deep, 1, &spec, &mut rng);
        assert_eq!(pruned1.depth(), 1);
        assert!(!pruned1.is_compound());

        let pruned0 = prune_tree(&deep, 0, &spec, &mut rng);
        assert_eq!(pruned0.depth(), 1);
        assert!(!pruned0.is_compound());

        // Shallow trees (including constants at target_depth) are unchanged.
        let shallow = bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Constant(2.0));
        assert_eq!(prune_tree(&shallow, 2, &spec, &mut rng), shallow);
        assert_eq!(prune_tree(&shallow, 5, &spec, &mut rng), shallow);
    }

    fn reference_subtree_at(node: &ExprNode, index: usize) -> Option<&ExprNode> {
        if index == 0 {
            return Some(node);
        }
        match node {
            ExprNode::Terminal(_) | ExprNode::Constant(_) => None,
            ExprNode::Binary { left, right, .. } => {
                let left_count = left.node_count();
                if index <= left_count {
                    reference_subtree_at(left, index - 1)
                } else {
                    reference_subtree_at(right, index - 1 - left_count)
                }
            }
        }
    }

    fn reference_replace_subtree_at(
        node: &ExprNode,
        index: usize,
        replacement: ExprNode,
    ) -> ExprNode {
        if index == 0 {
            return replacement;
        }
        match node {
            ExprNode::Terminal(_) | ExprNode::Constant(_) => node.clone(),
            ExprNode::Binary { op, left, right } => {
                let left_count = left.node_count();
                if index <= left_count {
                    ExprNode::Binary {
                        op: *op,
                        left: Box::new(reference_replace_subtree_at(left, index - 1, replacement)),
                        right: right.clone(),
                    }
                } else {
                    ExprNode::Binary {
                        op: *op,
                        left: left.clone(),
                        right: Box::new(reference_replace_subtree_at(
                            right,
                            index - 1 - left_count,
                            replacement,
                        )),
                    }
                }
            }
        }
    }

    #[test]
    fn preorder_subtree_at_and_replace_match_reference() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.3);
        let mut rng = ChaCha8Rng::seed_from_u64(777);

        // Build balanced, left-skewed, right-skewed, and random trees.
        let balanced = create_full_random_tree(4, &spec, &mut rng);
        let mut left_skewed = ExprNode::Terminal(0);
        let mut right_skewed = ExprNode::Terminal(1);
        for i in 0..8 {
            left_skewed = bin(FunctionOp::Subtract, left_skewed, ExprNode::Constant(i as f64));
            right_skewed = bin(FunctionOp::Divide, ExprNode::Constant(i as f64), right_skewed);
        }
        let grow = create_grow_random_tree(5, &spec, true, &mut rng);
        let leaf = ExprNode::Constant(42.0);
        let replacement = bin(FunctionOp::Multiply, ExprNode::Terminal(3), ExprNode::Constant(-7.0));

        for tree in [&leaf, &balanced, &left_skewed, &right_skewed, &grow] {
            let n = tree.node_count();
            for idx in 0..=(n + 2) {
                assert_eq!(
                    tree.subtree_at(idx),
                    reference_subtree_at(tree, idx),
                    "subtree_at mismatch at idx={idx}"
                );
                assert_eq!(
                    tree.replace_subtree_at(idx, replacement.clone()),
                    reference_replace_subtree_at(tree, idx, replacement.clone()),
                    "replace_subtree_at mismatch at idx={idx}"
                );
            }
        }

        // Verify zero-alloc mutate_op always picks a different operator when available.
        for &op in &funcs {
            let mut seen = [false; 4];
            for _ in 0..64 {
                let next = mutate_op(op, &spec, &mut rng);
                assert_ne!(next, op);
                seen[next as usize] = true;
            }
            assert_eq!(seen.iter().filter(|&&b| b).count(), 3);
        }
        let single_spec = default_spec(&[FunctionOp::Divide], &consts, 0.0);
        assert_eq!(
            mutate_op(FunctionOp::Divide, &single_spec, &mut rng),
            FunctionOp::Divide
        );
    }
}
