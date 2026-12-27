use super::init::{create_grow_random_tree_with_options, random_leaf, random_leaf_with_options};
use super::node::RECURSIVE_DEPTH_LIMIT;
use super::{ExprNode, TreeGrowOptions, TreeSpec};
use crate::types::FunctionOp;
use rand::Rng;

/// A child tree paired with its exact depth.
type TreeWithDepth = (ExprNode, usize);
type BoundedCrossoverResult = (
    Option<(Option<TreeWithDepth>, Option<TreeWithDepth>)>,
    usize,
);

/// Subtree crossover between two GP trees.
///
/// If either tree is a leaf, both trees are returned unchanged. Otherwise, one non-root
/// subtree is selected uniformly by preorder index from each tree and swapped at those exact
/// positions.
#[must_use]
pub fn crossover_trees<R: Rng>(t1: &ExprNode, t2: &ExprNode, rng: &mut R) -> (ExprNode, ExprNode) {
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
#[must_use]
pub fn mutate_tree_subtree<R: Rng>(
    tree: &ExprNode,
    max_subtree_depth: usize,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> ExprNode {
    mutate_tree_subtree_with_options(
        tree,
        max_subtree_depth,
        spec,
        TreeGrowOptions::default(),
        rng,
    )
}

/// Subtree mutation replacing one random non-root subtree with a grow tree configured by `opts`.
///
/// If `tree` is a leaf, it is returned unchanged.
///
/// # Panics
///
/// Panics if `opts` is invalid, or if `tree` is compound and `spec.n_features == 0` with empty
/// `spec.constants` and `opts.erc_range.is_none()`.
#[must_use]
pub fn mutate_tree_subtree_with_options<R: Rng>(
    tree: &ExprNode,
    max_subtree_depth: usize,
    spec: &TreeSpec<'_>,
    opts: TreeGrowOptions,
    rng: &mut R,
) -> ExprNode {
    opts.assert_valid();
    if !tree.is_compound() {
        return tree.clone();
    }
    let idx = rng.gen_range(1..tree.node_count());
    let new_subtree =
        create_grow_random_tree_with_options(max_subtree_depth, spec, true, opts, rng);
    tree.replace_subtree_at(idx, new_subtree)
}

/// Arity-preserving node mutation.
///
/// Executed iteratively so arbitrarily deep trees never overflow the call stack.
/// When `max_depth <= 1` or `tree` is a leaf, returns a random terminal or constant. For a
/// binary node, picks uniformly among `{0, 1, 2}`:
/// - `0`: replaces the operator with a different same-arity operator (when available) and
///   mutates both `left` and `right` with `max_depth - 1`.
/// - `1`: preserves the operator and `right`, mutating `left` with `max_depth - 1`.
/// - `2`: preserves the operator and `left`, mutating `right` with `max_depth - 1`.
///
/// # Panics
///
/// Panics if a leaf must be sampled and `spec.n_features == 0` with empty `spec.constants`.
#[must_use]
pub fn mutate_tree_node<R: Rng>(
    tree: &ExprNode,
    max_depth: usize,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> ExprNode {
    enum Frame<'a> {
        Visit(&'a ExprNode, usize),
        Clone(&'a ExprNode),
        Build(FunctionOp),
    }

    let mut frames = vec![Frame::Visit(tree, max_depth)];
    let mut values: Vec<ExprNode> = Vec::new();

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Clone(node) => values.push(node.clone()),
            Frame::Build(op) => ExprNode::push_built_binary(&mut values, op),
            Frame::Visit(node, depth_left) => {
                let ExprNode::Binary { op, left, right } = node else {
                    values.push(random_leaf(spec, rng));
                    continue;
                };
                if depth_left <= 1 {
                    values.push(random_leaf(spec, rng));
                    continue;
                }

                let next_depth = depth_left - 1;
                match rng.gen_range(0..3) {
                    0 => {
                        let new_op = mutate_op(*op, spec, rng);
                        frames.push(Frame::Build(new_op));
                        frames.push(Frame::Visit(right, next_depth));
                        frames.push(Frame::Visit(left, next_depth));
                    }
                    1 => {
                        frames.push(Frame::Build(*op));
                        frames.push(Frame::Clone(right));
                        frames.push(Frame::Visit(left, next_depth));
                    }
                    _ => {
                        frames.push(Frame::Build(*op));
                        frames.push(Frame::Visit(right, next_depth));
                        frames.push(Frame::Clone(left));
                    }
                }
            }
        }
    }

    values.pop().expect("mutated root node")
}

/// Prunes all branches deeper than `target_depth` by replacing nodes at the cutoff with leaves.
///
/// Executed iteratively so arbitrarily deep trees never overflow the call stack.
///
/// # Panics
///
/// Panics if pruning replaces a binary node with a leaf while `spec.n_features == 0` and
/// `spec.constants` is empty.
#[must_use]
pub fn prune_tree<R: Rng>(
    tree: &ExprNode,
    target_depth: usize,
    spec: &TreeSpec<'_>,
    rng: &mut R,
) -> ExprNode {
    enum Frame<'a> {
        Visit(&'a ExprNode, usize),
        Build(FunctionOp),
    }

    let mut frames = vec![Frame::Visit(tree, target_depth)];
    let mut values: Vec<ExprNode> = Vec::new();

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Build(op) => ExprNode::push_built_binary(&mut values, op),
            Frame::Visit(node, depth_left) => match node {
                ExprNode::Terminal(i) => values.push(ExprNode::Terminal(*i)),
                ExprNode::Constant(c) => values.push(ExprNode::Constant(*c)),
                ExprNode::Binary { op, left, right } => {
                    if depth_left <= 1 {
                        values.push(random_leaf(spec, rng));
                    } else {
                        let next_depth = depth_left - 1;
                        frames.push(Frame::Build(*op));
                        frames.push(Frame::Visit(right, next_depth));
                        frames.push(Frame::Visit(left, next_depth));
                    }
                }
            },
        }
    }

    values.pop().expect("pruned root node")
}

/// Returns the 1-based depth of the node at preorder `target_idx` in a single iterative
/// read-only traversal without cloning.
///
/// Returns `0` if `target_idx` is out of bounds.
#[must_use]
pub(crate) fn preorder_node_depth(tree: &ExprNode, target_idx: usize) -> usize {
    let mut remaining = target_idx;
    let mut cur = tree;
    let mut cur_depth = 1usize;
    let mut small = [(tree, 1usize); 32];
    let mut small_len = 0usize;
    let mut overflow: Vec<(&ExprNode, usize)> = Vec::new();

    loop {
        if remaining == 0 {
            return cur_depth;
        }
        remaining -= 1;
        if let ExprNode::Binary { left, right, .. } = cur {
            let next_depth = cur_depth + 1;
            if overflow.is_empty() && small_len < small.len() {
                small[small_len] = (right, next_depth);
                small_len += 1;
            } else {
                overflow.push((right, next_depth));
            }
            cur = left;
            cur_depth = next_depth;
            continue;
        }
        if let Some((next, d)) = overflow.pop() {
            cur = next;
            cur_depth = d;
        } else if small_len > 0 {
            small_len -= 1;
            (cur, cur_depth) = small[small_len];
        } else {
            return 0;
        }
    }
}

/// Computes the exact depth of `tree` if the subtree at preorder `target_idx` were replaced
/// by a subtree of depth `replacement_depth`, in a single iterative read-only pass.
#[must_use]
pub(crate) fn depth_if_replaced(
    tree: &ExprNode,
    target_idx: usize,
    replacement_depth: usize,
) -> usize {
    if target_idx == 0 {
        return replacement_depth;
    }

    let mut remaining = target_idx;
    let mut replaced = false;
    let mut max_depth = 0usize;
    let mut cur = tree;
    let mut cur_depth = 1usize;
    let mut small = [(tree, 1usize); 32];
    let mut small_len = 0usize;
    let mut overflow: Vec<(&ExprNode, usize)> = Vec::new();

    loop {
        if !replaced && remaining == 0 {
            replaced = true;
            let replaced_depth = (cur_depth - 1).saturating_add(replacement_depth);
            if replaced_depth > max_depth {
                max_depth = replaced_depth;
            }
        } else {
            if !replaced {
                remaining -= 1;
            }
            if cur_depth > max_depth {
                max_depth = cur_depth;
            }
            if let ExprNode::Binary { left, right, .. } = cur {
                let next_depth = cur_depth + 1;
                if overflow.is_empty() && small_len < small.len() {
                    small[small_len] = (right, next_depth);
                    small_len += 1;
                } else {
                    overflow.push((right, next_depth));
                }
                cur = left;
                cur_depth = next_depth;
                continue;
            }
        }

        if let Some((next, d)) = overflow.pop() {
            cur = next;
            cur_depth = d;
        } else if small_len > 0 {
            small_len -= 1;
            (cur, cur_depth) = small[small_len];
        } else {
            return max_depth;
        }
    }
}

/// Depth-bounded subtree crossover that checks exact resulting child depths before cloning.
///
/// Samples `(idx1, idx2)` identically to [`crossover_trees`] on each retry. Only clones `c1`
/// when `d1 <= max_depth`, and only clones `c2` when `d2 <= max_depth` and either `need_second`
/// is `true` or `c1` exceeded `max_depth`. Returns `None` if all `max_retries` fail.
///
/// If either parent is a leaf, no subtree swap is possible: it skips the retries and returns
/// clones of the parents that fit `max_depth` (`None` if neither fits or `max_retries == 0`).
///
/// `n1` and `n2` are the callers' cached node counts, passed in to skip a full tree walk.
#[cfg(test)]
#[must_use]
#[allow(clippy::too_many_arguments)] // `#[expect]` needs Rust 1.81; MSRV is 1.80.
pub(crate) fn crossover_trees_bounded<R: Rng>(
    p1: &ExprNode,
    n1: usize,
    p2: &ExprNode,
    n2: usize,
    max_depth: usize,
    need_second: bool,
    max_retries: usize,
    rng: &mut R,
) -> Option<(Option<TreeWithDepth>, Option<TreeWithDepth>)> {
    crossover_trees_bounded_counted(p1, n1, p2, n2, max_depth, need_second, max_retries, rng).0
}

/// Depth-bounded subtree crossover returning `(result, extra_retries)` where `extra_retries`
/// equals `attempts - 1` (`0` when `max_retries == 0`, either parent is a leaf, or the first
/// sampled pair satisfies `max_depth`).
#[must_use]
#[allow(clippy::too_many_arguments)] // `#[expect]` needs Rust 1.81; MSRV is 1.80.
pub(crate) fn crossover_trees_bounded_counted<R: Rng>(
    p1: &ExprNode,
    n1: usize,
    p2: &ExprNode,
    n2: usize,
    max_depth: usize,
    need_second: bool,
    max_retries: usize,
    rng: &mut R,
) -> BoundedCrossoverResult {
    debug_assert_eq!(n1, p1.node_count());
    debug_assert_eq!(n2, p2.node_count());

    if max_retries == 0 {
        return (None, 0);
    }

    if !p1.is_compound() || !p2.is_compound() {
        let d1 = p1.depth();
        let d2 = p2.depth();
        let ok1 = d1 <= max_depth;
        let ok2 = d2 <= max_depth;
        if ok1 || ok2 {
            let c1 = ok1.then(|| (p1.clone(), d1));
            let c2 = (ok2 && (need_second || !ok1)).then(|| (p2.clone(), d2));
            return (Some((c1, c2)), 0);
        }
        return (None, 0);
    }

    let mut attempts = 0usize;
    for _ in 0..max_retries {
        attempts += 1;
        let idx1 = rng.gen_range(1..n1);
        let idx2 = rng.gen_range(1..n2);
        let sub1 = p1
            .subtree_at(idx1)
            .expect("non-root index within p1 bounds");
        let sub2 = p2
            .subtree_at(idx2)
            .expect("non-root index within p2 bounds");
        let d1 = depth_if_replaced(p1, idx1, sub2.depth());
        let d2 = depth_if_replaced(p2, idx2, sub1.depth());
        let ok1 = d1 <= max_depth;
        let ok2 = d2 <= max_depth;
        if ok1 || ok2 {
            let c1 = ok1.then(|| (p1.replace_subtree_at(idx1, sub2.clone()), d1));
            let c2 = (ok2 && (need_second || !ok1))
                .then(|| (p2.replace_subtree_at(idx2, sub1.clone()), d2));
            return (Some((c1, c2)), attempts - 1);
        }
    }

    (None, attempts.saturating_sub(1))
}

/// Depth-bounded subtree mutation that budgets the replacement depth to the selected insertion
/// site, emitting a random leaf when `rem == 1` (preventing no-op retries at `max_depth == 2`)
/// and a grow tree of depth `init_depth.min(rem)` when `rem >= 2`.
#[cfg(test)]
#[must_use]
pub(crate) fn mutate_tree_subtree_bounded<R: Rng>(
    parent: &ExprNode,
    parent_nodes: usize,
    init_depth: usize,
    max_depth: usize,
    spec: &TreeSpec<'_>,
    max_retries: usize,
    rng: &mut R,
) -> Option<TreeWithDepth> {
    mutate_tree_subtree_bounded_counted(
        parent,
        parent_nodes,
        init_depth,
        max_depth,
        spec,
        max_retries,
        rng,
    )
    .0
}

/// Depth-bounded subtree mutation returning `(result, extra_retries)` where `extra_retries`
/// equals `attempts - 1` (`0` when `max_retries == 0` or the first attempt satisfies `max_depth`).
#[cfg(test)]
#[must_use]
pub(crate) fn mutate_tree_subtree_bounded_counted<R: Rng>(
    parent: &ExprNode,
    parent_nodes: usize,
    init_depth: usize,
    max_depth: usize,
    spec: &TreeSpec<'_>,
    max_retries: usize,
    rng: &mut R,
) -> (Option<TreeWithDepth>, usize) {
    mutate_tree_subtree_bounded_counted_with_options(
        parent,
        parent_nodes,
        init_depth,
        max_depth,
        spec,
        TreeGrowOptions::default(),
        max_retries,
        rng,
    )
}

/// Depth-bounded subtree mutation with [`TreeGrowOptions`], returning `(result, extra_retries)`
/// where `extra_retries` equals `attempts - 1` (`0` when `max_retries == 0` or the first attempt
/// satisfies `max_depth`).
///
/// # Panics
///
/// Panics if `opts` is invalid.
#[must_use]
#[allow(clippy::too_many_arguments)] // `#[expect]` needs Rust 1.81; MSRV is 1.80.
pub(crate) fn mutate_tree_subtree_bounded_counted_with_options<R: Rng>(
    parent: &ExprNode,
    parent_nodes: usize,
    init_depth: usize,
    max_depth: usize,
    spec: &TreeSpec<'_>,
    opts: TreeGrowOptions,
    max_retries: usize,
    rng: &mut R,
) -> (Option<TreeWithDepth>, usize) {
    debug_assert_eq!(parent_nodes, parent.node_count());
    opts.assert_valid();

    if max_retries == 0 {
        return (None, 0);
    }

    let mut attempts = 0usize;
    for _ in 0..max_retries {
        attempts += 1;
        let target_idx = if parent_nodes <= 1 {
            0
        } else {
            rng.gen_range(1..parent_nodes)
        };
        let node_depth = preorder_node_depth(parent, target_idx);
        let rem = if node_depth == 0 || node_depth > max_depth {
            0
        } else {
            (max_depth - node_depth).saturating_add(1)
        };
        if rem == 0 {
            continue;
        }
        let replacement = if rem == 1 {
            random_leaf_with_options(spec, opts, rng)
        } else {
            let max_depth_arg = init_depth.min(rem);
            create_grow_random_tree_with_options(max_depth_arg, spec, true, opts, rng)
        };
        let repl_depth = replacement.depth();
        let cand_depth = depth_if_replaced(parent, target_idx, repl_depth);
        if cand_depth <= max_depth {
            return (
                Some((
                    parent.replace_subtree_at(target_idx, replacement),
                    cand_depth,
                )),
                attempts - 1,
            );
        }
    }

    (None, attempts.saturating_sub(1))
}

impl ExprNode {
    fn subtree_at(&self, index: usize) -> Option<&Self> {
        let mut remaining = index;
        let mut cur = self;
        let mut small = [self; 32];
        let mut small_len = 0usize;
        let mut overflow: Vec<&ExprNode> = Vec::new();

        loop {
            if remaining == 0 {
                return Some(cur);
            }
            remaining -= 1;
            if let Self::Binary { left, right, .. } = cur {
                if overflow.is_empty() && small_len < small.len() {
                    small[small_len] = right;
                    small_len += 1;
                } else {
                    overflow.push(right);
                }
                cur = left;
                continue;
            }
            if let Some(next) = overflow.pop() {
                cur = next;
            } else if small_len > 0 {
                small_len -= 1;
                cur = small[small_len];
            } else {
                return None;
            }
        }
    }

    fn replace_subtree_at(&self, index: usize, replacement: Self) -> Self {
        let mut remaining = index;
        let mut replacement = Some(replacement);
        self.replace_subtree_bounded(&mut remaining, &mut replacement, 0)
    }

    fn replace_subtree_bounded(
        &self,
        remaining: &mut usize,
        replacement: &mut Option<Self>,
        depth: usize,
    ) -> Self {
        if *remaining == 0 {
            if let Some(new_node) = replacement.take() {
                return new_node;
            }
            return self.clone();
        }
        if depth >= RECURSIVE_DEPTH_LIMIT {
            return self.replace_subtree_iterative(remaining, replacement);
        }
        *remaining -= 1;
        match self {
            Self::Terminal(i) => Self::Terminal(*i),
            Self::Constant(c) => Self::Constant(*c),
            Self::Binary { op, left, right } => {
                let next = depth + 1;
                let new_left = left.replace_subtree_bounded(remaining, replacement, next);
                let new_right = if replacement.is_some() {
                    Box::new(right.replace_subtree_bounded(remaining, replacement, next))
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

    #[cold]
    fn replace_subtree_iterative(
        &self,
        remaining: &mut usize,
        replacement: &mut Option<Self>,
    ) -> Self {
        enum Frame<'a> {
            Visit(&'a ExprNode),
            Build(FunctionOp),
        }

        let mut frames = Vec::with_capacity(64);
        let mut values: Vec<Self> = Vec::with_capacity(64);
        frames.push(Frame::Visit(self));

        while let Some(frame) = frames.pop() {
            match frame {
                Frame::Visit(node) => {
                    if replacement.is_none() {
                        values.push(node.clone());
                        continue;
                    }
                    if *remaining == 0 {
                        values.push(replacement.take().expect("replacement present"));
                        continue;
                    }
                    *remaining -= 1;
                    match node {
                        Self::Terminal(i) => values.push(Self::Terminal(*i)),
                        Self::Constant(c) => values.push(Self::Constant(*c)),
                        Self::Binary { op, left, right } => {
                            frames.push(Frame::Build(*op));
                            frames.push(Frame::Visit(right));
                            frames.push(Frame::Visit(left));
                        }
                    }
                }
                Frame::Build(op) => Self::push_built_binary(&mut values, op),
            }
        }

        values.pop().expect("rebuilt subtree node")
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
    use crate::tree::init::{create_full_random_tree, create_grow_random_tree};
    use crate::tree::test_helpers::{bin, default_spec};
    use crate::types::default_constants;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn crossover_preserves_total_nodes_and_avoids_aliasing() {
        let mut rng = ChaCha8Rng::seed_from_u64(123);

        // Leaf short-circuit.
        let leaf = ExprNode::Terminal(0);
        let compound = bin(
            FunctionOp::Add,
            ExprNode::Terminal(1),
            ExprNode::Terminal(2),
        );
        assert_eq!(
            crossover_trees(&leaf, &compound, &mut rng),
            (leaf.clone(), compound.clone())
        );

        // Duplicate subtrees must not alias during swap.
        let dup1 = bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Terminal(0),
        );
        let dup2 = bin(
            FunctionOp::Multiply,
            bin(
                FunctionOp::Subtract,
                ExprNode::Terminal(1),
                ExprNode::Constant(3.0),
            ),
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
            if let (ExprNode::Binary { op: op0, .. }, ExprNode::Binary { op: op1, .. }) =
                (&base, &mutated)
            {
                if op0 != op1 {
                    saw_root_op_change = true;
                }
            }
        }
        assert!(saw_root_op_change);

        // max_depth <= 1 replaces any tree with a leaf.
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
        let small = bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Terminal(1),
        );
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
        let shallow = bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Constant(2.0),
        );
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
    fn preorder_subtree_at_replace_and_depth_helpers_match_reference() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.3);
        let mut rng = ChaCha8Rng::seed_from_u64(777);

        let balanced = create_full_random_tree(4, &spec, &mut rng);
        let mut left_skewed = ExprNode::Terminal(0);
        let mut right_skewed = ExprNode::Terminal(1);
        for i in 0..8 {
            left_skewed = bin(
                FunctionOp::Subtract,
                left_skewed,
                ExprNode::Constant(i as f64),
            );
            right_skewed = bin(
                FunctionOp::Divide,
                ExprNode::Constant(i as f64),
                right_skewed,
            );
        }
        let grow = create_grow_random_tree(5, &spec, true, &mut rng);
        let leaf = ExprNode::Constant(42.0);
        let replacements = [
            ExprNode::Terminal(2),
            bin(
                FunctionOp::Multiply,
                ExprNode::Terminal(3),
                ExprNode::Constant(-7.0),
            ),
            create_full_random_tree(4, &spec, &mut rng),
        ];

        for tree in [&leaf, &balanced, &left_skewed, &right_skewed, &grow] {
            let n = tree.node_count();
            for idx in 0..=(n + 2) {
                let sub = tree.subtree_at(idx);
                assert_eq!(
                    sub,
                    reference_subtree_at(tree, idx),
                    "subtree_at mismatch at idx={idx}"
                );

                let node_depth = preorder_node_depth(tree, idx);
                if sub.is_some() {
                    assert!(node_depth >= 1);
                } else {
                    assert_eq!(node_depth, 0);
                }

                for replacement in &replacements {
                    let rebuilt = tree.replace_subtree_at(idx, replacement.clone());
                    assert_eq!(
                        rebuilt,
                        reference_replace_subtree_at(tree, idx, replacement.clone()),
                        "replace_subtree_at mismatch at idx={idx}"
                    );
                    assert_eq!(
                        depth_if_replaced(tree, idx, replacement.depth()),
                        rebuilt.depth(),
                        "depth_if_replaced mismatch at idx={idx}"
                    );
                }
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

    #[test]
    fn bounded_crossover_matches_naive_retry_and_bounded_mutation_works_at_depth_two() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.3);
        let mut setup_rng = ChaCha8Rng::seed_from_u64(314);
        let p1 = create_full_random_tree(4, &spec, &mut setup_rng);
        let p2 = create_full_random_tree(4, &spec, &mut setup_rng);
        let n1 = p1.node_count();
        let n2 = p2.node_count();

        // Exact RNG and output parity against naive crossover retry loop.
        for need_second in [true, false] {
            for max_depth in [4, 5, 6] {
                let mut rng_bounded = ChaCha8Rng::seed_from_u64(2025);
                let mut rng_naive = ChaCha8Rng::seed_from_u64(2025);
                for _ in 0..30 {
                    let bounded = crossover_trees_bounded(
                        &p1,
                        n1,
                        &p2,
                        n2,
                        max_depth,
                        need_second,
                        64,
                        &mut rng_bounded,
                    );
                    let mut naive = None;
                    for _ in 0..64 {
                        let (c1, c2) = crossover_trees(&p1, &p2, &mut rng_naive);
                        let d1 = c1.depth();
                        let d2 = c2.depth();
                        let ok1 = d1 <= max_depth;
                        let ok2 = d2 <= max_depth;
                        if ok1 || ok2 {
                            let r1 = ok1.then_some((c1, d1));
                            let r2 = (ok2 && (need_second || !ok1)).then_some((c2, d2));
                            naive = Some((r1, r2));
                            break;
                        }
                    }
                    assert_eq!(bounded, naive);
                }
            }
        }

        // Bounded subtree mutation at max_depth == 2 replaces leaves cleanly instead of no-oping.
        let depth2 = bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Terminal(1),
        );
        let mut mut_rng = ChaCha8Rng::seed_from_u64(77);
        let mut saw_change = false;
        for _ in 0..30 {
            let (cand, d) = mutate_tree_subtree_bounded(
                &depth2,
                depth2.node_count(),
                2,
                2,
                &spec,
                1,
                &mut mut_rng,
            )
            .expect("depth-2 bounded mutation should succeed on first try");
            assert_eq!(d, cand.depth());
            assert!(d <= 2);
            if cand != depth2 {
                saw_change = true;
            }
        }
        assert!(saw_change);
    }

    #[test]
    fn deep_trees_operators_never_overflow_stack() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.3);
        let mut rng = ChaCha8Rng::seed_from_u64(404);

        let mut deep1 = ExprNode::Terminal(0);
        let mut deep2 = ExprNode::Terminal(1);
        for _ in 1..6000 {
            deep1 = bin(FunctionOp::Add, deep1, ExprNode::Constant(1.0));
            deep2 = bin(FunctionOp::Subtract, ExprNode::Constant(2.0), deep2);
        }

        let mutated = mutate_tree_node(&deep1, 6000, &spec, &mut rng);
        assert_eq!(mutated.depth(), 6000);
        let pruned = prune_tree(&deep1, 5000, &spec, &mut rng);
        assert_eq!(pruned.depth(), 5000);
        let (c1, c2) = crossover_trees(&deep1, &deep2, &mut rng);
        assert_eq!(
            c1.node_count() + c2.node_count(),
            deep1.node_count() + deep2.node_count()
        );
        assert!(preorder_node_depth(&deep1, 3000) >= 1);
        assert_eq!(
            depth_if_replaced(&deep1, 3000, 1),
            deep1
                .replace_subtree_at(3000, ExprNode::Constant(0.0))
                .depth()
        );
        // Replacing the rightmost leaf after traversing past RECURSIVE_DEPTH_LIMIT in left branch.
        let last_idx = deep1.node_count() - 1;
        let replaced_right = deep1.replace_subtree_at(last_idx, ExprNode::Constant(99.0));
        assert_eq!(
            replaced_right.subtree_at(last_idx),
            Some(&ExprNode::Constant(99.0))
        );
        assert_eq!(replaced_right.depth(), deep1.depth());
    }

    #[test]
    fn bounded_counted_operators_report_retries_and_exhaustion() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.3);
        let mut setup_rng = ChaCha8Rng::seed_from_u64(1337);

        let p1 = create_full_random_tree(4, &spec, &mut setup_rng);
        let p2 = create_full_random_tree(4, &spec, &mut setup_rng);
        let n1 = p1.node_count();
        let n2 = p2.node_count();

        let skewed = bin(
            FunctionOp::Add,
            bin(
                FunctionOp::Add,
                bin(
                    FunctionOp::Add,
                    ExprNode::Terminal(0),
                    ExprNode::Terminal(1),
                ),
                ExprNode::Terminal(2),
            ),
            ExprNode::Terminal(3),
        );
        let n_skewed = skewed.node_count();

        // Crossover retries > 0 when both children exceed max_depth = 3 on initial draws
        // before a valid depth-reducing swap hits.
        let mut xo_rng = ChaCha8Rng::seed_from_u64(7);
        let mut saw_xo_retry = false;
        for _ in 0..40 {
            let (res, retries) = crossover_trees_bounded_counted(
                &skewed,
                n_skewed,
                &skewed,
                n_skewed,
                3,
                true,
                64,
                &mut xo_rng,
            );
            if res.is_some() && retries > 0 {
                saw_xo_retry = true;
                break;
            }
        }
        assert!(saw_xo_retry, "expected crossover retry > 0 before success");

        // Impossible depth cap (max_depth = 2 for two depth-4 full trees) exhausts all 64 attempts.
        let (exhausted_xo, xo_retries) =
            crossover_trees_bounded_counted(&p1, n1, &p2, n2, 2, true, 64, &mut xo_rng);
        assert!(exhausted_xo.is_none());
        assert_eq!(xo_retries, 63);

        // Skewed depth-4 tree with max_depth = 3 retries when selecting deep nodes (rem == 0)
        // and succeeds once the depth-2 subtree is selected.
        let mut mut_rng = ChaCha8Rng::seed_from_u64(9);
        let mut saw_mut_retry = false;
        for _ in 0..40 {
            let (res, retries) = mutate_tree_subtree_bounded_counted(
                &skewed,
                skewed.node_count(),
                2,
                3,
                &spec,
                64,
                &mut mut_rng,
            );
            if let Some((_, d)) = res {
                assert!(d <= 3);
                if retries > 0 {
                    saw_mut_retry = true;
                    break;
                }
            }
        }
        assert!(saw_mut_retry, "expected mutation retry > 0 before success");

        // Full depth-4 tree with max_depth = 2 cannot be repaired by any non-root swap.
        let (exhausted_mut, mut_retries) =
            mutate_tree_subtree_bounded_counted(&p1, n1, 2, 2, &spec, 64, &mut mut_rng);
        assert!(exhausted_mut.is_none());
        assert_eq!(mut_retries, 63);
    }

    #[test]
    fn subtree_mutation_with_options_preserves_legacy_supports_balanced_grow_and_erc() {
        let funcs = FunctionOp::default_set();
        let consts = default_constants();
        let spec = default_spec(&funcs, &consts, 0.3);
        let base = bin(
            FunctionOp::Add,
            bin(
                FunctionOp::Multiply,
                ExprNode::Terminal(0),
                ExprNode::Terminal(1),
            ),
            ExprNode::Terminal(2),
        );

        // Default options are bit-exact with legacy subtree and bounded-counted subtree mutation.
        for seed in [7u64, 42, 999] {
            let mut r1 = ChaCha8Rng::seed_from_u64(seed);
            let mut r2 = ChaCha8Rng::seed_from_u64(seed);
            assert_eq!(
                mutate_tree_subtree(&base, 5, &spec, &mut r1),
                mutate_tree_subtree_with_options(
                    &base,
                    5,
                    &spec,
                    TreeGrowOptions::default(),
                    &mut r2,
                )
            );
            assert_eq!(
                mutate_tree_subtree_bounded_counted(
                    &base,
                    base.node_count(),
                    4,
                    6,
                    &spec,
                    16,
                    &mut r1,
                ),
                mutate_tree_subtree_bounded_counted_with_options(
                    &base,
                    base.node_count(),
                    4,
                    6,
                    &spec,
                    TreeGrowOptions::default(),
                    16,
                    &mut r2,
                )
            );
        }

        // High-D balanced subtree mutation (D = 626) reaches deeper trees rather than 3-node stumps.
        let spec_d626 = TreeSpec {
            functions: &funcs,
            n_features: 626,
            constants: &consts,
            prob_const: 0.2,
        };
        let bal_opts = TreeGrowOptions {
            grow_terminal_prob: Some(0.5),
            erc_range: Some((-1.5, 1.5)),
        };
        let mut bal_rng = ChaCha8Rng::seed_from_u64(55);
        let mut max_mut_depth = 0usize;
        for _ in 0..80 {
            let mutated =
                mutate_tree_subtree_with_options(&base, 5, &spec_d626, bal_opts, &mut bal_rng);
            max_mut_depth = max_mut_depth.max(mutated.depth());
        }
        assert!(
            max_mut_depth >= 5,
            "expected balanced subtree mutation at D=626 to build deeper subtrees, got max depth {max_mut_depth}"
        );

        // Bounded mutation at max_depth == 2 (rem == 1 leaf replacement) samples ERCs cleanly even with empty constants.
        let depth2 = bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Terminal(1),
        );
        let empty_consts: [f64; 0] = [];
        let erc_only_spec = TreeSpec {
            functions: &funcs,
            n_features: 2,
            constants: &empty_consts,
            prob_const: 1.0,
        };
        let erc_opts = TreeGrowOptions {
            grow_terminal_prob: Some(0.5),
            erc_range: Some((0.25, 0.75)),
        };
        let mut saw_erc_leaf = false;
        for _ in 0..30 {
            let (res, _) = mutate_tree_subtree_bounded_counted_with_options(
                &depth2,
                depth2.node_count(),
                3,
                2,
                &erc_only_spec,
                erc_opts,
                4,
                &mut bal_rng,
            );
            let (cand, d) = res.expect("depth-2 bounded ERC mutation should succeed");
            assert!(d <= 2);
            if let ExprNode::Binary { left, right, .. } = &cand {
                for child in [left.as_ref(), right.as_ref()] {
                    if let ExprNode::Constant(c) = child {
                        assert!((0.25..=0.75).contains(c));
                        saw_erc_leaf = true;
                    }
                }
            }
        }
        assert!(saw_erc_leaf);
    }
}
