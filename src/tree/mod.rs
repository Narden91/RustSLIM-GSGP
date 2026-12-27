//! Expression trees, iterative serialization, initialization, and genetic operators.

mod init;
mod node;
mod operators;
mod serde;

pub use init::{
    create_full_random_tree, create_full_random_tree_with_options, create_grow_random_tree,
    create_grow_random_tree_with_options, initialize_trees, initialize_trees_with_options,
    TreeGrowOptions, TreeSpec,
};
pub use node::{EvalScratch, ExprKey, ExprNode};
pub use operators::{
    crossover_trees, mutate_tree_node, mutate_tree_subtree, mutate_tree_subtree_with_options,
    prune_tree,
};

pub(crate) use operators::{
    crossover_trees_bounded_counted, mutate_tree_subtree_bounded_counted_with_options,
};

#[cfg(test)]
mod test_helpers {
    use super::{ExprNode, TreeSpec};
    use crate::types::FunctionOp;

    pub(super) fn default_spec<'a>(
        funcs: &'a [FunctionOp],
        consts: &'a [f64],
        prob_const: f64,
    ) -> TreeSpec<'a> {
        TreeSpec {
            functions: funcs,
            n_features: 4,
            constants: consts,
            prob_const,
        }
    }

    pub(super) fn bin(op: FunctionOp, left: ExprNode, right: ExprNode) -> ExprNode {
        ExprNode::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        }
    }
}
