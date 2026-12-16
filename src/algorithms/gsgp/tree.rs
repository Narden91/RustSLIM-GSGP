use super::operators::{
    apply_one_tree_mutation_into, apply_two_tree_mutation_into, geometric_crossover_semantics_into,
};
use crate::algorithms::common::{load_json, save_json_atomic};
use crate::fitness::evaluate_fitness;
use crate::tree::{EvalScratch, ExprNode};
use crate::types::{FitnessMetric, Matrix, Result, SlimError};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

/// Shared DAG handle representing a reconstructible GSGP expression.
pub type GsgpStructure = Arc<GsgpNode>;

/// Node in a shared GSGP expression DAG.
///
/// Sharing parents via `Arc<GsgpNode>` avoids exponential memory growth when `p_xo > 0`.
#[derive(Debug, Clone)]
pub enum GsgpNode {
    Base(ExprNode),
    Crossover {
        parent1: Arc<GsgpNode>,
        parent2: Arc<GsgpNode>,
        random_tree: ExprNode,
    },
    MutationTwoTrees {
        parent: Arc<GsgpNode>,
        r1: ExprNode,
        r2: ExprNode,
        ms: f64,
        product: bool,
    },
    MutationOneTree {
        parent: Arc<GsgpNode>,
        r1: ExprNode,
        ms: f64,
        product: bool,
    },
}

impl GsgpNode {
    fn has_non_base_parent(&self) -> bool {
        match self {
            Self::Base(_) => false,
            Self::Crossover {
                parent1, parent2, ..
            } => {
                !matches!(parent1.as_ref(), Self::Base(_))
                    || !matches!(parent2.as_ref(), Self::Base(_))
            }
            Self::MutationTwoTrees { parent, .. } | Self::MutationOneTree { parent, .. } => {
                !matches!(parent.as_ref(), Self::Base(_))
            }
        }
    }

    fn take_children(&mut self, stack: &mut Vec<Arc<GsgpNode>>, sentinel: &Arc<GsgpNode>) {
        match self {
            Self::Base(_) => {}
            Self::Crossover {
                parent1, parent2, ..
            } => {
                stack.push(std::mem::replace(parent1, Arc::clone(sentinel)));
                stack.push(std::mem::replace(parent2, Arc::clone(sentinel)));
            }
            Self::MutationTwoTrees { parent, .. } | Self::MutationOneTree { parent, .. } => {
                stack.push(std::mem::replace(parent, Arc::clone(sentinel)));
            }
        }
    }
}

// Iterative drop prevents call-stack overflow on deep GSGP mutation chains.
impl Drop for GsgpNode {
    fn drop(&mut self) {
        if !self.has_non_base_parent() {
            return;
        }
        let sentinel = Arc::new(Self::Base(ExprNode::Constant(0.0)));
        let mut stack = Vec::new();
        self.take_children(&mut stack, &sentinel);
        while let Some(arc) = stack.pop() {
            if let Ok(mut node) = Arc::try_unwrap(arc) {
                node.take_children(&mut stack, &sentinel);
            }
        }
    }
}

/// GSGP individual storing cached training/testing semantics and an optional shared DAG.
///
/// Base and random expression trees are evaluated with `[CLAMP_MIN, CLAMP_MAX]` (`[-1e12, 1e12]`)
/// clamping at every binary node, harmonizing upstream Python `GSGP/representations/tree_utils.py`
/// (which had an asymmetric `1e13` upper bound typo).
#[derive(Debug, Clone)]
pub struct GsgpTree {
    pub structure: Option<GsgpStructure>,
    pub train_semantics: Arc<Vec<f64>>,
    pub test_semantics: Option<Arc<Vec<f64>>>,
    pub nodes: usize,
    pub depth: usize,
    pub fitness: Option<f64>,
    pub test_fitness: Option<f64>,
}

impl GsgpTree {
    /// Evaluates the reconstructed GSGP DAG on feature matrix `x` using memoized traversal.
    pub fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        let Some(root) = &self.structure else {
            return Err(SlimError::PredictionUnavailable(
                "reconstruct was set to false; predict() is unavailable",
            ));
        };
        predict_dag(root, x)
    }

    /// Evaluates cached training or testing semantics against `y` and stores the fitness.
    ///
    /// Returns [`SlimError::PredictionUnavailable`] if cached semantics are absent (for example,
    /// after deserializing a saved model where cached semantics are skipped).
    pub fn evaluate(&mut self, metric: &FitnessMetric, y: &[f64], testing: bool) -> Result<f64> {
        let sem: &[f64] = if testing {
            self.test_semantics
                .as_deref()
                .filter(|s| !s.is_empty())
                .ok_or(SlimError::PredictionUnavailable(
                    "cached test semantics unavailable; call predict(x) instead",
                ))?
        } else {
            if self.train_semantics.is_empty() {
                return Err(SlimError::PredictionUnavailable(
                    "cached semantics unavailable after deserialization; call predict(x) instead",
                ));
            }
            &self.train_semantics
        };

        if sem.len() != y.len() {
            return Err(SlimError::ShapeMismatch {
                expected: format!("target length {} matching semantics", sem.len()),
                actual: format!("target length {}", y.len()),
            });
        }

        let score = evaluate_fitness(metric, y, sem);
        if testing {
            self.test_fitness = Some(score);
        } else {
            self.fitness = Some(score);
        }
        Ok(score)
    }

    /// Returns the number of unique nodes in the shared expression DAG (`0` if not reconstructed).
    pub fn dag_node_count(&self) -> usize {
        self.structure.as_ref().map_or(0, count_dag_nodes)
    }

    /// Serializes the tree (flattening its shared DAG to a linear indexed table) atomically as JSON.
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        save_json_atomic(self, path)
    }

    /// Loads a previously saved `GsgpTree` from JSON, reconstructing its shared DAG.
    pub fn load_from_file(path: &Path) -> Result<Self> {
        load_json(path)
    }
}

#[derive(Debug, Serialize, Deserialize)]
enum SerializedGsgpNode {
    Base(ExprNode),
    Crossover {
        parent1: usize,
        parent2: usize,
        random_tree: ExprNode,
    },
    MutationTwoTrees {
        parent: usize,
        r1: ExprNode,
        r2: ExprNode,
        ms: f64,
        product: bool,
    },
    MutationOneTree {
        parent: usize,
        r1: ExprNode,
        ms: f64,
        product: bool,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct SerializedGsgpDag {
    nodes: Vec<SerializedGsgpNode>,
    root: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct SerializedGsgpTree {
    dag: Option<SerializedGsgpDag>,
    nodes: usize,
    depth: usize,
    fitness: Option<f64>,
    test_fitness: Option<f64>,
}

impl Serialize for GsgpTree {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let wire = SerializedGsgpTree {
            dag: self.structure.as_ref().map(flatten_dag),
            nodes: self.nodes,
            depth: self.depth,
            fitness: self.fitness,
            test_fitness: self.test_fitness,
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for GsgpTree {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = SerializedGsgpTree::deserialize(deserializer)?;
        let structure = match wire.dag {
            Some(dag) => Some(rebuild_dag(dag).map_err(serde::de::Error::custom)?),
            None => None,
        };
        Ok(Self {
            structure,
            train_semantics: Arc::new(Vec::new()),
            test_semantics: None,
            nodes: wire.nodes,
            depth: wire.depth,
            fitness: wire.fitness,
            test_fitness: wire.test_fitness,
        })
    }
}

const MAX_RECYCLED_DAG_BUFS: usize = 32;

fn node_key(node: &Arc<GsgpNode>) -> usize {
    Arc::as_ptr(node) as usize
}

fn predict_dag(root: &Arc<GsgpNode>, x: &Matrix) -> Result<Vec<f64>> {
    predict_dag_with_stats(root, x).map(|(values, _)| values)
}

fn predict_dag_with_stats(root: &Arc<GsgpNode>, x: &Matrix) -> Result<(Vec<f64>, usize)> {
    let (order, mut consumers) = topological_order_and_consumers(root);
    let n_rows = x.n_rows();
    let mut memo: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut recycled: Vec<Vec<f64>> = Vec::new();
    let mut scratch = EvalScratch::new();
    let mut r1_buf = Vec::new();
    let mut r2_buf = Vec::new();
    let mut peak_live = 0usize;

    for node in order {
        let key = node_key(node);
        let mut out = recycled
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(n_rows));
        eval_dag_node_into(
            node,
            x,
            &memo,
            &mut scratch,
            &mut r1_buf,
            &mut r2_buf,
            &mut out,
        )?;
        release_parents(node, &mut consumers, &mut memo, &mut recycled);
        memo.insert(key, out);
        peak_live = peak_live.max(memo.len());
    }

    let root_key = node_key(root);
    let result = memo.remove(&root_key).expect("root node must be evaluated");
    debug_assert!(memo.is_empty(), "all non-root memo entries must be evicted");
    Ok((result, peak_live))
}

fn topological_order_and_consumers(
    root: &Arc<GsgpNode>,
) -> (Vec<&Arc<GsgpNode>>, HashMap<usize, usize>) {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut order: Vec<&Arc<GsgpNode>> = Vec::new();
    let mut consumers: HashMap<usize, usize> = HashMap::new();
    let mut stack: Vec<(&Arc<GsgpNode>, bool)> = vec![(root, false)];

    while let Some((node, expanded)) = stack.pop() {
        let key = node_key(node);
        if expanded {
            order.push(node);
            continue;
        }
        if !visited.insert(key) {
            continue;
        }
        stack.push((node, true));
        match node.as_ref() {
            GsgpNode::Base(_) => {}
            GsgpNode::Crossover {
                parent1, parent2, ..
            } => {
                *consumers.entry(node_key(parent1)).or_insert(0) += 1;
                *consumers.entry(node_key(parent2)).or_insert(0) += 1;
                stack.push((parent2, false));
                stack.push((parent1, false));
            }
            GsgpNode::MutationTwoTrees { parent, .. } | GsgpNode::MutationOneTree { parent, .. } => {
                *consumers.entry(node_key(parent)).or_insert(0) += 1;
                stack.push((parent, false));
            }
        }
    }

    (order, consumers)
}

fn decrement_and_evict(
    parent: &Arc<GsgpNode>,
    consumers: &mut HashMap<usize, usize>,
    memo: &mut HashMap<usize, Vec<f64>>,
    recycled: &mut Vec<Vec<f64>>,
) {
    let key = node_key(parent);
    if let Some(remaining) = consumers.get_mut(&key) {
        *remaining -= 1;
        if *remaining == 0 {
            consumers.remove(&key);
            if let Some(buf) = memo.remove(&key) {
                if recycled.len() < MAX_RECYCLED_DAG_BUFS {
                    recycled.push(buf);
                }
            }
        }
    }
}

fn release_parents(
    node: &GsgpNode,
    consumers: &mut HashMap<usize, usize>,
    memo: &mut HashMap<usize, Vec<f64>>,
    recycled: &mut Vec<Vec<f64>>,
) {
    match node {
        GsgpNode::Base(_) => {}
        GsgpNode::Crossover {
            parent1, parent2, ..
        } => {
            decrement_and_evict(parent1, consumers, memo, recycled);
            decrement_and_evict(parent2, consumers, memo, recycled);
        }
        GsgpNode::MutationTwoTrees { parent, .. } | GsgpNode::MutationOneTree { parent, .. } => {
            decrement_and_evict(parent, consumers, memo, recycled);
        }
    }
}

fn push_unseen_parents<'a, F>(
    node: &'a Arc<GsgpNode>,
    stack: &mut Vec<(&'a Arc<GsgpNode>, bool)>,
    is_seen: F,
) where
    F: Fn(usize) -> bool,
{
    match node.as_ref() {
        GsgpNode::Base(_) => {}
        GsgpNode::Crossover {
            parent1, parent2, ..
        } => {
            if !is_seen(node_key(parent2)) {
                stack.push((parent2, false));
            }
            if !is_seen(node_key(parent1)) {
                stack.push((parent1, false));
            }
        }
        GsgpNode::MutationTwoTrees { parent, .. } | GsgpNode::MutationOneTree { parent, .. } => {
            if !is_seen(node_key(parent)) {
                stack.push((parent, false));
            }
        }
    }
}

fn eval_dag_node_into(
    node: &GsgpNode,
    x: &Matrix,
    memo: &HashMap<usize, Vec<f64>>,
    scratch: &mut EvalScratch,
    r1_buf: &mut Vec<f64>,
    r2_buf: &mut Vec<f64>,
    out: &mut Vec<f64>,
) -> Result<()> {
    match node {
        GsgpNode::Base(expr) => expr.eval_into(x, scratch, out),
        GsgpNode::Crossover {
            parent1,
            parent2,
            random_tree,
        } => {
            let p1 = &memo[&node_key(parent1)];
            let p2 = &memo[&node_key(parent2)];
            random_tree.eval_logistic_into(x, scratch, r1_buf)?;
            geometric_crossover_semantics_into(p1, p2, r1_buf, out);
            Ok(())
        }
        GsgpNode::MutationTwoTrees {
            parent,
            r1,
            r2,
            ms,
            product,
        } => {
            let p = &memo[&node_key(parent)];
            r1.eval_logistic_into(x, scratch, r1_buf)?;
            r2.eval_logistic_into(x, scratch, r2_buf)?;
            apply_two_tree_mutation_into(p, r1_buf, r2_buf, *ms, *product, out);
            Ok(())
        }
        GsgpNode::MutationOneTree {
            parent,
            r1,
            ms,
            product,
        } => {
            let p = &memo[&node_key(parent)];
            r1.eval_into(x, scratch, r1_buf)?;
            apply_one_tree_mutation_into(p, r1_buf, *ms, *product, out);
            Ok(())
        }
    }
}

fn count_dag_nodes(root: &Arc<GsgpNode>) -> usize {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut stack: Vec<&Arc<GsgpNode>> = vec![root];
    while let Some(node) = stack.pop() {
        if !visited.insert(node_key(node)) {
            continue;
        }
        match node.as_ref() {
            GsgpNode::Base(_) => {}
            GsgpNode::Crossover {
                parent1, parent2, ..
            } => {
                stack.push(parent1);
                stack.push(parent2);
            }
            GsgpNode::MutationTwoTrees { parent, .. }
            | GsgpNode::MutationOneTree { parent, .. } => {
                stack.push(parent);
            }
        }
    }
    visited.len()
}

fn serialize_dag_node(node: &GsgpNode, index_map: &HashMap<usize, usize>) -> SerializedGsgpNode {
    match node {
        GsgpNode::Base(expr) => SerializedGsgpNode::Base(expr.clone()),
        GsgpNode::Crossover {
            parent1,
            parent2,
            random_tree,
        } => SerializedGsgpNode::Crossover {
            parent1: index_map[&node_key(parent1)],
            parent2: index_map[&node_key(parent2)],
            random_tree: random_tree.clone(),
        },
        GsgpNode::MutationTwoTrees {
            parent,
            r1,
            r2,
            ms,
            product,
        } => SerializedGsgpNode::MutationTwoTrees {
            parent: index_map[&node_key(parent)],
            r1: r1.clone(),
            r2: r2.clone(),
            ms: *ms,
            product: *product,
        },
        GsgpNode::MutationOneTree {
            parent,
            r1,
            ms,
            product,
        } => SerializedGsgpNode::MutationOneTree {
            parent: index_map[&node_key(parent)],
            r1: r1.clone(),
            ms: *ms,
            product: *product,
        },
    }
}

fn flatten_dag(root: &Arc<GsgpNode>) -> SerializedGsgpDag {
    let mut index_map: HashMap<usize, usize> = HashMap::new();
    let mut nodes: Vec<SerializedGsgpNode> = Vec::new();
    let mut stack: Vec<(&Arc<GsgpNode>, bool)> = vec![(root, false)];

    while let Some((node, expanded)) = stack.pop() {
        let key = node_key(node);
        if index_map.contains_key(&key) {
            continue;
        }
        if !expanded {
            stack.push((node, true));
            push_unseen_parents(node, &mut stack, |ptr| index_map.contains_key(&ptr));
            continue;
        }

        let serialized = serialize_dag_node(node, &index_map);
        let idx = nodes.len();
        nodes.push(serialized);
        index_map.insert(key, idx);
    }

    SerializedGsgpDag {
        nodes,
        root: index_map[&node_key(root)],
    }
}

fn deserialize_dag_node(
    item: SerializedGsgpNode,
    built: &[Arc<GsgpNode>],
    idx: usize,
) -> std::result::Result<GsgpNode, String> {
    match item {
        SerializedGsgpNode::Base(expr) => Ok(GsgpNode::Base(expr)),
        SerializedGsgpNode::Crossover {
            parent1,
            parent2,
            random_tree,
        } => Ok(GsgpNode::Crossover {
            parent1: get_prior_node(built, parent1, idx)?,
            parent2: get_prior_node(built, parent2, idx)?,
            random_tree,
        }),
        SerializedGsgpNode::MutationTwoTrees {
            parent,
            r1,
            r2,
            ms,
            product,
        } => Ok(GsgpNode::MutationTwoTrees {
            parent: get_prior_node(built, parent, idx)?,
            r1,
            r2,
            ms,
            product,
        }),
        SerializedGsgpNode::MutationOneTree {
            parent,
            r1,
            ms,
            product,
        } => Ok(GsgpNode::MutationOneTree {
            parent: get_prior_node(built, parent, idx)?,
            r1,
            ms,
            product,
        }),
    }
}

fn rebuild_dag(dag: SerializedGsgpDag) -> std::result::Result<Arc<GsgpNode>, String> {
    if dag.nodes.is_empty() {
        return Err("serialized GSGP DAG cannot be empty".into());
    }
    let mut built: Vec<Arc<GsgpNode>> = Vec::with_capacity(dag.nodes.len());

    for (idx, item) in dag.nodes.into_iter().enumerate() {
        let node = deserialize_dag_node(item, &built, idx)?;
        built.push(Arc::new(node));
    }

    built.get(dag.root).cloned().ok_or_else(|| {
        format!(
            "DAG root index {} out of bounds for {} nodes",
            dag.root,
            built.len()
        )
    })
}

fn get_prior_node(
    built: &[Arc<GsgpNode>],
    child_idx: usize,
    current_idx: usize,
) -> std::result::Result<Arc<GsgpNode>, String> {
    if child_idx >= current_idx {
        return Err(format!(
            "DAG node {current_idx} references non-preceding child index {child_idx}"
        ));
    }
    Ok(Arc::clone(&built[child_idx]))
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
    fn shared_crossover_dag_predicts_and_serializes_in_linear_size() {
        let x = Matrix::from_rows(&[vec![1.0, 2.0], vec![-1.0, 0.5], vec![3.0, -2.0]]).unwrap();
        let base_a = Arc::new(GsgpNode::Base(ExprNode::Terminal(0)));
        let base_b = Arc::new(GsgpNode::Base(ExprNode::Terminal(1)));

        // Build a 40-layer diamond DAG: naive tree expansion would visit 2^40 (~1e12) nodes!
        let mut prev_a = base_a;
        let mut prev_b = base_b;
        for _ in 0..40 {
            let next_a = Arc::new(GsgpNode::Crossover {
                parent1: Arc::clone(&prev_a),
                parent2: Arc::clone(&prev_b),
                random_tree: ExprNode::Constant(0.0),
            });
            let next_b = Arc::new(GsgpNode::Crossover {
                parent1: Arc::clone(&prev_b),
                parent2: Arc::clone(&prev_a),
                random_tree: ExprNode::Constant(0.0),
            });
            prev_a = next_a;
            prev_b = next_b;
        }

        let tree = GsgpTree {
            structure: Some(prev_a),
            train_semantics: Arc::new(Vec::new()),
            test_semantics: None,
            nodes: usize::MAX,
            depth: 100,
            fitness: Some(0.0),
            test_fitness: None,
        };

        // 2 base nodes + 2 * 40 - 1 reachable crossover nodes = 81 unique DAG nodes.
        assert_eq!(tree.dag_node_count(), 81);

        // sigmoid(0.0) == 0.5 => exact average of x0 and x1 at every layer.
        let root = tree.structure.as_ref().unwrap();
        let (preds, peak_live) = predict_dag_with_stats(root, &x).unwrap();
        approx_eq_slice(&preds, &[1.5, -0.25, 0.5], 1e-12);
        // Evicting consumed intermediates keeps peak live memo entries O(width), not O(|DAG|).
        assert!(
            peak_live <= 3,
            "expected memo eviction to bound peak live entries <= 3, got {peak_live}"
        );

        let json = serde_json::to_string(&tree).unwrap();
        assert!(json.len() < 20_000, "DAG JSON unexpectedly large: {}", json.len());
        let restored: GsgpTree = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.dag_node_count(), 81);
        approx_eq_slice(&restored.predict(&x).unwrap(), &preds, 1e-12);
    }

    #[test]
    fn self_crossover_node_evaluates_and_evicts_shared_parent_cleanly() {
        let x = Matrix::from_rows(&[vec![3.0], vec![-5.0]]).unwrap();
        let base = Arc::new(GsgpNode::Base(ExprNode::Terminal(0)));
        let self_xo = Arc::new(GsgpNode::Crossover {
            parent1: Arc::clone(&base),
            parent2: base,
            random_tree: ExprNode::Constant(1.5),
        });
        let (preds, peak_live) = predict_dag_with_stats(&self_xo, &x).unwrap();
        approx_eq_slice(&preds, &[3.0, -5.0], 1e-12);
        assert_eq!(peak_live, 1);
    }

    #[test]
    fn deep_mutation_chain_predicts_and_drops_without_stack_overflow() {
        let x = Matrix::from_rows(&[vec![2.0], vec![-1.0]]).unwrap();
        let mut node = Arc::new(GsgpNode::Base(ExprNode::Terminal(0)));
        for _ in 0..3_000 {
            node = Arc::new(GsgpNode::MutationOneTree {
                parent: node,
                r1: ExprNode::Constant(1.0), // 1 - 2/(1+1) = 0 -> identity step
                ms: 0.5,
                product: false,
            });
        }

        let (preds, peak_live) = predict_dag_with_stats(&node, &x).unwrap();
        approx_eq_slice(&preds, &[2.0, -1.0], 1e-12);
        assert_eq!(peak_live, 1);
        drop(node);
    }

    #[test]
    fn deserialize_rejects_malformed_or_cyclic_dag() {
        let bad_empty = serde_json::to_string(&SerializedGsgpTree {
            dag: Some(SerializedGsgpDag {
                nodes: Vec::new(),
                root: 0,
            }),
            nodes: 0,
            depth: 0,
            fitness: None,
            test_fitness: None,
        })
        .unwrap();
        assert!(serde_json::from_str::<GsgpTree>(&bad_empty).is_err());

        let bad_cycle = serde_json::to_string(&SerializedGsgpTree {
            dag: Some(SerializedGsgpDag {
                nodes: vec![SerializedGsgpNode::MutationOneTree {
                    parent: 0,
                    r1: ExprNode::Constant(1.0),
                    ms: 0.5,
                    product: false,
                }],
                root: 0,
            }),
            nodes: 1,
            depth: 1,
            fitness: None,
            test_fitness: None,
        })
        .unwrap();
        assert!(serde_json::from_str::<GsgpTree>(&bad_cycle).is_err());

        let bad_root = serde_json::to_string(&SerializedGsgpTree {
            dag: Some(SerializedGsgpDag {
                nodes: vec![SerializedGsgpNode::Base(ExprNode::Constant(1.0))],
                root: 5,
            }),
            nodes: 1,
            depth: 1,
            fitness: None,
            test_fitness: None,
        })
        .unwrap();
        assert!(serde_json::from_str::<GsgpTree>(&bad_root).is_err());
    }

    #[test]
    fn predict_dag_matches_direct_eval_bit_exact_across_all_node_types() {
        use super::super::operators::{
            apply_one_tree_mutation, apply_two_tree_mutation, geometric_crossover_semantics,
        };
        use crate::types::FunctionOp;

        let x = Matrix::from_rows(&[
            vec![1.5, -2.0, 0.25],
            vec![-0.5, 3.0, -1.25],
            vec![2.0, 0.0, 4.0],
        ])
        .unwrap();

        let b1_expr = ExprNode::Binary {
            op: FunctionOp::Add,
            left: Box::new(ExprNode::Terminal(0)),
            right: Box::new(ExprNode::Constant(2.0)),
        };
        let b2_expr = ExprNode::Binary {
            op: FunctionOp::Multiply,
            left: Box::new(ExprNode::Terminal(1)),
            right: Box::new(ExprNode::Terminal(2)),
        };
        let r_xo = ExprNode::Binary {
            op: FunctionOp::Subtract,
            left: Box::new(ExprNode::Terminal(0)),
            right: Box::new(ExprNode::Terminal(1)),
        };
        let r_m1 = ExprNode::Terminal(2);
        let r_m2 = ExprNode::Constant(-0.75);
        let r_one = ExprNode::Binary {
            op: FunctionOp::Divide,
            left: Box::new(ExprNode::Terminal(0)),
            right: Box::new(ExprNode::Terminal(1)),
        };

        let b1 = Arc::new(GsgpNode::Base(b1_expr.clone()));
        let b2 = Arc::new(GsgpNode::Base(b2_expr.clone()));
        let xo = Arc::new(GsgpNode::Crossover {
            parent1: Arc::clone(&b1),
            parent2: Arc::clone(&b2),
            random_tree: r_xo.clone(),
        });
        let m2 = Arc::new(GsgpNode::MutationTwoTrees {
            parent: Arc::clone(&xo),
            r1: r_m1.clone(),
            r2: r_m2.clone(),
            ms: 0.35,
            product: true,
        });
        let m1 = Arc::new(GsgpNode::MutationOneTree {
            parent: Arc::clone(&m2),
            r1: r_one.clone(),
            ms: 0.2,
            product: false,
        });

        let dag_out = predict_dag(&m1, &x).unwrap();

        // Direct reference evaluation without buffer reuse.
        let s_b1 = b1_expr.eval(&x).unwrap();
        let s_b2 = b2_expr.eval(&x).unwrap();
        let s_xo = geometric_crossover_semantics(&s_b1, &s_b2, &r_xo.eval_logistic(&x).unwrap());
        let s_m2 = apply_two_tree_mutation(
            &s_xo,
            &r_m1.eval_logistic(&x).unwrap(),
            &r_m2.eval_logistic(&x).unwrap(),
            0.35,
            true,
        );
        let expected = apply_one_tree_mutation(&s_m2, &r_one.eval(&x).unwrap(), 0.2, false);

        assert_eq!(dag_out.len(), expected.len());
        for (i, (&actual, &exp)) in dag_out.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                actual.to_bits(),
                exp.to_bits(),
                "index {i}: {actual} vs {exp}"
            );
        }
    }
}
