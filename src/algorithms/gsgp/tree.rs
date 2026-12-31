use super::operators::{crossover_size, one_tree_mutation_size, two_tree_mutation_size};
#[cfg(target_arch = "x86_64")]
use super::operators::{crossover_tile_avx2, one_tree_tile_avx2, two_tree_tile_avx2};
use crate::algorithms::common::FxHasher;
use crate::fitness::{evaluate_fitness, EVAL_TILE};
use crate::fs_io::{load_json, opt_f64_serde, save_json_atomic};
#[cfg(target_arch = "x86_64")]
use crate::functions::sigmoid_slice_avx2_fma;
use crate::functions::{has_avx2_fma, sigmoid_slice_in_place};
use crate::tree::{
    eval_compiled_slice_into_tile, eval_compiled_slice_readonly, AlignedTile, CompiledSlice,
    EvalScratch, ExprKey, ExprNode, RpnOp,
};
#[cfg(target_arch = "x86_64")]
use crate::tree::{eval_compiled_slice_into_tile_avx2, eval_compiled_slice_readonly_avx2};
use crate::types::{FitnessMetric, Matrix, Result, SlimError, CLAMP_MAX, CLAMP_MIN};
use crate::utils::check_n_features;
use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::BuildHasherDefault;
use std::path::Path;
use std::sync::Arc;

type FxBuildHasher = BuildHasherDefault<FxHasher>;

/// Maximum number of DAG nodes accepted when deserializing a [`GsgpTree`].
const MAX_DAG_NODES: usize = 2_000_000;
const TILE: usize = EVAL_TILE;
const PARALLEL_PREDICT_MIN_ROWS: usize = 32_768;
const PARALLEL_PREDICT_CHUNK: usize = 4_096;

/// Shared DAG handle representing a reconstructible GSGP expression.
pub type GsgpStructure = Arc<GsgpNode>;

/// Node in a shared GSGP expression DAG.
///
/// Sharing parents via `Arc<GsgpNode>` avoids exponential memory growth when `p_xo > 0`.
/// `Debug`, `PartialEq`, and `Drop` are all iterative (and DAG-memoized where needed) so
/// deep mutation chains and high-layer crossover diamonds never blow up or overflow the stack.
#[derive(Clone)]
pub enum GsgpNode {
    /// Initial base expression tree evaluated directly on feature matrix `x`.
    Base(ExprNode),
    /// Geometric semantic crossover combining `parent1` and `parent2` with `sigmoid(random_tree)`.
    Crossover {
        /// First parent DAG node (weighted by `r = sigmoid(random_tree)`).
        parent1: Arc<GsgpNode>,
        /// Second parent DAG node (weighted by `1 - r`).
        parent2: Arc<GsgpNode>,
        /// Random expression tree passed through the logistic sigmoid.
        random_tree: ExprNode,
    },
    /// Two-tree geometric semantic mutation (additive or multiplicative) using `sigmoid(r1) - sigmoid(r2)`.
    MutationTwoTrees {
        /// Parent DAG node being mutated.
        parent: Arc<GsgpNode>,
        /// First random expression tree passed through the logistic sigmoid.
        r1: ExprNode,
        /// Second random expression tree passed through the logistic sigmoid.
        r2: ExprNode,
        /// Finite mutation step size `ms`.
        ms: f64,
        /// When `true`, uses multiplicative product mutation; when `false`, uses additive mutation.
        product: bool,
    },
    /// One-tree geometric semantic mutation (additive or multiplicative) using raw `r1`.
    MutationOneTree {
        /// Parent DAG node being mutated.
        parent: Arc<GsgpNode>,
        /// Random expression tree evaluated directly (without sigmoid).
        r1: ExprNode,
        /// Finite mutation step size `ms`.
        ms: f64,
        /// When `true`, uses multiplicative product mutation; when `false`, uses additive mutation.
        product: bool,
    },
}

impl GsgpNode {
    /// Calls `f` on each direct parent DAG reference in deterministic order (`parent1`, `parent2`).
    pub(crate) fn for_each_parent<'a>(&'a self, mut f: impl FnMut(&'a Arc<GsgpNode>)) {
        match self {
            Self::Base(_) => {}
            Self::Crossover {
                parent1, parent2, ..
            } => {
                f(parent1);
                f(parent2);
            }
            Self::MutationTwoTrees { parent, .. } | Self::MutationOneTree { parent, .. } => {
                f(parent);
            }
        }
    }

    fn has_non_base_parent(&self) -> bool {
        let mut found = false;
        self.for_each_parent(|p| {
            if !matches!(p.as_ref(), Self::Base(_)) {
                found = true;
            }
        });
        found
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

impl fmt::Debug for GsgpNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Base(expr) => f.debug_tuple("Base").field(expr).finish(),
            Self::Crossover { random_tree, .. } => f
                .debug_struct("Crossover")
                .field("dag_nodes", &count_dag_nodes_ref(self))
                .field("random_tree", random_tree)
                .finish_non_exhaustive(),
            Self::MutationTwoTrees { ms, product, .. } => f
                .debug_struct("MutationTwoTrees")
                .field("dag_nodes", &count_dag_nodes_ref(self))
                .field("ms", ms)
                .field("product", product)
                .finish_non_exhaustive(),
            Self::MutationOneTree { ms, product, .. } => f
                .debug_struct("MutationOneTree")
                .field("dag_nodes", &count_dag_nodes_ref(self))
                .field("ms", ms)
                .field("product", product)
                .finish_non_exhaustive(),
        }
    }
}

impl PartialEq for GsgpNode {
    fn eq(&self, other: &Self) -> bool {
        let mut seen: HashSet<(usize, usize), FxBuildHasher> =
            HashSet::with_hasher(FxBuildHasher::default());
        let mut stack: Vec<(&Self, &Self)> = vec![(self, other)];

        while let Some((a, b)) = stack.pop() {
            let pair = (
                std::ptr::from_ref(a) as usize,
                std::ptr::from_ref(b) as usize,
            );
            if !seen.insert(pair) {
                continue;
            }
            match (a, b) {
                (Self::Base(e1), Self::Base(e2)) => {
                    if e1 != e2 {
                        return false;
                    }
                }
                (
                    Self::Crossover {
                        parent1: a1,
                        parent2: a2,
                        random_tree: r1,
                    },
                    Self::Crossover {
                        parent1: b1,
                        parent2: b2,
                        random_tree: r2,
                    },
                ) => {
                    if r1 != r2 {
                        return false;
                    }
                    stack.push((a2.as_ref(), b2.as_ref()));
                    stack.push((a1.as_ref(), b1.as_ref()));
                }
                (
                    Self::MutationTwoTrees {
                        parent: pa,
                        r1: r1a,
                        r2: r2a,
                        ms: msa,
                        product: proda,
                    },
                    Self::MutationTwoTrees {
                        parent: pb,
                        r1: r1b,
                        r2: r2b,
                        ms: msb,
                        product: prodb,
                    },
                ) => {
                    if proda != prodb || msa != msb || r1a != r1b || r2a != r2b {
                        return false;
                    }
                    stack.push((pa.as_ref(), pb.as_ref()));
                }
                (
                    Self::MutationOneTree {
                        parent: pa,
                        r1: r1a,
                        ms: msa,
                        product: proda,
                    },
                    Self::MutationOneTree {
                        parent: pb,
                        r1: r1b,
                        ms: msb,
                        product: prodb,
                    },
                ) => {
                    if proda != prodb || msa != msb || r1a != r1b {
                        return false;
                    }
                    stack.push((pa.as_ref(), pb.as_ref()));
                }
                _ => return false,
            }
        }

        true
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
/// clamping at every binary node.
#[derive(Debug, Clone, PartialEq)]
pub struct GsgpTree {
    /// Optional shared expression DAG (`Some` when `reconstruct` was enabled).
    pub structure: Option<GsgpStructure>,
    /// Cached training-set semantics produced during evolution (empty after deserialization).
    pub train_semantics: Arc<Vec<f64>>,
    /// Optional cached test-set semantics.
    pub test_semantics: Option<Arc<Vec<f64>>>,
    /// Symbolic expanded expression node count (saturating at `usize::MAX`).
    pub nodes: usize,
    /// Symbolic expanded expression depth (saturating at `usize::MAX`).
    pub depth: usize,
    /// Training fitness score, if evaluated.
    pub fitness: Option<f64>,
    /// Test fitness score, if evaluated.
    pub test_fitness: Option<f64>,
    /// Expected number of input features (`x.n_cols()`), validated in [`Self::predict`] when `Some`.
    pub n_features: Option<usize>,
    /// Whether intermediate DAG semantic operations clamp outputs to `[CLAMP_MIN, CLAMP_MAX]`.
    pub clamped: bool,
}

impl GsgpTree {
    /// Constructs a reconstructible [`GsgpTree`] from a root [`GsgpNode`], iteratively computing
    /// its exact symbolic `(nodes, depth)` from the DAG structure.
    #[must_use]
    pub fn from_node(node: Arc<GsgpNode>, n_features: Option<usize>) -> Self {
        let (nodes, depth) = compute_dag_size(&node);
        Self {
            structure: Some(node),
            train_semantics: Arc::new(Vec::new()),
            test_semantics: None,
            nodes,
            depth,
            fitness: None,
            test_fitness: None,
            n_features,
            clamped: false,
        }
    }

    /// Evaluates the reconstructed GSGP DAG on feature matrix `x` using dense memoized traversal.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::PredictionUnavailable`] if the tree was built without
    /// reconstruction, or [`SlimError::ShapeMismatch`] / [`SlimError::InvalidInput`] if `x` has
    /// the wrong number of columns.
    pub fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        let mut scratch = EvalScratch::new();
        self.predict_with_scratch(x, &mut scratch)
    }

    /// Evaluates the reconstructed GSGP DAG on `x`, reusing expression evaluation `scratch`.
    pub(crate) fn predict_with_scratch(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
    ) -> Result<Vec<f64>> {
        self.predict_with_pool(x, scratch, None)
    }

    /// Evaluates the reconstructed GSGP DAG on `x` using L1 row-tiling and optional parallel
    /// row-chunking on large datasets (0.0 ULP bit-exact to sequential evaluation).
    pub(super) fn predict_with_pool(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<Vec<f64>> {
        let Some(root) = &self.structure else {
            return Err(SlimError::PredictionUnavailable(
                "reconstruct was set to false; predict() is unavailable",
            ));
        };
        check_n_features(self.n_features, x)?;
        predict_dag_with_stats_pool(root, x, scratch, self.clamped, pool).map(|(values, _)| values)
    }

    /// Evaluates cached training or testing semantics against `y` and stores the fitness.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::PredictionUnavailable`] if cached semantics are absent (for example,
    /// after deserializing a saved model where cached semantics are skipped), or
    /// [`SlimError::ShapeMismatch`] if `y` and the cached semantics differ in length.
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
    #[must_use]
    pub fn dag_node_count(&self) -> usize {
        self.structure.as_ref().map_or(0, count_dag_nodes)
    }

    /// Serializes the tree (flattening its shared DAG to a linear indexed table) atomically as JSON.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Serialization`] on JSON encoding failure or [`SlimError::Io`] on
    /// filesystem errors.
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        save_json_atomic(path, self)
    }

    /// Loads a previously saved [`GsgpTree`] from JSON, reconstructing its shared DAG.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Io`] if the file cannot be read, or [`SlimError::Serialization`] if
    /// the JSON is malformed or describes an invalid DAG.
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

fn deserialize_dag_nodes<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Vec<SerializedGsgpNode>, D::Error> {
    deserialize_dag_nodes_with_limit(deserializer, MAX_DAG_NODES)
}

fn deserialize_dag_nodes_with_limit<'de, D: Deserializer<'de>>(
    deserializer: D,
    max_nodes: usize,
) -> std::result::Result<Vec<SerializedGsgpNode>, D::Error> {
    struct NodesVisitor {
        max_nodes: usize,
    }

    impl<'de> serde::de::Visitor<'de> for NodesVisitor {
        type Value = Vec<SerializedGsgpNode>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "a sequence of at most {} serialized GSGP DAG nodes",
                self.max_nodes
            )
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let hint = seq.size_hint().unwrap_or(0).min(1024).min(self.max_nodes);
            let mut nodes = Vec::with_capacity(hint);
            while let Some(item) = seq.next_element::<SerializedGsgpNode>()? {
                if nodes.len() >= self.max_nodes {
                    return Err(serde::de::Error::custom(format!(
                        "serialized GSGP DAG exceeds maximum of {} nodes",
                        self.max_nodes
                    )));
                }
                nodes.push(item);
            }
            Ok(nodes)
        }
    }

    deserializer.deserialize_seq(NodesVisitor { max_nodes })
}

#[derive(Debug, Serialize, Deserialize)]
struct SerializedGsgpDag {
    #[serde(deserialize_with = "deserialize_dag_nodes")]
    nodes: Vec<SerializedGsgpNode>,
    root: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct SerializedGsgpTree {
    dag: Option<SerializedGsgpDag>,
    nodes: usize,
    depth: usize,
    #[serde(default, with = "opt_f64_serde")]
    fitness: Option<f64>,
    #[serde(default, with = "opt_f64_serde")]
    test_fitness: Option<f64>,
    #[serde(default)]
    n_features: Option<usize>,
    #[serde(default)]
    clamped: bool,
}

impl Serialize for GsgpTree {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let dag = match &self.structure {
            Some(root) => Some(flatten_dag(root).map_err(serde::ser::Error::custom)?),
            None => None,
        };
        let wire = SerializedGsgpTree {
            dag,
            nodes: self.nodes,
            depth: self.depth,
            fitness: self.fitness,
            test_fitness: self.test_fitness,
            n_features: self.n_features,
            clamped: self.clamped,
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
        let (structure, nodes, depth) = match wire.dag {
            Some(dag) => {
                let root = rebuild_dag(dag).map_err(serde::de::Error::custom)?;
                let (recomputed_nodes, recomputed_depth) = compute_dag_size(&root);
                (Some(root), recomputed_nodes, recomputed_depth)
            }
            None => (None, wire.nodes, wire.depth),
        };
        Ok(Self {
            structure,
            train_semantics: Arc::new(Vec::new()),
            test_semantics: None,
            nodes,
            depth,
            fitness: wire.fitness,
            test_fitness: wire.test_fitness,
            n_features: wire.n_features,
            clamped: wire.clamped,
        })
    }
}

#[inline]
fn node_key(node: &Arc<GsgpNode>) -> usize {
    Arc::as_ptr(node) as usize
}

#[derive(Clone, Copy)]
enum DagParents {
    None,
    One(usize),
    Two(usize, usize),
}

struct DagPlan<'a> {
    order: Vec<&'a Arc<GsgpNode>>,
    parents: Vec<DagParents>,
    consumers: Vec<usize>,
}

fn build_dag_plan(root: &Arc<GsgpNode>) -> DagPlan<'_> {
    let mut visited: HashSet<usize, FxBuildHasher> = HashSet::with_hasher(FxBuildHasher::default());
    let mut id_of: HashMap<usize, usize, FxBuildHasher> =
        HashMap::with_hasher(FxBuildHasher::default());
    let mut order: Vec<&Arc<GsgpNode>> = Vec::new();
    let mut parents: Vec<DagParents> = Vec::new();
    let mut consumers: Vec<usize> = Vec::new();
    let mut stack: Vec<(&Arc<GsgpNode>, bool)> = vec![(root, false)];

    while let Some((node, expanded)) = stack.pop() {
        let key = node_key(node);
        if expanded {
            let id = order.len();
            id_of.insert(key, id);
            order.push(node);
            consumers.push(0);
            let p_ids = match node.as_ref() {
                GsgpNode::Base(_) => DagParents::None,
                GsgpNode::Crossover {
                    parent1, parent2, ..
                } => {
                    let p1 = id_of[&node_key(parent1)];
                    let p2 = id_of[&node_key(parent2)];
                    consumers[p1] += 1;
                    consumers[p2] += 1;
                    DagParents::Two(p1, p2)
                }
                GsgpNode::MutationTwoTrees { parent, .. }
                | GsgpNode::MutationOneTree { parent, .. } => {
                    let p = id_of[&node_key(parent)];
                    consumers[p] += 1;
                    DagParents::One(p)
                }
            };
            parents.push(p_ids);
            continue;
        }
        if !visited.insert(key) {
            continue;
        }
        stack.push((node, true));
        node.for_each_parent(|p| stack.push((p, false)));
    }

    DagPlan {
        order,
        parents,
        consumers,
    }
}

fn compute_dag_size(root: &Arc<GsgpNode>) -> (usize, usize) {
    let plan = build_dag_plan(root);
    let mut sizes: Vec<(usize, usize)> = Vec::with_capacity(plan.order.len());

    for (node, &p_ids) in plan.order.iter().zip(&plan.parents) {
        let size = match (node.as_ref(), p_ids) {
            (GsgpNode::Base(expr), DagParents::None) => {
                let (depth, nodes) = expr.depth_and_node_count();
                (nodes, depth)
            }
            (GsgpNode::Crossover { random_tree, .. }, DagParents::Two(p1, p2)) => {
                let (r_depth, r_nodes) = random_tree.depth_and_node_count();
                crossover_size(
                    sizes[p1].0,
                    sizes[p1].1,
                    sizes[p2].0,
                    sizes[p2].1,
                    r_nodes,
                    r_depth,
                )
            }
            (
                GsgpNode::MutationTwoTrees {
                    r1, r2, product, ..
                },
                DagParents::One(p),
            ) => {
                let (r1_depth, r1_nodes) = r1.depth_and_node_count();
                let (r2_depth, r2_nodes) = r2.depth_and_node_count();
                two_tree_mutation_size(
                    sizes[p].0, sizes[p].1, r1_nodes, r1_depth, r2_nodes, r2_depth, *product,
                )
            }
            (GsgpNode::MutationOneTree { r1, product, .. }, DagParents::One(p)) => {
                let (r1_depth, r1_nodes) = r1.depth_and_node_count();
                one_tree_mutation_size(sizes[p].0, sizes[p].1, r1_nodes, r1_depth, *product)
            }
            _ => unreachable!("DagParents variant matches GsgpNode variant"),
        };
        sizes.push(size);
    }

    *sizes.last().expect("DAG must contain root node")
}

#[derive(Clone, Copy)]
enum CompiledDagOp {
    Base {
        dst: usize,
        expr: CompiledSlice,
    },
    Crossover {
        p1: usize,
        p2: usize,
        dst: usize,
        r: CompiledSlice,
    },
    MutTwo {
        p: usize,
        dst: usize,
        r1: CompiledSlice,
        r2: CompiledSlice,
        same: bool,
        ms: f64,
        product: bool,
    },
    MutOne {
        p: usize,
        dst: usize,
        r1: CompiledSlice,
        ms: f64,
        product: bool,
    },
}

fn compile_dag_program(
    root: &Arc<GsgpNode>,
    n_cols: usize,
    scratch: &mut EvalScratch,
) -> Result<(Vec<CompiledDagOp>, usize, usize, usize, usize)> {
    let DagPlan {
        order,
        parents,
        mut consumers,
    } = build_dag_plan(root);
    let k = order.len();
    scratch.clear_ops();

    let mut compiled = Vec::with_capacity(k);
    let mut slot_of = vec![0usize; k];
    let mut free_slots: Vec<usize> = Vec::new();
    let mut num_slots = 0usize;
    let mut live = 0usize;
    let mut peak_live = 0usize;
    let mut max_expr_slots = 2usize;

    let alloc_slot = |free: &mut Vec<usize>, count: &mut usize| -> usize {
        if let Some(s) = free.pop() {
            s
        } else {
            let s = *count;
            *count += 1;
            s
        }
    };

    for (id, (&node, &p_ids)) in order.iter().zip(&parents).enumerate() {
        match (node.as_ref(), p_ids) {
            (GsgpNode::Base(expr), DagParents::None) => {
                let c = scratch.compile_append(expr, n_cols, false)?;
                max_expr_slots = max_expr_slots.max(c.stack_slots());
                let dst = alloc_slot(&mut free_slots, &mut num_slots);
                live += 1;
                slot_of[id] = dst;
                compiled.push(CompiledDagOp::Base { dst, expr: c });
            }
            (GsgpNode::Crossover { random_tree, .. }, DagParents::Two(p1_id, p2_id)) => {
                let cr = scratch.compile_append(random_tree, n_cols, true)?;
                max_expr_slots = max_expr_slots.max(cr.stack_slots());
                let s1 = slot_of[p1_id];
                let s2 = slot_of[p2_id];
                let dst = if p1_id == p2_id {
                    if consumers[p1_id] == 2 {
                        consumers[p1_id] = 0;
                        s1
                    } else {
                        consumers[p1_id] -= 2;
                        live += 1;
                        alloc_slot(&mut free_slots, &mut num_slots)
                    }
                } else if consumers[p1_id] == 1 {
                    consumers[p1_id] = 0;
                    consumers[p2_id] -= 1;
                    if consumers[p2_id] == 0 {
                        free_slots.push(s2);
                        live -= 1;
                    }
                    s1
                } else if consumers[p2_id] == 1 {
                    consumers[p2_id] = 0;
                    consumers[p1_id] -= 1;
                    s2
                } else {
                    consumers[p1_id] -= 1;
                    consumers[p2_id] -= 1;
                    live += 1;
                    alloc_slot(&mut free_slots, &mut num_slots)
                };
                slot_of[id] = dst;
                compiled.push(CompiledDagOp::Crossover {
                    p1: s1,
                    p2: s2,
                    dst,
                    r: cr,
                });
            }
            (
                GsgpNode::MutationTwoTrees {
                    r1,
                    r2,
                    ms,
                    product,
                    ..
                },
                DagParents::One(pid),
            ) => {
                let c1 = scratch.compile_append(r1, n_cols, true)?;
                let same = ExprKey::from_ref(r1) == ExprKey::from_ref(r2);
                let c2 = if same {
                    c1
                } else {
                    scratch.compile_append(r2, n_cols, true)?
                };
                max_expr_slots = max_expr_slots
                    .max(c1.stack_slots())
                    .max(c2.stack_slots() + 1);
                let sp = slot_of[pid];
                let dst = if consumers[pid] == 1 {
                    consumers[pid] = 0;
                    sp
                } else {
                    consumers[pid] -= 1;
                    live += 1;
                    alloc_slot(&mut free_slots, &mut num_slots)
                };
                slot_of[id] = dst;
                compiled.push(CompiledDagOp::MutTwo {
                    p: sp,
                    dst,
                    r1: c1,
                    r2: c2,
                    same,
                    ms: *ms,
                    product: *product,
                });
            }
            (
                GsgpNode::MutationOneTree {
                    r1, ms, product, ..
                },
                DagParents::One(pid),
            ) => {
                let c1 = scratch.compile_append(r1, n_cols, false)?;
                max_expr_slots = max_expr_slots.max(c1.stack_slots());
                let sp = slot_of[pid];
                let dst = if consumers[pid] == 1 {
                    consumers[pid] = 0;
                    sp
                } else {
                    consumers[pid] -= 1;
                    live += 1;
                    alloc_slot(&mut free_slots, &mut num_slots)
                };
                slot_of[id] = dst;
                compiled.push(CompiledDagOp::MutOne {
                    p: sp,
                    dst,
                    r1: c1,
                    ms: *ms,
                    product: *product,
                });
            }
            _ => unreachable!("DagParents variant matches GsgpNode variant"),
        }
        peak_live = peak_live.max(live);
    }

    let root_slot = slot_of[k - 1];
    Ok((compiled, num_slots, root_slot, peak_live, max_expr_slots))
}

#[inline(always)]
fn mix_xo_scalar(p1: f64, p2: f64, r: f64) -> f64 {
    if r == 0.0 {
        p2
    } else if r == 1.0 {
        p1
    } else {
        p1 * r + (1.0 - r) * p2
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_dag_range_scalar(
    compiled: &[CompiledDagOp],
    root_slot: usize,
    clamped: bool,
    ops: &[RpnOp],
    x: &Matrix,
    row_start: usize,
    dst_out: &mut [f64],
    dag_slots: &mut [AlignedTile],
    expr_stack: &mut [AlignedTile],
) {
    let mut offset = 0usize;
    while offset < dst_out.len() {
        let len = (dst_out.len() - offset).min(TILE);
        let start = row_start + offset;
        for &node_op in compiled {
            match node_op {
                CompiledDagOp::Base { dst, expr } => {
                    let s = eval_compiled_slice_readonly(expr, ops, x, start, len, expr_stack);
                    dag_slots[dst].0[..len].copy_from_slice(s);
                }
                CompiledDagOp::Crossover { p1, p2, dst, r } => {
                    let rt = eval_compiled_slice_into_tile(r, ops, x, start, len, expr_stack);
                    if !matches!(r, CompiledSlice::Const(_)) {
                        sigmoid_slice_in_place(rt);
                    }
                    let r_slice = &expr_stack[0].0[..len];
                    for (i, &rv) in r_slice.iter().enumerate() {
                        let v = mix_xo_scalar(dag_slots[p1].0[i], dag_slots[p2].0[i], rv);
                        dag_slots[dst].0[i] = if clamped {
                            v.clamp(CLAMP_MIN, CLAMP_MAX)
                        } else {
                            v
                        };
                    }
                }
                CompiledDagOp::MutTwo {
                    p,
                    dst,
                    r1,
                    r2,
                    same,
                    ms,
                    product,
                } => {
                    {
                        let t1 = eval_compiled_slice_into_tile(r1, ops, x, start, len, expr_stack);
                        if !matches!(r1, CompiledSlice::Const(_)) {
                            sigmoid_slice_in_place(t1);
                        }
                    }
                    if same {
                        let s1 = &expr_stack[0].0[..len];
                        for (i, &s1v) in s1.iter().enumerate() {
                            let pv = dag_slots[p].0[i];
                            let diff = if s1v.is_finite() { 0.0 } else { f64::NAN };
                            let sc = ms * diff;
                            let v = if product { pv * (1.0 + sc) } else { pv + sc };
                            dag_slots[dst].0[i] = if clamped {
                                v.clamp(CLAMP_MIN, CLAMP_MAX)
                            } else {
                                v
                            };
                        }
                    } else {
                        let (slot0, rest) = expr_stack.split_at_mut(1);
                        let t2 = eval_compiled_slice_into_tile(r2, ops, x, start, len, rest);
                        if !matches!(r2, CompiledSlice::Const(_)) {
                            sigmoid_slice_in_place(t2);
                        }
                        let s1 = &slot0[0].0[..len];
                        let s2 = &rest[0].0[..len];
                        for i in 0..len {
                            let pv = dag_slots[p].0[i];
                            let sc = ms * (s1[i] - s2[i]);
                            let v = if product { pv * (1.0 + sc) } else { pv + sc };
                            dag_slots[dst].0[i] = if clamped {
                                v.clamp(CLAMP_MIN, CLAMP_MAX)
                            } else {
                                v
                            };
                        }
                    }
                }
                CompiledDagOp::MutOne {
                    p,
                    dst,
                    r1,
                    ms,
                    product,
                } => {
                    let s1 = eval_compiled_slice_readonly(r1, ops, x, start, len, expr_stack);
                    for (i, &s1v) in s1.iter().enumerate() {
                        let pv = dag_slots[p].0[i];
                        let sc = ms * (1.0 - 2.0 / (1.0 + s1v.abs()));
                        let v = if product { pv * (1.0 + sc) } else { pv + sc };
                        dag_slots[dst].0[i] = if clamped {
                            v.clamp(CLAMP_MIN, CLAMP_MAX)
                        } else {
                            v
                        };
                    }
                }
            }
        }
        dst_out[offset..offset + len].copy_from_slice(&dag_slots[root_slot].0[..len]);
        offset += len;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_dag_range_avx2(
    compiled: &[CompiledDagOp],
    root_slot: usize,
    clamped: bool,
    ops: &[RpnOp],
    x: &Matrix,
    row_start: usize,
    dst_out: &mut [f64],
    dag_slots: &mut [AlignedTile],
    expr_stack: &mut [AlignedTile],
) {
    let mut offset = 0usize;
    while offset < dst_out.len() {
        let len = (dst_out.len() - offset).min(TILE);
        let start = row_start + offset;
        for &node_op in compiled {
            match node_op {
                CompiledDagOp::Base { dst, expr } => {
                    let s = eval_compiled_slice_readonly_avx2(expr, ops, x, start, len, expr_stack);
                    dag_slots[dst].0[..len].copy_from_slice(s);
                }
                CompiledDagOp::Crossover { p1, p2, dst, r } => {
                    let rt = eval_compiled_slice_into_tile_avx2(r, ops, x, start, len, expr_stack);
                    if !matches!(r, CompiledSlice::Const(_)) {
                        sigmoid_slice_avx2_fma(rt);
                    }
                    let slots_ptr = dag_slots.as_mut_ptr();
                    let p1_ptr = std::ptr::addr_of!((*slots_ptr.add(p1)).0) as *const f64;
                    let p2_ptr = std::ptr::addr_of!((*slots_ptr.add(p2)).0) as *const f64;
                    let dst_ptr = std::ptr::addr_of_mut!((*slots_ptr.add(dst)).0) as *mut f64;
                    if clamped {
                        crossover_tile_avx2::<true>(
                            p1_ptr,
                            p2_ptr,
                            expr_stack[0].0.as_ptr(),
                            dst_ptr,
                            len,
                        );
                    } else {
                        crossover_tile_avx2::<false>(
                            p1_ptr,
                            p2_ptr,
                            expr_stack[0].0.as_ptr(),
                            dst_ptr,
                            len,
                        );
                    }
                }
                CompiledDagOp::MutTwo {
                    p,
                    dst,
                    r1,
                    r2,
                    same,
                    ms,
                    product,
                } => {
                    {
                        let t1 =
                            eval_compiled_slice_into_tile_avx2(r1, ops, x, start, len, expr_stack);
                        if !matches!(r1, CompiledSlice::Const(_)) {
                            sigmoid_slice_avx2_fma(t1);
                        }
                    }
                    let (r1_ptr, r2_ptr) = if same {
                        (expr_stack[0].0.as_ptr(), expr_stack[0].0.as_ptr())
                    } else {
                        let (slot0, rest) = expr_stack.split_at_mut(1);
                        let t2 = eval_compiled_slice_into_tile_avx2(r2, ops, x, start, len, rest);
                        if !matches!(r2, CompiledSlice::Const(_)) {
                            sigmoid_slice_avx2_fma(t2);
                        }
                        (slot0[0].0.as_ptr(), rest[0].0.as_ptr())
                    };
                    let slots_ptr = dag_slots.as_mut_ptr();
                    let p_ptr = std::ptr::addr_of!((*slots_ptr.add(p)).0) as *const f64;
                    let dst_ptr = std::ptr::addr_of_mut!((*slots_ptr.add(dst)).0) as *mut f64;
                    match (product, clamped) {
                        (true, true) => two_tree_tile_avx2::<true, true>(
                            p_ptr, r1_ptr, r2_ptr, ms, dst_ptr, len,
                        ),
                        (true, false) => two_tree_tile_avx2::<true, false>(
                            p_ptr, r1_ptr, r2_ptr, ms, dst_ptr, len,
                        ),
                        (false, true) => two_tree_tile_avx2::<false, true>(
                            p_ptr, r1_ptr, r2_ptr, ms, dst_ptr, len,
                        ),
                        (false, false) => two_tree_tile_avx2::<false, false>(
                            p_ptr, r1_ptr, r2_ptr, ms, dst_ptr, len,
                        ),
                    }
                }
                CompiledDagOp::MutOne {
                    p,
                    dst,
                    r1,
                    ms,
                    product,
                } => {
                    let s1 = eval_compiled_slice_readonly_avx2(r1, ops, x, start, len, expr_stack);
                    let slots_ptr = dag_slots.as_mut_ptr();
                    let p_ptr = std::ptr::addr_of!((*slots_ptr.add(p)).0) as *const f64;
                    let dst_ptr = std::ptr::addr_of_mut!((*slots_ptr.add(dst)).0) as *mut f64;
                    match (product, clamped) {
                        (true, true) => {
                            one_tree_tile_avx2::<true, true>(p_ptr, s1.as_ptr(), ms, dst_ptr, len)
                        }
                        (true, false) => {
                            one_tree_tile_avx2::<true, false>(p_ptr, s1.as_ptr(), ms, dst_ptr, len)
                        }
                        (false, true) => {
                            one_tree_tile_avx2::<false, true>(p_ptr, s1.as_ptr(), ms, dst_ptr, len)
                        }
                        (false, false) => {
                            one_tree_tile_avx2::<false, false>(p_ptr, s1.as_ptr(), ms, dst_ptr, len)
                        }
                    }
                }
            }
        }
        dst_out[offset..offset + len].copy_from_slice(&dag_slots[root_slot].0[..len]);
        offset += len;
    }
}

#[cfg(test)]
fn predict_dag_with_stats(
    root: &Arc<GsgpNode>,
    x: &Matrix,
    scratch: &mut EvalScratch,
    clamped: bool,
) -> Result<(Vec<f64>, usize)> {
    predict_dag_with_stats_pool(root, x, scratch, clamped, None)
}

fn predict_dag_with_stats_pool(
    root: &Arc<GsgpNode>,
    x: &Matrix,
    scratch: &mut EvalScratch,
    clamped: bool,
    pool: Option<&rayon::ThreadPool>,
) -> Result<(Vec<f64>, usize)> {
    let n_rows = x.n_rows();
    let (compiled, num_slots, root_slot, peak_live, max_expr_slots) =
        compile_dag_program(root, x.n_cols(), scratch)?;
    if n_rows == 0 {
        return Ok((Vec::new(), peak_live));
    }

    let mut out = vec![0.0_f64; n_rows];
    if let Some(tp) = pool.filter(|_| n_rows >= PARALLEL_PREDICT_MIN_ROWS) {
        let (ops, _) = scratch.ops_and_stack();
        let compiled_ref = compiled.as_slice();
        tp.install(|| {
            out.par_chunks_mut(PARALLEL_PREDICT_CHUNK)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            vec![AlignedTile([0.0; TILE]); num_slots],
                            vec![AlignedTile([0.0; TILE]); max_expr_slots],
                        )
                    },
                    |(dag_slots, expr_stack), (chunk_idx, dst_chunk)| {
                        let row_start = chunk_idx * PARALLEL_PREDICT_CHUNK;
                        #[cfg(target_arch = "x86_64")]
                        if has_avx2_fma() {
                            // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
                            unsafe {
                                eval_dag_range_avx2(
                                    compiled_ref,
                                    root_slot,
                                    clamped,
                                    ops,
                                    x,
                                    row_start,
                                    dst_chunk,
                                    dag_slots,
                                    expr_stack,
                                );
                            }
                            return;
                        }
                        eval_dag_range_scalar(
                            compiled_ref,
                            root_slot,
                            clamped,
                            ops,
                            x,
                            row_start,
                            dst_chunk,
                            dag_slots,
                            expr_stack,
                        );
                    },
                );
        });
        return Ok((out, peak_live));
    }

    scratch.ensure_tile_stack_pub(max_expr_slots);
    let (ops, expr_stack) = scratch.ops_and_stack();
    let mut dag_slots = vec![AlignedTile([0.0; TILE]); num_slots];
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime CPU feature detection confirmed AVX2+FMA.
        unsafe {
            eval_dag_range_avx2(
                &compiled,
                root_slot,
                clamped,
                ops,
                x,
                0,
                &mut out,
                &mut dag_slots,
                expr_stack,
            );
        }
        return Ok((out, peak_live));
    }
    eval_dag_range_scalar(
        &compiled,
        root_slot,
        clamped,
        ops,
        x,
        0,
        &mut out,
        &mut dag_slots,
        expr_stack,
    );
    Ok((out, peak_live))
}

fn count_dag_nodes(root: &Arc<GsgpNode>) -> usize {
    count_dag_nodes_ref(root.as_ref())
}

fn count_dag_nodes_ref(root: &GsgpNode) -> usize {
    let mut visited: HashSet<usize, FxBuildHasher> = HashSet::with_hasher(FxBuildHasher::default());
    let mut stack: Vec<&GsgpNode> = vec![root];
    while let Some(node) = stack.pop() {
        if !visited.insert(std::ptr::from_ref(node) as usize) {
            continue;
        }
        node.for_each_parent(|p| stack.push(p.as_ref()));
    }
    visited.len()
}

fn validate_finite_ms(ms: f64) -> std::result::Result<(), String> {
    if !ms.is_finite() {
        return Err(format!("GSGP mutation step ms must be finite, got {ms}"));
    }
    Ok(())
}

fn serialize_dag_node(
    node: &GsgpNode,
    index_map: &HashMap<usize, usize, FxBuildHasher>,
) -> std::result::Result<SerializedGsgpNode, String> {
    match node {
        GsgpNode::Base(expr) => Ok(SerializedGsgpNode::Base(expr.clone())),
        GsgpNode::Crossover {
            parent1,
            parent2,
            random_tree,
        } => Ok(SerializedGsgpNode::Crossover {
            parent1: index_map[&node_key(parent1)],
            parent2: index_map[&node_key(parent2)],
            random_tree: random_tree.clone(),
        }),
        GsgpNode::MutationTwoTrees {
            parent,
            r1,
            r2,
            ms,
            product,
        } => {
            validate_finite_ms(*ms)?;
            Ok(SerializedGsgpNode::MutationTwoTrees {
                parent: index_map[&node_key(parent)],
                r1: r1.clone(),
                r2: r2.clone(),
                ms: *ms,
                product: *product,
            })
        }
        GsgpNode::MutationOneTree {
            parent,
            r1,
            ms,
            product,
        } => {
            validate_finite_ms(*ms)?;
            Ok(SerializedGsgpNode::MutationOneTree {
                parent: index_map[&node_key(parent)],
                r1: r1.clone(),
                ms: *ms,
                product: *product,
            })
        }
    }
}

fn flatten_dag(root: &Arc<GsgpNode>) -> std::result::Result<SerializedGsgpDag, String> {
    let mut index_map: HashMap<usize, usize, FxBuildHasher> =
        HashMap::with_hasher(FxBuildHasher::default());
    let mut nodes: Vec<SerializedGsgpNode> = Vec::new();
    let mut stack: Vec<(&Arc<GsgpNode>, bool)> = vec![(root, false)];

    while let Some((node, expanded)) = stack.pop() {
        let key = node_key(node);
        if index_map.contains_key(&key) {
            continue;
        }
        if !expanded {
            stack.push((node, true));
            node.for_each_parent(|p| {
                if !index_map.contains_key(&node_key(p)) {
                    stack.push((p, false));
                }
            });
            continue;
        }

        let serialized = serialize_dag_node(node, &index_map)?;
        let idx = nodes.len();
        nodes.push(serialized);
        index_map.insert(key, idx);
    }

    Ok(SerializedGsgpDag {
        nodes,
        root: index_map[&node_key(root)],
    })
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
        } => {
            validate_finite_ms(ms)?;
            Ok(GsgpNode::MutationTwoTrees {
                parent: get_prior_node(built, parent, idx)?,
                r1,
                r2,
                ms,
                product,
            })
        }
        SerializedGsgpNode::MutationOneTree {
            parent,
            r1,
            ms,
            product,
        } => {
            validate_finite_ms(ms)?;
            Ok(GsgpNode::MutationOneTree {
                parent: get_prior_node(built, parent, idx)?,
                r1,
                ms,
                product,
            })
        }
    }
}

fn rebuild_dag(dag: SerializedGsgpDag) -> std::result::Result<Arc<GsgpNode>, String> {
    if dag.nodes.is_empty() {
        return Err("serialized GSGP DAG cannot be empty".into());
    }
    if dag.nodes.len() > MAX_DAG_NODES {
        return Err(format!(
            "serialized GSGP DAG length {} exceeds maximum of {MAX_DAG_NODES} nodes",
            dag.nodes.len()
        ));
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

    fn build_diamond_dag(layers: usize) -> Arc<GsgpNode> {
        let mut prev_a = Arc::new(GsgpNode::Base(ExprNode::Terminal(0)));
        let mut prev_b = Arc::new(GsgpNode::Base(ExprNode::Terminal(1)));
        for _ in 0..layers {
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
        prev_a
    }

    #[test]
    fn crossover_counts_both_sigmoids_in_expanded_expression() {
        // x0 * sigmoid(0) + x1 * (1 - sigmoid(0)) has five leaves and six operators.
        let tree = GsgpTree::from_node(build_diamond_dag(1), Some(2));
        assert_eq!((tree.nodes, tree.depth), (11, 5));
        let mut saved = serde_json::to_value(&tree).unwrap();
        saved["nodes"] = 9.into();
        saved["depth"] = 4.into();
        let restored: GsgpTree = serde_json::from_value(saved).unwrap();
        assert_eq!((restored.nodes, restored.depth), (11, 5));

        let saturated = GsgpTree::from_node(build_diamond_dag(usize::BITS as usize), Some(2));
        assert_eq!(saturated.nodes, usize::MAX);
    }

    #[test]
    fn shared_crossover_dag_predicts_and_serializes_in_linear_size() {
        let x = Matrix::from_rows(&[vec![1.0, 2.0], vec![-1.0, 0.5], vec![3.0, -2.0]]).unwrap();
        // 40-layer diamond DAG: naive tree expansion would visit 2^40 (~1e12) nodes.
        let root_node = build_diamond_dag(40);
        let mut tree = GsgpTree::from_node(root_node, Some(2));
        tree.fitness = Some(0.0);

        // 2 base nodes + 2 * 40 - 1 reachable crossover nodes = 81 unique DAG nodes.
        // The first layer reaches depth 5 through the sigmoid, then each layer adds 2.
        assert_eq!(tree.dag_node_count(), 81);
        assert_eq!(tree.depth, 83);

        // Debug and PartialEq must finish in O(|DAG|) without exponential expansion.
        let dbg = format!("{tree:?}");
        assert!(
            dbg.contains("dag_nodes: 81"),
            "unexpected Debug output: {dbg}"
        );
        assert!(
            dbg.len() < 2_000,
            "Debug output unexpectedly large: {}",
            dbg.len()
        );

        // sigmoid(0.0) == 0.5 => exact average of x0 and x1 at every layer.
        let root = tree.structure.as_ref().unwrap();
        let mut scratch = EvalScratch::new();
        let (preds, peak_live) = predict_dag_with_stats(root, &x, &mut scratch, false).unwrap();
        approx_eq_slice(&preds, &[1.5, -0.25, 0.5], 1e-12);
        // Evicting consumed intermediates keeps peak live memo entries O(width), not O(|DAG|).
        assert!(
            peak_live <= 3,
            "expected memo eviction to bound peak live entries <= 3, got {peak_live}"
        );

        let json = serde_json::to_string(&tree).unwrap();
        assert!(
            json.len() < 20_000,
            "DAG JSON unexpectedly large: {}",
            json.len()
        );
        let restored: GsgpTree = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.dag_node_count(), 81);
        assert_eq!(restored, tree);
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
        let mut scratch = EvalScratch::new();
        let (preds, peak_live) = predict_dag_with_stats(&self_xo, &x, &mut scratch, false).unwrap();
        approx_eq_slice(&preds, &[3.0, -5.0], 1e-12);
        assert_eq!(peak_live, 1);
    }

    #[test]
    fn deep_mutation_chain_predicts_debugs_compares_and_drops_without_stack_overflow() {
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

        let dbg = format!("{node:?}");
        assert!(dbg.contains("dag_nodes: 3001"));
        assert_eq!(node.as_ref(), node.as_ref());

        let mut scratch = EvalScratch::new();
        let (preds, peak_live) = predict_dag_with_stats(&node, &x, &mut scratch, false).unwrap();
        approx_eq_slice(&preds, &[2.0, -1.0], 1e-12);
        assert_eq!(peak_live, 1);
        drop(node);
    }

    #[test]
    fn partial_eq_respects_nan_and_structural_differences() {
        let base = Arc::new(GsgpNode::Base(ExprNode::Terminal(0)));
        let nan_node = Arc::new(GsgpNode::MutationOneTree {
            parent: Arc::clone(&base),
            r1: ExprNode::Constant(1.0),
            ms: f64::NAN,
            product: false,
        });
        assert_ne!(nan_node.as_ref(), nan_node.as_ref());

        let a = build_diamond_dag(10);
        let b = Arc::new(GsgpNode::MutationOneTree {
            parent: Arc::clone(&a),
            r1: ExprNode::Constant(2.0),
            ms: 0.25,
            product: false,
        });
        assert_ne!(a.as_ref(), b.as_ref());
    }

    #[test]
    fn deserialize_recomputes_nodes_and_depth_ignoring_corrupt_wire_metadata() {
        let base = Arc::new(GsgpNode::Base(ExprNode::Terminal(0)));
        let mutated = Arc::new(GsgpNode::MutationTwoTrees {
            parent: base,
            r1: ExprNode::Constant(1.0),
            r2: ExprNode::Constant(2.0),
            ms: 0.5,
            product: true,
        });
        let expected = GsgpTree::from_node(Arc::clone(&mutated), Some(3));
        // Base(1, 1) + ProductTwoTrees(r1=(1,1), r2=(1,1)): nodes = 1+1+1+8 = 11, depth = max(2, 6, 6) = 6.
        assert_eq!(expected.nodes, 11);
        assert_eq!(expected.depth, 6);

        let corrupt = SerializedGsgpTree {
            dag: Some(flatten_dag(&mutated).unwrap()),
            nodes: 999_999,
            depth: 1,
            fitness: Some(f64::INFINITY),
            test_fitness: Some(f64::NAN),
            n_features: Some(3),
            clamped: false,
        };
        let json = serde_json::to_string(&corrupt).unwrap();
        let restored: GsgpTree = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.nodes, expected.nodes);
        assert_eq!(restored.depth, expected.depth);
        assert_eq!(restored.fitness, Some(f64::INFINITY));
        assert!(restored.test_fitness.unwrap().is_nan());
        assert_eq!(restored.n_features, Some(3));
    }

    #[test]
    fn serde_rejects_non_finite_ms_on_serialize_and_deserialize() {
        let base = Arc::new(GsgpNode::Base(ExprNode::Terminal(0)));
        for bad_ms in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut1 = GsgpTree::from_node(
                Arc::new(GsgpNode::MutationOneTree {
                    parent: Arc::clone(&base),
                    r1: ExprNode::Constant(1.0),
                    ms: bad_ms,
                    product: false,
                }),
                None,
            );
            assert!(serde_json::to_string(&mut1).is_err());

            let mut2 = GsgpTree::from_node(
                Arc::new(GsgpNode::MutationTwoTrees {
                    parent: Arc::clone(&base),
                    r1: ExprNode::Constant(1.0),
                    r2: ExprNode::Constant(2.0),
                    ms: bad_ms,
                    product: true,
                }),
                None,
            );
            assert!(serde_json::to_string(&mut2).is_err());
        }

        // Direct validation on deserialize path (JSON cannot encode NaN/Inf numbers directly,
        // but deserialize_dag_node guards any Deserializer that yields non-finite f64).
        let built = [base];
        assert!(deserialize_dag_node(
            SerializedGsgpNode::MutationOneTree {
                parent: 0,
                r1: ExprNode::Constant(1.0),
                ms: f64::NAN,
                product: false,
            },
            &built,
            1,
        )
        .is_err());
        assert!(deserialize_dag_node(
            SerializedGsgpNode::MutationTwoTrees {
                parent: 0,
                r1: ExprNode::Constant(1.0),
                r2: ExprNode::Constant(2.0),
                ms: f64::INFINITY,
                product: false,
            },
            &built,
            1,
        )
        .is_err());
    }

    #[test]
    fn predict_validates_n_features_when_present() {
        let x2 = Matrix::from_rows(&[vec![1.0, 2.0]]).unwrap();
        let x3 = Matrix::from_rows(&[vec![1.0, 2.0, 3.0]]).unwrap();
        let tree = GsgpTree::from_node(Arc::new(GsgpNode::Base(ExprNode::Terminal(0))), Some(2));
        assert_eq!(tree.predict(&x2).unwrap(), vec![1.0]);
        assert!(matches!(
            tree.predict(&x3),
            Err(SlimError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn deserialize_rejects_malformed_cyclic_and_oversized_dag() {
        let bad_empty = serde_json::to_string(&SerializedGsgpTree {
            dag: Some(SerializedGsgpDag {
                nodes: Vec::new(),
                root: 0,
            }),
            nodes: 0,
            depth: 0,
            fitness: None,
            test_fitness: None,
            n_features: None,
            clamped: false,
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
            n_features: None,
            clamped: false,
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
            n_features: None,
            clamped: false,
        })
        .unwrap();
        assert!(serde_json::from_str::<GsgpTree>(&bad_root).is_err());

        // Bounded streaming SeqAccess rejects oversized DAG node tables before full allocation.
        let five_nodes_json = serde_json::to_string(&vec![
            SerializedGsgpNode::Base(ExprNode::Constant(1.0)),
            SerializedGsgpNode::Base(ExprNode::Constant(2.0)),
            SerializedGsgpNode::Base(ExprNode::Constant(3.0)),
            SerializedGsgpNode::Base(ExprNode::Constant(4.0)),
            SerializedGsgpNode::Base(ExprNode::Constant(5.0)),
        ])
        .unwrap();
        let mut de = serde_json::Deserializer::from_str(&five_nodes_json);
        assert!(deserialize_dag_nodes_with_limit(&mut de, 4).is_err());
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

        let mut scratch = EvalScratch::new();
        let (dag_out, _) = predict_dag_with_stats(&m1, &x, &mut scratch, false).unwrap();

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
