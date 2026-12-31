use super::block::{
    aggregate_arc_semantics, aggregate_unclamped_and_eval_into, clamp_into,
    combine_unclamped_and_eval, dual_aggregate_without_and_eval, eval_clamped_slice,
    predict_blocks_tiled, subtract_unclamped_and_eval_into, AggTarget, SlimBlock,
};
use crate::algorithms::common::BufferPool;
use crate::fitness::{evaluate_fitness, PreparedMetric};
use crate::fs_io::{load_json, save_json_atomic};
use crate::selection::compare_best_first;
use crate::tree::{EvalScratch, ExprNode};
use crate::types::{FitnessMetric, Matrix, Result, SlimError, SlimOperator, SlimVersion};
use crate::utils::{check_matching_samples, check_n_features};
use serde::{Deserialize, Serialize, Serializer};
use std::path::Path;
use std::sync::Arc;

const FAST_DEFLATE_MIN_SIZE: usize = 5;
const MAX_DEFLATES_SINCE_REFOLD: u8 = 32;

fn clone_without<T: Clone>(slice: &[T], remove_idx: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(slice.len() - 1);
    out.extend_from_slice(&slice[..remove_idx]);
    out.extend_from_slice(&slice[remove_idx + 1..]);
    out
}

pub(super) fn compute_individual_nodes(nodes_collection: &[usize]) -> usize {
    nodes_collection
        .iter()
        .fold(0usize, |acc, &n| acc.saturating_add(n))
        .saturating_add(nodes_collection.len().saturating_sub(1))
}

pub(super) fn compute_individual_depth(depth_collection: &[usize]) -> usize {
    if depth_collection.is_empty() {
        return 0;
    }
    let size = depth_collection.len() as i128;
    let max_adjusted = depth_collection
        .iter()
        .enumerate()
        .map(|(i, &d)| {
            if i == 0 {
                d as i128
            } else {
                (d as i128) - ((i as i128) - 1)
            }
        })
        .max()
        .unwrap_or(0);
    let total = max_adjusted + (size - 1);
    if total <= 0 {
        0
    } else {
        usize::try_from(total).unwrap_or(usize::MAX)
    }
}

fn serialize_arc_blocks<S>(
    blocks: &Option<Vec<Arc<SlimBlock>>>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error>
where
    S: Serializer,
{
    match blocks {
        Some(list) => {
            let refs: Vec<&SlimBlock> = list.iter().map(Arc::as_ref).collect();
            Some(refs).serialize(serializer)
        }
        None => None::<Vec<&SlimBlock>>.serialize(serializer),
    }
}

#[derive(Deserialize)]
struct RawSlimIndividual {
    version: SlimVersion,
    blocks: Option<Vec<SlimBlock>>,
    #[serde(default)]
    size: usize,
    #[serde(default)]
    nodes_collection: Vec<usize>,
    #[serde(default)]
    nodes_count: usize,
    #[serde(default)]
    depth_collection: Vec<usize>,
    #[serde(default)]
    depth: usize,
    #[serde(default)]
    n_features: Option<usize>,
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    fitness: Option<f64>,
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    test_fitness: Option<f64>,
}

fn check_delta_operator(version: SlimVersion, idx: usize, operator: SlimOperator) -> Result<()> {
    if operator != version.operator() {
        return Err(SlimError::InvalidInput(format!(
            "block {idx} operator {:?} does not match {version} operator {:?}",
            operator,
            version.operator()
        )));
    }
    Ok(())
}

fn check_delta_ms(idx: usize, ms: f64) -> Result<()> {
    if !ms.is_finite() {
        return Err(SlimError::InvalidInput(format!(
            "block {idx} mutation step ms must be finite, got {ms}"
        )));
    }
    Ok(())
}

fn validate_delta_block(version: SlimVersion, idx: usize, block: &SlimBlock) -> Result<()> {
    match block {
        SlimBlock::Base(_) => Err(SlimError::InvalidInput(format!(
            "block {idx} cannot be SlimBlock::Base; only block 0 may be a base tree"
        ))),
        SlimBlock::TwoTreeDelta { operator, ms, .. } => {
            if !version.two_trees() {
                return Err(SlimError::InvalidInput(format!(
                    "block {idx} is TwoTreeDelta, incompatible with {version}"
                )));
            }
            check_delta_operator(version, idx, *operator)?;
            check_delta_ms(idx, *ms)
        }
        SlimBlock::OneTreeDelta {
            operator,
            sigmoid,
            ms,
            ..
        } => {
            if version.two_trees() {
                return Err(SlimError::InvalidInput(format!(
                    "block {idx} is OneTreeDelta, incompatible with {version}"
                )));
            }
            check_delta_operator(version, idx, *operator)?;
            if *sigmoid != version.uses_sigmoid() {
                return Err(SlimError::InvalidInput(format!(
                    "block {idx} sigmoid flag ({sigmoid}) does not match {version} ({})",
                    version.uses_sigmoid()
                )));
            }
            check_delta_ms(idx, *ms)
        }
    }
}

fn validate_blocks_for_version(version: SlimVersion, blocks: &[SlimBlock]) -> Result<()> {
    if blocks.is_empty() {
        return Err(SlimError::InvalidInput(
            "SLIM individual blocks cannot be empty".into(),
        ));
    }
    if !matches!(blocks[0], SlimBlock::Base(_)) {
        return Err(SlimError::InvalidInput(
            "block 0 of SLIM individual must be SlimBlock::Base".into(),
        ));
    }
    for (idx, block) in blocks.iter().enumerate().skip(1) {
        validate_delta_block(version, idx, block)?;
    }
    Ok(())
}

fn from_raw_with_blocks(raw: RawSlimIndividual, blocks: Vec<SlimBlock>) -> Result<SlimIndividual> {
    let mut individual = SlimIndividual::try_from_blocks(raw.version, blocks)?;
    individual.n_features = raw.n_features;
    individual.fitness = raw.fitness;
    individual.test_fitness = raw.test_fitness;
    Ok(individual)
}

fn from_raw_without_blocks(raw: RawSlimIndividual) -> Result<SlimIndividual> {
    if raw.size == 0 {
        return Err(SlimError::InvalidInput(
            "SLIM individual size must be at least 1".into(),
        ));
    }
    if raw.nodes_collection.len() != raw.size {
        return Err(SlimError::InvalidInput(format!(
            "nodes_collection length ({}) must equal size ({})",
            raw.nodes_collection.len(),
            raw.size
        )));
    }
    if raw.depth_collection.len() != raw.size {
        return Err(SlimError::InvalidInput(format!(
            "depth_collection length ({}) must equal size ({})",
            raw.depth_collection.len(),
            raw.size
        )));
    }
    let mut individual = SlimIndividual::from_parts(
        raw.version,
        None,
        raw.nodes_collection,
        raw.depth_collection,
        Vec::new(),
        None,
        None,
    );
    individual.n_features = raw.n_features;
    individual.fitness = raw.fitness;
    individual.test_fitness = raw.test_fitness;
    Ok(individual)
}

impl TryFrom<RawSlimIndividual> for SlimIndividual {
    type Error = SlimError;

    fn try_from(mut raw: RawSlimIndividual) -> Result<Self> {
        let _ = (raw.nodes_count, raw.depth);
        match raw.blocks.take() {
            Some(blocks) => from_raw_with_blocks(raw, blocks),
            None => from_raw_without_blocks(raw),
        }
    }
}

/// Individual in SLIM-GSGP, composed of a base GP tree followed by semantic delta blocks.
///
/// Structural equality ([`PartialEq`]) compares public structural and fitness fields only,
/// excluding transient `#[serde(skip)]` cached semantics so a saved and reloaded individual
/// compares equal to the original when serialized floats roundtrip identically.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "RawSlimIndividual")]
pub struct SlimIndividual {
    /// SLIM-GSGP variant governing block aggregation and delta block structure.
    pub version: SlimVersion,
    /// Ordered structural blocks (`[Base, Delta, ...]`), or `None` when `reconstruct` is `false`.
    #[serde(serialize_with = "serialize_arc_blocks")]
    pub blocks: Option<Vec<Arc<SlimBlock>>>,
    /// Number of blocks in the individual (`>= 1`).
    pub size: usize,
    /// Per-block node counts matching each entry in `blocks`.
    pub nodes_collection: Vec<usize>,
    /// Total node count across all blocks plus `(size - 1)` aggregation nodes.
    pub nodes_count: usize,
    /// Per-block depths matching each entry in `blocks`.
    pub depth_collection: Vec<usize>,
    /// Effective tree depth accounting for nested block aggregation.
    pub depth: usize,
    /// Expected number of input features validated by [`Self::predict`], if known.
    #[serde(default)]
    pub n_features: Option<usize>,
    /// Training fitness score, if evaluated.
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub fitness: Option<f64>,
    /// Test fitness score, if evaluated.
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub test_fitness: Option<f64>,
    #[serde(skip)]
    train_semantics: Vec<Arc<Vec<f64>>>,
    #[serde(skip)]
    train_agg: Option<Arc<Vec<f64>>>,
    #[serde(skip)]
    test_semantics: Option<Vec<Arc<Vec<f64>>>>,
    #[serde(skip)]
    deflates_since_refold: u8,
}

impl PartialEq for SlimIndividual {
    fn eq(&self, other: &Self) -> bool {
        self.version == other.version
            && self.blocks == other.blocks
            && self.size == other.size
            && self.nodes_collection == other.nodes_collection
            && self.nodes_count == other.nodes_count
            && self.depth_collection == other.depth_collection
            && self.depth == other.depth
            && self.n_features == other.n_features
            && self.fitness == other.fitness
            && self.test_fitness == other.test_fitness
    }
}

/// Evaluated delta block payload passed to [`SlimIndividual::with_inflated_block`].
pub(super) struct InflatedBlock {
    pub(super) block: SlimBlock,
    pub(super) train_sem: Vec<f64>,
    pub(super) test_sem: Option<Vec<f64>>,
}

impl SlimIndividual {
    pub(super) fn from_parts(
        version: SlimVersion,
        blocks: Option<Vec<Arc<SlimBlock>>>,
        nodes_collection: Vec<usize>,
        depth_collection: Vec<usize>,
        train_semantics: Vec<Arc<Vec<f64>>>,
        train_agg: Option<Arc<Vec<f64>>>,
        test_semantics: Option<Vec<Arc<Vec<f64>>>>,
    ) -> Self {
        let size = nodes_collection.len();
        let nodes_count = compute_individual_nodes(&nodes_collection);
        let depth = compute_individual_depth(&depth_collection);
        Self {
            version,
            blocks,
            size,
            nodes_collection,
            nodes_count,
            depth_collection,
            depth,
            n_features: None,
            fitness: None,
            test_fitness: None,
            train_semantics,
            train_agg,
            test_semantics,
            deflates_since_refold: 0,
        }
    }

    /// Constructs a [`SlimIndividual`] from explicit structural blocks without validating
    /// block invariants.
    ///
    /// Prefer [`Self::try_from_blocks`] when constructing individuals from untrusted or
    /// user-supplied blocks.
    #[must_use]
    pub fn from_blocks(version: SlimVersion, blocks: Vec<SlimBlock>) -> Self {
        let arc_blocks: Vec<Arc<SlimBlock>> = blocks.into_iter().map(Arc::new).collect();
        let mut nodes_collection = Vec::with_capacity(arc_blocks.len());
        let mut depth_collection = Vec::with_capacity(arc_blocks.len());
        for block in &arc_blocks {
            let (d, n) = block.depth_and_node_count();
            depth_collection.push(d);
            nodes_collection.push(n);
        }
        Self::from_parts(
            version,
            Some(arc_blocks),
            nodes_collection,
            depth_collection,
            Vec::new(),
            None,
            None,
        )
    }

    /// Validates block invariants against `version` and constructs a [`SlimIndividual`].
    ///
    /// Enforces that `blocks` is non-empty, block 0 is [`SlimBlock::Base`], and every
    /// subsequent block matches `version.operator()`, `version.uses_sigmoid()`,
    /// `version.two_trees()`, and has a finite mutation step `ms`.
    pub fn try_from_blocks(version: SlimVersion, blocks: Vec<SlimBlock>) -> Result<Self> {
        validate_blocks_for_version(version, &blocks)?;
        Ok(Self::from_blocks(version, blocks))
    }

    /// Attaches an expected input feature count checked by [`Self::predict`] and [`Self::evaluate`].
    #[must_use]
    pub fn with_n_features(mut self, n_features: usize) -> Self {
        self.n_features = Some(n_features);
        self
    }

    /// Cached per-block training semantics (empty after [`Self::load_from_file`]).
    #[must_use]
    pub fn train_semantics(&self) -> &[Arc<Vec<f64>>] {
        &self.train_semantics
    }

    /// Cached per-block testing semantics, if evaluated during evolution.
    #[must_use]
    pub fn test_semantics(&self) -> Option<&[Arc<Vec<f64>>]> {
        self.test_semantics.as_deref()
    }

    #[inline]
    pub(super) fn train_agg_slice(&self) -> Option<&[f64]> {
        self.train_agg.as_deref().map(Vec::as_slice)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn deflates_since_refold(&self) -> u8 {
        self.deflates_since_refold
    }

    /// Returns the aggregated, clamped training semantics if cached.
    #[must_use]
    pub fn aggregated_train_semantics(&self) -> Option<Vec<f64>> {
        if let Some(agg) = &self.train_agg {
            let mut out = Vec::with_capacity(agg.len());
            clamp_into(agg, &mut out);
            Some(out)
        } else if self.train_semantics.is_empty() {
            None
        } else {
            Some(aggregate_arc_semantics(
                &self.train_semantics,
                self.version.operator(),
            ))
        }
    }

    /// Returns the aggregated, clamped testing semantics if cached.
    #[must_use]
    pub fn aggregated_test_semantics(&self) -> Option<Vec<f64>> {
        self.test_semantics
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|s| aggregate_arc_semantics(s, self.version.operator()))
    }

    /// Evaluates this individual on `x` by replaying all structural blocks in a single L1-tiled pass.
    ///
    /// Returns [`SlimError::PredictionUnavailable`] if `reconstruct` was `false`, or
    /// [`SlimError::ShapeMismatch`] if `n_features` is set and `x.n_cols()` differs.
    pub fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        let mut scratch = EvalScratch::new();
        self.predict_with_pool(x, &mut scratch, None)
    }

    pub(super) fn predict_with_pool(
        &self,
        x: &Matrix,
        scratch: &mut EvalScratch,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<Vec<f64>> {
        let Some(blocks) = &self.blocks else {
            return Err(SlimError::PredictionUnavailable(
                "reconstruct was set to false; predict() is unavailable",
            ));
        };
        check_n_features(self.n_features, x)?;
        if blocks.is_empty() {
            return Err(SlimError::InvalidInput(
                "cannot predict with an empty SLIM individual".into(),
            ));
        }
        predict_blocks_tiled(blocks, self.version.operator(), x, scratch, pool)
    }

    /// Evaluates fitness against `(x, y)` via [`Self::predict`], storing the score in
    /// `test_fitness` when `testing` is `true` or in `fitness` otherwise.
    ///
    /// Returns [`SlimError::ShapeMismatch`] if `x.n_rows() != y.len()` or `n_features`
    /// mismatches, and [`SlimError::PredictionUnavailable`] if `reconstruct` was `false`.
    pub fn evaluate(
        &mut self,
        metric: &FitnessMetric,
        x: &Matrix,
        y: &[f64],
        testing: bool,
    ) -> Result<f64> {
        check_matching_samples(x, y)?;
        let preds = self.predict(x)?;
        let score = evaluate_fitness(metric, y, &preds);
        if testing {
            self.test_fitness = Some(score);
        } else {
            self.fitness = Some(score);
        }
        Ok(score)
    }

    /// Formats the individual's block chain.
    /// See [`crate::explain`] for mathematical and hierarchical tree explanations.
    pub fn get_tree_representation(&self) -> Result<String> {
        let Some(blocks) = &self.blocks else {
            return Err(SlimError::PredictionUnavailable(
                "reconstruct was set to false; get_tree_representation() is unavailable",
            ));
        };
        let sep = format!(" {} ", self.version.operator().symbol());
        let parts: Vec<String> = blocks.iter().map(|b| b.format_block()).collect();
        Ok(parts.join(&sep))
    }

    /// Prints [`Self::get_tree_representation`] to stdout (or error message to stderr if unavailable).
    pub fn print_tree_representation(&self) {
        match self.get_tree_representation() {
            Ok(repr) => println!("{repr}"),
            Err(err) => eprintln!("{err}"),
        }
    }

    /// Atomically serializes the individual to JSON at `path` (creating parent directories if needed).
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        save_json_atomic(path, self)
    }

    /// Deserializes a saved [`SlimIndividual`] from JSON at `path`.
    pub fn load_from_file(path: &Path) -> Result<Self> {
        load_json(path)
    }

    #[cfg(test)]
    pub(super) fn from_base_expr(
        version: SlimVersion,
        expr: ExprNode,
        x_train: &Matrix,
        x_test_active: Option<&Matrix>,
        reconstruct: bool,
    ) -> Result<Self> {
        let mut scratch = EvalScratch::new();
        Self::from_base_expr_with_scratch(
            version,
            expr,
            x_train,
            x_test_active,
            reconstruct,
            &mut scratch,
        )
    }

    #[cfg(test)]
    pub(super) fn from_base_expr_with_scratch(
        version: SlimVersion,
        expr: ExprNode,
        x_train: &Matrix,
        x_test_active: Option<&Matrix>,
        reconstruct: bool,
        scratch: &mut EvalScratch,
    ) -> Result<Self> {
        let train_sem = Arc::new(expr.eval_with_scratch(x_train, scratch)?);
        let test_sem = match x_test_active {
            Some(xt) => Some(vec![Arc::new(expr.eval_with_scratch(xt, scratch)?)]),
            None => None,
        };
        let block = SlimBlock::Base(expr);
        let (depth, nodes) = block.depth_and_node_count();
        let train_agg = Some(Arc::clone(&train_sem));
        Ok(Self::from_parts(
            version,
            reconstruct.then(|| vec![Arc::new(block)]),
            vec![nodes],
            vec![depth],
            vec![train_sem],
            train_agg,
            test_sem,
        ))
    }

    /// Constructs a Gen-0 base individual from pre-evaluated shared training/test semantics and fitness.
    pub(super) fn from_base_shared(
        version: SlimVersion,
        expr: ExprNode,
        train_sem: Arc<Vec<f64>>,
        test_sem: Option<Arc<Vec<f64>>>,
        fitness: f64,
        reconstruct: bool,
        omit_block_train_semantics: bool,
    ) -> Self {
        let block = SlimBlock::Base(expr);
        let (depth, nodes) = block.depth_and_node_count();
        let train_semantics = if omit_block_train_semantics {
            Vec::new()
        } else {
            vec![Arc::clone(&train_sem)]
        };
        let mut ind = Self::from_parts(
            version,
            reconstruct.then(|| vec![Arc::new(block)]),
            vec![nodes],
            vec![depth],
            train_semantics,
            Some(train_sem),
            test_sem.map(|t| vec![t]),
        );
        ind.fitness = Some(fitness);
        ind
    }

    /// Lightweight placeholder used when swapping dead parents out of a consumed population.
    pub(super) fn empty_placeholder(version: SlimVersion) -> Self {
        Self::from_parts(
            version,
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            None,
            None,
        )
    }

    /// Unwraps uniquely owned `train_agg` so a single-consumer Phase-2 plan can update it in place.
    pub(super) fn take_unique_train_agg(&mut self) -> Option<Vec<f64>> {
        let agg = self.train_agg.take()?;
        match Arc::try_unwrap(agg) {
            Ok(buf) => Some(buf),
            Err(shared) => {
                self.train_agg = Some(shared);
                None
            }
        }
    }

    /// Reclaims uniquely owned training/test semantic buffers back into `pool`.
    ///
    /// Drops `train_agg` BEFORE draining `train_semantics` so size-1 individuals whose `train_agg`
    /// shares an `Arc` with `train_semantics[0]` (`strong_count == 2`) drop to `1` and unwrap cleanly.
    pub(super) fn reclaim_buffers(mut self, pool: &mut BufferPool) {
        if let Some(agg) = self.train_agg.take() {
            if let Ok(buf) = Arc::try_unwrap(agg) {
                pool.reclaim_train(buf);
            }
        }
        for sem in self.train_semantics.drain(..) {
            if let Ok(buf) = Arc::try_unwrap(sem) {
                pool.reclaim_train(buf);
            }
        }
        if let Some(mut te) = self.test_semantics.take() {
            for sem in te.drain(..) {
                if let Ok(buf) = Arc::try_unwrap(sem) {
                    pool.reclaim_test(buf);
                }
            }
        }
    }

    /// Assembles an inflated offspring from pre-computed fused `(new_agg, block_sem, score)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_inflated_fused(
        &self,
        block: SlimBlock,
        new_agg: Vec<f64>,
        block_train_sem: Option<Vec<f64>>,
        block_test_sem: Option<Vec<f64>>,
        score: f64,
        reconstruct: bool,
    ) -> Self {
        let (block_depth, block_nodes) = block.depth_and_node_count();
        let train_semantics = match block_train_sem {
            Some(sem) => {
                let mut next = Vec::with_capacity(self.train_semantics.len() + 1);
                next.extend(self.train_semantics.iter().cloned());
                next.push(Arc::new(sem));
                next
            }
            None => Vec::new(),
        };
        let test_semantics = match (&self.test_semantics, block_test_sem) {
            (Some(parent_te), Some(block_te)) => {
                let mut next = Vec::with_capacity(parent_te.len() + 1);
                next.extend(parent_te.iter().cloned());
                next.push(Arc::new(block_te));
                Some(next)
            }
            _ => None,
        };
        debug_assert!(
            !reconstruct || self.blocks.is_some(),
            "reconstruct requires the parent to keep its blocks"
        );
        let blocks = reconstruct.then(|| {
            let parent_blocks = self.blocks.as_deref().unwrap_or(&[]);
            let mut next = Vec::with_capacity(parent_blocks.len() + 1);
            next.extend(parent_blocks.iter().cloned());
            next.push(Arc::new(block));
            next
        });
        let mut nodes_collection = Vec::with_capacity(self.nodes_collection.len() + 1);
        nodes_collection.extend_from_slice(&self.nodes_collection);
        nodes_collection.push(block_nodes);
        let mut depth_collection = Vec::with_capacity(self.depth_collection.len() + 1);
        depth_collection.extend_from_slice(&self.depth_collection);
        depth_collection.push(block_depth);

        let mut child = Self::from_parts(
            self.version,
            blocks,
            nodes_collection,
            depth_collection,
            train_semantics,
            Some(Arc::new(new_agg)),
            test_semantics,
        );
        child.n_features = self.n_features;
        child.fitness = Some(score);
        child.deflates_since_refold = self.deflates_since_refold;
        child
    }

    pub(super) fn clone_as_offspring(&self, reconstruct: bool) -> Self {
        Self {
            version: self.version,
            blocks: if reconstruct {
                self.blocks.clone()
            } else {
                None
            },
            size: self.size,
            nodes_collection: self.nodes_collection.clone(),
            nodes_count: self.nodes_count,
            depth_collection: self.depth_collection.clone(),
            depth: self.depth,
            n_features: self.n_features,
            fitness: self.fitness,
            test_fitness: self.test_fitness,
            train_semantics: self.train_semantics.clone(),
            train_agg: self.train_agg.clone(),
            test_semantics: self.test_semantics.clone(),
            deflates_since_refold: self.deflates_since_refold,
        }
    }

    /// Appends a new delta block, updates the exact unclamped `train_agg`, and scores training
    /// fitness in a single fused L1-tiled pass.
    pub(super) fn with_inflated_block(
        &self,
        inflated: InflatedBlock,
        reconstruct: bool,
        y_train: &[f64],
        metric: &PreparedMetric<'_>,
        clamp_buf: &mut Vec<f64>,
    ) -> Self {
        let InflatedBlock {
            block,
            train_sem: train_block_sem,
            test_sem: test_block_sem,
        } = inflated;
        let (block_depth, block_nodes) = block.depth_and_node_count();
        let operator = self.version.operator();

        let train_block_arc = Arc::new(train_block_sem);
        let mut train_semantics = Vec::with_capacity(self.train_semantics.len() + 1);
        train_semantics.extend(self.train_semantics.iter().cloned());
        train_semantics.push(Arc::clone(&train_block_arc));

        let (new_agg, score) = match self.train_agg.as_deref() {
            Some(parent_agg) => combine_unclamped_and_eval(
                parent_agg,
                &train_block_arc,
                operator,
                y_train,
                metric,
                clamp_buf,
            ),
            None => aggregate_unclamped_and_eval_into(
                &train_semantics,
                operator,
                y_train,
                metric,
                Vec::with_capacity(y_train.len()),
                clamp_buf,
            ),
        };

        let test_semantics = match (&self.test_semantics, test_block_sem) {
            (Some(parent_te), Some(block_te)) => {
                let mut next = Vec::with_capacity(parent_te.len() + 1);
                next.extend(parent_te.iter().cloned());
                next.push(Arc::new(block_te));
                Some(next)
            }
            _ => None,
        };

        // A block list rebuilt from a parent without blocks would hold only the new block,
        // out of step with `nodes_collection` and `depth_collection`.
        debug_assert!(
            !reconstruct || self.blocks.is_some(),
            "reconstruct requires the parent to keep its blocks"
        );
        let blocks = reconstruct.then(|| {
            let parent_blocks = self.blocks.as_deref().unwrap_or(&[]);
            let mut next = Vec::with_capacity(parent_blocks.len() + 1);
            next.extend(parent_blocks.iter().cloned());
            next.push(Arc::new(block));
            next
        });

        let mut nodes_collection = Vec::with_capacity(self.nodes_collection.len() + 1);
        nodes_collection.extend_from_slice(&self.nodes_collection);
        nodes_collection.push(block_nodes);

        let mut depth_collection = Vec::with_capacity(self.depth_collection.len() + 1);
        depth_collection.extend_from_slice(&self.depth_collection);
        depth_collection.push(block_depth);

        let mut child = Self::from_parts(
            self.version,
            blocks,
            nodes_collection,
            depth_collection,
            train_semantics,
            Some(Arc::new(new_agg)),
            test_semantics,
        );
        child.n_features = self.n_features;
        child.fitness = Some(score);
        child.deflates_since_refold = self.deflates_since_refold;
        child
    }

    #[cfg(test)]
    pub(super) fn with_appended_block(
        &self,
        block: SlimBlock,
        x_train: &Matrix,
        y_train: &[f64],
        metric: &PreparedMetric<'_>,
        x_test_active: Option<&Matrix>,
        reconstruct: bool,
    ) -> Result<Self> {
        let mut scratch = EvalScratch::new();
        let mut tmp_buf = Vec::new();
        let mut clamp_buf = Vec::new();
        let train_block_sem = block.eval_with_scratch(x_train, &mut scratch, &mut tmp_buf)?;
        let test_block_sem = match (&self.test_semantics, x_test_active) {
            (Some(_), Some(xt)) => Some(block.eval_with_scratch(xt, &mut scratch, &mut tmp_buf)?),
            _ => None,
        };
        Ok(self.with_inflated_block(
            InflatedBlock {
                block,
                train_sem: train_block_sem,
                test_sem: test_block_sem,
            },
            reconstruct,
            y_train,
            metric,
            &mut clamp_buf,
        ))
    }

    /// Removes delta block at `remove_idx`, writing the updated aggregate into a caller-supplied
    /// recycled or single-consumer in-place buffer and returning any unused buffer for recycling.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn without_block_with_target(
        &self,
        remove_idx: usize,
        reconstruct: bool,
        y_train: &[f64],
        metric: &PreparedMetric<'_>,
        target_buf: Vec<f64>,
        in_place_agg: bool,
        clamp_buf: &mut Vec<f64>,
    ) -> (Self, Option<Vec<f64>>) {
        let train_semantics = clone_without(&self.train_semantics, remove_idx);
        let test_semantics = self
            .test_semantics
            .as_deref()
            .map(|te| clone_without(te, remove_idx));
        let blocks = if reconstruct {
            self.blocks.as_deref().map(|b| clone_without(b, remove_idx))
        } else {
            None
        };
        let nodes_collection = clone_without(&self.nodes_collection, remove_idx);
        let depth_collection = clone_without(&self.depth_collection, remove_idx);

        let operator = self.version.operator();
        let (train_agg, fitness, deflates_since_refold, unused_buf) = match train_semantics.len() {
            0 => (None, None, 0u8, Some(target_buf)),
            1 => {
                let score = eval_clamped_slice(&train_semantics[0], y_train, metric, clamp_buf);
                (
                    Some(Arc::clone(&train_semantics[0])),
                    Some(score),
                    0u8,
                    Some(target_buf),
                )
            }
            _ => {
                let can_fast = operator == SlimOperator::Sum
                    && self.size >= FAST_DEFLATE_MIN_SIZE
                    && self.deflates_since_refold < MAX_DEFLATES_SINCE_REFOLD;
                let fast_target = if can_fast {
                    if in_place_agg {
                        Ok(AggTarget::InPlace(target_buf))
                    } else if let Some(parent_agg) = self.train_agg.as_deref() {
                        Ok(AggTarget::OutOfPlace {
                            parent: parent_agg,
                            out: target_buf,
                        })
                    } else {
                        Err(target_buf)
                    }
                } else {
                    Err(target_buf)
                };

                match fast_target {
                    Ok(target) => match subtract_unclamped_and_eval_into(
                        target,
                        &self.train_semantics[remove_idx],
                        y_train,
                        metric,
                        clamp_buf,
                    ) {
                        Ok((agg, score)) => (
                            Some(Arc::new(agg)),
                            Some(score),
                            self.deflates_since_refold + 1,
                            None,
                        ),
                        Err(recycled) => {
                            let (agg, score) = aggregate_unclamped_and_eval_into(
                                &train_semantics,
                                operator,
                                y_train,
                                metric,
                                recycled,
                                clamp_buf,
                            );
                            (Some(Arc::new(agg)), Some(score), 0u8, None)
                        }
                    },
                    Err(recycled) => {
                        let (agg, score) = aggregate_unclamped_and_eval_into(
                            &train_semantics,
                            operator,
                            y_train,
                            metric,
                            recycled,
                            clamp_buf,
                        );
                        (Some(Arc::new(agg)), Some(score), 0u8, None)
                    }
                }
            }
        };

        let mut child = Self::from_parts(
            self.version,
            blocks,
            nodes_collection,
            depth_collection,
            train_semantics,
            train_agg,
            test_semantics,
        );
        child.n_features = self.n_features;
        child.fitness = fitness;
        child.deflates_since_refold = deflates_since_refold;
        (child, unused_buf)
    }

    /// Evaluates two distinct deflate candidates (`c0`, `c1`) for `InformedDeflate` using
    /// recycled buffers `buf0`/`buf1`, reading blocks once on exact left-fold and returning the
    /// winning child plus the losing buffer for immediate recycling.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn without_best_of_two_blocks(
        &self,
        c0: usize,
        c1: usize,
        reconstruct: bool,
        minimization: bool,
        y_train: &[f64],
        metric: &PreparedMetric<'_>,
        buf0: Vec<f64>,
        buf1: Vec<f64>,
        clamp_buf: &mut Vec<f64>,
    ) -> (Self, Option<Vec<f64>>) {
        let operator = self.version.operator();
        let can_fast = operator == SlimOperator::Sum
            && self.size >= FAST_DEFLATE_MIN_SIZE
            && self.deflates_since_refold < MAX_DEFLATES_SINCE_REFOLD
            && self.train_agg.is_some();

        let (win_idx, win_agg, win_fit, win_deflates, loser_buf) = if self.train_semantics.len()
            <= 2
        {
            // Removing either block leaves only base block 0 (size 1): no agg buffer needed.
            let score = eval_clamped_slice(&self.train_semantics[0], y_train, metric, clamp_buf);
            let _ = buf1;
            let (child, _) = self.without_block_with_target(
                c0,
                reconstruct,
                y_train,
                metric,
                Vec::new(),
                false,
                clamp_buf,
            );
            let mut child = child;
            child.fitness = Some(score);
            return (child, Some(buf0));
        } else if can_fast {
            let parent_agg = self.train_agg.as_deref().expect("checked is_some");
            let eval_one =
                |idx: usize, buf: Vec<f64>, cbuf: &mut Vec<f64>| -> (Vec<f64>, f64, u8) {
                    match subtract_unclamped_and_eval_into(
                        AggTarget::OutOfPlace {
                            parent: parent_agg,
                            out: buf,
                        },
                        &self.train_semantics[idx],
                        y_train,
                        metric,
                        cbuf,
                    ) {
                        Ok((agg, fit)) => (agg, fit, self.deflates_since_refold + 1),
                        Err(recycled) => {
                            let ts = clone_without(&self.train_semantics, idx);
                            let (agg, fit) = aggregate_unclamped_and_eval_into(
                                &ts, operator, y_train, metric, recycled, cbuf,
                            );
                            (agg, fit, 0)
                        }
                    }
                };
            let (agg0, fit0, def0) = eval_one(c0, buf0, clamp_buf);
            let (agg1, fit1, def1) = eval_one(c1, buf1, clamp_buf);
            if compare_best_first(fit1, fit0, minimization) == std::cmp::Ordering::Less {
                (c1, agg1, fit1, def1, Some(agg0))
            } else {
                (c0, agg0, fit0, def0, Some(agg1))
            }
        } else {
            let ((agg0, fit0), (agg1, fit1)) = dual_aggregate_without_and_eval(
                &self.train_semantics,
                c0,
                c1,
                operator,
                y_train,
                metric,
                buf0,
                buf1,
                clamp_buf,
            );
            if compare_best_first(fit1, fit0, minimization) == std::cmp::Ordering::Less {
                (c1, agg1, fit1, 0u8, Some(agg0))
            } else {
                (c0, agg0, fit0, 0u8, Some(agg1))
            }
        };

        let train_semantics = clone_without(&self.train_semantics, win_idx);
        let test_semantics = self
            .test_semantics
            .as_deref()
            .map(|te| clone_without(te, win_idx));
        let blocks = if reconstruct {
            self.blocks.as_deref().map(|b| clone_without(b, win_idx))
        } else {
            None
        };
        let nodes_collection = clone_without(&self.nodes_collection, win_idx);
        let depth_collection = clone_without(&self.depth_collection, win_idx);
        let mut child = Self::from_parts(
            self.version,
            blocks,
            nodes_collection,
            depth_collection,
            train_semantics,
            Some(Arc::new(win_agg)),
            test_semantics,
        );
        child.n_features = self.n_features;
        child.fitness = Some(win_fit);
        child.deflates_since_refold = win_deflates;
        (child, loser_buf)
    }

    /// Removes delta block at `remove_idx`, updates `train_agg`, and scores training fitness
    /// in one fused L1-tiled pass.
    ///
    /// Uses `O(N)` additive subtraction for [`SlimOperator::Sum`] when `self.size > 4`,
    /// `self.deflates_since_refold < 32`, and all operands pass the magnitude/finiteness guard;
    /// otherwise performs an exact left-fold refold and resets `deflates_since_refold` to `0`.
    #[cfg(test)]
    pub(super) fn without_block(
        &self,
        remove_idx: usize,
        reconstruct: bool,
        y_train: &[f64],
        metric: &PreparedMetric<'_>,
        clamp_buf: &mut Vec<f64>,
    ) -> Self {
        let buf = Vec::with_capacity(y_train.len());
        self.without_block_with_target(
            remove_idx,
            reconstruct,
            y_train,
            metric,
            buf,
            false,
            clamp_buf,
        )
        .0
    }

    /// Replaces non-base delta block at `replace_idx`, writing the refolded `train_agg` into
    /// a recycled `out_agg` buffer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_replaced_block_into(
        &self,
        replace_idx: usize,
        replacement: InflatedBlock,
        reconstruct: bool,
        y_train: &[f64],
        metric: &PreparedMetric<'_>,
        out_agg: Vec<f64>,
        clamp_buf: &mut Vec<f64>,
    ) -> Result<Self> {
        if replace_idx == 0 || replace_idx >= self.size {
            return Err(SlimError::InvalidInput(format!(
                "replace_idx ({replace_idx}) must be in 1..{} (cannot replace base block 0)",
                self.size
            )));
        }
        if matches!(replacement.block, SlimBlock::Base(_)) {
            return Err(SlimError::InvalidInput(
                "replacement block cannot be SlimBlock::Base".into(),
            ));
        }
        if replace_idx >= self.train_semantics.len() {
            return Err(SlimError::InvalidInput(format!(
                "cannot replace block {replace_idx}: cached train_semantics has length {}",
                self.train_semantics.len()
            )));
        }
        if reconstruct {
            match self.blocks.as_deref() {
                None => {
                    return Err(SlimError::PredictionUnavailable(
                        "reconstruct requires the parent to keep its blocks",
                    ));
                }
                Some(parent_blocks) if replace_idx >= parent_blocks.len() => {
                    return Err(SlimError::InvalidInput(format!(
                        "cannot replace block {replace_idx}: parent blocks has length {}",
                        parent_blocks.len()
                    )));
                }
                Some(_) => {}
            }
        }
        if let Some(parent_te) = self.test_semantics.as_deref() {
            if replace_idx >= parent_te.len() {
                return Err(SlimError::InvalidInput(format!(
                    "cannot replace block {replace_idx}: cached test_semantics has length {}",
                    parent_te.len()
                )));
            }
        }

        let InflatedBlock {
            block,
            train_sem: train_block_sem,
            test_sem: test_block_sem,
        } = replacement;
        let (block_depth, block_nodes) = block.depth_and_node_count();
        let operator = self.version.operator();

        let mut train_semantics = self.train_semantics.clone();
        train_semantics[replace_idx] = Arc::new(train_block_sem);
        let (new_agg, score) = aggregate_unclamped_and_eval_into(
            &train_semantics,
            operator,
            y_train,
            metric,
            out_agg,
            clamp_buf,
        );

        let test_semantics = match (&self.test_semantics, test_block_sem) {
            (Some(parent_te), Some(block_te)) => {
                let mut next = parent_te.to_vec();
                next[replace_idx] = Arc::new(block_te);
                Some(next)
            }
            _ => None,
        };

        let blocks = if reconstruct {
            self.blocks.as_deref().map(|parent_blocks| {
                let mut next = parent_blocks.to_vec();
                next[replace_idx] = Arc::new(block);
                next
            })
        } else {
            None
        };

        let mut nodes_collection = self.nodes_collection.clone();
        nodes_collection[replace_idx] = block_nodes;

        let mut depth_collection = self.depth_collection.clone();
        depth_collection[replace_idx] = block_depth;

        let mut child = Self::from_parts(
            self.version,
            blocks,
            nodes_collection,
            depth_collection,
            train_semantics,
            Some(Arc::new(new_agg)),
            test_semantics,
        );
        child.n_features = self.n_features;
        child.fitness = Some(score);
        child.deflates_since_refold = 0;
        Ok(child)
    }

    #[cfg(test)]
    pub(super) fn with_replaced_block(
        &self,
        replace_idx: usize,
        replacement: InflatedBlock,
        reconstruct: bool,
        y_train: &[f64],
        metric: &PreparedMetric<'_>,
        clamp_buf: &mut Vec<f64>,
    ) -> Result<Self> {
        self.with_replaced_block_into(
            replace_idx,
            replacement,
            reconstruct,
            y_train,
            metric,
            Vec::with_capacity(y_train.len()),
            clamp_buf,
        )
    }

    pub(super) fn attach_replaced_test_sem(
        &mut self,
        parent_te: &[Arc<Vec<f64>>],
        replace_idx: usize,
        test_sem: Vec<f64>,
    ) {
        let mut next = parent_te.to_vec();
        next[replace_idx] = Arc::new(test_sem);
        self.test_semantics = Some(next);
    }

    pub(super) fn predicted_depth_with(&self, block: &SlimBlock) -> usize {
        let len = self.depth_collection.len();
        let new_d = block.depth() as i128;
        let new_adj = if len == 0 {
            new_d
        } else {
            new_d - ((len as i128) - 1)
        };
        let max_adjusted = self
            .depth_collection
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                if i == 0 {
                    d as i128
                } else {
                    (d as i128) - ((i as i128) - 1)
                }
            })
            .fold(new_adj, i128::max);
        let total = max_adjusted + (len as i128);
        if total <= 0 {
            0
        } else {
            usize::try_from(total).unwrap_or(usize::MAX)
        }
    }

    pub(super) fn predicted_depth_with_replaced(
        &self,
        replace_idx: usize,
        block: &SlimBlock,
    ) -> usize {
        let size = self.depth_collection.len() as i128;
        let new_d = block.depth() as i128;
        let max_adjusted = self
            .depth_collection
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                let d_eff = if i == replace_idx { new_d } else { d as i128 };
                if i == 0 {
                    d_eff
                } else {
                    d_eff - ((i as i128) - 1)
                }
            })
            .max()
            .unwrap_or(0);
        let total = max_adjusted + (size - 1);
        if total <= 0 {
            0
        } else {
            usize::try_from(total).unwrap_or(usize::MAX)
        }
    }

    pub(super) fn compute_test_fitness_from_semantics(
        &self,
        y_test: &[f64],
        metric: &PreparedMetric<'_>,
    ) -> Option<f64> {
        self.aggregated_test_semantics()
            .map(|agg| metric.evaluate(y_test, &agg))
    }

    pub(super) fn evaluate_test_fitness(&mut self, y_test: &[f64], metric: &PreparedMetric<'_>) {
        if let Some(score) = self.compute_test_fitness_from_semantics(y_test, metric) {
            self.test_fitness = Some(score);
        }
    }

    pub(super) fn populate_test_semantics_and_fitness(
        &mut self,
        x_test: &Matrix,
        y_test: &[f64],
        metric: &PreparedMetric<'_>,
        scratch: &mut EvalScratch,
        tmp_buf: &mut Vec<f64>,
    ) -> Result<()> {
        if let Some(blocks) = &self.blocks {
            let mut test_sem = Vec::with_capacity(blocks.len());
            for block in blocks {
                let sem = block.eval_with_scratch(x_test, scratch, tmp_buf)?;
                test_sem.push(Arc::new(sem));
            }
            self.test_semantics = Some(test_sem);
        }
        self.evaluate_test_fitness(y_test, metric);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::slim::block::aggregate_unclamped_arc;
    use crate::types::{FitnessKind, FunctionOp};

    fn bin(op: FunctionOp, left: ExprNode, right: ExprNode) -> ExprNode {
        ExprNode::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    #[test]
    fn individual_depth_and_nodes_handle_signed_adjustment_and_extreme_values() {
        // Large chain where d - (i - 1) becomes negative for later blocks.
        // i=0: 2, i=1: 4-0=4, i=2: 4-1=3, ..., i=6: 4-5=-1, i=7: 4-6=-2 -> max=4, 4+7=11.
        assert_eq!(compute_individual_depth(&[2, 4, 4, 4, 4, 4, 4, 4]), 11);
        // Deep final block dominates: i=0: 2, i=1: 3, i=2: 10-1=9 -> max=9, 9+2=11.
        assert_eq!(compute_individual_depth(&[2, 3, 10]), 11);
        // Single block: depth unchanged.
        assert_eq!(compute_individual_depth(&[5]), 5);
        // Small uniform depths: i=0: 1, i=1: 1, i=2: 0, i=3: -1 -> max=1, 1+3=4.
        assert_eq!(compute_individual_depth(&[1, 1, 1, 1]), 4);

        // Extreme values must saturate safely instead of overflowing or wrapping negative.
        assert_eq!(compute_individual_nodes(&[usize::MAX, 1]), usize::MAX);
        assert_eq!(compute_individual_depth(&[usize::MAX]), usize::MAX);
        assert_eq!(compute_individual_depth(&[usize::MAX, 1]), usize::MAX);
        assert_eq!(
            compute_individual_depth(&[isize::MAX as usize, 1]),
            (isize::MAX as usize) + 1
        );

        let mut extreme = SlimIndividual::from_parts(
            SlimVersion::PlusSig2,
            None,
            vec![usize::MAX, 1],
            vec![isize::MAX as usize, 1],
            Vec::new(),
            None,
            None,
        );
        assert_eq!(extreme.nodes_count, usize::MAX);
        assert_eq!(extreme.depth, (isize::MAX as usize) + 1);
        let tiny_delta = SlimBlock::TwoTreeDelta {
            tree1: ExprNode::Terminal(0),
            tree2: ExprNode::Constant(1.0),
            ms: 0.5,
            operator: SlimOperator::Sum,
        };
        assert_eq!(
            extreme.predicted_depth_with(&tiny_delta),
            (isize::MAX as usize) + 2
        );
        extreme.depth_collection[0] = usize::MAX;
        assert_eq!(extreme.predicted_depth_with(&tiny_delta), usize::MAX);
    }

    #[test]
    fn tree_representation_matches_python_format() {
        let base = SlimBlock::Base(bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Constant(2.0),
        ));
        let delta_two = SlimBlock::TwoTreeDelta {
            tree1: ExprNode::Terminal(1),
            tree2: ExprNode::Constant(-1.0),
            ms: 0.5,
            operator: SlimOperator::Sum,
        };
        let ind_sum =
            SlimIndividual::from_blocks(SlimVersion::PlusSig2, vec![base.clone(), delta_two]);
        assert_eq!(
            ind_sum.get_tree_representation().unwrap(),
            "('add', 'x0', 'constant_2') + f(x1 - constant__1)"
        );

        let delta_one = SlimBlock::OneTreeDelta {
            tree: bin(
                FunctionOp::Multiply,
                ExprNode::Terminal(0),
                ExprNode::Terminal(1),
            ),
            ms: 0.2,
            operator: SlimOperator::Mul,
            sigmoid: false,
        };
        let ind_mul = SlimIndividual::from_blocks(SlimVersion::MulAbs, vec![base, delta_one]);
        assert_eq!(
            ind_mul.get_tree_representation().unwrap(),
            "('add', 'x0', 'constant_2') * f(('multiply', 'x0', 'x1'))"
        );
    }

    #[test]
    fn try_from_blocks_evaluate_and_n_features_validation() {
        let base = SlimBlock::Base(bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Terminal(1),
        ));
        let good_delta = SlimBlock::OneTreeDelta {
            tree: ExprNode::Constant(0.0),
            ms: 0.5,
            operator: SlimOperator::Sum,
            sigmoid: true,
        };

        // Valid checked construction + evaluate + n_features guard.
        let mut ind = SlimIndividual::try_from_blocks(
            SlimVersion::PlusSig1,
            vec![base.clone(), good_delta.clone()],
        )
        .unwrap()
        .with_n_features(2);
        let x = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        let y = [3.0, 7.0];
        let metric = FitnessMetric::Builtin(FitnessKind::Rmse);

        let train_score = ind.evaluate(&metric, &x, &y, false).unwrap();
        assert!(train_score.abs() < 1e-12);
        assert_eq!(ind.fitness, Some(train_score));
        assert!(ind.test_fitness.is_none());

        let test_score = ind.evaluate(&metric, &x, &y, true).unwrap();
        assert_eq!(ind.test_fitness, Some(test_score));

        // Mismatched feature count must return ShapeMismatch.
        let x_wrong_cols = Matrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
        assert!(matches!(
            ind.predict(&x_wrong_cols),
            Err(SlimError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            ind.evaluate(&metric, &x_wrong_cols, &y, false),
            Err(SlimError::ShapeMismatch { .. })
        ));
        // Mismatched sample count must return ShapeMismatch.
        assert!(matches!(
            ind.evaluate(&metric, &x, &[3.0], false),
            Err(SlimError::ShapeMismatch { .. })
        ));

        // Invalid block lists rejected by try_from_blocks.
        assert!(SlimIndividual::try_from_blocks(SlimVersion::PlusSig1, vec![]).is_err());
        assert!(
            SlimIndividual::try_from_blocks(SlimVersion::PlusSig1, vec![good_delta.clone()])
                .is_err()
        );
        assert!(SlimIndividual::try_from_blocks(
            SlimVersion::PlusSig1,
            vec![base.clone(), base.clone()]
        )
        .is_err());
        assert!(SlimIndividual::try_from_blocks(
            SlimVersion::MulSig1,
            vec![base.clone(), good_delta.clone()]
        )
        .is_err());
        assert!(SlimIndividual::try_from_blocks(
            SlimVersion::PlusAbs,
            vec![base.clone(), good_delta.clone()]
        )
        .is_err());
        assert!(SlimIndividual::try_from_blocks(
            SlimVersion::PlusSig2,
            vec![base.clone(), good_delta]
        )
        .is_err());
        assert!(SlimIndividual::try_from_blocks(
            SlimVersion::PlusSig1,
            vec![
                base,
                SlimBlock::OneTreeDelta {
                    tree: ExprNode::Constant(0.0),
                    ms: f64::NAN,
                    operator: SlimOperator::Sum,
                    sigmoid: true,
                }
            ]
        )
        .is_err());
    }

    #[test]
    fn serde_roundtrip_equals_original_and_preserves_non_finite_fitness() {
        let x_train = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, -1.0]]).unwrap();
        let y_train = [3.0, 2.0];
        let x_test = Matrix::from_rows(&[vec![2.0, 0.5]]).unwrap();
        let metric = FitnessMetric::Builtin(FitnessKind::Rmse);
        let prepared = PreparedMetric::prepare(&metric, &y_train);
        let base_expr = bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Constant(2.0),
        );
        let base_ind = SlimIndividual::from_base_expr(
            SlimVersion::PlusSig2,
            base_expr,
            &x_train,
            Some(&x_test),
            true,
        )
        .unwrap();
        let delta = SlimBlock::TwoTreeDelta {
            tree1: ExprNode::Terminal(0),
            tree2: ExprNode::Terminal(1),
            ms: 0.5,
            operator: SlimOperator::Sum,
        };
        let mut original = base_ind
            .with_appended_block(delta, &x_train, &y_train, &prepared, Some(&x_test), true)
            .unwrap()
            .with_n_features(2);
        original.fitness = Some(1.25);
        original.test_fitness = Some(0.75);
        assert!(!original.train_semantics().is_empty());
        assert!(original.test_semantics().is_some());

        let json = serde_json::to_string(&original).unwrap();
        let loaded: SlimIndividual = serde_json::from_str(&json).unwrap();
        assert!(loaded.train_semantics().is_empty());
        assert!(loaded.test_semantics().is_none());
        assert_eq!(loaded, original);

        // Lossless non-finite fitness roundtrip via opt_f64_serde.
        let mut non_finite = original.clone();
        non_finite.fitness = Some(f64::NAN);
        non_finite.test_fitness = Some(f64::NEG_INFINITY);
        let nf_json = serde_json::to_string(&non_finite).unwrap();
        let nf_loaded: SlimIndividual = serde_json::from_str(&nf_json).unwrap();
        assert!(nf_loaded.fitness.unwrap().is_nan());
        assert_eq!(nf_loaded.test_fitness, Some(f64::NEG_INFINITY));
    }

    #[test]
    fn serde_recomputes_corrupted_derived_fields_and_rejects_malformed_json() {
        let base = SlimBlock::Base(bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Constant(2.0),
        ));
        let delta = SlimBlock::OneTreeDelta {
            tree: ExprNode::Terminal(1),
            ms: 0.5,
            operator: SlimOperator::Mul,
            sigmoid: true,
        };
        let valid = SlimIndividual::from_blocks(SlimVersion::MulSig1, vec![base, delta]);
        let mut value: serde_json::Value = serde_json::to_value(&valid).unwrap();

        // Corrupt derived counts; deserialization must recompute true values from blocks.
        value["size"] = serde_json::json!(99);
        value["nodes_collection"] = serde_json::json!([1]);
        value["nodes_count"] = serde_json::json!(9999);
        value["depth_collection"] = serde_json::json!([1]);
        value["depth"] = serde_json::json!(999);
        let repaired: SlimIndividual = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(repaired, valid);

        // Empty blocks array -> rejected.
        let mut empty_blocks = value.clone();
        empty_blocks["blocks"] = serde_json::json!([]);
        assert!(serde_json::from_value::<SlimIndividual>(empty_blocks).is_err());

        // Block 0 not Base -> rejected.
        let mut non_base_first = value.clone();
        non_base_first["blocks"] = serde_json::json!([value["blocks"][1]]);
        assert!(serde_json::from_value::<SlimIndividual>(non_base_first).is_err());

        // Second block is Base -> rejected.
        let mut second_base = value.clone();
        second_base["blocks"][1] = value["blocks"][0].clone();
        assert!(serde_json::from_value::<SlimIndividual>(second_base).is_err());

        // Mismatched operator (Sum block inside MulSig1) -> rejected.
        let mut wrong_op = value.clone();
        wrong_op["blocks"][1]["OneTreeDelta"]["operator"] = serde_json::json!("Sum");
        assert!(serde_json::from_value::<SlimIndividual>(wrong_op).is_err());

        // Mismatched sigmoid flag (false inside MulSig1) -> rejected.
        let mut wrong_sig = value.clone();
        wrong_sig["blocks"][1]["OneTreeDelta"]["sigmoid"] = serde_json::json!(false);
        assert!(serde_json::from_value::<SlimIndividual>(wrong_sig).is_err());

        // Mismatched block arity (OneTreeDelta inside PlusSig2) -> rejected.
        let mut wrong_arity = value.clone();
        wrong_arity["version"] = serde_json::json!("PlusSig2");
        assert!(serde_json::from_value::<SlimIndividual>(wrong_arity).is_err());

        // blocks: None validation, recomputation, and untrusted overflow safety.
        let none_valid = serde_json::json!({
            "version": "PlusSig2",
            "blocks": null,
            "size": 2,
            "nodes_collection": [3, 10],
            "nodes_count": 999,
            "depth_collection": [2, 5],
            "depth": 999,
            "fitness": 1.5,
            "test_fitness": null
        });
        let loaded_none: SlimIndividual = serde_json::from_value(none_valid).unwrap();
        assert_eq!(loaded_none.nodes_count, 14);
        assert_eq!(loaded_none.depth, 6);

        let none_huge = serde_json::json!({
            "version": "PlusSig2",
            "blocks": null,
            "size": 2,
            "nodes_collection": [usize::MAX, 1],
            "depth_collection": [usize::MAX, 1]
        });
        let loaded_huge: SlimIndividual = serde_json::from_value(none_huge).unwrap();
        assert_eq!(loaded_huge.nodes_count, usize::MAX);
        assert_eq!(loaded_huge.depth, usize::MAX);

        let none_zero_size = serde_json::json!({
            "version": "PlusSig2",
            "blocks": null,
            "size": 0,
            "nodes_collection": [],
            "depth_collection": []
        });
        assert!(serde_json::from_value::<SlimIndividual>(none_zero_size).is_err());

        let none_len_mismatch = serde_json::json!({
            "version": "PlusSig2",
            "blocks": null,
            "size": 2,
            "nodes_collection": [3],
            "depth_collection": [2, 5]
        });
        assert!(serde_json::from_value::<SlimIndividual>(none_len_mismatch).is_err());
    }

    #[test]
    fn incremental_train_agg_matches_full_fold_bit_for_bit_across_inflate_and_deflate() {
        // Include extreme values that exceed CLAMP_MAX/CLAMP_MIN mid-chain and shrink back,
        // proving `train_agg` remains unclamped and bit-exact to full left-fold aggregation.
        let x_train = Matrix::from_rows(&[
            vec![1e11, 20.0],
            vec![-1e11, 0.25],
            vec![0.0, -3.5],
            vec![1.75, 4.125],
        ])
        .unwrap();
        let y_train = [1.0, -2.0, 0.5, 3.25];
        let metric = FitnessMetric::Builtin(FitnessKind::Rmse);
        let prepared = PreparedMetric::prepare(&metric, &y_train);
        let bits = |v: &[f64]| -> Vec<u64> { v.iter().map(|x| x.to_bits()).collect() };

        let assert_exact = |ind: &SlimIndividual, label: &str| {
            let op = ind.version.operator();
            let expected_unclamped = aggregate_unclamped_arc(ind.train_semantics(), op);
            let expected_clamped = aggregate_arc_semantics(ind.train_semantics(), op);
            let cached_agg = ind.train_agg_slice().expect("train_agg must be present");
            assert_eq!(
                bits(cached_agg),
                bits(&expected_unclamped),
                "{label}: unclamped train_agg mismatch"
            );
            assert_eq!(
                bits(&ind.aggregated_train_semantics().unwrap()),
                bits(&expected_clamped),
                "{label}: clamped aggregated_train_semantics mismatch"
            );
            assert_eq!(
                bits(&ind.predict(&x_train).unwrap()),
                bits(&expected_clamped),
                "{label}: predict mismatch"
            );
            if let Some(fit) = ind.fitness {
                assert_eq!(
                    fit.to_bits(),
                    evaluate_fitness(&metric, &y_train, &expected_clamped).to_bits(),
                    "{label}: fused fitness mismatch"
                );
            }
            if ind.size == 1 {
                assert!(
                    Arc::ptr_eq(ind.train_agg.as_ref().unwrap(), &ind.train_semantics()[0]),
                    "{label}: size-1 individual should share train_agg Arc with block 0"
                );
            }
        };

        for version in [SlimVersion::PlusSig2, SlimVersion::MulSig2] {
            let op = version.operator();
            let base_expr = ExprNode::Terminal(0);
            let mut ind =
                SlimIndividual::from_base_expr(version, base_expr, &x_train, None, true).unwrap();
            assert_exact(&ind, "base");

            let deltas = [
                SlimBlock::TwoTreeDelta {
                    tree1: ExprNode::Terminal(1),
                    tree2: ExprNode::Constant(-10.0),
                    ms: 25.0,
                    operator: op,
                },
                SlimBlock::TwoTreeDelta {
                    tree1: ExprNode::Constant(-10.0),
                    tree2: ExprNode::Terminal(0),
                    ms: 0.75,
                    operator: op,
                },
                SlimBlock::TwoTreeDelta {
                    tree1: bin(
                        FunctionOp::Add,
                        ExprNode::Terminal(0),
                        ExprNode::Terminal(1),
                    ),
                    tree2: ExprNode::Constant(2.0),
                    ms: 0.4,
                    operator: op,
                },
                SlimBlock::TwoTreeDelta {
                    tree1: ExprNode::Terminal(0),
                    tree2: ExprNode::Terminal(1),
                    ms: 1.5,
                    operator: op,
                },
            ];

            let mut scratch = EvalScratch::new();
            let mut tmp_buf = Vec::new();
            let mut clamp_buf = Vec::new();

            for (step, block) in deltas.iter().enumerate() {
                let sem = block
                    .eval_with_scratch(&x_train, &mut scratch, &mut tmp_buf)
                    .unwrap();
                ind = ind.with_inflated_block(
                    InflatedBlock {
                        block: block.clone(),
                        train_sem: sem,
                        test_sem: None,
                    },
                    true,
                    &y_train,
                    &prepared,
                    &mut clamp_buf,
                );
                assert_exact(&ind, &format!("{version} inflate {step}"));
            }
            assert_eq!(ind.size, 5);

            // Preserve fitness and train_agg Arc on clone_as_offspring.
            let prev_fit = ind.fitness;
            let copied = ind.clone_as_offspring(true);
            assert_eq!(copied.fitness, prev_fit);
            assert!(Arc::ptr_eq(
                copied.train_agg.as_ref().unwrap(),
                ind.train_agg.as_ref().unwrap()
            ));

            // Deflate middle, last, and remaining delta blocks all the way down to size 1.
            for (step, remove_idx) in [2usize, 3, 1, 1].into_iter().enumerate() {
                ind = ind.without_block(remove_idx, true, &y_train, &prepared, &mut clamp_buf);
                assert_exact(&ind, &format!("{version} deflate {step}"));
            }
            assert_eq!(ind.size, 1);

            // Inflate once more after deflating back to size 1.
            let sem = deltas[0]
                .eval_with_scratch(&x_train, &mut scratch, &mut tmp_buf)
                .unwrap();
            ind = ind.with_inflated_block(
                InflatedBlock {
                    block: deltas[0].clone(),
                    train_sem: sem,
                    test_sem: None,
                },
                true,
                &y_train,
                &prepared,
                &mut clamp_buf,
            );
            assert_exact(&ind, &format!("{version} re-inflate"));
        }
    }

    #[test]
    fn incremental_additive_deflate_counter_refold_and_preservation() {
        let x_train = Matrix::from_rows(&[
            vec![1.0, 2.0],
            vec![-3.0, 0.5],
            vec![2.5, -1.25],
            vec![0.75, 4.0],
        ])
        .unwrap();
        let y_train = [1.5, -2.0, 0.5, 3.0];
        let metric = FitnessMetric::Builtin(FitnessKind::Rmse);
        let prepared = PreparedMetric::prepare(&metric, &y_train);
        let mut scratch = EvalScratch::new();
        let mut tmp_buf = Vec::new();
        let mut clamp_buf = Vec::new();

        let make_delta = |k: usize, op: SlimOperator| SlimBlock::TwoTreeDelta {
            tree1: bin(
                FunctionOp::Add,
                ExprNode::Terminal(0),
                ExprNode::Constant((k as f64) * 0.17 - 1.0),
            ),
            tree2: ExprNode::Terminal(1),
            ms: 0.35,
            operator: op,
        };

        // Additive SLIM: build 38 blocks, deflate 33 times while size > 4.
        let mut ind = SlimIndividual::from_base_expr(
            SlimVersion::PlusSig2,
            ExprNode::Terminal(0),
            &x_train,
            None,
            true,
        )
        .unwrap();
        for k in 0..37 {
            let block = make_delta(k, SlimOperator::Sum);
            let sem = block
                .eval_with_scratch(&x_train, &mut scratch, &mut tmp_buf)
                .unwrap();
            ind = ind.with_inflated_block(
                InflatedBlock {
                    block,
                    train_sem: sem,
                    test_sem: None,
                },
                true,
                &y_train,
                &prepared,
                &mut clamp_buf,
            );
        }
        assert_eq!(ind.size, 38);
        assert_eq!(ind.deflates_since_refold, 0);

        for step in 1..=32u8 {
            ind = ind.without_block(1, true, &y_train, &prepared, &mut clamp_buf);
            assert_eq!(ind.deflates_since_refold, step);
            let pred = ind.predict(&x_train).unwrap();
            let agg = ind.aggregated_train_semantics().unwrap();
            for (a, b) in pred.iter().zip(agg.iter()) {
                assert!((a - b).abs() < 1e-12);
            }
        }
        assert_eq!(ind.deflates_since_refold, 32);

        // Preserve counter across clone_as_offspring and with_inflated_block.
        let cloned = ind.clone_as_offspring(true);
        assert_eq!(cloned.deflates_since_refold, 32);
        let mut diff_counter = cloned.clone();
        diff_counter.deflates_since_refold = 0;
        assert_eq!(cloned, diff_counter);

        let extra_block = make_delta(99, SlimOperator::Sum);
        let extra_sem = extra_block
            .eval_with_scratch(&x_train, &mut scratch, &mut tmp_buf)
            .unwrap();
        let inflated = ind.with_inflated_block(
            InflatedBlock {
                block: extra_block,
                train_sem: extra_sem,
                test_sem: None,
            },
            true,
            &y_train,
            &prepared,
            &mut clamp_buf,
        );
        assert_eq!(inflated.deflates_since_refold, 32);

        // Next deflate (deflates_since_refold == 32) must refold exactly and reset counter to 0.
        let refolded = inflated.without_block(1, true, &y_train, &prepared, &mut clamp_buf);
        assert_eq!(refolded.deflates_since_refold, 0);
        let exact = aggregate_unclamped_arc(refolded.train_semantics(), SlimOperator::Sum);
        let cached = refolded.train_agg_slice().unwrap();
        assert_eq!(
            cached.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            exact.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Deflate down to size == 4 resets counter to 0 on size <= 4.
        let mut small = refolded;
        while small.size > 4 {
            small = small.without_block(1, true, &y_train, &prepared, &mut clamp_buf);
        }
        assert_eq!(small.size, 4);
        assert!(small.deflates_since_refold > 0);
        let after_small = small.without_block(1, true, &y_train, &prepared, &mut clamp_buf);
        assert_eq!(after_small.size, 3);
        assert_eq!(after_small.deflates_since_refold, 0);

        // Multiplicative SLIM never uses incremental deflate (counter always stays 0).
        let mut mul_ind = SlimIndividual::from_base_expr(
            SlimVersion::MulSig2,
            ExprNode::Terminal(0),
            &x_train,
            None,
            true,
        )
        .unwrap();
        for k in 0..6 {
            let block = make_delta(k, SlimOperator::Mul);
            let sem = block
                .eval_with_scratch(&x_train, &mut scratch, &mut tmp_buf)
                .unwrap();
            mul_ind = mul_ind.with_inflated_block(
                InflatedBlock {
                    block,
                    train_sem: sem,
                    test_sem: None,
                },
                true,
                &y_train,
                &prepared,
                &mut clamp_buf,
            );
        }
        let mul_def = mul_ind.without_block(1, true, &y_train, &prepared, &mut clamp_buf);
        assert_eq!(mul_def.deflates_since_refold, 0);
    }

    #[test]
    fn with_replaced_block_preserves_base_size_resets_refold_and_matches_predict_bit_exact() {
        let x_train = Matrix::from_rows(&[
            vec![1.0, 2.0],
            vec![-3.0, 0.5],
            vec![2.5, -1.25],
            vec![0.75, 4.0],
        ])
        .unwrap();
        let y_train = [1.5, -2.0, 0.5, 3.0];
        let x_test = Matrix::from_rows(&[vec![0.5, 1.5], vec![-1.0, 2.0]]).unwrap();
        let metric = FitnessMetric::Builtin(FitnessKind::Rmse);
        let prepared = PreparedMetric::prepare(&metric, &y_train);
        let mut scratch = EvalScratch::new();
        let mut tmp_buf = Vec::new();
        let mut clamp_buf = Vec::new();

        let base_expr = bin(
            FunctionOp::Add,
            ExprNode::Terminal(0),
            ExprNode::Constant(1.0),
        );
        let mut ind = SlimIndividual::from_base_expr(
            SlimVersion::PlusSig2,
            base_expr.clone(),
            &x_train,
            Some(&x_test),
            true,
        )
        .unwrap()
        .with_n_features(2);

        for k in 0..5 {
            let block = SlimBlock::TwoTreeDelta {
                tree1: bin(
                    FunctionOp::Add,
                    ExprNode::Terminal(0),
                    ExprNode::Constant((k as f64) * 0.2),
                ),
                tree2: ExprNode::Terminal(1),
                ms: 0.4,
                operator: SlimOperator::Sum,
            };
            let train_sem = block
                .eval_with_scratch(&x_train, &mut scratch, &mut tmp_buf)
                .unwrap();
            let test_sem = block
                .eval_with_scratch(&x_test, &mut scratch, &mut tmp_buf)
                .unwrap();
            ind = ind.with_inflated_block(
                InflatedBlock {
                    block,
                    train_sem,
                    test_sem: Some(test_sem),
                },
                true,
                &y_train,
                &prepared,
                &mut clamp_buf,
            );
        }
        // Trigger a fast additive deflate so deflates_since_refold > 0 before replacement.
        ind = ind.without_block(2, true, &y_train, &prepared, &mut clamp_buf);
        assert_eq!(ind.size, 5);
        assert_eq!(ind.deflates_since_refold, 1);

        let replacement = SlimBlock::TwoTreeDelta {
            tree1: ExprNode::Terminal(1),
            tree2: ExprNode::Constant(-2.0),
            ms: 0.75,
            operator: SlimOperator::Sum,
        };
        let rep_train = replacement
            .eval_with_scratch(&x_train, &mut scratch, &mut tmp_buf)
            .unwrap();
        let rep_test = replacement
            .eval_with_scratch(&x_test, &mut scratch, &mut tmp_buf)
            .unwrap();

        // Rejects index 0 and out-of-range indices.
        assert!(ind
            .with_replaced_block(
                0,
                InflatedBlock {
                    block: replacement.clone(),
                    train_sem: rep_train.clone(),
                    test_sem: Some(rep_test.clone()),
                },
                true,
                &y_train,
                &prepared,
                &mut clamp_buf,
            )
            .is_err());
        assert!(ind
            .with_replaced_block(
                ind.size,
                InflatedBlock {
                    block: replacement.clone(),
                    train_sem: rep_train.clone(),
                    test_sem: Some(rep_test.clone()),
                },
                true,
                &y_train,
                &prepared,
                &mut clamp_buf,
            )
            .is_err());

        // Rejects replacing with SlimBlock::Base.
        assert!(ind
            .with_replaced_block(
                1,
                InflatedBlock {
                    block: SlimBlock::Base(base_expr.clone()),
                    train_sem: rep_train.clone(),
                    test_sem: None,
                },
                true,
                &y_train,
                &prepared,
                &mut clamp_buf,
            )
            .is_err());

        let expected_depth = ind.predicted_depth_with_replaced(2, &replacement);
        let replaced = ind
            .with_replaced_block(
                2,
                InflatedBlock {
                    block: replacement.clone(),
                    train_sem: rep_train,
                    test_sem: Some(rep_test),
                },
                true,
                &y_train,
                &prepared,
                &mut clamp_buf,
            )
            .unwrap();

        assert_eq!(replaced.size, ind.size);
        assert_eq!(replaced.depth, expected_depth);
        assert_eq!(replaced.deflates_since_refold, 0);
        assert_eq!(
            *replaced.blocks.as_ref().unwrap()[0],
            SlimBlock::Base(base_expr)
        );
        assert_eq!(*replaced.blocks.as_ref().unwrap()[2], replacement);

        let pred_train = replaced.predict(&x_train).unwrap();
        let cached_train = replaced.aggregated_train_semantics().unwrap();
        assert_eq!(
            pred_train.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            cached_train.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        let exact_unclamped =
            aggregate_unclamped_arc(replaced.train_semantics(), SlimOperator::Sum);
        assert_eq!(
            replaced
                .train_agg_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            exact_unclamped
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            replaced.predict(&x_test).unwrap(),
            replaced.aggregated_test_semantics().unwrap()
        );
    }
}
