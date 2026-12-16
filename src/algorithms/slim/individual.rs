use super::block::{aggregate_arc_semantics, aggregate_slim_semantics, SlimBlock};
use crate::fitness::evaluate_fitness;
use crate::tree::ExprNode;
use crate::types::{FitnessMetric, Matrix, Result, SlimError, SlimOperator, SlimVersion};
use serde::{Deserialize, Serialize, Serializer};
use std::fs;
use std::path::Path;
use std::sync::Arc;

pub(super) fn compute_individual_nodes(nodes_collection: &[usize]) -> usize {
    nodes_collection.iter().sum::<usize>() + nodes_collection.len().saturating_sub(1)
}

pub(super) fn compute_individual_depth(depth_collection: &[usize]) -> usize {
    if depth_collection.is_empty() {
        return 0;
    }
    let size = depth_collection.len() as isize;
    let max_adjusted = depth_collection
        .iter()
        .enumerate()
        .map(|(i, &d)| {
            if i == 0 {
                d as isize
            } else {
                d as isize - (i as isize - 1)
            }
        })
        .max()
        .unwrap_or(0);
    (max_adjusted + (size - 1)).max(0) as usize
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
    fitness: Option<f64>,
    #[serde(default)]
    test_fitness: Option<f64>,
}

fn check_delta_operator(version: SlimVersion, idx: usize, operator: SlimOperator) -> Result<()> {
    if operator != version.operator() {
        return Err(SlimError::Serialization(format!(
            "block {idx} operator {:?} does not match {version} operator {:?}",
            operator,
            version.operator()
        )));
    }
    Ok(())
}

fn check_delta_ms(idx: usize, ms: f64) -> Result<()> {
    if !ms.is_finite() {
        return Err(SlimError::Serialization(format!(
            "block {idx} mutation step ms must be finite"
        )));
    }
    Ok(())
}

fn validate_block_for_version(version: SlimVersion, idx: usize, block: &SlimBlock) -> Result<()> {
    match block {
        SlimBlock::Base(_) => Err(SlimError::Serialization(format!(
            "block {idx} cannot be SlimBlock::Base; only block 0 may be a base tree"
        ))),
        SlimBlock::TwoTreeDelta { operator, ms, .. } => {
            if !version.two_trees() {
                return Err(SlimError::Serialization(format!(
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
                return Err(SlimError::Serialization(format!(
                    "block {idx} is OneTreeDelta, incompatible with {version}"
                )));
            }
            check_delta_operator(version, idx, *operator)?;
            if *sigmoid != version.uses_sigmoid() {
                return Err(SlimError::Serialization(format!(
                    "block {idx} sigmoid flag ({sigmoid}) does not match {version} ({})",
                    version.uses_sigmoid()
                )));
            }
            check_delta_ms(idx, *ms)
        }
    }
}

fn from_raw_with_blocks(raw: RawSlimIndividual, blocks: Vec<SlimBlock>) -> Result<SlimIndividual> {
    if blocks.is_empty() {
        return Err(SlimError::Serialization(
            "SLIM individual blocks cannot be empty".into(),
        ));
    }
    if !matches!(blocks[0], SlimBlock::Base(_)) {
        return Err(SlimError::Serialization(
            "block 0 of SLIM individual must be SlimBlock::Base".into(),
        ));
    }
    for (idx, block) in blocks.iter().enumerate().skip(1) {
        validate_block_for_version(raw.version, idx, block)?;
    }
    let mut individual = SlimIndividual::from_blocks(raw.version, blocks);
    individual.fitness = raw.fitness;
    individual.test_fitness = raw.test_fitness;
    Ok(individual)
}

fn from_raw_without_blocks(raw: RawSlimIndividual) -> Result<SlimIndividual> {
    if raw.size == 0 {
        return Err(SlimError::Serialization(
            "SLIM individual size must be at least 1".into(),
        ));
    }
    if raw.nodes_collection.len() != raw.size {
        return Err(SlimError::Serialization(format!(
            "nodes_collection length ({}) must equal size ({})",
            raw.nodes_collection.len(),
            raw.size
        )));
    }
    if raw.depth_collection.len() != raw.size {
        return Err(SlimError::Serialization(format!(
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
    );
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
    pub version: SlimVersion,
    #[serde(serialize_with = "serialize_arc_blocks")]
    pub blocks: Option<Vec<Arc<SlimBlock>>>,
    pub size: usize,
    pub nodes_collection: Vec<usize>,
    pub nodes_count: usize,
    pub depth_collection: Vec<usize>,
    pub depth: usize,
    pub fitness: Option<f64>,
    pub test_fitness: Option<f64>,
    #[serde(skip)]
    train_semantics: Vec<Arc<Vec<f64>>>,
    #[serde(skip)]
    test_semantics: Option<Vec<Arc<Vec<f64>>>>,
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
            && self.fitness == other.fitness
            && self.test_fitness == other.test_fitness
    }
}

impl SlimIndividual {
    fn from_parts(
        version: SlimVersion,
        blocks: Option<Vec<Arc<SlimBlock>>>,
        nodes_collection: Vec<usize>,
        depth_collection: Vec<usize>,
        train_semantics: Vec<Arc<Vec<f64>>>,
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
            fitness: None,
            test_fitness: None,
            train_semantics,
            test_semantics,
        }
    }

    /// Constructs a `SlimIndividual` from explicit structural blocks (without cached semantics).
    pub fn from_blocks(version: SlimVersion, blocks: Vec<SlimBlock>) -> Self {
        let arc_blocks: Vec<Arc<SlimBlock>> = blocks.into_iter().map(Arc::new).collect();
        let nodes_collection: Vec<usize> = arc_blocks.iter().map(|b| b.node_count()).collect();
        let depth_collection: Vec<usize> = arc_blocks.iter().map(|b| b.depth()).collect();
        Self::from_parts(
            version,
            Some(arc_blocks),
            nodes_collection,
            depth_collection,
            Vec::new(),
            None,
        )
    }

    /// Cached per-block training semantics (empty after [`Self::load_from_file`]).
    pub fn train_semantics(&self) -> &[Arc<Vec<f64>>] {
        &self.train_semantics
    }

    /// Cached per-block testing semantics, if evaluated during evolution.
    pub fn test_semantics(&self) -> Option<&[Arc<Vec<f64>>]> {
        self.test_semantics.as_deref()
    }

    /// Returns the aggregated, clamped training semantics if cached.
    pub fn aggregated_train_semantics(&self) -> Option<Vec<f64>> {
        if self.train_semantics.is_empty() {
            None
        } else {
            Some(aggregate_arc_semantics(
                &self.train_semantics,
                self.version.operator(),
            ))
        }
    }

    /// Returns the aggregated, clamped testing semantics if cached.
    pub fn aggregated_test_semantics(&self) -> Option<Vec<f64>> {
        self.test_semantics
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|s| aggregate_arc_semantics(s, self.version.operator()))
    }

    /// Evaluates this individual on `x` by replaying all structural blocks.
    ///
    /// Returns [`SlimError::PredictionUnavailable`] if `reconstruct` was `false`.
    pub fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        let Some(blocks) = &self.blocks else {
            return Err(SlimError::PredictionUnavailable(
                "reconstruct was set to false; predict() is unavailable",
            ));
        };
        if blocks.is_empty() {
            return Err(SlimError::InvalidInput(
                "cannot predict with an empty SLIM individual".into(),
            ));
        }
        let mut evaluated = Vec::with_capacity(blocks.len());
        for block in blocks {
            evaluated.push(block.eval(x)?);
        }
        let refs: Vec<&[f64]> = evaluated.iter().map(Vec::as_slice).collect();
        Ok(aggregate_slim_semantics(&refs, self.version.operator()))
    }

    /// Formats the individual's block chain matching `individual.py` and `show_individual`.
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

    /// Serializes the individual to JSON at `path` (creating parent directories if needed).
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json)?;
        Ok(())
    }

    /// Deserializes a saved [`SlimIndividual`] from JSON at `path`.
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path)?;
        let individual = serde_json::from_str(&content)?;
        Ok(individual)
    }

    pub(super) fn from_base_expr(
        version: SlimVersion,
        expr: ExprNode,
        x_train: &Matrix,
        x_test_active: Option<&Matrix>,
        reconstruct: bool,
    ) -> Result<Self> {
        let train_sem = Arc::new(expr.eval(x_train)?);
        let test_sem = match x_test_active {
            Some(xt) => Some(vec![Arc::new(expr.eval(xt)?)]),
            None => None,
        };
        let block = SlimBlock::Base(expr);
        let nodes = block.node_count();
        let depth = block.depth();
        Ok(Self::from_parts(
            version,
            reconstruct.then(|| vec![Arc::new(block)]),
            vec![nodes],
            vec![depth],
            vec![train_sem],
            test_sem,
        ))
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
            fitness: None,
            test_fitness: None,
            train_semantics: self.train_semantics.clone(),
            test_semantics: self.test_semantics.clone(),
        }
    }

    pub(super) fn with_appended_block(
        &self,
        block: SlimBlock,
        x_train: &Matrix,
        x_test_active: Option<&Matrix>,
        reconstruct: bool,
    ) -> Result<Self> {
        let block_nodes = block.node_count();
        let block_depth = block.depth();
        let train_block_sem = Arc::new(block.eval(x_train)?);
        let test_semantics = match (&self.test_semantics, x_test_active) {
            (Some(parent_te), Some(xt)) => {
                let mut next = parent_te.clone();
                next.push(Arc::new(block.eval(xt)?));
                Some(next)
            }
            _ => None,
        };

        let mut train_semantics = self.train_semantics.clone();
        train_semantics.push(train_block_sem);

        let blocks = reconstruct.then(|| {
            let mut next = self.blocks.clone().unwrap_or_default();
            next.push(Arc::new(block));
            next
        });

        let mut nodes_collection = self.nodes_collection.clone();
        nodes_collection.push(block_nodes);
        let mut depth_collection = self.depth_collection.clone();
        depth_collection.push(block_depth);

        Ok(Self::from_parts(
            self.version,
            blocks,
            nodes_collection,
            depth_collection,
            train_semantics,
            test_semantics,
        ))
    }

    pub(super) fn without_block(&self, remove_idx: usize, reconstruct: bool) -> Self {
        let mut train_semantics = self.train_semantics.clone();
        train_semantics.remove(remove_idx);

        let test_semantics = self.test_semantics.as_ref().map(|te| {
            let mut next = te.clone();
            next.remove(remove_idx);
            next
        });

        let blocks = if reconstruct {
            self.blocks.as_ref().map(|b| {
                let mut next = b.clone();
                next.remove(remove_idx);
                next
            })
        } else {
            None
        };

        let mut nodes_collection = self.nodes_collection.clone();
        nodes_collection.remove(remove_idx);
        let mut depth_collection = self.depth_collection.clone();
        depth_collection.remove(remove_idx);

        Self::from_parts(
            self.version,
            blocks,
            nodes_collection,
            depth_collection,
            train_semantics,
            test_semantics,
        )
    }

    pub(super) fn predicted_depth_with(&self, block: &SlimBlock) -> usize {
        let mut depths = Vec::with_capacity(self.depth_collection.len() + 1);
        depths.extend_from_slice(&self.depth_collection);
        depths.push(block.depth());
        compute_individual_depth(&depths)
    }

    pub(super) fn evaluate_test_fitness(&mut self, y_test: &[f64], metric: &FitnessMetric) {
        if let Some(agg) = self.aggregated_test_semantics() {
            self.test_fitness = Some(evaluate_fitness(metric, y_test, &agg));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::FunctionOp;

    fn bin(op: FunctionOp, left: ExprNode, right: ExprNode) -> ExprNode {
        ExprNode::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    #[test]
    fn individual_depth_uses_signed_adjustment_without_clamping() {
        // Large chain where d - (i - 1) becomes negative for later blocks.
        // i=0: 2, i=1: 4-0=4, i=2: 4-1=3, ..., i=6: 4-5=-1, i=7: 4-6=-2 -> max=4, 4+7=11.
        assert_eq!(compute_individual_depth(&[2, 4, 4, 4, 4, 4, 4, 4]), 11);
        // Deep final block dominates: i=0: 2, i=1: 3, i=2: 10-1=9 -> max=9, 9+2=11.
        assert_eq!(compute_individual_depth(&[2, 3, 10]), 11);
        // Single block: depth unchanged.
        assert_eq!(compute_individual_depth(&[5]), 5);
        // Small uniform depths: i=0: 1, i=1: 1, i=2: 0, i=3: -1 -> max=1, 1+3=4.
        assert_eq!(compute_individual_depth(&[1, 1, 1, 1]), 4);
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
    fn serde_roundtrip_equals_original_ignoring_cached_semantics() {
        let x_train = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, -1.0]]).unwrap();
        let x_test = Matrix::from_rows(&[vec![2.0, 0.5]]).unwrap();
        let base_expr = bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Constant(2.0));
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
            .with_appended_block(delta, &x_train, Some(&x_test), true)
            .unwrap();
        original.fitness = Some(1.25);
        original.test_fitness = Some(0.75);
        assert!(!original.train_semantics().is_empty());
        assert!(original.test_semantics().is_some());

        let json = serde_json::to_string(&original).unwrap();
        let loaded: SlimIndividual = serde_json::from_str(&json).unwrap();
        assert!(loaded.train_semantics().is_empty());
        assert!(loaded.test_semantics().is_none());
        assert_eq!(loaded, original);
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

        // blocks: None validation & recomputation.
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
}
