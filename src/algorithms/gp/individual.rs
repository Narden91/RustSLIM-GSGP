use crate::algorithms::common;
use crate::fitness::evaluate_fitness;
use crate::tree::{EvalScratch, ExprNode};
use crate::types::{FitnessMetric, Matrix, Result};
use crate::utils::check_matching_samples;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A candidate expression tree individual evolved by Standard GP.
///
/// On deserialization, `depth` and `node_count` are always recomputed from `expr` so
/// loaded metadata cannot drift out of sync with the expression tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "RawGpIndividual")]
pub struct GpIndividual {
    pub expr: ExprNode,
    pub depth: usize,
    pub node_count: usize,
    pub fitness: Option<f64>,
    pub test_fitness: Option<f64>,
}

#[derive(Deserialize)]
struct RawGpIndividual {
    expr: ExprNode,
    #[serde(default)]
    depth: Option<usize>,
    #[serde(default)]
    node_count: Option<usize>,
    fitness: Option<f64>,
    test_fitness: Option<f64>,
}

impl From<RawGpIndividual> for GpIndividual {
    fn from(raw: RawGpIndividual) -> Self {
        let _ = (raw.depth, raw.node_count);
        let depth = raw.expr.depth();
        let node_count = raw.expr.node_count();
        Self {
            expr: raw.expr,
            depth,
            node_count,
            fitness: raw.fitness,
            test_fitness: raw.test_fitness,
        }
    }
}

impl GpIndividual {
    /// Constructs an unevaluated individual from an expression tree.
    pub fn from_expr(expr: ExprNode) -> Self {
        let depth = expr.depth();
        Self::from_expr_with_depth(expr, depth)
    }

    pub(super) fn from_expr_with_depth(expr: ExprNode, depth: usize) -> Self {
        debug_assert_eq!(depth, expr.depth());
        let node_count = expr.node_count();
        Self {
            expr,
            depth,
            node_count,
            fitness: None,
            test_fitness: None,
        }
    }

    /// Evaluates the individual's expression tree over feature matrix `x`.
    pub fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        self.expr.eval(x)
    }

    /// Evaluates fitness against `(x, y)`, storing it in `test_fitness` if `testing` is true,
    /// otherwise in `fitness`.
    pub fn evaluate(
        &mut self,
        metric: &FitnessMetric,
        x: &Matrix,
        y: &[f64],
        testing: bool,
    ) -> Result<f64> {
        let mut scratch = EvalScratch::new();
        let mut pred_buf = Vec::new();
        self.evaluate_with_scratch(metric, x, y, testing, &mut scratch, &mut pred_buf)
    }

    pub(super) fn evaluate_with_scratch(
        &mut self,
        metric: &FitnessMetric,
        x: &Matrix,
        y: &[f64],
        testing: bool,
        scratch: &mut EvalScratch,
        pred_buf: &mut Vec<f64>,
    ) -> Result<f64> {
        check_matching_samples(x, y)?;
        self.expr.eval_into(x, scratch, pred_buf)?;
        let fit = evaluate_fitness(metric, y, pred_buf);
        if testing {
            self.test_fitness = Some(fit);
        } else {
            self.fitness = Some(fit);
        }
        Ok(fit)
    }

    /// Returns the indented tree representation matching `GP.Tree.get_tree_representation()`.
    pub fn get_tree_representation(&self) -> String {
        self.expr.format_indented("")
    }

    /// Prints the indented tree representation to stdout.
    pub fn print_tree_representation(&self) {
        print!("{}", self.get_tree_representation());
    }

    /// Serializes the individual to JSON at `path`, creating parent directories if needed.
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        common::save_json_atomic(self, path)
    }

    /// Deserializes a previously saved individual from JSON at `path`.
    pub fn load_from_file(path: &Path) -> Result<Self> {
        common::load_json(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{FitnessKind, FunctionOp, SlimError};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_path(label: &str, ext: &str) -> PathBuf {
        let seq = TEST_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "slim_gsgp_gp_unit_{label}_{}_{}.{ext}",
            std::process::id(),
            seq
        ))
    }

    #[test]
    fn individual_eval_representation_and_file_roundtrip() {
        let (x, y) = super::super::small_dataset();
        let expr = ExprNode::Binary {
            op: FunctionOp::Add,
            left: Box::new(ExprNode::Terminal(0)),
            right: Box::new(ExprNode::Terminal(1)),
        };
        let mut ind = GpIndividual::from_expr(expr);
        assert_eq!(ind.depth, 2);
        assert_eq!(ind.node_count, 3);
        assert!(ind.fitness.is_none());
        assert!(ind.test_fitness.is_none());

        let metric = FitnessMetric::from(FitnessKind::Rmse);
        let train_fit = ind.evaluate(&metric, &x, &y, false).unwrap();
        assert!(train_fit.abs() < 1e-12);
        assert_eq!(ind.fitness, Some(train_fit));
        assert!(ind.test_fitness.is_none());

        let test_fit = ind.evaluate(&metric, &x, &y, true).unwrap();
        assert_eq!(ind.test_fitness, Some(test_fit));

        // Mismatched y length returns ShapeMismatch instead of panicking.
        assert!(matches!(
            ind.evaluate(&metric, &x, &[1.0], false),
            Err(SlimError::ShapeMismatch { .. })
        ));

        let repr = ind.get_tree_representation();
        assert_eq!(repr, "add(\n  x0\n  x1\n)\n");

        let path = temp_path("ind_roundtrip", "json");
        ind.save_to_file(&path).unwrap();
        let loaded = GpIndividual::load_from_file(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(loaded, ind);
    }

    #[test]
    fn serde_recomputes_corrupted_depth_and_node_count() {
        let expr = ExprNode::Binary {
            op: FunctionOp::Multiply,
            left: Box::new(ExprNode::Binary {
                op: FunctionOp::Add,
                left: Box::new(ExprNode::Terminal(0)),
                right: Box::new(ExprNode::Constant(2.0)),
            }),
            right: Box::new(ExprNode::Terminal(1)),
        };
        let mut ind = GpIndividual::from_expr(expr);
        ind.fitness = Some(0.25);
        ind.test_fitness = Some(0.5);
        assert_eq!(ind.depth, 3);
        assert_eq!(ind.node_count, 5);

        let mut value = serde_json::to_value(&ind).unwrap();
        value["depth"] = serde_json::json!(999);
        value["node_count"] = serde_json::json!(0);

        let path = temp_path("corrupt_meta", "json");
        fs::write(&path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
        let loaded = GpIndividual::load_from_file(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(loaded.depth, 3);
        assert_eq!(loaded.node_count, 5);
        assert_eq!(loaded, ind);
    }
}
