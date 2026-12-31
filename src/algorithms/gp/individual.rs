use crate::fitness::PreparedMetric;
use crate::fs_io::{load_json, save_json_atomic};
use crate::tree::{EvalScratch, ExprNode};
use crate::types::{FitnessMetric, Matrix, Result};
use crate::utils::{check_matching_samples, check_n_features};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A candidate expression tree individual evolved by Standard GP.
///
/// On deserialization, `depth` and `node_count` are always recomputed from `expr` so
/// loaded metadata cannot drift out of sync with the expression tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "RawGpIndividual")]
pub struct GpIndividual {
    /// Root expression tree evaluated during prediction.
    pub expr: ExprNode,
    /// Maximum depth of `expr` (a single leaf has depth `1`).
    pub depth: usize,
    /// Total number of nodes in `expr`.
    pub node_count: usize,
    /// Optional training fitness score (`NaN` and `±Infinity` roundtrip losslessly in JSON).
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub fitness: Option<f64>,
    /// Optional test fitness score (`NaN` and `±Infinity` roundtrip losslessly in JSON).
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub test_fitness: Option<f64>,
    /// Optional expected feature count recorded during training and checked in [`Self::predict`].
    #[serde(default)]
    pub n_features: Option<usize>,
}

#[derive(Deserialize)]
struct RawGpIndividual {
    expr: ExprNode,
    #[serde(default)]
    depth: Option<usize>,
    #[serde(default)]
    node_count: Option<usize>,
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    fitness: Option<f64>,
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    test_fitness: Option<f64>,
    #[serde(default)]
    n_features: Option<usize>,
}

impl From<RawGpIndividual> for GpIndividual {
    fn from(raw: RawGpIndividual) -> Self {
        let _ = (raw.depth, raw.node_count);
        let (depth, node_count) = raw.expr.depth_and_node_count();
        Self {
            expr: raw.expr,
            depth,
            node_count,
            fitness: raw.fitness,
            test_fitness: raw.test_fitness,
            n_features: raw.n_features,
        }
    }
}

impl GpIndividual {
    /// Constructs an unevaluated individual from an expression tree.
    #[must_use]
    pub fn from_expr(expr: ExprNode) -> Self {
        let (depth, node_count) = expr.depth_and_node_count();
        Self {
            expr,
            depth,
            node_count,
            fitness: None,
            test_fitness: None,
            n_features: None,
        }
    }

    /// Records the expected input feature count to validate on [`Self::predict`].
    #[must_use]
    pub fn with_n_features(mut self, n_features: usize) -> Self {
        self.n_features = Some(n_features);
        self
    }

    /// Clones this individual for an unchanged fallback offspring copy, preserving its precomputed
    /// `depth`, `node_count`, `fitness`, and `n_features` while clearing `test_fitness`.
    #[must_use]
    pub(super) fn clone_preserving_fitness(&self) -> Self {
        Self {
            expr: self.expr.clone(),
            depth: self.depth,
            node_count: self.node_count,
            fitness: self.fitness,
            test_fitness: None,
            n_features: self.n_features,
        }
    }

    pub(super) fn check_n_features(&self, x: &Matrix) -> Result<()> {
        check_n_features(self.n_features, x)
    }

    /// Evaluates the individual's expression tree over feature matrix `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::ShapeMismatch`](crate::types::SlimError::ShapeMismatch) if
    /// [`Self::n_features`] is set and does not match `x.n_cols()`, or
    /// [`SlimError::InvalidInput`](crate::types::SlimError::InvalidInput) if a tree terminal index
    /// exceeds `x.n_cols()`.
    pub fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        self.check_n_features(x)?;
        self.expr.eval(x)
    }

    /// Evaluates fitness against `(x, y)`, storing it in `test_fitness` if `testing` is true,
    /// otherwise in `fitness`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::ShapeMismatch`](crate::types::SlimError::ShapeMismatch) if
    /// `x.n_rows() != y.len()` or [`Self::n_features`] mismatches `x.n_cols()`, or
    /// [`SlimError::InvalidInput`](crate::types::SlimError::InvalidInput) if a tree terminal index
    /// is out of bounds.
    pub fn evaluate(
        &mut self,
        metric: &FitnessMetric,
        x: &Matrix,
        y: &[f64],
        testing: bool,
    ) -> Result<f64> {
        check_matching_samples(x, y)?;
        self.check_n_features(x)?;
        let prepared = PreparedMetric::prepare(metric, y);
        let mut scratch = EvalScratch::new();
        let mut pred_buf = Vec::new();
        self.evaluate_prepared(&prepared, x, y, testing, &mut scratch, &mut pred_buf)
    }

    pub(super) fn evaluate_prepared(
        &mut self,
        metric: &PreparedMetric<'_>,
        x: &Matrix,
        y: &[f64],
        testing: bool,
        scratch: &mut EvalScratch,
        pred_buf: &mut Vec<f64>,
    ) -> Result<f64> {
        check_matching_samples(x, y)?;
        self.check_n_features(x)?;
        let fit = self
            .expr
            .eval_prepared_fitness(x, y, metric, scratch, pred_buf)?;
        if testing {
            self.test_fitness = Some(fit);
        } else {
            self.fitness = Some(fit);
        }
        Ok(fit)
    }

    /// Returns the indented tree representation matching `GP.Tree.get_tree_representation()`.
    #[must_use]
    pub fn get_tree_representation(&self) -> String {
        self.expr.format_indented("")
    }

    /// Prints the indented tree representation to stdout.
    pub fn print_tree_representation(&self) {
        print!("{}", self.get_tree_representation());
    }

    /// Serializes the individual to JSON at `path`, creating parent directories if needed.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Serialization`](crate::types::SlimError::Serialization) if JSON
    /// encoding fails or [`SlimError::Io`](crate::types::SlimError::Io) on filesystem errors.
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        save_json_atomic(path, self)
    }

    /// Deserializes a previously saved individual from JSON at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Io`](crate::types::SlimError::Io) if reading fails,
    /// [`SlimError::InvalidInput`](crate::types::SlimError::InvalidInput) if the file exceeds the
    /// maximum permitted JSON size, or
    /// [`SlimError::Serialization`](crate::types::SlimError::Serialization) on invalid JSON.
    pub fn load_from_file(path: &Path) -> Result<Self> {
        load_json(path)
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
        assert!(ind.n_features.is_none());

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

    #[test]
    fn serde_roundtrips_non_finite_fitness_and_validates_n_features() {
        let mut ind = GpIndividual::from_expr(ExprNode::Constant(5.0)).with_n_features(2);
        ind.fitness = Some(f64::NAN);
        ind.test_fitness = Some(f64::NEG_INFINITY);

        let path = temp_path("non_finite", "json");
        ind.save_to_file(&path).unwrap();
        let loaded = GpIndividual::load_from_file(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert!(loaded.fitness.unwrap().is_nan());
        assert_eq!(loaded.test_fitness, Some(f64::NEG_INFINITY));
        assert_eq!(loaded.n_features, Some(2));

        let x_ok = Matrix::from_rows(&[vec![1.0, 2.0]]).unwrap();
        let x_bad = Matrix::from_rows(&[vec![1.0, 2.0, 3.0]]).unwrap();
        assert_eq!(loaded.predict(&x_ok).unwrap(), vec![5.0]);
        assert!(matches!(
            loaded.predict(&x_bad),
            Err(SlimError::ShapeMismatch { .. })
        ));

        // Legacy JSON missing optional fitness/test_fitness/n_features defaults them to None.
        let legacy_json = serde_json::json!({ "expr": ExprNode::Terminal(0) });
        let legacy: GpIndividual = serde_json::from_value(legacy_json).unwrap();
        assert!(legacy.fitness.is_none());
        assert!(legacy.test_fitness.is_none());
        assert!(legacy.n_features.is_none());
    }
}
