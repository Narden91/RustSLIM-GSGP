use crate::algorithms::common::{validate_early_stopping, EarlyStoppingConfig};
use crate::logger::CommonSettingsRecord;
use crate::tree::TreeGrowOptions;
use crate::types::{
    default_constants, FitnessKind, FitnessMetric, FunctionOp, InitializerKind, LogLevel, Matrix,
    Precision, Result, SlimError,
};
use crate::utils::{
    validate_common_inputs, validate_fitness_direction, validate_fitness_targets,
    validate_ms_bounds, validate_probability, CommonValidation,
};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

pub(super) const ALGO_NAME: &str = "StandardGSGP";

/// Geometric semantic mutation operator used by Standard GSGP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GsgpMutator {
    /// Additive two-tree mutation: `t + ms * (sigmoid(r1) - sigmoid(r2))`
    #[default]
    StandardTwoTrees,
    /// Additive one-tree mutation: `t + ms * (1.0 - 2.0 / (1.0 + |r1|))` using raw `r1`
    StandardOneTree,
    /// Multiplicative two-tree mutation: `t * (1.0 + ms * (sigmoid(r1) - sigmoid(r2)))`
    ProductTwoTrees,
    /// Multiplicative one-tree mutation: `t * (1.0 + ms * (1.0 - 2.0 / (1.0 + |r1|)))` using raw `r1`
    ProductOneTree,
}

impl GsgpMutator {
    /// Returns the canonical snake-case mutator identifier recorded in settings logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StandardTwoTrees => "standard_geometric_mutation",
            Self::StandardOneTree => "standard_one_tree_geometric_mutation",
            Self::ProductTwoTrees => "product_two_trees_geometric_mutation",
            Self::ProductOneTree => "product_one_trees_geometric_mutation",
        }
    }

    /// Returns the canonical mutator identifier (alias for [`Self::as_str`]).
    #[must_use]
    pub const fn name(self) -> &'static str {
        self.as_str()
    }
}

impl fmt::Display for GsgpMutator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Configuration for Standard GSGP.
#[derive(Debug, Clone)]
pub struct GsgpConfig {
    /// Dataset name recorded in CSV logs and verbose progress tables.
    pub dataset_name: String,
    /// Number of individuals per generation (`>= 1`).
    pub pop_size: usize,
    /// Number of evolutionary generations to execute (`>= 1`).
    pub n_iter: usize,
    /// Probability of applying geometric semantic crossover (`0.0..=1.0`); mutation uses `1.0 - p_xo`.
    pub p_xo: f64,
    /// Whether top individuals are copied unchanged into the next generation.
    pub elitism: bool,
    /// Number of elite individuals preserved per generation when [`Self::elitism`] is `true`.
    pub n_elites: usize,
    /// Maximum depth for initialized base trees and random mutation/crossover trees (`2..=20`).
    pub init_depth: usize,
    /// Inclusive lower bound for sampling the mutation step `ms` (finite, `<= ms_upper`).
    pub ms_lower: f64,
    /// Exclusive upper bound (or exact value when `ms_lower == ms_upper`) for sampling `ms`.
    pub ms_upper: f64,
    /// Geometric semantic mutation operator applied when crossover is not selected.
    pub mutator: GsgpMutator,
    /// Optional destination path for per-generation CSV logs (writes only when `log_level != None`).
    pub log_path: Option<PathBuf>,
    /// Deterministic PRNG seed controlling initialization, selection, and random trees.
    pub seed: u64,
    /// CSV logging verbosity level (`0..=4`).
    pub log_level: LogLevel,
    /// Whether to print a per-generation progress table to stdout.
    pub verbose: bool,
    /// Whether to store the shared expression DAG so [`super::GsgpTree::predict`] is available.
    pub reconstruct: bool,
    /// Scalar fitness metric used to rank individuals and score elites.
    pub fitness_function: FitnessMetric,
    /// Initial population tree generation strategy.
    pub initializer: InitializerKind,
    /// Whether lower fitness values are better (`true`) or higher values are better (`false`).
    pub minimization: bool,
    /// Probability of sampling a constant leaf rather than a feature terminal (`0.0..=1.0`).
    pub prob_const: f64,
    /// Non-empty set of binary operators allowed inside base and random trees.
    pub tree_functions: Vec<FunctionOp>,
    /// Non-empty set of finite numeric constants allowed as leaf terminals.
    pub tree_constants: Vec<f64>,
    /// Number of Rayon worker threads (`1` for sequential execution).
    pub n_jobs: usize,
    /// Number of candidates sampled per tournament selection (`2..=100_000`).
    pub tournament_size: usize,
    /// Whether to evaluate the elite on `(x_test, y_test)` when test data are provided.
    pub test_elite: bool,
    /// Whether to clamp intermediate GSGP semantic vectors to `[CLAMP_MIN, CLAMP_MAX]`.
    pub clamp_semantics: bool,
    /// Early-stopping and internal validation-split configuration.
    pub early_stopping: EarlyStoppingConfig,
    /// Optional override for recursive terminal-selection probability in `Grow` trees (`None` preserves legacy proportion).
    pub grow_terminal_prob: Option<f64>,
    /// Optional `[lo, hi)` range for sampling continuous Ephemeral Random Constants (ERCs) instead of `tree_constants`.
    pub erc_range: Option<(f64, f64)>,
    /// Working numerical precision used during evolutionary search (default: [`Precision::F64`]).
    pub precision: Precision,
}

impl Default for GsgpConfig {
    fn default() -> Self {
        Self {
            dataset_name: "dataset_1".to_string(),
            pop_size: 100,
            n_iter: 1000,
            p_xo: 0.0,
            elitism: true,
            n_elites: 1,
            init_depth: 8,
            ms_lower: 0.0,
            ms_upper: 1.0,
            mutator: GsgpMutator::StandardTwoTrees,
            log_path: None,
            seed: 74,
            log_level: LogLevel::Basic,
            verbose: false,
            reconstruct: false,
            fitness_function: FitnessMetric::Builtin(FitnessKind::Rmse),
            initializer: InitializerKind::Rhh,
            minimization: true,
            prob_const: 0.2,
            tree_functions: FunctionOp::default_set(),
            tree_constants: default_constants(),
            n_jobs: 1,
            tournament_size: 2,
            test_elite: true,
            clamp_semantics: true,
            early_stopping: EarlyStoppingConfig::default(),
            grow_terminal_prob: None,
            erc_range: None,
            precision: Precision::F64,
        }
    }
}

impl GsgpConfig {
    /// Validates dataset shapes, finiteness, and all GSGP hyperparameters before running evolution.
    ///
    /// # Errors
    ///
    /// Returns [`crate::SlimError::ShapeMismatch`] or [`crate::SlimError::InvalidInput`] for
    /// invalid data, and [`crate::SlimError::InvalidConfig`] for an out-of-range hyperparameter.
    pub fn validate(
        &self,
        x_train: &Matrix,
        y_train: &[f64],
        x_test: Option<&Matrix>,
        y_test: Option<&[f64]>,
    ) -> Result<()> {
        let effective_constants: &[f64] =
            if self.tree_constants.is_empty() && self.erc_range.is_some() {
                &[0.0]
            } else {
                &self.tree_constants
            };
        validate_common_inputs(&CommonValidation {
            x_train,
            y_train,
            x_test,
            y_test,
            pop_size: self.pop_size,
            n_iter: self.n_iter,
            elitism: self.elitism,
            n_elites: self.n_elites,
            init_depth: self.init_depth,
            prob_const: self.prob_const,
            tree_functions: &self.tree_functions,
            tree_constants: effective_constants,
            n_jobs: self.n_jobs,
            tournament_size: self.tournament_size,
        })?;
        validate_probability("p_xo", self.p_xo)?;
        validate_ms_bounds(self.ms_lower, self.ms_upper)?;
        validate_fitness_direction(&self.fitness_function, self.minimization)?;
        validate_fitness_targets(&self.fitness_function, y_train, y_test)?;
        if self.early_stopping.validation_fraction.is_some() && !self.reconstruct {
            return Err(SlimError::InvalidConfig(
                "early_stopping.validation_fraction requires reconstruct = true".into(),
            ));
        }
        self.grow_options().validate()?;
        validate_early_stopping(
            &self.early_stopping,
            x_train.n_rows(),
            y_train,
            self.fitness_function.is_binary_classification(),
        )?;
        Ok(())
    }

    #[inline]
    pub(super) fn grow_options(&self) -> TreeGrowOptions {
        TreeGrowOptions {
            grow_terminal_prob: self.grow_terminal_prob,
            erc_range: self.erc_range,
        }
    }
}

#[derive(Debug, Serialize)]
pub(super) struct GsgpSettingsExtra {
    p_xo: f64,
    p_m: f64,
    ms_lower: f64,
    ms_upper: f64,
    mutator: &'static str,
    reconstruct: bool,
    test_elite: bool,
    clamp_semantics: bool,
    fitness_sigma: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    grow_terminal_prob: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    erc_range: Option<(f64, f64)>,
    #[serde(skip_serializing_if = "Precision::is_default")]
    precision: Precision,
    early_stopping: EarlyStoppingConfig,
}

pub(super) fn settings_summary(
    config: &GsgpConfig,
    effective_n_elites: usize,
    effective_test_elite: bool,
) -> CommonSettingsRecord<'_, GsgpSettingsExtra> {
    CommonSettingsRecord {
        algo: ALGO_NAME,
        dataset_name: &config.dataset_name,
        pop_size: config.pop_size,
        n_iter: config.n_iter,
        elitism: config.elitism,
        n_elites: effective_n_elites,
        init_depth: config.init_depth,
        prob_const: config.prob_const,
        tree_functions: config.tree_functions.iter().map(|op| op.name()).collect(),
        tree_constants: &config.tree_constants,
        fitness_function: config.fitness_function.name(),
        minimization: config.minimization,
        initializer: config.initializer.name(),
        tournament_size: config.tournament_size,
        n_jobs: config.n_jobs,
        seed: config.seed,
        log_level: config.log_level.as_u8(),
        verbose: config.verbose,
        extra: GsgpSettingsExtra {
            p_xo: config.p_xo,
            p_m: 1.0 - config.p_xo,
            ms_lower: config.ms_lower,
            ms_upper: config.ms_upper,
            mutator: config.mutator.as_str(),
            reconstruct: config.reconstruct,
            test_elite: effective_test_elite,
            clamp_semantics: config.clamp_semantics,
            fitness_sigma: config.fitness_function.sigma(),
            grow_terminal_prob: config.grow_terminal_prob,
            erc_range: config.erc_range,
            precision: config.precision,
            early_stopping: config.early_stopping.clone(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SlimError;

    #[test]
    fn defaults_match_python_gsgp_config() {
        let cfg = GsgpConfig::default();
        assert_eq!(cfg.dataset_name, "dataset_1");
        assert_eq!(cfg.pop_size, 100);
        assert_eq!(cfg.n_iter, 1000);
        assert_eq!(cfg.p_xo, 0.0);
        assert!(cfg.elitism);
        assert_eq!(cfg.n_elites, 1);
        assert_eq!(cfg.init_depth, 8);
        assert_eq!(cfg.ms_lower, 0.0);
        assert_eq!(cfg.ms_upper, 1.0);
        assert_eq!(cfg.mutator, GsgpMutator::StandardTwoTrees);
        assert!(cfg.log_path.is_none());
        assert_eq!(cfg.seed, 74);
        assert_eq!(cfg.log_level, LogLevel::Basic);
        assert!(!cfg.verbose);
        assert!(!cfg.reconstruct);
        assert_eq!(cfg.fitness_function.name(), "rmse");
        assert_eq!(cfg.initializer, InitializerKind::Rhh);
        assert!(cfg.minimization);
        assert_eq!(cfg.prob_const, 0.2);
        assert_eq!(cfg.tree_functions, FunctionOp::default_set());
        assert_eq!(cfg.tree_constants, default_constants());
        assert_eq!(cfg.n_jobs, 1);
        assert_eq!(cfg.tournament_size, 2);
        assert!(cfg.test_elite);
        assert!(cfg.clamp_semantics);
    }

    #[test]
    fn mutator_as_str_and_display_match_canonical_names() {
        let cases = [
            (GsgpMutator::StandardTwoTrees, "standard_geometric_mutation"),
            (
                GsgpMutator::StandardOneTree,
                "standard_one_tree_geometric_mutation",
            ),
            (
                GsgpMutator::ProductTwoTrees,
                "product_two_trees_geometric_mutation",
            ),
            (
                GsgpMutator::ProductOneTree,
                "product_one_trees_geometric_mutation",
            ),
        ];
        for (mutator, expected) in cases {
            assert_eq!(mutator.as_str(), expected);
            assert_eq!(mutator.name(), expected);
            assert_eq!(mutator.to_string(), expected);
        }
    }

    #[test]
    fn validate_checks_p_xo_ms_bounds_and_fitness_direction() {
        let x = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        let y = [1.0, 2.0];
        let valid = GsgpConfig {
            pop_size: 4,
            n_iter: 2,
            init_depth: 3,
            ..GsgpConfig::default()
        };
        assert!(valid.validate(&x, &y, None, None).is_ok());

        let bad_pxo = GsgpConfig {
            p_xo: 1.5,
            ..valid.clone()
        };
        assert!(matches!(
            bad_pxo.validate(&x, &y, None, None),
            Err(SlimError::InvalidConfig(_))
        ));

        let bad_ms = GsgpConfig {
            ms_lower: 2.0,
            ms_upper: 1.0,
            ..valid.clone()
        };
        assert!(matches!(
            bad_ms.validate(&x, &y, None, None),
            Err(SlimError::InvalidConfig(_))
        ));

        let bad_r2 = GsgpConfig {
            fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
            minimization: true,
            ..valid.clone()
        };
        assert!(matches!(
            bad_r2.validate(&x, &y, None, None),
            Err(SlimError::InvalidConfig(_))
        ));

        let ok_r2 = GsgpConfig {
            fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
            minimization: false,
            ..valid
        };
        assert!(ok_r2.validate(&x, &y, None, None).is_ok());
    }

    #[test]
    fn settings_summary_uses_canonical_common_record_schema() {
        let cfg = GsgpConfig {
            p_xo: 0.25,
            elitism: false,
            n_elites: 3,
            mutator: GsgpMutator::ProductOneTree,
            verbose: true,
            log_level: LogLevel::Diversity,
            ..GsgpConfig::default()
        };
        let summary = settings_summary(&cfg, 0, false);
        let value = serde_json::to_value(&summary).unwrap();
        assert_eq!(value["algo"], ALGO_NAME);
        assert_eq!(value["p_xo"], 0.25);
        assert_eq!(value["p_m"], 0.75);
        assert_eq!(value["n_elites"], 0);
        assert_eq!(value["test_elite"], false);
        assert_eq!(value["clamp_semantics"], true);
        assert_eq!(value["log_level"], 2);
        assert_eq!(value["initializer"], "rhh");
        assert_eq!(value["mutator"], "product_one_trees_geometric_mutation");
        assert_eq!(value["verbose"], true);
        assert_eq!(
            value["tree_functions"],
            serde_json::json!(["add", "subtract", "multiply", "divide"])
        );
        assert!(value["fitness_sigma"].is_null());

        let sig_cfg = GsgpConfig {
            fitness_function: FitnessMetric::SigmoidRmse { sigma: 2.0 },
            ..cfg
        };
        let sig_val = serde_json::to_value(settings_summary(&sig_cfg, 0, false)).unwrap();
        assert_eq!(sig_val["fitness_sigma"], 2.0);
    }

    #[test]
    fn v05_defaults_and_grow_erc_validation() {
        let cfg = GsgpConfig::default();
        assert_eq!(cfg.grow_terminal_prob, None);
        assert_eq!(cfg.erc_range, None);

        let default_json = serde_json::to_value(settings_summary(&cfg, 1, true)).unwrap();
        let obj = default_json.as_object().unwrap();
        assert!(!obj.contains_key("grow_terminal_prob"));
        assert!(!obj.contains_key("erc_range"));

        let x = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        let y = [1.0, 2.0];
        let base = GsgpConfig {
            pop_size: 4,
            n_iter: 2,
            init_depth: 3,
            ..GsgpConfig::default()
        };
        let ok = GsgpConfig {
            grow_terminal_prob: Some(0.5),
            erc_range: Some((-2.0, 2.0)),
            ..base.clone()
        };
        assert!(ok.validate(&x, &y, None, None).is_ok());

        for bad_prob in [0.0, 1.0, -0.2, f64::NAN, f64::INFINITY] {
            let bad = GsgpConfig {
                grow_terminal_prob: Some(bad_prob),
                ..base.clone()
            };
            assert!(matches!(
                bad.validate(&x, &y, None, None),
                Err(SlimError::InvalidConfig(_))
            ));
        }

        for bad_erc in [(3.0, -1.0), (f64::NAN, 1.0), (0.0, f64::INFINITY)] {
            let bad = GsgpConfig {
                erc_range: Some(bad_erc),
                ..base.clone()
            };
            assert!(matches!(
                bad.validate(&x, &y, None, None),
                Err(SlimError::InvalidConfig(_))
            ));
        }
    }
}
