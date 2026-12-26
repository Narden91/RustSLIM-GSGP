use crate::algorithms::common::{validate_early_stopping, EarlyStoppingConfig};
use crate::logger::CommonSettingsRecord;
use crate::types::{
    default_constants, FitnessKind, FitnessMetric, FunctionOp, InitializerKind, LogLevel, Matrix,
    Result, SlimError,
};
use crate::utils::{
    validate_common_inputs, validate_fitness_direction, validate_fitness_targets,
    validate_probability, CommonValidation,
};
use serde::Serialize;
use std::path::PathBuf;

pub(super) const ALGO_NAME: &str = "StandardGP";

/// Configuration for the Standard Genetic Programming (`gp`) algorithm.
#[derive(Debug, Clone)]
pub struct GpConfig {
    /// Human-readable dataset identifier written to CSV logs and verbose progress tables.
    pub dataset_name: String,
    /// Number of individuals per generation (`>= 1`).
    pub pop_size: usize,
    /// Number of evolutionary generations executed after initialization (`>= 1`).
    pub n_iter: usize,
    /// Crossover probability in `[0.0, 1.0]`; subtree mutation runs with probability `1.0 - p_xo`.
    pub p_xo: f64,
    /// Whether top-performing individuals are copied unchanged into the next generation.
    pub elitism: bool,
    /// Number of elites preserved per generation when [`Self::elitism`] is `true`.
    pub n_elites: usize,
    /// Optional upper bound on expression tree depth (`None` disables the depth cap).
    pub max_depth: Option<usize>,
    /// Maximum tree depth used during population initialization (`2..=20`).
    pub init_depth: usize,
    /// Optional CSV output path; when `None`, no log or settings files are written.
    pub log_path: Option<PathBuf>,
    /// Deterministic PRNG seed for initialization, selection, and variation operators.
    pub seed: u64,
    /// CSV logging verbosity level ([`LogLevel::None`] disables file output).
    pub log_level: LogLevel,
    /// Whether to print a formatted per-generation progress table to stdout.
    pub verbose: bool,
    /// Optimization direction (`true` minimizes fitness; `false` maximizes fitness).
    pub minimization: bool,
    /// Objective fitness metric evaluated against targets.
    pub fitness_function: FitnessMetric,
    /// Tree initialization strategy (`rhh`, `grow`, or `full`).
    pub initializer: InitializerKind,
    /// Number of worker threads for population evaluation (`1` runs sequentially).
    pub n_jobs: usize,
    /// Probability of sampling a constant instead of a feature terminal (`0.0..=1.0`).
    pub prob_const: f64,
    /// Non-empty set of binary operators available in expression trees.
    pub tree_functions: Vec<FunctionOp>,
    /// Non-empty pool of finite constant terminals.
    pub tree_constants: Vec<f64>,
    /// Number of individuals sampled per tournament selection (`2..=100_000`).
    pub tournament_size: usize,
    /// Whether to evaluate the elite on `(x_test, y_test)` when test data is supplied.
    pub test_elite: bool,
    /// Early-stopping and internal validation-split configuration.
    pub early_stopping: EarlyStoppingConfig,
    /// Linear parsimony pressure coefficient (`>= 0.0`, `0.0` disables size penalty during selection).
    pub parsimony_coefficient: f64,
    /// Whether tournament selection breaks fitness ties within `LEXICOGRAPHIC_TIE_TOL` by smaller node count.
    pub lexicographic_parsimony: bool,
}

impl Default for GpConfig {
    fn default() -> Self {
        Self {
            dataset_name: "dataset_1".to_string(),
            pop_size: 100,
            n_iter: 1000,
            p_xo: 0.8,
            elitism: true,
            n_elites: 1,
            max_depth: Some(17),
            init_depth: 6,
            log_path: None,
            seed: 74,
            log_level: LogLevel::Basic,
            verbose: false,
            minimization: true,
            fitness_function: FitnessMetric::Builtin(FitnessKind::Rmse),
            initializer: InitializerKind::Rhh,
            n_jobs: 1,
            prob_const: 0.0,
            tree_functions: FunctionOp::default_set(),
            tree_constants: default_constants(),
            tournament_size: 2,
            test_elite: true,
            early_stopping: EarlyStoppingConfig::default(),
            parsimony_coefficient: 0.0,
            lexicographic_parsimony: false,
        }
    }
}

impl GpConfig {
    /// Validates this GP configuration against training and optional test datasets.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::ShapeMismatch`] when matrix or target dimensions disagree,
    /// [`SlimError::InvalidInput`] when datasets contain non-finite values or `y_test` is
    /// supplied without `x_test`, or [`SlimError::InvalidConfig`] when any hyperparameter
    /// (including `p_xo`, `max_depth`, or metric optimization direction) is invalid.
    pub fn validate(
        &self,
        x_train: &Matrix,
        y_train: &[f64],
        x_test: Option<&Matrix>,
        y_test: Option<&[f64]>,
    ) -> Result<()> {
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
            tree_constants: &self.tree_constants,
            n_jobs: self.n_jobs,
            tournament_size: self.tournament_size,
        })?;

        validate_probability("p_xo", self.p_xo)?;
        validate_fitness_direction(&self.fitness_function, self.minimization)?;
        validate_fitness_targets(&self.fitness_function, y_train, y_test)?;

        if let Some(max_depth) = self.max_depth {
            if max_depth < self.init_depth {
                return Err(SlimError::InvalidConfig(format!(
                    "max_depth ({max_depth}) must be at least init_depth ({})",
                    self.init_depth
                )));
            }
        }

        if !self.parsimony_coefficient.is_finite() || self.parsimony_coefficient < 0.0 {
            return Err(SlimError::InvalidConfig(format!(
                "parsimony_coefficient must be finite and >= 0.0, got {}",
                self.parsimony_coefficient
            )));
        }

        validate_early_stopping(
            &self.early_stopping,
            x_train.n_rows(),
            y_train,
            self.fitness_function.is_binary_classification(),
        )?;

        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub(super) struct GpSettingsExtra {
    max_depth: Option<usize>,
    p_xo: f64,
    p_m: f64,
    test_elite: bool,
    fitness_sigma: Option<f64>,
    parsimony_coefficient: f64,
    lexicographic_parsimony: bool,
    early_stopping: EarlyStoppingConfig,
}

pub(super) fn settings_record(
    config: &GpConfig,
    effective_n_elites: usize,
    effective_test_elite: bool,
) -> CommonSettingsRecord<'_, GpSettingsExtra> {
    CommonSettingsRecord {
        algo: ALGO_NAME,
        dataset_name: &config.dataset_name,
        pop_size: config.pop_size,
        n_iter: config.n_iter,
        elitism: config.elitism,
        n_elites: effective_n_elites,
        init_depth: config.init_depth,
        prob_const: config.prob_const,
        tree_functions: config.tree_functions.iter().map(|f| f.name()).collect(),
        tree_constants: &config.tree_constants,
        fitness_function: config.fitness_function.name(),
        minimization: config.minimization,
        initializer: config.initializer.name(),
        tournament_size: config.tournament_size,
        n_jobs: config.n_jobs,
        seed: config.seed,
        log_level: config.log_level.as_u8(),
        verbose: config.verbose,
        extra: GpSettingsExtra {
            max_depth: config.max_depth,
            p_xo: config.p_xo,
            p_m: 1.0 - config.p_xo,
            test_elite: effective_test_elite,
            fitness_sigma: config.fitness_function.sigma(),
            parsimony_coefficient: config.parsimony_coefficient,
            lexicographic_parsimony: config.lexicographic_parsimony,
            early_stopping: config.early_stopping.clone(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_matches_python_defaults() {
        let cfg = GpConfig::default();
        assert_eq!(cfg.dataset_name, "dataset_1");
        assert_eq!(cfg.pop_size, 100);
        assert_eq!(cfg.n_iter, 1000);
        assert_eq!(cfg.p_xo, 0.8);
        assert!(cfg.elitism);
        assert_eq!(cfg.n_elites, 1);
        assert_eq!(cfg.max_depth, Some(17));
        assert_eq!(cfg.init_depth, 6);
        assert!(cfg.log_path.is_none());
        assert_eq!(cfg.seed, 74);
        assert_eq!(cfg.log_level, LogLevel::Basic);
        assert!(!cfg.verbose);
        assert!(cfg.minimization);
        assert_eq!(cfg.fitness_function.name(), "rmse");
        assert_eq!(cfg.initializer, InitializerKind::Rhh);
        assert_eq!(cfg.n_jobs, 1);
        assert_eq!(cfg.prob_const, 0.0);
        assert_eq!(cfg.tree_functions, FunctionOp::default_set());
        assert_eq!(cfg.tree_constants, default_constants());
        assert_eq!(cfg.tournament_size, 2);
        assert!(cfg.test_elite);
    }

    #[test]
    fn validate_rejects_invalid_p_xo_max_depth_and_r2_minimization() {
        let (x, y) = super::super::small_dataset();
        let base = GpConfig {
            pop_size: 4,
            n_iter: 1,
            init_depth: 3,
            max_depth: Some(5),
            ..GpConfig::default()
        };
        assert!(base.validate(&x, &y, None, None).is_ok());

        for bad_p_xo in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            let cfg = GpConfig {
                p_xo: bad_p_xo,
                ..base.clone()
            };
            assert!(matches!(
                cfg.validate(&x, &y, None, None),
                Err(SlimError::InvalidConfig(_))
            ));
        }

        let r2_min = GpConfig {
            fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
            minimization: true,
            ..base.clone()
        };
        assert!(matches!(
            r2_min.validate(&x, &y, None, None),
            Err(SlimError::InvalidConfig(_))
        ));

        let r2_max = GpConfig {
            minimization: false,
            ..r2_min
        };
        assert!(r2_max.validate(&x, &y, None, None).is_ok());

        let shallow = GpConfig {
            max_depth: Some(2),
            ..base
        };
        assert!(matches!(
            shallow.validate(&x, &y, None, None),
            Err(SlimError::InvalidConfig(_))
        ));
    }

    #[test]
    fn settings_record_captures_effective_fields_and_flattens_json() {
        let cfg = GpConfig {
            dataset_name: "toy".to_string(),
            p_xo: 0.75,
            elitism: false,
            n_elites: 3,
            test_elite: true,
            ..GpConfig::default()
        };
        let rec = settings_record(&cfg, 0, false);
        assert_eq!(rec.algo, ALGO_NAME);
        assert_eq!(rec.dataset_name, "toy");
        assert_eq!(rec.extra.p_xo, 0.75);
        assert!((rec.extra.p_m - 0.25).abs() < 1e-15);
        assert_eq!(rec.n_elites, 0);
        assert!(!rec.extra.test_elite);

        let value = serde_json::to_value(&rec).unwrap();
        assert_eq!(value["algo"], ALGO_NAME);
        assert_eq!(value["log_level"], 1);
        assert_eq!(value["initializer"], "rhh");
        assert_eq!(value["verbose"], false);
        assert_eq!(value["p_xo"], 0.75);
        assert_eq!(value["p_m"], 0.25);
        assert_eq!(value["max_depth"], 17);
        assert_eq!(value["test_elite"], false);
        assert!(value["fitness_sigma"].is_null());

        let sig_cfg = GpConfig {
            fitness_function: FitnessMetric::BalancedSigmoidRmse { sigma: 0.5 },
            ..cfg
        };
        let sig_val = serde_json::to_value(settings_record(&sig_cfg, 0, false)).unwrap();
        assert_eq!(sig_val["fitness_sigma"], 0.5);
    }
}
