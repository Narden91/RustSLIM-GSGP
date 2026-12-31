use crate::algorithms::common::{validate_early_stopping, EarlyStoppingConfig};
use crate::logger::CommonSettingsRecord;
use crate::tree::TreeGrowOptions;
use crate::types::{
    default_constants, FitnessKind, FitnessMetric, FunctionOp, InitializerKind, LogLevel, Matrix,
    Precision, Result, SlimError,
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
    /// Whether to apply Poli & McPhee (2008) covariant parsimony pressure per generation (`false` preserves v0.4.0).
    pub covariant_parsimony: bool,
    /// Optional `[lo, hi)` range for sampling continuous Ephemeral Random Constants (ERCs) instead of `tree_constants`.
    pub erc_range: Option<(f64, f64)>,
    /// Probability during GP mutation of applying Gaussian constant perturbation instead of subtree mutation (`0.0..=1.0`).
    pub p_const_mutate: f64,
    /// Standard deviation of Gaussian constant perturbation (`>= 0.0`, finite).
    pub const_mutate_sigma: f64,
    /// Optional override for recursive terminal-selection probability in `Grow` trees (`None` preserves legacy proportion).
    pub grow_terminal_prob: Option<f64>,
    /// Working numerical precision used during evolutionary evaluation (default: [`Precision::F64`]).
    pub precision: Precision,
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
            covariant_parsimony: false,
            erc_range: None,
            p_const_mutate: 0.0,
            const_mutate_sigma: 0.1,
            grow_terminal_prob: None,
            precision: Precision::F64,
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

        self.grow_options().validate()?;
        validate_probability("p_const_mutate", self.p_const_mutate)?;
        if !self.const_mutate_sigma.is_finite() || self.const_mutate_sigma < 0.0 {
            return Err(SlimError::InvalidConfig(format!(
                "const_mutate_sigma must be finite and >= 0.0, got {}",
                self.const_mutate_sigma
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

    #[inline]
    pub(super) fn grow_options(&self) -> TreeGrowOptions {
        TreeGrowOptions {
            grow_terminal_prob: self.grow_terminal_prob,
            erc_range: self.erc_range,
        }
    }
}

fn is_zero_f64(value: &f64) -> bool {
    *value == 0.0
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
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    covariant_parsimony: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    erc_range: Option<(f64, f64)>,
    #[serde(skip_serializing_if = "is_zero_f64")]
    p_const_mutate: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    const_mutate_sigma: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    grow_terminal_prob: Option<f64>,
    #[serde(skip_serializing_if = "Precision::is_default")]
    precision: Precision,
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
            covariant_parsimony: config.covariant_parsimony,
            erc_range: config.erc_range,
            p_const_mutate: config.p_const_mutate,
            const_mutate_sigma: (config.p_const_mutate > 0.0).then_some(config.const_mutate_sigma),
            grow_terminal_prob: config.grow_terminal_prob,
            precision: config.precision,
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

    #[test]
    fn v05_defaults_and_validation_rules() {
        let cfg = GpConfig::default();
        assert!(!cfg.covariant_parsimony);
        assert_eq!(cfg.erc_range, None);
        assert_eq!(cfg.p_const_mutate, 0.0);
        assert_eq!(cfg.const_mutate_sigma, 0.1);
        assert_eq!(cfg.grow_terminal_prob, None);

        // Default settings JSON omits opt-in v0.5 fields to preserve v0.4.0 parity.
        let default_json = serde_json::to_value(settings_record(&cfg, 1, true)).unwrap();
        let obj = default_json.as_object().unwrap();
        assert!(!obj.contains_key("covariant_parsimony"));
        assert!(!obj.contains_key("erc_range"));
        assert!(!obj.contains_key("p_const_mutate"));
        assert!(!obj.contains_key("const_mutate_sigma"));
        assert!(!obj.contains_key("grow_terminal_prob"));

        let (x, y) = super::super::small_dataset();
        let base = GpConfig {
            pop_size: 4,
            n_iter: 1,
            init_depth: 3,
            max_depth: Some(5),
            ..GpConfig::default()
        };

        let valid_v05 = GpConfig {
            covariant_parsimony: true,
            erc_range: Some((-1.5, 2.5)),
            p_const_mutate: 0.25,
            const_mutate_sigma: 0.0,
            grow_terminal_prob: Some(0.5),
            ..base.clone()
        };
        assert!(valid_v05.validate(&x, &y, None, None).is_ok());

        for bad_prob in [0.0, 1.0, -0.1, f64::NAN, f64::INFINITY] {
            let cfg = GpConfig {
                grow_terminal_prob: Some(bad_prob),
                ..base.clone()
            };
            assert!(matches!(
                cfg.validate(&x, &y, None, None),
                Err(SlimError::InvalidConfig(_))
            ));
        }

        for bad_erc in [(2.0, 1.0), (f64::NAN, 1.0), (0.0, f64::INFINITY)] {
            let cfg = GpConfig {
                erc_range: Some(bad_erc),
                ..base.clone()
            };
            assert!(matches!(
                cfg.validate(&x, &y, None, None),
                Err(SlimError::InvalidConfig(_))
            ));
        }

        for bad_p_const in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            let cfg = GpConfig {
                p_const_mutate: bad_p_const,
                ..base.clone()
            };
            assert!(matches!(
                cfg.validate(&x, &y, None, None),
                Err(SlimError::InvalidConfig(_))
            ));
        }

        for bad_sigma in [-0.01, f64::NAN, f64::INFINITY] {
            let cfg = GpConfig {
                const_mutate_sigma: bad_sigma,
                ..base.clone()
            };
            assert!(matches!(
                cfg.validate(&x, &y, None, None),
                Err(SlimError::InvalidConfig(_))
            ));
        }
    }
}
