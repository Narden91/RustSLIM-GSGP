use super::block::MAX_DELTA_DEPTH_OVERHEAD;
use crate::algorithms::common::{
    effective_constants, effective_elites, validate_algo_config, EarlyStoppingConfig,
};
use crate::logger::CommonSettingsRecord;
use crate::tree::TreeGrowOptions;
use crate::types::{
    default_constants, FitnessKind, FitnessMetric, FunctionOp, InitializerKind, LogLevel, Matrix,
    Precision, Result, SlimError, SlimOperator, SlimVersion,
};
use crate::utils::{validate_ms_bounds, validate_probability, CommonValidation};
use serde::Serialize;
use std::path::PathBuf;

/// Strategy controlling SLIM-GSGP semantic delta step sizing and block replacement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlimStepStrategy {
    /// Legacy v0.4.0 uniform random step sampling (`ms ~ U(ms_lower, ms_upper)`).
    #[default]
    Uniform,
    /// Bounded least-squares step fitting on unit-weight additive semantic deltas.
    Fitted,
    /// Bounded least-squares step fitting with residual-aware in-place block replacement
    /// when inflation hits depth/block limits or fails to improve training fitness.
    FittedWithReplacement,
}

/// Configuration for [`slim`](super::slim).
#[derive(Debug, Clone)]
pub struct SlimConfig {
    /// Human-readable dataset label written to CSV logs and verbose progress tables.
    pub dataset_name: String,
    /// SLIM-GSGP mutation variant (`SLIM+SIG2`, `SLIM*SIG2`, `SLIM+SIG1`, `SLIM*SIG1`, `SLIM+ABS`, `SLIM*ABS`).
    pub slim_version: SlimVersion,
    /// Number of individuals in the population (`>= 1`).
    pub pop_size: usize,
    /// Number of evolutionary generations to run (`>= 1`).
    pub n_iter: usize,
    /// Whether top-performing elites are preserved unchanged across generations.
    pub elitism: bool,
    /// Number of elites preserved per generation when `elitism` is `true` (`1..=pop_size`).
    pub n_elites: usize,
    /// Maximum depth of initial base trees and random delta trees (`2..=20`).
    pub init_depth: usize,
    /// Lower bound for uniformly sampled mutation step weights (`ms_lower <= ms_upper`, finite).
    pub ms_lower: f64,
    /// Upper bound for uniformly sampled mutation step weights (`ms_lower <= ms_upper`, finite).
    pub ms_upper: f64,
    /// Probability of selecting inflate mutation instead of deflate mutation (`0.0..=1.0`).
    pub p_inflate: f64,
    /// Optional CSV file path for per-generation logging (`None` disables file logging).
    pub log_path: Option<PathBuf>,
    /// Random seed initializing `ChaCha8Rng` for reproducible evolution.
    pub seed: u64,
    /// CSV logging verbosity level (`LogLevel::None` disables logging even if `log_path` is set).
    pub log_level: LogLevel,
    /// Whether to print formatted per-generation progress tables to stdout.
    pub verbose: bool,
    /// Whether to retain structural block trees so [`SlimIndividual::predict`](super::SlimIndividual::predict) works.
    pub reconstruct: bool,
    /// Scalar fitness metric used to rank individuals.
    pub fitness_function: FitnessMetric,
    /// Population initialization strategy (`Rhh`, `Grow`, or `Full`).
    pub initializer: InitializerKind,
    /// Optimization direction (`true` minimizes fitness, `false` maximizes fitness).
    pub minimization: bool,
    /// Probability of sampling a constant terminal rather than a feature terminal (`0.0..=1.0`).
    pub prob_const: f64,
    /// Non-empty set of binary arithmetic operators allowed in generated trees.
    pub tree_functions: Vec<FunctionOp>,
    /// Non-empty set of finite constant terminals allowed in generated trees.
    pub tree_constants: Vec<f64>,
    /// Whether to copy the parent unchanged when deflate hits size `1` or inflate exceeds `max_depth`.
    pub copy_parent: bool,
    /// Optional maximum individual depth (`Some(d)` requires `d >= init_depth + 6` by default,
    /// or `d >= init_depth` when [`Self::allow_shallow_max_depth`] is `true`).
    pub max_depth: Option<usize>,
    /// Allows `max_depth` as low as `init_depth` instead of requiring `init_depth + 6`.
    ///
    /// When `false` (default), `max_depth` must satisfy `max_depth >= init_depth + 6` so even
    /// the deepest delta block fits on top of an `init_depth` base tree. When `true`,
    /// `max_depth >= init_depth` is accepted and inflations that would exceed `max_depth` safely
    /// fall back to copying or deflating the parent.
    pub allow_shallow_max_depth: bool,
    /// Number of worker threads used for parallel evaluation (`1` runs sequentially).
    pub n_jobs: usize,
    /// Number of candidates drawn per tournament selection (`2..=100_000`).
    pub tournament_size: usize,
    /// Whether to evaluate elite test fitness when `x_test` and `y_test` are supplied.
    pub test_elite: bool,
    /// Early-stopping and internal validation-split configuration.
    pub early_stopping: EarlyStoppingConfig,
    /// Strategy controlling mutation step sizing and fallback block replacement.
    pub step_strategy: SlimStepStrategy,
    /// Whether deflate evaluates up to 2 candidate removals and keeps the strictly better one.
    pub informed_deflate: bool,
    /// Optional override for recursive terminal-selection probability in `Grow` trees.
    pub grow_terminal_prob: Option<f64>,
    /// Optional `[lo, hi)` range for sampling continuous Ephemeral Random Constants (ERCs).
    pub erc_range: Option<(f64, f64)>,
    /// Working numerical precision used during evolutionary search (default: [`Precision::F64`]).
    pub precision: Precision,
}

impl Default for SlimConfig {
    fn default() -> Self {
        Self {
            dataset_name: "dataset_1".to_string(),
            slim_version: SlimVersion::PlusSig2,
            pop_size: 100,
            n_iter: 1000,
            elitism: true,
            n_elites: 1,
            init_depth: 6,
            ms_lower: 0.0,
            ms_upper: 1.0,
            p_inflate: 0.2,
            log_path: None,
            seed: 74,
            log_level: LogLevel::Basic,
            verbose: false,
            reconstruct: true,
            fitness_function: FitnessMetric::Builtin(FitnessKind::Rmse),
            initializer: InitializerKind::Rhh,
            minimization: true,
            prob_const: 0.2,
            tree_functions: FunctionOp::default_set(),
            tree_constants: default_constants(),
            copy_parent: true,
            max_depth: Some(15),
            allow_shallow_max_depth: false,
            n_jobs: 1,
            tournament_size: 2,
            test_elite: true,
            early_stopping: EarlyStoppingConfig::default(),
            step_strategy: SlimStepStrategy::Uniform,
            informed_deflate: false,
            grow_terminal_prob: None,
            erc_range: None,
            precision: Precision::F64,
        }
    }
}

fn is_uniform_step_strategy(strategy: &SlimStepStrategy) -> bool {
    *strategy == SlimStepStrategy::Uniform
}

#[derive(Debug, Serialize)]
pub(super) struct SlimSettingsExtra {
    pub(super) slim_version: &'static str,
    pub(super) max_depth: Option<usize>,
    pub(super) allow_shallow_max_depth: bool,
    pub(super) p_inflate: f64,
    pub(super) p_deflate: f64,
    pub(super) ms_lower: f64,
    pub(super) ms_upper: f64,
    pub(super) copy_parent: bool,
    pub(super) reconstruct: bool,
    pub(super) test_elite: bool,
    pub(super) fitness_sigma: Option<f64>,
    pub(super) early_stopping: EarlyStoppingConfig,
    #[serde(skip_serializing_if = "is_uniform_step_strategy")]
    pub(super) step_strategy: SlimStepStrategy,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) informed_deflate: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) grow_terminal_prob: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) erc_range: Option<(f64, f64)>,
    #[serde(skip_serializing_if = "Precision::is_default")]
    pub(super) precision: Precision,
}

impl SlimConfig {
    /// Validates dataset shapes, finiteness, and SLIM-GSGP hyperparameters before evolution.
    pub fn validate(
        &self,
        x_train: &Matrix,
        y_train: &[f64],
        x_test: Option<&Matrix>,
        y_test: Option<&[f64]>,
    ) -> Result<()> {
        let tree_constants = effective_constants(&self.tree_constants, self.erc_range);
        validate_algo_config(
            &CommonValidation {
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
                tree_constants,
                n_jobs: self.n_jobs,
                tournament_size: self.tournament_size,
            },
            &self.fitness_function,
            self.minimization,
            self.grow_options(),
            &self.early_stopping,
            || {
                validate_probability("p_inflate", self.p_inflate)?;
                validate_ms_bounds(self.ms_lower, self.ms_upper)?;
                if self.step_strategy != SlimStepStrategy::Uniform {
                    if self.slim_version.operator() != SlimOperator::Sum {
                        return Err(SlimError::InvalidConfig(format!(
                            "step_strategy {:?} requires an additive SLIM version (SLIM+SIG2, SLIM+SIG1, or SLIM+ABS), got {}",
                            self.step_strategy, self.slim_version
                        )));
                    }
                    if !matches!(
                        self.fitness_function,
                        FitnessMetric::Builtin(FitnessKind::Rmse | FitnessKind::Mse)
                    ) || !self.minimization
                    {
                        return Err(SlimError::InvalidConfig(format!(
                            "step_strategy {:?} requires built-in RMSE or MSE with minimization = true, got {} (minimization={})",
                            self.step_strategy,
                            self.fitness_function.name(),
                            self.minimization
                        )));
                    }
                }
                if let Some(max_depth) = self.max_depth {
                    if self.allow_shallow_max_depth {
                        if max_depth < self.init_depth {
                            return Err(SlimError::InvalidConfig(format!(
                                "max_depth ({max_depth}) must be at least init_depth ({})",
                                self.init_depth
                            )));
                        }
                    } else {
                        let min_offset = MAX_DELTA_DEPTH_OVERHEAD + 1;
                        let min_allowed = self.init_depth.saturating_add(min_offset);
                        if max_depth < min_allowed {
                            return Err(SlimError::InvalidConfig(format!(
                                "max_depth ({max_depth}) must be at least init_depth + {min_offset} ({min_allowed})"
                            )));
                        }
                    }
                }
                if self.early_stopping.validation_fraction.is_some() && !self.reconstruct {
                    return Err(SlimError::InvalidConfig(
                        "early_stopping.validation_fraction requires reconstruct = true".into(),
                    ));
                }
                Ok(())
            },
        )
    }

    #[inline]
    pub(super) fn grow_options(&self) -> TreeGrowOptions {
        TreeGrowOptions {
            grow_terminal_prob: self.grow_terminal_prob,
            erc_range: self.erc_range,
        }
    }

    pub(super) fn settings_snapshot(
        &self,
        test_elite: bool,
    ) -> CommonSettingsRecord<'_, SlimSettingsExtra> {
        CommonSettingsRecord {
            algo: self.slim_version.as_str(),
            dataset_name: &self.dataset_name,
            pop_size: self.pop_size,
            n_iter: self.n_iter,
            elitism: self.elitism,
            n_elites: effective_elites(self.elitism, self.n_elites),
            init_depth: self.init_depth,
            prob_const: self.prob_const,
            tree_functions: self.tree_functions.iter().map(|f| f.name()).collect(),
            tree_constants: &self.tree_constants,
            fitness_function: self.fitness_function.name(),
            minimization: self.minimization,
            initializer: self.initializer.name(),
            tournament_size: self.tournament_size,
            n_jobs: self.n_jobs,
            seed: self.seed,
            log_level: self.log_level.as_u8(),
            verbose: self.verbose,
            extra: SlimSettingsExtra {
                slim_version: self.slim_version.as_str(),
                max_depth: self.max_depth,
                allow_shallow_max_depth: self.allow_shallow_max_depth,
                p_inflate: self.p_inflate,
                p_deflate: 1.0 - self.p_inflate,
                ms_lower: self.ms_lower,
                ms_upper: self.ms_upper,
                copy_parent: self.copy_parent,
                reconstruct: self.reconstruct,
                test_elite,
                fitness_sigma: self.fitness_function.sigma(),
                early_stopping: self.early_stopping.clone(),
                step_strategy: self.step_strategy,
                informed_deflate: self.informed_deflate,
                grow_terminal_prob: self.grow_terminal_prob,
                erc_range: self.erc_range,
                precision: self.precision,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_matches_python_slim_defaults() {
        let cfg = SlimConfig::default();
        assert_eq!(cfg.dataset_name, "dataset_1");
        assert_eq!(cfg.slim_version, SlimVersion::PlusSig2);
        assert_eq!(cfg.pop_size, 100);
        assert_eq!(cfg.n_iter, 1000);
        assert!(cfg.elitism);
        assert_eq!(cfg.n_elites, 1);
        assert_eq!(cfg.init_depth, 6);
        assert_eq!(cfg.ms_lower, 0.0);
        assert_eq!(cfg.ms_upper, 1.0);
        assert_eq!(cfg.p_inflate, 0.2);
        assert!(cfg.log_path.is_none());
        assert_eq!(cfg.seed, 74);
        assert_eq!(cfg.log_level, LogLevel::Basic);
        assert!(!cfg.verbose);
        assert!(cfg.reconstruct);
        assert_eq!(cfg.fitness_function.name(), "rmse");
        assert_eq!(cfg.initializer, InitializerKind::Rhh);
        assert!(cfg.minimization);
        assert_eq!(cfg.prob_const, 0.2);
        assert_eq!(cfg.tree_functions, FunctionOp::default_set());
        assert_eq!(cfg.tree_constants, default_constants());
        assert!(cfg.copy_parent);
        assert_eq!(cfg.max_depth, Some(15));
        assert!(!cfg.allow_shallow_max_depth);
        assert_eq!(cfg.n_jobs, 1);
        assert_eq!(cfg.tournament_size, 2);
        assert!(cfg.test_elite);
    }

    #[test]
    fn settings_snapshot_uses_common_record_with_algo_verbose_and_extra_fields() {
        let cfg = SlimConfig {
            slim_version: SlimVersion::MulAbs,
            elitism: false,
            n_elites: 5,
            p_inflate: 0.3,
            verbose: true,
            ..SlimConfig::default()
        };
        let snap = cfg.settings_snapshot(true);
        assert_eq!(snap.algo, "SLIM*ABS");
        assert_eq!(snap.n_elites, 0);
        assert!(snap.verbose);
        assert_eq!(snap.extra.slim_version, "SLIM*ABS");
        assert!((snap.extra.p_deflate - 0.7).abs() < 1e-15);
        assert!(snap.extra.test_elite);

        let value = serde_json::to_value(&snap).unwrap();
        assert_eq!(value["algo"], "SLIM*ABS");
        assert_eq!(value["slim_version"], "SLIM*ABS");
        assert_eq!(value["verbose"], true);
        assert_eq!(value["log_level"], 1);
        assert_eq!(value["initializer"], "rhh");
        assert_eq!(value["test_elite"], true);
        assert_eq!(value["allow_shallow_max_depth"], false);
        assert!(value["fitness_sigma"].is_null());

        let sig_cfg = SlimConfig {
            fitness_function: FitnessMetric::SigmoidRmse { sigma: 0.25 },
            allow_shallow_max_depth: true,
            ..cfg
        };
        let sig_val = serde_json::to_value(sig_cfg.settings_snapshot(true)).unwrap();
        assert_eq!(sig_val["fitness_sigma"], 0.25);
        assert_eq!(sig_val["allow_shallow_max_depth"], true);
    }

    #[test]
    fn validate_checks_r2_direction_and_max_depth_offset() {
        let x = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        let y = [1.0, 2.0];

        let ok = SlimConfig {
            init_depth: 3,
            max_depth: Some(9),
            ..SlimConfig::default()
        };
        assert!(ok.validate(&x, &y, None, None).is_ok());

        let bad_depth = SlimConfig {
            init_depth: 3,
            max_depth: Some(8),
            ..SlimConfig::default()
        };
        assert!(matches!(
            bad_depth.validate(&x, &y, None, None),
            Err(SlimError::InvalidConfig(_))
        ));

        let bad_r2 = SlimConfig {
            fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
            minimization: true,
            ..ok.clone()
        };
        assert!(matches!(
            bad_r2.validate(&x, &y, None, None),
            Err(SlimError::InvalidConfig(_))
        ));

        let ok_r2 = SlimConfig {
            fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
            minimization: false,
            ..ok.clone()
        };
        assert!(ok_r2.validate(&x, &y, None, None).is_ok());

        // Fitted step strategies require additive SLIM and built-in RMSE/MSE.
        for strategy in [
            SlimStepStrategy::Fitted,
            SlimStepStrategy::FittedWithReplacement,
        ] {
            for mul_ver in [
                SlimVersion::MulSig2,
                SlimVersion::MulSig1,
                SlimVersion::MulAbs,
            ] {
                let bad_mul = SlimConfig {
                    slim_version: mul_ver,
                    step_strategy: strategy,
                    ..ok.clone()
                };
                assert!(matches!(
                    bad_mul.validate(&x, &y, None, None),
                    Err(SlimError::InvalidConfig(_))
                ));
            }
            for bad_metric in [
                FitnessMetric::Builtin(FitnessKind::Mae),
                FitnessMetric::Builtin(FitnessKind::MaeInt),
                FitnessMetric::Builtin(FitnessKind::R2),
                FitnessMetric::sigmoid_rmse(1.0).unwrap(),
                FitnessMetric::log_loss(1.0).unwrap(),
                FitnessMetric::custom("custom", |_, _| 0.0),
            ] {
                let bad_cfg = SlimConfig {
                    slim_version: SlimVersion::PlusSig2,
                    fitness_function: bad_metric.clone(),
                    minimization: bad_metric.default_minimization().unwrap_or(true),
                    step_strategy: strategy,
                    ..ok.clone()
                };
                assert!(matches!(
                    bad_cfg.validate(&x, &y, None, None),
                    Err(SlimError::InvalidConfig(_))
                ));
            }
            for good_metric in [
                FitnessMetric::Builtin(FitnessKind::Rmse),
                FitnessMetric::Builtin(FitnessKind::Mse),
            ] {
                let good_cfg = SlimConfig {
                    slim_version: SlimVersion::PlusSig1,
                    fitness_function: good_metric,
                    minimization: true,
                    step_strategy: strategy,
                    ..ok.clone()
                };
                assert!(good_cfg.validate(&x, &y, None, None).is_ok());
            }
        }

        // Invalid TreeGrowOptions rejected by SlimConfig::validate.
        let bad_grow = SlimConfig {
            grow_terminal_prob: Some(1.0),
            ..ok.clone()
        };
        assert!(matches!(
            bad_grow.validate(&x, &y, None, None),
            Err(SlimError::InvalidConfig(_))
        ));
        let bad_erc = SlimConfig {
            erc_range: Some((2.0, -1.0)),
            ..ok
        };
        assert!(matches!(
            bad_erc.validate(&x, &y, None, None),
            Err(SlimError::InvalidConfig(_))
        ));
    }
}
