use super::key::{CanonicalExecutionParams, RunKey, RESULTS_REVISION};
use super::schema::{
    self, normalize_finite_f64, normalize_opt_f64, strip_utf8_bom,
    validate_common_evolution_params, validate_dataset_name, validate_init_depth,
    validate_non_empty_path, validate_non_negative_f64, validate_opt_path, validate_positive_sigma,
    validate_schema_version, validate_slim_depth_bounds, validate_task_objective,
    validate_task_split_strategy, AlgorithmConfig, CommonEvolutionParams, ObjectiveKind,
    OutputConfig, PreprocessingConfig, SplitStrategy, TaskKind, RUN_CONFIG_SCHEMA_VERSION,
};
use crate::algorithms::common::{
    effective_constants, validate_early_stopping_bounds, EarlyStoppingConfig,
};
use crate::algorithms::gp::GpConfig;
use crate::algorithms::gsgp::GsgpConfig;
use crate::algorithms::slim::{SlimConfig, SlimStepStrategy};
use crate::fs_io::{load_json, save_json_atomic};
use crate::tree::TreeGrowOptions;
use crate::types::{
    default_constants, FitnessMetric, FunctionOp, InitializerKind, LogLevel, Precision, Result,
    SlimError, SlimOperator,
};
use crate::utils::{validate_ms_bounds, validate_probability};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Shared advice suffix for multiplicative SLIM sign-lock warnings in binary classification.
pub(super) const SLIM_MUL_SIGN_LOCK_ADVICE: &str =
    "strictly positive factors (1 + ms * delta > 0) and cannot flip raw score signs across the 0 decision threshold; prefer additive SLIM+ variants or set ms_upper > 1.0";

/// Shared target-leakage warning emitted for the bundled `bike_sharing_day` dataset.
pub(super) const BIKE_SHARING_LEAKAGE_WARNING: &str =
    "dataset 'bike_sharing_day' contains 'casual' and 'registered' columns whose sum equals the target; remove them in a separate file for realistic demand forecasting";

pub(super) fn is_bike_sharing_leakage(task: TaskKind, dataset: &str) -> bool {
    task == TaskKind::Regression && dataset.eq_ignore_ascii_case("bike_sharing_day")
}

pub(super) fn warn_shallow_slim_depth(
    prefix: &str,
    max_depth: usize,
    init_depth: usize,
) -> Option<String> {
    (max_depth <= init_depth.saturating_add(4)).then(|| {
        format!(
            "{prefix}SLIM max_depth={max_depth} with init_depth={init_depth} limits models to only a few delta blocks and may underfit larger datasets; consider max_depth >= 20 or null"
        )
    })
}

pub(super) fn warn_unused_erc_range(
    prefix: &str,
    erc_range: Option<(f64, f64)>,
    prob_const: f64,
) -> Option<String> {
    (erc_range.is_some() && prob_const == 0.0).then(|| {
        format!(
            "{prefix}erc_range is set while {prefix}prob_const == 0.0; continuous ERCs will never be sampled unless {prefix}prob_const > 0.0"
        )
    })
}

macro_rules! build_engine_config {
    ($cfg_ty:ident, $self:ident, $seed:ident, $fitness_function:ident, { $($extra:tt)* }) => {
        $cfg_ty {
            dataset_name: $self.dataset.clone(),
            pop_size: $self.pop_size,
            n_iter: $self.n_iter,
            elitism: $self.elitism,
            n_elites: $self.n_elites,
            init_depth: $self.init_depth,
            log_path: None,
            seed: $seed,
            log_level: LogLevel::None,
            verbose: false,
            fitness_function: $fitness_function,
            initializer: $self.initializer,
            minimization: $self.objective.default_minimization(),
            prob_const: $self.prob_const,
            tree_functions: $self.tree_functions.clone(),
            tree_constants: $self.tree_constants.clone(),
            n_jobs: $self.n_jobs,
            tournament_size: $self.tournament_size,
            test_elite: true,
            early_stopping: $self.early_stopping.clone(),
            grow_terminal_prob: $self.grow_terminal_prob,
            erc_range: $self.erc_range,
            precision: $self.precision,
            $($extra)*
        }
    };
}

/// Strictly validated JSON configuration for a single regression or binary classification run.
///
/// Optional fields carry general-purpose defaults so minimal hand-authored JSON files only need
/// `dataset`, `output_dir`, `objective`, `algorithm`, and a data source (`data_dir` or
/// `dataset_path`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SingleRunConfig {
    /// Configuration schema version (must equal [`RUN_CONFIG_SCHEMA_VERSION`]).
    #[serde(default = "schema::default_schema_version")]
    pub schema_version: u32,
    /// Supervised learning task (`regression` or `binary_classification`; default: `regression`).
    #[serde(default)]
    pub task: TaskKind,
    /// Dataset name used for split resolution, run keys, and logging (no path separators).
    pub dataset: String,
    /// Optional explicit CSV path overriding `data_dir/{dataset}.csv`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_path: Option<PathBuf>,
    /// Optional directory containing `{dataset}.csv` files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_dir: Option<PathBuf>,
    /// Root output directory for run artifacts.
    pub output_dir: PathBuf,
    /// Optional directory storing shared train/test split JSON files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub splits_dir: Option<PathBuf>,
    /// Optimization objective applied during evolution.
    pub objective: ObjectiveKind,
    /// Optional sigmoid slope `sigma` (classification only; defaults to `1.0` when omitted, must be `None` for regression).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
    /// Optional split strategy override (defaults to `random` for regression, `stratified` for binary classification).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_strategy: Option<SplitStrategy>,
    /// Outer test split proportion strictly in `(0.0, 1.0)` (default: `0.3`).
    #[serde(default = "schema::default_test_fraction")]
    pub test_fraction: f64,
    /// Outer train/test split seed (default: `42`).
    #[serde(default = "schema::default_split_seed")]
    pub split_seed: u64,
    /// Optional explicit PRNG seed; when `None`, derived via 31-bit SHA-256 over [`RunKey`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_seed: Option<u64>,
    /// Population size (`>= 1`, default: `100`).
    #[serde(default = "schema::default_pop_size")]
    pub pop_size: usize,
    /// Number of evolutionary generations (`>= 1`, default: `1000`).
    #[serde(default = "schema::default_n_iter")]
    pub n_iter: usize,
    /// Whether top elites are preserved unchanged across generations (default: `true`).
    #[serde(default = "schema::default_true")]
    pub elitism: bool,
    /// Number of preserved elites when `elitism` is `true` (`1..=pop_size`, default: `1`).
    #[serde(default = "schema::default_n_elites")]
    pub n_elites: usize,
    /// Tournament selection pool size (`2..=100_000`, default: `2`).
    #[serde(default = "schema::default_tournament_size")]
    pub tournament_size: usize,
    /// Maximum depth of initialized expression trees (`2..=20`, default: `6`).
    #[serde(default = "schema::default_init_depth")]
    pub init_depth: usize,
    /// Probability of sampling a constant terminal rather than a feature (default: `0.2`).
    #[serde(default = "schema::default_prob_const")]
    pub prob_const: f64,
    /// Non-empty set of binary tree operators (default: `[Add, Subtract, Multiply, Divide]`).
    #[serde(
        default = "FunctionOp::default_set",
        serialize_with = "schema::serialize_function_ops",
        deserialize_with = "schema::deserialize_function_ops"
    )]
    pub tree_functions: Vec<FunctionOp>,
    /// Non-empty set of finite numeric constant terminals (default: `[2.0, 3.0, 4.0, 5.0, -1.0]`).
    #[serde(default = "default_constants")]
    pub tree_constants: Vec<f64>,
    /// Tree population initialization strategy (default: [`InitializerKind::Rhh`]).
    #[serde(
        default = "schema::default_initializer",
        serialize_with = "schema::serialize_initializer",
        deserialize_with = "schema::deserialize_initializer"
    )]
    pub initializer: InitializerKind,
    /// Worker thread count per run (`>= 1`, default: `1`).
    #[serde(default = "schema::default_n_jobs")]
    pub n_jobs: usize,
    /// Tagged algorithm-specific hyperparameters (`slim`, `gsgp`, or `gp`).
    pub algorithm: AlgorithmConfig,
    /// Zero-leakage training preprocessing options.
    #[serde(default)]
    pub preprocessing: PreprocessingConfig,
    /// Artifact persistence profile and overrides.
    #[serde(default)]
    pub output: OutputConfig,
    /// Early-stopping and internal validation-split configuration.
    #[serde(default)]
    pub early_stopping: EarlyStoppingConfig,
    /// Optional override for recursive terminal-selection probability in `Grow` trees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grow_terminal_prob: Option<f64>,
    /// Whether to apply Poli & McPhee (2008) covariant parsimony pressure in GP (`false` preserves v0.4.0).
    #[serde(default)]
    pub gp_covariant_parsimony: bool,
    /// Strategy controlling SLIM-GSGP mutation step sizing and fallback block replacement.
    #[serde(default)]
    pub slim_step_strategy: SlimStepStrategy,
    /// Whether SLIM deflate evaluates up to 2 candidate removals and keeps the strictly better one.
    #[serde(default)]
    pub slim_informed_deflate: bool,
    /// Optional `[lo, hi)` range for sampling continuous Ephemeral Random Constants (ERCs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub erc_range: Option<(f64, f64)>,
    /// Working numerical precision for evolutionary search (`"f64"` default, or `"f32"`).
    #[serde(default, skip_serializing_if = "Precision::is_default")]
    pub precision: Precision,
}

impl SingleRunConfig {
    /// Builds a ready-to-save general regression [`SingleRunConfig`] template using `SLIM+SIG2` and RMSE.
    #[must_use]
    pub fn regression_template(
        dataset: impl Into<String>,
        data_dir: impl Into<PathBuf>,
        output_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            schema_version: RUN_CONFIG_SCHEMA_VERSION,
            task: TaskKind::Regression,
            dataset: dataset.into(),
            dataset_path: None,
            data_dir: Some(data_dir.into()),
            output_dir: output_dir.into(),
            splits_dir: None,
            objective: ObjectiveKind::Rmse,
            sigma: None,
            split_strategy: None,
            test_fraction: schema::default_test_fraction(),
            split_seed: schema::default_split_seed(),
            model_seed: None,
            pop_size: schema::default_pop_size(),
            n_iter: schema::default_n_iter(),
            elitism: true,
            n_elites: schema::default_n_elites(),
            tournament_size: schema::default_tournament_size(),
            init_depth: schema::default_init_depth(),
            prob_const: schema::default_prob_const(),
            tree_functions: FunctionOp::default_set(),
            tree_constants: default_constants(),
            initializer: schema::default_initializer(),
            n_jobs: schema::default_n_jobs(),
            algorithm: AlgorithmConfig::slim_default(),
            preprocessing: PreprocessingConfig::default(),
            output: OutputConfig::default(),
            early_stopping: EarlyStoppingConfig::default(),
            grow_terminal_prob: None,
            gp_covariant_parsimony: false,
            slim_step_strategy: SlimStepStrategy::Uniform,
            slim_informed_deflate: false,
            erc_range: None,
            precision: Precision::F64,
        }
    }

    /// Builds a ready-to-save general binary classification [`SingleRunConfig`] template using
    /// `SLIM+SIG2`, balanced sigmoid RMSE (`sigma = 1.0`), and zero-leakage preprocessing.
    #[must_use]
    pub fn classification_template(
        dataset: impl Into<String>,
        data_dir: impl Into<PathBuf>,
        output_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            task: TaskKind::BinaryClassification,
            objective: ObjectiveKind::BalancedSigmoidRmse,
            sigma: Some(1.0),
            preprocessing: PreprocessingConfig::classification_default(),
            ..Self::regression_template(dataset, data_dir, output_dir)
        }
    }

    /// Returns the effective logistic slope `sigma`: `Some(self.sigma.unwrap_or(1.0))` for
    /// binary classification objectives, and `None` for regression objectives.
    #[must_use]
    pub fn effective_sigma(&self) -> Option<f64> {
        if self.objective.is_classification() {
            Some(self.sigma.unwrap_or(1.0))
        } else {
            None
        }
    }

    /// Returns the effective train/test split strategy (`Random` for regression, `Stratified`
    /// for binary classification unless explicitly overridden).
    #[must_use]
    pub fn effective_split_strategy(&self) -> SplitStrategy {
        self.split_strategy
            .unwrap_or_else(|| self.task.default_split_strategy())
    }

    /// Validates schema version, task/objective/split/preprocessing compatibility, dataset safety,
    /// shared evolutionary bounds, algorithm invariants, and output overrides.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] on any invalid field or contradictory setting.
    pub fn validate(&self) -> Result<()> {
        validate_schema_version("run config", self.schema_version)?;
        validate_dataset_name(&self.dataset)?;
        validate_non_empty_path("output_dir", &self.output_dir)?;
        validate_opt_path("dataset_path", self.dataset_path.as_deref())?;
        validate_opt_path("data_dir", self.data_dir.as_deref())?;
        validate_opt_path("splits_dir", self.splits_dir.as_deref())?;

        validate_task_objective(self.task, self.objective)?;
        validate_task_split_strategy(self.task, self.split_strategy)?;
        if self.objective.is_regression() {
            if self.sigma.is_some() {
                return Err(SlimError::InvalidConfig(format!(
                    "sigma must be omitted or null for regression objective '{}'",
                    self.objective
                )));
            }
        } else if let Some(s) = self.sigma {
            validate_positive_sigma(s)?;
        }

        self.preprocessing.validate(self.task)?;
        if self.preprocessing.scale_targets && self.objective == ObjectiveKind::MaeInt {
            return Err(SlimError::InvalidConfig(
                "preprocessing.scale_targets cannot be combined with objective 'mae_int'".into(),
            ));
        }
        self.output.validate()?;

        validate_init_depth(self.init_depth)?;
        validate_common_evolution_params(&CommonEvolutionParams {
            pop_size: self.pop_size,
            n_iter: self.n_iter,
            elitism: self.elitism,
            n_elites: self.n_elites,
            tournament_size: self.tournament_size,
            test_fraction: self.test_fraction,
            prob_const: self.prob_const,
            tree_functions: &self.tree_functions,
            tree_constants: effective_constants(&self.tree_constants, self.erc_range),
        })?;
        if self.n_jobs == 0 {
            return Err(SlimError::InvalidConfig("n_jobs must be at least 1".into()));
        }
        TreeGrowOptions {
            grow_terminal_prob: self.grow_terminal_prob,
            erc_range: self.erc_range,
        }
        .validate()?;

        match &self.algorithm {
            AlgorithmConfig::Slim {
                max_depth,
                allow_shallow_max_depth,
                p_inflate,
                ms_lower,
                ms_upper,
                ..
            } => {
                validate_probability("algorithm.p_inflate", *p_inflate)?;
                validate_ms_bounds(*ms_lower, *ms_upper)?;
                validate_slim_depth_bounds(self.init_depth, *max_depth, *allow_shallow_max_depth)?;
            }
            AlgorithmConfig::Gsgp {
                ms_lower,
                ms_upper,
                p_xo,
                ..
            } => {
                validate_ms_bounds(*ms_lower, *ms_upper)?;
                validate_probability("algorithm.p_xo", *p_xo)?;
            }
            AlgorithmConfig::Gp {
                max_depth,
                p_xo,
                parsimony_coefficient,
                ..
            } => {
                validate_probability("algorithm.p_xo", *p_xo)?;
                if *max_depth < self.init_depth {
                    return Err(SlimError::InvalidConfig(format!(
                        "algorithm.max_depth ({max_depth}) must be at least init_depth ({})",
                        self.init_depth
                    )));
                }
                validate_non_negative_f64(
                    "algorithm.parsimony_coefficient",
                    *parsimony_coefficient,
                )?;
            }
        }

        if self.gp_covariant_parsimony && !matches!(self.algorithm, AlgorithmConfig::Gp { .. }) {
            return Err(SlimError::InvalidConfig(
                "gp_covariant_parsimony is only valid for algorithm 'gp'".into(),
            ));
        }
        if let AlgorithmConfig::Slim { version, .. } = &self.algorithm {
            if self.slim_step_strategy != SlimStepStrategy::Uniform {
                if version.operator() != SlimOperator::Sum {
                    return Err(SlimError::InvalidConfig(format!(
                        "slim_step_strategy {:?} requires an additive SLIM version (SLIM+SIG2, SLIM+SIG1, or SLIM+ABS), got {}",
                        self.slim_step_strategy,
                        version.as_str()
                    )));
                }
                if !matches!(self.objective, ObjectiveKind::Rmse | ObjectiveKind::Mse) {
                    return Err(SlimError::InvalidConfig(format!(
                        "slim_step_strategy {:?} requires objective 'rmse' or 'mse', got '{}'",
                        self.slim_step_strategy, self.objective
                    )));
                }
            }
        } else {
            if self.slim_step_strategy != SlimStepStrategy::Uniform {
                return Err(SlimError::InvalidConfig(format!(
                    "slim_step_strategy {:?} is only valid for algorithm 'slim'",
                    self.slim_step_strategy
                )));
            }
            if self.slim_informed_deflate {
                return Err(SlimError::InvalidConfig(
                    "slim_informed_deflate is only valid for algorithm 'slim'".into(),
                ));
            }
        }

        validate_early_stopping_bounds(&self.early_stopping)?;
        if self.early_stopping.validation_fraction.is_some() && !self.algorithm.reconstruct() {
            return Err(SlimError::InvalidConfig(
                "early_stopping.validation_fraction requires algorithm.reconstruct = true".into(),
            ));
        }

        Ok(())
    }

    /// Returns non-blocking diagnostic warnings for known configuration pitfalls (for example,
    /// multiplicative SLIM in binary classification with `ms_upper <= 1.0`, very shallow SLIM
    /// depth ceilings, or bundled datasets with known feature-leakage columns).
    #[must_use]
    pub fn diagnostic_warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        if let AlgorithmConfig::Slim {
            version,
            max_depth,
            allow_shallow_max_depth,
            ms_upper,
            ..
        } = &self.algorithm
        {
            if self.task == TaskKind::BinaryClassification
                && version.operator() == SlimOperator::Mul
                && *ms_upper <= 1.0
            {
                warnings.push(format!(
                    "SLIM multiplicative variant '{}' with ms_upper={ms_upper} <= 1.0 produces {SLIM_MUL_SIGN_LOCK_ADVICE}",
                    version.as_str()
                ));
            }
            if *allow_shallow_max_depth {
                if let Some(max_d) = max_depth {
                    warnings.extend(warn_shallow_slim_depth("", *max_d, self.init_depth));
                }
            }
        }
        if is_bike_sharing_leakage(self.task, &self.dataset) {
            warnings.push(BIKE_SHARING_LEAKAGE_WARNING.into());
        }
        warnings.extend(warn_unused_erc_range("", self.erc_range, self.prob_const));
        warnings
    }

    /// Uses an explicit path first, then searches the data directory and its task subdirectory.
    /// CSV takes precedence over TXT within each directory.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `dataset` contains unsafe path characters,
    /// `dataset_path` is empty, or neither `data_dir` nor `fallback_data_dir` is available.
    pub fn resolve_dataset_path(&self, fallback_data_dir: Option<&Path>) -> Result<PathBuf> {
        if let Some(path) = &self.dataset_path {
            validate_non_empty_path("dataset_path", path)?;
            return Ok(path.clone());
        }
        validate_dataset_name(&self.dataset)?;
        let dir = self
            .data_dir
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
            .or_else(|| fallback_data_dir.filter(|p| !p.as_os_str().is_empty()))
            .ok_or_else(|| {
                SlimError::InvalidConfig(format!(
                    "cannot resolve CSV path for dataset '{}': set dataset_path or data_dir",
                    self.dataset
                ))
            })?;
        let folder = match self.task {
            TaskKind::Regression => "regression",
            TaskKind::BinaryClassification => "classification",
        };
        for parent in [dir, &dir.join(folder)] {
            for ext in ["csv", "txt"] {
                let path = parent.join(format!("{}.{ext}", self.dataset));
                if path.is_file() {
                    return Ok(path);
                }
            }
        }
        Ok(dir.join(format!("{}.csv", self.dataset)))
    }

    /// Builds the canonical 12-field [`RunKey`], deriving `model_seed` via 31-bit SHA-256
    /// whenever [`Self::model_seed`] is `None`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if this run configuration fails validation.
    pub fn to_run_key(&self) -> Result<RunKey> {
        self.validate()?;
        let (variant, max_depth, p_inflate, ms_upper) = match &self.algorithm {
            AlgorithmConfig::Slim {
                version,
                max_depth,
                p_inflate,
                ms_upper,
                ..
            } => (
                Some(*version),
                *max_depth,
                Some(normalize_finite_f64("p_inflate", *p_inflate)?),
                Some(normalize_finite_f64("ms_upper", *ms_upper)?),
            ),
            AlgorithmConfig::Gsgp { ms_upper, .. } => (
                None,
                None,
                None,
                Some(normalize_finite_f64("ms_upper", *ms_upper)?),
            ),
            AlgorithmConfig::Gp { max_depth, .. } => (None, Some(*max_depth), None, None),
        };
        let sigma = normalize_opt_f64("sigma", self.effective_sigma())?;

        let key = RunKey {
            dataset: self.dataset.clone(),
            method: self.algorithm.method(),
            variant,
            objective: self.objective,
            imbalance_treatment: self.preprocessing.imbalance_treatment,
            sigma,
            max_depth,
            init_depth: self.init_depth,
            p_inflate,
            ms_upper,
            split_seed: self.split_seed,
            model_seed: 0,
        };
        match self.model_seed {
            Some(seed) => Ok(RunKey {
                model_seed: seed,
                ..key
            }),
            None => key.with_derived_model_seed(),
        }
    }

    /// Computes a 64-character lowercase SHA-256 hex digest covering the canonical 12-field
    /// [`RunKey`], task, effective split strategy, preprocessing, and every model-affecting
    /// evolutionary and algorithm hyperparameter.
    ///
    /// Excludes filesystem paths (`dataset_path`, `data_dir`, `output_dir`, `splits_dir`),
    /// `n_jobs`, and `output` so relocating outputs or changing artifact verbosity does not
    /// invalidate cached runs.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if validation fails, or [`SlimError::Serialization`]
    /// if canonical JSON serialization fails.
    pub fn execution_params_hash(&self) -> Result<String> {
        let key_canonical = self.to_run_key()?.canonical_json()?;
        let tree_constants = self
            .tree_constants
            .iter()
            .map(|&c| normalize_finite_f64("tree_constants", c))
            .collect::<Result<Vec<_>>>()?;
        let erc_range = self
            .erc_range
            .map(|(lo, hi)| {
                Ok::<(f64, f64), SlimError>((
                    normalize_finite_f64("erc_range.0", lo)?,
                    normalize_finite_f64("erc_range.1", hi)?,
                ))
            })
            .transpose()?;

        let mut payload = CanonicalExecutionParams {
            results_revision: RESULTS_REVISION,
            key_canonical: &key_canonical,
            task: self.task.as_str(),
            split_strategy: self.effective_split_strategy().as_str(),
            test_fraction: normalize_finite_f64("test_fraction", self.test_fraction)?,
            pop_size: self.pop_size,
            n_iter: self.n_iter,
            elitism: self.elitism,
            n_elites: self.n_elites,
            tournament_size: self.tournament_size,
            prob_const: normalize_finite_f64("prob_const", self.prob_const)?,
            tree_functions: self.tree_functions.iter().map(|op| op.name()).collect(),
            tree_constants,
            initializer: self.initializer.name(),
            scale_features: self.preprocessing.scale_features,
            scale_targets: self.preprocessing.scale_targets,
            encode_minority_as_one: self.preprocessing.encode_minority_as_one,
            smote_k_neighbors: self.preprocessing.smote_k_neighbors,
            allow_shallow_max_depth: None,
            ms_lower: None,
            p_xo: None,
            gsgp_mutator: None,
            copy_parent: None,
            reconstruct: self.algorithm.reconstruct(),
            clamp_semantics: None,
            parsimony_coefficient: None,
            lexicographic_parsimony: None,
            early_stopping_validation_fraction: normalize_opt_f64(
                "early_stopping.validation_fraction",
                self.early_stopping.validation_fraction,
            )?,
            early_stopping_patience: self.early_stopping.patience,
            early_stopping_min_delta: normalize_finite_f64(
                "early_stopping.min_delta",
                self.early_stopping.min_delta,
            )?,
            early_stopping_target_fitness: normalize_opt_f64(
                "early_stopping.target_fitness",
                self.early_stopping.target_fitness,
            )?,
            threshold_strategy: self.preprocessing.threshold_strategy,
            grow_terminal_prob: normalize_opt_f64("grow_terminal_prob", self.grow_terminal_prob)?,
            gp_covariant_parsimony: false,
            slim_step_strategy: None,
            slim_informed_deflate: false,
            erc_range,
            precision: self.precision,
        };

        match &self.algorithm {
            AlgorithmConfig::Slim {
                allow_shallow_max_depth,
                ms_lower,
                copy_parent,
                ..
            } => {
                payload.allow_shallow_max_depth = Some(*allow_shallow_max_depth);
                payload.ms_lower = Some(normalize_finite_f64("ms_lower", *ms_lower)?);
                payload.copy_parent = Some(*copy_parent);
                if self.slim_step_strategy != SlimStepStrategy::Uniform {
                    payload.slim_step_strategy = Some(self.slim_step_strategy);
                }
                payload.slim_informed_deflate = self.slim_informed_deflate;
            }
            AlgorithmConfig::Gsgp {
                ms_lower,
                p_xo,
                mutator,
                clamp_semantics,
                ..
            } => {
                payload.ms_lower = Some(normalize_finite_f64("ms_lower", *ms_lower)?);
                payload.p_xo = Some(normalize_finite_f64("p_xo", *p_xo)?);
                payload.gsgp_mutator = Some(mutator.as_str());
                payload.clamp_semantics = Some(*clamp_semantics);
            }
            AlgorithmConfig::Gp {
                p_xo,
                parsimony_coefficient,
                lexicographic_parsimony,
                ..
            } => {
                payload.p_xo = Some(normalize_finite_f64("p_xo", *p_xo)?);
                payload.parsimony_coefficient = Some(normalize_finite_f64(
                    "parsimony_coefficient",
                    *parsimony_coefficient,
                )?);
                payload.lexicographic_parsimony = Some(*lexicographic_parsimony);
                payload.gp_covariant_parsimony = self.gp_covariant_parsimony;
            }
        }
        payload.sha256_hash()
    }

    fn prepare_engine_config(&self) -> Result<(u64, FitnessMetric)> {
        let key = self.to_run_key()?;
        let fitness_function = self.objective.to_fitness_metric(self.effective_sigma())?;
        Ok((key.model_seed, fitness_function))
    }

    /// Converts this run configuration into a ready-to-run [`SlimConfig`].
    ///
    /// Sets `seed = key.model_seed`, `minimization = self.objective.default_minimization()`,
    /// `test_elite = true`, `log_level = LogLevel::None`, and `verbose = false`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `self.algorithm` is not [`AlgorithmConfig::Slim`]
    /// or validation fails.
    pub fn to_slim_config(&self) -> Result<SlimConfig> {
        let AlgorithmConfig::Slim {
            version,
            max_depth,
            allow_shallow_max_depth,
            p_inflate,
            ms_lower,
            ms_upper,
            copy_parent,
            reconstruct,
        } = &self.algorithm
        else {
            return Err(SlimError::InvalidConfig(format!(
                "to_slim_config requires algorithm 'slim', got '{}'",
                self.algorithm.method()
            )));
        };
        let (seed, fitness_function) = self.prepare_engine_config()?;
        Ok(
            build_engine_config!(SlimConfig, self, seed, fitness_function, {
                slim_version: *version,
                ms_lower: *ms_lower,
                ms_upper: *ms_upper,
                p_inflate: *p_inflate,
                reconstruct: *reconstruct,
                copy_parent: *copy_parent,
                max_depth: *max_depth,
                allow_shallow_max_depth: *allow_shallow_max_depth,
                step_strategy: self.slim_step_strategy,
                informed_deflate: self.slim_informed_deflate,
            }),
        )
    }

    /// Converts this run configuration into a ready-to-run [`GsgpConfig`].
    ///
    /// Sets `seed = key.model_seed`, `minimization = self.objective.default_minimization()`,
    /// `test_elite = true`, `log_level = LogLevel::None`, and `verbose = false`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `self.algorithm` is not [`AlgorithmConfig::Gsgp`]
    /// or validation fails.
    pub fn to_gsgp_config(&self) -> Result<GsgpConfig> {
        let AlgorithmConfig::Gsgp {
            ms_lower,
            ms_upper,
            p_xo,
            mutator,
            reconstruct,
            clamp_semantics,
        } = &self.algorithm
        else {
            return Err(SlimError::InvalidConfig(format!(
                "to_gsgp_config requires algorithm 'gsgp', got '{}'",
                self.algorithm.method()
            )));
        };
        let (seed, fitness_function) = self.prepare_engine_config()?;
        Ok(
            build_engine_config!(GsgpConfig, self, seed, fitness_function, {
                p_xo: *p_xo,
                ms_lower: *ms_lower,
                ms_upper: *ms_upper,
                mutator: mutator.to_gsgp_mutator(),
                reconstruct: *reconstruct,
                clamp_semantics: *clamp_semantics,
            }),
        )
    }

    /// Converts this run configuration into a ready-to-run [`GpConfig`].
    ///
    /// Sets `seed = key.model_seed`, `minimization = self.objective.default_minimization()`,
    /// `test_elite = true`, `log_level = LogLevel::None`, and `verbose = false`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `self.algorithm` is not [`AlgorithmConfig::Gp`]
    /// or validation fails.
    pub fn to_gp_config(&self) -> Result<GpConfig> {
        let AlgorithmConfig::Gp {
            max_depth,
            p_xo,
            parsimony_coefficient,
            lexicographic_parsimony,
        } = &self.algorithm
        else {
            return Err(SlimError::InvalidConfig(format!(
                "to_gp_config requires algorithm 'gp', got '{}'",
                self.algorithm.method()
            )));
        };
        let (seed, fitness_function) = self.prepare_engine_config()?;
        Ok(
            build_engine_config!(GpConfig, self, seed, fitness_function, {
                p_xo: *p_xo,
                max_depth: Some(*max_depth),
                parsimony_coefficient: *parsimony_coefficient,
                lexicographic_parsimony: *lexicographic_parsimony,
                covariant_parsimony: self.gp_covariant_parsimony,
                p_const_mutate: 0.0,
                const_mutate_sigma: 0.1,
            }),
        )
    }

    /// Parses and validates a [`SingleRunConfig`] from a JSON string, stripping an optional UTF-8 BOM.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Serialization`] on JSON syntax or unknown-field errors, and
    /// [`SlimError::InvalidConfig`] if semantic validation fails.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(strip_utf8_bom(json))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Loads and validates a [`SingleRunConfig`] from a JSON file.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Io`] or [`SlimError::InvalidInput`] on file read issues,
    /// [`SlimError::Serialization`] on JSON syntax or unknown-field errors, and
    /// [`SlimError::InvalidConfig`] if semantic validation fails.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let cfg: Self = load_json(path.as_ref())?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Loads and validates a [`SingleRunConfig`] from a JSON file (alias for [`Self::from_file`]).
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::from_file`].
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file(path)
    }

    /// Validates and atomically writes this [`SingleRunConfig`] to a pretty-printed JSON file.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if validation fails, [`SlimError::Serialization`] on
    /// encoding failure, or [`SlimError::Io`] on filesystem write/rename errors.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        save_json_atomic(path.as_ref(), self)
    }
}
