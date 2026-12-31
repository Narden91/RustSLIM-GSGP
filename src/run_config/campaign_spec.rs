use super::key::{finish_canonical_key_hash, CanonicalRunKey, RunKey};
use super::schema::{
    self, effective_init_depth, normalize_finite_f64, strip_utf8_bom,
    validate_common_evolution_params, validate_dataset_name, validate_init_depth,
    validate_non_empty_path, validate_non_negative_f64, validate_opt_path, validate_positive_sigma,
    validate_schema_version, validate_slim_depth_bounds, validate_task_objective,
    validate_task_split_strategy, validate_trimmed_non_empty, AlgorithmConfig,
    CommonEvolutionParams, ExecutionConfig, GsgpMutatorKind, ImbalanceTreatment, MethodKind,
    ObjectiveKind, OutputConfig, PreprocessingConfig, SplitStrategy, TaskKind,
    RUN_CONFIG_SCHEMA_VERSION,
};
use super::single::{
    is_bike_sharing_leakage, warn_shallow_slim_depth, warn_unused_erc_range, SingleRunConfig,
    BIKE_SHARING_LEAKAGE_WARNING, SLIM_MUL_SIGN_LOCK_ADVICE,
};
use crate::algorithms::common::{
    effective_constants, validate_early_stopping_bounds, EarlyStoppingConfig,
};
use crate::algorithms::slim::SlimStepStrategy;
use crate::fs_io::{load_json, read_bounded, save_json_atomic, unsafe_filename_reason};
use crate::tree::TreeGrowOptions;
use crate::types::{
    default_constants, FunctionOp, InitializerKind, Precision, Result, SlimError, SlimOperator,
    SlimVersion,
};
use crate::utils::{validate_ms_bounds, validate_probability, MAX_POP_SIZE};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Largest campaign grid that is expanded; bigger grids are almost surely configuration mistakes.
const MAX_GRID_RUNS: usize = 10_000_000;

/// Shared evolutionary hyperparameter defaults inherited by every experiment in a [`CampaignConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvolutionaryDefaults {
    /// Default population size (`>= 1`, default: `100`).
    #[serde(default = "schema::default_pop_size")]
    pub pop_size: usize,
    /// Default generation count (`>= 1`, default: `1000`).
    #[serde(default = "schema::default_n_iter")]
    pub n_iter: usize,
    /// Whether top elites are preserved unchanged (default: `true`).
    #[serde(default = "schema::default_true")]
    pub elitism: bool,
    /// Number of preserved elites when `elitism` is `true` (default: `1`).
    #[serde(default = "schema::default_n_elites")]
    pub n_elites: usize,
    /// Tournament selection size (`2..=100_000`, default: `2`).
    #[serde(default = "schema::default_tournament_size")]
    pub tournament_size: usize,
    /// Outer test split fraction strictly in `(0.0, 1.0)` (default: `0.3`).
    #[serde(default = "schema::default_test_fraction")]
    pub test_fraction: f64,
    /// Constant terminal sampling probability in `[0.0, 1.0]` (default: `0.2`).
    #[serde(default = "schema::default_prob_const")]
    pub prob_const: f64,
    /// Non-empty set of binary tree operators (default: `[Add, Subtract, Multiply, Divide]`).
    #[serde(
        default = "FunctionOp::default_set",
        serialize_with = "schema::serialize_function_ops",
        deserialize_with = "schema::deserialize_function_ops"
    )]
    pub tree_functions: Vec<FunctionOp>,
    /// Non-empty set of finite numeric constants (default: `[2.0, 3.0, 4.0, 5.0, -1.0]`).
    #[serde(default = "default_constants")]
    pub tree_constants: Vec<f64>,
    /// Population tree initializer (default: [`InitializerKind::Rhh`]).
    #[serde(
        default = "schema::default_initializer",
        serialize_with = "schema::serialize_initializer",
        deserialize_with = "schema::deserialize_initializer"
    )]
    pub initializer: InitializerKind,
    /// Inclusive lower bound for mutation step sampling (default: `0.0`).
    #[serde(default)]
    pub ms_lower: f64,
    /// Default mutation-step upper bound for SLIM and GSGP (default: `1.0`).
    #[serde(default = "schema::default_ms_upper")]
    pub default_ms_upper: f64,
    /// Default SLIM inflation probability (default: `0.2`).
    #[serde(default = "schema::default_slim_p_inflate")]
    pub default_p_inflate: f64,
    /// Default SLIM maximum evolved depth (default: `Some(15)`).
    #[serde(default = "schema::default_slim_max_depth")]
    pub default_slim_max_depth: Option<usize>,
    /// Default Standard GP maximum evolved depth (default: `17`).
    #[serde(default = "schema::default_gp_max_depth")]
    pub default_gp_max_depth: usize,
    /// Standard GP crossover probability in `[0.0, 1.0]` (default: `0.8`).
    #[serde(default = "schema::default_gp_p_xo")]
    pub gp_p_xo: f64,
    /// Linear size penalty coefficient for Standard GP (`>= 0.0`, default: `0.0`).
    #[serde(default)]
    pub gp_parsimony_coefficient: f64,
    /// Breaks Standard GP tournament ties within `1e-12` by preferring smaller trees (default: `false`).
    #[serde(default)]
    pub gp_lexicographic_parsimony: bool,
    /// Standard GSGP crossover probability in `[0.0, 1.0]` (default: `0.0`).
    #[serde(default)]
    pub gsgp_p_xo: f64,
    /// Geometric semantic mutation operator for Standard GSGP (default: [`GsgpMutatorKind::StandardTwoTrees`]).
    #[serde(default)]
    pub gsgp_mutator: GsgpMutatorKind,
    /// Whether Standard GSGP clamps intermediate semantic vectors to `[-1e12, 1e12]` (default: `true`).
    #[serde(default = "schema::default_true")]
    pub gsgp_clamp_semantics: bool,
    /// Whether SLIM copies the parent unchanged on blocked inflate/deflate (default: `true`).
    #[serde(default = "schema::default_true")]
    pub copy_parent: bool,
    /// Default structural reconstruction flag for SLIM runs (default: `true`).
    #[serde(default = "schema::default_true")]
    pub reconstruct_slim: bool,
    /// Default structural reconstruction flag for GSGP runs (default: `true`).
    #[serde(default = "schema::default_true")]
    pub reconstruct_gsgp: bool,
    /// Allows SLIM `max_depth >= init_depth` instead of requiring `init_depth + 6` (default: `false`).
    #[serde(default)]
    pub allow_shallow_max_depth: bool,
    /// Default early-stopping and internal validation-split configuration.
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

impl Default for EvolutionaryDefaults {
    fn default() -> Self {
        Self {
            pop_size: schema::default_pop_size(),
            n_iter: schema::default_n_iter(),
            elitism: true,
            n_elites: schema::default_n_elites(),
            tournament_size: schema::default_tournament_size(),
            test_fraction: schema::default_test_fraction(),
            prob_const: schema::default_prob_const(),
            tree_functions: FunctionOp::default_set(),
            tree_constants: default_constants(),
            initializer: schema::default_initializer(),
            ms_lower: 0.0,
            default_ms_upper: schema::default_ms_upper(),
            default_p_inflate: schema::default_slim_p_inflate(),
            default_slim_max_depth: schema::default_slim_max_depth(),
            default_gp_max_depth: schema::default_gp_max_depth(),
            gp_p_xo: schema::default_gp_p_xo(),
            gp_parsimony_coefficient: 0.0,
            gp_lexicographic_parsimony: false,
            gsgp_p_xo: 0.0,
            gsgp_mutator: GsgpMutatorKind::StandardTwoTrees,
            gsgp_clamp_semantics: true,
            copy_parent: true,
            reconstruct_slim: true,
            reconstruct_gsgp: true,
            allow_shallow_max_depth: false,
            early_stopping: EarlyStoppingConfig::default(),
            grow_terminal_prob: None,
            gp_covariant_parsimony: false,
            slim_step_strategy: SlimStepStrategy::Uniform,
            slim_informed_deflate: false,
            erc_range: None,
            precision: Precision::F64,
        }
    }
}

impl EvolutionaryDefaults {
    /// Validates all default evolutionary hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if any parameter is out of range or non-finite.
    pub fn validate(&self) -> Result<()> {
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
        validate_ms_bounds(self.ms_lower, self.default_ms_upper)?;
        validate_probability("default_p_inflate", self.default_p_inflate)?;
        validate_probability("gp_p_xo", self.gp_p_xo)?;
        validate_non_negative_f64("gp_parsimony_coefficient", self.gp_parsimony_coefficient)?;
        validate_probability("gsgp_p_xo", self.gsgp_p_xo)?;
        if let Some(d) = self.default_slim_max_depth {
            if d < 2 {
                return Err(SlimError::InvalidConfig(format!(
                    "default_slim_max_depth must be at least 2, got {d}"
                )));
            }
        }
        if self.default_gp_max_depth < 2 {
            return Err(SlimError::InvalidConfig(format!(
                "default_gp_max_depth must be at least 2, got {}",
                self.default_gp_max_depth
            )));
        }
        validate_early_stopping_bounds(&self.early_stopping)?;
        TreeGrowOptions {
            grow_terminal_prob: self.grow_terminal_prob,
            erc_range: self.erc_range,
        }
        .validate()?;
        Ok(())
    }
}

/// Cartesian grid definition for a single experiment within a [`CampaignConfig`].
///
/// Method-specific and optional sweep axes accept empty/omitted lists and resolve cleanly from
/// [`EvolutionaryDefaults`] so users never need to repeat irrelevant fields.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExperimentGridSpec {
    /// Unique experiment identifier (for example, `"slim_sweep"`).
    pub id: String,
    /// Human-readable description of the experiment's purpose.
    #[serde(default)]
    pub description: String,
    /// Non-empty list of dataset names to include in this grid.
    pub datasets: Vec<String>,
    /// Evolutionary algorithm family executed across this grid.
    pub method: MethodKind,
    /// SLIM variants (required non-empty for `slim`; must be empty for `gsgp` and `gp`).
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        serialize_with = "schema::serialize_slim_versions",
        deserialize_with = "schema::deserialize_slim_versions"
    )]
    pub slim_variants: Vec<SlimVersion>,
    /// Non-empty list of optimization objectives matching the campaign's [`TaskKind`].
    pub objectives: Vec<ObjectiveKind>,
    /// Optional training imbalance treatments (defaults to `[None]` if omitted/empty; `smote` is classification-only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imbalance_treatments: Vec<ImbalanceTreatment>,
    /// Optional sigmoid slopes `sigma` (defaults to `[1.0]` for classification if omitted/empty; must be empty for regression).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sigmas: Vec<f64>,
    /// Optional maximum evolved depth sweep (defaults to `[default_slim_max_depth]` for SLIM, `[None]` for GSGP, `[Some(default_gp_max_depth)]` for GP).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub max_depths: Vec<Option<usize>>,
    /// Optional nominal initialization depths (`2..=20`; defaults to `[6]` if omitted/empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub init_depths: Vec<usize>,
    /// When `true`, clamps `effective_init_depth = min(init_depth, max_depth)` for `Some(max_depth)`.
    #[serde(default)]
    pub clamp_init_depth_to_max: bool,
    /// Optional SLIM inflation probabilities (defaults to `[defaults.default_p_inflate]` for SLIM; must be empty for GSGP/GP).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub p_inflates: Vec<f64>,
    /// Optional mutation-step upper bounds (defaults to `[defaults.default_ms_upper]` for SLIM/GSGP; must be empty for GP).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ms_uppers: Vec<f64>,
    /// Non-empty list of outer train/test split seeds.
    pub split_seeds: Vec<u64>,
    /// Explicit training seeds crossed with each split. Empty derives one seed per grid point.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub model_seeds: Vec<u64>,
    /// Optional per-experiment override for [`EvolutionaryDefaults::pop_size`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pop_size_override: Option<usize>,
    /// Optional per-experiment override for [`EvolutionaryDefaults::n_iter`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_iter_override: Option<usize>,
    /// Optional per-experiment override for structural model reconstruction (must not be `Some(false)` for GP).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconstruct_override: Option<bool>,
    /// Optional per-experiment override for [`CampaignConfig::preprocessing`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preprocessing_override: Option<PreprocessingConfig>,
    /// Optional per-experiment override for [`EvolutionaryDefaults::early_stopping`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_stopping_override: Option<EarlyStoppingConfig>,
}

fn normalize_float_axis(
    field: &str,
    values: &[f64],
    fallback_field: &str,
    fallback: f64,
) -> Result<Vec<Option<f64>>> {
    if values.is_empty() {
        Ok(vec![Some(normalize_finite_f64(fallback_field, fallback)?)])
    } else {
        values
            .iter()
            .map(|&v| normalize_finite_f64(field, v).map(Some))
            .collect()
    }
}

impl ExperimentGridSpec {
    fn seed_pairs(&self) -> impl Iterator<Item = (u64, Option<u64>)> + '_ {
        // An empty model axis requests one derived seed per split.
        self.split_seeds.iter().flat_map(move |&split| {
            (0..self.model_seeds.len().max(1))
                .map(move |i| (split, self.model_seeds.get(i).copied()))
        })
    }

    fn resolved_max_depths(&self, defaults: &EvolutionaryDefaults) -> Vec<Option<usize>> {
        if !self.max_depths.is_empty() {
            return self.max_depths.clone();
        }
        match self.method {
            MethodKind::Slim => vec![defaults.default_slim_max_depth],
            MethodKind::Gsgp => vec![None],
            MethodKind::Gp => vec![Some(defaults.default_gp_max_depth)],
        }
    }

    fn resolved_init_depths(&self) -> Vec<usize> {
        if self.init_depths.is_empty() {
            vec![schema::default_init_depth()]
        } else {
            self.init_depths.clone()
        }
    }

    fn resolved_imbalance_treatments(
        &self,
        base_preprocessing: &PreprocessingConfig,
    ) -> Vec<ImbalanceTreatment> {
        if self.imbalance_treatments.is_empty() {
            vec![base_preprocessing.imbalance_treatment]
        } else {
            self.imbalance_treatments.clone()
        }
    }

    fn resolved_sigmas(&self, task: TaskKind) -> Result<Vec<Option<f64>>> {
        match task {
            TaskKind::Regression => Ok(vec![None]),
            TaskKind::BinaryClassification => {
                normalize_float_axis("sigma", &self.sigmas, "sigma", 1.0)
            }
        }
    }

    fn resolved_p_inflates(&self, defaults: &EvolutionaryDefaults) -> Result<Vec<Option<f64>>> {
        match self.method {
            MethodKind::Slim => normalize_float_axis(
                "p_inflate",
                &self.p_inflates,
                "default_p_inflate",
                defaults.default_p_inflate,
            ),
            MethodKind::Gsgp | MethodKind::Gp => Ok(vec![None]),
        }
    }

    fn resolved_ms_uppers(&self, defaults: &EvolutionaryDefaults) -> Result<Vec<Option<f64>>> {
        match self.method {
            MethodKind::Slim | MethodKind::Gsgp => normalize_float_axis(
                "ms_upper",
                &self.ms_uppers,
                "default_ms_upper",
                defaults.default_ms_upper,
            ),
            MethodKind::Gp => Ok(vec![None]),
        }
    }

    /// Validates every grid axis, task compatibility, and method-specific invariant against `defaults`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if any axis is invalid for `task` or `self.method`,
    /// out of bounds, or causes grid cardinality overflow.
    pub fn validate(&self, task: TaskKind, defaults: &EvolutionaryDefaults) -> Result<()> {
        validate_trimmed_non_empty("experiment id", &self.id)?;
        let ctx = &self.id;
        let exp_err = |msg: &str| SlimError::InvalidConfig(format!("experiment '{ctx}': {msg}"));
        if self.datasets.is_empty() {
            return Err(exp_err("datasets must be non-empty"));
        }
        for ds in &self.datasets {
            validate_dataset_name(ds)?;
        }
        if self.objectives.is_empty() {
            return Err(exp_err("objectives must be non-empty"));
        }
        for &obj in &self.objectives {
            validate_task_objective(task, obj).map_err(|err| exp_err(&err.to_string()))?;
        }
        if self.split_seeds.is_empty() {
            return Err(exp_err("split_seeds must be non-empty"));
        }
        if let Some(preproc) = &self.preprocessing_override {
            preproc
                .validate(task)
                .map_err(|err| exp_err(&err.to_string()))?;
        }
        if let Some(es) = &self.early_stopping_override {
            validate_early_stopping_bounds(es).map_err(|err| exp_err(&err.to_string()))?;
        }

        match task {
            TaskKind::Regression => {
                if !self.sigmas.is_empty() {
                    return Err(exp_err("sigmas must be empty for regression tasks"));
                }
                if self
                    .imbalance_treatments
                    .contains(&ImbalanceTreatment::Smote)
                {
                    return Err(exp_err(
                        "imbalance_treatment 'smote' is only valid for binary_classification tasks",
                    ));
                }
            }
            TaskKind::BinaryClassification => {
                for &sigma in &self.sigmas {
                    validate_positive_sigma(sigma)?;
                }
            }
        }

        if let Some(pop_size) = self.pop_size_override {
            if pop_size == 0 {
                return Err(exp_err("pop_size_override must be at least 1"));
            }
            if pop_size > MAX_POP_SIZE {
                return Err(exp_err(&format!(
                    "pop_size_override must be at most {MAX_POP_SIZE}, got {pop_size}"
                )));
            }
            if defaults.elitism && defaults.n_elites >= pop_size {
                return Err(exp_err(&format!(
                    "defaults.n_elites ({}) must be smaller than pop_size_override ({pop_size})",
                    defaults.n_elites
                )));
            }
        }
        if matches!(self.n_iter_override, Some(0)) {
            return Err(exp_err("n_iter_override must be at least 1"));
        }

        let method_name = self.method.as_str();
        let reject_axis = |is_empty: bool, axis: &str| -> Result<()> {
            if !is_empty {
                return Err(exp_err(&format!(
                    "{axis} must be empty for method '{method_name}'"
                )));
            }
            Ok(())
        };

        match self.method {
            MethodKind::Slim => {
                if self.slim_variants.is_empty() {
                    return Err(exp_err("slim_variants must be non-empty for method 'slim'"));
                }
                for &p in &self.p_inflates {
                    validate_probability("p_inflate", p)?;
                }
                for &u in &self.ms_uppers {
                    validate_ms_bounds(defaults.ms_lower, u)?;
                }
                if defaults.slim_step_strategy != SlimStepStrategy::Uniform {
                    for &v in &self.slim_variants {
                        if v.operator() != SlimOperator::Sum {
                            return Err(exp_err(&format!(
                                "slim_step_strategy {:?} requires additive SLIM variants, got {}",
                                defaults.slim_step_strategy,
                                v.as_str()
                            )));
                        }
                    }
                    for &obj in &self.objectives {
                        if !matches!(obj, ObjectiveKind::Rmse | ObjectiveKind::Mse) {
                            return Err(exp_err(&format!(
                                "slim_step_strategy {:?} requires objective 'rmse' or 'mse', got '{obj}'",
                                defaults.slim_step_strategy
                            )));
                        }
                    }
                }
            }
            MethodKind::Gsgp => {
                reject_axis(self.slim_variants.is_empty(), "slim_variants")?;
                reject_axis(self.p_inflates.is_empty(), "p_inflates")?;
                for &u in &self.ms_uppers {
                    validate_ms_bounds(defaults.ms_lower, u)?;
                }
                if self.max_depths.iter().any(Option::is_some) {
                    return Err(exp_err(
                        "max_depths must contain only null (or be empty) for method 'gsgp'",
                    ));
                }
            }
            MethodKind::Gp => {
                reject_axis(self.slim_variants.is_empty(), "slim_variants")?;
                reject_axis(self.p_inflates.is_empty(), "p_inflates")?;
                reject_axis(self.ms_uppers.is_empty(), "ms_uppers")?;
                if self.max_depths.iter().any(Option::is_none) {
                    return Err(exp_err("max_depths cannot contain null for method 'gp'"));
                }
                if matches!(self.reconstruct_override, Some(false)) {
                    return Err(exp_err(
                        "reconstruct_override cannot be false for method 'gp'",
                    ));
                }
            }
        }

        let resolved_init_depths = self.resolved_init_depths();
        let resolved_max_depths = self.resolved_max_depths(defaults);
        for &init_depth in &resolved_init_depths {
            validate_init_depth(init_depth)?;
            for &max_depth in &resolved_max_depths {
                let eff_init =
                    effective_init_depth(init_depth, max_depth, self.clamp_init_depth_to_max);
                validate_init_depth(eff_init)?;
                match self.method {
                    MethodKind::Slim => {
                        validate_slim_depth_bounds(
                            eff_init,
                            max_depth,
                            defaults.allow_shallow_max_depth,
                        )?;
                    }
                    MethodKind::Gp => {
                        if let Some(d) = max_depth {
                            if d < eff_init {
                                return Err(exp_err(&format!(
                                    "max_depth ({d}) must be at least effective init_depth ({eff_init})"
                                )));
                            }
                        }
                    }
                    MethodKind::Gsgp => {}
                }
            }
        }

        let _ = self.grid_cardinality(task)?;
        Ok(())
    }

    fn grid_cardinality(&self, task: TaskKind) -> Result<usize> {
        let variant_count = match self.method {
            MethodKind::Slim => self.slim_variants.len(),
            MethodKind::Gsgp | MethodKind::Gp => 1,
        };
        let imbalance_count = self.imbalance_treatments.len().max(1);
        let sigma_count = match task {
            TaskKind::Regression => 1,
            TaskKind::BinaryClassification => self.sigmas.len().max(1),
        };
        let max_depth_count = self.max_depths.len().max(1);
        let init_depth_count = self.init_depths.len().max(1);
        let p_inflate_count = match self.method {
            MethodKind::Slim => self.p_inflates.len().max(1),
            MethodKind::Gsgp | MethodKind::Gp => 1,
        };
        let ms_upper_count = match self.method {
            MethodKind::Slim | MethodKind::Gsgp => self.ms_uppers.len().max(1),
            MethodKind::Gp => 1,
        };

        let factors = [
            self.datasets.len(),
            variant_count,
            self.objectives.len(),
            imbalance_count,
            sigma_count,
            max_depth_count,
            init_depth_count,
            p_inflate_count,
            ms_upper_count,
            self.split_seeds.len(),
            self.model_seeds.len().max(1),
        ];
        factors.into_iter().try_fold(1usize, |acc, n| {
            acc.checked_mul(n).ok_or_else(|| {
                SlimError::InvalidConfig(format!(
                    "experiment '{}': grid cardinality overflows usize",
                    self.id
                ))
            })
        })
    }

    fn effective_reconstruct(&self, defaults: &EvolutionaryDefaults) -> bool {
        self.reconstruct_override.unwrap_or(match self.method {
            MethodKind::Slim => defaults.reconstruct_slim,
            MethodKind::Gsgp => defaults.reconstruct_gsgp,
            MethodKind::Gp => true,
        })
    }
}

/// A deduplicated, validated run specification expanded from a [`CampaignConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunSpec {
    /// Stable filesystem-safe run identifier (`{dataset}_{method_tag}_s{split_seed}_{hash[..12]}`).
    pub run_id: String,
    /// Full 64-character lowercase SHA-256 hex digest of the canonical 12-field [`RunKey`].
    pub config_hash: String,
    /// Canonical 12-field run key with its derived 31-bit `model_seed`.
    pub key: RunKey,
    /// Sorted, deduplicated list of experiment IDs referencing this unique run.
    pub experiments: Vec<String>,
    /// Concrete single-run configuration ready for execution or export.
    pub config: SingleRunConfig,
}

/// Per-experiment run counts produced when expanding a [`CampaignConfig`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExperimentCountRow {
    /// Experiment identifier matching [`ExperimentGridSpec::id`].
    pub id: String,
    /// Total Cartesian grid entries declared by this experiment.
    pub grid_runs: usize,
    /// Number of previously unseen unique runs introduced by this experiment.
    pub new_unique_runs: usize,
    /// Number of grid entries deduplicated against an already-registered run key.
    pub shared_runs: usize,
}

/// Aggregate run counts returned alongside expanded [`RunSpec`] entries by [`CampaignConfig::expand_runs`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CampaignExpansionSummary {
    /// Per-experiment breakdown in declaration order.
    pub experiments: Vec<ExperimentCountRow>,
    /// Total grid entries across all experiments prior to deduplication.
    pub grid_runs: usize,
    /// Total unique runs after cross-experiment deduplication.
    pub unique_runs: usize,
}

impl CampaignExpansionSummary {
    /// Returns the total number of shared (deduplicated) grid entries (`grid_runs - unique_runs`).
    #[must_use]
    pub const fn shared_runs(&self) -> usize {
        self.grid_runs.saturating_sub(self.unique_runs)
    }
}

/// Declarative multi-experiment campaign specification with cross-experiment deduplication.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CampaignConfig {
    /// Configuration schema version (must equal [`RUN_CONFIG_SCHEMA_VERSION`]).
    #[serde(default = "schema::default_schema_version")]
    pub schema_version: u32,
    /// Short campaign identifier (for example, `"regression_benchmark"`).
    pub campaign_name: String,
    /// Human-readable description of the campaign scope.
    #[serde(default)]
    pub description: String,
    /// Supervised learning task for all experiments in this campaign (default: [`TaskKind::Regression`]).
    #[serde(default)]
    pub task: TaskKind,
    /// Directory containing `{dataset}.csv` files.
    pub data_dir: PathBuf,
    /// Root output directory for campaign manifests, splits, summary CSV, and run artifacts.
    pub output_dir: PathBuf,
    /// Optional explicit directory for shared train/test split files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub splits_dir: Option<PathBuf>,
    /// Optional train/test split strategy override (defaults to `random` for regression, `stratified` for binary classification).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_strategy: Option<SplitStrategy>,
    /// Campaign-wide zero-leakage preprocessing defaults (overridable per experiment).
    #[serde(default)]
    pub preprocessing: PreprocessingConfig,
    /// Parallel worker execution settings.
    #[serde(default)]
    pub execution: ExecutionConfig,
    /// Shared evolutionary hyperparameter defaults inherited by experiments.
    #[serde(default)]
    pub defaults: EvolutionaryDefaults,
    /// Artifact persistence profile and overrides applied across campaign runs.
    #[serde(default)]
    pub output: OutputConfig,
    /// Ordered list of experiment grids making up the campaign.
    pub experiments: Vec<ExperimentGridSpec>,
}

/// Borrowed hashable representation of the 11 canonical `RunKey` fields (with finite floats
/// normalized so `-0.0` == `0.0`), bijective with `canonical_json_without_model_seed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DedupeKey<'a> {
    dataset: &'a str,
    method: MethodKind,
    variant: Option<SlimVersion>,
    objective: ObjectiveKind,
    imbalance_treatment: ImbalanceTreatment,
    sigma_bits: Option<u64>,
    max_depth: Option<usize>,
    init_depth: usize,
    p_inflate_bits: Option<u64>,
    ms_upper_bits: Option<u64>,
    split_seed: u64,
}

struct CellParams<'a> {
    sigma: Option<f64>,
    p_inflate: Option<f64>,
    ms_upper: Option<f64>,
    pop_size: usize,
    n_iter: usize,
    reconstruct: bool,
    base_preprocessing: &'a PreprocessingConfig,
    early_stopping: &'a EarlyStoppingConfig,
}

struct CampaignExpandState<'a> {
    campaign: &'a CampaignConfig,
    runs: Vec<RunSpec>,
    exec_hashes: Vec<Option<String>>,
    index_by_key: HashMap<(DedupeKey<'a>, u64), usize>,
    json_buf: Vec<u8>,
}

impl<'a> CampaignExpandState<'a> {
    fn build_single_config(
        &self,
        dedupe_key: DedupeKey<'a>,
        params: &CellParams<'a>,
        model_seed: Option<u64>,
    ) -> Result<SingleRunConfig> {
        let d = &self.campaign.defaults;
        let algorithm = match dedupe_key.method {
            MethodKind::Slim => {
                let version = dedupe_key.variant.ok_or_else(|| {
                    SlimError::InvalidConfig("missing SLIM variant during expansion".into())
                })?;
                let p_inflate = params.p_inflate.ok_or_else(|| {
                    SlimError::InvalidConfig("missing p_inflate during SLIM expansion".into())
                })?;
                let ms_upper = params.ms_upper.ok_or_else(|| {
                    SlimError::InvalidConfig("missing ms_upper during SLIM expansion".into())
                })?;
                AlgorithmConfig::Slim {
                    version,
                    max_depth: dedupe_key.max_depth,
                    allow_shallow_max_depth: d.allow_shallow_max_depth,
                    p_inflate,
                    ms_lower: d.ms_lower,
                    ms_upper,
                    copy_parent: d.copy_parent,
                    reconstruct: params.reconstruct,
                }
            }
            MethodKind::Gsgp => {
                let ms_upper = params.ms_upper.ok_or_else(|| {
                    SlimError::InvalidConfig("missing ms_upper during GSGP expansion".into())
                })?;
                AlgorithmConfig::Gsgp {
                    ms_lower: d.ms_lower,
                    ms_upper,
                    p_xo: d.gsgp_p_xo,
                    mutator: d.gsgp_mutator,
                    reconstruct: params.reconstruct,
                    clamp_semantics: d.gsgp_clamp_semantics,
                }
            }
            MethodKind::Gp => {
                let max_depth = dedupe_key.max_depth.ok_or_else(|| {
                    SlimError::InvalidConfig("missing max_depth during GP expansion".into())
                })?;
                AlgorithmConfig::Gp {
                    max_depth,
                    p_xo: d.gp_p_xo,
                    parsimony_coefficient: d.gp_parsimony_coefficient,
                    lexicographic_parsimony: d.gp_lexicographic_parsimony,
                }
            }
        };

        let mut preprocessing = params.base_preprocessing.clone();
        preprocessing.imbalance_treatment = dedupe_key.imbalance_treatment;

        Ok(SingleRunConfig {
            schema_version: self.campaign.schema_version,
            task: self.campaign.task,
            dataset: dedupe_key.dataset.to_string(),
            dataset_path: None,
            data_dir: Some(self.campaign.data_dir.clone()),
            output_dir: self.campaign.output_dir.clone(),
            splits_dir: self.campaign.splits_dir.clone(),
            objective: dedupe_key.objective,
            sigma: params.sigma,
            split_strategy: self.campaign.split_strategy,
            test_fraction: d.test_fraction,
            split_seed: dedupe_key.split_seed,
            model_seed,
            pop_size: params.pop_size,
            n_iter: params.n_iter,
            elitism: d.elitism,
            n_elites: d.n_elites,
            tournament_size: d.tournament_size,
            init_depth: dedupe_key.init_depth,
            prob_const: d.prob_const,
            tree_functions: d.tree_functions.clone(),
            tree_constants: d.tree_constants.clone(),
            initializer: d.initializer,
            n_jobs: 1,
            algorithm,
            preprocessing,
            output: self.campaign.output.clone(),
            early_stopping: params.early_stopping.clone(),
            grow_terminal_prob: d.grow_terminal_prob,
            gp_covariant_parsimony: dedupe_key.method == MethodKind::Gp && d.gp_covariant_parsimony,
            slim_step_strategy: if dedupe_key.method == MethodKind::Slim {
                d.slim_step_strategy
            } else {
                SlimStepStrategy::Uniform
            },
            slim_informed_deflate: dedupe_key.method == MethodKind::Slim && d.slim_informed_deflate,
            erc_range: d.erc_range,
            precision: d.precision,
        })
    }

    fn register_cell(
        &mut self,
        exp: &'a ExperimentGridSpec,
        dedupe_key: DedupeKey<'a>,
        params: &CellParams<'a>,
        explicit_seed: Option<u64>,
    ) -> Result<bool> {
        let payload = CanonicalRunKey {
            dataset: dedupe_key.dataset,
            method: dedupe_key.method.as_str(),
            variant: dedupe_key.variant.map(SlimVersion::as_str),
            objective: dedupe_key.objective.as_str(),
            imbalance_treatment: dedupe_key.imbalance_treatment.as_str(),
            sigma: params.sigma,
            max_depth: dedupe_key.max_depth,
            init_depth: dedupe_key.init_depth,
            p_inflate: params.p_inflate,
            ms_upper: params.ms_upper,
            split_seed: dedupe_key.split_seed,
            model_seed: None,
        };
        let model_seed =
            payload.write_without_seed_and_derive(&mut self.json_buf, explicit_seed)?;

        if let Some(&existing_idx) = self.index_by_key.get(&(dedupe_key, model_seed)) {
            let candidate_cfg = self.build_single_config(dedupe_key, params, explicit_seed)?;
            let candidate_hash = candidate_cfg.execution_params_hash()?;
            let existing_hash = match &self.exec_hashes[existing_idx] {
                Some(h) => h.as_str(),
                None => {
                    let computed = self.runs[existing_idx].config.execution_params_hash()?;
                    self.exec_hashes[existing_idx] = Some(computed);
                    self.exec_hashes[existing_idx].as_deref().ok_or_else(|| {
                        SlimError::InvalidConfig("missing cached execution hash".into())
                    })?
                }
            };
            if existing_hash != candidate_hash {
                let existing = &self.runs[existing_idx];
                return Err(SlimError::InvalidConfig(format!(
                    "conflicting execution parameters on shared run '{}' ({:?} vs '{}'): \
                     execution_params_hash differs ({existing_hash} vs {candidate_hash})",
                    existing.run_id, existing.experiments, exp.id
                )));
            }
            let existing = &mut self.runs[existing_idx];
            if let Err(pos) = existing.experiments.binary_search(&exp.id) {
                existing.experiments.insert(pos, exp.id.clone());
            }
            return Ok(false);
        }

        let config_hash = finish_canonical_key_hash(&mut self.json_buf, model_seed)?;
        let key = RunKey {
            dataset: dedupe_key.dataset.to_string(),
            method: dedupe_key.method,
            variant: dedupe_key.variant,
            objective: dedupe_key.objective,
            imbalance_treatment: dedupe_key.imbalance_treatment,
            sigma: params.sigma,
            max_depth: dedupe_key.max_depth,
            init_depth: dedupe_key.init_depth,
            p_inflate: params.p_inflate,
            ms_upper: params.ms_upper,
            split_seed: dedupe_key.split_seed,
            model_seed,
        };
        let run_id = key.format_run_id(&config_hash)?;
        let config = self.build_single_config(dedupe_key, params, explicit_seed)?;
        let idx = self.runs.len();
        self.runs.push(RunSpec {
            run_id,
            config_hash,
            key,
            experiments: vec![exp.id.clone()],
            config,
        });
        self.exec_hashes.push(None);
        self.index_by_key.insert((dedupe_key, model_seed), idx);
        Ok(true)
    }

    fn expand_experiment(&mut self, exp: &'a ExperimentGridSpec) -> Result<ExperimentCountRow> {
        let d = &self.campaign.defaults;
        let task = self.campaign.task;
        let base_preprocessing = exp
            .preprocessing_override
            .as_ref()
            .unwrap_or(&self.campaign.preprocessing);
        let eff_early_stopping = exp
            .early_stopping_override
            .as_ref()
            .unwrap_or(&d.early_stopping);

        let eff_pop_size = exp.pop_size_override.unwrap_or(d.pop_size);
        let eff_n_iter = exp.n_iter_override.unwrap_or(d.n_iter);
        let eff_reconstruct = exp.effective_reconstruct(d);

        let variants: Vec<Option<SlimVersion>> = match exp.method {
            MethodKind::Slim => exp.slim_variants.iter().copied().map(Some).collect(),
            MethodKind::Gsgp | MethodKind::Gp => vec![None],
        };
        let imbalance_treatments = exp.resolved_imbalance_treatments(base_preprocessing);
        let sigmas = exp.resolved_sigmas(task)?;
        let max_depths = exp.resolved_max_depths(d);
        let init_depths = exp.resolved_init_depths();
        let p_inflates = exp.resolved_p_inflates(d)?;
        let ms_uppers = exp.resolved_ms_uppers(d)?;

        let mut grid_runs = 0usize;
        let mut new_unique_runs = 0usize;
        let mut shared_runs = 0usize;

        for dataset in &exp.datasets {
            for &variant in &variants {
                for &objective in &exp.objectives {
                    for &imbalance_treatment in &imbalance_treatments {
                        for &sigma in &sigmas {
                            let sigma_bits = sigma.map(f64::to_bits);
                            for &max_depth in &max_depths {
                                for &raw_init_depth in &init_depths {
                                    let init_depth = effective_init_depth(
                                        raw_init_depth,
                                        max_depth,
                                        exp.clamp_init_depth_to_max,
                                    );
                                    for &p_inflate in &p_inflates {
                                        let p_inflate_bits = p_inflate.map(f64::to_bits);
                                        for &ms_upper in &ms_uppers {
                                            let ms_upper_bits = ms_upper.map(f64::to_bits);
                                            let params = CellParams {
                                                sigma,
                                                p_inflate,
                                                ms_upper,
                                                pop_size: eff_pop_size,
                                                n_iter: eff_n_iter,
                                                reconstruct: eff_reconstruct,
                                                base_preprocessing,
                                                early_stopping: eff_early_stopping,
                                            };
                                            for (split_seed, model_seed) in exp.seed_pairs() {
                                                let dedupe_key = DedupeKey {
                                                    dataset: dataset.as_str(),
                                                    method: exp.method,
                                                    variant,
                                                    objective,
                                                    imbalance_treatment,
                                                    sigma_bits,
                                                    max_depth,
                                                    init_depth,
                                                    p_inflate_bits,
                                                    ms_upper_bits,
                                                    split_seed,
                                                };
                                                grid_runs += 1;
                                                if self.register_cell(
                                                    exp, dedupe_key, &params, model_seed,
                                                )? {
                                                    new_unique_runs += 1;
                                                } else {
                                                    shared_runs += 1;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(ExperimentCountRow {
            id: exp.id.clone(),
            grid_runs,
            new_unique_runs,
            shared_runs,
        })
    }
}

impl CampaignConfig {
    /// Returns the effective train/test split strategy (`Random` for regression, `Stratified`
    /// for binary classification unless explicitly overridden).
    #[must_use]
    pub fn effective_split_strategy(&self) -> SplitStrategy {
        self.split_strategy
            .unwrap_or_else(|| self.task.default_split_strategy())
    }

    fn sweep_template(task: TaskKind, data_dir: PathBuf, output_dir: PathBuf) -> Self {
        let (
            campaign_name,
            description,
            preprocessing,
            slim_description,
            slim_variants,
            obj,
            lbl,
            sigmas,
        ) = match task {
            TaskKind::Regression => (
                "regression_sweep",
                "General regression comparison across SLIM-GSGP, GSGP, and Standard GP",
                PreprocessingConfig::default(),
                "Additive and multiplicative SLIM-GSGP on RMSE",
                vec![SlimVersion::PlusSig2, SlimVersion::MulSig2],
                ObjectiveKind::Rmse,
                "RMSE",
                Vec::new(),
            ),
            TaskKind::BinaryClassification => (
                "classification_sweep",
                "General binary classification comparison across SLIM-GSGP, GSGP, and Standard GP",
                PreprocessingConfig::classification_default(),
                "Additive SLIM-GSGP variants on balanced sigmoid RMSE",
                vec![SlimVersion::PlusSig2, SlimVersion::PlusSig1],
                ObjectiveKind::BalancedSigmoidRmse,
                "balanced sigmoid RMSE",
                vec![1.0],
            ),
        };
        let datasets = vec!["dataset_1".to_string()];
        let split_seeds = vec![42, 43, 44];
        let objectives = vec![obj];
        Self {
            schema_version: RUN_CONFIG_SCHEMA_VERSION,
            campaign_name: campaign_name.to_string(),
            description: description.to_string(),
            task,
            data_dir,
            output_dir,
            splits_dir: None,
            split_strategy: None,
            preprocessing,
            execution: ExecutionConfig::default(),
            defaults: EvolutionaryDefaults::default(),
            output: OutputConfig::default(),
            experiments: vec![
                ExperimentGridSpec {
                    id: "slim_variants".to_string(),
                    description: slim_description.to_string(),
                    datasets: datasets.clone(),
                    method: MethodKind::Slim,
                    slim_variants,
                    objectives: objectives.clone(),
                    sigmas: sigmas.clone(),
                    split_seeds: split_seeds.clone(),
                    ..ExperimentGridSpec::default()
                },
                ExperimentGridSpec {
                    id: "gsgp_baseline".to_string(),
                    description: format!("Standard GSGP baseline on {lbl}"),
                    datasets: datasets.clone(),
                    method: MethodKind::Gsgp,
                    objectives: objectives.clone(),
                    sigmas: sigmas.clone(),
                    split_seeds: split_seeds.clone(),
                    ..ExperimentGridSpec::default()
                },
                ExperimentGridSpec {
                    id: "gp_baseline".to_string(),
                    description: format!("Standard GP baseline on {lbl}"),
                    datasets,
                    method: MethodKind::Gp,
                    objectives,
                    sigmas,
                    split_seeds,
                    ..ExperimentGridSpec::default()
                },
            ],
        }
    }

    /// Builds a generic multi-method regression campaign template comparing SLIM-GSGP, GSGP, and GP.
    #[must_use]
    pub fn regression_sweep_template(
        data_dir: impl Into<PathBuf>,
        output_dir: impl Into<PathBuf>,
    ) -> Self {
        Self::sweep_template(TaskKind::Regression, data_dir.into(), output_dir.into())
    }

    /// Builds a generic multi-method binary classification campaign template comparing SLIM-GSGP,
    /// GSGP, and GP with zero-leakage preprocessing.
    #[must_use]
    pub fn classification_sweep_template(
        data_dir: impl Into<PathBuf>,
        output_dir: impl Into<PathBuf>,
    ) -> Self {
        Self::sweep_template(
            TaskKind::BinaryClassification,
            data_dir.into(),
            output_dir.into(),
        )
    }

    fn validate_and_total_grid(&self) -> Result<usize> {
        validate_schema_version("campaign config", self.schema_version)?;
        if self.output.numbered_runs == Some(true) {
            if let Some(reason) = unsafe_filename_reason(&self.campaign_name) {
                return Err(SlimError::InvalidConfig(format!(
                    "campaign name '{}' {reason}",
                    self.campaign_name
                )));
            }
        }
        validate_trimmed_non_empty("campaign_name", &self.campaign_name)?;
        validate_non_empty_path("data_dir", &self.data_dir)?;
        validate_non_empty_path("output_dir", &self.output_dir)?;
        validate_opt_path("splits_dir", self.splits_dir.as_deref())?;
        validate_task_split_strategy(self.task, self.split_strategy)?;
        self.preprocessing.validate(self.task)?;
        self.execution.validate()?;
        self.defaults.validate()?;
        self.output.validate()?;

        if self.experiments.is_empty() {
            return Err(SlimError::InvalidConfig(
                "campaign must define at least one experiment".into(),
            ));
        }
        let mut seen_ids = HashSet::with_capacity(self.experiments.len());
        // Dataset names become file names; on case-insensitive file systems (Windows, macOS)
        // `Iris` and `iris` would share split and artifact files.
        let mut dataset_by_folded: HashMap<String, &str> = HashMap::new();
        let mut total_grid = 0usize;
        for exp in &self.experiments {
            exp.validate(self.task, &self.defaults)?;
            let eff_preproc = exp
                .preprocessing_override
                .as_ref()
                .unwrap_or(&self.preprocessing);
            if eff_preproc.scale_targets && exp.objectives.contains(&ObjectiveKind::MaeInt) {
                return Err(SlimError::InvalidConfig(format!(
                    "experiment '{}': preprocessing.scale_targets cannot be combined with objective 'mae_int'",
                    exp.id
                )));
            }
            let eff_es = exp
                .early_stopping_override
                .as_ref()
                .unwrap_or(&self.defaults.early_stopping);
            if eff_es.validation_fraction.is_some() && !exp.effective_reconstruct(&self.defaults) {
                return Err(SlimError::InvalidConfig(format!(
                    "experiment '{}': early_stopping.validation_fraction requires reconstruct = true",
                    exp.id
                )));
            }
            if !seen_ids.insert(exp.id.as_str()) {
                return Err(SlimError::InvalidConfig(format!(
                    "duplicate experiment id '{}'",
                    exp.id
                )));
            }
            for ds in &exp.datasets {
                let first = *dataset_by_folded.entry(ds.to_lowercase()).or_insert(ds);
                if first != ds {
                    return Err(SlimError::InvalidConfig(format!(
                        "dataset names '{first}' and '{ds}' differ only by letter case"
                    )));
                }
            }
            let card = exp.grid_cardinality(self.task)?;
            total_grid = total_grid.checked_add(card).ok_or_else(|| {
                SlimError::InvalidConfig("total campaign grid size overflows usize".into())
            })?;
        }
        Ok(total_grid)
    }

    /// Validates campaign metadata, unique experiment IDs, split strategy, preprocessing,
    /// execution settings, defaults, output policy, and every experiment grid specification.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] on any invalid field, duplicate experiment ID,
    /// or inconsistent grid definition.
    pub fn validate(&self) -> Result<()> {
        let _ = self.validate_and_total_grid()?;
        Ok(())
    }

    /// Returns non-blocking diagnostic warnings for known campaign configuration pitfalls.
    #[must_use]
    pub fn diagnostic_warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        let mut warned_bike = false;
        for exp in &self.experiments {
            if exp.method == MethodKind::Slim {
                if self.task == TaskKind::BinaryClassification {
                    let mul_variants: Vec<&str> = exp
                        .slim_variants
                        .iter()
                        .filter(|v| v.operator() == SlimOperator::Mul)
                        .map(|v| v.as_str())
                        .collect();
                    let has_unit_or_smaller_ms = if exp.ms_uppers.is_empty() {
                        self.defaults.default_ms_upper <= 1.0
                    } else {
                        exp.ms_uppers.iter().any(|&u| u <= 1.0)
                    };
                    if !mul_variants.is_empty() && has_unit_or_smaller_ms {
                        warnings.push(format!(
                            "experiment '{}': multiplicative SLIM variant(s) [{}] with ms_upper <= 1.0 produce {SLIM_MUL_SIGN_LOCK_ADVICE}",
                            exp.id,
                            mul_variants.join(", ")
                        ));
                    }
                }
                if self.defaults.allow_shallow_max_depth {
                    let init_depths = exp.resolved_init_depths();
                    let max_depths = exp.resolved_max_depths(&self.defaults);
                    let exp_prefix = format!("experiment '{}': ", exp.id);
                    'depth_check: for &raw_init in &init_depths {
                        for &max_d in &max_depths {
                            if let Some(md) = max_d {
                                let eff_init = effective_init_depth(
                                    raw_init,
                                    max_d,
                                    exp.clamp_init_depth_to_max,
                                );
                                if let Some(msg) =
                                    warn_shallow_slim_depth(&exp_prefix, md, eff_init)
                                {
                                    warnings.push(msg);
                                    break 'depth_check;
                                }
                            }
                        }
                    }
                }
            }
            if !warned_bike
                && exp
                    .datasets
                    .iter()
                    .any(|ds| is_bike_sharing_leakage(self.task, ds))
            {
                warned_bike = true;
                warnings.push(BIKE_SHARING_LEAKAGE_WARNING.into());
            }
        }
        warnings.extend(warn_unused_erc_range(
            "defaults.",
            self.defaults.erc_range,
            self.defaults.prob_const,
        ));
        warnings
    }

    /// Expands all experiment grids into deduplicated [`RunSpec`] entries and a summary report.
    ///
    /// Preserves first-seen insertion order, merges experiment IDs into sorted unique lists,
    /// and rejects conflicting non-key overrides (such as differing `pop_size`, `n_iter`,
    /// `reconstruct`, or `preprocessing`) colliding on the same canonical [`RunKey`] by comparing
    /// [`SingleRunConfig::execution_params_hash`].
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if validation fails or two experiments collide on a
    /// shared [`RunKey`] with incompatible execution overrides.
    pub fn expand_runs(&self) -> Result<(Vec<RunSpec>, CampaignExpansionSummary)> {
        let total_estimated = self.validate_and_total_grid()?;

        if total_estimated > MAX_GRID_RUNS {
            return Err(SlimError::InvalidConfig(format!(
                "campaign grid has {total_estimated} runs, more than the maximum of {MAX_GRID_RUNS}"
            )));
        }
        // Reserve modestly: each spec is large and shared runs can shrink the final count.
        let reserve = total_estimated.min(65_536);

        let mut state = CampaignExpandState {
            campaign: self,
            runs: Vec::with_capacity(reserve),
            exec_hashes: Vec::with_capacity(reserve),
            index_by_key: HashMap::with_capacity(reserve),
            json_buf: Vec::with_capacity(320),
        };

        let mut rows = Vec::with_capacity(self.experiments.len());
        let mut total_grid_runs = 0usize;
        for exp in &self.experiments {
            let row = state.expand_experiment(exp)?;
            total_grid_runs += row.grid_runs;
            rows.push(row);
        }

        let summary = CampaignExpansionSummary {
            experiments: rows,
            grid_runs: total_grid_runs,
            unique_runs: state.runs.len(),
        };
        Ok((state.runs, summary))
    }

    /// Expands all experiment grids, then selects only runs matching `filter`.
    ///
    /// Deduplication runs across the full campaign first so canonical run IDs, model seeds,
    /// and experiment memberships match the full campaign. When
    /// [`RunFilter::primary_experiment_only`] is `true`, a run matches an experiment filter
    /// only if its earliest-defined owning experiment in [`Self::experiments`] is selected,
    /// guaranteeing zero duplicate execution across per-experiment slices.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if campaign validation fails, if `filter` names
    /// an experiment ID or dataset absent from this campaign, or if
    /// `primary_experiment_only` is set without any experiment filter.
    pub fn expand_runs_filtered(
        &self,
        filter: &RunFilter,
    ) -> Result<(Vec<RunSpec>, CampaignExpansionSummary)> {
        if filter.primary_experiment_only && filter.experiments.is_empty() {
            return Err(SlimError::InvalidConfig(
                "primary_experiment_only requires at least one experiment filter".into(),
            ));
        }
        let (specs, full_summary) = self.expand_runs()?;
        if filter.is_empty() {
            return Ok((specs, full_summary));
        }

        let exp_order: HashMap<&str, usize> = self
            .experiments
            .iter()
            .enumerate()
            .map(|(i, e)| (e.id.as_str(), i))
            .collect();
        for exp_id in &filter.experiments {
            if !exp_order.contains_key(exp_id.as_str()) {
                return Err(SlimError::InvalidConfig(format!(
                    "unknown experiment filter '{exp_id}' for campaign '{}'",
                    self.campaign_name
                )));
            }
        }

        let known_datasets: HashSet<&str> = self
            .experiments
            .iter()
            .flat_map(|e| e.datasets.iter().map(String::as_str))
            .collect();
        for ds in &filter.datasets {
            if !known_datasets.contains(ds.as_str()) {
                return Err(SlimError::InvalidConfig(format!(
                    "unknown dataset filter '{ds}' for campaign '{}'",
                    self.campaign_name
                )));
            }
        }

        let exp_filter: HashSet<&str> = filter.experiments.iter().map(String::as_str).collect();
        let ds_filter: HashSet<&str> = filter.datasets.iter().map(String::as_str).collect();

        let filtered: Vec<RunSpec> = specs
            .into_iter()
            .filter(|spec| {
                if !ds_filter.is_empty() && !ds_filter.contains(spec.key.dataset.as_str()) {
                    return false;
                }
                if exp_filter.is_empty() {
                    return true;
                }
                if filter.primary_experiment_only {
                    spec.experiments
                        .iter()
                        .min_by_key(|id| exp_order.get(id.as_str()).copied().unwrap_or(usize::MAX))
                        .is_some_and(|primary| exp_filter.contains(primary.as_str()))
                } else {
                    spec.experiments
                        .iter()
                        .any(|id| exp_filter.contains(id.as_str()))
                }
            })
            .collect();

        let mut rows = Vec::new();
        let mut seen_run_ids: HashSet<&str> = HashSet::with_capacity(filtered.len());
        let mut total_grid_runs = 0usize;
        for exp in &self.experiments {
            if !exp_filter.is_empty() && !exp_filter.contains(exp.id.as_str()) {
                continue;
            }
            let mut grid_runs = 0usize;
            let mut new_unique_runs = 0usize;
            let mut shared_runs = 0usize;
            for spec in &filtered {
                if spec.experiments.iter().any(|id| id == &exp.id) {
                    grid_runs += 1;
                    if seen_run_ids.insert(spec.run_id.as_str()) {
                        new_unique_runs += 1;
                    } else {
                        shared_runs += 1;
                    }
                }
            }
            if grid_runs > 0 || exp_filter.contains(exp.id.as_str()) {
                total_grid_runs += grid_runs;
                rows.push(ExperimentCountRow {
                    id: exp.id.clone(),
                    grid_runs,
                    new_unique_runs,
                    shared_runs,
                });
            }
        }

        let summary = CampaignExpansionSummary {
            experiments: rows,
            grid_runs: total_grid_runs,
            unique_runs: filtered.len(),
        };
        Ok((filtered, summary))
    }

    /// Parses and validates a [`CampaignConfig`] from a JSON string, stripping an optional UTF-8 BOM.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Serialization`] on JSON syntax or unknown-field errors, and
    /// [`SlimError::InvalidConfig`] if validation fails.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(strip_utf8_bom(json))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Loads and validates a [`CampaignConfig`] from a JSON file.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Io`] or [`SlimError::InvalidInput`] on file read issues,
    /// [`SlimError::Serialization`] on JSON syntax or unknown-field errors, and
    /// [`SlimError::InvalidConfig`] if validation fails.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let cfg: Self = load_json(path.as_ref())?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Loads and validates a [`CampaignConfig`] from a JSON file (alias for [`Self::from_file`]).
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::from_file`].
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file(path)
    }

    /// Validates and atomically writes this [`CampaignConfig`] to a pretty-printed JSON file.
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

/// Optional slice filter selecting a subset of experiments or datasets from a [`CampaignConfig`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunFilter {
    /// Experiment IDs to include (empty selects all experiments).
    pub experiments: Vec<String>,
    /// Dataset names to include (empty selects all datasets).
    pub datasets: Vec<String>,
    /// When `true` and [`Self::experiments`] is non-empty, keep only runs whose earliest-defined
    /// owning experiment in the campaign is listed in [`Self::experiments`].
    pub primary_experiment_only: bool,
}

impl RunFilter {
    /// Returns `true` when no experiment or dataset filters are active.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.experiments.is_empty() && self.datasets.is_empty()
    }
}

/// A validated declarative configuration document: either a single run or a multi-experiment campaign.
#[derive(Debug, Clone, PartialEq)]
pub enum ConfigDocument {
    /// Standalone single-run configuration.
    Single(Box<SingleRunConfig>),
    /// Multi-experiment campaign configuration.
    Campaign(Box<CampaignConfig>),
}

impl ConfigDocument {
    /// Detects whether `json` describes a single-run or campaign configuration, parses it strictly,
    /// and validates the resulting document.
    ///
    /// Strips an optional leading UTF-8 BOM before inspecting top-level keys (`"experiments"` /
    /// `"campaign_name"` vs `"algorithm"` / `"dataset"`), then delegates directly to
    /// [`CampaignConfig::from_json_str`] or [`SingleRunConfig::from_json_str`] so error messages
    /// retain exact field names and line/column locations.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Serialization`] on invalid JSON or unknown fields, and
    /// [`SlimError::InvalidConfig`] if the document is not a JSON object, is ambiguous, lacks
    /// identifying keys, or fails semantic validation.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let payload = strip_utf8_bom(json);
        let raw: serde_json::Value = serde_json::from_str(payload)?;
        let Some(obj) = raw.as_object() else {
            return Err(SlimError::InvalidConfig(
                "configuration document must be a JSON object".into(),
            ));
        };

        let has_experiments = obj.contains_key("experiments");
        let has_campaign_name = obj.contains_key("campaign_name");
        let has_algorithm = obj.contains_key("algorithm");
        let has_dataset = obj.contains_key("dataset");

        if has_experiments && has_algorithm {
            return Err(SlimError::InvalidConfig(
                "ambiguous configuration document: contains both 'experiments' (campaign) and 'algorithm' (single run)".into(),
            ));
        }
        if has_experiments || has_campaign_name {
            let cfg = CampaignConfig::from_json_str(payload)?;
            Ok(Self::Campaign(Box::new(cfg)))
        } else if has_algorithm || has_dataset {
            let cfg = SingleRunConfig::from_json_str(payload)?;
            Ok(Self::Single(Box::new(cfg)))
        } else {
            Err(SlimError::InvalidConfig(
                "cannot determine configuration type: expected a single-run config (with 'algorithm' and 'dataset') or a campaign config (with 'experiments' and 'campaign_name')".into(),
            ))
        }
    }

    /// Reads a JSON configuration file (enforcing size limits and stripping an optional UTF-8 BOM)
    /// and parses it into a validated [`ConfigDocument`].
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Io`] or [`SlimError::InvalidInput`] on file read/size issues,
    /// [`SlimError::Serialization`] on non-UTF-8 or invalid JSON syntax, and
    /// [`SlimError::InvalidConfig`] if classification or validation fails.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = read_bounded(path.as_ref(), "config JSON file")?;
        let text = std::str::from_utf8(&bytes).map_err(|err| {
            SlimError::Serialization(format!("config file is not valid UTF-8: {err}"))
        })?;
        Self::from_json_str(text)
    }
}
