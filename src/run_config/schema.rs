use crate::algorithms::gsgp::GsgpMutator;
use crate::fs_io::{normalize_neg_zero, unsafe_filename_reason};
use crate::types::{
    string_enum, FitnessKind, FitnessMetric, FunctionOp, InitializerKind, Result, SlimError,
    SlimVersion,
};
use crate::utils::{validate_probability, MAX_INIT_DEPTH, MAX_POP_SIZE, MAX_TOURNAMENT_SIZE};
use serde::{de, Deserialize, Deserializer, Serialize, Serializer};
use std::path::Path;

/// Minimum `max_depth - init_depth` offset required by SLIM when `allow_shallow_max_depth` is `false`.
const SLIM_STRICT_DEPTH_OFFSET: usize = 6;

/// Schema version recorded in [`SingleRunConfig::schema_version`](crate::run_config::SingleRunConfig::schema_version) and [`CampaignConfig::schema_version`](crate::run_config::CampaignConfig::schema_version).
pub const RUN_CONFIG_SCHEMA_VERSION: u32 = 1;

// ---------------------------------------------------------------------------
// 1. Core Enums
// ---------------------------------------------------------------------------

/// Supervised learning task executed by a run or campaign configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    /// Continuous-target symbolic regression.
    #[default]
    Regression,
    /// Binary `{0, 1}` classification using sigmoid-scaled raw scores.
    BinaryClassification,
}

impl TaskKind {
    /// Returns `true` when this task is continuous regression.
    #[must_use]
    pub const fn is_regression(self) -> bool {
        matches!(self, Self::Regression)
    }

    /// Returns `true` when this task is binary classification.
    #[must_use]
    pub const fn is_classification(self) -> bool {
        matches!(self, Self::BinaryClassification)
    }

    /// Returns the default train/test split strategy for this task.
    #[must_use]
    pub const fn default_split_strategy(self) -> SplitStrategy {
        match self {
            Self::Regression => SplitStrategy::Random,
            Self::BinaryClassification => SplitStrategy::Stratified,
        }
    }
}

string_enum!(
    TaskKind,
    /// Returns the canonical lowercase `snake_case` task identifier.
    to_str = as_str,
    err = ("unknown task", "regression or binary_classification"),
    variants = {
        Regression => "regression",
        BinaryClassification => "binary_classification",
    }
);

/// Evolutionary algorithm family executed by a run configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MethodKind {
    /// Semantic Learning algorithm based on Inflate and deflate Mutation (`SLIM-GSGP`).
    #[default]
    Slim,
    /// Standard Geometric Semantic Genetic Programming (`GSGP`).
    Gsgp,
    /// Standard tree-based Genetic Programming (`GP`).
    Gp,
}

string_enum!(
    MethodKind,
    /// Returns the canonical lowercase `snake_case` identifier (`"slim"`, `"gsgp"`, or `"gp"`).
    to_str = as_str,
    err = ("unknown method", "slim, gsgp, or gp"),
    variants = {
        Slim => "slim",
        Gsgp => "gsgp",
        Gp => "gp",
    }
);

/// Fitness objective applied during evolutionary search for regression or binary classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveKind {
    /// Root mean squared error (regression, minimized).
    Rmse,
    /// Mean squared error (regression, minimized).
    Mse,
    /// Mean absolute error (regression, minimized).
    Mae,
    /// Mean absolute error after round-half-to-even integer rounding (regression, minimized).
    MaeInt,
    /// Coefficient of determination `R^2` (regression, maximized).
    R2,
    /// Class-balanced sigmoid RMSE (`sqrt(0.5 * (MSE_1 + MSE_0))`, binary classification, minimized).
    BalancedSigmoidRmse,
    /// Ordinary sigmoid RMSE (`sqrt(mean((S_sigma(P(x)) - y)^2))`, binary classification, minimized).
    SigmoidRmse,
    /// Binary cross-entropy / log-loss (`mean(softplus((1 - 2 * y) * sigma * P(x)))`, binary classification, minimized).
    LogLoss,
    /// Class-balanced binary cross-entropy / log-loss (`0.5 * (BCE_1 + BCE_0)`, binary classification, minimized).
    BalancedLogLoss,
}

impl ObjectiveKind {
    /// Returns `true` for binary classification objectives (`balanced_sigmoid_rmse`,
    /// `sigmoid_rmse`, `log_loss`, `balanced_log_loss`).
    #[must_use]
    pub const fn is_classification(self) -> bool {
        matches!(
            self,
            Self::BalancedSigmoidRmse | Self::SigmoidRmse | Self::LogLoss | Self::BalancedLogLoss
        )
    }

    /// Returns `true` for continuous regression objectives (`rmse`, `mse`, `mae`, `mae_int`, `r2`).
    #[must_use]
    pub const fn is_regression(self) -> bool {
        !self.is_classification()
    }

    /// Returns whether this objective is minimized (`true`) or maximized (`false`, for `r2`).
    #[must_use]
    pub const fn default_minimization(self) -> bool {
        !matches!(self, Self::R2)
    }

    /// Converts this objective and optional logistic slope `sigma` into a validated [`FitnessMetric`].
    ///
    /// Regression objectives require `sigma == None`; sigmoid classification objectives require
    /// `sigma == Some(s)` with finite `s > 0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `sigma` is supplied for a regression objective,
    /// omitted for a classification objective, or non-finite / non-positive.
    pub fn to_fitness_metric(self, sigma: Option<f64>) -> Result<FitnessMetric> {
        let builtin = match self {
            Self::Rmse => FitnessKind::Rmse,
            Self::Mse => FitnessKind::Mse,
            Self::Mae => FitnessKind::Mae,
            Self::MaeInt => FitnessKind::MaeInt,
            Self::R2 => FitnessKind::R2,
            Self::BalancedSigmoidRmse => {
                return FitnessMetric::balanced_sigmoid_rmse(require_classification_sigma(
                    self, sigma,
                )?);
            }
            Self::SigmoidRmse => {
                return FitnessMetric::sigmoid_rmse(require_classification_sigma(self, sigma)?);
            }
            Self::LogLoss => {
                return FitnessMetric::log_loss(require_classification_sigma(self, sigma)?);
            }
            Self::BalancedLogLoss => {
                return FitnessMetric::balanced_log_loss(require_classification_sigma(
                    self, sigma,
                )?);
            }
        };
        reject_regression_sigma(self, sigma)?;
        Ok(FitnessMetric::Builtin(builtin))
    }
}

fn reject_regression_sigma(obj: ObjectiveKind, sigma: Option<f64>) -> Result<()> {
    if sigma.is_some() {
        return Err(SlimError::InvalidConfig(format!(
            "sigma must be None for regression objective '{}'",
            obj.as_str()
        )));
    }
    Ok(())
}

fn require_classification_sigma(obj: ObjectiveKind, sigma: Option<f64>) -> Result<f64> {
    let s = sigma.ok_or_else(|| {
        SlimError::InvalidConfig(format!(
            "sigma is required for classification objective '{}'",
            obj.as_str()
        ))
    })?;
    validate_positive_sigma(s)
}

string_enum!(
    ObjectiveKind,
    /// Returns the canonical lowercase `snake_case` objective identifier.
    to_str = as_str,
    err = (
        "unknown objective",
        "rmse, mse, mae, mae_int, r2, balanced_sigmoid_rmse, sigmoid_rmse, log_loss, or balanced_log_loss"
    ),
    variants = {
        Rmse => "rmse",
        Mse => "mse",
        Mae => "mae",
        MaeInt => "mae_int",
        R2 => "r2",
        BalancedSigmoidRmse => "balanced_sigmoid_rmse",
        SigmoidRmse => "sigmoid_rmse",
        LogLoss => "log_loss",
        BalancedLogLoss => "balanced_log_loss",
    }
);

/// Strategy used to partition rows into training and test splits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitStrategy {
    /// Uniform random train/test split (default for regression).
    Random,
    /// Class-stratified train/test split (default for binary classification).
    Stratified,
}

string_enum!(
    SplitStrategy,
    /// Returns the canonical lowercase `snake_case` split strategy identifier.
    to_str = as_str,
    err = ("unknown split_strategy", "random or stratified"),
    variants = {
        Random => "random",
        Stratified => "stratified",
    }
);

/// Training-partition class-imbalance preprocessing treatment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImbalanceTreatment {
    /// No resampling applied to the training partition.
    #[default]
    None,
    /// Synthetic Minority Over-sampling Technique (SMOTE) applied on the training partition only.
    Smote,
}

string_enum!(
    ImbalanceTreatment,
    /// Returns the canonical lowercase `snake_case` treatment identifier (`"none"` or `"smote"`).
    to_str = as_str,
    err = ("unknown imbalance_treatment", "none or smote"),
    variants = {
        None => "none",
        Smote => "smote",
    }
);

/// Parallel execution model for campaign worker pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// Run isolated OS child processes per worker (supports hard per-run timeouts).
    #[default]
    Multiprocess,
    /// Run worker threads inside a single process.
    Threads,
}

string_enum!(
    ExecutionMode,
    /// Returns the canonical lowercase `snake_case` execution mode (`"multiprocess"` or `"threads"`).
    to_str = as_str,
    err = ("unknown execution mode", "multiprocess or threads"),
    variants = {
        Multiprocess => "multiprocess",
        Threads => "threads",
    }
);

/// Preset artifact verbosity level governing which files are persisted per run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputProfile {
    /// Summary CSV and manifest only (lightest disk footprint).
    Minimal,
    /// Per-run `result.json`, `predictions.csv` and `per_gen.csv` plus campaign summary CSV (default).
    #[default]
    Standard,
    /// Full audit trail: `result.json`, `predictions.csv`, `per_gen.csv`, `model.json`, and reload validation.
    Full,
}

string_enum!(
    OutputProfile,
    /// Returns the canonical lowercase `snake_case` profile identifier.
    to_str = as_str,
    err = ("unknown output profile", "minimal, standard, or full"),
    variants = {
        Minimal => "minimal",
        Standard => "standard",
        Full => "full",
    }
);

/// Declarative selector for the geometric semantic mutation operator used by Standard GSGP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GsgpMutatorKind {
    /// Additive two-tree sigmoid mutation (`t + ms * (sigmoid(r1) - sigmoid(r2))`).
    #[default]
    StandardTwoTrees,
    /// Multiplicative two-tree sigmoid mutation (`t * (1 + ms * (sigmoid(r1) - sigmoid(r2)))`).
    ProductTwoTrees,
    /// Additive one-tree absolute-normalized mutation (`t + ms * (1 - 2 / (1 + |r1|))`).
    StandardOneTree,
    /// Multiplicative one-tree absolute-normalized mutation (`t * (1 + ms * (1 - 2 / (1 + |r1|)))`).
    ProductOneTree,
}

impl GsgpMutatorKind {
    /// Converts this declarative selector into the runtime [`GsgpMutator`] enum.
    #[must_use]
    pub const fn to_gsgp_mutator(self) -> GsgpMutator {
        match self {
            Self::StandardTwoTrees => GsgpMutator::StandardTwoTrees,
            Self::ProductTwoTrees => GsgpMutator::ProductTwoTrees,
            Self::StandardOneTree => GsgpMutator::StandardOneTree,
            Self::ProductOneTree => GsgpMutator::ProductOneTree,
        }
    }
}

impl From<GsgpMutatorKind> for GsgpMutator {
    fn from(kind: GsgpMutatorKind) -> Self {
        kind.to_gsgp_mutator()
    }
}

impl From<GsgpMutator> for GsgpMutatorKind {
    fn from(mutator: GsgpMutator) -> Self {
        match mutator {
            GsgpMutator::StandardTwoTrees => Self::StandardTwoTrees,
            GsgpMutator::ProductTwoTrees => Self::ProductTwoTrees,
            GsgpMutator::StandardOneTree => Self::StandardOneTree,
            GsgpMutator::ProductOneTree => Self::ProductOneTree,
        }
    }
}

string_enum!(
    GsgpMutatorKind,
    /// Returns the canonical lowercase `snake_case` mutator identifier.
    to_str = as_str,
    err = (
        "unknown gsgp mutator",
        "standard_two_trees, product_two_trees, standard_one_tree, or product_one_tree"
    ),
    variants = {
        StandardTwoTrees => "standard_two_trees",
        ProductTwoTrees => "product_two_trees",
        StandardOneTree => "standard_one_tree",
        ProductOneTree => "product_one_tree",
    }
);

/// Probability thresholding strategy used for binary classification predictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThresholdStrategy {
    /// Fixed `0.5` probability threshold (equivalent to `score > 0.0`, default).
    #[default]
    FixedZeroFive,
    /// Fit Youden's $J$-maximizing threshold on validation or un-SMOTEd training scores.
    Youden,
}

string_enum!(
    ThresholdStrategy,
    /// Returns the canonical lowercase `snake_case` threshold strategy identifier.
    to_str = as_str,
    err = ("unknown threshold_strategy", "fixed_zero_five or youden"),
    variants = {
        FixedZeroFive => "fixed_zero_five",
        Youden => "youden",
    }
);

// ---------------------------------------------------------------------------
// 2. Serde Adapters & Shared Validation / Default Helpers
// ---------------------------------------------------------------------------

fn parse_slim_version_str(s: &str) -> std::result::Result<SlimVersion, String> {
    if let Ok(v) = SlimVersion::from_name(s) {
        return Ok(v);
    }
    match s {
        "PlusSig2" => Ok(SlimVersion::PlusSig2),
        "MulSig2" => Ok(SlimVersion::MulSig2),
        "PlusSig1" => Ok(SlimVersion::PlusSig1),
        "MulSig1" => Ok(SlimVersion::MulSig1),
        "PlusAbs" => Ok(SlimVersion::PlusAbs),
        "MulAbs" => Ok(SlimVersion::MulAbs),
        _ => Err(format!(
            "invalid SLIM version '{s}'; expected SLIM+SIG2, SLIM*SIG2, SLIM+SIG1, SLIM*SIG1, SLIM+ABS, or SLIM*ABS"
        )),
    }
}

fn serialize_slim_version<S: Serializer>(
    value: &SlimVersion,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_str(value.as_str())
}

fn deserialize_slim_version<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<SlimVersion, D::Error> {
    parse_slim_version_str(&String::deserialize(deserializer)?).map_err(de::Error::custom)
}

pub(super) fn serialize_slim_versions<S: Serializer>(
    values: &[SlimVersion],
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.collect_seq(values.iter().map(|v| v.as_str()))
}

pub(super) fn deserialize_slim_versions<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Vec<SlimVersion>, D::Error> {
    Vec::<String>::deserialize(deserializer)?
        .into_iter()
        .map(|s| parse_slim_version_str(&s).map_err(de::Error::custom))
        .collect()
}

pub(super) mod opt_slim_version_serde {
    use super::{de, parse_slim_version_str, Deserialize, Deserializer, Serializer, SlimVersion};

    pub(crate) fn serialize<S: Serializer>(
        value: &Option<SlimVersion>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match value {
            Some(v) => serializer.serialize_str(v.as_str()),
            None => serializer.serialize_none(),
        }
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Option<SlimVersion>, D::Error> {
        Option::<String>::deserialize(deserializer)?
            .map(|s| parse_slim_version_str(&s).map_err(de::Error::custom))
            .transpose()
    }
}

pub(super) fn serialize_function_ops<S: Serializer>(
    values: &[FunctionOp],
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.collect_seq(values.iter().map(|op| op.name()))
}

pub(super) fn deserialize_function_ops<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Vec<FunctionOp>, D::Error> {
    Vec::<String>::deserialize(deserializer)?
        .into_iter()
        .map(|s| FunctionOp::from_name(&s).map_err(de::Error::custom))
        .collect()
}

pub(super) fn serialize_initializer<S: Serializer>(
    value: &InitializerKind,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_str(value.name())
}

pub(super) fn deserialize_initializer<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<InitializerKind, D::Error> {
    InitializerKind::from_name(&String::deserialize(deserializer)?).map_err(de::Error::custom)
}

pub(super) fn strip_utf8_bom(s: &str) -> &str {
    s.strip_prefix('\u{feff}').unwrap_or(s)
}

pub(super) fn normalize_finite_f64(field: &str, value: f64) -> Result<f64> {
    if !value.is_finite() {
        return Err(SlimError::InvalidConfig(format!(
            "{field} must be finite, got {value}"
        )));
    }
    Ok(normalize_neg_zero(value))
}

pub(super) fn normalize_opt_f64(field: &str, value: Option<f64>) -> Result<Option<f64>> {
    value.map(|v| normalize_finite_f64(field, v)).transpose()
}

pub(super) fn validate_non_negative_f64(field: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(SlimError::InvalidConfig(format!(
            "{field} must be finite and >= 0.0, got {value}"
        )));
    }
    Ok(())
}

pub(super) fn validate_positive_sigma(sigma: f64) -> Result<f64> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(SlimError::InvalidConfig(format!(
            "sigma must be finite and strictly positive (> 0.0), got {sigma}"
        )));
    }
    Ok(sigma)
}

fn validate_test_fraction(test_fraction: f64) -> Result<()> {
    if !test_fraction.is_finite() || test_fraction <= 0.0 || test_fraction >= 1.0 {
        return Err(SlimError::InvalidConfig(format!(
            "test_fraction must be finite and strictly between 0.0 and 1.0, got {test_fraction}"
        )));
    }
    Ok(())
}

pub(super) fn validate_schema_version(kind: &str, version: u32) -> Result<()> {
    if version != RUN_CONFIG_SCHEMA_VERSION {
        return Err(SlimError::InvalidConfig(format!(
            "unsupported {kind} schema_version {version}; expected {RUN_CONFIG_SCHEMA_VERSION}"
        )));
    }
    Ok(())
}

pub(super) fn validate_trimmed_non_empty(field: &str, value: &str) -> Result<()> {
    if value.is_empty() || value.trim() != value {
        return Err(SlimError::InvalidConfig(format!(
            "{field} must be non-empty without leading or trailing whitespace"
        )));
    }
    Ok(())
}

pub(super) fn validate_dataset_name(dataset: &str) -> Result<()> {
    match unsafe_filename_reason(dataset) {
        Some(reason) => Err(SlimError::InvalidConfig(format!(
            "dataset name '{dataset}' {reason}"
        ))),
        None => Ok(()),
    }
}

pub(super) fn validate_init_depth(init_depth: usize) -> Result<()> {
    if !(2..=MAX_INIT_DEPTH).contains(&init_depth) {
        return Err(SlimError::InvalidConfig(format!(
            "init_depth must be between 2 and {MAX_INIT_DEPTH}, got {init_depth}"
        )));
    }
    Ok(())
}

pub(super) fn validate_slim_depth_bounds(
    init_depth: usize,
    max_depth: Option<usize>,
    allow_shallow_max_depth: bool,
) -> Result<()> {
    if let Some(d) = max_depth {
        if allow_shallow_max_depth {
            if d < init_depth {
                return Err(SlimError::InvalidConfig(format!(
                    "max_depth ({d}) must be at least init_depth ({init_depth})"
                )));
            }
        } else {
            let min_allowed = init_depth.saturating_add(SLIM_STRICT_DEPTH_OFFSET);
            if d < min_allowed {
                return Err(SlimError::InvalidConfig(format!(
                    "max_depth ({d}) must be at least init_depth + {SLIM_STRICT_DEPTH_OFFSET} ({min_allowed}) when allow_shallow_max_depth is false"
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn effective_init_depth(
    init_depth: usize,
    max_depth: Option<usize>,
    clamp_init_depth_to_max: bool,
) -> usize {
    if clamp_init_depth_to_max {
        match max_depth {
            Some(d) => init_depth.min(d),
            None => init_depth,
        }
    } else {
        init_depth
    }
}

pub(super) fn validate_non_empty_path(field: &str, path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        return Err(SlimError::InvalidConfig(format!(
            "{field} must not be empty"
        )));
    }
    Ok(())
}

pub(super) fn validate_opt_path(field: &str, path: Option<&Path>) -> Result<()> {
    if let Some(p) = path {
        validate_non_empty_path(field, p)?;
    }
    Ok(())
}

pub(super) fn validate_task_objective(task: TaskKind, objective: ObjectiveKind) -> Result<()> {
    match task {
        TaskKind::Regression if !objective.is_regression() => Err(SlimError::InvalidConfig(
            format!("objective '{objective}' is incompatible with task 'regression'"),
        )),
        TaskKind::BinaryClassification if !objective.is_classification() => {
            Err(SlimError::InvalidConfig(format!(
                "objective '{objective}' is incompatible with task 'binary_classification'"
            )))
        }
        _ => Ok(()),
    }
}

pub(super) fn validate_task_split_strategy(
    task: TaskKind,
    split_strategy: Option<SplitStrategy>,
) -> Result<()> {
    if task == TaskKind::Regression && split_strategy == Some(SplitStrategy::Stratified) {
        return Err(SlimError::InvalidConfig(
            "split_strategy 'stratified' is only valid for binary_classification tasks".into(),
        ));
    }
    Ok(())
}

pub(super) struct CommonEvolutionParams<'a> {
    pub(super) pop_size: usize,
    pub(super) n_iter: usize,
    pub(super) elitism: bool,
    pub(super) n_elites: usize,
    pub(super) tournament_size: usize,
    pub(super) test_fraction: f64,
    pub(super) prob_const: f64,
    pub(super) tree_functions: &'a [FunctionOp],
    pub(super) tree_constants: &'a [f64],
}

pub(super) fn validate_common_evolution_params(p: &CommonEvolutionParams<'_>) -> Result<()> {
    validate_test_fraction(p.test_fraction)?;
    if p.pop_size == 0 {
        return Err(SlimError::InvalidConfig(
            "pop_size must be at least 1".into(),
        ));
    }
    if p.pop_size > MAX_POP_SIZE {
        return Err(SlimError::InvalidConfig(format!(
            "pop_size must be at most {MAX_POP_SIZE}, got {}",
            p.pop_size
        )));
    }
    if p.n_iter == 0 {
        return Err(SlimError::InvalidConfig("n_iter must be at least 1".into()));
    }
    if p.elitism {
        if p.n_elites == 0 {
            return Err(SlimError::InvalidConfig(
                "n_elites must be at least 1 when elitism is enabled".into(),
            ));
        }
        if p.n_elites >= p.pop_size {
            return Err(SlimError::InvalidConfig(format!(
                "n_elites ({}) must be smaller than pop_size ({})",
                p.n_elites, p.pop_size
            )));
        }
    }
    if !(2..=MAX_TOURNAMENT_SIZE).contains(&p.tournament_size) {
        return Err(SlimError::InvalidConfig(format!(
            "tournament_size must be between 2 and {MAX_TOURNAMENT_SIZE}, got {}",
            p.tournament_size
        )));
    }
    validate_probability("prob_const", p.prob_const)?;
    if p.tree_functions.is_empty() {
        return Err(SlimError::InvalidConfig(
            "tree_functions must be non-empty".into(),
        ));
    }
    if p.tree_constants.is_empty() {
        return Err(SlimError::InvalidConfig(
            "tree_constants must be non-empty".into(),
        ));
    }
    if !p.tree_constants.iter().all(|c| c.is_finite()) {
        return Err(SlimError::InvalidConfig(
            "tree_constants must contain only finite numbers".into(),
        ));
    }
    Ok(())
}

// Serde default helper functions.
macro_rules! const_defaults {
    ($($vis:vis $name:ident : $ty:ty = $val:expr;)*) => {
        $(
            $vis const fn $name() -> $ty {
                $val
            }
        )*
    };
}

const_defaults! {
    pub(super) default_schema_version: u32 = RUN_CONFIG_SCHEMA_VERSION;
    default_slim_version: SlimVersion = SlimVersion::PlusSig2;
    pub(super) default_slim_max_depth: Option<usize> = Some(15);
    pub(super) default_slim_p_inflate: f64 = 0.2;
    pub(super) default_ms_upper: f64 = 1.0;
    pub(super) default_gp_max_depth: usize = 17;
    pub(super) default_gp_p_xo: f64 = 0.8;
    pub(super) default_true: bool = true;
    default_smote_k: usize = 5;
    pub(super) default_test_fraction: f64 = 0.3;
    pub(super) default_split_seed: u64 = 42;
    pub(super) default_pop_size: usize = 100;
    pub(super) default_n_iter: usize = 1000;
    pub(super) default_n_elites: usize = 1;
    pub(super) default_tournament_size: usize = 2;
    pub(super) default_init_depth: usize = 6;
    pub(super) default_prob_const: f64 = 0.2;
    pub(super) default_initializer: InitializerKind = InitializerKind::Rhh;
    pub(super) default_n_jobs: usize = 1;
    default_workers: usize = 4;
}

// ---------------------------------------------------------------------------
// 3. Tagged AlgorithmConfig, PreprocessingConfig, OutputConfig & ExecutionConfig
// ---------------------------------------------------------------------------

/// Internally tagged algorithm-specific hyperparameters (`"type": "slim" | "gsgp" | "gp"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum AlgorithmConfig {
    /// SLIM-GSGP algorithm hyperparameters (defaults match [`SlimConfig::default`](crate::algorithms::slim::SlimConfig::default)).
    Slim {
        /// SLIM-GSGP variant (default: [`SlimVersion::PlusSig2`]).
        #[serde(
            default = "default_slim_version",
            serialize_with = "serialize_slim_version",
            deserialize_with = "deserialize_slim_version"
        )]
        version: SlimVersion,
        /// Optional maximum evolved individual depth (`None` for unbounded, default: `Some(15)`).
        #[serde(default = "default_slim_max_depth")]
        max_depth: Option<usize>,
        /// Allow `max_depth >= init_depth` instead of requiring `init_depth + 6` (default: `false`).
        #[serde(default)]
        allow_shallow_max_depth: bool,
        /// Inflation mutation probability in `[0.0, 1.0]` (default: `0.2`).
        #[serde(default = "default_slim_p_inflate")]
        p_inflate: f64,
        /// Inclusive lower bound for mutation step sampling (default: `0.0`).
        #[serde(default)]
        ms_lower: f64,
        /// Upper bound for mutation step sampling (default: `1.0`).
        #[serde(default = "default_ms_upper")]
        ms_upper: f64,
        /// Copy parent unchanged when deflate/inflate cannot proceed (default: `true`).
        #[serde(default = "default_true")]
        copy_parent: bool,
        /// Retain reconstructable block trees for prediction and reload checks (default: `true`).
        #[serde(default = "default_true")]
        reconstruct: bool,
    },
    /// Standard GSGP algorithm hyperparameters.
    Gsgp {
        /// Inclusive lower bound for mutation step sampling (default: `0.0`).
        #[serde(default)]
        ms_lower: f64,
        /// Upper bound for mutation step sampling (default: `1.0`).
        #[serde(default = "default_ms_upper")]
        ms_upper: f64,
        /// Geometric semantic crossover probability in `[0.0, 1.0]` (default: `0.0`).
        #[serde(default)]
        p_xo: f64,
        /// Geometric semantic mutation operator (default: [`GsgpMutatorKind::StandardTwoTrees`]).
        #[serde(default)]
        mutator: GsgpMutatorKind,
        /// Retain reconstructable expression DAG for prediction and reload checks (default: `true`).
        #[serde(default = "default_true")]
        reconstruct: bool,
        /// Clamp intermediate GSGP semantic vectors to `[CLAMP_MIN, CLAMP_MAX]` (default: `true`).
        #[serde(default = "default_true")]
        clamp_semantics: bool,
    },
    /// Standard tree-based GP algorithm hyperparameters.
    Gp {
        /// Maximum evolved expression tree depth (default: `17`).
        #[serde(default = "default_gp_max_depth")]
        max_depth: usize,
        /// Subtree crossover probability in `[0.0, 1.0]` (default: `0.8`).
        #[serde(default = "default_gp_p_xo")]
        p_xo: f64,
        /// Linear parsimony pressure coefficient (`>= 0.0`, default: `0.0`).
        #[serde(default)]
        parsimony_coefficient: f64,
        /// Break tournament ties within `1e-12` by smaller node count (default: `false`).
        #[serde(default)]
        lexicographic_parsimony: bool,
    },
}

impl AlgorithmConfig {
    /// Returns a [`AlgorithmConfig::Slim`] populated with [`SlimConfig::default`](crate::algorithms::slim::SlimConfig::default) values.
    #[must_use]
    pub const fn slim_default() -> Self {
        Self::Slim {
            version: default_slim_version(),
            max_depth: default_slim_max_depth(),
            allow_shallow_max_depth: false,
            p_inflate: default_slim_p_inflate(),
            ms_lower: 0.0,
            ms_upper: default_ms_upper(),
            copy_parent: true,
            reconstruct: true,
        }
    }

    /// Returns a [`AlgorithmConfig::Gsgp`] populated with general default values.
    #[must_use]
    pub const fn gsgp_default() -> Self {
        Self::Gsgp {
            ms_lower: 0.0,
            ms_upper: default_ms_upper(),
            p_xo: 0.0,
            mutator: GsgpMutatorKind::StandardTwoTrees,
            reconstruct: true,
            clamp_semantics: true,
        }
    }

    /// Returns a [`AlgorithmConfig::Gp`] populated with general default values.
    #[must_use]
    pub const fn gp_default() -> Self {
        Self::Gp {
            max_depth: default_gp_max_depth(),
            p_xo: default_gp_p_xo(),
            parsimony_coefficient: 0.0,
            lexicographic_parsimony: false,
        }
    }

    /// Returns the algorithm family corresponding to this configuration.
    #[must_use]
    pub const fn method(&self) -> MethodKind {
        match self {
            Self::Slim { .. } => MethodKind::Slim,
            Self::Gsgp { .. } => MethodKind::Gsgp,
            Self::Gp { .. } => MethodKind::Gp,
        }
    }

    /// Returns whether structural model reconstruction is enabled (always `true` for GP).
    #[must_use]
    pub const fn reconstruct(&self) -> bool {
        match self {
            Self::Slim { reconstruct, .. } | Self::Gsgp { reconstruct, .. } => *reconstruct,
            Self::Gp { .. } => true,
        }
    }
}

/// Zero-leakage training-partition preprocessing options.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreprocessingConfig {
    /// Standardize features using training-only mean and population std (default: `false`).
    #[serde(default)]
    pub scale_features: bool,
    /// Standardize regression targets using training-only mean and population std, and
    /// inverse-transform predictions back to original target units for reporting (regression only,
    /// default: `false`). Early-stopping `min_delta` and `target_fitness` stay in original units.
    #[serde(default)]
    pub scale_targets: bool,
    /// Re-encode binary labels so the minority class is `1.0` (classification only, default: `false`).
    #[serde(default)]
    pub encode_minority_as_one: bool,
    /// Training-only class-imbalance treatment (classification only, default: [`ImbalanceTreatment::None`]).
    #[serde(default)]
    pub imbalance_treatment: ImbalanceTreatment,
    /// Number of nearest minority neighbors used by SMOTE (`>= 1`, default: `5`).
    #[serde(default = "default_smote_k")]
    pub smote_k_neighbors: usize,
    /// Binary classification probability thresholding strategy (classification only, default: [`ThresholdStrategy::FixedZeroFive`]).
    #[serde(default)]
    pub threshold_strategy: ThresholdStrategy,
}

impl Default for PreprocessingConfig {
    fn default() -> Self {
        Self {
            scale_features: false,
            scale_targets: false,
            encode_minority_as_one: false,
            imbalance_treatment: ImbalanceTreatment::None,
            smote_k_neighbors: default_smote_k(),
            threshold_strategy: ThresholdStrategy::FixedZeroFive,
        }
    }
}

impl PreprocessingConfig {
    /// Returns standard zero-leakage preprocessing defaults for binary classification
    /// (`scale_features = true`, `encode_minority_as_one = true`, `imbalance_treatment = None`).
    #[must_use]
    pub const fn classification_default() -> Self {
        Self {
            scale_features: true,
            scale_targets: false,
            encode_minority_as_one: true,
            imbalance_treatment: ImbalanceTreatment::None,
            smote_k_neighbors: default_smote_k(),
            threshold_strategy: ThresholdStrategy::FixedZeroFive,
        }
    }

    /// Validates preprocessing options against `task`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `smote_k_neighbors == 0`, if `scale_targets` is
    /// enabled on a binary classification task, or if `encode_minority_as_one`,
    /// `imbalance_treatment == Smote`, or `threshold_strategy == Youden` is enabled on a
    /// regression task.
    pub fn validate(&self, task: TaskKind) -> Result<()> {
        if self.smote_k_neighbors == 0 {
            return Err(SlimError::InvalidConfig(
                "preprocessing.smote_k_neighbors must be at least 1".into(),
            ));
        }
        if task == TaskKind::Regression {
            if self.encode_minority_as_one {
                return Err(SlimError::InvalidConfig(
                    "preprocessing.encode_minority_as_one is only valid for binary_classification tasks".into(),
                ));
            }
            if self.imbalance_treatment == ImbalanceTreatment::Smote {
                return Err(SlimError::InvalidConfig(
                    "preprocessing.imbalance_treatment 'smote' is only valid for binary_classification tasks".into(),
                ));
            }
            if self.threshold_strategy == ThresholdStrategy::Youden {
                return Err(SlimError::InvalidConfig(
                    "preprocessing.threshold_strategy 'youden' is only valid for binary_classification tasks".into(),
                ));
            }
        } else if self.scale_targets {
            return Err(SlimError::InvalidConfig(
                "preprocessing.scale_targets is only valid for regression tasks".into(),
            ));
        }
        Ok(())
    }
}

/// Configurable artifact persistence policy with profile presets and per-artifact overrides.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputConfig {
    /// Base verbosity profile (`minimal`, `standard`, or `full`; default: `standard`).
    #[serde(default)]
    pub profile: OutputProfile,
    /// Override whether per-run `result.json` is written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save_result_json: Option<bool>,
    /// Override whether per-run `predictions.csv` is written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save_predictions: Option<bool>,
    /// Override generation history in `per_gen.csv`. Standard and full enable it by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save_per_gen: Option<bool>,
    /// Record generation 0, every `k`-th generation and the final generation (`k >= 1`, default `1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_gen_stride: Option<usize>,
    /// Decimal digits for `per_gen.csv` floating-point columns (`1..=17`, default: `Some(6)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_gen_precision: Option<usize>,
    /// Optional decimal digits for `predictions.csv` (`1..=17`, default: `None` for exact `f64`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predictions_precision: Option<usize>,
    /// Override whether the evolved model is serialized to `model.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save_model: Option<bool>,
    /// Override whether `model.json` is reloaded to verify exact prediction parity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validate_reloaded_model: Option<bool>,
    /// Override whether compact (non-indented) JSON is used for large artifacts (default: `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_json: Option<bool>,
    /// Allocate `<dataset>/<method>/[<variant>/]run_001_<split_seed>` folders under the output root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numbered_runs: Option<bool>,
    /// Override whether run directories are sharded as `runs/{dataset}/{run_id}/` (default: `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_by_dataset: Option<bool>,
    /// Override whether campaigns write a flat 1-row-per-run `results.csv` (default: `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_summary_csv: Option<bool>,
}

/// Fully resolved artifact persistence settings produced by [`OutputConfig::resolved`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedOutputConfig {
    /// Active base output profile.
    pub profile: OutputProfile,
    /// Whether per-run `result.json` is written.
    pub save_result_json: bool,
    /// Whether per-run `predictions.csv` is written.
    pub save_predictions: bool,
    /// Whether per-generation `per_gen.csv` is written.
    pub save_per_gen: bool,
    /// Generation logging stride (`>= 1`).
    pub per_gen_stride: usize,
    /// Optional decimal precision for `per_gen.csv` (`1..=17`, default: `Some(6)`).
    pub per_gen_precision: Option<usize>,
    /// Optional decimal precision for `predictions.csv` (`1..=17`, `None` = exact `f64`).
    pub predictions_precision: Option<usize>,
    /// Whether `model.json` is written.
    pub save_model: bool,
    /// Effective reload parity validation flag (automatically `false` when `save_model` is `false`).
    pub validate_reloaded_model: bool,
    /// Whether compact JSON is used for `model.json` and large artifacts.
    pub compact_json: bool,
    /// Whether runs are stored under `runs/{dataset}/{run_id}/`.
    pub shard_by_dataset: bool,
    /// Whether campaigns write a flat 1-row-per-run `results.csv`.
    pub write_summary_csv: bool,
}

impl OutputConfig {
    /// Constructs an [`OutputConfig`] using `profile` with no per-field overrides.
    #[must_use]
    pub fn with_profile(profile: OutputProfile) -> Self {
        Self {
            profile,
            ..Self::default()
        }
    }

    /// Validates all overrides and resolves concrete artifact settings for [`Self::profile`].
    ///
    /// When `save_model` resolves to `false`, `validate_reloaded_model` resolves to `false`
    /// automatically so disabling model saving on the `full` profile requires no second flag.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `per_gen_stride == 0` or if either precision
    /// override is outside `1..=17`.
    pub fn resolved(&self) -> Result<ResolvedOutputConfig> {
        let per_gen_stride = self.per_gen_stride.unwrap_or(1);
        if per_gen_stride == 0 {
            return Err(SlimError::InvalidConfig(
                "output.per_gen_stride must be at least 1".into(),
            ));
        }
        for (field, prec) in [
            ("output.per_gen_precision", self.per_gen_precision),
            ("output.predictions_precision", self.predictions_precision),
        ] {
            if let Some(p) = prec {
                if !(1..=17).contains(&p) {
                    return Err(SlimError::InvalidConfig(format!(
                        "{field} must be between 1 and 17, got {p}"
                    )));
                }
            }
        }

        let (base_result, base_preds, base_per_gen, base_model, base_reload) = match self.profile {
            OutputProfile::Minimal => (false, false, false, false, false),
            OutputProfile::Standard => (true, true, true, false, false),
            OutputProfile::Full => (true, true, true, true, true),
        };

        let save_model = self.save_model.unwrap_or(base_model);
        let validate_reloaded_model =
            save_model && self.validate_reloaded_model.unwrap_or(base_reload);

        Ok(ResolvedOutputConfig {
            profile: self.profile,
            save_result_json: self.save_result_json.unwrap_or(base_result),
            save_predictions: self.save_predictions.unwrap_or(base_preds),
            save_per_gen: self.save_per_gen.unwrap_or(base_per_gen),
            per_gen_stride,
            per_gen_precision: Some(self.per_gen_precision.unwrap_or(6)),
            predictions_precision: self.predictions_precision,
            save_model,
            validate_reloaded_model,
            compact_json: self.compact_json.unwrap_or(true),
            shard_by_dataset: self.shard_by_dataset.unwrap_or(true),
            write_summary_csv: self.write_summary_csv.unwrap_or(true),
        })
    }

    /// Validates all output overrides.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if any stride or precision override is invalid.
    pub fn validate(&self) -> Result<()> {
        let _ = self.resolved()?;
        Ok(())
    }
}

/// Worker-pool execution controls for running a [`CampaignConfig`](crate::run_config::CampaignConfig).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionConfig {
    /// Parallel worker execution strategy (default: [`ExecutionMode::Multiprocess`]).
    #[serde(default)]
    pub mode: ExecutionMode,
    /// Number of concurrent workers (`>= 1`, default: `4`).
    #[serde(default = "default_workers")]
    pub workers: usize,
    /// Optional hard timeout in seconds per worker run (multiprocess only; if `Some(t)`, `t >= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_timeout_secs: Option<u64>,
    /// Whether completed runs found on disk are skipped on resume (default: `true`).
    #[serde(default = "default_true")]
    pub resume: bool,
    /// Maximum automatic retry attempts after a failed run (default: `0`).
    #[serde(default)]
    pub max_retries: usize,
    /// Forces each worker run to execute single-threaded (`n_jobs = 1`, default: `true`).
    #[serde(default = "default_true")]
    pub enforce_single_thread_workers: bool,
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self {
            mode: ExecutionMode::Multiprocess,
            workers: default_workers(),
            worker_timeout_secs: None,
            resume: true,
            max_retries: 0,
            enforce_single_thread_workers: true,
        }
    }
}

impl ExecutionConfig {
    /// Validates worker count, execution mode, and timeout bounds.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `workers == 0`, if `worker_timeout_secs == Some(0)`,
    /// or if `worker_timeout_secs` is set while `mode == ExecutionMode::Threads`.
    pub fn validate(&self) -> Result<()> {
        if self.workers == 0 {
            return Err(SlimError::InvalidConfig(
                "execution.workers must be at least 1".into(),
            ));
        }
        if self.mode == ExecutionMode::Threads && self.worker_timeout_secs.is_some() {
            return Err(SlimError::InvalidConfig(
                "worker_timeout_secs is only supported in multiprocess execution mode; use ExecutionMode::Multiprocess or set worker_timeout_secs to None".into(),
            ));
        }
        if matches!(self.worker_timeout_secs, Some(0)) {
            return Err(SlimError::InvalidConfig(
                "execution.worker_timeout_secs must be at least 1 when set".into(),
            ));
        }
        Ok(())
    }
}
