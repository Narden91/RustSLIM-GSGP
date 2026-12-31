//! Validated JSON configuration schemas for single runs and multi-experiment campaigns.
//!
//! All config structs use `#[serde(deny_unknown_fields)]` and support both continuous regression
//! and binary classification across SLIM-GSGP, Standard GSGP, and Standard GP. [`RunKey`] defines
//! the canonical 12-field identifier and derives a deterministic 31-bit `model_seed` via SHA-256.
//! [`SingleRunConfig`] holds one self-contained job with tagged [`AlgorithmConfig`],
//! [`PreprocessingConfig`], and [`OutputConfig`]; [`CampaignConfig`] expands parameter grids with
//! cross-experiment deduplication; [`ConfigDocument`] loads either document type from a file or
//! JSON string.

use crate::algorithms::common::{validate_early_stopping_bounds, EarlyStoppingConfig};
use crate::algorithms::gp::GpConfig;
use crate::algorithms::gsgp::{GsgpConfig, GsgpMutator};
use crate::algorithms::slim::{SlimConfig, SlimStepStrategy};
use crate::classification::{derive_model_seed_31bit, sha256_hex};
use crate::fs_io::{load_json, read_bounded, save_json_atomic};
use crate::tree::TreeGrowOptions;
use crate::types::{
    default_constants, FitnessKind, FitnessMetric, FunctionOp, InitializerKind, LogLevel,
    Precision, Result, SlimError, SlimOperator, SlimVersion,
};
use crate::utils::{
    validate_ms_bounds, validate_probability, MAX_INIT_DEPTH, MAX_POP_SIZE, MAX_TOURNAMENT_SIZE,
};
use serde::{de, Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// Minimum `max_depth - init_depth` offset required by SLIM when `allow_shallow_max_depth` is `false`.
const SLIM_STRICT_DEPTH_OFFSET: usize = 6;

/// Schema version recorded in [`SingleRunConfig::schema_version`] and [`CampaignConfig::schema_version`].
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
    /// Returns the canonical lowercase `snake_case` task identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Regression => "regression",
            Self::BinaryClassification => "binary_classification",
        }
    }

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

    /// Returns the default optimization objective for this task.
    #[must_use]
    pub const fn default_objective(self) -> ObjectiveKind {
        match self {
            Self::Regression => ObjectiveKind::Rmse,
            Self::BinaryClassification => ObjectiveKind::BalancedSigmoidRmse,
        }
    }
}

impl fmt::Display for TaskKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TaskKind {
    type Err = SlimError;

    fn from_str(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("regression") {
            Ok(Self::Regression)
        } else if s.eq_ignore_ascii_case("binary_classification") {
            Ok(Self::BinaryClassification)
        } else {
            Err(SlimError::InvalidConfig(format!(
                "unknown task '{s}'; expected regression or binary_classification"
            )))
        }
    }
}

/// Evolutionary algorithm family executed by a run configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MethodKind {
    /// Semantic Learning algorithm based on Inflate and deflate Mutation (`SLIM-GSGP`).
    Slim,
    /// Standard Geometric Semantic Genetic Programming (`GSGP`).
    Gsgp,
    /// Standard tree-based Genetic Programming (`GP`).
    Gp,
}

impl MethodKind {
    /// Returns the canonical lowercase `snake_case` identifier (`"slim"`, `"gsgp"`, or `"gp"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Slim => "slim",
            Self::Gsgp => "gsgp",
            Self::Gp => "gp",
        }
    }
}

impl fmt::Display for MethodKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MethodKind {
    type Err = SlimError;

    fn from_str(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("slim") {
            Ok(Self::Slim)
        } else if s.eq_ignore_ascii_case("gsgp") {
            Ok(Self::Gsgp)
        } else if s.eq_ignore_ascii_case("gp") {
            Ok(Self::Gp)
        } else {
            Err(SlimError::InvalidConfig(format!(
                "unknown method '{s}'; expected slim, gsgp, or gp"
            )))
        }
    }
}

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
    /// Returns the canonical lowercase `snake_case` objective identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rmse => "rmse",
            Self::Mse => "mse",
            Self::Mae => "mae",
            Self::MaeInt => "mae_int",
            Self::R2 => "r2",
            Self::BalancedSigmoidRmse => "balanced_sigmoid_rmse",
            Self::SigmoidRmse => "sigmoid_rmse",
            Self::LogLoss => "log_loss",
            Self::BalancedLogLoss => "balanced_log_loss",
        }
    }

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
        match self {
            Self::Rmse => {
                reject_regression_sigma(self, sigma)?;
                Ok(FitnessMetric::Builtin(FitnessKind::Rmse))
            }
            Self::Mse => {
                reject_regression_sigma(self, sigma)?;
                Ok(FitnessMetric::Builtin(FitnessKind::Mse))
            }
            Self::Mae => {
                reject_regression_sigma(self, sigma)?;
                Ok(FitnessMetric::Builtin(FitnessKind::Mae))
            }
            Self::MaeInt => {
                reject_regression_sigma(self, sigma)?;
                Ok(FitnessMetric::Builtin(FitnessKind::MaeInt))
            }
            Self::R2 => {
                reject_regression_sigma(self, sigma)?;
                Ok(FitnessMetric::Builtin(FitnessKind::R2))
            }
            Self::BalancedSigmoidRmse => {
                let s = require_classification_sigma(self, sigma)?;
                FitnessMetric::balanced_sigmoid_rmse(s)
            }
            Self::SigmoidRmse => {
                let s = require_classification_sigma(self, sigma)?;
                FitnessMetric::sigmoid_rmse(s)
            }
            Self::LogLoss => {
                let s = require_classification_sigma(self, sigma)?;
                FitnessMetric::log_loss(s)
            }
            Self::BalancedLogLoss => {
                let s = require_classification_sigma(self, sigma)?;
                FitnessMetric::balanced_log_loss(s)
            }
        }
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

impl fmt::Display for ObjectiveKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ObjectiveKind {
    type Err = SlimError;

    fn from_str(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("rmse") {
            Ok(Self::Rmse)
        } else if s.eq_ignore_ascii_case("mse") {
            Ok(Self::Mse)
        } else if s.eq_ignore_ascii_case("mae") {
            Ok(Self::Mae)
        } else if s.eq_ignore_ascii_case("mae_int") {
            Ok(Self::MaeInt)
        } else if s.eq_ignore_ascii_case("r2") {
            Ok(Self::R2)
        } else if s.eq_ignore_ascii_case("balanced_sigmoid_rmse") {
            Ok(Self::BalancedSigmoidRmse)
        } else if s.eq_ignore_ascii_case("sigmoid_rmse") {
            Ok(Self::SigmoidRmse)
        } else if s.eq_ignore_ascii_case("log_loss") {
            Ok(Self::LogLoss)
        } else if s.eq_ignore_ascii_case("balanced_log_loss") {
            Ok(Self::BalancedLogLoss)
        } else {
            Err(SlimError::InvalidConfig(format!(
                "unknown objective '{s}'; expected rmse, mse, mae, mae_int, r2, balanced_sigmoid_rmse, sigmoid_rmse, log_loss, or balanced_log_loss"
            )))
        }
    }
}

/// Strategy used to partition rows into training and test splits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitStrategy {
    /// Uniform random train/test split (default for regression).
    Random,
    /// Class-stratified train/test split (default for binary classification).
    Stratified,
}

impl SplitStrategy {
    /// Returns the canonical lowercase `snake_case` split strategy identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Stratified => "stratified",
        }
    }
}

impl fmt::Display for SplitStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SplitStrategy {
    type Err = SlimError;

    fn from_str(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("random") {
            Ok(Self::Random)
        } else if s.eq_ignore_ascii_case("stratified") {
            Ok(Self::Stratified)
        } else {
            Err(SlimError::InvalidConfig(format!(
                "unknown split_strategy '{s}'; expected random or stratified"
            )))
        }
    }
}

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

impl ImbalanceTreatment {
    /// Returns the canonical lowercase `snake_case` treatment identifier (`"none"` or `"smote"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Smote => "smote",
        }
    }
}

impl fmt::Display for ImbalanceTreatment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ImbalanceTreatment {
    type Err = SlimError;

    fn from_str(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("none") {
            Ok(Self::None)
        } else if s.eq_ignore_ascii_case("smote") {
            Ok(Self::Smote)
        } else {
            Err(SlimError::InvalidConfig(format!(
                "unknown imbalance_treatment '{s}'; expected none or smote"
            )))
        }
    }
}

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

impl ExecutionMode {
    /// Returns the canonical lowercase `snake_case` execution mode (`"multiprocess"` or `"threads"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Multiprocess => "multiprocess",
            Self::Threads => "threads",
        }
    }
}

impl fmt::Display for ExecutionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ExecutionMode {
    type Err = SlimError;

    fn from_str(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("multiprocess") {
            Ok(Self::Multiprocess)
        } else if s.eq_ignore_ascii_case("threads") {
            Ok(Self::Threads)
        } else {
            Err(SlimError::InvalidConfig(format!(
                "unknown execution mode '{s}'; expected multiprocess or threads"
            )))
        }
    }
}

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

impl OutputProfile {
    /// Returns the canonical lowercase `snake_case` profile identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Standard => "standard",
            Self::Full => "full",
        }
    }
}

impl fmt::Display for OutputProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OutputProfile {
    type Err = SlimError;

    fn from_str(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("minimal") {
            Ok(Self::Minimal)
        } else if s.eq_ignore_ascii_case("standard") {
            Ok(Self::Standard)
        } else if s.eq_ignore_ascii_case("full") {
            Ok(Self::Full)
        } else {
            Err(SlimError::InvalidConfig(format!(
                "unknown output profile '{s}'; expected minimal, standard, or full"
            )))
        }
    }
}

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
    /// Returns the canonical lowercase `snake_case` mutator identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StandardTwoTrees => "standard_two_trees",
            Self::ProductTwoTrees => "product_two_trees",
            Self::StandardOneTree => "standard_one_tree",
            Self::ProductOneTree => "product_one_tree",
        }
    }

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

impl fmt::Display for GsgpMutatorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for GsgpMutatorKind {
    type Err = SlimError;

    fn from_str(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("standard_two_trees") {
            Ok(Self::StandardTwoTrees)
        } else if s.eq_ignore_ascii_case("product_two_trees") {
            Ok(Self::ProductTwoTrees)
        } else if s.eq_ignore_ascii_case("standard_one_tree") {
            Ok(Self::StandardOneTree)
        } else if s.eq_ignore_ascii_case("product_one_tree") {
            Ok(Self::ProductOneTree)
        } else {
            Err(SlimError::InvalidConfig(format!(
                "unknown gsgp mutator '{s}'; expected standard_two_trees, product_two_trees, standard_one_tree, or product_one_tree"
            )))
        }
    }
}

// ---------------------------------------------------------------------------
// Serde Adapters & Shared Validation Helpers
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

fn serialize_slim_version<S>(
    value: &SlimVersion,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serializer.serialize_str(value.as_str())
}

fn deserialize_slim_version<'de, D>(deserializer: D) -> std::result::Result<SlimVersion, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    parse_slim_version_str(&raw).map_err(de::Error::custom)
}

fn serialize_slim_versions<S>(
    values: &[SlimVersion],
    serializer: S,
) -> std::result::Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serializer.collect_seq(values.iter().map(|v| v.as_str()))
}

fn deserialize_slim_versions<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<SlimVersion>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = Vec::<String>::deserialize(deserializer)?;
    raw.into_iter()
        .map(|s| parse_slim_version_str(&s).map_err(de::Error::custom))
        .collect()
}

mod opt_slim_version_serde {
    use super::{de, parse_slim_version_str, Deserialize, Deserializer, Serializer, SlimVersion};

    pub(super) fn serialize<S>(
        value: &Option<SlimVersion>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match value {
            Some(v) => serializer.serialize_str(v.as_str()),
            None => serializer.serialize_none(),
        }
    }

    pub(super) fn deserialize<'de, D>(
        deserializer: D,
    ) -> std::result::Result<Option<SlimVersion>, D::Error>
    where
        D: Deserializer<'de>,
    {
        Option::<String>::deserialize(deserializer)?
            .map(|s| parse_slim_version_str(&s).map_err(de::Error::custom))
            .transpose()
    }
}

fn serialize_function_ops<S>(
    values: &[FunctionOp],
    serializer: S,
) -> std::result::Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serializer.collect_seq(values.iter().map(|op| op.name()))
}

fn deserialize_function_ops<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<FunctionOp>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = Vec::<String>::deserialize(deserializer)?;
    raw.into_iter()
        .map(|s| FunctionOp::from_name(&s).map_err(de::Error::custom))
        .collect()
}

fn serialize_initializer<S>(
    value: &InitializerKind,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serializer.serialize_str(value.name())
}

fn deserialize_initializer<'de, D>(
    deserializer: D,
) -> std::result::Result<InitializerKind, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    InitializerKind::from_name(&raw).map_err(de::Error::custom)
}

fn strip_utf8_bom(s: &str) -> &str {
    s.strip_prefix('\u{feff}').unwrap_or(s)
}

fn normalize_finite_f64(field: &str, value: f64) -> Result<f64> {
    if !value.is_finite() {
        return Err(SlimError::InvalidConfig(format!(
            "{field} must be finite, got {value}"
        )));
    }
    Ok(if value == 0.0 { 0.0 } else { value })
}

fn validate_positive_sigma(sigma: f64) -> Result<f64> {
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

fn validate_dataset_name(dataset: &str) -> Result<()> {
    match crate::fs_io::unsafe_filename_reason(dataset) {
        Some(reason) => Err(SlimError::InvalidConfig(format!(
            "dataset name '{dataset}' {reason}"
        ))),
        None => Ok(()),
    }
}

fn validate_init_depth(init_depth: usize) -> Result<()> {
    if !(2..=MAX_INIT_DEPTH).contains(&init_depth) {
        return Err(SlimError::InvalidConfig(format!(
            "init_depth must be between 2 and {MAX_INIT_DEPTH}, got {init_depth}"
        )));
    }
    Ok(())
}

fn validate_slim_depth_bounds(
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

fn effective_init_depth(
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

fn validate_non_empty_path(field: &str, path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        return Err(SlimError::InvalidConfig(format!(
            "{field} must not be empty"
        )));
    }
    Ok(())
}

fn validate_task_objective(task: TaskKind, objective: ObjectiveKind) -> Result<()> {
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

fn validate_task_split_strategy(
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

struct CommonEvolutionParams<'a> {
    pop_size: usize,
    n_iter: usize,
    elitism: bool,
    n_elites: usize,
    tournament_size: usize,
    test_fraction: f64,
    prob_const: f64,
    tree_functions: &'a [FunctionOp],
    tree_constants: &'a [f64],
}

fn validate_common_evolution_params(p: &CommonEvolutionParams<'_>) -> Result<()> {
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
const fn default_schema_version() -> u32 {
    RUN_CONFIG_SCHEMA_VERSION
}
const fn default_slim_version() -> SlimVersion {
    SlimVersion::PlusSig2
}
const fn default_slim_max_depth() -> Option<usize> {
    Some(15)
}
const fn default_slim_p_inflate() -> f64 {
    0.2
}
const fn default_ms_upper() -> f64 {
    1.0
}
const fn default_gp_max_depth() -> usize {
    17
}
const fn default_gp_p_xo() -> f64 {
    0.8
}
const fn default_true() -> bool {
    true
}
const fn default_smote_k() -> usize {
    5
}
const fn default_test_fraction() -> f64 {
    0.3
}
const fn default_split_seed() -> u64 {
    42
}
const fn default_pop_size() -> usize {
    100
}
const fn default_n_iter() -> usize {
    1000
}
const fn default_n_elites() -> usize {
    1
}
const fn default_tournament_size() -> usize {
    2
}
const fn default_init_depth() -> usize {
    6
}
const fn default_prob_const() -> f64 {
    0.2
}
const fn default_initializer() -> InitializerKind {
    InitializerKind::Rhh
}
const fn default_n_jobs() -> usize {
    1
}
const fn default_workers() -> usize {
    4
}

// ---------------------------------------------------------------------------
// 2. Tagged AlgorithmConfig, PreprocessingConfig, and OutputConfig
// ---------------------------------------------------------------------------

/// Internally tagged algorithm-specific hyperparameters (`"type": "slim" | "gsgp" | "gp"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum AlgorithmConfig {
    /// SLIM-GSGP algorithm hyperparameters (defaults match [`SlimConfig::default`]).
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
    /// Returns a [`AlgorithmConfig::Slim`] populated with [`SlimConfig::default`] values.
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

impl ThresholdStrategy {
    /// Returns the canonical lowercase `snake_case` threshold strategy identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FixedZeroFive => "fixed_zero_five",
            Self::Youden => "youden",
        }
    }
}

impl fmt::Display for ThresholdStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ThresholdStrategy {
    type Err = SlimError;

    fn from_str(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("fixed_zero_five") {
            Ok(Self::FixedZeroFive)
        } else if s.eq_ignore_ascii_case("youden") {
            Ok(Self::Youden)
        } else {
            Err(SlimError::InvalidConfig(format!(
                "unknown threshold_strategy '{s}'; expected fixed_zero_five or youden"
            )))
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
        if let Some(p) = self.per_gen_precision {
            if !(1..=17).contains(&p) {
                return Err(SlimError::InvalidConfig(format!(
                    "output.per_gen_precision must be between 1 and 17, got {p}"
                )));
            }
        }
        if let Some(p) = self.predictions_precision {
            if !(1..=17).contains(&p) {
                return Err(SlimError::InvalidConfig(format!(
                    "output.predictions_precision must be between 1 and 17, got {p}"
                )));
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

// ---------------------------------------------------------------------------
// 3. Canonical 12-Field RunKey
// ---------------------------------------------------------------------------

/// Canonical 12-field run identifier shared across single runs and multi-experiment campaigns.
///
/// Identical configurations across different experiments produce the exact same canonical JSON,
/// derived 31-bit `model_seed`, `config_hash`, and filesystem-safe `run_id`. For binary
/// classification (`sigma: Some(s)`), `sigma` serializes as a JSON number; for regression
/// (`sigma: None`), `sigma` serializes as JSON `null`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunKey {
    /// Dataset identifier (no path separators or traversal segments).
    pub dataset: String,
    /// Evolutionary method family (`slim`, `gsgp`, or `gp`).
    pub method: MethodKind,
    /// SLIM-GSGP variant (`Some(...)` for SLIM; `None` / JSON `null` for GSGP and GP).
    #[serde(with = "opt_slim_version_serde")]
    pub variant: Option<SlimVersion>,
    /// Optimization objective (`rmse`, `mse`, `mae`, `mae_int`, `r2`, `balanced_sigmoid_rmse`, or `sigmoid_rmse`).
    pub objective: ObjectiveKind,
    /// Training-partition imbalance treatment (`none` or `smote`).
    pub imbalance_treatment: ImbalanceTreatment,
    /// Optional logistic scaling parameter (`Some(s > 0)` for sigmoid objectives; `None` for regression).
    pub sigma: Option<f64>,
    /// Maximum evolved depth (`None` / JSON `null` for unbounded SLIM or GSGP).
    pub max_depth: Option<usize>,
    /// Effective initialization depth (`2..=20`).
    pub init_depth: usize,
    /// SLIM inflation probability (`None` / JSON `null` for GSGP and GP).
    pub p_inflate: Option<f64>,
    /// Mutation-step upper bound (`None` / JSON `null` for GP).
    pub ms_upper: Option<f64>,
    /// Outer train/test split seed.
    pub split_seed: u64,
    /// Evolutionary PRNG seed (derived from the first 31 bits of SHA-256 over the other 11 fields).
    pub model_seed: u64,
}

#[derive(Serialize)]
struct CanonicalRunKeyWithoutSeed<'a> {
    dataset: &'a str,
    method: &'static str,
    variant: Option<&'static str>,
    objective: &'static str,
    imbalance_treatment: &'static str,
    sigma: Option<f64>,
    max_depth: Option<usize>,
    init_depth: usize,
    p_inflate: Option<f64>,
    ms_upper: Option<f64>,
    split_seed: u64,
}

#[derive(Serialize)]
struct CanonicalRunKeyFull<'a> {
    dataset: &'a str,
    method: &'static str,
    variant: Option<&'static str>,
    objective: &'static str,
    imbalance_treatment: &'static str,
    sigma: Option<f64>,
    max_depth: Option<usize>,
    init_depth: usize,
    p_inflate: Option<f64>,
    ms_upper: Option<f64>,
    split_seed: u64,
    model_seed: u64,
}

impl RunKey {
    /// Returns a filesystem-safe lowercase method/variant tag free of `*` and `+`.
    fn method_tag(&self) -> &'static str {
        match self.method {
            MethodKind::Slim => match self.variant {
                Some(SlimVersion::PlusSig2) => "slim_plus_sig2",
                Some(SlimVersion::MulSig2) => "slim_mul_sig2",
                Some(SlimVersion::PlusSig1) => "slim_plus_sig1",
                Some(SlimVersion::MulSig1) => "slim_mul_sig1",
                Some(SlimVersion::PlusAbs) => "slim_plus_abs",
                Some(SlimVersion::MulAbs) => "slim_mul_abs",
                None => "slim",
            },
            MethodKind::Gsgp => "gsgp",
            MethodKind::Gp => "gp",
        }
    }

    fn normalized_floats(&self) -> Result<(Option<f64>, Option<f64>, Option<f64>)> {
        let sigma = self
            .sigma
            .map(|v| normalize_finite_f64("sigma", v))
            .transpose()?;
        let p_inflate = self
            .p_inflate
            .map(|v| normalize_finite_f64("p_inflate", v))
            .transpose()?;
        let ms_upper = self
            .ms_upper
            .map(|v| normalize_finite_f64("ms_upper", v))
            .transpose()?;
        Ok((sigma, p_inflate, ms_upper))
    }

    /// Serializes the 11 configuration fields (excluding `model_seed`) into deterministic compact JSON.
    ///
    /// Uses fixed key ordering, serializes `variant` via [`SlimVersion::as_str`], writes JSON
    /// `null` for `None` fields, and normalizes `-0.0` to `0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `sigma`, `p_inflate`, or `ms_upper` is non-finite,
    /// or [`SlimError::Serialization`] if JSON serialization fails.
    pub fn canonical_json_without_model_seed(&self) -> Result<String> {
        let (sigma, p_inflate, ms_upper) = self.normalized_floats()?;
        let payload = CanonicalRunKeyWithoutSeed {
            dataset: &self.dataset,
            method: self.method.as_str(),
            variant: self.variant.map(SlimVersion::as_str),
            objective: self.objective.as_str(),
            imbalance_treatment: self.imbalance_treatment.as_str(),
            sigma,
            max_depth: self.max_depth,
            init_depth: self.init_depth,
            p_inflate,
            ms_upper,
            split_seed: self.split_seed,
        };
        Ok(serde_json::to_string(&payload)?)
    }

    /// Derives the deterministic 31-bit `model_seed` from [`Self::canonical_json_without_model_seed`].
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if any floating-point key field is non-finite.
    pub fn derive_model_seed(&self) -> Result<u64> {
        let canonical = self.canonical_json_without_model_seed()?;
        Ok(derive_model_seed_31bit(&canonical))
    }

    /// Returns a copy of this key with [`Self::model_seed`] replaced by [`Self::derive_model_seed`].
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if any floating-point key field is non-finite.
    pub fn with_derived_model_seed(mut self) -> Result<Self> {
        self.model_seed = self.derive_model_seed()?;
        Ok(self)
    }

    /// Serializes all 12 fields (including `model_seed`) into deterministic compact JSON.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `sigma`, `p_inflate`, or `ms_upper` is non-finite,
    /// or [`SlimError::Serialization`] if JSON serialization fails.
    pub fn canonical_json(&self) -> Result<String> {
        let (sigma, p_inflate, ms_upper) = self.normalized_floats()?;
        let payload = CanonicalRunKeyFull {
            dataset: &self.dataset,
            method: self.method.as_str(),
            variant: self.variant.map(SlimVersion::as_str),
            objective: self.objective.as_str(),
            imbalance_treatment: self.imbalance_treatment.as_str(),
            sigma,
            max_depth: self.max_depth,
            init_depth: self.init_depth,
            p_inflate,
            ms_upper,
            split_seed: self.split_seed,
            model_seed: self.model_seed,
        };
        Ok(serde_json::to_string(&payload)?)
    }

    /// Computes the 64-character lowercase SHA-256 hex digest of [`Self::canonical_json`].
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if any floating-point key field is non-finite.
    pub fn config_hash(&self) -> Result<String> {
        let canonical = self.canonical_json()?;
        Ok(sha256_hex(canonical.as_bytes()))
    }

    fn format_run_id(&self, hash: &str) -> Result<String> {
        validate_dataset_name(&self.dataset)?;
        let prefix = hash.get(..12).ok_or_else(|| {
            SlimError::InvalidConfig("config hash shorter than 12 characters".into())
        })?;
        Ok(format!(
            "{}_{}_s{}_{}",
            self.dataset,
            self.method_tag(),
            self.split_seed,
            prefix
        ))
    }

    /// Returns a stable, Windows-safe run identifier of the form
    /// `{dataset}_{method_tag}_s{split_seed}_{hash[..12]}`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `dataset` is unsafe for filenames or if any
    /// floating-point key field is non-finite.
    pub fn run_id(&self) -> Result<String> {
        let hash = self.config_hash()?;
        self.format_run_id(&hash)
    }
}

// ---------------------------------------------------------------------------
// 4. SingleRunConfig
// ---------------------------------------------------------------------------

/// Strictly validated JSON configuration for a single regression or binary classification run.
///
/// Optional fields carry general-purpose defaults so minimal hand-authored JSON files only need
/// `dataset`, `output_dir`, `objective`, `algorithm`, and a data source (`data_dir` or
/// `dataset_path`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SingleRunConfig {
    /// Configuration schema version (must equal [`RUN_CONFIG_SCHEMA_VERSION`]).
    #[serde(default = "default_schema_version")]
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
    #[serde(default = "default_test_fraction")]
    pub test_fraction: f64,
    /// Outer train/test split seed (default: `42`).
    #[serde(default = "default_split_seed")]
    pub split_seed: u64,
    /// Optional explicit PRNG seed; when `None`, derived via 31-bit SHA-256 over [`RunKey`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_seed: Option<u64>,
    /// Population size (`>= 1`, default: `100`).
    #[serde(default = "default_pop_size")]
    pub pop_size: usize,
    /// Number of evolutionary generations (`>= 1`, default: `1000`).
    #[serde(default = "default_n_iter")]
    pub n_iter: usize,
    /// Whether top elites are preserved unchanged across generations (default: `true`).
    #[serde(default = "default_true")]
    pub elitism: bool,
    /// Number of preserved elites when `elitism` is `true` (`1..=pop_size`, default: `1`).
    #[serde(default = "default_n_elites")]
    pub n_elites: usize,
    /// Tournament selection pool size (`2..=100_000`, default: `2`).
    #[serde(default = "default_tournament_size")]
    pub tournament_size: usize,
    /// Maximum depth of initialized expression trees (`2..=20`, default: `6`).
    #[serde(default = "default_init_depth")]
    pub init_depth: usize,
    /// Probability of sampling a constant terminal rather than a feature (default: `0.2`).
    #[serde(default = "default_prob_const")]
    pub prob_const: f64,
    /// Non-empty set of binary tree operators (default: `[Add, Subtract, Multiply, Divide]`).
    #[serde(
        default = "FunctionOp::default_set",
        serialize_with = "serialize_function_ops",
        deserialize_with = "deserialize_function_ops"
    )]
    pub tree_functions: Vec<FunctionOp>,
    /// Non-empty set of finite numeric constant terminals (default: `[2.0, 3.0, 4.0, 5.0, -1.0]`).
    #[serde(default = "default_constants")]
    pub tree_constants: Vec<f64>,
    /// Tree population initialization strategy (default: [`InitializerKind::Rhh`]).
    #[serde(
        default = "default_initializer",
        serialize_with = "serialize_initializer",
        deserialize_with = "deserialize_initializer"
    )]
    pub initializer: InitializerKind,
    /// Worker thread count per run (`>= 1`, default: `1`).
    #[serde(default = "default_n_jobs")]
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

fn is_fixed_threshold(strategy: &ThresholdStrategy) -> bool {
    *strategy == ThresholdStrategy::FixedZeroFive
}

/// Largest campaign grid that is expanded; bigger grids are almost surely configuration mistakes.
const MAX_GRID_RUNS: usize = 10_000_000;

/// Revision of the numerical results, included in the execution hash.
///
/// Increase it when a code change alters the results of an unchanged configuration, so that
/// resume reports older runs as mismatches and does not mix them with new ones.
const RESULTS_REVISION: u32 = 1;

#[derive(Serialize)]
struct CanonicalExecutionParams<'a> {
    results_revision: u32,
    key_canonical: &'a str,
    task: &'static str,
    split_strategy: &'static str,
    test_fraction: f64,
    pop_size: usize,
    n_iter: usize,
    elitism: bool,
    n_elites: usize,
    tournament_size: usize,
    prob_const: f64,
    tree_functions: Vec<&'static str>,
    tree_constants: Vec<f64>,
    initializer: &'static str,
    scale_features: bool,
    scale_targets: bool,
    encode_minority_as_one: bool,
    smote_k_neighbors: usize,
    allow_shallow_max_depth: Option<bool>,
    ms_lower: Option<f64>,
    p_xo: Option<f64>,
    gsgp_mutator: Option<&'static str>,
    copy_parent: Option<bool>,
    reconstruct: bool,
    clamp_semantics: Option<bool>,
    parsimony_coefficient: Option<f64>,
    lexicographic_parsimony: Option<bool>,
    early_stopping_validation_fraction: Option<f64>,
    early_stopping_patience: Option<usize>,
    early_stopping_min_delta: f64,
    early_stopping_target_fitness: Option<f64>,
    #[serde(skip_serializing_if = "is_fixed_threshold")]
    threshold_strategy: ThresholdStrategy,
    #[serde(skip_serializing_if = "Option::is_none")]
    grow_terminal_prob: Option<f64>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    gp_covariant_parsimony: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    slim_step_strategy: Option<SlimStepStrategy>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    slim_informed_deflate: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    erc_range: Option<(f64, f64)>,
    #[serde(skip_serializing_if = "Precision::is_default")]
    precision: Precision,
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
            test_fraction: default_test_fraction(),
            split_seed: default_split_seed(),
            model_seed: None,
            pop_size: default_pop_size(),
            n_iter: default_n_iter(),
            elitism: true,
            n_elites: default_n_elites(),
            tournament_size: default_tournament_size(),
            init_depth: default_init_depth(),
            prob_const: default_prob_const(),
            tree_functions: FunctionOp::default_set(),
            tree_constants: default_constants(),
            initializer: default_initializer(),
            n_jobs: default_n_jobs(),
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
            schema_version: RUN_CONFIG_SCHEMA_VERSION,
            task: TaskKind::BinaryClassification,
            dataset: dataset.into(),
            dataset_path: None,
            data_dir: Some(data_dir.into()),
            output_dir: output_dir.into(),
            splits_dir: None,
            objective: ObjectiveKind::BalancedSigmoidRmse,
            sigma: Some(1.0),
            split_strategy: None,
            test_fraction: default_test_fraction(),
            split_seed: default_split_seed(),
            model_seed: None,
            pop_size: default_pop_size(),
            n_iter: default_n_iter(),
            elitism: true,
            n_elites: default_n_elites(),
            tournament_size: default_tournament_size(),
            init_depth: default_init_depth(),
            prob_const: default_prob_const(),
            tree_functions: FunctionOp::default_set(),
            tree_constants: default_constants(),
            initializer: default_initializer(),
            n_jobs: default_n_jobs(),
            algorithm: AlgorithmConfig::slim_default(),
            preprocessing: PreprocessingConfig::classification_default(),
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
        if self.schema_version != RUN_CONFIG_SCHEMA_VERSION {
            return Err(SlimError::InvalidConfig(format!(
                "unsupported run config schema_version {}; expected {RUN_CONFIG_SCHEMA_VERSION}",
                self.schema_version
            )));
        }
        validate_dataset_name(&self.dataset)?;
        validate_non_empty_path("output_dir", &self.output_dir)?;
        if let Some(path) = &self.dataset_path {
            validate_non_empty_path("dataset_path", path)?;
        }
        if let Some(dir) = &self.data_dir {
            validate_non_empty_path("data_dir", dir)?;
        }
        if let Some(dir) = &self.splits_dir {
            validate_non_empty_path("splits_dir", dir)?;
        }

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
            tree_constants: if self.tree_constants.is_empty() && self.erc_range.is_some() {
                &[0.0]
            } else {
                &self.tree_constants
            },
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
                version,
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
                if self.gp_covariant_parsimony {
                    return Err(SlimError::InvalidConfig(
                        "gp_covariant_parsimony is only valid for algorithm 'gp'".into(),
                    ));
                }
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
            }
            AlgorithmConfig::Gsgp {
                ms_lower,
                ms_upper,
                p_xo,
                ..
            } => {
                validate_ms_bounds(*ms_lower, *ms_upper)?;
                validate_probability("algorithm.p_xo", *p_xo)?;
                if self.gp_covariant_parsimony {
                    return Err(SlimError::InvalidConfig(
                        "gp_covariant_parsimony is only valid for algorithm 'gp'".into(),
                    ));
                }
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
                if !parsimony_coefficient.is_finite() || *parsimony_coefficient < 0.0 {
                    return Err(SlimError::InvalidConfig(format!(
                        "algorithm.parsimony_coefficient must be finite and >= 0.0, got {parsimony_coefficient}"
                    )));
                }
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
                    "SLIM multiplicative variant '{}' with ms_upper={ms_upper} <= 1.0 produces strictly positive factors (1 + ms * delta > 0) and cannot flip raw score signs across the 0 decision threshold; prefer additive SLIM+ variants or set ms_upper > 1.0",
                    version.as_str()
                ));
            }
            if *allow_shallow_max_depth {
                if let Some(max_d) = max_depth {
                    if *max_d <= self.init_depth.saturating_add(4) {
                        warnings.push(format!(
                            "SLIM max_depth={max_d} with init_depth={} limits models to only a few delta blocks and may underfit larger datasets; consider max_depth >= 20 or null",
                            self.init_depth
                        ));
                    }
                }
            }
        }
        if self.task == TaskKind::Regression
            && self.dataset.eq_ignore_ascii_case("bike_sharing_day")
        {
            warnings.push(
                "dataset 'bike_sharing_day' contains 'casual' and 'registered' columns whose sum equals the target; remove them in a separate file for realistic demand forecasting".into(),
            );
        }
        if self.erc_range.is_some() && self.prob_const == 0.0 {
            warnings.push(
                "erc_range is set while prob_const == 0.0; continuous ERCs will never be sampled unless prob_const > 0.0".into(),
            );
        }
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
        let sigma = self
            .effective_sigma()
            .map(|v| normalize_finite_f64("sigma", v))
            .transpose()?;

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
        let test_fraction = normalize_finite_f64("test_fraction", self.test_fraction)?;
        let prob_const = normalize_finite_f64("prob_const", self.prob_const)?;
        let tree_functions: Vec<&'static str> =
            self.tree_functions.iter().map(|op| op.name()).collect();
        let tree_constants: Vec<f64> = self
            .tree_constants
            .iter()
            .map(|&c| normalize_finite_f64("tree_constants", c))
            .collect::<Result<Vec<_>>>()?;

        let (
            allow_shallow_max_depth,
            ms_lower,
            p_xo,
            gsgp_mutator,
            copy_parent,
            clamp_semantics,
            parsimony_coefficient,
            lexicographic_parsimony,
        ) = match &self.algorithm {
            AlgorithmConfig::Slim {
                allow_shallow_max_depth,
                ms_lower,
                copy_parent,
                ..
            } => (
                Some(*allow_shallow_max_depth),
                Some(normalize_finite_f64("ms_lower", *ms_lower)?),
                None,
                None,
                Some(*copy_parent),
                None,
                None,
                None,
            ),
            AlgorithmConfig::Gsgp {
                ms_lower,
                p_xo,
                mutator,
                clamp_semantics,
                ..
            } => (
                None,
                Some(normalize_finite_f64("ms_lower", *ms_lower)?),
                Some(normalize_finite_f64("p_xo", *p_xo)?),
                Some(mutator.as_str()),
                None,
                Some(*clamp_semantics),
                None,
                None,
            ),
            AlgorithmConfig::Gp {
                p_xo,
                parsimony_coefficient,
                lexicographic_parsimony,
                ..
            } => (
                None,
                None,
                Some(normalize_finite_f64("p_xo", *p_xo)?),
                None,
                None,
                None,
                Some(normalize_finite_f64(
                    "parsimony_coefficient",
                    *parsimony_coefficient,
                )?),
                Some(*lexicographic_parsimony),
            ),
        };
        let early_stopping_validation_fraction = self
            .early_stopping
            .validation_fraction
            .map(|v| normalize_finite_f64("early_stopping.validation_fraction", v))
            .transpose()?;
        let early_stopping_min_delta =
            normalize_finite_f64("early_stopping.min_delta", self.early_stopping.min_delta)?;
        let early_stopping_target_fitness = self
            .early_stopping
            .target_fitness
            .map(|v| normalize_finite_f64("early_stopping.target_fitness", v))
            .transpose()?;
        let is_slim = matches!(self.algorithm, AlgorithmConfig::Slim { .. });
        let is_gp = matches!(self.algorithm, AlgorithmConfig::Gp { .. });
        let grow_terminal_prob = self
            .grow_terminal_prob
            .map(|v| normalize_finite_f64("grow_terminal_prob", v))
            .transpose()?;
        let erc_range = self
            .erc_range
            .map(|(lo, hi)| {
                Ok::<(f64, f64), SlimError>((
                    normalize_finite_f64("erc_range.0", lo)?,
                    normalize_finite_f64("erc_range.1", hi)?,
                ))
            })
            .transpose()?;
        let slim_step_strategy = if is_slim && self.slim_step_strategy != SlimStepStrategy::Uniform
        {
            Some(self.slim_step_strategy)
        } else {
            None
        };
        let slim_informed_deflate = is_slim && self.slim_informed_deflate;
        let gp_covariant_parsimony = is_gp && self.gp_covariant_parsimony;

        let payload = CanonicalExecutionParams {
            results_revision: RESULTS_REVISION,
            key_canonical: &key_canonical,
            task: self.task.as_str(),
            split_strategy: self.effective_split_strategy().as_str(),
            test_fraction,
            pop_size: self.pop_size,
            n_iter: self.n_iter,
            elitism: self.elitism,
            n_elites: self.n_elites,
            tournament_size: self.tournament_size,
            prob_const,
            tree_functions,
            tree_constants,
            initializer: self.initializer.name(),
            scale_features: self.preprocessing.scale_features,
            scale_targets: self.preprocessing.scale_targets,
            encode_minority_as_one: self.preprocessing.encode_minority_as_one,
            smote_k_neighbors: self.preprocessing.smote_k_neighbors,
            allow_shallow_max_depth,
            ms_lower,
            p_xo,
            gsgp_mutator,
            copy_parent,
            reconstruct: self.algorithm.reconstruct(),
            clamp_semantics,
            parsimony_coefficient,
            lexicographic_parsimony,
            early_stopping_validation_fraction,
            early_stopping_patience: self.early_stopping.patience,
            early_stopping_min_delta,
            early_stopping_target_fitness,
            threshold_strategy: self.preprocessing.threshold_strategy,
            grow_terminal_prob,
            gp_covariant_parsimony,
            slim_step_strategy,
            slim_informed_deflate,
            erc_range,
            precision: self.precision,
        };
        let canonical = serde_json::to_string(&payload)?;
        Ok(sha256_hex(canonical.as_bytes()))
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
        let key = self.to_run_key()?;
        let fitness_function = self.objective.to_fitness_metric(self.effective_sigma())?;

        Ok(SlimConfig {
            dataset_name: self.dataset.clone(),
            slim_version: *version,
            pop_size: self.pop_size,
            n_iter: self.n_iter,
            elitism: self.elitism,
            n_elites: self.n_elites,
            init_depth: self.init_depth,
            ms_lower: *ms_lower,
            ms_upper: *ms_upper,
            p_inflate: *p_inflate,
            log_path: None,
            seed: key.model_seed,
            log_level: LogLevel::None,
            verbose: false,
            reconstruct: *reconstruct,
            fitness_function,
            initializer: self.initializer,
            minimization: self.objective.default_minimization(),
            prob_const: self.prob_const,
            tree_functions: self.tree_functions.clone(),
            tree_constants: self.tree_constants.clone(),
            copy_parent: *copy_parent,
            max_depth: *max_depth,
            allow_shallow_max_depth: *allow_shallow_max_depth,
            n_jobs: self.n_jobs,
            tournament_size: self.tournament_size,
            test_elite: true,
            early_stopping: self.early_stopping.clone(),
            step_strategy: self.slim_step_strategy,
            informed_deflate: self.slim_informed_deflate,
            grow_terminal_prob: self.grow_terminal_prob,
            erc_range: self.erc_range,
            precision: self.precision,
        })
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
        let key = self.to_run_key()?;
        let fitness_function = self.objective.to_fitness_metric(self.effective_sigma())?;

        Ok(GsgpConfig {
            dataset_name: self.dataset.clone(),
            pop_size: self.pop_size,
            n_iter: self.n_iter,
            p_xo: *p_xo,
            elitism: self.elitism,
            n_elites: self.n_elites,
            init_depth: self.init_depth,
            ms_lower: *ms_lower,
            ms_upper: *ms_upper,
            mutator: mutator.to_gsgp_mutator(),
            log_path: None,
            seed: key.model_seed,
            log_level: LogLevel::None,
            verbose: false,
            reconstruct: *reconstruct,
            fitness_function,
            initializer: self.initializer,
            minimization: self.objective.default_minimization(),
            prob_const: self.prob_const,
            tree_functions: self.tree_functions.clone(),
            tree_constants: self.tree_constants.clone(),
            n_jobs: self.n_jobs,
            tournament_size: self.tournament_size,
            test_elite: true,
            clamp_semantics: *clamp_semantics,
            early_stopping: self.early_stopping.clone(),
            grow_terminal_prob: self.grow_terminal_prob,
            erc_range: self.erc_range,
            precision: self.precision,
        })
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
        let key = self.to_run_key()?;
        let fitness_function = self.objective.to_fitness_metric(self.effective_sigma())?;

        Ok(GpConfig {
            dataset_name: self.dataset.clone(),
            pop_size: self.pop_size,
            n_iter: self.n_iter,
            p_xo: *p_xo,
            elitism: self.elitism,
            n_elites: self.n_elites,
            max_depth: Some(*max_depth),
            init_depth: self.init_depth,
            log_path: None,
            seed: key.model_seed,
            log_level: LogLevel::None,
            verbose: false,
            minimization: self.objective.default_minimization(),
            fitness_function,
            initializer: self.initializer,
            n_jobs: self.n_jobs,
            prob_const: self.prob_const,
            tree_functions: self.tree_functions.clone(),
            tree_constants: self.tree_constants.clone(),
            tournament_size: self.tournament_size,
            test_elite: true,
            early_stopping: self.early_stopping.clone(),
            parsimony_coefficient: *parsimony_coefficient,
            lexicographic_parsimony: *lexicographic_parsimony,
            covariant_parsimony: self.gp_covariant_parsimony,
            erc_range: self.erc_range,
            p_const_mutate: 0.0,
            const_mutate_sigma: 0.1,
            grow_terminal_prob: self.grow_terminal_prob,
            precision: self.precision,
        })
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

// ---------------------------------------------------------------------------
// 5. CampaignConfig & Associated Specs
// ---------------------------------------------------------------------------

/// Worker-pool execution controls for running a [`CampaignConfig`].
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

/// Shared evolutionary hyperparameter defaults inherited by every experiment in a [`CampaignConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvolutionaryDefaults {
    /// Default population size (`>= 1`, default: `100`).
    #[serde(default = "default_pop_size")]
    pub pop_size: usize,
    /// Default generation count (`>= 1`, default: `1000`).
    #[serde(default = "default_n_iter")]
    pub n_iter: usize,
    /// Whether top elites are preserved unchanged (default: `true`).
    #[serde(default = "default_true")]
    pub elitism: bool,
    /// Number of preserved elites when `elitism` is `true` (default: `1`).
    #[serde(default = "default_n_elites")]
    pub n_elites: usize,
    /// Tournament selection size (`2..=100_000`, default: `2`).
    #[serde(default = "default_tournament_size")]
    pub tournament_size: usize,
    /// Outer test split fraction strictly in `(0.0, 1.0)` (default: `0.3`).
    #[serde(default = "default_test_fraction")]
    pub test_fraction: f64,
    /// Constant terminal sampling probability in `[0.0, 1.0]` (default: `0.2`).
    #[serde(default = "default_prob_const")]
    pub prob_const: f64,
    /// Non-empty set of binary tree operators (default: `[Add, Subtract, Multiply, Divide]`).
    #[serde(
        default = "FunctionOp::default_set",
        serialize_with = "serialize_function_ops",
        deserialize_with = "deserialize_function_ops"
    )]
    pub tree_functions: Vec<FunctionOp>,
    /// Non-empty set of finite numeric constants (default: `[2.0, 3.0, 4.0, 5.0, -1.0]`).
    #[serde(default = "default_constants")]
    pub tree_constants: Vec<f64>,
    /// Population tree initializer (default: [`InitializerKind::Rhh`]).
    #[serde(
        default = "default_initializer",
        serialize_with = "serialize_initializer",
        deserialize_with = "deserialize_initializer"
    )]
    pub initializer: InitializerKind,
    /// Inclusive lower bound for mutation step sampling (default: `0.0`).
    #[serde(default)]
    pub ms_lower: f64,
    /// Default mutation-step upper bound for SLIM and GSGP (default: `1.0`).
    #[serde(default = "default_ms_upper")]
    pub default_ms_upper: f64,
    /// Default SLIM inflation probability (default: `0.2`).
    #[serde(default = "default_slim_p_inflate")]
    pub default_p_inflate: f64,
    /// Default SLIM maximum evolved depth (default: `Some(15)`).
    #[serde(default = "default_slim_max_depth")]
    pub default_slim_max_depth: Option<usize>,
    /// Default Standard GP maximum evolved depth (default: `17`).
    #[serde(default = "default_gp_max_depth")]
    pub default_gp_max_depth: usize,
    /// Standard GP crossover probability in `[0.0, 1.0]` (default: `0.8`).
    #[serde(default = "default_gp_p_xo")]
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
    #[serde(default = "default_true")]
    pub gsgp_clamp_semantics: bool,
    /// Whether SLIM copies the parent unchanged on blocked inflate/deflate (default: `true`).
    #[serde(default = "default_true")]
    pub copy_parent: bool,
    /// Default structural reconstruction flag for SLIM runs (default: `true`).
    #[serde(default = "default_true")]
    pub reconstruct_slim: bool,
    /// Default structural reconstruction flag for GSGP runs (default: `true`).
    #[serde(default = "default_true")]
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
            pop_size: default_pop_size(),
            n_iter: default_n_iter(),
            elitism: true,
            n_elites: default_n_elites(),
            tournament_size: default_tournament_size(),
            test_fraction: default_test_fraction(),
            prob_const: default_prob_const(),
            tree_functions: FunctionOp::default_set(),
            tree_constants: default_constants(),
            initializer: default_initializer(),
            ms_lower: 0.0,
            default_ms_upper: default_ms_upper(),
            default_p_inflate: default_slim_p_inflate(),
            default_slim_max_depth: default_slim_max_depth(),
            default_gp_max_depth: default_gp_max_depth(),
            gp_p_xo: default_gp_p_xo(),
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
            tree_constants: if self.tree_constants.is_empty() && self.erc_range.is_some() {
                &[0.0]
            } else {
                &self.tree_constants
            },
        })?;
        validate_ms_bounds(self.ms_lower, self.default_ms_upper)?;
        validate_probability("default_p_inflate", self.default_p_inflate)?;
        validate_probability("gp_p_xo", self.gp_p_xo)?;
        if !self.gp_parsimony_coefficient.is_finite() || self.gp_parsimony_coefficient < 0.0 {
            return Err(SlimError::InvalidConfig(format!(
                "gp_parsimony_coefficient must be finite and >= 0.0, got {}",
                self.gp_parsimony_coefficient
            )));
        }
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
        serialize_with = "serialize_slim_versions",
        deserialize_with = "deserialize_slim_versions"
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
            vec![default_init_depth()]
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
                if self.sigmas.is_empty() {
                    Ok(vec![Some(1.0)])
                } else {
                    self.sigmas
                        .iter()
                        .map(|&s| normalize_finite_f64("sigma", s).map(Some))
                        .collect()
                }
            }
        }
    }

    fn resolved_p_inflates(&self, defaults: &EvolutionaryDefaults) -> Result<Vec<Option<f64>>> {
        match self.method {
            MethodKind::Slim => {
                if self.p_inflates.is_empty() {
                    Ok(vec![Some(normalize_finite_f64(
                        "default_p_inflate",
                        defaults.default_p_inflate,
                    )?)])
                } else {
                    self.p_inflates
                        .iter()
                        .map(|&v| normalize_finite_f64("p_inflate", v).map(Some))
                        .collect()
                }
            }
            MethodKind::Gsgp | MethodKind::Gp => Ok(vec![None]),
        }
    }

    fn resolved_ms_uppers(&self, defaults: &EvolutionaryDefaults) -> Result<Vec<Option<f64>>> {
        match self.method {
            MethodKind::Slim | MethodKind::Gsgp => {
                if self.ms_uppers.is_empty() {
                    Ok(vec![Some(normalize_finite_f64(
                        "default_ms_upper",
                        defaults.default_ms_upper,
                    )?)])
                } else {
                    self.ms_uppers
                        .iter()
                        .map(|&v| normalize_finite_f64("ms_upper", v).map(Some))
                        .collect()
                }
            }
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
        if self.id.is_empty() || self.id.trim() != self.id {
            return Err(SlimError::InvalidConfig(
                "experiment id must be non-empty without leading or trailing whitespace".into(),
            ));
        }
        let ctx = &self.id;
        if self.datasets.is_empty() {
            return Err(SlimError::InvalidConfig(format!(
                "experiment '{ctx}': datasets must be non-empty"
            )));
        }
        for ds in &self.datasets {
            validate_dataset_name(ds)?;
        }
        if self.objectives.is_empty() {
            return Err(SlimError::InvalidConfig(format!(
                "experiment '{ctx}': objectives must be non-empty"
            )));
        }
        for &obj in &self.objectives {
            validate_task_objective(task, obj)
                .map_err(|err| SlimError::InvalidConfig(format!("experiment '{ctx}': {err}")))?;
        }
        if self.split_seeds.is_empty() {
            return Err(SlimError::InvalidConfig(format!(
                "experiment '{ctx}': split_seeds must be non-empty"
            )));
        }

        if let Some(preproc) = &self.preprocessing_override {
            preproc
                .validate(task)
                .map_err(|err| SlimError::InvalidConfig(format!("experiment '{ctx}': {err}")))?;
        }
        if let Some(es) = &self.early_stopping_override {
            validate_early_stopping_bounds(es)
                .map_err(|err| SlimError::InvalidConfig(format!("experiment '{ctx}': {err}")))?;
        }

        match task {
            TaskKind::Regression => {
                if !self.sigmas.is_empty() {
                    return Err(SlimError::InvalidConfig(format!(
                        "experiment '{ctx}': sigmas must be empty for regression tasks"
                    )));
                }
                if self
                    .imbalance_treatments
                    .contains(&ImbalanceTreatment::Smote)
                {
                    return Err(SlimError::InvalidConfig(format!(
                        "experiment '{ctx}': imbalance_treatment 'smote' is only valid for binary_classification tasks"
                    )));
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
                return Err(SlimError::InvalidConfig(format!(
                    "experiment '{ctx}': pop_size_override must be at least 1"
                )));
            }
            if pop_size > MAX_POP_SIZE {
                return Err(SlimError::InvalidConfig(format!(
                    "experiment '{ctx}': pop_size_override must be at most {MAX_POP_SIZE}, got {pop_size}"
                )));
            }
            if defaults.elitism && defaults.n_elites >= pop_size {
                return Err(SlimError::InvalidConfig(format!(
                    "experiment '{ctx}': defaults.n_elites ({}) must be smaller than pop_size_override ({pop_size})",
                    defaults.n_elites
                )));
            }
        }
        if matches!(self.n_iter_override, Some(0)) {
            return Err(SlimError::InvalidConfig(format!(
                "experiment '{ctx}': n_iter_override must be at least 1"
            )));
        }

        match self.method {
            MethodKind::Slim => {
                if self.slim_variants.is_empty() {
                    return Err(SlimError::InvalidConfig(format!(
                        "experiment '{ctx}': slim_variants must be non-empty for method 'slim'"
                    )));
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
                            return Err(SlimError::InvalidConfig(format!(
                                "experiment '{ctx}': slim_step_strategy {:?} requires additive SLIM variants, got {}",
                                defaults.slim_step_strategy,
                                v.as_str()
                            )));
                        }
                    }
                    for &obj in &self.objectives {
                        if !matches!(obj, ObjectiveKind::Rmse | ObjectiveKind::Mse) {
                            return Err(SlimError::InvalidConfig(format!(
                                "experiment '{ctx}': slim_step_strategy {:?} requires objective 'rmse' or 'mse', got '{}'",
                                defaults.slim_step_strategy, obj
                            )));
                        }
                    }
                }
            }
            MethodKind::Gsgp => {
                if !self.slim_variants.is_empty() {
                    return Err(SlimError::InvalidConfig(format!(
                        "experiment '{ctx}': slim_variants must be empty for method 'gsgp'"
                    )));
                }
                if !self.p_inflates.is_empty() {
                    return Err(SlimError::InvalidConfig(format!(
                        "experiment '{ctx}': p_inflates must be empty for method 'gsgp'"
                    )));
                }
                for &u in &self.ms_uppers {
                    validate_ms_bounds(defaults.ms_lower, u)?;
                }
                if self.max_depths.iter().any(Option::is_some) {
                    return Err(SlimError::InvalidConfig(format!(
                        "experiment '{ctx}': max_depths must contain only null (or be empty) for method 'gsgp'"
                    )));
                }
            }
            MethodKind::Gp => {
                if !self.slim_variants.is_empty() {
                    return Err(SlimError::InvalidConfig(format!(
                        "experiment '{ctx}': slim_variants must be empty for method 'gp'"
                    )));
                }
                if !self.p_inflates.is_empty() {
                    return Err(SlimError::InvalidConfig(format!(
                        "experiment '{ctx}': p_inflates must be empty for method 'gp'"
                    )));
                }
                if !self.ms_uppers.is_empty() {
                    return Err(SlimError::InvalidConfig(format!(
                        "experiment '{ctx}': ms_uppers must be empty for method 'gp'"
                    )));
                }
                if self.max_depths.iter().any(Option::is_none) {
                    return Err(SlimError::InvalidConfig(format!(
                        "experiment '{ctx}': max_depths cannot contain null for method 'gp'"
                    )));
                }
                if matches!(self.reconstruct_override, Some(false)) {
                    return Err(SlimError::InvalidConfig(format!(
                        "experiment '{ctx}': reconstruct_override cannot be false for method 'gp'"
                    )));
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
                                return Err(SlimError::InvalidConfig(format!(
                                    "experiment '{ctx}': max_depth ({d}) must be at least effective init_depth ({eff_init})"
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
    #[serde(default = "default_schema_version")]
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
        self.json_buf.clear();
        let payload = CanonicalRunKeyWithoutSeed {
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
        };
        serde_json::to_writer(&mut self.json_buf, &payload)?;
        let canonical_without_seed = std::str::from_utf8(&self.json_buf).map_err(|err| {
            SlimError::Serialization(format!("non-UTF-8 canonical JSON output: {err}"))
        })?;
        let model_seed =
            explicit_seed.unwrap_or_else(|| derive_model_seed_31bit(canonical_without_seed));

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

        // Append `,"model_seed":<seed>}` in place to match `CanonicalRunKeyFull` byte-for-byte.
        if self.json_buf.pop() != Some(b'}') {
            return Err(SlimError::Serialization(
                "unexpected canonical JSON terminator".into(),
            ));
        }
        write!(&mut self.json_buf, r#","model_seed":{model_seed}}}"#)?;
        let config_hash = sha256_hex(&self.json_buf);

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

    /// Builds a generic multi-method regression campaign template comparing SLIM-GSGP, GSGP, and GP.
    #[must_use]
    pub fn regression_sweep_template(
        data_dir: impl Into<PathBuf>,
        output_dir: impl Into<PathBuf>,
    ) -> Self {
        let datasets = vec!["dataset_1".to_string()];
        let split_seeds = vec![42, 43, 44];
        Self {
            schema_version: RUN_CONFIG_SCHEMA_VERSION,
            campaign_name: "regression_sweep".to_string(),
            description: "General regression comparison across SLIM-GSGP, GSGP, and Standard GP"
                .to_string(),
            task: TaskKind::Regression,
            data_dir: data_dir.into(),
            output_dir: output_dir.into(),
            splits_dir: None,
            split_strategy: None,
            preprocessing: PreprocessingConfig::default(),
            execution: ExecutionConfig::default(),
            defaults: EvolutionaryDefaults::default(),
            output: OutputConfig::default(),
            experiments: vec![
                ExperimentGridSpec {
                    id: "slim_variants".to_string(),
                    description: "Additive and multiplicative SLIM-GSGP on RMSE".to_string(),
                    datasets: datasets.clone(),
                    method: MethodKind::Slim,
                    slim_variants: vec![SlimVersion::PlusSig2, SlimVersion::MulSig2],
                    objectives: vec![ObjectiveKind::Rmse],
                    imbalance_treatments: Vec::new(),
                    sigmas: Vec::new(),
                    max_depths: Vec::new(),
                    init_depths: Vec::new(),
                    clamp_init_depth_to_max: false,
                    p_inflates: Vec::new(),
                    ms_uppers: Vec::new(),
                    split_seeds: split_seeds.clone(),
                    model_seeds: Vec::new(),
                    pop_size_override: None,
                    n_iter_override: None,
                    reconstruct_override: None,
                    preprocessing_override: None,
                    early_stopping_override: None,
                },
                ExperimentGridSpec {
                    id: "gsgp_baseline".to_string(),
                    description: "Standard GSGP baseline on RMSE".to_string(),
                    datasets: datasets.clone(),
                    method: MethodKind::Gsgp,
                    slim_variants: Vec::new(),
                    objectives: vec![ObjectiveKind::Rmse],
                    imbalance_treatments: Vec::new(),
                    sigmas: Vec::new(),
                    max_depths: Vec::new(),
                    init_depths: Vec::new(),
                    clamp_init_depth_to_max: false,
                    p_inflates: Vec::new(),
                    ms_uppers: Vec::new(),
                    split_seeds: split_seeds.clone(),
                    model_seeds: Vec::new(),
                    pop_size_override: None,
                    n_iter_override: None,
                    reconstruct_override: None,
                    preprocessing_override: None,
                    early_stopping_override: None,
                },
                ExperimentGridSpec {
                    id: "gp_baseline".to_string(),
                    description: "Standard GP baseline on RMSE".to_string(),
                    datasets,
                    method: MethodKind::Gp,
                    slim_variants: Vec::new(),
                    objectives: vec![ObjectiveKind::Rmse],
                    imbalance_treatments: Vec::new(),
                    sigmas: Vec::new(),
                    max_depths: Vec::new(),
                    init_depths: Vec::new(),
                    clamp_init_depth_to_max: false,
                    p_inflates: Vec::new(),
                    ms_uppers: Vec::new(),
                    split_seeds,
                    model_seeds: Vec::new(),
                    pop_size_override: None,
                    n_iter_override: None,
                    reconstruct_override: None,
                    preprocessing_override: None,
                    early_stopping_override: None,
                },
            ],
        }
    }

    /// Builds a generic multi-method binary classification campaign template comparing SLIM-GSGP,
    /// GSGP, and GP with zero-leakage preprocessing.
    #[must_use]
    pub fn classification_sweep_template(
        data_dir: impl Into<PathBuf>,
        output_dir: impl Into<PathBuf>,
    ) -> Self {
        let datasets = vec!["dataset_1".to_string()];
        let split_seeds = vec![42, 43, 44];
        Self {
            schema_version: RUN_CONFIG_SCHEMA_VERSION,
            campaign_name: "classification_sweep".to_string(),
            description:
                "General binary classification comparison across SLIM-GSGP, GSGP, and Standard GP"
                    .to_string(),
            task: TaskKind::BinaryClassification,
            data_dir: data_dir.into(),
            output_dir: output_dir.into(),
            splits_dir: None,
            split_strategy: None,
            preprocessing: PreprocessingConfig::classification_default(),
            execution: ExecutionConfig::default(),
            defaults: EvolutionaryDefaults::default(),
            output: OutputConfig::default(),
            experiments: vec![
                ExperimentGridSpec {
                    id: "slim_variants".to_string(),
                    description: "Additive SLIM-GSGP variants on balanced sigmoid RMSE".to_string(),
                    datasets: datasets.clone(),
                    method: MethodKind::Slim,
                    slim_variants: vec![SlimVersion::PlusSig2, SlimVersion::PlusSig1],
                    objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
                    imbalance_treatments: Vec::new(),
                    sigmas: vec![1.0],
                    max_depths: Vec::new(),
                    init_depths: Vec::new(),
                    clamp_init_depth_to_max: false,
                    p_inflates: Vec::new(),
                    ms_uppers: Vec::new(),
                    split_seeds: split_seeds.clone(),
                    model_seeds: Vec::new(),
                    pop_size_override: None,
                    n_iter_override: None,
                    reconstruct_override: None,
                    preprocessing_override: None,
                    early_stopping_override: None,
                },
                ExperimentGridSpec {
                    id: "gsgp_baseline".to_string(),
                    description: "Standard GSGP baseline on balanced sigmoid RMSE".to_string(),
                    datasets: datasets.clone(),
                    method: MethodKind::Gsgp,
                    slim_variants: Vec::new(),
                    objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
                    imbalance_treatments: Vec::new(),
                    sigmas: vec![1.0],
                    max_depths: Vec::new(),
                    init_depths: Vec::new(),
                    clamp_init_depth_to_max: false,
                    p_inflates: Vec::new(),
                    ms_uppers: Vec::new(),
                    split_seeds: split_seeds.clone(),
                    model_seeds: Vec::new(),
                    pop_size_override: None,
                    n_iter_override: None,
                    reconstruct_override: None,
                    preprocessing_override: None,
                    early_stopping_override: None,
                },
                ExperimentGridSpec {
                    id: "gp_baseline".to_string(),
                    description: "Standard GP baseline on balanced sigmoid RMSE".to_string(),
                    datasets,
                    method: MethodKind::Gp,
                    slim_variants: Vec::new(),
                    objectives: vec![ObjectiveKind::BalancedSigmoidRmse],
                    imbalance_treatments: Vec::new(),
                    sigmas: vec![1.0],
                    max_depths: Vec::new(),
                    init_depths: Vec::new(),
                    clamp_init_depth_to_max: false,
                    p_inflates: Vec::new(),
                    ms_uppers: Vec::new(),
                    split_seeds,
                    model_seeds: Vec::new(),
                    pop_size_override: None,
                    n_iter_override: None,
                    reconstruct_override: None,
                    preprocessing_override: None,
                    early_stopping_override: None,
                },
            ],
        }
    }

    /// Validates campaign metadata, unique experiment IDs, split strategy, preprocessing,
    /// execution settings, defaults, output policy, and every experiment grid specification.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] on any invalid field, duplicate experiment ID,
    /// or inconsistent grid definition.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != RUN_CONFIG_SCHEMA_VERSION {
            return Err(SlimError::InvalidConfig(format!(
                "unsupported campaign config schema_version {}; expected {RUN_CONFIG_SCHEMA_VERSION}",
                self.schema_version
            )));
        }
        if self.output.numbered_runs == Some(true) {
            if let Some(reason) = crate::fs_io::unsafe_filename_reason(&self.campaign_name) {
                return Err(SlimError::InvalidConfig(format!(
                    "campaign name '{}' {reason}",
                    self.campaign_name
                )));
            }
        }
        if self.campaign_name.is_empty() || self.campaign_name.trim() != self.campaign_name {
            return Err(SlimError::InvalidConfig(
                "campaign_name must be non-empty without leading or trailing whitespace".into(),
            ));
        }
        validate_non_empty_path("data_dir", &self.data_dir)?;
        validate_non_empty_path("output_dir", &self.output_dir)?;
        if let Some(dir) = &self.splits_dir {
            validate_non_empty_path("splits_dir", dir)?;
        }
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
        let _ = total_grid;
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
                    let eff_ms: Vec<f64> = if exp.ms_uppers.is_empty() {
                        vec![self.defaults.default_ms_upper]
                    } else {
                        exp.ms_uppers.clone()
                    };
                    if !mul_variants.is_empty() && eff_ms.iter().any(|&u| u <= 1.0) {
                        warnings.push(format!(
                            "experiment '{}': multiplicative SLIM variant(s) [{}] with ms_upper <= 1.0 produce strictly positive factors (1 + ms * delta > 0) and cannot flip raw score signs across the 0 decision threshold; prefer additive SLIM+ variants or set ms_upper > 1.0",
                            exp.id,
                            mul_variants.join(", ")
                        ));
                    }
                }
                if self.defaults.allow_shallow_max_depth {
                    let init_depths = exp.resolved_init_depths();
                    let max_depths = exp.resolved_max_depths(&self.defaults);
                    let mut tight_pair = None;
                    'depth_check: for &raw_init in &init_depths {
                        for &max_d in &max_depths {
                            if let Some(md) = max_d {
                                let eff_init = effective_init_depth(
                                    raw_init,
                                    max_d,
                                    exp.clamp_init_depth_to_max,
                                );
                                if md <= eff_init.saturating_add(4) {
                                    tight_pair = Some((md, eff_init));
                                    break 'depth_check;
                                }
                            }
                        }
                    }
                    if let Some((md, eff_init)) = tight_pair {
                        warnings.push(format!(
                            "experiment '{}': SLIM max_depth={md} with init_depth={eff_init} limits models to only a few delta blocks and may underfit larger datasets; consider max_depth >= 20 or null",
                            exp.id
                        ));
                    }
                }
            }
            if !warned_bike
                && self.task == TaskKind::Regression
                && exp
                    .datasets
                    .iter()
                    .any(|ds| ds.eq_ignore_ascii_case("bike_sharing_day"))
            {
                warned_bike = true;
                warnings.push(
                    "dataset 'bike_sharing_day' contains 'casual' and 'registered' columns whose sum equals the target; remove them in a separate file for realistic demand forecasting".into(),
                );
            }
        }
        if self.defaults.erc_range.is_some() && self.defaults.prob_const == 0.0 {
            warnings.push(
                "defaults.erc_range is set while defaults.prob_const == 0.0; continuous ERCs will never be sampled unless defaults.prob_const > 0.0".into(),
            );
        }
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
        self.validate()?;

        let mut total_estimated = 0usize;
        for exp in &self.experiments {
            total_estimated = total_estimated
                .checked_add(exp.grid_cardinality(self.task)?)
                .ok_or_else(|| {
                    SlimError::InvalidConfig("total campaign grid size overflows usize".into())
                })?;
        }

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

// ---------------------------------------------------------------------------
// 6. Unified ConfigDocument Loader
// ---------------------------------------------------------------------------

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
