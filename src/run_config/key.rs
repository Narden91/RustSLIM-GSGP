use super::schema::{
    normalize_opt_f64, opt_slim_version_serde, validate_dataset_name, ImbalanceTreatment,
    MethodKind, ObjectiveKind, ThresholdStrategy,
};
use crate::algorithms::slim::SlimStepStrategy;
use crate::hash::{derive_model_seed_31bit, sha256_hex};
use crate::types::{Precision, Result, SlimError, SlimVersion};
use serde::{Deserialize, Serialize};
use std::io::Write as _;

/// Revision of the numerical results, included in the execution hash.
///
/// Increase it when a code change alters the results of an unchanged configuration, so that
/// resume reports older runs as mismatches and does not mix them with new ones.
pub(super) const RESULTS_REVISION: u32 = 1;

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

/// Canonical JSON serialization layout for [`RunKey`], omitting `model_seed` when `None` (for
/// 11-field seed derivation) and including it when `Some` (for the full 12-field config hash).
#[derive(Serialize)]
pub(super) struct CanonicalRunKey<'a> {
    pub(super) dataset: &'a str,
    pub(super) method: &'static str,
    pub(super) variant: Option<&'static str>,
    pub(super) objective: &'static str,
    pub(super) imbalance_treatment: &'static str,
    pub(super) sigma: Option<f64>,
    pub(super) max_depth: Option<usize>,
    pub(super) init_depth: usize,
    pub(super) p_inflate: Option<f64>,
    pub(super) ms_upper: Option<f64>,
    pub(super) split_seed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) model_seed: Option<u64>,
}

impl CanonicalRunKey<'_> {
    /// Serializes this 11-field key (`model_seed == None`) into `buf` and returns either
    /// `explicit_seed` or the derived 31-bit SHA-256 seed.
    pub(super) fn write_without_seed_and_derive(
        &self,
        buf: &mut Vec<u8>,
        explicit_seed: Option<u64>,
    ) -> Result<u64> {
        buf.clear();
        serde_json::to_writer(&mut *buf, self)?;
        let canonical_without_seed = std::str::from_utf8(buf).map_err(|err| {
            SlimError::Serialization(format!("non-UTF-8 canonical JSON output: {err}"))
        })?;
        Ok(explicit_seed.unwrap_or_else(|| derive_model_seed_31bit(canonical_without_seed)))
    }
}

/// Appends `,"model_seed":<seed>}` in place onto an 11-field canonical JSON buffer and returns
/// its 64-character lowercase SHA-256 hex digest (byte-identical to serializing
/// `CanonicalRunKey` with `model_seed: Some(model_seed)`).
pub(super) fn finish_canonical_key_hash(buf: &mut Vec<u8>, model_seed: u64) -> Result<String> {
    if buf.pop() != Some(b'}') {
        return Err(SlimError::Serialization(
            "unexpected canonical JSON terminator".into(),
        ));
    }
    write!(buf, r#","model_seed":{model_seed}}}"#)?;
    Ok(sha256_hex(buf))
}

impl RunKey {
    fn canonical_payload(&self, model_seed: Option<u64>) -> Result<CanonicalRunKey<'_>> {
        Ok(CanonicalRunKey {
            dataset: &self.dataset,
            method: self.method.as_str(),
            variant: self.variant.map(SlimVersion::as_str),
            objective: self.objective.as_str(),
            imbalance_treatment: self.imbalance_treatment.as_str(),
            sigma: normalize_opt_f64("sigma", self.sigma)?,
            max_depth: self.max_depth,
            init_depth: self.init_depth,
            p_inflate: normalize_opt_f64("p_inflate", self.p_inflate)?,
            ms_upper: normalize_opt_f64("ms_upper", self.ms_upper)?,
            split_seed: self.split_seed,
            model_seed,
        })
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
        Ok(serde_json::to_string(&self.canonical_payload(None)?)?)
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
        Ok(serde_json::to_string(
            &self.canonical_payload(Some(self.model_seed))?,
        )?)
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

    pub(super) fn format_run_id(&self, hash: &str) -> Result<String> {
        validate_dataset_name(&self.dataset)?;
        let prefix = hash.get(..12).ok_or_else(|| {
            SlimError::InvalidConfig("config hash shorter than 12 characters".into())
        })?;
        match (self.method, self.variant) {
            (MethodKind::Slim, Some(v)) => Ok(format!(
                "{}_slim_{}_s{}_{prefix}",
                self.dataset,
                v.dir_slug(),
                self.split_seed
            )),
            _ => Ok(format!(
                "{}_{}_s{}_{prefix}",
                self.dataset,
                self.method.as_str(),
                self.split_seed
            )),
        }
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

fn is_fixed_threshold(strategy: &ThresholdStrategy) -> bool {
    *strategy == ThresholdStrategy::FixedZeroFive
}

/// Canonical JSON payload hashed by `SingleRunConfig::execution_params_hash`.
///
/// Field declaration order and every `skip_serializing_if` predicate are part of the campaign
/// resume compatibility contract: default values of additive options are omitted so legacy
/// hashes remain byte-identical while non-default runs never collide.
#[derive(Serialize)]
pub(super) struct CanonicalExecutionParams<'a> {
    pub(super) results_revision: u32,
    pub(super) key_canonical: &'a str,
    pub(super) task: &'static str,
    pub(super) split_strategy: &'static str,
    pub(super) test_fraction: f64,
    pub(super) pop_size: usize,
    pub(super) n_iter: usize,
    pub(super) elitism: bool,
    pub(super) n_elites: usize,
    pub(super) tournament_size: usize,
    pub(super) prob_const: f64,
    pub(super) tree_functions: Vec<&'static str>,
    pub(super) tree_constants: Vec<f64>,
    pub(super) initializer: &'static str,
    pub(super) scale_features: bool,
    pub(super) scale_targets: bool,
    pub(super) encode_minority_as_one: bool,
    pub(super) smote_k_neighbors: usize,
    pub(super) allow_shallow_max_depth: Option<bool>,
    pub(super) ms_lower: Option<f64>,
    pub(super) p_xo: Option<f64>,
    pub(super) gsgp_mutator: Option<&'static str>,
    pub(super) copy_parent: Option<bool>,
    pub(super) reconstruct: bool,
    pub(super) clamp_semantics: Option<bool>,
    pub(super) parsimony_coefficient: Option<f64>,
    pub(super) lexicographic_parsimony: Option<bool>,
    pub(super) early_stopping_validation_fraction: Option<f64>,
    pub(super) early_stopping_patience: Option<usize>,
    pub(super) early_stopping_min_delta: f64,
    pub(super) early_stopping_target_fitness: Option<f64>,
    #[serde(skip_serializing_if = "is_fixed_threshold")]
    pub(super) threshold_strategy: ThresholdStrategy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) grow_terminal_prob: Option<f64>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) gp_covariant_parsimony: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) slim_step_strategy: Option<SlimStepStrategy>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) slim_informed_deflate: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) erc_range: Option<(f64, f64)>,
    #[serde(skip_serializing_if = "Precision::is_default")]
    pub(super) precision: Precision,
}

impl CanonicalExecutionParams<'_> {
    pub(super) fn sha256_hash(&self) -> Result<String> {
        let canonical = serde_json::to_string(self)?;
        Ok(sha256_hex(canonical.as_bytes()))
    }
}
