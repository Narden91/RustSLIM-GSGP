//! Validated JSON configuration schemas for single runs and multi-experiment campaigns.
//!
//! All config structs use `#[serde(deny_unknown_fields)]` and support both continuous regression
//! and binary classification across SLIM-GSGP, Standard GSGP, and Standard GP. [`RunKey`] defines
//! the canonical 12-field identifier and derives a deterministic 31-bit `model_seed` via SHA-256.
//! [`SingleRunConfig`] holds one self-contained job with tagged [`AlgorithmConfig`],
//! [`PreprocessingConfig`], and [`OutputConfig`]; [`CampaignConfig`] expands parameter grids with
//! cross-experiment deduplication; [`ConfigDocument`] loads either document type from a file or
//! JSON string.

mod campaign_spec;
mod key;
mod schema;
mod single;

pub use campaign_spec::{
    CampaignConfig, CampaignExpansionSummary, ConfigDocument, EvolutionaryDefaults,
    ExperimentCountRow, ExperimentGridSpec, RunFilter, RunSpec,
};
pub use key::RunKey;
pub use schema::{
    AlgorithmConfig, ExecutionConfig, ExecutionMode, GsgpMutatorKind, ImbalanceTreatment,
    MethodKind, ObjectiveKind, OutputConfig, OutputProfile, PreprocessingConfig,
    ResolvedOutputConfig, SplitStrategy, TaskKind, ThresholdStrategy, RUN_CONFIG_SCHEMA_VERSION,
};
pub use single::SingleRunConfig;
