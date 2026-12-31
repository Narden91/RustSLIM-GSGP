//! Multiprocessing and threaded batch runner, resumable attempt ledger, and single-run executor
//! for continuous regression and binary classification.
//!
//! Loads CSV or comma-delimited text datasets with automatic header detection, caches raw
//! [`Dataset`](crate::types::Dataset) tables inside persistent workers, and creates shared
//! verified train/test splits
//! ([`SplitStrategy::Stratified`](crate::run_config::SplitStrategy::Stratified) or
//! [`SplitStrategy::Random`](crate::run_config::SplitStrategy::Random)) before parallel dispatch.
//! Optional preprocessing ([`StandardScaler`](crate::classification::StandardScaler),
//! minority-as-`1` label encoding, and
//! [`fit_resample_smote`](crate::classification::fit_resample_smote)) fits only on training data.
//! Output verbosity is governed by [`OutputProfile`](crate::run_config::OutputProfile)
//! (`minimal`, `standard`, `full`), writing a flat campaign-root `results.csv` summary table
//! alongside optional sharded per-run artifacts.
//! [`ExecutionMode::Multiprocess`](crate::run_config::ExecutionMode::Multiprocess) runs persistent
//! single-threaded child workers with bounded `stderr` capture, timeouts, crash classification, and
//! automatic respawn; [`ExecutionMode::Threads`](crate::run_config::ExecutionMode::Threads) runs
//! the same jobs in a Rayon pool with bit-exact results.

mod analysis;
mod coordinator;
mod data;
mod execute;
mod ledger;
mod output;
mod types;
mod worker;

pub use analysis::{
    summarize_campaign, summarize_campaign_metric, summarize_campaign_to_dir,
    summarize_campaign_to_dir_with_metric,
};
pub use coordinator::{
    run_campaign, run_campaign_filtered, run_campaign_with_options, run_from_config_file,
    run_from_config_file_with_options, run_from_config_str, run_from_config_str_with_options,
};
pub use data::{detect_csv_has_header, load_dataset, prepare_or_load_split, DatasetCache};
pub use execute::execute_single_run;
pub use ledger::load_campaign_status;
pub use types::{
    AttemptRecord, AttemptStatus, CampaignAnalysis, CampaignManifest, CampaignReport,
    CampaignRunnerOptions, CampaignStatusSummary, ConfigRunOutput, DatasetMetricAnalysis,
    EnvironmentInfo, ExperimentRunMap, FriedmanAnalysis, ManifestRow, MethodRankSummary,
    MetricAnalysis, ModelSummary, RunResult, SingleRunExecutionOptions, StageTimingsSecs,
    SummaryMetricsRow, SummaryTaskMetrics, TaskMetrics, CAMPAIGN_ANALYSIS_SCHEMA_VERSION,
};
#[doc(hidden)]
pub use worker::run_worker_stdio;
