# Rust API

## Train directly

The [Rust quick start](../README.md#fit-a-model-in-rust) calls `slim` with a feature matrix and a target slice. Pass validation features and targets together, or pass `None` for both. Reserve test rows for evaluation.

The [full example](../examples/slim.rs) prints the model before it scores the test set. Run it with `cargo run --release --example slim` from the repository root.

## Run a JSON configuration

Use `run_from_config_file` for a path or `run_from_config_str` for JSON text. Both accept a single experiment or a sweep. Run this example from the directory that contains [config.json](../config.json) and its data.

```rust
use flora::{run_from_config_file, ConfigRunOutput, Result};

fn main() -> Result<()> {
    match run_from_config_file("config.json")? {
        ConfigRunOutput::Single(run) => println!("{} {}", run.run_id, run.status),
        ConfigRunOutput::Campaign(report) => {
            println!("{}/{} completed", report.completed, report.total_runs);
        }
    }
    Ok(())
}
```

Use `ConfigDocument::from_file` to parse a [configuration](configuration.md) without training. For an embedded [sweep](sweeps.md), choose `execution.mode` of `threads` to avoid a separate worker executable.

The configuration runner saves `per_gen.csv` under the standard and full profiles by default. When you call a solver directly, pass `RunOptions::new().with_observer(...)` to `gp_run`, `gsgp_run`, or `slim_run` to receive `GenerationSnapshot` and `GenerationStats` data. For binary classification, `campaign::TaskMetrics::as_binary_classification` gives access to the train and test metrics, each with a `confusion` field. See [result files](results.md).

## Telemetry and memory estimates

Call `gp_run`, `gsgp_run`, or `slim_run` with `RunOptions` to return `RunOutcome<I>` (`model` and `stats: RunStats`). This keeps the search trajectory identical to `gp`, `gsgp`, and `slim`. Attach `.with_observer(...)` on `RunOptions` to inspect a `GenerationSnapshot` and `&GenerationStats` after each generation and return `std::ops::ControlFlow<()>`. Returning `ControlFlow::Break(())` stops after the current generation, evaluates `test_fitness` if enabled, and returns `RunOutcome` over `0..=stopped_gen`.

- `RunOptions`: configures optional validation data (`.with_validation` or `.with_optional_validation`), test data (`.with_test` or `.with_optional_test`), per-generation test recording (`.with_record_test`), and a `GenerationObserver` callback (`.with_observer`).
- `GenerationSnapshot`: holds `generation`, `elite`, `elite_test_fitness`, `elite_test_predictions`, `pop_nodes`, `pop_size`, and `elapsed_secs`.
- `GenerationStats`: reports `nominal_slots`, `generated_candidates`, `evaluations`, `sample_cases`, `cache_hits`, `duplicate_candidates`, `copies`, `retries`, `fallbacks`, `unique_graph_nodes`, `expanded_nodes`, `pop_nodes`, `cache_entries`, `cache_bytes`, `cache_saturated`, and `elapsed_secs`.
- `RunStats`: provides `generations`, `stop_reason` (`StopReason`), `best_validation_fitness`, `best_generation`, plus cumulative totals (`total_evaluations()`, `total_cache_hits()`, `total_duplicates()`, `total_copies()`, `total_retries()`, `total_fallbacks()`, and `total_nominal_slots()`).
- `MemoryBreakdown`: `estimate_gp_memory`, `estimate_gsgp_memory`, and `estimate_slim_memory` take a validated config, `n_train`, `n_test`, and size estimates (`avg_nodes`, plus `avg_blocks` for SLIM) to compute `baseline_8pn_bytes` alongside `shared_blocks_bytes`, `parents_bytes`, `offspring_bytes`, `pending_caches_bytes`, `scratch_bytes`, and `total_estimated_bytes`.

## Early stopping and validation splits

Set `early_stopping: EarlyStoppingConfig` on `GpConfig`, `GsgpConfig`, or `SlimConfig`, or pass an explicit validation split with `RunOptions::new().with_validation(&x_val, &y_val)` to `gp_run`, `gsgp_run`, or `slim_run`.

- `split_train_validation` deterministically splits `(x, y)` into sub-training and validation partitions (stratified for binary classification, uniform for regression).
- `validate_early_stopping` checks `patience`, `min_delta`, `target_fitness`, `validation_fraction`, and class counts before training.
- `TargetScaler` and `StandardScaler` fit strictly on training (or sub-training) partitions and transform or inverse-transform targets and features without test leakage.
- `GpConfig` provides `parsimony_coefficient` (linear size penalty), `lexicographic_parsimony` (tie-breaking within `1e-12` by smaller node count), `covariant_parsimony` (Poli & McPhee scale-free parsimony), `erc_range`, `p_const_mutate`, `const_mutate_sigma`, and `grow_terminal_prob`.
- `GsgpConfig::clamp_semantics` defaults to `true`, and `GsgpConfig` supports `grow_terminal_prob` and `erc_range`.
- `SlimConfig` supports `step_strategy` (`SlimStepStrategy::{Uniform, Fitted, FittedWithReplacement}` for additive SLIM + RMSE/MSE), `informed_deflate`, `grow_terminal_prob`, and `erc_range`.
- Direct tree builders (`flora::tree::create_grow_random_tree_with_options`, `create_full_random_tree_with_options`, `initialize_trees_with_options`, `mutate_tree_subtree_with_options`) accept `TreeGrowOptions` for dimension-invariant `Grow` sampling and continuous ERCs.

## Numerical precision

Set `precision` on `GpConfig`, `GsgpConfig`, or `SlimConfig` to choose `Precision::F64` (default) or `Precision::F32`.

- `Precision::F64` uses 64-bit IEEE-754 arithmetic everywhere and preserves bit-exact parity with v0.6.0.
- `Precision::F32` evaluates trees and stores population semantic vectors in 32-bit `f32` (8-wide runtime AVX2+FMA with scalar fallback). It accumulates fitness reductions in `f64` and guards SLIM deflation against cancellation. This halves the bytes per stored semantic value in GSGP and SLIM, and keeps `n_jobs = 1` and `n_jobs > 1` bit-identical. In a test with 100,000 rows, GP and GSGP searches ran faster than with `f64`. On one thread, SLIM showed no clear gain. GP peak memory did not decrease.

## GP explainability and intron-filtered feature usage

In addition to `explain_slim` and `explain_slim_on_data`, `flora` exports full Standard GP explainability:

- Formatting and DOT export: `format_gp_formula`, `format_gp_latex`, `format_gp_tree`, and `to_gp_dot`.
- Structural and data explanations: `explain_gp` (`GpExplanation`) and `explain_gp_on_data` (`GpDataExplanation`).
- Algebraic-intron filtering: both `GpFeatureUsage::effective_count` and SLIM's `explain::FeatureUsage::effective_count` count terminal occurrences after `SimplifyMode::Algebraic` simplification (excluding algebraic introns such as `x1 - x1` or `x1 * 0`).

## Binary calibration and thresholding

- Proper scoring rules: `log_loss`, `balanced_log_loss`, `log_loss_scores` (`softplus`-stabilized binary cross-entropy), and `brier_score_scores`, plus `FitnessMetric::{LogLoss, BalancedLogLoss}` and `classification::BinaryMetrics::{log_loss, brier_score}`.
- Threshold selection: `optimal_threshold_youden` selects the maximum-margin threshold maximizing Youden's $J = \text{TPR} - \text{FPR}$ on training or validation scores; pass it to `evaluate_binary_classification_at_threshold` (`sigmoid(sigma * score) > threshold`) or set `preprocessing.threshold_strategy: "youden"` in JSON configs.

## Pure-Rust statistics and campaign analysis

Zero external dependencies are required for post-run statistical analysis:

- `summarize_sample`: computes `n`, `min`, `median`, `max`, `mean`, `std_sample` (`ddof = 1`), type-7 `iqr`, and exact Student-$t$ 95% confidence bounds (`ci95_low`, `ci95_high`).
- `wilcoxon_signed_rank`: two-sided paired Wilcoxon signed-rank test (exact permutation DP for `n_nonzero <= 20`, continuity- and tie-corrected normal approximation for `n_nonzero > 20`) with `rank_biserial` effect size and `median_diff`.
- `holm_bonferroni`: step-down family-wise $p$-value adjustment.
- `friedman_test`: tie-corrected Friedman omnibus rank test ($\chi^2_F$), exact Iman-Davenport $F_{ID}$, average method ranks, and Nemenyi $\alpha = 0.05$ critical difference.
- `summarize_campaign`, `summarize_campaign_metric`, and `summarize_campaign_to_dir`: aggregate a completed campaign directory into `CampaignAnalysis` (`analysis.json` with `split_aggregated_pairwise`, `friedman`, `per_dataset`, and `secondary_metrics`, plus 12-column `analysis.csv`). `MetricsSummary::from_trajectories` populates the `MetricsSummary::group_stats` field with grouped `GroupMetricSummary` (`SampleSummary`) records for `ExperimentDir` bundles.

See [the stability tests](../tests/test_hardening_proofs.rs) and [the statistics tests](../tests/test_stats.rs) for verified invariants.

Run `cargo doc --no-deps --open` for the local API reference.
