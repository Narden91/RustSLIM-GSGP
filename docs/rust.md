# Rust API

## Train directly

The [Rust quick start](../README.md#fit-a-model-in-rust) calls `slim` with a feature matrix and a target slice. Pass validation features and targets together, or pass `None` for both. Reserve test rows for evaluation.

The [full example](../examples/slim.rs) prints the model before it scores the test set. Run it with `cargo run --release --example slim` from the repository root.

## Run a JSON configuration

Use `run_from_config_file` for a path or `run_from_config_str` for JSON text. Both accept a single experiment or a sweep. Run this example from the directory that contains [config.json](../config.json) and its data.

```rust
use slim_gsgp::{run_from_config_file, ConfigRunOutput, Result};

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

The configuration runner saves `per_gen.csv` under the standard and full profiles by default. When you call a solver directly, use its `*_with_observer` function to receive generation data. For binary classification, `TaskMetrics::as_binary_classification` gives access to the train and test metrics, each with a `confusion` field. See [result files](results.md).

## Telemetry and memory estimates

Use `gp_with_stats`, `gsgp_with_stats`, or `slim_with_stats` to return `(Elite, RunStats)` without altering search results or existing `gp`/`gsgp`/`slim` signatures. For checkpoint capture or early stopping on evaluation or wall-clock budgets, call `gp_with_observer_and_stats`, `gsgp_with_observer_and_stats`, or `slim_with_observer_and_stats` with a closure returning `std::ops::ControlFlow<()>`. Returning `ControlFlow::Break(())` stops after the current generation, evaluates `test_fitness` if enabled, and returns `(Elite, RunStats)` over `0..=stopped_gen`.

- `GenerationStats`: reports `nominal_slots`, `generated_candidates`, `evaluations`, `sample_cases`, `cache_hits`, `duplicate_candidates`, `copies`, `retries`, `fallbacks`, `unique_graph_nodes`, `expanded_nodes`, `pop_nodes`, `cache_entries`, `cache_bytes`, `cache_saturated`, and `elapsed_secs`.
- `RunStats`: provides `generations` plus cumulative totals (`total_evaluations()`, `total_cache_hits()`, `total_duplicates()`, `total_copies()`, `total_retries()`, `total_fallbacks()`, and `total_nominal_slots()`).
- `MemoryBreakdown`: `estimate_gp_memory`, `estimate_gsgp_memory`, and `estimate_slim_memory` take a validated config, `n_train`, `n_test`, and size estimates (`avg_nodes`, plus `avg_blocks` for SLIM) to compute `baseline_8pn_bytes` alongside `shared_blocks_bytes`, `parents_bytes`, `offspring_bytes`, `pending_caches_bytes`, `scratch_bytes`, and `total_estimated_bytes`.

See [the budget and memory tests](../tests/test_budgets_and_memory.rs) for exact counter and estimator invariants.

Run `cargo doc --no-deps --open` for the local API reference.
