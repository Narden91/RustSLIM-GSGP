# Configuration and batch runs

`slim_gsgp` reads JSON configuration files for single runs and multi-experiment sweeps. Every config schema uses `#[serde(deny_unknown_fields)]`, so misspelled keys fail at load time instead of falling back to defaults.

Four self-contained configs live in `configs/` at the crate root and run against the bundled datasets in `data/`:

- `configs/regression_slim.json` runs one `SLIM+SIG2` regression job on `concrete_strength.txt`.
- `configs/classification_slim.json` runs one balanced binary classification job on `breast_cancer.txt`.
- `configs/regression_sweep.json` compares `SLIM+SIG2`, `SLIM*SIG2`, GSGP, and Standard GP across `concrete_strength` and `airfoil`.
- `configs/classification_sweep.json` runs a `minimal`-output sweep on `breast_cancer` that writes only `results.csv`, `manifest.json`, `attempts.jsonl`, and shared splits.

## Loading configs from Rust

Call `run_from_config_file` to load and run either a single-run file or a campaign file. The loader detects the document type automatically and strips an optional UTF-8 BOM.

```rust
use slim_gsgp::{run_from_config_file, ConfigRunOutput, Result};

fn main() -> Result<()> {
    match run_from_config_file("configs/regression_slim.json")? {
        ConfigRunOutput::Single(result) => println!("run {} finished: {}", result.run_id, result.status),
        ConfigRunOutput::Campaign(report) => println!("completed {}/{} runs", report.completed, report.total_runs),
    }
    Ok(())
}
```

For in-memory JSON strings, call `slim_gsgp::run_from_config_str(json)`. To inspect or adjust settings before running, load `SingleRunConfig::from_file(path)` or `CampaignConfig::from_file(path)`.

## Single-run schema

A minimal regression config needs only 11 lines because optional settings take library defaults (`pop_size = 100`, `n_iter = 1000`, `init_depth = 6`, `test_fraction = 0.3`, `split_seed = 42`):

```json
{
  "task": "regression",
  "dataset": "concrete_strength",
  "data_dir": "./data",
  "output_dir": "./results/regression_slim",
  "objective": "rmse",
  "algorithm": {
    "type": "slim",
    "version": "SLIM+SIG2"
  }
}
```

### Tasks and objectives

| `task` | Allowed `objective` values | Default split | Minimization |
| --- | --- | --- | --- |
| `regression` | `rmse`, `mse`, `mae`, `mae_int`, `r2` | `random` | `true` (`false` for `r2`) |
| `binary_classification` | `balanced_sigmoid_rmse`, `sigmoid_rmse` | `stratified` | `true` |

Regression configs must omit `sigma`. Classification configs default `sigma` to `1.0` when omitted and require a finite value greater than `0.0`.

Dataset files resolve from `dataset_path` if set, or from `<data_dir>/<dataset>.csv` with automatic fallback to `<data_dir>/<dataset>.txt`. Header rows are detected automatically; the last column holds `y`.

### Algorithm blocks

`algorithm` is a tagged object selected by `"type"`, so invalid method-parameter combinations fail during deserialization.

- `"type": "slim"` accepts `version` (`SLIM+SIG2`, `SLIM*SIG2`, `SLIM+SIG1`, `SLIM*SIG1`, `SLIM+ABS`, `SLIM*ABS`), `max_depth` (`null` for unbounded), `allow_shallow_max_depth` (`false` requires `max_depth >= init_depth + 6`; `true` allows `max_depth >= init_depth`), `p_inflate`, `ms_lower`, `ms_upper`, `copy_parent`, and `reconstruct`.
- `"type": "gsgp"` accepts `ms_lower`, `ms_upper`, `p_xo`, `mutator` (`standard_two_trees`, `product_two_trees`, `standard_one_tree`, `product_one_tree`), and `reconstruct`.
- `"type": "gp"` accepts `max_depth` and `p_xo`.

### Preprocessing

All preprocessing fits strictly on the training partition. Set inside `"preprocessing"`:

- `scale_features` (`false` by default): fits `StandardScaler` on `x_train` only and transforms both partitions.
- `encode_minority_as_one` (`false` by default, binary classification only): maps the minority class of the dataset to `1` and records the mapping. When `false`, labels must already lie in `{0, 1}` with both classes present.
- `imbalance_treatment` (`none` or `smote`, binary classification only) and `smote_k_neighbors` (`5` by default): applies SMOTE only to the training partition.

## Campaign grids and deduplication

A campaign file holds shared `defaults`, `preprocessing`, `execution`, `output`, and an `experiments` list. Each entry in `experiments` expands as a Cartesian product across `datasets`, `objectives`, `split_seeds`, and the relevant algorithm axes (`slim_variants`, `sigmas`, `max_depths`, `init_depths`, `p_inflates`, `ms_uppers`, `imbalance_treatments`). Irrelevant axes can be omitted.

Each expanded run receives a canonical 12-field `RunKey`, a deterministic 31-bit `model_seed` derived from SHA-256 of the key without the seed, and a `run_id`. Identical keys across different experiments run once and record all parent experiment IDs in `experiment_run_map.json`.

In `execution`, `mode` selects `"multiprocess"` (default) or `"threads"`:

- `"multiprocess"` starts a pool of persistent `slim_campaign worker` child processes that pull jobs from a shared queue over JSON-line pipes. Every worker runs single-threaded (`n_jobs = 1`, `OMP_NUM_THREADS = 1`, `RAYON_NUM_THREADS = 1`), caches parsed datasets in memory, drains `stderr` in a bounded buffer, and respawns automatically after a crash or `worker_timeout_secs` timeout.
- `"threads"` runs the same jobs inside a Rayon pool with `n_jobs = 1` per job and produces bit-identical predictions. `worker_timeout_secs` is rejected in thread mode because Rust threads cannot be killed safely on timeout.

## Output profiles and files

Configure output weight under `"output"`:

| Profile | Root files | Per-run files (`runs/<dataset>/<run_id>/`) | Typical use |
| --- | --- | --- | --- |
| `minimal` | `results.csv`, `manifest.json`, `attempts.jsonl`, `splits/` | None (no `runs/` folder created) | Large sweeps needing only metrics |
| `standard` (default) | Same root files | `result.json`, `predictions.csv` | Day-to-day experiments and analysis |
| `full` | Same root files | `result.json`, `predictions.csv`, `per_gen.csv`, `model.json` | Archival studies, convergence plots, model reload checks |

Override individual flags on top of any profile: `save_result_json`, `save_predictions`, `save_per_gen`, `per_gen_stride` (keeps gen `0`, every `k`-th gen, and the final gen), `per_gen_precision` (default `6` significant digits), `predictions_precision` (default `null` for lossless `f64` scores), `save_model`, `validate_reloaded_model`, `compact_json` (`true` by default; cuts 2,000-gen GSGP `model.json` by roughly 3x with bit-exact reload), `shard_by_dataset` (`true` by default), and `write_summary_csv` (`true` by default).

### Reading outputs

- `results.csv` holds one flat row per run with all summary metrics, model size, depth, wall time, and status (`COMPLETED`, `INVALID_METRICS`, `CONFIGURATION_MISMATCH`, `TIMEOUT`, `OUT_OF_MEMORY`, `FAILED`). Open it directly in Python, R, or Excel.
- `splits/` stores verified train/test index JSON files with SHA-256 hashes, created once before workers start and reused across methods.
- `attempts.jsonl` appends every attempt without overwriting prior failures.
- Re-running a campaign with `resume: true` skips completed runs whose `config_hash`, `split_hash`, and `execution_params_hash` match. If parameters changed or an existing `result.json` is corrupt, the runner records `CONFIGURATION_MISMATCH` without overwriting disk evidence.

## CLI reference (`slim_campaign`)

Build once in release mode:

```sh
cargo build --release --bin slim_campaign
```

Common commands:

```sh
# Write a starter config (regression | classification | regression-sweep | classification-sweep)
slim_campaign init-config --template regression-sweep --data-dir ./data --out-dir ./results/demo --config ./demo.json --output-profile minimal

# Validate a config and print expanded run counts
slim_campaign inspect-config --config configs/regression_sweep.json

# Run a single-run or campaign config (auto-detected)
slim_campaign run --config configs/regression_slim.json
slim_campaign run --config configs/regression_sweep.json --workers 6 --mode multiprocess

# Check live progress from manifest.json and attempts.jsonl
slim_campaign status --out-dir ./results/regression_sweep
```

Run `slim_campaign <subcommand> --help` for all flags.
