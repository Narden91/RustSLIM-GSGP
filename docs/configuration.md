# Single-run parameters

Edit [config.json](../config.json) and run `cargo run --release -- config.json`. Use the [classification example](../configs/classification_slim.json) for a binary target. Unknown keys fail validation.

## Data and objective

| Field | Value |
| --- | --- |
| `schema_version` | 1 |
| `dataset`, `data_dir`, `dataset_path` | [Dataset name and location](datasets.md). An explicit path takes precedence. |
| `output_dir`, `splits_dir` | Results directory and optional shared split directory |
| `task`, `objective` | Regression (default task) accepts `rmse`, `mse`, `mae`, `mae_int` or `r2`. Use `binary_classification` with `balanced_sigmoid_rmse`, `sigmoid_rmse`, `log_loss` or `balanced_log_loss`. |
| `sigma` | Positive sigmoid slope, default 1. Omit for regression. |
| `split_strategy` | `random` for regression. Classification accepts `stratified` (default) or `random`. |
| `test_fraction`, `split_seed` | Holdout fraction between 0 and 1, default 0.3. Seed defaults to 42. |
| `model_seed` | Integer or `null` (default) to derive it from the run key |

The solver maximizes `r2` and minimizes the other objectives. `mae_int` rounds predictions to integers before computing absolute error.

## Evolution

| Field | Default | Meaning |
| --- | --- | --- |
| `pop_size`, `n_iter` | 100, 1000 | Individuals (at most 10,000,000) and generations |
| `n_jobs` | 1 | Solver threads |
| `elitism`, `n_elites` | true, 1 | Retain the best individuals. When `elitism` is true, `n_elites` must be at least 1 and smaller than `pop_size`. |
| `tournament_size` | 2 | Candidates per tournament |
| `initializer`, `init_depth` | `rhh`, 6 | Ramped half-and-half, `grow` or `full`. Depth range 2 to 20. |
| `prob_const` | 0.2 | Probability of a constant terminal |
| `tree_functions` | `["add", "subtract", "multiply", "divide"]` | Allowed operators |
| `tree_constants` | `[2, 3, 4, 5, -1]` | Constant terminals (may be empty when `erc_range` is set) |
| `grow_terminal_prob` | `null` | Optional terminal probability in `(0, 1)` for `Grow` trees (set `0.5` on high-dimensional datasets to avoid 3-node stump collapse) |
| `erc_range` | `null` | Optional `[lo, hi]` interval for continuous Ephemeral Random Constants instead of `tree_constants` |
| `gp_covariant_parsimony` | `false` | Poli & McPhee scale-free parsimony pressure (valid for `gp` only) |
| `slim_step_strategy` | `uniform` | SLIM step sizing: `uniform`, `fitted`, or `fitted_with_replacement` (additive `SLIM+` with `rmse` or `mse` only) |
| `slim_informed_deflate` | `false` | Evaluate up to 2 candidate block removals during SLIM deflate and keep the better one (`slim` only) |
| `precision` | `f64` | Working numerical precision during search: `f64` (default, omitted from serialized JSON so default hashes stay unchanged) or `f32` (32-bit evaluation and semantic storage with `f64` fitness reduction) |

## Algorithm

Set `algorithm.type` to `slim`, `gsgp` or `gp`. Put method settings inside `algorithm`.

- SLIM defaults to `version` of `SLIM+SIG2`. Choose `+` or `*` with `SIG2`, `SIG1` or `ABS`. Inflation probability `p_inflate` defaults to 0.2 and `copy_parent` to true. In binary classification with `ms_upper <= 1.0`, prefer `+` variants because multiplicative factors `1 + ms * delta` stay strictly positive and cannot flip raw score signs; on large-scale unscaled regression targets, either scale `ms_upper` and raise `max_depth` for `+` variants or use `*` variants.
- SLIM `max_depth` defaults to 15. Use `null` for no limit. A finite limit must reach `init_depth + 6` unless `allow_shallow_max_depth` is true. Then it must reach `init_depth`. Shallow caps (such as `10`) keep models compact (~70 nodes) but restrict block count to `4–7` blocks and can underfit larger datasets.
- SLIM and GSGP share mutation step bounds `ms_lower` and `ms_upper` (0 and 1). Keep `reconstruct` true to export a model.
- GSGP defaults to crossover probability `p_xo` of 0 and `clamp_semantics` of `true` (clamping intermediate semantic vectors to `[-1e12, 1e12]` across all DAG evaluators; set `false` for v0.2.0 unclamped behavior). Choose `mutator` from `standard_two_trees` (default), `product_two_trees`, `standard_one_tree` or `product_one_tree`. On small binary datasets, pair GSGP with `early_stopping` to curb overfitting and sigmoid saturation.
- GP defaults to `max_depth` of 17, `p_xo` of 0.8, `parsimony_coefficient` of 0.0 (linear size penalty added for minimization or subtracted for maximization), and `lexicographic_parsimony` of `false` (breaks tournament ties within `1e-12` by smaller node count). With a finite `max_depth`, crossover retries when a child exceeds the limit. If every retry fails, it copies the parents. On noisy regression datasets, use lexicographic parsimony and validation early stopping to guard against rare unseen-test division spikes. See [campaign insights](campaign-insights.md) for v0.3.0 vs. v0.4.0 benchmarks.

## Early stopping

Set optional fields in `early_stopping` (all disabled by default):

| Field | Default | Meaning |
| --- | --- | --- |
| `validation_fraction` | `null` | Fraction in `(0.0, 0.5]` held out internally from the training rows before SMOTE and feature scaling (stratified for binary classification, uniform for regression). Requires `reconstruct: true` for SLIM and GSGP. |
| `patience` | `null` | Stop after this many consecutive generations (`>= 1`) without monitored improvement. |
| `min_delta` | `0.0` | Minimum improvement (`>= 0.0`, finite) required to reset the patience counter. |
| `target_fitness` | `null` | Finite monitored fitness threshold that stops evolution once reached (checked from generation 0). |

When validation data is active, early stopping monitors validation fitness and restores the best validation elite at termination; otherwise it monitors training fitness.

With `scale_targets`, give `min_delta` and `target_fitness` in the original target units (squared units for `mse`). The runner converts them before evolution. They have no unit for `r2`.

## Preprocessing

Set these fields in `preprocessing`.

- `scale_features` defaults to false. The scaler fits training rows (or internal sub-training rows when validation early stopping is enabled) and transforms all partitions.
- `scale_targets` defaults to false (regression only; incompatible with `mae_int`). Fits a [`TargetScaler`](rust.md) strictly on training/sub-training targets, evolves in zero-mean unit-variance space, and converts predictions, training objectives and `validation_fitness` back to original target units for `result.json`, `per_gen.csv` and `predictions.csv`. A saved `model.json` still predicts standardized targets; use the `target_scaler` in `result.json` to convert them. Recommended for `SLIM+` and `GSGP` on unscaled large-magnitude regression targets.
- For binary classification, `encode_minority_as_one` defaults to false. Enable it to label the less frequent class 1 using the full dataset before the split.
- `imbalance_treatment` defaults to `none`. For classification, `smote` adds minority samples to the training set only. `smote_k_neighbors` defaults to 5.
- `threshold_strategy` defaults to `fixed_zero_five` (`score > 0.0`). For binary classification, set `youden` to fit a maximum-margin Youden threshold strictly on validation scores (when `early_stopping.validation_fraction` is set) or un-SMOTEd training rows (`0..n_train`), saved to `result.json` as `decision_threshold`.

## Output

The default `standard` profile saves `result.json`, `split.json`, `predictions.csv` and `per_gen.csv`. The `full` profile also saves and checks the model when reconstruction is enabled. Choose `minimal` to skip per-run files by default.

Set `output.per_gen_stride` to record fewer generations. Generation 0 and the final generation are always included when history is enabled. Set `output.save_per_gen` to `false` to skip history.

For binary classification, find the training and test confusion matrices in `result.json`. See [result files and output settings](results.md).

## Commands

Use the [CLI](cli.md) executable on your path or replace `flora` with `cargo run --release --`.

```sh
# Write a sweep config with generation history
flora init-config --template regression-sweep --data-dir ./data/regression --out-dir ./results/demo --config ./demo.json

# Validate a config and print expanded run counts
flora inspect-config --config configs/regression_sweep.json

# Run one experiment or a sweep
flora run --config configs/regression_slim.json
flora run --config configs/regression_sweep.json --workers 6 --mode multiprocess

# Run one experiment and dataset slice while sharing a common splits directory
flora inspect-config --config configs/regression_sweep.json --experiment slim_regression --dataset airfoil --primary-experiment-only
flora run --config configs/regression_sweep.json --experiment slim_regression --dataset airfoil --primary-experiment-only --splits-dir ./results/splits --out-dir ./results/slim_airfoil

# Check live progress from manifest.json and attempts.jsonl
flora status --out-dir ./results/campaigns/regression_sweep

# Compute descriptive statistics and paired Wilcoxon + Holm-Bonferroni tables (optionally select --metric)
flora analyze ./results/campaigns/regression_sweep
flora analyze ./results/campaigns/regression_sweep --metric test_r2

# Print CLI version
flora --version
```

Run `flora <subcommand> --help` for all flags.
