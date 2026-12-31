# Experiment sweeps

Start with the [regression sweep](../configs/regression_sweep.json) or [classification sweep](../configs/classification_sweep.json). Inspect the number of runs first.

```sh
cargo run --release -- inspect-config --config configs/regression_sweep.json
cargo run --release -- configs/regression_sweep.json
```

## Settings

Use `campaign_name`, an optional `description`, `task`, `data_dir` and `output_dir`. The top level also accepts `schema_version`, `splits_dir`, `split_strategy`, [preprocessing](configuration.md#preprocessing) and [output](results.md) settings.

| Block | Fields |
| --- | --- |
| `defaults` | `pop_size`, `n_iter`, `elitism`, `n_elites`, `tournament_size`, `test_fraction`, `prob_const`, `tree_functions`, `tree_constants`, `initializer`, `early_stopping`, `grow_terminal_prob`, `erc_range`, `precision` |
| Method settings in `defaults` | `ms_lower`, `default_ms_upper`, `default_p_inflate`, `default_slim_max_depth`, `default_gp_max_depth`, `gp_p_xo`, `gp_parsimony_coefficient`, `gp_lexicographic_parsimony`, `gp_covariant_parsimony`, `gsgp_p_xo`, `gsgp_mutator`, `gsgp_clamp_semantics`, `slim_step_strategy`, `slim_informed_deflate`, `copy_parent`, `reconstruct_slim`, `reconstruct_gsgp`, `allow_shallow_max_depth` |
| Each entry in `experiments` | `id`, optional `description`, `method`, `datasets`, `objectives`, `split_seeds`, `clamp_init_depth_to_max` |
| Grid axes | `model_seeds`, `init_depths`, `max_depths`, `slim_variants`, `p_inflates`, `ms_uppers`, `sigmas`, `imbalance_treatments` |
| Experiment overrides | `pop_size_override`, `n_iter_override`, `reconstruct_override`, `preprocessing_override`, `early_stopping_override` |

Choose `slim`, `gsgp` or `gp`. Include only axes that apply to the method and task. Set `clamp_init_depth_to_max` to cap each initial depth at the corresponding maximum. SLIM depth limits still apply.

`pop_size_override` and `n_iter_override` must be at least 1. A sweep can have at most 10,000,000 grid runs. When `elitism` is true, `n_elites` must stay smaller than `pop_size_override`. `reconstruct_override` cannot be false for `gp`. Two experiments that share a run must resolve to the same execution settings, or validation fails.

Set `defaults.precision` to `"f64"` (default, omitted from serialized JSON to keep default execution hashes unchanged) or `"f32"` (32-bit evaluation and semantic storage with `f64` fitness reduction). Runs with `"f32"` get distinct execution hashes and do not collide with `"f64"` runs on resume.

## Repeat a model or change the split

Run the [20-fit example](../configs/repeat_slim.json) with `cargo run --release -- configs/repeat_slim.json`. It sets `split_seeds` to `[42]` and `model_seeds` to the integers 1 through 20.

| Question | Split seeds | Model seeds | Fits per setting |
| --- | --- | --- | ---: |
| How much does training vary on the same rows? | `[42]` | 1 through 20 | 20 |
| How much does the split matter for one model seed? | `[42, 43, 44]` | `[1]` | 3 |
| How do both vary? | `[42, 43, 44]` | 1 through 20 | 60 |

List each seed explicitly in the JSON array. The runner pairs each split seed with every model seed. If `model_seeds` is empty or absent, the runner derives one model seed for each grid point. Check the count with `inspect-config` before a large sweep.

Under `results/campaigns/repeat_slim/`, use `results.csv` to find each run by its two seeds and relative folder path. Folder numbers record allocation order. Use the seed columns to identify repeats.

Shared runs execute once. With `--primary-experiment-only`, only the first experiment that lists a shared run can select it.

## Execution

`execution.mode` defaults to `multiprocess` with `workers` set to 4. Set `worker_timeout_secs` only for this mode. Choose `threads` for one process. Each run uses one solver thread. `enforce_single_thread_workers` defaults to `true`.

`max_retries` defaults to 0. With `resume` enabled by default, repeat the command to reuse matching completed runs with the required files. If an existing run ID has a different execution or split hash, the runner reports `CONFIGURATION_MISMATCH`. Restore the settings or use a fresh output directory. A filtered run applies the same check to the finished rows of the other experiments. After you restore the settings, repeat the filter that produced those rows. Use a fresh output directory after a data change. See [CLI filters](cli.md).

## Run files

Use the `artifact_dir` column in the numbered sweep's `results.csv` to locate each run. The path starts at `output_dir`. With the default `standard` profile, open `per_gen.csv` for the elite's progress and `result.json` for final metrics. Binary classification results include training and test confusion matrices.

If a previous sweep lacks the history required by the current output settings, resume reruns those fits. See [generation history and output profiles](results.md#output-settings).

## Statistical analysis

After a sweep finishes (under any output profile: `minimal`, `standard`, or `full`), run `flora analyze <campaign_dir> [--metric <name>]` to write `analysis.json` and `analysis.csv`. It groups completed runs by method and variant, pairs observations by `(dataset, split_seed)`, and computes descriptive summaries (`median`, `IQR`, `mean`, `std_sample`, Student-$t$ 95% CI), paired Wilcoxon signed-rank tests with rank-biserial effect size and Holm-Bonferroni adjustment, `split_aggregated_pairwise` (per-split median pairing when multiple model seeds share splits), a tie-corrected `friedman` / Iman-Davenport omnibus rank test with Nemenyi CD, and `per_dataset` summaries. `analysis.json` also includes automatic `secondary_metrics` (`test_r2` and `test_mae` for regression; `test_roc_auc`, `test_log_loss`, and `test_brier_score` for binary classification).

## Practical insights from v0.3.0 → v0.4.0 full sweeps

Full 35-dataset sweeps (`16` regression × `3` splits, `19` binary classification × `3` splits; see [campaign-insights.md](campaign-insights.md)) led directly to the `v0.4.0` fixes now enabled in the bundled sweep configs:

- **Zero-leakage regression target scaling (`preprocessing.scale_targets: true`)**: Eliminated additive step-size starvation on large-scale regression targets (`airfoil`, `diabetes`, `concrete_strength`), lifting `SLIM+SIG2` median `test_r2` from `-0.1360` to `+0.4390` (#1 overall) and `GSGP` from `+0.1523` to `+0.3788`.
- **Additive SLIM + deeper depth caps in binary classification**: Replacing sign-locked `SLIM*SIG2` (`ms_upper <= 1.0`) with additive `SLIM+SIG1`/`SLIM+SIG2` and raising `default_slim_max_depth` from `10` to `25` eliminated the depth bottleneck (`SLIM+SIG1` reached `0.7299` median balanced accuracy and `0.8063` AUC with no significant gap vs. GSGP; additive SLIM won `11/19` datasets). `inspect-config` now warns if `SLIM*` is used in classification with `ms_upper <= 1.0`.
- **Validation early stopping + GP lexicographic parsimony**: Eliminated GP test blow-ups (pooled mean RMSE `2.84e8` → `155.09`, max test/train ratio `8.88e6x` → `2.54x`), cut GSGP classification overfitting gap nearly 4× (`+0.124` → `+0.033`), slashed GSGP high saturation from `5/57` to `0/57`, and shrank GSGP DAGs by `6.5–12×`.
- **Multi-metric analysis (`--metric test_r2`) & numeric-index header fix**: Fixed CSV header auto-detection for integer column-index headers (`bioavailability`, `ld50`, `ppb`) and added scale-invariant `test_r2` and binary calibration metrics automatically in `analysis.json`.
