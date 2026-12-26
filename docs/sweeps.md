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
| `defaults` | `pop_size`, `n_iter`, `elitism`, `n_elites`, `tournament_size`, `test_fraction`, `prob_const`, `tree_functions`, `tree_constants`, `initializer`, `early_stopping` |
| Method settings in `defaults` | `ms_lower`, `default_ms_upper`, `default_p_inflate`, `default_slim_max_depth`, `default_gp_max_depth`, `gp_p_xo`, `gsgp_p_xo`, `gsgp_mutator`, `copy_parent`, `reconstruct_slim`, `reconstruct_gsgp`, `allow_shallow_max_depth` |
| Each entry in `experiments` | `id`, optional `description`, `method`, `datasets`, `objectives`, `split_seeds`, `clamp_init_depth_to_max` |
| Grid axes | `model_seeds`, `init_depths`, `max_depths`, `slim_variants`, `p_inflates`, `ms_uppers`, `sigmas`, `imbalance_treatments` |
| Experiment overrides | `pop_size_override`, `n_iter_override`, `reconstruct_override`, `preprocessing_override` |

Choose `slim`, `gsgp` or `gp`. Include only axes that apply to the method and task. Set `clamp_init_depth_to_max` to cap each initial depth at the corresponding maximum. SLIM depth limits still apply.

`pop_size_override` and `n_iter_override` must be at least 1. When `elitism` is true, `n_elites` must stay smaller than `pop_size_override`. `reconstruct_override` cannot be false for `gp`. Two experiments that share a run must resolve to the same execution settings, or validation fails.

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

`max_retries` defaults to 0. With `resume` enabled by default, repeat the command to reuse matching completed runs with the required files. If an existing run ID has a different execution or split hash, the runner reports `CONFIGURATION_MISMATCH`. Restore the settings or use a fresh output directory. Use a fresh output directory after a data change. See [CLI filters](cli.md).

## Run files

Use the `artifact_dir` column in the numbered sweep's `results.csv` to locate each run. The path starts at `output_dir`. With the default `standard` profile, open `per_gen.csv` for the elite's progress and `result.json` for final metrics. Binary classification results include training and test confusion matrices.

If a previous sweep lacks the history required by the current output settings, resume reruns those fits. See [generation history and output profiles](results.md#output-settings).

## Statistical analysis

After a sweep finishes (under any output profile: `minimal`, `standard`, or `full`), run `slim_campaign analyze <campaign_dir>` to write `analysis.json` and `analysis.csv`. It groups completed runs by method and variant, pairs observations by `(dataset, split_seed)`, and computes descriptive summaries (`median`, `IQR`, `mean`, `std_sample`, Student-$t$ 95% CI) plus two-sided Wilcoxon signed-rank tests with rank-biserial effect size and Holm-Bonferroni adjustment.
