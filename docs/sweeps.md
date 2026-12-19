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
| `defaults` | `pop_size`, `n_iter`, `elitism`, `n_elites`, `tournament_size`, `test_fraction`, `prob_const`, `tree_functions`, `tree_constants`, `initializer` |
| Method settings in `defaults` | `ms_lower`, `default_ms_upper`, `default_p_inflate`, `default_slim_max_depth`, `default_gp_max_depth`, `gp_p_xo`, `gsgp_p_xo`, `gsgp_mutator`, `copy_parent`, `reconstruct_slim`, `reconstruct_gsgp`, `allow_shallow_max_depth` |
| Each entry in `experiments` | `id`, optional `description`, `method`, `datasets`, `objectives`, `split_seeds` |
| Grid axes | `init_depths`, `max_depths`, `slim_variants`, `p_inflates`, `ms_uppers`, `sigmas`, `imbalance_treatments` |
| Experiment overrides | `pop_size_override`, `n_iter_override`, `reconstruct_override`, `preprocessing_override` |

Choose `slim`, `gsgp` or `gp`. Include only axes that apply to the method and task. Set `clamp_init_depth_to_max` to cap each initial depth at the corresponding maximum. SLIM depth limits still apply.

`pop_size_override` and `n_iter_override` must be at least 1. When `elitism` is true, `n_elites` must stay smaller than `pop_size_override`. `reconstruct_override` cannot be false for `gp`. Two experiments that share a run must resolve to the same execution settings, or validation fails.

The runner combines axis values and derives a model seed for each run. Shared runs execute once. With `--primary-experiment-only`, only the first experiment that lists a shared run can select it.

## Execution

`execution.mode` defaults to `multiprocess` with `workers` set to 4. Set `worker_timeout_secs` only for this mode. Choose `threads` for one process. Each run uses one solver thread. `enforce_single_thread_workers` defaults to `true`.

`max_retries` defaults to 0. With `resume` enabled by default, repeat the same command to skip matching completed runs. If the settings of a completed run change, resume does not run it again. The run gets the status `CONFIGURATION_MISMATCH` and keeps its old results. Restore the settings or use a fresh output directory. Use a fresh output directory after a data change. See [CLI filters](cli.md) and [result files](results.md).
