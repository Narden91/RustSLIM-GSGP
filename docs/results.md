# Results

Start with `result.json` for one run or `results.csv` for a sweep. Check the run status before comparing metrics.

The [README comparison](../README.md#how-inflation-affects-error-and-model-size) comes from a [separate study](plotting.md). Its interquartile ranges describe variation across model seeds on one split. They do not measure variation across train/test splits.

## Per-run files

The default path is `<output_dir>/runs/<dataset>/<run_id>/`. The [starter](../config.json) saves only `result.json` there.

| File | Contents |
| --- | --- |
| `result.json` | Train and test metrics, validation, model size, timings, environment, seeds and hashes |
| `predictions.csv` | Test rows with sample IDs, targets and predictions |
| `per_gen.csv` | Training objective, test metrics, model size and elapsed time by generation |
| `model.json` | Model for reuse and optional reload checks |

To repeat a standalone run, save the `config` object from `result.json` as a JSON file. Change `output_dir` to keep the previous results. Use the same data, row order and working directory.

## Output settings

Set `output.profile` in the [configuration](configuration.md). Explicit fields override the profile, including when you select a profile on the command line.

| Profile | Per-run files |
| --- | --- |
| `minimal` | None. A standalone run prints metrics without a result file. |
| `standard` (default) | Result and predictions |
| `full` | All four files with a model reload check |

- Set `save_result_json`, `save_predictions`, `save_per_gen` or `save_model` individually. Model export requires reconstruction. `validate_reloaded_model` compares predictions after reload.
- `per_gen_stride` defaults to 1. A stride of 10 keeps generation 0, every tenth generation and the final generation.
- `per_gen_precision` defaults to 6 significant digits. `predictions_precision` defaults to `null` for full precision. Both accept integers from 1 to 17.
- `compact_json`, `shard_by_dataset` and `write_summary_csv` default to `true`. Disable sharding to place run directories directly under `runs/`.

## Sweep files

Each [sweep](sweeps.md) saves its settings in `campaign_config.json` and run memberships in `experiment_run_map.json`. The summary CSV has one row per run unless you disable `write_summary_csv`. See `manifest.json` for run status and `attempts.jsonl` for retry history.

Both run types save split indices in `splits/` unless you set `splits_dir`.

## Reproducibility

The same seed, settings, program version and CPU give bit-identical results for any number of threads. Runs that use a sigmoid (the SIG variants, GSGP and classification) can differ by a few units in the last place between CPUs with and without AVX2+FMA.

For the `+` SLIM variants, the stored training fitness can differ from `predict()` in the last bits. A deflate subtracts the removed block from the cached sum instead of adding the remaining blocks again. After 32 such deflates the sum is recomputed exactly.

A new program version can change results. Start a fresh output directory after an upgrade, because resume does not compare program versions.
