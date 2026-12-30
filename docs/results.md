# Results

Start with `result.json` for one run or `results.csv` for a sweep. Check the run status before comparing metrics.

The [README comparison](../README.md#how-inflation-affects-error-and-model-size) comes from a [separate study](plotting.md). Its interquartile ranges describe variation across model seeds on one split. They do not measure variation across train/test splits.

## Per-run files

The supplied configs set `output_dir` to `./results` and `output.numbered_runs` to `true`. Runs are grouped by dataset, method, and (for SLIM) filesystem-safe variant slug (`plus_abs`, `plus_sig1`, `plus_sig2`, `mul_abs`, `mul_sig1`, `mul_sig2`). Each leaf folder has its own sequence of `run_<NNN>_<split_seed>` directories.

```text
results/
  concrete_strength/
    slim/
      plus_sig2/
        index.csv
        run_001_42/
          result.json
          split.json
          per_gen.csv
          model.json
        run_002_42/
          result.json
          split.json
          per_gen.csv
          model.json
    gp/
      run_001_42/
        result.json
        split.json
        per_gen.csv
  campaigns/
    repeat_slim/
      results.csv
      manifest.json
      attempts.jsonl
      campaign_config.json
      experiment_run_map.json
  splits/
```

For standalone runs, open `index.csv` in the method or variant folder. It lists each standalone fit, its seeds, test score and folder. For sweeps, open `campaigns/<campaign_name>/results.csv`. Its `artifact_dir` paths start at `output_dir`. Both modes share the folder sequence. The output settings control which files appear.

| File | Contents |
| --- | --- |
| `result.json` | Train and test metrics (including binary `log_loss` and `brier_score`), optional `target_scaler`, optional `decision_threshold`, early-stopping metadata (`early_stopped`, `stop_reason`, `best_generation`, `validation_fitness`), model size, timings, environment, seeds, `dataset_sha256`, and hashes |
| `split.json` | Train and test row indices, split seed, sample count and SHA-256 split hash |
| `predictions.csv` | Test rows with sample IDs, targets and predictions |
| `per_gen.csv` | Training objective, test metrics, model size and elapsed time by generation. Errors are in original target units. |
| `model.json` | Model for reuse and optional reload checks |

To repeat a standalone run, save the `config` object from `result.json` as a JSON file. A numbered standalone run always gets a new folder. Repeating the same settings keeps the same seeds. Use the same data, row order and working directory.

## Binary classification confusion matrices

Open `result.json` and read `metrics.train.confusion` for the training set or `metrics.test.confusion` for the held-out test set. Each object contains four counts.

| Actual class | Predicted 0 | Predicted 1 |
| --- | --- | --- |
| 0 | `tn` (true negatives) | `fp` (false positives) |
| 1 | `fn_` (false negatives) | `tp` (true positives) |

The positive class is 1. Under the default `fixed_zero_five` strategy, a raw score above zero predicts 1 and a score of zero predicts 0. Under `preprocessing.threshold_strategy: "youden"`, `sigmoid(sigma * score) > decision_threshold` predicts 1, where `decision_threshold` is fit on validation or un-SMOTEd training rows and saved in `result.json`. `metrics.train` and `metrics.test` also include proper scoring rules (`log_loss` and `brier_score`) evaluated at the configured `sigma`. Check `minority_encoding` for the original label mapping when you enable minority encoding. The training counts cover the original training rows before oversampling.

## Generation history

The standard and full profiles write `per_gen.csv` at the end of each run. The default stride of 1 records initialization (generation 0) and every generation through `n_iter`. A run with 100 generations has 101 data rows.

Each row reports the elite's training objective, two test metrics, node count, depth, mean population size in nodes and elapsed time. Regression uses RMSE and R². Binary classification uses ordinary and class-balanced sigmoid RMSE.

Test evaluation adds work each generation. Use a separate validation set for model selection. Choosing the best generation from test scores biases the final evaluation.

On resume, the runner checks the generation sequence against the requested stride. Missing or incomplete histories cause the affected fits to run again. Set `output.save_per_gen` to `false` to skip history.

## Plot the final SLIM tree

Run the [plot script](../scripts/plot_tree.py) from the repository root with Python 3.9 or later. Replace `run_001_42` with the folder you want to inspect.

```sh
python scripts/plot_tree.py "results/concrete_strength/slim/plus_sig2/run_001_42"
```

Open `tree.svg` beside `model.json` in a browser. Zoom in to inspect each branch. Hover over a constant or mutation step to see its full value. The script also accepts a path to `model.json` or `result.json`. Use `-o figure.svg` to choose another output file.

Block 1 contains the base expression. Each later block contains a mutation, its input trees in order and the step on the right. Variables start at `x0`. The footer uses the model's node count, which includes operations that the diagram groups into a single mutation symbol.

For other SLIM runs, set `algorithm.reconstruct`, `output.save_model` and `output.validate_reloaded_model` to `true`. In `result.json`, check that `model_summary.model_path` points to `model.json` and `model_summary.reloaded_match` is `true`. This confirms that the saved model reproduced the test predictions.

The script reads all six SLIM variants. It needs the ordered blocks in `model.json`. If an older run saved only metrics, repeat it with model export enabled.

## Output settings

Set `output.profile` in the [configuration](configuration.md). Explicit fields override the profile, including when you select a profile on the command line.

| Profile | Per-run files |
| --- | --- |
| `minimal` | None. A standalone run prints metrics without a result file. |
| `standard` (default) | Result, split, predictions and generation history |
| `full` | All five files with a model reload check |

- Set `save_result_json`, `save_predictions`, `save_per_gen` or `save_model` individually. Model export requires reconstruction. `validate_reloaded_model` compares predictions after reload.
- `per_gen_stride` defaults to 1. A stride of 10 keeps generation 0, every tenth generation and the final generation.
- `per_gen_precision` defaults to 6 significant digits. `predictions_precision` defaults to `null` for full precision. Both accept integers from 1 to 17.
- Set `compact_json` to `false` to pretty-print `model.json` and large JSON files. The default is `true`.
- Set `write_summary_csv` to `false` to omit the CSV index. The default is `true`.
- If you omit `numbered_runs` or set it to `false`, the runner keeps the original layout. It writes to `runs/<dataset>/<run_id>/` or `runs/<run_id>/` with `shard_by_dataset: false`. Campaign files stay at the output root. Use the original settings to resume these campaigns.
- Numbered runs ignore `shard_by_dataset`. A run with all per-run files disabled creates no run folder.

## Sweep files

Each [sweep](sweeps.md) saves its settings in `campaign_config.json` and run memberships in `experiment_run_map.json`. The summary `results.csv` has one row per run unless you disable `write_summary_csv`: 21 columns for regression or 32 columns for binary classification (including `test_log_loss` and `test_brier_score`), plus `artifact_dir` when `numbered_runs` is enabled. See `manifest.json` for run status and `attempts.jsonl` for retry history.

Running `slim_campaign analyze <campaign_dir> [--metric <name>]` (or calling `summarize_campaign` / `summarize_campaign_metric` in Rust) writes two statistical files:

- `analysis.json` (`CampaignAnalysis`): per-group `SampleSummary` distributions (`n`, `min`, `median`, `max`, `mean`, `std_sample`, `iqr`, `ci95_low`, `ci95_high`), pairwise comparisons on the selected primary metric (`test_rmse` for regression, `test_balanced_accuracy` for binary classification by default), `split_aggregated_pairwise` (per-split median pairing when multiple model seeds share splits), `friedman` (tie-corrected Friedman $\chi^2_F$, Iman-Davenport $F_{ID}$, Nemenyi CD, and per-method average ranks / wins / ties / losses), `per_dataset` group summaries, and `secondary_metrics` (`test_r2` and `test_mae` for regression; `test_roc_auc`, `test_log_loss`, and `test_brier_score` for binary classification).
- `analysis.csv`: 12 columns (`group_a`, `group_b`, `metric`, `higher_is_better`, `n_pairs`, `n_nonzero`, `w_stat`, `p_value`, `p_adjusted`, `rank_biserial`, `median_diff`, `significant_05`) for the selected primary metric.

When pooling regression sweeps across datasets with different target scales, use `--metric test_r2` (or inspect `secondary_metrics` in `analysis.json`), paired Wilcoxon metrics (`p_adjusted`, `rank_biserial`), and medians/IQRs rather than raw pooled `test_rmse` means. In binary classification, inspect `train_saturation_share`, `test_log_loss`, and `test_brier_score` alongside `test_balanced_accuracy` to catch overconfident small-dataset models. See [campaign-insights.md](campaign-insights.md) for empirical `v0.3.0` vs. `v0.4.0` benchmarks.

Both run types cache shared split indices in `splits/` (unless you set `splits_dir`) and write `split.json` inside each run folder whenever per-run files are enabled.

## Reproducibility

The same seed, settings, program version and CPU give bit-identical results for any number of threads. Runs that use a sigmoid (the SIG variants, GSGP and classification) can differ by a few units in the last place between CPUs with and without AVX2+FMA.

For the `+` SLIM variants, the stored training fitness can differ from `predict()` in the last bits. A deflate subtracts the removed block from the cached sum instead of adding the remaining blocks again. After 32 such deflates the sum is recomputed exactly.

A new program version can change results. Resume does not compare version numbers. The execution hash includes a results revision, which a release raises when it changes the results of an unchanged configuration. Resume then reports older runs as `CONFIGURATION_MISMATCH`. Start a fresh output directory after such an upgrade, or pass `--no-resume` to run the fits again.
