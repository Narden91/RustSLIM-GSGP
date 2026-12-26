# Datasets and train/test splits

Run these commands from the repository root to check the input file and train a binary classifier on the bundled breast cancer dataset.

```powershell
cargo run --release -- inspect-config --config configs/classification_slim.json
cargo run --release -- configs/classification_slim.json
```

For regression, use [configs/regression_slim.json](../configs/regression_slim.json) with the bundled concrete strength dataset.

## Prepare a dataset

Save one observation per line in `data/classification/` or `data/regression/`. Use tab-separated numbers without a header.
Put the target in the last column. For binary classification, use 0 and 1 and record what each value means.

Keep subject IDs and timestamps in a separate file with the same row order. You will need them for grouped or chronological splits.
Check for missing values and investigate repeated rows before removing any observations. Identical measurements can come from different subjects.

Copy a [configuration](../docs/configuration.md) for your task. Set `data_dir` to the input directory and `dataset` to the filename without its extension.
Choose a new `output_dir` for the experiment. Check `dataset_path` in the output of `inspect-config` because the reader prefers CSV over TXT when both exist.

## Choose a split

Choose the test set to reflect what the model will predict after training.

| Prediction task | Split |
|---|---|
| Binary outcomes for independent observations | Set `split_strategy` to `stratified`. Each class needs at least two rows. Check the minority count in each partition. |
| Continuous outcomes for independent observations | Use `random`. Check how well the training set covers the test range. |
| New subjects or molecules | Assign each group to one partition. Keep all measurements for a subject together. |
| Future observations | Train on earlier records and test on later ones. Leave a gap if observation windows overlap. |
| Comparison with a published benchmark | Follow the original partitions and preprocessing. Report any exclusions that change the sample. |

The JSON runner supports `random` and `stratified`. For other splits, prepare the row indices separately.
In Rust, call `x.select_rows(&indices)?` for each partition and select the targets in the same order.
See the [Rust example](../README.md) for model fitting and prediction.

Some local TXT files omit information you need to reconstruct a split.
Use the molecule IDs in the [Musk source files](https://archive.ics.uci.edu/dataset/74/musk+version+1) to group conformations before removing identifiers.
For [Hill](https://archive.ics.uci.edu/dataset/166/hill+valley) and [SPECT](https://archive.ics.uci.edu/dataset/95/spect+heart), start with the original train and test files.
Removing rows can shift the boundary in a combined file.

## Compare models on the same data

Reserve the test set before tuning. Use validation folds within the training set and respect the same group or time boundaries.
Fit imputation and scaling on each training fold, then apply those transformations to the validation fold.
Resample only the training rows.

For a fixed holdout, keep `split_seed` constant and vary `model_seed` to measure variation between runs.
Share `splits_dir` across models only when the data, row order, split strategy and test fraction match.
Saved indices refer to row positions. After editing a dataset, use a new split directory even if the row count stays the same.

Check that each row belongs to exactly one partition and that no group crosses the split.
Save the dataset checksum and split hash with the [run results](../docs/results.md).

## Liver experiments

Both Liver presets predict alcohol consumption. The [UCI Liver Disorders dataset](https://archive.ics.uci.edu/dataset/60/liver+disorders) provides no disease diagnosis.
Both TXT files are included in `data/regression/liver.txt` and `data/classification/liver.txt`. To recreate them from `bupa.data`, set aside column seven, the original split selector.
Keep the first occurrence of each distinct six-column row in source order. Removing four repeats leaves 341 observations.

Keep the first five predictors in source order (`mcv`, `alkphos`, `sgpt`, `sgot`, `gammagt`).
The sixth column depends on the experiment.

| Preset | File under `data/` | Target | Train / test |
|---|---|---|---:|
| [Regression](../configs/regression_liver.json) | `regression/liver.txt` | `drinks` in half-pint equivalents per day | 239 / 102 |
| [Classification](../configs/classification_liver.json) | `classification/liver.txt` | 1 if `drinks > 5`, otherwise 0 | 238 / 103 |

For classification, replace `drinks` with the label so the model cannot read the answer from its inputs.
The experimental threshold gives 85 positives and 256 negatives. It has no clinical interpretation.

Both presets use seed 42 and a 30% test fraction. Stratification rounds the test count separately for each class, which adds one test row here.
Neither preset uses the original UCI selector.
