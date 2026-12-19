# Datasets

Use commas or whitespace between numeric columns. Put the target last. The reader treats a first row with nonnumeric fields as a header.

| Task | Directory | Example |
| --- | --- | --- |
| Regression | [data/regression](../data/regression/) | [concrete_strength](../configs/regression_slim.json) |
| Binary classification | [data/classification](../data/classification/) | [breast_cancer](../configs/classification_slim.json) |

Set `dataset` to the file stem and `data_dir` to its directory. The reader tries `.csv` before `.txt`. A single run also accepts `dataset_path`, which takes precedence. Keep `dataset` as a short name without path separators.

If neither file exists, the reader checks the task subdirectory. This keeps `"data_dir": "./data"` valid for the 16 bundled datasets.

The bike-sharing example omits the `dteday` index. Its `casual` and `registered` columns sum to the target. Remove both in a separate CSV before you use it to forecast total demand.

Paths start at the working directory. Use a new dataset name and output directory if the rows, labels or features change. Split files store row indices, so row order matters.

For classification, include both classes. Use labels 0 and 1 or enable [minority encoding](configuration.md#preprocessing).

## Run a local SLIM_ACM_TELO experiment

Supply `data/SLIM_ACM_TELO/hill.csv` locally. Git ignores this directory. For a bundled dataset, use [breast_cancer](../configs/classification_slim.json).

From the repository root, check the settings and run the [short classification example](../configs/classification_telo.json).

```sh
cargo run --release -- inspect-config --config configs/classification_telo.json
cargo run --release -- configs/classification_telo.json
```

The example preserves labels 0 and 1 and reserves 30% of rows for a stratified test set.
It uses seed 42 for both the split and the model. Find results under `results/classification_telo/`.

To try another CSV, change `dataset` to its file stem. Check for repeated feature vectors first.
The split assigns rows independently of duplicate groups, so identical inputs can appear in both sets.
