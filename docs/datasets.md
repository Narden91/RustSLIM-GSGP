# Datasets

Use commas or whitespace between numeric columns. Put the target last. The reader treats a first row with nonnumeric fields as a header. It also treats a first row of at least four consecutive integers starting at 0 or 1 as column numbers, even if one number is skipped before the last column (`0,1,2,4`). If your first data row looks like that, add a header line.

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

The cleaned classification files (including `hill.txt`) are available in `data/classification/`.
Use tab-separated numbers without a header and put the binary label last. Remove any same-name CSV because it takes precedence.
For a crate-embedded dataset, use [breast_cancer](../configs/classification_slim.json).

The benchmark excludes incomplete rows, keeps one copy of each numeric row and excludes both labels when identical inputs have conflicting labels.
These exclusions change class frequencies. Report results separately from runs on the original datasets.

From the repository root, check the settings and run the [short classification example](../configs/classification_telo.json).

```sh
cargo run --release -- inspect-config --config configs/classification_telo.json
cargo run --release -- configs/classification_telo.json
```

The example preserves labels 0 and 1 and reserves 30% of rows for a stratified test set.
It uses seed 42 for both the split and the model. Find results under `results/hill/slim/plus_sig2/run_001_42/`.
Open `result.json` for the [training and test confusion matrices](results.md#binary-classification-confusion-matrices). Open `per_gen.csv` for [generation history](results.md#generation-history).

To try another TXT file, change `dataset` to its file stem. The example uses a random stratified split.
For evaluation, keep Musk conformations from the same molecule together and respect time order for EEG and Ozone.
Use the original Hill and SPECT partitions to compare against published splits.
