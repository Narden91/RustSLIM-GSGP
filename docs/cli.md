# Command line

Run from the project directory.

```sh
cargo run --release -- config.json
cargo run --release -- inspect-config --config configs/regression_sweep.json
```

For repeated runs, build once with `cargo build --release --bin slim_campaign`. Use `.\target\release\slim_campaign.exe` on Windows or `./target/release/slim_campaign` on Linux and macOS.

| Command | Purpose |
| --- | --- |
| `--version` / `-V` | Print the `slim_campaign` crate version and exit. |
| `init-config` | Write a template. Choose `regression`, `classification`, `regression-sweep` or `classification-sweep`. |
| `inspect-config --config FILE` | Validate settings, count runs, and print non-blocking diagnostic warnings without training. |
| `run --config FILE` | Run a [single experiment](configuration.md) or [sweep](sweeps.md). A positional JSON path also works. |
| `run-single --config FILE` | Accept only a single experiment. |
| `status --out-dir DIR` | Read sweep progress. |
| `analyze <campaign_dir> [--out-dir DIR] [--metric NAME]` | Compute grouped descriptive summaries (`median`, `IQR`, `mean`, `std`, 95% CI), paired Wilcoxon + Holm-Bonferroni tests (plus `split_aggregated_pairwise` when multiple model seeds share splits), Friedman / Iman-Davenport omnibus rank tests, per-dataset breakdowns, and automatic secondary metrics, writing `analysis.json` and 12-column `analysis.csv`. Also accepts `--campaign-dir DIR`. |

Use `--out-dir`, `--splits-dir` or `--output-profile` with `run` to override the corresponding settings. Sweep runs also accept `--workers`, `--mode`, `--no-resume` and `--timeout-secs`.

The `--output-profile` flag selects the base profile. Explicit `output` fields in the config still take precedence. With `standard` or `full`, look for `per_gen.csv` in each run directory. For binary classification, the confusion matrices are in `result.json`. See [results](results.md).

To select a subset, repeat `--experiment` or `--dataset` on `inspect-config` and `run`. `--primary-experiment-only` needs at least one `--experiment`. With numbered runs, each subset updates `manifest.json` and `results.csv` under `<output_dir>/campaigns/<campaign_name>/`. Other rows stay in place unless their settings no longer match the config; those become `CONFIGURATION_MISMATCH`. You can run subsets in parallel in one output directory if they share no runs; `--primary-experiment-only` removes the overlap between experiments. Pass that campaign directory to `status --out-dir` or `analyze <campaign_dir>`. See [examples](configuration.md#commands). Use `--help` after a command for its full syntax.
