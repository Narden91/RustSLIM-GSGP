# RustSlimGSGP

`RustSlimGSGP` (crate `slim_gsgp`) implements Standard Genetic Programming (GP), Standard Geometric Semantic Genetic Programming (GSGP), and all six variants of SLIM-GSGP (`SLIM+SIG2`, `SLIM*SIG2`, `SLIM+SIG1`, `SLIM*SIG1`, `SLIM+ABS`, `SLIM*ABS`) in pure Rust. The core algorithms follow DALabNOVA's [`slim_gsgp`](https://github.com/DALabNOVA/slim) and target Rust `1.80+` (edition 2021) with five dependencies (`rand`, `rand_chacha`, `rayon`, `serde`, `serde_json`).

On 1 thread, `slim_gsgp` runs 17.6x to 327.5x faster than Python `slim_gsgp 0.1.10` and up to 1,048x faster on 4 threads, using 6.7 to 19.6 MB of peak RAM instead of 617 to 680 MB. Fixed-tree `f64` evaluations match Python `float64` within `8.9e-16` (11 of 14 checks bit-exact), and multi-threaded runs match single-threaded runs bit-for-bit. Beyond regression, the crate supports binary classification (`SigmoidRmse`, `BalancedSigmoidRmse`, stratified splits, train-only scaling and SMOTE, ROC AUC, average precision, balanced accuracy, MCC), JSON config files, OS multiprocessing campaigns, model simplification with exact leave-one-block-out ablation, and Search Trajectory Networks (STNs).

## Quick start

Add `slim_gsgp` to `Cargo.toml`:

```toml
[dependencies]
slim_gsgp = { path = "path/to/RustSLIM-GSGP" }

# Omit the 16 bundled benchmark datasets (3.39 MB):
# slim_gsgp = { path = "path/to/RustSLIM-GSGP", default-features = false }
```

### Option 1: run from a JSON config file

Starter configs sit in `configs/` and run directly against the bundled files in `data/`:

```rust
use slim_gsgp::{run_from_config_file, Result};

fn main() -> Result<()> {
    let output = run_from_config_file("configs/regression_slim.json")?;
    println!("{output:?}");
    Ok(())
}
```

Or run the same file from the `slim_campaign` binary:

```sh
cargo run --release --bin slim_campaign -- run --config configs/regression_slim.json
cargo run --release --bin slim_campaign -- run --config configs/classification_sweep.json
```

### Option 2: call an algorithm directly in Rust

```rust
use slim_gsgp::datasets::load_concrete_strength;
use slim_gsgp::{format_slim_tree, rmse, slim, train_test_split, FormatOptions, Result, SlimConfig};

fn main() -> Result<()> {
    let data = load_concrete_strength()?;
    let (x_tr, x_te, y_tr, y_te) = train_test_split(&data.x, &data.y, 0.3, true, 0)?;

    let cfg = SlimConfig {
        pop_size: 100,
        n_iter: 200,
        init_depth: 4,
        max_depth: Some(15),
        ms_upper: 15.0,
        p_inflate: 0.5,
        ..SlimConfig::default()
    };

    let elite = slim(&x_tr, &y_tr, Some(&x_te), Some(&y_te), &cfg)?;
    let preds = elite.predict(&x_te)?;
    println!("Test RMSE: {:.4}", rmse(&y_te, &preds));
    println!("{}", format_slim_tree(&elite, &FormatOptions::default())?);
    Ok(())
}
```

Standard GP (`gp`, `GpConfig`), Standard GSGP (`gsgp`, `GsgpConfig`), per-generation observers (`slim_with_observer`, `gp_with_observer`, `gsgp_with_observer`), binary classification objectives (`FitnessMetric::balanced_sigmoid_rmse`, `FitnessMetric::sigmoid_rmse`), portable JSON model save/load, and CSV parsing (`datasets::load_csv_file`) follow the same pattern. See `examples/` for runnable Rust demos.

## Config files and multiprocessing

`slim_campaign` runs single jobs and multi-experiment parameter grids in parallel across persistent single-threaded OS worker processes (with a bit-exact Rayon thread fallback). It pre-builds shared train/test splits, deduplicates identical runs across experiments, logs every attempt in `attempts.jsonl`, writes a flat `results.csv` summary table, and resumes interrupted campaigns safely.

Output volume is controlled by three presets in `"output"`:

| Profile | Written files | Notes |
| --- | --- | --- |
| `minimal` | `results.csv`, `manifest.json`, `attempts.jsonl`, `splits/` | No `runs/` folder; lightest footprint |
| `standard` | Root files + `runs/<dataset>/<run_id>/{result.json, predictions.csv}` | Default for general use |
| `full` | Standard + `per_gen.csv`, compact `model.json`, reload check | Full provenance and convergence curves |

See [docs/configuration.md](docs/configuration.md) for the full JSON schema, preprocessing options, output toggles, and CLI flags.

## Experiment bundles and figures

For explainability studies and Search Trajectory Networks, `ExperimentDir` writes one directory per study:

```text
results/<experiment_name>/
├── manifest.json   # Study metadata, dataset baselines, and artifact paths
├── metrics/        # Summary CSV/JSON, per-run STN CSV, and convergence CSV
├── models/         # Model JSON, readable tree report, DOT, and ablation JSON
├── stn/            # Genotype/Phenotype STN JSON and Graphviz DOT
└── plots/          # PDF/PNG figures and captions.md
```

Run the bundled study example and plot its outputs with `matplotlib`, `numpy`, and `scipy`:

```sh
cargo run --release --example experiment -- --out results/slim_study
cargo run --release --example experiment -- --summary --out results/slim_study
python scripts/plot_experiment.py results/slim_study --palette A --venue a4
```

`scripts/plot_experiment.py` supports four colorblind-tested palettes (`--palette A|B|C|D`), standard journal column widths (`--venue a4|nature|cell|elsevier|ieee|plos|springer`), Type 42 vector PDF and 600 dpi PNG output, and writes `plots/captions.md`. Use `ExperimentDir::open` to read saved summaries back in Rust.

![Decomposed SLIM+SIG2 block structure, cumulative RMSE vs mean baseline, and exact leave-one-block-out test ablation on ConcreteStrength](figures/fig4_slim_explainability.png)

*Figure 4 ([PDF](figures/fig4_slim_explainability.pdf)). **a**, `SLIM+SIG2` model on `ConcreteStrength` (70/30 split, `n_train = 704`, `n_test = 301`, `seed = 74`, `n_iter = 200`, `init_depth = 4`, `max_depth = 15`, `ms in [0, 15]`, `p_inflate = 0.5`; 11 blocks, 137 nodes, depth 15) with simplified expressions and named features. **b**, Cumulative train and test RMSE (`20.93` to `11.79 MPa` on test vs `15.99 MPa` from predicting the training mean) and exact LOO test `ΔRMSE`. Removing any single delta block raises held-out test RMSE (`+0.30` to `+3.85 MPa`); `Δ3` has the largest LOO effect (`+3.85 MPa`) despite raising intermediate prefix RMSE (`16.47` to `19.15 MPa`).*

![Genotype network of search paths and paired per-seed distributions for P(inflate) = 0.2 and 0.7 on EfficiencyHeating with max_depth = None](figures/fig5_genotype_stn.png)

*Figure 5 ([PDF](figures/fig5_genotype_stn.pdf)). **a**, Genotype network, an exact Search Trajectory Network (`LocationMode::Genotype`), on `EfficiencyHeating` (70/30 split, `n_train = 538`, `n_test = 230`, `n = 15` paired seeds `1..=15`, `SLIM+SIG2`, `pop_size = 100`, `n_iter = 150`, `init_depth = 6`, `max_depth = None`, `ms in [0, 5]`, `elitism = true`, `copy_parent = true`): 1,939 nodes, 1,928 improving edges, and 11 shared generation-0 starts. P(inflate) is the `p_inflate` setting. The best model reaches `2.74` train (`2.80` test) RMSE at 62 blocks under P(inflate) = 0.7. **b**, Paired per-seed distributions (two-sided Wilcoxon signed-rank test, `zero_method = "zsplit"`): P(inflate) = 0.7 reduces the deflate share (`7.6%` vs `14.3%`, p = 6.1×10⁻⁵) and trades 4.1x larger models (`62.0` vs `15.0` blocks, p = 6.5×10⁻⁴) for 21% lower test RMSE (`3.32` vs `4.23`, p = 8.5×10⁻⁴); every seed beats the `9.79` test RMSE of predicting the training mean.*

## Benchmarks against Python `slim_gsgp`

![End-to-end wall-clock speedups and inference latency comparing RustSlimGSGP against Python slim_gsgp across 11 benchmark cases](figures/fig1_speedup.png)

*Figure 1 ([PDF](figures/fig1_speedup.pdf)). **a**, End-to-end solve plus test-prediction wall-clock speedup (`Python / Rust`, log scale) across nine 1-thread and two 4-thread cases. **b**, Median test inference latency (`elite.predict`, log scale); Rust's topological GSGP crossover DAG evaluator runs 351x faster on `gsgp_xo_predict`.*

| Case | Algorithm | Dataset | Jobs | Rust (ms) | Python (ms) | Speedup | Predict Speedup | Rust RSS (MB) | Python RSS (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gp_ppb_1t` | `StandardGP` | `ppb` | 1 | 5.02 | 1,182.27 | 235.49x | 189.24x | 6.73 | 617.36 |
| `gp_parkinson_1t` | `StandardGP` | `parkinson_total_UPDRS` | 1 | 146.23 | 5,729.90 | 39.18x | 46.77x | 11.14 | 618.82 |
| `gp_parkinson_4t` | `StandardGP` | `parkinson_total_UPDRS` | 4 | 85.93 | 17,653.64 | 205.44x | 63.06x | 12.30 | 623.05 |
| `gsgp_ppb_1t` | `StandardGSGP` | `ppb` | 1 | 22.69 | 7,430.66 | 327.46x | 150.31x | 9.66 | 619.75 |
| `gsgp_airfoil_1t` | `StandardGSGP` | `airfoil` | 1 | 94.08 | 7,396.11 | 78.62x | 65.00x | 10.86 | 627.38 |
| `slim_sig2_ppb_1t` | `SLIM+SIG2` | `ppb` | 1 | 12.10 | 3,478.24 | 287.55x | 85.97x | 9.24 | 618.91 |
| `slim_sig2_concrete_1t` | `SLIM+SIG2` | `concrete_strength` | 1 | 27.90 | 3,424.12 | 122.74x | 77.92x | 10.82 | 627.10 |
| `slim_sig2_parkinson_1t` | `SLIM+SIG2` | `parkinson_total_UPDRS` | 1 | 244.61 | 4,299.45 | 17.58x | 16.07x | 19.04 | 666.65 |
| `slim_sig2_parkinson_4t` | `SLIM+SIG2` | `parkinson_total_UPDRS` | 4 | 65.91 | 69,089.54* | 1,048.29x* | 12.33x* | 19.61 | 680.01* |
| `slim_abs_airfoil_1t` | `SLIM*ABS` | `airfoil` | 1 | 18.10 | 2,520.99 | 139.27x | 99.88x | 10.79 | 621.91 |
| `gsgp_xo_predict` | `StandardGSGP` | `airfoil` | 1 | 6.10 | 309.23 | 50.68x | 351.42x | 9.57 | 620.61 |

*Isolated child-process medians over 3 seeds on an Intel Core Ultra 9 285H (`--release`, `f64` vs Python `slim_gsgp 0.1.10` CPU `float32`); `examples/benchmark.rs` reproduces every Rust column. `*` denotes a seed-1 Python measurement (direct seed-1 ratio: `492.37x`).*

![Deterministic operator parity and 15-seed test RMSE distributions comparing RustSlimGSGP against Python slim_gsgp](figures/fig2_equivalence.png)

*Figure 2 ([PDF](figures/fig2_equivalence.pdf)). **a**, Maximum absolute error across 10 fixed-tree checks against Python `float64` (all `<= 8.9e-16`) and 4 internal Rust checks (`n_jobs = 1` vs `4` and JSON roundtrips; all `0.0`). **b**, Test RMSE across `n = 15` seeds on identical splits (Mann-Whitney U `p = 0.06`–`0.87`).*

![Per-process peak working set across 11 cases and total multi-thread process-tree memory on Parkinson](figures/fig3_memory.png)

*Figure 3 ([PDF](figures/fig3_memory.pdf)). **a**, Single-process peak working set across all 11 cases (`6.73`–`19.61 MB` Rust vs `617.36`–`680.01 MB` Python parent). **b**, Total OS process-tree working set at 4 threads on Parkinson (`12.3 MB` Rust GP and `19.6 MB` Rust SLIM vs `3,041 MB` across 6 Python `joblib` processes).*

## Implementation notes

Trees evaluate iteratively in reverse Polish notation over 256-element tiles so deep models never blow the call stack. On `x86_64`, runtime CPU detection enables AVX2+FMA kernels for `sigmoid`, `SigmoidRmse`, and `BalancedSigmoidRmse`, plus SSE4.1 for `mae_int`. SLIM additive deflate updates semantics in `O(N)` time with periodic exact refolds and magnitude guards, while `Weak`-keyed per-block and per-DAG caches keep per-generation elite test evaluation fast on deep SLIM and GSGP models. All file writes go through atomic temp-file renames, and `serde_json`'s `float_roundtrip` feature keeps serialized `f64` weights bit-exact across reloads.

Compared to Python `slim_gsgp 0.1.10`, this crate also fixes symmetric `[-1e12, 1e12]` clamping, exact `pop_size` in `InitializerKind::Full`, raw evaluation in 1-tree GSGP `predict`, closed top bins in `niche_entropy`, a bounded GP depth-retry cap, constant-target `r2_score = 1.0`, exact GSGP mutation node/depth counts, and immutable config structs.

## Repository layout

```text
configs/                # Self-contained JSON configs for regression, classification, and sweeps
docs/
└── configuration.md    # JSON schema, output profiles, and slim_campaign CLI guide
src/
├── lib.rs              # Crate root exports
├── types.rs            # Matrix, Dataset, SlimError, enums, clamp constants
├── functions.rs        # Protected arithmetic, clamping, scalar and AVX2+FMA sigmoid
├── fitness.rs          # RMSE, MSE, MAE, MAE-int, R2, SigmoidRmse, BalancedSigmoidRmse
├── classification.rs   # Splits, StandardScaler, SMOTE, binary/regression metrics, SHA-256
├── run_config.rs       # Validated JSON single-run and campaign config schemas
├── campaign.rs         # Multiprocessing and threaded batch runner, manifest, results.csv
├── bin/slim_campaign.rs # Command-line runner for JSON configs
├── diversity.rs        # Rosca niche entropy and K-tiled SIMD semantic diversity
├── selection.rs        # Tournament, distinct-parent, and NaN-safe elite selection
├── utils.rs            # Train/test split, input validation, cached Rayon pools
├── fs_io.rs            # Atomic file writes and bounded BOM-safe JSON readers
├── logger.rs           # Buffered CSV generation logs and verbose reporting
├── tree/               # Iterative RPN ExprNode, initializers, operators, serde
├── datasets/           # Delimited numeric parser and 16 bundled benchmarks
├── algorithms/         # Shared cache/scratch pool plus GP, GSGP, and SLIM engines
├── explain/            # Simplifier, infix/LaTeX/tree/DOT formatters, LOO ablation
├── stn/                # Trajectory capture, Genotype/Phenotype STN graph, JSON/DOT
└── experiment.rs       # ExperimentDir bundles (manifest, CSV/JSON, models, STNs)
scripts/
└── plot_experiment.py  # Manuscript-style figure generator
```

## Tests and examples

```sh
# Full test suite (297 tests with datasets; 291 without)
cargo test --all-features
cargo test --no-default-features

# Examples, benchmarks, and config CLI
cargo run --release --example slim
cargo run --release --example gp
cargo run --release --example gsgp
cargo run --release --example experiment -- --out results/slim_study
cargo run --release --example benchmark
cargo run --release --bin slim_campaign -- inspect-config --config configs/regression_sweep.json
```

## License and citations

Licensed under the MIT License (see [`LICENSE`](LICENSE)). Algorithm designs and bundled benchmark datasets follow DALabNOVA's MIT-licensed [`slim_gsgp`](https://github.com/DALabNOVA/slim).

```bibtex
@inproceedings{rosenfeld2025slimgsgp,
  author    = {Liah Rosenfeld and Davide Farinati and Diogo Rasteiro and Gloria Pietropolli and Karina Brotto Rebuli and Sara Silva and Leonardo Vanneschi},
  title     = {Slim\_gsgp: A Python Library for Non-Bloating GSGP},
  booktitle = {Genetic and Evolutionary Computation Conference (GECCO '25)},
  year      = {2025},
  publisher = {ACM},
  pages     = {9},
  doi       = {10.1145/3712256.3726398}
}

@article{Vanneschi2025,
  author    = {Vanneschi, Leonardo and Farinati, Davide and Rasteiro, Diogo and Rosenfeld, Liah and Pietropolli, Gloria and Silva, Sara},
  title     = {{Exploring Non-bloating Geometric Semantic Genetic Programming}},
  booktitle = {{Genetic Programming Theory and Practice XXI}},
  pages     = {237--258},
  year      = {2025},
  publisher = {Springer},
  doi       = {10.1007/978-981-96-0077-9_12}
}

@inproceedings{Vanneschi2024,
  author    = {Vanneschi, Leonardo},
  title     = {{SLIM\_GSGP}: The Non-bloating Geometric Semantic Genetic Programming},
  booktitle = {Genetic Programming (EuroGP 2024)},
  year      = {2024},
  publisher = {Springer Nature Switzerland},
  pages     = {125--141}
}
```
