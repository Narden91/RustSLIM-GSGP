<p align="left">
  <img src="docs/assets/flora-banner.svg" alt="FLORA: Fast, low-memory genetic programming in Rust" width="420">
</p>

# FLORA

[![Crate](https://img.shields.io/badge/crate-flora--gp%20v0.7.0-orange?logo=rust)](Cargo.toml)
[![Docs](https://img.shields.io/badge/docs-docs.rs-blue?logo=docs.rs)](https://docs.rs/flora-gp)
[![Rust](https://img.shields.io/badge/rust-1.80%2B-dea584?logo=rust)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)
[![Manuscript](https://img.shields.io/badge/manuscript-ACM%20TELO%20%28in%20prep%29-6f42c1)](#citation)

**FLORA: A Fast, Low-Memory Rust Library for Genetic Programming and Search Analysis** (crate and repository `flora-gp`). Includes the JSON experiment runner (`flora`) for symbolic regression and binary classification with Standard GP, Standard GSGP, and all six SLIM-GSGP variants.

[Installation](#installation) · [Rust API](#fit-a-model-in-rust) · [Command Line](#run-an-experiment) · [Datasets](#datasets) · [Documentation](#documentation) · [Authors](#authors) · [Citation](#citation)

## Highlights

- **Three evolutionary families**: Standard GP (linear, lexicographic, and Poli & McPhee covariant parsimony, continuous ERCs, and Gaussian constant mutation), Standard GSGP (four geometric semantic mutators, topological DAG crossover, and default `[-1e12, 1e12]` semantic clamping), and all six SLIM-GSGP variants (`SLIM+SIG2`, `SLIM+SIG1`, `SLIM+ABS`, `SLIM*SIG2`, `SLIM*SIG1`, `SLIM*ABS`) with optional dimension-invariant `Grow` sampling (`TreeGrowOptions`), least-squares step fitting, in-place block replacement (`SlimStepStrategy`), and informed deflation.
- **Regression, binary classification, and calibration**: Overflow-safe `mse`, `rmse`, `mae`, `mae_int`, `r2`, `sigmoid_rmse`, `balanced_sigmoid_rmse`, `log_loss`, and `balanced_log_loss`, plus `softplus`-stabilized `log_loss_scores`, `brier_score_scores`, maximum-margin Youden threshold tuning (`optimal_threshold_youden`, `preprocessing.threshold_strategy: "youden"`), confusion matrices, stratified splits, feature scaling, minority encoding, and SMOTE oversampling.
- **Leakage-free preprocessing, early stopping, and pure-Rust statistics**: Zero-leakage feature and regression target standardization (`StandardScaler`, `TargetScaler` / `preprocessing.scale_targets`), internal stratified or uniform validation splits (`EarlyStoppingConfig`) run before SMOTE and scaling across GP, GSGP, and SLIM, paired with zero-dependency `stats` (`summarize_sample` with Student-$t$ 95% CIs, exact/asymptotic `wilcoxon_signed_rank` + rank-biserial effect size, `holm_bonferroni`, and the tie-corrected `friedman_test` with Iman-Davenport $F$ and Nemenyi CD).
- **Thread-count-invariant reproducibility**: Although GP, GSGP, and SLIM-GSGP are stochastic search methods, separating sequential `ChaCha8Rng` planning from Rayon parallel tiled evaluation (`TILE = 256`) and index-ordered assembly yields bit-for-bit identical runs across thread counts for a fixed seed on a given CPU architecture, with five runtime dependencies and runtime AVX2+FMA sigmoid / SSE4.1 `mae_int` kernels.
- **Selectable numerical precision (`Precision`)**: Uses `"precision": "f64"` (`Precision::F64`) by default and omits it from serialized JSON to keep run hashes unchanged. Setting `"precision": "f32"` (`Precision::F32`) evaluates expressions and stores semantic vectors in 32-bit `f32` and accumulates fitness reductions in `f64`, which cuts semantic memory about in half on large datasets.
- **Model inspection and Search Trajectory Networks (STNs)**: Exact IEEE-754-safe expression simplification, infix/LaTeX/DOT/tree formatters, GP and SLIM explainability with algebraic-intron-filtered feature counts (`effective_count`), exact leave-one-block-out (LOO) block ablation, and native Genotype, Phenotype, and Structural STNs.
- **Reproducible experiment runner**: Validate (with diagnostic warnings), run, slice, resume, and run multi-metric statistical analyses on single experiments or sweeps via `flora` (`--version`, `analyze --metric`) with SHA-256 dataset and split hashes, generation histories, and reloadable models.

## Installation

Requires **Rust 1.80 or later** (Edition 2021).

### Add `flora-gp` to a Rust project

The package name is `flora-gp`. In Rust code, import it as `flora`.

From an application beside a local checkout of this repository:

```sh
# Includes the default `datasets` feature (16 embedded benchmark datasets)
cargo add flora-gp --path ../flora-gp

# Omit embedded datasets when supplying your own data
cargo add flora-gp --path ../flora-gp --no-default-features
```

Or add the dependency directly in `Cargo.toml`:

```toml
[dependencies]
flora-gp = { path = "../flora-gp", default-features = false }
```

Once `0.7.0` is published on crates.io:

```sh
cargo add flora-gp@0.7.0
```

| Feature | Default | Effect |
| --- | --- | --- |
| `datasets` | Yes | Embeds 16 benchmark datasets under `flora::datasets` (15 regression, 1 binary classification). Required by 7 Cargo examples; `examples/grokking.rs` builds without it. |
| `--no-default-features` | No | Omits embedded datasets while keeping all solvers, CSV/TXT loaders, explainability, STN tools, and campaign runner. |

### Build the CLI executable

From the repository root:

```sh
cargo build --release --bin flora
```

Use `./target/release/flora` on Linux and macOS, or `.\target\release\flora.exe` on Windows. See [docs/installation.md](docs/installation.md) for full install options.

## Fit a model in Rust

### Minimal regression example

Copy this snippet into `src/main.rs` and run `cargo run --release`. It trains without external data files and predicts on a new row. Use a held-out test set to measure generalization error.

```rust
use flora::{slim, Matrix, SlimConfig};

fn main() -> flora::Result<()> {
    let x = Matrix::from_rows(&[
        vec![1.0, 2.0],
        vec![2.0, 1.0],
        vec![3.0, 4.0],
        vec![4.0, 3.0],
    ])?;
    let y = [3.0, 3.0, 7.0, 7.0];
    let config = SlimConfig {
        seed: 42,
        pop_size: 16,
        n_iter: 10,
        ..SlimConfig::default()
    };

    let model = slim(&x, &y, None, None, &config)?;
    let new_rows = Matrix::from_rows(&[vec![2.0, 4.0]])?;
    let predictions = model.predict(&new_rows)?;
    println!("Prediction = {}", predictions[0]);
    Ok(())
}
```

Each row requires one target, and prediction inputs must keep the same column order. The two `None` arguments omit validation data. For a full train/validation/test split on a bundled dataset, see [examples/slim.rs](examples/slim.rs).

### Explain a SLIM model and build a Genotype STN

Capture the elite trajectory during training, run exact leave-one-block-out ablation, and assemble a Search Trajectory Network in Rust:

```rust
use flora::{
    explain_slim_on_data, format_slim_tree, slim_with_trajectory, FitnessKind, FitnessMetric,
    FormatOptions, LocationMode, Matrix, SlimConfig, StnBuilder,
};

fn main() -> flora::Result<()> {
    let x = Matrix::from_rows(&[
        vec![1.0, 2.0],
        vec![2.0, 1.0],
        vec![3.0, 4.0],
        vec![4.0, 3.0],
    ])?;
    let y = [3.0, 3.0, 7.0, 7.0];
    let config = SlimConfig {
        pop_size: 16,
        n_iter: 10,
        seed: 74,
        ..SlimConfig::default()
    };

    let (model, trajectory) =
        slim_with_trajectory(&x, &y, None, None, &config, "SLIM+SIG2", "seed74")?;
    let opts = FormatOptions {
        feature_names: Some(&["a", "b"]),
        ..FormatOptions::default()
    };
    println!("{}", format_slim_tree(&model, &opts)?);

    let report = explain_slim_on_data(
        &model,
        &x,
        &y,
        &FitnessMetric::Builtin(FitnessKind::Rmse),
        true,
        &opts,
    )?;
    println!("Full RMSE = {:?}", report.full_fitness);

    let mut stn = StnBuilder::new(LocationMode::Genotype);
    stn.add_trajectory(&trajectory)?;
    let graph = stn.build()?;
    println!("STN nodes = {}, edges = {}", graph.metrics.n_nodes, graph.metrics.n_edges);
    Ok(())
}
```

To execute JSON configs directly from Rust, call `run_from_config_file` or `run_from_config_str`. Run `cargo doc --no-deps --open` for the local API reference, or read [docs/rust.md](docs/rust.md).

## Run an experiment

Run these commands from the repository root with the default features.

```sh
# Regression: concrete compressive strength
cargo run --release -- config.json

# Binary classification: Wisconsin breast cancer (stratified split)
cargo run --release -- configs/classification_slim.json

# Binary classification: Hill-Valley benchmark
cargo run --release -- configs/classification_telo.json
```

The [starter configuration](config.json) writes metrics, generation history, and the final model under `results/concrete_strength/slim/plus_sig2/run_001_42/`. Open `per_gen.csv` to inspect evolution, `result.json` for scores and [binary classification confusion matrices](docs/results.md#binary-classification-confusion-matrices), or plot the saved SLIM model with `python scripts/plot_tree.py <run_dir>`.

### Repeat fits and run sweeps

Use [configs/repeat_slim.json](configs/repeat_slim.json) to compare 20 model seeds on one fixed split, or run a multi-algorithm sweep with [configs/regression_sweep.json](configs/regression_sweep.json) and [configs/classification_sweep.json](configs/classification_sweep.json):

```sh
# Validate settings and count runs before executing
cargo run --release -- inspect-config --config configs/regression_sweep.json

# Run 20 repeated SLIM fits on one split (re-run the same command to resume)
cargo run --release -- configs/repeat_slim.json

# Check live progress of a sweep
cargo run --release -- status --out-dir results/campaigns/repeat_slim

# Summarize completed runs and run paired Wilcoxon + Holm-Bonferroni comparisons
cargo run --release -- analyze results/campaigns/regression_sweep
```

Open `results/campaigns/<campaign_name>/results.csv` to compare runs (`analysis.json` and `analysis.csv` hold statistical comparisons); the `artifact_dir` column points to each run folder under `results/`. See [docs/cli.md](docs/cli.md) and [docs/sweeps.md](docs/sweeps.md) for slicing flags (`--experiment`, `--dataset`, `--workers`, `--mode`) and `--version`.

## Algorithms

| Algorithm | Model structure | Example from repository root |
| --- | --- | --- |
| [Standard GP](examples/gp.rs) | Single expression tree evolved with subtree crossover and mutation | `cargo run --release --example gp` |
| [Standard GSGP](examples/gsgp.rs) | Semantic combination DAG built by geometric semantic crossover and mutation | `cargo run --release --example gsgp` |
| [SLIM-GSGP](examples/slim.rs) | Base expression tree plus bounded delta blocks added (inflate) or removed (deflate) by mutation | `cargo run --release --example slim` |

SLIM-GSGP keeps model size bounded while remaining inspectable. You can [inspect each block](docs/figures/model_blocks.pdf) and compute exact leave-one-block-out error changes via `explain_slim_on_data`.

## Datasets

Both regression and binary classification datasets live directly under `data/` and are ready to use from a repository checkout:

| Task | Directory | Available files | Crate-embedded (`datasets` feature) | Example config |
| --- | --- | --- | --- | --- |
| Regression | [data/regression/](data/regression/) | 16 datasets (`airfoil`, `bike_sharing_day`, `bioavailability`, `boston`, `concrete_slump`, `concrete_strength`, `diabetes`, `efficiency_cooling`, `efficiency_heating`, `forest_fires`, `istanbul`, `ld50`, `liver`, `parkinson_total_UPDRS`, `ppb`, `resid_build_sale_price`) | 15 (all except `liver`) | [configs/regression_slim.json](configs/regression_slim.json) |
| Binary classification | [data/classification/](data/classification/) | 19 datasets (`blood`, `breast_cancer`, `clima`, `eeg`, `fertility`, `gina`, `hill`, `ilpd`, `kc1`, `liver`, `musk1`, `ozone`, `pc1`, `pc3`, `qsar`, `retinopathy`, `scene`, `spam`, `spect`) | 1 (`breast_cancer`) | [configs/classification_slim.json](configs/classification_slim.json) |

You can also pass any whitespace- or comma-delimited numeric `.csv` or `.txt` file with the target in the last column using `data_dir` + `dataset` (or `dataset_path`). See [data/README.md](data/README.md), [docs/datasets.md](docs/datasets.md), and [docs/redistribution.md](docs/redistribution.md) for format rules, splitting advice, and third-party source attributions.

## How inflation affects error and model size

On the heating load dataset, the higher inflation probability produced lower median test error and larger models.

| Inflation probability | Median test RMSE (IQR) | Median blocks (IQR) |
| ---: | ---: | ---: |
| 0.2 | 4.23 (3.70–4.83) | 15 (12.5–16) |
| 0.7 | 3.38 (3.28–3.70) | 62 (56.5–74) |

![Test root mean squared error over 150 generations. The dashed curve ends at 3.38 and the solid curve at 4.23.](docs/figures/fitness_by_generation.png)

Both settings used the same 15 seeds and one fixed 70/30 split. Thin lines show runs, thick lines show medians, and bands show interquartile ranges (IQR). The dotted line marks the error from predicting the training mean.

[Reproduce the study](docs/plotting.md) · [Compare model sizes](docs/figures/size_by_generation.pdf) · [Inspect paired results](docs/figures/paired_test_rmse.pdf) · [Figure captions](docs/figures/captions.md)

## Documentation

| Topic | Guide |
| --- | --- |
| Release history and v0.7.0 changes | [CHANGELOG.md](CHANGELOG.md) |
| Install crate, features, and prebuilt binary | [docs/installation.md](docs/installation.md) |
| Direct Rust solvers, observers, telemetry, and memory estimates | [docs/rust.md](docs/rust.md) |
| CLI subcommands, overrides, and sweep slicing | [docs/cli.md](docs/cli.md) |
| Single-run JSON configuration fields | [docs/configuration.md](docs/configuration.md) |
| Multi-seed repeats and experiment sweeps | [docs/sweeps.md](docs/sweeps.md) |
| Output layout, confusion matrices, tree plotting, and reproducibility | [docs/results.md](docs/results.md) |
| Dataset formatting, split strategies, and Liver / TELO presets | [docs/datasets.md](docs/datasets.md) · [data/README.md](data/README.md) |
| Study figures and plotting | [docs/plotting.md](docs/plotting.md) |
| Third-party dataset attributions and redistribution terms | [docs/redistribution.md](docs/redistribution.md) |
| Contributing and engine invariants | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Authors

- **Emanuele Nardone** ([ORCID 0009-0005-8718-5435](https://orcid.org/0009-0005-8718-5435), [emanuele.nardone@uef.fi](mailto:emanuele.nardone@uef.fi)): Department of Physics and Mathematics, University of Eastern Finland, Joensuu, Finland
- **F. Fontanella** ([fontanella@unicas.it](mailto:fontanella@unicas.it)): Dipartimento di Ingegneria Elettrica e dell'Informazione, Università di Cassino e del Lazio Meridionale, Cassino, Italy; EUT+, European University of Technology, Italy
- **L. Vanneschi** (corresponding author, [vanneschi@novaims.unl.pt](mailto:vanneschi@novaims.unl.pt)): NOVA Information Management School (NOVA IMS), Universidade Nova de Lisboa, Lisboa, Portugal

## Citation

If you use FLORA (crate `flora-gp`) in academic work, cite the software and accompanying manuscript (update the venue and DOI once published):

```bibtex
@software{nardone2026flora,
  author  = {Nardone, Emanuele and Fontanella, F. and Vanneschi, L.},
  title   = {FLORA: A Fast, Low-Memory Rust Library for Genetic Programming and Search Analysis},
  year    = {2026},
  version = {0.7.0},
  note    = {Rust crate \texttt{flora-gp}; manuscript in preparation for ACM Trans. Evol. Learn. Optim.}
}
```

## License

[MIT License](LICENSE) (Copyright (c) 2026 Emanuele Nardone). Benchmark datasets carry separate upstream terms documented in [docs/redistribution.md](docs/redistribution.md).
