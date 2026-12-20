# RustSLIM-GSGP

Fit symbolic models for regression and binary classification with `slim_gsgp`. Train a model in Rust or run a JSON experiment with `slim_campaign`.

[Install](docs/installation.md) · [Rust API](docs/rust.md) · [Command line](docs/cli.md) · [Example figures](docs/figures/captions.md) · [MIT license](LICENSE)

See [release reproduction and performance](docs/reproduction.md), [Rust operator, scaling, and budget studies](docs/rust-study.md), and [dataset redistribution terms](docs/redistribution.md).

## Fit a model in Rust

Use Rust 1.80 or later. For a project beside this checkout, add the crate from your application directory.

```sh
cargo add slim_gsgp --path ../RustSLIM-GSGP --no-default-features
```

Copy this example into `src/main.rs` and run `cargo run --release`. It uses four row sums as targets and prints a prediction for a new row. This small run demonstrates the API. Use a held-out test set to measure accuracy.

```rust
use slim_gsgp::{slim, Matrix, SlimConfig};

fn main() -> slim_gsgp::Result<()> {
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

Each row needs one target. Keep the same feature order at prediction time. The two `None` arguments omit validation data.

For a real dataset, enable the default `datasets` feature. The [SLIM example](examples/slim.rs) splits the data, prints the model and scores the held-out test set.

## Run an experiment

Run these commands from the repository root with the default features.

```sh
# Predict concrete strength
cargo run --release -- config.json

# Run binary classification
cargo run --release -- configs/classification_slim.json
```

The [starter configuration](config.json) saves metrics, generation history and the final model in `results/concrete_strength/slim/plus_sig2/run_001_42/`. Each new run gets the next number. Open `per_gen.csv` to follow evolution. For binary classification, see the [confusion matrices](docs/results.md#binary-classification-confusion-matrices) in `result.json`.

### Repeat a fit on one split

The [20-run example](configs/repeat_slim.json) uses 20 model seeds and the same test rows for every fit.

```sh
cargo run --release -- configs/repeat_slim.json
```

Open `results/campaigns/repeat_slim/results.csv` to compare runs. The `artifact_dir` column locates each model under `results/`. Run the command again to resume. See [sweeps](docs/sweeps.md) to vary the split too.

## Choose an algorithm

| Algorithm | Model | Run from the repository root |
| --- | --- | --- |
| [Genetic programming (GP)](examples/gp.rs) | An expression tree | `cargo run --release --example gp` |
| [Geometric semantic genetic programming (GSGP)](examples/gsgp.rs) | A combination of trees built by semantic operators | `cargo run --release --example gsgp` |
| [SLIM-GSGP](examples/slim.rs) | A tree with blocks that mutation can add or remove | `cargo run --release --example slim` |

SLIM-GSGP starts with an expression tree. Inflation adds a block to the model, and deflation removes one. You can [inspect each block](docs/figures/model_blocks.pdf) and measure how much it changes prediction error.

## How inflation affects error and model size

On the heating load dataset, the higher inflation probability gave lower median test error and larger models.

| Inflation probability | Median test RMSE (IQR) | Median blocks (IQR) |
| ---: | ---: | ---: |
| 0.2 | 4.23 (3.70–4.83) | 15 (12.5–16) |
| 0.7 | 3.38 (3.28–3.70) | 62 (56.5–74) |

![Test root mean squared error over 150 generations. The dashed curve ends at 3.38 and the solid curve at 4.23.](docs/figures/fitness_by_generation.png)

Both settings used the same 15 seeds and one fixed 70/30 split. Thin lines show runs, thick lines show medians, and bands show interquartile ranges (IQR). The dotted line marks the error from predicting the training mean.

[Reproduce the study](docs/plotting.md) · [Compare model sizes](docs/figures/size_by_generation.pdf) · [Inspect paired results](docs/figures/paired_test_rmse.pdf)

## Experiment guides

| Task | Guide |
| --- | --- |
| Prepare a file or choose a benchmark | [Datasets](docs/datasets.md) |
| Set the objective, split and model parameters | [Configuration](docs/configuration.md) |
| Compare settings across runs | [Sweeps](docs/sweeps.md) |
| Read metrics or repeat a run | [Results](docs/results.md) |
