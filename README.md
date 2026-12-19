# RustSLIM-GSGP

Fit symbolic models for regression and binary classification in Rust. Use the `slim_gsgp` crate in an application or run experiments with the `slim_campaign` command.

[Install](docs/installation.md) · [Rust API](docs/rust.md) · [Command line](docs/cli.md) · [Example figures](docs/figures/captions.md) · [MIT license](LICENSE)

SLIM-GSGP starts with an expression tree. Inflation adds a block to the model, and deflation removes one. You can [inspect each block](docs/figures/model_blocks.pdf) and measure how much it changes prediction error.

The crate also implements [genetic programming](examples/gp.rs) (GP) and [geometric semantic genetic programming](examples/gsgp.rs) (GSGP).

## Run an experiment

Run either command from the repository root with Rust and Cargo installed.

```sh
# Predict concrete strength
cargo run --release -- config.json

# Run binary classification
cargo run --release -- configs/classification_slim.json
```

The [starter configuration](config.json) writes `result.json` under `results/slim/runs/concrete_strength/<run_id>/`. See [results](docs/results.md) for metrics and saved models.

## Fit a model in Rust

After you [add the local crate](docs/installation.md), put this example in your application's `src/main.rs`. It uses the [concrete study](docs/plotting.md) settings and reserves 30% of the rows for testing.

```rust
use slim_gsgp::datasets::load_concrete_strength;
use slim_gsgp::fitness::rmse;
use slim_gsgp::slim::{slim, SlimConfig};
use slim_gsgp::utils::train_test_split;

fn main() -> slim_gsgp::Result<()> {
    let data = load_concrete_strength()?;
    let (x_train, x_test, y_train, y_test) =
        train_test_split(&data.x, &data.y, 0.3, true, 0)?;
    let config = SlimConfig {
        seed: 74,
        pop_size: 100,
        n_iter: 200,
        init_depth: 4,
        ms_upper: 15.0,
        p_inflate: 0.5,
        ..SlimConfig::default()
    };
    let model = slim(&x_train, &y_train, None, None, &config)?;
    let predictions = model.predict(&x_test)?;
    println!("Test RMSE: {:.2} MPa", rmse(&y_test, &predictions));
    Ok(())
}
```

The [SLIM example](examples/slim.rs) shows how to use a separate validation split and print the model's expression trees.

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
