# Installation

## Add the crate to a Rust project

Use Rust 1.80 or later. Run the following command from an application beside the repository. Adjust the path for your checkout.

```sh
cargo add slim_gsgp --path ../RustSLIM-GSGP
```

The default `datasets` feature embeds the benchmark files. Seven repository examples (`slim`, `gp`, `gsgp`, `experiment`, `real_fitness`, `study`, and `benchmark`) require it; `examples/grokking.rs` builds without it. If you supply your own data, you can omit those files. Use this entry under `[dependencies]` instead of the command above.

```toml
slim_gsgp = { path = "../RustSLIM-GSGP", default-features = false }
```

Once version 0.3.0 is available on crates.io, you can install the library without a local checkout.

```sh
cargo add slim_gsgp@0.3.0
```

The [Rust quick start](../README.md#fit-a-model-in-rust) works with either feature setting. Run it with `cargo run --release` in your application.

## Run from source

Open the repository root in a terminal. Cargo builds the command on the first run.

```sh
cargo run --release -- config.json
```

## Use a prebuilt executable

If you have a release archive, extract it and open the directory that contains `config.json`. Keep the `data/` folder beside it.

| System | Command |
| --- | --- |
| Linux x86-64 | `./slim_campaign config.json` |
| Windows x64 (PowerShell) | `.\slim_campaign.exe config.json` |

The executable runs without Rust or Python. The [plot script](plotting.md) requires Python.

[Parameters](configuration.md) · [Command line](cli.md) · [Results](results.md)
