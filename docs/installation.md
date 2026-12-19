# Installation

## Add the crate to a Rust project

The [manifest](../Cargo.toml) declares Rust 1.80 as the minimum version. For an application next to the repository, add this entry under `[dependencies]` in your application's `Cargo.toml`.

```toml
slim_gsgp = { path = "../RustSLIM-GSGP" }
```

Adjust the path to match your checkout. The default `datasets` feature embeds the benchmark files. Run the [Rust example](../README.md#fit-a-model-in-rust) with `cargo run --release` in your application.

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
