# RustSlimGSGP

`RustSlimGSGP` (crate `slim_gsgp`) is a Rust port of DALabNOVA's Python [`slim_gsgp`](https://github.com/DALabNOVA/slim) library. It implements Standard Genetic Programming (GP), Standard Geometric Semantic Genetic Programming (GSGP), and SLIM-GSGP (Semantic Learning algorithm based on Inflate and deflate Mutation).

The crate supports all six SLIM-GSGP variants: `SLIM+SIG2`, `SLIM*SIG2`, `SLIM+SIG1`, `SLIM*SIG1`, `SLIM+ABS`, and `SLIM*ABS`. `Cargo.toml` sets `rust-version = "1.77"` (for `f64::round_ties_even`, edition 2021), verified on `rustc 1.94.1`. The crate uses five Rust dependencies and no Python or C++ runtime.

## Why RustSlimGSGP: Python vs Rust Improvements

### Performance and Memory Benchmarks

We benchmarked `slim_gsgp` (`--release`, `f64`) against upstream Python `DALabNOVA/slim` (`0.1.10`) across 11 cases on CPU.

- **Hardware and OS**: Intel Core Ultra 9 285H (16 physical and logical cores, 2,900 MHz WMI base clock), 31.43 GiB RAM, Windows 11 Home (`10.0.26300`).
- **Software**: `rustc 1.94.1` (`e408947bf`), Python 3.14.0, PyTorch `2.11.0+cu128` (CPU, `float32` default, 16 default torch threads), NumPy 2.4.0, Pandas 2.3.3, `joblib` 1.5.2, scikit-learn 1.7.2.
- **Reproducibility**: `examples/benchmark.rs` reproduces the Rust column directly. Python numbers came from a separate local script for upstream `DALabNOVA/slim` (`slim_gsgp` 0.1.10), not bundled in this crate.
- **Split and seeds**: Each dataset splits 60/20/20 into train, validation, and test sets (`p_test = 0.4`, then `0.5`, `shuffle = true`, `seed = 0`). Each case runs seeds `1, 2, 3`, except Python `slim_sig2_parkinson_4t`, which ran seed `1` only.
- **Wall time**: Dataset load and split finish before the timer starts. `Total` sums algorithm wall time (`log_level = 0`, `verbose = false`, `test_elite = true`) and `elite.predict(x_test)` wall time. The table reports median times and mean root mean squared error (RMSE) on the test set.
- **Memory**: Peak Resident Set Size (RSS) records Win32 `GetProcessMemoryInfo` `PeakWorkingSetSize` in MiB (`bytes / 1,048,576`; table units use MB) for each isolated child process after exit.
- **Shared settings**: All cases use `initializer = rhh`, `elitism = true`, `n_elites = 1`, and `tournament_size = 2`. GSGP and SLIM use `ms` in `[0, 1]`, `prob_const = 0.2`, and `copy_parent = true`; GP uses `prob_const = 0.0`. Trees use `tree_functions = [add, subtract, multiply, divide]` and `tree_constants = [2, 3, 4, 5, -1]`.
- **Case parameters**: `gp_*` uses `pop_size = 100`, `n_iter = 50`, `init_depth = 6`, `max_depth = 17`, `p_xo = 0.8`. `gsgp_ppb_1t` and `gsgp_airfoil_1t` use `pop_size = 100`, `n_iter = 100`, `init_depth = 8`, `p_xo = 0.0`, `reconstruct = true`. `gsgp_xo_predict` uses `pop_size = 50`, `n_iter = 10`, `init_depth = 4`, `p_xo = 0.5`, `reconstruct = true`. `slim_*` uses `pop_size = 100`, `n_iter = 100`, `init_depth = 6`, `max_depth = 15`, `p_inflate = 0.2`, `reconstruct = true`.

| Case | Algorithm | Dataset | Jobs | Rust Total (ms) | Python Total (ms) | Speedup | Rust Predict (ms) | Python Predict (ms) | Predict Speedup | Rust Peak RSS (MB) | Python Peak RSS (MB) | Rust RMSE | Python RMSE |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gp_ppb_1t` | `StandardGP` | `ppb` | 1 | 12.24 | 1,182.27 | 96.60x | 0.0047 | 0.4731 | 100.66x | 6.72 | 617.36 | 38.85 | 29.36 |
| `gp_parkinson_1t` | `StandardGP` | `parkinson_total_UPDRS` | 1 | 451.97 | 5,729.90 | 12.68x | 0.0307 | 0.8792 | 28.64x | 7.63 | 618.82 | 11.14 | 11.48 |
| `gp_parkinson_4t` | `StandardGP` | `parkinson_total_UPDRS` | 4 | 227.36 | 17,653.64 | 77.65x | 0.0363 | 0.8766 | 24.15x | 7.85 | 623.05 | 11.14 | 11.48 |
| `gsgp_ppb_1t` | `StandardGSGP` | `ppb` | 1 | 52.20 | 7,430.66 | 142.35x | 0.1722 | 16.2936 | 94.62x | 6.70 | 619.75 | 31.79 | 37.64 |
| `gsgp_airfoil_1t` | `StandardGSGP` | `airfoil` | 1 | 370.67 | 7,396.11 | 19.95x | 0.5395 | 14.4624 | 26.81x | 6.75 | 627.38 | 39.52 | 31.53 |
| `slim_sig2_ppb_1t` | `SLIM+SIG2` | `ppb` | 1 | 25.54 | 3,478.24 | 136.21x | 0.0256 | 0.9801 | 38.29x | 6.72 | 618.91 | 37.35 | 38.25 |
| `slim_sig2_concrete_1t` | `SLIM+SIG2` | `concrete_strength` | 1 | 100.18 | 3,424.12 | 34.18x | 0.0999 | 1.9792 | 19.81x | 5.48 | 627.10 | 24.42 | 22.12 |
| `slim_sig2_parkinson_1t` | `SLIM+SIG2` | `parkinson_total_UPDRS` | 1 | 241.74 | 4,299.45 | 17.79x | 0.2010 | 1.7932 | 8.92x | 11.02 | 666.65 | 11.63 | 10.89 |
| `slim_sig2_parkinson_4t` | `SLIM+SIG2` | `parkinson_total_UPDRS` | 4 | 389.45 | 69,089.54* | 177.40x* | 0.2164 | 1.5478* | 7.15x* | 12.16 | 680.01* | 11.63 | 10.24* |
| `slim_abs_airfoil_1t` | `SLIM*ABS` | `airfoil` | 1 | 37.21 | 2,520.99 | 67.74x | 0.0058 | 0.5993 | 103.33x | 5.80 | 621.91 | 33.10 | 33.86 |
| `gsgp_xo_predict` | `StandardGSGP` | `airfoil` | 1 | 9.80 | 309.23 | 31.54x | 0.0829 | 8.8557 | 106.82x | 5.49 | 620.61 | 68.60 | 70.87 |

Benchmark notes:

- **`*` Seed-1-only Python measurement**: For `slim_sig2_parkinson_4t`, Python ran seed `1` only (`69,089.54 ms`), while Rust ran all three seeds (`1, 2, 3`). The `177.40x*` speedup divides Python cold seed `1` by the 3-seed Rust median (`389.45 ms`). The seed-1-to-seed-1 total speedup is `222.92x` (`69,089.54 ms / 309.93 ms`), and predict speedup is `10.78x` (`1.5478 ms / 0.1436 ms`).
- **Multi-thread behavior (`n_jobs = 4`)**: Rayon speeds up `gp_parkinson_4t` by `1.99x` over `gp_parkinson_1t` (`227.36 ms` vs `451.97 ms`). Single-threaded `slim_sig2_parkinson_1t` already runs at `2.42 ms` per generation (`241.61 ms` solve across 100 generations), so 4-thread synchronization likely adds cost (`389.45 ms`). Python slows down on both 4-thread cases, likely due to `joblib` inter-process serialization. Python GP slows by `3.08x`; Python SLIM slows by `16.07x` (seed `1` at 4 threads vs 3-seed median at 1 thread).
- **Process memory**: Rust Rayon threads share one process, so Peak RSS (`5.48`–`12.16 MB`) covers all threads. Python parent RSS (`617.36`–`680.01 MB`) is `55.92x`–`114.34x` higher than Rust. For `n_jobs = 4`, Python also spawns four `joblib` workers (about `630 MB` each) plus a resource tracker (about `43 MB`).
- **Precision and RMSE**: Rust computes in `f64` with `ChaCha8Rng`. Python casts datasets to PyTorch `float32` and draws from Python, NumPy, and Torch random number generators (RNGs). Distinct RNG streams yield different search paths and small RMSE differences across three seeds. Fixed-tree parity tests in `tests/test_parity.rs` match Python `float64` golden outputs within `1e-12`.

### Architectural and Engineering Improvements

- **Contiguous column-major `Matrix`**: Each feature column sits in one contiguous `f64` slice. Terminal evaluation borrows `x.col(i)` with zero copies and avoids per-node PyTorch tensor dispatch.
- **`Arc`-shared SLIM block semantics**: Individuals share semantic vectors and structural blocks through `Arc`. Inflate and deflate mutations clone `O(size)` `Arc` pointers instead of full tensor copies via `torch.stack`.
- **Shared GSGP DAG with linear prediction and iterative drop**: Reconstructible GSGP trees form a directed acyclic graph (DAG) of `Arc<GsgpNode>` nodes. `GsgpTree::predict` runs an iterative topological pass in `O(|DAG|)` time instead of `O(2^G)` recursion. It evicts each cached parent vector once all dependent nodes read it, which bounds cache RAM to the active frontier. Iterative `Drop` on `GsgpNode` and `ExprNode` prevents call-stack overflow on chains past 3,000 generations and depth-5,000 trees.
- **Safe flat JSON serialization**: `save_to_file` and `load_from_file` use `serde_json` instead of Python `dill` pickles, so file loads never run arbitrary code. Expression trees serialize as flat arrays of prefix tokens, verified at depth 5,000 past `serde_json`'s default depth limit of 128. GSGP DAGs serialize as indexed node tables, and deserialization rejects corrupted shapes, cycles, and mismatched operators.
- **Deterministic in-process parallelism**: Rayon evaluates individuals on threads inside one process without `joblib` worker forks (about `630 MB` per worker). For a fixed seed, `n_jobs = 4` matches `n_jobs = 1` bit-for-bit.
- **Minimal dependencies and optional datasets**: The crate depends on five crates (`rand`, `rand_chacha`, `rayon`, `serde`, `serde_json`). The default `datasets` feature embeds 16 benchmark datasets (`3.39 MB`). Disable it with `default-features = false` (or `--no-default-features`) for lean builds.

### Upstream Python Bugs Fixed

1. **`slim_gsgp/initializers/initializers.py` (`full`)**: `range(2, init_pop_size + 1)` built `pop_size - 1` trees. Rust `InitializerKind::Full` builds `pop_size` trees.
2. **`slim_gsgp/algorithms/GSGP/representations/tree.py` (`Tree.predict`)**: Applied `torch.sigmoid` to random trees on 1-tree mutators, which disagreed with training semantics. Rust `GsgpTree::predict` evaluates 1-tree mutators on raw tree outputs.
3. **`slim_gsgp/algorithms/GSGP/representations/tree_utils.py` (`apply_tree`)**: Clamped binary outputs to `[-1e12, 1e13]` due to an extra zero. Rust clamps all GP, GSGP, and SLIM binary nodes symmetrically to `[-1e12, 1e12]` (`CLAMP_MIN..=CLAMP_MAX`).
4. **`slim_gsgp/utils/diversity.py` (`niche_entropy`)**: Computed `len(ind) - 1` on nested tuples and used strict `<` on the final bin, which dropped maximum-size trees. Rust uses actual node counts and a closed final bin `[lo, max]`.
5. **`slim_gsgp/algorithms/GP/gp.py` and `slim_gsgp/algorithms/SLIM_GSGP/slim_gsgp.py`**: Python GP ran unbounded `while` retries on tight `max_depth` limits. Rust caps retries at 64 and keeps the parent if none fit. In Python SLIM's inflate max-depth fallback (`slim_gsgp.py:416-441`, `456-480` -> `mutators.py:467`), `copy_parent = False` with `size == 1` calls `random.randint(1, 0)`. The deflate branch inflates instead when `size == 1`; Rust copies the parent in the inflate fallback.
6. **`slim_gsgp/main_slim.py` (and `main_gp.py` / `main_gsgp.py`)**: All three functions mutate module-level config dictionaries and write settings CSV files even when `log_level = 0`. Only `main_slim.py:292` hardcodes `log/slim_settings.csv`; `main_gp.py` and `main_gsgp.py` write `<log_path>_settings.csv`. Rust takes immutable config structs (`&SlimConfig`, `&GpConfig`, `&GsgpConfig`) and writes CSV logs only when `log_path` is `Some(...)` and `log_level != LogLevel::None`.

## Quick Start

### Dependency Setup

Add `slim_gsgp` to `Cargo.toml`:

```toml
[dependencies]
slim_gsgp = { path = "path/to/slimGSGP" }

# Omit the 16 bundled benchmark datasets (3.39 MB):
# slim_gsgp = { path = "path/to/slimGSGP", default-features = false }
```

### SLIM-GSGP

```rust
use slim_gsgp::datasets::load_ppb;
use slim_gsgp::{rmse, slim, train_test_split, Result, SlimConfig, SlimVersion};

fn main() -> Result<()> {
    let dataset = load_ppb()?;
    let (x_train, x_rest, y_train, y_rest) =
        train_test_split(&dataset.x, &dataset.y, 0.4, true, 0)?;
    let (x_val, x_test, y_val, y_test) = train_test_split(&x_rest, &y_rest, 0.5, true, 0)?;

    let config = SlimConfig {
        dataset_name: "ppb".to_string(),
        slim_version: SlimVersion::PlusSig2,
        pop_size: 100,
        n_iter: 100,
        p_inflate: 0.5,
        reconstruct: true,
        ..SlimConfig::default()
    };

    let elite = slim(&x_train, &y_train, Some(&x_val), Some(&y_val), &config)?;
    elite.print_tree_representation();

    let preds = elite.predict(&x_test)?;
    println!("Test RMSE: {:.6}", rmse(&y_test, &preds));
    Ok(())
}
```

### Standard GP

```rust
use slim_gsgp::datasets::load_ppb;
use slim_gsgp::{gp, rmse, train_test_split, GpConfig, Result};

fn main() -> Result<()> {
    let dataset = load_ppb()?;
    let (x_train, x_rest, y_train, y_rest) =
        train_test_split(&dataset.x, &dataset.y, 0.4, true, 0)?;
    let (x_val, x_test, y_val, y_test) = train_test_split(&x_rest, &y_rest, 0.5, true, 0)?;

    let config = GpConfig {
        dataset_name: "ppb".to_string(),
        pop_size: 100,
        n_iter: 100,
        max_depth: Some(17),
        n_jobs: 4,
        ..GpConfig::default()
    };

    let elite = gp(&x_train, &y_train, Some(&x_val), Some(&y_val), &config)?;
    elite.print_tree_representation();

    let preds = elite.predict(&x_test)?;
    println!("Test RMSE: {:.6}", rmse(&y_test, &preds));
    Ok(())
}
```

### Standard GSGP

```rust
use slim_gsgp::datasets::load_ppb;
use slim_gsgp::{gsgp, rmse, train_test_split, GsgpConfig, GsgpMutator, Result};

fn main() -> Result<()> {
    let dataset = load_ppb()?;
    let (x_train, x_rest, y_train, y_rest) =
        train_test_split(&dataset.x, &dataset.y, 0.4, true, 0)?;
    let (x_val, x_test, y_val, y_test) = train_test_split(&x_rest, &y_rest, 0.5, true, 0)?;

    let config = GsgpConfig {
        dataset_name: "ppb".to_string(),
        pop_size: 100,
        n_iter: 100,
        p_xo: 0.0,
        mutator: GsgpMutator::StandardTwoTrees,
        reconstruct: true,
        ..GsgpConfig::default()
    };

    let elite = gsgp(&x_train, &y_train, Some(&x_val), Some(&y_val), &config)?;
    let preds = elite.predict(&x_test)?;
    println!("Test RMSE: {:.6}", rmse(&y_test, &preds));
    Ok(())
}
```

### Custom Fitness Function (Binary Classification)

Wrap predictions with `sigmoid` during training and classify non-negative test outputs as class `1.0` (Bakurov et al., 2022):

```rust
use slim_gsgp::datasets::load_breast_cancer;
use slim_gsgp::functions::sigmoid;
use slim_gsgp::{slim, train_test_split, FitnessMetric, Result, SlimConfig, SlimVersion};

fn main() -> Result<()> {
    let dataset = load_breast_cancer()?;
    let (x_train, x_rest, y_train, y_rest) =
        train_test_split(&dataset.x, &dataset.y, 0.4, true, 0)?;
    let (x_val, x_test, y_val, y_test) = train_test_split(&x_rest, &y_rest, 0.5, true, 0)?;

    let binarized_rmse = FitnessMetric::custom("binarized_rmse", |y_true, y_pred| {
        let mse = y_true
            .iter()
            .zip(y_pred.iter())
            .map(|(&yt, &yp)| {
                let diff = yt - sigmoid(yp);
                diff * diff
            })
            .sum::<f64>()
            / y_true.len() as f64;
        mse.sqrt()
    });

    let config = SlimConfig {
        dataset_name: "breast_cancer".to_string(),
        slim_version: SlimVersion::PlusAbs,
        pop_size: 100,
        n_iter: 100,
        p_inflate: 0.5,
        fitness_function: binarized_rmse,
        reconstruct: true,
        ..SlimConfig::default()
    };

    let elite = slim(&x_train, &y_train, Some(&x_val), Some(&y_val), &config)?;
    let raw_preds = elite.predict(&x_test)?;
    let correct = raw_preds
        .iter()
        .zip(y_test.iter())
        .filter(|(&p, &y)| (if p >= 0.0 { 1.0 } else { 0.0 }) == y)
        .count();
    println!("Test accuracy: {:.4}", correct as f64 / y_test.len() as f64);
    Ok(())
}
```

### Save and Load Models

```rust
use slim_gsgp::{slim, Matrix, Result, SlimConfig, SlimIndividual};

fn main() -> Result<()> {
    let x_train = Matrix::from_rows(&[vec![1.0, 2.0], vec![2.0, 1.0], vec![3.0, 4.0]])?;
    let y_train = vec![3.0, 3.0, 7.0];

    let config = SlimConfig {
        pop_size: 20,
        n_iter: 20,
        reconstruct: true,
        ..SlimConfig::default()
    };
    let elite = slim(&x_train, &y_train, None, None, &config)?;

    let path = std::env::temp_dir().join("slim_elite.json");
    elite.save_to_file(&path)?;
    let loaded = SlimIndividual::load_from_file(&path)?;
    assert_eq!(elite.predict(&x_train)?, loaded.predict(&x_train)?);
    Ok(())
}
```

`GpIndividual` and `GsgpTree` provide the same `save_to_file` and `load_from_file` methods. To load a custom CSV dataset (target in the last column), call `slim_gsgp::datasets::load_csv_file(Path::new("data.csv"), true)`.

## Library Organization

```text
src/
├── lib.rs                  # Public crate exports and module layout
├── types.rs                # Matrix, Dataset, SlimError, enums, clamp constants
├── functions.rs            # Protected division, scalar ops, clamp, sigmoid
├── fitness.rs              # RMSE, MSE, MAE, MAE-int, R2, custom metric dispatch
├── diversity.rs            # Rosca niche entropy and semantic pairwise distance
├── selection.rs            # Tournament selection and elite index selection
├── logger.rs               # Optional CSV generation and settings loggers
├── utils.rs                # Deterministic train/test split, input validation, Rayon pool
├── tree/
│   ├── mod.rs              # Expression tree exports
│   ├── node.rs             # ExprNode, column-borrowed eval, text format, iterative Drop
│   ├── init.rs             # Full, Grow, and Ramped Half-and-Half (RHH) tree builders
│   ├── operators.rs        # Subtree crossover, subtree/node mutation, prune_tree
│   └── serde.rs            # Iterative flat prefix-token JSON serialization
├── datasets/
│   ├── mod.rs              # Dataset module exports
│   ├── parser.rs           # Delimited numeric parser (CSV and whitespace tables)
│   └── benchmarks.rs       # 16 bundled benchmark datasets (enabled by `datasets` feature)
└── algorithms/
    ├── mod.rs              # Algorithm module exports
    ├── gp/
    │   ├── mod.rs          # Standard GP exports
    │   ├── config.rs       # GpConfig defaults and validation
    │   ├── individual.rs   # GpIndividual evaluation, text format, JSON save/load
    │   ├── population.rs   # GpPopulation sequential and Rayon evaluation
    │   └── engine.rs       # Standard GP evolution loop
    ├── gsgp/
    │   ├── mod.rs          # Standard GSGP exports
    │   ├── config.rs       # GsgpConfig, GsgpMutator defaults and validation
    │   ├── operators.rs    # Geometric semantic crossover and mutation semantics
    │   ├── tree.rs         # Shared Arc<GsgpNode> DAG, linear predict, iterative Drop, JSON
    │   └── engine.rs       # Standard GSGP evolution loop
    └── slim/
        ├── mod.rs          # SLIM-GSGP exports
        ├── config.rs       # SlimConfig defaults and validation
        ├── block.rs        # SlimBlock base and 1-tree/2-tree semantic delta blocks
        ├── individual.rs   # SlimIndividual Arc-shared blocks, predict, JSON save/load
        ├── population.rs   # SlimPopulation evaluation and clamped semantic diversity
        └── engine.rs       # SLIM-GSGP inflate and deflate evolution loop
```

## Run Tests, Examples, and Benchmarks

Run the test suite, examples, and CPU benchmark suite with Cargo:

```sh
# Run unit, integration, and differential parity tests with all features
cargo test --all-features

# Run tests without the 16 bundled benchmark datasets
cargo test --no-default-features

# Run bundled examples
cargo run --release --example slim
cargo run --release --example gp
cargo run --release --example gsgp

# Run all 11 CPU benchmark cases (table output)
cargo run --release --example benchmark

# List benchmark cases or run one case with JSON output
cargo run --release --example benchmark -- --list
cargo run --release --example benchmark -- --case slim_sig2_parkinson_1t --json
```

## License and Citations

`RustSlimGSGP` uses the MIT License (see `Cargo.toml`). The algorithm designs and bundled benchmark datasets come from DALabNOVA's MIT-licensed [`slim_gsgp`](https://github.com/DALabNOVA/slim) repository (Copyright (c) 2024 DALabNOVA). Dataset sources and per-dataset licenses match the upstream table in the [`DALabNOVA/slim` README](https://github.com/DALabNOVA/slim#license).

If you use SLIM-GSGP in a scientific publication, cite the upstream papers:

```bibtex
@inproceedings{rosenfeld2025slimgsgp,
  author       = {Liah Rosenfeld and Davide Farinati and Diogo Rasteiro and Gloria Pietropolli and Karina Brotto Rebuli and Sara Silva and Leonardo Vanneschi},
  title        = {Slim\_gsgp: A Python Library for Non-Bloating GSGP},
  booktitle    = {Genetic and Evolutionary Computation Conference (GECCO ’25)},
  year         = {2025},
  month        = {July},
  day          = {14--18},
  address      = {Malaga, Spain},
  publisher    = {ACM},
  location     = {New York, NY, USA},
  pages        = {9},
  doi          = {10.1145/3712256.3726398},
  url          = {https://doi.org/10.1145/3712256.3726398}
}
```

```bibtex
@article{Vanneschi2025,
	 author = {Vanneschi, Leonardo and Farinati, Davide and Rasteiro, Diogo and Rosenfeld, Liah and Pietropolli, Gloria and Silva, Sara},
	 title = {{Exploring Non-bloating Geometric Semantic Genetic Programming}},
	 booktitle = {{Genetic Programming Theory and Practice XXI}},
	 journal = {SpringerLink},
	 pages = {237--258},
	 year = {2025},
	 month = 2,
	 isbn = {9789819600779},
	 publisher = {Springer},
	 address = {Singapore},
	 doi = {10.1007/978-981-96-0077-9_12}
}
```

```bibtex
@InProceedings{Vanneschi2024,
               author="Vanneschi, Leonardo",
               editor="Giacobini, Mario
               and Xue, Bing
               and Manzoni, Luca",
               title="{SLIM}{\_}{GSGP}: The Non-bloating Geometric Semantic Genetic Programming",
               booktitle="Genetic Programming",
               year="2024",
               publisher="Springer Nature Switzerland",
               address="Cham",
               pages="125--141",
               isbn="978-3-031-56957-9"
}
```
