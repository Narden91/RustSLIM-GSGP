# RustSlimGSGP

`RustSlimGSGP` (crate `slim_gsgp`) is a pure-Rust implementation of DALabNOVA's Python [`slim_gsgp`](https://github.com/DALabNOVA/slim) library. It provides Standard Genetic Programming (GP), Standard Geometric Semantic Genetic Programming (GSGP), and all six variants of SLIM-GSGP (Semantic Learning algorithm based on Inflate and deflate Mutation): `SLIM+SIG2`, `SLIM*SIG2`, `SLIM+SIG1`, `SLIM*SIG1`, `SLIM+ABS`, and `SLIM*ABS`.

Across 11 CPU benchmarks against upstream Python `slim_gsgp` (`0.1.10`), `RustSlimGSGP` runs **17.6x to 327.5x faster on a single thread** and up to **1,048x faster at 4 threads** (492x on cold seed 1 alone), cuts single-process peak memory by **35x to 92x** (`6.7` to `19.6 MB` vs `617` to `680 MB`), and reaches **247x lower total process-tree RAM** on 4-thread GP (`12.3 MB` vs `3,041 MB`). Deterministic operator checks agree with Python `float64` within `8.9e-16` (11 of 14 checks are bit-exact), and multi-threaded runs match single-threaded runs bit-for-bit.

The crate targets Rust `1.80+` (edition 2021, verified on `rustc 1.94.1`), depends on five crates (`rand`, `rand_chacha`, `rayon`, `serde`, `serde_json`), and requires no Python or C++ runtime.

## Performance against Python

![End-to-end wall-clock speedups and inference latency comparing RustSlimGSGP against Python slim_gsgp across 11 benchmark cases](figures/fig1_speedup.png)

*Figure 1 ([vector PDF](figures/fig1_speedup.pdf)). **a**, End-to-end solve plus test-prediction wall-clock speedup (`Python / Rust`, log scale) across nine single-thread cases and two 4-thread cases. **b**, Median test inference latency (`elite.predict`, log scale) across the nine single-thread benchmarks; Rust's linear-time GSGP crossover DAG evaluator runs 351x faster than Python on `gsgp_xo_predict` (`0.0252 ms` vs `8.8557 ms`).*

### Benchmark results

| Case | Algorithm | Dataset | Jobs | Rust Total (ms) | Python Total (ms) | Speedup | Rust Predict (ms) | Python Predict (ms) | Predict Speedup | Rust Peak RSS (MB) | Python Peak RSS (MB) | Rust RMSE | Python RMSE |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gp_ppb_1t` | `StandardGP` | `ppb` | 1 | 5.02 | 1,182.27 | 235.49x | 0.0025 | 0.4731 | 189.24x | 6.73 | 617.36 | 38.85 | 29.36 |
| `gp_parkinson_1t` | `StandardGP` | `parkinson_total_UPDRS` | 1 | 146.23 | 5,729.90 | 39.18x | 0.0188 | 0.8792 | 46.77x | 11.14 | 618.82 | 11.14 | 11.48 |
| `gp_parkinson_4t` | `StandardGP` | `parkinson_total_UPDRS` | 4 | 85.93 | 17,653.64 | 205.44x | 0.0139 | 0.8766 | 63.06x | 12.30 | 623.05 | 11.14 | 11.48 |
| `gsgp_ppb_1t` | `StandardGSGP` | `ppb` | 1 | 22.69 | 7,430.66 | 327.46x | 0.1084 | 16.2936 | 150.31x | 9.66 | 619.75 | 31.79 | 37.64 |
| `gsgp_airfoil_1t` | `StandardGSGP` | `airfoil` | 1 | 94.08 | 7,396.11 | 78.62x | 0.2225 | 14.4624 | 65.00x | 10.86 | 627.38 | 39.52 | 31.53 |
| `slim_sig2_ppb_1t` | `SLIM+SIG2` | `ppb` | 1 | 12.10 | 3,478.24 | 287.55x | 0.0114 | 0.9801 | 85.97x | 9.24 | 618.91 | 37.35 | 38.25 |
| `slim_sig2_concrete_1t` | `SLIM+SIG2` | `concrete_strength` | 1 | 27.90 | 3,424.12 | 122.74x | 0.0254 | 1.9792 | 77.92x | 10.82 | 627.10 | 24.42 | 22.12 |
| `slim_sig2_parkinson_1t` | `SLIM+SIG2` | `parkinson_total_UPDRS` | 1 | 244.61 | 4,299.45 | 17.58x | 0.1116 | 1.7932 | 16.07x | 19.04 | 666.65 | 11.63 | 10.89 |
| `slim_sig2_parkinson_4t` | `SLIM+SIG2` | `parkinson_total_UPDRS` | 4 | 65.91 | 69,089.54* | 1,048.29x* | 0.1255 | 1.5478* | 12.33x* | 19.61 | 680.01* | 11.63 | 10.24* |
| `slim_abs_airfoil_1t` | `SLIM*ABS` | `airfoil` | 1 | 18.10 | 2,520.99 | 139.27x | 0.0060 | 0.5993 | 99.88x | 10.79 | 621.91 | 33.10 | 33.86 |
| `gsgp_xo_predict` | `StandardGSGP` | `airfoil` | 1 | 6.10 | 309.23 | 50.68x | 0.0252 | 8.8557 | 351.42x | 9.57 | 620.61 | 68.60 | 70.87 |

### Benchmark protocol and notes

All benchmarks ran on an Intel Core Ultra 9 285H (16 cores, 2,900 MHz base clock, 31.43 GiB RAM, Windows 11 Home `10.0.26300`) with `rustc 1.94.1` (`--release`, `f64`) against Python 3.14.0, PyTorch `2.11.0+cu128` (CPU, `float32` default, 16 default torch threads), NumPy 2.4.0, Pandas 2.3.3, `joblib` 1.5.2, and scikit-learn 1.7.2. Each case runs inside its own isolated child process so memory counters do not bleed across runs; `examples/benchmark.rs` reproduces every Rust column directly, while Python timings came from a matching local script calling upstream `DALabNOVA/slim` (`0.1.10`).

Datasets split 60/20/20 into train, validation, and test partitions (`p_test = 0.4`, then `0.5`, `shuffle = true`, `seed = 0`) before timers start. `Total` sums algorithm solve time (`log_level = 0`, `verbose = false`, `test_elite = true`) and `elite.predict(x_test)` wall time. Shared settings use `initializer = rhh`, `elitism = true`, `n_elites = 1`, `tournament_size = 2`, `tree_functions = [add, subtract, multiply, divide]`, and `tree_constants = [2, 3, 4, 5, -1]`. GSGP and SLIM sample `ms` in `[0, 1]` with `prob_const = 0.2` and `copy_parent = true`; GP uses `prob_const = 0.0`. Case sizes are:

- `gp_*`: `pop_size = 100`, `n_iter = 50`, `init_depth = 6`, `max_depth = 17`, `p_xo = 0.8`.
- `gsgp_ppb_1t` and `gsgp_airfoil_1t`: `pop_size = 100`, `n_iter = 100`, `init_depth = 8`, `p_xo = 0.0`, `reconstruct = true`.
- `gsgp_xo_predict`: `pop_size = 50`, `n_iter = 10`, `init_depth = 4`, `p_xo = 0.5`, `reconstruct = true`.
- `slim_*`: `pop_size = 100`, `n_iter = 100`, `init_depth = 6`, `max_depth = 15`, `p_inflate = 0.2`, `reconstruct = true`.

Two details explain the multi-thread rows. First, `*` on `slim_sig2_parkinson_4t` marks a seed-1-only Python measurement (`69,089.54 ms`), because `joblib`'s `loky` backend spent more than a minute serializing 100 multi-block SLIM individuals across worker processes for a single seed. Rust ran all three seeds (`1, 2, 3`) with a median of `65.91 ms` (`1,048.29x*` vs Python seed 1); the direct seed-1-to-seed-1 ratio is `492.37x` (`69,089.54 ms / 140.32 ms`), and seed-1 predict speedup is `10.17x` (`1.5478 ms / 0.1522 ms`). Second, Rust scales cleanly across 4 Rayon threads (`1.70x` on GP Parkinson, `3.71x` on SLIM Parkinson), whereas Python slows down at `n_jobs = 4` by `3.08x` on GP and `16.07x` on SLIM due to inter-process serialization.

## Numerical equivalence

![Deterministic operator parity and 15-seed test RMSE distributions comparing RustSlimGSGP against Python slim_gsgp](figures/fig2_equivalence.png)

*Figure 2 ([vector PDF](figures/fig2_equivalence.pdf)). **a**, Maximum absolute error `|Rust - reference|` across 10 fixed-tree differential checks against Python `float64` (all `<= 8.9e-16`, four orders of magnitude below the `1e-12` parity tolerance) and four internal Rust bit-exactness checks (`n_jobs = 1` vs `4` across GP, GSGP, and SLIM, plus JSON save/load roundtrips; all `0.0`). **b**, Test RMSE across `n = 15` seeds on identical deterministic splits for four benchmarks; two-sided Mann-Whitney U tests show no statistically significant difference (`p = 0.46`, `0.74`, `0.87`, `0.06`).*

The small 3-seed RMSE differences in the benchmark table come solely from distinct random streams and floating-point widths: `RustSlimGSGP` runs in `f64` with `ChaCha8Rng`, while Python casts datasets to PyTorch `float32` and draws from Python, NumPy, and Torch RNGs. Given identical expression trees and `float64` inputs in `tests/test_parity.rs`, Rust reproduces every fitness metric, diversity measure, GSGP operator, and all six SLIM-GSGP variants to machine precision.

## Memory footprint

![Per-process peak working set across 11 cases and total multi-thread process-tree memory on Parkinson](figures/fig3_memory.png)

*Figure 3 ([vector PDF](figures/fig3_memory.pdf)). **a**, Single-process peak working set (`GetProcessMemoryInfo` `PeakWorkingSetSize`, MiB labeled as MB, log scale) across all 11 isolated cases; Rust stays between `6.73` and `19.61 MB`, while Python's parent process alone takes `617.36` to `680.01 MB` (`35x` to `92x` higher). **b**, Total OS process-tree working set on Parkinson (`gp_parkinson_4t`, measured via `psutil` across parent and child processes): Rust's in-process Rayon pool holds `12.3 MB` (`19.6 MB` for SLIM 4t), while Python's 6-process `joblib` tree reaches `3,041 MB` (`247x` Rust GP 4t and `155x` Rust SLIM 4t).*

Rust threads share one address space, so the `12.30 MB` and `19.61 MB` 4-thread numbers cover every worker thread and all bounded semantic caches (`<= 4 MiB` per run). Python's `joblib` backend spawns four worker processes (~`600 MB` each) plus a resource tracker (~`43 MB`) on top of the parent interpreter.

## Architecture and implementation

`RustSlimGSGP` uses a decoupled, lower-triangular module graph with no cyclic dependencies. Core types, math functions, fitness metrics, diversity, selection, expression trees, utilities, atomic JSON I/O (`fs_io.rs`), and CSV logging (`logger.rs`) sit in separate layers. Config modules (`gp/config.rs`, `gsgp/config.rs`, `slim/config.rs`) validate inputs and build a shared `CommonSettingsRecord` settings schema without direct file I/O. Per-generation CSV output uses a buffered `GenerationLogWriter`. Saved models use `fs_io::write_atomic`: serialize JSON in memory, write a sibling temporary file, call `sync_all`, close the file, and call `rename`.

Each feature column of `Matrix` sits in one contiguous `f64` slice, so terminal nodes borrow `x.col(i)` without copies. `ExprNode` compiles trees into a postorder Reverse Polish Notation (RPN) program and runs it iteratively over L1-resident tiles (`TILE = 256`). This evaluator folds scalar constants in `O(1)` time, runs branchless protected division, and fuses built-in fitness sums per tile without a full prediction vector. On `x86_64`, runtime CPU checks select an AVX2+FMA 4-wide `sigmoid` kernel (with scalar fallback on extremes and non-finite inputs) and an SSE4.1 `mae_int` loop. Workers reuse `EvalScratch` and temporary vectors across generations through `ScratchPool`, and parallel runs reuse cached Rayon thread pools (`cached_thread_pool`). Repeated trees hit an FxHash-backed `BoundedExprCache` keyed by `ExprKey`, which hashes raw `f64::to_bits()` iteratively so `-0.0` and `+0.0` never collide. GP caches scalar fitness on datasets with at least 128 rows (up to 64 nodes); GSGP and SLIM keep 4 MiB semantic caches. Semantic diversity (`gsgp_pop_div_from_vectors_with_pool`) deduplicates pointer-identical slices and computes direct `(a - b)^2` distances in K-tiled (`K_TILE = 256`) 4x2 SIMD blocks.

Memory stays low across generations because structural sharing replaces tensor copies. SLIM individuals share block structures and semantics through `Arc` and store their exact unclamped left-fold sum or product in `train_agg`. Inflate updates that fold in `O(N)` time, deflate recomputes it when `size >= 2`, and copied parents skip re-evaluation. Reconstructible GSGP individuals form a shared `Arc<GsgpNode>` directed acyclic graph (DAG) instead of an exponential tree. `GsgpTree::predict` walks that DAG in topological order with dense indices, updates single-consumer parent buffers in place, and recycles dead buffers. Tree evaluation, traversal, pruning, subtree replacement, equality, hashing, flat prefix-token JSON serialization, and `Drop` on `ExprNode` and `GsgpNode` all run iteratively. Depth-5,000 trees and 3,000-generation chains never overflow the call stack. Trained models (`GpIndividual`, `GsgpTree`, `SlimIndividual`) record `n_features` from `x_train` and reject feature-count mismatches in `predict` with `SlimError::ShapeMismatch`.

Parallel runs match single-threaded runs bit-for-bit (`n_jobs = 4` vs `n_jobs = 1`). Each generation runs `ChaCha8Rng` draws and cache lookups sequentially on one thread. One `ScratchPool::try_map` pass then evaluates misses, semantic operators, and fitness in parallel, before sequential cache insertion in fixed plan order. When `reconstruct = true`, both GSGP and SLIM evaluate test data lazily on elites rather than non-elite offspring. With CSV logging and verbose output off, only the final elite runs test evaluation and sets `test_fitness` and `test_semantics` identically. Saved models use JSON rather than Python `dill` pickles, so loading never runs arbitrary code. Deserializers cap file size at 256 MiB and reject malformed shapes, DAG cycles, and mismatched operators.

## Upstream Python bugs fixed

| Upstream location | Python `slim_gsgp` (`0.1.10`) behavior | `RustSlimGSGP` fix |
| :--- | :--- | :--- |
| `initializers/initializers.py` (`full`) | `range(2, init_pop_size + 1)` builds `pop_size - 1` trees. | `InitializerKind::Full` builds `pop_size` trees. |
| `algorithms/GSGP/representations/tree.py` (`Tree.predict`) | Applies `torch.sigmoid` to random trees on 1-tree mutators, which contradicts training semantics. | `GsgpTree::predict` evaluates 1-tree mutators on raw outputs. |
| `algorithms/GSGP/representations/tree_utils.py` (`apply_tree`) | Clamps binary outputs to `[-1e12, 1e13]` due to an extra zero. | All GP, GSGP, and SLIM binary nodes clamp symmetrically to `[-1e12, 1e12]`. |
| `utils/diversity.py` (`niche_entropy`) | Counts `len(ind) - 1` on nested tuples and uses strict `<` on the top bin, which drops maximum-size trees. | Uses true node counts and a closed final bin `[lo, max]`. |
| `algorithms/GP/gp.py` and `SLIM_GSGP/slim_gsgp.py` | GP runs unbounded `while` retries under tight `max_depth` caps; SLIM's inflate fallback calls `random.randint(1, 0)` when `copy_parent = False` and `size == 1`. | GP caps retries at 64 and keeps the parent; SLIM copies the parent in the `size == 1` inflate fallback. |
| `main_slim.py`, `main_gp.py`, `main_gsgp.py` | All three mutate module-level config dicts and write settings CSV files at `log_level = 0` (`main_slim.py:292` also hardcodes `log/slim_settings.csv`). | Immutable config structs (`&SlimConfig`, `&GpConfig`, `&GsgpConfig`); CSV logs write only when `log_path` is `Some(...)` and `log_level != LogLevel::None`. |
| `evaluators/fitness_functions.py` (`r2_score`) | Constant targets (`ss_tot == 0`) yield `0/0 = NaN` for exact fits and `-inf` for errors, letting `-inf` beat `NaN` under maximization. | `r2_score` returns `1.0` for exact constant-target fits (`NaN` if any prediction is `NaN`, `-inf` otherwise). |
| `algorithms/GSGP/representations/tree_utils.py` (`nested_depth_calculator`, `nested_nodes_calculator`) | Only checks SLIM delta names and `geometric_crossover`, so GSGP mutations add zero operator nodes and keep `depth <= init_depth`. | Tracks exact symbolic `nodes` and `depth` for all four GSGP mutators in `two_tree_mutation_size` and `one_tree_mutation_size`. |
| `algorithms/GP/operators/mutators.py` (`mutate_tree_subtree`) | Always grows replacement subtrees up to `init_depth >= 2`, so mutations fail `max_depth == 2` caps. | Budgets replacement depth to the chosen site and draws a leaf when remaining depth is `1`, so `max_depth == Some(2)` mutation succeeds. |

## Quick start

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

### Binary classification (custom fitness metric)

SLIM-GSGP, GSGP, and GP support binary classification following [Bakurov et al. (2022)](https://doi.org/10.1016/j.swevo.2021.101028): pass a custom fitness metric via `FitnessMetric::custom` that maps raw outputs through `sigmoid` into `[0, 1]` during evolution, then assign non-negative test predictions (`>= 0.0`) to class `1.0` and negative predictions to class `0.0`. The `breast_cancer` binary dataset is bundled when the `datasets` feature is active:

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

### Save and load models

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

`GpIndividual` and `GsgpTree` provide the same `save_to_file` and `load_from_file` methods. To load an external CSV file with the target in the last column, call `slim_gsgp::datasets::load_csv_file(Path::new("data.csv"), true)`.

## Library layout

```text
src/
├── lib.rs                  # Crate exports and module layout
├── types.rs                # Matrix, Dataset, SlimError, enums, clamp constants
├── functions.rs            # Branchless protected division, clamp, scalar & AVX2+FMA sigmoid
├── fitness.rs              # RMSE, MSE, MAE, SSE4.1 MAE-int, R2, tiled & custom metric dispatch
├── diversity.rs            # 128-bit Rosca niche entropy and K-tiled SIMD semantic distance
├── selection.rs            # Tournament, distinct-parent, and O(P) elite selection
├── utils.rs                # Deterministic train/test split, input validation, cached Rayon pools
├── fs_io.rs                # Atomic file writes, bounded JSON I/O, lossless Option<f64> serde
├── logger.rs               # Buffered CSV generation logs, CommonSettingsRecord, verbose reports
├── tree/
│   ├── mod.rs              # Expression tree exports (ExprNode, EvalScratch, ExprKey)
│   ├── node.rs             # L1-tiled RPN evaluator, fused fitness, structural ExprKey, iterative Drop
│   ├── init.rs             # Full, Grow, and Ramped Half-and-Half (RHH) initializers
│   ├── operators.rs        # Iterative subtree crossover, depth-budgeted mutation, prune_tree
│   └── serde.rs            # Iterative flat prefix-token JSON serialization
├── datasets/
│   ├── mod.rs              # Dataset module exports
│   ├── parser.rs           # Delimited numeric parser (CSV and whitespace tables)
│   └── benchmarks.rs       # 16 bundled benchmark datasets (`datasets` feature)
└── algorithms/
    ├── mod.rs              # Algorithm module exports
    ├── common.rs           # FxHash BoundedExprCache, ScratchPool, shared generation reporting
    ├── gp/                 # Standard GP config, individual, cached population, engine
    ├── gsgp/               # Standard GSGP config, fused operators, shared DAG, 3-phase engine
    └── slim/               # SLIM-GSGP config, block kernels, incremental individual, engine
```

## Tests, examples, and benchmarks

```sh
# Run all unit, integration, parity, and doc tests (204 tests with datasets: 203 unit/integration + 1 doctest)
cargo test --all-features

# Run tests without the 16 bundled datasets (198 tests: 197 unit/integration + 1 doctest)
cargo test --no-default-features

# Run bundled examples
cargo run --release --example slim
cargo run --release --example gp
cargo run --release --example gsgp

# Run all 11 CPU benchmark cases (table output)
cargo run --release --example benchmark

# List benchmark cases or run one case with JSON output
cargo run --release --example benchmark -- --list
cargo run --release --example benchmark -- --case slim_sig2_parkinson_4t --json
```

## License and citations

`RustSlimGSGP` uses the MIT License (see `Cargo.toml`). Algorithm designs and the 16 bundled datasets come from DALabNOVA's MIT-licensed [`slim_gsgp`](https://github.com/DALabNOVA/slim) repository (Copyright (c) 2024 DALabNOVA); per-dataset sources and licenses match the upstream table in the [`DALabNOVA/slim` README](https://github.com/DALabNOVA/slim#license).

If you use SLIM-GSGP in a publication, cite the upstream papers:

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
