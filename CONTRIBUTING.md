# Contributing to FLORA

Contributions are welcome under the repository's MIT license (see [LICENSE](LICENSE)).

## Where contributions fit best

The crate is organized into an acyclic layered layout under `src/`:

- **Algorithms (`src/algorithms/{gp,gsgp,slim}/`):** new variants such as SLIM crossover or SLIM-DUO, selection policies, or function-set operators.
- **Diagnostics (`src/explain/`, `src/stn/`, `src/stats.rs`):** simplification rules, ablation reports, STN encoders, and nonparametric statistical tests.
- **Bindings and tooling (`examples/`, `scripts/`):** Python bindings (for example PyO3), plotting presets, and cross-platform benchmarks.

If you only need a custom objective or stopping rule, you do not need to modify the crate: use `FitnessMetric::custom` with `gp_run`, `gsgp_run`, or `slim_run` and `RunOptions::with_observer` directly from Rust (see [docs/rust.md](docs/rust.md)).

## Architectural invariants

Every change to an evolutionary engine must preserve four invariants:

1. **Thread-count-invariant reproducibility:** keep the three-phase generation loop intact:
   - Phase 1 (sequential main thread): draw all `ChaCha8Rng` values, parent indices, operator flags, and random trees in fixed slot order. Never call an RNG inside Rayon worker threads.
   - Phase 2 (parallel Rayon workers): evaluate read-only plans using thread-local scratch buffers (`EvalScratch`) with zero locks, zero shared cache writes, and zero cross-thread floating-point reductions.
   - Phase 3 (sequential main thread): update caches and assemble offspring in strict index order with NaN-safe stable elite ranking.
2. **Numerical safety:** preserve `[CLAMP_MIN, CLAMP_MAX]` clamping, protected division (`|b| > 0.001`), and exact left-fold semantics in `predict()`.
3. **Minimal runtime dependencies:** keep the core crate lean (currently 5 runtime dependencies in `Cargo.toml`). Propose any new dependency in an issue first.
4. **Release isolation:** keep private reports, raw logs, and scratch artifacts out of the published crate (`Cargo.toml` `exclude`).

## Verification before opening a pull request

Run these commands from the repository root (Rust 1.80+, Edition 2021):

```sh
cargo test --all-features
cargo test --no-default-features
cargo test --doc
cargo clippy --all-targets --all-features
```

For algorithm changes, add a regression test that verifies bit-for-bit equality between `n_jobs = 1` and `n_jobs = 4` (see `slim_run_matches_slim_and_parallel_bit_for_bit` in `src/algorithms/slim/engine.rs`).

## Reporting issues

Include the crate version (`flora --version`), Rust toolchain version (`rustc --version`), OS and CPU architecture, and a minimal JSON config or Rust snippet that reproduces the issue.
