# Changelog

All notable changes to `slim_gsgp` (`RustSLIM-GSGP`) are documented in this file.

## Version Overview

| Version | Date | Focus | Highlights |
| --- | --- | --- | --- |
| **0.3.0** | 2026-12-26 | Scientific rigor, calibration, and built-in statistics | Pure-Rust `stats` module + `slim_campaign analyze`, `log_loss` / `brier_score` + Youden threshold selection, leakage-free validation early stopping, GP parsimony and explainability, clamped GSGP DAG semantics, overflow-safe MSE. |
| **0.2.0** | 2026-12-20 – 2026-12-26 | Reproducible campaigns, telemetry, and study tooling | Numbered run folders, `per_gen.csv` history, `OutputProfile` presets, `*_with_stats` / `*_with_observer_and_stats` telemetry and memory estimators, confusion matrices in `result.json`, verified campaign resume, and reproduction scripts. |
| **0.1.0** | 2026-12-16 – 2026-12-19 | Core pure-Rust solvers and experiment infrastructure | Standard GP, Standard GSGP, all six SLIM-GSGP variants, thread-count-invariant determinism, SIMD kernels, binary classification with SMOTE and scaling, SLIM explainability with LOO ablation, Search Trajectory Networks, and initial `slim_campaign` runner. |

---

## [0.3.0] - 2026-12-26

Zero new runtime Cargo dependencies added (keeps the existing five runtime crates: `rand`, `rand_chacha`, `rayon`, `serde`, `serde_json`). Test suite expanded from 324 to 361 passing tests (357 with `--no-default-features`).

### Added

- **Pure-Rust descriptive and inferential statistics (`slim_gsgp::stats`)**
  - `summarize_sample`: computes `n`, `min`, `median`, `max`, `mean`, unbiased `std_sample` (`ddof = 1`), type-7 `iqr`, and exact Student-$t$ 95% confidence bounds (`ci95_low`, `ci95_high`).
  - `wilcoxon_signed_rank`: two-sided paired Wilcoxon signed-rank test using exact permutation dynamic programming for `n_nonzero <= 20` and continuity-/tie-corrected normal approximation for `n_nonzero > 20`, returning `w_stat`, `p_value`, matched-pairs `rank_biserial` effect size, and `median_diff`.
  - `holm_bonferroni`: step-down family-wise $p$-value adjustment.
  - `MetricsSummary::group_stats` for `ExperimentDir` bundles, plus `summarize_campaign` and `summarize_campaign_to_dir` (`CampaignAnalysis`, writing `analysis.json` and 12-column `analysis.csv` across `minimal`, `standard`, and `full` output profiles).
- **Binary calibration metrics and threshold tuning (`slim_gsgp::classification`)**
  - `log_loss_scores`: numerically stable binary cross-entropy via `softplus` branching without `0.0 * Inf` `NaN` artifacts.
  - `brier_score_scores`: mean squared probability error at scale `sigma`.
  - `optimal_threshold_youden`: deterministic threshold search maximizing Youden's $J = \text{TPR} - \text{FPR}$ on training or validation scores.
  - `evaluate_binary_classification_at_threshold`: evaluates `BinaryMetrics` and `ClassificationDiagnostics` under strict `sigmoid(sigma * score) > threshold`.
- **Leakage-free early stopping and GP bloat control (`slim_gsgp::algorithms`, `slim_gsgp::selection`)**
  - `EarlyStoppingConfig` (`validation_fraction`, `patience`, `min_delta`, `target_fitness`), `StopReason`, `split_train_validation` (stratified for classification, uniform for regression), `validate_early_stopping`, and `*_with_validation_and_observer_and_stats` across GP, GSGP, and SLIM.
  - Pre-SMOTE and pre-scaling internal validation splitting in `slim_campaign` so validation samples never see oversampled rows or test-leaked scaling statistics.
  - Generation-0 target checks and validation-best elite restoration across GP, GSGP, and SLIM, plus updated run validation and resume checks for early-stopped histories.
  - `GpConfig::parsimony_coefficient` (sign-aware linear size penalty for minimization and maximization) and `GpConfig::lexicographic_parsimony` (breaks tournament ties within `1e-12` by smaller node count).
- **Standard GP explainability and intron-filtered feature usage (`slim_gsgp::explain`)**
  - `format_gp_tree`, `to_gp_dot`, `explain_gp` (`GpExplanation`), and `explain_gp_on_data` (`GpDataExplanation`).
  - `GpFeatureUsage::effective_count` and SLIM `FeatureUsage::effective_count` counting terminal occurrences after `SimplifyMode::Algebraic` simplification (excluding algebraic introns such as `x1 - x1` or `x1 * 0`).
- **CLI subcommands and flags (`slim_campaign`)**
  - `slim_campaign analyze <campaign_dir> [--out-dir DIR]` to generate `analysis.json` and `analysis.csv` from completed campaigns.
  - `slim_campaign --version` / `-V` printing `slim_campaign 0.3.0`.

### Fixed

- **GSGP semantic overflow across DAG evaluators**: Added `GsgpConfig::clamp_semantics` (default `true`) and `GsgpTree::clamped` (`false` via `#[serde(default)]` for v0.2.0 JSON and `from_node`), aligning `engine.rs`, `eval_dag_cached`, and `GsgpTree::predict`.
- **MSE squared-difference overflow**: Added half-difference scaling (`0.5 * yt - 0.5 * yp`) in `mse()` and `TiledAccState::Mse` while preserving `NaN` vs `+Inf`.
- **SLIM zero-body sigmoid block degeneracy**: Fixed `is_block_degenerate` for `OneTreeDelta { sigmoid: true }` blocks with zero body.
- **Duplicate CSV reads in campaign execution**: Removed the extra file read in `DatasetCache::load_with_digest` by detecting headers and delimiters directly from loaded content.
- **Documentation and code consolidation**: Unified duplicated validation-split setup, early-stopping bounds validation, DOT label escaping, and `attempts.jsonl` manifest overlay helpers; fixed the stale `configs/classification_telo.json` output path in `docs/datasets.md`.

### Breaking Changes and Migration

- **`GsgpConfig::clamp_semantics`** now defaults to `true` on new runs. Set `clamp_semantics: false` to match v0.2.0 unclamped intermediate semantics.
- **`BinaryMetrics`** adds `log_loss` and `brier_score` fields (`f64_serde` `NaN`-safe).
- **`RunStats`** adds `stop_reason`, `best_validation_fitness`, and `best_generation`; **`RunResult`** adds early-stopping and validation fields (`#[serde(default)]` preserves deserialization of v0.2.0 JSON files).
- **Binary classification `results.csv`** expands from 30 to 32 columns (33 with `artifact_dir`), adding `test_log_loss` and `test_brier_score`.

---

## [0.2.0] - 2026-12-20

Covers commits `c899d97` through `7b3543a` (2026-12-20 to 2026-12-26).

### Added

- **Structured campaign outputs and per-generation history**
  - Numbered run directories (`<dataset>/<method>/[<variant>/]run_<NNN>_<split_seed>`) with standalone `index.csv` and sweep `artifact_dir` links.
  - `per_gen.csv` generation history with configurable `per_gen_stride`, `per_gen_precision`, `predictions_precision`, and `compact_json`.
  - `OutputProfile` presets (`minimal`, `standard`, `full`) and optional `model.json` reload parity verification (`validate_reloaded_model`).
  - Training and test confusion matrices (`tn`, `fp`, `fn_`, `tp`) stored in `result.json` for binary classification runs.
- **Solver telemetry, budget stopping, and memory estimation**
  - `gp_with_stats`, `gsgp_with_stats`, `slim_with_stats`, and `*_with_observer_and_stats` accepting `ControlFlow::Break(())` for evaluation or wall-clock budget stopping.
  - `GenerationStats` and `RunStats` counters (evaluations, sample cases, cache hits, duplicates, copies, retries, fallbacks, unique/expanded graph nodes, cache bytes, elapsed time).
  - `estimate_gp_memory`, `estimate_gsgp_memory`, and `estimate_slim_memory` returning `MemoryBreakdown` (`baseline_8pn_bytes`, shared blocks, parents, offspring, caches, scratch, total).
- **Campaign resume verification and reproducibility tooling**
  - Dataset SHA-256 byte hashing (`dataset_sha256`), `execution_params_hash`, and resolved output-spec verification during campaign resume to flag mismatches (`CONFIGURATION_MISMATCH`).
  - Multi-seed repeat and study configs (`configs/repeat_slim.json`, `configs/release.json`, `configs/performance.json`), study examples (`examples/study.rs`, `examples/grokking.rs`), and Python plotting/reproduction scripts (`scripts/plot_tree.py`, `scripts/plot_experiment.py`, `scripts/reproduce.py`, `scripts/performance.py`).
  - User guides under `docs/` (`installation.md`, `rust.md`, `cli.md`, `configuration.md`, `sweeps.md`, `results.md`, `datasets.md`, `plotting.md`, `reproduction.md`, `redistribution.md`).

### Fixed

- **GSGP crossover node-size accounting**: Corrected `crossover_size` calculations and added regression tests for sigmoid counts and operator parity.
- **Engine organization and performance**: Split GP, GSGP, and SLIM into dedicated submodules, added bounded expression caches, and verified cross-thread determinism across tiled evaluations.

---

## [0.1.0] - 2026-12-16

Covers commits `46807ae` through `a43b550` (2026-12-16 to 2026-12-19).

### Added

- **Three evolutionary algorithm families in pure Rust**
  - Standard GP (subtree crossover and mutation, ramped half-and-half / grow / full initialization, depth limits).
  - Standard GSGP (four geometric semantic mutators plus topological DAG crossover and optional reconstruction).
  - All six SLIM-GSGP variants (`SLIM+SIG2`, `SLIM+SIG1`, `SLIM+ABS`, `SLIM*SIG2`, `SLIM*SIG1`, `SLIM*ABS`) with inflate/deflate mutation and bounded block structure.
- **Determinism, parallelism, and low-level kernels**
  - Sequential `ChaCha8Rng` planning separated from Rayon parallel tiled evaluation (`TILE = 256`) and deterministic population assembly for thread-count-invariant results.
  - Runtime AVX2+FMA sigmoid and SSE4.1 `mae_int` kernels with scalar fallbacks.
  - Default `datasets` feature embedding 16 benchmark datasets (15 regression, 1 binary classification) plus delimited `.csv`/`.txt` loaders.
- **Regression, binary classification, and preprocessing**
  - Built-in objectives: `rmse`, `mse`, `mae`, `mae_int`, `r2`, `sigmoid_rmse`, and `balanced_sigmoid_rmse`.
  - Stratified and random train/test splits, `StandardScaler` (fit on training rows only), minority-as-`1` label encoding, SMOTE oversampling (`fit_resample_smote`), binary classification diagnostics, and SHA-256 split verification.
- **Explainability, Search Trajectory Networks, and experiment runner**
  - IEEE-754-safe expression simplification (`SimplifyMode::{None, Exact, Algebraic}`), SLIM infix/LaTeX/DOT/tree formatters, and exact leave-one-block-out (LOO) block ablation (`explain_slim`, `explain_slim_on_data`).
  - Native Genotype, Phenotype, and Structural Search Trajectory Networks (`StnBuilder`, `slim_with_trajectory`, DOT/JSON export).
  - `ExperimentDir` bundle saving and initial `slim_campaign` CLI (`init-config`, `inspect-config`, `run`, `run-single`, `status`) with `multiprocess` and `threads` execution modes and resumable `manifest.json` / `attempts.jsonl` tracking.
