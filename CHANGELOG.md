# Changelog

All notable changes to FLORA (crate `flora-gp`) are documented in this file. Entries up to 0.6.0 use the
earlier names `slim_gsgp` (crate) and `slim_campaign` (CLI).

## Version Overview

| Version | Date | Focus | Highlights |
| --- | --- | --- | --- |
| **0.7.0** | 2026-12-31 | FLORA rename, 32-bit search, and a smaller Rust API | The crate `slim_gsgp` becomes `flora-gp` (imported as `flora`), and the CLI `slim_campaign` becomes `flora`. `Precision::F32` adds optional 32-bit search. `gp_run`, `gsgp_run`, and `slim_run` with `RunOptions` replace the `*_with_*` solver functions, and internal helpers are no longer public. |
| **0.6.0** | 2026-12-28 | Campaign, scaling, and numerical fixes | Filtered and parallel campaign runs keep correct rows, early-stopping thresholds and training objectives use original target units, scalers treat rounding noise as constant, oversized settings return errors, and a results revision in `execution_params_hash` stops the reuse of older runs. |
| **0.5.0** | 2026-12-27 | Algorithmic search upgrades, cross-entropy objectives, and multi-dataset rank tests | Dimension-invariant `Grow` sampling (`TreeGrowOptions::grow_terminal_prob`), continuous ERCs (`erc_range`), `LogLoss` / `BalancedLogLoss` fitness objectives, leakage-free max-margin Youden thresholding (`ThresholdStrategy::Youden`), pure-Rust `friedman_test` + `split_aggregated_pairwise` + `per_dataset` campaign analysis, additive SLIM bounded least-squares step fitting + block replacement (`SlimStepStrategy`) + `informed_deflate`, GP covariant parsimony (`covariant_parsimony`) and Gaussian constant mutation (`p_const_mutate`), and trimmed integration test suite. |
| **0.4.0** | 2026-12-26 | Empirical campaign fixes, target scaling, and multi-metric analysis | Zero-leakage regression `TargetScaler` (`preprocessing.scale_targets`), numeric-index CSV header detection fix (`bioavailability`, `ld50`, `ppb`), campaign-level GP parsimony / `gsgp_clamp_semantics` / `early_stopping_override`, `inspect-config` diagnostic warnings, multi-metric `slim_campaign analyze --metric` + `secondary_metrics`, updated sweep configs/templates, and `results*` ignore rules. |
| **0.3.0** | 2026-12-26 | Scientific rigor, calibration, and built-in statistics | Pure-Rust `stats` module + `slim_campaign analyze`, `log_loss` / `brier_score` + Youden threshold selection, leakage-free validation early stopping, GP parsimony and explainability, clamped GSGP DAG semantics, overflow-safe MSE. |
| **0.2.0** | 2026-12-20 – 2026-12-26 | Reproducible campaigns, telemetry, and study tooling | Numbered run folders, `per_gen.csv` history, `OutputProfile` presets, `*_with_stats` / `*_with_observer_and_stats` telemetry and memory estimators, confusion matrices in `result.json`, verified campaign resume, and reproduction scripts. |
| **0.1.0** | 2026-12-16 – 2026-12-19 | Core pure-Rust solvers and experiment infrastructure | Standard GP, Standard GSGP, all six SLIM-GSGP variants, thread-count-invariant determinism, SIMD kernels, binary classification with SMOTE and scaling, SLIM explainability with LOO ablation, Search Trajectory Networks, and initial `slim_campaign` runner. |

---

## [0.7.0] - 2026-12-31

This release renames the project, adds optional 32-bit search, and replaces the `*_with_*` solver functions with one run function per algorithm. It adds no Cargo dependencies and still supports Rust 1.80. JSON configurations from 0.6.0 still work. Runs with the default `f64` precision keep their run IDs, and you can resume 0.6.0 campaigns.

### Added

- **32-bit search (`Precision`)**
  - `GpConfig`, `GsgpConfig`, and `SlimConfig` have a new `precision` field: `Precision::F64` (default) or `Precision::F32`. JSON single runs and campaign `defaults` accept `"precision": "f32"`.
  - `Precision::F32` evaluates trees and stores semantic vectors as `f32`, and sums fitness in `f64`. Each stored semantic value takes 4 bytes instead of 8.
  - The JSON output omits the default `f64`, so existing configuration hashes do not change. `f64` and `f32` runs have the same run ID but different `execution_params_hash` values. If you change the precision and resume in the same folder, the runs report `CONFIGURATION_MISMATCH`.
- **One run function per algorithm (`gp_run`, `gsgp_run`, `slim_run`)**
  - `RunOptions` sets the optional validation data, test data, per-generation test recording, and observer.
  - Each function returns `RunOutcome { model, stats }`.
- **Project files**: Added `CONTRIBUTING.md` and the FLORA banner and icon.

### Changed

- **Breaking: the project now uses the name FLORA in code**
  - The crate `slim_gsgp` is now published as `flora-gp` and imported as `flora`. Replace `use slim_gsgp::` with `use flora::`.
  - The CLI executable `slim_campaign` is now `flora`. Subcommands and options are unchanged.
  - The internal worker variable `SLIM_CAMPAIGN_IN_WORKER` is now `FLORA_IN_WORKER`.
  - The GitHub repository `RustSLIM-GSGP` is now `flora-gp`.
- **Generation snapshots**: `GpGenerationSnapshot`, `GsgpGenerationSnapshot`, and `SlimGenerationSnapshot` are now aliases of the generic `GenerationSnapshot`.
- **AVX2 sigmoid**: Inputs at or below `-708` now return exactly `0`. Before, they returned a value below about `3.3e-308`.
- **Source layout**: `campaign` and `run_config` are now split into smaller private modules. Their public import paths do not change, except for the removed items below.

### Removed

- **Solver functions**: `{gp,gsgp,slim}_with_observer`, `_with_stats`, `_with_observer_and_stats`, and `_with_validation_and_observer_and_stats`. See the migration table.
- **Items that are no longer public**
  - `logger`: the whole module. The solvers still write CSV logs through `log_level` and `log_path`.
  - `tree`: `EvalScratch`, `ExprKey`, `mutate_tree_node`, `prune_tree`, and the `ExprNode` methods `eval_into`, `eval_with_scratch`, `eval_logistic*`, `format_tuple`, and `format_indented`. `ExprNode::eval` is still public.
  - `gsgp` and `slim`: the `*_semantics` operator functions, `one_tree_delta`, `two_trees_delta`, and `GsgpMutator::name` (use `as_str`). `aggregate_slim_semantics` is still public.
  - `functions`: everything except `sigmoid`.
  - `selection`: `LEXICOGRAPHIC_TIE_TOL`, `compare_best_first_lexicographic`, `select_distinct_parents_with_size`, and `tournament_select_index_with_size`.
  - `utils`: `CommonValidation`, `validate_common_inputs`, `validate_ms_bounds`, `check_matching_samples`, `new_run_id`, and `build_thread_pool`.
  - `campaign`: `PerGenRow`, `CAMPAIGN_SCHEMA_VERSION`, `format_csv_f64`, and `load_encoded_dataset`.
  - Other helpers: `diversity::niche_entropy`, `classification::evaluate_binary_classification_at_threshold_allow_nonfinite`, `TaskKind::default_objective`, `SlimVersion::dir_slug`, and `LogLevel::{logs_diversity, logs_population}`.

### Breaking Changes and Migration

| 0.6.0 | 0.7.0 |
| --- | --- |
| `gp_with_stats(&x, &y, x_test, y_test, &cfg)` | `gp_run(&x, &y, &cfg, RunOptions::new().with_optional_test(x_test, y_test))` |
| `gp_with_observer_and_stats(.., observer)` | `gp_run` with `.with_observer(&mut observer)` |
| `gp_with_validation_and_observer_and_stats(.., val, ..)` | `gp_run` with `.with_optional_validation(val)` and `.with_observer(&mut observer)` |
| `let (model, stats) = ...` | `let RunOutcome { model, stats } = ...` |

- The same changes apply to `gsgp_*` and `slim_*`. `gp`, `gsgp`, and `slim` keep their signatures.
- An observer always receives the snapshot and `&GenerationStats`, and returns `ControlFlow<()>`. The old `*_with_observer` callbacks received only the snapshot and returned nothing.
- If your observer reads `elite_test_fitness` or `elite_test_predictions`, add `.with_record_test(true)`. The default is `false`.
- If you build a config struct without `..Default::default()`, add the `precision` field.

---

## [0.6.0] - 2026-12-28

This release fixes errors in campaign bookkeeping, target scaling, and numerical limits. It adds no Cargo dependencies and still supports Rust 1.80.

### Fixed

- **Campaigns (`slim_gsgp::campaign`, `slim_campaign`)**
  - A filtered run now marks rows made with other settings as `CONFIGURATION_MISMATCH`. Before, `analyze` compared them with the new rows.
  - `manifest.json` and `results.csv` now keep the finished rows of interrupted and parallel filtered runs. A short-lived `manifest.lock` file protects each update.
  - If a `--no-resume` rerun stops early, the old results no longer appear under the new settings.
  - A cut-off last line in `attempts.jsonl` no longer stops a resume.
  - After you restore a configuration, resume now reuses finished early-stopped runs.
  - A first data row such as `1,2,3,10` is no longer dropped as a header.
- **Preprocessing (`StandardScaler`, `TargetScaler`)**
  - With `scale_targets`, the training objective in `per_gen.csv` and `validation_fitness` in `result.json` are now in original target units.
  - Both scalers now treat a column that varies only by rounding error as constant. Before, such a column could scale new values to about `1e14`.
- **Size limits**
  - A huge `n_iter` no longer aborts the process.
  - A `pop_size` above 10,000,000 or a campaign grid above 10,000,000 runs now returns `SlimError::InvalidConfig`.
- **Metrics and output**
  - `mae` and `mae_int` no longer overflow when the mean is finite. `rmse` and semantic diversity no longer return 0 for tiny nonzero differences.
  - Printed formulas now keep enough digits in a divisor just above the protected-division threshold (`0.001`) to match the model.
  - SLIM telemetry no longer counts accepted block replacements as `fallbacks`.

### Changed

- `configs/regression_sweep.json` now sets `min_delta` to `0.0`, because one value in original units cannot suit datasets with different target scales.

### Breaking Changes and Migration

- **Early-stopping units**: With `scale_targets`, `early_stopping.min_delta` and `early_stopping.target_fitness` are now in original target units. Multiply old values by the standard deviation of the training targets for `rmse` and `mae`, or by its square for `mse`. Values for `r2` do not change.
- **Resume**: `execution_params_hash` now includes a results revision. If you resume a campaign from 0.5.0 or earlier, its runs report `CONFIGURATION_MISMATCH`. Use a fresh output directory, or pass `--no-resume` to run the fits again.

---

## [0.5.0] - 2026-12-27

Zero new runtime Cargo dependencies added (retains `rand`, `rand_chacha`, `rayon`, `serde`, and `serde_json`). Default configurations keep v0.4.0 behavior, `execution_params_hash`, and the 12-column `analysis.csv` schema unchanged.

### Added

- **Dimension-invariant `Grow` tree sampling and continuous ERCs (`slim_gsgp::tree`, `TreeGrowOptions`)**
  - Added `TreeGrowOptions { grow_terminal_prob, erc_range }` and `*_with_options` tree builders so high-dimensional datasets (such as `ld50` and `ppb` at `D = 626`, where old symbol-proportion `Grow` collapsed to 3-node stumps) keep balanced tree depths.
  - Added continuous Ephemeral Random Constants (`erc_range: Option<(f64, f64)>`) across GP, GSGP, SLIM, and campaign configs, including support for empty `tree_constants` when `erc_range` is set.
- **Cross-entropy evolutionary objectives and leakage-free Youden thresholding (`slim_gsgp::fitness`, `slim_gsgp::classification`, `slim_gsgp::run_config`)**
  - Added `FitnessMetric::{LogLoss, BalancedLogLoss}`, crate-root `log_loss` and `balanced_log_loss`, `ObjectiveKind::{LogLoss, BalancedLogLoss}`, and 4-lane tiled/full parity using overflow-safe `softplus_stable`.
  - Added `ThresholdStrategy::{FixedZeroFive, Youden}` on `PreprocessingConfig`, fitting the probability cutoff strictly on validation or un-SMOTEd training rows (`0..n_train`), storing `RunResult::decision_threshold`, and validating predictions via `validate_full_run_metrics_at_threshold`.
- **Multi-dataset omnibus rank tests and split-aggregated pairing (`slim_gsgp::stats`, `slim_gsgp::campaign`, `slim_campaign`)**
  - Added pure-Rust `friedman_test` and `FriedmanResult` (centered ANOVA sums of squares for tie-corrected $\chi^2_F$, exact Iman-Davenport $F_{ID}$, incomplete gamma $Q(a, x)$, and Demšar (2006) + Bonferroni Nemenyi $\text{CD}_{0.05}$).
  - Added `split_aggregated_pairwise` (per-split median pairing to prevent multi-seed pseudoreplication), `friedman` (`FriedmanAnalysis` and `MethodRankSummary`), and `per_dataset` (`DatasetMetricAnalysis`) to `CampaignAnalysis` and `MetricAnalysis`, plus CLI `analyze` output.
- **Additive SLIM step-size fitting, block replacement, and informed deflation (`slim_gsgp::slim`)**
  - Added opt-in `SlimStepStrategy::{Uniform, Fitted, FittedWithReplacement}` (validated for additive SLIM + RMSE/MSE minimization) and `SlimConfig::informed_deflate` (available across all SLIM variants and objectives).
  - Fitted modes solve bounded least-squares steps $a^* = \operatorname{clip}_{[l,u]}(r^\top h / h^\top h)$ with overflow/underflow scaling, redirect gen-1 `size == 1` deflates to inflate, and replace non-base blocks in place (`with_replaced_block` with exact left-fold `train_agg` and `deflates_since_refold = 0`), preserving bit-exact `n_jobs = 1` vs. `N` determinism via sequential RNG pre-draws.
- **GP covariant parsimony and Gaussian constant mutation (`slim_gsgp::gp`)**
  - Added Poli & McPhee (2008) scale-free `covariant_parsimony` with overflow-safe selection rescaling, plus Box-Muller Gaussian constant perturbation (`p_const_mutate`, `const_mutate_sigma`) with zero RNG draws when `p_const_mutate == 0.0`.
  - Propagated `grow_terminal_prob`, `erc_range`, `gp_covariant_parsimony`, `slim_step_strategy`, and `slim_informed_deflate` through `EvolutionaryDefaults`, `SingleRunConfig`, and `CanonicalExecutionParams` (omitting v0.4.0 defaults so v0.4.0 hashes stay bit-exact).

### Fixed

- **Maximum-margin Youden thresholding**: Updated `optimal_threshold_youden` to pick interior plateau midpoints (and `0.5` on trivial constant-prediction plateaus), fixing degenerate `0.0` thresholds on saturated separable scores and restoring label/sign-flip anti-symmetry.
- **Numerical safety across stats, losses, SLIM, GP, and scaling**:
  - Eliminated tie-subtraction cancellation, `chi2_stat > B*(k-1)` rounding overshoot, false `+Inf` `iman_davenport_f`, and `gamma_q(NaN) -> 0.0` in `src/stats.rs`.
  - Added binary `{0, 1}` target checks and overflow-safe mean fallbacks to `log_loss`, `balanced_log_loss`, `TiledFitnessAcc`, and `log_loss_scores`; fixed `std_dev` underflow on tiny scales (`1e-200`) used by `StandardScaler` and `TargetScaler`.
  - Fixed `validate_run_metrics` to verify `raw_scores.len() == n_test` and confusion positive counts against `saved_predictions`; flagged non-finite Youden validation scores as `INVALID_METRICS`.
  - Rejected cross-algorithm config combinations in `SingleRunConfig::validate` while scoping shared defaults by method during campaign expansion.
- **Test suite cleanup and doc reconciliation**: Removed 7 superseded tracked test files (`test_audit_regressions`, `test_challenger_probes`, `test_engine_upgrades`, `test_parity`, `test_budgets_and_memory`, `test_validate_inputs`, `test_utils`), consolidated stability and fuzz proofs into `tests/test_hardening_proofs.rs`, and fixed broken doc links in `README.md`, `docs/rust.md`, and `docs/reproduction.md`.

### Breaking Changes and Migration

- **Additive enum variants and config/report fields**: Added `FitnessMetric::{LogLoss, BalancedLogLoss}`, `ObjectiveKind::{LogLoss, BalancedLogLoss}`, `PreprocessingConfig::threshold_strategy`, `RunResult::decision_threshold`, `MetricAnalysis` / `CampaignAnalysis` fields (`split_aggregated_pairwise`, `friedman`, `per_dataset`), and opt-in `GpConfig` / `GsgpConfig` / `SlimConfig` / `SingleRunConfig` / `EvolutionaryDefaults` fields (all JSON-deserialized with `#[serde(default)]`). Rust callers using exhaustive struct literals should use `..Default::default()` or templates.
- **Stricter `SingleRunConfig::validate`**: Setting `gp_covariant_parsimony: true` on non-GP configs or `slim_step_strategy != Uniform` / `slim_informed_deflate: true` on non-SLIM configs now returns `SlimError::InvalidConfig`.

---

## [0.4.0] - 2026-12-26

Zero new runtime Cargo dependencies added. Test suite passes 363 tests across library/CLI/integration/doc targets (359 with `--no-default-features`; 381 including Cargo examples). All fixes were empirically validated across full 35-dataset (`16` regression + `19` binary classification) `v0.3.0` vs. `v0.4.0` campaigns (originally recorded in `docs/campaign-insights.md`).

### Added

- **Zero-leakage regression target standardization (`slim_gsgp::TargetScaler`, `preprocessing.scale_targets`)**
  - Fits training-only target mean and population standard deviation (`ddof = 0`, falling back to `std = 1.0` for constant targets) strictly on `y_subtrain` (or `y_train` without validation split) and inverse-transforms predictions back to original target units for `result.json`, `results.csv`, `per_gen.csv`, `predictions.csv`, and `validate_reloaded_model` bit-exact reload checks.
  - Saves `target_scaler` in `RunResult` (`#[serde(default)]` preserves v0.2/v0.3 JSON deserialization), hashes `scale_targets` into `execution_params_hash`, and rejects `scale_targets: true` on `binary_classification` and `mae_int`.
- **Campaign-level GP parsimony, GSGP clamping, and per-experiment early-stopping overrides (`slim_gsgp::run_config`)**
  - Added `EvolutionaryDefaults::{gp_parsimony_coefficient, gp_lexicographic_parsimony, gsgp_clamp_semantics}` and `ExperimentGridSpec::early_stopping_override` (all `#[serde(default)]` for v0.2/v0.3 JSON compatibility), replacing previously hardcoded campaign-expansion values.
- **Configuration diagnostic warnings (`diagnostic_warnings`, `slim_campaign inspect-config`)**
  - Non-blocking warnings for multiplicative `SLIM*` variants in binary classification with `ms_upper <= 1.0` (where `1 + ms * delta > 0` cannot flip raw score signs across `0`), tight shallow SLIM depth ceilings (`max_depth <= init_depth + 4`), and the bundled `bike_sharing_day` leakage columns (`casual + registered = cnt`).
- **Multi-metric campaign analysis (`slim_campaign analyze --metric`, `MetricAnalysis`, `secondary_metrics`)**
  - Added `summarize_campaign_metric`, `summarize_campaign_to_dir_with_metric`, and CLI `--metric <name>` to analyze any summary metric (`test_rmse`, `test_r2`, `test_mae`, `test_balanced_accuracy`, `test_roc_auc`, `test_log_loss`, `test_brier_score`, etc.).
  - Automatically populates `CampaignAnalysis::secondary_metrics` in `analysis.json` (`test_r2` and `test_mae` for regression; `test_roc_auc`, `test_log_loss`, and `test_brier_score` for binary classification) while keeping the 12-column `analysis.csv` schema backward-compatible.

### Fixed

- **Numeric column-index CSV header detection (`bioavailability.txt`, `ld50.txt`, `ppb.txt`)**: Fixed `detect_csv_has_header` / `load_dataset` so purely integer column-index header rows (such as `0,1,2,...,625,627`) are detected as headers rather than parsed as data row 0 — eliminating fake `130,000`-sigma test outliers and bringing file-loaded datasets into bit-exact parity with all 16 embedded `BenchmarkDataset`s.
- **Updated sweep presets and templates**:
  - Updated `configs/regression_sweep.json` with `scale_features: true`, `scale_targets: true`, `default_p_inflate: 0.5`, `default_slim_max_depth: 25`, `gp_lexicographic_parsimony: true`, and validation early stopping (`validation_fraction: 0.15, patience: 40`).
  - Updated `configs/classification_sweep.json` and `CampaignConfig::classification_sweep_template` to use additive SLIM variants (`SLIM+SIG2`, `SLIM+SIG1`), deeper SLIM depth cap (`default_slim_max_depth: 25`), and validation early stopping (`validation_fraction: 0.2, patience: 40`).
- **Versioned results ignore patterns**: Updated `.gitignore` and `Cargo.toml` `exclude` to ignore `results/`, `results_*/`, `results-*/`, `results.*/`, and `results[0-9]*/` output directories.

### Breaking Changes and Migration

- **Struct fields added**: `PreprocessingConfig::scale_targets`, `EvolutionaryDefaults::{gp_parsimony_coefficient, gp_lexicographic_parsimony, gsgp_clamp_semantics}`, `ExperimentGridSpec::early_stopping_override`, `RunResult::target_scaler`, and `CampaignAnalysis::secondary_metrics` (all carry `#[serde(default)]` for JSON backward compatibility; Rust struct literals should use `..Default::default()`).
- **`load_dataset` row counts on numeric-index-header files**: Campaigns reading `bioavailability.txt`, `ld50.txt`, or `ppb.txt` from disk now load their true row counts (`358`, `234`, `131` instead of `359`, `235`, `132`). Use a fresh output directory (e.g. `./results_v040`) when upgrading from `v0.3.0`.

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
