# Campaign Insights: v0.3.0 Diagnostics and v0.4.0 Verified Fixes

This guide summarizes empirical findings from full 35-dataset benchmark sweeps (**16 regression** and **19 binary classification** datasets, 3 split seeds `[42, 43, 44]` each, `--mode multiprocess --workers 48`) run on `v0.3.0` (`6a47f2f`) and re-run after fixing every failure mode in **`v0.4.0`**.

---

## Executive summary: v0.3.0 vs. v0.4.0

| Failure mode observed in `v0.3.0` | Root cause | Fix released in `v0.4.0` | Verified impact (`v0.3.0` → `v0.4.0`) |
| --- | --- | --- | --- |
| **1. `SLIM*` lagged in binary classification** (`0.6517` vs `0.7146`, `p_adj = 1.09e-4`) | Multiplicative factor `1 + ms * delta` lies strictly in `(0, 2)` when `ms_upper <= 1.0` and cannot flip raw score signs across `0` | Switched classification presets/templates to additive `SLIM+SIG2` + `SLIM+SIG1`; added `inspect-config` warning for `SLIM*` with `ms_upper <= 1.0` | `SLIM+SIG1` reached `0.7299` median `bacc` (`0.8063` AUC; no significant gap vs. GSGP, `p_adj = 8.47e-2`). Even `SLIM*SIG2` at `ms_upper = 2.0` stayed at `0.6593`, confirming additive SLIM is strictly preferable for binary classification. |
| **2. Shallow SLIM depth cap (`max_depth = 10`) in classification** (`114/114` runs capped at `4–7` blocks) | `allow_shallow_max_depth: true` + `max_depth: 10` starved capacity on high-dimensional datasets (`eeg`, `gina`, `hill`, `musk1`, `scene`, `spam`) | Raised `default_slim_max_depth` to `25`; added `inspect-config` shallow-depth warning | Additive SLIM dataset wins jumped from `4/19` → `11/19` (`SLIM+SIG1` `6/19`, `SLIM+SIG2` `5/19`); `musk1` `0.609 → 0.741`, `gina` `0.737 → 0.799`, `scene` `0.729 → 0.796`, `eeg` `0.614 → 0.672`, `hill` `0.525 → 0.629`. |
| **3. Regression step-size & depth starvation** (`SLIM+SIG2` median `R² = -0.136`, `airfoil R² = -25.96`, `diabetes R² = -3.28`) | Fixed `ms_upper = 1.0` + `max_depth = 15` limited `SLIM+SIG2` to ~`±11` units on large-offset/scale targets | Added zero-leakage `TargetScaler` (`preprocessing.scale_targets: true`) + `scale_features: true` + `max_depth: 25`, `p_inflate: 0.5` | `SLIM+SIG2` jumped to **#1 overall** in regression: median `test_r2` `-0.1360 → +0.4390`, `test_rmse` `12.2377 → 8.6936`, `neg_r2` `27/48 → 8/48`; `airfoil` `-25.960 → +0.558`, `concrete_strength` `-1.399 → +0.633`, `diabetes` `-3.279 → +0.433`. `GSGP` median `R²` jumped `+0.1523 → +0.3788`. |
| **4. Catastrophic regression extrapolation & numeric-index CSV header bug** (`GP` `ld50` `1.36e10`, `ppb` `22,052`) | `bioavailability.txt`, `ld50.txt`, and `ppb.txt` have integer column-index headers (`0,1,2,...`) previously parsed as row 0 (causing `130,258`-sigma test spikes), compounded by unregularized GP trees | Fixed `detect_csv_has_header` / `load_dataset` for numeric-index headers (verified bit-exact parity across all 16 embedded benchmarks); added `gp_lexicographic_parsimony` / `gp_parsimony_coefficient` / `early_stopping_override` in campaigns; enabled validation early stopping (`0.15`, patience `40`) | `GP` pooled mean RMSE dropped **1,828,000×** (`283,575,652.8 → 155.09`), max `test/train` ratio `8.88e6x → 2.54x`, `95% CI` `[-2.87e8, 8.54e8] → [11.64, 298.55]`. `ppb` flipped from negative `R²` to positive across GP (`+0.098`), GSGP (`+0.161`), and `SLIM+SIG2` (`+0.068`). |
| **5. GSGP classification overfitting & probability saturation** (`+0.124` gap, `5/57` runs `sat > 0.5`, `fertility` `log_loss = 1.097` at `100%` sat) | Running 300 unstopped generations drove small datasets into complete sigmoid saturation and `3,483`-node DAGs | Enabled leakage-free internal validation early stopping (`validation_fraction: 0.2`, `patience: 40`) | GSGP median `test_bacc` rose `0.7257 → 0.7439`, `test_roc_auc` `0.7992 → 0.8187`, train−test gap fell **3.7×** (`+0.1240 → +0.0334`), high saturation dropped `5/57 → 0/57` (`max_sat = 0.141`), median nodes fell **6.5×** (`3,483 → 539`), `fertility` `max_sat` `1.00 → 0.07` & `log_loss` `1.097 → 0.799`. |
| **6. Multi-scale pooled `test_rmse` distortion & `bike_sharing_day` leakage** | `analyze` previously evaluated only raw `test_rmse` / `test_balanced_accuracy` and had no dataset leakage warning | Added `slim_campaign analyze --metric <name>`, automatic `secondary_metrics` (`test_r2`, `test_mae`, `test_roc_auc`, `test_log_loss`, `test_brier_score`), and `inspect-config` warning for `bike_sharing_day` | Scale-invariant `test_r2` and binary calibration statistics are computed automatically in every `analysis.json` and selectable via `--metric`. |

---

## v0.4.0 verified campaign results

### Benchmark scope (`v0.4.0`, 48 multiprocess workers)

| Sweep | Datasets | Splits (`split_seeds`) | Methods / variants | Total runs | Completed / failed | Wall time |
| --- | ---: | ---: | --- | ---: | --- | ---: |
| Regression (`rmse`, `random` 70/30, `scale_features`, `scale_targets`, val ES `0.15`/p`40`, SLIM depth `25`, `p_inflate=0.5`, GP lex parsimony) | 16 | 48 (`42, 43, 44`) | `gp`, `gsgp`, `SLIM+SIG2`, `SLIM*SIG2` | 192 | 192 / 0 | `5.440s` |
| Binary classification (`balanced_sigmoid_rmse`, `stratified` 70/30, `sigma=1.0`, scaled, minority=1, val ES `0.2`/p`40`, SLIM depth `25`) | 19 | 57 (`42, 43, 44`) | `gsgp`, `SLIM+SIG2`, `SLIM+SIG1`, `SLIM*SIG2` (`ms_upper=2.0`) | 228 | 228 / 0 | `11.930s` |

These sweeps used `min_delta: 0.0001`, which v0.4.0 and v0.5.0 applied to standardized targets. The current `configs/regression_sweep.json` uses `0.0`, so a new regression run can stop at other generations and give different values.

### Regression (`v0.4.0`, `n = 48` paired observations per group)

| Method | Median `test_rmse` (IQR) | Mean `test_rmse` (`95% CI`) | Median `test_r2` (`R² < 0`) | Median `test_mae` | Median nodes (`max`) | Max `test/train` ratio | Dataset wins (median RMSE) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `slim:SLIM+SIG2` | **`8.6936`** (`32.9728`) | `209.66` (`[14.23, 405.10]`) | **`+0.4390`** (`8/48`) | **`6.7276`** | `107.0` (`291`) | **`1.78x`** | **`6/16`** |
| `gp` | `8.7311` (`27.7983`) | **`155.09`** (`[11.64, 298.55]`) | `+0.2797` (`9/48`) | `7.3857` | `7.0` (`157`) | `2.54x` | **`6/16`** |
| `gsgp` | `9.6870` (`54.5537`) | `198.57` (`[35.17, 361.98]`) | `+0.3788` (`10/48`) | `7.0662` | `319.0` (`1,075`) | `6.28x` | `2/16` |
| `slim:SLIM*SIG2` | `9.6479` (`76.3301`) | `256.63` (`[82.24, 431.03]`) | `+0.1193` (`15/48`) | `7.2732` | `171.5` (`325`) | `68.5x` | `2/16` |

Significant paired Wilcoxon + Holm-Bonferroni comparisons (`significant_05 = true`):
- **`test_rmse` (lower is better)**:
  - `slim:SLIM+SIG2` < `slim:SLIM*SIG2` (`p_adj = 8.68e-4`, `r_rb = -0.6310`, `median_diff = -0.6597`)
  - `slim:SLIM+SIG2` < `gsgp` (`p_adj = 5.06e-3`, `r_rb = -0.5459`, `median_diff = -0.2638`)
  - `gp` < `slim:SLIM*SIG2` (`p_adj = 2.14e-2`, `r_rb = -0.4626`, `median_diff = -0.3557`)
- **`test_r2` (higher is better, scale-invariant)**:
  - `slim:SLIM+SIG2` > `slim:SLIM*SIG2` (`p_adj = 8.41e-5`, `r_rb = +0.7211`, `median_diff = +0.0984`)
  - `gp` > `slim:SLIM*SIG2` (`p_adj = 1.88e-2`, `r_rb = +0.4813`, `median_diff = +0.0673`)
  - `slim:SLIM+SIG2` > `gsgp` (`p_adj = 2.01e-2`, `r_rb = +0.4660`, `median_diff = +0.0223`)
- **`test_mae` (lower is better)**:
  - `slim:SLIM+SIG2` < `slim:SLIM*SIG2` (`p_adj = 2.62e-4`, `r_rb = -0.6786`)
  - `slim:SLIM+SIG2` < `gsgp` (`p_adj = 7.78e-3`, `r_rb = -0.5255`)
  - `gsgp` < `slim:SLIM*SIG2` (`p_adj = 1.50e-2`, `r_rb = -0.4813`)

> Note on `SLIM*SIG2` with `scale_targets: true`: Because target standardization centers targets around `0` (mixing positive and negative target values), additive `SLIM+SIG2` is strongly favored (`+0.4390` vs. `+0.1193` median `R²`), whereas `SLIM*SIG2` remains best suited to strictly positive, unscaled large-magnitude targets.

### Binary classification (`v0.4.0`, `n = 57` paired observations per group)

| Method | Median `test_bacc` (IQR) | Median `test_roc_auc` | Median `test_log_loss` | Median `test_brier` | Median train−test `bacc` gap | `sat > 0.5` (`max_sat`) | Median nodes | Dataset wins (`bacc` / `log_loss`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsgp` | **`0.7439`** (`0.1444`) | **`0.8187`** | **`0.5347`** | **`0.1702`** | `+0.0334` | `0/57` (`0.141`) | `539.0` | `8/19` / `11/19` |
| `slim:SLIM+SIG1` | `0.7299` (`0.1379`) | `0.8063` | `0.5970` | `0.1833` | `+0.0148` | `0/57` (`0.171`) | **`216.0`** | `6/19` / `3/19` |
| `slim:SLIM+SIG2` | `0.7165` (`0.1124`) | `0.7894` | `0.5632` | `0.1769` | `+0.0169` | `0/57` (`0.055`) | `236.0` | `5/19` / `3/19` |
| `slim:SLIM*SIG2` (`ms_upper=2.0`) | `0.6593` (`0.1373`) | `0.7337` | `0.6644` | `0.2228` | `+0.0127` | `0/57` (`0.432`) | `244.0` | `0/19` / `2/19` |

Significant paired Wilcoxon + Holm-Bonferroni comparisons on `test_balanced_accuracy` (`significant_05 = true`, higher is better):
- `gsgp` > `slim:SLIM*SIG2` (`p_adj = 3.30e-7`, `r_rb = 0.8282`, `median_diff = +0.0883`)
- `slim:SLIM+SIG1` > `slim:SLIM*SIG2` (`p_adj = 1.76e-6`, `r_rb = 0.7762`, `median_diff = +0.0754`)
- `slim:SLIM+SIG2` > `slim:SLIM*SIG2` (`p_adj = 2.23e-6`, `r_rb = 0.7629`, `median_diff = +0.0679`)
- `gsgp` > `slim:SLIM+SIG2` (`p_adj = 2.50e-2`, `r_rb = 0.4023`, `median_diff = +0.0301`)
- **Non-significant**: `gsgp` vs. `slim:SLIM+SIG1` (`p_adj = 8.47e-2`, `sig_05 = false` on both `test_balanced_accuracy` and `test_roc_auc`), and `slim:SLIM+SIG1` vs. `slim:SLIM+SIG2` (`p_adj = 4.27e-1`).

Zero single-class collapses (`0/228`) and zero high-saturation runs (`0/228`) occurred across all 19 datasets.

---

## Baseline reference: v0.3.0 metrics (before fixes)

For historical reference, the unadjusted `v0.3.0` (`6a47f2f`) 35-dataset sweep (`192` regression runs in `8.266s` + `171` classification runs in `11.328s`) produced:
- **Regression (`v0.3.0`, unscaled, `max_depth=15`, `p_inflate=0.2`, no early stopping)**:
  - `gp`: median `test_rmse = 6.9971`, mean `283,575,652.80`, median `R² = 0.4275` (`14/48` negative), `max_ratio = 8.88e6x` (`ld50` split `43`: `1.36e10`, `ppb` split `42`: `22,052.1`).
  - `gsgp`: median `test_rmse = 10.7231`, mean `1,175.88`, median `R² = 0.1523` (`20/48` negative), `3,866` median nodes.
  - `slim:SLIM*SIG2`: median `test_rmse = 12.1639`, mean `212.03`, median `R² = 0.1623` (`16/48` negative), `128.5` median nodes.
  - `slim:SLIM+SIG2`: median `test_rmse = 12.2377`, mean `238.74`, median `R² = -0.1360` (`27/48` negative), `142.5` median nodes.
- **Binary classification (`v0.3.0`, `max_depth=10`, `SLIM*SIG2` with `ms_upper=1.0`, no early stopping)**:
  - `gsgp`: median `test_bacc = 0.7257`, `auc = 0.7992`, `log_loss = 0.5279`, `brier = 0.1307`, train−test gap `+0.1240`, `5/57` runs with `sat > 0.5`, `3,483` median nodes.
  - `slim:SLIM+SIG2`: median `test_bacc = 0.7146`, `auc = 0.7787`, `log_loss = 0.6217`, `brier = 0.1988`, `71.0` median nodes (`57/57` hit `depth = 10`).
  - `slim:SLIM*SIG2`: median `test_bacc = 0.6517`, `auc = 0.7177`, `log_loss = 0.6409`, `brier = 0.2236`, `72.0` median nodes (`57/57` hit `depth = 10`).

---

## Recommended v0.4.0 configuration checklist

| Goal | Recommended settings |
| --- | --- |
| General regression (best accuracy + bounded extrapolation) | `slim` (`SLIM+SIG2`), `scale_features: true`, `scale_targets: true`, `max_depth: 25`, `p_inflate: 0.5`, validation `early_stopping` (`0.15`, patience `40`) |
| Scale-free GP regression without extrapolation spikes | `gp` with `scale_features: true`, `scale_targets: true`, `gp_lexicographic_parsimony: true`, and validation `early_stopping` |
| Compact binary classifier matching GSGP accuracy | `slim` (`SLIM+SIG1` or `SLIM+SIG2`), `balanced_sigmoid_rmse`, `scale_features: true`, `encode_minority_as_one: true`, `max_depth: 25`, validation `early_stopping` (`0.2`, patience `40`) |
| Highest-calibration binary classifier | `gsgp` with `balanced_sigmoid_rmse`, `scale_features: true`, `encode_minority_as_one: true`, plus validation `early_stopping` to prevent small-dataset overfitting and sigmoid saturation |
| Multi-dataset statistical reporting | Run `slim_campaign analyze <dir> --metric test_r2` for scale-invariant regression comparisons, and inspect `secondary_metrics` (`test_roc_auc`, `test_log_loss`, `test_brier_score`) in `analysis.json` |

[Sweeps](sweeps.md) · [Configuration](configuration.md) · [Results](results.md) · [Datasets](datasets.md)
