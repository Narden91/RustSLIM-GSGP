# Reproduce the v0.2.0 release archive

> Historical v0.2.0 kit: this procedure targets release commit `60b2eb1` against reference `266e580` (`configs/release.json`) and is not updated for `v0.7.0` HEAD. Check out the tagged `v0.2.0` commit before running these commands.

Use the Git checkout with revision `266e580d4900aa6198ad8a1d530187e97598eb8a` available locally. Run from the repository root. The full command needs Rust 1.94.1, Cargo, CPython 3.12.12 and cached locked crates. Python uses only its standard library. The measured system ran Windows x86-64 with AVX2 and FMA.

```powershell
uv run --offline --no-cache --python 3.12.12 python scripts/reproduce.py results/release-020
```

Choose a new directory each time. This builds six isolated executables and can take several minutes. It also checks the Cargo package and runs the release study. Keep the ZIP local pending [dataset permissions](redistribution.md).

For an extracted ZIP, run this command from the directory that contains its manifest. It verifies checksums, regenerates tables and SVG figures, then restores missing outputs after a byte-for-byte check.

```powershell
uv run --offline --no-cache --python 3.12.12 python scripts/reproduce.py . --rebuild
```

The [release protocol](../configs/release.json) pins versions, study seeds and SHA-256 digests. The 12 original digests come from the independent release rerun at 266e580 with the crossover size correction. The indices digest comes from the same split procedure in the current example. Exact equality applies to this target. A different toolchain or CPU may change floating-point results.

The outer `manifest.json` indexes the checked crate, workspace lockfile, source changes, dataset digests, environment, trial records and study outputs. Cargo includes new source files in the crate. Git's patch covers tracked edits. The reference patch describes the changes from the current library to the pinned library. The original source archive contains the instrumentation script. The executable hashes identify the builds used for measurement. Rebuilds can differ in binary layout.

## Study outputs

The study uses a 70/30 split with seed 0. Heating pairs search seeds 1–15 at inflation probabilities 0.2 and 0.7. Concrete uses seed 74. Neither analysis changes training or selects a model by test score.

- `study/indices.json` preserves the ordered partitions. The study manifest lists the model, graph, convergence history and per-seed summaries.
- `tables/paired.csv` reports medians and exact two-sided Wilcoxon signed-rank tests. The change equals 0.7 minus 0.2. The test removes zeros, assigns midranks and enumerates signs. It reports raw and Bonferroni-adjusted probabilities across three outcomes.
- `tables/network.svg` displays all 30 Heating paths. The graph contains 1,943 nodes, 1,932 improvements and 11 shared starts.
- `tables/blocks.csv` lists train and test contributions for all 11 Concrete blocks. Removing the base has no defined score. The four other SVGs display paired outcomes and cumulative Concrete RMSE.

## Campaign resume

The run key identifies a fit independently of its folder. Resume checks the key, configuration, execution settings, split and SHA-256 of the dataset bytes. An input change, including a change to line endings, produces a configuration mismatch. Earlier rows without a digest cannot prove data identity. Use a new output directory to rerun those campaigns.

The coordinator compares the resolved export settings and checks requested files before it skips a run. A missing folder, incomplete history or changed export settings schedules another attempt. The model and prediction file checks confirm presence only. Keep the release checksums for integrity checks.

The [six-requirement model](campaign-matrix.json) and [computed result](campaign-result.json) agree at low and medium confidence. Resume depends on folder allocation and export. Those three responsibilities form one coupled group. Run identity can affect all six requirements. The history contains only 23 non-merge commits, so the analysis omits the historical co-change check.

To repeat the design check with `dm_analyze.py`, run both commands.

```powershell
$tool = "<path-to-dm_analyze.py>"
uv run --offline --no-cache python $tool docs/campaign-matrix.json --min-confidence low --json target/dm-low.json
uv run --offline --no-cache python $tool docs/campaign-matrix.json --min-confidence medium --json target/dm-medium.json
```

## Airfoil protocol

The generated `performance/airfoil.md` tables cover the working source based on 60b2eb1 and reference 266e580. The host ran Windows 11 with 16 logical threads on Intel family 6, model 197. Other activity on this host could affect timing. Each table reports one split. These results do not establish an overall speed ranking.

The [performance configuration](../configs/performance.json) compares the pinned Rust source with the working source. Both use the same release profile, dependencies, CPU, f64 arithmetic and trial driver. Default and matched precision coincide. The original Python 0.1.10 driver remains unavailable. This comparison excludes Python, other compiled engines and historical 0.1.0 timings.

The Rust split uses seed 0 twice. The first split sets aside 40% of the rows. The second divides those rows equally after integer rounding. The resulting train, validation and test counts are 902, 301 and 300. Search uses seeds 1–3. Each solver uses 100 individuals, 100 generations and one elite. GP uses depth 6, maximum 17 and crossover 0.8. SLIM+SIG2 uses depth 6, maximum 15 and inflation 0.2. GSGP uses depth 8 and the standard two-tree mutator. Only GSGP crossover varies across 0, 0.25, 0.5, 0.75 and 1. The algorithms use different operators and evaluation counts.

Run these commands to separate the two jobs. The second command checks the recorded revision, patch, driver, dataset, compiler, protocol and lockfile before reuse.

```powershell
uv run --offline --no-cache python scripts/performance.py results/airfoil
uv run --offline --no-cache python scripts/reproduce.py results/release-020 --performance results/airfoil
```

For another run with the same executables, use `python scripts/performance.py results/repeat --reuse-build results/airfoil`. The driver checks the source, compiler, machine and executable digests before reuse. The archive command independently recomputes RMSE from predictions and the original Airfoil rows.

One warm-up process per treatment precedes the 315 measured processes. Seed 7401 randomizes each phase. The driver runs one worker at a time with one or four solver threads. Each worker uses threads only. Windows reports [peak working set](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters) for the worker. That includes all threads, startup, data and output buffers. It excludes the Python coordinator. The Unix path uses `wait4` and needs separate validation.

- `performance/trials.jsonl` retains execution order, configuration, predictions, errors and warm-ups. Repeat −1 marks warm-ups. Any failed or incomplete group prevents a new comparison table.
- `performance/measurements.csv` gives process medians. Solve includes configuration and validation. Predict covers the final held-out prediction. Total adds these phases per process. Process time also includes startup, data preparation, JSON transfer and exit.
- Training evaluations count scored GP cache misses, GSGP initial trees and offspring, and SLIM initial trees and scored changes. They exclude validation, prediction and reused fitness. The build script inserts batch counters in temporary source copies.
- `performance/ratios.csv` pairs equal seeds and repeat numbers. It takes the median process ratio per seed, then the median across seeds. The 95% percentile interval enumerates all 27 bootstrap resamples of three seeds. Treat it as descriptive. Three search seeds on one split cannot establish a general speed advantage.
- `performance/airfoil.md` summarizes timing, memory, accuracy and paired ratios. The profile rows change one factor at a time. GP uses 64-row tiles or disables the fitness cache. GSGP at crossover 0.5 disables SIMD sigmoid, copies preserved elite training vectors, enables full diagnostics, or disables reconstruction. The copy profile measures vector sharing only. The reconstruction comparison uses validation predictions because the model cannot predict new rows without reconstruction. Its solve cost includes eager validation.
- `performance/verification.json` reports the scalar sigmoid discrepancy. The scalar comparison permits absolute error up to 1e-12 in predictions and RMSE. All other paired output checks require exact equality. No comparison requires equal timing or memory.
