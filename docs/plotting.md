# Figures

Browse the [nine figures and captions](figures/captions.md) or repeat the study below. The study uses its own [Rust example](../examples/experiment.rs) with settings independent of `config.json`.

For a single run or a sweep, use the run's `per_gen.csv` to plot metrics by generation. Use the saved `model.json` to plot the final SLIM tree. See the [generation columns](results.md#generation-history) and [tree plotting command](results.md#plot-the-final-slim-tree).

The concrete strength example fits one model with seed 74. The heating load example compares inflation probabilities of 0.2 and 0.7 with seeds 1 through 15. Both studies use a 70/30 split with split seed 0.

## Generate the study

Run one command from the project or archive directory.

| Platform | Command |
| --- | --- |
| Linux | `./experiment --out results/study --seed 74` |
| Windows | `.\experiment.exe --out results/study --seed 74` |
| Source | `cargo run --release --example experiment -- --out results/study --seed 74` |

## Draw the figures

Use Python 3.10 or later with Matplotlib, NumPy and SciPy. The figures here use Matplotlib 3.10.7, NumPy 2.4.0 and SciPy 1.16.3.

```sh
python scripts/plot_experiment.py results/study
```

Open `results/study/plots/`. The script saves a vector PDF and a 600 dpi PNG for each figure. The file `captions.md` lists the settings and measurements.

The default layout uses palette A and a 170 mm width (`--venue a4 --column double`). Choose the journal's column width before export. Check the labels at print size, especially for the model diagram.

| File stem | Plot |
| --- | --- |
| `model_blocks` | Base tree and mutation blocks |
| `cumulative_fitness` | Train and test error after each block |
| `block_ablation` | Test error change after removing one block |
| `genotype_stn` | Model size and train error along search paths |
| `paired_deflate_share` | Deflate frequency by seed |
| `paired_model_size` | Final block count by seed |
| `paired_test_rmse` | Test error by seed |
| `fitness_by_generation` | Test error over generations |
| `size_by_generation` | Block count over generations |

Use `--formats pdf` for vector files only or `--formats png --dpi 200` for smaller previews. Add `--manuscript-dir docs/figures` to replace the documentation figures and captions.

[Results](results.md) · [Parameters](configuration.md)
