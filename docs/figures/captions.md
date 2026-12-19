# Experiment figures

## SLIM+SIG2 model blocks

ConcreteStrength (70/30, n_train = 704, n_test = 301). SLIM+SIG2, seed = 74, n_iter = 200, ms ∈ [0, 15], init_depth = 4, max_depth = 15. Base tree and 10 delta blocks with simplified expressions, 137 nodes and depth 15. LOO denotes leave-one-block-out test degradation.

[PDF](model_blocks.pdf) · [PNG](model_blocks.png)

## Cumulative RMSE

ConcreteStrength (70/30, n_train = 704, n_test = 301). SLIM+SIG2, seed = 74, n_iter = 200, ms ∈ [0, 15], init_depth = 4, max_depth = 15. Final 11.79 vs 15.99 MPa mean baseline on the test set. Training RMSE was 12.04 MPa.

[PDF](cumulative_fitness.pdf) · [PNG](cumulative_fitness.png)

## Leave-one-block-out ablation

ConcreteStrength (70/30, n_train = 704, n_test = 301). SLIM+SIG2, seed = 74, n_iter = 200, ms ∈ [0, 15], init_depth = 4, max_depth = 15. Removing one delta block at a time gave positive test degradation for 10 of 10 blocks. Range +0.30 to +3.85 MPa.

[PDF](block_ablation.pdf) · [PNG](block_ablation.png)

## Genotype search trajectory network

EfficiencyHeating (70/30, n_train = 538, n_test = 230) · n = 15 paired seeds · pop = 100, n_iter = 150, ms ∈ [0, 5], max_depth = None. 1,943 nodes, 1,932 directed edges, 11 shared nodes and 11 shared starts. Color denotes group and shape denotes role.

[PDF](genotype_stn.pdf) · [PNG](genotype_stn.png)

## Deflate transitions (%)

EfficiencyHeating (70/30, n_train = 538, n_test = 230) · n = 15 paired seeds · pop = 100, n_iter = 150, ms ∈ [0, 5], max_depth = None. Lines connect runs with the same seed. Boxes show the median and interquartile range. Medians for P(inflate) = 0.2 and P(inflate) = 0.7 were 14.29 and 7.87. Two-sided paired Wilcoxon signed-rank test with split zero ranks (W = 4, p = 4.3$\times 10^{-4}$).

[PDF](paired_deflate_share.pdf) · [PNG](paired_deflate_share.png)

## Final model size (blocks)

EfficiencyHeating (70/30, n_train = 538, n_test = 230) · n = 15 paired seeds · pop = 100, n_iter = 150, ms ∈ [0, 5], max_depth = None. Lines connect runs with the same seed. Boxes show the median and interquartile range. Medians for P(inflate) = 0.2 and P(inflate) = 0.7 were 15.00 and 62.00. Two-sided paired Wilcoxon signed-rank test with split zero ranks (W = 0, p = 6.1$\times 10^{-5}$).

[PDF](paired_model_size.pdf) · [PNG](paired_model_size.png)

## Test RMSE

EfficiencyHeating (70/30, n_train = 538, n_test = 230) · n = 15 paired seeds · pop = 100, n_iter = 150, ms ∈ [0, 5], max_depth = None. Lines connect runs with the same seed. Boxes show the median and interquartile range. Medians for P(inflate) = 0.2 and P(inflate) = 0.7 were 4.23 and 3.38. Two-sided paired Wilcoxon signed-rank test with split zero ranks (W = 6, p = 8.5$\times 10^{-4}$).

[PDF](paired_test_rmse.pdf) · [PNG](paired_test_rmse.png)

## Held-out Test RMSE by generation

EfficiencyHeating. Thin lines show individual seeds, thick lines show medians and bands show interquartile ranges. Final medians and interquartile ranges by group at generation 150. P(inflate) = 0.2 (n = 15) 4.23 (IQR 3.70–4.83), P(inflate) = 0.7 (n = 15) 3.38 (IQR 3.28–3.70).

[PDF](fitness_by_generation.pdf) · [PNG](fitness_by_generation.png)

## Model size by generation

EfficiencyHeating. Thin lines show individual seeds, thick lines show medians and bands show interquartile ranges. Final medians and interquartile ranges by group at generation 150. P(inflate) = 0.2 (n = 15) 15.00 (IQR 12.50–16.00), P(inflate) = 0.7 (n = 15) 62.00 (IQR 56.50–74.00).

[PDF](size_by_generation.pdf) · [PNG](size_by_generation.png)
