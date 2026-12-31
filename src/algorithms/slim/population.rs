use super::config::SlimConfig;
use super::individual::SlimIndividual;
use crate::algorithms::common::{FxHasher, ScratchPool, LARGE_N_FINE_GRAIN_ROWS};
use crate::diversity::gsgp_pop_div_from_vectors_clamped_with_pool;
use crate::fitness::PreparedMetric;
use crate::tree::{EvalScratch, ExprKey, ExprNode};
use crate::types::{Matrix, Result, CLAMP_MAX, CLAMP_MIN};
use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::Arc;

type FxBuildHasher = BuildHasherDefault<FxHasher>;

/// Reusable per-worker scratch buffers persisted across SLIM generations via [`ScratchPool`].
///
/// `tmp_buf`, `r_buf`, and `r_j_buf` remain empty (`0 B`) on standard uniform SLIM runs,
/// allocating lazily only when `FittedInflate`/`ReplaceOnly` or custom-metric clamping runs.
pub(super) struct SlimWorkerScratch {
    pub(super) eval: EvalScratch,
    pub(super) tmp_buf: Vec<f64>,
    pub(super) clamp_buf: Vec<f64>,
    pub(super) r_buf: Vec<f64>,
    pub(super) r_j_buf: Vec<f64>,
}

impl SlimWorkerScratch {
    pub(super) fn new() -> Self {
        Self {
            eval: EvalScratch::new(),
            tmp_buf: Vec::new(),
            clamp_buf: Vec::new(),
            r_buf: Vec::new(),
            r_j_buf: Vec::new(),
        }
    }
}

/// Population of SLIM-GSGP individuals at a single generation.
#[derive(Debug, Clone, PartialEq)]
pub struct SlimPopulation {
    /// Individuals currently belonging to the population.
    pub individuals: Vec<SlimIndividual>,
    /// Total node count summed across all individuals (saturating on overflow).
    pub nodes_count: usize,
    /// Cached training fitness vector aligned with `individuals` (`NaN` if unevaluated).
    pub fit: Vec<f64>,
}

impl SlimPopulation {
    /// Creates a population from `individuals`, summing node counts and collecting cached fitnesses.
    #[must_use]
    pub fn new(individuals: Vec<SlimIndividual>) -> Self {
        let mut nodes_count = 0usize;
        let mut fit = Vec::with_capacity(individuals.len());
        for ind in &individuals {
            nodes_count = nodes_count.saturating_add(ind.nodes_count);
            fit.push(ind.fitness.unwrap_or(f64::NAN));
        }
        Self {
            individuals,
            nodes_count,
            fit,
        }
    }

    /// Returns the number of individuals in the population.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.individuals.len()
    }

    /// Returns `true` if the population contains no individuals.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.individuals.is_empty()
    }

    /// Returns a slice over all individuals in the population.
    #[inline]
    #[must_use]
    pub fn individuals(&self) -> &[SlimIndividual] {
        &self.individuals
    }

    /// Computes the saturating sum of `nodes_count` across all individuals in the population.
    #[must_use]
    pub fn total_nodes(&self) -> usize {
        self.individuals
            .iter()
            .fold(0usize, |acc, ind| acc.saturating_add(ind.nodes_count))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn initialize_and_evaluate(
        trees: Vec<ExprNode>,
        train: (&Matrix, &[f64]),
        x_test_active: Option<&Matrix>,
        config: &SlimConfig,
        metric: &PreparedMetric<'_>,
        omit_block_train_semantics: bool,
        pool: Option<&rayon::ThreadPool>,
        scratch_pool: &mut ScratchPool<SlimWorkerScratch>,
    ) -> Result<(Self, usize)> {
        let (x_train, y_train) = train;
        let version = config.slim_version;
        let reconstruct = config.reconstruct;

        // Exact within-generation deduplication of Gen-0 base trees (0.0 ULP bit-exact).
        let mut seen: HashMap<&ExprKey, usize, FxBuildHasher> =
            HashMap::with_capacity_and_hasher(trees.len(), FxBuildHasher::default());
        let mut unique_indices: Vec<usize> = Vec::with_capacity(trees.len());
        let mut tree_to_unique: Vec<usize> = Vec::with_capacity(trees.len());
        for (i, expr) in trees.iter().enumerate() {
            if let Some(&uid) = seen.get(ExprKey::from_ref(expr)) {
                tree_to_unique.push(uid);
            } else {
                let uid = unique_indices.len();
                seen.insert(ExprKey::from_ref(expr), uid);
                unique_indices.push(i);
                tree_to_unique.push(uid);
            }
        }
        let n_unique = unique_indices.len();
        let unique_refs: Vec<&ExprNode> = unique_indices.iter().map(|&i| &trees[i]).collect();

        let max_len = (x_train.n_rows() >= LARGE_N_FINE_GRAIN_ROWS).then_some(1);
        let evaluated = scratch_pool.try_map_with_max_len(
            unique_refs,
            pool,
            max_len,
            SlimWorkerScratch::new,
            |w, expr| {
                let mut train_vec = Vec::with_capacity(x_train.n_rows());
                let fitness = expr.eval_into_and_score(
                    x_train,
                    y_train,
                    metric,
                    true,
                    &mut w.eval,
                    &mut train_vec,
                    &mut w.clamp_buf,
                )?;
                let test_sem = match x_test_active {
                    Some(xt) => Some(Arc::new(expr.eval_with_scratch(xt, &mut w.eval)?)),
                    None => None,
                };
                Ok((Arc::new(train_vec), test_sem, fitness))
            },
        )?;

        let mut individuals = Vec::with_capacity(trees.len());
        for (expr, uid) in trees.into_iter().zip(tree_to_unique) {
            let (ref train_sem, ref test_sem, fitness) = evaluated[uid];
            individuals.push(SlimIndividual::from_base_shared(
                version,
                expr,
                Arc::clone(train_sem),
                test_sem.as_ref().map(Arc::clone),
                fitness,
                reconstruct,
                omit_block_train_semantics,
            ));
        }
        Ok((Self::new(individuals), n_unique))
    }

    #[cfg(test)]
    pub(super) fn initialize(
        trees: Vec<ExprNode>,
        x_train: &Matrix,
        y_train: &[f64],
        x_test_active: Option<&Matrix>,
        config: &SlimConfig,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<Self> {
        let prepared = PreparedMetric::prepare(&config.fitness_function, y_train);
        let mut scratch_pool = ScratchPool::new();
        Self::initialize_and_evaluate(
            trees,
            (x_train, y_train),
            x_test_active,
            config,
            &prepared,
            false,
            pool,
            &mut scratch_pool,
        )
        .map(|(pop, _)| pop)
    }

    #[cfg(test)]
    pub(super) fn semantic_diversity(&self) -> f64 {
        self.semantic_diversity_with_pool(None)
    }

    /// Computes population semantic diversity over clamped aggregated training semantics,
    /// borrowing shared `train_agg` slices zero-copy and falling back to aggregating blocks
    /// when `train_agg` is absent.
    pub(super) fn semantic_diversity_with_pool(&self, pool: Option<&rayon::ThreadPool>) -> f64 {
        if self.individuals.len() <= 1 {
            return 0.0;
        }

        let semantics: Vec<Cow<'_, [f64]>> = self
            .individuals
            .iter()
            .map(|ind| match ind.train_agg_slice() {
                Some(slice) => Cow::Borrowed(slice),
                None => Cow::Owned(ind.aggregated_train_semantics().unwrap_or_default()),
            })
            .collect();
        let refs: Vec<&[f64]> = semantics.iter().map(Cow::as_ref).collect();
        gsgp_pop_div_from_vectors_clamped_with_pool(&refs, CLAMP_MIN, CLAMP_MAX, pool)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{FitnessKind, FitnessMetric, FunctionOp, SlimVersion};
    use crate::utils::cached_thread_pool;

    #[test]
    fn population_ergonomic_api_and_partial_eq() {
        let x = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, -1.0]]).unwrap();
        let y = [3.0, 2.0];
        let trees = vec![
            ExprNode::Terminal(0),
            ExprNode::Binary {
                op: FunctionOp::Add,
                left: Box::new(ExprNode::Terminal(0)),
                right: Box::new(ExprNode::Terminal(1)),
            },
        ];
        let cfg = SlimConfig::default();
        let pop1 = SlimPopulation::initialize(trees.clone(), &x, &y, None, &cfg, None).unwrap();
        let pop2 = SlimPopulation::initialize(trees, &x, &y, None, &cfg, None).unwrap();

        assert_eq!(pop1, pop2);
        assert_eq!(pop1.len(), 2);
        assert!(!pop1.is_empty());
        assert_eq!(pop1.individuals().len(), 2);
        assert_eq!(pop1.total_nodes(), 4);
        assert_eq!(pop1.nodes_count, 4);

        let empty = SlimPopulation::new(Vec::new());
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.total_nodes(), 0);
    }

    #[test]
    fn initialize_and_evaluate_match_between_sequential_and_parallel() {
        let x_train = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, -1.0]]).unwrap();
        let y_train = [3.0, 2.0];
        let trees = vec![
            ExprNode::Terminal(0),
            ExprNode::Binary {
                op: FunctionOp::Add,
                left: Box::new(ExprNode::Terminal(0)),
                right: Box::new(ExprNode::Terminal(1)),
            },
            ExprNode::Constant(2.5),
        ];
        let cfg = SlimConfig {
            slim_version: SlimVersion::PlusSig2,
            fitness_function: FitnessMetric::Builtin(FitnessKind::Rmse),
            ..SlimConfig::default()
        };

        let seq = SlimPopulation::initialize(trees.clone(), &x_train, &y_train, None, &cfg, None)
            .unwrap();

        let pool = cached_thread_pool(2).unwrap();
        let par =
            SlimPopulation::initialize(trees, &x_train, &y_train, None, &cfg, pool.as_deref())
                .unwrap();

        assert_eq!(seq.nodes_count, 5);
        assert_eq!(seq, par);
        assert!(seq.fit.iter().all(|f| f.is_finite()));
    }

    #[test]
    fn semantic_diversity_deduplicates_shared_arcs_and_matches_parallel_bit_exact() {
        let x = Matrix::from_rows(&[vec![0.0], vec![3.0]]).unwrap();
        let y = [0.0, 0.0];
        let trees = vec![ExprNode::Constant(0.0), ExprNode::Constant(4.0)];
        let cfg = SlimConfig::default();
        let pop = SlimPopulation::initialize(trees, &x, &y, None, &cfg, None).unwrap();

        // Two individuals with vectors [0, 0] and [4, 4]: distance = sqrt(32).
        // Pairwise average over 2x2 matrix = (0 + sqrt(32) + sqrt(32) + 0) / 4 = sqrt(32) / 2.
        let expected = 32.0_f64.sqrt() / 2.0;
        let div = pop.semantic_diversity();
        assert!((div - expected).abs() < 1e-12);

        // Population with many unique individuals plus cloned Arc-sharing copies.
        let big_rows: Vec<Vec<f64>> = (0..64)
            .map(|i| {
                vec![
                    (i as f64 * 0.17).sin() * 10.0,
                    (i as f64 * 0.31).cos() * 5.0,
                ]
            })
            .collect();
        let x_big = Matrix::from_rows(&big_rows).unwrap();
        let y_big = vec![0.0; 64];
        let big_trees: Vec<ExprNode> = (0..22)
            .map(|i| ExprNode::Binary {
                op: FunctionOp::Add,
                left: Box::new(ExprNode::Terminal(0)),
                right: Box::new(ExprNode::Constant(i as f64 * 0.5)),
            })
            .collect();
        let mut inds = SlimPopulation::initialize(big_trees, &x_big, &y_big, None, &cfg, None)
            .unwrap()
            .individuals;
        // Clone individuals to create shared `train_agg` Arcs.
        inds.push(inds[0].clone_as_offspring(true));
        inds.push(inds[0].clone_as_offspring(true));
        inds.push(inds[5].clone_as_offspring(true));
        let pop_shared = SlimPopulation::new(inds);

        let pool = cached_thread_pool(4).unwrap();
        let div_seq = pop_shared.semantic_diversity();
        let div_par = pop_shared.semantic_diversity_with_pool(pool.as_deref());
        assert_eq!(div_seq.to_bits(), div_par.to_bits());
        assert!(div_seq.is_finite() && div_seq > 0.0);
    }
}
