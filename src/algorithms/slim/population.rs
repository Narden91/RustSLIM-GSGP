use super::block::{aggregate_arc_semantics, clamp_into};
use super::config::SlimConfig;
use super::individual::SlimIndividual;
use crate::algorithms::common::try_map_maybe_parallel;
use crate::diversity::gsgp_pop_div_from_vectors;
use crate::fitness::evaluate_fitness;
use crate::selection::get_best_indices;
use crate::tree::{EvalScratch, ExprNode};
use crate::types::{Matrix, Result, SlimOperator};

/// Population of SLIM-GSGP individuals at a single generation.
#[derive(Debug, Clone)]
pub struct SlimPopulation {
    pub individuals: Vec<SlimIndividual>,
    pub nodes_count: usize,
    pub fit: Vec<f64>,
}

impl SlimPopulation {
    pub(super) fn from_individuals(individuals: Vec<SlimIndividual>) -> Self {
        let mut nodes_count = 0usize;
        let mut fit = Vec::with_capacity(individuals.len());
        for ind in &individuals {
            nodes_count += ind.nodes_count;
            fit.push(ind.fitness.unwrap_or(f64::NAN));
        }
        Self {
            individuals,
            nodes_count,
            fit,
        }
    }

    pub(super) fn initialize(
        trees: Vec<ExprNode>,
        x_train: &Matrix,
        y_train: &[f64],
        x_test_active: Option<&Matrix>,
        config: &SlimConfig,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<Self> {
        let n_train = x_train.n_rows();
        let version = config.slim_version;
        let reconstruct = config.reconstruct;
        let metric = &config.fitness_function;

        let individuals = try_map_maybe_parallel(
            trees,
            pool,
            || (EvalScratch::new(), Vec::with_capacity(n_train)),
            |(scratch, clamp_buf), expr| {
                let mut ind = SlimIndividual::from_base_expr_with_scratch(
                    version,
                    expr,
                    x_train,
                    x_test_active,
                    reconstruct,
                    scratch,
                )?;
                if let Some(agg) = ind.train_agg_slice() {
                    clamp_into(agg, clamp_buf);
                    ind.fitness = Some(evaluate_fitness(metric, y_train, clamp_buf));
                }
                Ok(ind)
            },
        )?;
        Ok(Self::from_individuals(individuals))
    }

    pub(super) fn semantic_diversity(&self, operator: SlimOperator) -> f64 {
        let agg_vecs: Vec<Vec<f64>> = self
            .individuals
            .iter()
            .map(|ind| {
                ind.aggregated_train_semantics()
                    .unwrap_or_else(|| aggregate_arc_semantics(ind.train_semantics(), operator))
            })
            .collect();
        let refs: Vec<&[f64]> = agg_vecs.iter().map(Vec::as_slice).collect();
        gsgp_pop_div_from_vectors(&refs)
    }

    pub(super) fn select_elites(
        &self,
        n_elites: usize,
        minimization: bool,
    ) -> (Vec<SlimIndividual>, SlimIndividual) {
        let (elite_indices, best_idx) = get_best_indices(&self.fit, n_elites, minimization);
        let elites = elite_indices
            .iter()
            .map(|&i| self.individuals[i].clone())
            .collect();
        let elite = self.individuals[best_idx].clone();
        (elites, elite)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{FitnessKind, FitnessMetric, FunctionOp, SlimVersion};
    use crate::utils::build_thread_pool;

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

        let seq =
            SlimPopulation::initialize(trees.clone(), &x_train, &y_train, None, &cfg, None)
                .unwrap();

        let pool = build_thread_pool(2).unwrap();
        let par = SlimPopulation::initialize(
            trees,
            &x_train,
            &y_train,
            None,
            &cfg,
            pool.as_ref(),
        )
        .unwrap();

        assert_eq!(seq.nodes_count, 5);
        assert_eq!(seq.nodes_count, par.nodes_count);
        assert_eq!(seq.fit, par.fit);
        assert_eq!(seq.individuals, par.individuals);
        assert!(seq.fit.iter().all(|f| f.is_finite()));
    }

    #[test]
    fn semantic_diversity_computes_average_clamped_pairwise_distance() {
        let x = Matrix::from_rows(&[vec![0.0], vec![3.0]]).unwrap();
        let y = [0.0, 0.0];
        let trees = vec![ExprNode::Constant(0.0), ExprNode::Constant(4.0)];
        let cfg = SlimConfig::default();
        let pop = SlimPopulation::initialize(trees, &x, &y, None, &cfg, None).unwrap();

        // Two individuals with vectors [0, 0] and [4, 4]: distance = sqrt(32).
        // Pairwise average over 2x2 matrix = (0 + sqrt(32) + sqrt(32) + 0) / 4 = sqrt(32) / 2.
        let expected = 32.0_f64.sqrt() / 2.0;
        let div = pop.semantic_diversity(SlimOperator::Sum);
        assert!((div - expected).abs() < 1e-12);
    }
}
