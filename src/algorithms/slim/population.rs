use super::block::aggregate_arc_semantics;
use super::config::SlimConfig;
use super::individual::SlimIndividual;
use crate::diversity::gsgp_pop_div_from_vectors;
use crate::fitness::evaluate_fitness;
use crate::selection::get_best_indices;
use crate::tree::ExprNode;
use crate::types::{FitnessMetric, Matrix, Result, SlimOperator};
use rayon::prelude::*;

/// Population of SLIM-GSGP individuals at a single generation.
#[derive(Debug, Clone)]
pub struct SlimPopulation {
    pub individuals: Vec<SlimIndividual>,
    pub nodes_count: usize,
    pub fit: Vec<f64>,
}

impl SlimPopulation {
    pub(super) fn from_individuals(individuals: Vec<SlimIndividual>) -> Self {
        let nodes_count = individuals.iter().map(|ind| ind.nodes_count).sum();
        let fit = vec![f64::NAN; individuals.len()];
        Self {
            individuals,
            nodes_count,
            fit,
        }
    }

    pub(super) fn initialize(
        trees: Vec<ExprNode>,
        x_train: &Matrix,
        x_test_active: Option<&Matrix>,
        config: &SlimConfig,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<Self> {
        let build_one = |expr: ExprNode| {
            SlimIndividual::from_base_expr(
                config.slim_version,
                expr,
                x_train,
                x_test_active,
                config.reconstruct,
            )
        };

        let individuals: Vec<SlimIndividual> = match pool {
            Some(p) => p.install(|| {
                trees
                    .into_par_iter()
                    .map(build_one)
                    .collect::<Result<Vec<_>>>()
            })?,
            None => trees.into_iter().map(build_one).collect::<Result<Vec<_>>>()?,
        };
        Ok(Self::from_individuals(individuals))
    }

    pub(super) fn evaluate(
        &mut self,
        y_train: &[f64],
        metric: &FitnessMetric,
        operator: SlimOperator,
        pool: Option<&rayon::ThreadPool>,
    ) {
        let eval_one = |ind: &SlimIndividual| -> f64 {
            let agg = aggregate_arc_semantics(ind.train_semantics(), operator);
            evaluate_fitness(metric, y_train, &agg)
        };
        let fits: Vec<f64> = match pool {
            Some(p) => p.install(|| self.individuals.par_iter().map(eval_one).collect()),
            None => self.individuals.iter().map(eval_one).collect(),
        };
        for (ind, &f) in self.individuals.iter_mut().zip(fits.iter()) {
            ind.fitness = Some(f);
        }
        self.fit = fits;
    }

    pub(super) fn semantic_diversity(&self, operator: SlimOperator) -> f64 {
        let agg_vecs: Vec<Vec<f64>> = self
            .individuals
            .iter()
            .map(|ind| aggregate_arc_semantics(ind.train_semantics(), operator))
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
    use crate::types::{FitnessKind, FunctionOp, SlimVersion};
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
            ..SlimConfig::default()
        };
        let metric = FitnessMetric::Builtin(FitnessKind::Rmse);

        let mut seq = SlimPopulation::initialize(trees.clone(), &x_train, None, &cfg, None).unwrap();
        seq.evaluate(&y_train, &metric, SlimOperator::Sum, None);

        let pool = build_thread_pool(2).unwrap();
        let mut par =
            SlimPopulation::initialize(trees, &x_train, None, &cfg, pool.as_ref()).unwrap();
        par.evaluate(&y_train, &metric, SlimOperator::Sum, pool.as_ref());

        assert_eq!(seq.nodes_count, 5);
        assert_eq!(seq.nodes_count, par.nodes_count);
        assert_eq!(seq.fit, par.fit);
        assert_eq!(seq.individuals, par.individuals);
    }

    #[test]
    fn semantic_diversity_computes_average_clamped_pairwise_distance() {
        let x = Matrix::from_rows(&[vec![0.0], vec![3.0]]).unwrap();
        let trees = vec![ExprNode::Constant(0.0), ExprNode::Constant(4.0)];
        let cfg = SlimConfig::default();
        let pop = SlimPopulation::initialize(trees, &x, None, &cfg, None).unwrap();

        // Two individuals with vectors [0, 0] and [4, 4]: distance = sqrt(32).
        // Pairwise average over 2x2 matrix = (0 + sqrt(32) + sqrt(32) + 0) / 4 = sqrt(32) / 2.
        let expected = 32.0_f64.sqrt() / 2.0;
        let div = pop.semantic_diversity(SlimOperator::Sum);
        assert!((div - expected).abs() < 1e-12);
    }
}
