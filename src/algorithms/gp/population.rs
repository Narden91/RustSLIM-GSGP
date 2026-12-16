use super::individual::{ensure_matching_samples, GpIndividual};
use crate::fitness::evaluate_fitness;
use crate::types::{FitnessMetric, Matrix, Result, SlimError};
use crate::utils::build_thread_pool;
use rayon::prelude::*;

/// Population of GP individuals and their cached fitness vector.
#[derive(Debug, Clone)]
pub struct GpPopulation {
    pub individuals: Vec<GpIndividual>,
    pub nodes_count: usize,
    pub fit: Vec<f64>,
}

impl GpPopulation {
    /// Creates a population and sums node counts across all individuals.
    pub fn new(individuals: Vec<GpIndividual>) -> Self {
        let nodes_count = individuals.iter().map(|ind| ind.node_count).sum();
        Self {
            individuals,
            nodes_count,
            fit: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.individuals.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.individuals.is_empty()
    }

    /// Evaluates all individuals on `(x, y)` using `n_jobs` worker threads (1 = sequential).
    pub fn evaluate(
        &mut self,
        metric: &FitnessMetric,
        x: &Matrix,
        y: &[f64],
        n_jobs: usize,
    ) -> Result<()> {
        if n_jobs == 0 {
            return Err(SlimError::InvalidConfig("n_jobs must be at least 1".into()));
        }
        let pool = build_thread_pool(n_jobs)?;
        self.evaluate_with_pool(metric, x, y, pool.as_ref())
    }

    pub(super) fn evaluate_with_pool(
        &mut self,
        metric: &FitnessMetric,
        x: &Matrix,
        y: &[f64],
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<()> {
        ensure_matching_samples(x, y)?;
        let fits: Vec<f64> = match pool {
            Some(tp) => tp.install(|| {
                self.individuals
                    .par_iter()
                    .map(|ind| eval_individual_fit(ind, metric, x, y))
                    .collect::<Result<Vec<f64>>>()
            })?,
            None => self
                .individuals
                .iter()
                .map(|ind| eval_individual_fit(ind, metric, x, y))
                .collect::<Result<Vec<f64>>>()?,
        };
        for (ind, &f) in self.individuals.iter_mut().zip(fits.iter()) {
            ind.fitness = Some(f);
        }
        self.fit = fits;
        Ok(())
    }
}

fn eval_individual_fit(
    ind: &GpIndividual,
    metric: &FitnessMetric,
    x: &Matrix,
    y: &[f64],
) -> Result<f64> {
    let preds = ind.predict(x)?;
    Ok(evaluate_fitness(metric, y, &preds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::ExprNode;
    use crate::types::{FitnessKind, FunctionOp};

    #[test]
    fn population_sequential_and_parallel_eval_match() {
        let (x, y) = super::super::small_dataset();
        let trees = vec![
            GpIndividual::from_expr(ExprNode::Terminal(0)),
            GpIndividual::from_expr(ExprNode::Terminal(1)),
            GpIndividual::from_expr(ExprNode::Binary {
                op: FunctionOp::Add,
                left: Box::new(ExprNode::Terminal(0)),
                right: Box::new(ExprNode::Terminal(1)),
            }),
        ];
        let metric = FitnessMetric::from(FitnessKind::Rmse);

        let mut seq = GpPopulation::new(trees.clone());
        let mut par = GpPopulation::new(trees);
        assert_eq!(seq.len(), 3);
        assert!(!seq.is_empty());
        assert_eq!(seq.nodes_count, 5);

        seq.evaluate(&metric, &x, &y, 1).unwrap();
        par.evaluate(&metric, &x, &y, 2).unwrap();
        assert_eq!(seq.fit, par.fit);
        assert_eq!(seq.individuals, par.individuals);
        assert!(seq.evaluate(&metric, &x, &y, 0).is_err());
    }
}
