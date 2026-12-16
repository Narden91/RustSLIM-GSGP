use super::individual::GpIndividual;
use crate::algorithms::common::{self, BoundedExprCache};
use crate::fitness::evaluate_fitness;
use crate::tree::{EvalScratch, ExprNode};
use crate::types::{FitnessMetric, Matrix, Result, SlimError};
use crate::utils::{build_thread_pool, check_matching_samples};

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
        check_matching_samples(x, y)?;
        if self.individuals.is_empty() {
            self.fit.clear();
            return Ok(());
        }

        let n_rows = x.n_rows();
        let indices: Vec<usize> = (0..self.individuals.len()).collect();
        let individuals = &self.individuals;
        let fits = common::try_map_maybe_parallel(
            indices,
            pool,
            || (EvalScratch::new(), Vec::with_capacity(n_rows)),
            |(scratch, pred_buf), idx| {
                eval_expr_fit(&individuals[idx].expr, metric, x, y, scratch, pred_buf)
            },
        )?;
        for (ind, &f) in self.individuals.iter_mut().zip(fits.iter()) {
            ind.fitness = Some(f);
        }
        self.fit = fits;
        Ok(())
    }

    pub(super) fn evaluate_cached(
        &mut self,
        metric: &FitnessMetric,
        x: &Matrix,
        y: &[f64],
        pool: Option<&rayon::ThreadPool>,
        cache: &mut BoundedExprCache<f64>,
    ) -> Result<()> {
        check_matching_samples(x, y)?;

        let mut fits = vec![0.0_f64; self.individuals.len()];
        let mut misses = Vec::new();

        for (idx, ind) in self.individuals.iter_mut().enumerate() {
            if let Some(f) = ind.fitness {
                fits[idx] = f;
            } else if let Some(&f) = cache.get(&ind.expr) {
                ind.fitness = Some(f);
                fits[idx] = f;
            } else {
                misses.push(idx);
            }
        }

        if !misses.is_empty() {
            let n_rows = x.n_rows();
            let individuals = &self.individuals;
            let evaluated = common::try_map_maybe_parallel(
                misses,
                pool,
                || (EvalScratch::new(), Vec::with_capacity(n_rows)),
                |(scratch, pred_buf), idx| {
                    let fit =
                        eval_expr_fit(&individuals[idx].expr, metric, x, y, scratch, pred_buf)?;
                    Ok((idx, fit))
                },
            )?;

            for (idx, f) in evaluated {
                let ind = &mut self.individuals[idx];
                ind.fitness = Some(f);
                fits[idx] = f;
                let entry_bytes = ind.node_count.saturating_mul(32).saturating_add(8);
                cache.insert(&ind.expr, f, entry_bytes);
            }
        }

        self.fit = fits;
        Ok(())
    }
}

fn eval_expr_fit(
    expr: &ExprNode,
    metric: &FitnessMetric,
    x: &Matrix,
    y: &[f64],
    scratch: &mut EvalScratch,
    pred_buf: &mut Vec<f64>,
) -> Result<f64> {
    expr.eval_into(x, scratch, pred_buf)?;
    Ok(evaluate_fitness(metric, y, pred_buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitness::rmse;
    use crate::tree::ExprNode;
    use crate::types::{FitnessKind, FunctionOp};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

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

    #[test]
    fn evaluate_cached_reuses_hits_and_elites_and_matches_uncached_bit_exact() {
        let (x, y) = super::super::small_dataset();
        let e_add = ExprNode::Binary {
            op: FunctionOp::Add,
            left: Box::new(ExprNode::Terminal(0)),
            right: Box::new(ExprNode::Terminal(1)),
        };
        let e_mul = ExprNode::Binary {
            op: FunctionOp::Multiply,
            left: Box::new(ExprNode::Terminal(0)),
            right: Box::new(ExprNode::Constant(1.5)),
        };
        let e_div = ExprNode::Binary {
            op: FunctionOp::Divide,
            left: Box::new(ExprNode::Terminal(1)),
            right: Box::new(ExprNode::Terminal(0)),
        };
        let e_new = ExprNode::Binary {
            op: FunctionOp::Subtract,
            left: Box::new(e_mul.clone()),
            right: Box::new(ExprNode::Constant(0.25)),
        };

        let gen0_inds = vec![
            GpIndividual::from_expr(e_add.clone()),
            GpIndividual::from_expr(e_mul.clone()),
            GpIndividual::from_expr(e_div.clone()),
            GpIndividual::from_expr(e_add.clone()),
        ];

        let metric = FitnessMetric::from(FitnessKind::Rmse);
        let pool4 = build_thread_pool(4).unwrap();

        let mut uncached_1t = GpPopulation::new(gen0_inds.clone());
        let mut uncached_4t = GpPopulation::new(gen0_inds.clone());
        uncached_1t.evaluate_with_pool(&metric, &x, &y, None).unwrap();
        uncached_4t
            .evaluate_with_pool(&metric, &x, &y, pool4.as_ref())
            .unwrap();

        let eval_calls_1t = Arc::new(AtomicUsize::new(0));
        let counter_1t = Arc::clone(&eval_calls_1t);
        let counting_metric_1t = FitnessMetric::custom("counting_rmse", move |yt, yp| {
            counter_1t.fetch_add(1, Ordering::Relaxed);
            rmse(yt, yp)
        });

        let eval_calls_4t = Arc::new(AtomicUsize::new(0));
        let counter_4t = Arc::clone(&eval_calls_4t);
        let counting_metric_4t = FitnessMetric::custom("counting_rmse", move |yt, yp| {
            counter_4t.fetch_add(1, Ordering::Relaxed);
            rmse(yt, yp)
        });

        let mut cache_1t = BoundedExprCache::<f64>::new(64, 64 * 1024);
        let mut cache_4t = BoundedExprCache::<f64>::new(64, 64 * 1024);

        let mut cached_1t = GpPopulation::new(gen0_inds.clone());
        let mut cached_4t = GpPopulation::new(gen0_inds);
        cached_1t
            .evaluate_cached(&counting_metric_1t, &x, &y, None, &mut cache_1t)
            .unwrap();
        cached_4t
            .evaluate_cached(&counting_metric_4t, &x, &y, pool4.as_ref(), &mut cache_4t)
            .unwrap();

        for i in 0..cached_1t.len() {
            let ref_bits = uncached_1t.fit[i].to_bits();
            assert_eq!(uncached_4t.fit[i].to_bits(), ref_bits);
            assert_eq!(cached_1t.fit[i].to_bits(), ref_bits);
            assert_eq!(cached_4t.fit[i].to_bits(), ref_bits);
            assert_eq!(cached_1t.individuals[i].fitness.unwrap().to_bits(), ref_bits);
            assert_eq!(cached_4t.individuals[i].fitness.unwrap().to_bits(), ref_bits);
        }

        // Gen 1: surviving elite (pre-evaluated), two previously cached exprs, and one new expr.
        let calls_before_gen1_1t = eval_calls_1t.load(Ordering::Relaxed);
        let calls_before_gen1_4t = eval_calls_4t.load(Ordering::Relaxed);
        let surviving_elite = cached_1t.individuals[0].clone();
        assert!(surviving_elite.fitness.is_some());

        let gen1_inds = vec![
            surviving_elite,
            GpIndividual::from_expr(e_mul),
            GpIndividual::from_expr(e_div),
            GpIndividual::from_expr(e_new),
        ];

        let mut gen1_uncached_1t = GpPopulation::new(gen1_inds.clone());
        let mut gen1_uncached_4t = GpPopulation::new(gen1_inds.clone());
        gen1_uncached_1t
            .evaluate_with_pool(&metric, &x, &y, None)
            .unwrap();
        gen1_uncached_4t
            .evaluate_with_pool(&metric, &x, &y, pool4.as_ref())
            .unwrap();

        let mut gen1_cached_1t = GpPopulation::new(gen1_inds.clone());
        let mut gen1_cached_4t = GpPopulation::new(gen1_inds);
        gen1_cached_1t
            .evaluate_cached(&counting_metric_1t, &x, &y, None, &mut cache_1t)
            .unwrap();
        gen1_cached_4t
            .evaluate_cached(&counting_metric_4t, &x, &y, pool4.as_ref(), &mut cache_4t)
            .unwrap();

        // Only the single novel expression should have been evaluated in Gen 1.
        assert_eq!(
            eval_calls_1t.load(Ordering::Relaxed) - calls_before_gen1_1t,
            1
        );
        assert_eq!(
            eval_calls_4t.load(Ordering::Relaxed) - calls_before_gen1_4t,
            1
        );

        for i in 0..gen1_cached_1t.len() {
            let ref_bits = gen1_uncached_1t.fit[i].to_bits();
            assert_eq!(gen1_uncached_4t.fit[i].to_bits(), ref_bits);
            assert_eq!(gen1_cached_1t.fit[i].to_bits(), ref_bits);
            assert_eq!(gen1_cached_4t.fit[i].to_bits(), ref_bits);
            assert_eq!(
                gen1_cached_1t.individuals[i].fitness.unwrap().to_bits(),
                ref_bits
            );
            assert_eq!(
                gen1_cached_4t.individuals[i].fitness.unwrap().to_bits(),
                ref_bits
            );
        }
    }
}
