use crate::algorithms::common;
use crate::types::{
    default_constants, FitnessKind, FitnessMetric, FunctionOp, InitializerKind, LogLevel, Matrix,
    Result, SlimError,
};
use crate::utils::{validate_common_inputs, CommonValidation};
use serde::Serialize;
use std::path::PathBuf;

pub(super) const ALGO_NAME: &str = "StandardGP";

/// Configuration for the Standard Genetic Programming (`gp`) algorithm.
#[derive(Debug, Clone)]
pub struct GpConfig {
    pub dataset_name: String,
    pub pop_size: usize,
    pub n_iter: usize,
    pub p_xo: f64,
    pub elitism: bool,
    pub n_elites: usize,
    pub max_depth: Option<usize>,
    pub init_depth: usize,
    pub log_path: Option<PathBuf>,
    pub seed: u64,
    pub log_level: LogLevel,
    pub verbose: bool,
    pub minimization: bool,
    pub fitness_function: FitnessMetric,
    pub initializer: InitializerKind,
    pub n_jobs: usize,
    pub prob_const: f64,
    pub tree_functions: Vec<FunctionOp>,
    pub tree_constants: Vec<f64>,
    pub tournament_size: usize,
    pub test_elite: bool,
}

impl Default for GpConfig {
    fn default() -> Self {
        Self {
            dataset_name: "dataset_1".to_string(),
            pop_size: 100,
            n_iter: 1000,
            p_xo: 0.8,
            elitism: true,
            n_elites: 1,
            max_depth: Some(17),
            init_depth: 6,
            log_path: None,
            seed: 74,
            log_level: LogLevel::Basic,
            verbose: false,
            minimization: true,
            fitness_function: FitnessMetric::Builtin(FitnessKind::Rmse),
            initializer: InitializerKind::Rhh,
            n_jobs: 1,
            prob_const: 0.0,
            tree_functions: FunctionOp::default_set(),
            tree_constants: default_constants(),
            tournament_size: 2,
            test_elite: true,
        }
    }
}

pub(super) fn validate_gp_inputs(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GpConfig,
) -> Result<()> {
    validate_common_inputs(&CommonValidation {
        x_train,
        y_train,
        x_test,
        y_test,
        pop_size: config.pop_size,
        n_iter: config.n_iter,
        elitism: config.elitism,
        n_elites: config.n_elites,
        init_depth: config.init_depth,
        prob_const: config.prob_const,
        tree_functions: &config.tree_functions,
        tree_constants: &config.tree_constants,
        n_jobs: config.n_jobs,
        tournament_size: config.tournament_size,
    })?;

    common::validate_probability("p_xo", config.p_xo)?;

    if let Some(max_depth) = config.max_depth {
        if max_depth < config.init_depth {
            return Err(SlimError::InvalidConfig(format!(
                "max_depth ({max_depth}) must be at least init_depth ({})",
                config.init_depth
            )));
        }
    }

    Ok(())
}

#[derive(Serialize)]
pub(super) struct GpSettingsRecord<'a> {
    algo: &'static str,
    dataset_name: &'a str,
    pop_size: usize,
    n_iter: usize,
    p_xo: f64,
    p_m: f64,
    elitism: bool,
    n_elites: usize,
    max_depth: Option<usize>,
    init_depth: usize,
    seed: u64,
    log_level: u8,
    verbose: bool,
    minimization: bool,
    fitness_function: &'a str,
    initializer: &'static str,
    n_jobs: usize,
    prob_const: f64,
    tree_functions: Vec<&'static str>,
    tree_constants: &'a [f64],
    tournament_size: usize,
    test_elite: bool,
}

pub(super) fn settings_record(
    config: &GpConfig,
    effective_n_elites: usize,
    effective_test_elite: bool,
) -> GpSettingsRecord<'_> {
    GpSettingsRecord {
        algo: ALGO_NAME,
        dataset_name: &config.dataset_name,
        pop_size: config.pop_size,
        n_iter: config.n_iter,
        p_xo: config.p_xo,
        p_m: 1.0 - config.p_xo,
        elitism: config.elitism,
        n_elites: effective_n_elites,
        max_depth: config.max_depth,
        init_depth: config.init_depth,
        seed: config.seed,
        log_level: config.log_level.as_u8(),
        verbose: config.verbose,
        minimization: config.minimization,
        fitness_function: config.fitness_function.name(),
        initializer: config.initializer.name(),
        n_jobs: config.n_jobs,
        prob_const: config.prob_const,
        tree_functions: config.tree_functions.iter().map(|f| f.name()).collect(),
        tree_constants: &config.tree_constants,
        tournament_size: config.tournament_size,
        test_elite: effective_test_elite,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_matches_python_defaults() {
        let cfg = GpConfig::default();
        assert_eq!(cfg.dataset_name, "dataset_1");
        assert_eq!(cfg.pop_size, 100);
        assert_eq!(cfg.n_iter, 1000);
        assert_eq!(cfg.p_xo, 0.8);
        assert!(cfg.elitism);
        assert_eq!(cfg.n_elites, 1);
        assert_eq!(cfg.max_depth, Some(17));
        assert_eq!(cfg.init_depth, 6);
        assert!(cfg.log_path.is_none());
        assert_eq!(cfg.seed, 74);
        assert_eq!(cfg.log_level, LogLevel::Basic);
        assert!(!cfg.verbose);
        assert!(cfg.minimization);
        assert_eq!(cfg.fitness_function.name(), "rmse");
        assert_eq!(cfg.initializer, InitializerKind::Rhh);
        assert_eq!(cfg.n_jobs, 1);
        assert_eq!(cfg.prob_const, 0.0);
        assert_eq!(cfg.tree_functions, FunctionOp::default_set());
        assert_eq!(cfg.tree_constants, default_constants());
        assert_eq!(cfg.tournament_size, 2);
        assert!(cfg.test_elite);
    }

    #[test]
    fn validate_gp_inputs_rejects_invalid_p_xo_and_max_depth() {
        let (x, y) = super::super::small_dataset();
        let base = GpConfig {
            pop_size: 4,
            n_iter: 1,
            init_depth: 3,
            max_depth: Some(5),
            ..GpConfig::default()
        };
        assert!(validate_gp_inputs(&x, &y, None, None, &base).is_ok());

        for bad_p_xo in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            let cfg = GpConfig {
                p_xo: bad_p_xo,
                ..base.clone()
            };
            assert!(matches!(
                validate_gp_inputs(&x, &y, None, None, &cfg),
                Err(SlimError::InvalidConfig(_))
            ));
        }

        let shallow = GpConfig {
            max_depth: Some(2),
            ..base
        };
        assert!(matches!(
            validate_gp_inputs(&x, &y, None, None, &shallow),
            Err(SlimError::InvalidConfig(_))
        ));
    }

    #[test]
    fn settings_record_captures_effective_fields() {
        let cfg = GpConfig {
            dataset_name: "toy".to_string(),
            p_xo: 0.75,
            elitism: false,
            n_elites: 3,
            test_elite: true,
            ..GpConfig::default()
        };
        let rec = settings_record(&cfg, 0, false);
        assert_eq!(rec.algo, ALGO_NAME);
        assert_eq!(rec.dataset_name, "toy");
        assert_eq!(rec.p_xo, 0.75);
        assert!((rec.p_m - 0.25).abs() < 1e-15);
        assert_eq!(rec.n_elites, 0);
        assert!(!rec.test_elite);
    }
}
