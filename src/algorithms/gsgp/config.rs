use crate::logger::{log_settings, settings_log_path, RunInfo};
use crate::types::{
    default_constants, FitnessKind, FitnessMetric, FunctionOp, InitializerKind, LogLevel, Matrix,
    Result, SlimError,
};
use crate::utils::{validate_common_inputs, validate_ms_bounds, CommonValidation};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

pub(super) const ALGO_NAME: &str = "StandardGSGP";

/// Geometric semantic mutation operator used by Standard GSGP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GsgpMutator {
    /// `t + ms * (sigmoid(r1) - sigmoid(r2))` (matches `standard_geometric_mutation`).
    #[default]
    StandardTwoTrees,
    /// `t + ms * (1.0 - 2.0 / (1.0 + |r1|))` using raw `r1` (matches `standard_one_tree_geometric_mutation`).
    StandardOneTree,
    /// `t * (1.0 + ms * (sigmoid(r1) - sigmoid(r2)))` (matches `product_two_trees_geometric_mutation`).
    ProductTwoTrees,
    /// `t * (1.0 + ms * (1.0 - 2.0 / (1.0 + |r1|)))` using raw `r1` (matches `product_one_trees_geometric_mutation`).
    ProductOneTree,
}

impl GsgpMutator {
    pub const fn name(self) -> &'static str {
        match self {
            Self::StandardTwoTrees => "standard_geometric_mutation",
            Self::StandardOneTree => "standard_one_tree_geometric_mutation",
            Self::ProductTwoTrees => "product_two_trees_geometric_mutation",
            Self::ProductOneTree => "product_one_trees_geometric_mutation",
        }
    }
}

impl fmt::Display for GsgpMutator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Configuration for Standard GSGP, with defaults matching `gsgp_config.py` and `main_gsgp.py`.
#[derive(Debug, Clone)]
pub struct GsgpConfig {
    pub dataset_name: String,
    pub pop_size: usize,
    pub n_iter: usize,
    pub p_xo: f64,
    pub elitism: bool,
    pub n_elites: usize,
    pub init_depth: usize,
    pub ms_lower: f64,
    pub ms_upper: f64,
    pub mutator: GsgpMutator,
    pub log_path: Option<PathBuf>,
    pub seed: u64,
    pub log_level: LogLevel,
    pub verbose: bool,
    pub reconstruct: bool,
    pub fitness_function: FitnessMetric,
    pub initializer: InitializerKind,
    pub minimization: bool,
    pub prob_const: f64,
    pub tree_functions: Vec<FunctionOp>,
    pub tree_constants: Vec<f64>,
    pub n_jobs: usize,
    pub tournament_size: usize,
    pub test_elite: bool,
}

impl Default for GsgpConfig {
    fn default() -> Self {
        Self {
            dataset_name: "dataset_1".to_string(),
            pop_size: 100,
            n_iter: 1000,
            p_xo: 0.0,
            elitism: true,
            n_elites: 1,
            init_depth: 8,
            ms_lower: 0.0,
            ms_upper: 1.0,
            mutator: GsgpMutator::StandardTwoTrees,
            log_path: None,
            seed: 74,
            log_level: LogLevel::Basic,
            verbose: false,
            reconstruct: false,
            fitness_function: FitnessMetric::Builtin(FitnessKind::Rmse),
            initializer: InitializerKind::Rhh,
            minimization: true,
            prob_const: 0.2,
            tree_functions: FunctionOp::default_set(),
            tree_constants: default_constants(),
            n_jobs: 1,
            tournament_size: 2,
            test_elite: true,
        }
    }
}

#[derive(Serialize)]
struct GsgpSettingsSummary<'a> {
    algo: &'static str,
    dataset_name: &'a str,
    pop_size: usize,
    n_iter: usize,
    p_xo: f64,
    p_m: f64,
    elitism: bool,
    n_elites: usize,
    init_depth: usize,
    ms_lower: f64,
    ms_upper: f64,
    mutator: GsgpMutator,
    seed: u64,
    log_level: LogLevel,
    verbose: bool,
    reconstruct: bool,
    fitness_function: &'a str,
    initializer: InitializerKind,
    minimization: bool,
    prob_const: f64,
    tree_functions: &'a [FunctionOp],
    tree_constants: &'a [f64],
    n_jobs: usize,
    tournament_size: usize,
    test_elite: bool,
}

pub(super) fn validate_gsgp_config(
    x_train: &Matrix,
    y_train: &[f64],
    x_test: Option<&Matrix>,
    y_test: Option<&[f64]>,
    config: &GsgpConfig,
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
    validate_ms_bounds(config.ms_lower, config.ms_upper)?;
    if !config.p_xo.is_finite() || !(0.0..=1.0).contains(&config.p_xo) {
        return Err(SlimError::InvalidConfig(format!(
            "p_xo must be between 0 and 1, got {}",
            config.p_xo
        )));
    }
    Ok(())
}

pub(super) fn write_settings_if_enabled(
    config: &GsgpConfig,
    run_info: &RunInfo,
    effective_n_elites: usize,
    effective_test_elite: bool,
) -> Result<()> {
    let Some(log_path) = config
        .log_path
        .as_deref()
        .filter(|_| config.log_level != LogLevel::None)
    else {
        return Ok(());
    };

    let summary = GsgpSettingsSummary {
        algo: ALGO_NAME,
        dataset_name: &config.dataset_name,
        pop_size: config.pop_size,
        n_iter: config.n_iter,
        p_xo: config.p_xo,
        p_m: 1.0 - config.p_xo,
        elitism: config.elitism,
        n_elites: effective_n_elites,
        init_depth: config.init_depth,
        ms_lower: config.ms_lower,
        ms_upper: config.ms_upper,
        mutator: config.mutator,
        seed: config.seed,
        log_level: config.log_level,
        verbose: config.verbose,
        reconstruct: config.reconstruct,
        fitness_function: config.fitness_function.name(),
        initializer: config.initializer,
        minimization: config.minimization,
        prob_const: config.prob_const,
        tree_functions: &config.tree_functions,
        tree_constants: &config.tree_constants,
        n_jobs: config.n_jobs,
        tournament_size: config.tournament_size,
        test_elite: effective_test_elite,
    };
    let settings_json = serde_json::to_string(&summary)?;
    log_settings(
        &settings_log_path(log_path),
        &run_info.run_id,
        &settings_json,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_python_gsgp_config() {
        let cfg = GsgpConfig::default();
        assert_eq!(cfg.dataset_name, "dataset_1");
        assert_eq!(cfg.pop_size, 100);
        assert_eq!(cfg.n_iter, 1000);
        assert_eq!(cfg.p_xo, 0.0);
        assert!(cfg.elitism);
        assert_eq!(cfg.n_elites, 1);
        assert_eq!(cfg.init_depth, 8);
        assert_eq!(cfg.ms_lower, 0.0);
        assert_eq!(cfg.ms_upper, 1.0);
        assert_eq!(cfg.mutator, GsgpMutator::StandardTwoTrees);
        assert!(cfg.log_path.is_none());
        assert_eq!(cfg.seed, 74);
        assert_eq!(cfg.log_level, LogLevel::Basic);
        assert!(!cfg.verbose);
        assert!(!cfg.reconstruct);
        assert_eq!(cfg.fitness_function.name(), "rmse");
        assert_eq!(cfg.initializer, InitializerKind::Rhh);
        assert!(cfg.minimization);
        assert_eq!(cfg.prob_const, 0.2);
        assert_eq!(cfg.tree_functions, FunctionOp::default_set());
        assert_eq!(cfg.tree_constants, default_constants());
        assert_eq!(cfg.n_jobs, 1);
        assert_eq!(cfg.tournament_size, 2);
        assert!(cfg.test_elite);
    }
}
