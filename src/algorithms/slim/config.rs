use crate::logger::{log_settings, settings_log_path, RunInfo};
use crate::types::{
    default_constants, FitnessKind, FitnessMetric, FunctionOp, InitializerKind, LogLevel, Matrix,
    Result, SlimError, SlimVersion,
};
use crate::utils::{validate_common_inputs, validate_ms_bounds, CommonValidation};
use serde::Serialize;
use std::path::PathBuf;

/// Configuration for [`slim`](super::slim), matching `slim_gsgp.config.slim_config` and
/// `main_slim.py` defaults.
#[derive(Debug, Clone)]
pub struct SlimConfig {
    pub dataset_name: String,
    pub slim_version: SlimVersion,
    pub pop_size: usize,
    pub n_iter: usize,
    pub elitism: bool,
    pub n_elites: usize,
    pub init_depth: usize,
    pub ms_lower: f64,
    pub ms_upper: f64,
    pub p_inflate: f64,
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
    pub copy_parent: bool,
    pub max_depth: Option<usize>,
    pub n_jobs: usize,
    pub tournament_size: usize,
    pub test_elite: bool,
}

impl Default for SlimConfig {
    fn default() -> Self {
        Self {
            dataset_name: "dataset_1".to_string(),
            slim_version: SlimVersion::PlusSig2,
            pop_size: 100,
            n_iter: 1000,
            elitism: true,
            n_elites: 1,
            init_depth: 6,
            ms_lower: 0.0,
            ms_upper: 1.0,
            p_inflate: 0.2,
            log_path: None,
            seed: 74,
            log_level: LogLevel::Basic,
            verbose: false,
            reconstruct: true,
            fitness_function: FitnessMetric::Builtin(FitnessKind::Rmse),
            initializer: InitializerKind::Rhh,
            minimization: true,
            prob_const: 0.2,
            tree_functions: FunctionOp::default_set(),
            tree_constants: default_constants(),
            copy_parent: true,
            max_depth: Some(15),
            n_jobs: 1,
            tournament_size: 2,
            test_elite: true,
        }
    }
}

#[derive(Serialize)]
struct SlimSettingsSnapshot<'a> {
    dataset_name: &'a str,
    slim_version: &'a str,
    pop_size: usize,
    n_iter: usize,
    elitism: bool,
    n_elites: usize,
    init_depth: usize,
    ms_lower: f64,
    ms_upper: f64,
    p_inflate: f64,
    p_deflate: f64,
    seed: u64,
    log_level: u8,
    reconstruct: bool,
    fitness_function: &'a str,
    initializer: &'a str,
    minimization: bool,
    prob_const: f64,
    tree_functions: Vec<&'static str>,
    tree_constants: &'a [f64],
    copy_parent: bool,
    max_depth: Option<usize>,
    n_jobs: usize,
    tournament_size: usize,
    test_elite: bool,
}

impl SlimConfig {
    pub(super) fn effective_elites(&self) -> usize {
        if self.elitism {
            self.n_elites
        } else {
            0
        }
    }

    pub(super) fn validate_inputs(
        &self,
        x_train: &Matrix,
        y_train: &[f64],
        x_test: Option<&Matrix>,
        y_test: Option<&[f64]>,
    ) -> Result<()> {
        validate_common_inputs(&CommonValidation {
            x_train,
            y_train,
            x_test,
            y_test,
            pop_size: self.pop_size,
            n_iter: self.n_iter,
            elitism: self.elitism,
            n_elites: self.n_elites,
            init_depth: self.init_depth,
            prob_const: self.prob_const,
            tree_functions: &self.tree_functions,
            tree_constants: &self.tree_constants,
            n_jobs: self.n_jobs,
            tournament_size: self.tournament_size,
        })?;
        validate_ms_bounds(self.ms_lower, self.ms_upper)?;
        if !self.p_inflate.is_finite() || !(0.0..=1.0).contains(&self.p_inflate) {
            return Err(SlimError::InvalidConfig(format!(
                "p_inflate must be between 0 and 1, got {}",
                self.p_inflate
            )));
        }
        if let Some(max_depth) = self.max_depth {
            let min_allowed = self.init_depth.saturating_add(6);
            if max_depth < min_allowed {
                return Err(SlimError::InvalidConfig(format!(
                    "max_depth ({max_depth}) must be at least init_depth + 6 ({min_allowed})"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn write_settings_if_logged(
        &self,
        test_elite: bool,
        run_info: &RunInfo,
    ) -> Result<()> {
        let Some(log_path) = &self.log_path else {
            return Ok(());
        };
        if self.log_level == LogLevel::None {
            return Ok(());
        }
        let snapshot = SlimSettingsSnapshot {
            dataset_name: &self.dataset_name,
            slim_version: self.slim_version.as_str(),
            pop_size: self.pop_size,
            n_iter: self.n_iter,
            elitism: self.elitism,
            n_elites: self.effective_elites(),
            init_depth: self.init_depth,
            ms_lower: self.ms_lower,
            ms_upper: self.ms_upper,
            p_inflate: self.p_inflate,
            p_deflate: 1.0 - self.p_inflate,
            seed: self.seed,
            log_level: self.log_level.as_u8(),
            reconstruct: self.reconstruct,
            fitness_function: self.fitness_function.name(),
            initializer: self.initializer.name(),
            minimization: self.minimization,
            prob_const: self.prob_const,
            tree_functions: self.tree_functions.iter().map(|f| f.name()).collect(),
            tree_constants: &self.tree_constants,
            copy_parent: self.copy_parent,
            max_depth: self.max_depth,
            n_jobs: self.n_jobs,
            tournament_size: self.tournament_size,
            test_elite,
        };
        let json = serde_json::to_string(&snapshot)?;
        let settings_path = settings_log_path(log_path);
        log_settings(&settings_path, &run_info.run_id, &json)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_matches_python_slim_defaults() {
        let cfg = SlimConfig::default();
        assert_eq!(cfg.dataset_name, "dataset_1");
        assert_eq!(cfg.slim_version, SlimVersion::PlusSig2);
        assert_eq!(cfg.pop_size, 100);
        assert_eq!(cfg.n_iter, 1000);
        assert!(cfg.elitism);
        assert_eq!(cfg.n_elites, 1);
        assert_eq!(cfg.init_depth, 6);
        assert_eq!(cfg.ms_lower, 0.0);
        assert_eq!(cfg.ms_upper, 1.0);
        assert_eq!(cfg.p_inflate, 0.2);
        assert!(cfg.log_path.is_none());
        assert_eq!(cfg.seed, 74);
        assert_eq!(cfg.log_level, LogLevel::Basic);
        assert!(!cfg.verbose);
        assert!(cfg.reconstruct);
        assert_eq!(cfg.fitness_function.name(), "rmse");
        assert_eq!(cfg.initializer, InitializerKind::Rhh);
        assert!(cfg.minimization);
        assert_eq!(cfg.prob_const, 0.2);
        assert_eq!(cfg.tree_functions, FunctionOp::default_set());
        assert_eq!(cfg.tree_constants, default_constants());
        assert!(cfg.copy_parent);
        assert_eq!(cfg.max_depth, Some(15));
        assert_eq!(cfg.n_jobs, 1);
        assert_eq!(cfg.tournament_size, 2);
        assert!(cfg.test_elite);
    }
}
