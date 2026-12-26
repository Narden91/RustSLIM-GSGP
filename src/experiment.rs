//! Organized, atomic persistence for SLIM-GSGP experiment bundles.
//!
//! Creates a structured experiment directory (`metrics/`, `models/`, `stn/`, `plots/`) with a
//! top-level `manifest.json` so trained models, explainability reports, Search Trajectory
//! Networks, per-run summaries, and generation-by-generation convergence curves can be archived
//! deterministically and plotted without ad-hoc file layouts.
//!
//! All file writes are atomic (write to a sibling temporary file, sync, then rename), and
//! artifact names are validated to prevent path traversal outside the experiment directory.

use crate::algorithms::slim::SlimIndividual;
use crate::explain::{format_slim_tree, to_slim_dot, FormatOptions, SlimExplanation};
use crate::fs_io::{
    load_json, push_csv_escaped, save_json_atomic, write_atomic, write_atomic_with,
};
use crate::stats::{summarize_sample, GroupMetricSummary};
use crate::stn::{classify_transition, RunTrajectory, StnGraph, TransitionKind};
use crate::types::{Result, SlimError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};

/// Schema version recorded in [`ExperimentManifest::schema_version`].
pub const EXPERIMENT_SCHEMA_VERSION: u32 = 1;

/// Dataset metadata, baseline scores, and hyperparameter snapshot recorded in a manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetSummary {
    /// Canonical snake_case dataset identifier (for example, `"concrete_strength"`).
    pub dataset: String,
    /// Human-readable display name used in reports and plots.
    pub display_name: String,
    /// Physical or domain unit of the target variable (for example, `"MPa"`).
    pub unit: String,
    /// Train/test split specification (for example, `"70/30"`).
    pub split: String,
    /// Number of training rows.
    pub n_train: usize,
    /// Number of held-out test rows.
    pub n_test: usize,
    /// Mean of the training target vector `y_train`.
    pub train_mean: f64,
    /// Training RMSE achieved by predicting the constant [`DatasetSummary::train_mean`].
    pub train_mean_train_rmse: f64,
    /// Held-out test RMSE achieved by predicting the constant [`DatasetSummary::train_mean`].
    pub train_mean_test_rmse: f64,
    /// Deterministic key-value hyperparameter record for this dataset study.
    pub config: BTreeMap<String, serde_json::Value>,
}

/// Relative forward-slash paths to saved artifacts grouped by experiment subdirectory.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactIndex {
    /// Relative paths under `metrics/` (summaries, STN per-run tables, convergence curves).
    pub metrics: Vec<String>,
    /// Relative paths under `models/` (serialized models, tree views, explanation reports).
    pub models: Vec<String>,
    /// Relative paths under `stn/` (Search Trajectory Network JSON and Graphviz DOT files).
    pub stn: Vec<String>,
    /// Relative paths under `plots/` (generated figures and captions).
    pub plots: Vec<String>,
}

/// Top-level `manifest.json` schema describing an experiment bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentManifest {
    /// Manifest format version (always initialized to [`EXPERIMENT_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Short experiment identifier.
    pub name: String,
    /// Human-readable summary of the experiment's scope and design.
    pub description: String,
    /// Deterministic map from short study keys to [`DatasetSummary`] metadata.
    pub datasets: BTreeMap<String, DatasetSummary>,
    /// Categorized relative paths to artifacts stored inside the experiment directory.
    pub artifacts: ArtifactIndex,
}

impl ExperimentManifest {
    /// Lists summary names in manifest order for use with ExperimentDir::load_metrics_summary.
    pub fn summary_names(&self) -> impl Iterator<Item = &str> {
        self.artifacts
            .metrics
            .iter()
            .filter_map(|path| path.strip_prefix("metrics/")?.strip_suffix("_summary.json"))
    }

    /// Creates an empty [`ExperimentManifest`] stamped with [`EXPERIMENT_SCHEMA_VERSION`].
    #[must_use]
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            schema_version: EXPERIMENT_SCHEMA_VERSION,
            name: name.into(),
            description: description.into(),
            datasets: BTreeMap::new(),
            artifacts: ArtifactIndex::default(),
        }
    }
}

/// Per-run summary row exported to `metrics/{name}_summary.json` and `metrics/{name}_summary.csv`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunMetricRow {
    /// Experiment group or regime label.
    pub group: String,
    /// Unique identifier for this individual run.
    pub run_label: String,
    /// Random seed initializing this run.
    pub seed: u64,
    /// Final recorded elite training fitness.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub train_fitness: f64,
    /// Final recorded elite held-out test fitness, if test evaluation was active.
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub test_fitness: Option<f64>,
    /// Final elite block count (`SlimIndividual::size`).
    pub final_size: usize,
    /// Final elite total structural node count (`SlimIndividual::nodes_count`).
    pub final_nodes: usize,
    /// Final elite effective tree depth (`SlimIndividual::depth`).
    pub final_depth: usize,
    /// Number of consecutive elite transitions classified as [`TransitionKind::Inflate`].
    pub inflate_count: usize,
    /// Number of consecutive elite transitions classified as [`TransitionKind::Deflate`].
    pub deflate_count: usize,
    /// Fraction of all elite transitions classified as [`TransitionKind::Deflate`] (`0.0` if none).
    pub deflate_share: f64,
}

/// Aggregated multi-run metrics payload exported alongside baseline reference scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricsSummary {
    /// Name of the evaluated fitness metric (for example, `"rmse"`).
    pub metric_name: String,
    /// Optimization direction (`true` minimizes fitness, `false` maximizes fitness).
    pub minimization: bool,
    /// Optional training baseline fitness (for example, constant train-mean RMSE).
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub baseline_train: Option<f64>,
    /// Optional held-out test baseline fitness (for example, constant train-mean RMSE).
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub baseline_test: Option<f64>,
    /// Per-run metric rows in the exact order provided.
    pub runs: Vec<RunMetricRow>,
    /// Per-group descriptive and inferential summary statistics across finite runs.
    #[serde(default)]
    pub group_stats: Vec<GroupMetricSummary>,
}

impl MetricsSummary {
    /// Builds a [`MetricsSummary`] directly from recorded [`RunTrajectory`] slices.
    ///
    /// Final structural complexity (`final_size`, `final_nodes`, `final_depth`) is read from each
    /// trajectory's final event, and transition counts (`inflate_count`, `deflate_count`,
    /// `deflate_share`) are computed across consecutive raw genotype events via
    /// [`classify_transition`]. These counts match [`crate::stn::StnGraph`] per-run counts under
    /// [`crate::stn::LocationMode::Genotype`], whereas coarser modes (`Phenotype`, `Structural`)
    /// merge consecutive events into shared locations before counting transitions.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if `trajectories` is empty, if any trajectory has no
    /// recorded events, or if trajectories disagree on [`RunTrajectory::minimization`].
    pub fn from_trajectories(
        trajectories: &[RunTrajectory],
        metric_name: impl Into<String>,
        baseline_train: Option<f64>,
        baseline_test: Option<f64>,
    ) -> Result<Self> {
        let Some(first) = trajectories.first() else {
            return Err(SlimError::InvalidInput(
                "cannot build MetricsSummary from zero trajectories".into(),
            ));
        };
        let minimization = first.minimization;
        let mut runs = Vec::with_capacity(trajectories.len());

        for traj in trajectories {
            if traj.minimization != minimization {
                return Err(SlimError::InvalidInput(format!(
                    "trajectory '{}' minimization ({}) does not match expected direction ({minimization})",
                    traj.run_label, traj.minimization
                )));
            }
            let Some(last) = traj.events.last() else {
                return Err(SlimError::InvalidInput(format!(
                    "trajectory '{}' must contain at least one event",
                    traj.run_label
                )));
            };

            let mut inflate_count = 0usize;
            let mut deflate_count = 0usize;
            let total_transitions = traj.events.len().saturating_sub(1);
            for pair in traj.events.windows(2) {
                match classify_transition(&pair[0].blocks, &pair[1].blocks) {
                    TransitionKind::Inflate => inflate_count = inflate_count.saturating_add(1),
                    TransitionKind::Deflate => deflate_count = deflate_count.saturating_add(1),
                    TransitionKind::BranchSwitch | TransitionKind::BaseChange => {}
                }
            }

            let deflate_share = if total_transitions > 0 {
                deflate_count as f64 / total_transitions as f64
            } else {
                0.0
            };

            runs.push(RunMetricRow {
                group: traj.group.clone(),
                run_label: traj.run_label.clone(),
                seed: traj.seed,
                train_fitness: last.train_fitness,
                test_fitness: last.test_fitness,
                final_size: last.size,
                final_nodes: last.nodes_count,
                final_depth: last.depth,
                inflate_count,
                deflate_count,
                deflate_share,
            });
        }

        let metric_name = metric_name.into();
        let group_stats = compute_group_stats(&runs, &metric_name)?;

        Ok(Self {
            metric_name,
            minimization,
            baseline_train,
            baseline_test,
            runs,
            group_stats,
        })
    }
}

fn compute_group_stats(
    runs: &[RunMetricRow],
    metric_name: &str,
) -> Result<Vec<GroupMetricSummary>> {
    let mut grouped: BTreeMap<&str, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for row in runs {
        let entry = grouped.entry(row.group.as_str()).or_default();
        if row.train_fitness.is_finite() {
            entry.0.push(row.train_fitness);
        }
        if let Some(test_fitness) = row.test_fitness {
            if test_fitness.is_finite() {
                entry.1.push(test_fitness);
            }
        }
    }

    let mut stats = Vec::new();
    for (group, (train_vals, test_vals)) in grouped {
        if !train_vals.is_empty() {
            stats.push(GroupMetricSummary {
                group: group.to_string(),
                metric: metric_name.to_string(),
                summary: summarize_sample(&train_vals)?,
            });
        }
        if !test_vals.is_empty() {
            stats.push(GroupMetricSummary {
                group: group.to_string(),
                metric: format!("test_{metric_name}"),
                summary: summarize_sample(&test_vals)?,
            });
        }
    }
    Ok(stats)
}

/// Filesystem paths created by [`ExperimentDir::save_slim_model`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedModelPaths {
    /// Path to the serialized [`SlimIndividual`] JSON (`models/{name}.json`).
    pub model_json: PathBuf,
    /// Path to the human-readable tree and explanation report (`models/{name}_tree.txt`).
    pub tree_txt: PathBuf,
    /// Path to the Graphviz DOT model diagram (`models/{name}_tree.dot`).
    pub tree_dot: PathBuf,
    /// Optional path to the training-set [`SlimExplanation`] JSON (`models/{name}_explain_train.json`).
    pub explain_train_json: Option<PathBuf>,
    /// Optional path to the test-set [`SlimExplanation`] JSON (`models/{name}_explain_test.json`).
    pub explain_test_json: Option<PathBuf>,
}

/// Filesystem paths created by [`ExperimentDir::save_stn`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedStnPaths {
    /// Path to the serialized [`StnGraph`] JSON (`stn/{name}.json`).
    pub graph_json: PathBuf,
    /// Path to the Graphviz DOT STN diagram (`stn/{name}.dot`).
    pub graph_dot: PathBuf,
    /// Path to the per-run STN summary CSV (`metrics/{name}_runs.csv`).
    pub runs_csv: PathBuf,
}

/// Handle to an organized experiment output directory with `metrics/`, `models/`, `stn/`, and `plots/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExperimentDir {
    root: PathBuf,
}

impl ExperimentDir {
    /// Creates `root` and its four standard subdirectories (`metrics/`, `models/`, `stn/`, `plots/`).
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if `root` is empty, or [`SlimError::Io`] if directory
    /// creation fails.
    pub fn create(root: impl AsRef<Path>) -> Result<Self> {
        let root_path = root.as_ref().to_path_buf();
        if root_path.as_os_str().is_empty() {
            return Err(SlimError::InvalidInput(
                "experiment root directory path must not be empty".into(),
            ));
        }

        let dir = Self { root: root_path };
        fs::create_dir_all(&dir.root)?;
        fs::create_dir_all(dir.metrics_dir())?;
        fs::create_dir_all(dir.models_dir())?;
        fs::create_dir_all(dir.stn_dir())?;
        fs::create_dir_all(dir.plots_dir())?;
        Ok(dir)
    }

    /// Reads an existing bundle without creating any directories.
    ///
    /// # Errors
    /// Returns an error for an unreadable manifest or unsupported schema.
    pub fn open(root: impl AsRef<Path>) -> Result<(Self, ExperimentManifest)> {
        let dir = Self {
            root: root.as_ref().to_owned(),
        };
        let manifest: ExperimentManifest = load_json(&dir.root.join("manifest.json"))?;
        if manifest.schema_version != EXPERIMENT_SCHEMA_VERSION {
            return Err(SlimError::InvalidInput(format!(
                "unsupported experiment schema {}",
                manifest.schema_version
            )));
        }
        Ok((dir, manifest))
    }

    /// Reads one summary by its artifact name.
    ///
    /// # Errors
    /// Returns an error for an invalid name or unreadable summary.
    pub fn load_metrics_summary(&self, name: &str) -> Result<MetricsSummary> {
        validate_artifact_name(name)?;
        load_json(&self.metrics_dir().join(format!("{name}_summary.json")))
    }

    /// Records the files returned by save_slim_model.
    pub fn register_model(&self, index: &mut ArtifactIndex, model: &SavedModelPaths) {
        let paths = [&model.model_json, &model.tree_txt, &model.tree_dot]
            .into_iter()
            .chain(&model.explain_train_json)
            .chain(&model.explain_test_json);
        index
            .models
            .extend(paths.map(|path| self.relative_path(path)));
    }

    /// Records the graph and per-run table returned by save_stn.
    pub fn register_stn(&self, index: &mut ArtifactIndex, stn: &SavedStnPaths) {
        index.stn.extend([
            self.relative_path(&stn.graph_json),
            self.relative_path(&stn.graph_dot),
        ]);
        index.metrics.push(self.relative_path(&stn.runs_csv));
    }

    /// Returns the root path of this experiment directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Returns the `metrics/` subdirectory path.
    #[must_use]
    pub fn metrics_dir(&self) -> PathBuf {
        self.root.join("metrics")
    }

    /// Returns the `models/` subdirectory path.
    #[must_use]
    pub fn models_dir(&self) -> PathBuf {
        self.root.join("models")
    }

    /// Returns the `stn/` subdirectory path.
    #[must_use]
    pub fn stn_dir(&self) -> PathBuf {
        self.root.join("stn")
    }

    /// Returns the `plots/` subdirectory path.
    #[must_use]
    pub fn plots_dir(&self) -> PathBuf {
        self.root.join("plots")
    }

    /// Returns `path` relative to [`Self::root`] using forward slashes (`/`) for portable manifests.
    ///
    /// If `path` is not under [`Self::root`], the full path is normalized with forward slashes.
    #[must_use]
    pub fn relative_path(&self, path: &Path) -> String {
        let rel = path.strip_prefix(&self.root).unwrap_or(path);
        rel.to_string_lossy().replace('\\', "/")
    }

    /// Atomically writes `manifest` to `<root>/manifest.json` and returns its path.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Serialization`] on JSON encoding failure or [`SlimError::Io`] on
    /// filesystem errors.
    pub fn save_manifest(&self, manifest: &ExperimentManifest) -> Result<PathBuf> {
        let path = self.root.join("manifest.json");
        save_json_atomic(&path, manifest)?;
        Ok(path)
    }

    /// Atomically writes `metrics/{name}_summary.json` and headered `metrics/{name}_summary.csv`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if `name` is empty or contains path separators or
    /// traversal segments, [`SlimError::Serialization`] on JSON failure, or [`SlimError::Io`] on
    /// filesystem errors.
    pub fn save_metrics_summary(
        &self,
        name: &str,
        summary: &MetricsSummary,
    ) -> Result<(PathBuf, PathBuf)> {
        validate_artifact_name(name)?;

        let metrics = self.metrics_dir();
        let json_path = metrics.join(format!("{name}_summary.json"));
        let csv_path = metrics.join(format!("{name}_summary.csv"));

        let mut csv = String::with_capacity(128 + summary.runs.len() * 96);
        csv.push_str(
            "group,run_label,seed,train_fitness,test_fitness,final_size,final_nodes,final_depth,inflate_count,deflate_count,deflate_share\n",
        );
        for row in &summary.runs {
            push_csv_escaped(&mut csv, &row.group);
            csv.push(',');
            push_csv_escaped(&mut csv, &row.run_label);
            let _ = write!(csv, ",{},", row.seed);
            write_csv_f64(&mut csv, row.train_fitness);
            csv.push(',');
            write_csv_opt_f64(&mut csv, row.test_fitness);
            let _ = write!(
                csv,
                ",{},{},{},{},{},",
                row.final_size,
                row.final_nodes,
                row.final_depth,
                row.inflate_count,
                row.deflate_count,
            );
            write_csv_f64(&mut csv, row.deflate_share);
            csv.push('\n');
        }

        save_json_atomic(&json_path, summary)?;
        write_atomic(&csv_path, csv.as_bytes())?;
        Ok((json_path, csv_path))
    }

    /// Atomically writes a [`SlimIndividual`] model JSON, hierarchical text report, Graphviz DOT
    /// diagram, and optional train/test [`SlimExplanation`] JSON files under `models/`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if `name` is invalid or `elite.blocks` is empty,
    /// [`SlimError::PredictionUnavailable`] if `elite` was evolved with `reconstruct = false`,
    /// [`SlimError::Serialization`] on JSON failure, or [`SlimError::Io`] on filesystem errors.
    pub fn save_slim_model(
        &self,
        name: &str,
        elite: &SlimIndividual,
        train_exp: Option<&SlimExplanation>,
        test_exp: Option<&SlimExplanation>,
        opts: &FormatOptions<'_>,
    ) -> Result<SavedModelPaths> {
        validate_artifact_name(name)?;

        // Format text and DOT payloads before touching disk so structural errors leave no files.
        let mut tree_txt = format_slim_tree(elite, opts)?;
        if let Some(exp) = test_exp.or(train_exp) {
            tree_txt.push_str("\n\n");
            tree_txt.push_str(&exp.format_report(opts.unicode));
        }
        if !tree_txt.ends_with('\n') {
            tree_txt.push('\n');
        }

        let mut tree_dot = to_slim_dot(elite, opts, false)?;
        if !tree_dot.ends_with('\n') {
            tree_dot.push('\n');
        }

        let models = self.models_dir();
        let model_json = models.join(format!("{name}.json"));
        let tree_txt_path = models.join(format!("{name}_tree.txt"));
        let tree_dot_path = models.join(format!("{name}_tree.dot"));

        elite.save_to_file(&model_json)?;
        write_atomic(&tree_txt_path, tree_txt.as_bytes())?;
        write_atomic(&tree_dot_path, tree_dot.as_bytes())?;

        let explain_train_json = match train_exp {
            Some(exp) => {
                let path = models.join(format!("{name}_explain_train.json"));
                exp.save_json(&path)?;
                Some(path)
            }
            None => None,
        };
        let explain_test_json = match test_exp {
            Some(exp) => {
                let path = models.join(format!("{name}_explain_test.json"));
                exp.save_json(&path)?;
                Some(path)
            }
            None => None,
        };

        Ok(SavedModelPaths {
            model_json,
            tree_txt: tree_txt_path,
            tree_dot: tree_dot_path,
            explain_train_json,
            explain_test_json,
        })
    }

    /// Atomically writes `stn/{name}.json`, `stn/{name}.dot`, and headered `metrics/{name}_runs.csv`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if `name` is invalid, [`SlimError::Serialization`] on
    /// JSON failure, or [`SlimError::Io`] on filesystem errors.
    pub fn save_stn(&self, name: &str, graph: &StnGraph) -> Result<SavedStnPaths> {
        validate_artifact_name(name)?;

        let stn = self.stn_dir();
        let graph_json = stn.join(format!("{name}.json"));
        let graph_dot = stn.join(format!("{name}.dot"));
        let runs_csv = self.metrics_dir().join(format!("{name}_runs.csv"));

        let dot = graph.to_dot();
        let mut csv = String::with_capacity(200 + graph.metrics.per_run.len() * 128);
        csv.push_str(
            "group,run_label,seed,n_unique_nodes,n_transitions,compression_ratio,reached_best,path_length_to_best,final_train_fitness,final_test_fitness,final_size,final_nodes_count,inflate,deflate,branch_switch,base_change\n",
        );
        for run in &graph.metrics.per_run {
            push_csv_escaped(&mut csv, &run.group);
            csv.push(',');
            push_csv_escaped(&mut csv, &run.run_label);
            let _ = write!(
                csv,
                ",{},{},{},",
                run.seed, run.n_unique_nodes, run.n_transitions
            );
            write_csv_f64(&mut csv, run.compression_ratio);
            let _ = write!(csv, ",{},", run.reached_best);
            if let Some(len) = run.path_length_to_best {
                let _ = write!(csv, "{len}");
            }
            csv.push(',');
            write_csv_f64(&mut csv, run.final_train_fitness);
            csv.push(',');
            write_csv_opt_f64(&mut csv, run.final_test_fitness);
            let _ = writeln!(
                csv,
                ",{},{},{},{},{},{}",
                run.final_size,
                run.final_nodes_count,
                run.transitions.inflate,
                run.transitions.deflate,
                run.transitions.branch_switch,
                run.transitions.base_change,
            );
        }

        graph.save_json(&graph_json)?;
        write_atomic(&graph_dot, dot.as_bytes())?;
        write_atomic(&runs_csv, csv.as_bytes())?;

        Ok(SavedStnPaths {
            graph_json,
            graph_dot,
            runs_csv,
        })
    }

    /// Expands run-length compressed [`RunTrajectory`] events across `0..traj.total_generations`
    /// and writes headered `metrics/{name}_convergence.csv` atomically.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if `name` is invalid, or if any trajectory has no
    /// events, `total_generations == 0`, an event with `hold_len == 0`, or non-monotonic
    /// `first_gen` timestamps. Returns [`SlimError::Io`] on filesystem errors.
    pub fn save_trajectories_csv(
        &self,
        name: &str,
        trajectories: &[RunTrajectory],
    ) -> Result<PathBuf> {
        validate_artifact_name(name)?;

        let path = self.metrics_dir().join(format!("{name}_convergence.csv"));
        write_atomic_with(&path, |file| {
            let mut out = BufWriter::new(file);
            writeln!(
                out,
                "group,run_label,seed,generation,train_fitness,test_fitness,size,nodes_count,depth"
            )?;
            for traj in trajectories {
                validate_trajectory(traj)?;
                write_trajectory(&mut out, traj)?;
            }
            out.flush()?;
            Ok(())
        })?;
        Ok(path)
    }
}

fn validate_trajectory(traj: &RunTrajectory) -> Result<()> {
    if traj.events.is_empty() {
        return Err(SlimError::InvalidInput(format!(
            "trajectory '{}' must contain at least one event",
            traj.run_label
        )));
    }
    if traj.total_generations == 0 {
        return Err(SlimError::InvalidInput(format!(
            "trajectory '{}' must have total_generations >= 1",
            traj.run_label
        )));
    }
    for (idx, ev) in traj.events.iter().enumerate() {
        if ev.hold_len == 0 {
            return Err(SlimError::InvalidInput(format!(
                "trajectory '{}' event {idx} has hold_len = 0; expected >= 1",
                traj.run_label
            )));
        }
        if idx > 0 && ev.first_gen < traj.events[idx - 1].first_gen {
            return Err(SlimError::InvalidInput(format!(
                "trajectory '{}' events must have non-decreasing first_gen",
                traj.run_label
            )));
        }
    }

    Ok(())
}

fn write_trajectory(out: &mut impl std::io::Write, traj: &RunTrajectory) -> Result<()> {
    let mut prefix = String::new();
    push_csv_escaped(&mut prefix, &traj.group);
    prefix.push(',');
    push_csv_escaped(&mut prefix, &traj.run_label);
    let mut suffix = String::new();
    let mut generation = 0;
    for (idx, ev) in traj.events.iter().enumerate() {
        let end = traj
            .events
            .get(idx + 1)
            .map_or(traj.total_generations, |next| {
                next.first_gen.min(traj.total_generations)
            });
        suffix.clear();
        write_csv_f64(&mut suffix, ev.train_fitness);
        suffix.push(',');
        write_csv_opt_f64(&mut suffix, ev.test_fitness);
        let _ = writeln!(suffix, ",{},{},{}", ev.size, ev.nodes_count, ev.depth);
        while generation < end {
            write!(out, "{prefix},{},{generation},{suffix}", traj.seed)?;
            generation += 1;
        }
    }
    Ok(())
}

fn validate_artifact_name(name: &str) -> Result<()> {
    match crate::fs_io::unsafe_filename_reason(name) {
        Some(reason) => Err(SlimError::InvalidInput(format!(
            "invalid artifact name '{name}': {reason}"
        ))),
        None => Ok(()),
    }
}

fn write_csv_f64(out: &mut String, value: f64) {
    if value == 0.0 {
        out.push('0');
    } else {
        let _ = write!(out, "{value}");
    }
}

fn write_csv_opt_f64(out: &mut String, value: Option<f64>) {
    if let Some(v) = value {
        write_csv_f64(out, v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_artifact_name_accepts_clean_and_rejects_traversal() {
        assert!(validate_artifact_name("concrete_slim").is_ok());
        assert!(validate_artifact_name("heating-v1.2").is_ok());
        assert!(validate_artifact_name("console").is_ok());
        assert!(validate_artifact_name("com10").is_ok());

        for bad in [
            "",
            ".",
            "..",
            "../escape",
            "a/b",
            "a\\b",
            "foo..bar",
            "C:file",
            " padded",
            "trailing.",
            "a*b",
            "con",
            "NUL.json",
            "Lpt1",
        ] {
            assert!(
                matches!(validate_artifact_name(bad), Err(SlimError::InvalidInput(_))),
                "expected InvalidInput for '{bad}'"
            );
        }
    }

    #[test]
    fn push_csv_escaped_follows_rfc4180_escaping() {
        let mut buf = String::new();
        push_csv_escaped(&mut buf, "plain_text");
        assert_eq!(buf, "plain_text");

        buf.clear();
        push_csv_escaped(&mut buf, "SLIM+SIG2, \"high\"");
        assert_eq!(buf, "\"SLIM+SIG2, \"\"high\"\"\"");

        buf.clear();
        push_csv_escaped(&mut buf, "line1\nline2");
        assert_eq!(buf, "\"line1\nline2\"");
    }
}
