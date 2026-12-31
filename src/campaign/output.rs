//! Run directories, file selection, JSON persistence, and CSV indexes for standalone fits and sweeps.

use super::types::{
    CampaignManifest, ManifestRow, PerGenRow, RunResult, SummaryMetricsRow, SummaryTaskMetrics,
    TaskMetrics,
};
use crate::fs_io::{load_json, push_csv_escaped, push_csv_f64, write_atomic};
use crate::run_config::{MethodKind, ResolvedOutputConfig, RunKey, TaskKind};
use crate::stats::PairwiseComparison;
use crate::types::{Result, SlimError, SlimVersion};
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write as _};
use std::path::{Path, PathBuf};

pub(super) const RESULT: &str = "result.json";
pub(super) const SPLIT: &str = "split.json";
const MODEL: &str = "model.json";
pub(super) const PREDICTIONS: &str = "predictions.csv";
pub(super) const PER_GEN: &str = "per_gen.csv";
const MANIFEST_COMPACT_ROW_THRESHOLD: usize = 1_000;

/// Model persistence and optional reload-verification policy for a single run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ModelExport {
    Skip,
    Save {
        compact: bool,
        validate_reloaded: bool,
    },
}

impl ModelExport {
    pub(super) fn from_resolved(
        resolved: ResolvedOutputConfig,
        validate_override: Option<bool>,
    ) -> Self {
        if resolved.save_model {
            Self::Save {
                compact: resolved.compact_json,
                validate_reloaded: validate_override.unwrap_or(resolved.validate_reloaded_model),
            }
        } else {
            Self::Skip
        }
    }

    pub(super) const fn flags(self) -> (bool, bool) {
        match self {
            Self::Skip => (false, false),
            Self::Save {
                validate_reloaded, ..
            } => (true, validate_reloaded),
        }
    }
}

/// Artifact directory naming policy for a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RunDirLayout {
    NoFiles { shard: bool },
    Hashed { shard: bool },
    Numbered,
}

/// Relative and absolute artifact paths resolved for one campaign run.
pub(super) struct RunArtifactPaths {
    pub(super) rel_artifact_dir: String,
    pub(super) rel_summary_path: String,
    pub(super) rel_per_gen_path: String,
    pub(super) abs_artifact_dir: PathBuf,
}

impl RunDirLayout {
    pub(super) fn from_output(resolved: ResolvedOutputConfig, numbered_runs: Option<bool>) -> Self {
        if !resolved.writes_run_files() {
            Self::NoFiles {
                shard: resolved.shard_by_dataset,
            }
        } else if numbered_runs == Some(true) {
            Self::Numbered
        } else {
            Self::Hashed {
                shard: resolved.shard_by_dataset,
            }
        }
    }

    pub(super) const fn writes_files(self) -> bool {
        !matches!(self, Self::NoFiles { .. })
    }

    pub(super) const fn is_numbered(self) -> bool {
        matches!(self, Self::Numbered)
    }

    pub(super) fn resolve_relative_dir(
        self,
        root: &Path,
        key: &RunKey,
        run_id: &str,
        folders: &mut RunFolders,
        prior_numbered: Option<&str>,
    ) -> Result<String> {
        match self {
            Self::Numbered => folders.reserve(root, key, prior_numbered),
            Self::NoFiles { shard } | Self::Hashed { shard } => {
                Ok(relative_run_artifact_dir(&key.dataset, run_id, shard))
            }
        }
    }

    pub(super) fn resolve_campaign_paths(
        self,
        root: &Path,
        key: &RunKey,
        run_id: &str,
        resolved: ResolvedOutputConfig,
        folders: &mut RunFolders,
        prior_numbered: Option<&str>,
    ) -> Result<RunArtifactPaths> {
        let logical = self.resolve_relative_dir(root, key, run_id, folders, prior_numbered)?;
        Ok(RunArtifactPaths {
            rel_artifact_dir: if self.writes_files() {
                logical.clone()
            } else {
                String::new()
            },
            rel_summary_path: if resolved.save_result_json {
                format!("{logical}/{RESULT}")
            } else {
                String::new()
            },
            rel_per_gen_path: if resolved.save_per_gen {
                format!("{logical}/{PER_GEN}")
            } else {
                String::new()
            },
            abs_artifact_dir: root.join(&logical),
        })
    }
}

pub(super) fn save_manifest_atomic(path: &Path, manifest: &CampaignManifest) -> Result<()> {
    save_json_with_compact(
        path,
        manifest,
        manifest.rows.len() > MANIFEST_COMPACT_ROW_THRESHOLD,
    )
}

pub(super) fn save_json_with_compact<T: Serialize>(
    path: &Path,
    value: &T,
    compact: bool,
) -> Result<()> {
    let bytes = if compact {
        serde_json::to_vec(value)?
    } else {
        serde_json::to_vec_pretty(value)?
    };
    write_atomic(path, &bytes)
}

pub(super) fn save_and_reload_model<M, F>(
    model: &M,
    export: ModelExport,
    artifact_dir: &Path,
    predict: F,
) -> Result<(Option<String>, Option<Vec<f64>>)>
where
    M: Serialize + DeserializeOwned,
    F: FnOnce(&M) -> Result<Vec<f64>>,
{
    let ModelExport::Save {
        compact,
        validate_reloaded,
    } = export
    else {
        return Ok((None, None));
    };
    let model_file = artifact_dir.join(MODEL);
    save_json_with_compact(&model_file, model, compact)?;
    let reloaded = if validate_reloaded {
        Some(predict(&load_json::<M>(&model_file)?)?)
    } else {
        None
    };
    Ok((Some(MODEL.to_string()), reloaded))
}

/// Appends an `f64` for CSV export, delegating exact/special/zero values to
/// [`crate::fs_io::push_csv_f64`] and applying significant-digit rounding for `Some(p)`.
fn push_csv_f64_prec(out: &mut String, value: f64, precision: Option<usize>) {
    let Some(raw_prec) = precision.filter(|_| value.is_finite() && value != 0.0) else {
        push_csv_f64(out, value);
        return;
    };
    let p = raw_prec.clamp(1, 17);
    let sci = format!("{:.prec$e}", value.abs(), prec = p - 1);
    let Some((mantissa, exp_str)) = sci.split_once('e') else {
        return push_csv_f64(out, value);
    };
    let Ok(exp) = exp_str.parse::<i32>() else {
        return push_csv_f64(out, value);
    };
    let digits: String = mantissa.chars().filter(|&c| c != '.').collect();
    if digits.is_empty() {
        return push_csv_f64(out, value);
    }
    if value.is_sign_negative() {
        out.push('-');
    }
    let trimmed = digits.trim_end_matches('0');
    let sig = if trimmed.is_empty() { "0" } else { trimmed };
    if exp < -4 || exp >= p as i32 {
        out.push_str(&sig[..1]);
        if sig.len() > 1 {
            out.push('.');
            out.push_str(&sig[1..]);
        }
        let _ = write!(out, "e{exp}");
    } else if exp < 0 {
        out.push_str("0.");
        for _ in 0..(-exp - 1) as usize {
            out.push('0');
        }
        out.push_str(sig);
    } else {
        let int_len = (exp + 1) as usize;
        if int_len >= digits.len() {
            out.push_str(&digits);
            for _ in 0..(int_len - digits.len()) {
                out.push('0');
            }
        } else {
            let (int_part, frac_raw) = digits.split_at(int_len);
            let frac_part = frac_raw.trim_end_matches('0');
            out.push_str(int_part);
            if !frac_part.is_empty() {
                out.push('.');
                out.push_str(frac_part);
            }
        }
    }
}

impl ResolvedOutputConfig {
    pub(super) fn for_run(mut self, reconstruct: bool) -> Self {
        self.save_model &= reconstruct;
        self.validate_reloaded_model &= self.save_model;
        self
    }

    fn writes_run_files(self) -> bool {
        self.save_result_json || self.save_predictions || self.save_per_gen || self.save_model
    }

    // The coordinator validates result.json separately against the run and split hashes.
    pub(super) fn has_companion_files(
        self,
        dir: &Path,
        task: TaskKind,
        expected_last_gen: usize,
    ) -> Result<bool> {
        Ok((!self.writes_run_files() || dir.join(SPLIT).is_file())
            && (!self.save_predictions || dir.join(PREDICTIONS).is_file())
            && (!self.save_model || dir.join(MODEL).is_file())
            && (!self.save_per_gen
                || complete_history(dir, task, expected_last_gen, self.per_gen_stride)?))
    }
}

fn per_gen_header(task: TaskKind) -> &'static str {
    match task {
        TaskKind::BinaryClassification => {
            "generation,elite_train_objective,elite_test_ordinary_rmse,elite_test_balanced_rmse,\
             elite_nodes,elite_depth,mean_pop_nodes,elapsed_secs"
        }
        TaskKind::Regression => {
            "generation,elite_train_objective,elite_test_rmse,elite_test_r2,\
             elite_nodes,elite_depth,mean_pop_nodes,elapsed_secs"
        }
    }
}

// A completed fit may have used a different stride. Check the requested rows before skipping it.
fn complete_history(
    dir: &Path,
    task: TaskKind,
    expected_last_gen: usize,
    stride: usize,
) -> io::Result<bool> {
    let file = match File::open(dir.join(PER_GEN)) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(err),
    };
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let header = per_gen_header(task);
    if line.trim_end() != header {
        return Ok(false);
    }
    let columns = header.split(',').count();
    for generation in (0..expected_last_gen)
        .step_by(stride.max(1))
        .chain(std::iter::once(expected_last_gen))
    {
        line.clear();
        reader.read_line(&mut line)?;
        let mut fields = line.trim_end().split(',');
        if fields.next().and_then(|v| v.parse::<usize>().ok()) != Some(generation)
            || fields.try_fold(1, |n, value| (!value.is_empty()).then_some(n + 1)) != Some(columns)
        {
            return Ok(false);
        }
    }
    Ok(reader.fill_buf()?.is_empty())
}

fn relative_run_artifact_dir(dataset: &str, run_id: &str, shard_by_dataset: bool) -> String {
    if shard_by_dataset {
        format!("runs/{dataset}/{run_id}")
    } else {
        format!("runs/{run_id}")
    }
}

fn numbered_parent_rel(key: &RunKey) -> String {
    match (key.method, key.variant) {
        (MethodKind::Slim, Some(variant)) => {
            format!("{}/slim/{}", key.dataset, variant.dir_slug())
        }
        _ => format!("{}/{}", key.dataset, key.method.as_str()),
    }
}

/// Parses `run_<num>_<seed>` or legacy `run_<num>` into `(num, Option<seed>)`.
fn parse_run_folder_name(name: &str) -> Option<(u64, Option<u64>)> {
    let parse_digits = |s: &str| {
        if !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()) {
            s.parse::<u64>().ok()
        } else {
            None
        }
    };
    let rest = name.strip_prefix("run_")?;
    match rest.split_once('_') {
        Some((n, s)) => Some((parse_digits(n)?, Some(parse_digits(s)?))),
        None => Some((parse_digits(rest)?, None)),
    }
}

// Reserve folders before dispatch so worker completion order cannot change numbering.
#[derive(Default)]
pub(super) struct RunFolders {
    last: HashMap<String, u64>,
    recorded: HashMap<String, HashSet<u64>>,
}

impl RunFolders {
    /// Seeds folder reservation state from any previously recorded relative run paths.
    pub(super) fn from_existing_paths<'a>(paths: impl IntoIterator<Item = &'a str>) -> Self {
        let mut folders = Self::default();
        for path in paths {
            if let Some((parent, name)) = path.rsplit_once('/') {
                if let Some((num, _)) = parse_run_folder_name(name) {
                    folders
                        .recorded
                        .entry(parent.to_owned())
                        .or_default()
                        .insert(num);
                }
            }
        }
        folders
    }

    fn reserve(&mut self, root: &Path, key: &RunKey, prior: Option<&str>) -> Result<String> {
        let parent_rel = numbered_parent_rel(key);
        let prefix = format!("{parent_rel}/");
        if let Some(path) = prior.filter(|p| !p.is_empty()) {
            let valid = path
                .strip_prefix(&prefix)
                .and_then(parse_run_folder_name)
                .is_some_and(|(_, seed)| seed == Some(key.split_seed));
            if !valid {
                return Err(SlimError::InvalidConfig(format!(
                    "invalid numbered run path '{path}'"
                )));
            }
            return Ok(path.to_owned());
        }

        let mut parent = root.to_path_buf();
        parent.extend(parent_rel.split('/'));
        let last = match self.last.entry(parent_rel.clone()) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                fs::create_dir_all(&parent)?;
                entry.insert(last_run_number(&parent)?)
            }
        };
        let recorded_nums = self.recorded.get(&parent_rel);
        loop {
            *last = last
                .checked_add(1)
                .ok_or_else(|| SlimError::InvalidConfig("run number overflow".into()))?;
            if recorded_nums.is_some_and(|nums| nums.contains(last)) {
                continue;
            }
            let folder_name = format!("run_{last:03}_{}", key.split_seed);
            match fs::create_dir(parent.join(&folder_name)) {
                Ok(()) => return Ok(format!("{parent_rel}/{folder_name}")),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }
}

fn last_run_number(parent: &Path) -> Result<u64> {
    let mut max = 0;
    for child in fs::read_dir(parent)? {
        if let Some((n, _)) = parse_run_folder_name(&child?.file_name().to_string_lossy()) {
            max = max.max(n);
        }
    }
    Ok(max)
}

fn open_index(path: &Path) -> Result<File> {
    match OpenOptions::new().create_new(true).append(true).open(path) {
        Ok(mut file) => {
            file.write_all(b"folder,task,variant,objective,split_seed,model_seed,status,test_rmse,test_balanced_accuracy,nodes,run_id\n")?;
            Ok(file)
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            let file = OpenOptions::new().append(true).open(path)?;
            // Another process may still be writing the first header.
            for _ in 0..50 {
                if file.metadata()?.len() > 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            if file.metadata()?.len() == 0 {
                return Err(SlimError::InvalidInput(format!(
                    "empty index at {}",
                    path.display()
                )));
            }
            Ok(file)
        }
        Err(e) => Err(e.into()),
    }
}

pub(super) fn append_single_index(dir: &Path, result: &RunResult) -> Result<()> {
    let mut file = open_index(&dir.with_file_name("index.csv"))?;
    let mut row = String::new();
    let key = &result.key;
    push_csv_escaped(
        &mut row,
        &dir.file_name().unwrap_or_default().to_string_lossy(),
    );
    let _ = write!(
        row,
        ",{},{},{},{},{},{},",
        result.task,
        key.variant.map_or("", SlimVersion::as_str),
        key.objective.as_str(),
        key.split_seed,
        key.model_seed,
        result.status,
    );
    match &result.metrics {
        TaskMetrics::Regression { test, .. } => {
            push_csv_f64(&mut row, test.rmse);
            row.push(',');
        }
        TaskMetrics::BinaryClassification { test, .. } => {
            row.push(',');
            push_csv_f64(&mut row, test.balanced_accuracy);
        }
    }
    let _ = write!(row, ",{},", result.model_summary.nodes_count);
    push_csv_escaped(&mut row, &result.run_id);
    row.push('\n');
    file.write_all(row.as_bytes())?;
    Ok(())
}

pub(super) fn format_per_gen_csv(
    rows: &[PerGenRow],
    task: TaskKind,
    precision: Option<usize>,
) -> String {
    let mut out = String::with_capacity(rows.len().saturating_mul(72).saturating_add(128));
    out.push_str(per_gen_header(task));
    out.push('\n');
    for row in rows {
        let _ = write!(out, "{}", row.generation);
        for v in [
            row.elite_train_objective,
            row.elite_test_metric_1,
            row.elite_test_metric_2,
        ] {
            out.push(',');
            push_csv_f64_prec(&mut out, v, precision);
        }
        let _ = write!(out, ",{},{}", row.elite_nodes, row.elite_depth);
        for v in [row.mean_pop_nodes, row.elapsed_secs] {
            out.push(',');
            push_csv_f64_prec(&mut out, v, precision);
        }
        out.push('\n');
    }
    out
}

pub(super) fn format_classification_predictions_csv(
    test_indices: &[usize],
    y_test: &[f64],
    raw_scores: &[f64],
    preds: &[u8],
    precision: Option<usize>,
) -> String {
    let mut out = String::with_capacity(test_indices.len().saturating_mul(40).saturating_add(64));
    out.push_str("sample_id,y_true,raw_score,pred_class\n");
    for (((&sample_id, &y_true), &score), &pred_class) in
        test_indices.iter().zip(y_test).zip(raw_scores).zip(preds)
    {
        let _ = write!(out, "{sample_id},{},", u8::from(y_true == 1.0));
        push_csv_f64_prec(&mut out, score, precision);
        let _ = writeln!(out, ",{pred_class}");
    }
    out
}

pub(super) fn format_regression_predictions_csv(
    test_indices: &[usize],
    y_test: &[f64],
    y_pred: &[f64],
    precision: Option<usize>,
) -> String {
    let mut out = String::with_capacity(test_indices.len().saturating_mul(48).saturating_add(48));
    out.push_str("sample_id,y_true,y_pred\n");
    for ((&sample_id, &y_true), &pred) in test_indices.iter().zip(y_test).zip(y_pred) {
        let _ = write!(out, "{sample_id},");
        push_csv_f64_prec(&mut out, y_true, precision);
        out.push(',');
        push_csv_f64_prec(&mut out, pred, precision);
        out.push('\n');
    }
    out
}

pub(super) fn format_results_csv(task: TaskKind, rows: &[ManifestRow], numbered: bool) -> String {
    let mut out = String::with_capacity(rows.len().saturating_mul(220).saturating_add(320));
    out.push_str(match task {
        TaskKind::BinaryClassification => {
            "run_id,experiments,dataset,method,variant,objective,imbalance,sigma,max_depth,\
                 init_depth,p_inflate,ms_upper,split_seed,model_seed,status,\
                 train_balanced_accuracy,test_balanced_accuracy,test_accuracy,test_roc_auc,\
                 test_average_precision,test_f1,test_mcc,test_ordinary_rmse,test_balanced_rmse,\
                 test_log_loss,test_brier_score,single_class,train_saturation_share,\
                 nodes_count,depth,train_secs,total_secs"
        }
        TaskKind::Regression => {
            "run_id,experiments,dataset,method,variant,objective,max_depth,init_depth,\
                 p_inflate,ms_upper,split_seed,model_seed,status,train_rmse,test_rmse,test_mae,\
                 test_r2,nodes_count,depth,train_secs,total_secs"
        }
    });
    if numbered {
        out.push_str(",artifact_dir");
    }
    out.push('\n');
    for row in rows {
        push_run_fields(&mut out, task, row);
        push_summary(&mut out, task, row.summary.as_ref());
        if numbered {
            out.push(',');
            push_csv_escaped(&mut out, &row.artifact_dir);
        }
        out.push('\n');
    }
    out
}

fn push_run_fields(out: &mut String, task: TaskKind, row: &ManifestRow) {
    let k = &row.key;
    for value in [
        row.run_id.as_str(),
        &row.experiments.join(";"),
        k.dataset.as_str(),
        k.method.as_str(),
        k.variant.map_or("", SlimVersion::as_str),
        k.objective.as_str(),
    ] {
        push_csv_escaped(out, value);
        out.push(',');
    }
    if task == TaskKind::BinaryClassification {
        push_csv_escaped(out, k.imbalance_treatment.as_str());
        out.push(',');
        if let Some(sigma) = k.sigma {
            push_csv_f64(out, sigma);
        }
        out.push(',');
    }
    if let Some(depth) = k.max_depth {
        let _ = write!(out, "{depth}");
    }
    let _ = write!(out, ",{}", k.init_depth);
    for value in [k.p_inflate, k.ms_upper] {
        out.push(',');
        if let Some(value) = value {
            push_csv_f64(out, value);
        }
    }
    let _ = write!(out, ",{},{},", k.split_seed, k.model_seed);
    push_csv_escaped(out, row.status.as_str());
}

fn push_summary(out: &mut String, task: TaskKind, summary: Option<&SummaryMetricsRow>) {
    let Some(summary) = summary.filter(|s| {
        matches!(
            (task, &s.metrics),
            (TaskKind::Regression, SummaryTaskMetrics::Regression { .. })
                | (
                    TaskKind::BinaryClassification,
                    SummaryTaskMetrics::BinaryClassification { .. }
                )
        )
    }) else {
        out.push_str(match task {
            TaskKind::Regression => ",,,,,,,,",
            TaskKind::BinaryClassification => ",,,,,,,,,,,,,,,,,",
        });
        return;
    };
    let mut push_scores = |vals: &[f64]| {
        for &v in vals {
            out.push(',');
            push_csv_f64(out, v);
        }
    };
    match &summary.metrics {
        SummaryTaskMetrics::Regression {
            train_rmse,
            test_rmse,
            test_mae,
            test_r2,
        } => push_scores(&[*train_rmse, *test_rmse, *test_mae, *test_r2]),
        SummaryTaskMetrics::BinaryClassification {
            train_balanced_accuracy,
            test_balanced_accuracy,
            test_accuracy,
            test_roc_auc,
            test_average_precision,
            test_f1,
            test_mcc,
            test_ordinary_rmse,
            test_balanced_rmse,
            test_log_loss,
            test_brier_score,
            single_class,
            train_saturation_share,
        } => {
            push_scores(&[
                *train_balanced_accuracy,
                *test_balanced_accuracy,
                *test_accuracy,
                *test_roc_auc,
                *test_average_precision,
                *test_f1,
                *test_mcc,
                *test_ordinary_rmse,
                *test_balanced_rmse,
                *test_log_loss,
                *test_brier_score,
            ]);
            let _ = write!(out, ",{single_class},");
            push_csv_f64(out, *train_saturation_share);
        }
    }
    let _ = write!(out, ",{},{},", summary.nodes_count, summary.depth);
    push_csv_f64_prec(out, summary.train_secs, Some(6));
    out.push(',');
    push_csv_f64_prec(out, summary.total_secs, Some(6));
}

pub(super) fn format_analysis_csv(pairwise: &[PairwiseComparison]) -> String {
    let mut out = String::with_capacity(pairwise.len().saturating_mul(120).saturating_add(160));
    out.push_str(
        "group_a,group_b,metric,higher_is_better,n_pairs,n_nonzero,w_stat,p_value,p_adjusted,rank_biserial,median_diff,significant_05\n",
    );
    for cmp in pairwise {
        for field in [&cmp.group_a, &cmp.group_b, &cmp.metric] {
            push_csv_escaped(&mut out, field);
            out.push(',');
        }
        let _ = write!(
            out,
            "{},{},{}",
            cmp.higher_is_better, cmp.n_pairs, cmp.wilcoxon.n_nonzero
        );
        for v in [
            cmp.wilcoxon.w_stat,
            cmp.wilcoxon.p_value,
            cmp.p_adjusted,
            cmp.wilcoxon.rank_biserial,
            cmp.wilcoxon.median_diff,
        ] {
            out.push(',');
            push_csv_f64(&mut out, v);
        }
        let _ = writeln!(out, ",{}", cmp.significant_05);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::types::{
        test_temp_dir, AttemptStatus, EnvironmentInfo, ModelSummary, StageTimingsSecs,
        CAMPAIGN_SCHEMA_VERSION,
    };
    use super::*;
    use crate::algorithms::common::StopReason;
    use crate::classification::{
        BinaryMetrics, ClassificationDiagnostics, ConfusionMatrix, RegressionMetrics,
        RunValidationReport,
    };
    use crate::run_config::{ImbalanceTreatment, ObjectiveKind};

    fn sample_key(task: TaskKind) -> RunKey {
        match task {
            TaskKind::Regression => RunKey {
                dataset: "housing".into(),
                method: MethodKind::Slim,
                variant: Some(SlimVersion::PlusSig2),
                objective: ObjectiveKind::Rmse,
                imbalance_treatment: ImbalanceTreatment::None,
                sigma: None,
                max_depth: Some(15),
                init_depth: 6,
                p_inflate: Some(0.2),
                ms_upper: Some(1.0),
                split_seed: 42,
                model_seed: 123,
            },
            TaskKind::BinaryClassification => RunKey {
                dataset: "blood".into(),
                method: MethodKind::Slim,
                variant: Some(SlimVersion::PlusSig2),
                objective: ObjectiveKind::BalancedSigmoidRmse,
                imbalance_treatment: ImbalanceTreatment::None,
                sigma: Some(1.0),
                max_depth: Some(10),
                init_depth: 6,
                p_inflate: Some(0.5),
                ms_upper: Some(1.0),
                split_seed: 42,
                model_seed: 456,
            },
        }
    }

    fn dummy_regression_metrics(rmse: f64) -> RegressionMetrics {
        RegressionMetrics {
            rmse,
            mse: 0.0,
            mae: 0.0,
            mae_int: 0.0,
            r2: 1.0,
        }
    }

    fn dummy_binary_metrics(balanced_accuracy: f64) -> BinaryMetrics {
        BinaryMetrics {
            balanced_accuracy,
            accuracy: 0.5,
            roc_auc: 0.5,
            average_precision: 0.5,
            f1: 0.5,
            macro_f1: 0.5,
            mcc: 0.0,
            sensitivity: 0.5,
            specificity: 0.5,
            precision: 0.5,
            confusion: ConfusionMatrix {
                tp: 1,
                tn: 1,
                fp: 1,
                fn_: 1,
            },
            ordinary_rmse: 0.5,
            balanced_rmse: 0.5,
            log_loss: 0.5,
            brier_score: 0.25,
        }
    }

    fn dummy_run_result(
        run_id: &str,
        task: TaskKind,
        key: RunKey,
        metrics: TaskMetrics,
        nodes_count: usize,
    ) -> RunResult {
        RunResult {
            dataset_sha256: String::new(),
            output_spec: None,
            schema_version: CAMPAIGN_SCHEMA_VERSION,
            run_id: run_id.to_owned(),
            artifact_dir: None,
            task,
            config_hash: "a".repeat(64),
            execution_params_hash: "b".repeat(64),
            split_hash: "c".repeat(64),
            experiments: vec!["exp".to_owned()],
            key,
            attempt: 1,
            status: AttemptStatus::Completed,
            validation: RunValidationReport {
                valid: true,
                failures: Vec::new(),
            },
            minority_encoding: None,
            target_scaler: None,
            metrics,
            model_summary: ModelSummary {
                nodes_count,
                depth: 3,
                block_count: Some(1),
                feature_counts: None,
                reconstruct: false,
                model_path: None,
                reloaded_match: None,
            },
            timings_secs: StageTimingsSecs::default(),
            environment: EnvironmentInfo::collect(1),
            early_stopped: false,
            stop_reason: StopReason::Completed,
            best_generation: None,
            validation_fitness: None,
            last_generation: None,
            decision_threshold: None,
        }
    }

    #[test]
    fn format_csv_f64_handles_special_exact_and_sig_digits() {
        let fmt = |value: f64, precision: Option<usize>| {
            let mut buf = String::new();
            push_csv_f64_prec(&mut buf, value, precision);
            buf
        };
        for (v, p, expected) in [
            (f64::NAN, Some(6), "NaN"),
            (f64::INFINITY, Some(6), "inf"),
            (f64::NEG_INFINITY, Some(6), "-inf"),
            (0.0, Some(6), "0"),
            (-0.0, Some(6), "0"),
            (-0.0, None, "0"),
            (0.4612344, Some(6), "0.461234"),
            (0.5, Some(6), "0.5"),
            (1.0, Some(6), "1"),
            (12.3400, Some(6), "12.34"),
            (100_000.0, Some(6), "100000"),
            (1_000_000.0, Some(6), "1e6"),
            (1.2e-5, Some(6), "1.2e-5"),
            (-0.0001234567, Some(6), "-0.000123457"),
            (0.9999999, Some(6), "1"),
            (5.0, Some(1), "5"),
            (50.0, Some(1), "5e1"),
            (0.00005, Some(1), "5e-5"),
        ] {
            assert_eq!(fmt(v, p), expected);
        }
        let exact = 0.12345678901234568_f64;
        assert_eq!(
            fmt(exact, None).parse::<f64>().unwrap().to_bits(),
            exact.to_bits()
        );
    }

    #[test]
    fn results_csv_column_counts_match_headers_for_populated_and_empty_rows() {
        let make_row = |run_id: &str,
                        experiments: Vec<&str>,
                        key: RunKey,
                        status: AttemptStatus,
                        artifact_dir: &str,
                        summary: Option<SummaryMetricsRow>| ManifestRow {
            run_id: run_id.into(),
            config_hash: "a".repeat(64),
            execution_params_hash: "b".repeat(64),
            split_hash: "c".repeat(64),
            dataset_sha256: String::new(),
            output_spec: None,
            experiments: experiments.into_iter().map(String::from).collect(),
            key,
            status,
            latest_attempt: 1,
            artifact_dir: artifact_dir.into(),
            summary,
        };
        let reg_key = sample_key(TaskKind::Regression);
        let reg_rows = vec![
            make_row(
                "r1",
                vec!["e1", "e2"],
                reg_key.clone(),
                AttemptStatus::Completed,
                "",
                Some(SummaryMetricsRow {
                    metrics: SummaryTaskMetrics::Regression {
                        train_rmse: 0.5,
                        test_rmse: 0.75,
                        test_mae: 0.6,
                        test_r2: 0.91,
                    },
                    nodes_count: 15,
                    depth: 4,
                    train_secs: 0.12,
                    total_secs: 0.15,
                }),
            ),
            make_row("r2", vec!["e1"], reg_key, AttemptStatus::Failed, "", None),
        ];
        let cls_key = sample_key(TaskKind::BinaryClassification);
        let cls_rows = vec![
            make_row(
                "c1",
                vec!["e1"],
                cls_key.clone(),
                AttemptStatus::Completed,
                "runs/blood/c1",
                Some(SummaryMetricsRow {
                    metrics: SummaryTaskMetrics::BinaryClassification {
                        train_balanced_accuracy: 0.85,
                        test_balanced_accuracy: 0.80,
                        test_accuracy: 0.82,
                        test_roc_auc: 0.88,
                        test_average_precision: 0.79,
                        test_f1: 0.77,
                        test_mcc: 0.62,
                        test_ordinary_rmse: 0.31,
                        test_balanced_rmse: 0.33,
                        test_log_loss: 0.35,
                        test_brier_score: 0.12,
                        single_class: false,
                        train_saturation_share: 0.05,
                    },
                    nodes_count: 23,
                    depth: 6,
                    train_secs: 0.25,
                    total_secs: 0.30,
                }),
            ),
            make_row(
                "c2",
                vec!["e1"],
                cls_key,
                AttemptStatus::Timeout,
                "runs/blood/c2",
                None,
            ),
        ];

        for (task, rows, expected_cols) in [
            (TaskKind::Regression, &reg_rows, 21),
            (TaskKind::BinaryClassification, &cls_rows, 32),
        ] {
            let plain = format_results_csv(task, rows, false);
            let lines: Vec<&str> = plain.lines().collect();
            assert_eq!(lines.len(), 3);
            for line in &lines {
                assert_eq!(line.split(',').count(), expected_cols);
            }
            let numbered = format_results_csv(task, rows, true);
            let mut nlines = numbered.lines();
            assert_eq!(nlines.next().unwrap(), format!("{},artifact_dir", lines[0]));
            for (row, line) in rows.iter().zip(&lines[1..]) {
                assert_eq!(
                    nlines.next().unwrap(),
                    format!("{line},{}", row.artifact_dir)
                );
            }
            assert!(nlines.next().is_none());
        }
    }

    #[test]
    fn complete_history_clamps_zero_stride_without_panicking() {
        let dir = test_temp_dir("complete_history_zero_stride");
        let header = per_gen_header(TaskKind::Regression);
        let complete = format!(
            "{header}\n\
             0,0.5,0.6,0.9,5,2,5,0.01\n\
             1,0.4,0.5,0.92,6,2,6,0.02\n\
             2,0.3,0.4,0.95,7,3,6.5,0.03\n"
        );
        fs::write(dir.join(PER_GEN), complete).expect("write complete per_gen.csv");
        assert!(complete_history(&dir, TaskKind::Regression, 2, 0).expect("complete check"));

        fs::write(
            dir.join(PER_GEN),
            format!("{header}\n0,0.5,0.6,0.9,5,2,5,0.01\n"),
        )
        .expect("write single-row per_gen.csv");
        assert!(complete_history(&dir, TaskKind::Regression, 0, 0).expect("zero n_iter check"));

        let incomplete =
            format!("{header}\n0,0.5,0.6,0.9,5,2,5,0.01\n2,0.3,0.4,0.95,7,3,6.5,0.03\n");
        fs::write(dir.join(PER_GEN), incomplete).expect("write incomplete per_gen.csv");
        assert!(!complete_history(&dir, TaskKind::Regression, 2, 0).expect("incomplete check"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_single_index_normalizes_negative_zero_and_escapes_folder_for_regression() {
        let root = test_temp_dir("append_index_reg");
        let run_dir = root.join("run, \"reg\"");
        let result = dummy_run_result(
            "r1",
            TaskKind::Regression,
            sample_key(TaskKind::Regression),
            TaskMetrics::Regression {
                train: dummy_regression_metrics(0.1),
                test: dummy_regression_metrics(-0.0),
            },
            7,
        );
        append_single_index(&run_dir, &result).expect("append regression index");
        let csv = fs::read_to_string(root.join("index.csv")).expect("read index.csv");
        assert_eq!(
            csv.lines().collect::<Vec<_>>(),
            vec![
                "folder,task,variant,objective,split_seed,model_seed,status,test_rmse,test_balanced_accuracy,nodes,run_id",
                "\"run, \"\"reg\"\"\",regression,SLIM+SIG2,rmse,42,123,COMPLETED,0,,7,r1",
            ]
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn append_single_index_normalizes_negative_zero_and_escapes_folder_for_binary_classification() {
        let root = test_temp_dir("append_index_cls");
        let run_dir = root.join("run, \"cls\"");
        let diag = ClassificationDiagnostics {
            single_class: false,
            sigmoid_saturation_share: 0.0,
        };
        let result = dummy_run_result(
            "c,1",
            TaskKind::BinaryClassification,
            sample_key(TaskKind::BinaryClassification),
            TaskMetrics::BinaryClassification {
                train: dummy_binary_metrics(0.9),
                train_diagnostics: diag,
                test: dummy_binary_metrics(-0.0),
                test_diagnostics: diag,
            },
            11,
        );
        append_single_index(&run_dir, &result).expect("append classification index");
        let csv = fs::read_to_string(root.join("index.csv")).expect("read index.csv");
        assert_eq!(
            csv.lines().collect::<Vec<_>>(),
            vec![
                "folder,task,variant,objective,split_seed,model_seed,status,test_rmse,test_balanced_accuracy,nodes,run_id",
                "\"run, \"\"cls\"\"\",binary_classification,SLIM+SIG2,balanced_sigmoid_rmse,42,456,COMPLETED,,0,11,\"c,1\"",
            ]
        );
        let _ = fs::remove_dir_all(&root);
    }
}
