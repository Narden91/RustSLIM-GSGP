//! Run directories, file selection and CSV indexes for standalone fits and sweeps.

use super::{
    push_csv_f64, ManifestRow, RunResult, SummaryMetricsRow, SummaryTaskMetrics, TaskMetrics,
};
use crate::fs_io::push_csv_escaped;
use crate::run_config::{MethodKind, ResolvedOutputConfig, RunKey, TaskKind};
use crate::stats::PairwiseComparison;
use crate::types::{Result, SlimError, SlimVersion};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write as _};
use std::path::{Path, PathBuf};

pub(super) const RESULT: &str = "result.json";
pub(super) const SPLIT: &str = "split.json";
pub(super) const MODEL: &str = "model.json";
pub(super) const PREDICTIONS: &str = "predictions.csv";
pub(super) const PER_GEN: &str = "per_gen.csv";

impl ResolvedOutputConfig {
    pub(super) fn for_run(mut self, reconstruct: bool) -> Self {
        self.save_model &= reconstruct;
        self.validate_reloaded_model &= self.save_model;
        self
    }

    pub(super) fn writes_run_files(self) -> bool {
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

pub(super) fn per_gen_header(task: TaskKind) -> &'static str {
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
    let stride = stride.max(1);
    for generation in (0..expected_last_gen)
        .step_by(stride)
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

pub(super) fn relative_run_artifact_dir(
    dataset: &str,
    run_id: &str,
    shard_by_dataset: bool,
) -> String {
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

fn numbered_parent_path(root: &Path, key: &RunKey) -> PathBuf {
    let base = root.join(&key.dataset).join(key.method.as_str());
    match (key.method, key.variant) {
        (MethodKind::Slim, Some(variant)) => base.join(variant.dir_slug()),
        _ => base,
    }
}

/// Parses `run_<num>_<seed>` or legacy `run_<num>` into `(num, Option<seed>)`.
fn parse_run_folder_name(name: &str) -> Option<(u64, Option<u64>)> {
    let rest = name.strip_prefix("run_")?;
    if let Some((num_str, seed_str)) = rest.split_once('_') {
        if num_str.is_empty()
            || seed_str.is_empty()
            || !num_str.bytes().all(|c| c.is_ascii_digit())
            || !seed_str.bytes().all(|c| c.is_ascii_digit())
        {
            return None;
        }
        Some((num_str.parse().ok()?, Some(seed_str.parse().ok()?)))
    } else {
        if rest.is_empty() || !rest.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        Some((rest.parse().ok()?, None))
    }
}

// Reserve folders before dispatch so worker completion order cannot change numbering.
#[derive(Default)]
pub(super) struct RunFolders {
    last: HashMap<String, u64>,
    recorded: HashMap<String, HashSet<u64>>,
}

impl RunFolders {
    pub(super) fn remember<'a>(&mut self, paths: impl Iterator<Item = &'a str>) {
        for path in paths {
            if let Some((parent, name)) = path.rsplit_once('/') {
                if let Some((num, _)) = parse_run_folder_name(name) {
                    self.recorded
                        .entry(parent.to_owned())
                        .or_default()
                        .insert(num);
                }
            }
        }
    }

    pub(super) fn reserve(
        &mut self,
        root: &Path,
        key: &RunKey,
        prior: Option<&str>,
    ) -> Result<String> {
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

        let parent = numbered_parent_path(root, key);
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
        let name = child?.file_name();
        if let Some((n, _)) = parse_run_folder_name(&name.to_string_lossy()) {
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
    let path = dir.with_file_name("index.csv");
    let mut file = open_index(&path)?;
    let mut row = String::new();
    let key = &result.key;
    let folder = dir.file_name().unwrap_or_default().to_string_lossy();
    push_csv_escaped(&mut row, &folder);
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
            push_csv_f64(&mut row, test.rmse, None);
            row.push(',');
        }
        TaskMetrics::BinaryClassification { test, .. } => {
            row.push(',');
            push_csv_f64(&mut row, test.balanced_accuracy, None);
        }
    }
    let _ = write!(row, ",{},", result.model_summary.nodes_count);
    push_csv_escaped(&mut row, &result.run_id);
    row.push('\n');
    file.write_all(row.as_bytes())?;
    Ok(())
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
            push_csv_f64(out, sigma, None);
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
            push_csv_f64(out, value, None);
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
    let mut score = |value| {
        out.push(',');
        push_csv_f64(out, value, None);
    };
    match &summary.metrics {
        SummaryTaskMetrics::Regression {
            train_rmse,
            test_rmse,
            test_mae,
            test_r2,
        } => {
            score(*train_rmse);
            score(*test_rmse);
            score(*test_mae);
            score(*test_r2);
        }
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
            score(*train_balanced_accuracy);
            score(*test_balanced_accuracy);
            score(*test_accuracy);
            score(*test_roc_auc);
            score(*test_average_precision);
            score(*test_f1);
            score(*test_mcc);
            score(*test_ordinary_rmse);
            score(*test_balanced_rmse);
            score(*test_log_loss);
            score(*test_brier_score);
            let _ = write!(out, ",{single_class},");
            push_csv_f64(out, *train_saturation_share, None);
        }
    }
    let _ = write!(out, ",{},{},", summary.nodes_count, summary.depth);
    push_csv_f64(out, summary.train_secs, Some(6));
    out.push(',');
    push_csv_f64(out, summary.total_secs, Some(6));
}

pub(super) fn format_analysis_csv(pairwise: &[PairwiseComparison]) -> String {
    let mut out = String::with_capacity(pairwise.len().saturating_mul(120).saturating_add(160));
    out.push_str(
        "group_a,group_b,metric,higher_is_better,n_pairs,n_nonzero,w_stat,p_value,p_adjusted,rank_biserial,median_diff,significant_05\n",
    );
    for cmp in pairwise {
        push_csv_escaped(&mut out, &cmp.group_a);
        out.push(',');
        push_csv_escaped(&mut out, &cmp.group_b);
        out.push(',');
        push_csv_escaped(&mut out, &cmp.metric);
        let _ = write!(
            out,
            ",{},{},{},",
            cmp.higher_is_better, cmp.n_pairs, cmp.wilcoxon.n_nonzero
        );
        push_csv_f64(&mut out, cmp.wilcoxon.w_stat, None);
        out.push(',');
        push_csv_f64(&mut out, cmp.wilcoxon.p_value, None);
        out.push(',');
        push_csv_f64(&mut out, cmp.p_adjusted, None);
        out.push(',');
        push_csv_f64(&mut out, cmp.wilcoxon.rank_biserial, None);
        out.push(',');
        push_csv_f64(&mut out, cmp.wilcoxon.median_diff, None);
        let _ = writeln!(out, ",{}", cmp.significant_05);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::{
        AttemptStatus, EnvironmentInfo, ModelSummary, StageTimingsSecs, CAMPAIGN_SCHEMA_VERSION,
    };
    use super::*;
    use crate::algorithms::common::StopReason;
    use crate::classification::{
        BinaryMetrics, ClassificationDiagnostics, ConfusionMatrix, RegressionMetrics,
        RunValidationReport,
    };
    use crate::run_config::{ImbalanceTreatment, ObjectiveKind};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "slim_gsgp_output_unit_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create unit temp dir");
        dir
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
    fn complete_history_clamps_zero_stride_without_panicking() {
        let dir = temp_dir("complete_history_zero_stride");
        let header = per_gen_header(TaskKind::Regression);
        let complete = format!(
            "{header}\n\
             0,0.5,0.6,0.9,5,2,5,0.01\n\
             1,0.4,0.5,0.92,6,2,6,0.02\n\
             2,0.3,0.4,0.95,7,3,6.5,0.03\n"
        );
        fs::write(dir.join(PER_GEN), complete).expect("write complete per_gen.csv");
        assert!(complete_history(&dir, TaskKind::Regression, 2, 0).expect("complete check"));

        let single = format!("{header}\n0,0.5,0.6,0.9,5,2,5,0.01\n");
        fs::write(dir.join(PER_GEN), single).expect("write single-row per_gen.csv");
        assert!(complete_history(&dir, TaskKind::Regression, 0, 0).expect("zero n_iter check"));

        let incomplete = format!(
            "{header}\n\
             0,0.5,0.6,0.9,5,2,5,0.01\n\
             2,0.3,0.4,0.95,7,3,6.5,0.03\n"
        );
        fs::write(dir.join(PER_GEN), incomplete).expect("write incomplete per_gen.csv");
        assert!(!complete_history(&dir, TaskKind::Regression, 2, 0).expect("incomplete check"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_single_index_normalizes_negative_zero_and_escapes_folder_for_regression() {
        let root = temp_dir("append_index_reg");
        let run_dir = root.join("run, \"reg\"");
        let key = RunKey {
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
        };
        let result = dummy_run_result(
            "r1",
            TaskKind::Regression,
            key,
            TaskMetrics::Regression {
                train: dummy_regression_metrics(0.1),
                test: dummy_regression_metrics(-0.0),
            },
            7,
        );

        append_single_index(&run_dir, &result).expect("append regression index");
        let csv = fs::read_to_string(root.join("index.csv")).expect("read index.csv");
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(
            lines,
            vec![
                "folder,task,variant,objective,split_seed,model_seed,status,test_rmse,test_balanced_accuracy,nodes,run_id",
                "\"run, \"\"reg\"\"\",regression,SLIM+SIG2,rmse,42,123,COMPLETED,0,,7,r1",
            ]
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn append_single_index_normalizes_negative_zero_and_escapes_folder_for_binary_classification() {
        let root = temp_dir("append_index_cls");
        let run_dir = root.join("run, \"cls\"");
        let key = RunKey {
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
        };
        let diag = ClassificationDiagnostics {
            single_class: false,
            sigmoid_saturation_share: 0.0,
        };
        let result = dummy_run_result(
            "c,1",
            TaskKind::BinaryClassification,
            key,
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
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(
            lines,
            vec![
                "folder,task,variant,objective,split_seed,model_seed,status,test_rmse,test_balanced_accuracy,nodes,run_id",
                "\"run, \"\"cls\"\"\",binary_classification,SLIM+SIG2,balanced_sigmoid_rmse,42,456,COMPLETED,,0,11,\"c,1\"",
            ]
        );

        let _ = fs::remove_dir_all(&root);
    }
}
