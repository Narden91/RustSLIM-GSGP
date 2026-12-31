//! Statistical campaign analysis: descriptive group summaries, Wilcoxon + Holm-Bonferroni, and Friedman tests.

use super::ledger::{load_attempts_ledger, overlay_attempts_onto_rows};
use super::output::format_analysis_csv;
use super::types::{
    AttemptStatus, CampaignAnalysis, CampaignManifest, DatasetMetricAnalysis, FriedmanAnalysis,
    MethodRankSummary, MetricAnalysis, SummaryMetricsRow, SummaryTaskMetrics,
    CAMPAIGN_ANALYSIS_SCHEMA_VERSION,
};
use crate::fs_io::{load_json, save_json_atomic, write_atomic};
use crate::run_config::{MethodKind, RunKey, TaskKind};
use crate::stats::{
    friedman_test, holm_bonferroni, summarize_sample, wilcoxon_signed_rank, GroupMetricSummary,
    PairwiseComparison,
};
use crate::types::{Result, SlimError};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

type SplitMetricMap = BTreeMap<String, BTreeMap<(String, u64), Vec<f64>>>;
type ReplicateEntry = (u64, String, f64);

const REGRESSION_METRICS: &[(&str, bool)] = &[
    ("test_rmse", false),
    ("test_mae", false),
    ("test_r2", true),
    ("train_rmse", false),
];

const BINARY_METRICS: &[(&str, bool)] = &[
    ("test_balanced_accuracy", true),
    ("test_roc_auc", true),
    ("test_average_precision", true),
    ("test_f1", true),
    ("test_mcc", true),
    ("test_accuracy", true),
    ("test_log_loss", false),
    ("test_brier_score", false),
    ("test_ordinary_rmse", false),
    ("test_balanced_rmse", false),
    ("train_balanced_accuracy", true),
    ("train_saturation_share", false),
];

fn method_group_label(key: &RunKey) -> String {
    match (key.method, key.variant) {
        (MethodKind::Slim, Some(v)) => format!("slim:{}", v.as_str()),
        (MethodKind::Slim, None) => "slim".to_string(),
        (MethodKind::Gsgp, _) => "gsgp".to_string(),
        (MethodKind::Gp, _) => "gp".to_string(),
    }
}

fn resolve_campaign_metric(task: TaskKind, metric: Option<&str>) -> Result<(&'static str, bool)> {
    let (label, table) = match task {
        TaskKind::Regression => ("regression", REGRESSION_METRICS),
        TaskKind::BinaryClassification => ("binary_classification", BINARY_METRICS),
    };
    let Some(name) = metric else {
        return Ok(table[0]);
    };
    table
        .iter()
        .copied()
        .find(|&(k, _)| k == name)
        .ok_or_else(|| {
            let allowed: Vec<&str> = table.iter().map(|&(k, _)| k).collect();
            SlimError::InvalidInput(format!(
                "unknown {label} metric '{name}'; expected one of: {}",
                allowed.join(", ")
            ))
        })
}

fn extract_manifest_metric(
    task: TaskKind,
    summary: &SummaryMetricsRow,
    metric: &str,
) -> Option<f64> {
    let val = match (task, &summary.metrics) {
        (
            TaskKind::Regression,
            SummaryTaskMetrics::Regression {
                train_rmse,
                test_rmse,
                test_mae,
                test_r2,
            },
        ) => match metric {
            "train_rmse" => *train_rmse,
            "test_rmse" => *test_rmse,
            "test_mae" => *test_mae,
            "test_r2" => *test_r2,
            _ => return None,
        },
        (
            TaskKind::BinaryClassification,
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
                train_saturation_share,
                ..
            },
        ) => match metric {
            "train_balanced_accuracy" => *train_balanced_accuracy,
            "test_balanced_accuracy" => *test_balanced_accuracy,
            "test_accuracy" => *test_accuracy,
            "test_roc_auc" => *test_roc_auc,
            "test_average_precision" => *test_average_precision,
            "test_f1" => *test_f1,
            "test_mcc" => *test_mcc,
            "test_ordinary_rmse" => *test_ordinary_rmse,
            "test_balanced_rmse" => *test_balanced_rmse,
            "test_log_loss" => *test_log_loss,
            "test_brier_score" => *test_brier_score,
            "train_saturation_share" => *train_saturation_share,
            _ => return None,
        },
        _ => return None,
    };
    val.is_finite().then_some(val)
}

fn summarize_groups(
    group_map: BTreeMap<String, Vec<f64>>,
    metric: &str,
) -> Result<Vec<GroupMetricSummary>> {
    group_map
        .into_iter()
        .map(|(group, values)| {
            Ok(GroupMetricSummary {
                group,
                metric: metric.to_string(),
                summary: summarize_sample(&values)?,
            })
        })
        .collect()
}

fn compute_pairwise_from_split_maps(
    groups: &[GroupMetricSummary],
    by_group_split: &SplitMetricMap,
    metric: &str,
    higher_is_better: bool,
) -> Result<Vec<PairwiseComparison>> {
    let mut raw_pairs = Vec::new();
    let mut raw_p_values = Vec::new();
    for i in 0..groups.len() {
        for j in (i + 1)..groups.len() {
            let (ga, gb) = (&groups[i].group, &groups[j].group);
            let (Some(map_a), Some(map_b)) = (by_group_split.get(ga), by_group_split.get(gb))
            else {
                continue;
            };
            let (mut paired_a, mut paired_b) = (Vec::new(), Vec::new());
            for (split_key, reps_a) in map_a {
                if let Some(reps_b) = map_b.get(split_key) {
                    let k = reps_a.len().min(reps_b.len());
                    paired_a.extend_from_slice(&reps_a[..k]);
                    paired_b.extend_from_slice(&reps_b[..k]);
                }
            }
            if !paired_a.is_empty() {
                let wilcoxon = wilcoxon_signed_rank(&paired_a, &paired_b)?;
                raw_p_values.push(wilcoxon.p_value);
                raw_pairs.push((ga.clone(), gb.clone(), wilcoxon));
            }
        }
    }

    let adjusted = holm_bonferroni(&raw_p_values);
    Ok(raw_pairs
        .into_iter()
        .zip(adjusted)
        .map(
            |((group_a, group_b, wilcoxon), p_adjusted)| PairwiseComparison {
                group_a,
                group_b,
                metric: metric.to_string(),
                n_pairs: wilcoxon.n_pairs,
                higher_is_better,
                wilcoxon,
                p_adjusted,
                significant_05: p_adjusted.is_finite() && p_adjusted < 0.05,
            },
        )
        .collect())
}

fn compute_friedman_analysis(
    groups: &[GroupMetricSummary],
    distinct_splits: &BTreeSet<(String, u64)>,
    split_medians: &SplitMetricMap,
    higher_is_better: bool,
) -> Result<Option<FriedmanAnalysis>> {
    if groups.len() < 2 || distinct_splits.len() < 2 {
        return Ok(None);
    }
    let method_names: Vec<String> = groups.iter().map(|g| g.group.clone()).collect();
    let blocks: Vec<Vec<f64>> = distinct_splits
        .iter()
        .filter_map(|split_key| {
            method_names
                .iter()
                .map(|name| split_medians.get(name)?.get(split_key).map(|v| v[0]))
                .collect()
        })
        .collect();
    if blocks.len() < 2 {
        return Ok(None);
    }

    let result = friedman_test(&blocks, higher_is_better)?;
    let k = method_names.len();
    let (mut wins, mut ties, mut losses) = (vec![0usize; k], vec![0usize; k], vec![0usize; k]);
    for row in &blocks {
        let Some(best) = (if higher_is_better {
            row.iter().copied().max_by(f64::total_cmp)
        } else {
            row.iter().copied().min_by(f64::total_cmp)
        }) else {
            continue;
        };
        let best_count = row.iter().filter(|&&v| v == best).count();
        for (idx, &v) in row.iter().enumerate() {
            if v == best {
                if best_count == 1 {
                    wins[idx] += 1;
                } else {
                    ties[idx] += 1;
                }
            } else {
                losses[idx] += 1;
            }
        }
    }
    let method_ranks = method_names
        .iter()
        .enumerate()
        .map(|(idx, name)| MethodRankSummary {
            group: name.clone(),
            avg_rank: result.avg_ranks[idx],
            wins: wins[idx],
            ties: ties[idx],
            losses: losses[idx],
        })
        .collect();
    Ok(Some(FriedmanAnalysis {
        result,
        groups: method_names,
        method_ranks,
    }))
}

fn compute_metric_analysis(
    manifest: &CampaignManifest,
    metric: &str,
    higher_is_better: bool,
) -> Result<MetricAnalysis> {
    let mut group_values: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut by_group_split: BTreeMap<String, BTreeMap<(String, u64), Vec<ReplicateEntry>>> =
        BTreeMap::new();
    let mut by_dataset_group: BTreeMap<String, BTreeMap<String, Vec<f64>>> = BTreeMap::new();

    for row in &manifest.rows {
        if row.status != AttemptStatus::Completed {
            continue;
        }
        let Some(metric_val) = row
            .summary
            .as_ref()
            .and_then(|s| extract_manifest_metric(manifest.task, s, metric))
        else {
            continue;
        };
        let group = method_group_label(&row.key);
        group_values
            .entry(group.clone())
            .or_default()
            .push(metric_val);
        by_group_split
            .entry(group.clone())
            .or_default()
            .entry((row.key.dataset.clone(), row.key.split_seed))
            .or_default()
            .push((row.key.model_seed, row.run_id.clone(), metric_val));
        by_dataset_group
            .entry(row.key.dataset.clone())
            .or_default()
            .entry(group)
            .or_default()
            .push(metric_val);
    }

    let groups = summarize_groups(group_values, metric)?;
    let (mut split_raw_values, mut split_medians): (SplitMetricMap, SplitMetricMap) =
        (BTreeMap::new(), BTreeMap::new());
    let mut distinct_splits: BTreeSet<(String, u64)> = BTreeSet::new();
    let mut any_multi_replicate = false;

    for (group, split_map) in &mut by_group_split {
        let raw_entry = split_raw_values.entry(group.clone()).or_default();
        let med_entry = split_medians.entry(group.clone()).or_default();
        for (split_key, reps) in split_map.iter_mut() {
            reps.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            distinct_splits.insert(split_key.clone());
            any_multi_replicate |= reps.len() > 1;
            let vals: Vec<f64> = reps.iter().map(|r| r.2).collect();
            let med = summarize_sample(&vals)?.median;
            raw_entry.insert(split_key.clone(), vals);
            med_entry.insert(split_key.clone(), vec![med]);
        }
    }

    let pairwise =
        compute_pairwise_from_split_maps(&groups, &split_raw_values, metric, higher_is_better)?;
    let split_aggregated_pairwise = if distinct_splits.len() > 1 && any_multi_replicate {
        compute_pairwise_from_split_maps(&groups, &split_medians, metric, higher_is_better)?
    } else {
        Vec::new()
    };
    let friedman =
        compute_friedman_analysis(&groups, &distinct_splits, &split_medians, higher_is_better)?;
    let per_dataset = by_dataset_group
        .into_iter()
        .map(|(dataset, group_map)| {
            Ok(DatasetMetricAnalysis {
                dataset,
                groups: summarize_groups(group_map, metric)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(MetricAnalysis {
        metric: metric.to_string(),
        higher_is_better,
        groups,
        pairwise,
        split_aggregated_pairwise,
        friedman,
        per_dataset,
    })
}

/// Computes descriptive group summaries and paired Wilcoxon + Holm-Bonferroni comparisons for a
/// completed campaign directory and writes `analysis.json` and `analysis.csv` inside `campaign_dir`.
///
/// # Errors
///
/// Returns [`SlimError::Io`] or [`SlimError::Serialization`] if `manifest.json` or output
/// files cannot be read or written, or [`SlimError::InvalidInput`] if statistical calculations fail.
pub fn summarize_campaign(campaign_dir: &Path) -> Result<CampaignAnalysis> {
    summarize_campaign_to_dir_with_metric(campaign_dir, campaign_dir, None)
}

/// Computes descriptive group summaries and paired Wilcoxon + Holm-Bonferroni comparisons for a
/// selected `metric` (or the task default when `metric` is `None`) and writes `analysis.json` and
/// `analysis.csv` inside `campaign_dir`.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `metric` is unsupported for the campaign's task or
/// statistical calculations fail, or [`SlimError::Io`] / [`SlimError::Serialization`] on I/O errors.
pub fn summarize_campaign_metric(
    campaign_dir: &Path,
    metric: Option<&str>,
) -> Result<CampaignAnalysis> {
    summarize_campaign_to_dir_with_metric(campaign_dir, campaign_dir, metric)
}

/// Computes descriptive group summaries and paired Wilcoxon + Holm-Bonferroni comparisons from
/// `campaign_dir` and writes `analysis.json` and `analysis.csv` into `out_dir`.
///
/// Works on all [`OutputProfile`](crate::run_config::OutputProfile)s (`Minimal`, `Standard`,
/// `Full`) by reading `manifest.json` (with `attempts.jsonl` overlay if present), filtering to
/// [`AttemptStatus::Completed`] rows with finite primary metrics, and pairing methods by
/// `(dataset, split_seed)` sorted deterministically by `(model_seed, run_id)`.
///
/// # Errors
///
/// Returns [`SlimError::Io`] or [`SlimError::Serialization`] if `manifest.json` or output
/// files cannot be read or written, or [`SlimError::InvalidInput`] if statistical calculations fail.
pub fn summarize_campaign_to_dir(campaign_dir: &Path, out_dir: &Path) -> Result<CampaignAnalysis> {
    summarize_campaign_to_dir_with_metric(campaign_dir, out_dir, None)
}

/// Like [`summarize_campaign_to_dir`], allowing an explicit primary `metric` selection while
/// populating `secondary_metrics` with the remaining standard test metrics.
///
/// # Errors
///
/// Returns [`SlimError::InvalidInput`] if `metric` is unsupported for the campaign's task or
/// statistical calculations fail, or [`SlimError::Io`] / [`SlimError::Serialization`] on I/O errors.
pub fn summarize_campaign_to_dir_with_metric(
    campaign_dir: &Path,
    out_dir: &Path,
    metric: Option<&str>,
) -> Result<CampaignAnalysis> {
    let mut manifest: CampaignManifest = load_json(&campaign_dir.join("manifest.json"))?;
    let attempts = load_attempts_ledger(&campaign_dir.join("attempts.jsonl"))?;
    overlay_attempts_onto_rows(&mut manifest.rows, &attempts, true);

    let (primary_metric, higher_is_better) = resolve_campaign_metric(manifest.task, metric)?;
    let primary = compute_metric_analysis(&manifest, primary_metric, higher_is_better)?;

    let secondary_candidates: &[&str] = match manifest.task {
        TaskKind::Regression => &["test_rmse", "test_r2", "test_mae"],
        TaskKind::BinaryClassification => &[
            "test_balanced_accuracy",
            "test_roc_auc",
            "test_log_loss",
            "test_brier_score",
        ],
    };
    let mut secondary_metrics = Vec::new();
    for &sec_name in secondary_candidates {
        if sec_name == primary_metric {
            continue;
        }
        let (sec_key, sec_higher) = resolve_campaign_metric(manifest.task, Some(sec_name))?;
        let sec = compute_metric_analysis(&manifest, sec_key, sec_higher)?;
        if !sec.groups.is_empty() {
            secondary_metrics.push(sec);
        }
    }

    let analysis = CampaignAnalysis {
        schema_version: CAMPAIGN_ANALYSIS_SCHEMA_VERSION,
        task: manifest.task,
        primary_metric: primary.metric,
        higher_is_better: primary.higher_is_better,
        groups: primary.groups,
        pairwise: primary.pairwise,
        split_aggregated_pairwise: primary.split_aggregated_pairwise,
        friedman: primary.friedman,
        per_dataset: primary.per_dataset,
        secondary_metrics,
    };

    fs::create_dir_all(out_dir)?;
    save_json_atomic(&out_dir.join("analysis.json"), &analysis)?;
    write_atomic(
        &out_dir.join("analysis.csv"),
        format_analysis_csv(&analysis.pairwise).as_bytes(),
    )?;
    Ok(analysis)
}
