//! Single-run execution engine separating in-memory training/scoring from artifact persistence.

use super::data::{prepare_or_load_split, prepare_targets, DatasetCache};
use super::output::{
    self, append_single_index, format_classification_predictions_csv, format_per_gen_csv,
    format_regression_predictions_csv, save_and_reload_model, save_json_with_compact, ModelExport,
    RunDirLayout, RunFolders,
};
use super::types::{
    AttemptStatus, EnvironmentInfo, ModelSummary, PerGenRow, RunResult, SingleRunExecutionOptions,
    StageTimingsSecs, TaskMetrics, CAMPAIGN_SCHEMA_VERSION,
};
use crate::algorithms::common::{
    split_train_validation, validate_early_stopping, GenerationSnapshot, GenerationStats,
    RunOptions, RunOutcome, RunStats, StopReason,
};
use crate::algorithms::gp::{gp_run, GpIndividual};
use crate::algorithms::gsgp::{gsgp_run, GsgpTree};
use crate::algorithms::slim::{slim_run, SlimIndividual};
use crate::classification::{
    count_gp_features, count_slim_features, evaluate_binary_classification_allow_nonfinite,
    evaluate_binary_classification_at_threshold_allow_nonfinite,
    evaluate_regression_allow_nonfinite, fit_resample_smote, optimal_threshold_youden,
    predict_binary_from_scores, predict_binary_from_scores_at_threshold, validate_full_run_metrics,
    validate_full_run_metrics_at_threshold, validate_regression_run_metrics, MinorityEncoding,
    RunValidationInput, RunValidationReport, SmoteConfig, StandardScaler, StratifiedSplit,
    TargetScaler,
};
use crate::fitness::{balanced_sigmoid_rmse, r2_score, rmse, sigmoid_rmse};
use crate::fs_io::write_atomic;
use crate::run_config::{
    ImbalanceTreatment, MethodKind, ObjectiveKind, ResolvedOutputConfig, RunKey, SingleRunConfig,
    SplitStrategy, TaskKind, ThresholdStrategy,
};
use crate::types::{Matrix, Result, SlimError};
use crate::utils::validate_binary_labels;
use serde::Serialize;
use std::fs;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::Instant;

enum TrainedElite {
    Slim(SlimIndividual),
    Gsgp(GsgpTree),
    Gp(GpIndividual),
}

trait ObservedElite {
    fn train_fitness(&self) -> Option<f64>;
    fn nodes_count(&self) -> usize;
    fn depth(&self) -> usize;
}

macro_rules! impl_observed_elite {
    ($ty:ty, $nodes:ident) => {
        impl ObservedElite for $ty {
            fn train_fitness(&self) -> Option<f64> {
                self.fitness
            }
            fn nodes_count(&self) -> usize {
                self.$nodes
            }
            fn depth(&self) -> usize {
                self.depth
            }
        }
    };
}

impl_observed_elite!(SlimIndividual, nodes_count);
impl_observed_elite!(GsgpTree, nodes);
impl_observed_elite!(GpIndividual, node_count);

fn predict_elite_scores(elite: &TrainedElite, x: &Matrix) -> Result<Vec<f64>> {
    match elite {
        TrainedElite::Slim(ind) => ind.predict(x),
        TrainedElite::Gsgp(tree) => tree.predict(x),
        TrainedElite::Gp(ind) => ind.predict(x),
    }
}

fn should_record_per_gen(generation: usize, n_iter: usize, stride: usize) -> bool {
    let step = stride.max(1);
    generation == 0 || generation == n_iter || generation % step == 0
}

fn expected_per_gen_row_count(n_iter: usize, stride: usize) -> usize {
    let step = stride.max(1);
    (n_iter / step)
        .saturating_add(1)
        .saturating_add(usize::from(n_iter % step != 0))
}

#[derive(Clone, Copy)]
enum PerGenEvalMode {
    BinaryClassification { sigma: f64 },
    Regression { target_scaler: Option<TargetScaler> },
}

#[derive(Clone, Copy)]
struct ObservedGen {
    generation: usize,
    elite_train_fitness: Option<f64>,
    elite_nodes: usize,
    elite_depth: usize,
    pop_nodes: usize,
    pop_size: usize,
    elapsed_secs: f64,
}

struct PendingRow {
    meta: ObservedGen,
    preds: Option<Vec<f64>>,
}

struct PerGenCapture {
    rows: Vec<PerGenRow>,
    last_test_scores: Option<Vec<f64>>,
    n_iter: usize,
    eval_mode: PerGenEvalMode,
    save_per_gen: bool,
    stride: usize,
    capture_last_test_scores: bool,
    pending: Option<PendingRow>,
}

impl PerGenCapture {
    fn new(
        n_iter: usize,
        eval_mode: PerGenEvalMode,
        save_per_gen: bool,
        stride: usize,
        capture_last_test_scores: bool,
    ) -> Self {
        let cap = if save_per_gen {
            expected_per_gen_row_count(n_iter, stride).min(4096)
        } else {
            0
        };
        Self {
            // `n_iter` can be a huge upper limit when early stopping is on.
            rows: Vec::with_capacity(cap),
            last_test_scores: None,
            n_iter,
            eval_mode,
            save_per_gen,
            stride: stride.max(1),
            capture_last_test_scores,
            pending: None,
        }
    }

    fn build_row(&self, meta: ObservedGen, preds: Option<&[f64]>, y_test: &[f64]) -> PerGenRow {
        let (metric_1, metric_2) = match preds {
            Some(preds) if preds.len() == y_test.len() => match self.eval_mode {
                PerGenEvalMode::BinaryClassification { sigma } => (
                    sigmoid_rmse(y_test, preds, sigma),
                    balanced_sigmoid_rmse(y_test, preds, sigma),
                ),
                PerGenEvalMode::Regression { target_scaler } => match target_scaler {
                    Some(ts) => {
                        let unscaled = ts.inverse_transform_allow_nonfinite(preds);
                        (rmse(y_test, &unscaled), r2_score(y_test, &unscaled))
                    }
                    None => (rmse(y_test, preds), r2_score(y_test, preds)),
                },
            },
            _ => (f64::NAN, f64::NAN),
        };
        PerGenRow {
            generation: meta.generation,
            elite_train_objective: meta.elite_train_fitness.unwrap_or(f64::NAN),
            elite_test_metric_1: metric_1,
            elite_test_metric_2: metric_2,
            elite_nodes: meta.elite_nodes,
            elite_depth: meta.elite_depth,
            mean_pop_nodes: meta.pop_nodes as f64 / meta.pop_size.max(1) as f64,
            elapsed_secs: meta.elapsed_secs,
        }
    }

    fn record(&mut self, meta: ObservedGen, preds: Option<&[f64]>, y_test: &[f64]) {
        if self.save_per_gen {
            if should_record_per_gen(meta.generation, self.n_iter, self.stride) {
                self.rows.push(self.build_row(meta, preds, y_test));
                self.pending = None;
            } else {
                let mut reused = self
                    .pending
                    .take()
                    .and_then(|p| p.preds)
                    .unwrap_or_default();
                let owned = preds.map(|src| {
                    reused.clear();
                    reused.extend_from_slice(src);
                    reused
                });
                self.pending = Some(PendingRow { meta, preds: owned });
            }
        }
        if self.capture_last_test_scores {
            if let Some(src) = preds {
                let buf = self.last_test_scores.get_or_insert_with(Vec::new);
                buf.clear();
                buf.extend_from_slice(src);
            }
        }
    }

    fn finish(&mut self, y_test: &[f64]) {
        if self.save_per_gen {
            if let Some(pending) = self.pending.take() {
                self.rows
                    .push(self.build_row(pending.meta, pending.preds.as_deref(), y_test));
            }
        }
    }
}

fn fitness_to_original_units(scaler: &TargetScaler, objective: ObjectiveKind, v: f64) -> f64 {
    match objective {
        ObjectiveKind::Rmse | ObjectiveKind::Mae | ObjectiveKind::MaeInt => v * scaler.std,
        ObjectiveKind::Mse => v * scaler.std * scaler.std,
        _ => v,
    }
}

fn threshold_to_scaled_units(scaler: &TargetScaler, objective: ObjectiveKind, v: f64) -> f64 {
    let scaled = match objective {
        ObjectiveKind::Rmse | ObjectiveKind::Mae | ObjectiveKind::MaeInt => v / scaler.std,
        ObjectiveKind::Mse => v / scaler.std / scaler.std,
        _ => v,
    };
    scaled.clamp(f64::MIN, f64::MAX)
}

fn check_per_gen_finite(save_per_gen: bool, rows: &[PerGenRow]) -> Option<bool> {
    save_per_gen.then(|| {
        !rows.is_empty()
            && rows.iter().all(|r| {
                r.elite_train_objective.is_finite()
                    && r.elite_test_metric_1.is_finite()
                    && r.elite_test_metric_2.is_finite()
                    && r.mean_pop_nodes.is_finite()
                    && r.elapsed_secs.is_finite()
            })
    })
}

fn check_cached_train_len(len: usize, n_train: usize, method_label: &str) -> Result<()> {
    if len < n_train {
        return Err(SlimError::ShapeMismatch {
            expected: format!("at least {n_train} cached {method_label} training semantics"),
            actual: format!("{len} cached semantics"),
        });
    }
    Ok(())
}

struct ExtractedPredictions {
    train_scores: Vec<f64>,
    test_scores: Vec<f64>,
    nodes_count: usize,
    depth: usize,
    block_count: Option<usize>,
    feature_counts: Option<Vec<usize>>,
}

fn extract_elite_predictions(
    elite: &TrainedElite,
    reconstruct: bool,
    x_train_proc: &Matrix,
    x_test_proc: &Matrix,
    n_train: usize,
    last_test_scores: Option<Vec<f64>>,
) -> Result<ExtractedPredictions> {
    let n_features = x_train_proc.n_cols();
    let (nodes_count, depth, block_count) = match elite {
        TrainedElite::Slim(ind) => (ind.nodes_count, ind.depth, Some(ind.size)),
        TrainedElite::Gsgp(tree) => (tree.nodes, tree.depth, None),
        TrainedElite::Gp(ind) => (ind.node_count, ind.depth, None),
    };
    let (train_scores, test_scores, feature_counts) = if reconstruct
        || matches!(elite, TrainedElite::Gp(_))
    {
        let train = predict_elite_scores(elite, x_train_proc)?;
        let test = predict_elite_scores(elite, x_test_proc)?;
        let counts = match elite {
            TrainedElite::Slim(ind) => Some(count_slim_features(ind, n_features)?),
            TrainedElite::Gp(ind) => Some(count_gp_features(ind, n_features)?),
            TrainedElite::Gsgp(_) => None,
        };
        (train, test, counts)
    } else {
        match elite {
            TrainedElite::Slim(ind) => {
                let mut train =
                    ind.aggregated_train_semantics()
                        .ok_or(SlimError::PredictionUnavailable(
                            "cached SLIM training semantics unavailable when reconstruct is false",
                        ))?;
                check_cached_train_len(train.len(), n_train, "SLIM")?;
                train.truncate(n_train);
                let test = match last_test_scores {
                    Some(scores) => scores,
                    None => {
                        ind.aggregated_test_semantics()
                            .ok_or(SlimError::PredictionUnavailable(
                                "cached SLIM test semantics unavailable when reconstruct is false",
                            ))?
                    }
                };
                (train, test, None)
            }
            TrainedElite::Gsgp(tree) => {
                check_cached_train_len(tree.train_semantics.len(), n_train, "GSGP")?;
                let train = tree.train_semantics[..n_train].to_vec();
                let test = match last_test_scores {
                    Some(scores) => scores,
                    None => tree.test_semantics.as_deref().cloned().ok_or(
                        SlimError::PredictionUnavailable(
                            "cached GSGP test semantics unavailable when reconstruct is false",
                        ),
                    )?,
                };
                (train, test, None)
            }
            TrainedElite::Gp(_) => unreachable!(),
        }
    };
    Ok(ExtractedPredictions {
        train_scores,
        test_scores,
        nodes_count,
        depth,
        block_count,
        feature_counts,
    })
}

fn scores_bit_exact(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn save_and_verify_model(
    elite: &TrainedElite,
    export: ModelExport,
    artifact_dir: &Path,
    x_test_proc: &Matrix,
) -> Result<(Option<String>, Option<Vec<f64>>)> {
    match elite {
        TrainedElite::Slim(m) => {
            save_and_reload_model(m, export, artifact_dir, |r| r.predict(x_test_proc))
        }
        TrainedElite::Gsgp(m) => {
            save_and_reload_model(m, export, artifact_dir, |r| r.predict(x_test_proc))
        }
        TrainedElite::Gp(m) => {
            save_and_reload_model(m, export, artifact_dir, |r| r.predict(x_test_proc))
        }
    }
}

struct EngineRunContext<'a> {
    x_fit: &'a Matrix,
    y_fit: &'a [f64],
    val_data: Option<(&'a Matrix, &'a [f64])>,
    x_test: Option<&'a Matrix>,
    y_test: Option<&'a [f64]>,
    y_test_raw: &'a [f64],
    target_scaler: Option<TargetScaler>,
    objective: ObjectiveKind,
}

fn run_engine<I, C, F>(
    ctx: &EngineRunContext<'_>,
    cfg: &C,
    record_test: bool,
    last_completed_gen: &mut Option<usize>,
    capture: &mut PerGenCapture,
    runner: F,
) -> Result<RunOutcome<I>>
where
    I: ObservedElite,
    F: FnOnce(&Matrix, &[f64], &C, RunOptions<'_, I>) -> Result<RunOutcome<I>>,
{
    let to_original = |v: f64| match &ctx.target_scaler {
        Some(ts) => fitness_to_original_units(ts, ctx.objective, v),
        None => v,
    };
    let mut observer = |snap: GenerationSnapshot<'_, I>, _: &GenerationStats| {
        *last_completed_gen = Some(snap.generation);
        capture.record(
            ObservedGen {
                generation: snap.generation,
                elite_train_fitness: snap.elite.train_fitness().map(to_original),
                elite_nodes: snap.elite.nodes_count(),
                elite_depth: snap.elite.depth(),
                pop_nodes: snap.pop_nodes,
                pop_size: snap.pop_size,
                elapsed_secs: snap.elapsed_secs,
            },
            snap.elite_test_predictions,
            ctx.y_test_raw,
        );
        ControlFlow::Continue(())
    };
    runner(
        ctx.x_fit,
        ctx.y_fit,
        cfg,
        RunOptions::<I>::new()
            .with_optional_validation(ctx.val_data)
            .with_optional_test(ctx.x_test, ctx.y_test)
            .with_record_test(record_test)
            .with_observer(&mut observer),
    )
}

struct RunIdentity {
    key: RunKey,
    config_hash: String,
    execution_params_hash: String,
    run_id: String,
    dataset_path: PathBuf,
    splits_dir: PathBuf,
    resolved_output: ResolvedOutputConfig,
    standalone: bool,
}

/// Pure in-memory training, prediction, thresholding, and scoring outputs ready for persistence.
struct TrainedRunOutput {
    dataset_sha256: String,
    split: StratifiedSplit,
    split_strategy: SplitStrategy,
    minority_encoding: Option<MinorityEncoding>,
    target_scaler: Option<TargetScaler>,
    x_test_proc: Matrix,
    y_test_raw: Vec<f64>,
    effective_reconstruct: bool,
    effective_sigma: Option<f64>,
    elite: TrainedElite,
    run_stats: RunStats,
    per_gen_rows: Vec<PerGenRow>,
    extracted: ExtractedPredictions,
    task_metrics: TaskMetrics,
    binary_test_preds: Option<Vec<u8>>,
    decision_threshold: Option<f64>,
    val_scores_nonfinite: bool,
    timings: StageTimingsSecs,
}

type EvaluatedTaskOutput = (TaskMetrics, Option<Vec<u8>>, Option<f64>, bool);

fn evaluate_task_metrics(
    cfg: &SingleRunConfig,
    effective_sigma: Option<f64>,
    elite: &TrainedElite,
    val_proc_pair: Option<&(Matrix, Vec<f64>)>,
    y_train_raw: &[f64],
    y_test_raw: &[f64],
    extracted: &ExtractedPredictions,
) -> Result<EvaluatedTaskOutput> {
    match cfg.task {
        TaskKind::Regression => {
            let train = evaluate_regression_allow_nonfinite(y_train_raw, &extracted.train_scores)?;
            let test = evaluate_regression_allow_nonfinite(y_test_raw, &extracted.test_scores)?;
            Ok((TaskMetrics::Regression { train, test }, None, None, false))
        }
        TaskKind::BinaryClassification => {
            let sigma = effective_sigma.ok_or_else(|| {
                SlimError::InvalidConfig("missing sigma for binary classification run".into())
            })?;
            let (threshold, val_nonfinite) = match cfg.preprocessing.threshold_strategy {
                ThresholdStrategy::FixedZeroFive => (None, false),
                ThresholdStrategy::Youden => match val_proc_pair {
                    Some((x_val, y_val)) => {
                        let val_scores = predict_elite_scores(elite, x_val)?;
                        let nonfinite = val_scores.iter().any(|s| !s.is_finite());
                        (
                            Some(
                                optimal_threshold_youden(y_val, &val_scores, sigma).unwrap_or(0.5),
                            ),
                            nonfinite,
                        )
                    }
                    None => (
                        Some(
                            optimal_threshold_youden(y_train_raw, &extracted.train_scores, sigma)
                                .unwrap_or(0.5),
                        ),
                        false,
                    ),
                },
            };
            let test_preds = match threshold {
                Some(t) => {
                    predict_binary_from_scores_at_threshold(&extracted.test_scores, sigma, t)?
                }
                None => predict_binary_from_scores(&extracted.test_scores),
            };
            let eval_split = |y: &[f64], scores: &[f64]| match threshold {
                Some(t) => {
                    evaluate_binary_classification_at_threshold_allow_nonfinite(y, scores, sigma, t)
                }
                None => evaluate_binary_classification_allow_nonfinite(y, scores, sigma),
            };
            let (train, train_diagnostics) = eval_split(y_train_raw, &extracted.train_scores)?;
            let (test, test_diagnostics) = eval_split(y_test_raw, &extracted.test_scores)?;
            Ok((
                TaskMetrics::BinaryClassification {
                    train,
                    train_diagnostics,
                    test,
                    test_diagnostics,
                },
                Some(test_preds),
                threshold,
                val_nonfinite,
            ))
        }
    }
}

/// Stages 1–4: dataset/split loading, zero-leakage preprocessing, evolution, and scoring.
fn train_and_score_run(
    cfg: &SingleRunConfig,
    id: &RunIdentity,
    cache: Option<&mut DatasetCache>,
    last_completed_gen: &mut Option<usize>,
) -> Result<TrainedRunOutput> {
    let resolved_output = id.resolved_output;
    let mut timings = StageTimingsSecs::default();

    // Stage 1: Load raw dataset, prepare targets, and load/create split.
    let t_load = Instant::now();
    let (raw_ds, dataset_sha256) = match cache {
        Some(ds_cache) => ds_cache.load_with_digest(&id.dataset_path)?,
        None => DatasetCache::new().load_with_digest(&id.dataset_path)?,
    };
    let (prepared_y, minority_encoding) = prepare_targets(
        &raw_ds.y,
        cfg.task,
        cfg.preprocessing.encode_minority_as_one,
    )?;
    let split_strategy = cfg.effective_split_strategy();
    let split = prepare_or_load_split(
        &id.splits_dir,
        &cfg.dataset,
        &prepared_y,
        cfg.test_fraction,
        cfg.split_seed,
        split_strategy,
    )?;
    timings.data_load = t_load.elapsed().as_secs_f64();

    // Stage 2: Zero-leakage preprocessing (validation split BEFORE scaling and SMOTE).
    let t_pre = Instant::now();
    let x_train_raw = raw_ds.x.select_rows(&split.train_indices)?;
    let y_train_raw: Vec<f64> = split.train_indices.iter().map(|&i| prepared_y[i]).collect();
    let x_test_raw = raw_ds.x.select_rows(&split.test_indices)?;
    let y_test_raw: Vec<f64> = split.test_indices.iter().map(|&i| prepared_y[i]).collect();
    // ROC-AUC needs both classes in y_test; fail here instead of after the whole evolution.
    if cfg.task == TaskKind::BinaryClassification {
        validate_binary_labels("y_test", &y_test_raw, true)?;
    }

    let effective_reconstruct = cfg.algorithm.reconstruct();
    if cfg.early_stopping.validation_fraction.is_some() && !effective_reconstruct {
        return Err(SlimError::InvalidConfig(
            "early_stopping.validation_fraction requires reconstruct = true".into(),
        ));
    }
    validate_early_stopping(
        &cfg.early_stopping,
        x_train_raw.n_rows(),
        &y_train_raw,
        cfg.task.is_classification(),
    )?;

    let pre_val_split = match cfg.early_stopping.validation_fraction {
        Some(frac) => Some(split_train_validation(
            &x_train_raw,
            &y_train_raw,
            frac,
            id.key.model_seed ^ 0x5641_4c49_445f_5350,
            cfg.task.is_classification(),
        )?),
        None => None,
    };
    let (x_sub_raw, y_subtrain_raw, val_raw) = match pre_val_split {
        Some(((x_sub, y_sub), val)) => (x_sub, y_sub, Some(val)),
        None => (x_train_raw.clone(), y_train_raw.clone(), None),
    };
    let (x_train_proc, x_subtrain_proc, val_proc_raw, x_test_proc) =
        if cfg.preprocessing.scale_features {
            let scaler = StandardScaler::fit(&x_sub_raw)?;
            let x_sub = scaler.transform(&x_sub_raw)?;
            let x_tr = if val_raw.is_some() {
                scaler.transform(&x_train_raw)?
            } else {
                x_sub.clone()
            };
            let val = match val_raw {
                Some((xv, yv)) => Some((scaler.transform(&xv)?, yv)),
                None => None,
            };
            (x_tr, x_sub, val, scaler.transform(&x_test_raw)?)
        } else {
            (x_train_raw, x_sub_raw, val_raw, x_test_raw)
        };

    // Fit optional TargetScaler strictly on sub-training (or training) targets.
    let (target_scaler, y_subtrain, val_proc_pair) =
        if cfg.task == TaskKind::Regression && cfg.preprocessing.scale_targets {
            let ts = TargetScaler::fit(&y_subtrain_raw)?;
            let y_sub_scaled = ts.transform(&y_subtrain_raw)?;
            let val_scaled = match val_proc_raw {
                Some((xv, yv)) => Some((xv, ts.transform(&yv)?)),
                None => None,
            };
            (Some(ts), y_sub_scaled, val_scaled)
        } else {
            (None, y_subtrain_raw, val_proc_raw)
        };

    let smote_resampled = match cfg.preprocessing.imbalance_treatment {
        ImbalanceTreatment::None => None,
        ImbalanceTreatment::Smote => Some(fit_resample_smote(
            &x_subtrain_proc,
            &y_subtrain,
            SmoteConfig {
                k_neighbors: cfg.preprocessing.smote_k_neighbors,
                seed: id.key.model_seed,
            },
        )?),
    };
    let (x_fit_ref, y_fit_ref) = match &smote_resampled {
        Some((x_res, y_res)) => (x_res, y_res.as_slice()),
        None => (&x_subtrain_proc, y_subtrain.as_slice()),
    };
    let val_data_ref = val_proc_pair.as_ref().map(|(xv, yv)| (xv, yv.as_slice()));
    timings.preprocess = t_pre.elapsed().as_secs_f64();

    // Stage 3: Evolution with unified observer capture.
    let t_train = Instant::now();
    let effective_sigma = cfg.effective_sigma();
    let need_test_during_evolution = resolved_output.save_per_gen || !effective_reconstruct;

    // Users set thresholds in original units, while engines see standardized targets.
    let mut engine_early_stopping = cfg.early_stopping.clone();
    if val_data_ref.is_some() {
        engine_early_stopping.validation_fraction = None;
    }
    if let Some(ts) = &target_scaler {
        engine_early_stopping.min_delta =
            threshold_to_scaled_units(ts, cfg.objective, engine_early_stopping.min_delta);
        engine_early_stopping.target_fitness = engine_early_stopping
            .target_fitness
            .map(|v| threshold_to_scaled_units(ts, cfg.objective, v));
    }

    let eval_mode = match cfg.task {
        TaskKind::BinaryClassification => PerGenEvalMode::BinaryClassification {
            sigma: effective_sigma.unwrap_or(1.0),
        },
        TaskKind::Regression => PerGenEvalMode::Regression { target_scaler },
    };
    let mut capture = PerGenCapture::new(
        cfg.n_iter,
        eval_mode,
        resolved_output.save_per_gen,
        resolved_output.per_gen_stride,
        !effective_reconstruct,
    );
    let engine_ctx = EngineRunContext {
        x_fit: x_fit_ref,
        y_fit: y_fit_ref,
        val_data: val_data_ref,
        x_test: need_test_during_evolution.then_some(&x_test_proc),
        y_test: need_test_during_evolution.then_some(y_test_raw.as_slice()),
        y_test_raw: &y_test_raw,
        target_scaler,
        objective: cfg.objective,
    };

    let (elite, run_stats): (TrainedElite, RunStats) = match cfg.algorithm.method() {
        MethodKind::Slim => {
            let mut sc = cfg.to_slim_config()?;
            sc.test_elite = need_test_during_evolution;
            sc.early_stopping = engine_early_stopping;
            let r = run_engine(
                &engine_ctx,
                &sc,
                need_test_during_evolution,
                last_completed_gen,
                &mut capture,
                slim_run,
            )?;
            (TrainedElite::Slim(r.model), r.stats)
        }
        MethodKind::Gsgp => {
            let mut gc = cfg.to_gsgp_config()?;
            gc.test_elite = need_test_during_evolution;
            gc.early_stopping = engine_early_stopping;
            let r = run_engine(
                &engine_ctx,
                &gc,
                true,
                last_completed_gen,
                &mut capture,
                gsgp_run,
            )?;
            (TrainedElite::Gsgp(r.model), r.stats)
        }
        MethodKind::Gp => {
            let mut gc = cfg.to_gp_config()?;
            gc.test_elite = need_test_during_evolution;
            gc.early_stopping = engine_early_stopping;
            let r = run_engine(
                &engine_ctx,
                &gc,
                true,
                last_completed_gen,
                &mut capture,
                gp_run,
            )?;
            (TrainedElite::Gp(r.model), r.stats)
        }
    };
    capture.finish(&y_test_raw);
    timings.train = t_train.elapsed().as_secs_f64();

    // Stage 4: Final predictions and task-polymorphic metric evaluation.
    let t_pred = Instant::now();
    let mut extracted = extract_elite_predictions(
        &elite,
        effective_reconstruct,
        &x_train_proc,
        &x_test_proc,
        y_train_raw.len(),
        capture.last_test_scores,
    )?;
    if let Some(ts) = target_scaler {
        extracted.train_scores = ts.inverse_transform_allow_nonfinite(&extracted.train_scores);
        extracted.test_scores = ts.inverse_transform_allow_nonfinite(&extracted.test_scores);
    }
    let (task_metrics, binary_test_preds, decision_threshold, val_scores_nonfinite) =
        evaluate_task_metrics(
            cfg,
            effective_sigma,
            &elite,
            val_proc_pair.as_ref(),
            &y_train_raw,
            &y_test_raw,
            &extracted,
        )?;
    timings.predict = t_pred.elapsed().as_secs_f64();

    Ok(TrainedRunOutput {
        dataset_sha256,
        split,
        split_strategy,
        minority_encoding,
        target_scaler,
        x_test_proc,
        y_test_raw,
        effective_reconstruct,
        effective_sigma,
        elite,
        run_stats,
        per_gen_rows: capture.rows,
        extracted,
        task_metrics,
        binary_test_preds,
        decision_threshold,
        val_scores_nonfinite,
        timings,
    })
}

fn validate_trained_run(
    trained: &TrainedRunOutput,
    n_iter: usize,
    resolved_output: ResolvedOutputConfig,
    reloaded_scores: Option<&[f64]>,
    reloaded_match: Option<bool>,
    observed_last_gen: Option<usize>,
) -> Result<RunValidationReport> {
    let early_stopped = trained.run_stats.stop_reason != StopReason::Completed;
    let per_gen_finite = check_per_gen_finite(resolved_output.save_per_gen, &trained.per_gen_rows);
    let expected_rows = if early_stopped {
        observed_last_gen
            .map(|lg| expected_per_gen_row_count(lg, resolved_output.per_gen_stride))
            .unwrap_or(0)
    } else {
        expected_per_gen_row_count(n_iter, resolved_output.per_gen_stride)
    };

    match &trained.task_metrics {
        TaskMetrics::BinaryClassification { train, test, .. } => {
            let pass_row_count = (resolved_output.save_per_gen
                && resolved_output.per_gen_stride == 1)
                .then_some(trained.per_gen_rows.len());
            let threshold_sigma = match trained.decision_threshold {
                Some(thr) => Some((
                    thr,
                    trained.effective_sigma.ok_or_else(|| {
                        SlimError::InvalidConfig(
                            "missing sigma for binary classification run".into(),
                        )
                    })?,
                )),
                None => None,
            };
            let reloaded_binary = match threshold_sigma {
                Some((thr, sigma)) => reloaded_scores
                    .map(|rs| predict_binary_from_scores_at_threshold(rs, sigma, thr))
                    .transpose()?,
                None => reloaded_scores.map(predict_binary_from_scores),
            };
            let val_input = RunValidationInput {
                metrics: test,
                raw_scores: &trained.extracted.test_scores,
                saved_predictions: trained.binary_test_preds.as_deref().unwrap_or(&[]),
                n_test: trained.y_test_raw.len(),
                reloaded_predictions: reloaded_binary.as_deref(),
                last_generation: observed_last_gen,
                expected_generations: Some(n_iter),
                early_stopped,
            };
            let mut report = match threshold_sigma {
                Some((thr, sigma)) => validate_full_run_metrics_at_threshold(
                    &val_input,
                    Some(train),
                    Some(&trained.extracted.train_scores),
                    per_gen_finite,
                    pass_row_count,
                    sigma,
                    thr,
                ),
                None => validate_full_run_metrics(
                    &val_input,
                    Some(train),
                    Some(&trained.extracted.train_scores),
                    per_gen_finite,
                    pass_row_count,
                ),
            };
            if resolved_output.save_per_gen
                && resolved_output.per_gen_stride > 1
                && trained.per_gen_rows.len() != expected_rows
            {
                report.failures.push(format!(
                    "per_gen_row_count ({}) does not equal expected strided row count ({expected_rows})",
                    trained.per_gen_rows.len()
                ));
            }
            if reloaded_match == Some(false) {
                report.failures.push(
                    "reloaded model raw scores differ bit-for-bit from original test scores".into(),
                );
            }
            if trained.val_scores_nonfinite {
                report.failures.push(
                    "validation scores used for Youden threshold calibration contain non-finite values"
                        .into(),
                );
            }
            report.valid = report.failures.is_empty();
            Ok(report)
        }
        TaskMetrics::Regression { train, test } => Ok(validate_regression_run_metrics(
            test,
            Some(train),
            &trained.extracted.test_scores,
            Some(&trained.extracted.train_scores),
            trained.y_test_raw.len(),
            reloaded_scores,
            observed_last_gen,
            Some(n_iter),
            per_gen_finite,
            resolved_output
                .save_per_gen
                .then_some(trained.per_gen_rows.len()),
            resolved_output.save_per_gen.then_some(expected_rows),
            early_stopped,
        )),
    }
}

/// Stage 5: artifact persistence, optional model reload parity check, validation, and commit.
fn persist_and_verify_run(
    mut cfg: SingleRunConfig,
    id: RunIdentity,
    options: &SingleRunExecutionOptions,
    mut trained: TrainedRunOutput,
    last_completed_gen: Option<usize>,
    t_total: Instant,
) -> Result<RunResult> {
    let t_ser = Instant::now();
    let resolved_output = id.resolved_output.for_run(trained.effective_reconstruct);
    let model_export = ModelExport::from_resolved(resolved_output, options.validate_reloaded_model);
    let layout = RunDirLayout::from_output(resolved_output, cfg.output.numbered_runs);
    let root = &cfg.output_dir;
    let artifact_dir = match &options.artifact_dir {
        Some(dir) => dir.clone(),
        None => root.join(layout.resolve_relative_dir(
            root,
            &id.key,
            &id.run_id,
            &mut RunFolders::default(),
            None,
        )?),
    };
    let relative_dir = if layout.is_numbered() {
        artifact_dir
            .strip_prefix(root)
            .ok()
            .map(|dir| dir.to_string_lossy().replace('\\', "/"))
    } else {
        None
    };

    if layout.writes_files() {
        fs::create_dir_all(&artifact_dir)?;
        save_json_with_compact(
            &artifact_dir.join(output::SPLIT),
            &trained.split,
            resolved_output.compact_json,
        )?;
    }
    if resolved_output.save_per_gen {
        let csv = format_per_gen_csv(
            &trained.per_gen_rows,
            cfg.task,
            resolved_output.per_gen_precision,
        );
        write_atomic(&artifact_dir.join(output::PER_GEN), csv.as_bytes())?;
    }
    if resolved_output.save_predictions {
        let csv = match cfg.task {
            TaskKind::BinaryClassification => format_classification_predictions_csv(
                &trained.split.test_indices,
                &trained.y_test_raw,
                &trained.extracted.test_scores,
                trained.binary_test_preds.as_deref().unwrap_or(&[]),
                resolved_output.predictions_precision,
            ),
            TaskKind::Regression => format_regression_predictions_csv(
                &trained.split.test_indices,
                &trained.y_test_raw,
                &trained.extracted.test_scores,
                resolved_output.predictions_precision,
            ),
        };
        write_atomic(&artifact_dir.join(output::PREDICTIONS), csv.as_bytes())?;
    }

    let (model_path, reloaded_scores) = save_and_verify_model(
        &trained.elite,
        model_export,
        &artifact_dir,
        &trained.x_test_proc,
    )?;
    let reloaded_scores = match (reloaded_scores, trained.target_scaler) {
        (Some(rs), Some(ts)) => Some(ts.inverse_transform_allow_nonfinite(&rs)),
        (other, _) => other,
    };
    let reloaded_match = reloaded_scores
        .as_deref()
        .map(|rs| scores_bit_exact(&trained.extracted.test_scores, rs));

    let early_stopped = trained.run_stats.stop_reason != StopReason::Completed;
    let observed_last_gen = if resolved_output.save_per_gen {
        trained.per_gen_rows.last().map(|r| r.generation)
    } else {
        last_completed_gen
    };
    let validation = validate_trained_run(
        &trained,
        cfg.n_iter,
        resolved_output,
        reloaded_scores.as_deref(),
        reloaded_match,
        observed_last_gen,
    )?;

    trained.timings.serialize = t_ser.elapsed().as_secs_f64();
    trained.timings.total = t_total.elapsed().as_secs_f64();
    let objective = cfg.objective;
    let validation_fitness =
        trained
            .run_stats
            .best_validation_fitness
            .map(|v| match &trained.target_scaler {
                Some(ts) => fitness_to_original_units(ts, objective, v),
                None => v,
            });
    let status = if validation.valid {
        AttemptStatus::Completed
    } else {
        AttemptStatus::InvalidMetrics
    };

    let result = RunResult {
        dataset_sha256: trained.dataset_sha256,
        output_spec: Some(resolved_output),
        schema_version: CAMPAIGN_SCHEMA_VERSION,
        run_id: id.run_id,
        artifact_dir: relative_dir,
        task: cfg.task,
        config_hash: id.config_hash,
        execution_params_hash: id.execution_params_hash,
        split_hash: trained.split.split_hash,
        experiments: options.experiments.clone(),
        key: id.key,
        attempt: options.attempt,
        status,
        validation,
        minority_encoding: trained.minority_encoding,
        target_scaler: trained.target_scaler,
        metrics: trained.task_metrics,
        model_summary: ModelSummary {
            nodes_count: trained.extracted.nodes_count,
            depth: trained.extracted.depth,
            block_count: trained.extracted.block_count,
            feature_counts: trained.extracted.feature_counts,
            reconstruct: trained.effective_reconstruct,
            model_path,
            reloaded_match,
        },
        timings_secs: trained.timings,
        environment: EnvironmentInfo::collect(cfg.n_jobs),
        early_stopped,
        stop_reason: trained.run_stats.stop_reason,
        best_generation: Some(trained.run_stats.best_generation),
        validation_fitness,
        last_generation: observed_last_gen,
        decision_threshold: trained.decision_threshold,
    };

    // Write result.json last as the atomic commit marker for resumability.
    if resolved_output.save_result_json {
        #[derive(Serialize)]
        struct SavedResult<'a> {
            #[serde(flatten)]
            result: &'a RunResult,
            #[serde(skip_serializing_if = "Option::is_none")]
            config: Option<SingleRunConfig>,
        }
        let (save_model, validate_reloaded) = model_export.flags();
        let config = id.standalone.then(|| {
            cfg.model_seed = Some(result.key.model_seed);
            cfg.split_strategy = Some(trained.split_strategy);
            cfg.sigma = trained.effective_sigma;
            cfg.dataset_path = Some(id.dataset_path);
            cfg.output.save_model = Some(save_model);
            cfg.output.validate_reloaded_model = Some(validate_reloaded);
            cfg
        });
        save_json_with_compact(
            &artifact_dir.join(output::RESULT),
            &SavedResult {
                result: &result,
                config,
            },
            resolved_output.compact_json,
        )?;
    }
    if layout.is_numbered() && options.artifact_dir.is_none() && resolved_output.write_summary_csv {
        append_single_index(&artifact_dir, &result)?;
    }
    Ok(result)
}

pub(super) fn execute_single_run_detailed(
    config: &SingleRunConfig,
    options: &SingleRunExecutionOptions,
    cache: Option<&mut DatasetCache>,
) -> (Result<RunResult>, Option<usize>) {
    let mut last_gen: Option<usize> = None;
    let res = execute_single_run_inner(config, options, cache, &mut last_gen, false);
    (res, last_gen)
}

fn execute_single_run_inner(
    config: &SingleRunConfig,
    options: &SingleRunExecutionOptions,
    cache: Option<&mut DatasetCache>,
    last_completed_gen: &mut Option<usize>,
    standalone: bool,
) -> Result<RunResult> {
    let t_total = Instant::now();
    config.validate()?;
    let resolved_output = config.output.resolved()?;
    let mut effective_config = config.clone();
    if options.enforce_single_thread {
        effective_config.n_jobs = 1;
    }
    let key = effective_config.to_run_key()?;
    let id = RunIdentity {
        config_hash: key.config_hash()?,
        execution_params_hash: effective_config.execution_params_hash()?,
        run_id: key.run_id()?,
        dataset_path: effective_config
            .resolve_dataset_path(options.fallback_data_dir.as_deref())?,
        splits_dir: effective_config
            .splits_dir
            .clone()
            .unwrap_or_else(|| effective_config.output_dir.join("splits")),
        resolved_output,
        standalone,
        key,
    };

    let trained = train_and_score_run(&effective_config, &id, cache, last_completed_gen)?;
    persist_and_verify_run(
        effective_config,
        id,
        options,
        trained,
        *last_completed_gen,
        t_total,
    )
}

/// Executes a single validated regression or binary classification run end-to-end and writes the
/// artifacts enabled by `config.output`.
///
/// When `config.output.save_result_json` resolves to `true`, `result.json` is written atomically
/// last as the commit marker inside the run artifact directory. When all per-run files are
/// disabled (such as under [`OutputProfile::Minimal`](crate::run_config::OutputProfile::Minimal)),
/// no `runs/` directory is created.
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`], [`SlimError::InvalidInput`], [`SlimError::Parse`],
/// [`SlimError::ShapeMismatch`], [`SlimError::PredictionUnavailable`], [`SlimError::Io`], or
/// [`SlimError::Serialization`] if configuration validation, dataset loading, preprocessing,
/// evolution, evaluation, or artifact persistence fails.
pub fn execute_single_run(
    config: &SingleRunConfig,
    options: &SingleRunExecutionOptions,
    cache: Option<&mut DatasetCache>,
) -> Result<RunResult> {
    execute_single_run_inner(config, options, cache, &mut None, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classification::RegressionMetrics;

    #[test]
    fn per_gen_stride_math_matches_explicit_enumeration() {
        for n_iter in [1usize, 3, 5, 10, 12, 25] {
            for stride in [1usize, 2, 5, 7, 50] {
                let explicit = (0..=n_iter)
                    .filter(|&g| should_record_per_gen(g, n_iter, stride))
                    .count();
                assert_eq!(
                    expected_per_gen_row_count(n_iter, stride),
                    explicit,
                    "mismatch for n_iter={n_iter}, stride={stride}"
                );
            }
        }
    }

    #[test]
    fn def_001_per_gen_finite_checks_all_rows_and_non_empty() {
        let finite_row = |generation: usize| PerGenRow {
            generation,
            elite_train_objective: 0.5,
            elite_test_metric_1: 0.6,
            elite_test_metric_2: 0.8,
            elite_nodes: 5,
            elite_depth: 2,
            mean_pop_nodes: 4.5,
            elapsed_secs: 0.01,
        };
        assert_eq!(check_per_gen_finite(false, &[]), None);
        assert_eq!(check_per_gen_finite(true, &[]), Some(false));
        assert_eq!(
            check_per_gen_finite(true, &[finite_row(0), finite_row(1)]),
            Some(true)
        );

        let mut bad_rows = [finite_row(0); 5];
        bad_rows[0].elite_train_objective = f64::NAN;
        bad_rows[1].elite_test_metric_1 = f64::INFINITY;
        bad_rows[2].elite_test_metric_2 = f64::NEG_INFINITY;
        bad_rows[3].mean_pop_nodes = f64::NAN;
        bad_rows[4].elapsed_secs = f64::INFINITY;

        let metrics = RegressionMetrics {
            rmse: 0.6,
            mse: 0.36,
            mae: 0.5,
            mae_int: 1.0,
            r2: 0.8,
        };
        let scores = [1.0, 2.0];
        for bad in bad_rows {
            let rows = vec![bad, finite_row(1)];
            let per_gen_finite = check_per_gen_finite(true, &rows);
            assert_eq!(per_gen_finite, Some(false));
            let report = validate_regression_run_metrics(
                &metrics,
                Some(&metrics),
                &scores,
                Some(&scores),
                scores.len(),
                None,
                Some(1),
                Some(1),
                per_gen_finite,
                Some(rows.len()),
                Some(rows.len()),
                false,
            );
            assert!(!report.valid);
            assert!(report
                .failures
                .iter()
                .any(|f| f.contains("per_gen log contains non-finite values")));
        }
    }
}
