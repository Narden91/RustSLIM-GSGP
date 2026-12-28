use crate::algorithms::gp::{GpConfig, GpIndividual};
use crate::algorithms::gsgp::{GsgpConfig, GsgpMutator, GsgpNode, GsgpTree};
use crate::algorithms::slim::{SlimBlock, SlimConfig, SlimIndividual};
use crate::logger::{
    log_generation, log_settings, settings_log_path, verbose_reporter, GenerationLog,
    GenerationLogWriter, RunInfo,
};
use crate::selection::compare_best_first;
use crate::tree::{EvalScratch, ExprKey, ExprNode};
use crate::types::{LogLevel, Matrix, Result, SlimError};
use crate::utils::{check_matching_samples, std_dev, validate_binary_labels};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;
use std::sync::{Arc, Mutex};

pub(crate) const GP_FIT_CACHE_MIN_ROWS: usize = 128;

/// Fast non-cryptographic 64-bit hasher (FxHash) for internal AST memoization tables.
#[derive(Default)]
pub(crate) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn add_to_hash(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while let Some((&chunk, rest)) = bytes.split_first_chunk::<8>() {
            self.add_to_hash(u64::from_ne_bytes(chunk));
            bytes = rest;
        }
        if let Some((&chunk, rest)) = bytes.split_first_chunk::<4>() {
            self.add_to_hash(u64::from(u32::from_ne_bytes(chunk)));
            bytes = rest;
        }
        if let Some((&chunk, rest)) = bytes.split_first_chunk::<2>() {
            self.add_to_hash(u64::from(u16::from_ne_bytes(chunk)));
            bytes = rest;
        }
        if let Some(&last) = bytes.first() {
            self.add_to_hash(u64::from(last));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

type FxBuildHasher = BuildHasherDefault<FxHasher>;

/// Bounded structural memoization table keyed by [`ExprKey`].
///
/// Caps both entry count and tracked byte usage so per-run caches cannot grow unboundedly.
pub(crate) struct BoundedExprCache<V> {
    map: HashMap<ExprKey, V, FxBuildHasher>,
    max_entries: usize,
    max_bytes: usize,
    used_bytes: usize,
}

impl<V> BoundedExprCache<V> {
    /// Default per-cache memory ceiling (4 MiB).
    pub(crate) const DEFAULT_MAX_BYTES: usize = 4 * 1024 * 1024;

    pub(crate) fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            map: HashMap::with_hasher(FxBuildHasher::default()),
            max_entries,
            max_bytes,
            used_bytes: 0,
        }
    }

    #[inline]
    pub(crate) fn get(&self, expr: &ExprNode) -> Option<&V> {
        if self.map.is_empty() {
            return None;
        }
        self.map.get(ExprKey::from_ref(expr))
    }

    /// Returns whether another entry of size `entry_bytes` fits within the cache caps.
    #[inline]
    pub(crate) fn has_room(&self, entry_bytes: usize) -> bool {
        self.map.len() < self.max_entries
            && self.used_bytes.saturating_add(entry_bytes) <= self.max_bytes
    }

    /// Returns the number of cached entries.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    /// Returns the tracked heap bytes currently held by this cache.
    #[inline]
    pub(crate) fn bytes(&self) -> usize {
        self.used_bytes
    }

    /// Returns `true` when another entry of size `min_entry_bytes` cannot fit.
    #[inline]
    pub(crate) fn is_saturated(&self, min_entry_bytes: usize) -> bool {
        !self.has_room(min_entry_bytes)
    }

    /// Inserts `(expr, value)` if not already cached and within both entry and byte caps.
    pub(crate) fn insert(&mut self, expr: &ExprNode, value: V, entry_bytes: usize) {
        if !self.has_room(entry_bytes) || self.map.contains_key(ExprKey::from_ref(expr)) {
            return;
        }
        self.map.insert(ExprKey(expr.clone()), value);
        self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
    }

    /// Inserts an owned `(expr, value)` with a single hash lookup and zero extra tree cloning.
    pub(crate) fn insert_owned(&mut self, expr: ExprNode, value: V, entry_bytes: usize) {
        if !self.has_room(entry_bytes) {
            return;
        }
        if let Entry::Vacant(slot) = self.map.entry(ExprKey(expr)) {
            slot.insert(value);
            self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
        }
    }
}

/// Per-generation telemetry counters for GP, GSGP, and SLIM-GSGP runs.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct GenerationStats {
    /// Generation index (`0` for initialization, `1..=n_iter` for evolution).
    pub generation: usize,
    /// Offspring/population slots nominally processed (`pop_size` at gen 0, `pop_size - effective_elites` at `g >= 1`).
    pub nominal_slots: usize,
    /// Candidate trees or offspring plans generated before cache/dedup checks.
    pub generated_candidates: usize,
    /// Actual fitness evaluations scored on training data.
    pub evaluations: usize,
    /// Training sample rows scored (`evaluations * n_train`).
    pub sample_cases: usize,
    /// Cache hits against primary expression/random-tree caches.
    pub cache_hits: usize,
    /// Intra-generation duplicate candidates/random trees observed before evaluation.
    pub duplicate_candidates: usize,
    /// Copied individuals (elites plus operator fallbacks or SLIM copy plans).
    pub copies: usize,
    /// Extra bounded-operator retry iterations (`attempts - 1`) in GP (`0` in GSGP/SLIM).
    pub retries: usize,
    /// Fallback clones/deflations triggered by depth/block caps or `size == 1`, plus parents
    /// copied because no fitted step or block replacement was accepted.
    pub fallbacks: usize,
    /// Unique DAG or block-DAG nodes in the generation elite (`0` when `reconstruct == false` in GSGP/SLIM).
    pub unique_graph_nodes: usize,
    /// Expanded node count of the generation elite, as reported by the engine. SLIM counts blocks
    /// like the Python reference, so its value can be lower than the count of the printed tree.
    pub expanded_nodes: usize,
    /// Total node count across all individuals in the population.
    pub pop_nodes: usize,
    /// Number of entries in the primary expression/random-tree cache(s) after this generation.
    pub cache_entries: usize,
    /// Tracked bytes in the primary expression/random-tree cache(s) after this generation.
    pub cache_bytes: usize,
    /// Whether an active primary cache lacks room for a minimum-sized entry.
    pub cache_saturated: bool,
    /// Elapsed wall-clock time in seconds for this generation.
    pub elapsed_secs: f64,
}

/// Reason an evolutionary run terminated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// Completed all configured `n_iter` generations (or stopped by caller observer).
    #[default]
    Completed,
    /// Stopped early after `patience` consecutive generations without monitored improvement.
    PatienceExhausted,
    /// Stopped early upon reaching `target_fitness`.
    TargetReached,
}

/// Early-stopping and internal validation-split configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EarlyStoppingConfig {
    /// Optional fraction in `(0.0, 0.5]` held out from training data as an internal validation set.
    pub validation_fraction: Option<f64>,
    /// Optional number of consecutive generations without monitored improvement before stopping (`>= 1`).
    pub patience: Option<usize>,
    /// Minimum improvement over the best monitored fitness required to reset patience (`>= 0.0`, finite).
    pub min_delta: f64,
    /// Optional target fitness threshold that terminates evolution when reached (including generation 0).
    pub target_fitness: Option<f64>,
}

impl Default for EarlyStoppingConfig {
    fn default() -> Self {
        Self {
            validation_fraction: None,
            patience: None,
            min_delta: 0.0,
            target_fitness: None,
        }
    }
}

/// Deterministic XOR mask separating the internal validation-split PRNG stream from search.
pub(crate) const VALIDATION_SPLIT_SEED_MASK: u64 = 0x5641_4c49_445f_5350;

/// Validates standalone early-stopping hyperparameter bounds without requiring training data.
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`] when `patience == Some(0)`, `min_delta` is negative or
/// non-finite, `target_fitness` is non-finite, or `validation_fraction` is outside `(0.0, 0.5]`.
pub(crate) fn validate_early_stopping_bounds(es: &EarlyStoppingConfig) -> Result<()> {
    if es.patience == Some(0) {
        return Err(SlimError::InvalidConfig(
            "early_stopping.patience must be at least 1".into(),
        ));
    }
    if !es.min_delta.is_finite() || es.min_delta < 0.0 {
        return Err(SlimError::InvalidConfig(format!(
            "early_stopping.min_delta must be finite and >= 0.0, got {}",
            es.min_delta
        )));
    }
    if let Some(target) = es.target_fitness {
        if !target.is_finite() {
            return Err(SlimError::InvalidConfig(format!(
                "early_stopping.target_fitness must be finite, got {target}"
            )));
        }
    }
    if let Some(f) = es.validation_fraction {
        if !f.is_finite() || f <= 0.0 || f > 0.5 {
            return Err(SlimError::InvalidConfig(format!(
                "early_stopping.validation_fraction must be in (0.0, 0.5], got {f}"
            )));
        }
    }
    Ok(())
}

/// Validates early-stopping hyperparameters and internal validation-split feasibility.
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`] when `patience == Some(0)`, `min_delta` is negative or
/// non-finite, `target_fitness` is non-finite, or `validation_fraction` is outside `(0.0, 0.5]`.
/// Returns [`SlimError::InvalidInput`] when `validation_fraction` yields fewer than 2 sub-train
/// or validation samples, or (when `is_classification` is `true`) `y_train` has non-binary labels
/// or fewer than 2 samples per class.
pub fn validate_early_stopping(
    es: &EarlyStoppingConfig,
    n_train: usize,
    y_train: &[f64],
    is_classification: bool,
) -> Result<()> {
    validate_early_stopping_bounds(es)?;
    if let Some(f) = es.validation_fraction {
        if n_train < 4 || y_train.len() != n_train {
            return Err(SlimError::InvalidInput(format!(
                "validation split requires at least 4 training samples matching y_train (got n_train={n_train}, y_len={})",
                y_train.len()
            )));
        }
        let n_val = ((n_train as f64) * f).round() as usize;
        let n_subtrain = n_train.saturating_sub(n_val);
        if n_val < 2 || n_subtrain < 2 {
            return Err(SlimError::InvalidInput(format!(
                "validation_fraction={f} on {n_train} samples yields n_subtrain={n_subtrain}, n_val={n_val}; both must be >= 2"
            )));
        }
        if is_classification {
            let mut n_neg = 0usize;
            let mut n_pos = 0usize;
            for (idx, &v) in y_train.iter().enumerate() {
                if v == 0.0 {
                    n_neg += 1;
                } else if v == 1.0 {
                    n_pos += 1;
                } else {
                    return Err(SlimError::InvalidInput(format!(
                        "y_train must contain only binary labels 0.0 or 1.0, got {v} at index {idx}"
                    )));
                }
            }
            if n_neg < 2 || n_pos < 2 {
                return Err(SlimError::InvalidInput(format!(
                    "stratified validation split requires at least 2 negatives and 2 positives (got n_neg={n_neg}, n_pos={n_pos})"
                )));
            }
        }
    }
    Ok(())
}

/// Deterministically splits `(x, y)` into `((x_subtrain, y_subtrain), (x_val, y_val))`.
///
/// Uses a stratified split preserving both `{0.0, 1.0}` classes when `stratify` is `true`, and
/// a uniform random split when `stratify` is `false`. Both partitions have at least 2 rows.
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`] if `fraction` is not in `(0.0, 0.5]`,
/// [`SlimError::ShapeMismatch`] if `x.n_rows() != y.len()`, or [`SlimError::InvalidInput`] if
/// sample counts or binary class counts are too small for a valid split.
#[allow(clippy::type_complexity)]
pub fn split_train_validation(
    x: &Matrix,
    y: &[f64],
    fraction: f64,
    seed: u64,
    stratify: bool,
) -> Result<((Matrix, Vec<f64>), (Matrix, Vec<f64>))> {
    if !fraction.is_finite() || fraction <= 0.0 || fraction > 0.5 {
        return Err(SlimError::InvalidConfig(format!(
            "validation_fraction must be in (0.0, 0.5], got {fraction}"
        )));
    }
    check_matching_samples(x, y)?;
    let n = x.n_rows();
    if n < 4 {
        return Err(SlimError::InvalidInput(format!(
            "validation split requires at least 4 samples, got {n}"
        )));
    }
    let approx_val = ((n as f64) * fraction).round() as usize;
    let approx_sub = n.saturating_sub(approx_val);
    if approx_val < 2 || approx_sub < 2 {
        return Err(SlimError::InvalidInput(format!(
            "validation_fraction={fraction} on {n} samples yields n_subtrain={approx_sub}, n_val={approx_val}; both must be >= 2"
        )));
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (sub_indices, val_indices) = if stratify {
        validate_binary_labels("y_train", y, true)?;
        let mut class0 = Vec::new();
        let mut class1 = Vec::new();
        for (idx, &label) in y.iter().enumerate() {
            if label == 0.0 {
                class0.push(idx);
            } else {
                class1.push(idx);
            }
        }
        if class0.len() < 2 || class1.len() < 2 {
            return Err(SlimError::InvalidInput(format!(
                "stratified validation split requires at least 2 samples per class (got class0={}, class1={})",
                class0.len(),
                class1.len()
            )));
        }
        class0.shuffle(&mut rng);
        class1.shuffle(&mut rng);

        let n_val_0 = ((class0.len() as f64) * fraction)
            .round()
            .clamp(1.0, (class0.len() - 1) as f64) as usize;
        let n_val_1 = ((class1.len() as f64) * fraction)
            .round()
            .clamp(1.0, (class1.len() - 1) as f64) as usize;

        let mut val_idx = Vec::with_capacity(n_val_0 + n_val_1);
        val_idx.extend_from_slice(&class0[..n_val_0]);
        val_idx.extend_from_slice(&class1[..n_val_1]);
        val_idx.sort_unstable();

        let mut sub_idx = Vec::with_capacity(n - val_idx.len());
        sub_idx.extend_from_slice(&class0[n_val_0..]);
        sub_idx.extend_from_slice(&class1[n_val_1..]);
        sub_idx.sort_unstable();
        (sub_idx, val_idx)
    } else {
        let mut indices: Vec<usize> = (0..n).collect();
        indices.shuffle(&mut rng);
        let mut val_idx = indices[..approx_val].to_vec();
        val_idx.sort_unstable();
        let mut sub_idx = indices[approx_val..].to_vec();
        sub_idx.sort_unstable();
        (sub_idx, val_idx)
    };

    let x_sub = x.select_rows(&sub_indices)?;
    let y_sub: Vec<f64> = sub_indices.iter().map(|&i| y[i]).collect();
    let x_val = x.select_rows(&val_indices)?;
    let y_val: Vec<f64> = val_indices.iter().map(|&i| y[i]).collect();
    Ok(((x_sub, y_sub), (x_val, y_val)))
}

pub(crate) fn validate_explicit_validation_data(
    x_train: &Matrix,
    validation_data: Option<(&Matrix, &[f64])>,
    is_classification: bool,
) -> Result<()> {
    let Some((x_val, y_val)) = validation_data else {
        return Ok(());
    };
    check_matching_samples(x_val, y_val)?;
    if x_val.n_cols() != x_train.n_cols() {
        return Err(SlimError::ShapeMismatch {
            expected: format!(
                "validation matrix with {} columns matching x_train",
                x_train.n_cols()
            ),
            actual: format!("{} columns", x_val.n_cols()),
        });
    }
    if x_val.n_rows() == 0 {
        return Err(SlimError::InvalidInput(
            "validation_data must have at least one sample".into(),
        ));
    }
    for c in 0..x_val.n_cols() {
        if !x_val.col(c).iter().all(|v| v.is_finite()) {
            return Err(SlimError::InvalidInput(format!(
                "x_val must contain only finite numbers (non-finite value in column {c})"
            )));
        }
    }
    if !y_val.iter().all(|v| v.is_finite()) {
        return Err(SlimError::InvalidInput(
            "y_val must contain only finite numbers".into(),
        ));
    }
    if is_classification {
        validate_binary_labels("y_val", y_val, true)?;
    }
    Ok(())
}

/// Borrowed `(features, targets)` slice pair.
pub(crate) type DataPair<'a> = (&'a Matrix, &'a [f64]);

/// Holds either borrowed caller-provided partitions or an owned internal train/validation split.
pub(crate) enum ResolvedTrainingSplit<'a> {
    Borrowed {
        x_train: &'a Matrix,
        y_train: &'a [f64],
        val_pair: Option<DataPair<'a>>,
    },
    Owned {
        x_train: Matrix,
        y_train: Vec<f64>,
        x_val: Matrix,
        y_val: Vec<f64>,
    },
}

impl<'a> ResolvedTrainingSplit<'a> {
    /// Validates explicit `validation_data` if present, otherwise applies `early_stopping.validation_fraction`
    /// deterministically using `seed ^ VALIDATION_SPLIT_SEED_MASK`.
    pub(crate) fn prepare(
        x_train: &'a Matrix,
        y_train: &'a [f64],
        validation_data: Option<DataPair<'a>>,
        early_stopping: &EarlyStoppingConfig,
        seed: u64,
        is_classification: bool,
    ) -> Result<Self> {
        validate_explicit_validation_data(x_train, validation_data, is_classification)?;
        if let Some(val_pair) = validation_data {
            return Ok(Self::Borrowed {
                x_train,
                y_train,
                val_pair: Some(val_pair),
            });
        }
        if let Some(frac) = early_stopping.validation_fraction {
            let ((x_sub, y_sub), (x_val, y_val)) = split_train_validation(
                x_train,
                y_train,
                frac,
                seed ^ VALIDATION_SPLIT_SEED_MASK,
                is_classification,
            )?;
            return Ok(Self::Owned {
                x_train: x_sub,
                y_train: y_sub,
                x_val,
                y_val,
            });
        }
        Ok(Self::Borrowed {
            x_train,
            y_train,
            val_pair: None,
        })
    }

    pub(crate) fn parts(&self) -> (&Matrix, &[f64], Option<DataPair<'_>>) {
        match self {
            Self::Borrowed {
                x_train,
                y_train,
                val_pair,
            } => (x_train, y_train, *val_pair),
            Self::Owned {
                x_train,
                y_train,
                x_val,
                y_val,
            } => (x_train, y_train.as_slice(), Some((x_val, y_val.as_slice()))),
        }
    }
}

#[inline]
fn is_improved_with_delta(
    candidate: f64,
    best_ref: Option<f64>,
    min_delta: f64,
    minimization: bool,
) -> bool {
    if !candidate.is_finite() {
        return false;
    }
    match best_ref {
        None => true,
        Some(best) => {
            if minimization {
                candidate < best - min_delta
            } else {
                candidate > best + min_delta
            }
        }
    }
}

#[inline]
fn is_target_reached(fitness: f64, target: f64, minimization: bool) -> bool {
    fitness.is_finite()
        && if minimization {
            fitness <= target
        } else {
            fitness >= target
        }
}

pub(crate) struct EarlyStoppingState {
    minimization: bool,
    has_validation: bool,
    patience: Option<usize>,
    min_delta: f64,
    target_fitness: Option<f64>,
    best_validation_fitness: Option<f64>,
    best_generation: usize,
    patience_ref: Option<f64>,
    no_improve_count: usize,
    stop_reason: StopReason,
}

impl EarlyStoppingState {
    pub(crate) fn new(es: &EarlyStoppingConfig, minimization: bool, has_validation: bool) -> Self {
        Self {
            minimization,
            has_validation,
            patience: es.patience,
            min_delta: es.min_delta,
            target_fitness: es.target_fitness,
            best_validation_fitness: None,
            best_generation: 0,
            patience_ref: None,
            no_improve_count: 0,
            stop_reason: StopReason::Completed,
        }
    }

    pub(crate) fn record_generation(&mut self, generation: usize, monitored: f64) -> (bool, bool) {
        let is_new_best_val = if self.has_validation {
            if generation == 0 {
                self.best_validation_fitness = Some(monitored);
                self.best_generation = 0;
                self.patience_ref = monitored.is_finite().then_some(monitored);
                self.no_improve_count = 0;
                true
            } else {
                let prev_best = self.best_validation_fitness.unwrap_or(f64::NAN);
                let better =
                    compare_best_first(monitored, prev_best, self.minimization) == Ordering::Less;
                if better {
                    self.best_validation_fitness = Some(monitored);
                    self.best_generation = generation;
                }
                if is_improved_with_delta(
                    monitored,
                    self.patience_ref,
                    self.min_delta,
                    self.minimization,
                ) {
                    self.patience_ref = Some(monitored);
                    self.no_improve_count = 0;
                } else {
                    self.no_improve_count = self.no_improve_count.saturating_add(1);
                }
                better
            }
        } else {
            self.best_generation = generation;
            if generation == 0 {
                self.patience_ref = monitored.is_finite().then_some(monitored);
                self.no_improve_count = 0;
            } else if is_improved_with_delta(
                monitored,
                self.patience_ref,
                self.min_delta,
                self.minimization,
            ) {
                self.patience_ref = Some(monitored);
                self.no_improve_count = 0;
            } else {
                self.no_improve_count = self.no_improve_count.saturating_add(1);
            }
            false
        };

        let target_hit = self
            .target_fitness
            .is_some_and(|t| is_target_reached(monitored, t, self.minimization));
        let patience_hit =
            generation >= 1 && self.patience.is_some_and(|p| self.no_improve_count >= p);

        if target_hit {
            self.stop_reason = StopReason::TargetReached;
            (is_new_best_val, true)
        } else if patience_hit {
            self.stop_reason = StopReason::PatienceExhausted;
            (is_new_best_val, true)
        } else {
            (is_new_best_val, false)
        }
    }

    pub(crate) fn apply_to_run_stats(&self, stats: &mut RunStats) {
        stats.stop_reason = self.stop_reason;
        stats.best_validation_fitness = self.best_validation_fitness;
        stats.best_generation = self.best_generation;
    }
}

/// Cumulative run-level telemetry returned alongside the final elite by `*_with_stats` entrypoints.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct RunStats {
    /// Per-generation statistics covering every completed generation (`0..=stopped_gen`).
    pub generations: Vec<GenerationStats>,
    /// Reason evolution terminated.
    pub stop_reason: StopReason,
    /// Best validation fitness observed across completed generations, if validation was active.
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub best_validation_fitness: Option<f64>,
    /// Generation index of the selected elite (`best_generation` under validation, or final generation otherwise).
    pub best_generation: usize,
}

impl RunStats {
    /// Sum of [`GenerationStats::evaluations`] across all completed generations.
    #[must_use]
    pub fn total_evaluations(&self) -> usize {
        self.generations
            .iter()
            .fold(0usize, |acc, g| acc.saturating_add(g.evaluations))
    }

    /// Sum of [`GenerationStats::cache_hits`] across all completed generations.
    #[must_use]
    pub fn total_cache_hits(&self) -> usize {
        self.generations
            .iter()
            .fold(0usize, |acc, g| acc.saturating_add(g.cache_hits))
    }

    /// Sum of [`GenerationStats::duplicate_candidates`] across all completed generations.
    #[must_use]
    pub fn total_duplicates(&self) -> usize {
        self.generations
            .iter()
            .fold(0usize, |acc, g| acc.saturating_add(g.duplicate_candidates))
    }

    /// Sum of [`GenerationStats::copies`] across all completed generations.
    #[must_use]
    pub fn total_copies(&self) -> usize {
        self.generations
            .iter()
            .fold(0usize, |acc, g| acc.saturating_add(g.copies))
    }

    /// Sum of [`GenerationStats::retries`] across all completed generations.
    #[must_use]
    pub fn total_retries(&self) -> usize {
        self.generations
            .iter()
            .fold(0usize, |acc, g| acc.saturating_add(g.retries))
    }

    /// Sum of [`GenerationStats::fallbacks`] across all completed generations.
    #[must_use]
    pub fn total_fallbacks(&self) -> usize {
        self.generations
            .iter()
            .fold(0usize, |acc, g| acc.saturating_add(g.fallbacks))
    }

    /// Sum of [`GenerationStats::nominal_slots`] across all completed generations.
    #[must_use]
    pub fn total_nominal_slots(&self) -> usize {
        self.generations
            .iter()
            .fold(0usize, |acc, g| acc.saturating_add(g.nominal_slots))
    }
}

/// Estimated per-component live peak memory breakdown in bytes.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MemoryBreakdown {
    /// Reference `8 * pop_size * n_train` single-semantic-vector baseline in bytes.
    pub baseline_8pn_bytes: usize,
    /// Shared structural/block bytes (`ExprNode` ASTs, `GsgpNode` DAG, or `SlimBlock` + `Arc<Vec<f64>>` semantics).
    pub shared_blocks_bytes: usize,
    /// Live parent population structs, fitness vectors, and dense parent/eager-test semantics.
    pub parents_bytes: usize,
    /// Peak transient offspring structs/semantics live during generation assembly before parents drop.
    pub offspring_bytes: usize,
    /// Bounded expression/random-tree caches plus peak staging entries (`PendingCache` / `CacheUpdate`).
    pub pending_caches_bytes: usize,
    /// Worker `EvalScratch` tile stacks and reusable per-worker row buffers across `n_jobs` workers.
    pub scratch_bytes: usize,
    /// Sum of live peak memory components (`shared_blocks + parents + offspring + pending_caches + scratch`).
    pub total_estimated_bytes: usize,
}

#[inline]
fn eval_scratch_bytes(avg_nodes: usize) -> usize {
    const TILE: usize = 256;
    let stack_slots = if avg_nodes > 1 {
        avg_nodes.clamp(2, 16)
    } else {
        0
    };
    let tile_bytes = stack_slots
        .saturating_mul(TILE)
        .saturating_mul(std::mem::size_of::<f64>());
    let ops_bytes = avg_nodes.saturating_mul(32);
    std::mem::size_of::<EvalScratch>()
        .saturating_add(tile_bytes)
        .saturating_add(ops_bytes)
}

/// Estimates peak live memory components for a Standard GP run configuration.
#[must_use]
pub fn estimate_gp_memory(
    config: &GpConfig,
    n_train: usize,
    n_test: usize,
    avg_nodes: usize,
) -> MemoryBreakdown {
    let p = config.pop_size;
    let e = effective_elites(config.elitism, config.n_elites).min(p);
    let n_off = p.saturating_sub(e);
    let workers = config.n_jobs.max(1);
    let nodes = avg_nodes.max(1);
    let f64_bytes = std::mem::size_of::<f64>();

    let baseline_8pn_bytes = 8usize.saturating_mul(p).saturating_mul(n_train);
    let ast_per_ind = nodes.saturating_mul(std::mem::size_of::<ExprNode>());
    let shared_blocks_bytes = p.saturating_mul(ast_per_ind);
    let parents_bytes = p
        .saturating_mul(std::mem::size_of::<GpIndividual>())
        .saturating_add(p.saturating_mul(f64_bytes));
    let offspring_bytes = p
        .saturating_mul(std::mem::size_of::<GpIndividual>())
        .saturating_add(n_off.saturating_mul(ast_per_ind))
        .saturating_add(p.saturating_mul(f64_bytes));
    let pending_caches_bytes = if n_train >= GP_FIT_CACHE_MIN_ROWS {
        BoundedExprCache::<f64>::DEFAULT_MAX_BYTES
    } else {
        0
    };
    let per_worker = eval_scratch_bytes(nodes).saturating_add(n_train.saturating_mul(f64_bytes));
    let test_buf = if config.test_elite && n_test > 0 {
        n_test.saturating_mul(f64_bytes)
    } else {
        0
    };
    let scratch_bytes = workers.saturating_mul(per_worker).saturating_add(test_buf);
    let total_estimated_bytes = shared_blocks_bytes
        .saturating_add(parents_bytes)
        .saturating_add(offspring_bytes)
        .saturating_add(pending_caches_bytes)
        .saturating_add(scratch_bytes);

    MemoryBreakdown {
        baseline_8pn_bytes,
        shared_blocks_bytes,
        parents_bytes,
        offspring_bytes,
        pending_caches_bytes,
        scratch_bytes,
        total_estimated_bytes,
    }
}

/// Estimates peak live memory components for a Standard GSGP run configuration.
#[must_use]
pub fn estimate_gsgp_memory(
    config: &GsgpConfig,
    n_train: usize,
    n_test: usize,
    avg_nodes: usize,
) -> MemoryBreakdown {
    let p = config.pop_size;
    let e = effective_elites(config.elitism, config.n_elites).min(p);
    let n_off = p.saturating_sub(e);
    let workers = config.n_jobs.max(1);
    let nodes = avg_nodes.max(1);
    let f64_bytes = std::mem::size_of::<f64>();
    let eager_test = config.test_elite && !config.reconstruct;
    let n_test_eager = if eager_test { n_test } else { 0 };
    let two_trees = matches!(
        config.mutator,
        GsgpMutator::StandardTwoTrees | GsgpMutator::ProductTwoTrees
    );
    let trees_per_op = if two_trees { 2usize } else { 1usize };

    let baseline_8pn_bytes = 8usize.saturating_mul(p).saturating_mul(n_train);
    let node_plus_ast = std::mem::size_of::<GsgpNode>()
        .saturating_add(nodes.saturating_mul(std::mem::size_of::<ExprNode>()));
    let shared_blocks_bytes = if config.reconstruct {
        p.saturating_mul(node_plus_ast)
    } else {
        0
    };
    let sem_per_ind = n_train
        .saturating_add(n_test_eager)
        .saturating_mul(f64_bytes);
    let parents_bytes = p
        .saturating_mul(std::mem::size_of::<GsgpTree>().saturating_add(f64_bytes))
        .saturating_add(p.saturating_mul(sem_per_ind));
    let offspring_dag = if config.reconstruct {
        n_off.saturating_mul(node_plus_ast)
    } else {
        0
    };
    let offspring_bytes = n_off
        .saturating_mul(std::mem::size_of::<GsgpTree>().saturating_add(f64_bytes))
        .saturating_add(n_off.saturating_mul(sem_per_ind))
        .saturating_add(offspring_dag);
    let cache_cap = if two_trees || config.p_xo > 0.0 {
        BoundedExprCache::<f64>::DEFAULT_MAX_BYTES.saturating_mul(2)
    } else {
        BoundedExprCache::<f64>::DEFAULT_MAX_BYTES
    };
    let pending_staging = n_off.saturating_mul(trees_per_op).saturating_mul(
        std::mem::size_of::<ExprNode>().saturating_add(2 * std::mem::size_of::<usize>()),
    );
    let pending_caches_bytes = cache_cap.saturating_add(pending_staging);
    let worker_vecs = n_train
        .saturating_add(n_test_eager)
        .saturating_mul(2)
        .saturating_mul(f64_bytes);
    let per_worker = eval_scratch_bytes(nodes).saturating_add(worker_vecs);
    let test_scratch = if config.test_elite && config.reconstruct && n_test > 0 {
        n_test.saturating_mul(f64_bytes).saturating_mul(3)
    } else {
        0
    };
    let scratch_bytes = workers
        .saturating_mul(per_worker)
        .saturating_add(test_scratch);
    let total_estimated_bytes = shared_blocks_bytes
        .saturating_add(parents_bytes)
        .saturating_add(offspring_bytes)
        .saturating_add(pending_caches_bytes)
        .saturating_add(scratch_bytes);

    MemoryBreakdown {
        baseline_8pn_bytes,
        shared_blocks_bytes,
        parents_bytes,
        offspring_bytes,
        pending_caches_bytes,
        scratch_bytes,
        total_estimated_bytes,
    }
}

/// Estimates peak live memory components for a SLIM-GSGP run configuration.
#[must_use]
pub fn estimate_slim_memory(
    config: &SlimConfig,
    n_train: usize,
    n_test: usize,
    avg_nodes: usize,
    avg_blocks: usize,
) -> MemoryBreakdown {
    let p = config.pop_size;
    let e = effective_elites(config.elitism, config.n_elites).min(p);
    let n_off = p.saturating_sub(e);
    let workers = config.n_jobs.max(1);
    let nodes = avg_nodes.max(1);
    let blocks_per_ind = avg_blocks.max(1);
    let f64_bytes = std::mem::size_of::<f64>();
    let eager_test = config.test_elite && !config.reconstruct;
    let n_test_eager = if eager_test { n_test } else { 0 };
    let trees_per_delta = if config.slim_version.two_trees() {
        2usize
    } else {
        1usize
    };

    let baseline_8pn_bytes = 8usize.saturating_mul(p).saturating_mul(n_train);
    let block_sem_bytes = n_train
        .saturating_add(n_test_eager)
        .saturating_mul(f64_bytes);
    let block_struct_bytes = if config.reconstruct {
        std::mem::size_of::<SlimBlock>().saturating_add(
            trees_per_delta
                .saturating_mul(nodes)
                .saturating_mul(std::mem::size_of::<ExprNode>()),
        )
    } else {
        0
    };
    let shared_blocks_bytes = p
        .saturating_mul(blocks_per_ind)
        .saturating_mul(block_sem_bytes.saturating_add(block_struct_bytes));

    let arc_ptr_bytes = std::mem::size_of::<Arc<Vec<f64>>>();
    let per_ind_meta = blocks_per_ind.saturating_mul(
        2usize
            .saturating_mul(std::mem::size_of::<usize>())
            .saturating_add(arc_ptr_bytes.saturating_mul(1 + usize::from(eager_test))),
    );
    let agg_bytes_per_ind = if blocks_per_ind > 1 {
        n_train.saturating_mul(f64_bytes)
    } else {
        0
    };
    let parents_bytes = p.saturating_mul(
        std::mem::size_of::<SlimIndividual>()
            .saturating_add(f64_bytes)
            .saturating_add(per_ind_meta)
            .saturating_add(agg_bytes_per_ind),
    );
    let offspring_bytes = n_off.saturating_mul(
        std::mem::size_of::<SlimIndividual>()
            .saturating_add(f64_bytes)
            .saturating_add(per_ind_meta)
            .saturating_add(block_sem_bytes)
            .saturating_add(agg_bytes_per_ind),
    );
    let pending_staging = n_off
        .saturating_mul(trees_per_delta)
        .saturating_mul(std::mem::size_of::<ExprNode>().saturating_add(arc_ptr_bytes));
    let pending_caches_bytes =
        BoundedExprCache::<Arc<Vec<f64>>>::DEFAULT_MAX_BYTES.saturating_add(pending_staging);
    let worker_vecs = n_train
        .max(n_test_eager)
        .saturating_add(n_train)
        .saturating_mul(f64_bytes);
    let per_worker = eval_scratch_bytes(nodes).saturating_add(worker_vecs);
    let test_scratch = if config.test_elite && config.reconstruct && n_test > 0 {
        n_test.saturating_mul(f64_bytes).saturating_mul(3)
    } else {
        0
    };
    let scratch_bytes = workers
        .saturating_mul(per_worker)
        .saturating_add(test_scratch);
    let total_estimated_bytes = shared_blocks_bytes
        .saturating_add(parents_bytes)
        .saturating_add(offspring_bytes)
        .saturating_add(pending_caches_bytes)
        .saturating_add(scratch_bytes);

    MemoryBreakdown {
        baseline_8pn_bytes,
        shared_blocks_bytes,
        parents_bytes,
        offspring_bytes,
        pending_caches_bytes,
        scratch_bytes,
        total_estimated_bytes,
    }
}

/// Returns `n_elites` when `elitism` is enabled, or `0` otherwise.
#[inline]
pub(crate) const fn effective_elites(elitism: bool, n_elites: usize) -> usize {
    if elitism {
        n_elites
    } else {
        0
    }
}

/// Resolves an active `(x_test, y_test)` evaluation pair when `test_elite` is enabled.
#[inline]
pub(crate) fn resolve_test_pair<'a>(
    test_elite: bool,
    x_test: Option<&'a Matrix>,
    y_test: Option<&'a [f64]>,
) -> Option<(&'a Matrix, &'a [f64])> {
    match (test_elite, x_test, y_test) {
        (true, Some(xt), Some(yt)) => Some((xt, yt)),
        _ => None,
    }
}

/// Returns `log_path` only when logging is enabled (`log_level != LogLevel::None`).
#[inline]
pub(crate) fn active_log_path(log_path: Option<&Path>, log_level: LogLevel) -> Option<&Path> {
    log_path.filter(|_| log_level != LogLevel::None)
}

/// Writes the sibling `*_settings.csv` row when logging is active.
pub(crate) fn write_settings_if_logged<T: Serialize>(
    log_path: Option<&Path>,
    log_level: LogLevel,
    run_id: &str,
    settings: &T,
) -> Result<()> {
    let Some(path) = active_log_path(log_path, log_level) else {
        return Ok(());
    };
    let json = serde_json::to_string(settings)?;
    log_settings(&settings_log_path(path), run_id, &json)
}

/// Immutable reporting settings for an algorithm run.
pub(crate) struct ReportConfig<'a> {
    pub log_path: Option<&'a Path>,
    pub log_level: LogLevel,
    pub verbose: bool,
    pub seed: u64,
    pub run_info: &'a RunInfo,
}

/// Scalar metrics for a single generation passed to [`report_generation`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct GenerationReport {
    pub generation: usize,
    pub timing: f64,
    pub elite_fit: f64,
    pub elite_test_fit: Option<f64>,
    pub elite_nodes: usize,
    pub pop_nodes: usize,
}

/// Emits CSV log rows (via an optional buffered [`GenerationLogWriter`]) and verbose stdout
/// reporting (if enabled) for one generation.
///
/// Lazy closures avoid computing diversity or per-individual node vectors when the configured
/// [`LogLevel`] does not need them.
pub(crate) fn report_generation<FD, FN>(
    cfg: &ReportConfig<'_>,
    writer: Option<&mut GenerationLogWriter>,
    report: GenerationReport,
    fits: &[f64],
    compute_diversity: FD,
    collect_nodes: FN,
) -> Result<()>
where
    FD: FnOnce(Option<&[usize]>) -> f64,
    FN: FnOnce() -> Vec<usize>,
{
    if writer.is_some() || active_log_path(cfg.log_path, cfg.log_level).is_some() {
        let needs_div = cfg.log_level.logs_diversity();
        let needs_pop = cfg.log_level.logs_population();

        let all_nodes = needs_pop.then(collect_nodes);
        let diversity = needs_div.then(|| compute_diversity(all_nodes.as_deref()));
        let fit_std = needs_div.then(|| std_dev(fits));

        let entry = GenerationLog {
            seed: cfg.seed,
            generation: report.generation,
            elite_fit: report.elite_fit,
            timing: report.timing,
            pop_nodes: report.pop_nodes,
            elite_test_fit: report.elite_test_fit,
            elite_nodes: report.elite_nodes,
            diversity,
            fit_std,
            all_nodes: all_nodes.as_deref(),
            all_fits: needs_pop.then_some(fits),
        };
        if let Some(w) = writer {
            w.write_generation(cfg.run_info, &entry)?;
        } else if let Some(path) = active_log_path(cfg.log_path, cfg.log_level) {
            log_generation(path, cfg.log_level, cfg.run_info, &entry)?;
        }
    }

    if cfg.verbose {
        verbose_reporter(
            &cfg.run_info.dataset_name,
            report.generation,
            report.elite_fit,
            report.elite_test_fit,
            report.timing,
            report.elite_nodes,
        );
    }

    Ok(())
}

/// Reusable per-worker scratch pool that persists allocations across generations.
///
/// On single-threaded runs (`pool == None`), reuses `single` with zero locking.
/// On parallel runs (`pool == Some(_)`), checks out warm scratch instances per Rayon task and
/// returns them via RAII when each task finishes.
pub(crate) struct ScratchPool<S> {
    single: Option<S>,
    pool: Mutex<Vec<S>>,
}

struct PooledScratch<'a, S> {
    slot: Option<S>,
    pool: &'a Mutex<Vec<S>>,
}

impl<S> Drop for PooledScratch<'_, S> {
    fn drop(&mut self) {
        if let Some(val) = self.slot.take() {
            let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            guard.push(val);
        }
    }
}

impl<S: Send> ScratchPool<S> {
    pub(crate) fn new() -> Self {
        Self {
            single: None,
            pool: Mutex::new(Vec::new()),
        }
    }

    /// Maps `items` sequentially or across `pool`, reusing warm `S` scratch states across calls.
    pub(crate) fn try_map<T, U, Init, F>(
        &mut self,
        items: Vec<T>,
        pool: Option<&rayon::ThreadPool>,
        init: Init,
        f: F,
    ) -> Result<Vec<U>>
    where
        T: Send,
        U: Send,
        Init: Fn() -> S + Sync + Send,
        F: Fn(&mut S, T) -> Result<U> + Sync + Send,
    {
        match pool {
            Some(tp) => {
                let scratch_pool = &self.pool;
                tp.install(|| {
                    items
                        .into_par_iter()
                        .map_init(
                            || {
                                let popped = {
                                    let mut guard =
                                        scratch_pool.lock().unwrap_or_else(|e| e.into_inner());
                                    guard.pop()
                                };
                                PooledScratch {
                                    slot: Some(popped.unwrap_or_else(&init)),
                                    pool: scratch_pool,
                                }
                            },
                            |guard, item| {
                                let state = guard.slot.as_mut().expect("pooled scratch present");
                                f(state, item)
                            },
                        )
                        .collect()
                })
            }
            None => {
                let state = self.single.get_or_insert_with(init);
                items.into_iter().map(|item| f(state, item)).collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SlimError;
    use crate::utils::{cached_thread_pool, validate_probability};

    #[test]
    fn helpers_validate_and_map_equivalently_across_threads() {
        assert_eq!(effective_elites(true, 3), 3);
        assert_eq!(effective_elites(false, 3), 0);

        let x = Matrix::from_rows(&[vec![1.0]]).unwrap();
        let y = [2.0];
        assert!(resolve_test_pair(true, Some(&x), Some(&y)).is_some());
        assert!(resolve_test_pair(false, Some(&x), Some(&y)).is_none());
        assert!(resolve_test_pair(true, Some(&x), None).is_none());

        assert!(validate_probability("p_xo", 0.0).is_ok());
        assert!(validate_probability("p_xo", 1.0).is_ok());
        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                validate_probability("p_xo", bad),
                Err(SlimError::InvalidConfig(_))
            ));
        }

        let items: Vec<usize> = (0..64).collect();
        let pool = cached_thread_pool(2).unwrap();

        // Verify ScratchPool maps identically across sequential/parallel modes and reuses buffers.
        let mut sp = ScratchPool::<Vec<usize>>::new();
        let seq = sp
            .try_map(
                items.clone(),
                None,
                || Vec::with_capacity(16),
                |s, v| {
                    s.clear();
                    s.push(v);
                    Ok(s[0] + 1)
                },
            )
            .unwrap();
        let par = sp
            .try_map(
                items.clone(),
                pool.as_deref(),
                || Vec::with_capacity(16),
                |s, v| {
                    s.clear();
                    s.push(v);
                    Ok(s[0] + 1)
                },
            )
            .unwrap();
        assert_eq!(seq, par);

        let mut unit_pool = ScratchPool::<()>::new();
        let err_res: Result<Vec<usize>> = unit_pool.try_map(
            items,
            pool.as_deref(),
            || (),
            |_, v| {
                if v == 17 {
                    Err(SlimError::InvalidInput("hit 17".into()))
                } else {
                    Ok(v)
                }
            },
        );
        assert!(err_res.is_err());
    }

    #[test]
    fn stats_cache_getters_and_memory_estimators_work() {
        let mut cache = BoundedExprCache::<u64>::new(2, 64);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.bytes(), 0);
        assert!(!cache.is_saturated(32));

        cache.insert_owned(ExprNode::Terminal(0), 1, 40);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.bytes(), 40);
        assert!(cache.is_saturated(32));

        let stats = RunStats {
            generations: vec![
                GenerationStats {
                    generation: 0,
                    nominal_slots: 10,
                    evaluations: 10,
                    cache_hits: 0,
                    duplicate_candidates: 0,
                    copies: 0,
                    retries: 0,
                    fallbacks: 0,
                    ..GenerationStats::default()
                },
                GenerationStats {
                    generation: 1,
                    nominal_slots: 9,
                    evaluations: 5,
                    cache_hits: 3,
                    duplicate_candidates: 1,
                    copies: 2,
                    retries: 4,
                    fallbacks: 1,
                    ..GenerationStats::default()
                },
            ],
            ..RunStats::default()
        };
        assert_eq!(stats.total_evaluations(), 15);
        assert_eq!(stats.total_cache_hits(), 3);
        assert_eq!(stats.total_duplicates(), 1);
        assert_eq!(stats.total_copies(), 2);
        assert_eq!(stats.total_retries(), 4);
        assert_eq!(stats.total_fallbacks(), 1);
        assert_eq!(stats.total_nominal_slots(), 19);

        let gp_small = estimate_gp_memory(&GpConfig::default(), 64, 16, 12);
        let gp_cached = estimate_gp_memory(&GpConfig::default(), 256, 64, 12);
        assert_eq!(gp_small.pending_caches_bytes, 0);
        assert!(gp_cached.pending_caches_bytes > 0);
        assert_eq!(gp_cached.baseline_8pn_bytes, 8 * 100 * 256);

        let gsgp_two = estimate_gsgp_memory(&GsgpConfig::default(), 256, 64, 12);
        let gsgp_one = estimate_gsgp_memory(
            &GsgpConfig {
                mutator: GsgpMutator::StandardOneTree,
                p_xo: 0.0,
                ..GsgpConfig::default()
            },
            256,
            64,
            12,
        );
        assert!(gsgp_two.pending_caches_bytes > gsgp_one.pending_caches_bytes);

        let slim_mem = estimate_slim_memory(&SlimConfig::default(), 256, 64, 12, 4);
        assert_eq!(slim_mem.baseline_8pn_bytes, 8 * 100 * 256);
        assert!(slim_mem.total_estimated_bytes > slim_mem.baseline_8pn_bytes);
    }

    #[test]
    fn early_stopping_validation_and_split_enforce_invariants() {
        let x = Matrix::from_rows(&[
            vec![1.0, 0.0],
            vec![2.0, 0.0],
            vec![3.0, 0.0],
            vec![4.0, 0.0],
            vec![5.0, 1.0],
            vec![6.0, 1.0],
            vec![7.0, 1.0],
            vec![8.0, 1.0],
        ])
        .unwrap();
        let y_cls = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let y_reg = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        assert!(validate_early_stopping(&EarlyStoppingConfig::default(), 8, &y_reg, false).is_ok());
        assert!(matches!(
            validate_early_stopping(
                &EarlyStoppingConfig {
                    patience: Some(0),
                    ..EarlyStoppingConfig::default()
                },
                8,
                &y_reg,
                false
            ),
            Err(SlimError::InvalidConfig(_))
        ));
        assert!(matches!(
            validate_early_stopping(
                &EarlyStoppingConfig {
                    min_delta: -0.1,
                    ..EarlyStoppingConfig::default()
                },
                8,
                &y_reg,
                false
            ),
            Err(SlimError::InvalidConfig(_))
        ));
        assert!(matches!(
            validate_early_stopping(
                &EarlyStoppingConfig {
                    target_fitness: Some(f64::NAN),
                    ..EarlyStoppingConfig::default()
                },
                8,
                &y_reg,
                false
            ),
            Err(SlimError::InvalidConfig(_))
        ));
        for bad_frac in [0.0, -0.2, 0.51, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                validate_early_stopping(
                    &EarlyStoppingConfig {
                        validation_fraction: Some(bad_frac),
                        ..EarlyStoppingConfig::default()
                    },
                    8,
                    &y_reg,
                    false
                ),
                Err(SlimError::InvalidConfig(_))
            ));
        }

        // Too few positives for stratified split.
        let y_one_pos = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        assert!(matches!(
            validate_early_stopping(
                &EarlyStoppingConfig {
                    validation_fraction: Some(0.25),
                    ..EarlyStoppingConfig::default()
                },
                8,
                &y_one_pos,
                true
            ),
            Err(SlimError::InvalidInput(_))
        ));

        // Deterministic stratified split preserves both classes in subtrain and val.
        let ((xs1, ys1), (xv1, yv1)) = split_train_validation(&x, &y_cls, 0.25, 42, true).unwrap();
        let ((xs2, ys2), (xv2, yv2)) = split_train_validation(&x, &y_cls, 0.25, 42, true).unwrap();
        assert_eq!(xs1, xs2);
        assert_eq!(ys1, ys2);
        assert_eq!(xv1, xv2);
        assert_eq!(yv1, yv2);
        assert_eq!(xs1.n_rows(), 6);
        assert_eq!(xv1.n_rows(), 2);
        assert!(ys1.contains(&0.0) && ys1.contains(&1.0));
        assert!(yv1.contains(&0.0) && yv1.contains(&1.0));

        // Uniform regression split.
        let ((xr_s, yr_s), (xr_v, yr_v)) =
            split_train_validation(&x, &y_reg, 0.25, 99, false).unwrap();
        assert_eq!(xr_s.n_rows(), 6);
        assert_eq!(xr_v.n_rows(), 2);
        assert_eq!(yr_s.len(), 6);
        assert_eq!(yr_v.len(), 2);
    }
}
