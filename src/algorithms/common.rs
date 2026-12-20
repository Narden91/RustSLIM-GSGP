use crate::algorithms::gp::{GpConfig, GpIndividual};
use crate::algorithms::gsgp::{GsgpConfig, GsgpMutator, GsgpNode, GsgpTree};
use crate::algorithms::slim::{SlimBlock, SlimConfig, SlimIndividual};
use crate::logger::{
    log_generation, log_settings, settings_log_path, verbose_reporter, GenerationLog,
    GenerationLogWriter, RunInfo,
};
use crate::tree::{EvalScratch, ExprKey, ExprNode};
use crate::types::{LogLevel, Matrix, Result};
use crate::utils::std_dev;
use rayon::prelude::*;
use serde::Serialize;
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
    /// Fallback clones/deflations triggered by depth/block caps or `size == 1`.
    pub fallbacks: usize,
    /// Unique DAG or block-DAG nodes in the generation elite (`0` when `reconstruct == false` in GSGP/SLIM).
    pub unique_graph_nodes: usize,
    /// Expanded symbolic expression node count of the generation elite.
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

/// Cumulative run-level telemetry returned alongside the final elite by `*_with_stats` entrypoints.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct RunStats {
    /// Per-generation statistics covering every completed generation (`0..=stopped_gen`).
    pub generations: Vec<GenerationStats>,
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
}
