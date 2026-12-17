use crate::logger::{
    log_generation, log_settings, settings_log_path, verbose_reporter, GenerationLog,
    GenerationLogWriter, RunInfo,
};
use crate::tree::{ExprKey, ExprNode};
use crate::types::{LogLevel, Matrix, Result};
use crate::utils::std_dev;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;
use std::sync::Mutex;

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
}
