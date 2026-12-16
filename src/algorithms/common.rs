use crate::logger::{
    log_generation, log_settings, settings_log_path, verbose_reporter, write_atomic, GenerationLog,
    RunInfo,
};
use crate::tree::{ExprKey, ExprNode};
use crate::types::{LogLevel, Matrix, Result, SlimError};
use crate::utils::std_dev;
use rayon::prelude::*;
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Bounded structural memoization table keyed by [`ExprKey`].
///
/// Caps both entry count and tracked byte usage so per-run caches cannot grow unboundedly.
pub(crate) struct BoundedExprCache<V> {
    map: HashMap<ExprKey, V>,
    max_entries: usize,
    max_bytes: usize,
    used_bytes: usize,
}

impl<V> BoundedExprCache<V> {
    pub(crate) fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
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
}

/// Serializes `value` as pretty JSON and writes it atomically to `path`.
///
/// Serialization happens before touching the filesystem so encoding errors leave no
/// partial files or newly created parent directories behind.
pub(crate) fn save_json_atomic<T: Serialize>(value: &T, path: &Path) -> Result<()> {
    let json = serde_json::to_string_pretty(value)?;
    write_atomic(path, json.as_bytes())
}

/// Reads and deserializes a JSON document from `path`.
pub(crate) fn load_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let content = fs::read_to_string(path)?;
    Ok(serde_json::from_str(&content)?)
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

/// Validates that a probability hyperparameter is finite and within `[0.0, 1.0]`.
pub(crate) fn validate_probability(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(SlimError::InvalidConfig(format!(
            "{name} must be between 0 and 1, got {value}"
        )));
    }
    Ok(())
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

/// Emits CSV log rows (if active) and verbose stdout reporting (if enabled) for one generation.
///
/// Lazy closures avoid computing diversity or per-individual node vectors when the configured
/// [`LogLevel`] does not need them.
pub(crate) fn report_generation<FD, FN>(
    cfg: &ReportConfig<'_>,
    report: GenerationReport,
    fits: &[f64],
    compute_diversity: FD,
    collect_nodes: FN,
) -> Result<()>
where
    FD: FnOnce(Option<&[usize]>) -> f64,
    FN: FnOnce() -> Vec<usize>,
{
    if let Some(path) = active_log_path(cfg.log_path, cfg.log_level) {
        let needs_div = matches!(cfg.log_level, LogLevel::Diversity | LogLevel::Full);
        let needs_pop = matches!(cfg.log_level, LogLevel::Population | LogLevel::Full);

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
        log_generation(path, cfg.log_level, cfg.run_info, &entry)?;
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

/// Maps `items` sequentially (reusing a single `S` scratch state) or across `pool`
/// (reusing one `S` scratch state per worker thread via Rayon `map_init`).
pub(crate) fn try_map_maybe_parallel<T, U, S, Init, F>(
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
        Some(tp) => tp.install(|| items.into_par_iter().map_init(init, f).collect()),
        None => {
            let mut state = init();
            items.into_iter().map(|item| f(&mut state, item)).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::build_thread_pool;
    use serde::Deserialize;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "slim_gsgp_common_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct SamplePayload {
        name: String,
        values: Vec<f64>,
    }

    #[test]
    fn save_json_atomic_and_load_json_roundtrip_and_overwrite() {
        let dir = temp_dir("json");
        let path = dir.join("nested").join("model.json");

        let first = SamplePayload {
            name: "v1".into(),
            values: vec![1.0, 2.5],
        };
        save_json_atomic(&first, &path).unwrap();
        assert_eq!(load_json::<SamplePayload>(&path).unwrap(), first);

        let second = SamplePayload {
            name: "v2".into(),
            values: vec![-3.25],
        };
        save_json_atomic(&second, &path).unwrap();
        assert_eq!(load_json::<SamplePayload>(&path).unwrap(), second);

        // No leftover .tmp files in parent directory.
        let entries: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(entries.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_json_atomic_does_not_create_dirs_on_serialization_error() {
        struct FailingSerialize;
        impl Serialize for FailingSerialize {
            fn serialize<S: serde::Serializer>(
                &self,
                _serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                Err(serde::ser::Error::custom("boom"))
            }
        }

        let dir = temp_dir("fail_ser");
        let path = dir.join("should_not_exist").join("model.json");
        assert!(matches!(
            save_json_atomic(&FailingSerialize, &path),
            Err(SlimError::Serialization(_))
        ));
        assert!(!dir.exists());
    }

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
        let pool = build_thread_pool(2).unwrap();
        let seq = try_map_maybe_parallel(items.clone(), None, || 10usize, |s, v| Ok(*s + v)).unwrap();
        let par =
            try_map_maybe_parallel(items.clone(), pool.as_ref(), || 10usize, |s, v| Ok(*s + v))
                .unwrap();
        assert_eq!(seq, par);

        let err_res: Result<Vec<usize>> = try_map_maybe_parallel(items, pool.as_ref(), || (), |_, v| {
            if v == 17 {
                Err(SlimError::InvalidInput("hit 17".into()))
            } else {
                Ok(v)
            }
        });
        assert!(err_res.is_err());
    }
}
