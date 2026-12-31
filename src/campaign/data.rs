//! CSV header detection, dataset caching, target preparation, and verified split loading.

use crate::classification::{
    encode_minority_as_one, random_train_test_split, stratified_train_test_split, MinorityEncoding,
    StratifiedSplit,
};
use crate::datasets::{load_delimited_str, DelimitedOptions, Delimiter};
use crate::fs_io::unsafe_filename_reason;
use crate::hash::sha256_hex;
use crate::run_config::{SplitStrategy, TaskKind};
use crate::types::{Dataset, Result, SlimError};
use crate::utils::validate_binary_labels;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Returns whether the first non-empty row looks like a header: either it contains a non-numeric
/// field, or it is a purely integer column-index header (for example `0,1,2,...,625,627` as in
/// `bioavailability.txt`, `ld50.txt`, and `ppb.txt`).
///
/// Strips an optional leading UTF-8 BOM (`\u{feff}`) before inspecting the first line.
///
/// # Errors
///
/// Returns [`SlimError::Io`] if the file cannot be opened or read.
pub fn detect_csv_has_header(path: &Path) -> Result<bool> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut line = String::new();
    let mut first = true;
    while reader.read_line(&mut line)? > 0 {
        let slice = if first {
            first = false;
            line.strip_prefix('\u{feff}').unwrap_or(&line)
        } else {
            line.as_str()
        };
        if let Some(opts) = table_options_for_first_line(path, slice) {
            return Ok(opts.has_header);
        }
        line.clear();
    }
    Ok(DelimitedOptions::default().has_header)
}

/// Detects plain unsigned-integer column-index headers such as `0,1,2,...,N-1` or `1,2,3,...,N`
/// (allowing one skipped ID before the target column, such as `...,625,627` in `ppb.txt`).
fn is_numeric_index_header<'a>(fields: impl IntoIterator<Item = &'a str>) -> bool {
    let Some(ints) = fields
        .into_iter()
        .map(|raw| {
            let s = raw.trim();
            if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
                s.parse::<u64>().ok()
            } else {
                None
            }
        })
        .collect::<Option<Vec<u64>>>()
    else {
        return false;
    };
    if ints.len() < 4 || ints[0] > 1 {
        return false;
    }
    let (start, n_prefix) = (ints[0], ints.len() - 1);
    let prefix_contiguous = ints[..n_prefix]
        .iter()
        .enumerate()
        .all(|(idx, &v)| v == start + idx as u64);
    let step = ints[n_prefix].saturating_sub(ints[n_prefix - 1]);
    prefix_contiguous && (1..=2).contains(&step)
}

fn table_options_for_first_line(path: &Path, slice: &str) -> Option<DelimitedOptions> {
    let trimmed = slice.trim();
    if trimmed.is_empty() {
        return None;
    }
    let non_numeric = |field: &str| !field.trim().parse::<f64>().is_ok_and(f64::is_finite);
    if !trimmed.contains(',') {
        let has_header = trimmed.split_whitespace().any(non_numeric)
            || is_numeric_index_header(trimmed.split_whitespace());
        return Some(DelimitedOptions {
            delimiter: Delimiter::Whitespace,
            has_header,
            drop_first_col: false,
        });
    }
    let has_header =
        trimmed.split(',').any(non_numeric) || is_numeric_index_header(trimmed.split(','));
    Some(DelimitedOptions {
        delimiter: Delimiter::Comma,
        has_header,
        drop_first_col: path.ends_with("bike_sharing_day.txt") && trimmed.starts_with("dteday,"),
    })
}

fn table_options_for_content(path: &Path, content: &str) -> DelimitedOptions {
    content
        .lines()
        .enumerate()
        .find_map(|(i, raw)| {
            let slice = if i == 0 {
                raw.strip_prefix('\u{feff}').unwrap_or(raw)
            } else {
                raw
            };
            table_options_for_first_line(path, slice)
        })
        .unwrap_or_default()
}

/// Loads a comma- or whitespace-delimited table, omitting the bike-sharing example's date index.
///
/// # Errors
///
/// Returns [`SlimError::Io`], [`SlimError::Parse`], [`SlimError::ShapeMismatch`], or
/// [`SlimError::InvalidInput`] if reading or parsing fails.
pub fn load_dataset(path: &Path) -> Result<Dataset> {
    let content = fs::read_to_string(path)?;
    load_delimited_str(&content, table_options_for_content(path, &content))
}

/// In-process dataset cache keyed by CSV path storing parsed raw [`Dataset`] instances.
#[derive(Debug, Default)]
pub struct DatasetCache {
    entries: HashMap<PathBuf, (Arc<Dataset>, String)>,
}

impl DatasetCache {
    /// Creates an empty [`DatasetCache`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of cached dataset files currently loaded.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no datasets are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns a cached raw [`Dataset`] for `path`, reading and parsing it on first access.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`load_dataset`].
    pub fn get_or_load(&mut self, path: &Path) -> Result<Arc<Dataset>> {
        Ok(self.load_with_digest(path)?.0)
    }

    pub(super) fn load_with_digest(&mut self, path: &Path) -> Result<(Arc<Dataset>, String)> {
        if let Some(entry) = self.entries.get(path) {
            return Ok(entry.clone());
        }
        let content = fs::read_to_string(path)?;
        let opts = table_options_for_content(path, &content);
        let loaded = (
            Arc::new(load_delimited_str(&content, opts)?),
            sha256_hex(content.as_bytes()),
        );
        self.entries.insert(path.to_path_buf(), loaded.clone());
        Ok(loaded)
    }

    /// Builds a 1-entry cache snapshot for `path` so worker threads run lock-free after loading.
    pub(super) fn snapshot_for(&mut self, path: &Path) -> Result<Self> {
        let entry = self.load_with_digest(path)?;
        let mut local = Self::new();
        local.entries.insert(path.to_path_buf(), entry);
        Ok(local)
    }
}

fn count_binary_classes(labels: impl Iterator<Item = f64>) -> (usize, usize) {
    labels.fold(
        (0, 0),
        |(n0, n1), v| {
            if v == 1.0 {
                (n0, n1 + 1)
            } else {
                (n0 + 1, n1)
            }
        },
    )
}

pub(super) fn prepare_targets(
    raw_y: &[f64],
    task: TaskKind,
    encode_minority: bool,
) -> Result<(Cow<'_, [f64]>, Option<MinorityEncoding>)> {
    match task {
        TaskKind::Regression => {
            if raw_y.is_empty() {
                return Err(SlimError::InvalidInput(
                    "regression target vector y must be non-empty".into(),
                ));
            }
            if let Some((idx, &v)) = raw_y.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(SlimError::InvalidInput(format!(
                    "regression target vector y contains non-finite value {v} at index {idx}"
                )));
            }
            Ok((Cow::Borrowed(raw_y), None))
        }
        TaskKind::BinaryClassification if encode_minority => {
            let (encoded, meta) = encode_minority_as_one(raw_y)?;
            Ok((Cow::Owned(encoded), Some(meta)))
        }
        TaskKind::BinaryClassification => {
            if raw_y.is_empty() {
                return Err(SlimError::InvalidInput(
                    "binary classification target vector y must be non-empty".into(),
                ));
            }
            validate_binary_labels("y", raw_y, true)?;
            let (n0, n1) = count_binary_classes(raw_y.iter().copied());
            Ok((
                Cow::Borrowed(raw_y),
                Some(MinorityEncoding {
                    original_minority_label: 1,
                    original_majority_label: 0,
                    flipped: false,
                    n_minority: n1,
                    n_majority: n0,
                }),
            ))
        }
    }
}

fn expected_test_count(n: usize, test_fraction: f64) -> usize {
    (((n as f64) * test_fraction)
        .round()
        .clamp(1.0, (n - 1) as f64) as usize)
        .clamp(1, n - 1)
}

fn split_filename(dataset: &str, split_seed: u64, strategy: SplitStrategy) -> String {
    match strategy {
        SplitStrategy::Stratified => format!("{dataset}_seed{split_seed}.json"),
        SplitStrategy::Random => format!("{dataset}_random_seed{split_seed}.json"),
    }
}

fn verify_split_integrity(
    split: &StratifiedSplit,
    dataset: &str,
    split_seed: u64,
    y: &[f64],
    test_fraction: f64,
    strategy: SplitStrategy,
) -> Result<()> {
    if split.dataset != dataset {
        return Err(SlimError::InvalidInput(format!(
            "split file dataset '{}' does not match requested dataset '{dataset}'",
            split.dataset
        )));
    }
    if split.split_seed != split_seed {
        return Err(SlimError::InvalidInput(format!(
            "split file seed {} does not match requested split_seed {split_seed}",
            split.split_seed
        )));
    }
    if split.n_samples != y.len() {
        return Err(SlimError::InvalidInput(format!(
            "split file n_samples ({}) does not match dataset sample count ({})",
            split.n_samples,
            y.len()
        )));
    }
    split.verify_split()?;

    match strategy {
        SplitStrategy::Stratified => {
            validate_binary_labels("y", y, true)?;
            let (total_0, total_1) = count_binary_classes(y.iter().copied());
            if total_0 < 2 || total_1 < 2 {
                return Err(SlimError::InvalidInput(format!(
                    "stratified split requires at least 2 samples per class (got class0={total_0}, class1={total_1})"
                )));
            }
            let (train_0, train_1) =
                count_binary_classes(split.train_indices.iter().map(|&i| y[i]));
            let (test_0, test_1) = count_binary_classes(split.test_indices.iter().map(|&i| y[i]));
            if train_0 == 0 || train_1 == 0 || test_0 == 0 || test_1 == 0 {
                return Err(SlimError::InvalidInput(format!(
                    "cached split must include both classes in train and test \
                     (train: class0={train_0}, class1={train_1}; test: class0={test_0}, class1={test_1})"
                )));
            }
            let (exp_0, exp_1) = (
                expected_test_count(total_0, test_fraction),
                expected_test_count(total_1, test_fraction),
            );
            if test_0 != exp_0 || test_1 != exp_1 {
                return Err(SlimError::InvalidInput(format!(
                    "cached split test class counts (class0={test_0}, class1={test_1}) do not match \
                     requested test_fraction={test_fraction} (expected class0={exp_0}, class1={exp_1})"
                )));
            }
        }
        SplitStrategy::Random => {
            if y.len() < 2 {
                return Err(SlimError::InvalidInput(format!(
                    "random split requires at least 2 samples (got {})",
                    y.len()
                )));
            }
            let expected_test = expected_test_count(y.len(), test_fraction);
            if split.test_indices.len() != expected_test {
                return Err(SlimError::InvalidInput(format!(
                    "cached random split test size ({}) does not match requested test_fraction={test_fraction} (expected {expected_test})",
                    split.test_indices.len()
                )));
            }
        }
    }
    Ok(())
}

/// Loads a cached train/test split JSON from `splits_dir` if present and valid, or generates and
/// atomically saves a new split using `strategy`.
///
/// Filenames are separated by strategy so stratified classification splits and random regression
/// splits never collide:
/// - [`SplitStrategy::Stratified`] -> `splits_dir/{dataset}_seed{split_seed}.json`
/// - [`SplitStrategy::Random`] -> `splits_dir/{dataset}_random_seed{split_seed}.json`
///
/// # Errors
///
/// Returns [`SlimError::InvalidConfig`] if `dataset` contains unsafe path characters,
/// [`SlimError::InvalidInput`] if `test_fraction` is outside `(0.0, 1.0)` or an existing split
/// file mismatches metadata, sample count, `test_fraction`, partition invariants, or hash, or
/// propagates I/O and serialization errors.
pub fn prepare_or_load_split(
    splits_dir: &Path,
    dataset: &str,
    y: &[f64],
    test_fraction: f64,
    split_seed: u64,
    strategy: SplitStrategy,
) -> Result<StratifiedSplit> {
    if let Some(reason) = unsafe_filename_reason(dataset) {
        return Err(SlimError::InvalidConfig(format!(
            "dataset name '{dataset}' is not safe for split filenames: {reason}"
        )));
    }
    if !test_fraction.is_finite() || test_fraction <= 0.0 || test_fraction >= 1.0 {
        return Err(SlimError::InvalidInput(format!(
            "test_fraction must be strictly between 0 and 1, got {test_fraction}"
        )));
    }
    let split_path = splits_dir.join(split_filename(dataset, split_seed, strategy));
    if split_path.exists() {
        let split = StratifiedSplit::load_from_file(&split_path)?;
        verify_split_integrity(&split, dataset, split_seed, y, test_fraction, strategy)?;
        return Ok(split);
    }

    let split = match strategy {
        SplitStrategy::Stratified => {
            stratified_train_test_split(dataset, y, test_fraction, split_seed)?
        }
        SplitStrategy::Random => {
            random_train_test_split(dataset, y.len(), test_fraction, split_seed)?
        }
    };
    split.verify_split()?;
    split.save_to_file(&split_path)?;
    Ok(split)
}

#[cfg(test)]
mod tests {
    use super::super::types::test_temp_dir;
    use super::*;

    #[cfg(feature = "datasets")]
    #[test]
    fn example_tables_match_embedded_benchmarks() {
        use crate::datasets::{load_benchmark, BenchmarkDataset::*};
        for (rel_path, benchmark) in [
            ("data/regression/istanbul.txt", Istanbul),
            (
                "data/regression/resid_build_sale_price.txt",
                ResidBuildSalePrice,
            ),
            ("data/regression/airfoil.txt", Airfoil),
            ("data/regression/bike_sharing_day.txt", BikeSharing),
            ("data/regression/boston.txt", Boston),
            ("data/classification/breast_cancer.txt", BreastCancer),
            ("data/regression/concrete_slump.txt", ConcreteSlump),
            ("data/regression/concrete_strength.txt", ConcreteStrength),
            ("data/regression/diabetes.txt", Diabetes),
            ("data/regression/efficiency_heating.txt", EfficiencyHeating),
            ("data/regression/efficiency_cooling.txt", EfficiencyCooling),
            ("data/regression/forest_fires.txt", ForestFires),
            ("data/regression/parkinson_total_UPDRS.txt", ParkinsonUpdrs),
            ("data/regression/ld50.txt", Ld50),
            ("data/regression/ppb.txt", Ppb),
            ("data/regression/bioavailability.txt", Bioav),
        ] {
            assert_eq!(
                load_dataset(Path::new(rel_path)).unwrap(),
                load_benchmark(benchmark).unwrap(),
                "file loader mismatch for {rel_path}"
            );
        }
    }

    #[test]
    fn csv_header_autodetection_handles_bom_header_and_headerless() {
        let dir = test_temp_dir("csv_header");
        let cases = [
            ("hdr.csv", "\u{feff}x0,x1,y\n1.0,2.0,0\n3.0,4.0,1\n", true),
            ("no_hdr.csv", "\n  1.0, 2.0, 0\n3.0, 4.0, 1\n", false),
            ("bom_no_hdr.csv", "\u{feff}1.0,2.0,0\n3.0,4.0,1\n", false),
            ("num_idx_hdr.csv", "0,1,2,4\n10.5,20.5,30.5,40.5\n", true),
            (
                "float_seq_data.csv",
                "0.0,1.0,2.0,3.0\n4.0,5.0,6.0,7.0\n",
                false,
            ),
        ];
        for (name, content, expected) in cases {
            let path = dir.join(name);
            fs::write(&path, content).unwrap();
            assert_eq!(detect_csv_has_header(&path).unwrap(), expected, "{name}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prepare_or_load_split_supports_stratified_and_random_and_rejects_mismatch() {
        let dir = test_temp_dir("split");
        let y_bin = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let s1 =
            prepare_or_load_split(&dir, "toy", &y_bin, 0.3, 42, SplitStrategy::Stratified).unwrap();
        let s2 =
            prepare_or_load_split(&dir, "toy", &y_bin, 0.3, 42, SplitStrategy::Stratified).unwrap();
        assert_eq!(s1, s2);
        assert!(dir.join("toy_seed42.json").is_file());

        let y_reg: Vec<f64> = (0..10).map(|i| (i as f64) * 1.75 - 3.2).collect();
        let r1 =
            prepare_or_load_split(&dir, "toy", &y_reg, 0.3, 42, SplitStrategy::Random).unwrap();
        let r2 =
            prepare_or_load_split(&dir, "toy", &y_reg, 0.3, 42, SplitStrategy::Random).unwrap();
        assert_eq!(r1, r2);
        assert!(dir.join("toy_random_seed42.json").is_file());
        assert_eq!(r1.test_indices.len(), 3);

        assert!(
            prepare_or_load_split(&dir, "toy", &y_reg, 0.5, 42, SplitStrategy::Random).is_err()
        );
        assert!(prepare_or_load_split(
            &dir,
            "toy",
            &[0.0, 0.0, 1.0, 1.0],
            0.3,
            42,
            SplitStrategy::Stratified
        )
        .is_err());
        assert!(prepare_or_load_split(
            &dir,
            "../escape",
            &y_bin,
            0.3,
            42,
            SplitStrategy::Stratified
        )
        .is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn def_004_header_detection_treats_non_finite_float_names_as_headers() {
        let dir = test_temp_dir("def_004");
        for (name, content, rows, cols, expected_y) in [
            (
                "nan_inf.csv",
                "nan,inf\n1.0,2.0\n3.0,4.0\n",
                2,
                1,
                vec![2.0, 4.0],
            ),
            (
                "neg_inf_ws.txt",
                "-inf infinity\n1.0 2.0\n3.0 4.0\n",
                2,
                1,
                vec![2.0, 4.0],
            ),
            ("mixed.csv", "NaN,-inf,1.0\n0.5,1.5,2.5\n", 1, 2, vec![2.5]),
        ] {
            let path = dir.join(name);
            fs::write(&path, content).unwrap();
            assert!(detect_csv_has_header(&path).unwrap());
            let ds = load_dataset(&path).unwrap();
            assert_eq!(
                (ds.x.n_rows(), ds.x.n_cols(), ds.y),
                (rows, cols, expected_y)
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
