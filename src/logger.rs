use crate::fs_io::{ensure_parent_dir, push_csv_escaped, read_bounded};
use crate::types::{LogLevel, Result, SlimError};
use serde::Serialize;
use std::ffi::OsString;
use std::fmt::{self, Write as _};
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::fs_io::write_atomic;

/// Run metadata written as the first three columns of every logged CSV row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunInfo {
    /// Algorithm identifier (for example, `"StandardGP"`, `"StandardGSGP"`, or `"SLIM+SIG2"`).
    pub algo: String,
    /// Unique identifier for the run, written to column 1 of every CSV row.
    pub run_id: String,
    /// Human-readable dataset label written to column 2 and verbose progress tables.
    pub dataset_name: String,
}

/// Per-generation metrics passed to [`log_generation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenerationLog<'a> {
    /// Random seed configured for the run.
    pub seed: u64,
    /// Zero-based generation index.
    pub generation: usize,
    /// Training fitness of the generation's best individual.
    pub elite_fit: f64,
    /// Elapsed wall-clock time in seconds for this generation.
    pub timing: f64,
    /// Total node count summed across the population.
    pub pop_nodes: usize,
    /// Optional test fitness of the best individual (`None` if not evaluated).
    pub elite_test_fit: Option<f64>,
    /// Node count of the generation's best individual.
    pub elite_nodes: usize,
    /// Optional population diversity metric (recorded at [`LogLevel::Diversity`] and [`LogLevel::Full`]).
    pub diversity: Option<f64>,
    /// Optional population fitness standard deviation (recorded at [`LogLevel::Diversity`] and [`LogLevel::Full`]).
    pub fit_std: Option<f64>,
    /// Optional per-individual node counts (recorded at [`LogLevel::Population`] and [`LogLevel::Full`]).
    pub all_nodes: Option<&'a [usize]>,
    /// Optional per-individual fitness values (recorded at [`LogLevel::Population`] and [`LogLevel::Full`]).
    pub all_fits: Option<&'a [f64]>,
}

/// Canonical settings record shared across GP, GSGP, and SLIM-GSGP logs.
#[derive(Debug, Serialize)]
pub(crate) struct CommonSettingsRecord<'a, E: Serialize> {
    pub(crate) algo: &'static str,
    pub(crate) dataset_name: &'a str,
    pub(crate) pop_size: usize,
    pub(crate) n_iter: usize,
    pub(crate) elitism: bool,
    pub(crate) n_elites: usize,
    pub(crate) init_depth: usize,
    pub(crate) prob_const: f64,
    pub(crate) tree_functions: Vec<&'static str>,
    pub(crate) tree_constants: &'a [f64],
    pub(crate) fitness_function: &'a str,
    pub(crate) minimization: bool,
    pub(crate) initializer: &'static str,
    pub(crate) tournament_size: usize,
    pub(crate) n_jobs: usize,
    pub(crate) seed: u64,
    pub(crate) log_level: u8,
    pub(crate) verbose: bool,
    #[serde(flatten)]
    pub(crate) extra: E,
}

/// Buffered append-only CSV writer reused across all generations of a single run.
pub(crate) struct GenerationLogWriter {
    writer: BufWriter<File>,
    level: LogLevel,
    buf: String,
}

impl GenerationLogWriter {
    /// Opens `path` in append mode when `level != LogLevel::None`, creating parent directories.
    ///
    /// Returns `Ok(None)` without touching the filesystem when `level == LogLevel::None`.
    pub(crate) fn open(path: &Path, level: LogLevel) -> Result<Option<Self>> {
        if level == LogLevel::None {
            return Ok(None);
        }
        ensure_parent_dir(path)?;
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Some(Self {
            writer: BufWriter::new(file),
            level,
            buf: String::with_capacity(256),
        }))
    }

    /// Formats and writes one generation CSV row to the buffered file writer.
    pub(crate) fn write_generation(
        &mut self,
        run: &RunInfo,
        entry: &GenerationLog<'_>,
    ) -> Result<()> {
        self.buf.clear();
        format_generation_line(&mut self.buf, self.level, run, entry);
        self.writer.write_all(self.buf.as_bytes())?;
        Ok(())
    }

    /// Flushes all buffered CSV rows to the underlying file.
    pub(crate) fn flush(&mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }
}

/// Derives the sibling `<stem>_settings.csv` path for a given log CSV path.
#[must_use]
pub fn settings_log_path(log_path: &Path) -> PathBuf {
    let mut file_name = log_path
        .file_stem()
        .filter(|s| !s.is_empty())
        .map(OsString::from)
        .unwrap_or_else(|| OsString::from("run"));
    file_name.push("_settings.csv");
    match log_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) => parent.join(file_name),
        None => PathBuf::from(file_name),
    }
}

fn push_csv_row(buf: &mut String, fields: &[String]) {
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            buf.push(',');
        }
        push_csv_escaped(buf, field);
    }
}

#[inline]
fn normalize_neg_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn push_opt_f64(buf: &mut String, value: Option<f64>) {
    match value {
        Some(v) => {
            let v = normalize_neg_zero(v);
            let _ = write!(buf, "{v}");
        }
        None => buf.push_str("None"),
    }
}

fn push_joined<T: fmt::Display>(buf: &mut String, values: Option<&[T]>) {
    if let Some(xs) = values {
        for (i, v) in xs.iter().enumerate() {
            if i > 0 {
                buf.push(' ');
            }
            let _ = write!(buf, "{v}");
        }
    }
}

fn push_joined_f64(buf: &mut String, values: Option<&[f64]>) {
    if let Some(xs) = values {
        for (i, &v) in xs.iter().enumerate() {
            if i > 0 {
                buf.push(' ');
            }
            let v = normalize_neg_zero(v);
            let _ = write!(buf, "{v}");
        }
    }
}

fn format_generation_line(
    line: &mut String,
    level: LogLevel,
    run_info: &RunInfo,
    entry: &GenerationLog<'_>,
) {
    push_csv_escaped(line, &run_info.algo);
    line.push(',');
    push_csv_escaped(line, &run_info.run_id);
    line.push(',');
    push_csv_escaped(line, &run_info.dataset_name);
    let elite_fit = normalize_neg_zero(entry.elite_fit);
    let timing = normalize_neg_zero(entry.timing);
    let _ = write!(
        line,
        ",{},{},{},{},{},",
        entry.seed, entry.generation, elite_fit, timing, entry.pop_nodes
    );
    push_opt_f64(line, entry.elite_test_fit);
    let _ = write!(line, ",{}", entry.elite_nodes);

    match level {
        LogLevel::Diversity => {
            line.push(',');
            push_opt_f64(line, entry.diversity);
            line.push(',');
            push_opt_f64(line, entry.fit_std);
        }
        LogLevel::Population => {
            line.push(',');
            push_joined(line, entry.all_nodes);
            line.push(',');
            push_joined_f64(line, entry.all_fits);
        }
        LogLevel::Full => {
            line.push(',');
            push_opt_f64(line, entry.diversity);
            line.push(',');
            push_opt_f64(line, entry.fit_std);
            line.push(',');
            push_joined(line, entry.all_nodes);
            line.push(',');
            push_joined_f64(line, entry.all_fits);
        }
        LogLevel::Basic | LogLevel::None => {}
    }
    let _ = writeln!(line, ",{}", level.as_u8());
}

/// Appends one headerless CSV row per generation for log levels 1–4.
///
/// `LogLevel::None` is a no-op and does not create directories or files.
pub fn log_generation(
    path: &Path,
    level: LogLevel,
    run_info: &RunInfo,
    entry: &GenerationLog<'_>,
) -> Result<()> {
    if level == LogLevel::None {
        return Ok(());
    }

    let mut line = String::with_capacity(128);
    format_generation_line(&mut line, level, run_info, entry);

    ensure_parent_dir(path)?;
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(line.as_bytes())?;
    Ok(())
}

/// Appends a CSV-escaped `[run_id, settings_json]` row to `path`.
pub fn log_settings(path: &Path, run_id: &str, settings_json: &str) -> Result<()> {
    let mut line = String::with_capacity(run_id.len() + settings_json.len() + 8);
    push_csv_escaped(&mut line, run_id);
    line.push(',');
    push_csv_escaped(&mut line, settings_json);
    line.push('\n');

    ensure_parent_dir(path)?;
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(line.as_bytes())?;
    Ok(())
}

/// Parses RFC 4180 CSV content into rows of unescaped fields, skipping trailing empty lines.
fn parse_csv_rows(content: &str) -> Result<Vec<Vec<String>>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = content.chars().peekable();

    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(c);
            }
        } else {
            match c {
                '"' if field.is_empty() => in_quotes = true,
                ',' => {
                    row.push(std::mem::take(&mut field));
                }
                '\r' | '\n' => {
                    if c == '\r' && chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    row.push(std::mem::take(&mut field));
                    if row.len() == 1 && row[0].is_empty() {
                        row.clear();
                    } else {
                        rows.push(std::mem::take(&mut row));
                    }
                }
                _ => field.push(c),
            }
        }
    }

    if in_quotes {
        return Err(SlimError::Parse(
            "unterminated quoted field in CSV log".into(),
        ));
    }

    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }

    Ok(rows)
}

/// Removes all rows belonging to an experiment (matched against column 1, `run_id`)
/// from a headerless logger CSV file.
///
/// When `experiment_id` is `None`, removes all rows sharing the last row's `run_id`.
/// Files larger than 256 MiB are rejected with [`SlimError::InvalidInput`].
///
/// The file is read, filtered, and atomically replaced. Do not call this while a run is
/// still logging to `log_path`: rows appended after the read are lost.
pub fn drop_experiment_from_logger(experiment_id: Option<&str>, log_path: &Path) -> Result<()> {
    let raw = read_bounded(log_path, "log file")?;
    let content =
        String::from_utf8(raw).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;

    let rows = parse_csv_rows(&content)?;
    if rows.is_empty() {
        return Ok(());
    }

    let target_id: String = match experiment_id {
        Some(id) => id.to_string(),
        None => {
            let Some(last) = rows.last() else {
                return Ok(());
            };
            if last.len() < 2 {
                return Err(SlimError::Parse(
                    "last CSV row has fewer than 2 columns; cannot read run_id".into(),
                ));
            }
            last[1].clone()
        }
    };

    let mut out = String::with_capacity(content.len());
    for row in rows {
        if row.get(1).map(String::as_str) != Some(target_id.as_str()) {
            push_csv_row(&mut out, &row);
            out.push('\n');
        }
    }

    write_atomic(log_path, out.as_bytes())?;
    Ok(())
}

fn format_report_float(val: f64) -> String {
    let val = normalize_neg_zero(val);
    if val.is_finite() && val != 0.0 && val.abs() < 1e-4 {
        format!("{val:.4e}")
    } else {
        format!("{val:.6}")
    }
}

/// Formats a verbose progress table row (including the table header at generation 0).
#[must_use]
pub fn format_verbose_report(
    dataset: &str,
    generation: usize,
    train_fit: f64,
    test_fit: Option<f64>,
    timing: f64,
    nodes: usize,
) -> String {
    let train_str = format_report_float(train_fit);
    let test_str = match test_fit {
        Some(v) => format_report_float(v),
        None => "None".to_string(),
    };
    let timing = normalize_neg_zero(timing);
    let timing_str = format!("{timing:.6}");

    let row = format!(
        "| {dataset:^23} | {generation:^12} | {train_str:^21} | {test_str:^24} | {timing_str:^22} | {nodes:^16} |\n"
    );

    if generation == 0 {
        let sep = "-".repeat(137);
        let header = "|         Dataset         |  Generation  |     Train Fitness     |       Test Fitness       |         Timing         |      Nodes       |";
        format!("Verbose Reporter\n{sep}\n{header}\n{sep}\n{row}")
    } else {
        row
    }
}

/// Prints a formatted progress table row to stdout (printing the header at generation 0).
pub fn verbose_reporter(
    dataset: &str,
    generation: usize,
    train_fit: f64,
    test_fit: Option<f64>,
    timing: f64,
    nodes: usize,
) {
    print!(
        "{}",
        format_verbose_report(dataset, generation, train_fit, test_fit, timing, nodes)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "slim_gsgp_logger_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn sample_run_info(run_id: &str) -> RunInfo {
        RunInfo {
            algo: "SLIM+SIG2".to_string(),
            run_id: run_id.to_string(),
            dataset_name: "airfoil".to_string(),
        }
    }

    fn sample_entry<'a>(nodes: &'a [usize], fits: &'a [f64]) -> GenerationLog<'a> {
        GenerationLog {
            seed: 74,
            generation: 0,
            elite_fit: 1.25,
            timing: 0.015,
            pop_nodes: 320,
            elite_test_fit: Some(1.5),
            elite_nodes: 7,
            diversity: Some(0.42),
            fit_std: Some(0.11),
            all_nodes: Some(nodes),
            all_fits: Some(fits),
        }
    }

    #[test]
    fn log_level_none_is_noop() {
        let dir = temp_dir("noop");
        let path = dir.join("nested").join("run.csv");
        let info = sample_run_info("run-0");
        let nodes = [3, 5];
        let fits = [1.0, 2.0];
        let entry = sample_entry(&nodes, &fits);

        log_generation(&path, LogLevel::None, &info, &entry).unwrap();
        assert!(GenerationLogWriter::open(&path, LogLevel::None)
            .unwrap()
            .is_none());
        assert!(!path.exists());
        assert!(!dir.exists());
    }

    #[test]
    fn log_generation_writes_expected_columns_for_levels_1_to_4() {
        let dir = temp_dir("levels");
        let info = sample_run_info("run-1");
        let nodes = [3, 5, 7];
        let fits = [1.25, 2.5, 3.75];

        // Level 1 with None test fitness
        let p1 = dir.join("nested").join("l1.csv");
        let mut e1 = sample_entry(&nodes, &fits);
        e1.elite_test_fit = None;
        log_generation(&p1, LogLevel::Basic, &info, &e1).unwrap();
        let rows1 = parse_csv_rows(&fs::read_to_string(&p1).unwrap()).unwrap();
        assert_eq!(rows1.len(), 1);
        assert_eq!(rows1[0].len(), 11);
        assert_eq!(rows1[0][8], "None");
        assert_eq!(rows1[0][10], "1");

        // Level 2
        let p2 = dir.join("l2.csv");
        let e2 = sample_entry(&nodes, &fits);
        log_generation(&p2, LogLevel::Diversity, &info, &e2).unwrap();
        let rows2 = parse_csv_rows(&fs::read_to_string(&p2).unwrap()).unwrap();
        assert_eq!(rows2[0].len(), 13);
        assert_eq!(rows2[0][10], "0.42");
        assert_eq!(rows2[0][11], "0.11");
        assert_eq!(rows2[0][12], "2");

        // Level 3
        let p3 = dir.join("l3.csv");
        log_generation(&p3, LogLevel::Population, &info, &e2).unwrap();
        let rows3 = parse_csv_rows(&fs::read_to_string(&p3).unwrap()).unwrap();
        assert_eq!(rows3[0].len(), 13);
        assert_eq!(rows3[0][10], "3 5 7");
        assert_eq!(rows3[0][11], "1.25 2.5 3.75");
        assert_eq!(rows3[0][12], "3");

        // Level 4
        let p4 = dir.join("l4.csv");
        log_generation(&p4, LogLevel::Full, &info, &e2).unwrap();
        let rows4 = parse_csv_rows(&fs::read_to_string(&p4).unwrap()).unwrap();
        assert_eq!(rows4[0].len(), 15);
        assert_eq!(rows4[0][10], "0.42");
        assert_eq!(rows4[0][11], "0.11");
        assert_eq!(rows4[0][12], "3 5 7");
        assert_eq!(rows4[0][13], "1.25 2.5 3.75");
        assert_eq!(rows4[0][14], "4");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn generation_log_writer_matches_log_generation_byte_for_byte() {
        let dir = temp_dir("writer_parity");
        let info = sample_run_info("run-writer");
        let nodes = [3, 5, 7];
        let fits = [1.25, 2.5, 3.75];
        let entry0 = sample_entry(&nodes, &fits);
        let mut entry1 = entry0;
        entry1.generation = 1;
        entry1.elite_fit = 0.75;
        assert_ne!(entry0, entry1);

        for level in [
            LogLevel::Basic,
            LogLevel::Diversity,
            LogLevel::Population,
            LogLevel::Full,
        ] {
            let p_direct = dir.join(format!("direct_{}.csv", level.as_u8()));
            let p_writer = dir.join(format!("writer_{}.csv", level.as_u8()));

            log_generation(&p_direct, level, &info, &entry0).unwrap();
            log_generation(&p_direct, level, &info, &entry1).unwrap();

            let mut writer = GenerationLogWriter::open(&p_writer, level)
                .unwrap()
                .expect("expected active writer");
            writer.write_generation(&info, &entry0).unwrap();
            writer.write_generation(&info, &entry1).unwrap();
            writer.flush().unwrap();

            assert_eq!(
                fs::read_to_string(&p_writer).unwrap(),
                fs::read_to_string(&p_direct).unwrap()
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn common_settings_record_flattens_extra_fields() {
        #[derive(Debug, Serialize)]
        struct Extra {
            p_xo: f64,
            test_elite: bool,
        }

        let consts = [2.0, -1.0];
        let rec = CommonSettingsRecord {
            algo: "StandardGP",
            dataset_name: "airfoil",
            pop_size: 20,
            n_iter: 10,
            elitism: true,
            n_elites: 1,
            init_depth: 4,
            prob_const: 0.2,
            tree_functions: vec!["add", "multiply"],
            tree_constants: &consts,
            fitness_function: "rmse",
            minimization: true,
            initializer: "rhh",
            tournament_size: 2,
            n_jobs: 1,
            seed: 42,
            log_level: 1,
            verbose: false,
            extra: Extra {
                p_xo: 0.8,
                test_elite: true,
            },
        };
        let value: serde_json::Value = serde_json::to_value(&rec).unwrap();
        assert_eq!(value["algo"], "StandardGP");
        assert_eq!(value["p_xo"], 0.8);
        assert_eq!(value["test_elite"], true);
        assert_eq!(value["log_level"], 1);
    }

    #[test]
    fn log_settings_escapes_json_and_roundtrips() {
        let dir = temp_dir("settings");
        let path = dir.join("sub").join("settings.csv");
        let json = r#"{"algo":"SLIM+SIG2","pop_size":100,"note":"a,b"}"#;

        log_settings(&path, "id-1", json).unwrap();
        let rows = parse_csv_rows(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0], vec!["id-1".to_string(), json.to_string()]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn drop_experiment_removes_named_and_last_experiment() {
        let dir = temp_dir("drop");
        let path = dir.join("log.csv");
        let nodes = [3];
        let fits = [1.0];
        let entry = sample_entry(&nodes, &fits);

        let r1 = sample_run_info("run-a");
        let r2 = sample_run_info("run-b");
        let r3 = sample_run_info("run-c");

        log_generation(&path, LogLevel::Basic, &r1, &entry).unwrap();
        log_generation(&path, LogLevel::Basic, &r2, &entry).unwrap();
        log_generation(&path, LogLevel::Basic, &r2, &entry).unwrap();
        log_generation(&path, LogLevel::Basic, &r3, &entry).unwrap();

        // Drop specific middle experiment
        drop_experiment_from_logger(Some("run-b"), &path).unwrap();
        let rows = parse_csv_rows(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0][1], "run-a");
        assert_eq!(rows[1][1], "run-c");

        // Drop last experiment (None)
        drop_experiment_from_logger(None, &path).unwrap();
        let rows = parse_csv_rows(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0][1], "run-a");

        // Drop remaining row, then call on empty file safely
        drop_experiment_from_logger(None, &path).unwrap();
        drop_experiment_from_logger(None, &path).unwrap();
        assert!(fs::read_to_string(&path).unwrap().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ensure_parent_dir_handles_bare_filename_and_quoted_csv_drop() {
        assert!(ensure_parent_dir(Path::new("bare_filename.csv")).is_ok());

        let dir = temp_dir("quoted");
        let path = dir.join("quoted.csv");
        let nodes = [3];
        let fits = [1.0];
        let entry = sample_entry(&nodes, &fits);

        let r1 = RunInfo {
            algo: "Standard,GP".to_string(),
            run_id: "id-keep".to_string(),
            dataset_name: "data \"A\", 1".to_string(),
        };
        let r2 = RunInfo {
            algo: "Standard,GP".to_string(),
            run_id: "id-drop".to_string(),
            dataset_name: "data \"B\", 2".to_string(),
        };

        log_generation(&path, LogLevel::Basic, &r1, &entry).unwrap();
        log_generation(&path, LogLevel::Basic, &r2, &entry).unwrap();
        drop_experiment_from_logger(None, &path).unwrap();

        let rows = parse_csv_rows(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0][0], "Standard,GP");
        assert_eq!(rows[0][1], "id-keep");
        assert_eq!(rows[0][2], "data \"A\", 1");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_verbose_report_prints_header_only_at_gen_zero() {
        let g0 = format_verbose_report("airfoil", 0, 1.234567, Some(2.345678), 0.0123, 15);
        assert!(g0.contains("Verbose Reporter"));
        assert!(g0.contains("Train Fitness"));
        assert!(g0.contains("airfoil"));
        assert!(g0.contains("1.234567"));
        assert!(g0.contains("2.345678"));

        let g1 = format_verbose_report("airfoil", 1, 1.0e-6, None, 0.005, 11);
        assert!(!g1.contains("Verbose Reporter"));
        assert!(g1.contains("None"));
        assert!(g1.contains("1.0000e-6"));
    }

    #[test]
    fn settings_log_path_derives_sibling_settings_csv() {
        assert_eq!(
            settings_log_path(Path::new("logs/gp.csv")),
            PathBuf::from("logs").join("gp_settings.csv")
        );
        assert_eq!(
            settings_log_path(Path::new("gp.csv")),
            PathBuf::from("gp_settings.csv")
        );
        assert_eq!(
            settings_log_path(Path::new("logs/run.v1.csv")),
            PathBuf::from("logs").join("run.v1_settings.csv")
        );
    }

    #[test]
    fn drop_experiment_leaves_no_tmp_files_and_preserves_file_on_parse_error() {
        let dir = temp_dir("drop_atomic");
        let path = dir.join("log.csv");
        let nodes = [3];
        let fits = [1.0];
        let entry = sample_entry(&nodes, &fits);

        log_generation(&path, LogLevel::Basic, &sample_run_info("run-1"), &entry).unwrap();
        log_generation(&path, LogLevel::Basic, &sample_run_info("run-2"), &entry).unwrap();
        drop_experiment_from_logger(Some("run-1"), &path).unwrap();

        let leftover_tmp = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("tmp"))
            .count();
        assert_eq!(leftover_tmp, 0);

        // Malformed CSV must fail before replacing the file
        let bad_path = dir.join("malformed.csv");
        let bad_content = "algo,\"unterminated\n";
        write_atomic(&bad_path, bad_content.as_bytes()).unwrap();
        assert!(drop_experiment_from_logger(None, &bad_path).is_err());
        assert_eq!(fs::read_to_string(&bad_path).unwrap(), bad_content);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn log_generation_and_writer_normalize_negative_zero() {
        let dir = temp_dir("neg_zero");
        let info = sample_run_info("run-neg0");
        let nodes = [3, 5];
        let fits = [-0.0, 1.5, -0.0];
        let entry = GenerationLog {
            seed: 7,
            generation: 0,
            elite_fit: -0.0,
            timing: -0.0,
            pop_nodes: 8,
            elite_test_fit: Some(-0.0),
            elite_nodes: 3,
            diversity: Some(-0.0),
            fit_std: Some(-0.0),
            all_nodes: Some(&nodes),
            all_fits: Some(&fits),
        };

        for level in [
            LogLevel::Basic,
            LogLevel::Diversity,
            LogLevel::Population,
            LogLevel::Full,
        ] {
            let p_direct = dir.join(format!("direct_{}.csv", level.as_u8()));
            let p_writer = dir.join(format!("writer_{}.csv", level.as_u8()));

            log_generation(&p_direct, level, &info, &entry).unwrap();

            let mut writer = GenerationLogWriter::open(&p_writer, level)
                .unwrap()
                .expect("expected active writer");
            writer.write_generation(&info, &entry).unwrap();
            writer.flush().unwrap();

            let direct_csv = fs::read_to_string(&p_direct).unwrap();
            let writer_csv = fs::read_to_string(&p_writer).unwrap();
            assert_eq!(direct_csv, writer_csv);
            assert!(
                !direct_csv.contains("-0"),
                "unexpected -0 in level {} CSV: {direct_csv}",
                level.as_u8()
            );

            let rows = parse_csv_rows(&direct_csv).unwrap();
            assert_eq!(rows[0][5], "0");
            assert_eq!(rows[0][6], "0");
            assert_eq!(rows[0][8], "0");
            match level {
                LogLevel::Diversity => {
                    assert_eq!(rows[0][10], "0");
                    assert_eq!(rows[0][11], "0");
                }
                LogLevel::Population => {
                    assert_eq!(rows[0][11], "0 1.5 0");
                }
                LogLevel::Full => {
                    assert_eq!(rows[0][10], "0");
                    assert_eq!(rows[0][11], "0");
                    assert_eq!(rows[0][13], "0 1.5 0");
                }
                LogLevel::Basic | LogLevel::None => {}
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_report_float_and_verbose_report_normalize_negative_zero() {
        assert_eq!(format_report_float(-0.0), "0.000000");
        assert_eq!(format_report_float(0.0), "0.000000");

        let report = format_verbose_report("airfoil", 1, -0.0, Some(-0.0), -0.0, 7);
        assert!(
            !report.contains("-0.000000"),
            "unexpected -0.000000 in report: {report}"
        );
        assert_eq!(report.matches("0.000000").count(), 3);
    }
}
