use crate::types::{LogLevel, Result, SlimError};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Run metadata written as the first three columns of every logged CSV row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunInfo {
    pub algo: String,
    pub run_id: String,
    pub dataset_name: String,
}

/// Per-generation metrics passed to [`log_generation`].
#[derive(Debug, Clone, Copy)]
pub struct GenerationLog<'a> {
    pub seed: u64,
    pub generation: usize,
    pub elite_fit: f64,
    pub timing: f64,
    pub pop_nodes: usize,
    pub elite_test_fit: Option<f64>,
    pub elite_nodes: usize,
    pub diversity: Option<f64>,
    pub fit_std: Option<f64>,
    pub all_nodes: Option<&'a [usize]>,
    pub all_fits: Option<&'a [f64]>,
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// Derives the sibling `<stem>_settings.csv` path for a given log CSV path.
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

/// Atomically writes `contents` to `path` via a sibling temporary file and rename.
///
/// Parent directories are created immediately before opening the temporary file.
/// If writing, syncing, or renaming fails, the temporary file is removed before
/// returning the error so no partial target or stale `.tmp` file is left behind.
pub fn write_atomic(path: &Path, contents: &[u8]) -> Result<()> {
    ensure_parent_dir(path)?;

    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut tmp_name = path
        .file_name()
        .filter(|n| !n.is_empty())
        .map(OsString::from)
        .unwrap_or_else(|| OsString::from("atomic"));
    tmp_name.push(format!(".{}.{}.tmp", std::process::id(), seq));

    let tmp_path = match path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) => parent.join(tmp_name),
        None => PathBuf::from(tmp_name),
    };

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)?;

    let write_result = file.write_all(contents).and_then(|()| file.sync_all());
    // Close handle before rename/remove so Windows does not reject open-file renames.
    drop(file);
    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }

    Ok(())
}

fn push_csv_escaped(buf: &mut String, field: &str) {
    if field.contains([',', '"', '\n', '\r']) {
        buf.push('"');
        for ch in field.chars() {
            if ch == '"' {
                buf.push('"');
            }
            buf.push(ch);
        }
        buf.push('"');
    } else {
        buf.push_str(field);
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

fn push_opt_f64(buf: &mut String, value: Option<f64>) {
    match value {
        Some(v) => {
            let _ = write!(buf, "{v}");
        }
        None => buf.push_str("None"),
    }
}

fn push_joined_usize(buf: &mut String, values: Option<&[usize]>) {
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
        for (i, v) in xs.iter().enumerate() {
            if i > 0 {
                buf.push(' ');
            }
            let _ = write!(buf, "{v}");
        }
    }
}

/// Appends one headerless CSV row for a generation matching Python `logger.py` levels 1–4.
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
    push_csv_escaped(&mut line, &run_info.algo);
    line.push(',');
    push_csv_escaped(&mut line, &run_info.run_id);
    line.push(',');
    push_csv_escaped(&mut line, &run_info.dataset_name);
    let _ = write!(
        line,
        ",{},{},{},{},{},",
        entry.seed, entry.generation, entry.elite_fit, entry.timing, entry.pop_nodes
    );
    push_opt_f64(&mut line, entry.elite_test_fit);
    let _ = write!(line, ",{}", entry.elite_nodes);

    match level {
        LogLevel::Diversity => {
            line.push(',');
            push_opt_f64(&mut line, entry.diversity);
            line.push(',');
            push_opt_f64(&mut line, entry.fit_std);
        }
        LogLevel::Population => {
            line.push(',');
            push_joined_usize(&mut line, entry.all_nodes);
            line.push(',');
            push_joined_f64(&mut line, entry.all_fits);
        }
        LogLevel::Full => {
            line.push(',');
            push_opt_f64(&mut line, entry.diversity);
            line.push(',');
            push_opt_f64(&mut line, entry.fit_std);
            line.push(',');
            push_joined_usize(&mut line, entry.all_nodes);
            line.push(',');
            push_joined_f64(&mut line, entry.all_fits);
        }
        LogLevel::Basic | LogLevel::None => {}
    }
    let _ = writeln!(line, ",{}", level.as_u8());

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
pub fn drop_experiment_from_logger(experiment_id: Option<&str>, log_path: &Path) -> Result<()> {
    let content = fs::read_to_string(log_path)?;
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
    if val.is_finite() && val != 0.0 && val.abs() < 1e-4 {
        format!("{val:.4e}")
    } else {
        format!("{val:.6}")
    }
}

/// Formats a verbose progress table row (including the table header at generation 0).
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
    fn write_atomic_creates_replaces_and_cleans_up_temp_files() {
        let dir = temp_dir("atomic");
        let nested = dir.join("nested");
        let path = nested.join("data.csv");

        let count_tmp_files = |folder: &Path| -> usize {
            fs::read_dir(folder)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("tmp"))
                .count()
        };

        // Creates parent directories and new file cleanly with no leftover .tmp files
        write_atomic(&path, b"first version\nline 2\n").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "first version\nline 2\n");
        assert_eq!(count_tmp_files(&nested), 0);

        // Atomically replaces existing file with shorter and longer payloads
        write_atomic(&path, b"short\n").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "short\n");
        assert_eq!(count_tmp_files(&nested), 0);

        write_atomic(&path, b"much longer replacement payload for atomic rename\n").unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "much longer replacement payload for atomic rename\n"
        );
        assert_eq!(count_tmp_files(&nested), 0);

        // Failing rename (target is an existing directory) cleans up sibling .tmp file
        let target_dir = nested.join("existing_dir");
        fs::create_dir_all(&target_dir).unwrap();
        assert!(write_atomic(&target_dir, b"should fail").is_err());
        assert_eq!(count_tmp_files(&nested), 0);

        let _ = fs::remove_dir_all(&dir);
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
}
