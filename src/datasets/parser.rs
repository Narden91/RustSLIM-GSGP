use crate::types::{Dataset, Matrix, Result, SlimError};
use std::path::Path;

/// Field separator used when parsing delimited numeric datasets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Delimiter {
    /// Comma-separated fields (`,`).
    #[default]
    Comma,
    /// Arbitrary ASCII/Unicode whitespace-separated fields.
    Whitespace,
}

/// Parsing options for delimited numeric tables.
///
/// Defaults to comma-separated input with no header row and no dropped first column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DelimitedOptions {
    /// Column separator used on each row.
    pub delimiter: Delimiter,
    /// Skip the first non-blank line as a header row.
    pub has_header: bool,
    /// Discard column 0 (for example, a date or ID column) before parsing floats.
    pub drop_first_col: bool,
}

/// Parses a delimited numeric table from an in-memory string into a [`Dataset`].
///
/// Blank lines and surrounding CR/LF whitespace are ignored. When `opts.has_header`
/// is set, the first non-blank line is skipped. When `opts.drop_first_col` is set,
/// column 0 of each data row is discarded before parsing numeric values. The final
/// remaining column becomes `y`, and all preceding columns form `x`.
///
/// Fields must be plain numbers. Quoted fields such as `"1.5"` are not unquoted and fail to
/// parse.
///
/// # Errors
///
/// Returns [`SlimError::Parse`] for a non-numeric or non-finite field, a ragged row, or input
/// with no data rows.
pub fn load_delimited_str(content: &str, opts: DelimitedOptions) -> Result<Dataset> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let start_col = usize::from(opts.drop_first_col);
    let mut header_pending = opts.has_header;
    let mut expected_cols: Option<usize> = None;
    let mut fields: Vec<&str> = Vec::new();

    let newline_count = content.as_bytes().iter().filter(|&&b| b == b'\n').count();
    let est_rows = (newline_count + 1)
        .saturating_sub(usize::from(opts.has_header))
        .min(content.len() / 3 + 1);
    let mut x_flat: Vec<f64> = Vec::new();
    let mut y: Vec<f64> = Vec::with_capacity(est_rows);

    for (line_idx, raw_line) in content.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if header_pending {
            header_pending = false;
            continue;
        }

        let line_no = line_idx + 1;
        split_row(trimmed, opts.delimiter, &mut fields);
        let col_count = fields.len().saturating_sub(start_col);
        validate_col_count(col_count, &mut expected_cols, line_no)?;
        if x_flat.capacity() == 0 {
            // Every data row with `col_count` columns occupies at least `2 * col_count - 1` bytes.
            let min_row_bytes = col_count.saturating_mul(2).saturating_sub(1).max(1);
            let reserved_rows = est_rows.min(content.len() / min_row_bytes + 1);
            if let Some(cap) = reserved_rows.checked_mul(col_count - 1) {
                x_flat.reserve(cap);
            }
        }
        parse_row_into(
            &fields[start_col..],
            line_no,
            start_col,
            &mut x_flat,
            &mut y,
        )?;
    }

    let total_cols =
        expected_cols.ok_or_else(|| SlimError::Parse("no data rows found in input".into()))?;
    let n_features = total_cols - 1;
    let x = Matrix::from_row_major(y.len(), n_features, &x_flat)?;
    Dataset::new(x, y)
}

/// Reads and parses a delimited numeric dataset from `path`.
pub fn load_delimited_file(path: &Path, opts: DelimitedOptions) -> Result<Dataset> {
    let content = std::fs::read_to_string(path)?;
    load_delimited_str(&content, opts)
}

/// Reads and parses a comma-separated numeric dataset from `path`.
pub fn load_csv_file(path: &Path, has_header: bool) -> Result<Dataset> {
    load_delimited_file(
        path,
        DelimitedOptions {
            delimiter: Delimiter::Comma,
            has_header,
            drop_first_col: false,
        },
    )
}

fn split_row<'a>(line: &'a str, delimiter: Delimiter, out: &mut Vec<&'a str>) {
    out.clear();
    match delimiter {
        Delimiter::Comma => out.extend(line.split(',').map(str::trim)),
        Delimiter::Whitespace => out.extend(line.split_whitespace()),
    }
}

fn validate_col_count(
    col_count: usize,
    expected_cols: &mut Option<usize>,
    line_no: usize,
) -> Result<()> {
    if let Some(expected) = *expected_cols {
        if col_count != expected {
            return Err(SlimError::Parse(format!(
                "line {line_no}: ragged row, expected {expected} columns, found {col_count}"
            )));
        }
        return Ok(());
    }
    if col_count < 2 {
        return Err(SlimError::Parse(format!(
            "line {line_no}: expected at least 2 numeric columns (features + target), found {col_count}"
        )));
    }
    *expected_cols = Some(col_count);
    Ok(())
}

fn parse_row_into(
    numeric_fields: &[&str],
    line_no: usize,
    start_col: usize,
    x_flat: &mut Vec<f64>,
    y: &mut Vec<f64>,
) -> Result<()> {
    let Some((&target_field, feature_fields)) = numeric_fields.split_last() else {
        return Err(SlimError::Parse(format!(
            "line {line_no}: empty numeric row"
        )));
    };
    for (offset, &field) in feature_fields.iter().enumerate() {
        x_flat.push(parse_finite_f64(field, line_no, start_col + offset + 1)?);
    }
    y.push(parse_finite_f64(
        target_field,
        line_no,
        start_col + feature_fields.len() + 1,
    )?);
    Ok(())
}

fn parse_finite_f64(token: &str, line_no: usize, col_no: usize) -> Result<f64> {
    let val = token.parse::<f64>().map_err(|_| {
        SlimError::Parse(format!(
            "line {line_no}, column {col_no}: invalid float '{token}'"
        ))
    })?;
    if !val.is_finite() {
        return Err(SlimError::Parse(format!(
            "line {line_no}, column {col_no}: non-finite float '{token}'"
        )));
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn parse_csv_with_header_and_crlf_and_blank_lines() {
        let input =
            "\u{feff}\r\n  x0, x1, y  \r\n\r\n1.0, 2.5, 10.0\r\n  -3.5 , 4.0 , 20.5  \r\n\r\n";
        let ds = load_delimited_str(
            input,
            DelimitedOptions {
                delimiter: Delimiter::Comma,
                has_header: true,
                drop_first_col: false,
            },
        )
        .expect("valid CSV should parse");

        assert_eq!(ds.n_samples(), 2);
        assert_eq!(ds.n_features(), 2);
        assert_eq!(ds.x.col(0), &[1.0, -3.5]);
        assert_eq!(ds.x.col(1), &[2.5, 4.0]);
        assert_eq!(ds.y, vec![10.0, 20.5]);
    }

    #[test]
    fn parse_whitespace_without_header() {
        let input = "  1.0\t2.0   3.0  \n4.5 5.5 6.5\n";
        let ds = load_delimited_str(
            input,
            DelimitedOptions {
                delimiter: Delimiter::Whitespace,
                has_header: false,
                drop_first_col: false,
            },
        )
        .expect("valid whitespace table should parse");

        assert_eq!(ds.n_samples(), 2);
        assert_eq!(ds.n_features(), 2);
        assert_eq!(ds.x.get(0, 0), 1.0);
        assert_eq!(ds.x.get(1, 1), 5.5);
        assert_eq!(ds.y, vec![3.0, 6.5]);
    }

    #[test]
    fn parse_drop_first_col_skips_non_numeric_index() {
        let input = "date,feat0,feat1,target\n2011-01-01,1.0,2.0,3.0\n2011-01-02,4.0,5.0,6.0\n";
        let ds = load_delimited_str(
            input,
            DelimitedOptions {
                delimiter: Delimiter::Comma,
                has_header: true,
                drop_first_col: true,
            },
        )
        .expect("valid CSV with index col should parse");

        assert_eq!(ds.n_samples(), 2);
        assert_eq!(ds.n_features(), 2);
        assert_eq!(ds.x.col(0), &[1.0, 4.0]);
        assert_eq!(ds.x.col(1), &[2.0, 5.0]);
        assert_eq!(ds.y, vec![3.0, 6.0]);
    }

    #[test]
    fn parse_rejects_empty_and_header_only_inputs() {
        let opts_no_hdr = DelimitedOptions {
            delimiter: Delimiter::Comma,
            has_header: false,
            drop_first_col: false,
        };
        assert!(matches!(
            load_delimited_str("   \n\r\n  ", opts_no_hdr),
            Err(SlimError::Parse(_))
        ));

        let opts_hdr = DelimitedOptions {
            delimiter: Delimiter::Comma,
            has_header: true,
            drop_first_col: false,
        };
        assert!(matches!(
            load_delimited_str("a,b,c\n\n", opts_hdr),
            Err(SlimError::Parse(_))
        ));
    }

    #[test]
    fn parse_rejects_invalid_and_non_finite_floats_with_location() {
        let opts = DelimitedOptions {
            delimiter: Delimiter::Comma,
            has_header: true,
            drop_first_col: false,
        };
        let err = load_delimited_str("x,y\n1.0,2.0\n3.0,oops\n", opts).unwrap_err();
        match err {
            SlimError::Parse(msg) => {
                assert!(msg.contains("line 3"), "unexpected msg: {msg}");
                assert!(msg.contains("column 2"), "unexpected msg: {msg}");
                assert!(msg.contains("oops"), "unexpected msg: {msg}");
            }
            other => panic!("expected SlimError::Parse, got {other:?}"),
        }

        let err_empty_cell = load_delimited_str("x,y\n,2.0\n", opts).unwrap_err();
        match err_empty_cell {
            SlimError::Parse(msg) => {
                assert!(msg.contains("line 2"), "unexpected msg: {msg}");
                assert!(msg.contains("column 1"), "unexpected msg: {msg}");
            }
            other => panic!("expected SlimError::Parse, got {other:?}"),
        }

        let err_nan = load_delimited_str("x,y\n1.0,NaN\n", opts).unwrap_err();
        assert!(matches!(err_nan, SlimError::Parse(ref m) if m.contains("non-finite")));

        let err_inf = load_delimited_str("x,y\ninf,2.0\n", opts).unwrap_err();
        assert!(matches!(err_inf, SlimError::Parse(ref m) if m.contains("non-finite")));

        let opts_drop = DelimitedOptions {
            delimiter: Delimiter::Comma,
            has_header: false,
            drop_first_col: true,
        };
        let err_col = load_delimited_str("id1,1.0,bad\n", opts_drop).unwrap_err();
        match err_col {
            SlimError::Parse(msg) => {
                assert!(msg.contains("line 1"), "unexpected msg: {msg}");
                assert!(msg.contains("column 3"), "unexpected msg: {msg}");
            }
            other => panic!("expected SlimError::Parse, got {other:?}"),
        }
    }

    #[test]
    fn parse_rejects_ragged_and_too_narrow_rows() {
        let opts = DelimitedOptions {
            delimiter: Delimiter::Comma,
            has_header: false,
            drop_first_col: false,
        };

        let err_short = load_delimited_str("1.0,2.0,3.0\n4.0,5.0\n", opts).unwrap_err();
        match err_short {
            SlimError::Parse(msg) => {
                assert!(msg.contains("line 2"), "unexpected msg: {msg}");
                assert!(msg.contains("expected 3"), "unexpected msg: {msg}");
                assert!(msg.contains("found 2"), "unexpected msg: {msg}");
            }
            other => panic!("expected SlimError::Parse, got {other:?}"),
        }

        let err_long = load_delimited_str("1.0,2.0\n3.0,4.0,5.0\n", opts).unwrap_err();
        assert!(matches!(err_long, SlimError::Parse(ref m) if m.contains("line 2")));

        let err_one_col = load_delimited_str("1.0\n", opts).unwrap_err();
        assert!(matches!(err_one_col, SlimError::Parse(ref m) if m.contains("at least 2")));

        let err_drop_narrow = load_delimited_str(
            "idx,1.0\n",
            DelimitedOptions {
                delimiter: Delimiter::Comma,
                has_header: false,
                drop_first_col: true,
            },
        )
        .unwrap_err();
        assert!(matches!(err_drop_narrow, SlimError::Parse(ref m) if m.contains("at least 2")));
    }

    #[test]
    fn load_csv_and_delimited_file_roundtrip_and_missing_io_error() {
        let mut path: PathBuf = std::env::temp_dir();
        path.push(format!(
            "slim_gsgp_datasets_test_{}.csv",
            std::process::id()
        ));
        std::fs::write(&path, "f0,f1,y\n1.5,2.5,3.5\n4.5,5.5,6.5\n").expect("write temp csv");

        let ds = load_csv_file(&path, true).expect("load_csv_file should succeed");
        let _ = std::fs::remove_file(&path);

        assert_eq!(ds.n_samples(), 2);
        assert_eq!(ds.n_features(), 2);
        assert_eq!(ds.y, vec![3.5, 6.5]);

        let mut ws_path: PathBuf = std::env::temp_dir();
        ws_path.push(format!("slim_gsgp_datasets_ws_{}.txt", std::process::id()));
        std::fs::write(&ws_path, "row0 10.0 20.0 30.0\nrow1 40.0 50.0 60.0\n")
            .expect("write temp ws file");

        let ws_ds = load_delimited_file(
            &ws_path,
            DelimitedOptions {
                delimiter: Delimiter::Whitespace,
                has_header: false,
                drop_first_col: true,
            },
        )
        .expect("load_delimited_file should succeed");
        let _ = std::fs::remove_file(&ws_path);

        assert_eq!(ws_ds.n_samples(), 2);
        assert_eq!(ws_ds.n_features(), 2);
        assert_eq!(ws_ds.x.col(0), &[10.0, 40.0]);
        assert_eq!(ws_ds.y, vec![30.0, 60.0]);

        let missing = Path::new("definitely_nonexistent_slim_gsgp_dataset_file.csv");
        assert!(matches!(
            load_csv_file(missing, true),
            Err(SlimError::Io(_))
        ));
    }
}
