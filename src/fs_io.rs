//! Shared atomic filesystem and bounded JSON serialization helpers.

use crate::types::{Result, SlimError};
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum JSON/log file size (256 MiB) permitted when loading files into memory.
const MAX_JSON_FILE_BYTES: u64 = 256 * 1024 * 1024;

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Creates parent directories for `path` when `path` has a non-empty parent.
pub(crate) fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// Atomically writes `contents` to `path` via a sibling temporary file and rename.
///
/// Parent directories are created immediately before opening the temporary file.
/// If writing, syncing, or renaming fails, the temporary file is removed before
/// returning the error so no partial target or stale `.tmp` file is left behind.
pub(crate) fn write_atomic(path: &Path, contents: &[u8]) -> Result<()> {
    write_atomic_with(path, |file| Ok(file.write_all(contents)?))
}

pub(crate) fn write_atomic_with(
    path: &Path,
    write: impl FnOnce(&mut File) -> Result<()>,
) -> Result<()> {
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

    let write_result = write(&mut file).and_then(|()| Ok(file.sync_all()?));
    // Close handle before rename/remove so Windows does not reject open-file renames.
    drop(file);
    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }

    Ok(())
}

/// Serializes `value` as pretty JSON and writes it atomically to `path`.
///
/// Serialization completes before touching the filesystem so encoding errors leave no
/// partial files or newly created parent directories behind.
pub(crate) fn save_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    write_atomic(path, &bytes)
}

/// Reads up to [`MAX_JSON_FILE_BYTES`] bytes from `path`, returning [`SlimError::InvalidInput`]
/// with `label` in the error message if the file exceeds the limit.
pub(crate) fn read_bounded(path: &Path, label: &str) -> Result<Vec<u8>> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    if len > MAX_JSON_FILE_BYTES {
        return Err(SlimError::InvalidInput(format!(
            "{label} '{}' exceeds maximum allowed size of {MAX_JSON_FILE_BYTES} bytes ({len} bytes)",
            path.display()
        )));
    }
    let mut bytes = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    file.take(MAX_JSON_FILE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_JSON_FILE_BYTES {
        return Err(SlimError::InvalidInput(format!(
            "{label} '{}' exceeds maximum allowed size of {MAX_JSON_FILE_BYTES} bytes",
            path.display()
        )));
    }
    Ok(bytes)
}

/// Reads and deserializes a JSON document from `path`, enforcing [`MAX_JSON_FILE_BYTES`]
/// and stripping an optional leading UTF-8 BOM (`0xEF 0xBB 0xBF`).
pub(crate) fn load_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = read_bounded(path, "JSON file")?;
    let payload = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes);
    Ok(serde_json::from_slice(payload)?)
}

/// Returns why `name` cannot be used as a single file-name component, or `None` if it is safe.
///
/// Rejects names that are empty, padded with whitespace, path traversal (`..`), path or
/// wildcard characters, control characters, a trailing `.` (Windows strips it), and the
/// Windows reserved device names (`con`, `nul`, `com1`, ...) with or without an extension.
pub(crate) fn unsafe_filename_reason(name: &str) -> Option<String> {
    if name.is_empty() || name.trim() != name {
        return Some("must be non-empty without leading or trailing whitespace".into());
    }
    if name == "." || name.contains("..") {
        return Some("cannot contain path traversal segments".into());
    }
    if name
        .chars()
        .any(|c| matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control())
    {
        return Some("contains path, wildcard or control characters".into());
    }
    if name.ends_with('.') {
        return Some("cannot end with '.'".into());
    }
    let stem = name.split('.').next().unwrap_or(name).to_ascii_lowercase();
    let reserved = matches!(stem.as_str(), "con" | "prn" | "aux" | "nul")
        || (stem.len() == 4
            && (stem.starts_with("com") || stem.starts_with("lpt"))
            && stem.as_bytes()[3].is_ascii_digit());
    if reserved {
        return Some(format!("'{stem}' is a reserved device name on Windows"));
    }
    None
}

/// Appends `field` to `buf`, quoting it per RFC 4180 when it holds a comma, quote or line break.
pub(crate) fn push_csv_escaped(buf: &mut String, field: &str) {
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

/// Lossless JSON serde adapter for `Option<f64>` preserving `NaN` and `±Infinity`.
pub(crate) mod opt_f64_serde {
    use serde::de::{self, Unexpected, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;

    /// Serializes `None` as `null`, finite values as JSON numbers, and non-finite values
    /// as `"NaN"`, `"Infinity"`, or `"-Infinity"`.
    pub(crate) fn serialize<S>(
        value: &Option<f64>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match *value {
            None => serializer.serialize_none(),
            Some(v) if v.is_finite() => serializer.serialize_f64(v),
            Some(v) if v.is_nan() => serializer.serialize_str("NaN"),
            Some(v) if v.is_sign_positive() => serializer.serialize_str("Infinity"),
            Some(_) => serializer.serialize_str("-Infinity"),
        }
    }

    /// Deserializes `null`, any JSON number, or `"NaN"` / `"Infinity"` / `"-Infinity"`.
    pub(crate) fn deserialize<'de, D>(deserializer: D) -> std::result::Result<Option<f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OptF64Visitor;

        impl<'de> Visitor<'de> for OptF64Visitor {
            type Value = Option<f64>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("null, a JSON number, or one of \"NaN\", \"Infinity\", \"-Infinity\"")
            }

            fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_some<D2>(self, deserializer: D2) -> std::result::Result<Self::Value, D2::Error>
            where
                D2: Deserializer<'de>,
            {
                deserializer.deserialize_any(self)
            }

            fn visit_f64<E>(self, v: f64) -> std::result::Result<Self::Value, E> {
                Ok(Some(v))
            }

            fn visit_i64<E>(self, v: i64) -> std::result::Result<Self::Value, E> {
                Ok(Some(v as f64))
            }

            fn visit_u64<E>(self, v: u64) -> std::result::Result<Self::Value, E> {
                Ok(Some(v as f64))
            }

            fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                match v {
                    "NaN" => Ok(Some(f64::NAN)),
                    "Infinity" => Ok(Some(f64::INFINITY)),
                    "-Infinity" => Ok(Some(f64::NEG_INFINITY)),
                    _ => Err(E::invalid_value(Unexpected::Str(v), &self)),
                }
            }
        }

        deserializer.deserialize_any(OptF64Visitor)
    }
}

/// Lossless JSON serde adapter for `f64` preserving `NaN` and `±Infinity`.
///
/// Writes the same format as [`opt_f64_serde`]. Reads `null`, which older files contain for
/// non-finite values, back as `NaN`.
pub(crate) mod f64_serde {
    use serde::{Deserializer, Serializer};

    pub(crate) fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        super::opt_f64_serde::serialize(&Some(*value), serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        Ok(super::opt_f64_serde::deserialize(deserializer)?.unwrap_or(f64::NAN))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "slim_gsgp_fs_io_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[derive(Debug, Serialize, Deserialize)]
    struct OptF64Holder {
        #[serde(with = "opt_f64_serde")]
        val: Option<f64>,
    }

    #[test]
    fn opt_f64_serde_roundtrips_all_variants_and_rejects_invalid() {
        let none_json = serde_json::to_string(&OptF64Holder { val: None }).unwrap();
        assert_eq!(none_json, r#"{"val":null}"#);
        let loaded: OptF64Holder = serde_json::from_str(&none_json).unwrap();
        assert_eq!(loaded.val, None);

        let finite_json = serde_json::to_string(&OptF64Holder { val: Some(-3.25) }).unwrap();
        assert_eq!(finite_json, r#"{"val":-3.25}"#);
        let loaded: OptF64Holder = serde_json::from_str(&finite_json).unwrap();
        assert_eq!(loaded.val, Some(-3.25));

        // Signed and unsigned JSON integer tokens must deserialize to Some(f64).
        let int_pos: OptF64Holder = serde_json::from_str(r#"{"val":42}"#).unwrap();
        assert_eq!(int_pos.val, Some(42.0));
        let int_neg: OptF64Holder = serde_json::from_str(r#"{"val":-7}"#).unwrap();
        assert_eq!(int_neg.val, Some(-7.0));

        let nan_json = serde_json::to_string(&OptF64Holder {
            val: Some(f64::NAN),
        })
        .unwrap();
        assert_eq!(nan_json, r#"{"val":"NaN"}"#);
        let loaded: OptF64Holder = serde_json::from_str(&nan_json).unwrap();
        assert!(loaded.val.unwrap().is_nan());

        let pos_inf_json = serde_json::to_string(&OptF64Holder {
            val: Some(f64::INFINITY),
        })
        .unwrap();
        assert_eq!(pos_inf_json, r#"{"val":"Infinity"}"#);
        let loaded: OptF64Holder = serde_json::from_str(&pos_inf_json).unwrap();
        assert_eq!(loaded.val, Some(f64::INFINITY));

        let neg_inf_json = serde_json::to_string(&OptF64Holder {
            val: Some(f64::NEG_INFINITY),
        })
        .unwrap();
        assert_eq!(neg_inf_json, r#"{"val":"-Infinity"}"#);
        let loaded: OptF64Holder = serde_json::from_str(&neg_inf_json).unwrap();
        assert_eq!(loaded.val, Some(f64::NEG_INFINITY));

        // Invalid strings and non-numeric types must fail cleanly.
        assert!(serde_json::from_str::<OptF64Holder>(r#"{"val":"inf"}"#).is_err());
        assert!(serde_json::from_str::<OptF64Holder>(r#"{"val":"not_a_number"}"#).is_err());
        assert!(serde_json::from_str::<OptF64Holder>(r#"{"val":true}"#).is_err());
        assert!(serde_json::from_str::<OptF64Holder>(r#"{"val":[]}"#).is_err());
    }

    #[test]
    fn write_atomic_and_json_helpers_roundtrip_and_cleanup() {
        let dir = temp_dir("atomic");
        let nested = dir.join("nested");
        let path = nested.join("payload.json");

        let count_tmp_files = |folder: &Path| -> usize {
            fs::read_dir(folder)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("tmp"))
                .count()
        };

        write_atomic(&path, b"initial").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "initial");
        assert_eq!(count_tmp_files(&nested), 0);

        let payload = OptF64Holder {
            val: Some(f64::INFINITY),
        };
        save_json_atomic(&path, &payload).unwrap();
        let loaded: OptF64Holder = load_json(&path).unwrap();
        assert_eq!(loaded.val, Some(f64::INFINITY));
        assert_eq!(count_tmp_files(&nested), 0);

        // Serialization error must not create parent directories.
        struct FailingSerialize;
        impl Serialize for FailingSerialize {
            fn serialize<S: serde::Serializer>(
                &self,
                _serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                Err(serde::ser::Error::custom("boom"))
            }
        }
        let uncreated = dir.join("never_created").join("bad.json");
        assert!(matches!(
            save_json_atomic(&uncreated, &FailingSerialize),
            Err(SlimError::Serialization(_))
        ));
        assert!(!dir.join("never_created").exists());

        // Rename onto an existing directory must fail and remove sibling .tmp file.
        let target_dir = nested.join("existing_dir");
        fs::create_dir_all(&target_dir).unwrap();
        assert!(write_atomic(&target_dir, b"fail").is_err());
        assert_eq!(count_tmp_files(&nested), 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
