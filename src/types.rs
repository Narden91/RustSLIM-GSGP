use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::Arc;

/// Lower bound applied when clamping evaluated tree and individual semantics.
pub const CLAMP_MIN: f64 = -1e12;

/// Upper bound applied when clamping evaluated tree and individual semantics.
pub const CLAMP_MAX: f64 = 1e12;

/// Library result alias.
pub type Result<T> = std::result::Result<T, SlimError>;

/// Errors returned by configuration validation, data loading, evolution, or I/O.
#[derive(Debug, Clone, PartialEq)]
pub enum SlimError {
    InvalidInput(String),
    ShapeMismatch { expected: String, actual: String },
    InvalidConfig(String),
    PredictionUnavailable(&'static str),
    Io(String),
    Parse(String),
    Serialization(String),
}

impl fmt::Display for SlimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "shape mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
            Self::PredictionUnavailable(msg) => write!(f, "prediction unavailable: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::Parse(msg) => write!(f, "parse error: {msg}"),
            Self::Serialization(msg) => write!(f, "serialization error: {msg}"),
        }
    }
}

impl std::error::Error for SlimError {}

impl From<std::io::Error> for SlimError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

impl From<serde_json::Error> for SlimError {
    fn from(err: serde_json::Error) -> Self {
        Self::Serialization(err.to_string())
    }
}

/// Dense 2D feature matrix stored in column-major order so each feature column is a contiguous slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawMatrix")]
pub struct Matrix {
    n_rows: usize,
    n_cols: usize,
    /// Column-major flat buffer of length `n_rows * n_cols`.
    data: Vec<f64>,
}

#[derive(Deserialize)]
struct RawMatrix {
    n_rows: usize,
    n_cols: usize,
    data: Vec<f64>,
}

impl TryFrom<RawMatrix> for Matrix {
    type Error = SlimError;

    fn try_from(raw: RawMatrix) -> Result<Self> {
        if raw.n_rows.checked_mul(raw.n_cols) != Some(raw.data.len()) {
            return Err(SlimError::ShapeMismatch {
                expected: format!("{}x{} elements", raw.n_rows, raw.n_cols),
                actual: format!("{} elements", raw.data.len()),
            });
        }
        Self::from_col_major(raw.n_rows, raw.n_cols, raw.data)
    }
}

impl Matrix {
    /// Creates a matrix from row-major nested slices.
    pub fn from_rows(rows: &[Vec<f64>]) -> Result<Self> {
        if rows.is_empty() {
            return Err(SlimError::InvalidInput("matrix must have at least one row".into()));
        }
        let n_cols = rows[0].len();
        if n_cols == 0 {
            return Err(SlimError::InvalidInput(
                "matrix must have at least one column".into(),
            ));
        }
        let n_rows = rows.len();
        let mut data = vec![0.0; n_rows * n_cols];
        for (r, row) in rows.iter().enumerate() {
            if row.len() != n_cols {
                return Err(SlimError::ShapeMismatch {
                    expected: format!("{n_cols} columns in row {r}"),
                    actual: format!("{} columns", row.len()),
                });
            }
            for (c, &val) in row.iter().enumerate() {
                data[c * n_rows + r] = val;
            }
        }
        Ok(Self {
            n_rows,
            n_cols,
            data,
        })
    }

    /// Creates a matrix from a flat row-major buffer.
    pub fn from_row_major(n_rows: usize, n_cols: usize, row_major: &[f64]) -> Result<Self> {
        if n_rows == 0 || n_cols == 0 {
            return Err(SlimError::InvalidInput(
                "matrix dimensions must be non-zero".into(),
            ));
        }
        if row_major.len() != n_rows * n_cols {
            return Err(SlimError::ShapeMismatch {
                expected: format!("{} elements ({n_rows}x{n_cols})", n_rows * n_cols),
                actual: format!("{} elements", row_major.len()),
            });
        }
        let mut data = vec![0.0; n_rows * n_cols];
        for r in 0..n_rows {
            for c in 0..n_cols {
                data[c * n_rows + r] = row_major[r * n_cols + c];
            }
        }
        Ok(Self {
            n_rows,
            n_cols,
            data,
        })
    }

    /// Creates a matrix from an already column-major buffer.
    pub fn from_col_major(n_rows: usize, n_cols: usize, data: Vec<f64>) -> Result<Self> {
        if n_rows == 0 || n_cols == 0 {
            return Err(SlimError::InvalidInput(
                "matrix dimensions must be non-zero".into(),
            ));
        }
        if data.len() != n_rows * n_cols {
            return Err(SlimError::ShapeMismatch {
                expected: format!("{} elements ({n_rows}x{n_cols})", n_rows * n_cols),
                actual: format!("{} elements", data.len()),
            });
        }
        Ok(Self {
            n_rows,
            n_cols,
            data,
        })
    }

    /// Creates a zero-initialized matrix.
    pub fn zeros(n_rows: usize, n_cols: usize) -> Result<Self> {
        if n_rows == 0 || n_cols == 0 {
            return Err(SlimError::InvalidInput(
                "matrix dimensions must be non-zero".into(),
            ));
        }
        Ok(Self {
            n_rows,
            n_cols,
            data: vec![0.0; n_rows * n_cols],
        })
    }

    #[inline]
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[inline]
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Contiguous slice for feature column `col_idx` of length `n_rows`.
    #[inline]
    pub fn col(&self, col_idx: usize) -> &[f64] {
        let start = col_idx * self.n_rows;
        &self.data[start..start + self.n_rows]
    }

    /// Element at `(row, col)`.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.data[col * self.n_rows + row]
    }

    /// Returns a new matrix containing the rows specified by `indices`.
    pub fn select_rows(&self, indices: &[usize]) -> Result<Self> {
        if indices.is_empty() {
            return Err(SlimError::InvalidInput(
                "cannot select zero rows from matrix".into(),
            ));
        }
        for &idx in indices {
            if idx >= self.n_rows {
                return Err(SlimError::InvalidInput(format!(
                    "row index {idx} out of bounds for {} rows",
                    self.n_rows
                )));
            }
        }
        let out_rows = indices.len();
        let mut data = vec![0.0; out_rows * self.n_cols];
        for c in 0..self.n_cols {
            let src_col = self.col(c);
            let dst_start = c * out_rows;
            for (r_out, &r_in) in indices.iter().enumerate() {
                data[dst_start + r_out] = src_col[r_in];
            }
        }
        Ok(Self {
            n_rows: out_rows,
            n_cols: self.n_cols,
            data,
        })
    }

    /// Converts back to row-major nested `Vec<Vec<f64>>`.
    pub fn to_rows(&self) -> Vec<Vec<f64>> {
        (0..self.n_rows)
            .map(|r| (0..self.n_cols).map(|c| self.get(r, c)).collect())
            .collect()
    }
}

/// Supervised dataset pairing input feature matrix `x` with target vector `y`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawDataset")]
pub struct Dataset {
    pub x: Matrix,
    pub y: Vec<f64>,
}

#[derive(Deserialize)]
struct RawDataset {
    x: Matrix,
    y: Vec<f64>,
}

impl TryFrom<RawDataset> for Dataset {
    type Error = SlimError;

    fn try_from(raw: RawDataset) -> Result<Self> {
        Self::new(raw.x, raw.y)
    }
}

impl Dataset {
    pub fn new(x: Matrix, y: Vec<f64>) -> Result<Self> {
        if x.n_rows() != y.len() {
            return Err(SlimError::ShapeMismatch {
                expected: format!("y length {} matching x rows", x.n_rows()),
                actual: format!("y length {}", y.len()),
            });
        }
        Ok(Self { x, y })
    }

    #[inline]
    pub fn n_samples(&self) -> usize {
        self.x.n_rows()
    }

    #[inline]
    pub fn n_features(&self) -> usize {
        self.x.n_cols()
    }
}

/// Built-in binary arithmetic operators allowed inside GP expression trees.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FunctionOp {
    Add,
    Subtract,
    Multiply,
    Divide,
}

impl FunctionOp {
    pub const fn arity(self) -> usize {
        2
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Subtract => "subtract",
            Self::Multiply => "multiply",
            Self::Divide => "divide",
        }
    }

    pub fn from_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "add" => Ok(Self::Add),
            "subtract" => Ok(Self::Subtract),
            "multiply" => Ok(Self::Multiply),
            "divide" => Ok(Self::Divide),
            _ => Err(SlimError::InvalidConfig(format!(
                "unknown tree function '{name}'; expected add, subtract, multiply, or divide"
            ))),
        }
    }

    pub fn default_set() -> Vec<Self> {
        vec![Self::Add, Self::Subtract, Self::Multiply, Self::Divide]
    }
}

impl fmt::Display for FunctionOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Built-in scalar fitness metrics matching `slim_gsgp.evaluators.fitness_functions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FitnessKind {
    Rmse,
    Mse,
    Mae,
    MaeInt,
    R2,
}

impl FitnessKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rmse => "rmse",
            Self::Mse => "mse",
            Self::Mae => "mae",
            Self::MaeInt => "mae_int",
            Self::R2 => "r2",
        }
    }

    pub fn from_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "rmse" => Ok(Self::Rmse),
            "mse" => Ok(Self::Mse),
            "mae" => Ok(Self::Mae),
            "mae_int" => Ok(Self::MaeInt),
            "r2" => Ok(Self::R2),
            _ => Err(SlimError::InvalidConfig(format!(
                "unknown fitness function '{name}'; expected rmse, mse, mae, mae_int, or r2"
            ))),
        }
    }
}

/// Thread-safe custom fitness callback type.
pub type CustomFitnessFn = Arc<dyn Fn(&[f64], &[f64]) -> f64 + Send + Sync>;

/// Either a built-in scalar fitness metric or a user-supplied custom closure.
#[derive(Clone)]
pub enum FitnessMetric {
    Builtin(FitnessKind),
    Custom { name: String, func: CustomFitnessFn },
}

impl FitnessMetric {
    pub fn custom<F>(name: impl Into<String>, func: F) -> Self
    where
        F: Fn(&[f64], &[f64]) -> f64 + Send + Sync + 'static,
    {
        Self::Custom {
            name: name.into(),
            func: Arc::new(func),
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Builtin(k) => k.name(),
            Self::Custom { name, .. } => name.as_str(),
        }
    }
}

impl From<FitnessKind> for FitnessMetric {
    fn from(kind: FitnessKind) -> Self {
        Self::Builtin(kind)
    }
}

impl fmt::Debug for FitnessMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Builtin(k) => write!(f, "FitnessMetric::Builtin({k:?})"),
            Self::Custom { name, .. } => write!(f, "FitnessMetric::Custom({name:?})"),
        }
    }
}

/// Population initialization strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InitializerKind {
    Rhh,
    Grow,
    Full,
}

impl InitializerKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rhh => "rhh",
            Self::Grow => "grow",
            Self::Full => "full",
        }
    }

    pub fn from_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "rhh" => Ok(Self::Rhh),
            "grow" => Ok(Self::Grow),
            "full" => Ok(Self::Full),
            _ => Err(SlimError::InvalidConfig(format!(
                "unknown initializer '{name}'; expected rhh, grow, or full"
            ))),
        }
    }
}

/// Aggregation operator across SLIM individual blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlimOperator {
    Sum,
    Mul,
}

impl SlimOperator {
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Sum => "+",
            Self::Mul => "*",
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Mul => "mul",
        }
    }
}

/// The six SLIM-GSGP variants matching `check_slim_version`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlimVersion {
    PlusSig2,
    MulSig2,
    PlusSig1,
    MulSig1,
    PlusAbs,
    MulAbs,
}

impl SlimVersion {
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "SLIM+SIG2" => Ok(Self::PlusSig2),
            "SLIM*SIG2" => Ok(Self::MulSig2),
            "SLIM+SIG1" => Ok(Self::PlusSig1),
            "SLIM*SIG1" => Ok(Self::MulSig1),
            "SLIM+ABS" => Ok(Self::PlusAbs),
            "SLIM*ABS" => Ok(Self::MulAbs),
            _ => Err(SlimError::InvalidConfig(format!(
                "invalid SLIM configuration '{name}'; expected SLIM+SIG2, SLIM*SIG2, SLIM+SIG1, SLIM*SIG1, SLIM+ABS, or SLIM*ABS"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PlusSig2 => "SLIM+SIG2",
            Self::MulSig2 => "SLIM*SIG2",
            Self::PlusSig1 => "SLIM+SIG1",
            Self::MulSig1 => "SLIM*SIG1",
            Self::PlusAbs => "SLIM+ABS",
            Self::MulAbs => "SLIM*ABS",
        }
    }

    pub const fn operator(self) -> SlimOperator {
        match self {
            Self::PlusSig2 | Self::PlusSig1 | Self::PlusAbs => SlimOperator::Sum,
            Self::MulSig2 | Self::MulSig1 | Self::MulAbs => SlimOperator::Mul,
        }
    }

    pub const fn uses_sigmoid(self) -> bool {
        matches!(
            self,
            Self::PlusSig2 | Self::MulSig2 | Self::PlusSig1 | Self::MulSig1
        )
    }

    pub const fn two_trees(self) -> bool {
        matches!(self, Self::PlusSig2 | Self::MulSig2)
    }
}

impl fmt::Display for SlimVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// CSV logging verbosity level (`0..=4`), matching `slim_gsgp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum LogLevel {
    None = 0,
    Basic = 1,
    Diversity = 2,
    Population = 3,
    Full = 4,
}

impl LogLevel {
    pub fn from_u8(level: u8) -> Result<Self> {
        match level {
            0 => Ok(Self::None),
            1 => Ok(Self::Basic),
            2 => Ok(Self::Diversity),
            3 => Ok(Self::Population),
            4 => Ok(Self::Full),
            _ => Err(SlimError::InvalidConfig(format!(
                "log_level must be between 0 and 4, got {level}"
            ))),
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Default GP/GSGP/SLIM constants matching Python `CONSTANTS`.
pub fn default_constants() -> Vec<f64> {
    vec![2.0, 3.0, 4.0, 5.0, -1.0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_and_dataset_deserialize_reject_malformed_shapes() {
        let bad_matrix = r#"{"n_rows":2,"n_cols":2,"data":[1.0]}"#;
        assert!(serde_json::from_str::<Matrix>(bad_matrix).is_err());

        let zero_dim = r#"{"n_rows":0,"n_cols":2,"data":[]}"#;
        assert!(serde_json::from_str::<Matrix>(zero_dim).is_err());

        let bad_dataset =
            r#"{"x":{"n_rows":2,"n_cols":1,"data":[1.0,2.0]},"y":[1.0]}"#;
        assert!(serde_json::from_str::<Dataset>(bad_dataset).is_err());

        let valid = Dataset::new(
            Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap(),
            vec![5.0, 6.0],
        )
        .unwrap();
        let json = serde_json::to_string(&valid).unwrap();
        let loaded: Dataset = serde_json::from_str(&json).unwrap();
        assert_eq!(loaded, valid);
    }
}
