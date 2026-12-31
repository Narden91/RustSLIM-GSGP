use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::Arc;

/// Implements canonical string formatting (`as_str`/`name` + [`fmt::Display`]) and optional
/// ASCII case-insensitive parsing ([`std::str::FromStr`] and inherent `from_name`) for a unit enum.
macro_rules! string_enum {
    (
        $ty:ty,
        $(#[$to_str_doc:meta])*
        to_str = $to_str:ident,
        variants = {
            $($variant:ident => $canonical:literal),* $(,)?
        }
    ) => {
        impl $ty {
            $(#[$to_str_doc])*
            #[inline]
            #[must_use]
            pub const fn $to_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $canonical,)*
                }
            }
        }

        impl std::fmt::Display for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.$to_str())
            }
        }
    };
    (
        $ty:ty,
        $(#[$to_str_doc:meta])*
        to_str = $to_str:ident,
        err = ($err_prefix:literal, $expected:literal),
        variants = {
            $($variant:ident => $canonical:literal $(| $alias:literal)*),* $(,)?
        }
    ) => {
        crate::types::string_enum!(
            $ty,
            $(#[$to_str_doc])*
            to_str = $to_str,
            variants = {
                $($variant => $canonical),*
            }
        );

        impl std::str::FromStr for $ty {
            type Err = crate::types::SlimError;

            fn from_str(input: &str) -> crate::types::Result<Self> {
                $(
                    if input.eq_ignore_ascii_case($canonical)
                        $(|| input.eq_ignore_ascii_case($alias))*
                    {
                        return Ok(Self::$variant);
                    }
                )*
                let prefix = $err_prefix;
                let expected = $expected;
                Err(crate::types::SlimError::InvalidConfig(format!(
                    "{prefix} '{input}'; expected {expected}"
                )))
            }
        }
    };
    (
        $ty:ty,
        $(#[$to_str_doc:meta])*
        to_str = $to_str:ident,
        $(#[$from_doc:meta])*
        from_name = $from_name:ident,
        err = ($err_prefix:literal, $expected:literal),
        variants = {
            $($variant:ident => $canonical:literal $(| $alias:literal)*),* $(,)?
        }
    ) => {
        crate::types::string_enum!(
            $ty,
            $(#[$to_str_doc])*
            to_str = $to_str,
            err = ($err_prefix, $expected),
            variants = {
                $($variant => $canonical $(| $alias)*),*
            }
        );

        impl $ty {
            $(#[$from_doc])*
            pub fn $from_name(name: &str) -> crate::types::Result<Self> {
                <Self as std::str::FromStr>::from_str(name)
            }
        }
    };
}

pub(crate) use string_enum;

/// Lower bound applied when clamping evaluated tree and individual semantics.
pub const CLAMP_MIN: f64 = -1e12;

/// Upper bound applied when clamping evaluated tree and individual semantics.
pub const CLAMP_MAX: f64 = 1e12;

/// Numerical working precision used during evolutionary search evaluation and semantic storage.
///
/// [`Precision::F64`] (the default) uses double-precision IEEE-754 arithmetic everywhere and
/// preserves bit-exact parity with v0.6.0. [`Precision::F32`] evaluates expressions and stores
/// population semantic vectors in 32-bit `f32` (8-wide AVX2+FMA) while accumulating fitness
/// reductions in `f64` and guarding SLIM deflation against cancellation. This halves the bytes per
/// stored semantic value in GSGP and SLIM. Any speedup depends on the algorithm and thread count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    /// Default 64-bit IEEE-754 double precision everywhere.
    #[default]
    F64,
    /// Mixed precision: 32-bit `f32` evaluation/storage with `f64` fitness reduction.
    F32,
}

impl Precision {
    /// Returns `true` when `self` is the default [`Precision::F64`].
    #[inline]
    #[must_use]
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::F64)
    }

    /// Size in bytes of one semantic scalar element (`8` for `F64`, `4` for `F32`).
    #[inline]
    #[must_use]
    pub(crate) const fn scalar_bytes(self) -> usize {
        match self {
            Self::F64 => std::mem::size_of::<f64>(),
            Self::F32 => std::mem::size_of::<f32>(),
        }
    }
}

string_enum!(
    Precision,
    /// Returns the canonical lowercase identifier (`"f64"` or `"f32"`).
    to_str = as_str,
    err = ("unknown precision", "f64 or f32"),
    variants = {
        F64 => "f64" | "float64",
        F32 => "f32" | "float32",
    }
);

/// Library result alias.
pub type Result<T> = std::result::Result<T, SlimError>;

/// Errors returned by configuration validation, data loading, evolution, or I/O.
///
/// New variants may be added in minor releases, so a `match` on this type needs a `_` case.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SlimError {
    /// Invalid input data or argument value.
    InvalidInput(String),
    /// Incompatible tensor, matrix, or vector dimensions.
    ShapeMismatch {
        /// Human-readable description of the expected shape.
        expected: String,
        /// Human-readable description of the observed shape.
        actual: String,
    },
    /// Invalid algorithm hyperparameter or enum configuration.
    InvalidConfig(String),
    /// Prediction requested on an individual built without structural reconstruction.
    PredictionUnavailable(&'static str),
    /// Filesystem or stream I/O failure.
    Io(String),
    /// Dataset or log text parsing failure.
    Parse(String),
    /// JSON serialization or deserialization failure.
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

const TRANSPOSE_TILE: usize = 32;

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
        let expected = Matrix::checked_len(raw.n_rows, raw.n_cols)?;
        if expected != raw.data.len() {
            return Err(SlimError::ShapeMismatch {
                expected: format!("{}x{} elements", raw.n_rows, raw.n_cols),
                actual: format!("{} elements", raw.data.len()),
            });
        }
        Self::from_col_major(raw.n_rows, raw.n_cols, raw.data)
    }
}

impl Matrix {
    #[inline]
    fn checked_len(n_rows: usize, n_cols: usize) -> Result<usize> {
        n_rows
            .checked_mul(n_cols)
            .ok_or_else(|| SlimError::InvalidInput("matrix dimensions overflow usize".into()))
    }

    /// Creates a matrix from row-major nested slices.
    pub fn from_rows(rows: &[Vec<f64>]) -> Result<Self> {
        if rows.is_empty() {
            return Err(SlimError::InvalidInput(
                "matrix must have at least one row".into(),
            ));
        }
        let n_cols = rows[0].len();
        if n_cols == 0 {
            return Err(SlimError::InvalidInput(
                "matrix must have at least one column".into(),
            ));
        }
        let n_rows = rows.len();
        let total = Self::checked_len(n_rows, n_cols)?;
        for (r, row) in rows.iter().enumerate() {
            if row.len() != n_cols {
                return Err(SlimError::ShapeMismatch {
                    expected: format!("{n_cols} columns in row {r}"),
                    actual: format!("{} columns", row.len()),
                });
            }
        }

        let data = if n_rows == 1 {
            rows[0].clone()
        } else if n_cols == 1 {
            rows.iter().map(|row| row[0]).collect()
        } else {
            let mut buf = vec![0.0; total];
            for r0 in (0..n_rows).step_by(TRANSPOSE_TILE) {
                let r_end = (r0 + TRANSPOSE_TILE).min(n_rows);
                let row_tile = &rows[r0..r_end];
                for c0 in (0..n_cols).step_by(TRANSPOSE_TILE) {
                    let c_end = (c0 + TRANSPOSE_TILE).min(n_cols);
                    for c in c0..c_end {
                        let dst = &mut buf[c * n_rows + r0..c * n_rows + r_end];
                        for (dst_elem, row) in dst.iter_mut().zip(row_tile) {
                            *dst_elem = row[c];
                        }
                    }
                }
            }
            buf
        };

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
        let total = Self::checked_len(n_rows, n_cols)?;
        if row_major.len() != total {
            return Err(SlimError::ShapeMismatch {
                expected: format!("{total} elements ({n_rows}x{n_cols})"),
                actual: format!("{} elements", row_major.len()),
            });
        }

        let data = if n_rows == 1 || n_cols == 1 {
            row_major.to_vec()
        } else {
            let mut buf = vec![0.0; total];
            for r0 in (0..n_rows).step_by(TRANSPOSE_TILE) {
                let r_end = (r0 + TRANSPOSE_TILE).min(n_rows);
                for c0 in (0..n_cols).step_by(TRANSPOSE_TILE) {
                    let c_end = (c0 + TRANSPOSE_TILE).min(n_cols);
                    for c in c0..c_end {
                        let dst_col = &mut buf[c * n_rows..c * n_rows + n_rows];
                        for r in r0..r_end {
                            dst_col[r] = row_major[r * n_cols + c];
                        }
                    }
                }
            }
            buf
        };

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
        let total = Self::checked_len(n_rows, n_cols)?;
        if data.len() != total {
            return Err(SlimError::ShapeMismatch {
                expected: format!("{total} elements ({n_rows}x{n_cols})"),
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
        let total = Self::checked_len(n_rows, n_cols)?;
        Ok(Self {
            n_rows,
            n_cols,
            data: vec![0.0; total],
        })
    }

    /// Returns the number of rows (samples) in the matrix.
    #[inline]
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Returns the number of columns (features) in the matrix.
    #[inline]
    #[must_use]
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Returns the contiguous slice for feature column `col_idx` of length `n_rows`.
    ///
    /// # Panics
    ///
    /// Panics if `col_idx >= self.n_cols()`.
    #[inline]
    #[must_use]
    pub fn col(&self, col_idx: usize) -> &[f64] {
        assert!(
            col_idx < self.n_cols,
            "column index {col_idx} out of bounds for {} columns",
            self.n_cols
        );
        let start = col_idx * self.n_rows;
        &self.data[start..start + self.n_rows]
    }

    /// Returns the contiguous slice for feature column `col_idx`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn try_col(&self, col_idx: usize) -> Option<&[f64]> {
        if col_idx >= self.n_cols {
            return None;
        }
        let start = col_idx * self.n_rows;
        Some(&self.data[start..start + self.n_rows])
    }

    /// Returns the element at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.n_rows()` or `col >= self.n_cols()`.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> f64 {
        assert!(
            row < self.n_rows && col < self.n_cols,
            "matrix index ({row}, {col}) out of bounds for {}x{} matrix",
            self.n_rows,
            self.n_cols
        );
        self.data[col * self.n_rows + row]
    }

    /// Returns the element at `(row, col)`, or `None` if either index is out of bounds.
    #[inline]
    #[must_use]
    pub fn try_get(&self, row: usize, col: usize) -> Option<f64> {
        if row >= self.n_rows || col >= self.n_cols {
            return None;
        }
        Some(self.data[col * self.n_rows + row])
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
        let total = Self::checked_len(out_rows, self.n_cols)?;
        let mut data = Vec::with_capacity(total);
        for c in 0..self.n_cols {
            let src_col = self.col(c);
            data.extend(indices.iter().map(|&r_in| src_col[r_in]));
        }
        Ok(Self {
            n_rows: out_rows,
            n_cols: self.n_cols,
            data,
        })
    }

    /// Converts back to row-major nested `Vec<Vec<f64>>`.
    #[must_use]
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
    /// Feature matrix with shape `(n_samples, n_features)`.
    pub x: Matrix,
    /// Target vector with length `n_samples`.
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
    /// Validates that `x.n_rows() == y.len()` and constructs a [`Dataset`].
    pub fn new(x: Matrix, y: Vec<f64>) -> Result<Self> {
        if x.n_rows() != y.len() {
            return Err(SlimError::ShapeMismatch {
                expected: format!("y length {} matching x rows", x.n_rows()),
                actual: format!("y length {}", y.len()),
            });
        }
        Ok(Self { x, y })
    }

    /// Returns the number of samples (rows) in the dataset.
    #[inline]
    #[must_use]
    pub fn n_samples(&self) -> usize {
        self.x.n_rows()
    }

    /// Returns the number of features (columns) in the dataset.
    #[inline]
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.x.n_cols()
    }
}

/// Built-in binary arithmetic operators allowed inside GP expression trees.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FunctionOp {
    /// Element-wise addition (`a + b`).
    Add,
    /// Element-wise subtraction (`a - b`).
    Subtract,
    /// Element-wise multiplication (`a * b`).
    Multiply,
    /// Element-wise protected division (`a / b`, returning `1.0` when `|b| <= 0.001`).
    Divide,
}

impl FunctionOp {
    /// Returns the operator arity (always `2` for built-in binary operators).
    #[must_use]
    pub const fn arity(self) -> usize {
        2
    }

    /// Returns the default set containing all four binary arithmetic operators.
    #[must_use]
    pub fn default_set() -> Vec<Self> {
        vec![Self::Add, Self::Subtract, Self::Multiply, Self::Divide]
    }
}

string_enum!(
    FunctionOp,
    /// Returns the canonical lowercase operator name.
    to_str = name,
    /// Parses a [`FunctionOp`] from its case-insensitive name.
    from_name = from_name,
    err = ("unknown tree function", "add, subtract, multiply, or divide"),
    variants = {
        Add => "add",
        Subtract => "subtract",
        Multiply => "multiply",
        Divide => "divide",
    }
);

/// Built-in scalar fitness metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FitnessKind {
    /// Root mean squared error (lower is better).
    Rmse,
    /// Mean squared error (lower is better).
    Mse,
    /// Mean absolute error (lower is better).
    Mae,
    /// Mean absolute error with predictions rounded to nearest even integer (lower is better).
    MaeInt,
    /// Coefficient of determination `R²` (higher is better).
    R2,
}

impl FitnessKind {
    /// Returns whether this metric is minimized (`true`) or maximized (`false`) by default.
    #[must_use]
    pub const fn default_minimization(self) -> bool {
        !matches!(self, Self::R2)
    }
}

string_enum!(
    FitnessKind,
    /// Returns the canonical lowercase metric name.
    to_str = name,
    /// Parses a [`FitnessKind`] from its case-insensitive name.
    from_name = from_name,
    err = ("unknown fitness function", "rmse, mse, mae, mae_int, or r2"),
    variants = {
        Rmse => "rmse",
        Mse => "mse",
        Mae => "mae",
        MaeInt => "mae_int",
        R2 => "r2",
    }
);

/// Thread-safe custom fitness callback type.
pub type CustomFitnessFn = Arc<dyn Fn(&[f64], &[f64]) -> f64 + Send + Sync>;

/// Either a built-in scalar fitness metric, a parameterized binary classification objective,
/// or a user-supplied custom closure.
#[derive(Clone)]
pub enum FitnessMetric {
    /// One of the built-in scalar regression metrics.
    Builtin(FitnessKind),
    /// Ordinary sigmoid RMSE for binary classification:
    /// `sqrt(mean((S_sigma(P(x)) - y)^2))` where `S_sigma(z) = 1 / (1 + exp(-sigma * z))`.
    SigmoidRmse {
        /// Strictly positive finite logistic scaling parameter (`sigma > 0.0`).
        sigma: f64,
    },
    /// Class-balanced sigmoid RMSE for binary classification:
    /// `sqrt(0.5 * (MSE_1 + MSE_0))` where `MSE_c` is mean `(S_sigma(P(x)) - y)^2`
    /// over instances of class `c in {0, 1}`.
    BalancedSigmoidRmse {
        /// Strictly positive finite logistic scaling parameter (`sigma > 0.0`).
        sigma: f64,
    },
    /// Binary cross-entropy (log-loss) for binary classification:
    /// `mean(softplus((1 - 2 * y) * sigma * P(x)))` where `softplus(u) = ln(1 + exp(u))`.
    LogLoss {
        /// Strictly positive finite logistic scaling parameter (`sigma > 0.0`).
        sigma: f64,
    },
    /// Class-balanced binary cross-entropy (log-loss) for binary classification:
    /// `0.5 * (BCE_1 + BCE_0)` where `BCE_c` is mean log-loss over instances of class `c in {0, 1}`.
    BalancedLogLoss {
        /// Strictly positive finite logistic scaling parameter (`sigma > 0.0`).
        sigma: f64,
    },
    /// User-supplied custom fitness closure with a human-readable identifier.
    Custom {
        /// Metric name recorded in experiment settings logs.
        name: String,
        /// Callback invoked with `(y_true, y_pred)`.
        func: CustomFitnessFn,
    },
}

fn validate_sigmoid_sigma(metric_name: &str, sigma: f64) -> Result<()> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(SlimError::InvalidConfig(format!(
            "{metric_name} requires a finite strictly positive sigma (> 0.0), got {sigma}"
        )));
    }
    Ok(())
}

impl FitnessMetric {
    /// Constructs an ordinary sigmoid RMSE metric after validating that `sigma` is finite and `> 0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `sigma` is non-finite or `<= 0.0`.
    pub fn sigmoid_rmse(sigma: f64) -> Result<Self> {
        validate_sigmoid_sigma("sigmoid_rmse", sigma)?;
        Ok(Self::SigmoidRmse { sigma })
    }

    /// Constructs a class-balanced sigmoid RMSE metric after validating that `sigma` is finite and `> 0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `sigma` is non-finite or `<= 0.0`.
    pub fn balanced_sigmoid_rmse(sigma: f64) -> Result<Self> {
        validate_sigmoid_sigma("balanced_sigmoid_rmse", sigma)?;
        Ok(Self::BalancedSigmoidRmse { sigma })
    }

    /// Constructs a binary cross-entropy (log-loss) metric after validating that `sigma` is finite and `> 0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `sigma` is non-finite or `<= 0.0`.
    pub fn log_loss(sigma: f64) -> Result<Self> {
        validate_sigmoid_sigma("log_loss", sigma)?;
        Ok(Self::LogLoss { sigma })
    }

    /// Constructs a class-balanced binary cross-entropy (log-loss) metric after validating that `sigma` is finite and `> 0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidConfig`] if `sigma` is non-finite or `<= 0.0`.
    pub fn balanced_log_loss(sigma: f64) -> Result<Self> {
        validate_sigmoid_sigma("balanced_log_loss", sigma)?;
        Ok(Self::BalancedLogLoss { sigma })
    }

    /// Wraps a custom `(y_true, y_pred) -> f64` closure as a [`FitnessMetric`].
    #[must_use]
    pub fn custom<F>(name: impl Into<String>, func: F) -> Self
    where
        F: Fn(&[f64], &[f64]) -> f64 + Send + Sync + 'static,
    {
        Self::Custom {
            name: name.into(),
            func: Arc::new(func),
        }
    }

    /// Returns the logistic scaling parameter `sigma` for binary classification metrics, or `None` otherwise.
    #[must_use]
    pub const fn sigma(&self) -> Option<f64> {
        match self {
            Self::SigmoidRmse { sigma }
            | Self::BalancedSigmoidRmse { sigma }
            | Self::LogLoss { sigma }
            | Self::BalancedLogLoss { sigma } => Some(*sigma),
            Self::Builtin(_) | Self::Custom { .. } => None,
        }
    }

    /// Returns `true` if this metric is one of the built-in binary classification objectives.
    #[must_use]
    pub const fn is_binary_classification(&self) -> bool {
        matches!(
            self,
            Self::SigmoidRmse { .. }
                | Self::BalancedSigmoidRmse { .. }
                | Self::LogLoss { .. }
                | Self::BalancedLogLoss { .. }
        )
    }

    /// Returns the metric's identifier string.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Builtin(k) => k.name(),
            Self::SigmoidRmse { .. } => "sigmoid_rmse",
            Self::BalancedSigmoidRmse { .. } => "balanced_sigmoid_rmse",
            Self::LogLoss { .. } => "log_loss",
            Self::BalancedLogLoss { .. } => "balanced_log_loss",
            Self::Custom { name, .. } => name.as_str(),
        }
    }

    /// Returns the default optimization direction for built-in metrics, or `None` for custom metrics.
    #[must_use]
    pub const fn default_minimization(&self) -> Option<bool> {
        match self {
            Self::Builtin(k) => Some(k.default_minimization()),
            Self::SigmoidRmse { .. }
            | Self::BalancedSigmoidRmse { .. }
            | Self::LogLoss { .. }
            | Self::BalancedLogLoss { .. } => Some(true),
            Self::Custom { .. } => None,
        }
    }
}

impl From<FitnessKind> for FitnessMetric {
    fn from(kind: FitnessKind) -> Self {
        Self::Builtin(kind)
    }
}

impl fmt::Display for FitnessMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl fmt::Debug for FitnessMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Builtin(k) => write!(f, "FitnessMetric::Builtin({k:?})"),
            Self::SigmoidRmse { sigma } => {
                write!(f, "FitnessMetric::SigmoidRmse {{ sigma: {sigma:?} }}")
            }
            Self::BalancedSigmoidRmse { sigma } => {
                write!(
                    f,
                    "FitnessMetric::BalancedSigmoidRmse {{ sigma: {sigma:?} }}"
                )
            }
            Self::LogLoss { sigma } => {
                write!(f, "FitnessMetric::LogLoss {{ sigma: {sigma:?} }}")
            }
            Self::BalancedLogLoss { sigma } => {
                write!(f, "FitnessMetric::BalancedLogLoss {{ sigma: {sigma:?} }}")
            }
            Self::Custom { name, .. } => write!(f, "FitnessMetric::Custom({name:?})"),
        }
    }
}

/// Population initialization strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InitializerKind {
    /// Ramped Half-and-Half initialization across depths `2..=init_depth`.
    Rhh,
    /// Grow initialization generating variable-depth trees up to `init_depth`.
    Grow,
    /// Full initialization generating complete trees of exact depth `init_depth`.
    Full,
}

string_enum!(
    InitializerKind,
    /// Returns the canonical lowercase initializer name.
    to_str = name,
    /// Parses an [`InitializerKind`] from its case-insensitive name.
    from_name = from_name,
    err = ("unknown initializer", "rhh, grow, or full"),
    variants = {
        Rhh => "rhh",
        Grow => "grow",
        Full => "full",
    }
);

/// Aggregation operator across SLIM individual blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlimOperator {
    /// Additive aggregation across blocks (`SLIM+`).
    Sum,
    /// Multiplicative aggregation across blocks (`SLIM*`).
    Mul,
}

impl SlimOperator {
    /// Returns the arithmetic operator symbol (`"+"` or `"*"`).
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Sum => "+",
            Self::Mul => "*",
        }
    }
}

string_enum!(
    SlimOperator,
    /// Returns the canonical lowercase operator name (`"sum"` or `"mul"`).
    to_str = name,
    variants = {
        Sum => "sum",
        Mul => "mul",
    }
);

/// The six SLIM-GSGP variants matching `check_slim_version`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlimVersion {
    /// Additive SLIM with two sigmoid-bounded random trees (`SLIM+SIG2`).
    PlusSig2,
    /// Multiplicative SLIM with two sigmoid-bounded random trees (`SLIM*SIG2`).
    MulSig2,
    /// Additive SLIM with one sigmoid-bounded random tree (`SLIM+SIG1`).
    PlusSig1,
    /// Multiplicative SLIM with one sigmoid-bounded random tree (`SLIM*SIG1`).
    MulSig1,
    /// Additive SLIM with one absolute-normalized random tree (`SLIM+ABS`).
    PlusAbs,
    /// Multiplicative SLIM with one absolute-normalized random tree (`SLIM*ABS`).
    MulAbs,
}

impl SlimVersion {
    /// Returns a lowercase, Windows- and shell-safe directory slug (for example, `"plus_sig2"`).
    #[must_use]
    pub(crate) const fn dir_slug(self) -> &'static str {
        match self {
            Self::PlusSig2 => "plus_sig2",
            Self::MulSig2 => "mul_sig2",
            Self::PlusSig1 => "plus_sig1",
            Self::MulSig1 => "mul_sig1",
            Self::PlusAbs => "plus_abs",
            Self::MulAbs => "mul_abs",
        }
    }

    /// Returns the block aggregation operator used by this variant.
    #[must_use]
    pub const fn operator(self) -> SlimOperator {
        match self {
            Self::PlusSig2 | Self::PlusSig1 | Self::PlusAbs => SlimOperator::Sum,
            Self::MulSig2 | Self::MulSig1 | Self::MulAbs => SlimOperator::Mul,
        }
    }

    /// Returns `true` if mutation blocks apply the logistic sigmoid activation.
    #[must_use]
    pub const fn uses_sigmoid(self) -> bool {
        matches!(
            self,
            Self::PlusSig2 | Self::MulSig2 | Self::PlusSig1 | Self::MulSig1
        )
    }

    /// Returns `true` if each inflation block combines two random trees.
    #[must_use]
    pub const fn two_trees(self) -> bool {
        matches!(self, Self::PlusSig2 | Self::MulSig2)
    }
}

string_enum!(
    SlimVersion,
    /// Returns the canonical uppercase SLIM variant string (for example, `"SLIM+SIG2"`).
    to_str = as_str,
    /// Parses a [`SlimVersion`] from its ASCII case-insensitive variant string.
    from_name = from_name,
    err = (
        "invalid SLIM configuration",
        "SLIM+SIG2, SLIM*SIG2, SLIM+SIG1, SLIM*SIG1, SLIM+ABS, or SLIM*ABS"
    ),
    variants = {
        PlusSig2 => "SLIM+SIG2",
        MulSig2 => "SLIM*SIG2",
        PlusSig1 => "SLIM+SIG1",
        MulSig1 => "SLIM*SIG1",
        PlusAbs => "SLIM+ABS",
        MulAbs => "SLIM*ABS",
    }
);

/// CSV logging verbosity level (`0..=4`), matching the Python `slim_gsgp` library.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum LogLevel {
    /// Disable CSV logging completely (level `0`).
    #[default]
    None = 0,
    /// Log basic per-generation elite metrics only (level `1`).
    Basic = 1,
    /// Log basic metrics plus population diversity and fitness standard deviation (level `2`).
    Diversity = 2,
    /// Log basic metrics plus per-individual node counts and fitness arrays (level `3`).
    Population = 3,
    /// Log all basic, diversity, and per-individual population metrics (level `4`).
    Full = 4,
}

impl LogLevel {
    /// Converts a numeric log level (`0..=4`) into a [`LogLevel`].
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

    /// Returns the numeric log level (`0..=4`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Returns `true` when diversity and fitness standard deviation columns are recorded.
    #[must_use]
    pub(crate) const fn logs_diversity(self) -> bool {
        matches!(self, Self::Diversity | Self::Full)
    }

    /// Returns `true` when per-individual node counts and fitnesses are recorded.
    #[must_use]
    pub(crate) const fn logs_population(self) -> bool {
        matches!(self, Self::Population | Self::Full)
    }
}

impl fmt::Display for LogLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_u8())
    }
}

impl TryFrom<u8> for LogLevel {
    type Error = SlimError;

    fn try_from(level: u8) -> Result<Self> {
        Self::from_u8(level)
    }
}

/// Default GP, GSGP and SLIM constants.
#[must_use]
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

        let bad_dataset = r#"{"x":{"n_rows":2,"n_cols":1,"data":[1.0,2.0]},"y":[1.0]}"#;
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

    #[test]
    fn matrix_checked_mul_rejects_dimension_overflow() {
        assert!(matches!(
            Matrix::zeros(usize::MAX, 2),
            Err(SlimError::InvalidInput(_))
        ));
        assert!(matches!(
            Matrix::from_row_major(usize::MAX, 2, &[]),
            Err(SlimError::InvalidInput(_))
        ));
        assert!(matches!(
            Matrix::from_col_major(usize::MAX, 2, vec![]),
            Err(SlimError::InvalidInput(_))
        ));
    }

    #[test]
    fn matrix_tiled_transpose_try_accessors_and_select_rows() {
        let n_rows = 37;
        let n_cols = 41;
        let rows: Vec<Vec<f64>> = (0..n_rows)
            .map(|r| (0..n_cols).map(|c| (r * 100 + c) as f64).collect())
            .collect();
        let flat: Vec<f64> = rows.iter().flatten().copied().collect();

        let m_rows = Matrix::from_rows(&rows).unwrap();
        let m_flat = Matrix::from_row_major(n_rows, n_cols, &flat).unwrap();
        assert_eq!(m_rows, m_flat);
        assert_eq!(m_rows.to_rows(), rows);

        assert_eq!(m_rows.try_get(36, 40), Some(3640.0));
        assert_eq!(m_rows.try_get(37, 0), None);
        assert_eq!(m_rows.try_get(0, 41), None);
        assert_eq!(m_rows.try_col(40).unwrap()[36], 3640.0);
        assert_eq!(m_rows.try_col(41), None);

        let sub = m_rows.select_rows(&[5, 0, 36]).unwrap();
        assert_eq!(sub.n_rows(), 3);
        assert_eq!(sub.n_cols(), n_cols);
        assert_eq!(sub.get(0, 10), 510.0);
        assert_eq!(sub.get(1, 10), 10.0);
        assert_eq!(sub.get(2, 10), 3610.0);

        // Single-row and single-column fast paths.
        let one_row = Matrix::from_rows(&[vec![1.0, 2.0, 3.0]]).unwrap();
        assert_eq!(
            one_row,
            Matrix::from_row_major(1, 3, &[1.0, 2.0, 3.0]).unwrap()
        );
        let one_col = Matrix::from_rows(&[vec![1.0], vec![2.0], vec![3.0]]).unwrap();
        assert_eq!(
            one_col,
            Matrix::from_row_major(3, 1, &[1.0, 2.0, 3.0]).unwrap()
        );
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn matrix_get_panics_on_row_out_of_bounds_without_aliasing() {
        let m = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        let _ = m.get(2, 0);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn matrix_col_panics_on_col_out_of_bounds() {
        let m = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        let _ = m.col(2);
    }

    #[test]
    fn enums_support_standard_traits_and_case_insensitive_parsing() {
        assert_eq!("F64".parse::<Precision>().unwrap(), Precision::F64);
        assert_eq!("float64".parse::<Precision>().unwrap(), Precision::F64);
        assert_eq!("F32".parse::<Precision>().unwrap(), Precision::F32);
        assert_eq!("Float32".parse::<Precision>().unwrap(), Precision::F32);
        assert_eq!(Precision::F64.to_string(), "f64");
        assert_eq!(Precision::F32.to_string(), "f32");
        assert_eq!(
            "fp16".parse::<Precision>().unwrap_err(),
            SlimError::InvalidConfig("unknown precision 'fp16'; expected f64 or f32".into())
        );

        assert_eq!("ADD".parse::<FunctionOp>().unwrap(), FunctionOp::Add);
        assert_eq!(FunctionOp::Divide.to_string(), "divide");
        assert_eq!(
            FunctionOp::from_name("pow").unwrap_err(),
            SlimError::InvalidConfig(
                "unknown tree function 'pow'; expected add, subtract, multiply, or divide".into()
            )
        );

        assert_eq!("r2".parse::<FitnessKind>().unwrap(), FitnessKind::R2);
        assert_eq!(FitnessKind::R2.to_string(), "r2");
        assert_eq!(
            FitnessKind::from_name("huber").unwrap_err(),
            SlimError::InvalidConfig(
                "unknown fitness function 'huber'; expected rmse, mse, mae, mae_int, or r2".into()
            )
        );
        assert!(!FitnessKind::R2.default_minimization());
        assert!(FitnessKind::Rmse.default_minimization());
        assert_eq!(
            FitnessMetric::Builtin(FitnessKind::R2).default_minimization(),
            Some(false)
        );
        assert_eq!(
            FitnessMetric::custom("custom", |_, _| 0.0).default_minimization(),
            None
        );
        assert_eq!(FitnessMetric::Builtin(FitnessKind::Mae).to_string(), "mae");

        assert_eq!(
            "RHH".parse::<InitializerKind>().unwrap(),
            InitializerKind::Rhh
        );
        assert_eq!(InitializerKind::Full.to_string(), "full");
        assert_eq!(
            InitializerKind::from_name("ptc2").unwrap_err(),
            SlimError::InvalidConfig(
                "unknown initializer 'ptc2'; expected rhh, grow, or full".into()
            )
        );

        assert_eq!(SlimOperator::Sum.to_string(), "sum");
        assert_eq!(SlimOperator::Mul.to_string(), "mul");

        assert_eq!(
            SlimVersion::from_name("slim+sig2").unwrap(),
            SlimVersion::PlusSig2
        );
        assert_eq!(
            "slim*abs".parse::<SlimVersion>().unwrap(),
            SlimVersion::MulAbs
        );
        assert_eq!(
            SlimVersion::from_name("slim+unknown").unwrap_err(),
            SlimError::InvalidConfig(
                "invalid SLIM configuration 'slim+unknown'; expected SLIM+SIG2, SLIM*SIG2, SLIM+SIG1, SLIM*SIG1, SLIM+ABS, or SLIM*ABS".into()
            )
        );

        assert_eq!(LogLevel::default(), LogLevel::None);
        assert!(LogLevel::None < LogLevel::Basic);
        assert!(LogLevel::Basic < LogLevel::Full);
        assert_eq!(LogLevel::try_from(3).unwrap(), LogLevel::Population);
        assert!(LogLevel::try_from(5).is_err());
        assert_eq!(LogLevel::Diversity.to_string(), "2");
        assert!(!LogLevel::Basic.logs_diversity());
        assert!(LogLevel::Diversity.logs_diversity());
        assert!(LogLevel::Full.logs_diversity());
        assert!(!LogLevel::Diversity.logs_population());
        assert!(LogLevel::Population.logs_population());
        assert!(LogLevel::Full.logs_population());
    }

    #[test]
    fn sigmoid_fitness_metrics_validate_sigma_and_expose_metadata() {
        const CONST_SIGMA: Option<f64> = FitnessMetric::SigmoidRmse { sigma: 0.25 }.sigma();
        const CONST_BIN: bool =
            FitnessMetric::BalancedSigmoidRmse { sigma: 1.0 }.is_binary_classification();
        const {
            assert!(CONST_BIN);
        }
        assert_eq!(CONST_SIGMA, Some(0.25));

        let ord = FitnessMetric::sigmoid_rmse(0.001).unwrap();
        assert_eq!(ord.sigma(), Some(0.001));
        assert_eq!(ord.name(), "sigmoid_rmse");
        assert_eq!(ord.to_string(), "sigmoid_rmse");
        assert_eq!(ord.default_minimization(), Some(true));
        assert!(ord.is_binary_classification());
        assert!(format!("{ord:?}").contains("SigmoidRmse"));
        assert!(format!("{ord:?}").contains("0.001"));

        let bal = FitnessMetric::balanced_sigmoid_rmse(2.5).unwrap();
        assert_eq!(bal.sigma(), Some(2.5));
        assert_eq!(bal.name(), "balanced_sigmoid_rmse");
        assert_eq!(bal.to_string(), "balanced_sigmoid_rmse");
        assert_eq!(bal.default_minimization(), Some(true));
        assert!(bal.is_binary_classification());
        assert!(format!("{bal:?}").contains("BalancedSigmoidRmse"));
        assert!(format!("{bal:?}").contains("2.5"));

        let reg = FitnessMetric::Builtin(FitnessKind::Rmse);
        assert_eq!(reg.sigma(), None);
        assert!(!reg.is_binary_classification());

        let custom = FitnessMetric::custom("custom", |_, _| 0.0);
        assert_eq!(custom.sigma(), None);
        assert!(!custom.is_binary_classification());

        for bad_sigma in [
            0.0,
            -0.0,
            -1e-12,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(
                matches!(
                    FitnessMetric::sigmoid_rmse(bad_sigma),
                    Err(SlimError::InvalidConfig(_))
                ),
                "sigmoid_rmse should reject sigma={bad_sigma:?}"
            );
            assert!(
                matches!(
                    FitnessMetric::balanced_sigmoid_rmse(bad_sigma),
                    Err(SlimError::InvalidConfig(_))
                ),
                "balanced_sigmoid_rmse should reject sigma={bad_sigma:?}"
            );
            assert!(
                matches!(
                    FitnessMetric::log_loss(bad_sigma),
                    Err(SlimError::InvalidConfig(_))
                ),
                "log_loss should reject sigma={bad_sigma:?}"
            );
            assert!(
                matches!(
                    FitnessMetric::balanced_log_loss(bad_sigma),
                    Err(SlimError::InvalidConfig(_))
                ),
                "balanced_log_loss should reject sigma={bad_sigma:?}"
            );
        }

        const CONST_LL_SIGMA: Option<f64> = FitnessMetric::LogLoss { sigma: 0.75 }.sigma();
        const CONST_BLL_BIN: bool =
            FitnessMetric::BalancedLogLoss { sigma: 1.0 }.is_binary_classification();
        const {
            assert!(CONST_BLL_BIN);
        }
        assert_eq!(CONST_LL_SIGMA, Some(0.75));

        let ll = FitnessMetric::log_loss(0.5).unwrap();
        assert_eq!(ll.sigma(), Some(0.5));
        assert_eq!(ll.name(), "log_loss");
        assert_eq!(ll.to_string(), "log_loss");
        assert_eq!(ll.default_minimization(), Some(true));
        assert!(ll.is_binary_classification());
        assert!(format!("{ll:?}").contains("LogLoss"));
        assert!(format!("{ll:?}").contains("0.5"));

        let bll = FitnessMetric::balanced_log_loss(1.25).unwrap();
        assert_eq!(bll.sigma(), Some(1.25));
        assert_eq!(bll.name(), "balanced_log_loss");
        assert_eq!(bll.to_string(), "balanced_log_loss");
        assert_eq!(bll.default_minimization(), Some(true));
        assert!(bll.is_binary_classification());
        assert!(format!("{bll:?}").contains("BalancedLogLoss"));
        assert!(format!("{bll:?}").contains("1.25"));
    }
}
