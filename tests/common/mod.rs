#![allow(dead_code)]

use flora::run_config::{ExperimentGridSpec, MethodKind};
use flora::slim::SlimBlock;
use flora::stn::TrajectoryEvent;
use flora::tree::ExprNode;
use flora::types::{FunctionOp, Matrix};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub type MutCase<T> = (&'static str, fn(&mut T));

fn next_temp_path(prefix: &str, ext: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "flora_test_{prefix}_{}_{}{ext}",
        std::process::id(),
        seq
    ))
}

pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub fn new(prefix: &str) -> Self {
        let path = next_temp_path(prefix, "");
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create integration test temp dir");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub fn temp_dir(prefix: &str) -> PathBuf {
    let dir = next_temp_path(prefix, "");
    let _ = fs::remove_dir_all(&dir);
    dir
}

pub fn temp_json_path(prefix: &str) -> PathBuf {
    next_temp_path(prefix, ".json")
}

pub fn bin(op: FunctionOp, left: ExprNode, right: ExprNode) -> ExprNode {
    ExprNode::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
    }
}

pub fn tiny_data() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let x_train = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
    let y_train = vec![1.0, 0.0];
    let x_test = Matrix::from_rows(&[vec![5.0, 6.0], vec![7.0, 8.0]]).unwrap();
    let y_test = vec![1.0, 0.0];
    (x_train, y_train, x_test, y_test)
}

pub fn synthetic_regression_data() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let make = |offset: usize, n: usize| -> (Matrix, Vec<f64>) {
        let mut rows = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let t = (offset + i) as f64 * 0.25 - 2.0;
            let x0 = t;
            let x1 = t * 0.5 + 1.0;
            let x2 = (t * 0.7).sin();
            let x3 = (t * 0.3).cos() + 0.5;
            rows.push(vec![x0, x1, x2, x3]);
            y.push(2.0 * x0 - x1 + 0.5 * x2 * x3 + 1.5);
        }
        (Matrix::from_rows(&rows).unwrap(), y)
    };
    let (x_train, y_train) = make(0, 20);
    let (x_test, y_test) = make(20, 10);
    (x_train, y_train, x_test, y_test)
}

pub fn make_regression_data(n: usize, d: usize) -> (Matrix, Vec<f64>) {
    let mut cols = vec![0.0_f64; n * d];
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let t = (i as f64) * 0.031_25 - 2.0;
        for c in 0..d {
            cols[c * n + i] = (t + (c as f64) * 0.7).sin() * 1.5;
        }
        let x0 = cols[i];
        let x1 = cols[n + i];
        let x2 = cols[2 * n + i];
        y[i] = 1.4 * x0 * x1 - 0.7 * x2 + 0.25 * x0 * x0;
    }
    (Matrix::from_col_major(n, d, cols).unwrap(), y)
}

pub fn make_binary_data(n: usize, d: usize) -> (Matrix, Vec<f64>) {
    let (x, y_cont) = make_regression_data(n, d);
    let y = y_cont
        .into_iter()
        .map(|v| if v >= 0.0 { 1.0 } else { 0.0 })
        .collect();
    (x, y)
}

pub fn make_event(
    first_gen: usize,
    hold_len: usize,
    blocks: Vec<Arc<SlimBlock>>,
    train_fitness: f64,
    test_fitness: Option<f64>,
    train_semantics: Option<Vec<f64>>,
) -> TrajectoryEvent {
    let size = blocks.len();
    let nodes_count = blocks
        .iter()
        .map(|b| b.node_count())
        .sum::<usize>()
        .saturating_add(size.saturating_sub(1));
    let depth = blocks
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let d = b.depth();
            if i == 0 {
                d.saturating_add(size.saturating_sub(1))
            } else {
                d.saturating_add(size.saturating_sub(i))
            }
        })
        .max()
        .unwrap_or(0);
    TrajectoryEvent {
        first_gen,
        hold_len,
        blocks,
        size,
        nodes_count,
        depth,
        train_fitness,
        test_fitness,
        train_semantics,
    }
}

pub fn empty_grid(id: &str, method: MethodKind) -> ExperimentGridSpec {
    ExperimentGridSpec {
        id: id.to_string(),
        description: String::new(),
        datasets: Vec::new(),
        method,
        slim_variants: Vec::new(),
        objectives: Vec::new(),
        imbalance_treatments: Vec::new(),
        sigmas: Vec::new(),
        max_depths: Vec::new(),
        init_depths: Vec::new(),
        clamp_init_depth_to_max: false,
        p_inflates: Vec::new(),
        ms_uppers: Vec::new(),
        split_seeds: Vec::new(),
        model_seeds: Vec::new(),
        pop_size_override: None,
        n_iter_override: None,
        reconstruct_override: None,
        preprocessing_override: None,
        early_stopping_override: None,
    }
}

pub fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{ctx}: expected {expected}, got {actual} (diff {})",
        (actual - expected).abs()
    );
}

pub fn assert_slices_close(actual: &[f64], expected: &[f64], tol: f64, ctx: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{ctx}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{ctx}: index {i}: actual={a}, expected={e}, diff={}",
            (a - e).abs()
        );
    }
}
