use slim_gsgp::classification::{
    average_precision_score, balanced_sigmoid_rmse_scores, brier_score_scores, count_expr_features,
    count_gp_features, count_slim_features, derive_model_seed_31bit, encode_minority_as_one,
    evaluate_binary_classification, evaluate_binary_classification_allow_nonfinite,
    evaluate_binary_classification_at_threshold, evaluate_regression_allow_nonfinite,
    fit_resample_smote, log_loss_scores, optimal_threshold_youden, ordinary_sigmoid_rmse_scores,
    predict_binary_from_scores, random_train_test_split, roc_auc_score, sha256_bytes, sha256_hex,
    stratified_train_test_split, validate_full_run_metrics, validate_regression_run_metrics,
    validate_run_metrics, BinaryMetrics, ClassificationDiagnostics, ConfusionMatrix,
    RegressionMetrics, RunValidationInput, SmoteConfig, StandardScaler, StratifiedSplit,
};
use slim_gsgp::functions::sigmoid;
use slim_gsgp::utils::std_dev;
use slim_gsgp::{
    slim, ExprNode, FunctionOp, GpIndividual, Matrix, SlimBlock, SlimConfig, SlimError,
    SlimIndividual, SlimOperator, SlimVersion,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_file(label: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "slim_gsgp_test_classification_{label}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    dir.join("split.json")
}

fn bin(op: FunctionOp, left: ExprNode, right: ExprNode) -> ExprNode {
    ExprNode::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
    }
}

// ---------------------------------------------------------------------------
// 1. SHA-256 & 31-bit Seed Derivation
// ---------------------------------------------------------------------------

#[test]
fn sha256_matches_nist_official_test_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    // 56-byte input exercises the two-block padding branch (rem.len() >= 56).
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    // 1,000,000 'a' bytes NIST long message vector.
    let million_a = vec![b'a'; 1_000_000];
    assert_eq!(
        sha256_hex(&million_a),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
    // Block padding edge boundaries: 55 bytes (single block), 64 bytes (exact block), 128 bytes.
    assert_eq!(
        sha256_hex(&[b'a'; 55]),
        "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
    );
    assert_eq!(
        sha256_hex(&[b'a'; 64]),
        "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
    );
    assert_eq!(
        sha256_hex(&[b'b'; 128]),
        "70ae1c5307f5250d5cb9e40742ba9613fcdf9b8d9eb6dd393330443b2d5effbd"
    );

    // Byte-array and hex outputs agree byte for byte.
    let bytes = sha256_bytes(b"abc");
    assert_eq!(bytes[0], 0xba);
    assert_eq!(bytes[1], 0x78);
    assert_eq!(bytes[2], 0x16);
    assert_eq!(bytes[3], 0xbf);
    assert_eq!(bytes[31], 0xad);
}

#[test]
fn derive_model_seed_31bit_is_deterministic_and_extracts_top_31_bits() {
    // SHA-256("abc") starts with 0xba7816bf -> >> 1 = 0x5d3c0b5f = 1_564_216_159.
    assert_eq!(derive_model_seed_31bit("abc"), 0x5d3c_0b5f);

    let canonical = r#"{"dataset":"breast_cancer","fold":0,"model":"SLIM+SIG2","rep":1}"#;
    let s1 = derive_model_seed_31bit(canonical);
    let s2 = derive_model_seed_31bit(canonical);
    assert_eq!(s1, s2);
    assert!(s1 < (1u64 << 31));

    let different = r#"{"dataset":"breast_cancer","fold":0,"model":"SLIM+SIG2","rep":2}"#;
    let s3 = derive_model_seed_31bit(different);
    assert!(s3 < (1u64 << 31));
    assert_ne!(s1, s3);

    // Empty string starts with 0xe3b0c442 -> >> 1 = 0x71d86221.
    assert_eq!(derive_model_seed_31bit(""), 0x71d8_6221);
}

// ---------------------------------------------------------------------------
// 2. Binary Classification Metrics & Diagnostics
// ---------------------------------------------------------------------------

#[test]
fn predict_binary_from_scores_uses_strict_gt_zero_boundary() {
    let scores = [-10.0, -1e-15, -0.0, 0.0, 1e-15, 3.5];
    assert_eq!(predict_binary_from_scores(&scores), vec![0, 0, 0, 0, 1, 1]);
}

#[test]
fn confusion_matrix_matches_exact_analytical_metrics() {
    let cm = ConfusionMatrix {
        tp: 3,
        tn: 4,
        fp: 2,
        fn_: 1,
    };
    assert_eq!(cm.total(), 10);
    assert!((cm.sensitivity() - 0.75).abs() < 1e-15);
    assert!((cm.specificity() - (4.0 / 6.0)).abs() < 1e-15);
    assert!((cm.precision() - 0.6).abs() < 1e-15);
    assert!((cm.accuracy() - 0.7).abs() < 1e-15);
    assert!((cm.balanced_accuracy() - 0.5 * (0.75 + 4.0 / 6.0)).abs() < 1e-15);
    assert!((cm.f1() - (6.0 / 9.0)).abs() < 1e-15);
    // Negative-class F1 = 2 * 4 / (8 + 1 + 2) = 8/11 -> macro F1 = 0.5 * (2/3 + 8/11) = 23/33.
    assert!((cm.macro_f1() - (23.0 / 33.0)).abs() < 1e-15);
    // MCC = (3*4 - 2*1) / sqrt(5 * 4 * 6 * 5) = 10 / sqrt(600) = 1 / sqrt(6).
    assert!((cm.mcc() - (1.0 / 6.0_f64.sqrt())).abs() < 1e-15);

    // Degenerate all-negative prediction remains finite with zero precision/f1/mcc.
    let all_zero = ConfusionMatrix {
        tp: 0,
        tn: 6,
        fp: 0,
        fn_: 4,
    };
    assert_eq!(all_zero.sensitivity(), 0.0);
    assert_eq!(all_zero.specificity(), 1.0);
    assert_eq!(all_zero.precision(), 0.0);
    assert_eq!(all_zero.f1(), 0.0);
    assert!((all_zero.macro_f1() - 0.5 * (12.0 / 16.0)).abs() < 1e-15);
    assert_eq!(all_zero.mcc(), 0.0);
    assert!((all_zero.balanced_accuracy() - 0.5).abs() < 1e-15);
}

#[test]
fn roc_auc_and_average_precision_match_analytical_values_including_ties() {
    // Perfect ranking
    let y = [0.0, 0.0, 1.0, 1.0];
    let perfect = [-2.0, -0.5, 0.2, 3.0];
    assert!((roc_auc_score(&y, &perfect).unwrap() - 1.0).abs() < 1e-15);
    assert!((average_precision_score(&y, &perfect).unwrap() - 1.0).abs() < 1e-15);

    // Inverted ranking
    let inverted = [3.0, 1.0, -0.5, -2.0];
    assert!((roc_auc_score(&y, &inverted).unwrap() - 0.0).abs() < 1e-15);
    // Descending thresholds: 3.0 (n=1,tp=0), 1.0 (n=2,tp=0), -0.5 (n=3,tp=1 -> 0.5 * 1/3),
    // -2.0 (n=4,tp=2 -> 0.5 * 2/4 = 0.25) => AP = 1/6 + 1/4 = 5/12.
    assert!((average_precision_score(&y, &inverted).unwrap() - (5.0 / 12.0)).abs() < 1e-15);

    // Constant scores -> ROC AUC = 0.5, AP = prevalence = 2 / 8 = 0.25.
    let y_imb = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    let constant = [0.0; 8];
    assert!((roc_auc_score(&y_imb, &constant).unwrap() - 0.5).abs() < 1e-15);
    assert!((average_precision_score(&y_imb, &constant).unwrap() - 0.25).abs() < 1e-15);

    // Ties: y = [0, 1, 0, 1], scores = [0.1, 0.4, 0.4, 0.8] -> AUC = 0.875, AP = 5/6.
    let y_tie = [0.0, 1.0, 0.0, 1.0];
    let s_tie = [0.1, 0.4, 0.4, 0.8];
    assert!((roc_auc_score(&y_tie, &s_tie).unwrap() - 0.875).abs() < 1e-12);
    assert!((average_precision_score(&y_tie, &s_tie).unwrap() - (5.0 / 6.0)).abs() < 1e-12);

    // Multi-tie case including -0.0 and +0.0 merged into one tie group:
    // AUC = 11/18, AP = 1/6 + 2/5 = 17/30.
    let y_multi = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let s_multi = [-1.0, -0.0, 0.0, 0.0, 2.0, 2.0];
    assert!((roc_auc_score(&y_multi, &s_multi).unwrap() - (11.0 / 18.0)).abs() < 1e-12);
    assert!((average_precision_score(&y_multi, &s_multi).unwrap() - (17.0 / 30.0)).abs() < 1e-12);

    // Imbalanced sample with many ties.
    let y_sk = [
        0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        0.0, 0.0,
    ];
    let s_sk = [
        -2.0, 0.0, 0.0, 0.0, 0.5, 0.5, -0.1, 0.5, 0.2, 1.5, -0.1, 0.2, 0.2, -3.0, 0.0, 0.5, -0.1,
        1.5, -2.0, 0.2,
    ];
    let (m_sk, _) = evaluate_binary_classification(&y_sk, &s_sk, 1.0).unwrap();
    assert!((m_sk.roc_auc - 0.82).abs() < 1e-12);
    assert!((m_sk.average_precision - 0.651_428_571_428_571_5).abs() < 1e-12);
    assert!((m_sk.balanced_accuracy - 0.7).abs() < 1e-12);
    assert!((m_sk.accuracy - 0.65).abs() < 1e-12);
    assert!((m_sk.f1 - (8.0 / 15.0)).abs() < 1e-12);
    assert!((m_sk.macro_f1 - 0.626_666_666_666_666_7).abs() < 1e-12);
    assert!((m_sk.mcc - 0.346_410_161_513_775_46).abs() < 1e-12);
    assert!((m_sk.sensitivity - 0.8).abs() < 1e-12);
    assert!((m_sk.precision - 0.4).abs() < 1e-12);

    // Error cases return SlimError::InvalidInput.
    assert!(matches!(
        roc_auc_score(&[0.0, 1.0], &[0.5]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        roc_auc_score(&[0.0, 1.0], &[0.5, f64::NAN]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        roc_auc_score(&[0.0, 1.0], &[0.5, f64::INFINITY]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        roc_auc_score(&[1.0, 1.0], &[0.1, 0.9]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        roc_auc_score(&[0.0, 0.5], &[0.1, 0.9]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        average_precision_score(&[0.0, 0.0], &[0.1, 0.9]),
        Err(SlimError::InvalidInput(_))
    ));
}

#[test]
fn sigmoid_rmse_and_evaluate_binary_classification_verify_all_fields() {
    let y = [0.0, 0.0, 1.0, 1.0];
    let scores = [-12.0, 0.0, 0.0, 15.0]; // 0.0 -> class 0!
    let sigma = 1.0;

    // Equal class counts -> ordinary == balanced sigmoid RMSE.
    let ord = ordinary_sigmoid_rmse_scores(&y, &scores, sigma).unwrap();
    let bal = balanced_sigmoid_rmse_scores(&y, &scores, sigma).unwrap();
    assert!((ord - bal).abs() < 1e-15);

    // Analytical check against scalar sigmoid.
    let expected_ord = (scores
        .iter()
        .zip(y.iter())
        .map(|(&s, &yt)| {
            let d = sigmoid(sigma * s) - yt;
            d * d
        })
        .sum::<f64>()
        / 4.0)
        .sqrt();
    assert!((ord - expected_ord).abs() < 1e-15);

    // Class replication leaves balanced_sigmoid_rmse_scores invariant.
    let y_rep = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    let s_rep = [-12.0, 0.0, -12.0, 0.0, -12.0, 0.0, 0.0, 15.0];
    let bal_rep = balanced_sigmoid_rmse_scores(&y_rep, &s_rep, sigma).unwrap();
    assert!((bal_rep - bal).abs() < 1e-15);

    // Invalid sigma rejected.
    assert!(ordinary_sigmoid_rmse_scores(&y, &scores, 0.0).is_err());
    assert!(ordinary_sigmoid_rmse_scores(&y, &scores, -1.0).is_err());
    assert!(balanced_sigmoid_rmse_scores(&y, &scores, f64::NAN).is_err());

    // Full evaluate_binary_classification:
    // y = [0, 0, 1, 1], scores = [-12, 0, 0, 15] -> preds = [0, 0, 0, 1]
    // tp=1, tn=2, fp=0, fn_=1
    let (metrics, diag) = evaluate_binary_classification(&y, &scores, sigma).unwrap();
    assert_eq!(
        metrics.confusion,
        ConfusionMatrix {
            tp: 1,
            tn: 2,
            fp: 0,
            fn_: 1
        }
    );
    assert!((metrics.sensitivity - 0.5).abs() < 1e-15);
    assert!((metrics.specificity - 1.0).abs() < 1e-15);
    assert!((metrics.precision - 1.0).abs() < 1e-15);
    assert!((metrics.accuracy - 0.75).abs() < 1e-15);
    assert!((metrics.balanced_accuracy - 0.75).abs() < 1e-15);
    assert!((metrics.f1 - (2.0 / 3.0)).abs() < 1e-15);
    assert!((metrics.ordinary_rmse - ord).abs() < 1e-15);
    assert!((metrics.balanced_rmse - bal).abs() < 1e-15);
    assert!(!diag.single_class);
    // Saturated scores with |1.0 * score| > 10.0: -12.0 and 15.0 -> 2/4 = 0.5.
    assert!((diag.sigmoid_saturation_share - 0.5).abs() < 1e-15);

    // Exact |sigma * score| == 10.0 is NOT counted as > 10.0; all-negative triggers single_class.
    let (_, diag_edge) = evaluate_binary_classification(&[0.0, 1.0], &[-10.0, -5.0], 1.0).unwrap();
    assert!(diag_edge.single_class);
    assert_eq!(diag_edge.sigmoid_saturation_share, 0.0);

    // Zero sensitivity with mixed predictions (one FP, one TN, one FN) is not single_class.
    let (m_mixed, diag_mixed) =
        evaluate_binary_classification(&[0.0, 1.0, 0.0], &[5.0, -5.0, -5.0], 1.0).unwrap();
    assert_eq!(m_mixed.sensitivity, 0.0);
    assert!(!diag_mixed.single_class);
}

// ---------------------------------------------------------------------------
// 3. Section 9 Run Validity Checker (INVALID_METRICS)
// ---------------------------------------------------------------------------

#[test]
fn validate_run_metrics_passes_valid_run_and_catches_all_six_failure_modes() {
    let y = [0.0, 0.0, 1.0, 1.0];
    let scores = [-1.5, 0.0, 0.5, 2.0];
    let saved_preds = predict_binary_from_scores(&scores);
    assert_eq!(saved_preds, vec![0, 0, 1, 1]);
    let (metrics, _) = evaluate_binary_classification(&y, &scores, 1.0).unwrap();

    let base_input = RunValidationInput {
        metrics: &metrics,
        raw_scores: &scores,
        saved_predictions: &saved_preds,
        n_test: 4,
        reloaded_predictions: Some(&saved_preds),
        last_generation: Some(50),
        expected_generations: Some(50),
        early_stopped: false,
    };
    let ok_report = validate_run_metrics(&base_input);
    assert!(
        ok_report.valid,
        "unexpected failures: {:?}",
        ok_report.failures
    );
    assert!(ok_report.failures.is_empty());

    // Failure 1a: non-finite metric.
    let mut bad_m = metrics.clone();
    bad_m.roc_auc = f64::NAN;
    let r1a = validate_run_metrics(&RunValidationInput {
        metrics: &bad_m,
        ..base_input
    });
    assert!(!r1a.valid);
    assert!(r1a.failures.iter().any(|f| f.contains("roc_auc")));

    // Failure 1b: non-finite raw score.
    let bad_scores = [-1.5, f64::INFINITY, 0.5, 2.0];
    let bad_score_preds = predict_binary_from_scores(&bad_scores);
    let r1b = validate_run_metrics(&RunValidationInput {
        raw_scores: &bad_scores,
        saved_predictions: &bad_score_preds,
        reloaded_predictions: Some(&bad_score_preds),
        ..base_input
    });
    assert!(!r1b.valid);
    assert!(r1b.failures.iter().any(|f| f.contains("raw_scores")));

    // Failure 2: confusion.total() != n_test.
    let r2 = validate_run_metrics(&RunValidationInput {
        n_test: 5,
        ..base_input
    });
    assert!(!r2.valid);
    assert!(r2.failures.iter().any(|f| f.contains("confusion.total()")));

    // Failure 3: |balanced_accuracy - 0.5 * (sensitivity + specificity)| > 1e-12.
    let mut bad_ba = metrics.clone();
    bad_ba.balanced_accuracy += 1e-11;
    let r3 = validate_run_metrics(&RunValidationInput {
        metrics: &bad_ba,
        ..base_input
    });
    assert!(!r3.valid);
    assert!(r3.failures.iter().any(|f| f.contains("balanced_accuracy")));

    // Tolerance boundary <= 1e-12 passes.
    let mut tiny_drift_ba = metrics.clone();
    tiny_drift_ba.balanced_accuracy += 1e-13;
    let r3_ok = validate_run_metrics(&RunValidationInput {
        metrics: &tiny_drift_ba,
        ..base_input
    });
    assert!(r3_ok.valid);

    // Failure 4: saved_predictions disagrees with strict score > 0.0 (exact 0.0 saved as 1).
    let wrong_preds = [0u8, 1u8, 1u8, 1u8];
    let r4 = validate_run_metrics(&RunValidationInput {
        saved_predictions: &wrong_preds,
        reloaded_predictions: Some(&wrong_preds),
        ..base_input
    });
    assert!(!r4.valid);
    assert!(r4.failures.iter().any(|f| f.contains("saved_predictions")));

    // Failure 5: reloaded_predictions != saved_predictions.
    let drifted_reload = [0u8, 0u8, 0u8, 1u8];
    let r5 = validate_run_metrics(&RunValidationInput {
        reloaded_predictions: Some(&drifted_reload),
        ..base_input
    });
    assert!(!r5.valid);
    assert!(r5
        .failures
        .iter()
        .any(|f| f.contains("reloaded_predictions")));

    // Failure 6: expected_generations != last_generation (mismatch and None).
    let r6_mismatch = validate_run_metrics(&RunValidationInput {
        last_generation: Some(49),
        expected_generations: Some(50),
        ..base_input
    });
    assert!(!r6_mismatch.valid);
    assert!(r6_mismatch
        .failures
        .iter()
        .any(|f| f.contains("last_generation")));

    let r6_none = validate_run_metrics(&RunValidationInput {
        last_generation: None,
        expected_generations: Some(50),
        ..base_input
    });
    assert!(!r6_none.valid);
    assert!(r6_none
        .failures
        .iter()
        .any(|f| f.contains("last_generation")));

    // Multiple simultaneous failures are all collected rather than short-circuiting.
    let r_multi = validate_run_metrics(&RunValidationInput {
        metrics: &bad_ba,
        n_test: 99,
        saved_predictions: &wrong_preds,
        reloaded_predictions: Some(&drifted_reload),
        last_generation: Some(10),
        expected_generations: Some(50),
        ..base_input
    });
    assert!(!r_multi.valid);
    assert_eq!(r_multi.failures.len(), 5);
}

#[test]
fn evaluate_allow_nonfinite_and_validate_full_run_metrics_cover_invalid_metrics_paths() {
    let y = [0.0, 0.0, 1.0, 1.0];
    let finite_scores = [-1.5, 0.0, 0.5, 2.0];

    // On finite scores, allow_nonfinite matches evaluate_binary_classification bit-for-bit.
    let exact = evaluate_binary_classification(&y, &finite_scores, 1.0).unwrap();
    let via_allow =
        evaluate_binary_classification_allow_nonfinite(&y, &finite_scores, 1.0).unwrap();
    assert_eq!(via_allow, exact);

    // Non-finite scores (NaN and +Inf) return Ok with NaN ranking/RMSE/saturation metrics
    // and lossless JSON roundtrip, then fail Section 9 validation cleanly.
    let bad_scores = [-1.0, f64::NAN, f64::INFINITY, 2.0];
    let saved_preds = predict_binary_from_scores(&bad_scores);
    assert_eq!(saved_preds, vec![0, 0, 1, 1]);

    let (nf_metrics, nf_diag) =
        evaluate_binary_classification_allow_nonfinite(&y, &bad_scores, 1.0).unwrap();
    assert_eq!(
        nf_metrics.confusion,
        ConfusionMatrix {
            tp: 2,
            tn: 2,
            fp: 0,
            fn_: 0,
        }
    );
    assert_eq!(nf_metrics.balanced_accuracy, 1.0);
    assert!(nf_metrics.roc_auc.is_nan());
    assert!(nf_metrics.average_precision.is_nan());
    assert!(nf_metrics.ordinary_rmse.is_nan());
    assert!(nf_metrics.balanced_rmse.is_nan());
    assert!(nf_metrics.log_loss.is_nan());
    assert!(nf_metrics.brier_score.is_nan());
    assert!(!nf_diag.single_class);
    assert!(nf_diag.sigmoid_saturation_share.is_nan());

    // Lossless serde roundtrip for NaN-bearing BinaryMetrics & ClassificationDiagnostics.
    let m_json = serde_json::to_string(&nf_metrics).unwrap();
    let m_back: BinaryMetrics = serde_json::from_str(&m_json).unwrap();
    assert!(m_back.roc_auc.is_nan());
    assert!(m_back.average_precision.is_nan());
    assert!(m_back.ordinary_rmse.is_nan());
    assert!(m_back.balanced_rmse.is_nan());
    assert!(m_back.log_loss.is_nan());
    assert!(m_back.brier_score.is_nan());
    assert_eq!(m_back.balanced_accuracy, 1.0);

    let d_json = serde_json::to_string(&nf_diag).unwrap();
    let d_back: ClassificationDiagnostics = serde_json::from_str(&d_json).unwrap();
    assert!(!d_back.single_class);
    assert!(d_back.sigmoid_saturation_share.is_nan());

    // Structural errors (bad sigma, mismatched length, single-class y) still return Err.
    assert!(evaluate_binary_classification_allow_nonfinite(&y, &bad_scores, 0.0).is_err());
    assert!(evaluate_binary_classification_allow_nonfinite(&y, &[1.0, 2.0], 1.0).is_err());
    assert!(evaluate_binary_classification_allow_nonfinite(&[0.0; 4], &bad_scores, 1.0).is_err());

    // validate_run_metrics flags non-finite metrics + raw_scores as INVALID_METRICS.
    let nf_report = validate_run_metrics(&RunValidationInput {
        metrics: &nf_metrics,
        raw_scores: &bad_scores,
        saved_predictions: &saved_preds,
        n_test: 4,
        reloaded_predictions: Some(&saved_preds),
        last_generation: Some(10),
        expected_generations: Some(10),
        early_stopped: false,
    });
    assert!(!nf_report.valid);
    assert!(nf_report.failures.iter().any(|f| f.contains("roc_auc")));
    assert!(nf_report.failures.iter().any(|f| f.contains("raw_scores")));

    // validate_full_run_metrics passes when test, train, and per_gen invariants all hold.
    let (train_metrics, _) = evaluate_binary_classification(&y, &finite_scores, 1.0).unwrap();
    let (test_metrics, _) = evaluate_binary_classification(&y, &finite_scores, 1.0).unwrap();
    let finite_preds = predict_binary_from_scores(&finite_scores);
    let test_input = RunValidationInput {
        metrics: &test_metrics,
        raw_scores: &finite_scores,
        saved_predictions: &finite_preds,
        n_test: 4,
        reloaded_predictions: Some(&finite_preds),
        last_generation: Some(50),
        expected_generations: Some(50),
        early_stopped: false,
    };
    let full_ok = validate_full_run_metrics(
        &test_input,
        Some(&train_metrics),
        Some(&finite_scores),
        Some(true),
        Some(51),
    );
    assert!(full_ok.valid, "unexpected failures: {:?}", full_ok.failures);

    // Failures in train_metrics, train_scores, per_gen_finite, and per_gen_row_count are caught.
    let mut bad_train_metrics = train_metrics.clone();
    bad_train_metrics.ordinary_rmse = f64::INFINITY;
    let bad_train_scores = [-1.0, 0.0, f64::NEG_INFINITY, 2.0];
    let full_bad = validate_full_run_metrics(
        &test_input,
        Some(&bad_train_metrics),
        Some(&bad_train_scores),
        Some(false),
        Some(50), // expected 51 rows for generations 0..=50
    );
    assert!(!full_bad.valid);
    assert_eq!(full_bad.failures.len(), 4);
    assert!(full_bad
        .failures
        .iter()
        .any(|f| f.contains("train_metrics 'ordinary_rmse'")));
    assert!(full_bad.failures.iter().any(|f| f.contains("train_scores")));
    assert!(full_bad
        .failures
        .iter()
        .any(|f| f.contains("per_gen log contains non-finite")));
    assert!(full_bad
        .failures
        .iter()
        .any(|f| f.contains("per_gen_row_count")));
}

// ---------------------------------------------------------------------------
// 4. Data Preprocessing (Zero Leakage)
// ---------------------------------------------------------------------------

#[test]
fn encode_minority_as_one_handles_flip_no_flip_tie_and_rejects_invalid() {
    // Majority is 1 (4 ones, 2 zeros) -> must flip so original 0 becomes 1.0.
    let (enc_flip, meta_flip) = encode_minority_as_one(&[1.0, 1.0, 0.0, 1.0, 0.0, 1.0]).unwrap();
    assert_eq!(enc_flip, vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
    assert!(meta_flip.flipped);
    assert_eq!(meta_flip.original_minority_label, 0);
    assert_eq!(meta_flip.original_majority_label, 1);
    assert_eq!(meta_flip.n_minority, 2);
    assert_eq!(meta_flip.n_majority, 4);

    // Majority is 0 -> no flip.
    let (enc_keep, meta_keep) = encode_minority_as_one(&[0.0, 0.0, 0.0, 1.0]).unwrap();
    assert_eq!(enc_keep, vec![0.0, 0.0, 0.0, 1.0]);
    assert!(!meta_keep.flipped);
    assert_eq!(meta_keep.original_minority_label, 1);
    assert_eq!(meta_keep.original_majority_label, 0);
    assert_eq!(meta_keep.n_minority, 1);
    assert_eq!(meta_keep.n_majority, 3);

    // Exact tie -> original 1 stays 1.0 (not flipped).
    let (enc_tie, meta_tie) = encode_minority_as_one(&[0.0, 1.0, 0.0, 1.0]).unwrap();
    assert_eq!(enc_tie, vec![0.0, 1.0, 0.0, 1.0]);
    assert!(!meta_tie.flipped);
    assert_eq!(meta_tie.original_minority_label, 1);
    assert_eq!(meta_tie.original_majority_label, 0);
    assert_eq!(meta_tie.n_minority, 2);
    assert_eq!(meta_tie.n_majority, 2);

    // Reject invalid inputs.
    assert!(encode_minority_as_one(&[]).is_err());
    assert!(encode_minority_as_one(&[0.0, 0.0, 0.0]).is_err());
    assert!(encode_minority_as_one(&[1.0, 1.0]).is_err());
    assert!(encode_minority_as_one(&[0.0, 1.0, 2.0]).is_err());
    assert!(encode_minority_as_one(&[0.0, 0.5, 1.0]).is_err());
    assert!(encode_minority_as_one(&[0.0, f64::NAN, 1.0]).is_err());
}

#[test]
fn stratified_split_preserves_ratio_is_deterministic_and_roundtrips_json() {
    // 80 zeros and 20 ones -> 25% test should yield 20 zeros + 5 ones in test.
    let mut y = vec![0.0; 80];
    y.extend(vec![1.0; 20]);

    let split_a = stratified_train_test_split("demo_ds", &y, 0.25, 12345).unwrap();
    let split_b = stratified_train_test_split("demo_ds", &y, 0.25, 12345).unwrap();
    let split_c = stratified_train_test_split("demo_ds", &y, 0.25, 99999).unwrap();

    assert_eq!(split_a, split_b);
    assert_ne!(split_a.test_indices, split_c.test_indices);
    assert_ne!(split_a.split_hash, split_c.split_hash);
    assert_eq!(split_a.split_hash.len(), 64);
    assert!(split_a.verify_split().is_ok());

    let test_pos = split_a
        .test_indices
        .iter()
        .filter(|&&i| y[i] == 1.0)
        .count();
    let test_neg = split_a.test_indices.len() - test_pos;
    let train_pos = split_a
        .train_indices
        .iter()
        .filter(|&&i| y[i] == 1.0)
        .count();
    let train_neg = split_a.train_indices.len() - train_pos;

    assert_eq!((test_neg, test_pos), (20, 5));
    assert_eq!((train_neg, train_pos), (60, 15));

    // Tiny minority (2 samples) with small test_fraction still puts 1 in train and 1 in test.
    let y_tiny = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    let tiny_split = stratified_train_test_split("tiny", &y_tiny, 0.1, 7).unwrap();
    let tiny_test_pos = tiny_split
        .test_indices
        .iter()
        .filter(|&&i| y_tiny[i] == 1.0)
        .count();
    let tiny_train_pos = tiny_split
        .train_indices
        .iter()
        .filter(|&&i| y_tiny[i] == 1.0)
        .count();
    assert_eq!(tiny_test_pos, 1);
    assert_eq!(tiny_train_pos, 1);

    // JSON save/load roundtrip.
    let path = temp_file("stratified_roundtrip");
    split_a.save_to_file(&path).unwrap();
    let loaded = StratifiedSplit::load_from_file(&path).unwrap();
    assert_eq!(loaded, split_a);

    // Corrupted JSON split on disk fails verification during load_from_file.
    let mut bad_json_split = split_a.clone();
    bad_json_split.test_indices.pop();
    fs::write(&path, serde_json::to_string(&bad_json_split).unwrap()).unwrap();
    assert!(StratifiedSplit::load_from_file(&path).is_err());
    let _ = fs::remove_dir_all(path.parent().unwrap());

    // verify_split rejects overlap, duplicates, missing index, and out-of-bounds.
    let mut bad_overlap = split_a.clone();
    bad_overlap.test_indices.push(bad_overlap.train_indices[0]);
    assert!(bad_overlap.verify_split().is_err());

    let mut bad_missing = split_a.clone();
    bad_missing.test_indices.pop();
    assert!(bad_missing.verify_split().is_err());

    let mut bad_oob = split_a.clone();
    bad_oob.test_indices[0] = bad_oob.n_samples;
    assert!(bad_oob.verify_split().is_err());

    // A corrupt n_samples is rejected before it can size an allocation.
    let mut bad_n = split_a.clone();
    bad_n.n_samples = usize::MAX;
    assert!(bad_n.verify_split().is_err());

    // Tampered split_hash or swapped indices with stale hash are rejected by verify_split & load_from_file.
    let mut bad_hash = split_a.clone();
    bad_hash.split_hash = "0".repeat(64);
    assert!(matches!(
        bad_hash.verify_split(),
        Err(SlimError::InvalidInput(_))
    ));

    let mut swapped_stale_hash = split_a.clone();
    std::mem::swap(
        &mut swapped_stale_hash.train_indices[0],
        &mut swapped_stale_hash.test_indices[0],
    );
    assert!(matches!(
        swapped_stale_hash.verify_split(),
        Err(SlimError::InvalidInput(_))
    ));

    let tamper_path = temp_file("stratified_tamper_hash");
    fs::create_dir_all(tamper_path.parent().unwrap()).unwrap();
    fs::write(&tamper_path, serde_json::to_string(&bad_hash).unwrap()).unwrap();
    assert!(matches!(
        StratifiedSplit::load_from_file(&tamper_path),
        Err(SlimError::InvalidInput(_))
    ));
    let _ = fs::remove_dir_all(tamper_path.parent().unwrap());

    // Invalid inputs rejected.
    assert!(stratified_train_test_split("bad", &y, 0.0, 1).is_err());
    assert!(stratified_train_test_split("bad", &y, 1.0, 1).is_err());
    assert!(stratified_train_test_split("bad", &[0.0, 0.0, 1.0], 0.5, 1).is_err());
}

#[test]
fn standard_scaler_fits_train_only_handles_zero_variance_and_prevents_leakage() {
    // Column 0: non-constant [10, 20, 30, 40] -> mean=25, pop std=sqrt(125).
    // Column 1: non-dyadic constant [0.3, 0.3, 0.3, 0.3] -> mean=0.3, std=1.0 -> transforms to exact 0.0.
    let x_train = Matrix::from_rows(&[
        vec![10.0, 0.3],
        vec![20.0, 0.3],
        vec![30.0, 0.3],
        vec![40.0, 0.3],
    ])
    .unwrap();

    let scaler = StandardScaler::fit(&x_train).unwrap();
    assert!((scaler.means[0] - 25.0).abs() < 1e-12);
    assert!((scaler.stds[0] - 125.0_f64.sqrt()).abs() < 1e-12);
    assert_eq!(scaler.means[1], 0.3);
    assert_eq!(scaler.stds[1], 1.0);

    let z_train = scaler.transform(&x_train).unwrap();
    let mean0 = z_train.col(0).iter().sum::<f64>() / z_train.n_rows() as f64;
    let std0 = std_dev(z_train.col(0));
    assert!(mean0.abs() < 1e-12);
    assert!((std0 - 1.0).abs() < 1e-12);
    assert_eq!(z_train.col(1), &[0.0, 0.0, 0.0, 0.0]);

    // Zero leakage: transforming shifted test data uses train stats, not test stats.
    let x_test = Matrix::from_rows(&[vec![100.0, 2.3], vec![200.0, 0.3]]).unwrap();
    let z_test = scaler.transform(&x_test).unwrap();
    assert!((z_test.get(0, 0) - (100.0 - 25.0) / 125.0_f64.sqrt()).abs() < 1e-12);
    assert!((z_test.get(1, 0) - (200.0 - 25.0) / 125.0_f64.sqrt()).abs() < 1e-12);
    assert!((z_test.get(0, 1) - 2.0).abs() < 1e-12);
    assert_eq!(z_test.get(1, 1), 0.0);

    // Single-row matrix has zero variance in every column -> maps to 0.0 without NaN.
    let x_single = Matrix::from_rows(&[vec![42.0, -7.5]]).unwrap();
    let scaler_single = StandardScaler::fit(&x_single).unwrap();
    assert_eq!(scaler_single.stds, vec![1.0, 1.0]);
    let z_single = scaler_single.transform(&x_single).unwrap();
    assert_eq!(z_single.to_rows(), vec![vec![0.0, 0.0]]);

    // Shape mismatch and non-finite inputs rejected.
    let x_wrong_cols = Matrix::from_rows(&[vec![1.0, 2.0, 3.0]]).unwrap();
    assert!(matches!(
        scaler.transform(&x_wrong_cols),
        Err(SlimError::ShapeMismatch { .. })
    ));
    let x_nan = Matrix::from_rows(&[vec![f64::NAN, 1.0]]).unwrap();
    assert!(StandardScaler::fit(&x_nan).is_err());
    assert!(scaler.transform(&x_nan).is_err());
}

#[test]
fn smote_balances_deterministically_clamps_k_and_stays_inside_minority_box() {
    // 8 majority (class 0) around [-10, -10] and 3 minority (class 1) inside [1..3] x [5..9].
    let x_train = Matrix::from_rows(&[
        vec![-10.0, -10.0],
        vec![-9.0, -11.0],
        vec![-11.0, -9.0],
        vec![-10.5, -10.5],
        vec![-8.0, -12.0],
        vec![-12.0, -8.0],
        vec![-9.5, -9.5],
        vec![-10.2, -10.8],
        vec![1.0, 5.0],
        vec![2.0, 7.0],
        vec![3.0, 9.0],
    ])
    .unwrap();
    let y_train = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];

    // Default k_neighbors = 5 exceeds n_minority - 1 = 2 and must clamp cleanly to 2.
    let cfg = SmoteConfig {
        seed: 74,
        ..SmoteConfig::default()
    };
    assert_eq!(cfg.k_neighbors, 5);

    let (x1, y1) = fit_resample_smote(&x_train, &y_train, cfg).unwrap();
    let (x2, y2) = fit_resample_smote(&x_train, &y_train, cfg).unwrap();
    let (x3, _y3) = fit_resample_smote(
        &x_train,
        &y_train,
        SmoteConfig {
            k_neighbors: 5,
            seed: 99,
        },
    )
    .unwrap();

    // Deterministic repeatability & seed sensitivity.
    assert_eq!(x1, x2);
    assert_eq!(y1, y2);
    assert_ne!(x1, x3);

    // Balanced counts: n_pos == n_neg == n_majority == 8 -> 16 rows total.
    assert_eq!(x1.n_rows(), 16);
    assert_eq!(y1.len(), 16);
    let n_pos = y1.iter().filter(|&&v| v == 1.0).count();
    let n_neg = y1.iter().filter(|&&v| v == 0.0).count();
    assert_eq!(n_pos, 8);
    assert_eq!(n_neg, 8);

    // Original rows preserved verbatim in prefix.
    for r in 0..x_train.n_rows() {
        assert_eq!(y1[r], y_train[r]);
        for c in 0..x_train.n_cols() {
            assert_eq!(x1.get(r, c), x_train.get(r, c));
        }
    }

    // Every synthetic minority sample lies strictly inside the minority bounding box [1,3] x [5,9].
    for (r, &label) in y1
        .iter()
        .enumerate()
        .take(x1.n_rows())
        .skip(x_train.n_rows())
    {
        assert_eq!(label, 1.0);
        let f0 = x1.get(r, 0);
        let f1 = x1.get(r, 1);
        assert!((1.0..=3.0).contains(&f0), "f0={f0} outside [1, 3]");
        assert!((5.0..=9.0).contains(&f1), "f1={f1} outside [5, 9]");
    }

    // Also works when class 0 is minority and when classes are already balanced.
    let y_class0_min = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let (x_c0, y_c0) = fit_resample_smote(&x_train, &y_class0_min, cfg).unwrap();
    assert_eq!(x_c0.n_rows(), 16);
    assert_eq!(y_c0.iter().filter(|&&v| v == 0.0).count(), 8);
    assert_eq!(y_c0.iter().filter(|&&v| v == 1.0).count(), 8);

    let (x_bal, y_bal) = fit_resample_smote(&x1, &y1, cfg).unwrap();
    assert_eq!(x_bal, x1);
    assert_eq!(y_bal, y1);

    // Smallest valid minority (n_minority == 2) clamps k_neighbors=5 -> 1.
    let x_min2 = Matrix::from_rows(&[
        vec![0.0, 0.0],
        vec![0.1, 0.2],
        vec![0.2, 0.1],
        vec![0.3, 0.3],
        vec![10.0, 20.0],
        vec![14.0, 28.0],
    ])
    .unwrap();
    let y_min2 = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    let (xm, ym) = fit_resample_smote(&x_min2, &y_min2, SmoteConfig::default()).unwrap();
    assert_eq!(xm.n_rows(), 8);
    assert_eq!(ym.iter().filter(|&&v| v == 1.0).count(), 4);
    for r in 6..8 {
        let f0 = xm.get(r, 0);
        let f1 = xm.get(r, 1);
        assert!((10.0..=14.0).contains(&f0));
        assert!((20.0..=28.0).contains(&f1));
        // Lies on segment (10,20)--(14,28), so f1 == 2 * f0.
        assert!((f1 - 2.0 * f0).abs() < 1e-12);
    }

    // Rejects n_minority < 2, single class, and shape mismatch.
    assert!(fit_resample_smote(&x_min2, &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0], cfg).is_err());
    assert!(fit_resample_smote(&x_min2, &[0.0; 6], cfg).is_err());
    assert!(matches!(
        fit_resample_smote(&x_min2, &[0.0, 1.0], cfg),
        Err(SlimError::ShapeMismatch { .. })
    ));
}

#[test]
fn smote_overflow_distance_tiers_preserve_1e100_closer_than_1e160() {
    // Two well-separated minority clusters across the sqrt(f64::MAX) (~1.34e154) overflow boundary:
    //   Cluster A: 0.0 and 1e100          (L2 = 1e100 -> Tier 0 sum_sq = 1e200)
    //   Cluster B: -1e160 and -1.01e160   (L2 = 1e158 -> Tier 1 rescaled_l2 = 1e158)
    // Cross-cluster distance is >= 1e160 (Tier 1 rescaled_l2 = 1e160).
    // With k_neighbors = 1, every point's nearest neighbor MUST stay within its own cluster
    // (1e100 < 1e160 and 1e158 < 1e160), so NO synthetic point may fall in the gap (-1e160, 0.0).
    let mut rows: Vec<Vec<f64>> = (0..40).map(|i| vec![(i as f64) * 0.1]).collect();
    rows.push(vec![0.0]);
    rows.push(vec![1e100]);
    rows.push(vec![-1e160]);
    rows.push(vec![-1.01e160]);

    let mut y = vec![0.0; 40];
    y.extend_from_slice(&[1.0, 1.0, 1.0, 1.0]);

    let x_train = Matrix::from_rows(&rows).unwrap();
    let (x_res, y_res) = fit_resample_smote(
        &x_train,
        &y,
        SmoteConfig {
            k_neighbors: 1,
            seed: 42,
        },
    )
    .unwrap();

    assert_eq!(x_res.n_rows(), 80);
    let mut in_cluster_a = 0usize;
    let mut in_cluster_b = 0usize;
    for (r, &label) in y_res.iter().enumerate().skip(x_train.n_rows()) {
        assert_eq!(label, 1.0);
        let v = x_res.get(r, 0);
        assert!(v.is_finite());
        if (0.0..=1e100).contains(&v) {
            in_cluster_a += 1;
        } else if (-1.01e160..=-1e160).contains(&v) {
            in_cluster_b += 1;
        } else {
            panic!("synthetic sample {v:e} crossed clusters (inverted 1e100 vs 1e160 ordering)");
        }
    }
    assert!(in_cluster_a > 0 && in_cluster_b > 0);
}

// ---------------------------------------------------------------------------
// 5. Fast Raw Feature Occurrence Counters (No Algebraic Simplification)
// ---------------------------------------------------------------------------

#[test]
fn feature_counters_handle_deep_trees_slim_blocks_gp_and_errors() {
    // Deep ExprNode (depth 251) verifying iterative stack safety and raw (unsimplified) counting.
    let mut deep = ExprNode::Terminal(0);
    for step in 0..250 {
        let leaf = if step % 3 == 0 {
            ExprNode::Terminal(1)
        } else if step % 3 == 1 {
            ExprNode::Terminal(2)
        } else {
            ExprNode::Constant(0.0)
        };
        deep = bin(FunctionOp::Subtract, deep, leaf);
    }
    // step in 0..250: 0..249 -> count of mod3==0 is 84 (0,3,...,249), mod3==1 is 83, mod3==2 is 83.
    let counts = count_expr_features(&deep, 4).unwrap();
    assert_eq!(counts, vec![1, 84, 83, 0]);

    // No algebraic simplification: (x0 - x0) + (0.0 * x1) counts x0 twice and x1 once.
    let unsimplified = bin(
        FunctionOp::Add,
        bin(
            FunctionOp::Subtract,
            ExprNode::Terminal(0),
            ExprNode::Terminal(0),
        ),
        bin(
            FunctionOp::Multiply,
            ExprNode::Constant(0.0),
            ExprNode::Terminal(1),
        ),
    );
    assert_eq!(
        count_expr_features(&unsimplified, 3).unwrap(),
        vec![2, 1, 0]
    );

    // Out-of-bounds terminal returns SlimError::InvalidInput.
    assert!(matches!(
        count_expr_features(&ExprNode::Terminal(3), 3),
        Err(SlimError::InvalidInput(_))
    ));

    // GpIndividual counter delegates to underlying expression tree.
    let gp_ind = GpIndividual::from_expr(unsimplified.clone());
    assert_eq!(count_gp_features(&gp_ind, 3).unwrap(), vec![2, 1, 0]);
    assert!(matches!(
        count_gp_features(&gp_ind, 1),
        Err(SlimError::InvalidInput(_))
    ));

    // SlimIndividual across Base + TwoTreeDelta blocks.
    let slim_two = SlimIndividual::try_from_blocks(
        SlimVersion::PlusSig2,
        vec![
            SlimBlock::Base(bin(
                FunctionOp::Add,
                ExprNode::Terminal(0),
                ExprNode::Terminal(2),
            )),
            SlimBlock::TwoTreeDelta {
                tree1: bin(
                    FunctionOp::Multiply,
                    ExprNode::Terminal(1),
                    ExprNode::Terminal(2),
                ),
                tree2: ExprNode::Terminal(0),
                ms: 0.25,
                operator: SlimOperator::Sum,
            },
        ],
    )
    .unwrap();
    assert_eq!(count_slim_features(&slim_two, 4).unwrap(), vec![2, 1, 2, 0]);

    // SlimIndividual with OneTreeDelta block.
    let slim_one = SlimIndividual::try_from_blocks(
        SlimVersion::PlusSig1,
        vec![
            SlimBlock::Base(ExprNode::Terminal(1)),
            SlimBlock::OneTreeDelta {
                tree: bin(
                    FunctionOp::Divide,
                    ExprNode::Terminal(1),
                    ExprNode::Constant(2.0),
                ),
                ms: 0.5,
                operator: SlimOperator::Sum,
                sigmoid: true,
            },
        ],
    )
    .unwrap();
    assert_eq!(count_slim_features(&slim_one, 3).unwrap(), vec![0, 2, 0]);

    // SlimIndividual built with reconstruct = false has blocks == None -> PredictionUnavailable.
    let x = Matrix::from_rows(&[
        vec![1.0, 2.0],
        vec![2.0, 3.0],
        vec![3.0, 4.0],
        vec![4.0, 5.0],
    ])
    .unwrap();
    let y = vec![3.0, 5.0, 7.0, 9.0];
    let cfg = SlimConfig {
        pop_size: 8,
        n_iter: 2,
        reconstruct: false,
        seed: 7,
        ..SlimConfig::default()
    };
    let no_blocks = slim(&x, &y, None, None, &cfg).unwrap();
    assert!(no_blocks.blocks.is_none());
    assert!(matches!(
        count_slim_features(&no_blocks, 2),
        Err(SlimError::PredictionUnavailable(_))
    ));
}

// ---------------------------------------------------------------------------
// 6. General Random Splits & Regression Metrics / Validation
// ---------------------------------------------------------------------------

#[test]
fn random_train_test_split_is_deterministic_valid_clamped_and_roundtrips_json() {
    let split_a = random_train_test_split("housing", 100, 0.3, 42).unwrap();
    let split_b = random_train_test_split("housing", 100, 0.3, 42).unwrap();
    let split_c = random_train_test_split("housing", 100, 0.3, 99).unwrap();

    assert_eq!(split_a, split_b);
    assert_ne!(split_a.test_indices, split_c.test_indices);
    assert_ne!(split_a.split_hash, split_c.split_hash);
    assert_eq!(split_a.dataset, "housing");
    assert_eq!(split_a.split_seed, 42);
    assert_eq!(split_a.n_samples, 100);
    assert_eq!(split_a.test_indices.len(), 30);
    assert_eq!(split_a.train_indices.len(), 70);
    assert_eq!(split_a.split_hash.len(), 64);
    assert!(split_a.test_indices.windows(2).all(|w| w[0] < w[1]));
    assert!(split_a.train_indices.windows(2).all(|w| w[0] < w[1]));
    assert!(split_a.verify_split().is_ok());

    // Extreme fractions clamp to 1..=(n_samples - 1).
    let tiny_test = random_train_test_split("tiny", 5, 0.01, 7).unwrap();
    assert_eq!(tiny_test.test_indices.len(), 1);
    assert_eq!(tiny_test.train_indices.len(), 4);
    assert!(tiny_test.verify_split().is_ok());

    let huge_test = random_train_test_split("tiny", 5, 0.99, 7).unwrap();
    assert_eq!(huge_test.test_indices.len(), 4);
    assert_eq!(huge_test.train_indices.len(), 1);
    assert!(huge_test.verify_split().is_ok());

    // Minimal valid n_samples == 2.
    let min_split = random_train_test_split("pair", 2, 0.5, 1).unwrap();
    assert_eq!(min_split.test_indices.len(), 1);
    assert_eq!(min_split.train_indices.len(), 1);
    assert!(min_split.verify_split().is_ok());

    // JSON roundtrip via StratifiedSplit file helpers.
    let path = temp_file("random_split_roundtrip");
    split_a.save_to_file(&path).unwrap();
    let loaded = StratifiedSplit::load_from_file(&path).unwrap();
    assert_eq!(loaded, split_a);
    let _ = fs::remove_dir_all(path.parent().unwrap());

    // Invalid arguments return SlimError::InvalidInput.
    assert!(matches!(
        random_train_test_split("", 10, 0.3, 42),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        random_train_test_split("   ", 10, 0.3, 42),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        random_train_test_split("ds", 1, 0.3, 42),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        random_train_test_split("ds", 0, 0.3, 42),
        Err(SlimError::InvalidInput(_))
    ));
    for bad_frac in [0.0, -0.1, 1.0, 1.5, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(
                random_train_test_split("ds", 10, bad_frac, 42),
                Err(SlimError::InvalidInput(_))
            ),
            "expected error for test_fraction={bad_frac:?}"
        );
    }
}

#[test]
fn regression_metrics_evaluate_roundtrip_and_validate_cover_all_paths() {
    let y_true = [1.0, 2.0, 3.0, 4.0];
    let y_pred = [1.5, 2.5, 2.5, 3.5];

    // Exact analytical check: residuals = [-0.5, -0.5, 0.5, 0.5]
    // mse = 0.25, rmse = 0.5, mae = 0.5
    // round_ties_even(y_pred) = [2.0, 2.0, 2.0, 4.0] -> |diff| = [1.0, 0.0, 1.0, 0.0] -> mae_int = 0.5
    // ss_res = 1.0, mean(y_true) = 2.5, ss_tot = 2.25 + 0.25 + 0.25 + 2.25 = 5.0 -> r2 = 0.8
    let metrics = evaluate_regression_allow_nonfinite(&y_true, &y_pred).unwrap();
    assert!((metrics.mse - 0.25).abs() < 1e-15);
    assert!((metrics.rmse - 0.5).abs() < 1e-15);
    assert!((metrics.mae - 0.5).abs() < 1e-15);
    assert!((metrics.mae_int - 0.5).abs() < 1e-15);
    assert!((metrics.r2 - 0.8).abs() < 1e-15);

    // Non-finite predictions produce all-NaN RegressionMetrics that roundtrip via JSON.
    let bad_preds = [1.0, f64::NAN, 3.0, f64::INFINITY];
    let nan_metrics = evaluate_regression_allow_nonfinite(&y_true, &bad_preds).unwrap();
    assert!(nan_metrics.rmse.is_nan());
    assert!(nan_metrics.mse.is_nan());
    assert!(nan_metrics.mae.is_nan());
    assert!(nan_metrics.mae_int.is_nan());
    assert!(nan_metrics.r2.is_nan());

    let encoded = serde_json::to_string(&nan_metrics).unwrap();
    let decoded: RegressionMetrics = serde_json::from_str(&encoded).unwrap();
    assert!(decoded.rmse.is_nan());
    assert!(decoded.mse.is_nan());
    assert!(decoded.mae.is_nan());
    assert!(decoded.mae_int.is_nan());
    assert!(decoded.r2.is_nan());

    // Structural errors on inputs return Err(SlimError::InvalidInput).
    assert!(matches!(
        evaluate_regression_allow_nonfinite(&[], &[]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        evaluate_regression_allow_nonfinite(&[1.0, 2.0], &[1.0]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        evaluate_regression_allow_nonfinite(&[1.0, f64::NAN], &[1.0, 2.0]),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        evaluate_regression_allow_nonfinite(&[1.0, f64::INFINITY], &[1.0, 2.0]),
        Err(SlimError::InvalidInput(_))
    ));

    // Valid regression run passes validate_regression_run_metrics.
    let ok = validate_regression_run_metrics(
        &metrics,
        Some(&metrics),
        &y_pred,
        Some(&y_pred),
        4,
        Some(&y_pred),
        Some(50),
        Some(50),
        Some(true),
        Some(51),
        Some(51),
        false,
    );
    assert!(ok.valid, "unexpected failures: {:?}", ok.failures);
    assert!(ok.failures.is_empty());

    // Exact bit-for-bit check catches -0.0 vs +0.0 difference in reloaded_preds.
    let preds_pos_zero = [0.0, 1.0, 2.0, 3.0];
    let preds_neg_zero = [-0.0, 1.0, 2.0, 3.0];
    let zero_m = evaluate_regression_allow_nonfinite(&y_true, &preds_pos_zero).unwrap();
    let bit_mismatch = validate_regression_run_metrics(
        &zero_m,
        None,
        &preds_pos_zero,
        None,
        4,
        Some(&preds_neg_zero),
        None,
        None,
        None,
        None,
        None,
        false,
    );
    assert!(!bit_mismatch.valid);
    assert!(bit_mismatch
        .failures
        .iter()
        .any(|f| f.contains("reloaded_preds")));

    // Zero-variance y_true with inexact predictions gives -inf r2 -> flagged by validation.
    let const_m = evaluate_regression_allow_nonfinite(&[2.0, 2.0, 2.0, 2.0], &y_pred).unwrap();
    assert!(const_m.r2.is_infinite());
    let const_rep = validate_regression_run_metrics(
        &const_m, None, &y_pred, None, 4, None, None, None, None, None, None, false,
    );
    assert!(!const_rep.valid);
    assert!(const_rep.failures.iter().any(|f| f.contains("'r2'")));

    // Collects all simultaneous failures without short-circuiting.
    let mut bad_train = metrics.clone();
    bad_train.mae = f64::INFINITY;
    let bad_train_preds = [1.0, f64::NEG_INFINITY];
    let bad_reloaded = [1.5, 2.5, 2.5, 9.0];
    let multi = validate_regression_run_metrics(
        &nan_metrics,
        Some(&bad_train),
        &bad_preds,
        Some(&bad_train_preds),
        5, // n_test mismatch
        Some(&bad_reloaded),
        Some(49),
        Some(50),
        Some(false),
        Some(10),
        Some(11),
        false,
    );
    assert!(!multi.valid);
    assert!(multi.failures.iter().any(|f| f.contains("metric 'rmse'")));
    assert!(multi
        .failures
        .iter()
        .any(|f| f.contains("train_metrics 'mae'")));
    assert!(multi
        .failures
        .iter()
        .any(|f| f.contains("test_preds length")));
    assert!(multi
        .failures
        .iter()
        .any(|f| f.contains("test_preds contains")));
    assert!(multi
        .failures
        .iter()
        .any(|f| f.contains("train_preds contains")));
    assert!(multi.failures.iter().any(|f| f.contains("reloaded_preds")));
    assert!(multi.failures.iter().any(|f| f.contains("last_generation")));
    assert!(multi
        .failures
        .iter()
        .any(|f| f.contains("per_gen log contains non-finite")));
    assert!(multi
        .failures
        .iter()
        .any(|f| f.contains("per_gen_row_count")));
}

#[test]
fn log_loss_and_brier_score_handle_extremes_and_overflow_without_nan() {
    let y = [0.0, 1.0];
    // Large finite scores |z| == 1e12 stay finite without Inf or NaN.
    let ll_extreme_right = log_loss_scores(&y, &[-1e12, 1e12], 1.0).unwrap();
    assert_eq!(ll_extreme_right, 0.0);

    let ll_extreme_wrong = log_loss_scores(&y, &[1e12, -1e12], 1.0).unwrap();
    assert!(ll_extreme_wrong.is_finite());
    assert!((ll_extreme_wrong - 1e12).abs() <= 1e-3);

    // Overflowing sigma * s avoids 0.0 * Inf = NaN:
    // right-sign overflow yields 0.0; wrong-sign overflow yields +Inf (never NaN).
    let ll_overflow_right = log_loss_scores(&y, &[-1e300, 1e300], 1e20).unwrap();
    assert_eq!(ll_overflow_right, 0.0);
    let ll_overflow_wrong = log_loss_scores(&y, &[1e300, -1e300], 1e20).unwrap();
    assert!(!ll_overflow_wrong.is_nan());
    assert_eq!(ll_overflow_wrong, f64::INFINITY);

    // Exact analytical check on moderate values:
    // y=[0,1], scores=[0, 0] -> p=0.5, log_loss = ln(2), brier = 0.25.
    let ll_mid = log_loss_scores(&y, &[0.0, 0.0], 2.0).unwrap();
    assert!((ll_mid - std::f64::consts::LN_2).abs() < 1e-15);
    let bs_mid = brier_score_scores(&y, &[0.0, 0.0], 2.0).unwrap();
    assert!((bs_mid - 0.25).abs() < 1e-15);

    // Brier score matches squared ordinary_sigmoid_rmse_scores.
    let y4 = [0.0, 0.0, 1.0, 1.0];
    let s4 = [-1.5, 0.2, -0.3, 2.1];
    let bs4 = brier_score_scores(&y4, &s4, 1.5).unwrap();
    let ord4 = ordinary_sigmoid_rmse_scores(&y4, &s4, 1.5).unwrap();
    assert!((bs4 - ord4 * ord4).abs() < 1e-15);

    // Single-class targets are allowed for log_loss and brier_score (matching ordinary_sigmoid_rmse_scores).
    assert!(log_loss_scores(&[0.0, 0.0], &[-1.0, -2.0], 1.0).is_ok());
    assert!(brier_score_scores(&[1.0, 1.0], &[1.0, 2.0], 1.0).is_ok());

    // Error preconditions.
    assert!(matches!(
        log_loss_scores(&[], &[], 1.0),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        brier_score_scores(&[0.0, 1.0], &[0.0], 1.0),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        log_loss_scores(&[0.0, 1.0], &[0.0, f64::NAN], 1.0),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        brier_score_scores(&[0.0, 1.0], &[0.0, 1.0], 0.0),
        Err(SlimError::InvalidInput(_))
    ));

    // BinaryMetrics populated by evaluate_binary_classification matches helpers.
    let (metrics, _) = evaluate_binary_classification(&y4, &s4, 1.5).unwrap();
    assert_eq!(
        metrics.log_loss.to_bits(),
        log_loss_scores(&y4, &s4, 1.5).unwrap().to_bits()
    );
    assert_eq!(metrics.brier_score.to_bits(), bs4.to_bits());
}

#[test]
fn optimal_threshold_youden_and_threshold_evaluator_preserve_strict_gt_and_beat_default() {
    // Imbalanced scores shifted negative: fixed 0.5 (score > 0.0) misses positives (TPR=0),
    // while Youden's J threshold separates them cleanly.
    let y_imb = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let s_imb = [-4.0, -3.5, -3.0, -2.8, -2.5, -2.2, -1.0, -0.5, -0.2];

    let (m_default, _) = evaluate_binary_classification(&y_imb, &s_imb, 1.0).unwrap();
    assert_eq!(m_default.sensitivity, 0.0);
    assert!((m_default.balanced_accuracy - 0.5).abs() < 1e-15);

    let thr = optimal_threshold_youden(&y_imb, &s_imb, 1.0).unwrap();
    let (m_opt, _) = evaluate_binary_classification_at_threshold(&y_imb, &s_imb, 1.0, thr).unwrap();
    assert!((m_opt.balanced_accuracy - 1.0).abs() < 1e-15);
    assert!((m_opt.sensitivity - 1.0).abs() < 1e-15);
    assert!((m_opt.specificity - 1.0).abs() < 1e-15);
    assert!(m_opt.balanced_accuracy > m_default.balanced_accuracy);

    // At threshold = 0.5, score == 0.0 -> sigmoid(0.0) == 0.5 -> strict `prob > 0.5` is false (class 0).
    let y_edge = [0.0, 0.0, 1.0, 1.0];
    let s_edge = [-1.0, 0.0, 0.0, 1.0];
    let (m_half, _) =
        evaluate_binary_classification_at_threshold(&y_edge, &s_edge, 1.0, 0.5).unwrap();
    let (m_std, _) = evaluate_binary_classification(&y_edge, &s_edge, 1.0).unwrap();
    assert_eq!(m_half.confusion, m_std.confusion);
    assert_eq!(
        m_half.confusion,
        ConfusionMatrix {
            tp: 1,
            tn: 2,
            fp: 0,
            fn_: 1,
        }
    );

    // Constant predictions tie-break closest to 0.5.
    let thr_const = optimal_threshold_youden(&y_edge, &[0.0; 4], 1.0).unwrap();
    assert_eq!(thr_const, 0.5);

    // Preconditions: empty, length mismatch, single class, non-binary labels, non-finite scores/sigma/threshold.
    assert!(matches!(
        optimal_threshold_youden(&[], &[], 1.0),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        optimal_threshold_youden(&[0.0, 1.0], &[0.0], 1.0),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        optimal_threshold_youden(&[0.0, 0.0], &[0.1, 0.2], 1.0),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        optimal_threshold_youden(&[0.0, 0.5], &[0.1, 0.2], 1.0),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        optimal_threshold_youden(&[0.0, 1.0], &[0.1, f64::INFINITY], 1.0),
        Err(SlimError::InvalidInput(_))
    ));
    assert!(matches!(
        optimal_threshold_youden(&[0.0, 1.0], &[0.1, 0.2], -1.0),
        Err(SlimError::InvalidInput(_))
    ));
    for bad_t in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            evaluate_binary_classification_at_threshold(&y_edge, &s_edge, 1.0, bad_t),
            Err(SlimError::InvalidInput(_))
        ));
    }
}

#[test]
fn validate_run_metrics_supports_early_stopped_runs_including_gen0() {
    let y = [0.0, 0.0, 1.0, 1.0];
    let scores = [-1.5, -0.5, 0.5, 2.0];
    let preds = predict_binary_from_scores(&scores);
    let (metrics, _) = evaluate_binary_classification(&y, &scores, 1.0).unwrap();

    // Gen-0 stop with early_stopped=true passes both binary and regression validators.
    let gen0_input = RunValidationInput {
        metrics: &metrics,
        raw_scores: &scores,
        saved_predictions: &preds,
        n_test: 4,
        reloaded_predictions: Some(&preds),
        last_generation: Some(0),
        expected_generations: Some(50),
        early_stopped: true,
    };
    let gen0_bin = validate_full_run_metrics(
        &gen0_input,
        Some(&metrics),
        Some(&scores),
        Some(true),
        Some(1),
    );
    assert!(gen0_bin.valid, "{:?}", gen0_bin.failures);

    // Truncated run with early_stopped=false still fails at gen 0.
    let trunc_bin = validate_full_run_metrics(
        &RunValidationInput {
            early_stopped: false,
            ..gen0_input
        },
        Some(&metrics),
        Some(&scores),
        Some(true),
        Some(1),
    );
    assert!(!trunc_bin.valid);

    // Early-stopped run past expected_generations still fails.
    let over_bin = validate_run_metrics(&RunValidationInput {
        last_generation: Some(51),
        ..gen0_input
    });
    assert!(!over_bin.valid);

    // Regression validator: gen-0 early stop passes when early_stopped=true, fails when false.
    let reg_m = evaluate_regression_allow_nonfinite(&y, &scores).unwrap();
    let reg_ok = validate_regression_run_metrics(
        &reg_m,
        Some(&reg_m),
        &scores,
        Some(&scores),
        4,
        Some(&scores),
        Some(0),
        Some(50),
        Some(true),
        Some(1),
        Some(1),
        true,
    );
    assert!(reg_ok.valid, "{:?}", reg_ok.failures);

    let reg_trunc = validate_regression_run_metrics(
        &reg_m,
        Some(&reg_m),
        &scores,
        Some(&scores),
        4,
        Some(&scores),
        Some(0),
        Some(50),
        Some(true),
        Some(1),
        Some(1),
        false,
    );
    assert!(!reg_trunc.valid);
}

#[test]
fn log_loss_and_balanced_log_loss_fitness_calibration_invariance_and_optimization() {
    use slim_gsgp::classification::{
        predict_binary_from_scores_at_threshold, validate_full_run_metrics_at_threshold,
    };
    use slim_gsgp::fitness::evaluate_fitness;
    use slim_gsgp::gp::{gp, GpConfig};
    use slim_gsgp::gsgp::{gsgp, GsgpConfig};
    use slim_gsgp::FitnessMetric;

    // 1. Validation rejects non-positive / non-finite sigma.
    for bad_sigma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            FitnessMetric::log_loss(bad_sigma),
            Err(SlimError::InvalidConfig(_))
        ));
        assert!(matches!(
            FitnessMetric::balanced_log_loss(bad_sigma),
            Err(SlimError::InvalidConfig(_))
        ));
    }

    let ll = FitnessMetric::log_loss(2.0).unwrap();
    let bll = FitnessMetric::balanced_log_loss(2.0).unwrap();
    assert!(ll.is_binary_classification());
    assert!(bll.is_binary_classification());
    assert_eq!(ll.sigma(), Some(2.0));
    assert_eq!(bll.sigma(), Some(2.0));

    // 2. Exact agreement with log_loss_scores and class-replication invariance of BalancedLogLoss.
    let y = [0.0, 0.0, 1.0, 1.0];
    let scores = [-2.0, 0.25, -0.5, 3.0];
    let ll_val = evaluate_fitness(&ll, &y, &scores);
    let ll_ref = log_loss_scores(&y, &scores, 2.0).unwrap();
    assert!((ll_val - ll_ref).abs() < 1e-14);

    let y_imb = [0.0, 0.0, 0.0, 0.0, 1.0];
    let s_imb = [-1.5, -0.5, 0.5, 1.0, 2.0];
    let b_once = evaluate_fitness(&bll, &y_imb, &s_imb);
    let mut y_rep = Vec::new();
    let mut s_rep = Vec::new();
    for (&yi, &si) in y_imb.iter().zip(s_imb.iter()) {
        let reps = if yi == 0.0 { 1 } else { 4 };
        for _ in 0..reps {
            y_rep.push(yi);
            s_rep.push(si);
        }
    }
    let b_rep = evaluate_fitness(&bll, &y_rep, &s_rep);
    assert!(
        (b_once - b_rep).abs() < 1e-14,
        "BalancedLogLoss must be invariant to minority replication: {b_once} vs {b_rep}"
    );

    // 3. Extreme-magnitude stability (no NaN on ±1e6 / ±1e300).
    let ext_scores = [-1e300, 1e6, -1e6, 1e300];
    let ll_ext = evaluate_fitness(&ll, &y, &ext_scores);
    let bll_ext = evaluate_fitness(&bll, &y, &ext_scores);
    assert!(ll_ext.is_finite() && ll_ext >= 0.0);
    assert!(bll_ext.is_finite() && bll_ext >= 0.0);

    // Single-class target returns NaN for BalancedLogLoss (matching BalancedSigmoidRmse).
    assert!(evaluate_fitness(&bll, &[0.0, 0.0, 0.0], &[0.1, -0.2, 0.3]).is_nan());

    // 4. Evolution via GP, GSGP, and SLIM under LogLoss / BalancedLogLoss + Youden validator.
    let x = Matrix::from_rows(&[
        vec![-3.0, 0.1],
        vec![-2.0, -0.2],
        vec![-1.0, 0.3],
        vec![-0.5, -0.1],
        vec![1.5, 0.2],
        vec![2.0, -0.1],
        vec![2.5, 0.4],
        vec![3.0, -0.3],
    ])
    .unwrap();
    let y_cls = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];

    let gp_elite = gp(
        &x,
        &y_cls,
        None,
        None,
        &GpConfig {
            pop_size: 20,
            n_iter: 6,
            init_depth: 3,
            fitness_function: ll.clone(),
            seed: 17,
            ..GpConfig::default()
        },
    )
    .unwrap();
    assert!(gp_elite.fitness.unwrap().is_finite());

    let gsgp_elite = gsgp(
        &x,
        &y_cls,
        None,
        None,
        &GsgpConfig {
            pop_size: 16,
            n_iter: 5,
            init_depth: 3,
            reconstruct: true,
            fitness_function: bll.clone(),
            seed: 17,
            ..GsgpConfig::default()
        },
    )
    .unwrap();
    assert!(gsgp_elite.fitness.unwrap().is_finite());

    let slim_elite = slim(
        &x,
        &y_cls,
        None,
        None,
        &SlimConfig {
            slim_version: SlimVersion::PlusSig2,
            pop_size: 16,
            n_iter: 5,
            init_depth: 3,
            max_depth: Some(9),
            fitness_function: bll,
            seed: 17,
            ..SlimConfig::default()
        },
    )
    .unwrap();
    let slim_scores = slim_elite.predict(&x).unwrap();
    let thr = optimal_threshold_youden(&y_cls, &slim_scores, 2.0).unwrap();
    let preds = predict_binary_from_scores_at_threshold(&slim_scores, 2.0, thr).unwrap();
    let (bm, _) =
        evaluate_binary_classification_at_threshold(&y_cls, &slim_scores, 2.0, thr).unwrap();
    let report = validate_full_run_metrics_at_threshold(
        &RunValidationInput {
            metrics: &bm,
            raw_scores: &slim_scores,
            saved_predictions: &preds,
            n_test: y_cls.len(),
            reloaded_predictions: Some(&preds),
            last_generation: Some(5),
            expected_generations: Some(5),
            early_stopped: false,
        },
        Some(&bm),
        Some(&slim_scores),
        Some(true),
        Some(6),
        2.0,
        thr,
    );
    assert!(report.valid, "{:?}", report.failures);
}
