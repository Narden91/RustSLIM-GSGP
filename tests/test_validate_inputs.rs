use slim_gsgp::gp::{gp, GpConfig};
use slim_gsgp::gsgp::{gsgp, GsgpConfig};
use slim_gsgp::slim::{slim, SlimConfig};
use slim_gsgp::utils::{validate_common_inputs, validate_ms_bounds, CommonValidation};
use slim_gsgp::{
    default_constants, FitnessKind, FitnessMetric, FunctionOp, InitializerKind, LogLevel, Matrix,
    SlimError, SlimVersion,
};

fn dummy_data() -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
    let x_train = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
    let y_train = vec![1.0, 0.0];
    let x_test = Matrix::from_rows(&[vec![5.0, 6.0], vec![7.0, 8.0]]).unwrap();
    let y_test = vec![1.0, 0.0];
    (x_train, y_train, x_test, y_test)
}

#[test]
fn test_validate_common_inputs_valid_and_invalid_cases() {
    let (x_tr, y_tr, x_te, y_te) = dummy_data();
    let funcs = FunctionOp::default_set();
    let consts = default_constants();

    let base = CommonValidation {
        x_train: &x_tr,
        y_train: &y_tr,
        x_test: Some(&x_te),
        y_test: Some(&y_te),
        pop_size: 20,
        n_iter: 10,
        elitism: true,
        n_elites: 2,
        init_depth: 3,
        prob_const: 0.5,
        tree_functions: &funcs,
        tree_constants: &consts,
        n_jobs: 1,
        tournament_size: 3,
    };

    // Valid baseline, boundary values, and disabled elitism / missing test data
    assert!(validate_common_inputs(&base).is_ok());
    assert!(validate_common_inputs(&CommonValidation {
        x_test: None,
        y_test: None,
        init_depth: 2,
        prob_const: 0.0,
        tournament_size: 2,
        n_elites: 19,
        ..base
    })
    .is_ok());
    assert!(validate_common_inputs(&CommonValidation {
        x_test: Some(&x_te),
        y_test: None,
        elitism: false,
        n_elites: 0,
        prob_const: 1.0,
        ..base
    })
    .is_ok());

    // Shape mismatches
    let bad_y_train = [1.0];
    assert!(matches!(
        validate_common_inputs(&CommonValidation {
            y_train: &bad_y_train,
            ..base
        }),
        Err(SlimError::ShapeMismatch { .. })
    ));

    let x_test_bad_cols = Matrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
    assert!(matches!(
        validate_common_inputs(&CommonValidation {
            x_test: Some(&x_test_bad_cols),
            ..base
        }),
        Err(SlimError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        validate_common_inputs(&CommonValidation {
            x_test: Some(&x_test_bad_cols),
            y_test: None,
            ..base
        }),
        Err(SlimError::ShapeMismatch { .. })
    ));

    let bad_y_test = [1.0, 0.0, 1.0];
    assert!(matches!(
        validate_common_inputs(&CommonValidation {
            y_test: Some(&bad_y_test),
            ..base
        }),
        Err(SlimError::ShapeMismatch { .. })
    ));

    assert!(matches!(
        validate_common_inputs(&CommonValidation {
            x_test: None,
            y_test: Some(&y_te),
            ..base
        }),
        Err(SlimError::InvalidInput(_))
    ));

    // Non-finite values in x_train, y_train, x_test, and y_test
    let x_nan = Matrix::from_rows(&[vec![1.0, f64::NAN], vec![3.0, 4.0]]).unwrap();
    let x_inf = Matrix::from_rows(&[vec![1.0, 2.0], vec![f64::INFINITY, 4.0]]).unwrap();
    let x_neg_inf = Matrix::from_rows(&[vec![f64::NEG_INFINITY, 6.0], vec![7.0, 8.0]]).unwrap();
    let y_nan = [1.0, f64::NAN];
    let y_inf = [f64::INFINITY, 0.0];
    let y_neg_inf = [1.0, f64::NEG_INFINITY];

    for (idx, case) in [
        CommonValidation {
            x_train: &x_nan,
            ..base
        },
        CommonValidation {
            x_train: &x_inf,
            ..base
        },
        CommonValidation {
            y_train: &y_nan,
            ..base
        },
        CommonValidation {
            y_train: &y_inf,
            ..base
        },
        CommonValidation {
            x_test: Some(&x_nan),
            ..base
        },
        CommonValidation {
            x_test: Some(&x_neg_inf),
            ..base
        },
        CommonValidation {
            x_test: Some(&x_neg_inf),
            y_test: None,
            ..base
        },
        CommonValidation {
            y_test: Some(&y_nan),
            ..base
        },
        CommonValidation {
            y_test: Some(&y_neg_inf),
            ..base
        },
    ]
    .iter()
    .enumerate()
    {
        assert!(
            matches!(
                validate_common_inputs(case),
                Err(SlimError::InvalidInput(_))
            ),
            "expected InvalidInput for non-finite data case #{idx}"
        );
    }

    // Invalid hyperparameters
    let non_finite_nan = [1.0, f64::NAN];
    let non_finite_inf = [1.0, f64::INFINITY];
    let non_finite_neg_inf = [f64::NEG_INFINITY];

    let invalid_cases = [
        CommonValidation {
            pop_size: 0,
            ..base
        },
        CommonValidation { n_iter: 0, ..base },
        CommonValidation {
            init_depth: 0,
            ..base
        },
        CommonValidation {
            init_depth: 1,
            ..base
        },
        CommonValidation {
            init_depth: usize::MAX,
            ..base
        },
        CommonValidation {
            prob_const: -0.01,
            ..base
        },
        CommonValidation {
            prob_const: 1.01,
            ..base
        },
        CommonValidation {
            prob_const: f64::NAN,
            ..base
        },
        CommonValidation {
            prob_const: f64::INFINITY,
            ..base
        },
        CommonValidation {
            tree_functions: &[],
            ..base
        },
        CommonValidation {
            tree_constants: &[],
            ..base
        },
        CommonValidation {
            tree_constants: &non_finite_nan,
            ..base
        },
        CommonValidation {
            tree_constants: &non_finite_inf,
            ..base
        },
        CommonValidation {
            tree_constants: &non_finite_neg_inf,
            ..base
        },
        CommonValidation { n_jobs: 0, ..base },
        CommonValidation {
            tournament_size: 0,
            ..base
        },
        CommonValidation {
            tournament_size: 1,
            ..base
        },
        CommonValidation {
            elitism: true,
            n_elites: 0,
            ..base
        },
        CommonValidation {
            elitism: true,
            n_elites: 21,
            ..base
        },
        CommonValidation {
            elitism: true,
            n_elites: 20,
            ..base
        },
    ];
    for (idx, case) in invalid_cases.iter().enumerate() {
        assert!(
            matches!(
                validate_common_inputs(case),
                Err(SlimError::InvalidConfig(_))
            ),
            "expected InvalidConfig for common case #{idx}"
        );
    }
}

#[test]
fn test_validate_ms_bounds_and_enum_parsers() {
    assert!(validate_ms_bounds(0.0, 1.0).is_ok());
    assert!(validate_ms_bounds(0.25, 0.25).is_ok());
    assert!(validate_ms_bounds(-1.0, 0.5).is_ok());

    for (lo, hi) in [
        (1.0, 0.5),
        (f64::NAN, 1.0),
        (0.0, f64::NAN),
        (f64::NEG_INFINITY, 1.0),
        (0.0, f64::INFINITY),
    ] {
        assert!(matches!(
            validate_ms_bounds(lo, hi),
            Err(SlimError::InvalidConfig(_))
        ));
    }

    assert_eq!(
        SlimVersion::from_name("slim+sig2").unwrap(),
        SlimVersion::PlusSig2
    );
    assert_eq!("ADD".parse::<FunctionOp>().unwrap(), FunctionOp::Add);
    assert_eq!("Divide".parse::<FunctionOp>().unwrap(), FunctionOp::Divide);
    assert_eq!("R2".parse::<FitnessKind>().unwrap(), FitnessKind::R2);
    assert_eq!(
        "mae_int".parse::<FitnessKind>().unwrap(),
        FitnessKind::MaeInt
    );
    assert_eq!(
        "RHH".parse::<InitializerKind>().unwrap(),
        InitializerKind::Rhh
    );
    assert_eq!(
        "slim*abs".parse::<SlimVersion>().unwrap(),
        SlimVersion::MulAbs
    );
    assert_eq!(LogLevel::try_from(0).unwrap(), LogLevel::None);
    assert_eq!(LogLevel::try_from(4).unwrap(), LogLevel::Full);

    assert!(matches!(
        FunctionOp::from_name("pow"),
        Err(SlimError::InvalidConfig(_))
    ));
    assert!(matches!(
        "pow".parse::<FunctionOp>(),
        Err(SlimError::InvalidConfig(_))
    ));
    assert!(matches!(
        FitnessKind::from_name("unknown"),
        Err(SlimError::InvalidConfig(_))
    ));
    assert!(matches!(
        "unknown".parse::<FitnessKind>(),
        Err(SlimError::InvalidConfig(_))
    ));
    assert!(matches!(
        InitializerKind::from_name("random"),
        Err(SlimError::InvalidConfig(_))
    ));
    assert!(matches!(
        "random".parse::<InitializerKind>(),
        Err(SlimError::InvalidConfig(_))
    ));
    assert!(matches!(
        SlimVersion::from_name("SLIM+BAD"),
        Err(SlimError::InvalidConfig(_))
    ));
    assert!(matches!(
        "slim+bad".parse::<SlimVersion>(),
        Err(SlimError::InvalidConfig(_))
    ));
    assert!(matches!(
        LogLevel::from_u8(5),
        Err(SlimError::InvalidConfig(_))
    ));
    assert!(matches!(
        LogLevel::try_from(5),
        Err(SlimError::InvalidConfig(_))
    ));
}

#[test]
fn test_gp_validation_covers_common_and_gp_specific_rules() {
    let (x_tr, y_tr, x_te, y_te) = dummy_data();
    let base = GpConfig {
        pop_size: 8,
        n_iter: 2,
        init_depth: 3,
        max_depth: Some(5),
        ..GpConfig::default()
    };

    // Valid edge: max_depth == init_depth and max_depth == None
    assert!(gp(
        &x_tr,
        &y_tr,
        Some(&x_te),
        Some(&y_te),
        &GpConfig {
            max_depth: Some(3),
            ..base.clone()
        }
    )
    .is_ok());
    assert!(gp(
        &x_tr,
        &y_tr,
        None,
        None,
        &GpConfig {
            max_depth: None,
            ..base.clone()
        }
    )
    .is_ok());

    // Shape errors
    assert!(matches!(
        gp(&x_tr, &[1.0], None, None, &base),
        Err(SlimError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        gp(&x_tr, &y_tr, None, Some(&y_te), &base),
        Err(SlimError::InvalidInput(_))
    ));
    let x_bad = Matrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
    assert!(matches!(
        gp(&x_tr, &y_tr, Some(&x_bad), Some(&y_te), &base),
        Err(SlimError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        gp(&x_tr, &y_tr, Some(&x_te), Some(&[1.0]), &base),
        Err(SlimError::ShapeMismatch { .. })
    ));

    let bad_configs = [
        GpConfig {
            pop_size: 0,
            ..base.clone()
        },
        GpConfig {
            n_iter: 0,
            ..base.clone()
        },
        GpConfig {
            init_depth: 1,
            ..base.clone()
        },
        GpConfig {
            prob_const: -0.1,
            ..base.clone()
        },
        GpConfig {
            prob_const: 1.5,
            ..base.clone()
        },
        GpConfig {
            prob_const: f64::NAN,
            ..base.clone()
        },
        GpConfig {
            tree_functions: vec![],
            ..base.clone()
        },
        GpConfig {
            tree_constants: vec![],
            ..base.clone()
        },
        GpConfig {
            tree_constants: vec![1.0, f64::NAN],
            ..base.clone()
        },
        GpConfig {
            n_jobs: 0,
            ..base.clone()
        },
        GpConfig {
            tournament_size: 1,
            ..base.clone()
        },
        GpConfig {
            elitism: true,
            n_elites: 0,
            ..base.clone()
        },
        GpConfig {
            elitism: true,
            n_elites: 9,
            ..base.clone()
        },
        GpConfig {
            elitism: true,
            n_elites: 8,
            ..base.clone()
        },
        GpConfig {
            p_xo: -0.01,
            ..base.clone()
        },
        GpConfig {
            p_xo: 1.01,
            ..base.clone()
        },
        GpConfig {
            p_xo: f64::NAN,
            ..base.clone()
        },
        GpConfig {
            init_depth: 4,
            max_depth: Some(3),
            ..base.clone()
        },
        GpConfig {
            init_depth: usize::MAX,
            max_depth: None,
            ..base.clone()
        },
        GpConfig {
            fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
            minimization: true,
            ..base.clone()
        },
    ];
    for (idx, cfg) in bad_configs.iter().enumerate() {
        assert!(
            matches!(
                cfg.validate(&x_tr, &y_tr, Some(&x_te), Some(&y_te)),
                Err(SlimError::InvalidConfig(_))
            ),
            "expected GP validate InvalidConfig for case #{idx}"
        );
        assert!(
            matches!(
                gp(&x_tr, &y_tr, Some(&x_te), Some(&y_te), cfg),
                Err(SlimError::InvalidConfig(_))
            ),
            "expected GP InvalidConfig for case #{idx}"
        );
    }
    assert!(GpConfig {
        fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
        minimization: false,
        ..base
    }
    .validate(&x_tr, &y_tr, Some(&x_te), Some(&y_te))
    .is_ok());
}

#[test]
fn test_gsgp_validation_covers_common_and_gsgp_specific_rules() {
    let (x_tr, y_tr, x_te, y_te) = dummy_data();
    let base = GsgpConfig {
        pop_size: 8,
        n_iter: 2,
        init_depth: 3,
        ..GsgpConfig::default()
    };

    // Valid baseline
    assert!(gsgp(&x_tr, &y_tr, Some(&x_te), Some(&y_te), &base).is_ok());

    // Shape errors
    assert!(matches!(
        gsgp(&x_tr, &[1.0], None, None, &base),
        Err(SlimError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        gsgp(&x_tr, &y_tr, None, Some(&y_te), &base),
        Err(SlimError::InvalidInput(_))
    ));
    let x_bad = Matrix::from_rows(&[vec![1.0], vec![2.0]]).unwrap();
    assert!(matches!(
        gsgp(&x_tr, &y_tr, Some(&x_bad), Some(&y_te), &base),
        Err(SlimError::ShapeMismatch { .. })
    ));

    let bad_configs = [
        GsgpConfig {
            pop_size: 0,
            ..base.clone()
        },
        GsgpConfig {
            n_iter: 0,
            ..base.clone()
        },
        GsgpConfig {
            init_depth: 1,
            ..base.clone()
        },
        GsgpConfig {
            prob_const: -0.1,
            ..base.clone()
        },
        GsgpConfig {
            prob_const: 1.5,
            ..base.clone()
        },
        GsgpConfig {
            prob_const: f64::NAN,
            ..base.clone()
        },
        GsgpConfig {
            tree_functions: vec![],
            ..base.clone()
        },
        GsgpConfig {
            tree_constants: vec![],
            ..base.clone()
        },
        GsgpConfig {
            tree_constants: vec![f64::INFINITY],
            ..base.clone()
        },
        GsgpConfig {
            n_jobs: 0,
            ..base.clone()
        },
        GsgpConfig {
            tournament_size: 1,
            ..base.clone()
        },
        GsgpConfig {
            elitism: true,
            n_elites: 0,
            ..base.clone()
        },
        GsgpConfig {
            elitism: true,
            n_elites: 9,
            ..base.clone()
        },
        GsgpConfig {
            ms_lower: 1.0,
            ms_upper: 0.5,
            ..base.clone()
        },
        GsgpConfig {
            ms_lower: f64::NAN,
            ms_upper: 1.0,
            ..base.clone()
        },
        GsgpConfig {
            ms_lower: 0.0,
            ms_upper: f64::INFINITY,
            ..base.clone()
        },
        GsgpConfig {
            p_xo: -0.1,
            ..base.clone()
        },
        GsgpConfig {
            p_xo: 1.1,
            ..base.clone()
        },
        GsgpConfig {
            p_xo: f64::NAN,
            ..base.clone()
        },
        GsgpConfig {
            init_depth: usize::MAX,
            ..base.clone()
        },
        GsgpConfig {
            fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
            minimization: true,
            ..base.clone()
        },
    ];
    for (idx, cfg) in bad_configs.iter().enumerate() {
        assert!(
            matches!(
                cfg.validate(&x_tr, &y_tr, Some(&x_te), Some(&y_te)),
                Err(SlimError::InvalidConfig(_))
            ),
            "expected GSGP validate InvalidConfig for case #{idx}"
        );
        assert!(
            matches!(
                gsgp(&x_tr, &y_tr, Some(&x_te), Some(&y_te), cfg),
                Err(SlimError::InvalidConfig(_))
            ),
            "expected GSGP InvalidConfig for case #{idx}"
        );
    }
    assert!(GsgpConfig {
        fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
        minimization: false,
        ..base
    }
    .validate(&x_tr, &y_tr, Some(&x_te), Some(&y_te))
    .is_ok());
}

#[test]
fn test_slim_validation_covers_common_and_slim_specific_rules() {
    let (x_tr, y_tr, x_te, y_te) = dummy_data();
    let base = SlimConfig {
        pop_size: 8,
        n_iter: 2,
        init_depth: 3,
        max_depth: Some(9),
        ..SlimConfig::default()
    };

    // Valid edge: max_depth == init_depth + 6 and max_depth == None
    assert!(slim(&x_tr, &y_tr, Some(&x_te), Some(&y_te), &base).is_ok());
    assert!(slim(
        &x_tr,
        &y_tr,
        None,
        None,
        &SlimConfig {
            max_depth: None,
            ..base.clone()
        }
    )
    .is_ok());

    // Shape errors
    assert!(matches!(
        slim(&x_tr, &[1.0], None, None, &base),
        Err(SlimError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        slim(&x_tr, &y_tr, None, Some(&y_te), &base),
        Err(SlimError::InvalidInput(_))
    ));
    let x_bad = Matrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
    assert!(matches!(
        slim(&x_tr, &y_tr, Some(&x_bad), Some(&y_te), &base),
        Err(SlimError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        slim(&x_tr, &y_tr, Some(&x_te), Some(&[1.0]), &base),
        Err(SlimError::ShapeMismatch { .. })
    ));

    let bad_configs = [
        SlimConfig {
            pop_size: 0,
            ..base.clone()
        },
        SlimConfig {
            n_iter: 0,
            ..base.clone()
        },
        SlimConfig {
            init_depth: 1,
            ..base.clone()
        },
        SlimConfig {
            prob_const: -0.1,
            ..base.clone()
        },
        SlimConfig {
            prob_const: 1.5,
            ..base.clone()
        },
        SlimConfig {
            prob_const: f64::NAN,
            ..base.clone()
        },
        SlimConfig {
            tree_functions: vec![],
            ..base.clone()
        },
        SlimConfig {
            tree_constants: vec![],
            ..base.clone()
        },
        SlimConfig {
            tree_constants: vec![2.0, f64::NEG_INFINITY],
            ..base.clone()
        },
        SlimConfig {
            n_jobs: 0,
            ..base.clone()
        },
        SlimConfig {
            tournament_size: 1,
            ..base.clone()
        },
        SlimConfig {
            elitism: true,
            n_elites: 0,
            ..base.clone()
        },
        SlimConfig {
            elitism: true,
            n_elites: 9,
            ..base.clone()
        },
        SlimConfig {
            ms_lower: 2.0,
            ms_upper: 1.0,
            ..base.clone()
        },
        SlimConfig {
            ms_lower: f64::NAN,
            ms_upper: 1.0,
            ..base.clone()
        },
        SlimConfig {
            ms_lower: 0.0,
            ms_upper: f64::INFINITY,
            ..base.clone()
        },
        SlimConfig {
            p_inflate: -0.05,
            ..base.clone()
        },
        SlimConfig {
            p_inflate: 1.05,
            ..base.clone()
        },
        SlimConfig {
            p_inflate: f64::NAN,
            ..base.clone()
        },
        SlimConfig {
            init_depth: 3,
            max_depth: Some(8),
            ..base.clone()
        },
        SlimConfig {
            init_depth: 6,
            max_depth: Some(11),
            ..base.clone()
        },
        SlimConfig {
            init_depth: usize::MAX,
            max_depth: None,
            ..base.clone()
        },
        SlimConfig {
            init_depth: usize::MAX,
            max_depth: Some(usize::MAX),
            ..base.clone()
        },
        SlimConfig {
            fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
            minimization: true,
            ..base.clone()
        },
    ];
    for (idx, cfg) in bad_configs.iter().enumerate() {
        assert!(
            matches!(
                cfg.validate(&x_tr, &y_tr, Some(&x_te), Some(&y_te)),
                Err(SlimError::InvalidConfig(_))
            ),
            "expected SLIM validate InvalidConfig for case #{idx}"
        );
        assert!(
            matches!(
                slim(&x_tr, &y_tr, Some(&x_te), Some(&y_te), cfg),
                Err(SlimError::InvalidConfig(_))
            ),
            "expected SLIM InvalidConfig for case #{idx}"
        );
    }
    assert!(SlimConfig {
        fitness_function: FitnessMetric::Builtin(FitnessKind::R2),
        minimization: false,
        ..base
    }
    .validate(&x_tr, &y_tr, Some(&x_te), Some(&y_te))
    .is_ok());
}
