use slim_gsgp::diversity::niche_entropy;
use slim_gsgp::{Matrix, SlimError};

#[test]
fn test_matrix_constructors_accessors_overflow_and_large_niche_entropy() {
    let zeros = Matrix::zeros(2, 3).unwrap();
    assert_eq!(zeros.n_rows(), 2);
    assert_eq!(zeros.n_cols(), 3);
    assert_eq!(
        zeros.to_rows(),
        vec![vec![0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0]]
    );
    assert!(matches!(
        Matrix::zeros(0, 3),
        Err(SlimError::InvalidInput(_))
    ));

    let rows = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
    let mat = Matrix::from_rows(&rows).unwrap();
    assert_eq!(mat.to_rows(), rows);
    assert_eq!(mat.try_col(0), Some(&[1.0, 4.0][..]));
    assert_eq!(mat.try_col(2), Some(&[3.0, 6.0][..]));
    assert_eq!(mat.try_col(3), None);
    assert_eq!(mat.try_get(1, 2), Some(6.0));
    assert_eq!(mat.try_get(2, 0), None);
    assert_eq!(mat.try_get(0, 3), None);

    let overflow_dim = 1usize << (usize::BITS / 2);
    assert!(matches!(
        Matrix::from_col_major(overflow_dim, overflow_dim, vec![]),
        Err(SlimError::InvalidInput(_))
    ));

    // Exact 128-bit integer binning keeps memory O(len) for huge n_niches
    // and avoids f64 precision collapse when min_val > 2^53.
    let huge_niches = 1_000_000_000usize;
    let h_huge_bins = niche_entropy(&[1, 1, 5, 5], huge_niches);
    assert!((h_huge_bins - 2.0_f64.ln()).abs() < 1e-12);

    #[cfg(target_pointer_width = "64")]
    {
        let base: usize = (1usize << 54) + 1;
        let h_large_min = niche_entropy(&[base, base + 1, base + 2, base + 3], 4);
        assert!((h_large_min - 4.0_f64.ln()).abs() < 1e-12);

        let h_large_and_huge = niche_entropy(&[base, base, base + 2, base + 2], huge_niches);
        assert!((h_large_and_huge - 2.0_f64.ln()).abs() < 1e-12);
    }
}
