#[cfg(feature = "datasets")]
fn main() -> slim_gsgp::Result<()> {
    use slim_gsgp::datasets::load_ppb;
    use slim_gsgp::fitness::rmse;
    use slim_gsgp::gsgp::{gsgp, GsgpConfig};
    use slim_gsgp::utils::train_test_split;

    // Load the PPB dataset.
    let dataset = load_ppb()?;

    // Split into train and test sets, then split test into validation and test sets.
    let (x_train, x_temp, y_train, y_temp) =
        train_test_split(&dataset.x, &dataset.y, 0.4, true, 0)?;
    let (x_val, x_test, y_val, y_test) = train_test_split(&x_temp, &y_temp, 0.5, true, 0)?;

    // Apply the Standard GSGP algorithm (matching slim_gsgp/example_gsgp.py).
    let config = GsgpConfig {
        dataset_name: "ppb".to_string(),
        pop_size: 100,
        n_iter: 100,
        p_xo: 0.0,
        n_elites: 2,
        ms_lower: 0.0,
        ms_upper: 1.0,
        reconstruct: true,
        verbose: true,
        ..GsgpConfig::default()
    };

    let final_tree = gsgp(&x_train, &y_train, Some(&x_val), Some(&y_val), &config)?;

    // Evaluate the best individual on the held-out test set.
    let predictions = final_tree.predict(&x_test)?;
    println!("Test RMSE: {:.6}", rmse(&y_test, &predictions));
    Ok(())
}

#[cfg(not(feature = "datasets"))]
fn main() {
    eprintln!("Enable the default `datasets` feature to run the PPB GSGP example.");
}
