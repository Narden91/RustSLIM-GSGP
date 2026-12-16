#[cfg(feature = "datasets")]
fn main() -> slim_gsgp::Result<()> {
    use slim_gsgp::datasets::load_ppb;
    use slim_gsgp::fitness::rmse;
    use slim_gsgp::slim::{slim, SlimConfig};
    use slim_gsgp::types::SlimVersion;
    use slim_gsgp::utils::train_test_split;

    // Load the PPB dataset.
    let dataset = load_ppb()?;

    // Split into train and test sets (60% / 40%).
    let (x_train, x_rest, y_train, y_rest) =
        train_test_split(&dataset.x, &dataset.y, 0.4, true, 0)?;

    // Split the remaining 40% evenly into validation and test sets.
    let (x_val, x_test, y_val, y_test) = train_test_split(&x_rest, &y_rest, 0.5, true, 0)?;

    let config = SlimConfig {
        dataset_name: "ppb".to_string(),
        slim_version: SlimVersion::PlusSig2,
        pop_size: 100,
        n_iter: 100,
        ms_lower: 0.0,
        ms_upper: 1.0,
        p_inflate: 0.5,
        reconstruct: true,
        verbose: true,
        ..SlimConfig::default()
    };

    let final_tree = slim(&x_train, &y_train, Some(&x_val), Some(&y_val), &config)?;

    // Print the best individual's block representation.
    final_tree.print_tree_representation();

    // Predict on the held-out test set and report RMSE.
    let predictions = final_tree.predict(&x_test)?;
    println!("Test RMSE: {}", rmse(&y_test, &predictions));
    Ok(())
}

#[cfg(not(feature = "datasets"))]
fn main() {
    eprintln!("Enable the `datasets` feature to run the PPB SLIM-GSGP example.");
}
