#[cfg(feature = "datasets")]
fn main() -> slim_gsgp::Result<()> {
    use slim_gsgp::datasets::load_ppb;
    use slim_gsgp::fitness::rmse;
    use slim_gsgp::gp::{gp, GpConfig};
    use slim_gsgp::utils::train_test_split;

    // Load the PPB dataset and split into train (60%), validation (20%), and test (20%).
    let dataset = load_ppb()?;
    let (x_train, x_rest, y_train, y_rest) =
        train_test_split(&dataset.x, &dataset.y, 0.4, true, 0)?;
    let (x_val, x_test, y_val, y_test) = train_test_split(&x_rest, &y_rest, 0.5, true, 0)?;

    let config = GpConfig {
        dataset_name: "ppb".to_string(),
        pop_size: 100,
        n_iter: 100,
        max_depth: None,
        verbose: true,
        ..GpConfig::default()
    };

    let final_tree = gp(&x_train, &y_train, Some(&x_val), Some(&y_val), &config)?;
    final_tree.print_tree_representation();

    let predictions = final_tree.predict(&x_test)?;
    println!("Test RMSE: {:.6}", rmse(&y_test, &predictions));
    Ok(())
}

#[cfg(not(feature = "datasets"))]
fn main() {
    eprintln!("Enable the `datasets` feature (default) to run the PPB GP example.");
}
