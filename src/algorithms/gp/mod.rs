//! Standard Genetic Programming (`gp`) algorithm, configuration, and representations.

mod config;
mod engine;
mod individual;
mod population;

pub use config::GpConfig;
pub use engine::{
    gp, gp_pedigree, gp_with_observer, gp_with_observer_and_stats, gp_with_stats,
    gp_with_validation_and_observer_and_stats, GpGenerationSnapshot, Pedigree,
};
pub use individual::GpIndividual;
pub use population::GpPopulation;

#[cfg(test)]
fn small_dataset() -> (crate::types::Matrix, Vec<f64>) {
    let x = crate::types::Matrix::from_rows(&[
        vec![1.0, 2.0],
        vec![2.0, 3.0],
        vec![3.0, 4.0],
        vec![4.0, 5.0],
    ])
    .unwrap();
    let y = vec![3.0, 5.0, 7.0, 9.0];
    (x, y)
}
