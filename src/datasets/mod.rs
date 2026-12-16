//! Delimited numeric dataset parsing and bundled regression benchmarks.

mod parser;

#[cfg(feature = "datasets")]
mod benchmarks;

pub use parser::{
    load_csv_file, load_delimited_file, load_delimited_str, DelimitedOptions, Delimiter,
};

#[cfg(feature = "datasets")]
pub use benchmarks::{
    load_airfoil, load_benchmark, load_bike_sharing, load_bioav, load_boston, load_breast_cancer,
    load_concrete_slump, load_concrete_strength, load_diabetes, load_efficiency_cooling,
    load_efficiency_heating, load_forest_fires, load_istanbul, load_ld50, load_parkinson_updrs,
    load_ppb, load_resid_build_sale_price, BenchmarkDataset,
};
