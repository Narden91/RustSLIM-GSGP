use super::parser::{load_delimited_str, DelimitedOptions, Delimiter};
use crate::types::{Dataset, Result};
use std::fmt;

const CSV_WITH_HEADER: DelimitedOptions = DelimitedOptions {
    delimiter: Delimiter::Comma,
    has_header: true,
    drop_first_col: false,
};

const CSV_WITH_HEADER_AND_INDEX: DelimitedOptions = DelimitedOptions {
    delimiter: Delimiter::Comma,
    has_header: true,
    drop_first_col: true,
};

const WHITESPACE_NO_HEADER: DelimitedOptions = DelimitedOptions {
    delimiter: Delimiter::Whitespace,
    has_header: false,
    drop_first_col: false,
};

struct BenchmarkSpec {
    name: &'static str,
    data: &'static str,
    opts: DelimitedOptions,
}

impl BenchmarkSpec {
    const fn new(name: &'static str, data: &'static str, opts: DelimitedOptions) -> Self {
        Self { name, data, opts }
    }
}

/// Built-in benchmark datasets bundled with `slim_gsgp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BenchmarkDataset {
    /// Residential Building Sale Price dataset (372 samples, 107 features).
    ResidBuildSalePrice,
    /// Istanbul Stock Exchange dataset (536 samples, 7 features).
    Istanbul,
    /// NASA Airfoil Self-Noise dataset (1,503 samples, 5 features).
    Airfoil,
    /// Bike Sharing daily count dataset (731 samples, 13 features).
    BikeSharing,
    /// Boston Housing dataset (506 samples, 13 features).
    Boston,
    /// Breast Cancer Wisconsin diagnostic dataset (569 samples, 30 features).
    BreastCancer,
    /// Concrete Slump Test dataset (103 samples, 7 features).
    ConcreteSlump,
    /// Concrete Compressive Strength dataset (1,005 samples, 8 features).
    ConcreteStrength,
    /// Diabetes progression dataset (442 samples, 10 features).
    Diabetes,
    /// Energy Efficiency heating load dataset (768 samples, 8 features).
    EfficiencyHeating,
    /// Energy Efficiency cooling load dataset (768 samples, 8 features).
    EfficiencyCooling,
    /// Forest Fires burned area dataset (513 samples, 43 features).
    ForestFires,
    /// Parkinsons Telemonitoring total UPDRS dataset (5,875 samples, 19 features).
    ParkinsonUpdrs,
    /// LD50 toxicity dataset (234 samples, 626 features).
    Ld50,
    /// Plasma Protein Binding (`PPB`) dataset (131 samples, 626 features).
    Ppb,
    /// Human Oral Bioavailability dataset (358 samples, 241 features).
    Bioav,
}

const ALL_BENCHMARKS: [BenchmarkDataset; 16] = [
    BenchmarkDataset::ResidBuildSalePrice,
    BenchmarkDataset::Istanbul,
    BenchmarkDataset::Airfoil,
    BenchmarkDataset::BikeSharing,
    BenchmarkDataset::Boston,
    BenchmarkDataset::BreastCancer,
    BenchmarkDataset::ConcreteSlump,
    BenchmarkDataset::ConcreteStrength,
    BenchmarkDataset::Diabetes,
    BenchmarkDataset::EfficiencyHeating,
    BenchmarkDataset::EfficiencyCooling,
    BenchmarkDataset::ForestFires,
    BenchmarkDataset::ParkinsonUpdrs,
    BenchmarkDataset::Ld50,
    BenchmarkDataset::Ppb,
    BenchmarkDataset::Bioav,
];

impl BenchmarkDataset {
    const fn spec(self) -> BenchmarkSpec {
        match self {
            Self::ResidBuildSalePrice => BenchmarkSpec::new(
                "resid_build_sale_price",
                include_str!("../../data/regression/resid_build_sale_price.txt"),
                WHITESPACE_NO_HEADER,
            ),
            Self::Istanbul => BenchmarkSpec::new(
                "istanbul",
                include_str!("../../data/regression/istanbul.txt"),
                WHITESPACE_NO_HEADER,
            ),
            Self::Airfoil => BenchmarkSpec::new(
                "airfoil",
                include_str!("../../data/regression/airfoil.txt"),
                CSV_WITH_HEADER,
            ),
            Self::BikeSharing => BenchmarkSpec::new(
                "bike_sharing",
                include_str!("../../data/regression/bike_sharing_day.txt"),
                CSV_WITH_HEADER_AND_INDEX,
            ),
            Self::Boston => BenchmarkSpec::new(
                "boston",
                include_str!("../../data/regression/boston.txt"),
                CSV_WITH_HEADER,
            ),
            Self::BreastCancer => BenchmarkSpec::new(
                "breast_cancer",
                include_str!("../../data/classification/breast_cancer.txt"),
                CSV_WITH_HEADER,
            ),
            Self::ConcreteSlump => BenchmarkSpec::new(
                "concrete_slump",
                include_str!("../../data/regression/concrete_slump.txt"),
                CSV_WITH_HEADER,
            ),
            Self::ConcreteStrength => BenchmarkSpec::new(
                "concrete_strength",
                include_str!("../../data/regression/concrete_strength.txt"),
                CSV_WITH_HEADER,
            ),
            Self::Diabetes => BenchmarkSpec::new(
                "diabetes",
                include_str!("../../data/regression/diabetes.txt"),
                CSV_WITH_HEADER,
            ),
            Self::EfficiencyHeating => BenchmarkSpec::new(
                "efficiency_heating",
                include_str!("../../data/regression/efficiency_heating.txt"),
                CSV_WITH_HEADER,
            ),
            Self::EfficiencyCooling => BenchmarkSpec::new(
                "efficiency_cooling",
                include_str!("../../data/regression/efficiency_cooling.txt"),
                CSV_WITH_HEADER,
            ),
            Self::ForestFires => BenchmarkSpec::new(
                "forest_fires",
                include_str!("../../data/regression/forest_fires.txt"),
                CSV_WITH_HEADER,
            ),
            Self::ParkinsonUpdrs => BenchmarkSpec::new(
                "parkinson_updrs",
                include_str!("../../data/regression/parkinson_total_UPDRS.txt"),
                CSV_WITH_HEADER,
            ),
            Self::Ld50 => BenchmarkSpec::new(
                "ld50",
                include_str!("../../data/regression/ld50.txt"),
                CSV_WITH_HEADER,
            ),
            Self::Ppb => BenchmarkSpec::new(
                "ppb",
                include_str!("../../data/regression/ppb.txt"),
                CSV_WITH_HEADER,
            ),
            Self::Bioav => BenchmarkSpec::new(
                "bioav",
                include_str!("../../data/regression/bioavailability.txt"),
                CSV_WITH_HEADER,
            ),
        }
    }

    /// Returns all 16 bundled benchmark datasets in canonical order.
    #[must_use]
    pub const fn all() -> &'static [BenchmarkDataset] {
        &ALL_BENCHMARKS
    }

    /// Returns the snake_case identifier matching the loader name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.spec().name
    }
}

impl fmt::Display for BenchmarkDataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Loads one of the 16 bundled benchmark datasets.
pub fn load_benchmark(dataset: BenchmarkDataset) -> Result<Dataset> {
    let spec = dataset.spec();
    load_delimited_str(spec.data, spec.opts)
}

/// Loads the bundled [`BenchmarkDataset::ResidBuildSalePrice`] dataset (372 samples, 107 features).
pub fn load_resid_build_sale_price() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::ResidBuildSalePrice)
}

/// Loads the bundled [`BenchmarkDataset::Istanbul`] dataset (536 samples, 7 features).
pub fn load_istanbul() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::Istanbul)
}

/// Loads the bundled [`BenchmarkDataset::Airfoil`] dataset (1,503 samples, 5 features).
pub fn load_airfoil() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::Airfoil)
}

/// Loads the bundled [`BenchmarkDataset::BikeSharing`] dataset (731 samples, 13 features).
pub fn load_bike_sharing() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::BikeSharing)
}

/// Loads the bundled [`BenchmarkDataset::Boston`] dataset (506 samples, 13 features).
pub fn load_boston() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::Boston)
}

/// Loads the bundled [`BenchmarkDataset::BreastCancer`] dataset (569 samples, 30 features).
pub fn load_breast_cancer() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::BreastCancer)
}

/// Loads the bundled [`BenchmarkDataset::ConcreteSlump`] dataset (103 samples, 7 features).
pub fn load_concrete_slump() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::ConcreteSlump)
}

/// Loads the bundled [`BenchmarkDataset::ConcreteStrength`] dataset (1,005 samples, 8 features).
pub fn load_concrete_strength() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::ConcreteStrength)
}

/// Loads the bundled [`BenchmarkDataset::Diabetes`] dataset (442 samples, 10 features).
pub fn load_diabetes() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::Diabetes)
}

/// Loads the bundled [`BenchmarkDataset::EfficiencyHeating`] dataset (768 samples, 8 features).
pub fn load_efficiency_heating() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::EfficiencyHeating)
}

/// Loads the bundled [`BenchmarkDataset::EfficiencyCooling`] dataset (768 samples, 8 features).
pub fn load_efficiency_cooling() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::EfficiencyCooling)
}

/// Loads the bundled [`BenchmarkDataset::ForestFires`] dataset (513 samples, 43 features).
pub fn load_forest_fires() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::ForestFires)
}

/// Loads the bundled [`BenchmarkDataset::ParkinsonUpdrs`] dataset (5,875 samples, 19 features).
pub fn load_parkinson_updrs() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::ParkinsonUpdrs)
}

/// Loads the bundled [`BenchmarkDataset::Ld50`] dataset (234 samples, 626 features).
pub fn load_ld50() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::Ld50)
}

/// Loads the bundled [`BenchmarkDataset::Ppb`] dataset (131 samples, 626 features).
pub fn load_ppb() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::Ppb)
}

/// Loads the bundled [`BenchmarkDataset::Bioav`] dataset (358 samples, 241 features).
pub fn load_bioav() -> Result<Dataset> {
    load_benchmark(BenchmarkDataset::Bioav)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn assert_all_finite(ds: &Dataset, label: &str) {
        for c in 0..ds.n_features() {
            for (r, &v) in ds.x.col(c).iter().enumerate() {
                assert!(v.is_finite(), "{label}: non-finite x[{r}, {c}] = {v}");
            }
        }
        for (r, &v) in ds.y.iter().enumerate() {
            assert!(v.is_finite(), "{label}: non-finite y[{r}] = {v}");
        }
    }

    struct ExpectedBenchmark {
        variant: BenchmarkDataset,
        loader: fn() -> Result<Dataset>,
        name: &'static str,
        samples: usize,
        features: usize,
    }

    impl ExpectedBenchmark {
        const fn new(
            variant: BenchmarkDataset,
            loader: fn() -> Result<Dataset>,
            name: &'static str,
            samples: usize,
            features: usize,
        ) -> Self {
            Self {
                variant,
                loader,
                name,
                samples,
                features,
            }
        }
    }

    #[test]
    fn all_16_benchmarks_have_unique_names_and_exact_shapes() {
        use BenchmarkDataset::*;

        let expected = [
            ExpectedBenchmark::new(
                ResidBuildSalePrice,
                load_resid_build_sale_price,
                "resid_build_sale_price",
                372,
                107,
            ),
            ExpectedBenchmark::new(Istanbul, load_istanbul, "istanbul", 536, 7),
            ExpectedBenchmark::new(Airfoil, load_airfoil, "airfoil", 1503, 5),
            ExpectedBenchmark::new(BikeSharing, load_bike_sharing, "bike_sharing", 731, 13),
            ExpectedBenchmark::new(Boston, load_boston, "boston", 506, 13),
            ExpectedBenchmark::new(BreastCancer, load_breast_cancer, "breast_cancer", 569, 30),
            ExpectedBenchmark::new(ConcreteSlump, load_concrete_slump, "concrete_slump", 103, 7),
            ExpectedBenchmark::new(
                ConcreteStrength,
                load_concrete_strength,
                "concrete_strength",
                1005,
                8,
            ),
            ExpectedBenchmark::new(Diabetes, load_diabetes, "diabetes", 442, 10),
            ExpectedBenchmark::new(
                EfficiencyHeating,
                load_efficiency_heating,
                "efficiency_heating",
                768,
                8,
            ),
            ExpectedBenchmark::new(
                EfficiencyCooling,
                load_efficiency_cooling,
                "efficiency_cooling",
                768,
                8,
            ),
            ExpectedBenchmark::new(ForestFires, load_forest_fires, "forest_fires", 513, 43),
            ExpectedBenchmark::new(
                ParkinsonUpdrs,
                load_parkinson_updrs,
                "parkinson_updrs",
                5875,
                19,
            ),
            ExpectedBenchmark::new(Ld50, load_ld50, "ld50", 234, 626),
            ExpectedBenchmark::new(Ppb, load_ppb, "ppb", 131, 626),
            ExpectedBenchmark::new(Bioav, load_bioav, "bioav", 358, 241),
        ];

        let all = BenchmarkDataset::all();
        assert_eq!(all.len(), 16);

        let mut seen_names = HashSet::new();
        for (idx, exp) in expected.iter().enumerate() {
            assert_eq!(all[idx], exp.variant);
            assert_eq!(exp.variant.name(), exp.name);
            assert_eq!(exp.variant.to_string(), exp.name);
            assert!(seen_names.insert(exp.name));

            let via_enum = load_benchmark(exp.variant)
                .unwrap_or_else(|e| panic!("load_benchmark({}) failed: {e}", exp.name));
            let via_fn =
                (exp.loader)().unwrap_or_else(|e| panic!("loader fn for {} failed: {e}", exp.name));

            assert_eq!(
                (via_enum.n_samples(), via_enum.n_features()),
                (exp.samples, exp.features),
                "shape mismatch for {}",
                exp.name
            );
            assert_eq!(via_enum.y.len(), exp.samples);
            assert_eq!(via_enum, via_fn);
            assert_all_finite(&via_enum, exp.name);
        }
    }

    #[test]
    fn spot_check_boundary_values_across_formats() {
        let bike = load_bike_sharing().expect("bike_sharing should load");
        assert_eq!(bike.x.get(0, 0), 1.0); // season, after dropping dteday
        assert_eq!(bike.x.get(0, 12), 654.0); // registered
        assert_eq!(bike.y[0], 985.0); // cnt
        assert_eq!(*bike.y.last().expect("non-empty"), 2729.0);

        let airfoil = load_airfoil().expect("airfoil should load");
        assert_eq!(airfoil.x.get(0, 0), 800.0);
        assert!((airfoil.y[0] - 126.201).abs() < 1e-9);

        let istanbul = load_istanbul().expect("istanbul should load");
        assert!((istanbul.x.get(0, 0) - 0.00241066).abs() < 1e-12);
        assert!((istanbul.y[0] - (-0.000510833)).abs() < 1e-12);

        let resid = load_resid_build_sale_price().expect("resid should load");
        assert_eq!(resid.x.get(0, 0), 86.0);
    }
}
