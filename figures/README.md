# Figures (`RustSlimGSGP` vs Python `slim_gsgp`)

- **Palette:** `A` (Dusty teal / sand / olive) from `manuscript-figures/scripts/figstyle.py`
  - RustSlimGSGP (`n_jobs = 1`): `#46788E` (solid fill, circle marker `o`)
  - RustSlimGSGP (`n_jobs = 4` Rayon): `#78B7C9` (`...` hatch, circle marker `o`)
  - Python `slim_gsgp` parent: `#E58B7B` (`///` hatch, square marker `s`)
  - Python `joblib` child workers: `#F6E093` (`\\\` hatch)
  - Bit-exact (`0.0`) reference marker: `#97B319` (diamond marker `D`)
  - Neutral connectors / dividers: `#BDBDBD`
- **Export:** A4 double-column width (`170 mm`), vector PDF (Type 42 fonts) and 600 dpi PNG.

## Files

- `fig1_speedup.{pdf,png}` — End-to-end solve + predict wall-clock speedups (11 benchmark cases) and `elite.predict` inference latency.
- `fig2_equivalence.{pdf,png}` — Deterministic operator and thread parity (`|Rust - reference| <= 8.9e-16`, 11/14 bit-exact) plus 15-seed Test RMSE equivalence across 4 benchmarks on identical deterministic splits.
- `fig3_memory.{pdf,png}` — Single-process peak working set across all 11 cases and total OS process-tree memory at 1 vs 4 threads on Parkinson.
