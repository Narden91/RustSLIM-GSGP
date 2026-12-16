# Figures

All three figures compare `RustSlimGSGP` (`slim_gsgp`, `--release`, `f64`) against upstream Python `DALabNOVA/slim` (`0.1.10`, CPU, PyTorch `float32` default) on an Intel Core Ultra 9 285H (Windows 11, 31.43 GiB RAM).

- Palette: Palette A (dusty teal, sand, olive) from `figstyle.py`
  - `RustSlimGSGP` (`n_jobs = 1`): `#46788E` (solid fill, circle marker)
  - `RustSlimGSGP` (`n_jobs = 4`, Rayon): `#78B7C9` (dotted hatch / diamond marker)
  - Python `slim_gsgp` parent process: `#E58B7B` (diagonal hatch, square marker)
  - Python `joblib` child workers: `#F6E093` (backslash hatch)
  - Bit-exact (`0.0`) reference marker: `#97B319` (diamond marker)
  - Connectors and dividers: `#BDBDBD`
- Export format: A4 double-column width (170 mm), vector PDF (Type 42 fonts) and 600 dpi PNG.

## Files

- `fig1_speedup.{pdf,png}`: end-to-end solve + predict wall-clock speedups across 11 benchmark cases (17.6x to 327.5x on 1 thread; 205.4x and 1,048.3x* on 4 threads) and `elite.predict` inference latency (16x to 351x on single-thread cases).
- `fig2_equivalence.{pdf,png}`: deterministic operator and thread parity (`|Rust - reference| <= 8.9e-16`, 11 of 14 checks bit-exact at `0.0`) alongside 15-seed test RMSE distributions across four benchmarks on identical deterministic splits (Mann-Whitney U `p` from `0.06` to `0.87`).
- `fig3_memory.{pdf,png}`: single-process peak working set across all 11 cases (`6.7` to `19.6 MB` for Rust vs `617` to `680 MB` for Python parent) and total OS process-tree working set at 1 vs 4 threads on Parkinson (`12.3 MB` Rust GP 4t and `19.6 MB` Rust SLIM 4t vs `3,041 MB` across 6 Python `joblib` processes).
