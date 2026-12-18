# AmberTools Validation Report

Automated differential validation of `rust-simulation-tools` against pinned **AmberTools 26.0** (`tleap`, `antechamber`, `sqm`, `sander`, `MMPBSA.py`, `cpptraj`).

## Summary Metrics

| Validation Suite | AmberTools Oracle | Measured Parity |
| :--- | :--- | :--- |
| **AM1-BCC Charges** (`rst-am1` / `rst-antechamber`) | `sqm` + `antechamber` (66 ligands, 798 atoms) | R² = `0.999997`, RMSE = `0.0005 e`, max \|Δq\| = `0.0101 e`, type mismatches = `0/0/0` |
| **MM Energies & Forces** (`rst-mm` / `rst-minimize`) | `sander` (7 fixtures, vacuum + `ntr=1` + PME) | Max \|ΔE\| = `4.97e-05 kcal/mol`; vacuum force R² = `1.000000` (RMSE `1.51e-05`); PME force R² = `1.000000` |
| **MM-GBSA / MM-PBSA** (`rst-mmpbsa`) | `sander` + `MMPBSA.py` (5,757-atom Born radii, 3 complexes) | Born Rᵢ max \|ΔR\| = `5.15e-05 Å`; GB R² = `1.000000` (RMSE `0.003 kcal/mol`); decomp min ρ = `1.000` |
| **Energy Minimization** (`rst-minimize`) | `sander` `imin=1` (clashing GAFF2 ligand & `ff19SB` peptide) | Ligand \|ΔE_final\| = `0.0021 kcal/mol`; peptide clash `11,406` → `-63.08 kcal/mol` (0/6 chiral inv, 0/5 amide flips) |
| **MD Stability Smoke** (`rst-tleap` → `rst-minimize` → `sander`) | `sander` NVE & NPT (`ff19SB` + OPC + 0.15 M NaCl) | NVE drift = `1.41e-05 kcal/(mol·atom)`; NPT final ρ = `0.9226 g/cm³`; 0 SHAKE errors |

## Parity & Stability Figures

### 1. AM1 Mulliken & AM1-BCC Charge Parity (66 Ligands)

![AM1-BCC Charge Parity](./am1bcc_parity.svg)

### 2. Analytical Force Parity & Per-Term MM Energy Residuals

![MM Forces and Energies Parity](./mm_forces_parity.svg)

### 3. Energy Minimization Parity (`rst-minimize` vs `sander` `imin=1`)

![Energy Minimization Parity](./minimization_parity.svg)

### 4. MM-GBSA / MM-PBSA Born Radii, Solvation & Per-Residue Decomposition

![MM-PBSA/GBSA Parity](./mmpbsa_parity.svg)

### 5. End-to-End `sander` NVE & NPT MD Stability

![MD Stability](./md_stability.svg)

## Computational Efficiency

### Kernel Compute Time

Apples-to-apples internal compute kernels (`--release` Rust, with Rayon multi-threading on GB/PB, vs AmberTools internal timers):

| Workflow | AmberTools Internal Timer | `rust-simulation-tools` (ms) | AmberTools 26.0 (ms) | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| AM1-BCC Parameterization vs direct sqm (66 ligands, maxcyc=0) | direct `sqm` (`maxcyc=0`) | `61.88` | `1,805.51` | **29.2×** |
| Minimization: ff19SB Peptide (106 atoms) | `sander` `Runmd Time` | `23.48` | `60.00` | **2.6×** |
| GB + Born Radii (5,757 atoms, 4 runs; Rayon) | `sander` `Runmd Time` | `163.98` | `3,190.00` | **19.5×** |
| MM-PBSA (3 complexes × 2 configs; Rayon) | `sander` `Runmd Time` | `946.74` | `4,840.00` | **5.1×** |
| Per-Residue Decomp (3 complexes × 2 modes; Rayon) | `sander` `Runmd Time` | `1.97` | `640.00` | **325×** |
| Kabsch Alignment (500 frames × 1,000 atoms) | `cpptraj` `Trajectory Process` | `1.25` | `3.30` | **2.7×** |
| PBC Unwrapping (500 frames × 1,000 atoms) | `cpptraj` `Trajectory Process` | `2.41` | `3.20` | **1.3×** |

### End-to-End Pipeline Time

Full end-to-end wall-clock pipeline time (`--release` in-memory Rust vs AmberTools 26.0 CLI executables including startup and file I/O):

| Workflow | `rust-simulation-tools` (ms) | AmberTools 26.0 (ms) | Speedup |
| :--- | ---: | ---: | ---: |
| AM1-BCC Parameterization (66 ligands, maxcyc=0) | `61.88` | `13,681.05` | **221×** |
| AM1-BCC Parameterization (66 ligands, default) | `61.88` | `39,958.15` | **646×** |
| Minimization: GAFF2 Ligand (21 atoms) | `1.00` | `74.85` | **75.1×** |
| Minimization: ff19SB Peptide (106 atoms) | `23.48` | `213.30` | **9.1×** |
| GB + Born Radii (5,757 atoms, 4 runs) | `163.98` | `3,473.01` | **21.2×** |
| MM-GBSA (3 complexes × 4 configs) | `9.59` | `11,779.92` | **1,228×** |
| MM-PBSA (3 complexes × 2 configs) | `946.74` | `8,797.10` | **9.3×** |
| Per-Residue Decomp (3 complexes × 2 modes) | `1.97` | `6,830.85` | **3,467×** |
| Kabsch Alignment (500 frames × 1,000 atoms) | `1.25` | `82.32` | **66.1×** |
| PBC Unwrapping (500 frames × 1,000 atoms) | `2.41` | `81.91` | **34.0×** |

### 6. Computational Efficiency Comparison

![Computational Efficiency Comparison](./performance_comparison.svg)

## Regenerating These Figures

With AmberTools (`antechamber`, `sqm`, `sander`, `MMPBSA.py`, `cpptraj`) and `matplotlib` on `PATH`:

```bash
export RST_REQUIRE_AMBERTOOLS=1
export RST_VALIDATION_OUT=/tmp/rst-validation-metrics
rm -rf "$RST_VALIDATION_OUT"

cargo test --release -p rst-core --test cpptraj_parity -- --nocapture
cargo test --release -p rst-mm --test mm_reference -- --nocapture
cargo test --release -p rst-minimize --test sander_oracle -- --nocapture
cargo test --release -p rst-antechamber --test ambertools_oracle -- --ignored --nocapture
cargo test --release -p rst-tleap --test ambertools_md_smoke -- --nocapture
cargo test --release -p rst-mmpbsa --test ambertools_validation -- --nocapture

python3 scripts/generate_validation_plots.py \
  --input "$RST_VALIDATION_OUT" \
  --output docs/validation
```
