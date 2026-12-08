# AmberTools Validation Report

Automated differential validation of `rust-simulation-tools` against pinned **AmberTools 26.0** (`tleap`, `antechamber`, `sqm`, `sander`, `MMPBSA.py`).

## Summary Metrics

| Validation Suite | AmberTools Oracle | Measured Parity |
| :--- | :--- | :--- |
| **AM1-BCC Charges** (`rst-am1` / `rst-antechamber`) | `sqm` + `antechamber` (66 ligands, 798 atoms) | R² = `0.999997`, RMSE = `0.0005 e`, max \|Δq\| = `0.0101 e`, type mismatches = `0/0/0` |
| **MM Energies & Forces** (`rst-mm` / `rst-minimize`) | `sander` (7 fixtures, vacuum + `ntr=1` + PME) | Max \|ΔE\| = `4.97e-05 kcal/mol`; vacuum force R² = `1.000000` (RMSE `1.51e-05`); PME force R² = `1.000000` |
| **MM-GBSA / MM-PBSA** (`rst-mmpbsa`) | `sander` + `MMPBSA.py` (5,757-atom Born radii, 3 complexes) | Born Rᵢ max \|ΔR\| = `5.15e-05 Å`; GB R² = `1.000000` (RMSE `0.003 kcal/mol`); decomp min ρ = `1.000` |
| **Energy Minimization** (`rst-minimize`) | `sander` `imin=1` (clashing GAFF2 ligand & `ff19SB` peptide) | Ligand \|ΔE_final\| = `0.0012 kcal/mol`; peptide clash `11,406` → `-31.06 kcal/mol` (0/6 chiral inv, 0/5 amide flips) |
| **MD Stability Smoke** (`rst-tleap` → `rst-minimize` → `sander`) | `sander` NVE & NPT (`ff19SB` + OPC + 0.15 M NaCl) | NVE drift = `6.12e-05 kcal/(mol·atom)`; NPT final ρ = `0.9209 g/cm³`; 0 SHAKE errors |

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

## Regenerating These Figures

With AmberTools (`antechamber`, `sqm`, `sander`, `MMPBSA.py`) and `matplotlib` on `PATH`:

```bash
export RST_REQUIRE_AMBERTOOLS=1
export RST_VALIDATION_OUT=/tmp/rst-validation-metrics
rm -rf "$RST_VALIDATION_OUT"

cargo test --release -p rst-mm --test mm_reference -- --nocapture
cargo test --release -p rst-minimize --test sander_oracle -- --nocapture
cargo test --release -p rst-antechamber --test ambertools_oracle -- --ignored --nocapture
cargo test --release -p rst-tleap --test ambertools_md_smoke -- --nocapture
cargo test --release -p rst-mmpbsa --test ambertools_validation -- --nocapture

python3 scripts/generate_validation_plots.py \
  --input "$RST_VALIDATION_OUT" \
  --output docs/validation
```
