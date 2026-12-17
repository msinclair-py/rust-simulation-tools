# rust-simulation-tools

**AMBER system preparation, ligand parameterization, energy minimization, and trajectory analysis in native Rust — packaged for Python with zero external binary dependencies.**

`rust-simulation-tools` internalizes the AMBER preparation and analysis pipeline (`tleap`, `antechamber`, `sqm`, `sander` minimization, `cpptraj` analysis, and `MMPBSA.py`) into a single `pip`/`uv`-installable Python package backed by pure-Rust domain crates. Every physics kernel and topology writer is continuously validated term-by-term against **AmberTools 26.0** in CI (see [Validation & Benchmarks](validation/README.md)).

## Capabilities at a Glance

| Stage | What it covers | Key Python entry points |
| :--- | :--- | :--- |
| **System Building** | Load a Parameter set (`ff19SB` + CMAP, `Lipid21`, `GAFF2`, `OPC`) and Frcmod overlays; solvate, add ions, and write `Prmtop`/`Inpcrd`/PDB | `SystemBuilder`, `System` |
| **Ligand Parameterization** | Ring/aromaticity perception, `GAFF2` atom typing, and semiempirical `AM1-BCC` or Gasteiger partial charges from SDF/mol2 | `parameterize_ligand`, `compute_am1_charges` |
| **Energy Minimization** | Steepest-descent + conjugate-gradient minimization with PME electrostatics, 1-4 scaling, CMAP forces, and harmonic restraints | `minimize`, `minimize_topology`, `MinimizeConfig` |
| **I/O & Selections** | Read AMBER `Prmtop`/`Inpcrd`, binary `DCD`, and ASCII `mdcrd`; query a Topology with VMD-style Subset selection expressions | `read_prmtop`, `read_inpcrd`, `DcdReader`, `MdcrdReader`, `topo.select(...)` |
| **Trajectory Analysis** | Whole-Fragment PBC unwrapping, Kabsch RMSD alignment, Shrake–Rupley SASA (isolated or in context), and per-residue LJ/Coulomb fingerprints | `unwrap_system`, `unwrap_dcd`, `kabsch_align`, `compute_sasa_from_topology`, `FingerprintSession` |
| **MM-PBSA/GBSA & Scoring** | End-state binding free energy (`OBC-I`/`OBC-II` GB or multigrid PB + nonpolar SA) with automatic solvent/ion stripping, per-residue decomposition, entropy, and `ipSAE`/`pDockQ`/`LIS` interface scoring | `compute_binding_energy`, `decompose_binding_energy`, `interaction_entropy`, `quasi_harmonic_entropy`, `compute_ipsae` |

## Installation

Prebuilt wheels are published on PyPI for **Python 3.11–3.15** on Linux (`x86_64`) and macOS (`arm64`):

=== "uv"

    ```bash
    uv pip install rust-simulation-tools
    ```

=== "pip"

    ```bash
    pip install rust-simulation-tools
    ```

To build from source (requires Rust stable and `maturin`):

```bash
git clone https://github.com/msinclair-py/rust-simulation-tools.git
cd rust-simulation-tools
uv pip install maturin numpy
maturin develop --release
```

## Quickstart

Build a solvated protein–ligand system with `ff19SB` + `GAFF2`/`AM1-BCC` + `OPC`, minimize it with backbone restraints, and analyze the resulting coordinates — all in Python without external binaries:

```python
from rust_simulation_tools import (
    MinimizeConfig,
    SystemBuilder,
    compute_sasa_from_topology,
    minimize,
    read_inpcrd,
    read_prmtop,
)

# 1. Build and solvate a protein-ligand complex
builder = SystemBuilder()
builder.load_protein_ff19sb()
builder.load_gaff2()
builder.load_water_opc()

protein = builder.load_pdb("protein.pdb")
ligand = builder.load_ligand("ligand.sdf", net_charge=0)

system = builder.combine([protein, ligand])
builder.solvate_box(system, buffer=12.0)  # Å
builder.add_salt(system, "Na+", "Cl-", concentration=0.150)  # neutralize + 150 mM
builder.write_amber(system, "complex.prmtop", "complex.inpcrd")

# 2. Relax clashes with PME energy minimization
result = minimize(
    "complex.prmtop",
    "complex.inpcrd",
    config=MinimizeConfig(
        max_cycles=5000,
        sd_cycles=100,
        restraints="backbone",
        restraint_weight=10.0,  # kcal/(mol·Å²)
    ),
    output="minimized.inpcrd",
)
print(f"Final energy: {result.final_energy:.2f} kcal/mol (converged={result.converged})")

# 3. Query the Topology and compute SASA
topo = read_prmtop("complex.prmtop")
coords, _ = read_inpcrd("minimized.inpcrd")
pocket = topo.select("protein and within 5.0 of resname LIG", coordinates=coords)
sasa = compute_sasa_from_topology(topo, coords, selection="resname LIG", in_context=True)
print(f"Pocket atoms: {pocket.n_atoms} | Ligand SASA in complex: {sasa['total']:.1f} Å²")
```

## AMBER Unit Conventions

!!! important "End-to-end AMBER units (ADR-0002)"
    All Python and Rust APIs use **AMBER units** consistently without edge conversions. You can chain coordinates, cutoffs, radii, LJ parameters (`sigmas()`, `epsilons()`), interaction fingerprints, minimizer outputs, and MM-PBSA/GBSA energies directly without `nm`/`Å` or `kJ`/`kcal` conversions.

| Quantity | Unit | Notes |
| :--- | :--- | :--- |
| **Lengths & coordinates** | Å | Applies to `read_inpcrd`, `DcdReader`, `MdcrdReader`, `unwrap_dcd`, `Selection.positions`, VMD `within` cutoffs, radii, and LJ \(\sigma\) |
| **Surface areas** | Å² | Applies to all SASA functions (`calculate_sasa`, `compute_sasa_from_topology`, etc.) and nonpolar SA terms |
| **Energies** | kcal/mol | Applies to MM energies, minimization, interaction fingerprints, LJ \(\varepsilon\), MM-PBSA/GBSA, and entropy estimates |
| **Partial charges** | Elementary charge (`e`) | AMBER's internal \(18.2223\) charge scaling factor is strictly confined to `Prmtop` reading and writing |

## Performance at a Glance

Benchmarked in `--release` mode against pinned **AmberTools 26.0** (`sqm`, `antechamber`, `sander`, `MMPBSA.py`, `cpptraj`); full parity metrics and timing tables live in [Validation & Benchmarks](validation/README.md):

![Computational Efficiency Comparison](validation/performance_comparison.svg)

## Where to Go Next

- **User Guides** — End-to-end workflows with runnable examples:
  [System Building & Parameterization](guides/system-building.md),
  [Ligand Parameterization](guides/ligand-parameterization.md),
  [Minimization & Molecular Mechanics](guides/minimization.md),
  [Trajectory Analysis & Wrapping](guides/trajectories.md),
  [Selections, SASA & Interaction Fingerprints](guides/selections-sasa-fingerprints.md),
  [MM-PBSA/GBSA & Entropy](guides/mmpbsa.md), and
  [ipSAE Interface Scoring](guides/ipsae.md).
- **[Python API Reference](api/index.md)** — Domain-grouped reference for all 38 classes and 41 functions with NumPy array shapes, types, and unit conventions.
- **[Validation & Benchmarks](validation/README.md)** — Differential parity against AmberTools 26.0 (`tleap`, `antechamber`, `sqm`, `sander`, `MMPBSA.py`, `cpptraj`) and kernel/pipeline benchmarks.
- **[Concepts & Glossary](glossary.md)** — Canonical domain terminology (`Topology`, `Prmtop`, `Inpcrd`, `Parameter set`, `Frcmod`, `CMAP`, `Fragment`, `Subset selection`).
