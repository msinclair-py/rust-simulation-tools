# Rust Simulation Tools

[![CI/CD](https://github.com/msinclair-py/rust-simulation-tools/workflows/CI%2FCD/badge.svg)](https://github.com/msinclair-py/rust-simulation-tools/actions)
[![PyPI version](https://img.shields.io/pypi/v/rust-simulation-tools)](https://pypi.org/project/rust-simulation-tools/)
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://msinclair-py.github.io/rust-simulation-tools/)

**AMBER system preparation, ligand parameterization, energy minimization, and trajectory analysis in native Rust — packaged for Python with zero external binary dependencies.**

Read the full documentation at **[msinclair-py.github.io/rust-simulation-tools](https://msinclair-py.github.io/rust-simulation-tools/)**.

Most Python molecular dynamics pipelines still stitch together Conda-installed Fortran/C binaries (`tleap`, `antechamber`, `sqm`, `MMPBSA.py`) via shell scripts and temporary files, alongside separate trajectory libraries that disagree on units. `rust-simulation-tools` internalizes that workflow into a single `pip`/`uv`-installable package: build simulation-ready AMBER topologies with `ff19SB`, `Lipid21`, `GAFF2`, and `OPC`, assign `AM1-BCC` ligand charges from scratch, run PME energy minimization, and analyze trajectories or MM-PBSA/GBSA binding free energies directly in memory.

Under the hood, this project is also part of a broader push in the Rust ecosystem to build native, composable molecular simulation infrastructure. Every parser, force-field kernel, and solver lives in a standalone Rust crate — continuously verified term-by-term against AmberTools (`tleap` and `sander`) in CI — while the Python layer (`rst-bindings`) only translates between Python/NumPy and Rust types.

## Capabilities at a Glance

| Stage | What it covers | Key Python entry points |
| :--- | :--- | :--- |
| **System Building** | Parameterize proteins (`ff19SB` + CMAP), lipids (`Lipid21`), ligands (`GAFF2`), water (`OPC`), and ions; solvate and write `prmtop`/`inpcrd`/PDB | `SystemBuilder`, `System` |
| **Ligand Parameterization** | Ring/aromaticity perception, `GAFF2` atom typing, and semiempirical `AM1-BCC` or Gasteiger partial charges from SDF/mol2 | `parameterize_ligand`, `compute_am1_charges` |
| **Energy Minimization** | Steepest-descent + conjugate-gradient minimization with PME electrostatics, 1-4 scaling, CMAP forces, and harmonic restraints | `minimize`, `minimize_topology`, `MinimizeConfig` |
| **I/O & Selections** | Read AMBER `prmtop`/`inpcrd`, binary `DCD`, and ASCII `mdcrd`; query topologies with a VMD-style selection language | `read_prmtop`, `read_inpcrd`, `DcdReader`, `MdcrdReader`, `topo.select(...)` |
| **Trajectory Analysis** | Whole-fragment PBC unwrapping, Kabsch RMSD alignment, Shrake–Rupley SASA (isolated or in context), and per-residue LJ/Coulomb fingerprints | `unwrap_system`, `unwrap_dcd`, `kabsch_align`, `compute_sasa_from_topology`, `FingerprintSession` |
| **MM-PBSA/GBSA & Scoring** | End-state binding free energy (`OBC-I`/`OBC-II` GB or multigrid PB + nonpolar SA) with automatic solvent/ion stripping, per-residue decomposition, entropy, and `ipSAE`/`pDockQ`/`LIS` interface scoring | `compute_binding_energy`, `decompose_binding_energy`, `interaction_entropy`, `quasi_harmonic_entropy`, `compute_ipsae` |

## Installation

Prebuilt wheels are published on PyPI for **Python 3.11–3.15** on Linux (`x86_64`) and macOS (`arm64`):

```bash
uv pip install rust-simulation-tools
# or: pip install rust-simulation-tools
```

To build from source (requires Rust stable and `maturin`):

```bash
git clone https://github.com/msinclair-py/rust-simulation-tools.git
cd rust-simulation-tools
uv pip install maturin numpy
maturin develop --release
```

## Units Convention

All Python and Rust APIs use **AMBER units** end-to-end ([ADR-0002](https://github.com/msinclair-py/rust-simulation-tools/blob/main/docs/adr/0002-amber-units-across-rust-and-python.md)):

- **Lengths & coordinates:** Å
- **Surface areas:** Å²
- **Energies:** kcal/mol
- **Partial charges:** elementary charge (`e`) — AMBER's internal `18.2223` scaling is confined strictly to `prmtop` reading and writing

Coordinates, cutoffs, radii, LJ parameters (`sigmas()`, `epsilons()`), fingerprints, minimizer outputs, and solvation energies can be chained directly without `nm`/`Å` or `kJ`/`kcal` conversions.

---

## Python Walkthrough

Runnable scripts covering every workflow below live in [`examples/`](https://github.com/msinclair-py/rust-simulation-tools/tree/main/examples).

### 1. Build, Parameterize & Minimize a Protein–Ligand System

`SystemBuilder` prepares solvated or implicit-solvent AMBER systems without an AmberTools installation, and `minimize` relaxes clashes before production MD in OpenMM, AMBER, or NAMD:

```python
import rust_simulation_tools as rst
from rust_simulation_tools import MinimizeConfig, SystemBuilder, minimize

builder = SystemBuilder()
builder.load_protein_ff19sb()
builder.load_gaff2()
builder.load_water_opc()

# Load protein (PDB/mmCIF) and auto-parameterize ligand (GAFF2 + AM1-BCC)
protein = builder.load_pdb("protein.pdb")
ligand = builder.load_ligand("ligand.sdf", net_charge=0)

system = builder.combine([protein, ligand])
builder.solvate_box(system, buffer=12.0)
builder.add_salt(system, "Na+", "Cl-", concentration=0.150)  # neutralize + 150 mM
builder.write_amber(system, "complex.prmtop", "complex.inpcrd")

# Standalone ligand parameterization to mol2 is also available directly:
rst.parameterize_ligand("ligand.sdf", "ligand_gaff2.mol2", net_charge=0, charge_method="am1bcc")

# Steepest-descent + conjugate-gradient minimization with backbone restraints
res = minimize(
    "complex.prmtop",
    "complex.inpcrd",
    config=MinimizeConfig(max_cycles=5000, sd_cycles=100, restraint_mask="backbone", restraint_weight=10.0),
    output="minimized.inpcrd",
)
ec = res.energy_components  # bond, angle, dihedral, cmap, vdw, elec_direct, elec_recip, vdw_14, elec_14, restraint
print(f"Final energy: {res.final_energy:.2f} kcal/mol (CMAP={ec.cmap:.2f}, converged={res.converged})")
```

### 2. Selections, Unwrapping, Alignment & SASA

Topologies support VMD-style selections (`protein`, `backbone`, `sidechain`, `water`, `name`, `resname`, `resid`, `charge`, `mass`, `sigma`, `epsilon`, `within <Å> of ...`, boolean `and`/`or`/`not`, and set operators `&`, `|`, `-`):

```python
from rust_simulation_tools import (
    DcdReader,
    compute_sasa_from_topology,
    kabsch_align,
    read_inpcrd,
    read_prmtop,
    unwrap_system,
)

topo = read_prmtop("complex.prmtop")
coords, _ = read_inpcrd("minimized.inpcrd")
trajectory, boxes = DcdReader("production.dcd").read_all()

# Keep bonded fragments whole across periodic boundaries, then align on backbone
unwrapped = unwrap_system(trajectory, boxes, topology=topo)
backbone = topo.select("backbone")
aligned = kabsch_align(unwrapped, unwrapped[0], backbone.indices)

# Distance selection and SASA (isolated subset vs. occluded in complex context)
pocket = topo.select("protein and within 5.0 of resname LIG", coordinates=coords)
isolated_sasa = compute_sasa_from_topology(topo, coords, selection="resname LIG")
buried_sasa = compute_sasa_from_topology(topo, coords, selection="resname LIG", in_context=True)
print(f"Pocket atoms: {pocket.n_atoms} | Ligand SASA: {isolated_sasa['total']:.1f} -> {buried_sasa['total']:.1f} Å²")
```

### 3. MM-PBSA / MM-GBSA & Interaction Fingerprints

`compute_binding_energy` automatically strips explicit water and mobile ions, evaluates `MM + GB/PB + SA` across a trajectory, and pairs with per-residue decomposition, entropy estimates, or frame-by-frame nonbonded fingerprinting:

```python
from rust_simulation_tools import (
    FingerprintMode,
    FingerprintSession,
    GbModel,
    GbParams,
    SaParams,
    compute_binding_energy,
    decompose_binding_energy,
)

binding = compute_binding_energy(
    topo,
    "production.dcd",
    receptor_selection="protein",
    ligand_selection="resname LIG",
    gb_params=GbParams(model=GbModel.ObcII, salt_concentration=0.15),  # or pb_params=PbParams(...)
    sa_params=SaParams(),
)
print(f"ΔG_bind = {binding.mean_delta_total:.2f} ± {binding.std_delta_total:.2f} kcal/mol")

decomp = decompose_binding_energy(
    topo, coords, receptor_selection="protein", ligand_selection="resname LIG"
)
for r in sorted(decomp.receptor_residues, key=lambda r: r.total())[:5]:
    print(f"  {r.residue_label}{r.residue_index}: {r.total():.2f} kcal/mol")

# Stream per-residue LJ and electrostatic interaction fingerprints over a trajectory
session = FingerprintSession("complex.prmtop", "production.dcd")
session.set_target_residues(topo.select("protein").unique_residue_indices.tolist())
session.set_binder_residues(topo.select("resname LIG").unique_residue_indices.tolist())
session.set_fingerprint_mode(FingerprintMode.Target)
lj_fp, es_fp = next(iter(session))
```

### 4. Interface Confidence Scoring (`ipSAE`)

Score predicted biomolecular complexes from AlphaFold-Multimer, Boltz, or Chai using per-residue `pLDDT` (`0–100`) and flattened `PAE` (`N*N` in Å):

```python
import numpy as np
from rust_simulation_tools import compute_ipsae

plddt = np.load("plddt.npy")
pae = np.load("pae.npy").ravel()

scores = compute_ipsae("predicted_complex.cif", plddt, pae)
for pair in scores["max_pairs"]:
    print(f"{pair['chain1']}-{pair['chain2']}: ipSAE={pair['ipSAE']:.3f}, pDockQ={pair['pDockQ']:.3f}, LIS={pair['LIS']:.3f}")
```

---

## Rust Workspace & Architecture

Rather than embedding simulation logic inside PyO3 glue code, `rust-simulation-tools` is organized as a pure-Rust Cargo workspace ([ADR-0001](https://github.com/msinclair-py/rust-simulation-tools/blob/main/docs/adr/0001-python-bindings-only-translate.md)). Every domain crate compiles, tests (`cargo test --workspace --exclude rst-bindings`), and benchmarks independently of Python, making them directly reusable in Rust-native simulation and ML tooling:

| Crate | Responsibility |
| :--- | :--- |
| `crates/core` (`rst-core`) | Unified `Topology` model, `prmtop`/`inpcrd`/`DCD` I/O, VMD selection parser, Kabsch alignment, PBC fragment unwrapping, interaction fingerprints |
| `crates/mm` (`rst-mm`) | Shared AMBER molecular-mechanics energy model: bonds, angles, dihedrals, 1-4 `SCEE`/`SCNB` pairs, `ff19SB` CMAP bicubic splines, LJ & Coulomb kernels |
| `crates/sasa` (`rst-sasa`) | Rayon-parallelized Shrake–Rupley solvent-accessible surface area calculator |
| `crates/am1` (`rst-am1`) | Semiempirical `AM1` SCF electronic-structure solver and Mulliken population analysis |
| `crates/antechamber` (`rst-antechamber`) | Small-molecule perception (rings, aromaticity), `GAFF2` atom typing, `AM1-BCC` bond-charge corrections, and Gasteiger charges |
| `crates/tleap` (`rst-tleap`) | Force-field/frcmod/off library loaders, structure builders (PDB/mmCIF/mol2/SDF), OPC box solvation, counterion/salt placement, and `prmtop` writer |
| `crates/minimize` (`rst-minimize`) | Smooth PME reciprocal-space electrostatics, analytical forces (including CMAP & harmonic restraints), steepest-descent/conjugate-gradient minimizer |
| `crates/mmpbsa` (`rst-mmpbsa`) | `OBC-I`/`OBC-II` Generalized Born, multigrid Poisson–Boltzmann, nonpolar SA, solvent stripping, per-residue decomposition, interaction & quasi-harmonic entropy |
| `crates/ipsae` (`rst-ipsae`) | `ipSAE`, `pDockQ`, `pDockQ2`, `LIS`, and `ipTM` interface scoring over PDB/mmCIF models |
| `crates/bindings` (`rst-bindings`) | Thin PyO3 + `rust-numpy` translation layer producing the `rust_simulation_tools` Python extension |

## Validation Against AmberTools

Every physics kernel and topology writer is differentially validated in CI against pinned **AmberTools 26.0** (`tleap`, `antechamber`, `sqm`, `sander`, `MMPBSA.py`; see [ADR-0003](https://github.com/msinclair-py/rust-simulation-tools/blob/main/docs/adr/0003-ambertools-is-the-prmtop-oracle-for-now.md)). Full parity metrics and regeneration instructions live in [`docs/validation/README.md`](docs/validation/README.md).

| Domain | AmberTools Oracle | Parity Summary |
| :--- | :--- | :--- |
| **Ligand Parameterization** (`rst-am1`, `rst-antechamber`) | `sqm` + `antechamber` (66-ligand corpus) | 100% `GAFF2` / BCC atom & bond type match; AM1 Mulliken & AM1-BCC single-point parity within `≤ 0.015 e` |
| **MM Energies & Forces** (`rst-mm`, `rst-minimize`) | `sander` (`ff19SB` + CMAP, `GAFF2`, `ntr=1`, PME) | All 8 MM energy terms within `10⁻³ kcal/mol`; analytical forces match `sander` across vacuum, restrained, and solvated PME |
| **Energy Minimization** (`rst-minimize`) | `sander` `imin=1` (clashing `GAFF2` ligand & `ff19SB` peptide) | Ligand final energy within `0.0012 kcal/mol`; resolves `>10⁴ kcal/mol` peptide clash with 0 chirality inversions or amide flips |
| **MM-GBSA / MM-PBSA** (`rst-mmpbsa`) | `sander` + `MMPBSA.py` (5,757-atom solute, 3 complexes) | Effective Born radii `Rᵢ` within `10⁻³ Å`; GB `EGB`/`ΔGB` within `0.05–0.15 kcal/mol`; per-residue decomposition `ρ ≥ 0.95` |
| **End-to-End MD Stability** (`rst-tleap`, `rst-minimize` → `sander`) | `sander` NVE & NPT (`ff19SB` + OPC + 0.15 M NaCl) | `sander` runs cleanly on `rst-tleap` + `rst-minimize` outputs: 0 SHAKE/barostat errors, conserved NVE energy, physical NPT density |

<p align="center">
  <img src="docs/validation/am1bcc_parity.svg" alt="AM1-BCC Charge Parity" width="49%" />
  <img src="docs/validation/mm_forces_parity.svg" alt="MM Forces and Energies Parity" width="49%" />
</p>
<p align="center">
  <img src="docs/validation/minimization_parity.svg" alt="Energy Minimization Parity" width="49%" />
  <img src="docs/validation/mmpbsa_parity.svg" alt="MM-PBSA and MM-GBSA Parity" width="49%" />
</p>
<p align="center">
  <img src="docs/validation/md_stability.svg" alt="sander NVE and NPT MD Stability" width="49%" />
  <img src="docs/validation/performance_comparison.svg" alt="Computational Efficiency Comparison" width="49%" />
</p>

Domain terminology and design decisions are documented in [`GLOSSARY.md`](https://github.com/msinclair-py/rust-simulation-tools/blob/main/GLOSSARY.md) and [`docs/adr/`](https://github.com/msinclair-py/rust-simulation-tools/tree/main/docs/adr).

## AI Agent Skills

The [`skills/`](https://github.com/msinclair-py/rust-simulation-tools/tree/main/skills) directory ships portable `SKILL.md` guides (`rst-build-system`, `rst-parameterize-ligand`, `rst-minimize`, `rst-trajectory-analysis`, `rst-mmpbsa`, `rst-ipsae`) that teach coding agents such as Claude Code how to drive the library accurately. See [`skills/README.md`](https://github.com/msinclair-py/rust-simulation-tools/blob/main/skills/README.md) to install them into another project or user config.

## Development

```bash
# Rust workspace tests & lints
cargo test --workspace --exclude rst-bindings
cargo clippy --workspace --all-targets -- -D warnings

# Python extension & test suite
maturin develop --release
pytest tests/ -v
```

## License

MIT License
