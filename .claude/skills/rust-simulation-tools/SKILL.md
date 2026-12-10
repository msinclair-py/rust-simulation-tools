---
name: rust-simulation-tools
description: Overview and entry point for the rust_simulation_tools Python package (MD analysis and AMBER workflows in Rust/PyO3). Use when installing or building the package, loading AMBER topologies/coordinates/trajectories, or routing to a capability-specific skill.
---

# rust_simulation_tools

`rust_simulation_tools` (import alias `rst`) is a high-performance molecular
dynamics toolkit written in Rust and exposed to Python via PyO3 (with PEP 561
type stubs). It parses AMBER files, runs VMD-style selections, computes
SASA/alignment/fingerprints, builds simulation systems, parameterizes ligands,
minimizes energy, and computes MM-PBSA/GBSA binding free energies — without
OpenMM, AmberTools, or MDAnalysis at runtime.

All APIs use **AMBER units** end to end: Å (lengths/coordinates), Å² (SASA),
kcal/mol (energies), `e` (charges), amu (masses), degrees (angles), K
(temperature), M (concentrations).

## Installation

From PyPI:
```bash
uv pip install rust-simulation-tools
```

From source (this repo) — requires `maturin` and Python dev headers:
```bash
uv venv .venv && source .venv/bin/activate
uv pip install maturin numpy pytest
maturin develop --release          # builds crates/bindings and installs into the venv
```
After editing any Rust source, re-run `maturin develop --release` to rebuild.
Run the test suite with `pytest tests/ -v`.

## Importing

```python
import rust_simulation_tools as rst
from rust_simulation_tools import read_prmtop, read_inpcrd, DcdReader
```

## Loading topologies & trajectories

```python
topo = rst.read_prmtop("system.prmtop")         # -> AmberTopology
coords, box = rst.read_inpcrd("system.inpcrd")  # coords: (n_atoms, 3) Å, box: [lx, ly, lz] | None
sub = rst.extract_subtopology(topo, atom_indices)

# DCD trajectories (bulk or streaming)
header = rst.read_dcd_header("trajectory.dcd")  # metadata dict without reading frames
dcd = rst.DcdReader("trajectory.dcd")
trajectory, boxes = dcd.read_all()              # (n_frames, n_atoms, 3) Å, (n_frames, 6) | None
# Streaming / random access: dcd.read_frame(), dcd.read_frame_at(i), dcd.seek(i)

# AMBER ASCII trajectories (iterable)
mdcrd = rst.MdcrdReader("traj.mdcrd", topo.n_atoms, has_box=True)
for frame in mdcrd:                             # (n_atoms, 3) Å; or mdcrd.read_frame_with_box()
    ...
```

A Topology (`AmberTopology`) exposes `.n_atoms`, `.n_residues`, `.atom_names`,
`.residue_labels`, `.charges()`, `.sigmas()`, `.epsilons()`, `.bonds()`,
`.select(expr, coordinates=None)`, `.select_atoms(...)`,
`.build_selection(residue_indices)`, and `.build_resmap()`. You can also obtain
a Topology directly in memory from `SystemBuilder.parameterize(system)` without
writing a prmtop file.

## Which skill to use

| Task | Skill |
|------|-------|
| Build a solvated/implicit system, add salt/ions, parameterize in-memory or write prmtop/inpcrd | `rst-build-system` |
| Assign GAFF2 types + AM1-BCC/Gasteiger charges; raw AM1 charges | `rst-parameterize-ligand` |
| VMD selections, SASA, Kabsch alignment, PBC unwrapping | `rst-trajectory-analysis` |
| Per-residue LJ & electrostatic interaction fingerprints | `rst-fingerprint` |
| MM-PBSA / MM-GBSA binding free energy, per-residue decomposition, entropy | `rst-mmpbsa` |
| Energy minimization (file-based or in-memory) with optional restraints | `rst-minimize` |
| ipSAE / pDockQ / LIS interface confidence scoring | `rst-ipsae` |

Runnable example scripts for every workflow live in `examples/` at the repo root.
