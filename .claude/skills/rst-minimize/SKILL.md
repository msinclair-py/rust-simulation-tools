---
name: rst-minimize
description: Energy-minimize an AMBER system with rust_simulation_tools — steepest-descent + conjugate-gradient minimization (file-based or in-memory) with optional positional restraints, configurable cycles/cutoff/convergence, and energy breakdown. Use for energy minimization, structure relaxation, or restrained minimization.
---

# Energy minimization

Minimizes a system using steepest descent for the first `sd_cycles` followed by
conjugate gradient, returning relaxed coordinates (`result.positions`),
convergence info, and a full energy-component breakdown. Works with either
on-disk files or in-memory `AmberTopology` + NumPy arrays.

## Basic usage (files or in-memory)

```python
import rust_simulation_tools as rst
from rust_simulation_tools import minimize, MinimizeConfig

# From prmtop + inpcrd files:
result = minimize("system.prmtop", "system.inpcrd", output="minimized.inpcrd")

# Directly in memory (e.g. from SystemBuilder.parameterize or read_prmtop/read_inpcrd):
result = minimize(
    topo,
    coords,                              # (n_atoms, 3) float64 array in Å
    box_dimensions=system.box_dimensions,# [lx, ly, lz] in Å for periodic systems (None for GB/vacuum)
    output="minimized.inpcrd",           # optional; omit to stay purely in memory
)

result.positions      # (n_atoms, 3) float64 ndarray in Å
result.final_energy   # kcal/mol
result.final_rms      # kcal/(mol*Å)
result.cycles
result.converged      # bool
```

`minimize_topology(...)` is an alias with the exact same signature.

## Configuration & restraints

```python
config = MinimizeConfig(
    max_cycles=5000,         # total optimization steps
    sd_cycles=100,           # initial steepest-descent steps
    convergence_rms=0.01,    # stop when RMS gradient drops below this
    cutoff=10.0,             # nonbonded cutoff (Å)
    restraints="backbone",   # Subset selection: VMD string, Selection object, or atom indices
    restraint_weight=10.0,   # kcal/(mol*Å²)
    initial_step_size=0.01,  # optional initial step size (Å)
)
result = minimize(topo, coords, config=config, box_dimensions=box)
```

(`restraint_mask=` is still accepted as a legacy alias for `restraints=`, but
prefer `restraints=`.)

## Energy component breakdown

```python
ec = result.energy_components
ec.bond, ec.angle, ec.dihedral, ec.cmap
ec.vdw, ec.elec_direct, ec.elec_recip     # PME reciprocal-space term
ec.vdw_14, ec.elec_14                     # 1-4 scaled terms
ec.restraint                              # harmonic positional restraint energy
ec.total()
```

## Typical two-stage protocol

1. Restrained minimization (`restraints="backbone"`, `restraint_weight=10.0`) so
   solvent and sidechains relax around a fixed backbone.
2. Unrestrained minimization starting from `stage1.positions` (or stage-1
   inpcrd) with a tighter `convergence_rms`.

Full example: `examples/example_minimization.py`.
