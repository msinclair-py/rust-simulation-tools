---
name: rst-trajectory-analysis
description: Analyze MD trajectories and topologies with rust_simulation_tools — VMD-style atom selections with property access, SASA (per-atom/per-residue/trajectory), Kabsch alignment, and PBC fragment unwrapping. Use for atom selections, SASA, RMSD alignment, or PBC unwrapping.
---

# Trajectory & topology analysis

## VMD-style atom selections

`topo.select(expression, coordinates=None)` returns a `Selection` object with
direct property access (no manual array slicing). `topo.select_atoms(...)`
returns just the sorted `list[int]` of 0-based atom indices.

```python
protein = topo.select("protein")
ca      = topo.select("protein and name CA")
ca.n_atoms, ca.n_residues
ca.indices          # numpy int64 array of 0-based atom indices
ca.masses, ca.charges, ca.radii   # per-atom property arrays
ca.atom_names, ca.residue_names   # lists
ca.total_mass(), ca.total_charge()

# Distance selections require coordinates (Å):
near = topo.select("protein and within 5.0 of resname LIG", coordinates=coords)
near.positions          # (n_atoms, 3) Å (or update later via near.set_positions(coords))
near.has_positions
near.unique_residue_names, near.unique_residue_indices

# Set operations:
charged   = topo.select("charge < -0.5 or charge > 0.5")
sidechain = topo.select("sidechain")
both = sidechain & charged   # & intersection, | union, - difference
```

Supported keywords:
- Convenience: `protein`, `backbone`, `sidechain`, `water`, `hydrogen`, `all`, `none`
- String match: `name CA`, `resname ALA`, `type CT`
- Ranges: `resid 1-50` (1-based), `resindex 0-49` (0-based), `index 0-99` (0-based atom)
- Numeric comparisons: `charge`, `mass`, `radius`, `sigma`, `epsilon`
- Spatial & boolean: `within R of <sel>` (Å), `and`, `or`, `not`, parentheses

Full example: `examples/example_selections_and_properties.py`.

## SASA (solvent accessible surface area)

```python
sasa = rst.compute_sasa_from_topology(topo, coords)   # topology supplies radii
sasa["total"]        # float, Å²
sasa["per_atom"]     # ndarray (n_atoms,)
sasa["per_residue"]  # ndarray (n_residues,), ordered by residue index

traj_sasa = rst.compute_sasa_trajectory_from_topology(topo, trajectory)
# traj_sasa["total"] -> ndarray (n_frames,)
# traj_sasa["per_residue"] -> list of per-frame dicts (residue_idx -> area)

# Subset SASA — selection accepts a Selection, VMD string, or 0-based atom indices
# (or pass residue_indices=... instead of selection=...):
prot_sasa   = rst.compute_sasa_from_topology(topo, coords, selection="protein")
pocket_sasa = rst.compute_sasa_from_topology(
    topo, coords, selection="resid 45-60", in_context=True, context="protein",
)
```

Lower-level array functions (all accept `selection=`, `in_context=`, `context=`):
`calculate_sasa`, `calculate_sasa_trajectory`, `calculate_residue_sasa`,
`calculate_total_sasa`, plus `get_vdw_radius(element)` and
`get_radii_array(elements)` for Bondi radii in Å.

## Alignment (Kabsch / RMSD fit)

```python
backbone = topo.select("backbone")
aligned  = rst.kabsch_align(trajectory, trajectory[0], backbone.indices)
# Minimizes RMSD of each frame to the reference using align_indices atoms.
```

## PBC unwrapping

```python
# Stream & unwrap directly from a DCD file (with optional frame range & topology fragments):
unwrapped, boxes = rst.unwrap_dcd(
    "trajectory.dcd",
    start_frame=0, end_frame=None, stride=1,
    topology=topo,            # or fragment_indices=...
)

# Unwrap an in-memory (n_frames, n_atoms, 3) trajectory:
unwrapped = rst.unwrap_system(trajectory, boxes, topology=topo)
```

## Interaction fingerprints

For per-residue Lennard-Jones and electrostatic interaction fingerprints
(`FingerprintSession`, `FingerprintMode`, `compute_fingerprints`), use the
`rst-fingerprint` skill.

Full example: `examples/example_trajectory_analysis.py`.
