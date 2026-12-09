---
name: rst-fingerprint
description: Compute per-residue Lennard-Jones and electrostatic interaction fingerprints in kcal/mol with rust_simulation_tools' FingerprintSession or compute_fingerprints. Use for interaction fingerprints, per-residue target/binder interaction energies, streaming DCD fingerprints, or single-frame residue contact energies.
---

# Interaction fingerprints

`FingerprintSession` computes per-residue Lennard-Jones (van der Waals) and
electrostatic interaction energies (kcal/mol) between a **target** group and a
**binder** group. It accepts either an in-memory `AmberTopology` or a prmtop
path, and either streams a DCD trajectory or evaluates in-memory frames.

## Streaming a DCD trajectory

```python
import numpy as np
from rust_simulation_tools import FingerprintSession, FingerprintMode

# Topology can be a prmtop path or an in-memory AmberTopology
session = FingerprintSession("system.prmtop", "trajectory.dcd")

# Define target and binder using VMD expressions, Selection objects, or atom indices
session.set_target_selection("resname LIG")
session.set_binder_selection("protein")
# Or by 0-based residue indices:
# session.set_target_residues(range(10))
# session.set_binder_residues(range(10, session.n_residues))

session.return_residue_names = True   # yields (vdw, elec, labels); default False -> (vdw, elec)

vdw_frames, elec_frames = [], []
for vdw, elec, labels in session:
    vdw_frames.append(vdw)
    elec_frames.append(elec)

vdw_matrix = np.array(vdw_frames)     # shape (n_frames, n_fingerprint_residues)
elec_matrix = np.array(elec_frames)   # kcal/mol
```

Distance-based selections (e.g. `"protein and within 6.0 of resname LIG"`)
accept a `coordinates=` array:
`session.set_binder_selection("protein and within 6.0 of resname LIG", coordinates=coords)`.

## Switching mode & rewinding

`FingerprintMode` controls which side's residues are reported:
- `FingerprintMode.Target` (default): one entry per target residue (interactions with all binder atoms).
- `FingerprintMode.Binder`: one entry per binder residue (interactions with all target atoms).

```python
session.set_fingerprint_mode(FingerprintMode.Binder)
session.seek(0)

# Step frame-by-frame manually if needed:
frame = session.compute_next_frame()   # returns tuple or None at EOF
```

Because interactions are pairwise, `sum(vdw) + sum(elec)` in `Target` mode
equals `sum(vdw) + sum(elec)` in `Binder` mode for the same frame.

## In-memory / single-frame evaluation

Omit `dcd_path` to evaluate arbitrary coordinate arrays `(n_atoms, 3)` in Å
(e.g. from `read_inpcrd`, `SystemBuilder.parameterize`, or `minimize`):

```python
session = FingerprintSession(topo)
session.set_target_selection("resname LIG")
session.set_binder_selection("protein")

vdw, elec = session.compute_frame(coords)   # shape (n_fingerprint_residues,), kcal/mol
```

## Session introspection

- `session.n_atoms`, `session.n_residues`, `session.n_frames`, `session.current_frame`
- `session.fingerprint_mode`, `session.n_fingerprint_residues`, `session.residue_labels` (active mode)
- `session.target_residue_indices`, `session.target_residue_labels`
- `session.binder_residue_indices`, `session.binder_residue_labels`

## Low-level array entry point

When working directly with NumPy arrays (all AMBER units: Å, `e`, kcal/mol):

```python
resmap_indices, resmap_offsets = topo.build_resmap()
vdw, elec = rst.compute_fingerprints(
    positions=coords,
    charges=topo.charges(),
    sigmas=topo.sigmas(),
    epsilons=topo.epsilons(),
    resmap_indices=resmap_indices,
    resmap_offsets=resmap_offsets,
    binder_indices=binder_atom_indices,   # 1D int64 array of 0-based atom indices
)
```

Full example: `examples/example_fingerprint.py`.
