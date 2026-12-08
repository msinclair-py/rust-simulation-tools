# Selections, SASA & Interaction Fingerprints

Query an AMBER [Topology](../glossary.md) with VMD-style [Subset selection](../glossary.md) expressions, compute Shrake–Rupley solvent-accessible surface areas (SASA) in isolation or within a complex context, and stream per-residue Lennard-Jones and electrostatic interaction fingerprints over trajectories.

!!! important "AMBER unit conventions"
    All selection, SASA, and interaction-fingerprint APIs use **AMBER units** end-to-end:

    - **Coordinates, `within` cutoffs, radii, and LJ \(\sigma\):** Å
    - **Solvent-accessible surface areas (SASA):** Å²
    - **Interaction energies and LJ \(\varepsilon\):** kcal/mol
    - **Partial atomic charges:** elementary charge (`e`)
    - **Atomic masses:** amu

---

## VMD-Style Subset Selections

Calling `topo.select(expression, coordinates=...)` evaluates a VMD-style selection expression and returns a `Selection` object with direct property access — no manual NumPy slicing required. If you only need raw 0-based atom indices, call `topo.select_atoms(expression, coordinates=...)`.

### Supported Selection Keywords

| Category | Examples |
| :--- | :--- |
| **Biomolecular macros** | `protein`, `backbone`, `sidechain`, `water` |
| **Identifiers** | `name CA`, `resname LIG`, `resid 45-60`, `resid 10 20 30` |
| **Physical properties** | `charge < -0.5`, `mass > 12.0`, `sigma > 3.0`, `epsilon > 0.1` |
| **Spatial distance** | `within 5.0 of resname LIG` (distance cutoff in **Å**; requires `coordinates`) |
| **Boolean & set logic** | `and`, `or`, `not`, parentheses `(...)`, and Python set operators `&`, `|`, `-` |

### Querying Properties, Coordinates, and Set Operations

```python
import numpy as np
from rust_simulation_tools import read_inpcrd, read_prmtop

topo = read_prmtop("complex.prmtop")
coords, _ = read_inpcrd("minimized.inpcrd")

# Object-oriented property access directly on Selection
ca = topo.select("protein and name CA")
print(f"CA atoms: {ca.n_atoms} across {ca.n_residues} residues")
print(f"Total mass: {ca.total_mass():.2f} amu | Net charge: {ca.total_charge():.4f} e")
print(f"First 5 charges (e): {ca.charges[:5]}")

# Attach coordinates to access Selection.positions (Å) and distance queries
pocket = topo.select("protein and within 5.0 of resname LIG", coordinates=coords)
print(f"Pocket atoms: {pocket.n_atoms}")
print(f"Pocket residues: {pocket.unique_residue_names}")
print(f"Pocket center of geometry: {pocket.positions.mean(axis=0)} Å")

# Combine selections with intersection (&), union (|), and difference (-)
sidechain = topo.select("sidechain")
charged = topo.select("charge < -0.5 or charge > 0.5")
charged_sidechain = sidechain & charged
non_backbone_protein = topo.select("protein") - topo.select("backbone")
```

To reuse an existing `Selection` across trajectory frames without re-parsing the expression, call `selection.set_positions(frame_coords)` to update its attached coordinates in Å.

---

## Solvent-Accessible Surface Area (SASA)

`rust-simulation-tools` implements a Rayon-parallelized Shrake–Rupley SASA calculator. Both single-frame and trajectory functions accept `probe_radius` (default `1.4` Å) and `n_sphere_points` (default `960`).

### Topology-Backed Single-Frame and Trajectory SASA

`compute_sasa_from_topology` and `compute_sasa_trajectory_from_topology` pull atomic radii and residue mappings directly from an `AmberTopology` and accept any `Subset selection` (`Selection` object, VMD expression string, or 0-based atom indices) or `residue_indices`:

```python
import numpy as np
from rust_simulation_tools import (
    DcdReader,
    compute_sasa_from_topology,
    compute_sasa_trajectory_from_topology,
    read_prmtop,
)

topo = read_prmtop("complex.prmtop")
trajectory, _ = DcdReader("production.dcd").read_all()

# Single-frame SASA for the protein (isolated from explicit solvent)
sasa = compute_sasa_from_topology(topo, trajectory[0], selection="protein")
print(f"Frame 0 protein SASA: {sasa['total']:.1f} Å²")

# Find the 5 most solvent-exposed residues
per_residue = sasa["per_residue"]
for res_idx in np.argsort(per_residue)[::-1][:5]:
    print(f"  {topo.residue_labels[res_idx]} {res_idx + 1}: {per_residue[res_idx]:.1f} Å²")

# Trajectory-wide protein SASA
traj_sasa = compute_sasa_trajectory_from_topology(topo, trajectory, selection="protein")
print(f"Mean SASA: {traj_sasa['total'].mean():.1f} ± {traj_sasa['total'].std():.1f} Å²")
```

### Isolated vs. In-Context (Buried) SASA

By default (`in_context=False`), `selection` is evaluated in isolation (ignoring all non-selected atoms). Set `in_context=True` to occlude the selected atoms by the rest of the system, or pass an explicit `context` selection (for example, `context="protein or resname LIG"` to exclude explicit water molecules while keeping protein occlusion):

```python
# Compare isolated ligand SASA vs. ligand SASA occluded by the protein receptor
lig_isolated = compute_sasa_from_topology(
    topo, trajectory[0], selection="resname LIG"
)
lig_in_complex = compute_sasa_from_topology(
    topo,
    trajectory[0],
    selection="resname LIG",
    in_context=True,
    context="protein or resname LIG",
)

buried_sasa = lig_isolated["total"] - lig_in_complex["total"]
print(f"Ligand SASA: {lig_isolated['total']:.1f} -> {lig_in_complex['total']:.1f} Å²")
print(f"Buried surface area: {buried_sasa:.1f} Å²")
```

### Array-Based SASA Without a Topology

When working with coordinates outside an AMBER `Topology`, build Bondi van der Waals radii with `get_radii_array` (or `get_vdw_radius`) and call `calculate_sasa`, `calculate_sasa_trajectory`, `calculate_residue_sasa`, or `calculate_total_sasa`:

```python
import numpy as np
from rust_simulation_tools import calculate_sasa, calculate_total_sasa, get_radii_array

coords = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]])  # Å
radii = get_radii_array(["C", "N", "O"])                                # Å
residue_indices = np.array([0, 0, 1], dtype=np.int64)

result = calculate_sasa(coords, radii, residue_indices, probe_radius=1.4)
total_only = calculate_total_sasa(coords, radii, probe_radius=1.4)
print(f"Total SASA: {result['total']:.2f} Å² (check: {total_only:.2f} Å²)")
```

---

## Interaction Fingerprints

Interaction fingerprints decompose nonbonded protein–ligand or protein–protein contact energies into per-residue Lennard-Jones (van der Waals) and Coulombic electrostatic vectors in **kcal/mol**.

### Streaming Fingerprints with `FingerprintSession`

`FingerprintSession` attaches to an `AmberTopology` (or Prmtop path) and an optional DCD trajectory. Define the `target` and `binder` groups via `set_target_selection` / `set_binder_selection` (accepting VMD expressions, `Selection` objects, or atom indices) or by 0-based residue indices (`set_target_residues` / `set_binder_residues`):

```python
import numpy as np
from rust_simulation_tools import FingerprintMode, FingerprintSession

session = FingerprintSession("complex.prmtop", "production.dcd")
session.set_target_selection("protein")
session.set_binder_selection("resname LIG")
session.set_fingerprint_mode(FingerprintMode.Target)
session.return_residue_names = True

lj_frames, es_frames = [], []
residue_names = None

for lj_fp, es_fp, names in session:
    lj_frames.append(lj_fp)
    es_frames.append(es_fp)
    if residue_names is None:
        residue_names = list(names)

lj_frames = np.asarray(lj_frames)  # shape (n_frames, n_target_residues), kcal/mol
es_frames = np.asarray(es_frames)  # shape (n_frames, n_target_residues), kcal/mol

# Top 5 stabilizing target residues by mean total nonbonded energy
mean_total = (lj_frames + es_frames).mean(axis=0)
for idx in np.argsort(mean_total)[:5]:
    print(
        f"  {residue_names[idx]:<6} "
        f"LJ={lj_frames[:, idx].mean():7.2f}  "
        f"Elec={es_frames[:, idx].mean():7.2f}  "
        f"Total={mean_total[idx]:7.2f} kcal/mol"
    )
```

Switch perspective to the binder residues with `FingerprintMode.Binder` and `session.seek(0)`. Because pairwise interactions are symmetric, the sum over target residues equals the sum over binder residues for any frame:

```python
session.set_fingerprint_mode(FingerprintMode.Binder)
session.seek(0)
binder_lj, binder_es, _ = next(iter(session))
print(f"Frame 0 binder total: {(binder_lj.sum() + binder_es.sum()):.2f} kcal/mol")
```

For in-memory frames (without a DCD file), construct `FingerprintSession(topo)` and call `session.compute_frame(coords)` directly.

### Low-Level Array Entry Point (`compute_fingerprints`)

If you are building custom pipelines with pre-extracted NumPy arrays, `compute_fingerprints` accepts contiguous AMBER-unit arrays directly (`positions` and `sigmas` in **Å**, `epsilons` in **kcal/mol**, `charges` in **`e`**):

```python
from rust_simulation_tools import compute_fingerprints, read_inpcrd, read_prmtop

topo = read_prmtop("complex.prmtop")
coords, _ = read_inpcrd("minimized.inpcrd")
resmap_indices, resmap_offsets = topo.build_resmap()
binder_indices = topo.select("resname LIG").indices

vdw_fp, elec_fp = compute_fingerprints(
    coords,
    topo.charges(),
    topo.sigmas(),
    topo.epsilons(),
    resmap_indices,
    resmap_offsets,
    binder_indices,
)
print(f"Per-residue LJ shape: {vdw_fp.shape} (kcal/mol)")
```

---

## Related Documentation

- **[Selections, SASA & Fingerprints API Reference](../api/selections-sasa-fingerprints.md)** — Full signatures for `Selection`, all SASA functions, `FingerprintMode`, `FingerprintSession`, and `compute_fingerprints`.
- **[Trajectory Analysis & Wrapping Guide](trajectories.md)** — Read and unwrap trajectories before computing SASA or fingerprints.
- **[MM-PBSA/GBSA & Entropy Guide](mmpbsa.md)** — End-state binding free energies and per-residue decomposition.
- **[Concepts & Glossary](../glossary.md)** — Definitions of `Topology` and `Subset selection`.
