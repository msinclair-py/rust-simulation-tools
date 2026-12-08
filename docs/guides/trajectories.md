# Trajectory Analysis & Wrapping

Stream binary `DCD` and AMBER ASCII `mdcrd` trajectories, unwrap periodic boundary jumps coherently by bonded [Fragment](../glossary.md), and superpose frames with Kabsch RMSD alignment.

!!! important "AMBER unit conventions"
    All trajectory readers, unwrapping routines, and alignment functions use **AMBER units** end-to-end:

    - **Coordinates & box lengths:** Å
    - **Unit-cell angles:** degrees

    No `nm`/`Å` conversion is needed when chaining `read_inpcrd`, `DcdReader`, `MdcrdReader`, `unwrap_dcd`, `unwrap_system`, and `kabsch_align`.

---

## Loading a Topology and Single-Frame Coordinates

Most trajectory workflows start by loading an AMBER [Prmtop](../glossary.md) into an in-memory [Topology](../glossary.md). If you also have a single-frame [Inpcrd](../glossary.md) coordinate file (for example, a minimized reference structure), load it with `read_inpcrd`:

```python
from rust_simulation_tools import read_inpcrd, read_prmtop

topo = read_prmtop("complex.prmtop")
ref_coords, ref_box = read_inpcrd("minimized.inpcrd")

print(f"Topology: {topo.n_atoms} atoms, {topo.n_residues} residues")
print(f"Reference shape: {ref_coords.shape} (Å)")
if ref_box is not None:
    print(f"Periodic box: {ref_box} Å")
```

---

## Reading Binary DCD Trajectories

### Inspecting Header Metadata

Use `read_dcd_header` to inspect frame count, atom count, timestep metadata, and unit-cell presence without reading coordinate frames into memory:

```python
from rust_simulation_tools import read_dcd_header

header = read_dcd_header("production.dcd")
print(f"Frames: {header['n_frames']}, Atoms: {header['n_atoms']}")
print(f"Has unit cell: {header['has_unit_cell']}, 64-bit: {header['is_64bit']}")
```

### Streaming and Random Access with `DcdReader`

`DcdReader` supports sequential streaming (`read_frame`), random access (`seek`, `read_frame_at`), and bulk loading (`read_all`). Coordinates are returned in **Å**, and unit-cell records are returned as `[a, b, c, alpha, beta, gamma]` (lengths in **Å**, angles in **degrees**):

```python
from rust_simulation_tools import DcdReader

reader = DcdReader("production.dcd")
print(f"Trajectory: {reader.n_frames} frames, {reader.n_atoms} atoms")

# Stream frame-by-frame without loading the entire trajectory into RAM
while (frame := reader.read_frame()) is not None:
    coords, unit_cell = frame  # coords: (n_atoms, 3) in Å
    # process coords ...

# Random access to a specific 0-based frame
frame_10 = reader.read_frame_at(10)
if frame_10 is not None:
    coords_10, cell_10 = frame_10

# Or load all frames into contiguous NumPy arrays
reader.seek(0)
trajectory, unit_cells = reader.read_all()
# trajectory: (n_frames, n_atoms, 3) in Å
# unit_cells: (n_frames, 6) [a, b, c, alpha, beta, gamma] or None
```

---

## Reading AMBER ASCII (`mdcrd`) Trajectories

AMBER ASCII trajectory files (`.mdcrd` / `.crd`) do not store atom counts or box flags in a binary header, so pass `n_atoms` from the matching `Topology` and set `has_box` accordingly:

```python
from rust_simulation_tools import MdcrdReader, read_prmtop

topo = read_prmtop("complex.prmtop")
reader = MdcrdReader("production.mdcrd", n_atoms=topo.n_atoms, has_box=True)

# Iterate coordinates directly (each frame has shape (n_atoms, 3) in Å)
for i, coords in enumerate(reader):
    if i < 3:
        print(f"Frame {i}: COM = {coords.mean(axis=0)} Å")

# Or read coordinates together with periodic box lengths [lx, ly, lz] in Å
reader_with_box = MdcrdReader("production.mdcrd", n_atoms=topo.n_atoms, has_box=True)
while (item := reader_with_box.read_frame_with_box()) is not None:
    coords, box_lengths = item
```

---

## Periodic Boundary Unwrapping by Fragment

During periodic MD simulations, molecules can wrap across box boundaries and appear split across opposite faces of the unit cell. A [Fragment](../glossary.md) is a covalently connected molecule or user-grouped set of atoms that is reconstructed whole in frame 0 and unwrapped coherently across subsequent frames.

### One-Step Streaming Unwrap from DCD (`unwrap_dcd`)

`unwrap_dcd` reads, slices (`start_frame`, `end_frame`, `stride`), and unwraps a DCD trajectory in a single Rust pass. Passing `topology=topo` automatically derives covalent Fragments from the Topology's bond graph:

```python
import numpy as np
from rust_simulation_tools import read_prmtop, unwrap_dcd

topo = read_prmtop("complex.prmtop")

# Read and unwrap frames 100..1000 every 5th frame, keeping bonded Fragments whole
unwrapped, box_lengths = unwrap_dcd(
    "production.dcd",
    start_frame=100,
    end_frame=1000,
    stride=5,
    topology=topo,
)
print(f"Unwrapped shape: {unwrapped.shape} (Å)")
print(f"Box lengths shape: {box_lengths.shape} (Å)")

# Verify displacement continuity for atom 0
displacement = np.linalg.norm(unwrapped[-1, 0] - unwrapped[0, 0])
print(f"Atom 0 net displacement: {displacement:.1f} Å")
```

### In-Memory Unwrapping (`unwrap_system`) and Custom Fragments

When coordinates are already in memory (for example, from `DcdReader.read_all()` or `MdcrdReader`), use `unwrap_system`. It preserves input floating-point precision (`float32` or `float64`) and requires orthorhombic box lengths of shape `(n_frames, 3)` in **Å**.

!!! note "Slicing unit cells from `DcdReader.read_all()`"
    `DcdReader.read_all()` returns `unit_cells` with 6 columns (`[a, b, c, alpha, beta, gamma]`), while `unwrap_system` expects `(n_frames, 3)` box lengths `[a, b, c]`. Slice `unit_cells[:, :3]` when passing DCD unit cells to `unwrap_system`.

```python
import numpy as np
from rust_simulation_tools import DcdReader, read_prmtop, unwrap_system

topo = read_prmtop("complex.prmtop")
trajectory, unit_cells = DcdReader("production.dcd").read_all()

# Unwrap using covalent Fragments inferred from Topology bonds
unwrapped = unwrap_system(trajectory, unit_cells[:, :3], topology=topo)
```

To keep non-covalently bound partners (such as a protein receptor and a small-molecule ligand) in the same periodic image, assign them the same Fragment ID via `fragment_indices`:

```python
# Group protein + ligand into Fragment 0; keep each remaining atom in its own Fragment
fragment_ids = np.arange(1, topo.n_atoms + 1, dtype=np.int64)
complex_atoms = topo.select("protein or resname LIG").indices
fragment_ids[complex_atoms] = 0

unwrapped_complex = unwrap_system(
    trajectory,
    unit_cells[:, :3],
    fragment_indices=fragment_ids,
    topology=topo,
)
```

---

## Kabsch RMSD Alignment

After unwrapping periodic boundary jumps, use `kabsch_align` to compute the optimal rigid-body rotation and translation that minimizes RMSD over a chosen [Subset selection](../glossary.md) (such as protein backbone atoms) and apply it to all atoms in every frame:

```python
import numpy as np
from rust_simulation_tools import kabsch_align, read_prmtop, unwrap_dcd

topo = read_prmtop("complex.prmtop")
unwrapped, _ = unwrap_dcd("production.dcd", topology=topo)

# Align every frame onto frame 0 using protein backbone atoms
backbone = topo.select("backbone")
reference = unwrapped[0].copy()
aligned = kabsch_align(unwrapped, reference, backbone.indices)

# Compare backbone RMSD (in Å) before and after alignment
ref_bb = reference[backbone.indices]
raw_rmsd = np.sqrt(np.mean(np.sum((unwrapped[-1, backbone.indices] - ref_bb) ** 2, axis=1)))
fit_rmsd = np.sqrt(np.mean(np.sum((aligned[-1, backbone.indices] - ref_bb) ** 2, axis=1)))
print(f"Last-frame backbone RMSD: {raw_rmsd:.2f} Å -> {fit_rmsd:.2f} Å")
```

The resulting `aligned` array (shape `(n_frames, n_atoms, 3)` in **Å**) can be passed directly into downstream analyses such as [SASA calculations](selections-sasa-fingerprints.md#solvent-accessible-surface-area-sasa) or [quasi-harmonic entropy](mmpbsa.md#quasi-harmonic-entropy).

---

## Related Documentation

- **[Trajectories & Wrapping API Reference](../api/trajectories.md)** — Full signatures and parameter details for `DcdReader`, `MdcrdReader`, `read_dcd_header`, `unwrap_system`, `unwrap_dcd`, and `kabsch_align`.
- **[Selections, SASA & Fingerprints Guide](selections-sasa-fingerprints.md)** — Query Topologies with VMD expressions, compute SASA, and stream interaction fingerprints.
- **[Concepts & Glossary](../glossary.md)** — Definitions of `Topology`, `Prmtop`, `Inpcrd`, `Fragment`, and `Subset selection`.
