---
name: rst-mmpbsa
description: Compute binding free energies with rust_simulation_tools' MM-PBSA / MM-GBSA implementation — trajectory-averaged ΔG with Generalized Born or Poisson-Boltzmann solvation, single-frame energies, per-residue decomposition, and entropy corrections. Use for binding free energy, MM-PBSA, MM-GBSA, solvation energy, per-residue decomposition, or interaction/quasi-harmonic entropy.
---

# MM-PBSA / MM-GBSA binding free energy

Computes ΔG_bind = ΔE_MM + ΔG_solv(GB or PB) + ΔG_SA between a receptor and a
ligand defined by VMD expressions, `Selection` objects, 0-based atom indices
(`receptor_selection=` / `ligand_selection=`), or 0-based residue indices
(`receptor_residues=` / `ligand_residues=`). Works on solvated **or** dry
topologies — explicit water and mobile ions are automatically stripped, and
`DecompositionResult` always reports **original (full) topology** 0-based
residue indices.

## Parameter objects

```python
from rust_simulation_tools import GbModel, GbParams, PbParams, SaParams

# GbModel options: GbModel.Hct, GbModel.ObcI, GbModel.ObcII
gb = GbParams(model=GbModel.ObcII, salt_concentration=0.15)                        # GB (fast)
pb = PbParams(grid_spacing=0.5, solvent_dielectric=80.0, salt_concentration=0.15)  # PB
sa = SaParams()   # nonpolar surface-area term (defaults are reasonable)
```
Pass `gb_params=` for MM-GBSA **or** `pb_params=` for MM-PBSA (not both).

## Trajectory-averaged binding energy

```python
topo = rst.read_prmtop("system.prmtop")   # or pass "system.prmtop" directly

result = rst.compute_binding_energy(
    topo,
    trajectory_path="trajectory.dcd",
    receptor_selection="protein",         # or receptor_residues=list(range(0, 250))
    ligand_selection="resname LIG",       # or ligand_residues=[250]
    gb_params=gb, sa_params=sa,           # or pb_params=pb
    start_frame=0, end_frame=None, stride=1,
    # trajectory_format="dcd" | "mdcrd" (auto-detected if omitted); has_box=True for boxed mdcrd
    # allow_covalent_cuts=False
)

result.mean_delta_total, result.std_delta_total, result.sem_delta_total   # kcal/mol
result.mean_delta_mm, result.mean_delta_polar, result.mean_delta_sa       # polar works for both GB & PB
result.frames                 # list[FrameEnergy] (each has .delta_mm, .delta_polar, .delta_sa, .delta_total)
result.last_frame_coords()    # (n_atoms, 3) ndarray of the last evaluated frame
```

Single frame:
```python
frame = rst.compute_binding_energy_single_frame(
    topo, coords,
    receptor_selection="protein", ligand_selection="resname LIG",
    gb_params=gb, sa_params=sa,
)
```

## Per-residue decomposition

```python
decomp = rst.decompose_binding_energy(
    topo, coords,
    receptor_selection="protein", ligand_selection="resname LIG",
    gb_params=gb, sa_params=sa,
)
for res in sorted(decomp.receptor_residues, key=lambda r: r.total())[:5]:
    print(f"{res.residue_label}{res.residue_index}: {res.total():.2f} kcal/mol")
# Also decomp.ligand_residues; each ResidueContribution has .vdw, .elec, .polar, .gb, .sa, .total()
```

## Individual energy terms (lower level)

```python
rst.compute_mm_energy(topo, coords, selection=None)        # -> MmEnergy (full or subset)
rst.compute_gb_energy(topo, coords, gb, selection=None)    # -> GbEnergy
rst.compute_pb_energy(topo, coords, pb, selection=None)    # -> PbEnergy
rst.compute_sa_energy(topo, coords, sa, selection=None)    # -> SaEnergy
```

## Entropy corrections

Both return `EntropyEstimate | None` (with `.minus_tds` in kcal/mol and
`.method`, or `None` if there are too few frames):

```python
ie = rst.interaction_entropy(result.frames, temperature=298.15)
qh = rst.quasi_harmonic_entropy(trajectory_3d, masses, temperature=298.15)
```

## Scaling out

`compute_binding_energy` releases the GIL during the heavy work, so it
parallelizes well across systems with Parsl/multiprocessing — see
`examples/example_parsl_mmpbsa.py`. Core example: `examples/example_mmpbsa.py`.
