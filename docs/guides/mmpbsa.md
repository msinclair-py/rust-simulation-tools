# MM-PBSA/GBSA & Entropy

Compute end-state binding free energies using Generalized Born (`MM-GBSA`) or finite-difference Poisson–Boltzmann (`MM-PBSA`) continuum solvation paired with nonpolar surface-area (`SA`) terms, per-residue decomposition, and binding entropy estimates — all directly from AMBER topologies and trajectories with automatic solvent stripping.

$$\Delta G_{\text{bind}} = \Delta E_{\text{MM}} + \Delta G_{\text{polar}} + \Delta G_{\text{SA}} - T\Delta S$$

!!! important "AMBER unit conventions"
    All MM-PBSA/GBSA and entropy APIs use **AMBER units** end-to-end:

    - **Energies & entropy (\(-T\Delta S\)):** kcal/mol
    - **Coordinates, grid spacing, cutoffs, & Born radii:** Å
    - **Surface areas (SASA):** Å²
    - **Surface tension (\(\gamma\)):** kcal/(mol·Å²)
    - **Temperature:** K (default `298.15` K)
    - **Salt concentration:** mol/L (M)

---

## Defining Receptor and Ligand Selections

`compute_binding_energy`, `compute_binding_energy_single_frame`, and `decompose_binding_energy` work seamlessly on **both solvated and dry (stripped)** Topologies. Only atoms belonging to the receptor and ligand selections are retained — explicit water molecules and mobile ions are stripped automatically from each trajectory frame.

You can specify receptor and ligand groups in either of two ways:

- **VMD [Subset selection](../glossary.md) strings or `Selection` objects** via `receptor_selection` and `ligand_selection` (recommended for readability).
- **0-based residue indices** (relative to the full input [Topology](../glossary.md)) via `receptor_residues` and `ligand_residues`.

!!! tip "Covalent-bond safety guard"
    By default (`allow_covalent_cuts=False`), MM-PBSA functions raise a `ValueError` if your receptor and ligand selections sever a covalent bond. Pass `allow_covalent_cuts=True` only if you intentionally want to split a covalently linked system (emitting a `RuntimeWarning`).

---

## Trajectory-Averaged MM-GBSA

Pass `GbParams` (selecting `GbModel.Hct` for `igb=1`, `GbModel.ObcI` for `igb=2`, or `GbModel.ObcII` for `igb=5`) and `SaParams` to `compute_binding_energy`. Frame slicing (`start_frame`, `end_frame`, `stride`) and both `dcd` and `mdcrd` trajectories are supported:

```python
from rust_simulation_tools import (
    GbModel,
    GbParams,
    SaParams,
    compute_binding_energy,
    read_prmtop,
)

topo = read_prmtop("complex.prmtop")

gb_result = compute_binding_energy(
    topo,
    trajectory_path="production.dcd",
    receptor_selection="protein",
    ligand_selection="resname LIG",
    gb_params=GbParams(
        model=GbModel.ObcII,
        solute_dielectric=1.0,
        solvent_dielectric=78.5,
        salt_concentration=0.15,  # M
    ),
    sa_params=SaParams(),
    start_frame=100,
    stride=2,
)

print(f"Frames analyzed: {len(gb_result.frames)}")
print(f"ΔE_MM:    {gb_result.mean_delta_mm:8.2f} ± {gb_result.std_delta_mm:.2f} kcal/mol")
print(f"ΔG_GB:    {gb_result.mean_delta_polar:8.2f} ± {gb_result.std_delta_polar:.2f} kcal/mol")
print(f"ΔG_SA:    {gb_result.mean_delta_sa:8.2f} ± {gb_result.std_delta_sa:.2f} kcal/mol")
print(
    f"ΔG_bind:  {gb_result.mean_delta_total:8.2f} ± {gb_result.std_delta_total:.2f} kcal/mol "
    f"(SEM = {gb_result.sem_delta_total:.2f})"
)
```

For ASCII `.mdcrd` trajectories, pass `trajectory_format="mdcrd"` and `has_box=True` if periodic box lines are present.

---

## Trajectory-Averaged MM-PBSA

Passing `pb_params=PbParams(...)` switches `compute_binding_energy` from Generalized Born to the finite-difference multigrid Poisson–Boltzmann solver:

```python
from rust_simulation_tools import PbParams, SaParams, compute_binding_energy, read_prmtop

topo = read_prmtop("complex.prmtop")

pb_params = PbParams(
    grid_spacing=0.5,         # Å
    solute_dielectric=1.0,
    solvent_dielectric=80.0,
    salt_concentration=0.15,  # M
)

pb_result = compute_binding_energy(
    topo,
    trajectory_path="production.dcd",
    receptor_selection="protein",
    ligand_selection="resname LIG",
    pb_params=pb_params,
    sa_params=SaParams(),
    stride=10,
)

print(f"MM-PBSA ΔG_bind: {pb_result.mean_delta_total:.2f} ± {pb_result.std_delta_total:.2f} kcal/mol")
print(f"  ΔG_PB (polar): {pb_result.mean_delta_polar:.2f} kcal/mol")
```

---

## Single-Frame and Component-Level Evaluation

To evaluate a single coordinate frame in memory (in **Å**), use `compute_binding_energy_single_frame` (returns a `FrameEnergy`) or call the individual energy terms directly (`compute_mm_energy`, `compute_gb_energy`, `compute_pb_energy`, `compute_sa_energy`):

```python
from rust_simulation_tools import (
    GbModel,
    GbParams,
    compute_binding_energy_single_frame,
    compute_gb_energy,
    compute_mm_energy,
    compute_sa_energy,
    read_inpcrd,
    read_prmtop,
)

topo = read_prmtop("complex.prmtop")
coords, _ = read_inpcrd("minimized.inpcrd")

frame = compute_binding_energy_single_frame(
    topo,
    coords,
    receptor_selection="protein",
    ligand_selection="resname LIG",
    gb_params=GbParams(model=GbModel.ObcII),
)
print(f"Single-frame ΔG_bind: {frame.delta_total:.2f} kcal/mol")

# Individual terms on a Subset selection (e.g., solute only)
mm = compute_mm_energy(topo, coords, selection="protein or resname LIG")
gb = compute_gb_energy(topo, coords, selection="protein or resname LIG")
sa = compute_sa_energy(topo, coords, selection="protein or resname LIG")
print(f"Complex MM={mm.total():.2f}, GB={gb.total:.2f}, SA={sa.total:.2f} kcal/mol (SASA={sa.total_sasa:.1f} Å²)")
```

---

## Per-Residue Energy Decomposition

Identify hotspot residues driving binding affinity using `decompose_binding_energy`, which breaks down each receptor and ligand residue's contribution into `vdw`, `elec`, `polar` (`gb`), and `sa` terms in **kcal/mol**:

```python
from rust_simulation_tools import (
    GbModel,
    GbParams,
    SaParams,
    decompose_binding_energy,
    read_inpcrd,
    read_prmtop,
)

topo = read_prmtop("complex.prmtop")
coords, _ = read_inpcrd("minimized.inpcrd")

decomp = decompose_binding_energy(
    topo,
    coords,
    receptor_selection="protein",
    ligand_selection="resname LIG",
    gb_params=GbParams(model=GbModel.ObcII),
    sa_params=SaParams(),
)

print("Top 10 stabilizing receptor residues (kcal/mol):")
print(f"  {'Residue':<12} {'vdW':>8} {'Elec':>8} {'Polar':>8} {'SA':>8} {'Total':>8}")
for res in sorted(decomp.receptor_residues, key=lambda r: r.total())[:10]:
    label = f"{res.residue_label}{res.residue_index}"
    print(f"  {label:<12} {res.vdw:8.2f} {res.elec:8.2f} {res.polar:8.2f} {res.sa:8.2f} {res.total():8.2f}")
```

---

## Binding Entropy Estimation

`rust-simulation-tools` provides two complementary estimators for the entropic contribution \(-T\Delta S\) (in **kcal/mol**), both returning an `EntropyEstimate` (or `None` if too few frames are supplied).

### Interaction Entropy

`interaction_entropy` computes \(-T\Delta S\) directly from the fluctuations of the per-frame gas-phase interaction energies stored in `BindingResult.frames`:

```python
from rust_simulation_tools import interaction_entropy

ie = interaction_entropy(gb_result.frames, temperature=298.15)
if ie is not None:
    dg_with_entropy = gb_result.mean_delta_total + ie.minus_tds
    print(f"-TΔS ({ie.method}): {ie.minus_tds:.2f} kcal/mol")
    print(f"ΔG_bind (including -TΔS): {dg_with_entropy:.2f} kcal/mol")
```

### Quasi-Harmonic Entropy

`quasi_harmonic_entropy` computes configurational entropy via Schlitter / Andricioaei–Karplus mass-weighted covariance analysis. Supply an **aligned** trajectory of shape `(n_frames, n_atoms, 3)` in **Å** and per-atom masses in **amu**:

```python
from rust_simulation_tools import kabsch_align, quasi_harmonic_entropy, unwrap_dcd

unwrapped, _ = unwrap_dcd("production.dcd", topology=topo)
solute = topo.select("protein or resname LIG")

# Align trajectory on solute atoms, then slice to solute coordinates
aligned = kabsch_align(unwrapped, unwrapped[0], solute.indices)
solute_traj = aligned[:, solute.indices, :]  # (n_frames, n_solute_atoms, 3) in Å

qh = quasi_harmonic_entropy(solute_traj, solute.masses, temperature=298.15)
if qh is not None:
    print(f"-TΔS ({qh.method}): {qh.minus_tds:.2f} kcal/mol")
```

---

## Parallel Execution Patterns

Inside a single `compute_binding_energy` call, the Rust kernels parallelize automatically via Rayon. When screening many complexes or replicate trajectories (e.g., on an HPC node or cluster), fan out independent trajectories across workers using Python's `ProcessPoolExecutor` or a workflow engine such as [Parsl](https://parsl-project.org/):

=== "ProcessPoolExecutor"

    ```python
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    def run_complex(run_dir: Path) -> dict[str, float | str]:
        from rust_simulation_tools import GbModel, GbParams, SaParams, compute_binding_energy

        result = compute_binding_energy(
            str(run_dir / "complex.prmtop"),
            trajectory_path=str(run_dir / "production.dcd"),
            receptor_selection="protein",
            ligand_selection="resname LIG",
            gb_params=GbParams(model=GbModel.ObcII, salt_concentration=0.15),
            sa_params=SaParams(),
        )
        return {
            "complex": run_dir.name,
            "mean_delta_total": result.mean_delta_total,
            "std_delta_total": result.std_delta_total,
        }

    run_dirs = sorted(Path("simulations").glob("ligand_*"))
    with ProcessPoolExecutor(max_workers=4) as pool:
        summaries = list(pool.map(run_complex, run_dirs))
    ```

=== "Parsl"

    ```python
    from pathlib import Path
    import parsl

    @parsl.python_app
    def run_mmpbsa(run_dir: Path, salt_concentration: float = 0.15) -> dict:
        from rust_simulation_tools import PbParams, SaParams, compute_binding_energy

        result = compute_binding_energy(
            str(run_dir / "complex.prmtop"),
            trajectory_path=str(run_dir / "production.dcd"),
            receptor_selection="protein",
            ligand_selection="resname LIG",
            pb_params=PbParams(grid_spacing=0.5, salt_concentration=salt_concentration),
            sa_params=SaParams(),
        )
        return {
            "path": str(run_dir),
            "n_frames": len(result.frames),
            "mean_delta_total": result.mean_delta_total,
            "std_delta_total": result.std_delta_total,
        }

    # Load your Parsl Config, then launch futures across directories:
    # futures = [run_mmpbsa(p) for p in run_dirs]
    # results = [f.result() for f in futures]
    ```

!!! tip "Avoid oversubscribing CPU cores"
    When launching multiple concurrent Python worker processes on one machine, set `RAYON_NUM_THREADS` (for example, `RAYON_NUM_THREADS=2`) so that `workers × RAYON_NUM_THREADS` matches your physical core count.

---

## Related Documentation

- **[MM-PBSA/GBSA & Entropy API Reference](../api/mmpbsa.md)** — Full signatures for `GbModel`, `GbParams`, `PbParams`, `SaParams`, result classes, and all energy/entropy functions.
- **[Trajectory Analysis & Wrapping Guide](trajectories.md)** — Unwrap and Kabsch-align trajectories before quasi-harmonic entropy analysis.
- **[Selections, SASA & Fingerprints Guide](selections-sasa-fingerprints.md)** — VMD `Subset selection` syntax and nonbonded interaction fingerprints.
- **[Concepts & Glossary](../glossary.md)** — Definitions of `Topology`, `Prmtop`, and `Subset selection`.
