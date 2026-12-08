# Minimization & Molecular Mechanics

`rust-simulation-tools` provides a native-Rust AMBER molecular-mechanics engine (`rst-mm` and `rst-minimize`) supporting bonds, angles, proper and improper dihedrals, `ff19SB` [CMAP](../glossary.md) bicubic-spline corrections, 1-4 scaled `SCEE`/`SCNB` interactions, Lennard-Jones, direct-space and smooth PME reciprocal-space electrostatics, and harmonic positional restraints.

Every energy term and analytical force is continuously validated against AmberTools `sander` in CI (see [Validation & Benchmarks](../validation/README.md)).

!!! important "AMBER unit conventions (ADR-0002)"
    All minimization and molecular-mechanics APIs use **AMBER units** end to end:

    | Quantity | Unit | Applies to |
    | :--- | :--- | :--- |
    | **Lengths & coordinates** | Å | Input/output positions, `box_dimensions`, `cutoff`, `initial_step_size` |
    | **Energies** | kcal/mol | `MinimizeResult.final_energy`, all `EnergyComponents` fields, `compute_mm_energy()` |
    | **Forces & RMS gradient** | kcal/(mol·Å) | `MinimizeResult.final_rms`, `MinimizeConfig.convergence_rms` |
    | **Restraint force constant** | kcal/(mol·Å²) | `MinimizeConfig.restraint_weight` |
    | **Partial charges** | elementary charge (`e`) | `AmberTopology.charges()` (`18.2223` scaling confined to `Prmtop` I/O) |

---

## 1. Basic Energy Minimization

`minimize()` runs `sd_cycles` steps of steepest descent (to resolve severe steric clashes safely) followed by conjugate gradient up to `max_cycles` total steps, stopping early once the RMS force drops below `convergence_rms` (in kcal/(mol·Å)):

```python
from rust_simulation_tools import minimize

result = minimize(
    "system.prmtop",
    "system.inpcrd",
    output="minimized.inpcrd",
)

print(f"Final energy: {result.final_energy:.4f} kcal/mol")
print(f"Final RMS:    {result.final_rms:.6f} kcal/(mol·Å)")
print(f"Cycles:       {result.cycles} (converged={result.converged})")

# Minimized Cartesian coordinates as a (n_atoms, 3) NumPy array in Å
coords = result.positions
```

### Inspecting Force-Field Energy Components

`result.energy_components` exposes the full AMBER potential energy decomposition in **kcal/mol**:

```python
ec = result.energy_components
print(f"Bond:       {ec.bond:.4f} kcal/mol")
print(f"Angle:      {ec.angle:.4f} kcal/mol")
print(f"Dihedral:   {ec.dihedral:.4f} kcal/mol")
print(f"CMAP:       {ec.cmap:.4f} kcal/mol")
print(f"VDW:        {ec.vdw:.4f} kcal/mol")
print(f"Elec (dir): {ec.elec_direct:.4f} kcal/mol")
print(f"Elec (PME): {ec.elec_recip:.4f} kcal/mol")
print(f"1-4 VDW:    {ec.vdw_14:.4f} kcal/mol")
print(f"1-4 Elec:   {ec.elec_14:.4f} kcal/mol")
print(f"Restraint:  {ec.restraint:.4f} kcal/mol")
print(f"Total:      {ec.total():.4f} kcal/mol")
```

### Single-Point MM Energy Evaluation

To evaluate molecular-mechanics energies on a single frame without running minimization (for example, on a whole [Topology](../glossary.md) or a [Subset selection](../glossary.md)), use `compute_mm_energy()`:

```python
from rust_simulation_tools import compute_mm_energy, read_inpcrd, read_prmtop

topo = read_prmtop("system.prmtop")
coords, _ = read_inpcrd("minimized.inpcrd")

mm = compute_mm_energy(topo, coords, selection="protein")
print(f"Protein MM total: {mm.total():.2f} kcal/mol (vdW={mm.vdw:.2f}, elec={mm.elec:.2f})")
```

---

## 2. Configuring `MinimizeConfig` & Positional Restraints

`MinimizeConfig` controls optimization schedule, cutoff, convergence tolerance, and harmonic positional restraints \(E_{\text{rest}} = k \sum_i \|\mathbf{r}_i - \mathbf{r}_{i,0}\|^2\) (with `restraint_weight` \(k\) in **kcal/(mol·Å²)**):

```python
from rust_simulation_tools import MinimizeConfig

config = MinimizeConfig(
    max_cycles=5000,         # total steepest-descent + conjugate-gradient cycles
    sd_cycles=100,           # initial steepest-descent cycles
    convergence_rms=0.01,    # RMS gradient stop criterion in kcal/(mol·Å)
    cutoff=10.0,             # direct-space nonbonded cutoff in Å
    initial_step_size=0.01,  # initial line-search step size in Å
    restraints="backbone",   # Subset selection to restrain
    restraint_weight=10.0,   # harmonic force constant in kcal/(mol·Å²)
)
```

### Specifying Restraints with Subset Selections

The `restraints` parameter accepts any [Subset selection](../glossary.md) representation:

- **VMD selection expression (`str`):** e.g., `"backbone"`, `"protein and not hydrogen"`, or `"resname LIG"`.
- **`Selection` object:** built via `topo.select(...)` (useful when combining selections with `|`, `&`, `-` or distance clauses like `within 5.0 of resname LIG`).
- **0-based atom indices (`Sequence[int]` or `NDArray[np.integer]`):** explicit list or NumPy array of atom indices.

!!! note "`restraints` vs. `restraint_mask`"
    Prefer `restraints=...` in new code. `restraint_mask=...` is kept as a backwards-compatible alias for passing a VMD expression string and is mutually exclusive with `restraints`.

### Two-Stage Protocol: Restrained → Unrestrained

A standard preparation protocol relaxes solvent and sidechains around a restrained backbone before releasing restraints for final relaxation:

```python
from rust_simulation_tools import MinimizeConfig, minimize

# Stage 1: Restrain protein backbone so water and sidechains relax first
stage1 = minimize(
    "system.prmtop",
    "system.inpcrd",
    config=MinimizeConfig(
        max_cycles=2000,
        sd_cycles=500,
        convergence_rms=0.1,
        cutoff=10.0,
        restraints="backbone",
        restraint_weight=10.0,
    ),
    output="minimized_stage1.inpcrd",
)

# Stage 2: Unrestrained minimization starting from Stage 1 coordinates
stage2 = minimize(
    "system.prmtop",
    stage1.positions,  # pass NumPy coordinates directly (no need to re-read stage1 file)
    config=MinimizeConfig(
        max_cycles=5000,
        sd_cycles=100,
        convergence_rms=0.01,
        cutoff=10.0,
    ),
    output="minimized_stage2.inpcrd",
)
print(
    f"Stage 1: E={stage1.final_energy:.2f} kcal/mol (restraint={stage1.energy_components.restraint:.2f})\n"
    f"Stage 2: E={stage2.final_energy:.2f} kcal/mol (RMS={stage2.final_rms:.4f} kcal/(mol·Å))"
)
```

---

## 3. Explicit vs. Implicit Solvent Workflows

`minimize()` and `minimize_topology()` automatically switch between periodic PME electrostatics and non-periodic vacuum/implicit electrostatics based on whether periodic box dimensions are present:

=== "Explicit Solvent (Periodic PME)"

    When minimizing a solvated system, periodic box lengths `(lx, ly, lz)` in **Å** are read automatically from the `Inpcrd` file (or from `box_dimensions` when passing in-memory coordinates). Smooth PME computes reciprocal-space electrostatics (`ec.elec_recip`), and `cutoff` sets the direct-space cutoff in Å:

    ```python
    from rust_simulation_tools import MinimizeConfig, minimize, read_inpcrd, read_prmtop

    topo = read_prmtop("protein_explicit.prmtop")
    coords, box = read_inpcrd("protein_explicit.inpcrd")

    result = minimize(
        topo,
        coords,
        config=MinimizeConfig(max_cycles=2000, sd_cycles=200, cutoff=10.0),
        box_dimensions=box,  # (lx, ly, lz) in Å -> enables periodic PME
        output="protein_explicit_min.inpcrd",
    )
    print(f"PME reciprocal energy: {result.energy_components.elec_recip:.2f} kcal/mol")
    ```

=== "Implicit Solvent / Vacuum (Non-Periodic)"

    For a non-solvated `Topology` (built without `solvate_box()`), `box_dimensions` is `None`. All pairwise nonbonded interactions are evaluated directly (`ec.elec_recip == 0.0`):

    ```python
    from rust_simulation_tools import MinimizeConfig, minimize, read_inpcrd, read_prmtop

    topo = read_prmtop("protein_implicit.prmtop")
    coords, box = read_inpcrd("protein_implicit.inpcrd")
    assert box is None

    result = minimize(
        topo,
        coords,
        config=MinimizeConfig(max_cycles=2000, sd_cycles=200, convergence_rms=0.01),
        output="protein_implicit_min.inpcrd",
    )
    print(f"Vacuum final energy: {result.final_energy:.2f} kcal/mol")
    ```

---

## 4. Reusing a Pre-Loaded `Topology`

Both `minimize()` and its alias `minimize_topology()` accept either file paths or an already-loaded `AmberTopology` and `(n_atoms, 3)` NumPy array, avoiding redundant `Prmtop` parsing when running multi-stage protocols or screening conformations:

```python
from rust_simulation_tools import MinimizeConfig, minimize_topology, read_prmtop

topo = read_prmtop("system.prmtop")
backbone = topo.select("backbone")

res = minimize_topology(
    topo,
    "system.inpcrd",
    config=MinimizeConfig(
        max_cycles=1000,
        sd_cycles=200,
        restraints=backbone,  # pass Selection object directly
        restraint_weight=5.0,
    ),
    output="minimized_final.inpcrd",
)
print(f"Final energy: {res.final_energy:.4f} kcal/mol | Converged: {res.converged}")
```

---

## See Also

- **Python API Reference:** [Minimization & Molecular Mechanics](../api/minimization.md) (`MinimizeConfig`, `MinimizeResult`, `EnergyComponents`, `minimize`, `minimize_topology`) · [MM-PBSA/GBSA & Entropy](../api/mmpbsa.md) (`compute_mm_energy`)
- **Related Guides:** [System Building & Parameterization](system-building.md) · [Ligand Parameterization](ligand-parameterization.md)
- **Domain Terminology:** [Concepts & Glossary](../glossary.md) (`Topology`, `Prmtop`, `Inpcrd`, `CMAP`, `Subset selection`)
