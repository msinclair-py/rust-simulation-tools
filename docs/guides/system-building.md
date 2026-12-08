# System Building & Parameterization

`SystemBuilder` is a pure-Rust replacement for AMBER `tleap` that assembles a merged [Parameter set](../glossary.md), loads biomolecular structures, solvates and ionizes them, and produces either an in-memory [Topology](../glossary.md) (`AmberTopology`) or AMBER [Prmtop](../glossary.md) and [Inpcrd](../glossary.md) files on disk.

!!! note "AMBER unit conventions"
    All system-building APIs follow end-to-end AMBER units (ADR-0002): coordinates, periodic box lengths, solvation buffers, and Lennard-Jones \(\sigma\) are in **Å**; box angles are in **degrees**; energies and Lennard-Jones \(\varepsilon\) are in **kcal/mol**; partial charges are in **elementary charge (`e`)** (AMBER's internal `18.2223` scaling is confined strictly to `Prmtop` I/O); and salt concentrations are in **mol/L (M)**.

## Workflow Overview

Building a simulation-ready system follows five stages:

1. **Load a Parameter set** — base force fields (`ff19SB`, `Lipid21`, `GAFF2`, `OPC`) plus any custom `Frcmod` overlays or `.lib`/`.off` residue templates.
2. **Load and combine structures** — read PDB, mmCIF, pre-parameterized `mol2`, or raw SDF/mol2 ligands into `System` objects and merge them with `combine()`.
3. **Solvate and add ions (explicit solvent)** — wrap the solute in an orthorhombic OPC water box and neutralize / add salt in place.
4. **Build a Topology or write AMBER files** — call `parameterize()` for an in-memory `AmberTopology`, or `write_amber()` / `write_prmtop()` / `write_inpcrd()` to serialize to disk.

---

## 1. Loading a Parameter Set & Frcmod Overlays

Always load all required force fields into `SystemBuilder` **before** calling `load_pdb()`, `load_mmcif()`, or `load_mol2()`. Later `Frcmod` entries override matching entries in the Parameter set loaded before them, following AMBER precedence rules.

```python
from rust_simulation_tools import SystemBuilder

builder = SystemBuilder()

# Embedded AMBER Parameter sets
builder.load_protein_ff19sb()  # ff19SB protein parameters + CMAP grids
builder.load_gaff2()           # GAFF2 organic small-molecule parameters
builder.load_water_opc()       # OPC 4-point water model + monovalent ions
# builder.load_lipid21()       # Lipid21 membrane parameters (when needed)

# Optional custom overlays (e.g., from parmchk2 or custom non-standard residues)
builder.load_custom_frcmod("ligand.frcmod")
builder.load_custom_lib("ligand.lib")
```

### How CMAP Terms Are Handled

`ff19SB` replaces standard backbone torsion terms with residue-specific bicubic-spline [CMAP](../glossary.md) corrections tabulated on a \((\phi, \psi)\) grid.

- Calling `builder.load_protein_ff19sb()` loads the `ff19SB` CMAP grids directly into the active Parameter set.
- When you call `builder.parameterize(system)` or `builder.write_prmtop(system, ...)`, `SystemBuilder` automatically assigns one CMAP term to each non-terminal protein residue that has a matching grid and writes the corresponding `CMAP_*` sections to the `Prmtop` file.
- Downstream consumers in `rust-simulation-tools` (including `minimize()` and `compute_mm_energy()`) evaluate these CMAP energies and analytical forces automatically.

---

## 2. Explicit-Solvent Protein System

For explicit-solvent MD, load the protein and OPC water Parameter sets, read your structure, solvate in a rectangular box, and neutralize with counterions or bulk salt. Both `solvate_box()` and `add_ions()` / `add_salt()` mutate `system` in place.

```python
from rust_simulation_tools import SystemBuilder

builder = SystemBuilder()
builder.load_protein_ff19sb()
builder.load_water_opc()

system = builder.load_pdb("protein.pdb")
print(f"Solute: {system.n_atoms} atoms, {system.n_residues} residues, charge={system.total_charge:.2f} e")

# Solvate in an orthorhombic OPC water box (buffer in Å)
builder.solvate_box(system, buffer=12.0, closeness=1.0)
print(f"Solvated box (Å): {system.box_dimensions}")

# Neutralize net charge and add 150 mM NaCl in one call
n_na, n_cl = builder.add_salt(system, cation="Na+", anion="Cl-", concentration=0.150)
print(f"Added {n_na} Na+ and {n_cl} Cl- | Final charge: {system.total_charge:.2f} e")

# Write Prmtop, Inpcrd, and PDB files
builder.write_amber(system, "protein_explicit.prmtop", "protein_explicit.inpcrd")
builder.write_pdb(system, "protein_explicit.pdb")
```

### Fine-Grained Ion Placement

If you need exact ion counts rather than a bulk molarity, use `add_ions()` directly. Its `count` argument accepts `"neutralize"` (or `None`), an exact `int`, or a `float` molar concentration in mol/L:

```python
# Neutralize first, then add an explicit count of excess NaCl pairs
n_neutralize = builder.add_ions(system, "Na+", count="neutralize")
n_na = builder.add_ions(system, "Na+", count=20)
n_cl = builder.add_ions(system, "Cl-", count=20)
```

---

## 3. Implicit-Solvent (Vacuum / GB) System

For Generalized Born (GB) simulations or vacuum energy evaluations, omit `load_water_opc()`, `solvate_box()`, and ion placement. `system.box_dimensions` remains `None`, producing a non-periodic `Topology`.

```python
from rust_simulation_tools import SystemBuilder

builder = SystemBuilder()
builder.load_protein_ff19sb()

system = builder.load_pdb("protein.pdb")
assert system.box_dimensions is None  # Non-periodic / implicit solvent

builder.write_prmtop(system, "protein_implicit.prmtop")
builder.write_inpcrd(system, "protein_implicit.inpcrd")
builder.write_pdb(system, "protein_implicit.pdb")
```

---

## 4. Protein–Ligand Complexes

Combine a protein structure (`load_pdb()` or `load_mmcif()`) with either an on-the-fly parameterized ligand (`load_ligand()`) or a pre-parameterized Tripos `.mol2` file (`load_mol2()`):

=== "Auto-parameterize SDF/mol2"

    ```python
    from rust_simulation_tools import SystemBuilder

    builder = SystemBuilder()
    builder.load_protein_ff19sb()
    builder.load_gaff2()
    builder.load_water_opc()

    protein = builder.load_pdb("protein.pdb")
    # Runs internal GAFF2 typing + AM1-BCC charge calculation
    ligand = builder.load_ligand("ligand.sdf", net_charge=0, charge_method="am1bcc")

    system = builder.combine([protein, ligand])
    builder.solvate_box(system, buffer=12.0)
    builder.add_salt(system, cation="Na+", anion="Cl-", concentration=0.150)
    builder.write_amber(system, "complex.prmtop", "complex.inpcrd")
    ```

=== "Pre-parameterized mol2 + Frcmod"

    ```python
    from rust_simulation_tools import SystemBuilder

    builder = SystemBuilder()
    builder.load_protein_ff19sb()
    builder.load_gaff2()
    builder.load_water_opc()
    builder.load_custom_frcmod("ligand.frcmod")

    protein = builder.load_pdb("protein.pdb")
    ligand = builder.load_mol2("ligand.mol2")

    system = builder.combine([protein, ligand])
    builder.solvate_box(system, buffer=12.0)
    builder.add_salt(system, cation="Na+", anion="Cl-", concentration=0.150)
    builder.write_amber(system, "complex.prmtop", "complex.inpcrd")
    ```

See the [Ligand Parameterization Guide](ligand-parameterization.md) for standalone `GAFF2`/`AM1-BCC` parameterization and direct AM1 charge calculations.

---

## 5. Building an In-Memory Topology (Zero Disk I/O)

`Inpcrd` and `Prmtop` are serializations, not required intermediates. To pass a newly built system straight into minimization or analysis without writing files, call `builder.parameterize(system)`:

```python
from rust_simulation_tools import MinimizeConfig, SystemBuilder, minimize

builder = SystemBuilder()
builder.load_protein_ff19sb()
system = builder.load_pdb("protein.pdb")

# Parameterize in memory to an AmberTopology
topo = builder.parameterize(system, title="protein_vacuum")
coords = system.positions  # shape (n_atoms, 3) in Å

# Inspect Topology parameters (all in AMBER units)
charges = topo.charges()    # elementary charge (e)
sigmas = topo.sigmas()      # Å
epsilons = topo.epsilons()  # kcal/mol

# Minimize directly in memory
result = minimize(
    topo,
    coords,
    config=MinimizeConfig(max_cycles=1000, sd_cycles=100),
    box_dimensions=system.box_dimensions,
)
print(f"Minimized energy: {result.final_energy:.2f} kcal/mol")
```

You can also reload existing AMBER files at any time with `read_prmtop()` and `read_inpcrd()`, or slice a subset of atoms into a standalone `Topology` using `extract_subtopology()`.

---

## See Also

- **Python API Reference:** [System Building & Topology](../api/system-building.md) (`SystemBuilder`, `System`, `AmberTopology`, `read_prmtop`, `read_inpcrd`, `extract_subtopology`)
- **Next Steps:** [Ligand Parameterization Guide](ligand-parameterization.md) · [Minimization & Molecular Mechanics Guide](minimization.md)
- **Domain Terminology:** [Concepts & Glossary](../glossary.md) (`Topology`, `Prmtop`, `Inpcrd`, `Parameter set`, `Frcmod`, `CMAP`)
