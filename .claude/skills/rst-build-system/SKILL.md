---
name: rst-build-system
description: Build simulation-ready molecular systems with rust_simulation_tools' SystemBuilder — load force fields (ff19SB, Lipid21, GAFF2, OPC), read PDB/mmCIF/mol2/SDF structures, combine complexes, solvate, add salt/ions, parameterize in-memory, or write AMBER prmtop/inpcrd/PDB. Use for building a system, solvation, adding salt/ions, protein-ligand complexes, or writing prmtop/inpcrd.
---

# Building systems with SystemBuilder

`SystemBuilder` is a tleap-style system builder. Create a builder, load force
fields, load and combine structures into a `System`, optionally solvate and add
salt/ions, then either parameterize directly in memory or write AMBER files.
Methods that add solvent/ions mutate `System` in place.

## Force fields (load before loading structures)

```python
builder = rst.SystemBuilder()
builder.load_protein_ff19sb()     # protein FF (ff19SB)
builder.load_lipid21()            # Lipid21 membrane/lipid FF
builder.load_gaff2()              # GAFF2 — needed for small-molecule ligands
builder.load_water_opc()          # OPC 4-point water model (explicit solvent)
# Optional custom parameters:
builder.load_custom_frcmod("ligand.frcmod")
builder.load_custom_lib("ligand.lib")
```

## Loading structures → `System`

```python
protein = builder.load_pdb("protein.pdb")
# or mmCIF:
protein = builder.load_mmcif("protein.cif")

# Parameterize a raw ligand on the fly via built-in Antechamber (SDF or mol2):
ligand = builder.load_ligand("ligand.sdf", net_charge=0, charge_method="am1bcc")
# Or load a pre-parameterized mol2 (GAFF2 types + charges):
ligand = builder.load_mol2("ligand.mol2")

system = builder.combine([protein, ligand])
```

`System` exposes `.n_atoms`, `.n_residues`, `.total_charge`, `.positions`
(`(n_atoms, 3)` ndarray in Å), `.box_dimensions` (`None` until solvated), and
`.box_angles`.

## Solvation and salt / ions

```python
builder.solvate_box(system, buffer=12.0, closeness=1.0)   # rectangular OPC box

# Recommended: neutralize + add physiological salt in one step
n_cat, n_an = builder.add_salt(system, cation="Na+", anion="Cl-", concentration=0.15)

# Fine-grained ion placement (count="neutralize", int count, or float molarity):
builder.add_ions(system, "Na+", count="neutralize")       # returns number added
builder.add_ions(system, "Cl-", count=20)
```

## Parameterizing in-memory or writing files

```python
# In-memory Topology (no disk round-trip; pass straight to minimize, FingerprintSession, etc.):
topo = builder.parameterize(system, title="complex")

# Or write AMBER / PDB files:
builder.write_amber(system, "system.prmtop", "system.inpcrd")  # both at once
builder.write_prmtop(system, "system.prmtop")                  # or individually
builder.write_inpcrd(system, "system.inpcrd")
builder.write_pdb(system, "system.pdb")
```

## Workflows

- **Implicit solvent (GB):** `load_protein_ff19sb()`, `load_pdb`/`load_mmcif`, then `parameterize` or `write_amber`. `box_dimensions` stays `None`.
- **Explicit solvent:** add `load_water_opc()`, `solvate_box`, `add_salt`, then `parameterize` or `write_amber`.
- **Protein-ligand complex:** load protein + water + `load_gaff2()`, `load_ligand` (built-in Antechamber handles standard GAFF2 parameters without external `parmchk2`), `combine`, solvate, `add_salt`.
- **Build → minimize in memory:** `topo = builder.parameterize(system)`, then `rst.minimize(topo, system.positions, box_dimensions=system.box_dimensions)`.

See `examples/example_implicit_solvent.py`, `examples/example_explicit_solvent.py`,
and `examples/example_protein_ligand.py`. For standalone ligand parameterization,
see `rst-parameterize-ligand`.
