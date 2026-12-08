# Ligand Parameterization

`rust-simulation-tools` includes a pure-Rust implementation of `antechamber` and semiempirical `AM1-BCC` charge calculation (`rst-am1` and `rst-antechamber`), eliminating external AmberTools (`antechamber` / `sqm`) dependencies. It perceives rings and aromaticity, assigns `GAFF2` atom types, and computes `AM1-BCC` or Gasteiger partial charges from SDF or Tripos `mol2` inputs.

!!! note "AMBER unit conventions"
    All ligand parameterization APIs use end-to-end AMBER units (ADR-0002): input and output atomic coordinates are in **Å**, partial atomic charges are in **elementary charge (`e`)**, and downstream force-field energies are in **kcal/mol**. AMBER's internal `18.2223` charge scaling is never applied to `mol2` files or Python arrays; it is confined strictly to `Prmtop` I/O.

## Choosing a Workflow

| Workflow | Entry Point | When to Use |
| :--- | :--- | :--- |
| **Standalone `.mol2` generation** | `parameterize_ligand()` | You want a reusable parameterized Tripos `.mol2` file with `GAFF2` atom types and partial charges. |
| **Direct protein–ligand building** | `SystemBuilder.load_ligand()` | You want to parameterize a ligand and immediately combine, solvate, and build a complex [Topology](../glossary.md) in one script. |
| **Direct AM1 Mulliken charges** | `compute_am1_charges()` | You have raw atomic numbers and 3D coordinates in NumPy and want semiempirical AM1 Mulliken partial charges directly. |

---

## 1. Standalone GAFF2 & AM1-BCC Parameterization

`parameterize_ligand()` reads an `.sdf` or `.mol2` file with explicit hydrogens and 3D coordinates, assigns `GAFF2` atom types, computes partial charges, and writes a parameterized Tripos `.mol2` file:

```python
import rust_simulation_tools as rst

rst.parameterize_ligand(
    input_path="ligand.sdf",
    output_path="ligand_gaff2.mol2",
    net_charge=0,            # formal molecular charge in elementary charge (e)
    charge_method="am1bcc",  # "am1bcc" (recommended) or "gasteiger"
)
```

### Charge Methods

- **`"am1bcc"` (default, recommended for production):** Runs the built-in semiempirical AM1 SCF solver to obtain Mulliken charges and applies AM1-BCC bond-charge corrections. Validated against AmberTools `sqm` + `antechamber` across a 66-ligand corpus (see [Validation & Benchmarks](../validation/README.md)).
- **`"gasteiger"`:** Fast electronegativity equalization without SCF iterations. Useful for rapid prototyping or screening when high-accuracy electrostatics are not yet required.

!!! tip "Ensure explicit hydrogens and accurate formal charge"
    Input SDF/mol2 structures must contain explicit hydrogen atoms and reasonable 3D geometry (in Å). Set `net_charge` to the integer formal charge of the protonation state you are simulating (for example, `net_charge=-1` for a deprotonated carboxylate or `net_charge=1` for a protonated amine).

---

## 2. Protein–Ligand Complex Integration

You can feed a ligand into `SystemBuilder` either on the fly with `load_ligand()` or from a previously generated `.mol2` file with `load_mol2()`. Always load `GAFF2` (`builder.load_gaff2()`) into the [Parameter set](../glossary.md) before parameterizing or writing a `Prmtop`.

=== "On-the-fly (`load_ligand`)"

    ```python
    from rust_simulation_tools import SystemBuilder

    builder = SystemBuilder()
    builder.load_protein_ff19sb()
    builder.load_gaff2()
    builder.load_water_opc()

    protein = builder.load_pdb("protein.pdb")
    ligand = builder.load_ligand("ligand.sdf", net_charge=0, charge_method="am1bcc")

    system = builder.combine([protein, ligand])
    builder.solvate_box(system, buffer=12.0)
    builder.add_salt(system, cation="Na+", anion="Cl-", concentration=0.150)

    builder.write_amber(system, "complex.prmtop", "complex.inpcrd")
    builder.write_pdb(system, "complex.pdb")
    ```

=== "Pre-parameterized (`load_mol2` + `Frcmod`)"

    ```python
    from rust_simulation_tools import SystemBuilder

    builder = SystemBuilder()
    builder.load_protein_ff19sb()
    builder.load_gaff2()
    builder.load_water_opc()
    # Optional: load custom Frcmod overrides for rare/unusual GAFF2 torsions
    builder.load_custom_frcmod("ligand.frcmod")

    protein = builder.load_pdb("protein.pdb")
    ligand = builder.load_mol2("ligand_gaff2.mol2")

    system = builder.combine([protein, ligand])
    builder.solvate_box(system, buffer=12.0)
    builder.add_salt(system, cation="Na+", anion="Cl-", concentration=0.150)

    builder.write_amber(system, "complex.prmtop", "complex.inpcrd")
    ```

---

## 3. Direct AM1 Mulliken Charge Calculation

For custom workflows, ML feature generation, or quantum-chemistry charge analysis, call `compute_am1_charges()` directly on NumPy arrays of atomic numbers (`int64`) and 3D coordinates (`float64`, shape `(n_atoms, 3)` in Å):

```python
import numpy as np
import rust_simulation_tools as rst

# Water molecule (coordinates in Å)
atomic_numbers = np.array([8, 1, 1], dtype=np.int64)
coords = np.array(
    [
        [0.0,  0.000, 0.000],
        [0.0,  0.757, 0.587],
        [0.0, -0.757, 0.587],
    ],
    dtype=np.float64,
)

charges = rst.compute_am1_charges(atomic_numbers, coords, charge=0)
print(f"O={charges[0]:+.4f} e, H1={charges[1]:+.4f} e, H2={charges[2]:+.4f} e")
print(f"Net charge: {charges.sum():.6f} e")
```

Notes on `compute_am1_charges()`:

- `atomic_numbers` must be a 1D `int64` array of shape `(n_atoms,)`.
- `coords` must be a 2D `float64` array of shape `(n_atoms, 3)` in **Å**.
- `charge` is the integer net molecular charge in **elementary charge (`e`)**.
- Returns raw AM1 Mulliken partial charges in `e` (without the BCC bond-charge correction step performed by `parameterize_ligand()`).

---

## See Also

- **Python API Reference:** [Parameterization & AM1-BCC](../api/parameterization.md) (`parameterize_ligand`, `compute_am1_charges`) · [System Building & Topology](../api/system-building.md) (`SystemBuilder.load_ligand`, `SystemBuilder.load_mol2`)
- **Related Guides:** [System Building & Parameterization](system-building.md) · [Minimization & Molecular Mechanics](minimization.md)
- **Domain Terminology:** [Concepts & Glossary](../glossary.md) (`Parameter set`, `Frcmod`, `Topology`, `Prmtop`)
