# Python API Reference

All public classes and functions are exported at the top level of `rust_simulation_tools`:

```python
import rust_simulation_tools as rst
```

API documentation is generated statically from the bundled PEP 561 type stubs (`python/rust_simulation_tools/__init__.pyi`), so every signature, NumPy array dtype/shape, and unit convention matches what static type checkers and IDEs see.

!!! important "AMBER Unit Conventions (ADR-0002)"
    Every function and class uses **AMBER units** end-to-end without edge conversions:

    - **Lengths & coordinates:** Å
    - **Surface areas:** Å²
    - **Energies & force constants:** kcal/mol and kcal/(mol·Å²)
    - **Partial charges:** elementary charge (`e`)

## Domains

| Domain | Description | Key entry points |
| :--- | :--- | :--- |
| [System Building & Topology](system-building.md) | Load a Parameter set, apply Frcmod overlays, solvate, add ions, and read/write `Prmtop`/`Inpcrd`/`.lib` | `BornRadiiSet`, `ResidueTemplate`, `SystemBuilder`, `System`, `AmberTopology`, `read_prmtop`, `read_inpcrd`, `extract_subtopology`, `write_lib` |
| [Parameterization & AM1-BCC](parameterization.md) | `GAFF2` atom typing, Empirical parameter fallback (`parmchk2`), programmatic residue preparation, AM1 geometry optimization, and `AM1-BCC` / Gasteiger partial charges | `parameterize_ligand`, `prepare_residue`, `parmchk2`, `Parmchk2Result`, `EstimatedTerm`, `compute_am1_charges`, `compute_am1_gradient`, `optimize_am1_geometry`, `Am1OptResult` |
| [Minimization & Molecular Mechanics](minimization.md) | Steepest-descent and conjugate-gradient energy minimization with PME, CMAP, and restraints | `minimize`, `minimize_topology`, `MinimizeConfig`, `MinimizeResult`, `EnergyComponents` |
| [Trajectories & Wrapping](trajectories.md) | `DCD`/`mdcrd` trajectory reading, whole-Fragment PBC unwrapping, and Kabsch alignment | `DcdReader`, `MdcrdReader`, `read_dcd_header`, `unwrap_system`, `unwrap_dcd`, `kabsch_align` |
| [Selections, SASA & Fingerprints](selections-sasa-fingerprints.md) | VMD-style Subset selection queries, Shrake–Rupley SASA, and per-residue LJ/Coulomb fingerprints | `Selection`, `compute_sasa_from_topology`, `calculate_sasa`, `FingerprintSession`, `FingerprintMode`, `compute_fingerprints` |
| [MM-PBSA/GBSA & Entropy](mmpbsa.md) | End-state binding free energy (`OBC-I`/`OBC-II` GB, multigrid PB, nonpolar SA), decomposition, and entropy | `compute_binding_energy`, `decompose_binding_energy`, `interaction_entropy`, `quasi_harmonic_entropy`, `GbParams`, `PbParams`, `SaParams` |
| [ipSAE](ipsae.md) | Interface confidence scoring (`ipSAE`, `pDockQ`, `pDockQ2`, `LIS`, `ipTM`) from PAE matrices | `compute_ipsae`, `compute_ipsae_from_arrays` |
