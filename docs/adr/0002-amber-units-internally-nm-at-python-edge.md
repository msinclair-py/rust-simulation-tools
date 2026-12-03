# AMBER units across Rust and Python

Status: accepted (revises the initial nm-at-Python-edge rule; #39)

All Rust crates and the Python API work in AMBER units: lengths in Å, surface areas in Å², energies in kcal/mol, and charges in elementary charge units (`e`), with the 18.2223 AMBER charge scaling confined to the prmtop reader and writer. Coordinate and trajectory readers (`read_inpcrd`, `DcdReader`, `MdcrdReader`, `unwrap_dcd`), selections (`within`, `Selection.positions`), SASA, MM-PBSA, entropy, minimization, system building, ligand parameterization, interface scoring, and interaction fingerprints (`FingerprintSession`, `compute_fingerprints`, `AmberTopology.sigmas`, `AmberTopology.epsilons`) all take and return Å, Å², and kcal/mol without edge unit conversions. This keeps `crates/bindings` a pure type-translation layer (ADR-0001) and eliminates the 10× and 100× scaling bugs caused by mixing nm/kJ edges with Å/kcal consumers (#39).

## Considered Options

- nm and kJ/mol at the Python edge or in fingerprints: rejected because VMD `within` cutoffs, SASA radii/areas, `MdcrdReader`, `quasi_harmonic_entropy`, `SystemBuilder`, `MinimizeConfig`, `GbParams`/`PbParams`/`SaParams`, `ipSAE`, and `AM1` all use Å and kcal/mol, so converting a subset of readers and energy entry points silently mis-scaled chained calls (#39).
- nm and kJ/mol throughout Rust and Python: rejected because AMBER files, parameter sets, VMD selection expressions (`within 5.0`), and physics consumers (`minimize`, `mmpbsa`, `tleap`) are defined in Å and kcal/mol.
