# AMBER units inside Rust, nm at the Python edge

All Rust crates work in Å, kcal/mol and elementary charges. The 18.2223 AMBER charge scaling is applied only by the prmtop reader and writer. Coordinate readers (inpcrd, DCD) return Å, and conversion to nm or kJ happens only at the edges that promise those units: the fingerprint calculation (OpenMM conventions) and the Python API. The Python API keeps returning nm so existing users who pair our arrays with MDAnalysis or OpenMM aren't silently broken.

## Considered Options

- nm/kJ throughout Rust: rejected because every physics consumer (minimize, mmpbsa, tleap) works in AMBER units and would have to convert back.
- Switch Python to Å: rejected because it is a silent unit change for downstream users.
