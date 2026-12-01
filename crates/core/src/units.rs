//! Unit conversion constants shared across the workspace.
//!
//! Per ADR-0002, Rust works in AMBER units (Å, kcal/mol, elementary charges).
//! These constants are for the edges that promise other units: the Python
//! API (nm) and the fingerprint calculation (OpenMM conventions: nm, kJ/mol).

/// Å → nm.
pub const ANGSTROM_TO_NM: f64 = 0.1;

/// nm → Å.
pub const NM_TO_ANGSTROM: f64 = 10.0;

/// kcal/mol → kJ/mol.
pub const KCAL_TO_KJ: f64 = 4.184;

/// Scale every coordinate triple by `factor` (e.g. [`ANGSTROM_TO_NM`]).
pub fn scale_coords(coords: &[[f64; 3]], factor: f64) -> Vec<[f64; 3]> {
    coords
        .iter()
        .map(|c| [c[0] * factor, c[1] * factor, c[2] * factor])
        .collect()
}

/// AMBER's Coulomb constant, kcal·Å/(mol·e²): 18.2223².
pub const COULOMB_KCAL_ANGSTROM: f64 = 332.05221729;
