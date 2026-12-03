//! Physical constants shared across the workspace.
//!
//! Per ADR-0002, all Rust crates and the Python API work in AMBER units
//! (Å, Å², kcal/mol, elementary charges).

/// AMBER's Coulomb constant, kcal·Å/(mol·e²): 18.2223².
pub const COULOMB_KCAL_ANGSTROM: f64 = 332.05221729;
