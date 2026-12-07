//! Convenience keyword data tables for protein, water, backbone, etc.

pub use crate::residues::{
    is_nucleic_acid_residue, is_terminal_cap_residue, is_water_residue, NUCLEIC_ACID_RESIDUES,
    PROTEIN_RESIDUES, TERMINAL_CAP_RESIDUES, WATER_RESIDUES,
};

/// Backbone atom names.
pub const BACKBONE_ATOMS: &[&str] = &["N", "CA", "C", "O", "H", "HA"];

/// Check if a residue name is a protein residue (including terminal caps such as `ACE`/`NME`).
pub fn is_protein_residue(name: &str) -> bool {
    crate::residues::is_protein_residue(name) || crate::residues::is_terminal_cap_residue(name)
}

/// Check if an atom name is a backbone atom.
pub fn is_backbone_atom(name: &str) -> bool {
    let trimmed = name.trim();
    BACKBONE_ATOMS
        .iter()
        .any(|&a| a.eq_ignore_ascii_case(trimmed))
}
