//! Shared water and ion residue-name classification across `rst-core`,
//! `rst-tleap`, selection keywords, and `rst-mmpbsa`.

/// AMBER and PDB residue names for explicit water models.
pub const WATER_RESIDUES: &[&str] = &[
    "WAT", "HOH", "TIP", "TIP3", "T3P", "TP3", "TIP4", "TP4", "T4E", "TIP5", "T5P", "TP5", "OPC",
    "OP3", "O3P", "SPC", "SPF", "SPG", "TPF", "PL3", "FB3", "FB4", "DC4",
];

/// Mobile counterion residue names stripped by default in MM-PBSA/GBSA
/// (matching AmberTools `MMPBSA.py`'s default `strip_mask` plus common
/// AMBER/PDB halide and alkali-metal aliases).
pub const MOBILE_ION_RESIDUES: &[&str] = &[
    "Na+", "Cl-", "K+", "Li+", "Rb+", "Cs+", "F-", "Br-", "I-", "Mg+", "Mg2+", "NA", "CL", "K",
    "LI", "RB", "CS", "F", "BR", "IOD", "CIO", "IB", "MG",
];

/// Monatomic divalent/transition metal ions that are frequently structural or
/// catalytic cofactors (preserved by MM-PBSA default stripping, recognized as
/// ions by `rst-tleap` solvent-pointer bookkeeping).
pub const STRUCTURAL_ION_RESIDUES: &[&str] = &[
    "Ca+", "Ca2+", "CA", "Zn+", "Zn2+", "ZN", "Fe2+", "Fe3+", "FE", "FE2", "Cu+", "Cu2+", "CU",
    "CU1", "Mn2+", "MN", "Co2+", "CO", "Ni2+", "NI", "Cd2+", "CD", "Ba2+", "BA", "Sr2+", "SR",
];

fn matches_any_ignore_case(name: &str, candidates: &[&str]) -> bool {
    let trimmed = name.trim();
    candidates
        .iter()
        .any(|&candidate| candidate.eq_ignore_ascii_case(trimmed))
}

/// Whether `name` is an explicit water residue.
pub fn is_water_residue(name: &str) -> bool {
    matches_any_ignore_case(name, WATER_RESIDUES)
}

/// Whether `name` is a mobile counterion stripped by default in MM-PBSA/GBSA.
pub fn is_mobile_ion_residue(name: &str) -> bool {
    matches_any_ignore_case(name, MOBILE_ION_RESIDUES)
}

/// Whether `name` is any recognized monatomic ion (mobile or structural).
pub fn is_ion_residue(name: &str) -> bool {
    is_mobile_ion_residue(name) || matches_any_ignore_case(name, STRUCTURAL_ION_RESIDUES)
}
