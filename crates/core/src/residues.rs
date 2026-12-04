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

/// Monatomic divalent, trivalent, and transition/heavy metal ions from AMBER's
/// `atomic_ions.lib` that may act as structural or catalytic cofactors
/// (preserved by MM-PBSA default stripping, recognized as ions by `rst-tleap`
/// solvent-pointer bookkeeping). Note `"Ra"` is matched case-sensitively in
/// [`is_ion_residue`] so uppercase `"RA"` (ribo-adenosine) is never matched.
pub const STRUCTURAL_ION_RESIDUES: &[&str] = &[
    "AG", "AL", "BA", "Ba2+", "Be", "CA", "Ca+", "Ca2+", "CD", "Cd2+", "CE", "CO", "Co2+", "CR",
    "CU", "CU1", "Cu+", "Cu2+", "Dy", "EU", "EU3", "Er", "FE", "FE2", "Fe2+", "Fe3+", "GD3", "HE+",
    "HG", "Hf", "IN", "LA", "LU", "MN", "Mn2+", "NI", "Ni2+", "Nd", "PB", "PD", "PR", "PT", "Pu",
    "SM", "SR", "Sr2+", "Sn", "TB", "TL", "Th", "Tm", "U4+", "V2+", "Y", "YB2", "ZN", "Zn+",
    "Zn2+", "Zr",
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

/// Whether `name` is a non-solvent, non-mobile-ion solute residue (including structural cofactors).
pub fn is_solute_residue(name: &str) -> bool {
    !is_water_residue(name) && !is_mobile_ion_residue(name)
}

/// Whether `name` is any recognized monatomic ion (mobile or structural).
pub fn is_ion_residue(name: &str) -> bool {
    let trimmed = name.trim();
    is_mobile_ion_residue(trimmed)
        || matches_any_ignore_case(trimmed, STRUCTURAL_ION_RESIDUES)
        || trimmed == "Ra"
}
