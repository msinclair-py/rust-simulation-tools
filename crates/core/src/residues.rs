//! Shared residue-name classification for polymers (proteins and nucleic acids),
//! terminal caps, explicit water, and mobile/structural ions across `rst-core`,
//! `rst-tleap`, `rst-ipsae`, selection keywords, and `rst-mmpbsa`.

/// Standard amino acid residue names (3-letter codes), AMBER protonation/disulfide/modified
/// variants, and N-/C-terminal variants.
pub const PROTEIN_RESIDUES: &[&str] = &[
    // Standard 20 + AMBER protonation/disulfide/hydroxyproline variants
    "ALA", "ARG", "ASN", "ASP", "ASH", "CYS", "CYX", "CYM", "GLN", "GLU", "GLH", "GLY", "HIS",
    "HID", "HIE", "HIP", "HYP", "ILE", "LEU", "LYS", "LYN", "MET", "PHE", "PRO", "SER", "THR",
    "TRP", "TYR", "VAL", // N-terminal variants
    "NALA", "NARG", "NASN", "NASP", "NASH", "NCYS", "NCYX", "NCYM", "NGLN", "NGLU", "NGLH", "NGLY",
    "NHIS", "NHID", "NHIE", "NHIP", "NHYP", "NILE", "NLEU", "NLYS", "NLYN", "NMET", "NPHE", "NPRO",
    "NSER", "NTHR", "NTRP", "NTYR", "NVAL", // C-terminal variants
    "CALA", "CARG", "CASN", "CASP", "CASH", "CCYS", "CCYX", "CCYM", "CGLN", "CGLU", "CGLH", "CGLY",
    "CHIS", "CHID", "CHIE", "CHIP", "CHYP", "CILE", "CLEU", "CLYS", "CLYN", "CMET", "CPHE", "CPRO",
    "CSER", "CTHR", "CTRP", "CTYR", "CVAL",
];

/// Terminal capping group residue names.
pub const TERMINAL_CAP_RESIDUES: &[&str] = &["ACE", "NME", "NHE"];

/// DNA and RNA nucleic-acid residue names, including AMBER ribonucleotides (`RA`/`RC`/`RG`/`RU`)
/// and 5'/3'/single-nucleotide terminal variants.
///
/// Note `"Ra"` (mixed-case radium ion) is excluded in [`is_nucleic_acid_residue`] so it stays
/// disjoint from [`is_ion_residue`].
pub const NUCLEIC_ACID_RESIDUES: &[&str] = &[
    // DNA
    "DA", "DC", "DG", "DT", "DA5", "DC5", "DG5", "DT5", "DA3", "DC3", "DG3", "DT3", "DAN", "DCN",
    "DGN", "DTN", // RNA (PDB/mmCIF + OL3 terminal variants)
    "A", "C", "G", "U", "A5", "C5", "G5", "U5", "A3", "C3", "G3", "U3",
    // RNA (AMBER + terminal variants)
    "RA", "RC", "RG", "RU", "RA5", "RC5", "RG5", "RU5", "RA3", "RC3", "RG3", "RU3", "RAN", "RCN",
    "RGN", "RUN",
];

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

#[inline]
fn is_base_protein_3(b: [u8; 3]) -> bool {
    matches!(
        &b,
        b"ALA"
            | b"ARG"
            | b"ASN"
            | b"ASP"
            | b"ASH"
            | b"CYS"
            | b"CYX"
            | b"CYM"
            | b"GLN"
            | b"GLU"
            | b"GLH"
            | b"GLY"
            | b"HIS"
            | b"HID"
            | b"HIE"
            | b"HIP"
            | b"HYP"
            | b"ILE"
            | b"LEU"
            | b"LYS"
            | b"LYN"
            | b"MET"
            | b"PHE"
            | b"PRO"
            | b"SER"
            | b"THR"
            | b"TRP"
            | b"TYR"
            | b"VAL"
    )
}

fn matches_any_ignore_case(name: &str, candidates: &[&str]) -> bool {
    let trimmed = name.trim();
    candidates
        .iter()
        .any(|&candidate| candidate.eq_ignore_ascii_case(trimmed))
}

/// Whether `name` is a standard or AMBER-variant protein amino acid residue (excluding caps).
#[inline]
pub fn is_protein_residue(name: &str) -> bool {
    let b = name.trim().as_bytes();
    match b.len() {
        3 => is_base_protein_3([
            b[0].to_ascii_uppercase(),
            b[1].to_ascii_uppercase(),
            b[2].to_ascii_uppercase(),
        ]),
        4 => {
            let p = b[0].to_ascii_uppercase();
            (p == b'N' || p == b'C')
                && is_base_protein_3([
                    b[1].to_ascii_uppercase(),
                    b[2].to_ascii_uppercase(),
                    b[3].to_ascii_uppercase(),
                ])
        }
        _ => false,
    }
}

/// Whether `name` is a terminal capping group (`ACE`, `NME`, `NHE`).
#[inline]
pub fn is_terminal_cap_residue(name: &str) -> bool {
    let b = name.trim().as_bytes();
    if b.len() != 3 {
        return false;
    }
    let u = [
        b[0].to_ascii_uppercase(),
        b[1].to_ascii_uppercase(),
        b[2].to_ascii_uppercase(),
    ];
    matches!(&u, b"ACE" | b"NME" | b"NHE")
}

/// Whether `name` is a DNA or RNA nucleic-acid residue (including AMBER and 5'/3' terminal variants).
pub fn is_nucleic_acid_residue(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed == "Ra" {
        return false;
    }
    matches_any_ignore_case(trimmed, NUCLEIC_ACID_RESIDUES)
}

/// Whether `name` is an explicit water residue.
#[inline]
pub fn is_water_residue(name: &str) -> bool {
    let b = name.trim().as_bytes();
    match b.len() {
        3 => {
            let u = [
                b[0].to_ascii_uppercase(),
                b[1].to_ascii_uppercase(),
                b[2].to_ascii_uppercase(),
            ];
            matches!(
                &u,
                b"WAT"
                    | b"HOH"
                    | b"TIP"
                    | b"T3P"
                    | b"TP3"
                    | b"TP4"
                    | b"T4E"
                    | b"T5P"
                    | b"TP5"
                    | b"OPC"
                    | b"OP3"
                    | b"O3P"
                    | b"SPC"
                    | b"SPF"
                    | b"SPG"
                    | b"TPF"
                    | b"PL3"
                    | b"FB3"
                    | b"FB4"
                    | b"DC4"
            )
        }
        4 => {
            let u = [
                b[0].to_ascii_uppercase(),
                b[1].to_ascii_uppercase(),
                b[2].to_ascii_uppercase(),
                b[3].to_ascii_uppercase(),
            ];
            matches!(&u, b"TIP3" | b"TIP4" | b"TIP5")
        }
        _ => false,
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_lookup_tables_match_canonical_constants() {
        for &res in PROTEIN_RESIDUES {
            assert!(is_protein_residue(res), "missing protein residue {res}");
            assert!(
                is_protein_residue(&res.to_ascii_lowercase()),
                "case-insensitive protein miss {res}"
            );
        }
        for &res in TERMINAL_CAP_RESIDUES {
            assert!(is_terminal_cap_residue(res), "missing cap residue {res}");
            assert!(is_terminal_cap_residue(&res.to_ascii_lowercase()));
        }
        for &res in WATER_RESIDUES {
            assert!(is_water_residue(res), "missing water residue {res}");
            assert!(
                is_water_residue(&res.to_ascii_lowercase()),
                "case-insensitive water miss {res}"
            );
        }
    }
}
