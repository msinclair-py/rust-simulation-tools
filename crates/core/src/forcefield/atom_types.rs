//! Atom type utilities.
//!
//! Provides unified element lookup for AMBER protein/ion types (ff14SB/ff19SB),
//! GAFF2 small-molecule types, Lipid21 types, and SYBYL mol2 types, plus
//! atom-name fallbacks.

use crate::element;

/// Whether an atom type denotes a virtual site (extra point / lone pair)
/// with no chemical element.
fn is_virtual_site_type(atom_type: &str) -> bool {
    matches!(atom_type, "EP" | "LP")
}

/// Map an AMBER, GAFF2, Lipid21, or SYBYL atom type name to its element symbol.
///
/// Returns `None` for virtual sites (extra points / lone pairs such as `"EP"`
/// and `"LP"`), dummy types (`"Du"`, `"du"`), and unrecognized atom types.
#[allow(clippy::too_many_lines)]
pub fn element_from_type(atom_type: &str) -> Option<&'static str> {
    let atom_type = atom_type.trim();
    if is_virtual_site_type(atom_type) {
        return None;
    }
    match atom_type {
        // ---- Hydrogen types ----
        // Standard AMBER protein hydrogen types
        "H" | "HO" | "HS" | "H1" | "H2" | "H3" | "H4" | "H5" | "HW" | "HC" | "HA" | "HP" | "HZ" => {
            Some("H")
        }
        // GAFF2 lowercase hydrogen types
        "h1" | "h2" | "h3" | "h4" | "h5" | "ha" | "hc" | "hn" | "ho" | "hp" | "hs" | "hw"
        | "hx" => Some("H"),
        // Lipid21 hydrogen types
        "hA" | "hB" | "hE" | "hL" | "hN" | "hO" | "hX" => Some("H"),

        // ---- Carbon types ----
        // Standard AMBER protein/nucleic/PTM carbon types
        "C" | "CA" | "CB" | "CC" | "CD" | "CE" | "CF" | "CG" | "CK" | "CM" | "CN" | "CQ" | "CR"
        | "CT" | "CV" | "CW" | "C*" | "CX" | "XC" | "CY" | "CZ" | "CS" | "CP" | "CI" | "CJ"
        | "C1" | "C2" | "C4" | "C5" | "C7" | "CH" | "CO" | "C8" | "2C" | "3C" => Some("C"),
        // GAFF2 lowercase carbon types
        "c" | "c1" | "c2" | "c3" | "c5" | "c6" | "ca" | "cc" | "cd" | "ce" | "cf" | "cg" | "ch"
        | "cp" | "cs" | "cq" | "cu" | "cv" | "cx" | "cy" | "cz" => Some("C"),
        // Lipid21 carbon types
        "cA" | "cB" | "cC" | "cD" => Some("C"),

        // ---- Nitrogen types ----
        // Standard AMBER protein/nucleic nitrogen types
        "N" | "NA" | "NB" | "NC" | "ND" | "NR" | "N2" | "N*" | "N3" | "NT" | "NY" | "NP" | "NQ" => {
            Some("N")
        }
        // GAFF2 lowercase nitrogen types
        "n" | "n1" | "n2" | "n3" | "n4" | "n5" | "n6" | "n7" | "n8" | "n9" | "na" | "nb" | "nc"
        | "nd" | "ne" | "nf" | "nh" | "ni" | "nj" | "nk" | "nl" | "nm" | "nn" | "no" | "np"
        | "nq" | "ns" | "nt" | "nu" | "nv" | "nx" | "ny" | "nz" | "n+" => Some("N"),
        // Lipid21 nitrogen types
        "nA" | "nN" => Some("N"),

        // ---- Oxygen types ----
        // Standard AMBER protein/nucleic/PTM oxygen types
        "O" | "O2" | "OH" | "OS" | "OP" | "OQ" | "OR" | "OT" | "OV" | "OW" | "OX" | "OZ" => {
            Some("O")
        }
        // GAFF2 lowercase oxygen types
        "o" | "o2" | "oh" | "op" | "oq" | "os" | "ow" => Some("O"),
        // Lipid21 oxygen types
        "oC" | "oH" | "oO" | "oP" | "oS" | "oT" => Some("O"),

        // ---- Sulfur types ----
        "S" | "SH" => Some("S"),
        "s" | "s2" | "s3" | "s4" | "s6" | "sh" | "sp" | "sq" | "ss" | "sx" | "sy" => Some("S"),

        // ---- Phosphorus types ----
        "P" => Some("P"),
        "p2" | "p3" | "p4" | "p5" | "pb" | "pc" | "pd" | "pe" | "pf" | "px" | "py" => Some("P"),
        "pA" => Some("P"),

        // ---- Halogens ----
        "F" | "f" | "F-" => Some("F"),
        "Cl" | "cl" | "Cl-" => Some("Cl"),
        "Br" | "br" | "Br-" => Some("Br"),
        "I" | "i" | "I-" => Some("I"),

        // ---- Metals / Ions ----
        "MG" | "Mg+" | "Mg2+" => Some("Mg"),
        "C0" | "Ca2+" => Some("Ca"),
        "Zn" | "Zn2+" => Some("Zn"),
        "Fe2+" | "Fe3+" => Some("Fe"),
        "Na+" => Some("Na"),
        "K+" => Some("K"),
        "Li+" => Some("Li"),
        "Rb+" => Some("Rb"),
        "Cs+" => Some("Cs"),

        // ---- Dummy types (no element) ----
        "Du" | "DU" | "du" => None,

        // SYBYL dotted types (C.3, N.am, O.co2), uppercase SYBYL/element symbols (CL, BR, SI),
        // or unlisted lowercase GAFF2 types (cz9, br2).
        _ => {
            if let Some((prefix, _)) = atom_type.split_once('.') {
                return element::from_symbol(prefix).map(|e| e.symbol);
            }
            if atom_type
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_uppercase)
            {
                if let Some(el) = element::from_symbol(atom_type) {
                    return Some(el.symbol);
                }
            }
            element_from_gaff_prefix(atom_type)
        }
    }
}

/// Resolve an element symbol from an atom type, falling back to the atom name
/// when the type is empty or unrecognized.
///
/// Explicit virtual sites (`"EP"`, `"LP"`) always return `None` without
/// consulting the atom name.
pub fn element_from_type_or_name(atom_type: &str, atom_name: &str) -> Option<&'static str> {
    let trimmed_type = atom_type.trim();
    if is_virtual_site_type(trimmed_type) {
        return None;
    }
    element_from_type(trimmed_type).or_else(|| element_from_atom_name(atom_name))
}

/// Infer an element symbol from an atom name (e.g. `"CL1"` → `"Cl"`,
/// `"Br2"` → `"Br"`, `"1HB"` → `"H"`, `"Si1"` → `"Si"`).
fn element_from_atom_name(atom_name: &str) -> Option<&'static str> {
    let stripped = atom_name
        .trim()
        .trim_start_matches(|c: char| c.is_ascii_digit());
    let alpha_len = stripped.bytes().take_while(u8::is_ascii_alphabetic).count();
    let alpha = &stripped[..alpha_len];
    if alpha.is_empty() {
        return None;
    }

    if alpha.len() >= 2 {
        let two = &alpha[..2];
        let b = two.as_bytes();
        let is_mixed_case = b[0].is_ascii_uppercase() && b[1].is_ascii_lowercase();
        let is_unambiguous_upper =
            matches!(two, "CL" | "BR" | "SI" | "SE" | "FE" | "ZN" | "MG" | "MN");
        if is_mixed_case || is_unambiguous_upper {
            if let Some(el) = element::from_symbol(two) {
                return Some(el.symbol);
            }
        }
    }

    element::from_symbol(&alpha[..1]).map(|e| e.symbol)
}

/// Fallback for unlisted GAFF-style (lowercase) types: infer the element
/// from the leading letter(s), e.g. `"cz9"` → `"C"`, `"br2"` → `"Br"`.
fn element_from_gaff_prefix(atom_type: &str) -> Option<&'static str> {
    let b = atom_type.as_bytes();
    match b.first()? {
        b'c' if b.get(1) == Some(&b'l') => Some("Cl"),
        b'b' if b.get(1) == Some(&b'r') => Some("Br"),
        b'c' => Some("C"),
        b'n' => Some("N"),
        b'o' => Some("O"),
        b'h' => Some("H"),
        b's' => Some("S"),
        b'p' => Some("P"),
        b'f' => Some("F"),
        b'i' => Some("I"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{element_from_type, element_from_type_or_name};

    #[test]
    fn known_and_fallback_types() {
        assert_eq!(element_from_type("CT"), Some("C"));
        assert_eq!(element_from_type("CA"), Some("C"));
        assert_eq!(element_from_type("NA"), Some("N"));
        assert_eq!(element_from_type("OS"), Some("O"));
        assert_eq!(element_from_type("Cl-"), Some("Cl"));
        assert_eq!(element_from_type("Br-"), Some("Br"));
        assert_eq!(element_from_type("c3"), Some("C"));
        assert_eq!(element_from_type("ca"), Some("C"));
        assert_eq!(element_from_type("cl"), Some("Cl"));
        assert_eq!(element_from_type("br"), Some("Br"));
        assert_eq!(element_from_type("cz9"), Some("C"));
        assert_eq!(element_from_type("br2"), Some("Br"));
        assert_eq!(element_from_type("EP"), None);
        assert_eq!(element_from_type("LP"), None);
        assert_eq!(element_from_type("XYZ"), None);
        assert_eq!(element_from_type(""), None);
    }

    #[test]
    fn sybyl_dotted_and_uppercase_types() {
        assert_eq!(element_from_type("C.3"), Some("C"));
        assert_eq!(element_from_type("C.ar"), Some("C"));
        assert_eq!(element_from_type("N.am"), Some("N"));
        assert_eq!(element_from_type("O.co2"), Some("O"));
        assert_eq!(element_from_type("S.O2"), Some("S"));
        assert_eq!(element_from_type("P.3"), Some("P"));
        assert_eq!(element_from_type("H.t3p"), Some("H"));
        assert_eq!(element_from_type("CL"), Some("Cl"));
        assert_eq!(element_from_type("BR"), Some("Br"));
        assert_eq!(element_from_type("SI"), Some("Si"));
        assert_eq!(element_from_type("SE"), Some("Se"));
        assert_eq!(element_from_type("Du"), None);
        assert_eq!(element_from_type("Du.C"), None);
        assert_eq!(element_from_type("du"), None);
    }

    #[test]
    fn type_or_name_fallback_preserves_virtual_sites_and_halogens() {
        // Type wins when known.
        assert_eq!(element_from_type_or_name("C.3", "C1"), Some("C"));
        assert_eq!(element_from_type_or_name("cl", "CL1"), Some("Cl"));
        assert_eq!(element_from_type_or_name("CA", "CA"), Some("C"));

        // Explicit virtual sites never fall back to atom name.
        assert_eq!(element_from_type_or_name("EP", "EPW"), None);
        assert_eq!(element_from_type_or_name("LP", "LP1"), None);

        // Fallback to atom name when type is missing or unrecognized.
        assert_eq!(element_from_type_or_name("", "CL1"), Some("Cl"));
        assert_eq!(element_from_type_or_name("", "Cl1"), Some("Cl"));
        assert_eq!(element_from_type_or_name("", "BR2"), Some("Br"));
        assert_eq!(element_from_type_or_name("", "Br2"), Some("Br"));
        assert_eq!(element_from_type_or_name("du", "Si1"), Some("Si"));
        assert_eq!(element_from_type_or_name("du", "Se1"), Some("Se"));
        assert_eq!(element_from_type_or_name("", "1HB"), Some("H"));
        assert_eq!(element_from_type_or_name("X", "N2"), Some("N"));
        assert_eq!(element_from_type_or_name("", "C1"), Some("C"));
        assert_eq!(element_from_type_or_name("", "999"), None);
    }
}
