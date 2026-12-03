//! Chemical elements: symbol, atomic number and standard atomic mass.
//!
//! This is the single element table for the workspace. Masses are standard
//! atomic weights (amu) for element-level uses such as ion placement, centre
//! of mass and file parsing. Force-field masses (written to prmtop) belong to
//! atom types, not elements.

/// A chemical element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Element {
    /// Canonical symbol, e.g. `"Cl"`.
    pub symbol: &'static str,
    /// Atomic number (Z).
    pub atomic_number: u8,
    /// Standard atomic weight in amu.
    pub mass: f64,
}

const fn el(symbol: &'static str, atomic_number: u8, mass: f64) -> Element {
    Element {
        symbol,
        atomic_number,
        mass,
    }
}

/// Elements known to the workspace, ordered by atomic number.
static ELEMENTS: &[Element] = &[
    el("H", 1, 1.008),
    el("He", 2, 4.003),
    el("Li", 3, 6.941),
    el("Be", 4, 9.012),
    el("B", 5, 10.811),
    el("C", 6, 12.011),
    el("N", 7, 14.007),
    el("O", 8, 15.999),
    el("F", 9, 18.998),
    el("Ne", 10, 20.180),
    el("Na", 11, 22.990),
    el("Mg", 12, 24.305),
    el("Al", 13, 26.982),
    el("Si", 14, 28.086),
    el("P", 15, 30.974),
    el("S", 16, 32.065),
    el("Cl", 17, 35.453),
    el("Ar", 18, 39.948),
    el("K", 19, 39.098),
    el("Ca", 20, 40.078),
    el("Mn", 25, 54.938),
    el("Fe", 26, 55.845),
    el("Co", 27, 58.933),
    el("Ni", 28, 58.693),
    el("Cu", 29, 63.546),
    el("Zn", 30, 65.380),
    el("As", 33, 74.922),
    el("Se", 34, 78.971),
    el("Br", 35, 79.904),
    el("Rb", 37, 85.468),
    el("I", 53, 126.904),
    el("Cs", 55, 132.905),
    el("Hg", 80, 200.592),
];

/// Look up an element by symbol.
///
/// Case-insensitive and whitespace-tolerant, so PDB-style `"CL"` and
/// `" Cl "` both resolve to chlorine. Returns `None` for unknown symbols.
pub fn from_symbol(symbol: &str) -> Option<&'static Element> {
    let s = symbol.trim();
    ELEMENTS.iter().find(|e| e.symbol.eq_ignore_ascii_case(s))
}

/// Look up an element by atomic number.
pub fn from_atomic_number(z: u8) -> Option<&'static Element> {
    ELEMENTS.iter().find(|e| e.atomic_number == z)
}

/// Atomic number for a symbol, or 0 if unknown.
pub fn atomic_number(symbol: &str) -> u8 {
    from_symbol(symbol).map_or(0, |e| e.atomic_number)
}

/// Standard atomic mass for a symbol, or 0.0 if unknown.
pub fn mass(symbol: &str) -> f64 {
    from_symbol(symbol).map_or(0.0, |e| e.mass)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbol_and_number_round_trip() {
        for e in ELEMENTS {
            assert_eq!(from_symbol(e.symbol), Some(e));
            assert_eq!(from_atomic_number(e.atomic_number), Some(e));
        }
    }

    #[test]
    fn table_is_sorted_and_unique() {
        for w in ELEMENTS.windows(2) {
            assert!(w[0].atomic_number < w[1].atomic_number);
        }
    }

    #[test]
    fn lookup_is_case_insensitive_and_trims() {
        assert_eq!(atomic_number("CL"), 17);
        assert_eq!(atomic_number("cl"), 17);
        assert_eq!(atomic_number(" Cl "), 17);
        assert_eq!(from_symbol("CA").unwrap().symbol, "Ca");
    }

    #[test]
    fn unknown_symbol() {
        assert!(from_symbol("Xx").is_none());
        assert!(from_symbol("").is_none());
        assert_eq!(atomic_number("Xx"), 0);
        assert_eq!(mass(""), 0.0);
        assert!(from_atomic_number(0).is_none());
    }

    #[test]
    fn common_masses() {
        assert!((mass("C") - 12.011).abs() < 1e-9);
        assert!((mass("H") - 1.008).abs() < 1e-9);
        assert!((mass("Na") - 22.990).abs() < 1e-9);
        assert_eq!(atomic_number("As"), 33);
        assert_eq!(atomic_number("Hg"), 80);
    }
}
