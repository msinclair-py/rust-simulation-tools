//! GAFF2 and BCC atom type assignment.
//!
//! Parses ATOMTYPE_GFF2.DEF and ATOMTYPE_BCC.DEF, then matches each atom
//! against the rules to assign atom types. First matching rule wins.
#![allow(
    clippy::manual_strip,
    clippy::collapsible_if,
    clippy::unnecessary_map_or
)]

use std::sync::OnceLock;

use crate::data;
use crate::molecule::{AcMolecule, AromaticType, BondOrder};

/// Atom-typing rule set (`ATOMTYPE_GFF2.DEF` vs `ATOMTYPE_BCC.DEF`), which
/// determines numeric type ID parsing and `WILDATOM` definitions (notably `XB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuleSet {
    Gaff2,
    Bcc,
}

/// Pre-parsed bond type matcher (from `[sb]`, `[2db]`, `[DB']`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BondTypeKind {
    /// Lowercase `sb`: Single, Aromatic, Amide, Deloc (Kekule-adjusted for aromatic).
    Sb,
    /// Lowercase `db`: Double, Aromatic (Kekule-adjusted for aromatic).
    Db,
    /// Lowercase `tb`: Triple.
    Tb,
    /// Uppercase `SB`: strict Single only.
    StrictSb,
    /// Uppercase `DB`: strict Double only.
    StrictDb,
    /// Uppercase `TB`: strict Triple only.
    StrictTb,
    /// Uppercase `AB`: strict Aromatic only.
    Ab,
    /// Uppercase `DL`: strict Deloc only.
    Dl,
    /// Unrecognized bond type token (matches nothing).
    Unknown,
}

impl BondTypeKind {
    fn parse(s: &str) -> Self {
        match s {
            "sb" => Self::Sb,
            "db" => Self::Db,
            "tb" => Self::Tb,
            "SB" => Self::StrictSb,
            "DB" => Self::StrictDb,
            "TB" => Self::StrictTb,
            "AB" => Self::Ab,
            "DL" => Self::Dl,
            _ => Self::Unknown,
        }
    }

    #[inline]
    fn matches(self, order: BondOrder) -> bool {
        match self {
            Self::Sb => matches!(
                order,
                BondOrder::Single | BondOrder::Aromatic | BondOrder::Amide | BondOrder::Deloc
            ),
            Self::Db => matches!(order, BondOrder::Double | BondOrder::Aromatic),
            Self::Tb => matches!(order, BondOrder::Triple),
            Self::StrictSb => matches!(order, BondOrder::Single),
            Self::StrictDb => matches!(order, BondOrder::Double),
            Self::StrictTb => matches!(order, BondOrder::Triple),
            Self::Ab => matches!(order, BondOrder::Aromatic),
            Self::Dl => matches!(order, BondOrder::Deloc),
            Self::Unknown => false,
        }
    }
}

/// Pre-parsed bond count constraint on an atom (e.g. `2sb` or `db`).
#[derive(Debug, Clone, Copy)]
struct BondConstraint {
    count_required: Option<usize>,
    kind: BondTypeKind,
}

impl BondConstraint {
    fn parse(s: &str) -> Self {
        let bytes = s.as_bytes();
        if let Some(&first) = bytes.first() {
            if first.is_ascii_digit() {
                return Self {
                    count_required: Some((first - b'0') as usize),
                    kind: BondTypeKind::parse(&s[1..]),
                };
            }
        }
        Self {
            count_required: None,
            kind: BondTypeKind::parse(s),
        }
    }
}

/// Pre-parsed element or wildcard pattern for neighbor matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ElementPattern {
    Any,
    Xa,
    Xb,
    Xc,
    Xd,
    Element(u8),
    Never,
}

impl ElementPattern {
    fn parse(s: &str) -> Self {
        match s {
            "XX" => Self::Any,
            "XA" => Self::Xa,
            "XB" => Self::Xb,
            "XC" => Self::Xc,
            "XD" => Self::Xd,
            "H" => Self::Element(1),
            "C" => Self::Element(6),
            "N" => Self::Element(7),
            "O" => Self::Element(8),
            "F" => Self::Element(9),
            "P" => Self::Element(15),
            "S" => Self::Element(16),
            "Cl" => Self::Element(17),
            "Br" => Self::Element(35),
            "I" => Self::Element(53),
            _ => Self::Never,
        }
    }
}

/// A parsed atom type rule from ATD lines.
#[derive(Debug, Clone)]
struct AtomTypeRule {
    /// The atom type name to assign (e.g., "ca", "c3").
    type_name: String,
    /// For BCC rules, the numeric type ID.
    type_id: u32,
    /// Required atomic number (0 = any).
    atomic_number: u8,
    /// Required connectivity/degree (0 = any).
    connectivity: u8,
    /// Required number of attached H (255 = any).
    n_hydrogens: u8,
    /// For H atoms: required number of electron-withdrawing groups on parent (255 = any).
    n_ew_groups: u8,
    /// Required aromatic types (empty = any).
    aromatic_types: Vec<AromaticType>,
    /// Required ring size (0 = any).
    ring_size: u8,
    /// Optional exact ring count (e.g., `1RG6` requires exactly 1 six-membered ring).
    ring_count: Option<u8>,
    /// Whether the atom must be in a ring.
    must_be_in_ring: bool,
    /// Pre-parsed bond constraints on the atom.
    bond_constraints: Vec<BondConstraint>,
    /// Pre-parsed neighbor constraint groups (each inner Vec is one `(...)` token).
    neighbor_constraints: Vec<Vec<NeighborSpec>>,
}

/// Cached rule table bucketed by atomic number while preserving exact file order
/// (including any wildcard `atomic_number == 0` rules).
struct RuleTable {
    by_element: [Vec<AtomTypeRule>; 128],
}

impl RuleTable {
    fn from_rules(rules: Vec<AtomTypeRule>) -> Self {
        let mut by_element: [Vec<AtomTypeRule>; 128] = std::array::from_fn(|_| Vec::new());
        for rule in &rules {
            if rule.atomic_number == 0 {
                for bucket in &mut by_element {
                    bucket.push(rule.clone());
                }
            } else if (rule.atomic_number as usize) < by_element.len() {
                by_element[rule.atomic_number as usize].push(rule.clone());
            }
        }
        Self { by_element }
    }

    #[inline]
    fn rules_for(&self, atomic_number: u8) -> &[AtomTypeRule] {
        self.by_element
            .get(atomic_number as usize)
            .map_or(&[], Vec::as_slice)
    }
}

/// Cached parsed `ATOMTYPE_GFF2.DEF` rules.
fn gaff2_rule_table() -> &'static RuleTable {
    static TABLE: OnceLock<RuleTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        RuleTable::from_rules(parse_atomtype_def(data::ATOMTYPE_GFF2, RuleSet::Gaff2))
    })
}

/// Cached parsed `ATOMTYPE_BCC.DEF` rules.
fn bcc_rule_table() -> &'static RuleTable {
    static TABLE: OnceLock<RuleTable> = OnceLock::new();
    TABLE
        .get_or_init(|| RuleTable::from_rules(parse_atomtype_def(data::ATOMTYPE_BCC, RuleSet::Bcc)))
}

/// Parse an ATOMTYPE DEF file into rules.
///
/// In the GAFF2 DEF format, `&` at the end of a line is a TERMINATOR (end of rule).
/// Each `ATD ... &` line is a complete, independent rule.
fn parse_atomtype_def(content: &str, rule_set: RuleSet) -> Vec<AtomTypeRule> {
    let mut rules = Vec::new();

    for line in content.lines() {
        let trimmed = line.trim();

        // Skip comments and empty lines
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("//")
            || trimmed.starts_with("===")
            || trimmed.starts_with("---")
            || trimmed.starts_with("WILDATOM")
            || trimmed.starts_with(" f1")
        {
            continue;
        }

        if !trimmed.starts_with("ATD") {
            continue;
        }

        // Strip trailing & (line terminator) and parse
        let clean = if trimmed.ends_with('&') {
            trimmed[..trimmed.len() - 1].trim()
        } else {
            trimmed
        };

        if let Some(rule) = parse_atd_line(clean, rule_set) {
            rules.push(rule);
        }
    }

    rules
}

/// Parse a single ATD line into a rule.
/// Format: ATD  type  f3  f4  f5  f6  f7  f8  f9
///   f3 = residue name or *
///   f4 = atomic number or *
///   f5 = connectivity or *
///   f6 = number of attached H or *
///   f7 = for H: number of electron-withdrawing groups on parent; else *
///   f8 = atomic property constraints [AR1, RG6, sb, db, ...] or *
///   f9 = neighbor constraints (XX(YY)) or &
fn parse_atd_line(line: &str, rule_set: RuleSet) -> Option<AtomTypeRule> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 3 || parts[0] != "ATD" {
        return None;
    }

    let type_name = parts[1].to_string();
    let type_id = match rule_set {
        RuleSet::Bcc => type_name.parse::<u32>().unwrap_or(0),
        RuleSet::Gaff2 => 0,
    };

    // f3: residue (skip, always *)
    // f4: element/atomic number
    let atomic_number = if parts.len() > 3 && parts[3] != "*" {
        parts[3].parse::<u8>().unwrap_or(0)
    } else {
        0
    };

    // f5: connectivity
    let connectivity = if parts.len() > 4 && parts[4] != "*" {
        parts[4].parse::<u8>().unwrap_or(0)
    } else {
        0
    };

    // f6: hydrogen count
    let n_hydrogens = if parts.len() > 5 && parts[5] != "*" {
        parts[5].parse::<u8>().unwrap_or(255)
    } else {
        255
    };

    // f7: for H atoms, number of electron-withdrawing groups on parent
    let n_ew_groups = if parts.len() > 6 && parts[6] != "*" {
        parts[6].parse::<u8>().unwrap_or(255)
    } else {
        255
    };

    // Parse remaining fields for bracket and paren tokens
    let mut aromatic_types = Vec::new();
    let mut ring_size: u8 = 0;
    let mut ring_count: Option<u8> = None;
    let mut must_be_in_ring = false;
    let mut bond_constraints = Vec::new();
    let mut neighbor_constraints = Vec::new();

    // Start from field 7 (index 7) for bracket/paren tokens
    let start_idx = 7.min(parts.len());
    for &part in &parts[start_idx..] {
        if part == "*" || part == "&" {
            continue;
        }
        if part.starts_with('[') && part.ends_with(']') {
            let inner = &part[1..part.len() - 1];
            for token in inner.split(',') {
                let token = token.trim();
                if token.starts_with("AR") {
                    match token {
                        "AR1" => aromatic_types.push(AromaticType::Ar1),
                        "AR2" => aromatic_types.push(AromaticType::Ar2),
                        "AR3" => aromatic_types.push(AromaticType::Ar3),
                        "AR4" => aromatic_types.push(AromaticType::Ar4),
                        "AR5" => aromatic_types.push(AromaticType::Ar5),
                        "AR1.AR2" | "AR1.AR2.AR3" => {
                            aromatic_types.push(AromaticType::Ar1);
                            aromatic_types.push(AromaticType::Ar2);
                            if token.contains("AR3") {
                                aromatic_types.push(AromaticType::Ar3);
                            }
                        }
                        _ => {}
                    }
                } else if token.contains("RG") {
                    // Handles: "RG", "RG5", "RG6", "1RG6", etc.
                    // Extract optional leading count before "RG" and ring size after "RG".
                    if let Some(pos) = token.find("RG") {
                        if pos > 0 {
                            ring_count = token[..pos].parse().ok();
                        }
                        let after = &token[pos + 2..];
                        ring_size = after.parse().unwrap_or(0);
                    }
                    must_be_in_ring = true;
                } else if token == "NR" {
                    // Non-ring atom: explicitly not in a ring
                    // We don't enforce this currently but don't add to bond_constraints
                } else {
                    bond_constraints.push(BondConstraint::parse(token));
                }
            }
        } else if part.starts_with('(') {
            let inner = part.trim_start_matches('(').trim_end_matches(')');
            if !inner.is_empty() {
                let specs: Vec<NeighborSpec> = inner
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(parse_neighbor_spec_full)
                    .collect();
                if !specs.is_empty() {
                    neighbor_constraints.push(specs);
                }
            }
        }
    }

    Some(AtomTypeRule {
        type_name,
        type_id,
        atomic_number,
        connectivity,
        n_hydrogens,
        n_ew_groups,
        aromatic_types,
        ring_size,
        ring_count,
        must_be_in_ring,
        bond_constraints,
        neighbor_constraints,
    })
}

/// Check if an atom matches a rule.
fn matches_rule(mol: &AcMolecule, atom_idx: usize, rule: &AtomTypeRule, rule_set: RuleSet) -> bool {
    let atom = &mol.atoms[atom_idx];

    // Check atomic number
    if rule.atomic_number != 0 && atom.atomic_number != rule.atomic_number {
        return false;
    }

    // Check connectivity
    if rule.connectivity != 0 && atom.degree as u8 != rule.connectivity {
        return false;
    }

    // Check hydrogen count (f6)
    if rule.n_hydrogens != 255 && atom.n_hydrogens as u8 != rule.n_hydrogens {
        return false;
    }

    // Check electron-withdrawing group count (f7, for H atoms)
    if rule.n_ew_groups != 255 {
        if atom.atomic_number == 1 {
            // For H: count EW groups on the parent atom
            let n_ew = count_ew_groups_on_parent(mol, atom_idx);
            if n_ew != rule.n_ew_groups as usize {
                return false;
            }
        }
        // For non-H atoms, field 7 can have other meanings; skip for now
    }

    // Check aromatic type
    if !rule.aromatic_types.is_empty() && !rule.aromatic_types.contains(&atom.aromatic_type) {
        return false;
    }

    // Check ring size and optional ring count (e.g., `1RG6`)
    if rule.must_be_in_ring {
        if atom.ring_sizes.is_empty() {
            return false;
        }
        if rule.ring_size != 0 {
            let count = atom
                .ring_sizes
                .iter()
                .filter(|&&s| s == rule.ring_size as usize)
                .count();
            if count == 0 {
                return false;
            }
            if let Some(req) = rule.ring_count {
                if count != req as usize {
                    return false;
                }
            }
        } else if let Some(req) = rule.ring_count {
            if atom.ring_sizes.len() != req as usize {
                return false;
            }
        }
    }

    // Check bond constraints from atom property field [db], [2sb], [sb,db], etc.
    if !rule.bond_constraints.is_empty() {
        if !check_atom_bond_constraints(mol, atom_idx, &rule.bond_constraints) {
            return false;
        }
    }

    // Neighbor constraints
    if !rule.neighbor_constraints.is_empty() {
        if !check_neighbor_constraints(mol, atom_idx, &rule.neighbor_constraints, rule_set) {
            return false;
        }
    }

    true
}

/// Check bond type constraints from the atom property field (f8).
///
/// Constraints like `db` (has double bond), `2sb` (exactly 2 single bonds),
/// `sb,db` (parsed as separate constraints, each must be satisfied).
///
/// Bond type classification:
/// - `sb` (lowercase) = Single, Aromatic, Amide, Deloc (inclusive)
/// - `db` (lowercase) = Double, Aromatic (inclusive)
/// - `tb` = Triple
/// - `SB` (uppercase) = strict Single only
/// - `DB` (uppercase) = strict Double only
fn check_atom_bond_constraints(
    mol: &AcMolecule,
    atom_idx: usize,
    constraints: &[BondConstraint],
) -> bool {
    for constraint in constraints {
        let actual_count = count_bond_type_for_atom(mol, atom_idx, constraint.kind);
        if let Some(required) = constraint.count_required {
            if actual_count != required {
                return false;
            }
        } else if actual_count == 0 {
            return false;
        }
    }
    true
}

/// Count how many bonds of a given type an atom has (in O(degree) via `incident_bonds`).
///
/// For `sb` and `db`, aromatic rings are treated in Kekule form (matching AmberTools'
/// alternating aromatic-single / aromatic-double bonds): an atom with `n_ar >= 2`
/// aromatic bonds contributes `n_ar - 1` `sb` bonds and `1` `db` bond.
fn count_bond_type_for_atom(mol: &AcMolecule, atom_idx: usize, kind: BondTypeKind) -> usize {
    let incident = &mol.atoms[atom_idx].incident_bonds;
    if matches!(kind, BondTypeKind::Sb | BondTypeKind::Db) {
        let mut non_ar = 0usize;
        let mut n_ar = 0usize;
        for &bi in incident {
            let order = mol.bonds[bi].order;
            if order == BondOrder::Aromatic {
                n_ar += 1;
            } else if kind.matches(order) {
                non_ar += 1;
            }
        }
        let ar_contrib = if n_ar >= 2 {
            if kind == BondTypeKind::Sb {
                n_ar - 1
            } else {
                1
            }
        } else {
            n_ar
        };
        return non_ar + ar_contrib;
    }

    incident
        .iter()
        .filter(|&&bi| kind.matches(mol.bonds[bi].order))
        .count()
}

/// Count electron-withdrawing atoms bonded to the parent of a hydrogen atom.
/// EW atoms: N, O, F, S, Cl, Br, I
fn count_ew_groups_on_parent(mol: &AcMolecule, h_idx: usize) -> usize {
    let h_atom = &mol.atoms[h_idx];
    if h_atom.neighbors.is_empty() {
        return 0;
    }
    let parent_idx = h_atom.neighbors[0];
    let parent = &mol.atoms[parent_idx];

    parent
        .neighbors
        .iter()
        .filter(|&&n| {
            let an = mol.atoms[n].atomic_number;
            // Electron-withdrawing: N(7), O(8), F(9), S(16), Cl(17), Br(35), I(53)
            matches!(an, 7 | 8 | 9 | 16 | 17 | 35 | 53)
        })
        .count()
}

/// Check neighbor constraints from GAFF2 DEF rules.
///
/// Constraint format: `(spec1,spec2,...)` where each spec is like:
/// - `N` = neighbor is nitrogen (any degree)
/// - `C4` = neighbor is carbon with degree 4 (sp3)
/// - `C3` = neighbor is carbon with degree 3 (sp2)
/// - `O1` = neighbor is oxygen with degree 1
/// - `XX` = any element
/// - `XX[AR1]` = any element with aromatic type AR1
/// - `C(N4)` = neighbor C that itself has an N4 neighbor (recursive)
///
/// Multiple comma-separated specs each require one matching neighbor.
fn check_neighbor_constraints(
    mol: &AcMolecule,
    atom_idx: usize,
    constraints: &[Vec<NeighborSpec>],
    rule_set: RuleSet,
) -> bool {
    let neighbors = &mol.atoms[atom_idx].neighbors;

    for specs in constraints {
        let mut used_bits: u64 = 0;
        let mut used_overflow: Vec<bool> = if neighbors.len() > 64 {
            vec![false; neighbors.len()]
        } else {
            Vec::new()
        };

        for spec in specs {
            let mut found = false;
            for (ni, &neighbor_idx) in neighbors.iter().enumerate() {
                let already_used = if used_overflow.is_empty() {
                    used_bits & (1u64 << ni) != 0
                } else {
                    used_overflow[ni]
                };
                if already_used {
                    continue;
                }
                if neighbor_matches_spec(mol, atom_idx, neighbor_idx, spec, rule_set) {
                    if used_overflow.is_empty() {
                        used_bits |= 1u64 << ni;
                    } else {
                        used_overflow[ni] = true;
                    }
                    found = true;
                    break;
                }
            }
            if !found {
                return false;
            }
        }
    }

    true
}

/// Pre-parsed neighbor specification.
#[derive(Debug, Clone)]
struct NeighborSpec {
    /// Element or wildcard pattern (XX, XA, XB, XC, XD, or specific atomic number).
    element: ElementPattern,
    /// Required degree (0 = any).
    degree: u8,
    /// Required aromatic types (empty = any).
    aromatic_types: Vec<AromaticType>,
    /// Sub-constraint: the neighbor must itself have a neighbor matching this.
    sub_constraint: Option<Box<NeighborSpec>>,
    /// Whether this neighbor must be in a ring.
    must_be_in_ring: bool,
    /// Required ring size (0 = any ring).
    ring_size: u8,
    /// Bond type constraint with predecessor (the bond between from_atom and this neighbor).
    /// e.g., "db'" means bond to predecessor must be double; "sb'" means single.
    pred_bond_type: Option<BondTypeKind>,
    /// Whether the pred bond constraint is negated ('' suffix).
    pred_bond_negated: bool,
    /// General bond inventory constraints on this neighbor (without ' suffix).
    bond_inventory: Vec<BondTypeKind>,
}

/// Parse a full neighbor spec like "C4", "N", "XX[AR1]", "C3[RG]", "N3[db']", "C(N4)".
fn parse_neighbor_spec_full(spec: &str) -> NeighborSpec {
    let mut element_str = String::new();
    let mut degree_str = String::new();
    let mut aromatic_types = Vec::new();
    let mut sub_constraint = None;
    let mut must_be_in_ring = false;
    let mut ring_size: u8 = 0;
    let mut pred_bond_type = None;
    let mut pred_bond_negated = false;
    let mut bond_inventory = Vec::new();
    let mut i = 0;
    let chars: Vec<char> = spec.chars().collect();

    // Parse element name (uppercase letter possibly followed by lowercase)
    while i < chars.len() && chars[i] != '[' && chars[i] != '(' && !chars[i].is_ascii_digit() {
        element_str.push(chars[i]);
        i += 1;
    }

    // Parse optional degree digit
    while i < chars.len() && chars[i].is_ascii_digit() {
        degree_str.push(chars[i]);
        i += 1;
    }

    let degree = degree_str.parse::<u8>().unwrap_or(0);

    // Parse optional [aromatic/ring/bond] constraint
    if i < chars.len() && chars[i] == '[' {
        let bracket_start = i + 1;
        let mut bracket_end = bracket_start;
        while bracket_end < chars.len() && chars[bracket_end] != ']' {
            bracket_end += 1;
        }
        let bracket_content: String = chars[bracket_start..bracket_end].iter().collect();

        for token in bracket_content.split(',') {
            let token = token.trim();
            if token.starts_with("AR") {
                match token {
                    "AR1" => aromatic_types.push(AromaticType::Ar1),
                    "AR2" => aromatic_types.push(AromaticType::Ar2),
                    "AR3" => aromatic_types.push(AromaticType::Ar3),
                    "AR4" => aromatic_types.push(AromaticType::Ar4),
                    "AR5" => aromatic_types.push(AromaticType::Ar5),
                    "AR1.AR2" | "AR1.AR2.AR3" => {
                        aromatic_types.push(AromaticType::Ar1);
                        aromatic_types.push(AromaticType::Ar2);
                        if token.contains("AR3") {
                            aromatic_types.push(AromaticType::Ar3);
                        }
                    }
                    _ => {}
                }
            } else if token == "RG" {
                must_be_in_ring = true;
            } else if token.starts_with("RG") {
                must_be_in_ring = true;
                ring_size = token[2..].parse().unwrap_or(0);
            } else if token.ends_with("''") {
                // Negated predecessor bond constraint: e.g., "db''"
                let bt = token.trim_end_matches("''");
                pred_bond_type = Some(BondTypeKind::parse(bt));
                pred_bond_negated = true;
            } else if token.ends_with('\'') {
                // Predecessor bond constraint: e.g., "db'", "sb'", "SB'"
                let bt = token.trim_end_matches('\'');
                pred_bond_type = Some(BondTypeKind::parse(bt));
                pred_bond_negated = false;
            } else {
                // General bond inventory constraint: e.g., "db", "sb"
                bond_inventory.push(BondTypeKind::parse(token));
            }
        }

        i = bracket_end + 1;
    }

    // Skip optional <a1> tag annotations (used for cross-ring constraints we don't support)
    if i < chars.len() && chars[i] == '<' {
        while i < chars.len() && chars[i] != '>' {
            i += 1;
        }
        if i < chars.len() {
            i += 1; // skip '>'
        }
    }

    // Parse optional (sub-constraint)
    if i < chars.len() && chars[i] == '(' {
        let paren_start = i + 1;
        // Find matching closing paren, handling nesting
        let mut depth = 1;
        let mut paren_end = paren_start;
        while paren_end < chars.len() && depth > 0 {
            if chars[paren_end] == '(' {
                depth += 1;
            }
            if chars[paren_end] == ')' {
                depth -= 1;
            }
            if depth > 0 {
                paren_end += 1;
            }
        }
        let sub_spec: String = chars[paren_start..paren_end].iter().collect();
        if !sub_spec.is_empty() {
            sub_constraint = Some(Box::new(parse_neighbor_spec_full(&sub_spec)));
        }
    }

    NeighborSpec {
        element: ElementPattern::parse(&element_str),
        degree,
        aromatic_types,
        sub_constraint,
        must_be_in_ring,
        ring_size,
        pred_bond_type,
        pred_bond_negated,
        bond_inventory,
    }
}

/// Check if a neighbor atom matches a parsed spec.
///
/// `from_idx` is the atom that this neighbor is bonded to (the predecessor).
/// This is needed for bond-with-predecessor constraints like `[db']`.
fn neighbor_matches_spec(
    mol: &AcMolecule,
    from_idx: usize,
    neighbor_idx: usize,
    spec: &NeighborSpec,
    rule_set: RuleSet,
) -> bool {
    let neighbor = &mol.atoms[neighbor_idx];

    // Check element
    if !element_matches(neighbor, spec.element, rule_set) {
        return false;
    }

    // Check degree
    if spec.degree > 0 && neighbor.degree as u8 != spec.degree {
        return false;
    }

    // Check aromatic type
    if !spec.aromatic_types.is_empty() && !spec.aromatic_types.contains(&neighbor.aromatic_type) {
        return false;
    }

    // Check ring membership
    if spec.must_be_in_ring {
        if neighbor.ring_sizes.is_empty() {
            return false;
        }
        if spec.ring_size != 0 && !neighbor.ring_sizes.contains(&(spec.ring_size as usize)) {
            return false;
        }
    }

    // Check bond-with-predecessor constraint
    if let Some(bt) = spec.pred_bond_type {
        if let Some(bond) = mol.get_bond(from_idx, neighbor_idx) {
            let matches = bt.matches(bond.order);
            if spec.pred_bond_negated {
                if matches {
                    return false; // Must NOT have this bond type
                }
            } else if !matches {
                return false; // Must have this bond type
            }
        } else {
            return false; // No bond found
        }
    }

    // Check general bond inventory constraints on the neighbor
    for &bt in &spec.bond_inventory {
        let count = count_bond_type_for_atom(mol, neighbor_idx, bt);
        if count == 0 {
            return false;
        }
    }

    // Check sub-constraint (recursive neighbor matching)
    if let Some(ref sub) = spec.sub_constraint {
        let has_matching_sub = neighbor
            .neighbors
            .iter()
            .any(|&sub_idx| neighbor_matches_spec(mol, neighbor_idx, sub_idx, sub, rule_set));
        if !has_matching_sub {
            return false;
        }
    }

    true
}

/// Check if an atom matches a pre-parsed element pattern.
#[inline]
fn element_matches(
    atom: &crate::molecule::AcAtom,
    pattern: ElementPattern,
    rule_set: RuleSet,
) -> bool {
    match pattern {
        ElementPattern::Any => true,
        ElementPattern::Xa => atom.atomic_number == 8 || atom.atomic_number == 16, // O, S
        ElementPattern::Xb => match rule_set {
            RuleSet::Bcc => {
                // ATOMTYPE_BCC.DEF: WILDATOM XB C3 N2 N3 O2 S2 P2
                matches!(
                    (atom.atomic_number, atom.degree),
                    (6, 3) | (7, 2) | (7, 3) | (8, 2) | (16, 2) | (15, 2)
                )
            }
            RuleSet::Gaff2 => atom.atomic_number == 7 || atom.atomic_number == 15, // N, P
        },
        ElementPattern::Xc => matches!(atom.atomic_number, 9 | 17 | 35 | 53), // halogens
        ElementPattern::Xd => atom.atomic_number == 16 || atom.atomic_number == 15, // S, P
        ElementPattern::Element(z) => atom.atomic_number == z,
        ElementPattern::Never => false,
    }
}

/// Assign GAFF2 atom types to all atoms in the molecule.
pub fn assign_gaff2_types(mol: &mut AcMolecule) -> Result<(), String> {
    let table = gaff2_rule_table();

    for i in 0..mol.atoms.len() {
        let rules = table.rules_for(mol.atoms[i].atomic_number);
        let mut assigned = false;

        for rule in rules {
            if matches_rule(mol, i, rule, RuleSet::Gaff2) {
                mol.atoms[i].gaff2_type = rule.type_name.clone();
                assigned = true;
                break;
            }
        }

        if !assigned {
            // Default type based on element
            let default_type = match mol.atoms[i].atomic_number {
                1 => "ha",
                6 => "c3",
                7 => "n",
                8 => "o",
                9 => "f",
                15 => "p5",
                16 => "s",
                17 => "cl",
                35 => "br",
                53 => "i",
                _ => "du",
            };
            mol.atoms[i].gaff2_type = default_type.to_string();
        }
    }

    // Post-process conjugated ring atom types: alternate cc/cd and nc/nd across double bonds
    // (AmberTools GAFF2 convention: cc=cd / cc=nd for double bonds, cc-cc / cd-cd for single bonds).
    assign_conjugated_alternation(mol);

    Ok(())
}

/// Alternate `cc`/`cd` and `nc`/`nd` types across conjugated double bonds.
fn assign_conjugated_alternation(mol: &mut AcMolecule) {
    let n = mol.atoms.len();
    let is_conj = |ty: &str| matches!(ty, "cc" | "nc");
    let mut visited = vec![false; n];
    let mut parity = vec![false; n]; // false => cc/nc, true => cd/nd

    for start in 0..n {
        if visited[start] || !is_conj(&mol.atoms[start].gaff2_type) {
            continue;
        }
        visited[start] = true;
        parity[start] = false;
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(start);

        while let Some(u) = queue.pop_front() {
            for &v in &mol.atoms[u].neighbors {
                if visited[v] || !is_conj(&mol.atoms[v].gaff2_type) {
                    continue;
                }
                if let Some(bond) = mol.get_bond(u, v) {
                    let is_double = bond.order == BondOrder::Double || bond.original_type == 2;
                    parity[v] = if is_double { !parity[u] } else { parity[u] };
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
    }

    for i in 0..n {
        if parity[i] {
            match mol.atoms[i].gaff2_type.as_str() {
                "cc" => mol.atoms[i].gaff2_type = "cd".to_string(),
                "nc" => mol.atoms[i].gaff2_type = "nd".to_string(),
                _ => {}
            }
        }
    }
}

/// Assign BCC atom type indices for AM1-BCC correction lookup.
pub fn assign_bcc_types(mol: &mut AcMolecule) -> Result<(), String> {
    let table = bcc_rule_table();

    for i in 0..mol.atoms.len() {
        let rules = table.rules_for(mol.atoms[i].atomic_number);
        let mut assigned = false;

        for rule in rules {
            if matches_rule(mol, i, rule, RuleSet::Bcc) {
                mol.atoms[i].bcc_type = rule.type_id;
                assigned = true;
                break;
            }
        }

        if !assigned {
            // Default BCC type based on element
            mol.atoms[i].bcc_type = match mol.atoms[i].atomic_number {
                1 => 11,
                6 => 11,
                7 => 21,
                8 => 31,
                9 => 41,
                16 => 51,
                17 => 61,
                35 => 71,
                53 => 81,
                15 => 91,
                _ => 0,
            };
        }
    }

    Ok(())
}
