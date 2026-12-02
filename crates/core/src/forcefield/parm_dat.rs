//! Parser for AMBER force field parameter `.dat` files.
//!
//! This module reads AMBER parm parameter files such as `parm19.dat` and
//! `gaff2.dat`. These files use a fixed-width, section-based format with
//! blank lines as section delimiters.
//!
//! # Sections (in order)
//!
//! 1. **Title** -- single comment/title line
//! 2. **MASS** -- atom type definitions (until blank line)
//! 3. **Hydrophilic atom types** -- one or two lines, then blank line
//! 4. **BOND** -- bond stretching parameters (until blank line)
//! 5. **ANGLE** -- angle bending parameters (until blank line)
//! 6. **DIHEDRAL** -- proper torsion parameters (until blank line)
//! 7. **IMPROPER** -- improper torsion parameters (until blank line)
//! 8. **H-bond 10-12** -- (skipped) until blank line
//! 9. **Nonbond equivalences** -- groups of atom types sharing vdW params
//! 10. **MOD4/NONBON** -- Lennard-Jones parameters (until `END`)

use super::parameters::{
    AngleParam, AtomType, BondParam, DihedralParam, DihedralTerm, ImproperParam, LjParam, NbEquiv,
    ParameterSet,
};

use crate::forcefield::atom_types::element_from_type;
use crate::forcefield::fields::{
    parse_four_types, parse_scaling_factors, parse_three_types, parse_two_types,
};

/// Parse the complete contents of an AMBER parm `.dat` file into a
/// [`ParameterSet`] structure.
///
/// The input should be the full text content of a file such as `parm19.dat`
/// or `gaff2.dat`. All sections are parsed sequentially; blank lines act as
/// section delimiters.
///
/// # Errors
///
/// Returns `Err(String)` if a required section is missing, a line cannot be
/// parsed, or the file structure does not match the expected format.
pub fn parse_parm_dat(content: &str) -> Result<ParameterSet, String> {
    let mut params = ParameterSet::new();
    let lines: Vec<&str> = content.lines().collect();

    if lines.is_empty() {
        return Err("Empty parm .dat file".to_string());
    }

    // Index tracks our position through the file.
    let mut idx = 0;

    // --- Section 1: Title line ---
    // Skip the title line.
    idx += 1;

    // --- Section 2: MASS (atom types) ---
    idx = parse_mass_section(&lines, idx, &mut params)?;

    // --- Section 3: Hydrophilic atom types ---
    // One or two lines of space-separated atom type names (no `-` separators).
    // The bond section starts immediately after (no blank line between them).
    // We skip lines until we see a line containing `-` (bond format).
    idx = skip_hydrophilic_lines(&lines, idx);

    // --- Section 4: BOND parameters ---
    idx = parse_bond_section(&lines, idx, &mut params)?;

    // --- Section 5: ANGLE parameters ---
    idx = parse_angle_section(&lines, idx, &mut params)?;

    // --- Section 6: DIHEDRAL parameters ---
    idx = parse_dihedral_section(&lines, idx, &mut params)?;

    // --- Section 7: IMPROPER parameters ---
    idx = parse_improper_section(&lines, idx, &mut params)?;

    // --- Section 8: H-bond 10-12 (skip) ---
    // This section may or may not be present. If the next non-blank content
    // looks like an H-bond header or numeric pairs, skip it. Otherwise we
    // are already past it.
    idx = skip_hbond_section(&lines, idx);

    // --- Section 9: Nonbond equivalences ---
    idx = parse_nb_equiv_section(&lines, idx, &mut params);

    // --- Section 10: MOD4/NONBON (LJ parameters) ---
    parse_lj_section(&lines, idx, &mut params)?;

    Ok(params)
}

// ---------------------------------------------------------------------------
// Section parsers
// ---------------------------------------------------------------------------

/// Parse the MASS section (atom type definitions).
///
/// Each line has the format:
///   `atom_type(2 chars)  mass(float)  polarizability(float, optional)  comment`
///
/// Returns the index of the first line after the terminating blank line.
fn parse_mass_section(
    lines: &[&str],
    start: usize,
    params: &mut ParameterSet,
) -> Result<usize, String> {
    let mut idx = start;
    while idx < lines.len() {
        let line = lines[idx];
        if is_blank(line) {
            return Ok(idx + 1);
        }

        // Atom type occupies the first 2 characters; may be followed by spaces.
        let atom_type = line.get(..2).unwrap_or("").trim();
        if atom_type.is_empty() {
            idx += 1;
            continue;
        }

        let rest = line.get(2..).unwrap_or("").trim();

        // Split off the comment (anything after ! or after the numeric columns).
        // The numeric portion: mass, then optional polarizability.
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        if tokens.is_empty() {
            idx += 1;
            continue;
        }

        let mass: f64 = tokens[0]
            .parse()
            .map_err(|e| format!("Bad mass on line {}: {}", idx + 1, e))?;

        // Polarizability is optional -- if the second token parses as a float
        // and is not a comment, treat it as polarizability.
        let polarizability = if tokens.len() > 1 {
            tokens[1].parse::<f64>().unwrap_or(0.0)
        } else {
            0.0
        };

        let element = element_from_type(atom_type).unwrap_or("").to_string();

        params.insert_atom_type(AtomType {
            name: atom_type.to_string(),
            element,
            mass,
            polarizability,
            hybridization: String::new(),
        });

        idx += 1;
    }

    Err("Unexpected end of file in MASS section".to_string())
}

/// Parse the BOND section.
///
/// Line format: `type1-type2  force_constant  eq_length  comment`
/// Each atom type field is 2 chars wide, separated by `-`.
fn parse_bond_section(
    lines: &[&str],
    start: usize,
    params: &mut ParameterSet,
) -> Result<usize, String> {
    let mut idx = start;
    while idx < lines.len() {
        let line = lines[idx];
        if is_blank(line) {
            return Ok(idx + 1);
        }

        let (t1, t2) = parse_two_types(line)
            .ok_or_else(|| format!("Bad bond type spec on line {}: {}", idx + 1, line))?;

        let rest = line.get(5..).unwrap_or("").trim();
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        if tokens.len() < 2 {
            return Err(format!(
                "Insufficient bond parameters on line {}: {}",
                idx + 1,
                line
            ));
        }

        let force_constant: f64 = tokens[0]
            .parse()
            .map_err(|e| format!("Bad bond force constant on line {}: {}", idx + 1, e))?;
        let eq_length: f64 = tokens[1]
            .parse()
            .map_err(|e| format!("Bad bond eq_length on line {}: {}", idx + 1, e))?;

        params.insert_bond(BondParam {
            type1: t1,
            type2: t2,
            force_constant,
            eq_length,
        });

        idx += 1;
    }

    Err("Unexpected end of file in BOND section".to_string())
}

/// Parse the ANGLE section.
///
/// Line format: `type1-type2-type3  force_constant  eq_angle(degrees)  comment`
fn parse_angle_section(
    lines: &[&str],
    start: usize,
    params: &mut ParameterSet,
) -> Result<usize, String> {
    let mut idx = start;
    while idx < lines.len() {
        let line = lines[idx];
        if is_blank(line) {
            return Ok(idx + 1);
        }

        let (t1, t2, t3) = parse_three_types(line)
            .ok_or_else(|| format!("Bad angle type spec on line {}: {}", idx + 1, line))?;

        let rest = line.get(8..).unwrap_or("").trim();
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        if tokens.len() < 2 {
            return Err(format!(
                "Insufficient angle parameters on line {}: {}",
                idx + 1,
                line
            ));
        }

        let force_constant: f64 = tokens[0]
            .parse()
            .map_err(|e| format!("Bad angle force constant on line {}: {}", idx + 1, e))?;
        let eq_angle: f64 = tokens[1]
            .parse()
            .map_err(|e| format!("Bad angle eq_angle on line {}: {}", idx + 1, e))?;

        params.insert_angle(AngleParam {
            type1: t1,
            type2: t2,
            type3: t3,
            force_constant,
            eq_angle,
        });

        idx += 1;
    }

    Err("Unexpected end of file in ANGLE section".to_string())
}

/// Parse the DIHEDRAL section.
///
/// Line format:
///   `type1-type2-type3-type4  IDIVF  PK(barrier/2)  PHASE(degrees)  PN(periodicity)`
///
/// When the periodicity (PN) is negative, more Fourier terms follow for the
/// same dihedral on subsequent lines. All terms are collected into a single
/// [`DihedralParam`] entry.
fn parse_dihedral_section(
    lines: &[&str],
    start: usize,
    params: &mut ParameterSet,
) -> Result<usize, String> {
    let mut idx = start;
    while idx < lines.len() {
        let line = lines[idx];
        if is_blank(line) {
            return Ok(idx + 1);
        }

        let (t1, t2, t3, t4) = parse_four_types(line)
            .ok_or_else(|| format!("Bad dihedral type spec on line {}: {}", idx + 1, line))?;

        let rest = line.get(11..).unwrap_or("").trim();
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        if tokens.len() < 4 {
            return Err(format!(
                "Insufficient dihedral parameters on line {}: {}",
                idx + 1,
                line
            ));
        }

        let divider: f64 = tokens[0]
            .parse()
            .map_err(|e| format!("Bad dihedral IDIVF on line {}: {}", idx + 1, e))?;
        let pk: f64 = tokens[1]
            .parse()
            .map_err(|e| format!("Bad dihedral PK on line {}: {}", idx + 1, e))?;
        let phase: f64 = tokens[2]
            .parse()
            .map_err(|e| format!("Bad dihedral PHASE on line {}: {}", idx + 1, e))?;
        let pn: f64 = tokens[3]
            .trim_end_matches('.')
            .parse()
            .map_err(|e| format!("Bad dihedral PN on line {}: {}", idx + 1, e))?;

        let (scee, scnb) = parse_scaling_factors(&tokens[4..], params.scee, params.scnb);

        let mut terms = vec![DihedralTerm {
            force_constant: pk,
            periodicity: pn.abs(),
            phase,
            scee,
            scnb,
        }];

        idx += 1;

        // If PN was negative, gather continuation lines.
        if pn < 0.0 {
            while idx < lines.len() {
                let cline = lines[idx];
                if is_blank(cline) {
                    break;
                }

                // Continuation lines repeat the type specification.
                let c_rest = cline.get(11..).unwrap_or("").trim();
                let c_tokens: Vec<&str> = c_rest.split_whitespace().collect();
                if c_tokens.len() < 4 {
                    break;
                }

                let c_pk: f64 = match c_tokens[1].parse() {
                    Ok(v) => v,
                    Err(_) => break,
                };
                let c_phase: f64 = match c_tokens[2].parse() {
                    Ok(v) => v,
                    Err(_) => break,
                };
                let c_pn: f64 = match c_tokens[3].trim_end_matches('.').parse() {
                    Ok(v) => v,
                    Err(_) => break,
                };

                let (c_scee, c_scnb) =
                    parse_scaling_factors(&c_tokens[4..], params.scee, params.scnb);

                terms.push(DihedralTerm {
                    force_constant: c_pk,
                    periodicity: c_pn.abs(),
                    phase: c_phase,
                    scee: c_scee,
                    scnb: c_scnb,
                });

                idx += 1;

                // Positive PN means this is the last term for this dihedral.
                if c_pn > 0.0 {
                    break;
                }
            }
        }

        params.insert_dihedral(DihedralParam {
            type1: t1,
            type2: t2,
            type3: t3,
            type4: t4,
            divider,
            terms,
        });
    }

    Err("Unexpected end of file in DIHEDRAL section".to_string())
}

/// Parse the IMPROPER dihedral section.
///
/// Line format:
///   `type1-type2-type3-type4  PK  PHASE(degrees)  PN(periodicity)`
///
/// In AMBER convention, `type3` is always the central (sp2) atom.
fn parse_improper_section(
    lines: &[&str],
    start: usize,
    params: &mut ParameterSet,
) -> Result<usize, String> {
    let mut idx = start;
    while idx < lines.len() {
        let line = lines[idx];
        if is_blank(line) {
            return Ok(idx + 1);
        }

        let (t1, t2, t3, t4) = parse_four_types(line)
            .ok_or_else(|| format!("Bad improper type spec on line {}: {}", idx + 1, line))?;

        let rest = line.get(11..).unwrap_or("").trim();
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        if tokens.len() < 3 {
            return Err(format!(
                "Insufficient improper parameters on line {}: {}",
                idx + 1,
                line
            ));
        }

        let force_constant: f64 = tokens[0]
            .parse()
            .map_err(|e| format!("Bad improper PK on line {}: {}", idx + 1, e))?;
        let phase: f64 = tokens[1]
            .parse()
            .map_err(|e| format!("Bad improper PHASE on line {}: {}", idx + 1, e))?;
        let periodicity: f64 = tokens[2]
            .trim_end_matches('.')
            .parse()
            .map_err(|e| format!("Bad improper PN on line {}: {}", idx + 1, e))?;

        let (scee, scnb) = parse_scaling_factors(&tokens[3..], params.scee, params.scnb);

        params.insert_improper(ImproperParam {
            type1: t1,
            type2: t2,
            type3: t3,
            type4: t4,
            force_constant,
            periodicity,
            phase,
            scee,
            scnb,
        });

        idx += 1;
    }

    Err("Unexpected end of file in IMPROPER section".to_string())
}

/// Skip the H-bond 10-12 section, if present.
///
/// This section is identified by a header line followed by numeric pairs,
/// or it may simply be absent. We detect it by checking whether the next
/// non-blank content resembles LJ-type entries or alphabetic atom-type
/// equivalences. If neither the `MOD4` header nor atom-type equivalence
/// lines appear, we assume we are in the H-bond section and skip to the
/// next blank line.
fn skip_hbond_section(lines: &[&str], start: usize) -> usize {
    let mut idx = start;

    // First, consume any leading blank lines.
    while idx < lines.len() && is_blank(lines[idx]) {
        idx += 1;
    }

    if idx >= lines.len() {
        return idx;
    }

    // Peek at the first non-blank line. If it starts with `MOD4` or looks
    // like an atom-type equivalence line (starts with letter and contains
    // only short whitespace-separated alphabetic tokens), there is no
    // H-bond section.
    let peek = lines[idx].trim();
    if peek.starts_with("MOD4") || looks_like_equiv_line(peek) {
        return idx;
    }

    // Otherwise skip to the next blank line (H-bond section content).
    while idx < lines.len() && !is_blank(lines[idx]) {
        idx += 1;
    }
    // Advance past the blank line.
    if idx < lines.len() {
        idx += 1;
    }
    idx
}

/// Parse the nonbond equivalence section.
///
/// Each line contains a list of atom types that share the same vdW
/// parameters. The section ends at a blank line or when the `MOD4` header
/// is reached.
fn parse_nb_equiv_section(lines: &[&str], start: usize, params: &mut ParameterSet) -> usize {
    let mut idx = start;
    while idx < lines.len() {
        let line = lines[idx];
        if is_blank(line) {
            idx += 1;
            // Possibly more blank lines before MOD4.
            continue;
        }
        let trimmed = line.trim();
        if trimmed.starts_with("MOD4") {
            break;
        }
        // This should be a line of space-separated atom type names.
        let types: Vec<String> = trimmed.split_whitespace().map(String::from).collect();
        if types.len() > 1 {
            params.push_nb_equivalence(NbEquiv { types });
        }
        idx += 1;
    }
    idx
}

/// Parse the MOD4/NONBON (Lennard-Jones) section.
///
/// Starts with a `MOD4      RE` header line. Each subsequent data line has
/// the format:
///   `  atom_type  Rmin/2(A)  epsilon(kcal/mol)  comment`
///
/// The section ends at the `END` keyword.
fn parse_lj_section(
    lines: &[&str],
    start: usize,
    params: &mut ParameterSet,
) -> Result<usize, String> {
    let mut idx = start;

    // Find the MOD4 header.
    while idx < lines.len() {
        if lines[idx].trim().starts_with("MOD4") {
            idx += 1;
            break;
        }
        idx += 1;
    }

    while idx < lines.len() {
        let line = lines[idx];
        let trimmed = line.trim();

        if trimmed == "END" || trimmed.is_empty() {
            return Ok(idx + 1);
        }

        // Strip inline comments starting with `!`.
        let data = if let Some(pos) = trimmed.find('!') {
            trimmed[..pos].trim()
        } else {
            trimmed
        };

        let tokens: Vec<&str> = data.split_whitespace().collect();
        if tokens.len() < 3 {
            idx += 1;
            continue;
        }

        let atom_type = tokens[0];
        let radius: f64 = tokens[1]
            .parse()
            .map_err(|e| format!("Bad LJ radius on line {}: {}", idx + 1, e))?;
        let well_depth: f64 = tokens[2]
            .parse()
            .map_err(|e| format!("Bad LJ well_depth on line {}: {}", idx + 1, e))?;

        params.insert_lj(LjParam {
            atom_type: atom_type.to_string(),
            radius,
            well_depth,
        });

        idx += 1;
    }

    // If we reach the end without seeing END, still return what we have.
    // Some truncated files may not have a trailing END.
    Ok(idx)
}

// ---------------------------------------------------------------------------
// Atom type field parsers
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

/// Returns `true` if a line is blank (empty or contains only whitespace).
fn is_blank(line: &str) -> bool {
    line.trim().is_empty()
}

/// Skip the hydrophilic atom type lines that appear between the MASS and
/// BOND sections.
///
/// These lines contain space-separated atom type names (e.g.,
/// `"C   H   HO  N   NA  ..."`). The bond section starts on the first line
/// that contains a `-` character within the first 5 characters (the atom
/// type separator in bond format `XX-YY`).
fn skip_hydrophilic_lines(lines: &[&str], start: usize) -> usize {
    let mut idx = start;
    while idx < lines.len() {
        let line = lines[idx];
        // A bond line has the format "XX-YY ..." with `-` at position 2.
        if line.len() >= 5 && line.as_bytes().get(2) == Some(&b'-') {
            return idx;
        }
        idx += 1;
    }
    idx
}

/// Heuristic: does a line look like an NB equivalence line?
///
/// Equivalence lines consist of short, all-alphabetic (or `*`-containing)
/// atom type tokens with no `-` separators and no numeric values.
fn looks_like_equiv_line(line: &str) -> bool {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.is_empty() {
        return false;
    }
    // Must have multiple tokens (atom types grouped together).
    if tokens.len() < 2 {
        return false;
    }
    // Every token should be a short atom type name (letters, digits, `*`, `+`)
    // with no `-` separators and must start with a letter.
    tokens.iter().all(|t| {
        t.len() <= 3
            && !t.contains('-')
            && t.starts_with(|c: char| c.is_ascii_alphabetic())
            && t.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '*' || c == '+')
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forcefield::data;

    #[test]
    fn dihedral_and_improper_parse_per_term_scee_scnb_or_default() {
        let content = "\
test parm
cD 12.01
cA 12.01

cD cA
cD-cD  300.0  1.52

cD-cD-cD   60.0  109.5

cD-cD-cD-cD    1    0.100    0.000  -5.0    SCEE=1.2 SCNB=6.0  comment
cD-cD-cD-cD    1    0.300    0.000   3.0    SCEE=1.5 SCNB=6.0  comment
cA-cA-cA-cA    1    0.200    0.000   2.0    no scaling tags here

cD-cD-cD-cA         1.10   180.00   2.00    SCEE=1.0 SCNB=3.0
cA-cA-cA-cD         1.10   180.00   2.00

MOD4      RE
  cD  1.9080  0.1094
  cA  1.9080  0.1094
END
";
        let ps = parse_parm_dat(content).unwrap();

        let scaled = ps.dihedral("cD", "cD", "cD", "cD").unwrap();
        assert_eq!(scaled.terms.len(), 2);
        assert_eq!((scaled.terms[0].scee, scaled.terms[0].scnb), (1.2, 6.0));
        assert_eq!((scaled.terms[1].scee, scaled.terms[1].scnb), (1.5, 6.0));

        let unscaled = ps.dihedral("cA", "cA", "cA", "cA").unwrap();
        assert_eq!(unscaled.terms.len(), 1);
        assert_eq!((unscaled.terms[0].scee, unscaled.terms[0].scnb), (1.2, 2.0));

        let imp_scaled = ps.improper("cD", "cD", "cD", "cA").unwrap();
        assert_eq!((imp_scaled.scee, imp_scaled.scnb), (1.0, 3.0));

        let imp_default = ps.improper("cA", "cA", "cA", "cD").unwrap();
        assert_eq!((imp_default.scee, imp_default.scnb), (1.2, 2.0));
    }

    #[test]
    fn lipid21_dat_carries_custom_scnb_on_cd_torsion() {
        let ps = parse_parm_dat(data::LIPID21_DAT).unwrap();
        let cd = ps.dihedral("cD", "cD", "cD", "cD").unwrap();
        assert_eq!(cd.terms.len(), 5);
        for term in &cd.terms {
            assert_eq!((term.scee, term.scnb), (1.2, 6.0));
        }
        let ca = ps.dihedral("cA", "cA", "cA", "cA").unwrap();
        for term in &ca.terms {
            assert_eq!((term.scee, term.scnb), (1.2, 2.0));
        }
    }
}
