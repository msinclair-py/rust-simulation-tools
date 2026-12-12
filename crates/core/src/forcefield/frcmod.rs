//! Parser for AMBER force field modification (frcmod) files.
//!
//! The frcmod format contains sections that override or add to a base AMBER
//! parameter set. Unlike the full parm `.dat` format, frcmod files use explicit
//! section headers (`MASS`, `BOND`, `ANGL`, `DIHE`, `IMPR`, `NONBON`, `CMAP`) and omit
//! sections that are not modified (e.g., hydrophilic atoms, H-bond 10-12, and
//! non-bonded equivalences).
//!
//! Typical frcmod files include `frcmod.ff19SB` (amino acid backbone parameters),
//! `frcmod.opc` (OPC water model), and `frcmod.ionslm_126_opc` (ion parameters).

use super::fields::{
    parse_four_types_with_rest, parse_scaling_factors, parse_three_types_with_rest,
    parse_two_types_with_rest,
};
use super::parameters::{
    AngleParam, AtomType, BondParam, CmapGrid, DihedralParam, DihedralTerm, ImproperParam,
    LjPairOverride, LjParam, ParameterSet,
};

/// Sections recognized in an frcmod file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    Title,
    Mass,
    Bond,
    Angle,
    Dihedral,
    Improper,
    Nonbon,
    LjEdit,
    Cmap,
}

/// Attempt to classify a line as a section header.
///
/// Returns `Some(section)` if the trimmed line matches a known header keyword,
/// or `None` if it is not a section header.
fn classify_header(line: &str) -> Option<Section> {
    let trimmed = line.trim();
    match trimmed {
        "MASS" => Some(Section::Mass),
        "BOND" => Some(Section::Bond),
        s if s == "ANGL" || s == "ANGLE" => Some(Section::Angle),
        s if s == "DIHE" || s == "DIHEDRAL" => Some(Section::Dihedral),
        s if s == "IMPR" || s == "IMPROPER" => Some(Section::Improper),
        s if s == "NONBON" || s == "NONB" || s == "NONBOND" => Some(Section::Nonbon),
        "LJEDIT" => Some(Section::LjEdit),
        "CMAP" => Some(Section::Cmap),
        _ => None,
    }
}

/// Parse an AMBER frcmod file and return the contained force field parameters.
///
/// The returned [`ParameterSet`] is intended to be overlaid onto a base
/// parameter set via [`ParameterSet::overlay`].
///
/// # Errors
///
/// Returns `Err(String)` when a line within a recognized section cannot be
/// parsed (malformed numeric fields, missing required columns, etc.).
pub fn parse_frcmod(content: &str) -> Result<ParameterSet, String> {
    let mut params = ParameterSet::new();
    let lines: Vec<&str> = content.lines().collect();

    if lines.is_empty() {
        return Ok(params);
    }

    // First line is always the title -- skip it.
    let mut idx = 1;
    let mut current_section = Section::Title;

    // Accumulator for multi-term dihedrals. When a dihedral line has a negative
    // periodicity (PN < 0), additional terms follow for the same type combination.
    let mut pending_dihedral: Option<DihedralParam> = None;
    let mut cmap = CmapReader::default();

    while idx < lines.len() {
        let line = lines[idx];

        // Check for a section header transition.
        if let Some(section) = classify_header(line) {
            // Flush any pending multi-term dihedral before switching sections.
            if let Some(dih) = pending_dihedral.take() {
                params.insert_dihedral(dih);
            }
            cmap.finish(&mut params)?;
            current_section = section;
            idx += 1;
            continue;
        }

        // A blank line terminates the current section.
        if line.trim().is_empty() {
            if let Some(dih) = pending_dihedral.take() {
                params.insert_dihedral(dih);
            }
            idx += 1;
            continue;
        }

        if current_section == Section::Title {
            idx += 1;
            continue;
        }

        match current_section {
            Section::Mass => parse_mass_line(line, &mut params)?,
            Section::Bond => parse_bond_line(line, &mut params)?,
            Section::Angle => parse_angle_line(line, &mut params)?,
            Section::Dihedral => {
                parse_dihedral_line(line, &mut pending_dihedral, &mut params)?;
            }
            Section::Improper => parse_improper_line(line, &mut params)?,
            Section::Nonbon => parse_nonbon_line(line, &mut params)?,
            Section::LjEdit => parse_ljedit_line(line, &mut params)?,
            Section::Cmap => cmap.line(line, &mut params)?,
            Section::Title => unreachable!(),
        }

        idx += 1;
    }

    // Flush trailing multi-term dihedral if the file ends without a blank line.
    if let Some(dih) = pending_dihedral.take() {
        params.insert_dihedral(dih);
    }
    cmap.finish(&mut params)?;

    Ok(params)
}

/// Which `%FLAG` field of a CMAP block the following data lines belong to.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum CmapField {
    #[default]
    None,
    Title,
    ResList,
    Parameter,
}

/// Accumulates one CMAP block at a time:
///
/// ```text
/// %FLAG CMAP_COUNT   1
/// %FLAG CMAP_TITLE
/// Gly CMAP
/// %FLAG CMAP_RESLIST  1
/// GLY
/// %FLAG CMAP_RESOLUTION 24
/// %FLAG CMAP_PARAMETER
///   0.82366   1.09817 ...   (resolution² values)
/// ```
#[derive(Debug, Default)]
struct CmapReader {
    open: bool,
    field: CmapField,
    title: Option<String>,
    residues: Vec<String>,
    resolution: usize,
    values: Vec<f64>,
}

impl CmapReader {
    fn line(&mut self, line: &str, params: &mut ParameterSet) -> Result<(), String> {
        let trimmed = line.trim();
        if trimmed.starts_with("%COMMENT") {
            return Ok(());
        }
        if let Some(flag) = trimmed.strip_prefix("%FLAG") {
            let mut words = flag.split_whitespace();
            let name = words.next().unwrap_or("");
            let arg = |w: Option<&str>| -> Result<usize, String> {
                w.and_then(|v| v.parse().ok())
                    .ok_or_else(|| format!("CMAP: expected a count after {name}: '{line}'"))
            };
            self.field = CmapField::None;
            match name {
                "CMAP_COUNT" => {
                    self.finish(params)?;
                    self.open = true;
                }
                "CMAP_TITLE" => self.field = CmapField::Title,
                "CMAP_RESLIST" => self.field = CmapField::ResList,
                "CMAP_RESOLUTION" => self.resolution = arg(words.next())?,
                "CMAP_PARAMETER" => self.field = CmapField::Parameter,
                _ => return Err(format!("CMAP: unsupported flag '{trimmed}'")),
            }
            return Ok(());
        }
        if !self.open {
            return Err(format!("CMAP: data before %FLAG CMAP_COUNT: '{line}'"));
        }
        match self.field {
            CmapField::Title => {
                self.title = Some(trimmed.to_string());
                self.field = CmapField::None;
            }
            CmapField::ResList => self
                .residues
                .extend(trimmed.split_whitespace().map(str::to_string)),
            CmapField::Parameter => {
                for w in trimmed.split_whitespace() {
                    let v = w
                        .parse()
                        .map_err(|_| format!("CMAP: bad grid value '{w}' in '{line}'"))?;
                    self.values.push(v);
                }
            }
            CmapField::None => return Err(format!("CMAP: unexpected line '{line}'")),
        }
        Ok(())
    }

    /// Validate and store the block being read, if any.
    fn finish(&mut self, params: &mut ParameterSet) -> Result<(), String> {
        if !std::mem::take(&mut self.open) {
            return Ok(());
        }
        let block = std::mem::take(self);
        let title = block.title.ok_or("CMAP: block without CMAP_TITLE")?;
        // The RESLIST count is advisory: frcmod.ff19SB declares 11 residues
        // for "Leu CMAP" but lists 12 (CNX), and tleap applies all of them.
        if block.residues.is_empty() {
            return Err(format!("CMAP '{title}': empty RESLIST"));
        }
        if block.resolution == 0 || block.values.len() != block.resolution * block.resolution {
            return Err(format!(
                "CMAP '{title}': expected {}² grid values, found {}",
                block.resolution,
                block.values.len()
            ));
        }
        params.push_cmap(
            CmapGrid {
                title,
                resolution: block.resolution,
                values: block.values,
            },
            &block.residues,
        );
        Ok(())
    }
}

/// Parse a MASS section line.
///
/// Format: `atom_type  mass  [polarizability]  [comment]`
///
/// Polarizability is optional; if absent it defaults to 0.0. Anything after
/// the numeric fields (or a `!` comment marker) is treated as a comment and
/// used to populate the hybridization field heuristically.
fn parse_mass_line(line: &str, params: &mut ParameterSet) -> Result<(), String> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() < 2 {
        return Err(format!("MASS line too short: '{line}'"));
    }

    let name = tokens[0].to_string();
    let mass: f64 = tokens[1]
        .parse()
        .map_err(|e| format!("Bad mass value on MASS line '{line}': {e}"))?;

    // Try to read polarizability. It may be absent, or the next token may be a
    // comment indicator like '!' or a non-numeric string.
    let polarizability = if tokens.len() > 2 {
        let candidate = tokens[2].trim_start_matches('!');
        candidate.parse::<f64>().unwrap_or(0.0)
    } else {
        0.0
    };

    // Derive a rough hybridization string from the comment portion.
    let comment_start = tokens
        .iter()
        .position(|t| t.starts_with('!'))
        .unwrap_or(tokens.len());
    let hybridization = if comment_start < tokens.len() {
        tokens[comment_start..]
            .join(" ")
            .trim_start_matches('!')
            .trim()
            .to_string()
    } else if tokens.len() > 3 {
        // No '!' marker but there are trailing tokens past polarizability --
        // they are probably a description.
        tokens[3..].join(" ").to_string()
    } else {
        String::new()
    };

    let element = super::atom_types::element_from_type(&name)
        .unwrap_or("")
        .to_string();

    params.insert_atom_type(AtomType {
        name,
        element,
        mass,
        polarizability,
        hybridization,
    });

    Ok(())
}

/// Parse a BOND section line.
///
/// Format: `type1-type2  force_constant  eq_length`
///
/// Atom types are fixed-width 2-character columns (`XX-YY`).
fn parse_bond_line(line: &str, params: &mut ParameterSet) -> Result<(), String> {
    let (type1, type2, rest) =
        parse_two_types_with_rest(line).ok_or_else(|| format!("Bad BOND type field: '{line}'"))?;
    let tokens: Vec<&str> = rest.split_whitespace().collect();
    if tokens.len() < 2 {
        return Err(format!("BOND line too short after types: '{line}'"));
    }

    let force_constant: f64 = tokens[0]
        .parse()
        .map_err(|e| format!("Bad force constant on BOND line '{line}': {e}"))?;
    let eq_length: f64 = tokens[1]
        .parse()
        .map_err(|e| format!("Bad eq_length on BOND line '{line}': {e}"))?;

    params.insert_bond(BondParam {
        type1,
        type2,
        force_constant,
        eq_length,
    });

    Ok(())
}

/// Parse an ANGL (ANGLE) section line.
///
/// Format: `type1-type2-type3  force_constant  eq_angle`
fn parse_angle_line(line: &str, params: &mut ParameterSet) -> Result<(), String> {
    let (type1, type2, type3, numeric_part) = parse_three_types_with_rest(line)
        .ok_or_else(|| format!("Bad ANGL type field: '{line}'"))?;

    let tokens: Vec<&str> = numeric_part.split_whitespace().collect();
    if tokens.len() < 2 {
        return Err(format!("ANGL line missing numeric fields: '{line}'"));
    }

    let force_constant: f64 = tokens[0]
        .parse()
        .map_err(|e| format!("Bad force constant on ANGL line '{line}': {e}"))?;
    let eq_angle: f64 = tokens[1]
        .parse()
        .map_err(|e| format!("Bad eq_angle on ANGL line '{line}': {e}"))?;

    params.insert_angle(AngleParam {
        type1,
        type2,
        type3,
        force_constant,
        eq_angle,
    });

    Ok(())
}

/// Parse a DIHE (DIHEDRAL) section line.
///
/// Format: `type1-type2-type3-type4  IDIVF  PK  PHASE  PN`
///
/// When PN is negative, additional terms follow for the same type combination.
/// The absolute value of PN is the periodicity.
fn parse_dihedral_line(
    line: &str,
    pending: &mut Option<DihedralParam>,
    params: &mut ParameterSet,
) -> Result<(), String> {
    let (type1, type2, type3, type4, numeric) =
        parse_four_types_with_rest(line).ok_or_else(|| format!("Bad 4-type field: '{line}'"))?;

    let tokens: Vec<&str> = numeric.split_whitespace().collect();
    if tokens.len() < 4 {
        return Err(format!("DIHE line missing numeric fields: '{line}'"));
    }

    let divider: f64 = tokens[0]
        .parse()
        .map_err(|e| format!("Bad IDIVF on DIHE line '{line}': {e}"))?;
    let pk: f64 = tokens[1]
        .parse()
        .map_err(|e| format!("Bad PK on DIHE line '{line}': {e}"))?;
    let phase: f64 = tokens[2]
        .parse()
        .map_err(|e| format!("Bad PHASE on DIHE line '{line}': {e}"))?;
    let pn_raw: f64 = tokens[3]
        .trim_end_matches(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
        .parse()
        .map_err(|e| format!("Bad PN on DIHE line '{line}': {e}"))?;

    let periodicity = pn_raw.abs();
    let more_terms = pn_raw < 0.0;

    let (scee, scnb) = parse_scaling_factors(&tokens[4..], params.scee, params.scnb);

    let term = DihedralTerm {
        force_constant: pk,
        periodicity,
        phase,
        scee,
        scnb,
    };

    // Determine if this line continues a pending multi-term dihedral.
    let continues_pending = pending.as_ref().is_some_and(|p| {
        p.type1 == type1 && p.type2 == type2 && p.type3 == type3 && p.type4 == type4
    });

    if continues_pending {
        // Append term to existing pending dihedral.
        let dih = pending.as_mut().unwrap();
        dih.terms.push(term);

        if !more_terms {
            // This is the last term -- flush.
            params.insert_dihedral(pending.take().unwrap());
        }
    } else {
        // Flush any previously pending dihedral for a different type combo.
        if let Some(prev) = pending.take() {
            params.insert_dihedral(prev);
        }

        let dih = DihedralParam {
            type1,
            type2,
            type3,
            type4,
            divider,
            terms: vec![term],
        };

        if more_terms {
            *pending = Some(dih);
        } else {
            params.insert_dihedral(dih);
        }
    }

    Ok(())
}

/// Parse an IMPR (IMPROPER) section line.
///
/// Format: `type1-type2-type3-type4  PK  PHASE  PN`
///
/// Unlike proper dihedrals, impropers have no IDIVF field and are always
/// single-term in frcmod files.
fn parse_improper_line(line: &str, params: &mut ParameterSet) -> Result<(), String> {
    let (type1, type2, type3, type4, numeric) =
        parse_four_types_with_rest(line).ok_or_else(|| format!("Bad 4-type field: '{line}'"))?;

    let tokens: Vec<&str> = numeric.split_whitespace().collect();
    if tokens.len() < 3 {
        return Err(format!("IMPR line missing numeric fields: '{line}'"));
    }

    let force_constant: f64 = tokens[0]
        .parse()
        .map_err(|e| format!("Bad PK on IMPR line '{line}': {e}"))?;
    let phase: f64 = tokens[1]
        .parse()
        .map_err(|e| format!("Bad PHASE on IMPR line '{line}': {e}"))?;
    let periodicity: f64 = tokens[2]
        .trim_end_matches(|c: char| !c.is_ascii_digit() && c != '.')
        .parse()
        .map_err(|e| format!("Bad PN on IMPR line '{line}': {e}"))?;

    let (scee, scnb) = parse_scaling_factors(&tokens[3..], params.scee, params.scnb);

    params.insert_improper(ImproperParam {
        type1,
        type2,
        type3,
        type4,
        force_constant,
        phase,
        periodicity,
        scee,
        scnb,
    });

    Ok(())
}

/// Parse a NONBON section line.
///
/// Format: `  atom_type  Rmin/2  epsilon  [comment]`
///
/// The atom type may include charge indicators (e.g., `Na+`, `Cl-`, `Fe3+`).
/// Fields are separated by arbitrary whitespace. Anything after the two
/// numeric columns is treated as an optional comment and discarded.
fn parse_nonbon_line(line: &str, params: &mut ParameterSet) -> Result<(), String> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() < 3 {
        return Err(format!("NONBON line too short: '{line}'"));
    }

    let atom_type = tokens[0].to_string();
    let radius: f64 = tokens[1]
        .parse()
        .map_err(|e| format!("Bad Rmin/2 on NONBON line '{line}': {e}"))?;
    let well_depth: f64 = tokens[2]
        .parse()
        .map_err(|e| format!("Bad epsilon on NONBON line '{line}': {e}"))?;

    params.insert_lj(LjParam {
        atom_type,
        radius,
        well_depth,
    });

    Ok(())
}

/// Parse an `LJEDIT` section line.
///
/// AmberTools format supports either 4 numeric fields (`TYPE1 TYPE2 R1 EPS1 R2 EPS2`)
/// or 2 numeric fields (`TYPE1 TYPE2 R EPS`, equivalent to `R1 = R2 = R`, `EPS1 = EPS2 = EPS`).
/// Trailing tokens after the numeric fields are ignored as comments.
fn parse_ljedit_line(line: &str, params: &mut ParameterSet) -> Result<(), String> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() < 4 {
        return Err(format!("LJEDIT line too short: '{line}'"));
    }

    let type1 = tokens[0].to_string();
    let type2 = tokens[1].to_string();
    let r1: f64 = tokens[2]
        .parse()
        .map_err(|e| format!("Bad R1 on LJEDIT line '{line}': {e}"))?;
    let eps1: f64 = tokens[3]
        .parse()
        .map_err(|e| format!("Bad eps1 on LJEDIT line '{line}': {e}"))?;

    let (r2, eps2) = if tokens.len() >= 6 {
        if let (Ok(r2_val), Ok(eps2_val)) = (tokens[4].parse::<f64>(), tokens[5].parse::<f64>()) {
            (r2_val, eps2_val)
        } else {
            (r1, eps1)
        }
    } else {
        (r1, eps1)
    };

    params.insert_lj_pair_override(LjPairOverride {
        type1,
        type2,
        rmin: r1 + r2,
        well_depth: (eps1 * eps2).sqrt(),
    });

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forcefield::data;

    #[test]
    fn ff19sb_cmap_grids_are_parsed() {
        let p = parse_frcmod(data::FRCMOD_FF19SB).unwrap();
        let (gly, g) = p.cmap("GLY").unwrap();
        assert_eq!(g.title, "Gly CMAP");
        assert_eq!(g.resolution, 24);
        assert_eq!(g.values.len(), 576);
        assert_eq!(g.values[0], 0.82366);
        let (leu, l) = p.cmap("PHE").unwrap();
        assert_eq!(l.title, "Leu CMAP");
        assert!(gly < leu);
        assert_eq!(p.cmap("HIE").unwrap().0, leu);
        assert!(p.cmap("ACE").is_none());
    }

    #[test]
    fn cmap_value_count_is_checked() {
        let bad = "t\nCMAP\n%FLAG CMAP_COUNT 1\n%FLAG CMAP_TITLE\nX\n%FLAG CMAP_RESLIST 1\nALA\n\
                   %FLAG CMAP_RESOLUTION 2\n%FLAG CMAP_PARAMETER\n 1.0 2.0 3.0\n";
        assert!(parse_frcmod(bad).unwrap_err().contains("grid values"));
    }

    #[test]
    fn dihedral_and_improper_parse_per_term_scee_scnb_and_overlay_precedence() {
        let base_text = "\
base
DIHE
cD-cD-cD-cD    1    0.100    0.000   3.0    SCEE=1.2 SCNB=2.0
cA-cA-cA-cA    1    0.200    0.000   2.0

IMPR
cD-cD-cD-cA         1.10   180.00   2.00    SCEE=1.0 SCNB=4.0
cA-cA-cA-cD         1.10   180.00   2.00
";
        let overlay_text = "\
override
DIHE
cD-cD-cD-cD    1    0.100    0.000  -5.0    SCEE=1.2 SCNB=6.0  comment
cD-cD-cD-cD    1    0.300    0.000   3.0    SCNB=5.0
";
        let mut base = parse_frcmod(base_text).unwrap();
        let overlay = parse_frcmod(overlay_text).unwrap();
        base.overlay(&overlay);

        let cd = base.dihedral("cD", "cD", "cD", "cD").unwrap();
        assert_eq!(cd.terms.len(), 2);
        assert_eq!((cd.terms[0].scee, cd.terms[0].scnb), (1.2, 6.0));
        assert_eq!((cd.terms[1].scee, cd.terms[1].scnb), (1.2, 5.0));

        let ca = base.dihedral("cA", "cA", "cA", "cA").unwrap();
        assert_eq!((ca.terms[0].scee, ca.terms[0].scnb), (1.2, 2.0));

        let imp_scaled = base.improper("cD", "cD", "cD", "cA").unwrap();
        assert_eq!((imp_scaled.scee, imp_scaled.scnb), (1.0, 4.0));

        let imp_default = base.improper("cA", "cA", "cA", "cD").unwrap();
        assert_eq!((imp_default.scee, imp_default.scnb), (1.2, 2.0));
    }

    #[test]
    fn ljedit_parses_pair_overrides_with_symmetry_and_overlay() {
        let base_text = "\
base with ljedit
NONBON
  CA   1.9080  0.0860
  OW   1.7683  0.1520

LJEDIT
  CA  OW  1.5000  0.1000  2.0000  0.2500
  OW  OW  1.8000  0.2000
";
        let overlay_text = "\
override ljedit
LJEDIT
  OW  CA  1.6000  0.1600  1.9000  0.0900
";
        let mut base = parse_frcmod(base_text).unwrap();

        let ca_ow = base.lj_pair_override("CA", "OW").unwrap();
        assert!((ca_ow.rmin - 3.5).abs() < 1e-12);
        assert!((ca_ow.well_depth - (0.10_f64 * 0.25).sqrt()).abs() < 1e-12);

        // Symmetric lookup
        let ow_ca = base.lj_pair_override("OW", "CA").unwrap();
        assert_eq!(ca_ow, ow_ca);

        // Two-field shorthand (R, eps) -> Rmin = 2*R, well_depth = eps
        let ow_ow = base.lj_pair_override("OW", "OW").unwrap();
        assert!((ow_ow.rmin - 3.6).abs() < 1e-12);
        assert!((ow_ow.well_depth - 0.20).abs() < 1e-12);

        // Overlay replaces regardless of argument order
        let overlay = parse_frcmod(overlay_text).unwrap();
        base.overlay(&overlay);
        let updated = base.lj_pair_override("CA", "OW").unwrap();
        assert!((updated.rmin - 3.5).abs() < 1e-12);
        assert!((updated.well_depth - (0.16_f64 * 0.09).sqrt()).abs() < 1e-12);

        // Non-overridden pair stays None
        assert!(base.lj_pair_override("CA", "CA").is_none());
    }
}
