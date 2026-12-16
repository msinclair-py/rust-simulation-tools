//! AMBER residue template library (.lib / .off) parser.
//!
//! This module reads AMBER library files that define residue templates
//! with atoms, charges, bonds, positions, and inter-residue connectivity.
//! These files are used by the LEaP tool and define how residues are
//! constructed and linked in molecular systems.
//!
//! Supported files include `amino19.lib`, `aminont12.lib`, `aminoct12.lib`,
//! `atomic_ions.lib`, `solvents.lib`, `lipid21.lib`, and custom `.off` files.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

/// An atom within a residue template.
#[derive(Debug, Clone)]
pub struct TemplateAtom {
    /// Atom name (e.g. "CA", "N", "O").
    pub name: String,
    /// AMBER atom type (e.g. "XC", "N", "O").
    pub atom_type: String,
    /// Partial charge in elementary charge units.
    pub charge: f64,
    /// Atomic number (1=H, 6=C, 7=N, 8=O, etc.; 0 for virtual sites/EP; -1 for unknown).
    pub element_number: i32,
    /// Which sub-residue this atom belongs to (1-based in the file, stored as-is here).
    pub residue_index: usize,
}

/// A bond between two atoms in a residue template.
#[derive(Debug, Clone)]
pub struct TemplateBond {
    /// First atom index (0-based).
    pub atom1: usize,
    /// Second atom index (0-based).
    pub atom2: usize,
}

/// A sub-residue entry within a unit.
///
/// Most amino acid units have a single residue entry. Solvent boxes (e.g.
/// `TIP3PBOX`, `OPCBOX`) contain hundreds or thousands of sub-residue entries
/// (one per water molecule).
#[derive(Debug, Clone)]
pub struct TemplateResidue {
    /// Residue name (e.g. "ALA", "WAT").
    pub name: String,
    /// Residue type character: 'p' = protein, 'w' = water, '?' = other.
    pub res_type: char,
    /// 0-based index of the first atom in the parent unit's atom list.
    pub start_atom: usize,
    /// Number of atoms in this sub-residue.
    pub atom_count: usize,
}

/// A complete residue template (one unit from an AMBER library file).
#[derive(Debug, Clone)]
pub struct ResidueTemplate {
    /// Unit name (e.g. "ALA", "TIP3PBOX", "Na+").
    pub name: String,
    /// Atoms in this unit.
    pub atoms: Vec<TemplateAtom>,
    /// Intra-unit bonds.
    pub bonds: Vec<TemplateBond>,
    /// Template coordinates in Angstroms, one `[x, y, z]` per atom.
    pub positions: Vec<[f64; 3]>,
    /// 0-based index of the head connection atom (e.g. N for amino acids).
    /// `None` if the unit has no head connection (value 0 in the file).
    pub head_atom: Option<usize>,
    /// 0-based index of the tail connection atom (e.g. C for amino acids).
    /// `None` if the unit has no tail connection (value 0 in the file).
    pub tail_atom: Option<usize>,
    /// Sub-residues within this unit.
    pub residues: Vec<TemplateResidue>,
    /// Periodic box dimensions `[x, y, z]` in Angstroms (present for solvent boxes).
    pub box_dimensions: Option<[f64; 3]>,
    /// Periodic box angle in radians (present for solvent boxes).
    pub box_angle: Option<f64>,
}

/// A collection of residue templates loaded from one or more AMBER library files.
#[derive(Debug, Clone, Default)]
pub struct ResidueLibrary {
    /// Templates keyed by unit name.
    pub templates: HashMap<String, ResidueTemplate>,
}

impl ResidueLibrary {
    /// Create an empty library.
    pub fn new() -> Self {
        Self::default()
    }

    /// Look up a template by name.
    pub fn get(&self, name: &str) -> Option<&ResidueTemplate> {
        self.templates.get(name)
    }

    /// Merge another library into this one, overwriting existing entries on collision.
    pub fn merge(&mut self, other: &ResidueLibrary) {
        if self.templates.is_empty() {
            self.templates = other.templates.clone();
            return;
        }
        self.templates.reserve(other.templates.len());
        for (name, template) in &other.templates {
            self.templates.insert(name.clone(), template.clone());
        }
    }

    /// Insert or replace a single [`ResidueTemplate`].
    pub fn insert(&mut self, template: ResidueTemplate) {
        self.templates.insert(template.name.clone(), template);
    }
}

// ---------------------------------------------------------------------------
// Writing (.lib / .off)
// ---------------------------------------------------------------------------

/// Format one or more [`ResidueTemplate`] entries in AMBER `.lib`/`.off` format.
///
/// The output includes all standard LEaP residue template sections (`atoms`,
/// `atomspertinfo`, `boundbox`, `childsequence`, `connect`, `connectivity`,
/// `hierarchy`, `name`, `positions`, `residueconnect`, `residues`,
/// `residuesPdbSequenceNumber`, `solventcap`, `velocities`) so it can be read
/// by both [`parse_lib`] and AmberTools `tleap`'s `loadoff`.
pub fn format_lib(templates: &[&ResidueTemplate]) -> String {
    let mut out = String::new();
    out.push_str("!!index array str\n");
    for tmpl in templates {
        let _ = writeln!(out, " \"{}\"", tmpl.name);
    }

    for tmpl in templates {
        let u = &tmpl.name;
        let n_atoms = tmpl.atoms.len();
        let head_1 = tmpl.head_atom.map_or(0, |i| i + 1);
        let tail_1 = tmpl.tail_atom.map_or(0, |i| i + 1);

        // atoms
        let _ = writeln!(
            out,
            "!entry.{u}.unit.atoms table  str name  str type  int typex  int resx  int flags  int seq  int elmnt  dbl chg"
        );
        for (idx, atom) in tmpl.atoms.iter().enumerate() {
            let resx = atom.residue_index.max(1);
            let _ = writeln!(
                out,
                " \"{}\" \"{}\" 0 {} 131072 {} {} {:.6}",
                atom.name,
                atom.atom_type,
                resx,
                idx + 1,
                atom.element_number,
                atom.charge,
            );
        }

        // atomspertinfo
        let _ = writeln!(
            out,
            "!entry.{u}.unit.atomspertinfo table  str pname  str ptype  int ptypex  int pelmnt  dbl pchg"
        );
        for atom in &tmpl.atoms {
            let _ = writeln!(out, " \"{}\" \"{}\" 0 -1 0.0", atom.name, atom.atom_type);
        }

        // boundbox
        let _ = writeln!(out, "!entry.{u}.unit.boundbox array dbl");
        if let Some([bx, by, bz]) = tmpl.box_dimensions {
            let angle = tmpl.box_angle.unwrap_or(std::f64::consts::FRAC_PI_2);
            let _ = writeln!(out, " 1.000000");
            let _ = writeln!(out, " {angle:.6}");
            let _ = writeln!(out, " {bx:.6}");
            let _ = writeln!(out, " {by:.6}");
            let _ = writeln!(out, " {bz:.6}");
        } else {
            out.push_str(" -1.000000\n 0.0\n 0.0\n 0.0\n 0.0\n");
        }

        // childsequence
        let n_res = tmpl.residues.len().max(1);
        let _ = writeln!(
            out,
            "!entry.{u}.unit.childsequence single int\n {}",
            n_res + 1
        );

        // connect
        let _ = writeln!(
            out,
            "!entry.{u}.unit.connect array int\n {head_1}\n {tail_1}"
        );

        // connectivity
        let _ = writeln!(
            out,
            "!entry.{u}.unit.connectivity table  int atom1x  int atom2x  int flags"
        );
        for bond in &tmpl.bonds {
            let _ = writeln!(out, " {} {} 1", bond.atom1 + 1, bond.atom2 + 1);
        }

        // hierarchy
        let _ = writeln!(
            out,
            "!entry.{u}.unit.hierarchy table  str abovetype  int abovex  str belowtype  int belowx"
        );
        if tmpl.residues.is_empty() {
            let _ = writeln!(out, " \"U\" 0 \"R\" 1");
            for idx in 0..n_atoms {
                let _ = writeln!(out, " \"R\" 1 \"A\" {}", idx + 1);
            }
        } else {
            for (r_idx, res) in tmpl.residues.iter().enumerate() {
                let r1 = r_idx + 1;
                let _ = writeln!(out, " \"U\" 0 \"R\" {r1}");
                for a_idx in res.start_atom..(res.start_atom + res.atom_count) {
                    let _ = writeln!(out, " \"R\" {r1} \"A\" {}", a_idx + 1);
                }
            }
        }

        // name
        let _ = writeln!(out, "!entry.{u}.unit.name single str\n \"{u}\"");

        // positions
        let _ = writeln!(out, "!entry.{u}.unit.positions table  dbl x  dbl y  dbl z");
        for i in 0..n_atoms {
            let p = tmpl.positions.get(i).copied().unwrap_or([0.0, 0.0, 0.0]);
            let _ = writeln!(out, " {:.6} {:.6} {:.6}", p[0], p[1], p[2]);
        }

        // residueconnect
        let _ = writeln!(
            out,
            "!entry.{u}.unit.residueconnect table  int c1x  int c2x  int c3x  int c4x  int c5x  int c6x"
        );
        for _ in 0..n_res {
            let _ = writeln!(out, " {head_1} {tail_1} 0 0 0 0");
        }

        // residues
        let _ = writeln!(
            out,
            "!entry.{u}.unit.residues table  str name  int seq  int childseq  int startatomx  str restype  int imagingx"
        );
        if tmpl.residues.is_empty() {
            let _ = writeln!(out, " \"{u}\" 1 {} 1 \"?\" 0", n_atoms + 1);
        } else {
            for (r_idx, res) in tmpl.residues.iter().enumerate() {
                let _ = writeln!(
                    out,
                    " \"{}\" {} {} {} \"{}\" 0",
                    res.name,
                    r_idx + 1,
                    res.atom_count + 1,
                    res.start_atom + 1,
                    res.res_type,
                );
            }
        }

        // residuesPdbSequenceNumber
        let _ = writeln!(out, "!entry.{u}.unit.residuesPdbSequenceNumber array int");
        for _ in 0..n_res {
            out.push_str(" 0\n");
        }

        // solventcap
        let _ = writeln!(
            out,
            "!entry.{u}.unit.solventcap array dbl\n -1.000000\n 0.0\n 0.0\n 0.0\n 0.0"
        );

        // velocities
        let _ = writeln!(out, "!entry.{u}.unit.velocities table  dbl x  dbl y  dbl z");
        for _ in 0..n_atoms {
            out.push_str(" 0.0 0.0 0.0\n");
        }
    }

    out
}

/// Write one or more [`ResidueTemplate`] entries to an AMBER `.lib`/`.off` file on disk.
pub fn write_lib_file(templates: &[&ResidueTemplate], path: &Path) -> Result<(), String> {
    let content = format_lib(templates);
    std::fs::write(path, content).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

/// Parse an AMBER `.lib` or `.off` file and return a [`ResidueLibrary`].
///
/// The parser extracts the following sections for each unit listed in the
/// `!!index` block:
///
/// - `atoms` -- atom names, types, charges, and element numbers
/// - `connectivity` -- intra-unit bonds
/// - `connect` -- head/tail inter-residue connection atoms
/// - `positions` -- template Cartesian coordinates
/// - `residues` -- sub-residue definitions
/// - `boundbox` -- periodic box information
///
/// All other sections (e.g. `hierarchy`, `velocities`, `atomspertinfo`) are
/// silently skipped.
pub fn parse_lib(content: &str) -> Result<ResidueLibrary, String> {
    parse_lib_filtered(content, None)
}

/// Parse only the specified residue template names from an AMBER `.lib` or `.off` file.
///
/// Templates not listed in `wanted` are skipped without parsing their sections,
/// which avoids unnecessary work when loading a single solvent model from a
/// multi-box library such as `solvents.lib`.
pub fn parse_lib_templates(content: &str, wanted: &[&str]) -> Result<ResidueLibrary, String> {
    parse_lib_filtered(content, Some(wanted))
}

#[derive(Debug, Clone, Copy)]
enum SectionKind {
    Atoms,
    Connectivity,
    Connect,
    Positions,
    Residues,
    Boundbox,
}

#[derive(Default)]
struct TemplateSections {
    atoms: Option<(usize, usize)>,
    connectivity: Option<(usize, usize)>,
    connect: Option<(usize, usize)>,
    positions: Option<(usize, usize)>,
    residues: Option<(usize, usize)>,
    boundbox: Option<(usize, usize)>,
}

impl TemplateSections {
    fn set(&mut self, kind: SectionKind, range: (usize, usize)) {
        match kind {
            SectionKind::Atoms => self.atoms = Some(range),
            SectionKind::Connectivity => self.connectivity = Some(range),
            SectionKind::Connect => self.connect = Some(range),
            SectionKind::Positions => self.positions = Some(range),
            SectionKind::Residues => self.residues = Some(range),
            SectionKind::Boundbox => self.boundbox = Some(range),
        }
    }
}

fn parse_lib_filtered(content: &str, filter: Option<&[&str]>) -> Result<ResidueLibrary, String> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Ok(ResidueLibrary::new());
    }

    // --- Step 1: Parse the !!index block to discover template names. ---
    let template_names = parse_index(&lines)?;

    // --- Step 2: Build a direct section map in a single pass with borrowed keys. ---
    let section_map = build_section_map(&lines, filter);

    // --- Step 3: Parse each selected template. ---
    let mut library = ResidueLibrary::new();
    let empty_sections = TemplateSections::default();
    for template_name in template_names {
        if let Some(wanted) = filter {
            if !wanted.contains(&template_name) {
                continue;
            }
        }
        let sections = section_map.get(template_name).unwrap_or(&empty_sections);
        let template = parse_template(template_name, &lines, sections)?;
        library
            .templates
            .insert(template_name.to_string(), template);
    }

    Ok(library)
}

/// Extract unit names from the `!!index array str` block at the top of the file.
fn parse_index<'a>(lines: &[&'a str]) -> Result<Vec<&'a str>, String> {
    let mut names = Vec::new();
    let mut in_index = false;

    for &line in lines {
        let trimmed = line.trim();
        if trimmed.starts_with("!!index") {
            in_index = true;
            continue;
        }
        if in_index {
            // The index block ends at the first `!entry.` line or any other
            // non-quoted-string line.
            if trimmed.starts_with('!') || trimmed.is_empty() {
                break;
            }
            if let Some(name) = strip_quotes_slice(trimmed) {
                names.push(name);
            }
        }
    }

    if names.is_empty() {
        return Err("No unit names found in !!index block".to_string());
    }
    Ok(names)
}

/// Scan all lines once and record `(start, end)` line ranges for the six
/// sections of interest on each unit matching `!entry.NAME.unit.SECTION`.
fn build_section_map<'a>(
    lines: &[&'a str],
    filter: Option<&[&str]>,
) -> HashMap<&'a str, TemplateSections> {
    let mut map: HashMap<&'a str, TemplateSections> = HashMap::new();
    let mut active: Option<(&'a str, SectionKind, usize)> = None;

    for (i, &line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("!entry.") {
            if let Some((prev_unit, prev_kind, start)) = active.take() {
                map.entry(prev_unit).or_default().set(prev_kind, (start, i));
            }
            // Format: !entry.NAME.unit.SECTION <type info>
            // NAME may contain special chars like '+' (e.g. "H3O+", "K+").
            if let Some(dot_unit_pos) = rest.find(".unit.") {
                let unit_name = &rest[..dot_unit_pos];
                if let Some(wanted) = filter {
                    if !wanted.contains(&unit_name) {
                        continue;
                    }
                }
                let after_unit = &rest[dot_unit_pos + 6..];
                let section_name = after_unit.split_whitespace().next().unwrap_or(after_unit);
                let kind = match section_name {
                    "atoms" => Some(SectionKind::Atoms),
                    "connectivity" => Some(SectionKind::Connectivity),
                    "connect" => Some(SectionKind::Connect),
                    "positions" => Some(SectionKind::Positions),
                    "residues" => Some(SectionKind::Residues),
                    "boundbox" => Some(SectionKind::Boundbox),
                    _ => None,
                };
                if let Some(k) = kind {
                    active = Some((unit_name, k, i + 1));
                }
            }
        }
    }

    if let Some((prev_unit, prev_kind, start)) = active.take() {
        map.entry(prev_unit)
            .or_default()
            .set(prev_kind, (start, lines.len()));
    }

    map
}

fn slice_for<'a>(lines: &'a [&'a str], range: Option<(usize, usize)>) -> &'a [&'a str] {
    match range {
        Some((start, end)) => &lines[start..end],
        None => &[],
    }
}

/// Parse a single residue template into a [`ResidueTemplate`].
fn parse_template(
    unit_name: &str,
    lines: &[&str],
    sections: &TemplateSections,
) -> Result<ResidueTemplate, String> {
    let atoms = parse_atoms(unit_name, slice_for(lines, sections.atoms))?;
    let bonds = parse_connectivity(unit_name, slice_for(lines, sections.connectivity))?;
    let (head_atom, tail_atom) = parse_connect(unit_name, slice_for(lines, sections.connect))?;
    let positions = parse_positions(unit_name, slice_for(lines, sections.positions))?;
    let residues = parse_residues(unit_name, slice_for(lines, sections.residues), atoms.len())?;
    let (box_dimensions, box_angle) =
        parse_boundbox(unit_name, slice_for(lines, sections.boundbox))?;

    Ok(ResidueTemplate {
        name: unit_name.to_string(),
        atoms,
        bonds,
        positions,
        head_atom,
        tail_atom,
        residues,
        box_dimensions,
        box_angle,
    })
}

// ---------------------------------------------------------------------------
// Section parsers
// ---------------------------------------------------------------------------

/// Parse the `atoms` section.
///
/// Line format:
/// ```text
///  "N" "N" 0 1 131072 1 7 -0.415700
/// ```
/// Fields: name(quoted) type(quoted) typex(int) resx(int) flags(int) seq(int) elmnt(int) chg(dbl)
fn parse_atoms(unit_name: &str, data: &[&str]) -> Result<Vec<TemplateAtom>, String> {
    let mut atoms = Vec::with_capacity(data.len());

    for &line in data {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let mut tokens = LibTokens(trimmed);
        let (
            Some(name_tok),
            Some(type_tok),
            Some(_typex),
            Some(resx_tok),
            Some(_flags),
            Some(_seq),
            Some(elmnt_tok),
            Some(chg_tok),
        ) = (
            tokens.next(),
            tokens.next(),
            tokens.next(),
            tokens.next(),
            tokens.next(),
            tokens.next(),
            tokens.next(),
            tokens.next(),
        )
        else {
            return Err(format!(
                "atoms section for '{}': expected 8 fields in line: {}",
                unit_name, trimmed
            ));
        };

        let residue_index: usize = resx_tok
            .parse()
            .map_err(|e| format!("atoms: bad resx '{}': {}", resx_tok, e))?;
        let element_number: i32 = elmnt_tok
            .parse()
            .map_err(|e| format!("atoms: bad elmnt '{}': {}", elmnt_tok, e))?;
        let charge: f64 = chg_tok
            .parse()
            .map_err(|e| format!("atoms: bad charge '{}': {}", chg_tok, e))?;

        atoms.push(TemplateAtom {
            name: name_tok.to_string(),
            atom_type: type_tok.to_string(),
            charge,
            element_number,
            residue_index,
        });
    }

    Ok(atoms)
}

/// Parse the `connectivity` section.
///
/// Line format:
/// ```text
///  1 2 1
/// ```
/// Fields: atom1x(1-based) atom2x(1-based) flags(int)
fn parse_connectivity(unit_name: &str, data: &[&str]) -> Result<Vec<TemplateBond>, String> {
    let mut bonds = Vec::with_capacity(data.len());

    for &line in data {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut tokens = trimmed.split_whitespace();
        let (Some(t0), Some(t1)) = (tokens.next(), tokens.next()) else {
            return Err(format!(
                "connectivity section for '{}': expected at least 2 fields in line: {}",
                unit_name, trimmed
            ));
        };

        let a1: usize = t0
            .parse()
            .map_err(|e| format!("connectivity: bad atom1 '{}': {}", t0, e))?;
        let a2: usize = t1
            .parse()
            .map_err(|e| format!("connectivity: bad atom2 '{}': {}", t1, e))?;

        if a1 == 0 || a2 == 0 {
            return Err(format!(
                "connectivity section for '{}': unexpected 0-based index in line: {}",
                unit_name, trimmed
            ));
        }

        bonds.push(TemplateBond {
            atom1: a1 - 1,
            atom2: a2 - 1,
        });
    }

    Ok(bonds)
}

/// Parse the `connect` section.
///
/// Two values: head_atom_index(1-based) and tail_atom_index(1-based).
/// A value of 0 means no connection, mapped to `None`.
fn parse_connect(unit_name: &str, data: &[&str]) -> Result<(Option<usize>, Option<usize>), String> {
    if data.is_empty() {
        return Ok((None, None));
    }

    let mut head: Option<usize> = None;
    let mut tail: Option<usize> = None;
    let mut count = 0usize;
    for &line in data {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: usize = trimmed.parse().map_err(|e| {
            format!(
                "connect section for '{}': bad value '{}': {}",
                unit_name, trimmed, e
            )
        })?;
        let mapped = if v == 0 { None } else { Some(v - 1) };
        if count == 0 {
            head = mapped;
        } else if count == 1 {
            tail = mapped;
        }
        count += 1;
    }

    Ok((head, tail))
}

/// Parse the `positions` section.
///
/// Line format:
/// ```text
///  3.325770 1.547909 -1.607204E-06
/// ```
fn parse_positions(unit_name: &str, data: &[&str]) -> Result<Vec<[f64; 3]>, String> {
    let mut positions = Vec::with_capacity(data.len());

    for &line in data {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut tokens = trimmed.split_whitespace();
        let (Some(tx), Some(ty), Some(tz)) = (tokens.next(), tokens.next(), tokens.next()) else {
            return Err(format!(
                "positions section for '{}': expected 3 values in line: {}",
                unit_name, trimmed
            ));
        };

        let x: f64 = tx
            .parse()
            .map_err(|e| format!("positions: bad x '{}': {}", tx, e))?;
        let y: f64 = ty
            .parse()
            .map_err(|e| format!("positions: bad y '{}': {}", ty, e))?;
        let z: f64 = tz
            .parse()
            .map_err(|e| format!("positions: bad z '{}': {}", tz, e))?;

        positions.push([x, y, z]);
    }

    Ok(positions)
}

/// Parse the `residues` section.
///
/// Line format:
/// ```text
///  "ALA" 1 11 1 "p" 0
/// ```
/// Fields: name(quoted) seq(int) childseq(int) startatomx(1-based) restype(quoted) imagingx(int)
fn parse_residues(
    unit_name: &str,
    data: &[&str],
    total_atoms: usize,
) -> Result<Vec<TemplateResidue>, String> {
    let mut residues = Vec::with_capacity(data.len());

    for &line in data {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut tokens = LibTokens(trimmed);
        let (Some(name_tok), Some(_seq), Some(_childseq), Some(start_tok), Some(restype_tok)) = (
            tokens.next(),
            tokens.next(),
            tokens.next(),
            tokens.next(),
            tokens.next(),
        ) else {
            return Err(format!(
                "residues section for '{}': expected at least 5 fields in line: {}",
                unit_name, trimmed
            ));
        };

        let start_atom_1based: usize = start_tok
            .parse()
            .map_err(|e| format!("residues: bad startatomx '{}': {}", start_tok, e))?;
        let res_type = restype_tok.chars().next().unwrap_or('?');

        let start_atom = start_atom_1based.saturating_sub(1);

        residues.push(TemplateResidue {
            name: name_tok.to_string(),
            res_type,
            start_atom,
            atom_count: 0, // filled in below
        });
    }

    // Compute atom_count for each sub-residue. Each sub-residue spans from its
    // start_atom to the next sub-residue's start_atom (or end of the atom list).
    let n = residues.len();
    for i in 0..n {
        let next_start = if i + 1 < n {
            residues[i + 1].start_atom
        } else {
            total_atoms
        };
        residues[i].atom_count = next_start.saturating_sub(residues[i].start_atom);
    }

    Ok(residues)
}

/// Parse the `boundbox` section.
///
/// Five values:
/// ```text
///  flag          (-1.0 = no box, 1.0 = has box)
///  angle         (in degrees or radians depending on AMBER version)
///  x_size
///  y_size
///  z_size
/// ```
fn parse_boundbox(
    unit_name: &str,
    data: &[&str],
) -> Result<(Option<[f64; 3]>, Option<f64>), String> {
    if data.is_empty() {
        return Ok((None, None));
    }

    let mut values = [0.0_f64; 5];
    let mut count = 0usize;
    for &line in data {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: f64 = trimmed.parse().map_err(|e| {
            format!(
                "boundbox section for '{}': bad value '{}': {}",
                unit_name, trimmed, e
            )
        })?;
        if count < 5 {
            values[count] = v;
        }
        count += 1;
    }

    if count < 5 {
        return Ok((None, None));
    }

    let flag = values[0];
    if flag < 0.0 {
        // No periodic box.
        return Ok((None, None));
    }

    let angle = values[1];
    let dims = [values[2], values[3], values[4]];

    Ok((Some(dims), Some(angle)))
}

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

/// Strip surrounding double quotes from a trimmed string slice.
/// Returns `None` if the string does not start and end with `"`.
fn strip_quotes_slice(s: &str) -> Option<&str> {
    let s = s.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        Some(&s[1..s.len() - 1])
    } else {
        None
    }
}

/// Zero-allocation slice tokenizer for `.lib` data lines, unquoting double-quoted tokens.
struct LibTokens<'a>(&'a str);

impl<'a> Iterator for LibTokens<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        let s = self.0.trim_start();
        if s.is_empty() {
            self.0 = "";
            return None;
        }
        if let Some(after_open) = s.strip_prefix('"') {
            if let Some(end) = after_open.find('"') {
                self.0 = &after_open[end + 1..];
                return Some(&after_open[..end]);
            }
            self.0 = "";
            return Some(after_open);
        }
        match s.find(char::is_whitespace) {
            Some(end) => {
                self.0 = &s[end..];
                Some(&s[..end])
            }
            None => {
                self.0 = "";
                Some(s)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_and_parse_lib_round_trips_template() {
        let tmpl = ResidueTemplate {
            name: "COV".to_string(),
            atoms: vec![
                TemplateAtom {
                    name: "N".to_string(),
                    atom_type: "N".to_string(),
                    charge: -0.4157,
                    element_number: 7,
                    residue_index: 1,
                },
                TemplateAtom {
                    name: "CA".to_string(),
                    atom_type: "CX".to_string(),
                    charge: 0.0337,
                    element_number: 6,
                    residue_index: 1,
                },
                TemplateAtom {
                    name: "C".to_string(),
                    atom_type: "C".to_string(),
                    charge: 0.3820,
                    element_number: 6,
                    residue_index: 1,
                },
            ],
            bonds: vec![
                TemplateBond { atom1: 0, atom2: 1 },
                TemplateBond { atom1: 1, atom2: 2 },
            ],
            positions: vec![[0.0, 0.0, 0.0], [1.45, 0.0, 0.0], [2.2, 1.3, 0.0]],
            head_atom: Some(0),
            tail_atom: Some(2),
            residues: vec![TemplateResidue {
                name: "COV".to_string(),
                res_type: 'p',
                start_atom: 0,
                atom_count: 3,
            }],
            box_dimensions: None,
            box_angle: None,
        };

        let text = format_lib(&[&tmpl]);
        assert!(text.starts_with("!!index array str\n"));
        assert!(text.contains("!entry.COV.unit.atoms"));
        assert!(text.contains("!entry.COV.unit.connect "));
        assert!(text.contains("!entry.COV.unit.connectivity"));

        let parsed = parse_lib(&text).expect("parse written lib");
        let rt = parsed.get("COV").expect("COV unit present");
        assert_eq!(rt.atoms.len(), 3);
        assert_eq!(rt.atoms[0].name, "N");
        assert_eq!(rt.atoms[0].atom_type, "N");
        assert!((rt.atoms[0].charge - (-0.4157)).abs() < 1e-6);
        assert_eq!(rt.atoms[0].element_number, 7);
        assert_eq!(rt.bonds.len(), 2);
        assert_eq!((rt.bonds[0].atom1, rt.bonds[0].atom2), (0, 1));
        assert_eq!((rt.bonds[1].atom1, rt.bonds[1].atom2), (1, 2));
        assert_eq!(rt.head_atom, Some(0));
        assert_eq!(rt.tail_atom, Some(2));
        assert!((rt.positions[1][0] - 1.45).abs() < 1e-6);
        assert_eq!(rt.residues.len(), 1);
        assert_eq!(rt.residues[0].name, "COV");
        assert_eq!(rt.residues[0].res_type, 'p');
    }

    #[test]
    fn parse_lib_templates_loads_only_requested_templates() {
        let full = parse_lib(crate::forcefield::data::SOLVENTS_LIB).expect("parse full solvents");
        let subset = parse_lib_templates(crate::forcefield::data::SOLVENTS_LIB, &["OPC", "OPCBOX"])
            .expect("parse subset");
        assert_eq!(subset.templates.len(), 2);
        assert!(subset.get("OPC").is_some());
        assert!(subset.get("OPCBOX").is_some());
        assert!(subset.get("TIP3PBOX").is_none());

        let full_opc = full.get("OPCBOX").unwrap();
        let sub_opc = subset.get("OPCBOX").unwrap();
        assert_eq!(sub_opc.atoms.len(), full_opc.atoms.len());
        assert_eq!(sub_opc.bonds.len(), full_opc.bonds.len());
        assert_eq!(sub_opc.positions.len(), full_opc.positions.len());
        assert_eq!(sub_opc.residues.len(), full_opc.residues.len());
        assert_eq!(sub_opc.box_dimensions, full_opc.box_dimensions);
    }
}
