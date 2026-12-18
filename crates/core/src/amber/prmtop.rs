//! AMBER prmtop (topology) file reader.
//!
//! Reads an AMBER7-format topology into a [`Topology`]. This and the
//! [writer](super::prmtop_writer) are the only places that know the file's
//! encoding: 1-based indices, coordinate-array (×3) atom indices, sign flags
//! on dihedral atoms, and charges scaled by [`AMBER_CHARGE_FACTOR`].
//!
//! The file's exclusion list is not read: the Topology derives exclusions
//! from the bonds, which matches what tleap writes.

use std::collections::HashMap;
use std::path::Path;

use crate::element;
use crate::forcefield::CmapGrid;
use crate::topology::{
    Angle, AngleType, Atom, Bond, BondType, BoxInfo, CmapTerm, Dihedral, DihedralType, LjTable,
    Topology, TopologyBuilder,
};

/// Prmtop charge units per elementary charge: `q_file = q_e × 18.2223`.
pub const AMBER_CHARGE_FACTOR: f64 = 18.2223;

/// Read a prmtop file.
pub fn parse_prmtop<P: AsRef<Path>>(path: P) -> Result<Topology, String> {
    let text = std::fs::read_to_string(path.as_ref())
        .map_err(|e| format!("Failed to open prmtop file: {}", e))?;
    parse_prmtop_str(&text)
}

/// Read a prmtop from its text.
pub fn parse_prmtop_str(text: &str) -> Result<Topology, String> {
    let p = Sections::parse(text);

    let pointers = p.integers("POINTERS")?;
    if pointers.len() < 28 {
        return Err("POINTERS section too short".to_string());
    }
    let count = |i: usize, what: &str| -> Result<usize, String> {
        usize::try_from(pointers[i]).map_err(|_| format!("POINTERS {what} is negative"))
    };
    let n_atoms = count(0, "NATOM")?;
    let n_types = count(1, "NTYPES")?;
    let n_residues = count(11, "NRES")?;
    let ifbox = pointers[27];

    let per_atom = |flag: &str, values: Vec<f64>| -> Result<Vec<f64>, String> {
        if values.len() < n_atoms {
            return Err(format!(
                "{flag} has {} entries, expected {n_atoms}",
                values.len()
            ));
        }
        Ok(values)
    };
    let names = p.strings("ATOM_NAME", 4)?;
    if names.len() < n_atoms {
        return Err(format!(
            "ATOM_NAME has {} entries, expected {n_atoms}",
            names.len()
        ));
    }
    let charges = per_atom("CHARGE", p.floats("CHARGE")?)?;
    let type_index = p.integers("ATOM_TYPE_INDEX")?;
    if type_index.len() < n_atoms {
        return Err("ATOM_TYPE_INDEX too short".into());
    }
    let masses = per_atom(
        "MASS",
        p.floats("MASS").unwrap_or_else(|_| vec![0.0; n_atoms]),
    )?;
    let radii = per_atom(
        "RADII",
        p.floats("RADII").unwrap_or_else(|_| vec![0.0; n_atoms]),
    )?;
    let screen = per_atom(
        "SCREEN",
        p.floats("SCREEN").unwrap_or_else(|_| vec![0.0; n_atoms]),
    )?;
    let amber_types = p
        .strings("AMBER_ATOM_TYPE", 4)
        .unwrap_or_else(|_| vec![String::new(); n_atoms]);
    // Old prmtops lack ATOMIC_NUMBER: fall back to the element of nearest mass.
    let atomic_numbers: Vec<i32> = match p.integers("ATOMIC_NUMBER") {
        Ok(z) => z.into_iter().map(|z| z as i32).collect(),
        Err(_) => masses.iter().map(|&m| element_from_mass(m)).collect(),
    };

    let labels = p.strings("RESIDUE_LABEL", 4)?;
    let res_ptr = p.integers("RESIDUE_POINTER")?;
    if labels.len() < n_residues || res_ptr.len() < n_residues {
        return Err("RESIDUE_LABEL/RESIDUE_POINTER too short".into());
    }

    let mut b = TopologyBuilder::new(p.title().trim());
    b.set_lj_table(read_lj_table(&p, n_types)?);
    if let Ok(lines) = p.lines("RADIUS_SET") {
        let label = lines.join(" ");
        let trimmed = label.trim();
        if !trimmed.is_empty() {
            b.set_radius_set_label(trimmed);
        }
    }

    let mut names_iter = names.into_iter();
    let mut amber_types_iter = amber_types.into_iter();
    let mut next_residue = 0;
    for i in 0..n_atoms {
        while next_residue < n_residues && res_ptr[next_residue] - 1 == i as i64 {
            b.add_residue(&labels[next_residue]);
            next_residue += 1;
        }
        let t = type_index[i];
        if t < 1 {
            return Err(format!("Invalid ATOM_TYPE_INDEX at atom {i}: {t}"));
        }
        b.add_atom(Atom {
            name: names_iter.next().unwrap(),
            amber_type: amber_types_iter.next().unwrap_or_default(),
            lj_type: (t - 1) as usize,
            charge: charges[i] / AMBER_CHARGE_FACTOR,
            atomic_number: atomic_numbers.get(i).copied().unwrap_or(0),
            mass: masses[i],
            radius: radii[i],
            screen: screen[i],
        });
    }
    if next_residue != n_residues {
        return Err("RESIDUE_POINTER is not increasing within the atoms".into());
    }

    // Bonds.
    let k = p.floats("BOND_FORCE_CONSTANT").unwrap_or_default();
    let r0 = p.floats("BOND_EQUIL_VALUE").unwrap_or_default();
    for (k, r0) in k.into_iter().zip(r0) {
        b.add_bond_type(BondType { k, r0 });
    }
    for flag in ["BONDS_INC_HYDROGEN", "BONDS_WITHOUT_HYDROGEN"] {
        for r in p.records::<3>(flag)? {
            b.add_bond(Bond {
                i: atom_index(r[0])?,
                j: atom_index(r[1])?,
                ty: type_ref(r[2], flag)?,
            });
        }
    }

    // Angles.
    let k = p.floats("ANGLE_FORCE_CONSTANT").unwrap_or_default();
    let theta0 = p.floats("ANGLE_EQUIL_VALUE").unwrap_or_default();
    for (k, theta0) in k.into_iter().zip(theta0) {
        b.add_angle_type(AngleType { k, theta0 });
    }
    for flag in ["ANGLES_INC_HYDROGEN", "ANGLES_WITHOUT_HYDROGEN"] {
        for r in p.records::<4>(flag)? {
            b.add_angle(Angle {
                i: atom_index(r[0])?,
                j: atom_index(r[1])?,
                k: atom_index(r[2])?,
                ty: type_ref(r[3], flag)?,
            });
        }
    }

    // Dihedrals: negative k → no 1-4 pair; negative l → improper.
    let k = p.floats("DIHEDRAL_FORCE_CONSTANT").unwrap_or_default();
    let n = p.floats("DIHEDRAL_PERIODICITY").unwrap_or_default();
    let phase = p.floats("DIHEDRAL_PHASE").unwrap_or_default();
    let scee = p.floats("SCEE_SCALE_FACTOR").unwrap_or_default();
    let scnb = p.floats("SCNB_SCALE_FACTOR").unwrap_or_default();
    if n.len() != k.len() || phase.len() != k.len() {
        return Err("DIHEDRAL_* parameter sections differ in length".into());
    }
    for t in 0..k.len() {
        b.add_dihedral_type(DihedralType {
            k: k[t],
            periodicity: n[t],
            phase: phase[t],
            scee: scee.get(t).copied().unwrap_or(1.2),
            scnb: scnb.get(t).copied().unwrap_or(2.0),
        });
    }
    for flag in ["DIHEDRALS_INC_HYDROGEN", "DIHEDRALS_WITHOUT_HYDROGEN"] {
        for r in p.records::<5>(flag)? {
            b.add_dihedral(Dihedral {
                i: atom_index(r[0])?,
                j: atom_index(r[1])?,
                k: atom_index(r[2].abs())?,
                l: atom_index(r[3].abs())?,
                ty: type_ref(r[4], flag)?,
                improper: r[3] < 0,
                calc_14: r[2] >= 0 && r[3] >= 0,
            });
        }
    }

    read_cmap(&p, &mut b)?;

    if ifbox > 0 {
        b.set_box(Some(read_box(&p, pointers.get(30).copied().unwrap_or(0))?));
    }

    b.build()
}

/// The LJ table, with NONBONDED_PARM_INDEX made 0-based. 10-12 H-bond
/// terms (negative indices) are not supported.
fn read_lj_table(p: &Sections, n_types: usize) -> Result<LjTable, String> {
    let acoef = p.floats("LENNARD_JONES_ACOEF")?;
    let bcoef = p.floats("LENNARD_JONES_BCOEF")?;
    let index = p.integers("NONBONDED_PARM_INDEX")?;
    if index.len() < n_types * n_types {
        return Err("NONBONDED_PARM_INDEX too short".into());
    }
    let pair_index = index[..n_types * n_types]
        .iter()
        .map(|&x| {
            if x < 1 {
                Err(format!(
                    "NONBONDED_PARM_INDEX {x}: 10-12 H-bond terms are not supported"
                ))
            } else {
                Ok((x - 1) as usize)
            }
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(LjTable::new(n_types, pair_index, acoef, bcoef))
}

fn read_box(p: &Sections, num_extra_points: i64) -> Result<BoxInfo, String> {
    let sp = p.integers("SOLVENT_POINTERS")?;
    let apm = p.integers("ATOMS_PER_MOLECULE")?;
    let dims = p.floats("BOX_DIMENSIONS")?;
    if sp.len() < 3 || dims.len() < 4 {
        return Err("SOLVENT_POINTERS or BOX_DIMENSIONS too short".into());
    }
    Ok(BoxInfo {
        beta: dims[0],
        dimensions: [dims[1], dims[2], dims[3]],
        last_solute_residue: sp[0] as usize,
        atoms_per_molecule: apm.into_iter().map(|n| n as usize).collect(),
        first_solvent_molecule: sp[2] as usize,
        num_extra_points: num_extra_points.max(0) as usize,
    })
}

/// Read the AMBER `CMAP_*` sections, if present.
fn read_cmap(p: &Sections<'_>, b: &mut TopologyBuilder) -> Result<(), String> {
    let Ok(count) = p.integers("CMAP_COUNT") else {
        return Ok(());
    };
    let n_grids = *count.get(1).ok_or("CMAP_COUNT needs two values")? as usize;
    let resolutions = p.integers("CMAP_RESOLUTION")?;
    if resolutions.len() != n_grids {
        return Err(format!(
            "CMAP_RESOLUTION has {} entries, expected {n_grids}",
            resolutions.len()
        ));
    }
    for (i, &res) in resolutions.iter().enumerate() {
        let flag = format!("CMAP_PARAMETER_{:02}", i + 1);
        b.add_cmap_grid(CmapGrid {
            title: p
                .comments
                .get(flag.as_str())
                .copied()
                .unwrap_or_default()
                .to_string(),
            resolution: res as usize,
            values: p.floats(&flag)?,
        });
    }
    for r in p.records::<6>("CMAP_INDEX")? {
        b.add_cmap(CmapTerm {
            atoms: [0, 1, 2, 3, 4].map(|k| (r[k] - 1).max(0) as usize),
            grid: type_ref(r[5], "CMAP_INDEX")?,
        });
    }
    Ok(())
}

/// A coordinate-array index (`3 × atom`) to an atom index.
fn atom_index(x: i64) -> Result<usize, String> {
    if x < 0 || x % 3 != 0 {
        return Err(format!("invalid coordinate index {x}"));
    }
    Ok((x / 3) as usize)
}

/// A 1-based parameter reference to a 0-based index.
fn type_ref(x: i64, flag: &str) -> Result<usize, String> {
    if x < 1 {
        return Err(format!("{flag}: invalid parameter index {x}"));
    }
    Ok((x - 1) as usize)
}

/// The atomic number of the element closest in mass; 0 for massless sites.
fn element_from_mass(mass: f64) -> i32 {
    if mass < 0.5 {
        return 0;
    }
    (1..=55u8)
        .filter_map(element::from_atomic_number)
        .min_by(|a, b| (a.mass - mass).abs().total_cmp(&(b.mass - mass).abs()))
        .map_or(0, |e| e.atomic_number as i32)
}

// ============================================================================
// FLAG/FORMAT sections
// ============================================================================

/// The raw data lines of each `%FLAG` section (borrowing directly from input text).
struct Sections<'a> {
    sections: HashMap<&'a str, Vec<&'a str>>,
    /// First `%COMMENT` line of each section, without the prefix.
    comments: HashMap<&'a str, &'a str>,
}

impl<'a> Sections<'a> {
    fn parse(text: &'a str) -> Self {
        let mut sections = HashMap::with_capacity(48);
        let mut comments = HashMap::new();
        let mut current: Option<(&'a str, Vec<&'a str>)> = None;
        for line in text.lines() {
            if let Some(flag) = line.strip_prefix("%FLAG") {
                if let Some((f, data)) = current.take() {
                    sections.insert(f, data);
                }
                current = Some((flag.trim(), Vec::new()));
            } else if let Some(comment) = line.strip_prefix("%COMMENT") {
                if let Some((f, _)) = &current {
                    comments.entry(*f).or_insert_with(|| comment.trim());
                }
            } else if line.starts_with("%FORMAT") || line.starts_with("%VERSION") {
                continue;
            } else if let Some((_, data)) = &mut current {
                data.push(line);
            }
        }
        if let Some((f, data)) = current {
            sections.insert(f, data);
        }
        Self { sections, comments }
    }

    fn lines(&self, flag: &str) -> Result<&[&'a str], String> {
        self.sections
            .get(flag)
            .map(|v| v.as_slice())
            .ok_or_else(|| format!("Missing section: {}", flag))
    }

    fn title(&self) -> &'a str {
        self.lines("TITLE")
            .ok()
            .and_then(|l| l.first().copied())
            .unwrap_or("")
    }

    fn integers(&self, flag: &str) -> Result<Vec<i64>, String> {
        let lines = self.lines(flag)?;
        let mut out = Vec::with_capacity(lines.len().saturating_mul(10));
        for line in lines {
            for w in line.split_whitespace() {
                out.push(
                    w.parse()
                        .map_err(|e| format!("Failed to parse integer in {}: {}", flag, e))?,
                );
            }
        }
        Ok(out)
    }

    fn floats(&self, flag: &str) -> Result<Vec<f64>, String> {
        let lines = self.lines(flag)?;
        let mut out = Vec::with_capacity(lines.len().saturating_mul(5));
        for line in lines {
            for w in line.split_whitespace() {
                out.push(
                    w.parse()
                        .map_err(|e| format!("Failed to parse float in {}: {}", flag, e))?,
                );
            }
        }
        Ok(out)
    }

    /// Integer records of `N` values; an absent section has none.
    fn records<const N: usize>(&self, flag: &str) -> Result<Vec<[i64; N]>, String> {
        if !self.sections.contains_key(flag) {
            return Ok(Vec::new());
        }
        let values = self.integers(flag)?;
        let (rows, rest) = values.as_chunks::<N>();
        if !rest.is_empty() {
            return Err(format!("{flag} length is not a multiple of {N}"));
        }
        Ok(rows.to_vec())
    }

    /// Fixed-width strings (atom names, residue labels).
    fn strings(&self, flag: &str, width: usize) -> Result<Vec<String>, String> {
        let lines = self.lines(flag)?;
        let per_line = 80 / width.max(1);
        let mut values = Vec::with_capacity(lines.len().saturating_mul(per_line));
        for line in lines {
            let mut pos = 0;
            while pos + width <= line.len() {
                values.push(line[pos..pos + width].trim().to_string());
                pos += width;
            }
            if pos < line.len() {
                let s = line[pos..].trim();
                if !s.is_empty() {
                    values.push(s.to_string());
                }
            }
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::AMBER_CHARGE_FACTOR;
    use crate::units::COULOMB_KCAL_ANGSTROM;

    #[test]
    fn coulomb_constant_is_the_square_of_the_prmtop_charge_factor() {
        assert!((AMBER_CHARGE_FACTOR * AMBER_CHARGE_FACTOR - COULOMB_KCAL_ANGSTROM).abs() < 1e-9);
    }
}
