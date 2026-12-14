//! AMBER prmtop (topology) file writer.
//!
//! Serialises a [`Topology`] as an AMBER7-format prmtop readable by sander,
//! ParmEd, cpptraj and [`super::prmtop`]. All of the format's encoding lives
//! here: 1-based indices, coordinate-array (×3) atom indices, the
//! hydrogen/heavy split of bonded terms, sign flags on dihedral atoms, and
//! charges scaled by [`AMBER_CHARGE_FACTOR`].
//!
//! # Format overview
//!
//! The prmtop file consists of a `%VERSION` header followed by a series of
//! `%FLAG` / `%FORMAT` / data sections. Integer sections use `(10I8)`,
//! float sections use `(5E16.8)`, and string sections use `(20a4)` or
//! `(1a80)`.

use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::Path;

use super::prmtop::AMBER_CHARGE_FACTOR;
use crate::topology::{Dihedral, Topology};

/// Write a prmtop file to disk.
pub fn write_prmtop(top: &Topology, path: &Path) -> Result<(), String> {
    let content = write_prmtop_string(top)?;
    fs::write(path, content).map_err(|e| format!("Failed to write prmtop file: {}", e))
}

/// The bonded-term arrays in prmtop encoding, split by hydrogen content.
#[derive(Default)]
struct Encoded {
    bonds_h: Vec<i32>,
    bonds: Vec<i32>,
    angles_h: Vec<i32>,
    angles: Vec<i32>,
    dihedrals_h: Vec<i32>,
    dihedrals: Vec<i32>,
}

impl Encoded {
    fn new(top: &Topology) -> Result<Self, String> {
        let z = top.atomic_numbers();
        let has_h = |atoms: &[usize]| atoms.iter().any(|&a| z[a] == 1);
        let c = |a: usize| (a * 3) as i32;
        let mut e = Encoded::default();
        for b in top.bonds() {
            let list = if has_h(&[b.i, b.j]) {
                &mut e.bonds_h
            } else {
                &mut e.bonds
            };
            list.extend([c(b.i), c(b.j), b.ty as i32 + 1]);
        }
        for a in top.angles() {
            let list = if has_h(&[a.i, a.j, a.k]) {
                &mut e.angles_h
            } else {
                &mut e.angles
            };
            list.extend([c(a.i), c(a.j), c(a.k), a.ty as i32 + 1]);
        }
        for d in top.dihedrals() {
            let [i, j, k, l] = sign_encodable(d, top.dihedral_types()[d.ty].phase)?;
            let ak = if d.calc_14 { c(k) } else { -c(k) };
            let al = if d.improper { -c(l) } else { c(l) };
            let list = if has_h(&[i, j, k, l]) {
                &mut e.dihedrals_h
            } else {
                &mut e.dihedrals
            };
            list.extend([c(i), c(j), ak, al, d.ty as i32 + 1]);
        }
        Ok(e)
    }
}

/// The dihedral's atoms in an order where no atom that must carry a sign
/// flag (k when there is no 1-4 pair, l for an improper) is atom 0, which
/// has no sign. A proper torsion may be reversed; an improper may swap its
/// outer atoms i and l, as tleap does, but only when its phase is 0 or π:
/// the swap negates φ, and cos(nφ - phase) is even in φ only then.
fn sign_encodable(d: &Dihedral, phase: f64) -> Result<[usize; 4], String> {
    let needs_sign =
        |k: usize, l: usize| (!d.improper && !d.calc_14 && k == 0) || (d.improper && l == 0);
    let forward = [d.i, d.j, d.k, d.l];
    if !needs_sign(forward[2], forward[3]) {
        return Ok(forward);
    }
    let even_in_phi = (phase.sin()).abs() < 1e-6;
    let other = if d.improper {
        even_in_phi.then_some([d.l, d.j, d.k, d.i])
    } else {
        Some([d.l, d.k, d.j, d.i])
    };
    other
        .filter(|q| !needs_sign(q[2], q[3]))
        .ok_or_else(|| format!("dihedral {d:?} cannot be written: atom 0 needs a sign flag"))
}

/// Write a prmtop to a `String`.
pub fn write_prmtop_string(top: &Topology) -> Result<String, String> {
    let enc = Encoded::new(top)?;
    let n_atoms = top.n_atoms();
    let mut out = String::with_capacity(n_atoms * 120);

    out.push_str("%VERSION  VERSION_STAMP = V0001.000  DATE = 01/01/00  00:00:00\n");

    write_flag_format(&mut out, "TITLE", "20a4");
    write_title_line(&mut out, top.title());

    write_integer_section(&mut out, "POINTERS", &build_pointers(top, &enc));

    write_string_section(&mut out, "ATOM_NAME", &strs(top.atom_names()), 4);
    let charges: Vec<f64> = top
        .charges()
        .iter()
        .map(|&q| q * AMBER_CHARGE_FACTOR)
        .collect();
    write_float_section(&mut out, "CHARGE", &charges);
    write_integer_section(&mut out, "ATOMIC_NUMBER", top.atomic_numbers());
    write_float_section(&mut out, "MASS", top.masses());
    write_integer_section(&mut out, "ATOM_TYPE_INDEX", &one_based(top.lj_types()));

    // Exclusions: each atom's higher partners, or a single 0 placeholder.
    let mut num_excluded = Vec::with_capacity(n_atoms);
    let mut excluded = Vec::new();
    for i in 0..n_atoms {
        let partners = top.excluded_partners(i);
        if partners.is_empty() {
            num_excluded.push(1);
            excluded.push(0);
        } else {
            num_excluded.push(partners.len() as i32);
            excluded.extend(one_based(partners));
        }
    }
    write_integer_section(&mut out, "NUMBER_EXCLUDED_ATOMS", &num_excluded);

    let lj = top.lj_table();
    write_integer_section(
        &mut out,
        "NONBONDED_PARM_INDEX",
        &one_based(lj.pair_index()),
    );
    write_string_section(&mut out, "RESIDUE_LABEL", &strs(top.residue_labels()), 4);
    write_integer_section(
        &mut out,
        "RESIDUE_POINTER",
        &one_based(top.residue_starts()),
    );

    let bt = top.bond_types();
    write_float_section(&mut out, "BOND_FORCE_CONSTANT", &field(bt, |t| t.k));
    write_float_section(&mut out, "BOND_EQUIL_VALUE", &field(bt, |t| t.r0));
    let at = top.angle_types();
    write_float_section(&mut out, "ANGLE_FORCE_CONSTANT", &field(at, |t| t.k));
    write_float_section(&mut out, "ANGLE_EQUIL_VALUE", &field(at, |t| t.theta0));
    let dt = top.dihedral_types();
    write_float_section(&mut out, "DIHEDRAL_FORCE_CONSTANT", &field(dt, |t| t.k));
    write_float_section(
        &mut out,
        "DIHEDRAL_PERIODICITY",
        &field(dt, |t| t.periodicity),
    );
    write_float_section(&mut out, "DIHEDRAL_PHASE", &field(dt, |t| t.phase));
    write_float_section(&mut out, "SCEE_SCALE_FACTOR", &field(dt, |t| t.scee));
    write_float_section(&mut out, "SCNB_SCALE_FACTOR", &field(dt, |t| t.scnb));

    // SOLTY is unused, but sander and ParmEd require NATYP entries.
    write_float_section(&mut out, "SOLTY", &vec![0.0; lj.n_types()]);
    write_float_section(&mut out, "LENNARD_JONES_ACOEF", lj.acoef());
    write_float_section(&mut out, "LENNARD_JONES_BCOEF", lj.bcoef());

    write_integer_section(&mut out, "BONDS_INC_HYDROGEN", &enc.bonds_h);
    write_integer_section(&mut out, "BONDS_WITHOUT_HYDROGEN", &enc.bonds);
    write_integer_section(&mut out, "ANGLES_INC_HYDROGEN", &enc.angles_h);
    write_integer_section(&mut out, "ANGLES_WITHOUT_HYDROGEN", &enc.angles);
    write_integer_section(&mut out, "DIHEDRALS_INC_HYDROGEN", &enc.dihedrals_h);
    write_integer_section(&mut out, "DIHEDRALS_WITHOUT_HYDROGEN", &enc.dihedrals);
    write_integer_section(&mut out, "EXCLUDED_ATOMS_LIST", &excluded);

    write_float_section(&mut out, "HBOND_ACOEF", &[]);
    write_float_section(&mut out, "HBOND_BCOEF", &[]);
    write_float_section(&mut out, "HBCUT", &[]);

    write_string_section(&mut out, "AMBER_ATOM_TYPE", &strs(top.amber_types()), 4);
    write_string_section(
        &mut out,
        "TREE_CHAIN_CLASSIFICATION",
        &vec!["BLA"; n_atoms],
        4,
    );
    let zeros: Vec<i32> = vec![0; n_atoms];
    write_integer_section(&mut out, "JOIN_ARRAY", &zeros);
    write_integer_section(&mut out, "IROTAT", &zeros);

    if let Some(b) = top.box_info() {
        let solvent_pointers = [
            b.last_solute_residue as i32,
            b.atoms_per_molecule.len() as i32,
            b.first_solvent_molecule as i32,
        ];
        write_integer_section(&mut out, "SOLVENT_POINTERS", &solvent_pointers);
        let apm: Vec<i32> = b.atoms_per_molecule.iter().map(|&n| n as i32).collect();
        write_integer_section(&mut out, "ATOMS_PER_MOLECULE", &apm);
        let dims = [b.beta, b.dimensions[0], b.dimensions[1], b.dimensions[2]];
        write_float_section(&mut out, "BOX_DIMENSIONS", &dims);
    }

    write_flag_format(&mut out, "RADIUS_SET", "1a80");
    let _ = writeln!(out, "{:<80}", top.radius_set_label());
    write_float_section(&mut out, "RADII", top.radii());
    write_float_section(&mut out, "SCREEN", top.screen());
    write_integer_section(&mut out, "IPOL", &[0]);

    if !top.cmaps().is_empty() {
        write_cmap_sections(&mut out, top);
    }
    Ok(out)
}

fn strs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

fn one_based(v: &[usize]) -> Vec<i32> {
    v.iter().map(|&x| x as i32 + 1).collect()
}

fn field<T>(v: &[T], f: impl Fn(&T) -> f64) -> Vec<f64> {
    v.iter().map(f).collect()
}

/// The 31-element POINTERS array.
fn build_pointers(top: &Topology, enc: &Encoded) -> Vec<i32> {
    let n_types = top.lj_table().n_types() as i32;
    let nbonh = (enc.bonds_h.len() / 3) as i32;
    let mbona = (enc.bonds.len() / 3) as i32;
    let ntheth = (enc.angles_h.len() / 4) as i32;
    let mtheta = (enc.angles.len() / 4) as i32;
    let nphih = (enc.dihedrals_h.len() / 5) as i32;
    let mphia = (enc.dihedrals.len() / 5) as i32;
    let nnb: i32 = (0..top.n_atoms())
        .map(|i| top.excluded_partners(i).len().max(1) as i32)
        .sum();
    let ifbox = top.box_info().is_some() as i32;
    let nmxrs = (0..top.n_residues())
        .map(|r| top.residue_range(r).len())
        .max()
        .unwrap_or(0) as i32;
    let numextra = top.box_info().map_or(0, |b| b.num_extra_points as i32);

    vec![
        top.n_atoms() as i32,              // [0]  NATOM
        n_types,                           // [1]  NTYPES
        nbonh,                             // [2]  NBONH
        mbona,                             // [3]  MBONA
        ntheth,                            // [4]  NTHETH
        mtheta,                            // [5]  MTHETA
        nphih,                             // [6]  NPHIH
        mphia,                             // [7]  MPHIA
        0,                                 // [8]  NHPARM
        0,                                 // [9]  NPARM
        nnb,                               // [10] NNB
        top.n_residues() as i32,           // [11] NRES
        mbona,                             // [12] NBONA
        mtheta,                            // [13] NTHETA
        mphia,                             // [14] NPHIA
        top.bond_types().len() as i32,     // [15] NUMBND
        top.angle_types().len() as i32,    // [16] NUMANG
        top.dihedral_types().len() as i32, // [17] NPTRA
        n_types,                           // [18] NATYP
        0,                                 // [19] NPHB
        0,                                 // [20] IFPERT
        0,                                 // [21] NBPER
        0,                                 // [22] NGPER
        0,                                 // [23] NDPER
        0,                                 // [24] MBPER
        0,                                 // [25] MGPER
        0,                                 // [26] MDPER
        ifbox,                             // [27] IFBOX
        nmxrs,                             // [28] NMXRS
        0,                                 // [29] IFCAP
        numextra,                          // [30] NUMEXTRA
    ]
}

// ============================================================================
// Section Writers
// ============================================================================

/// Write the AMBER `CMAP_*` sections in the layout tleap uses.
fn write_cmap_sections(out: &mut String, top: &Topology) {
    let counts = [top.cmaps().len() as i32, top.cmap_grids().len() as i32];
    write_fixed_int_section(out, "CMAP_COUNT", &counts, 2, 8);
    let resolutions: Vec<i32> = top
        .cmap_grids()
        .iter()
        .map(|g| g.resolution as i32)
        .collect();
    write_fixed_int_section(out, "CMAP_RESOLUTION", &resolutions, 20, 4);
    for (i, grid) in top.cmap_grids().iter().enumerate() {
        let _ = writeln!(out, "%FLAG CMAP_PARAMETER_{:02}", i + 1);
        let _ = writeln!(out, "%COMMENT  {}", grid.title);
        let _ = writeln!(out, "%FORMAT(8F9.5)");
        for row in grid.values.chunks(8) {
            for v in row {
                let _ = write!(out, "{v:9.5}");
            }
            out.push('\n');
        }
    }
    let index: Vec<i32> = top
        .cmaps()
        .iter()
        .flat_map(|t| {
            let [a, b, c, d, e] = t.atoms.map(|x| x as i32 + 1);
            [a, b, c, d, e, t.grid as i32 + 1]
        })
        .collect();
    write_fixed_int_section(out, "CMAP_INDEX", &index, 6, 8);
}

/// Write a `%FLAG` and `%FORMAT` header pair.
fn write_flag_format(out: &mut String, flag: &str, format: &str) {
    debug_assert!(
        !format.starts_with('(') && !format.ends_with(')'),
        "write_flag_format adds parentheses itself; got {format:?} for {flag}"
    );
    let _ = writeln!(out, "%FLAG {}", flag);
    let _ = writeln!(out, "%FORMAT({})", format);
}

/// Write an integer section with `per_line` values of `width` characters.
fn write_fixed_int_section(
    out: &mut String,
    flag: &str,
    values: &[i32],
    per_line: usize,
    width: usize,
) {
    write_flag_format(out, flag, &format!("{per_line}I{width}"));
    for row in values.chunks(per_line) {
        for v in row {
            let _ = write!(out, "{v:>width$}");
        }
        out.push('\n');
    }
}

/// Write the TITLE data line. The title is written as a single line, padded
/// or truncated to 80 characters, using `(20a4)` format.
fn write_title_line(out: &mut String, title: &str) {
    // Truncate to 80 chars if needed.
    let t = if title.len() > 80 {
        &title[..80]
    } else {
        title
    };
    let _ = writeln!(out, "{:<80}", t);
}

/// Write an integer section in `(10I8)` format.
///
/// Each value is right-justified in an 8-character field, 10 values per line.
/// Empty sections produce a single blank line (AMBER convention).
fn write_integer_section(out: &mut String, flag: &str, values: &[i32]) {
    write_flag_format(out, flag, "10I8");

    if values.is_empty() {
        out.push('\n');
        return;
    }

    for (i, &val) in values.iter().enumerate() {
        let _ = write!(out, "{:>8}", val);
        if (i + 1) % 10 == 0 {
            out.push('\n');
        }
    }
    // Final newline if the last line was not complete.
    if !values.len().is_multiple_of(10) {
        out.push('\n');
    }
}

/// Write a floating-point section in `(5E16.8)` format.
///
/// Each value is formatted as a 16-character scientific notation field
/// (`%16.8E` in Fortran terms), 5 values per line. Empty sections produce
/// a single blank line.
fn write_float_section(out: &mut String, flag: &str, values: &[f64]) {
    write_flag_format(out, flag, "5E16.8");

    if values.is_empty() {
        out.push('\n');
        return;
    }

    for (i, &val) in values.iter().enumerate() {
        write_amber_float(out, val);
        if (i + 1) % 5 == 0 {
            out.push('\n');
        }
    }
    if !values.len().is_multiple_of(5) {
        out.push('\n');
    }
}

/// Write a string section in `(20a4)` format (or similar fixed-width string format).
///
/// Each string is left-justified in a field of `width` characters, 20 per line
/// (for width=4, giving 80 chars per line). Empty sections produce a single
/// blank line.
fn write_string_section(out: &mut String, flag: &str, values: &[&str], width: usize) {
    let items_per_line = 80 / width; // 20 for width=4
    let format_str = format!("{}a{}", items_per_line, width);
    write_flag_format(out, flag, &format_str);

    if values.is_empty() {
        out.push('\n');
        return;
    }

    for (i, &val) in values.iter().enumerate() {
        // Left-justify within the field width. Truncate if longer.
        let truncated = if val.len() > width {
            &val[..width]
        } else {
            val
        };
        let _ = write!(out, "{:<width$}", truncated, width = width);
        if (i + 1) % items_per_line == 0 {
            out.push('\n');
        }
    }
    if !values.len().is_multiple_of(items_per_line) {
        out.push('\n');
    }
}

// ============================================================================
// Float Formatting
// ============================================================================

/// Format a floating-point value in AMBER's `(E16.8)` style.
///
/// AMBER/Fortran scientific notation, right-justified in exactly 16
/// characters: `  1.23456789E+02`, with a signed, at least two-digit
/// exponent. Readers such as sander and ParmEd parse these columns by
/// fixed width, so the field must never be wider.
fn write_amber_float(out: &mut String, val: f64) {
    let raw = format!("{val:.8E}");
    let (mantissa, exp) = raw.split_once('E').expect("E notation");
    let exp: i32 = exp.parse().expect("integer exponent");
    let sign = if exp < 0 { '-' } else { '+' };
    let field = format!("{mantissa}E{sign}{:02}", exp.abs());
    let _ = write!(out, "{field:>16}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amber_floats_are_exactly_16_wide() {
        for (v, want) in [
            (2.04636429, "  2.04636429E+00"),
            (-6.673006259, " -6.67300626E+00"),
            (0.0123, "  1.23000000E-02"),
            (-0.0123, " -1.23000000E-02"),
            (0.0, "  0.00000000E+00"),
            (1.5e-120, " 1.50000000E-120"),
        ] {
            let mut s = String::new();
            write_amber_float(&mut s, v);
            assert_eq!(s, want);
        }
    }

    #[test]
    fn topology_write_prmtop_round_trips_subset_born_radii_and_hmr() {
        use crate::amber::prmtop::parse_prmtop;
        use crate::topology::{
            Atom, Bond, BondType, BornRadiiSet, LjTable, TopologyBuilder, DEFAULT_HMR_MASS,
        };

        let mut b = TopologyBuilder::new("roundtrip");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.9, 0.1)]));
        let bt = b.add_bond_type(BondType { k: 300.0, r0: 1.0 });

        b.add_residue("ARG");
        let ne = b.add_atom(Atom {
            name: "NE".into(),
            amber_type: "N2".into(),
            lj_type: 0,
            charge: -0.5,
            atomic_number: 7,
            mass: 14.01,
            radius: 1.55,
            screen: 0.79,
        });
        let he = b.add_atom(Atom {
            name: "HE".into(),
            amber_type: "H".into(),
            lj_type: 0,
            charge: 0.5,
            atomic_number: 1,
            mass: 1.008,
            radius: 1.30,
            screen: 0.85,
        });
        b.add_bond(Bond {
            i: ne,
            j: he,
            ty: bt,
        });

        b.add_residue("WAT");
        let _ow = b.add_atom(Atom {
            name: "O".into(),
            amber_type: "OW".into(),
            lj_type: 0,
            charge: 0.0,
            atomic_number: 8,
            mass: 16.0,
            radius: 1.5,
            screen: 0.85,
        });

        let top = b.build().unwrap();
        let transformed = top
            .subset(&[0, 1])
            .unwrap()
            .with_born_radii(BornRadiiSet::Mbondi3)
            .repartition_hydrogen_masses(DEFAULT_HMR_MASS, false)
            .unwrap();

        let content = write_prmtop_string(&transformed).unwrap();
        assert!(
            content.contains("%FORMAT(20a4)\n"),
            "TITLE must use %FORMAT(20a4)"
        );
        assert!(
            content.contains("%FORMAT(1a80)\n"),
            "RADIUS_SET must use %FORMAT(1a80)"
        );
        assert!(
            !content.contains("%FORMAT(("),
            "prmtop must not emit double-parenthesized %FORMAT headers"
        );

        let path = std::env::temp_dir().join("rst_topology_write_prmtop_roundtrip.prmtop");
        transformed.write_prmtop(&path).unwrap();
        let reloaded = parse_prmtop(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(reloaded.n_atoms(), 2);
        assert_eq!(
            reloaded.radius_set_label(),
            BornRadiiSet::Mbondi3.prmtop_label()
        );
        assert!((reloaded.radii()[1] - 1.17).abs() < 1e-6);
        assert!((reloaded.screen()[0] - 0.79).abs() < 1e-6);
        assert!((reloaded.masses()[1] - DEFAULT_HMR_MASS).abs() < 1e-6);
        assert!((reloaded.masses()[0] - (14.01 - (DEFAULT_HMR_MASS - 1.008))).abs() < 1e-6);
    }
}
