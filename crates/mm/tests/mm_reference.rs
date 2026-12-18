//! Full-term `rst-mm` energy parity against `sander` across every tleap
//! reference fixture (`crates/tleap/tests/fixtures/*/reference.energies`;
//! ADR 0003, issue #77).
//!
//! Vacuum fixtures (`ntb=0, cut=999.0`) compare all eight MM terms
//! (`BOND`, `ANGLE`, `DIHED`, `CMAP`, `VDWAALS`, `EEL`, `1-4 VDW`, `1-4 EEL`)
//! via [`MmModel::energy`]. Periodic fixtures (`ntb=1`) compare the six
//! topology-local terms (`BOND`, `ANGLE`, `DIHED`, `CMAP`, `1-4 VDW`,
//! `1-4 EEL`) via `rst-mm`'s bonded and minimum-image 1-4 kernels; periodic
//! `VDWAALS` and PME `EEL` are validated in `rst-minimize`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use rst_core::amber::prmtop::parse_prmtop;
use rst_core::mol2::parse_mol2_file;
use rst_core::pdb::parse_pdb;
use rst_core::topology::Topology;
use rst_mm::{bonded::bonded_energy, nonbonded::pairs_14, MmModel};

struct Fixture {
    name: String,
    topology: Topology,
    coords: Vec<[f64; 3]>,
    box_dims: Option<[f64; 3]>,
    periodic: bool,
    energies: BTreeMap<String, f64>,
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../tleap/tests/fixtures")
}

fn parse_reference_energies(path: &Path) -> (bool, BTreeMap<String, f64>) {
    let text = std::fs::read_to_string(path).expect("read reference.energies");
    let mut periodic = false;
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            if trimmed.contains("ntb=1") || trimmed.contains("ntb=2") {
                periodic = true;
            }
            continue;
        }
        if let Some((name, val)) = trimmed.split_once('=') {
            let v: f64 = val.trim().parse().unwrap_or_else(|e| {
                panic!("bad float in {} line {trimmed:?}: {e}", path.display())
            });
            map.insert(name.trim().to_string(), v);
        }
    }
    (periodic, map)
}

fn load_fixture(dir: &Path) -> Fixture {
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    let topology = parse_prmtop(dir.join("reference.prmtop")).expect("parse reference.prmtop");
    let (periodic, energies) = parse_reference_energies(&dir.join("reference.energies"));

    let entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();

    let (coords, box_dims) = if let Some(pdb_path) = entries
        .iter()
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("pdb"))
    {
        let pdb_text = std::fs::read_to_string(pdb_path).expect("read fixture pdb");
        let pdb = parse_pdb(&pdb_text).expect("parse fixture pdb");
        let coords: Vec<[f64; 3]> = pdb.atoms.iter().map(|a| a.position).collect();
        let box_dims = pdb.unit_cell.map(|c| [c.a, c.b, c.c]);
        (coords, box_dims)
    } else if let Some(mol2_path) = entries
        .iter()
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("mol2"))
    {
        let mol = parse_mol2_file(mol2_path).expect("parse fixture mol2");
        let coords: Vec<[f64; 3]> = mol.atoms.iter().map(|a| a.position).collect();
        (coords, None)
    } else {
        panic!("no .pdb or .mol2 structure file found in {}", dir.display());
    };

    assert_eq!(
        coords.len(),
        topology.n_atoms(),
        "{name}: coordinate count {} != topology atom count {}",
        coords.len(),
        topology.n_atoms()
    );

    Fixture {
        name,
        topology,
        coords,
        box_dims,
        periodic,
        energies,
    }
}

fn all_fixtures() -> Vec<Fixture> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(fixtures_dir())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir() && p.join("reference.energies").is_file())
        .collect();
    dirs.sort();
    dirs.iter().map(|d| load_fixture(d)).collect()
}

fn check_term(mismatches: &mut Vec<String>, fixture: &str, term: &str, got: f64, want: f64) {
    let tol = 1e-3 + 1e-6 * want.abs();
    let diff = (got - want).abs();
    if diff > tol {
        mismatches.push(format!(
            "{fixture} {term}: got {got:.6}, sander {want:.6} (diff {diff:.6} > tol {tol:.6})"
        ));
    }
}

struct EnergyRecord {
    fixture: String,
    n_atoms: usize,
    terms: Vec<(&'static str, f64, f64)>,
}

fn export_mm_energies_json(filename: &str, periodic: bool, records: &[EnergyRecord]) {
    let Some(dir) = std::env::var_os("RST_VALIDATION_OUT") else {
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).expect("create RST_VALIDATION_OUT directory");

    let mut out = format!("{{\n  \"periodic\": {periodic},\n  \"fixtures\": [\n");
    for (i, rec) in records.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        let _ = writeln!(out, "    {{");
        let _ = writeln!(out, "      \"name\": {:?},", rec.fixture);
        let _ = writeln!(out, "      \"n_atoms\": {},", rec.n_atoms);
        out.push_str("      \"terms\": [\n");
        for (j, &(term, rst, sander)) in rec.terms.iter().enumerate() {
            if j > 0 {
                out.push_str(",\n");
            }
            let _ = write!(
                out,
                "        {{\"term\": {term:?}, \"rst\": {rst}, \"sander\": {sander}}}"
            );
        }
        out.push_str("\n      ]\n    }");
    }
    out.push_str("\n  ]\n}\n");
    std::fs::write(dir.join(filename), out).expect("write mm energies validation JSON");
}

#[test]
fn vacuum_fixtures_match_sander_on_every_mm_term() {
    let fixtures: Vec<Fixture> = all_fixtures().into_iter().filter(|f| !f.periodic).collect();
    assert!(
        fixtures.len() >= 4,
        "expected at least 4 vacuum tleap fixtures, found {}",
        fixtures.len()
    );

    let mut mismatches = Vec::new();
    let mut records = Vec::with_capacity(fixtures.len());
    for f in &fixtures {
        let model = MmModel::new(&f.topology);
        let e = model.energy(&f.topology, &f.coords);

        // Verify energy_forces agrees with energy within floating-point rounding
        // (distinct SIMD energy-only vs energy+forces kernels may differ by ~1 ULP).
        let mut forces = vec![[0.0; 3]; f.coords.len()];
        let ef = model.energy_forces(&f.topology, &f.coords, &mut forces);
        for (label, a, b) in [
            ("bond", e.bond, ef.bond),
            ("angle", e.angle, ef.angle),
            ("dihedral", e.dihedral, ef.dihedral),
            ("cmap", e.cmap, ef.cmap),
            ("vdw", e.vdw, ef.vdw),
            ("elec", e.elec, ef.elec),
            ("vdw_14", e.vdw_14, ef.vdw_14),
            ("elec_14", e.elec_14, ef.elec_14),
        ] {
            let tol = 1e-11 * a.abs().max(b.abs()).max(1.0);
            assert!(
                (a - b).abs() <= tol,
                "{}: energy.{label} ({a}) != energy_forces.{label} ({b}) (diff={}, tol={tol})",
                f.name,
                (a - b).abs()
            );
        }

        let checks = [
            ("BOND", e.bond),
            ("ANGLE", e.angle),
            ("DIHED", e.dihedral),
            ("VDWAALS", e.vdw),
            ("EEL", e.elec),
            ("1-4 VDW", e.vdw_14),
            ("1-4 EEL", e.elec_14),
        ];
        let mut terms = Vec::with_capacity(8);
        for (term, got) in checks {
            let want = *f
                .energies
                .get(term)
                .unwrap_or_else(|| panic!("{}: missing {term} in reference.energies", f.name));
            check_term(&mut mismatches, &f.name, term, got, want);
            terms.push((term, got, want));
        }
        let want_cmap = f.energies.get("CMAP").copied().unwrap_or(0.0);
        check_term(&mut mismatches, &f.name, "CMAP", e.cmap, want_cmap);
        terms.push(("CMAP", e.cmap, want_cmap));
        records.push(EnergyRecord {
            fixture: f.name.clone(),
            n_atoms: f.topology.n_atoms(),
            terms,
        });
    }
    export_mm_energies_json("mm_energies_vacuum.json", false, &records);
    assert!(
        mismatches.is_empty(),
        "vacuum MM mismatches:\n{}",
        mismatches.join("\n")
    );
}

/// Place 4-point water extra points (`EPW`, `atomic_number == 0`) on their
/// exact bisector frame `r_O + r0 * unit((r_H1 - r_O) + (r_H2 - r_O))`.
///
/// `sander`'s `init_extra_pts` projects `EPW` onto this frame before
/// evaluating single-point energies, eliminating the 3-decimal PDB rounding
/// residual in the `O-EPW` bond distance (`k = 553 kcal/(mol*A^2)`).
fn project_water_extra_points(topology: &Topology, coords: &mut [[f64; 3]]) {
    let bond_types = topology.bond_types();
    let z = topology.atomic_numbers();
    let masses = topology.masses();
    let n = topology.n_atoms();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in topology.bonds() {
        adj[b.i].push(b.j);
        adj[b.j].push(b.i);
    }
    for b in topology.bonds() {
        let (o_idx, ep_idx) = if z[b.j] == 0 && masses[b.j] == 0.0 {
            (b.i, b.j)
        } else if z[b.i] == 0 && masses[b.i] == 0.0 {
            (b.j, b.i)
        } else {
            continue;
        };
        let r0 = bond_types[b.ty].r0;
        let hs: Vec<usize> = adj[o_idx]
            .iter()
            .copied()
            .filter(|&nb| nb != ep_idx && z[nb] == 1)
            .collect();
        if hs.len() == 2 {
            let o = coords[o_idx];
            let h1 = coords[hs[0]];
            let h2 = coords[hs[1]];
            let bx = (h1[0] - o[0]) + (h2[0] - o[0]);
            let by = (h1[1] - o[1]) + (h2[1] - o[1]);
            let bz = (h1[2] - o[2]) + (h2[2] - o[2]);
            let norm = (bx * bx + by * by + bz * bz).sqrt();
            if norm > 1e-12 {
                let s = r0 / norm;
                coords[ep_idx] = [o[0] + bx * s, o[1] + by * s, o[2] + bz * s];
            }
        }
    }
}

#[test]
fn periodic_fixtures_match_sander_on_bonded_and_14_terms() {
    let fixtures: Vec<Fixture> = all_fixtures().into_iter().filter(|f| f.periodic).collect();
    assert!(
        fixtures.len() >= 3,
        "expected at least 3 periodic tleap fixtures, found {}",
        fixtures.len()
    );

    let mut mismatches = Vec::new();
    let mut records = Vec::with_capacity(fixtures.len());
    for f in &fixtures {
        let box_dims = f
            .box_dims
            .unwrap_or_else(|| panic!("{}: periodic fixture missing CRYST1 box", f.name));
        let mut coords = f.coords.clone();
        project_water_extra_points(&f.topology, &mut coords);
        let model = MmModel::new(&f.topology);
        let bonded = bonded_energy(&f.topology, &model, &coords, None);
        let (vdw_14, elec_14) = pairs_14(&f.topology, &model, &coords, Some(&box_dims), None);

        let checks = [
            ("BOND", bonded.bond),
            ("ANGLE", bonded.angle),
            ("DIHED", bonded.dihedral),
            ("1-4 VDW", vdw_14),
            ("1-4 EEL", elec_14),
        ];
        let mut terms = Vec::with_capacity(6);
        for (term, got) in checks {
            let want = *f
                .energies
                .get(term)
                .unwrap_or_else(|| panic!("{}: missing {term} in reference.energies", f.name));
            check_term(&mut mismatches, &f.name, term, got, want);
            terms.push((term, got, want));
        }
        let want_cmap = f.energies.get("CMAP").copied().unwrap_or(0.0);
        check_term(&mut mismatches, &f.name, "CMAP", bonded.cmap, want_cmap);
        terms.push(("CMAP", bonded.cmap, want_cmap));
        records.push(EnergyRecord {
            fixture: f.name.clone(),
            n_atoms: f.topology.n_atoms(),
            terms,
        });
    }
    export_mm_energies_json("mm_energies_periodic.json", true, &records);
    assert!(
        mismatches.is_empty(),
        "periodic bonded/1-4 MM mismatches:\n{}",
        mismatches.join("\n")
    );
}
