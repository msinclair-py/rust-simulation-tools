//! AmberTools is the oracle for what we write to a prmtop (ADR 0003).
//!
//! For each fixture we parameterize the committed structure, write a prmtop,
//! and have sander evaluate it. Every energy term must match sander's energy
//! for the tleap reference prmtop, committed as `reference.energies` by the
//! fixture's `regenerate.sh`.
//!
//! Skips when `sander` is not on PATH, unless `RST_REQUIRE_AMBERTOOLS` is set
//! (CI sets it so the check can never silently pass).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use rst_core::amber::inpcrd::write_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::amber::prmtop_writer::write_prmtop;
use rst_core::topology::{BornRadiiSet, DEFAULT_HMR_MASS};
use rst_tleap::{System, SystemBuilder};

type Energies = BTreeMap<String, f64>;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Look up an AmberTools binary on `PATH`, or `None` (skip) unless
/// `RST_REQUIRE_AMBERTOOLS` is set.
fn find_ambertool(name: &str) -> Option<PathBuf> {
    let found = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(name))
            .find(|p| p.is_file())
    });
    if found.is_none() {
        assert!(
            std::env::var_os("RST_REQUIRE_AMBERTOOLS").is_none(),
            "RST_REQUIRE_AMBERTOOLS is set but {name} is not on PATH"
        );
        eprintln!("skipping: {name} not on PATH (AmberTools not installed)");
    }
    found
}

/// `sander` on PATH, or `None` (skip) unless AmberTools is required.
fn sander() -> Option<PathBuf> {
    find_ambertool("sander")
}

/// Python interpreter from the AmberTools environment (co-located with `parmed`).
fn parmed_python() -> Option<PathBuf> {
    let parmed = find_ambertool("parmed")?;
    let bin_dir = parmed.parent()?;
    for candidate in ["python3", "python"] {
        let py = bin_dir.join(candidate);
        if py.is_file() {
            return Some(py);
        }
    }
    // Fall back to the shebang of the `parmed` wrapper script.
    if let Ok(content) = std::fs::read_to_string(&parmed) {
        if let Some(shebang) = content.lines().next().and_then(|l| l.strip_prefix("#!")) {
            let py = PathBuf::from(shebang.trim());
            if py.is_file() {
                return Some(py);
            }
        }
    }
    panic!(
        "found parmed at {} but no python3/python interpreter alongside it",
        parmed.display()
    );
}

const PARMED_DIFF_SCRIPT: &str = r#"
import sys
from parmed.amber import AmberParm

ours_path, ref_path = sys.argv[1], sys.argv[2]
ours = AmberParm(ours_path)
ref = AmberParm(ref_path)

diffs = []

def compare_float_section(name, tol=1e-4):
    a = ours.parm_data.get(name)
    b = ref.parm_data.get(name)
    if (a is None) != (b is None):
        diffs.append(f"{name}: presence mismatch (ours={a is not None}, ref={b is not None})")
        return
    if a is None:
        return
    if len(a) != len(b):
        diffs.append(f"{name}: length mismatch (ours={len(a)}, ref={len(b)})")
        return
    bad = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if abs(x - y) > tol]
    if bad:
        sample = ", ".join(f"[{i}]: {x} vs {y}" for i, x, y in bad[:5])
        diffs.append(f"{name}: {len(bad)} values differ (e.g. {sample})")

def compare_int_section(name):
    a = ours.parm_data.get(name)
    b = ref.parm_data.get(name)
    if (a is None) != (b is None):
        diffs.append(f"{name}: presence mismatch (ours={a is not None}, ref={b is not None})")
        return
    if a is None:
        return
    if list(a) != list(b):
        diffs.append(f"{name}: ours={list(a)[:10]} (len {len(a)}) != ref={list(b)[:10]} (len {len(b)})")

compare_float_section("RADII")
compare_float_section("SCREEN")
compare_int_section("SOLVENT_POINTERS")
compare_int_section("ATOMS_PER_MOLECULE")
compare_float_section("BOX_DIMENSIONS")

def canonical_bonds(bond_list):
    return sorted((min(b.atom1.idx, b.atom2.idx), max(b.atom1.idx, b.atom2.idx)) for b in bond_list)

if canonical_bonds(ours.bonds_inc_h) != canonical_bonds(ref.bonds_inc_h):
    diffs.append(
        f"BONDS_INC_HYDROGEN mismatch: ours={len(ours.bonds_inc_h)}, ref={len(ref.bonds_inc_h)}"
    )
if canonical_bonds(ours.bonds_without_h) != canonical_bonds(ref.bonds_without_h):
    diffs.append(
        f"BONDS_WITHOUT_HYDROGEN mismatch: ours={len(ours.bonds_without_h)}, ref={len(ref.bonds_without_h)}"
    )

def excluded_per_atom(parm):
    counts = parm.parm_data["NUMBER_EXCLUDED_ATOMS"]
    flat = parm.parm_data["EXCLUDED_ATOMS_LIST"]
    per_atom = []
    pos = 0
    for n in counts:
        chunk = flat[pos:pos + n]
        pos += n
        # AMBER writes a single 0 placeholder when an atom has no higher-index exclusions.
        per_atom.append(sorted(x for x in chunk if x != 0))
    return per_atom

excl_ours = excluded_per_atom(ours)
excl_ref = excluded_per_atom(ref)
if excl_ours != excl_ref:
    bad = [(i, a, b) for i, (a, b) in enumerate(zip(excl_ours, excl_ref)) if a != b]
    sample = ", ".join(f"atom {i}: {a} vs {b}" for i, a, b in bad[:5])
    diffs.append(f"EXCLUDED_ATOMS_LIST: {len(bad)} atoms differ (e.g. {sample})")

if diffs:
    print("\n".join(diffs), file=sys.stderr)
    sys.exit(1)
"#;

/// Compare structural prmtop sections against the tleap reference using
/// `parmed.amber.AmberParm`.
fn assert_parmed_sections_match(ours: &Path, reference: &Path) {
    let Some(py) = parmed_python() else { return };
    let output = Command::new(&py)
        .args(["-c", PARMED_DIFF_SCRIPT])
        .arg(ours)
        .arg(reference)
        .output()
        .expect("run parmed section diff");
    assert!(
        output.status.success(),
        "parmed prmtop section diff failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

/// A fresh scratch directory for one test.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rst_oracle_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run a sander single point and return its energy terms.
fn run_sander(sander: &Path, dir: &Path, cntrl: &str) -> Energies {
    std::fs::write(
        dir.join("sp.in"),
        format!("single point\n &cntrl\n  {cntrl},\n /\n"),
    )
    .unwrap();
    let status = Command::new(sander)
        .current_dir(dir)
        .args([
            "-O",
            "-i",
            "sp.in",
            "-p",
            "ours.prmtop",
            "-c",
            "ours.inpcrd",
            "-o",
            "sp.out",
        ])
        .status()
        .expect("run sander");
    let out = std::fs::read_to_string(dir.join("sp.out")).unwrap_or_default();
    assert!(status.success(), "sander failed:\n{out}");
    parse_energies(&out)
}

/// Parse `NAME = value` pairs from the first energy block of a sander
/// output (`1-4 VDW =   23.9254  1-4 EEL = ...`), or from a
/// `reference.energies` file (one pair per line, `#` comments).
fn parse_energies(text: &str) -> Energies {
    let lines: Vec<&str> = match text.find("NSTEP       ENERGY") {
        // Skip the header and value lines, then read until a blank line.
        Some(start) => text[start..]
            .lines()
            .skip(3)
            .take_while(|l| !l.trim().is_empty())
            .collect(),
        None => text.lines().filter(|l| !l.starts_with('#')).collect(),
    };
    let mut energies = Energies::new();
    for line in lines {
        let parts: Vec<&str> = line.split('=').collect();
        let mut name = parts[0].trim().to_string();
        for part in &parts[1..] {
            let mut words = part.split_whitespace();
            let value = words.next().expect("value after '='");
            energies.insert(name, value.parse().expect("numeric energy"));
            name = words.collect::<Vec<_>>().join(" ");
        }
    }
    energies
}

/// Parameterize `system` with `builder`, write prmtop and inpcrd into a scratch
/// directory, and compare sander's energies (with the settings recorded in
/// `reference.energies`) with the fixture's.
fn assert_system_matches_reference(name: &str, builder: &SystemBuilder, system: &System) {
    let fx = fixture(name);
    let topology = builder.parameterize(system, name).unwrap();
    let ref_top = parse_prmtop(fx.join("reference.prmtop")).unwrap();
    assert_eq!(
        (
            topology.atom_names().to_vec(),
            topology.residue_labels().to_vec()
        ),
        (
            ref_top.atom_names().to_vec(),
            ref_top.residue_labels().to_vec()
        ),
        "atoms differ from the tleap reference: fixture out of sync, rerun regenerate.sh"
    );
    let max_q_diff = topology
        .charges()
        .iter()
        .zip(ref_top.charges().iter())
        .enumerate()
        .max_by(|(_, (a1, b1)), (_, (a2, b2))| (*a1 - *b1).abs().total_cmp(&(*a2 - *b2).abs()));
    if let Some((idx, (q_ours, q_ref))) = max_q_diff {
        assert!(
            (q_ours - q_ref).abs() <= 1e-6,
            "{name}: charge mismatch at atom {idx} ({}): ours={q_ours}, ref={q_ref}",
            topology.atom_names()[idx]
        );
    }
    assert_eq!(
        topology.atomic_numbers(),
        ref_top.atomic_numbers(),
        "{name}: atomic_numbers"
    );
    assert_eq!(
        topology.amber_types(),
        ref_top.amber_types(),
        "{name}: amber_types"
    );
    for (i, (m1, m2)) in topology
        .masses()
        .iter()
        .zip(ref_top.masses().iter())
        .enumerate()
    {
        assert!(
            (m1 - m2).abs() <= 1e-3,
            "{name}: mass mismatch at {i} ({}): {m1} vs {m2}",
            topology.atom_names()[i]
        );
    }
    assert_eq!(topology.box_info(), ref_top.box_info(), "{name}: box_info");

    let Some(sander) = sander() else { return };
    let dir = scratch(name);

    write_prmtop(&topology, &dir.join("ours.prmtop")).unwrap();
    write_inpcrd(
        &builder.generate_inpcrd(system, name),
        dir.join("ours.inpcrd"),
    )
    .unwrap();

    assert_parmed_sections_match(&dir.join("ours.prmtop"), &fx.join("reference.prmtop"));

    // The reference records the sander settings it was computed with.
    let reference_text = std::fs::read_to_string(fx.join("reference.energies")).unwrap();
    let cntrl = reference_text
        .lines()
        .find_map(|l| l.split_once("&cntrl ").map(|(_, c)| c))
        .expect("reference.energies header names its &cntrl settings");
    let ours = run_sander(&sander, &dir, cntrl);
    let reference = parse_energies(&reference_text);
    let mut diffs = Vec::new();
    for (term, &want) in &reference {
        match ours.get(term) {
            Some(&got) if (got - want).abs() <= 1e-3 + 1e-6 * want.abs() => {}
            got => diffs.push(format!("{term}: ours {got:?}, tleap reference {want}")),
        }
    }
    assert!(
        diffs.is_empty(),
        "sander energies differ:\n{}",
        diffs.join("\n")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Parameterize the fixture's `pdb` using the force field configured by `load_ff`
/// and compare sander's energies with the fixture's.
fn assert_pdb_matches_reference(name: &str, pdb: &str, load_ff: impl FnOnce(&mut SystemBuilder)) {
    let fx = fixture(name);
    let mut builder = SystemBuilder::new();
    load_ff(&mut builder);
    let system = builder.load_pdb(&fx.join(pdb)).unwrap();
    assert_system_matches_reference(name, &builder, &system);
}

#[test]
fn ff19sb_peptide_energies_match_sander() {
    assert_pdb_matches_reference("ff19sb_peptide", "peptide.pdb", |b| {
        b.load_protein_ff19sb().unwrap();
    });
}

#[test]
fn solvated_peptide_energies_match_sander() {
    assert_pdb_matches_reference("solvated_peptide", "solvated.pdb", |b| {
        b.load_protein_ff19sb().unwrap();
        b.load_water_opc().unwrap();
    });
}

#[test]
fn lipid21_popc_energies_match_sander() {
    assert_pdb_matches_reference("lipid21_popc", "popc.pdb", |b| {
        b.load_lipid21().unwrap();
    });
}

#[test]
fn gaff2_ligand_energies_match_sander() {
    let fx = fixture("gaff2_ligand");
    let mut builder = SystemBuilder::new();
    builder.load_gaff2().unwrap();
    let system = builder.load_mol2(&fx.join("aspirin.mol2")).unwrap();
    assert_system_matches_reference("gaff2_ligand", &builder, &system);
}

#[test]
fn ff19sb_all_residues_energies_match_sander() {
    let fx = fixture("ff19sb_all_residues");
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    let mut system = builder.load_pdb(&fx.join("all_residues.pdb")).unwrap();
    // Connect the two CYX residues via their SG atoms (mirrors `bond p.7.SG p.9.SG`).
    let cyx_sgs: Vec<usize> = system
        .residues
        .iter()
        .filter(|r| r.name == "CYX")
        .map(|r| {
            r.atom_range
                .clone()
                .find(|&idx| system.atoms[idx].name == "SG")
                .expect("CYX residue has SG atom")
        })
        .collect();
    assert_eq!(cyx_sgs.len(), 2, "expected two CYX residues");
    system.add_bond(cyx_sgs[0], cyx_sgs[1]);
    assert_system_matches_reference("ff19sb_all_residues", &builder, &system);
}

#[test]
fn protein_ligand_solvated_energies_match_sander() {
    let fx = fixture("protein_ligand_solvated");
    assert_pdb_matches_reference("protein_ligand_solvated", "complex.pdb", |b| {
        b.load_protein_ff19sb().unwrap();
        b.load_gaff2().unwrap();
        b.load_water_opc().unwrap();
        b.load_custom_lib(&fx.join("aspirin.lib")).unwrap();
    });
}

#[test]
fn membrane_protein_solvated_energies_match_sander() {
    assert_pdb_matches_reference("membrane_protein_solvated", "system.pdb", |b| {
        b.load_protein_ff19sb().unwrap();
        b.load_lipid21().unwrap();
        b.load_water_opc().unwrap();
    });
}

fn assert_born_params_close(
    ours: &rst_core::topology::Topology,
    expected: &rst_core::topology::Topology,
    label: &str,
) {
    assert_eq!(
        ours.radius_set_label(),
        expected.radius_set_label(),
        "{label}: RADIUS_SET"
    );
    for (i, (&a, &b)) in ours.radii().iter().zip(expected.radii().iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "{label} RADII mismatch at atom {i} ({}): ours={a} vs expected={b}",
            ours.atom_names()[i]
        );
    }
    for (i, (&a, &b)) in ours
        .screen()
        .iter()
        .zip(expected.screen().iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1e-4,
            "{label} SCREEN mismatch at atom {i} ({}): ours={a} vs expected={b}",
            ours.atom_names()[i]
        );
    }
}

#[test]
fn born_radii_sets_match_tleap_and_parmed() {
    let fx = fixture("ff19sb_all_residues");
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    let mut system = builder.load_pdb(&fx.join("all_residues.pdb")).unwrap();
    let cyx_sgs: Vec<usize> = system
        .residues
        .iter()
        .filter(|r| r.name == "CYX")
        .map(|r| {
            r.atom_range
                .clone()
                .find(|&idx| system.atoms[idx].name == "SG")
                .expect("CYX residue has SG atom")
        })
        .collect();
    assert_eq!(cyx_sgs.len(), 2);
    system.add_bond(cyx_sgs[0], cyx_sgs[1]);

    // Default SystemBuilder uses mbondi and must match the committed tleap reference.
    let ref_top = parse_prmtop(fx.join("reference.prmtop")).unwrap();
    let default_top = builder.parameterize(&system, "all_residues").unwrap();
    assert_born_params_close(&default_top, &ref_top, "default mbondi");

    let sets = [
        ("bondi", BornRadiiSet::Bondi),
        ("mbondi", BornRadiiSet::Mbondi),
        ("mbondi2", BornRadiiSet::Mbondi2),
        ("mbondi3", BornRadiiSet::Mbondi3),
    ];

    // SystemBuilder::set_born_radii and Topology::with_born_radii must agree for every set.
    for (name, set) in sets {
        builder.set_born_radii(set);
        let built = builder.parameterize(&system, name).unwrap();
        let transformed = default_top.with_born_radii(set);
        assert_eq!(built.radius_set_label(), set.prmtop_label());
        assert_eq!(built.radius_set_label(), transformed.radius_set_label());
        assert_eq!(built.radii(), transformed.radii(), "{name}: radii");
        assert_eq!(built.screen(), transformed.screen(), "{name}: screen");
    }

    // Differential tleap oracle for `set default PBradii <set>`.
    if let Some(tleap) = find_ambertool("tleap") {
        let dir = scratch("born_radii_tleap");
        for (name, set) in sets {
            let leap_in = format!(
                "source leaprc.protein.ff19SB\n\
                 set default PBradii {name}\n\
                 p = loadpdb {pdb}\n\
                 bond p.7.SG p.9.SG\n\
                 saveamberparm p {name}.prmtop {name}.inpcrd\n\
                 quit\n",
                pdb = fx.join("all_residues.pdb").display(),
            );
            std::fs::write(dir.join(format!("{name}.leap")), &leap_in).unwrap();
            let output = Command::new(&tleap)
                .current_dir(&dir)
                .args(["-f", &format!("{name}.leap")])
                .output()
                .expect("run tleap");
            assert!(
                output.status.success(),
                "tleap {name} failed:\n{}",
                String::from_utf8_lossy(&output.stdout)
            );
            let tleap_top = parse_prmtop(dir.join(format!("{name}.prmtop"))).unwrap();
            builder.set_born_radii(set);
            let ours = builder.parameterize(&system, name).unwrap();
            assert_born_params_close(&ours, &tleap_top, &format!("tleap {name}"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Differential ParmEd oracle for `changeRadii` + prmtop round-trip.
    if let Some(py) = parmed_python() {
        let dir = scratch("born_radii_parmed");
        let script = r#"
import sys
from parmed.amber import AmberParm
from parmed.tools.actions import changeRadii

ref_path, ours_path, rset = sys.argv[1], sys.argv[2], sys.argv[3]
ref = AmberParm(ref_path)
changeRadii(ref, rset).execute()
ref.remake_parm()
ours = AmberParm(ours_path)

for section in ("RADII", "SCREEN"):
    a, b = ours.parm_data[section], ref.parm_data[section]
    bad = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if abs(x - y) > 1e-4]
    if bad:
        print(f"{rset} {section} mismatch: {bad[:5]}", file=sys.stderr)
        sys.exit(1)
if ours.parm_data["RADIUS_SET"][0].strip() != ref.parm_data["RADIUS_SET"][0].strip():
    print(f"{rset} RADIUS_SET mismatch: {ours.parm_data['RADIUS_SET']} vs {ref.parm_data['RADIUS_SET']}", file=sys.stderr)
    sys.exit(1)
"#;
        for (name, set) in sets {
            let ours_path = dir.join(format!("ours_{name}.prmtop"));
            ref_top
                .with_born_radii(set)
                .write_prmtop(&ours_path)
                .unwrap();
            let output = Command::new(&py)
                .args(["-c", script])
                .arg(fx.join("reference.prmtop"))
                .arg(&ours_path)
                .arg(name)
                .output()
                .expect("run parmed changeRadii diff");
            assert!(
                output.status.success(),
                "parmed changeRadii {name} failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn hmr_matches_parmed_hmassrepartition() {
    let fx = fixture("solvated_peptide");
    let ref_path = fx.join("reference.prmtop");
    let ref_top = parse_prmtop(&ref_path).unwrap();
    let orig_total: f64 = ref_top.masses().iter().sum();

    let hmr_solute = ref_top
        .repartition_hydrogen_masses(DEFAULT_HMR_MASS, false)
        .unwrap();
    let hmr_all = ref_top
        .repartition_hydrogen_masses(DEFAULT_HMR_MASS, true)
        .unwrap();

    assert!((hmr_solute.masses().iter().sum::<f64>() - orig_total).abs() < 1e-9);
    assert!((hmr_all.masses().iter().sum::<f64>() - orig_total).abs() < 1e-9);

    let dir = scratch("hmr_parmed");
    let solute_path = dir.join("hmr_solute.prmtop");
    let all_path = dir.join("hmr_all.prmtop");
    hmr_solute.write_prmtop(&solute_path).unwrap();
    hmr_all.write_prmtop(&all_path).unwrap();

    // Round-trip check through our own reader.
    let reloaded = parse_prmtop(&solute_path).unwrap();
    for (i, (&a, &b)) in reloaded
        .masses()
        .iter()
        .zip(hmr_solute.masses().iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1e-6,
            "HMR round-trip MASS mismatch at atom {i}: {a} vs {b}"
        );
    }

    // Differential ParmEd oracle for HMassRepartition (dowater=False and dowater=True).
    if let Some(py) = parmed_python() {
        let script = r#"
import sys
from parmed.amber import AmberParm
from parmed.tools.actions import HMassRepartition

ref_path, ours_path, dowater_flag = sys.argv[1], sys.argv[2], sys.argv[3]
ref = AmberParm(ref_path)
if dowater_flag == "true":
    HMassRepartition(ref, "3.024", "dowater").execute()
else:
    HMassRepartition(ref, "3.024").execute()
ref.remake_parm()
ours = AmberParm(ours_path)

for section in ("MASS", "RADII", "SCREEN"):
    a, b = ours.parm_data[section], ref.parm_data[section]
    bad = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if abs(x - y) > 1e-3]
    if bad:
        print(f"HMR(dowater={dowater_flag}) {section} mismatch: {bad[:5]}", file=sys.stderr)
        sys.exit(1)
"#;
        for (ours_path, flag) in [(&solute_path, "false"), (&all_path, "true")] {
            let output = Command::new(&py)
                .args(["-c", script])
                .arg(&ref_path)
                .arg(ours_path)
                .arg(flag)
                .output()
                .expect("run parmed HMassRepartition diff");
            assert!(
                output.status.success(),
                "parmed HMassRepartition(dowater={flag}) failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}
