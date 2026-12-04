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

use rst_core::amber::inpcrd_writer::write_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::amber::prmtop_writer::write_prmtop;
use rst_tleap::{System, SystemBuilder};

type Energies = BTreeMap<String, f64>;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// `sander` on PATH, or `None` (skip) unless AmberTools is required.
fn sander() -> Option<PathBuf> {
    let found = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join("sander"))
            .find(|p| p.is_file())
    });
    if found.is_none() {
        assert!(
            std::env::var_os("RST_REQUIRE_AMBERTOOLS").is_none(),
            "RST_REQUIRE_AMBERTOOLS is set but sander is not on PATH"
        );
        eprintln!("skipping: sander not on PATH (AmberTools not installed)");
    }
    found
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

/// Atom names and residue labels, in order.
fn identity(prmtop: &Path) -> (Vec<String>, Vec<String>) {
    let top = parse_prmtop(prmtop).unwrap();
    (top.atom_names().to_vec(), top.residue_labels().to_vec())
}

/// Parameterize `system` with `builder`, write prmtop and inpcrd into a scratch
/// directory, and compare sander's energies (with the settings recorded in
/// `reference.energies`) with the fixture's.
fn assert_system_matches_reference(name: &str, builder: &SystemBuilder, system: &System) {
    let Some(sander) = sander() else { return };
    let fx = fixture(name);
    let dir = scratch(name);

    let topology = builder.parameterize(system, name).unwrap();
    write_prmtop(&topology, &dir.join("ours.prmtop")).unwrap();
    write_inpcrd(
        &builder.generate_inpcrd(system, name),
        &dir.join("ours.inpcrd"),
    )
    .unwrap();

    assert_eq!(
        identity(&dir.join("ours.prmtop")),
        identity(&fx.join("reference.prmtop")),
        "atoms differ from the tleap reference: fixture out of sync, rerun regenerate.sh"
    );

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
