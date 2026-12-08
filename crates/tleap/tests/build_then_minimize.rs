//! A built system goes straight to the minimizer: no prmtop on disk.

use std::path::Path;

use rst_minimize::config::MinimizeConfig;
use rst_minimize::minimizer::minimize;
use rst_tleap::SystemBuilder;

/// sander's single-point energies for the tleap reference of this peptide
/// (`tests/fixtures/ff19sb_peptide/reference.energies`, no cutoff).
const SANDER_BOND: f64 = 0.5373;
const SANDER_ANGLE: f64 = 2.2916;
const SANDER_DIHED: f64 = 15.4394;
const SANDER_CMAP: f64 = -4.2212;
const SANDER_VDW: f64 = 11410.3435;
const SANDER_EEL: f64 = -425.1881;
const SANDER_14_VDW: f64 = 35.9812;
const SANDER_14_EEL: f64 = 370.5334;

#[test]
fn built_peptide_minimizes_in_process_from_sander_energies() {
    let pdb =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ff19sb_peptide/peptide.pdb");
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    let system = builder.load_pdb(&pdb).unwrap();
    let topology = builder.parameterize(&system, "peptide").unwrap();
    let positions = system.positions();

    // Zero cycles: the starting energy terms are sander's for tleap's prmtop.
    let single_point = MinimizeConfig {
        max_cycles: 0,
        cutoff: 999.0,
        ..MinimizeConfig::default()
    };
    let start = minimize(&topology, &positions, None, &single_point)
        .unwrap()
        .energy_components;
    for (term, ours, sander) in [
        ("bond", start.bond, SANDER_BOND),
        ("angle", start.angle, SANDER_ANGLE),
        ("dihedral", start.dihedral, SANDER_DIHED),
        ("cmap", start.cmap, SANDER_CMAP),
        // Regular nonbonded would double-count 1-4 pairs missing from the
        // exclusions.
        ("vdw", start.vdw, SANDER_VDW),
        ("eel", start.elec_direct + start.elec_recip, SANDER_EEL),
        ("1-4 vdw", start.vdw_14, SANDER_14_VDW),
        ("1-4 eel", start.elec_14, SANDER_14_EEL),
    ] {
        assert!(
            (ours - sander).abs() <= 1e-3 + 1e-6 * sander.abs(),
            "{term}: ours {ours}, sander {sander}"
        );
    }

    let config = MinimizeConfig {
        max_cycles: 200,
        cutoff: 999.0,
        ..MinimizeConfig::default()
    };
    let initial = minimize(&topology, &positions, None, &single_point)
        .unwrap()
        .final_energy;
    let result = minimize(&topology, &positions, None, &config).unwrap();
    assert!(result.final_energy.is_finite());
    assert!(
        result.final_energy < initial,
        "minimization raised the energy: {initial} -> {}",
        result.final_energy
    );
}

#[test]
fn write_amber_files_writes_explicit_prmtop_and_inpcrd_paths() {
    let pdb =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ff19sb_peptide/peptide.pdb");
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    let system = builder.load_pdb(&pdb).unwrap();

    let dir = std::env::temp_dir();
    let prmtop_path = dir.join(format!("rst_tleap_explicit_{}.parm7", std::process::id()));
    let inpcrd_path = dir.join(format!("rst_tleap_explicit_{}.rst7", std::process::id()));

    builder
        .write_amber_files(&system, &prmtop_path, &inpcrd_path)
        .expect("write_amber_files");

    assert!(prmtop_path.exists());
    assert!(inpcrd_path.exists());

    let top = rst_core::amber::prmtop::parse_prmtop(&prmtop_path).expect("read written prmtop");
    let inpcrd = rst_core::amber::inpcrd::parse_inpcrd(&inpcrd_path).expect("read written inpcrd");
    assert_eq!(top.n_atoms(), system.n_atoms());
    assert_eq!(inpcrd.positions.len(), system.n_atoms());

    let _ = std::fs::remove_file(&prmtop_path);
    let _ = std::fs::remove_file(&inpcrd_path);
}
