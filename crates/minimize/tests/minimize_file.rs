//! `minimize_file` reads coordinates, minimizes them, and writes the result.

use std::path::{Path, PathBuf};

use rst_core::amber::{inpcrd::parse_inpcrd, prmtop::parse_prmtop};
use rst_minimize::config::MinimizeConfig;
use rst_minimize::force::ForceContext;
use rst_minimize::{minimize_file, MinimizeFileError};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mmpbsa/tests/fixtures/solute")
        .join(name)
}

fn few_cycles() -> MinimizeConfig {
    MinimizeConfig {
        max_cycles: 2,
        sd_cycles: 2,
        ..MinimizeConfig::default()
    }
}

#[test]
fn written_coordinates_are_the_minimized_ones() {
    let top = parse_prmtop(fixture("solute.prmtop")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("min.rst7");

    let result = minimize_file(&top, &fixture("solute.inpcrd"), &few_cycles(), Some(&out)).unwrap();

    let written = parse_inpcrd(&out).unwrap().positions;
    let start = parse_inpcrd(fixture("solute.inpcrd")).unwrap().positions;
    assert_eq!(written.len(), top.n_atoms());
    assert_ne!(written, start, "coordinates should move");

    let mut ctx = ForceContext::new(&top, &written, None, few_cycles().cutoff, None);
    let mut forces = vec![[0.0; 3]; written.len()];
    let energy = ctx
        .compute_forces(&top, &written, &None, &mut forces)
        .total();
    assert!(
        (energy - result.final_energy).abs() < 1e-3 * result.final_energy.abs(),
        "energy of written coords {energy} vs reported {}",
        result.final_energy
    );
}

#[test]
fn missing_coordinate_file_is_an_io_error() {
    let top = parse_prmtop(fixture("solute.prmtop")).unwrap();
    let err =
        minimize_file(&top, Path::new("/nonexistent.inpcrd"), &few_cycles(), None).unwrap_err();
    assert!(matches!(err, MinimizeFileError::Io(_)), "{err}");
}
