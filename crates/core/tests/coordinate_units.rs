//! Units contract for coordinate readers (ADR-0002): every Rust coordinate
//! reader returns positions and box lengths in Å. Conversion to nm happens
//! only at the Python edge and in fingerprint.

use std::path::{Path, PathBuf};

use rst_core::amber::inpcrd::parse_inpcrd;
use rst_core::pdb::parse_pdb;
use rst_core::trajectory::dcd::DcdReader;

fn repo_data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data")
        .join(name)
}

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() < tol,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn inpcrd_positions_and_box_are_angstrom() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("two_atoms.inpcrd");
    std::fs::write(
        &path,
        "two atoms\n     2\n\
         \x20 42.5233844  57.2781132  68.2444689  41.9191844  57.7544175  67.5901161\n\
         \x20 83.9286960  83.2110750  84.1288600  90.0000000  90.0000000  90.0000000\n",
    )
    .unwrap();

    let crd = parse_inpcrd(&path).unwrap();

    assert_eq!(crd.n_atoms, 2);
    assert_close(crd.positions[0][0], 42.5233844, 1e-9);
    assert_close(crd.positions[1][2], 67.5901161, 1e-9);
    let box_dims = crd.box_dimensions.expect("box line present");
    assert_close(box_dims[0], 83.928696, 1e-9);
    assert_close(box_dims[2], 84.12886, 1e-9);
    assert_eq!(crd.box_angles, Some([90.0, 90.0, 90.0]));
}

#[test]
fn inpcrd_without_box_line_has_no_box() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("no_box.inpcrd");
    std::fs::write(
        &path,
        "one atom\n     1\n   1.0000000   2.0000000   3.0000000\n",
    )
    .unwrap();

    let crd = parse_inpcrd(&path).unwrap();

    assert_eq!(crd.positions, vec![[1.0, 2.0, 3.0]]);
    assert_eq!(crd.box_dimensions, None);
}

#[test]
fn inpcrd_empty_or_missing_file_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let empty = dir.path().join("empty.inpcrd");
    std::fs::write(&empty, "").unwrap();

    assert!(parse_inpcrd(&empty).is_err());
    assert!(parse_inpcrd(dir.path().join("missing.inpcrd")).is_err());
}

/// Expected values are MDAnalysis's reading of the same frame (Å).
#[test]
fn dcd_positions_and_box_lengths_are_angstrom() {
    let mut reader = DcdReader::open(repo_data("trajectory.dcd")).unwrap();

    let (positions, box_info) = reader.read_frame().unwrap().expect("frame 0");

    assert_eq!(positions.len(), 12209);
    assert_close(positions[0][0], 19.903795, 1e-4);
    assert_close(positions[0][1], 38.29388, 1e-4);
    assert_close(positions[12208][2], 34.219727, 1e-4);
    let [a, b, c, alpha, beta, gamma] = box_info.expect("unit cell present");
    assert_close(a, 120.591644, 1e-4);
    assert_close(b, 119.88412, 1e-4);
    assert_close(c, 120.64679, 1e-4);
    assert_close(alpha, 90.0, 1e-4);
    assert_close(beta, 90.0, 1e-4);
    assert_close(gamma, 90.0, 1e-4);
}

#[test]
fn pdb_positions_and_cell_lengths_are_angstrom() {
    let pdb = parse_pdb(
        "CRYST1  120.592  119.884  120.647  90.00  90.00  90.00 P 1           1\n\
         ATOM      1  N   MET X   1      19.904  38.294  22.737  1.00  0.00           N\n\
         END\n",
    )
    .unwrap();

    assert_eq!(pdb.atoms[0].position, [19.904, 38.294, 22.737]);
    let cell = pdb.unit_cell.expect("CRYST1 present");
    assert_close(cell.a, 120.592, 1e-9);
    assert_close(cell.c, 120.647, 1e-9);
}
