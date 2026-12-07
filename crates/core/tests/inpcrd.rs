//! Integration tests for unified `Inpcrd` reading and writing (Issue #64).

use rst_core::amber::inpcrd::{
    parse_inpcrd, parse_inpcrd_str, write_inpcrd, write_inpcrd_string, Inpcrd,
};

#[test]
fn inpcrd_roundtrips_title_positions_and_non_90_box_angles_in_memory_and_on_disk() {
    let original = Inpcrd {
        title: "truncated octahedron restart".to_string(),
        positions: vec![
            [1.1234567, -2.3456789, 3.4567891],
            [10.0, 20.5, -30.25],
            [0.0, 0.0, 0.0],
        ],
        box_dimensions: Some([42.5, 42.5, 42.5]),
        box_angles: Some([109.4712190, 109.4712190, 109.4712190]),
    };

    // In-memory string round-trip
    let text = write_inpcrd_string(&original).expect("write_inpcrd_string failed");
    let from_str = parse_inpcrd_str(&text).expect("parse_inpcrd_str failed");
    assert_eq!(from_str.title, original.title);
    assert_eq!(from_str.n_atoms(), 3);
    for (got, exp) in from_str.positions.iter().zip(&original.positions) {
        for d in 0..3 {
            assert!((got[d] - exp[d]).abs() < 1e-6);
        }
    }
    let dims = from_str.box_dimensions.expect("box_dimensions missing");
    let angles = from_str.box_angles.expect("box_angles missing");
    for d in 0..3 {
        assert!((dims[d] - 42.5).abs() < 1e-6);
        assert!((angles[d] - 109.4712190).abs() < 1e-6);
    }

    // File round-trip
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("oct.inpcrd");
    write_inpcrd(&original, &path).expect("write_inpcrd failed");
    let from_file = parse_inpcrd(&path).expect("parse_inpcrd failed");
    assert_eq!(from_file.title, original.title);
    assert_eq!(from_file.positions, from_str.positions);
    assert_eq!(from_file.box_dimensions, from_str.box_dimensions);
    assert_eq!(from_file.box_angles, from_str.box_angles);
}

#[test]
fn rst7_skips_velocity_block_before_parsing_trailing_box_line() {
    // 3 atoms -> 2 coordinate lines (6 + 3 vals), 2 velocity lines (6 + 3 vals), 1 box line
    let rst7_with_box = "\
restart with velocities and box
     3  0.1000000E+01
   1.0000000   2.0000000   3.0000000   4.0000000   5.0000000   6.0000000
   7.0000000   8.0000000   9.0000000
  -0.1000000   0.2000000  -0.3000000   0.4000000  -0.5000000   0.6000000
  -0.7000000   0.8000000  -0.9000000
  40.0000000  45.0000000  50.0000000  90.0000000 109.4712190  90.0000000
";
    let crd = parse_inpcrd_str(rst7_with_box).expect("failed to parse rst7 with velocities + box");
    assert_eq!(crd.title, "restart with velocities and box");
    assert_eq!(
        crd.positions,
        vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    );
    assert_eq!(crd.box_dimensions, Some([40.0, 45.0, 50.0]));
    assert_eq!(crd.box_angles, Some([90.0, 109.471219, 90.0]));

    // Even atom count (2 atoms): 1 coord line, 1 velocity line, 1 box line
    let rst7_two_atoms = "\
two atoms with velocities and box
     2  0.5000000E+00
   1.0000000   2.0000000   3.0000000   4.0000000   5.0000000   6.0000000
   0.1000000   0.2000000   0.3000000   0.4000000   0.5000000   0.6000000
  30.0000000  31.0000000  32.0000000  90.0000000  90.0000000  90.0000000
";
    let crd2 = parse_inpcrd_str(rst7_two_atoms).expect("failed to parse 2-atom rst7");
    assert_eq!(crd2.box_dimensions, Some([30.0, 31.0, 32.0]));
    assert_eq!(crd2.box_angles, Some([90.0, 90.0, 90.0]));

    // 1 atom: 1 coord line (3 vals), 1 velocity line (3 vals), 1 box line (6 vals)
    let rst7_one_atom = "\
one atom with velocities and box
     1  0.5000000E+00
   1.0000000   2.0000000   3.0000000
   0.1000000   0.2000000   0.3000000
  25.0000000  25.0000000  25.0000000  90.0000000  90.0000000  90.0000000
";
    let crd1 = parse_inpcrd_str(rst7_one_atom).expect("failed to parse 1-atom rst7");
    assert_eq!(crd1.box_dimensions, Some([25.0, 25.0, 25.0]));
    assert_eq!(crd1.box_angles, Some([90.0, 90.0, 90.0]));
}

#[test]
fn rst7_velocity_block_without_box_is_not_misread_as_box() {
    let rst7_no_box = "\
vacuum restart with velocities only
     3  0.1000000E+01
   1.0000000   2.0000000   3.0000000   4.0000000   5.0000000   6.0000000
   7.0000000   8.0000000   9.0000000
  -0.1000000   0.2000000  -0.3000000   0.4000000  -0.5000000   0.6000000
  -0.7000000   0.8000000  -0.9000000
";
    let crd = parse_inpcrd_str(rst7_no_box).expect("failed to parse vacuum rst7");
    assert_eq!(
        crd.positions,
        vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    );
    assert_eq!(crd.box_dimensions, None);
    assert_eq!(crd.box_angles, None);

    // 1-atom .rst7 with time in header and 1 velocity line (3 floats), no box
    let rst7_one_atom_no_box = "\
one atom vacuum restart with velocities only
     1  0.1000000E+01
   1.0000000   2.0000000   3.0000000
  -0.1000000   0.2000000  -0.3000000
";
    let crd1 = parse_inpcrd_str(rst7_one_atom_no_box).expect("failed to parse 1-atom vacuum rst7");
    assert_eq!(crd1.positions, vec![[1.0, 2.0, 3.0]]);
    assert_eq!(crd1.box_dimensions, None);
    assert_eq!(crd1.box_angles, None);

    // 2-atom .rst7 with time in header and 1 velocity line (6 floats), no box
    let rst7_two_atoms_no_box = "\
two atoms vacuum restart with velocities only
     2  0.1000000E+01
   1.0000000   2.0000000   3.0000000   4.0000000   5.0000000   6.0000000
  -0.1000000   0.2000000  -0.3000000   0.4000000  -0.5000000   0.6000000
";
    let crd2 = parse_inpcrd_str(rst7_two_atoms_no_box).expect("failed to parse 2-atom vacuum rst7");
    assert_eq!(crd2.positions, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    assert_eq!(crd2.box_dimensions, None);
    assert_eq!(crd2.box_angles, None);
}

#[test]
fn inpcrd_rejects_malformed_trailing_box_lines() {
    // Trailing line with < 3 floats must error instead of silently returning None
    let short_box = "\
malformed short box
     2
   1.0000000   2.0000000   3.0000000   4.0000000   5.0000000   6.0000000
  10.0000000  20.0000000
";
    assert!(
        parse_inpcrd_str(short_box).is_err(),
        "expected error for 2-float trailing box line"
    );

    // Trailing line with 4 floats is neither 3 nor 6 box values
    let four_val_box = "\
malformed four-float box
     2
   1.0000000   2.0000000   3.0000000   4.0000000   5.0000000   6.0000000
  10.0000000  20.0000000  30.0000000  90.0000000
";
    assert!(
        parse_inpcrd_str(four_val_box).is_err(),
        "expected error for 4-float trailing box line"
    );
}
