//! `unwrap_dcd` reads a DCD frame range and removes periodic jumps.

mod common;

use rst_core::trajectory::dcd::FrameRange;
use rst_core::wrapping::{unwrap_dcd, UnwrapDcdError};

#[test]
fn atom_crossing_the_box_edge_is_unwrapped() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.dcd");
    // Box 10 Å; the atom drifts +1 Å per frame and is wrapped back into [0, 10).
    let frames = vec![
        vec![[8.5, 1.0, 1.0]],
        vec![[9.5, 1.0, 1.0]],
        vec![[0.5, 1.0, 1.0]],
    ];
    let boxes = [[10.0, 10.0, 10.0]; 3];
    common::write_dcd(&path, &frames, Some(&boxes));

    let out = unwrap_dcd(&path, FrameRange::default()).unwrap();

    let xs: Vec<f64> = out.positions.iter().map(|f| f[0][0]).collect();
    assert_eq!(xs, vec![8.5, 9.5, 10.5]);
    assert_eq!(out.box_lengths, boxes.to_vec());
}

#[test]
fn frame_range_is_applied_before_unwrapping() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.dcd");
    let frames = vec![
        vec![[8.5, 1.0, 1.0]],
        vec![[9.5, 1.0, 1.0]],
        vec![[0.5, 1.0, 1.0]],
    ];
    common::write_dcd(&path, &frames, Some(&[[10.0, 10.0, 10.0]; 3]));

    let range = FrameRange {
        start: 1,
        ..FrameRange::default()
    };
    let out = unwrap_dcd(&path, range).unwrap();

    let xs: Vec<f64> = out.positions.iter().map(|f| f[0][0]).collect();
    assert_eq!(xs, vec![9.5, 10.5]);
}

#[test]
fn trajectory_without_unit_cell_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.dcd");
    common::write_dcd(&path, &common::indexed_frames(2), None);

    let err = unwrap_dcd(&path, FrameRange::default()).unwrap_err();
    assert!(matches!(err, UnwrapDcdError::Invalid(_)), "{err}");
}

#[test]
fn missing_file_is_an_io_error() {
    let err = unwrap_dcd("/nonexistent/t.dcd", FrameRange::default()).unwrap_err();
    assert!(matches!(err, UnwrapDcdError::Io(_)), "{err}");
}
