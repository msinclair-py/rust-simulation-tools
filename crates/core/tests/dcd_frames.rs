//! `DcdReader::frames` yields a range of frames with their unit cells.

mod common;

use rst_core::trajectory::dcd::{DcdReader, FrameRange};

fn frame_xs(reader: &mut DcdReader, range: FrameRange) -> Vec<f64> {
    reader
        .frames(range)
        .expect("valid range")
        .map(|f| f.expect("frame").positions[0][0])
        .collect()
}

#[test]
fn frames_honours_start_end_and_stride() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.dcd");
    common::write_dcd(&path, &common::indexed_frames(10), None);
    let mut reader = DcdReader::open(&path).unwrap();

    let range = FrameRange {
        start: 2,
        end: Some(9),
        stride: 3,
    };
    assert_eq!(frame_xs(&mut reader, range), vec![2.0, 5.0, 8.0]);
}

#[test]
fn each_frame_carries_its_own_box_lengths() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.dcd");
    let boxes = [[30.0, 31.0, 32.0], [40.0, 41.0, 42.0]];
    common::write_dcd(&path, &common::indexed_frames(2), Some(&boxes));
    let mut reader = DcdReader::open(&path).unwrap();

    let got: Vec<_> = reader
        .frames(FrameRange::default())
        .unwrap()
        .map(|f| f.unwrap().box_lengths())
        .collect();
    assert_eq!(got, vec![Some(boxes[0]), Some(boxes[1])]);
}

#[test]
fn end_past_the_trajectory_is_clamped() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.dcd");
    common::write_dcd(&path, &common::indexed_frames(3), None);
    let mut reader = DcdReader::open(&path).unwrap();

    let range = FrameRange {
        start: 1,
        end: Some(100),
        stride: 1,
    };
    assert_eq!(frame_xs(&mut reader, range), vec![1.0, 2.0]);
}

#[test]
fn empty_range_and_zero_stride_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.dcd");
    common::write_dcd(&path, &common::indexed_frames(3), None);
    let mut reader = DcdReader::open(&path).unwrap();

    let empty = FrameRange {
        start: 3,
        ..FrameRange::default()
    };
    assert!(reader.frames(empty).is_err());
    let zero_stride = FrameRange {
        stride: 0,
        ..FrameRange::default()
    };
    assert!(reader.frames(zero_stride).is_err());
}

#[test]
fn read_all_flat_and_unwrap_dcd_flat_match_legacy_and_strides() {
    use rst_core::wrapping::{unwrap_dcd, unwrap_dcd_flat};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("flat.dcd");
    let frames: Vec<Vec<[f64; 3]>> = (0..6)
        .map(|f| {
            vec![
                [(f as f64) * 3.0, 1.0, 2.0],
                [(f as f64) * 3.0 + 1.0, 1.5, 2.5],
            ]
        })
        .collect();
    let boxes = [[20.0, 20.0, 20.0]; 6];
    common::write_dcd(&path, &frames, Some(&boxes));

    // read_all_flat parity with read_all
    let mut r1 = DcdReader::open(&path).unwrap();
    let legacy = r1.read_all().unwrap();
    let mut r2 = DcdReader::open(&path).unwrap();
    let flat = r2.read_all_flat().unwrap();
    assert_eq!(flat.n_frames, 6);
    assert_eq!(flat.n_atoms, 2);
    assert_eq!(flat.unit_cells, legacy.unit_cells);
    let expected_flat: Vec<[f64; 3]> = legacy.positions.into_iter().flatten().collect();
    assert_eq!(flat.positions, expected_flat);

    // unwrap_dcd_flat parity for stride == 1 and stride > 1
    for range in [
        FrameRange::default(),
        FrameRange {
            start: 1,
            end: Some(6),
            stride: 2,
        },
    ] {
        let u_legacy = unwrap_dcd(&path, range, None, None).unwrap();
        let u_flat = unwrap_dcd_flat(&path, range, None, None).unwrap();
        assert_eq!(u_flat.n_frames, u_legacy.positions.len());
        assert_eq!(u_flat.n_atoms, 2);
        assert_eq!(u_flat.box_lengths, u_legacy.box_lengths);
        let expected: Vec<[f64; 3]> = u_legacy.positions.into_iter().flatten().collect();
        assert_eq!(u_flat.positions, expected);
    }
}
