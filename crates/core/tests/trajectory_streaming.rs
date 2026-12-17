//! Consolidated trajectory streaming: `MdcrdReader`, `DcdReader`, `FrameRange`,
//! `TrajectoryFormat`, and `TrajectoryReader`.

mod common;

use std::path::Path;

use rst_core::trajectory::dcd::ReadAllError;
use rst_core::trajectory::{
    DcdReader, FrameRange, MdcrdReader, TrajectoryFormat, TrajectoryReader,
};

#[test]
fn mdcrd_reader_reads_coordinates_and_optional_box_in_angstroms() {
    let dir = tempfile::tempdir().unwrap();
    let frames = vec![
        vec![[1.25, 2.5, 3.75], [4.0, 5.125, 6.25]],
        vec![[7.5, 8.0, 9.5], [10.0, 11.25, 12.5]],
    ];
    let boxes = [[30.0, 31.5, 32.0], [30.5, 32.0, 32.5]];

    let with_box = dir.path().join("with_box.mdcrd");
    common::write_mdcrd(&with_box, &frames, Some(&boxes));
    let mut reader = MdcrdReader::open(&with_box, 2, true).unwrap();
    assert_eq!(reader.current_frame(), 0);

    let (coords0, box0) = reader.read_frame().unwrap().unwrap();
    assert_eq!(coords0, frames[0]);
    assert_eq!(box0, Some(boxes[0]));
    assert_eq!(reader.current_frame(), 1);

    let (coords1, box1) = reader.read_frame().unwrap().unwrap();
    assert_eq!(coords1, frames[1]);
    assert_eq!(box1, Some(boxes[1]));
    assert_eq!(reader.current_frame(), 2);

    assert!(reader.read_frame().unwrap().is_none());

    let no_box = dir.path().join("no_box.mdcrd");
    common::write_mdcrd(&no_box, &frames, None);
    let mut reader = MdcrdReader::open(&no_box, 2, false).unwrap();
    let (coords0, box0) = reader.read_frame().unwrap().unwrap();
    assert_eq!(coords0, frames[0]);
    assert_eq!(box0, None);
}

#[test]
fn trajectory_format_resolves_explicit_names_and_path_extensions() {
    // Omitted format: auto-dispatch by path suffix (case-insensitive)
    assert_eq!(
        TrajectoryFormat::resolve(Path::new("sim.dcd"), None, false).unwrap(),
        TrajectoryFormat::Dcd
    );
    assert_eq!(
        TrajectoryFormat::resolve(Path::new("/tmp/SIM.DCD"), None, true).unwrap(),
        TrajectoryFormat::Dcd
    );
    assert_eq!(
        TrajectoryFormat::resolve(Path::new("sim.mdcrd"), None, false).unwrap(),
        TrajectoryFormat::Mdcrd { has_box: false }
    );
    assert_eq!(
        TrajectoryFormat::resolve(Path::new("sim.CRD"), None, true).unwrap(),
        TrajectoryFormat::Mdcrd { has_box: true }
    );
    assert_eq!(
        TrajectoryFormat::resolve(Path::new("_MMPBSA_complex.mdcrd.0"), None, false).unwrap(),
        TrajectoryFormat::Mdcrd { has_box: false }
    );
    assert_eq!(
        TrajectoryFormat::resolve(Path::new("traj.MDCRD.12"), None, true).unwrap(),
        TrajectoryFormat::Mdcrd { has_box: true }
    );

    // Explicit format names: case-insensitive
    assert_eq!(
        TrajectoryFormat::resolve(Path::new("anything.dat"), Some("DCD"), false).unwrap(),
        TrajectoryFormat::Dcd
    );
    assert_eq!(
        TrajectoryFormat::resolve(Path::new("anything.dat"), Some("dcd"), true).unwrap(),
        TrajectoryFormat::Dcd
    );
    assert_eq!(
        TrajectoryFormat::resolve(Path::new("anything.dcd"), Some("MDCRD"), true).unwrap(),
        TrajectoryFormat::Mdcrd { has_box: true }
    );
    assert_eq!(
        TrajectoryFormat::resolve(Path::new("anything.dat"), Some("mdcrd"), false).unwrap(),
        TrajectoryFormat::Mdcrd { has_box: false }
    );

    // Unknown explicit formats and unknown extensions return errors
    assert!(TrajectoryFormat::resolve(Path::new("sim.dcd"), Some("xtc"), false).is_err());
    assert!(TrajectoryFormat::resolve(Path::new("sim.mdcrd"), Some("nc"), false).is_err());
    assert!(TrajectoryFormat::resolve(Path::new("sim.xtc"), None, false).is_err());
    assert!(TrajectoryFormat::resolve(Path::new("sim.nc"), None, false).is_err());
    assert!(TrajectoryFormat::resolve(Path::new("sim.mdcrd.abc"), None, false).is_err());
}

#[test]
fn trajectory_reader_produces_identical_frame_subsets_for_dcd_and_mdcrd() {
    let dir = tempfile::tempdir().unwrap();
    let frames: Vec<Vec<[f64; 3]>> = (0..10)
        .map(|i| vec![[i as f64, (i as f64) + 0.25, (i as f64) + 0.5]])
        .collect();
    let boxes: Vec<[f64; 3]> = (0..10)
        .map(|i| [20.0 + i as f64, 21.0 + i as f64, 22.0 + i as f64])
        .collect();

    let dcd_path = dir.path().join("traj.dcd");
    let mdcrd_path = dir.path().join("traj.mdcrd");
    common::write_dcd(&dcd_path, &frames, Some(&boxes));
    common::write_mdcrd(&mdcrd_path, &frames, Some(&boxes));

    let ranges = [
        FrameRange {
            start: 2,
            end: Some(9),
            stride: 3,
        },
        FrameRange {
            start: 1,
            end: None,
            stride: 4,
        },
        FrameRange {
            start: 0,
            end: Some(100),
            stride: 5,
        },
        FrameRange {
            start: 10,
            end: None,
            stride: 1,
        },
    ];

    for range in ranges {
        let mut dcd_reader = TrajectoryReader::open(&dcd_path, TrajectoryFormat::Dcd, 1).unwrap();
        let mut mdcrd_reader =
            TrajectoryReader::open(&mdcrd_path, TrajectoryFormat::Mdcrd { has_box: true }, 1)
                .unwrap();

        let dcd_out: Vec<_> = dcd_reader
            .frames(range)
            .unwrap()
            .map(|r| {
                let f = r.unwrap();
                (f.index, f.positions, f.box_lengths)
            })
            .collect();
        let mdcrd_out: Vec<_> = mdcrd_reader
            .frames(range)
            .unwrap()
            .map(|r| {
                let f = r.unwrap();
                (f.index, f.positions, f.box_lengths)
            })
            .collect();

        assert_eq!(dcd_out, mdcrd_out, "mismatch for range {range:?}");
    }

    // Spot-check exact frame indices for start=2, end=9, stride=3 -> [2, 5, 8]
    let mut dcd_reader = TrajectoryReader::open(&dcd_path, TrajectoryFormat::Dcd, 1).unwrap();
    let indices: Vec<usize> = dcd_reader
        .frames(FrameRange {
            start: 2,
            end: Some(9),
            stride: 3,
        })
        .unwrap()
        .map(|f| f.unwrap().index)
        .collect();
    assert_eq!(indices, vec![2, 5, 8]);

    // Calling frames() repeatedly on the same TrajectoryReader rewinds mdcrd to match DCD
    let mut dcd_reuse = TrajectoryReader::open(&dcd_path, TrajectoryFormat::Dcd, 1).unwrap();
    let mut mdcrd_reuse =
        TrajectoryReader::open(&mdcrd_path, TrajectoryFormat::Mdcrd { has_box: true }, 1).unwrap();
    for range in [
        FrameRange {
            start: 4,
            end: Some(8),
            stride: 2,
        },
        FrameRange {
            start: 1,
            end: Some(6),
            stride: 2,
        },
    ] {
        let dcd_idx: Vec<usize> = dcd_reuse
            .frames(range)
            .unwrap()
            .map(|f| f.unwrap().index)
            .collect();
        let mdcrd_idx: Vec<usize> = mdcrd_reuse
            .frames(range)
            .unwrap()
            .map(|f| f.unwrap().index)
            .collect();
        assert_eq!(dcd_idx, mdcrd_idx);
    }

    // stride=0 must be rejected for both formats
    let zero_stride = FrameRange {
        stride: 0,
        ..FrameRange::default()
    };
    let mut dcd_reader = TrajectoryReader::open(&dcd_path, TrajectoryFormat::Dcd, 1).unwrap();
    assert!(dcd_reader.frames(zero_stride).is_err());
    let mut mdcrd_reader =
        TrajectoryReader::open(&mdcrd_path, TrajectoryFormat::Mdcrd { has_box: true }, 1).unwrap();
    assert!(mdcrd_reader.frames(zero_stride).is_err());
}

#[test]
fn dcd_read_all_packs_unit_cells_and_rejects_empty_trajectories() {
    let dir = tempfile::tempdir().unwrap();

    // Empty DCD (0 frames) -> ReadAllError::Empty
    let empty_path = dir.path().join("empty.dcd");
    common::write_dcd(&empty_path, &[], None);
    let mut empty_reader = DcdReader::open(&empty_path).unwrap();
    assert_eq!(empty_reader.read_all(), Err(ReadAllError::Empty));

    // DCD without unit cell -> unit_cells is None
    let no_box_path = dir.path().join("no_box.dcd");
    let frames = vec![vec![[1.0, 2.0, 3.0]], vec![[4.0, 5.0, 6.0]]];
    common::write_dcd(&no_box_path, &frames, None);
    let mut reader = DcdReader::open(&no_box_path).unwrap();
    let traj = reader.read_all().unwrap();
    assert_eq!(traj.positions, frames);
    assert_eq!(traj.unit_cells, None);

    // DCD with unit cell -> unit_cells is Some(Vec<[f64; 6]>) packed per frame
    let with_box_path = dir.path().join("with_box.dcd");
    let boxes = [[30.0, 31.0, 32.0], [33.0, 34.0, 35.0]];
    common::write_dcd(&with_box_path, &frames, Some(&boxes));
    let mut reader = DcdReader::open(&with_box_path).unwrap();
    let traj = reader.read_all().unwrap();
    assert_eq!(traj.positions, frames);
    assert_eq!(
        traj.unit_cells,
        Some(vec![
            [30.0, 31.0, 32.0, 90.0, 90.0, 90.0],
            [33.0, 34.0, 35.0, 90.0, 90.0, 90.0],
        ])
    );
}

#[test]
fn mdcrd_stride_1_and_stride_gt_1_skip_frames_accurately_with_and_without_box() {
    let dir = tempfile::tempdir().unwrap();
    // 4 atoms = 12 values per frame (spans 2 lines: 10 + 2 values), testing line-skipping boundary
    let frames: Vec<Vec<[f64; 3]>> = (0..7)
        .map(|f| (0..4).map(|a| [(f * 10 + a) as f64, 1.5, 2.25]).collect())
        .collect();
    let boxes: Vec<[f64; 3]> = (0..7).map(|f| [30.0 + f as f64, 31.0, 32.0]).collect();

    for (name, has_box) in [("nobox.mdcrd", false), ("withbox.mdcrd", true)] {
        let path = dir.path().join(name);
        common::write_mdcrd(&path, &frames, has_box.then_some(boxes.as_slice()));

        let mut tr = TrajectoryReader::open(&path, TrajectoryFormat::Mdcrd { has_box }, 4).unwrap();

        // stride == 1
        let all: Vec<_> = tr
            .frames(FrameRange::default())
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(all.len(), 7);
        for (i, frame) in all.iter().enumerate() {
            assert_eq!(frame.index, i);
            assert_eq!(frame.positions, frames[i]);
            assert_eq!(frame.box_lengths, has_box.then_some(boxes[i]));
        }

        // stride > 1 (triggers rewind + skip_frame without float parsing)
        let strided: Vec<_> = tr
            .frames(FrameRange {
                start: 1,
                end: Some(7),
                stride: 3,
            })
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(strided.len(), 2);
        assert_eq!(strided[0].index, 1);
        assert_eq!(strided[0].positions, frames[1]);
        assert_eq!(strided[0].box_lengths, has_box.then_some(boxes[1]));
        assert_eq!(strided[1].index, 4);
        assert_eq!(strided[1].positions, frames[4]);
        assert_eq!(strided[1].box_lengths, has_box.then_some(boxes[4]));
    }
}
