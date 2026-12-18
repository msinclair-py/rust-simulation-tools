//! `unwrap_dcd` reads a DCD frame range and removes periodic jumps.

mod common;

use rst_core::kabsch::{kabsch_align, kabsch_align_in_place, kabsch_align_into};
use rst_core::topology::{Atom, Bond, BondType, LjTable, Topology, TopologyBuilder};
use rst_core::trajectory::FrameRange;
use rst_core::wrapping::{
    unwrap_dcd, unwrap_system, unwrap_system_in_place, unwrap_system_into, FragmentUnwrapper,
    UnwrapDcdError,
};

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

    let out = unwrap_dcd(&path, FrameRange::default(), None, None).unwrap();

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
    let out = unwrap_dcd(&path, range, None, None).unwrap();

    let xs: Vec<f64> = out.positions.iter().map(|f| f[0][0]).collect();
    assert_eq!(xs, vec![9.5, 10.5]);
}

#[test]
fn trajectory_without_unit_cell_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.dcd");
    common::write_dcd(&path, &common::indexed_frames(2), None);

    let err = unwrap_dcd(&path, FrameRange::default(), None, None).unwrap_err();
    assert!(matches!(err, UnwrapDcdError::Invalid(_)), "{err}");
}

#[test]
fn missing_file_is_an_io_error() {
    let err = unwrap_dcd("/nonexistent/t.dcd", FrameRange::default(), None, None).unwrap_err();
    assert!(matches!(err, UnwrapDcdError::Io(_)), "{err}");
}

fn dimer_plus_ion_topology() -> Topology {
    let mut b = TopologyBuilder::new("dimer_plus_ion");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.7, 0.1)]));
    b.add_residue("MOL");
    for name in ["C0", "C1", "NA"] {
        b.add_atom(Atom {
            name: name.into(),
            amber_type: "C".into(),
            lj_type: 0,
            charge: 0.0,
            atomic_number: 6,
            mass: 12.0,
            radius: 1.7,
            screen: 0.72,
        });
    }
    let bt = b.add_bond_type(BondType { k: 300.0, r0: 0.8 });
    b.add_bond(Bond { i: 0, j: 1, ty: bt });
    b.build().unwrap()
}

#[test]
fn unwrap_dcd_reconstructs_broken_fragments_and_matches_unwrap_system() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("broken_frag.dcd");
    // Atoms 0 & 1 form a covalent Fragment split across x=10 in frame 0 (9.6 and 0.4).
    // Atom 2 is an independent ion at x=2.0.
    let frames = vec![
        vec![[9.6, 5.0, 5.0], [0.4, 5.0, 5.0], [2.0, 5.0, 5.0]],
        vec![[0.2, 5.0, 5.0], [1.0, 5.0, 5.0], [2.3, 5.0, 5.0]],
    ];
    let boxes = [[10.0, 10.0, 10.0]; 2];
    common::write_dcd(&path, &frames, Some(&boxes));

    let fragments = [0usize, 0, 1];
    let topo = dimer_plus_ion_topology();

    // DCD stores f32 coordinates, so compare against unwrap_system on the f32-rounded frames.
    let f32_frames: Vec<Vec<[f64; 3]>> = frames
        .iter()
        .map(|f| {
            f.iter()
                .map(|&[x, y, z]| [(x as f32) as f64, (y as f32) as f64, (z as f32) as f64])
                .collect()
        })
        .collect();

    let expected_frags = unwrap_system(&f32_frames, &boxes, Some(&fragments), None).unwrap();
    let got_frags = unwrap_dcd(&path, FrameRange::default(), Some(&fragments), None).unwrap();
    assert_eq!(got_frags.positions, expected_frags);
    assert!((got_frags.positions[0][1][0] - 10.4).abs() < 1e-5);
    assert!((got_frags.positions[1][0][0] - 10.2).abs() < 1e-5);
    assert!((got_frags.positions[1][1][0] - 11.0).abs() < 1e-5);

    let expected_topo = unwrap_system(&f32_frames, &boxes, None, Some(&topo)).unwrap();
    let got_topo = unwrap_dcd(&path, FrameRange::default(), None, Some(&topo)).unwrap();
    assert_eq!(got_topo.positions, expected_topo);

    let expected_both = unwrap_system(&f32_frames, &boxes, Some(&fragments), Some(&topo)).unwrap();
    let got_both = unwrap_dcd(&path, FrameRange::default(), Some(&fragments), Some(&topo)).unwrap();
    assert_eq!(got_both.positions, expected_both);

    // Mismatched fragment_indices length -> Invalid error
    let err = unwrap_dcd(&path, FrameRange::default(), Some(&[0]), None).unwrap_err();
    assert!(matches!(err, UnwrapDcdError::Invalid(_)), "{err}");

    // Flat _into, _in_place, and streaming FragmentUnwrapper match unwrap_system and unwrap_dcd.
    let n_atoms = 3;
    let flat_raw: Vec<[f64; 3]> = f32_frames.iter().flatten().copied().collect();
    let mut flat_into = vec![[0.0; 3]; flat_raw.len()];
    unwrap_system_into(
        &flat_raw,
        n_atoms,
        &boxes,
        Some(&fragments),
        Some(&topo),
        &mut flat_into,
    )
    .unwrap();

    let mut flat_in_place = flat_raw.clone();
    unwrap_system_in_place(
        &mut flat_in_place,
        n_atoms,
        &boxes,
        Some(&fragments),
        Some(&topo),
    )
    .unwrap();

    let mut flat_streamed = flat_raw.clone();
    let mut unwrapper = FragmentUnwrapper::new(n_atoms, Some(&fragments), Some(&topo)).unwrap();
    for (frame, &box_dims) in flat_streamed.chunks_exact_mut(n_atoms).zip(boxes.iter()) {
        unwrapper.unwrap_frame_in_place(frame, box_dims).unwrap();
    }

    let expected_flat: Vec<[f64; 3]> = expected_both.iter().flatten().copied().collect();
    assert_eq!(flat_into, expected_flat);
    assert_eq!(flat_in_place, expected_flat);
    assert_eq!(flat_streamed, expected_flat);

    // Kabsch flat _into and _in_place match legacy kabsch_align on the unwrapped frames.
    let reference = &got_both.positions[0];
    let align_indices = [0usize, 1, 2];
    let legacy_aligned = kabsch_align(&got_both.positions, reference, &align_indices);
    let legacy_flat: Vec<[f64; 3]> = legacy_aligned.iter().flatten().copied().collect();

    let mut kabsch_out = vec![[0.0; 3]; flat_into.len()];
    kabsch_align_into(
        &flat_into,
        n_atoms,
        reference,
        &align_indices,
        &mut kabsch_out,
    )
    .unwrap();
    assert_eq!(kabsch_out, legacy_flat);

    let mut kabsch_in_place = flat_into.clone();
    kabsch_align_in_place(&mut kabsch_in_place, n_atoms, reference, &align_indices).unwrap();
    assert_eq!(kabsch_in_place, legacy_flat);
}
