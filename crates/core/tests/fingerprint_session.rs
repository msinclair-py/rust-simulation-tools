//! `fingerprint::Session` holds target/binder selections and fingerprints
//! trajectory frames in either direction.

mod common;

use std::path::PathBuf;

use rst_core::amber::inpcrd::parse_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::fingerprint::{compute_fingerprints, FingerprintMode, Session, SessionError};
use rst_core::selection::{select, select_full, SubsetSelection};
use rst_core::topology::{Atom, LjTable, Topology, TopologyBuilder};
use rst_core::trajectory::dcd::DcdReader;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../mmpbsa/tests/fixtures/solute")
        .join(name)
}

/// Solute topology with no trajectory, plus its coordinates (Å).
fn session_and_positions() -> (Session, Vec<[f64; 3]>) {
    let topology = parse_prmtop(fixture("solute.prmtop")).unwrap();
    let positions = parse_inpcrd(fixture("solute.inpcrd")).unwrap().positions;
    (Session::new(topology, None), positions)
}

/// Target = residues 0..10, binder = residues 10..14.
fn with_selections(session: &mut Session) {
    session.set_target_residues((0..10).collect()).unwrap();
    session.set_binder_residues((10..14).collect()).unwrap();
}

#[test]
fn binder_overlapping_target_is_rejected() {
    let (mut session, _) = session_and_positions();
    session.set_target_residues(vec![0, 1, 2]).unwrap();

    let err = session.set_binder_residues(vec![2, 3]).unwrap_err();
    assert!(matches!(err, SessionError::Invalid(_)), "{err}");
}

#[test]
fn mode_picks_which_side_is_fingerprinted() {
    let (mut session, positions) = session_and_positions();
    with_selections(&mut session);

    let target = session.compute_frame(&positions).unwrap();
    assert_eq!((target.vdw.len(), target.elec.len()), (10, 10));

    session.set_mode(FingerprintMode::Binder);
    let binder = session.compute_frame(&positions).unwrap();
    assert_eq!((binder.vdw.len(), binder.elec.len()), (4, 4));

    // Same pair interactions, summed from either side.
    let total = |v: &[f64], e: &[f64]| v.iter().sum::<f64>() + e.iter().sum::<f64>();
    let t = total(&target.vdw, &target.elec);
    let b = total(&binder.vdw, &binder.elec);
    assert!(t.abs() > 1.0, "neighbouring residues should interact: {t}");
    assert!((t - b).abs() < 1e-6 * t.abs(), "target {t} vs binder {b}");
}

#[test]
fn fingerprint_labels_follow_the_mode() {
    let (mut session, _) = session_and_positions();
    session.set_target_residues(vec![0, 1]).unwrap();
    session.set_binder_residues(vec![2]).unwrap();

    assert_eq!(session.fingerprint_residue_labels(), vec!["MET", "THR"]);
    session.set_mode(FingerprintMode::Binder);
    assert_eq!(session.fingerprint_residue_labels(), vec!["GLU"]);
    assert_eq!(session.target_residue_labels(), vec!["MET", "THR"]);
}

#[test]
fn computing_without_selections_is_an_error() {
    let (mut session, positions) = session_and_positions();
    assert!(matches!(
        session.compute_frame(&positions),
        Err(SessionError::Invalid(_))
    ));
    session.set_target_residues(vec![0]).unwrap();
    assert!(matches!(
        session.compute_frame(&positions),
        Err(SessionError::Invalid(_))
    ));
}

#[test]
fn next_frame_walks_the_trajectory_then_stops() {
    let topology = parse_prmtop(fixture("solute.prmtop")).unwrap();
    // Round to f32 as DCD storage does, so the frame read back is identical.
    let positions: Vec<[f64; 3]> = parse_inpcrd(fixture("solute.inpcrd"))
        .unwrap()
        .positions
        .iter()
        .map(|p| p.map(|x| x as f32 as f64))
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let dcd = dir.path().join("t.dcd");
    common::write_dcd(&dcd, &[positions.clone(), positions.clone()], None);

    let mut session = Session::new(topology, Some(DcdReader::open(&dcd).unwrap()));
    with_selections(&mut session);
    let expected = session.compute_frame(&positions).unwrap();

    assert_eq!(session.n_frames(), 2);
    assert_eq!(session.next_frame().unwrap(), Some(expected.clone()));
    assert_eq!(session.current_frame(), 1);
    assert_eq!(session.next_frame().unwrap(), Some(expected));
    assert_eq!(session.next_frame().unwrap(), None);
}

#[test]
fn next_frame_without_trajectory_is_an_error() {
    let (mut session, _) = session_and_positions();
    with_selections(&mut session);
    assert!(matches!(
        session.next_frame(),
        Err(SessionError::Invalid(_))
    ));
}

#[test]
fn empty_binder_counts_as_unset() {
    let (mut session, positions) = session_and_positions();
    session.set_target_residues(vec![0]).unwrap();
    session.set_binder_residues(vec![]).unwrap();
    assert!(matches!(
        session.compute_frame(&positions),
        Err(SessionError::Invalid(_))
    ));
}

#[test]
fn from_topology_accepts_in_memory_topology_and_optional_dcd() {
    let topology = parse_prmtop(fixture("solute.prmtop")).unwrap();
    let positions: Vec<[f64; 3]> = parse_inpcrd(fixture("solute.inpcrd"))
        .unwrap()
        .positions
        .iter()
        .map(|p| p.map(|x| x as f32 as f64))
        .collect();

    let mut no_traj = Session::from_topology(topology.clone(), None).unwrap();
    assert_eq!(no_traj.n_frames(), 0);
    with_selections(&mut no_traj);
    let single = no_traj.compute_frame(&positions).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let dcd = dir.path().join("t.dcd");
    common::write_dcd(&dcd, std::slice::from_ref(&positions), None);

    let mut with_traj = Session::from_topology(topology, Some(&dcd)).unwrap();
    assert_eq!(with_traj.n_frames(), 1);
    with_selections(&mut with_traj);
    assert_eq!(with_traj.next_frame().unwrap(), Some(single));
}

#[test]
fn return_residue_names_controls_frame_labels() {
    let (mut session, positions) = session_and_positions();
    session.set_target_residues(vec![0, 1]).unwrap();
    session.set_binder_residues(vec![2]).unwrap();

    assert!(!session.return_residue_names());
    let without_names = session.compute_frame(&positions).unwrap();
    assert_eq!(without_names.residue_labels, None);

    session.set_return_residue_names(true);
    assert!(session.return_residue_names());
    let with_names = session.compute_frame(&positions).unwrap();
    assert_eq!(
        with_names.residue_labels,
        Some(vec!["MET".to_string(), "THR".to_string()])
    );

    session.set_mode(FingerprintMode::Binder);
    let binder_names = session.compute_frame(&positions).unwrap();
    assert_eq!(binder_names.residue_labels, Some(vec!["GLU".to_string()]));
}

#[test]
fn subset_selection_groups_sub_residue_atoms_by_parent_residue() {
    let (mut session, positions) = session_and_positions();

    // Sub-residue selection: only sidechain atoms of residues 1-3 (0-based 0, 1, 2: MET, THR, GLU)
    session
        .set_target_selection(
            &SubsetSelection::Expr("resid 1 to 3 and sidechain".into()),
            None,
        )
        .unwrap();
    let binder_sel = select_full(session.topology(), "resid 11 to 14").unwrap();
    session
        .set_binder_selection(&SubsetSelection::from(binder_sel), None)
        .unwrap();

    assert_eq!(session.target_residues(), &[0, 1, 2]);
    assert_eq!(session.target_residue_labels(), vec!["MET", "THR", "GLU"]);
    assert_eq!(session.binder_residues(), &[10, 11, 12, 13]);

    let sidechain_fp = session.compute_frame(&positions).unwrap();
    assert_eq!(sidechain_fp.vdw.len(), 3);
    assert_eq!(sidechain_fp.elec.len(), 3);

    // Compare against full-residue selection for the same residues: sidechain-only
    // excludes backbone atoms, so energies must match exact sidechain atoms via compute_fingerprints.
    let sc_atoms = select(session.topology(), "resid 1 to 3 and sidechain").unwrap();
    let atom_res = session.topology().atom_residue_indices();
    let mut offsets = vec![0usize];
    for r in 0..3 {
        let count = sc_atoms.iter().filter(|&&a| atom_res[a] == r).count();
        offsets.push(offsets.last().unwrap() + count);
    }
    let binder_atoms = select(session.topology(), "resid 11 to 14").unwrap();
    let (exp_vdw, exp_elec) = compute_fingerprints(
        &positions,
        session.topology().charges(),
        &session.topology().sigmas(),
        &session.topology().epsilons(),
        &sc_atoms,
        &offsets,
        &binder_atoms,
    )
    .unwrap();
    assert_eq!(sidechain_fp.vdw, exp_vdw);
    assert_eq!(sidechain_fp.elec, exp_elec);
}

fn solvated_topology() -> (Topology, Vec<[f64; 3]>) {
    let mut b = TopologyBuilder::new("solvated");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.8, 0.15)]));

    // Residue 0: ALA (2 atoms)
    b.add_residue("ALA");
    for (name, q) in [("CA", 0.5), ("CB", -0.5)] {
        b.add_atom(Atom {
            name: name.into(),
            amber_type: "CT".into(),
            lj_type: 0,
            charge: q,
            atomic_number: 6,
            mass: 12.0,
            radius: 1.7,
            screen: 0.72,
        });
    }
    // Residue 1: WAT (3 atoms)
    b.add_residue("WAT");
    for (name, q, z, m) in [
        ("O", -0.8, 8, 16.0),
        ("H1", 0.4, 1, 1.0),
        ("H2", 0.4, 1, 1.0),
    ] {
        b.add_atom(Atom {
            name: name.into(),
            amber_type: "OW".into(),
            lj_type: 0,
            charge: q,
            atomic_number: z,
            mass: m,
            radius: 1.5,
            screen: 0.85,
        });
    }
    // Residue 2: Na+ ion (1 atom)
    b.add_residue("Na+");
    b.add_atom(Atom {
        name: "Na+".into(),
        amber_type: "Na+".into(),
        lj_type: 0,
        charge: 1.0,
        atomic_number: 11,
        mass: 22.99,
        radius: 1.5,
        screen: 0.85,
    });

    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [4.8, 0.5, 0.0],
        [4.8, -0.5, 0.0],
        [5.5, 0.0, 0.0],
    ];
    (b.build().unwrap(), positions)
}

#[test]
fn subset_selection_preserves_water_and_ions_without_auto_stripping() {
    let (topology, positions) = solvated_topology();
    let mut session = Session::new(topology, None);

    session
        .set_target_selection(&SubsetSelection::Expr("water or resname Na+".into()), None)
        .unwrap();
    session
        .set_binder_selection(&SubsetSelection::Expr("resname ALA".into()), None)
        .unwrap();

    assert_eq!(session.target_residues(), &[1, 2]);
    assert_eq!(session.target_residue_labels(), vec!["WAT", "Na+"]);

    let fp = session.compute_frame(&positions).unwrap();
    assert_eq!(fp.vdw.len(), 2);
    assert_eq!(fp.elec.len(), 2);
    assert!(fp.vdw[0].abs() > 0.0 && fp.elec[0].abs() > 0.0);
    assert!(fp.vdw[1].abs() > 0.0 && fp.elec[1].abs() > 0.0);
}

#[test]
fn overlap_is_rejected_symmetrically_at_atom_level() {
    let (mut session, positions) = session_and_positions();

    // Binder first, then overlapping target: must be rejected.
    session.set_binder_residues(vec![2, 3]).unwrap();
    let err = session.set_target_residues(vec![1, 2]).unwrap_err();
    assert!(
        matches!(err, SessionError::Invalid(ref m) if m.contains("overlap")),
        "{err}"
    );
    assert!(session.target_residues().is_empty());

    // Disjoint sub-residue selections within the SAME residue are allowed.
    session
        .set_target_selection(&SubsetSelection::Expr("resid 1 and backbone".into()), None)
        .unwrap();
    session
        .set_binder_selection(&SubsetSelection::Expr("resid 1 and sidechain".into()), None)
        .unwrap();
    assert_eq!(session.target_residues(), &[0]);
    assert_eq!(session.binder_residues(), &[0]);
    let fp = session.compute_frame(&positions).unwrap();
    assert_eq!(fp.vdw.len(), 1);
    assert!(fp.vdw[0].abs() > 0.0 || fp.elec[0].abs() > 0.0);

    // Single shared atom is rejected in both directions.
    let (mut s2, _) = session_and_positions();
    s2.set_binder_selection(&SubsetSelection::Atoms(vec![1, 2]), None)
        .unwrap();
    let err = s2
        .set_target_selection(&SubsetSelection::Atoms(vec![0, 1]), None)
        .unwrap_err();
    assert!(
        matches!(err, SessionError::Invalid(ref m) if m.contains("overlap")),
        "{err}"
    );
}

#[test]
fn within_selection_resolves_once_and_stays_fixed_across_frames() {
    let (topology, _) = solvated_topology();
    // Frame 0: ALA near origin, WAT at 4 Å (within 5 Å), Na+ at 20 Å (outside 5 Å)
    let frame0 = vec![
        [0.0, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [4.8, 0.5, 0.0],
        [4.8, -0.5, 0.0],
        [20.0, 0.0, 0.0],
    ];
    // Frame 1: WAT moves to 20 Å (beyond 10 Å cutoff), Na+ moves to 4 Å
    let frame1 = vec![
        [0.0, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [20.0, 0.0, 0.0],
        [20.8, 0.5, 0.0],
        [20.8, -0.5, 0.0],
        [4.0, 0.0, 0.0],
    ];

    let dir = tempfile::tempdir().unwrap();
    let dcd = dir.path().join("within.dcd");
    common::write_dcd(&dcd, &[frame0.clone(), frame1], None);

    let mut session = Session::from_topology(topology, Some(&dcd)).unwrap();
    session.set_return_residue_names(true);
    session
        .set_target_selection(
            &SubsetSelection::Expr("not resname ALA and within 5.0 of resname ALA".into()),
            Some(&frame0),
        )
        .unwrap();
    session
        .set_binder_selection(&SubsetSelection::Expr("resname ALA".into()), None)
        .unwrap();

    assert_eq!(session.target_residues(), &[1]);
    assert_eq!(session.target_residue_labels(), vec!["WAT"]);

    let fp0 = session.next_frame().unwrap().unwrap();
    assert_eq!(fp0.vdw.len(), 1);
    assert_eq!(fp0.residue_labels, Some(vec!["WAT".to_string()]));
    assert!(fp0.vdw[0].abs() > 0.0 && fp0.elec[0].abs() > 0.0);

    // On frame 1, selection remains fixed to WAT (not re-evaluated to Na+):
    let fp1 = session.next_frame().unwrap().unwrap();
    assert_eq!(fp1.vdw.len(), 1);
    assert_eq!(fp1.residue_labels, Some(vec!["WAT".to_string()]));
    assert_eq!(fp1.vdw[0], 0.0);
    assert_eq!(fp1.elec[0], 0.0);
}

#[test]
fn within_selection_without_coordinates_returns_clear_error() {
    let (topology, _) = solvated_topology();
    let mut session = Session::new(topology, None);
    let expr = SubsetSelection::Expr("within 5.0 of resname ALA".into());

    let err_t = session.set_target_selection(&expr, None).unwrap_err();
    assert!(
        matches!(err_t, SessionError::Invalid(ref m) if m.contains("within") && m.contains("coordinates")),
        "{err_t}"
    );

    let err_b = session.set_binder_selection(&expr, None).unwrap_err();
    assert!(
        matches!(err_b, SessionError::Invalid(ref m) if m.contains("within") && m.contains("coordinates")),
        "{err_b}"
    );
}
