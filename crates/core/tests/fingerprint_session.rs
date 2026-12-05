//! `fingerprint::Session` holds target/binder selections and fingerprints
//! trajectory frames in either direction.

mod common;

use std::path::PathBuf;

use rst_core::amber::inpcrd::parse_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::fingerprint::{FingerprintMode, Session, SessionError};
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
fn duplicate_residue_indices_stay_synchronized_with_frame_fingerprints() {
    let (mut session, positions) = session_and_positions();
    session.set_target_residues(vec![0, 1, 0]).unwrap();
    session.set_binder_residues(vec![2, 3, 2]).unwrap();

    assert_eq!(session.target_residues(), &[0, 1]);
    assert_eq!(session.binder_residues(), &[2, 3]);
    let fp = session.compute_frame(&positions).unwrap();
    assert_eq!(fp.vdw.len(), session.fingerprint_residues().len());
    assert_eq!(fp.elec.len(), session.fingerprint_residue_labels().len());
}
