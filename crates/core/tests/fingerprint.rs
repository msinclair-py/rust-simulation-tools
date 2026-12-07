//! Tests for the public `rst_core::fingerprint::compute_fingerprints` seam.

use rst_core::fingerprint::{compute_fingerprints, FingerprintError};

#[test]
fn compute_fingerprints_returns_vdw_then_elec_in_kcal_mol() {
    let positions = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [50.0, 0.0, 0.0]];
    let charges = [1.0, -1.0, 1.0];
    let sigmas = [3.0, 3.0, 3.0];
    let epsilons = [0.25, 0.25, 0.25];
    let resmap_indices = [0, 2];
    let resmap_offsets = [0, 1, 2];
    let binder_indices = [1];

    let (vdw, elec) = compute_fingerprints(
        &positions,
        &charges,
        &sigmas,
        &epsilons,
        &resmap_indices,
        &resmap_offsets,
        &binder_indices,
    )
    .expect("valid inputs should succeed");

    assert_eq!(vdw.len(), 2);
    assert_eq!(elec.len(), 2);

    // Independent analytic check for atom 0 vs binder atom 1 at r = 5.0 Å:
    // LJ: 4 * 0.25 * ((3/5)^12 - (3/5)^6) = -0.044479217664 kcal/mol
    // RF: -332.05221729 * (1/5 + (79/161000)*25 - 240/1610) = -20.98528764550155 kcal/mol
    assert!(
        (vdw[0] - (-0.044_479_217_664)).abs() < 1e-12,
        "vdw={}",
        vdw[0]
    );
    assert!(
        (elec[0] - (-20.985_287_645_501_55)).abs() < 1e-12,
        "elec={}",
        elec[0]
    );

    // Second residue is 50 Å away (beyond 10 Å cutoff): zero interaction.
    assert_eq!(vdw[1], 0.0);
    assert_eq!(elec[1], 0.0);
}

#[test]
fn compute_fingerprints_rejects_empty_and_single_element_offsets() {
    let positions = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
    let charges = [1.0, -1.0];
    let sigmas = [3.0, 3.0];
    let epsilons = [0.25, 0.25];

    assert_eq!(
        compute_fingerprints(&positions, &charges, &sigmas, &epsilons, &[0], &[], &[1]),
        Err(FingerprintError::EmptyResidueMap)
    );
    assert_eq!(
        compute_fingerprints(&positions, &charges, &sigmas, &epsilons, &[0], &[0], &[1]),
        Err(FingerprintError::EmptyResidueMap)
    );
}

#[test]
fn compute_fingerprints_rejects_non_monotonic_and_oob_offsets() {
    let positions = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [8.0, 0.0, 0.0]];
    let charges = [1.0, -1.0, 0.5];
    let sigmas = [3.0, 3.0, 3.0];
    let epsilons = [0.25, 0.25, 0.25];

    assert_eq!(
        compute_fingerprints(
            &positions,
            &charges,
            &sigmas,
            &epsilons,
            &[0, 1],
            &[0, 2, 1],
            &[2]
        ),
        Err(FingerprintError::NonMonotonicOffsets {
            index: 1,
            prev: 2,
            next: 1,
        })
    );

    assert_eq!(
        compute_fingerprints(
            &positions,
            &charges,
            &sigmas,
            &epsilons,
            &[0, 1],
            &[0, 5],
            &[2]
        ),
        Err(FingerprintError::OffsetOutOfBounds {
            offset: 5,
            resmap_len: 2,
        })
    );

    assert_eq!(
        compute_fingerprints(
            &positions,
            &charges,
            &sigmas,
            &epsilons,
            &[0, 1],
            &[3, 3],
            &[2]
        ),
        Err(FingerprintError::OffsetOutOfBounds {
            offset: 3,
            resmap_len: 2,
        })
    );
}

#[test]
fn compute_fingerprints_rejects_out_of_bounds_atom_indices() {
    let positions = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
    let charges = [1.0, -1.0];
    let sigmas = [3.0, 3.0];
    let epsilons = [0.25, 0.25];

    assert_eq!(
        compute_fingerprints(
            &positions,
            &charges,
            &sigmas,
            &epsilons,
            &[2],
            &[0, 1],
            &[1]
        ),
        Err(FingerprintError::AtomIndexOutOfBounds {
            source: "resmap_indices",
            index: 2,
            n_atoms: 2,
        })
    );

    assert_eq!(
        compute_fingerprints(
            &positions,
            &charges,
            &sigmas,
            &epsilons,
            &[0],
            &[0, 1],
            &[99]
        ),
        Err(FingerprintError::AtomIndexOutOfBounds {
            source: "binder_indices",
            index: 99,
            n_atoms: 2,
        })
    );
}

#[test]
fn compute_fingerprints_rejects_parameter_length_mismatch() {
    let positions = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
    let charges = [1.0, -1.0];
    let sigmas = [3.0, 3.0];
    let epsilons = [0.25, 0.25];

    assert_eq!(
        compute_fingerprints(&positions, &[1.0], &sigmas, &epsilons, &[0], &[0, 1], &[1]),
        Err(FingerprintError::LengthMismatch {
            parameter: "charges",
            expected: 2,
            got: 1,
        })
    );
    assert_eq!(
        compute_fingerprints(&positions, &charges, &[3.0], &epsilons, &[0], &[0, 1], &[1]),
        Err(FingerprintError::LengthMismatch {
            parameter: "sigmas",
            expected: 2,
            got: 1,
        })
    );
    assert_eq!(
        compute_fingerprints(&positions, &charges, &sigmas, &[0.25], &[0], &[0, 1], &[1]),
        Err(FingerprintError::LengthMismatch {
            parameter: "epsilons",
            expected: 2,
            got: 1,
        })
    );
}

#[test]
fn compute_fingerprints_handles_empty_binder_without_panicking() {
    let positions = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
    let charges = [1.0, -1.0];
    let sigmas = [3.0, 3.0];
    let epsilons = [0.25, 0.25];

    let (vdw, elec) =
        compute_fingerprints(&positions, &charges, &sigmas, &epsilons, &[0], &[0, 1], &[])
            .expect("empty binder should produce zero energies");
    assert_eq!(vdw, vec![0.0]);
    assert_eq!(elec, vec![0.0]);
}
