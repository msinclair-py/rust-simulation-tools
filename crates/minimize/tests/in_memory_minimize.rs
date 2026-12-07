//! Integration tests for in-memory minimization, non-orthorhombic box rejection,
//! and box-angle preservation (Issue #64).

use rst_core::amber::inpcrd::{parse_inpcrd, write_inpcrd, Inpcrd};
use rst_core::amber::prmtop_writer::write_prmtop;
use rst_core::topology::{Atom, Bond, BondType, BoxInfo, LjTable, Topology, TopologyBuilder};
use rst_minimize::config::MinimizeConfig;
use rst_minimize::force::ForceContext;
use rst_minimize::{
    minimize, minimize_file, minimize_with_options, CoordinatesInput, MinimizeFileError,
    TopologyInput,
};

/// Simple bonded dimer with equilibrium bond length 1.5 Å and k = 300 kcal/(mol·Å²).
fn bonded_dimer(box_info: Option<rst_core::topology::BoxInfo>) -> Topology {
    let mut tb = TopologyBuilder::new("dimer");
    tb.set_lj_table(LjTable::new(1, vec![0], vec![0.0], vec![0.0]));
    tb.add_residue("DIM");
    for name in ["A0", "A1"] {
        tb.add_atom(Atom {
            name: name.into(),
            amber_type: "CT".into(),
            lj_type: 0,
            charge: 0.0,
            atomic_number: 6,
            mass: 12.0,
            radius: 1.7,
            screen: 0.72,
        });
    }
    let bt = tb.add_bond_type(BondType { k: 300.0, r0: 1.5 });
    tb.add_bond(Bond { i: 0, j: 1, ty: bt });
    tb.set_box(box_info);
    tb.build().unwrap()
}

#[test]
fn minimize_borrows_positions_leaves_input_untouched_and_returns_minimized_positions() {
    let top = bonded_dimer(None);
    let initial = [[0.0, 0.0, 0.0], [1.9, 0.0, 0.0]];
    let initial_snapshot = initial;

    let cfg = MinimizeConfig {
        max_cycles: 200,
        sd_cycles: 50,
        convergence_rms: 1e-4,
        ..MinimizeConfig::default()
    };

    let result = minimize(&top, &initial, None, &cfg).expect("minimize failed");

    // Caller slice is untouched
    assert_eq!(initial, initial_snapshot);

    // Result carries minimized positions near equilibrium r0 = 1.5 Å
    assert_eq!(result.positions.len(), 2);
    let dx = result.positions[1][0] - result.positions[0][0];
    let dy = result.positions[1][1] - result.positions[0][1];
    let dz = result.positions[1][2] - result.positions[0][2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    assert!((dist - 1.5).abs() < 1e-3, "expected ~1.5 Å, got {dist}");

    // ForceContext owns box_dims and compute_forces takes no redundant box_dims arg
    let mut ctx = ForceContext::new(&top, &result.positions, None, cfg.cutoff);
    let mut forces = vec![[0.0; 3]; 2];
    let energy = ctx
        .compute_forces(&top, &result.positions, &mut forces)
        .total();
    assert!((energy - result.final_energy).abs() < 1e-8);
}

#[test]
fn periodic_topology_with_non_orthorhombic_beta_fails_fast() {
    let oct_box = BoxInfo {
        beta: 109.471219,
        dimensions: [30.0, 30.0, 30.0],
        last_solute_residue: 1,
        atoms_per_molecule: vec![2],
        first_solvent_molecule: 2,
        num_extra_points: 0,
    };
    let top = bonded_dimer(Some(oct_box));
    let coords = [[10.0, 10.0, 10.0], [11.8, 10.0, 10.0]];
    let cfg = MinimizeConfig {
        max_cycles: 5,
        cutoff: 8.0,
        ..MinimizeConfig::default()
    };

    let err = minimize(&top, &coords, Some([30.0, 30.0, 30.0]), &cfg)
        .expect_err("non-orthorhombic periodic topology must fail fast");
    assert!(
        err.to_lowercase().contains("orthorhombic"),
        "expected orthorhombic error message, got: {err}"
    );
}

#[test]
fn minimize_file_rejects_non_orthorhombic_inpcrd_and_preserves_near_90_angles() {
    let top = bonded_dimer(None);
    let dir = tempfile::tempdir().unwrap();
    let cfg = MinimizeConfig {
        max_cycles: 10,
        sd_cycles: 10,
        cutoff: 8.0,
        ..MinimizeConfig::default()
    };

    // Each non-orthorhombic angle axis (alpha, beta, gamma) > 1e-3 from 90° must fail fast
    for (name, angles) in [
        ("alpha", [90.05, 90.0, 90.0]),
        ("beta", [90.0, 109.471219, 90.0]),
        ("gamma", [90.0, 90.0, 120.0]),
    ] {
        let path = dir.path().join(format!("{name}.inpcrd"));
        let crd = Inpcrd {
            title: format!("non-orthorhombic {name}"),
            positions: vec![[10.0, 10.0, 10.0], [11.8, 10.0, 10.0]],
            box_dimensions: Some([30.0, 30.0, 30.0]),
            box_angles: Some(angles),
        };
        write_inpcrd(&crd, &path).unwrap();

        let err = minimize_file(&top, &path, &cfg, None)
            .expect_err(&format!("expected error for non-orthorhombic {name}"));
        assert!(
            matches!(err, MinimizeFileError::Minimize(ref msg) if msg.to_lowercase().contains("orthorhombic")),
            "unexpected error for {name}: {err:?}"
        );
    }

    // Angles within 1e-3 of 90° succeed and round-trip faithfully to output inpcrd
    let near_90 = [90.0005, 89.9996, 90.0003];
    let in_path = dir.path().join("near90.inpcrd");
    let out_path = dir.path().join("near90_out.inpcrd");
    let crd = Inpcrd {
        title: "near-orthorhombic box".into(),
        positions: vec![[10.0, 10.0, 10.0], [11.8, 10.0, 10.0]],
        box_dimensions: Some([30.0, 30.0, 30.0]),
        box_angles: Some(near_90),
    };
    write_inpcrd(&crd, &in_path).unwrap();

    let result = minimize_file(&top, &in_path, &cfg, Some(&out_path)).expect("near-90 should pass");
    assert_eq!(result.positions.len(), 2);
    let out_crd = parse_inpcrd(&out_path).unwrap();
    let got_angles = out_crd.box_angles.expect("output box_angles missing");
    for d in 0..3 {
        assert!(
            (got_angles[d] - near_90[d]).abs() < 1e-6,
            "angle[{d}] overwritten: got {}, expected {}",
            got_angles[d],
            near_90[d]
        );
    }
}

#[test]
fn minimize_with_options_resolves_topology_coordinates_and_box_defaults_and_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let ortho_box = BoxInfo {
        beta: 90.0,
        dimensions: [30.0, 30.0, 30.0],
        last_solute_residue: 1,
        atoms_per_molecule: vec![2],
        first_solvent_molecule: 2,
        num_extra_points: 0,
    };
    let periodic_top = bonded_dimer(Some(ortho_box));
    let prmtop_path = dir.path().join("dimer.prmtop");
    write_prmtop(&periodic_top, &prmtop_path).unwrap();

    let coords = [[10.0, 10.0, 10.0], [11.8, 10.0, 10.0]];
    let cfg = MinimizeConfig {
        max_cycles: 20,
        sd_cycles: 20,
        cutoff: 8.0,
        ..MinimizeConfig::default()
    };

    // 1. Array input with box_dimensions=None defaults from Topology box metadata
    let out_from_top = dir.path().join("from_top.inpcrd");
    let res_top = minimize_with_options(
        TopologyInput::Topology(&periodic_top),
        CoordinatesInput::Positions(&coords),
        &cfg,
        Some(&out_from_top),
        None,
    )
    .unwrap();
    let crd_top = parse_inpcrd(&out_from_top).unwrap();
    assert_eq!(crd_top.box_dimensions, Some([30.0, 30.0, 30.0]));
    assert_eq!(crd_top.positions.len(), 2);

    // 2. Prmtop path + Positions + explicit box_dimensions override
    let out_override = dir.path().join("override.inpcrd");
    let res_override = minimize_with_options(
        TopologyInput::PrmtopPath(&prmtop_path),
        CoordinatesInput::Positions(&coords),
        &cfg,
        Some(&out_override),
        Some([25.0, 26.0, 27.0]),
    )
    .unwrap();
    let crd_override = parse_inpcrd(&out_override).unwrap();
    assert_eq!(crd_override.box_dimensions, Some([25.0, 26.0, 27.0]));
    assert!(res_override.final_energy.is_finite());

    // 3. Inpcrd path defaults box from Inpcrd (even when different from Topology box)
    let inpcrd_path = dir.path().join("in.inpcrd");
    write_inpcrd(
        &Inpcrd {
            title: "input".into(),
            positions: coords.to_vec(),
            box_dimensions: Some([35.0, 36.0, 37.0]),
            box_angles: Some([90.0, 90.0, 90.0]),
        },
        &inpcrd_path,
    )
    .unwrap();
    let out_from_crd = dir.path().join("from_crd.inpcrd");
    let _res_crd = minimize_with_options(
        TopologyInput::Topology(&periodic_top),
        CoordinatesInput::InpcrdPath(&inpcrd_path),
        &cfg,
        Some(&out_from_crd),
        None,
    )
    .unwrap();
    let crd_from_crd = parse_inpcrd(&out_from_crd).unwrap();
    assert_eq!(crd_from_crd.box_dimensions, Some([35.0, 36.0, 37.0]));

    // 4. Non-orthorhombic Topology with Positions + box_dimensions=None fails fast
    let oct_top = bonded_dimer(Some(BoxInfo {
        beta: 109.471219,
        dimensions: [30.0, 30.0, 30.0],
        last_solute_residue: 1,
        atoms_per_molecule: vec![2],
        first_solvent_molecule: 2,
        num_extra_points: 0,
    }));
    let err = minimize_with_options(
        TopologyInput::Topology(&oct_top),
        CoordinatesInput::Positions(&coords),
        &cfg,
        None,
        None,
    )
    .expect_err("non-orthorhombic topology should fail fast when defaulting box");
    assert!(matches!(err, MinimizeFileError::Minimize(_)));
    assert!(res_top.final_energy.is_finite());

    // 5. Non-orthorhombic Inpcrd still fails fast even when box_dimensions is explicitly overridden
    let oct_inpcrd_path = dir.path().join("oct_override.inpcrd");
    write_inpcrd(
        &Inpcrd {
            title: "truncated octahedron".into(),
            positions: coords.to_vec(),
            box_dimensions: Some([30.0, 30.0, 30.0]),
            box_angles: Some([109.471219, 109.471219, 109.471219]),
        },
        &oct_inpcrd_path,
    )
    .unwrap();
    let err_override = minimize_with_options(
        TopologyInput::Topology(&periodic_top),
        CoordinatesInput::InpcrdPath(&oct_inpcrd_path),
        &cfg,
        None,
        Some([30.0, 30.0, 30.0]),
    )
    .expect_err("non-orthorhombic inpcrd must fail fast even with explicit box_dimensions");
    assert!(
        matches!(err_override, MinimizeFileError::Minimize(ref msg) if msg.to_lowercase().contains("orthorhombic")),
        "unexpected error: {err_override:?}"
    );
}
