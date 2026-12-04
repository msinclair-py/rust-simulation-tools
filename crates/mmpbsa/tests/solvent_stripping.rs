use rst_core::topology::{Atom, Bond, BondType, LjTable, Topology, TopologyBuilder};
use rst_mmpbsa::binding::{
    compute_binding_energy, compute_binding_energy_single_frame, BindingConfig, SolvationMethod,
    TrajectoryFormat,
};
use rst_mmpbsa::decomposition::decompose_binding_energy;
use rst_mmpbsa::gb_energy::GbParams;
use rst_mmpbsa::pb_energy::PbParams;
use rst_mmpbsa::sa_energy::SaParams;

/// Build a small solvated complex topology with:
/// - Res 0: "ALA" (2 atoms) — receptor solute
/// - Res 1: "ZN"  (1 atom)  — structural ion in receptor (preserved)
/// - Res 2: "LIG" (2 atoms) — ligand solute
/// - Res 3: "Na+" (1 atom)  — mobile ion (stripped)
/// - Res 4: "Cl-" (1 atom)  — mobile ion (stripped)
/// - Res 5: "WAT" (3 atoms) — explicit water (stripped)
/// - Res 6: "OPC" (4 atoms) — explicit 4-site water (stripped)
fn solvated_complex_fixture() -> (Topology, Vec<[f64; 3]>) {
    let mut b = TopologyBuilder::new("solvated complex");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[
        (1.90, 0.10), // 0: heavy atom
        (1.20, 0.02), // 1: hydrogen
        (0.00, 0.00), // 2: extra point
    ]));
    b.add_bond_type(BondType { k: 300.0, r0: 1.5 });
    b.add_bond_type(BondType {
        k: 553.0,
        r0: 0.9572,
    });

    let mut coords = Vec::new();
    let mut add = |b: &mut TopologyBuilder,
                   name: &str,
                   lj_type: usize,
                   charge: f64,
                   z: i32,
                   mass: f64,
                   radius: f64,
                   pos: [f64; 3]| {
        b.add_atom(Atom {
            name: name.into(),
            amber_type: name.into(),
            lj_type,
            charge,
            atomic_number: z,
            mass,
            radius,
            screen: 0.8,
        });
        coords.push(pos);
    };

    // Res 0: ALA (atoms 0, 1)
    b.add_residue("ALA");
    add(&mut b, "CA", 0, 0.25, 6, 12.01, 1.70, [0.0, 0.0, 0.0]);
    add(&mut b, "O", 0, -0.55, 8, 16.00, 1.50, [1.5, 0.0, 0.0]);
    b.add_bond(Bond { i: 0, j: 1, ty: 0 });

    // Res 1: ZN structural cofactor (atom 2)
    b.add_residue("ZN");
    add(&mut b, "ZN", 0, 2.00, 30, 65.38, 1.40, [0.0, 2.2, 0.0]);

    // Res 2: LIG (atoms 3, 4)
    b.add_residue("LIG");
    add(&mut b, "C1", 0, 0.40, 6, 12.01, 1.70, [4.2, 0.0, 0.0]);
    add(&mut b, "O1", 0, -0.60, 8, 16.00, 1.50, [5.7, 0.0, 0.0]);
    b.add_bond(Bond { i: 3, j: 4, ty: 0 });

    // Res 3: Na+ mobile ion (atom 5) — placed near interface so keeping it strongly alters ΔG
    b.add_residue("Na+");
    add(&mut b, "Na+", 0, 1.00, 11, 22.99, 1.50, [2.8, 1.8, 0.0]);

    // Res 4: Cl- mobile ion (atom 6)
    b.add_residue("Cl-");
    add(&mut b, "Cl-", 0, -1.00, 17, 35.45, 1.70, [2.8, -1.8, 0.0]);

    // Res 5: WAT (atoms 7, 8, 9)
    b.add_residue("WAT");
    add(&mut b, "O", 0, -0.834, 8, 16.00, 1.50, [2.8, 0.0, 2.5]);
    add(&mut b, "H1", 1, 0.417, 1, 1.008, 1.20, [3.4, 0.6, 2.5]);
    add(&mut b, "H2", 1, 0.417, 1, 1.008, 1.20, [2.2, 0.6, 2.5]);
    b.add_bond(Bond { i: 7, j: 8, ty: 1 });
    b.add_bond(Bond { i: 7, j: 9, ty: 1 });

    // Res 6: OPC (atoms 10, 11, 12, 13)
    b.add_residue("OPC");
    add(&mut b, "O", 0, 0.0, 8, 16.00, 1.50, [2.8, 0.0, -2.5]);
    add(&mut b, "H1", 1, 0.6791, 1, 1.008, 1.20, [3.4, -0.6, -2.5]);
    add(&mut b, "H2", 1, 0.6791, 1, 1.008, 1.20, [2.2, -0.6, -2.5]);
    add(&mut b, "EPW", 2, -1.3582, 0, 0.0, 1.00, [2.8, -0.15, -2.5]);
    b.add_bond(Bond {
        i: 10,
        j: 11,
        ty: 1,
    });
    b.add_bond(Bond {
        i: 10,
        j: 12,
        ty: 1,
    });

    (b.build().unwrap(), coords)
}

fn write_mdcrd(path: &std::path::Path, coords: &[[f64; 3]]) {
    use std::fmt::Write;
    let mut out = String::from("synthetic mdcrd\n");
    let flat: Vec<f64> = coords.iter().flat_map(|c| c.iter().copied()).collect();
    for (idx, val) in flat.iter().enumerate() {
        write!(out, "{val:8.3}").unwrap();
        if (idx + 1) % 10 == 0 || idx + 1 == flat.len() {
            out.push('\n');
        }
    }
    std::fs::write(path, out).unwrap();
}

#[test]
fn binding_energy_strips_water_and_mobile_ions_across_gb_pb_and_trajectory() {
    let (top, coords) = solvated_complex_fixture();

    for method in [
        SolvationMethod::GB(GbParams::default()),
        SolvationMethod::PB(PbParams {
            grid_spacing: 1.0,
            ..PbParams::default()
        }),
    ] {
        let solute_only = BindingConfig {
            receptor_residues: vec![0, 1],
            ligand_residues: vec![2],
            solvation_method: method.clone(),
            sa_params: SaParams::default(),
            trajectory_format: TrajectoryFormat::Mdcrd { has_box: false },
            stride: 1,
            start_frame: 0,
            end_frame: usize::MAX,
            ..BindingConfig::default()
        };
        // Union [0..=6] covers all 14 atoms in `top` (previously hit unsolvated fast path).
        let spanning_solvent = BindingConfig {
            receptor_residues: vec![0, 1, 3, 5],
            ligand_residues: vec![2, 4, 6],
            ..solute_only.clone()
        };

        let expected = compute_binding_energy_single_frame(&top, &coords, &solute_only).unwrap();
        let got = compute_binding_energy_single_frame(&top, &coords, &spanning_solvent).unwrap();

        assert!((got.delta_mm - expected.delta_mm).abs() < 1e-10);
        assert!((got.delta_polar - expected.delta_polar).abs() < 1e-10);
        assert!((got.delta_sa - expected.delta_sa).abs() < 1e-10);
        assert!((got.delta_total - expected.delta_total).abs() < 1e-10);
    }

    // Multi-frame trajectory path: also verify last_frame_coords is sliced to the 5 solute atoms.
    let mdcrd_path = std::env::temp_dir().join(format!(
        "rst_mmpbsa_strip_test_{}.mdcrd",
        std::process::id()
    ));
    write_mdcrd(&mdcrd_path, &coords);

    let solute_cfg = BindingConfig {
        receptor_residues: vec![0, 1],
        ligand_residues: vec![2],
        solvation_method: SolvationMethod::GB(GbParams::default()),
        sa_params: SaParams::default(),
        trajectory_format: TrajectoryFormat::Mdcrd { has_box: false },
        stride: 1,
        start_frame: 0,
        end_frame: usize::MAX,
        ..BindingConfig::default()
    };
    let solvated_cfg = BindingConfig {
        receptor_residues: vec![0, 1, 3, 5],
        ligand_residues: vec![2, 4, 6],
        ..solute_cfg.clone()
    };

    let expected_traj = compute_binding_energy(&top, &mdcrd_path, &solute_cfg).unwrap();
    let got_traj = compute_binding_energy(&top, &mdcrd_path, &solvated_cfg).unwrap();
    let _ = std::fs::remove_file(&mdcrd_path);

    assert_eq!(got_traj.last_frame_coords.len(), 5);
    assert!(
        (got_traj.mean_delta_total - expected_traj.mean_delta_total).abs() < 1e-10,
        "got {}, expected {}",
        got_traj.mean_delta_total,
        expected_traj.mean_delta_total
    );
}

#[test]
fn binding_energy_errors_when_receptor_or_ligand_empty_after_stripping() {
    let (top, coords) = solvated_complex_fixture();
    let base = BindingConfig {
        receptor_residues: vec![0, 1],
        ligand_residues: vec![2],
        solvation_method: SolvationMethod::GB(GbParams::default()),
        sa_params: SaParams::default(),
        trajectory_format: TrajectoryFormat::Mdcrd { has_box: false },
        stride: 1,
        start_frame: 0,
        end_frame: usize::MAX,
        ..BindingConfig::default()
    };

    // Receptor contains only Na+ and WAT.
    let empty_receptor = BindingConfig {
        receptor_residues: vec![3, 5],
        ..base.clone()
    };
    let err_rec = compute_binding_energy_single_frame(&top, &coords, &empty_receptor)
        .expect_err("receptor with only water/ions should fail");
    assert!(
        err_rec.to_string().to_lowercase().contains("receptor"),
        "expected error mentioning receptor, got: {err_rec}"
    );

    // Ligand contains only mobile ions + water (mimics naive 0..mid, mid..n_res on solvated prmtop).
    let empty_ligand = BindingConfig {
        receptor_residues: vec![0, 1, 2],
        ligand_residues: vec![3, 4, 5, 6],
        ..base.clone()
    };
    let err_lig = compute_binding_energy_single_frame(&top, &coords, &empty_ligand)
        .expect_err("ligand with only water/ions should fail");
    assert!(
        err_lig.to_string().to_lowercase().contains("ligand"),
        "expected error mentioning ligand, got: {err_lig}"
    );

    // Initially empty selection should also error clearly.
    let empty_input = BindingConfig {
        receptor_residues: vec![],
        ..base
    };
    let err_empty = compute_binding_energy_single_frame(&top, &coords, &empty_input)
        .expect_err("empty receptor_residues should fail");
    assert!(
        err_empty.to_string().to_lowercase().contains("receptor"),
        "expected error mentioning receptor, got: {err_empty}"
    );
}

#[test]
fn decomposition_strips_water_and_mobile_ions_preserving_original_residue_indices() {
    let (top, coords) = solvated_complex_fixture();
    let gb = GbParams::default();
    let sa = SaParams::default();

    // Put water/mobile ions before and after solute indices in the input slices
    // and cover all residues in `top`.
    let expected = decompose_binding_energy(&top, &coords, &[0, 1], &[2], &gb, &sa).unwrap();
    let got = decompose_binding_energy(&top, &coords, &[3, 0, 5, 1], &[4, 2, 6], &gb, &sa).unwrap();

    assert_eq!(got.receptor_residues.len(), 2);
    assert_eq!(got.ligand_residues.len(), 1);

    assert_eq!(got.receptor_residues[0].residue_index, 0);
    assert_eq!(got.receptor_residues[0].residue_label, "ALA");
    assert_eq!(got.receptor_residues[1].residue_index, 1);
    assert_eq!(got.receptor_residues[1].residue_label, "ZN");
    assert_eq!(got.ligand_residues[0].residue_index, 2);
    assert_eq!(got.ligand_residues[0].residue_label, "LIG");

    for (g, e) in got
        .receptor_residues
        .iter()
        .chain(&got.ligand_residues)
        .zip(
            expected
                .receptor_residues
                .iter()
                .chain(&expected.ligand_residues),
        )
    {
        assert!((g.vdw - e.vdw).abs() < 1e-10);
        assert!((g.elec - e.elec).abs() < 1e-10);
        assert!((g.polar - e.polar).abs() < 1e-10);
        assert!((g.sa - e.sa).abs() < 1e-10);
    }

    // Also verify non-identity remapping when residue 1 (ZN) is omitted so
    // LIG is original residue 2 but remapped residue 1 in the complex sub-topology.
    let expected_no_zn = decompose_binding_energy(&top, &coords, &[0], &[2], &gb, &sa).unwrap();
    let got_no_zn =
        decompose_binding_energy(&top, &coords, &[3, 0, 5], &[4, 2, 6], &gb, &sa).unwrap();
    assert_eq!(got_no_zn.ligand_residues.len(), 1);
    assert_eq!(got_no_zn.ligand_residues[0].residue_index, 2);
    assert_eq!(got_no_zn.ligand_residues[0].residue_label, "LIG");
    assert!(
        (got_no_zn.ligand_residues[0].total() - expected_no_zn.ligand_residues[0].total()).abs()
            < 1e-10
    );

    // Empty ligand after stripping water/ions must return a clear error.
    let err = decompose_binding_energy(&top, &coords, &[0, 1, 2], &[3, 4, 5, 6], &gb, &sa)
        .expect_err("decomposition with solvent-only ligand should fail");
    assert!(
        err.to_string().to_lowercase().contains("ligand"),
        "expected error mentioning ligand, got: {err}"
    );
}

#[test]
fn last_frame_coords_from_trajectory_works_directly_in_decomposition() {
    let (top, coords) = solvated_complex_fixture();
    let mdcrd_path = std::env::temp_dir().join(format!(
        "rst_mmpbsa_last_frame_decomp_{}.mdcrd",
        std::process::id()
    ));
    write_mdcrd(&mdcrd_path, &coords);

    // Omit residue 1 (ZN, atom 2) and strip residues 3..=6 so complex_atom_indices
    // is [0, 1, 3, 4] (non-contiguous!) while last_frame_coords has length 4.
    let cfg = BindingConfig {
        receptor_residues: vec![3, 0, 5],
        ligand_residues: vec![4, 2, 6],
        solvation_method: SolvationMethod::GB(GbParams::default()),
        sa_params: SaParams::default(),
        trajectory_format: TrajectoryFormat::Mdcrd { has_box: false },
        stride: 1,
        start_frame: 0,
        end_frame: usize::MAX,
        ..BindingConfig::default()
    };
    let traj = compute_binding_energy(&top, &mdcrd_path, &cfg).unwrap();
    let _ = std::fs::remove_file(&mdcrd_path);
    assert_eq!(traj.last_frame_coords.len(), 4);

    let from_full = decompose_binding_energy(
        &top,
        &coords,
        &cfg.receptor_residues,
        &cfg.ligand_residues,
        &GbParams::default(),
        &SaParams::default(),
    )
    .unwrap();
    let from_last_frame = decompose_binding_energy(
        &top,
        &traj.last_frame_coords,
        &cfg.receptor_residues,
        &cfg.ligand_residues,
        &GbParams::default(),
        &SaParams::default(),
    )
    .unwrap();

    assert_eq!(from_last_frame.ligand_residues[0].residue_index, 2);
    assert!(
        (from_last_frame.ligand_residues[0].total() - from_full.ligand_residues[0].total()).abs()
            < 1e-10
    );

    // Mismatched coordinate counts must return Err rather than panicking.
    let bad_err = decompose_binding_energy(
        &top,
        &coords[..2],
        &cfg.receptor_residues,
        &cfg.ligand_residues,
        &GbParams::default(),
        &SaParams::default(),
    )
    .expect_err("wrong coordinate count must return Err");
    assert!(bad_err.to_string().contains("coordinate"), "got: {bad_err}");
}
