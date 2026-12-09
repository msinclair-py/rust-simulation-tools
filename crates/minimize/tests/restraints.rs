use rst_core::amber::inpcrd::{write_inpcrd, Inpcrd};
use rst_core::selection::{select_full, Selection, SubsetSelection};
use rst_core::topology::{Atom, Bond, BondType, LjTable, Topology, TopologyBuilder};
use rst_minimize::config::MinimizeConfig;
use rst_minimize::minimizer::minimize;
use rst_minimize::{minimize_file, MinimizeFileError};

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Solvated peptide-water mini-system:
/// - Residue 0 `ALA`: `N`(0), `CA`(1), `C`(2), `O`(3), `CB`(4)
/// - Residue 1 `WAT`: `O`(5), `H1`(6), `H2`(7)
///
/// Water oxygen (atom 5, named `"O"`, AMBER type `"OW"`) starts in a close LJ clash
/// with `ALA:O` (atom 3, named `"O"`, AMBER type `"O"`), and `ALA:CB` starts with a
/// stretched `CA-CB` bond.
fn solvated_ala_with_clashing_water() -> (Topology, Vec<[f64; 3]>) {
    let mut b = TopologyBuilder::new("solvated ala");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[
        (1.85, 0.12), // 0: heavy
        (0.60, 0.02), // 1: H
    ]));
    let peptide_bond = b.add_bond_type(BondType { k: 350.0, r0: 1.50 });
    let water_bond = b.add_bond_type(BondType { k: 550.0, r0: 0.96 });

    let add = |b: &mut TopologyBuilder, name: &str, amber_type: &str, lj_type: usize, mass: f64| {
        b.add_atom(Atom {
            name: name.into(),
            amber_type: amber_type.into(),
            lj_type,
            charge: 0.0,
            atomic_number: if lj_type == 0 { 6 } else { 1 },
            mass,
            radius: 1.5,
            screen: 0.72,
        });
    };

    b.add_residue("ALA");
    add(&mut b, "N", "N", 0, 14.01); // 0
    add(&mut b, "CA", "CX", 0, 12.01); // 1
    add(&mut b, "C", "C", 0, 12.01); // 2
    add(&mut b, "O", "O", 0, 16.00); // 3
    add(&mut b, "CB", "CT", 0, 12.01); // 4
    b.add_bond(Bond {
        i: 0,
        j: 1,
        ty: peptide_bond,
    });
    b.add_bond(Bond {
        i: 1,
        j: 2,
        ty: peptide_bond,
    });
    b.add_bond(Bond {
        i: 2,
        j: 3,
        ty: peptide_bond,
    });
    b.add_bond(Bond {
        i: 1,
        j: 4,
        ty: peptide_bond,
    });

    b.add_residue("WAT");
    add(&mut b, "O", "OW", 0, 16.00); // 5: water oxygen named "O"!
    add(&mut b, "H1", "HW", 1, 1.008); // 6
    add(&mut b, "H2", "HW", 1, 1.008); // 7
    b.add_bond(Bond {
        i: 5,
        j: 6,
        ty: water_bond,
    });
    b.add_bond(Bond {
        i: 5,
        j: 7,
        ty: water_bond,
    });

    let coords = vec![
        [0.0, 0.0, 0.0],  // 0 ALA:N
        [1.5, 0.0, 0.0],  // 1 ALA:CA
        [3.0, 0.0, 0.0],  // 2 ALA:C
        [4.5, 0.0, 0.0],  // 3 ALA:O
        [1.5, 2.3, 0.0],  // 4 ALA:CB (stretched CA-CB = 2.3 A vs r0 = 1.5 A)
        [6.6, 0.0, 0.0],  // 5 WAT:O (2.1 A from ALA:O vs Rmin = 3.7 A -> strong LJ repulsion!)
        [7.56, 0.0, 0.0], // 6 WAT:H1
        [6.6, 0.96, 0.0], // 7 WAT:H2
    ];

    (b.build().unwrap(), coords)
}

#[test]
fn backbone_restraint_on_solvated_protein_pins_backbone_and_leaves_water_oxygens_unrestrained() {
    let (top, initial) = solvated_ala_with_clashing_water();
    let positions = initial.clone();

    let cfg = MinimizeConfig {
        max_cycles: 150,
        sd_cycles: 50,
        restraints: Some(SubsetSelection::Expr("backbone".into())),
        restraint_weight: 500.0,
        ..MinimizeConfig::default()
    };

    let result = minimize(&top, &positions, None, &cfg).unwrap();
    assert!(result.final_energy.is_finite());

    // Protein backbone atoms (0..=3) remain pinned near their initial coordinates
    for bb_idx in 0..=3 {
        let moved = dist(result.positions[bb_idx], initial[bb_idx]);
        assert!(
            moved < 0.05,
            "protein backbone atom {bb_idx} moved too far ({moved:.4} A)"
        );
    }

    // Sidechain CB (atom 4) and explicit water oxygen (atom 5, named "O") move freely to relax
    let cb_moved = dist(result.positions[4], initial[4]);
    let wat_o_moved = dist(result.positions[5], initial[5]);
    assert!(
        cb_moved > 0.3,
        "unrestrained sidechain CB should relax, moved only {cb_moved:.4} A"
    );
    assert!(
        wat_o_moved > 0.5,
        "explicit water oxygen named 'O' must NOT be restrained by 'backbone', moved only {wat_o_moved:.4} A"
    );
}

#[test]
fn minimize_restraints_accept_all_subset_selection_forms_and_legacy_comma_indices() {
    let (top, initial) = solvated_ala_with_clashing_water();

    let run = |restraints: SubsetSelection| {
        let cfg = MinimizeConfig {
            max_cycles: 60,
            sd_cycles: 30,
            restraints: Some(restraints),
            restraint_weight: 25.0,
            ..MinimizeConfig::default()
        };
        let res = minimize(&top, &initial, None, &cfg).unwrap();
        let pos = res.positions.clone();
        (res, pos)
    };

    let (base_res, base_pos) = run(SubsetSelection::Expr("backbone".into()));
    assert!(base_res.energy_components.restraint > 0.0);

    let sel_obj = select_full(&top, "backbone").unwrap();
    for equivalent in [
        SubsetSelection::from(sel_obj),
        SubsetSelection::Atoms(vec![3, 1, 0, 2, 1]),
        SubsetSelection::Expr("0, 1, 2, 3".into()),
        SubsetSelection::Expr("within 0.1 of backbone".into()),
    ] {
        let (res, pos) = run(equivalent);
        assert!((res.final_energy - base_res.final_energy).abs() < 1e-10);
        assert!(
            (res.energy_components.restraint - base_res.energy_components.restraint).abs() < 1e-10
        );
        assert_eq!(pos, base_pos);
    }

    // Residue-level SubsetSelection matches `resname ALA`, restraining CB relative to backbone-only while letting WAT move
    let (res0_result, res0_pos) = run(SubsetSelection::Residues(vec![0]));
    let (ala_result, ala_pos) = run(SubsetSelection::Expr("resname ALA".into()));
    assert!((res0_result.final_energy - ala_result.final_energy).abs() < 1e-10);
    assert_eq!(res0_pos, ala_pos);
    assert!(dist(res0_pos[4], initial[4]) < dist(base_pos[4], initial[4]));
    assert!(dist(res0_pos[5], initial[5]) > 0.5);
}

#[test]
fn positive_restraint_weight_with_invalid_out_of_range_or_empty_selection_errors() {
    let (top, initial) = solvated_ala_with_clashing_water();
    let empty_sel = Selection::from_indices(&top, vec![]).unwrap();

    for bad in [
        SubsetSelection::Expr(":WAT".into()),
        SubsetSelection::Expr("".into()),
        SubsetSelection::Expr("0, 99".into()),
        SubsetSelection::Atoms(vec![99]),
        SubsetSelection::Residues(vec![99]),
        SubsetSelection::Expr("none".into()),
        SubsetSelection::Expr("resname NONEXISTENT".into()),
        SubsetSelection::Expr("index 99".into()),
        SubsetSelection::Atoms(vec![]),
        SubsetSelection::Residues(vec![]),
        SubsetSelection::from(empty_sel),
    ] {
        let cfg = MinimizeConfig {
            max_cycles: 5,
            restraints: Some(bad.clone()),
            restraint_weight: 10.0,
            ..MinimizeConfig::default()
        };
        assert!(
            minimize(&top, &initial, None, &cfg).is_err(),
            "expected error for restraint {bad:?}"
        );
    }

    // Verify minimize_file surfaces MinimizeFileError::Minimize on empty restraint selection
    let dir = tempfile::tempdir().unwrap();
    let inpcrd = dir.path().join("in.inpcrd");
    write_inpcrd(
        &Inpcrd {
            title: "test".to_string(),
            positions: initial.clone(),
            box_dimensions: None,
            box_angles: None,
        },
        &inpcrd,
    )
    .unwrap();
    let bad_file_cfg = MinimizeConfig {
        max_cycles: 5,
        restraints: Some(SubsetSelection::Expr("resname NONEXISTENT".into())),
        restraint_weight: 10.0,
        ..MinimizeConfig::default()
    };
    let file_err = minimize_file(&top, &inpcrd, &bad_file_cfg, None).unwrap_err();
    assert!(matches!(file_err, MinimizeFileError::Minimize(_)));
}

#[test]
fn cg_handles_extreme_steric_clash_forces_on_solvated_peptide() {
    use std::path::Path;

    use rst_core::amber::prmtop::parse_prmtop;
    use rst_core::pdb::parse_pdb;

    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../tleap/tests/fixtures/solvated_peptide");
    let top = parse_prmtop(dir.join("reference.prmtop")).expect("parse reference.prmtop");
    let pdb_text = std::fs::read_to_string(dir.join("solvated.pdb")).expect("read solvated.pdb");
    let pdb = parse_pdb(&pdb_text).expect("parse solvated.pdb");
    let coords: Vec<[f64; 3]> = pdb.atoms.iter().map(|a| a.position).collect();
    let cell = pdb.unit_cell.expect("solvated.pdb has CRYST1");
    let box_dims = [cell.a, cell.b, cell.c];

    let cfg = MinimizeConfig {
        max_cycles: 60,
        sd_cycles: 30,
        initial_step_size: 0.05,
        cutoff: 8.0,
        restraints: Some(SubsetSelection::Expr("backbone".into())),
        restraint_weight: 500.0,
        ..MinimizeConfig::default()
    };

    let res = minimize(&top, &coords, Some(box_dims), &cfg).expect("minimize solvated_peptide");
    assert!(res.final_energy.is_finite());

    let frozen_cfg = MinimizeConfig {
        restraints: Some(SubsetSelection::Expr(
            "backbone or (water and name O)".into(),
        )),
        ..cfg.clone()
    };
    let frozen_res =
        minimize(&top, &coords, Some(box_dims), &frozen_cfg).expect("minimize frozen water");

    let bb = select_full(&top, "backbone").unwrap();
    let wat_o = select_full(&top, "water and name O").unwrap();
    let max_bb_disp = bb
        .indices
        .iter()
        .map(|&i| dist(res.positions[i], coords[i]))
        .fold(0.0_f64, f64::max);
    let max_wat_o_disp = wat_o
        .indices
        .iter()
        .map(|&i| dist(res.positions[i], coords[i]))
        .fold(0.0_f64, f64::max);
    let mean_wat_o_disp: f64 = wat_o
        .indices
        .iter()
        .map(|&i| dist(res.positions[i], coords[i]))
        .sum::<f64>()
        / wat_o.indices.len() as f64;
    let mean_frozen_wat_o_disp: f64 = wat_o
        .indices
        .iter()
        .map(|&i| dist(frozen_res.positions[i], coords[i]))
        .sum::<f64>()
        / wat_o.indices.len() as f64;
    assert!(
        max_bb_disp < 0.05,
        "backbone moved too far: {max_bb_disp:.4} A"
    );
    assert!(
        max_wat_o_disp > 0.3,
        "water oxygens should relax freely: {max_wat_o_disp:.4} A"
    );
    assert!(
        mean_wat_o_disp > 2.0 * mean_frozen_wat_o_disp,
        "free water O mean disp ({mean_wat_o_disp:.4}) should exceed 2x frozen ({mean_frozen_wat_o_disp:.4})"
    );
    assert!(
        frozen_res.energy_components.restraint > 10.0 * res.energy_components.restraint,
        "frozen water restraint ({:.2}) should exceed 10x free ({:.2})",
        frozen_res.energy_components.restraint,
        res.energy_components.restraint
    );
}
