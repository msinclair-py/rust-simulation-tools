//! Integration tests for template-driven solvation (`solvate_box`) and
//! stateful ion / salt placement (`add_ions`, `add_salt`, `IonCount`).

use rst_core::forcefield::residue_lib::{
    ResidueTemplate, TemplateAtom, TemplateBond, TemplateResidue,
};
use rst_tleap::ions::{add_ions, add_salt, IonConfig, IonCount};
use rst_tleap::solvate::{solvate_box, SolvateConfig};
use rst_tleap::system::{Atom, System};
use rst_tleap::SystemBuilder;

fn single_solute_atom() -> System {
    let mut sys = System::new();
    sys.add_residue(
        "SOL",
        'A',
        1,
        vec![Atom {
            name: "C1".into(),
            atom_type: "CT".into(),
            element: "C".into(),
            charge: 0.0,
            mass: 12.011,
            atomic_number: 6,
            position: [0.0, 0.0, 0.0],
            residue_idx: 0,
        }],
        vec![],
    );
    sys
}

fn synthetic_tip3p_box_template() -> ResidueTemplate {
    // 2 water molecules (3 atoms each) in a 10x10x10 A box.
    let atoms = vec![
        TemplateAtom {
            name: "OW1".into(),
            atom_type: "OW".into(),
            charge: -0.834,
            element_number: 8,
            residue_index: 1,
        },
        TemplateAtom {
            name: "HW1".into(),
            atom_type: "HW".into(),
            charge: 0.417,
            element_number: 1,
            residue_index: 1,
        },
        TemplateAtom {
            name: "HW2".into(),
            atom_type: "HW".into(),
            charge: 0.417,
            element_number: 1,
            residue_index: 1,
        },
        TemplateAtom {
            name: "OW1".into(),
            atom_type: "OW".into(),
            charge: -0.834,
            element_number: 8,
            residue_index: 2,
        },
        TemplateAtom {
            name: "HW1".into(),
            atom_type: "HW".into(),
            charge: 0.417,
            element_number: 1,
            residue_index: 2,
        },
        TemplateAtom {
            name: "HW2".into(),
            atom_type: "HW".into(),
            charge: 0.417,
            element_number: 1,
            residue_index: 2,
        },
    ];
    let positions = vec![
        [2.5, 2.5, 2.5],
        [3.4, 2.5, 2.5],
        [2.2, 3.4, 2.5],
        [7.5, 7.5, 7.5],
        [8.4, 7.5, 7.5],
        [7.2, 8.4, 7.5],
    ];
    let bonds = vec![
        TemplateBond { atom1: 0, atom2: 1 },
        TemplateBond { atom1: 0, atom2: 2 },
        TemplateBond { atom1: 1, atom2: 2 },
        TemplateBond { atom1: 3, atom2: 4 },
        TemplateBond { atom1: 3, atom2: 5 },
        TemplateBond { atom1: 4, atom2: 5 },
    ];
    let residues = vec![
        TemplateResidue {
            name: "WAT".into(),
            res_type: 'w',
            start_atom: 0,
            atom_count: 3,
        },
        TemplateResidue {
            name: "WAT".into(),
            res_type: 'w',
            start_atom: 3,
            atom_count: 3,
        },
    ];
    ResidueTemplate {
        name: "TIP3PBOX".into(),
        atoms,
        bonds,
        positions,
        head_atom: None,
        tail_atom: None,
        residues,
        box_dimensions: Some([10.0, 10.0, 10.0]),
        box_angle: Some(std::f64::consts::FRAC_PI_2),
    }
}

#[test]
fn solvate_box_derives_water_properties_from_three_point_template() {
    let mut sys = single_solute_atom();
    let template = synthetic_tip3p_box_template();
    let config = SolvateConfig {
        buffer: 6.0,
        closeness: 1.0,
    };
    let radii = |t: &str| match t {
        "CT" => Some(1.908),
        "OW" => Some(1.7683),
        "HW" => Some(0.0),
        _ => None,
    };

    solvate_box(&mut sys, &template, &config, &radii).expect("solvate 3-point template");

    let water_residues: Vec<_> = sys.residues.iter().filter(|r| r.is_water()).collect();
    assert!(!water_residues.is_empty(), "expected waters to be placed");

    for res in &water_residues {
        let wat_atoms = &sys.atoms[res.atom_range.clone()];
        assert_eq!(wat_atoms.len(), 3, "3-point water should have 3 atoms");
        assert_eq!(wat_atoms[0].name, "OW1");
        assert_eq!(wat_atoms[1].name, "HW1");
        assert_eq!(wat_atoms[2].name, "HW2");
        assert_eq!(wat_atoms[0].atom_type, "OW");
        assert_eq!(wat_atoms[1].atom_type, "HW");
        assert!((wat_atoms[0].charge - (-0.834)).abs() < 1e-9);
        assert!((wat_atoms[1].charge - 0.417).abs() < 1e-9);
        assert!((wat_atoms[2].charge - 0.417).abs() < 1e-9);
        assert_eq!(wat_atoms[0].atomic_number, 8);
        assert_eq!(wat_atoms[1].atomic_number, 1);
        assert!((wat_atoms[0].mass - 15.999).abs() < 0.01);
        assert!((wat_atoms[1].mass - 1.008).abs() < 0.01);
    }

    // Each 3-point water has 3 bonds (O-H1, O-H2, H1-H2).
    assert_eq!(sys.bonds.len(), water_residues.len() * 3);
}

#[test]
fn solvate_box_with_opc_template_preserves_four_point_properties() {
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    builder.load_water_opc().unwrap();

    let mut sys = single_solute_atom();
    builder.solvate_box(&mut sys, 6.0, 1.0).unwrap();

    let water_residues: Vec<_> = sys.residues.iter().filter(|r| r.is_water()).collect();
    assert!(!water_residues.is_empty());

    let first_wat = &sys.atoms[water_residues[0].atom_range.clone()];
    assert_eq!(first_wat.len(), 4);
    assert_eq!(
        first_wat
            .iter()
            .map(|a| a.name.as_str())
            .collect::<Vec<_>>(),
        vec!["O", "H1", "H2", "EPW"]
    );
    assert_eq!(
        first_wat
            .iter()
            .map(|a| a.atom_type.as_str())
            .collect::<Vec<_>>(),
        vec!["OW", "HW", "HW", "EP"]
    );
    assert_eq!(first_wat[3].atomic_number, 0);
    assert_eq!(first_wat[3].mass, 0.0);
    assert!((first_wat[3].charge - (-1.358_284)).abs() < 1e-6);
    assert_eq!(sys.bonds.len(), water_residues.len() * 4);
}

#[test]
fn ion_count_parsing_and_validation() {
    assert!(matches!(
        IonCount::parse_str("neutralize"),
        Ok(IonCount::Neutralize)
    ));
    assert!(matches!(
        IonCount::parse_str("NEUTRALIZE"),
        Ok(IonCount::Neutralize)
    ));
    assert!(IonCount::parse_str("5").is_err());
    assert!(IonCount::parse_str("unknown").is_err());

    assert!(matches!(IonCount::from_count(0), Ok(IonCount::Count(0))));
    assert!(matches!(IonCount::from_count(7), Ok(IonCount::Count(7))));
    assert!(IonCount::from_count(-1).is_err());

    assert!(matches!(
        IonCount::from_concentration(0.15),
        Ok(IonCount::Concentration(c)) if (c - 0.15).abs() < 1e-12
    ));
    assert!(IonCount::from_concentration(0.0).is_err());
    assert!(IonCount::from_concentration(-0.15).is_err());
    assert!(IonCount::from_concentration(f64::NAN).is_err());
    assert!(IonCount::from_concentration(f64::INFINITY).is_err());
}

fn water_grid_system(n_waters: usize, solute_charge: f64) -> System {
    let mut sys = System::new();
    sys.add_residue(
        "SOL",
        'A',
        1,
        vec![Atom {
            name: "C1".into(),
            atom_type: "CT".into(),
            element: "C".into(),
            charge: solute_charge,
            mass: 12.011,
            atomic_number: 6,
            position: [-100.0, -100.0, -100.0],
            residue_idx: 0,
        }],
        vec![],
    );
    // Place waters on a 6 A cubic lattice so plenty of non-clashing sites exist.
    let side = (n_waters as f64).cbrt().ceil() as usize;
    for i in 0..n_waters {
        let ix = i % side;
        let iy = (i / side) % side;
        let iz = i / (side * side);
        let pos = [ix as f64 * 6.0, iy as f64 * 6.0, iz as f64 * 6.0];
        sys.add_residue(
            "WAT",
            'W',
            (i + 2) as i32,
            vec![Atom {
                name: "O".into(),
                atom_type: "OW".into(),
                element: "O".into(),
                charge: 0.0,
                mass: 15.999,
                atomic_number: 8,
                position: pos,
                residue_idx: 0,
            }],
            vec![],
        );
    }
    sys
}

#[test]
fn add_ions_seeds_clash_checks_with_existing_ions() {
    let mut builder = SystemBuilder::new();
    builder.load_water_opc().unwrap();

    let mut sys = System::new();
    // Pre-existing Na+ at [1, 0, 0].
    sys.add_residue(
        "Na+",
        ' ',
        1,
        vec![Atom {
            name: "Na+".into(),
            atom_type: "Na+".into(),
            element: "Na".into(),
            charge: 1.0,
            mass: 22.990,
            atomic_number: 11,
            position: [1.0, 0.0, 0.0],
            residue_idx: 0,
        }],
        vec![],
    );
    // Water 1 at [0, 0, 0] (too close: 1.0 A < 4.0 A).
    sys.add_residue(
        "WAT",
        'W',
        2,
        vec![Atom {
            name: "O".into(),
            atom_type: "OW".into(),
            element: "O".into(),
            charge: 0.0,
            mass: 15.999,
            atomic_number: 8,
            position: [0.0, 0.0, 0.0],
            residue_idx: 0,
        }],
        vec![],
    );
    // Water 2 at [10, 0, 0] (valid: 9.0 A >= 4.0 A).
    sys.add_residue(
        "WAT",
        'W',
        3,
        vec![Atom {
            name: "O".into(),
            atom_type: "OW".into(),
            element: "O".into(),
            charge: 0.0,
            mass: 15.999,
            atomic_number: 8,
            position: [10.0, 0.0, 0.0],
            residue_idx: 0,
        }],
        vec![],
    );

    let config = IonConfig {
        min_ion_distance: 4.0,
    };
    let placed = add_ions(
        &mut sys,
        builder.residue_lib(),
        "Cl-",
        IonCount::Count(1),
        &config,
        Some(42),
    )
    .expect("place Cl- at non-clashing water");
    assert_eq!(placed, 1);

    let cl = sys
        .atoms
        .iter()
        .find(|a| a.name == "Cl-")
        .expect("Cl- atom present");
    assert_eq!(cl.position, [10.0, 0.0, 0.0]);

    // Attempting to place another Cl- on the remaining water at [0, 0, 0] must fail
    // because it clashes with the pre-existing Na+ at [1, 0, 0].
    let err = add_ions(
        &mut sys,
        builder.residue_lib(),
        "Cl-",
        IonCount::Count(1),
        &config,
        Some(42),
    );
    assert!(err.is_err(), "expected clash with pre-existing Na+ ion");
}

#[test]
fn add_salt_preserves_electroneutrality_and_enforces_min_distance() {
    let mut builder = SystemBuilder::new();
    builder.load_water_opc().unwrap();

    // 107 waters + solute charge -2 -> 2 Na+ neutralize -> 105 waters remain.
    // At 2.0 M: round(2.0 * 105 / (55.5 + 4.0)) = round(3.529) = 4 pairs.
    // Recomputing after placing 4 cations would see 101 waters -> round(3.395) = 3 (broken).
    let mut sys = water_grid_system(107, -2.0);
    let config = IonConfig {
        min_ion_distance: 4.0,
    };
    let (n_cat, n_an) = add_salt(
        &mut sys,
        builder.residue_lib(),
        "Na+",
        "Cl-",
        2.0,
        &config,
        Some(123),
    )
    .expect("add_salt succeeds");

    assert_eq!(n_cat, 6, "2 neutralizing + 4 excess Na+");
    assert_eq!(n_an, 4, "4 excess Cl-");
    assert!(
        sys.total_charge().abs() < 1e-6,
        "system must remain electroneutral, got charge {}",
        sys.total_charge()
    );

    // Every pair of placed ions must respect min_ion_distance.
    let ion_positions: Vec<[f64; 3]> = sys
        .residues
        .iter()
        .filter(|r| rst_core::residues::is_ion_residue(&r.name))
        .flat_map(|r| sys.atoms[r.atom_range.clone()].iter().map(|a| a.position))
        .collect();
    assert_eq!(ion_positions.len(), 10);
    for i in 0..ion_positions.len() {
        for j in (i + 1)..ion_positions.len() {
            let dx = ion_positions[i][0] - ion_positions[j][0];
            let dy = ion_positions[i][1] - ion_positions[j][1];
            let dz = ion_positions[i][2] - ion_positions[j][2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            assert!(
                d >= 4.0 - 1e-9,
                "ions {i} and {j} are too close: {d:.3} A < 4.0 A"
            );
        }
    }
}
