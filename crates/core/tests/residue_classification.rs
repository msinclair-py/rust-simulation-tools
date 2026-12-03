use rst_core::residues::{is_ion_residue, is_mobile_ion_residue, is_water_residue};
use rst_core::selection::select;
use rst_core::topology::{Atom, LjTable, TopologyBuilder};

fn topology_with_residues(labels: &[&str]) -> rst_core::topology::Topology {
    let mut b = TopologyBuilder::new("residue classification test");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.5, 0.1)]));
    for &label in labels {
        b.add_residue(label);
        b.add_atom(Atom {
            name: "X".into(),
            amber_type: "X".into(),
            lj_type: 0,
            charge: 0.0,
            atomic_number: 8,
            mass: 16.0,
            radius: 1.5,
            screen: 0.8,
        });
    }
    b.build().unwrap()
}

#[test]
fn water_classification_and_selection_cover_amber_water_models_including_opc() {
    for water in [
        "WAT", "HOH", "OPC", "OP3", "SPC", "TIP", "TIP3", "T3P", "TP3", "TIP4", "TP4", "T4E",
        "TIP5", "T5P", "TP5", "wat", " opc ",
    ] {
        assert!(
            is_water_residue(water),
            "{water} should be classified as water"
        );
    }
    for non_water in ["ALA", "Na+", "Cl-", "ZN", "PA", "CHL"] {
        assert!(
            !is_water_residue(non_water),
            "{non_water} should not be classified as water"
        );
    }

    let top = topology_with_residues(&["ALA", "OPC", "Na+", "WAT", "TP3"]);
    let selected = select(&top, "water").unwrap();
    assert_eq!(selected, vec![1, 3, 4]);
}

#[test]
fn mobile_ions_match_mmpbsa_default_strip_mask_while_preserving_structural_ions() {
    for mobile in [
        "Na+", "Cl-", "K+", "Li+", "Rb+", "Cs+", "F-", "Br-", "I-", "Mg+", "Mg2+", "NA", "CL", "K",
        "LI", "RB", "CS", "F", "BR", "IOD", "CIO", "IB", "MG", " cl- ",
    ] {
        assert!(
            is_mobile_ion_residue(mobile),
            "{mobile} should be classified as a mobile ion"
        );
        assert!(
            is_ion_residue(mobile),
            "{mobile} should also be classified as an ion"
        );
    }

    for structural in [
        "ZN", "Zn+", "Zn2+", "CA", "Ca+", "Ca2+", "AG", "Ag", "PB", "HG", "V2+", "Ra",
    ] {
        assert!(
            !is_mobile_ion_residue(structural),
            "{structural} should be preserved as a structural ion, not stripped as mobile"
        );
        assert!(
            is_ion_residue(structural),
            "{structural} should be classified as an ion for tleap"
        );
    }

    for solute_or_water in ["ALA", "WAT", "OPC", "PA", "PC", "PE", "PS", "RA", "DA"] {
        assert!(!is_mobile_ion_residue(solute_or_water));
        assert!(!is_ion_residue(solute_or_water));
    }
}
