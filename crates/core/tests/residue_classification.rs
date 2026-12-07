use rst_core::residues::{
    is_ion_residue, is_mobile_ion_residue, is_nucleic_acid_residue, is_protein_residue,
    is_terminal_cap_residue, is_water_residue,
};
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

#[test]
fn protein_and_cap_classification_and_selection_delegate_to_core_residues() {
    for protein in [
        "ALA", "GLY", "HIS", "HID", "HIE", "HIP", "CYX", "CYM", "ASH", "GLH", "LYN", "HYP", "NALA",
        "NHYP", "CALA", "CHYP", " ala ", "hie",
    ] {
        assert!(
            is_protein_residue(protein),
            "{protein} should be classified as a protein residue"
        );
        assert!(
            !is_terminal_cap_residue(protein),
            "{protein} should not be classified as a terminal cap"
        );
    }

    for cap in ["ACE", "NME", "NHE", " ace ", "nme"] {
        assert!(
            is_terminal_cap_residue(cap),
            "{cap} should be classified as a terminal cap"
        );
        assert!(
            !is_protein_residue(cap),
            "{cap} should be classified as a terminal cap rather than an amino acid"
        );
    }

    for non_protein in ["DA", "RA", "WAT", "Na+", "ZN", "LIG"] {
        assert!(!is_protein_residue(non_protein));
        assert!(!is_terminal_cap_residue(non_protein));
    }

    let top = topology_with_residues(&["ACE", "NALA", "HYP", "CALA", "NME", "DA", "WAT", "Na+"]);
    let selected = select(&top, "protein").unwrap();
    assert_eq!(selected, vec![0, 1, 2, 3, 4]);
}

#[test]
fn nucleic_acid_classification_covers_dna_rna_amber_and_terminal_variants() {
    for na in [
        "DA", "DC", "DG", "DT", "DA5", "DC5", "DG5", "DT5", "DA3", "DC3", "DG3", "DT3", "A", "C",
        "G", "U", "A5", "C5", "G5", "U5", "A3", "C3", "G3", "U3", "RA", "RC", "RG", "RU", "RA5",
        "RC5", "RG5", "RU5", "RA3", "RC3", "RG3", "RU3", " da ", "ru3",
    ] {
        assert!(
            is_nucleic_acid_residue(na),
            "{na} should be classified as a nucleic acid"
        );
    }

    for non_na in ["ALA", "ACE", "WAT", "Na+", "ZN", "Ra", "LIG"] {
        assert!(
            !is_nucleic_acid_residue(non_na),
            "{non_na} should not be classified as a nucleic acid"
        );
    }
}
