//! Integration tests for embedded force field loaders (`DNA.OL15`, `DNA.OL21`,
//! `RNA.OL3`, `RNA.Shaw`, `TIP3P` + `ionsjc_tip3p`, `ff14SB`, `phosaa19SB`)
//! and active water model tracking on `SystemBuilder`.

use rst_tleap::system::{Atom, System};
use rst_tleap::{IonCount, SystemBuilder, WaterModel};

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

#[test]
fn water_model_tracking_selects_matching_box_and_aliases() {
    let mut builder = SystemBuilder::new();
    assert_eq!(builder.water_model(), None);

    // Load OPC -> 4-point WAT/HOH and OPCBOX
    builder.load_protein_ff19sb().unwrap();
    builder.load_water_opc().unwrap();
    assert_eq!(builder.water_model(), Some(WaterModel::Opc));
    assert_eq!(builder.residue_lib().get("WAT").unwrap().atoms.len(), 4);
    assert_eq!(builder.residue_lib().get("HOH").unwrap().atoms.len(), 4);

    let mut sys_opc = single_solute_atom();
    builder.solvate_box(&mut sys_opc, 6.0, 1.0).unwrap();
    let opc_waters: Vec<_> = sys_opc.residues.iter().filter(|r| r.is_water()).collect();
    assert!(!opc_waters.is_empty());
    assert!(opc_waters.iter().all(|r| r.atom_range.len() == 4));

    // Switch to TIP3P -> 3-point WAT/HOH and TIP3PBOX
    builder.load_water_tip3p().unwrap();
    assert_eq!(builder.water_model(), Some(WaterModel::Tip3p));
    assert_eq!(builder.residue_lib().get("WAT").unwrap().atoms.len(), 3);
    assert_eq!(builder.residue_lib().get("HOH").unwrap().atoms.len(), 3);

    let mut sys_tip3p = single_solute_atom();
    builder.solvate_box(&mut sys_tip3p, 6.0, 1.0).unwrap();
    let tip3p_waters: Vec<_> = sys_tip3p.residues.iter().filter(|r| r.is_water()).collect();
    assert!(!tip3p_waters.is_empty());
    assert!(tip3p_waters.iter().all(|r| r.atom_range.len() == 3));

    // Add Na+ ion and parameterize under TIP3P + ionsjc_tip3p
    builder
        .add_ions(&mut sys_tip3p, "Na+", IonCount::from_count(1).unwrap())
        .unwrap();
    let top = builder.parameterize(&sys_tip3p, "tip3p_test").unwrap();
    assert_eq!(top.n_atoms(), sys_tip3p.n_atoms());
}

#[test]
fn embedded_ff14sb_and_phosaa19sb_load_expected_templates_and_params() {
    let mut b14 = SystemBuilder::new();
    b14.load_protein_ff14sb().unwrap();
    assert!(b14.residue_lib().get("ALA").is_some());
    assert!(b14.residue_lib().get("NALA").is_some());
    assert!(b14.residue_lib().get("CALA").is_some());
    assert!(b14.params().cmap("ALA").is_none()); // ff14SB has no CMAP

    let mut b19 = SystemBuilder::new();
    b19.load_protein_ff19sb().unwrap();
    b19.load_phosaa19sb().unwrap();
    for res in ["SEP", "TPO", "PTR", "S1P", "T1P", "Y1P"] {
        assert!(
            b19.residue_lib().get(res).is_some(),
            "missing phosaa19SB template {res}"
        );
    }
    assert!(b19.params().lj("OP").is_some());
    assert!(b19.params().lj("OQ").is_some());
}

#[test]
fn embedded_nucleic_force_fields_load_expected_templates_and_params() {
    let mut ol15 = SystemBuilder::new();
    ol15.load_dna_ol15().unwrap();
    for res in ["DA", "DC", "DG", "DT", "DA5", "DT3"] {
        assert!(ol15.residue_lib().get(res).is_some(), "OL15 missing {res}");
    }
    assert!(ol15.params().atom_type("C7").is_some());

    let mut ol21 = SystemBuilder::new();
    ol21.load_dna_ol21().unwrap();
    for res in ["DA", "DC", "DG", "DT", "DA5", "DT3"] {
        assert!(ol21.residue_lib().get(res).is_some(), "OL21 missing {res}");
    }

    let mut ol3 = SystemBuilder::new();
    ol3.load_rna_ol3().unwrap();
    for res in ["A", "C", "G", "U", "A5", "U3"] {
        assert!(ol3.residue_lib().get(res).is_some(), "OL3 missing {res}");
    }

    let mut shaw = SystemBuilder::new();
    shaw.load_rna_shaw().unwrap();
    for res in ["A", "C", "G", "U", "A5", "U3"] {
        assert!(shaw.residue_lib().get(res).is_some(), "Shaw missing {res}");
    }
    assert!(shaw.params().lj("NR").is_some());
    assert!(shaw.params().lj("OQ").is_some());
    assert!(shaw.params().lj("OR").is_some());
}

#[test]
fn register_residue_template_enables_in_memory_polymer_assembly() {
    use rst_core::forcefield::residue_lib::{
        ResidueTemplate, TemplateAtom, TemplateBond, TemplateResidue,
    };

    // Clone ALA template as a custom modified residue name "MAL" to verify
    // in-memory registration and polymer head/tail bond wiring without disk I/O.
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();

    let ala = builder.residue_lib().get("ALA").unwrap().clone();
    let custom = ResidueTemplate {
        name: "MAL".into(),
        atoms: ala
            .atoms
            .into_iter()
            .map(|a| TemplateAtom { ..a })
            .collect(),
        bonds: ala
            .bonds
            .into_iter()
            .map(|b| TemplateBond { ..b })
            .collect(),
        positions: ala.positions,
        head_atom: ala.head_atom,
        tail_atom: ala.tail_atom,
        residues: vec![TemplateResidue {
            name: "MAL".into(),
            res_type: 'p',
            start_atom: 0,
            atom_count: 10,
        }],
        box_dimensions: None,
        box_angle: None,
    };

    builder.register_residue_template(custom);
    assert!(builder.residue_lib().get("MAL").is_some());

    // Build a minimal PDB with ACE - MAL - NME and verify inter-residue bonds form.
    let pdb = "\
ATOM      1  CH3 ACE A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  C   ACE A   1       1.500   0.000   0.000  1.00  0.00           C
ATOM      3  O   ACE A   1       2.100   1.050   0.000  1.00  0.00           O
ATOM      4  H1  ACE A   1      -0.360   0.510   0.890  1.00  0.00           H
ATOM      5  H2  ACE A   1      -0.360   0.510  -0.890  1.00  0.00           H
ATOM      6  H3  ACE A   1      -0.360  -1.020   0.000  1.00  0.00           H
ATOM      7  N   MAL A   2       2.100  -1.180   0.000  1.00  0.00           N
ATOM      8  H   MAL A   2       1.600  -2.050   0.000  1.00  0.00           H
ATOM      9  CA  MAL A   2       3.550  -1.250   0.000  1.00  0.00           C
ATOM     10  HA  MAL A   2       3.900  -0.750   0.900  1.00  0.00           H
ATOM     11  CB  MAL A   2       4.050  -2.690   0.000  1.00  0.00           C
ATOM     12  HB1 MAL A   2       3.680  -3.200   0.890  1.00  0.00           H
ATOM     13  HB2 MAL A   2       5.140  -2.700   0.000  1.00  0.00           H
ATOM     14  HB3 MAL A   2       3.680  -3.200  -0.890  1.00  0.00           H
ATOM     15  C   MAL A   2       4.150  -0.500  -1.180  1.00  0.00           C
ATOM     16  O   MAL A   2       3.500  -0.250  -2.200  1.00  0.00           O
ATOM     17  N   NME A   3       5.420  -0.150  -1.050  1.00  0.00           N
ATOM     18  H   NME A   3       5.920  -0.400  -0.210  1.00  0.00           H
ATOM     19  C   NME A   3       6.100   0.580  -2.100  1.00  0.00           C
ATOM     20  H1  NME A   3       5.500   1.450  -2.360  1.00  0.00           H
ATOM     21  H2  NME A   3       7.080   0.900  -1.750  1.00  0.00           H
ATOM     22  H3  NME A   3       6.220  -0.050  -2.980  1.00  0.00           H
END
";
    let pdb_path = std::env::temp_dir().join("rst_test_register_residue_template.pdb");
    std::fs::write(&pdb_path, pdb).unwrap();
    let sys = builder.load_pdb(&pdb_path).unwrap();
    let _ = std::fs::remove_file(&pdb_path);
    assert_eq!(sys.n_residues(), 3);
    assert_eq!(sys.n_atoms(), 22);
    // Single connected molecule (ACE-MAL-NME linked via head/tail)
    assert_eq!(sys.find_molecules().len(), 1);
    let top = builder.parameterize(&sys, "custom_res").unwrap();
    assert_eq!(top.n_atoms(), 22);
}
