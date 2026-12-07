use std::collections::HashMap;
use std::io::Write;
use std::str::FromStr;

use rst_ipsae::{ChainType, ScoringParams, Structure};

fn make_test_pdb() -> String {
    // 2 chains, 4 residues each, positioned along x-axis
    // Chain A: residues at x=0,3,6,7  Chain B: residues at x=8,9,12,15
    // A[3] (x=7) to B[0] (x=8) = 1.0 Angstrom (strong contact)
    "\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00
ATOM      2  CA  ALA A   2       3.000   0.000   0.000  1.00  0.00
ATOM      3  CA  ALA A   3       6.000   0.000   0.000  1.00  0.00
ATOM      4  CA  ALA A   4       7.000   0.000   0.000  1.00  0.00
ATOM      5  CA  GLY B   1       8.000   0.000   0.000  1.00  0.00
ATOM      6  CA  GLY B   2       9.000   0.000   0.000  1.00  0.00
ATOM      7  CA  GLY B   3      12.000   0.000   0.000  1.00  0.00
ATOM      8  CA  GLY B   4      15.000   0.000   0.000  1.00  0.00
END
"
    .to_string()
}

fn make_test_data() -> (Vec<f64>, Vec<f64>) {
    let n = 8;
    let plddt = vec![90.0, 85.0, 80.0, 75.0, 70.0, 65.0, 60.0, 55.0];

    // PAE: mostly 20 (high error), with low values near the interface
    let mut pae = vec![20.0; n * n];
    // Set intra-chain to low PAE
    for i in 0..4 {
        for j in 0..4 {
            pae[i * n + j] = 2.0;
        }
    }
    for i in 4..8 {
        for j in 4..8 {
            pae[i * n + j] = 2.0;
        }
    }
    // Set interface PAE (near contact region)
    pae[3 * n + 4] = 4.0; // A[3] -> B[0]
    pae[4 * n + 3] = 4.5; // B[0] -> A[3]
    pae[3 * n + 5] = 8.0; // A[3] -> B[1]
    pae[5 * n + 3] = 8.5;
    pae[2 * n + 4] = 9.0; // A[2] -> B[0]
    pae[4 * n + 2] = 9.5;

    (plddt, pae)
}

#[test]
fn test_full_pipeline_from_file() {
    let pdb_content = make_test_pdb();
    let dir = std::env::temp_dir().join("ipsae_test");
    std::fs::create_dir_all(&dir).unwrap();
    let pdb_path = dir.join("test.pdb");
    {
        let mut f = std::fs::File::create(&pdb_path).unwrap();
        f.write_all(pdb_content.as_bytes()).unwrap();
    }

    let (plddt, pae) = make_test_data();
    let params = ScoringParams::default();

    let result = rst_ipsae::compute_ipsae(&pdb_path, &plddt, &pae, &params).unwrap();

    // 2 chains -> 2 directed pairs (A->B, B->A)
    assert_eq!(result.directed_pairs.len(), 2);
    // 1 undirected max pair
    assert_eq!(result.max_pairs.len(), 1);

    // Verify chain labels
    let chains: Vec<(&str, &str)> = result
        .directed_pairs
        .iter()
        .map(|p| (p.chain1.as_str(), p.chain2.as_str()))
        .collect();
    assert!(chains.contains(&("A", "B")));
    assert!(chains.contains(&("B", "A")));

    // All scores should be in valid ranges
    for pair in &result.directed_pairs {
        assert!(pair.pdockq >= 0.0 && pair.pdockq <= 1.0);
        assert!(pair.pdockq2 >= 0.0 && pair.pdockq2 <= 2.0);
        assert!(pair.lis >= 0.0 && pair.lis <= 1.0);
        assert!(pair.iptm >= 0.0 && pair.iptm <= 1.0);
        assert!(pair.ipsae >= 0.0 && pair.ipsae <= 1.0);
    }

    // Contacts exist (A[3]->B[0] = 1 Å, A[2]->B[0] = 2 Å, A[3]->B[1] = 2 Å)
    let ab = result
        .directed_pairs
        .iter()
        .find(|p| p.chain1 == "A" && p.chain2 == "B")
        .unwrap();
    assert!(ab.pdockq > 0.0, "pDockQ should be > 0 with contacts");
    assert!(ab.pdockq2 > 0.0, "pDockQ2 should be > 0");
    assert!(ab.lis > 0.0, "LIS should be > 0");
    assert!(ab.iptm > 0.0, "ipTM should be > 0");
    assert!(ab.ipsae > 0.0, "ipSAE should be > 0");

    // Clean up
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn test_from_structure_directly() {
    let structure = Structure {
        coords: vec![
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            [8.0, 0.0, 0.0],
            [9.0, 0.0, 0.0],
            [12.0, 0.0, 0.0],
            [15.0, 0.0, 0.0],
        ],
        chains: vec![
            "A".into(),
            "A".into(),
            "A".into(),
            "A".into(),
            "B".into(),
            "B".into(),
            "B".into(),
            "B".into(),
        ],
        chain_types: [
            ("A".into(), ChainType::Protein),
            ("B".into(), ChainType::Protein),
        ]
        .into_iter()
        .collect(),
    };

    let (plddt, pae) = make_test_data();
    let params = ScoringParams::default();

    let result =
        rst_ipsae::scoring::compute_ipsae_scores(&structure, &plddt, &pae, &params).unwrap();

    assert_eq!(result.directed_pairs.len(), 2);
    assert_eq!(result.max_pairs.len(), 1);
}

#[test]
fn test_three_chains() {
    let structure = Structure {
        coords: vec![
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
            [103.0, 0.0, 0.0],
            [200.0, 0.0, 0.0],
        ],
        chains: vec![
            "A".into(),
            "A".into(),
            "B".into(),
            "B".into(),
            "C".into(),
            "C".into(),
        ],
        chain_types: [
            ("A".into(), ChainType::Protein),
            ("B".into(), ChainType::Protein),
            ("C".into(), ChainType::Protein),
        ]
        .into_iter()
        .collect(),
    };

    let n = 6;
    let plddt = vec![90.0; n];
    let pae = vec![5.0; n * n];
    let params = ScoringParams::default();

    let result =
        rst_ipsae::scoring::compute_ipsae_scores(&structure, &plddt, &pae, &params).unwrap();

    // 3 chains -> 6 directed pairs (3P2), 3 max pairs
    assert_eq!(result.directed_pairs.len(), 6);
    assert_eq!(result.max_pairs.len(), 3);
}

#[test]
fn test_chain_type_from_str_case_insensitive_and_rejects_unknown() {
    assert_eq!(ChainType::from_str("protein").unwrap(), ChainType::Protein);
    assert_eq!(ChainType::from_str("PROTEIN").unwrap(), ChainType::Protein);
    assert_eq!(
        ChainType::from_str("  Protein ").unwrap(),
        ChainType::Protein
    );
    assert_eq!(
        ChainType::from_str("nucleic_acid").unwrap(),
        ChainType::NucleicAcid
    );
    assert_eq!(
        ChainType::from_str("Nucleic_Acid").unwrap(),
        ChainType::NucleicAcid
    );
    assert_eq!(
        ChainType::from_str("NUCLEIC_ACID").unwrap(),
        ChainType::NucleicAcid
    );

    for bad in ["", "dna", "rna", "ligand", "prot"] {
        assert!(
            ChainType::from_str(bad).is_err(),
            "'{bad}' should fail to parse as ChainType"
        );
    }
}

#[test]
fn test_compute_ipsae_from_arrays_validates_lengths_and_chain_types() {
    let coords = vec![
        [0.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [6.0, 0.0, 0.0],
        [9.0, 0.0, 0.0],
    ];
    let chains: Vec<String> = vec!["A".into(), "A".into(), "B".into(), "B".into()];
    let chain_types: HashMap<String, String> = [
        ("A".into(), "Protein".into()),
        ("B".into(), "NUCLEIC_ACID".into()),
    ]
    .into();
    let plddt = vec![90.0, 85.0, 80.0, 75.0];
    let pae = vec![4.0; 16];
    let params = ScoringParams::default();

    // Valid call succeeds and uses NucleicAcid d0=2.0 (giving higher ipTM than Protein d0~1.04)
    let na_res =
        rst_ipsae::compute_ipsae_from_arrays(&coords, &chains, &chain_types, &plddt, &pae, &params)
            .unwrap();
    let prot_types: HashMap<String, String> = [
        ("A".into(), "protein".into()),
        ("B".into(), "protein".into()),
    ]
    .into();
    let prot_res =
        rst_ipsae::compute_ipsae_from_arrays(&coords, &chains, &prot_types, &plddt, &pae, &params)
            .unwrap();
    assert!(
        na_res.max_pairs[0].iptm > prot_res.max_pairs[0].iptm,
        "nucleic_acid pair should use d0=2.0 floor and yield higher ipTM than protein pair"
    );

    // Mismatched chains length returns Err without panicking
    let err = rst_ipsae::compute_ipsae_from_arrays(
        &coords,
        &chains[..3],
        &chain_types,
        &plddt,
        &pae,
        &params,
    )
    .unwrap_err();
    assert!(
        err.to_lowercase().contains("chain"),
        "unexpected err: {err}"
    );

    // Mismatched pLDDT length returns Err
    assert!(rst_ipsae::compute_ipsae_from_arrays(
        &coords,
        &chains,
        &chain_types,
        &plddt[..3],
        &pae,
        &params,
    )
    .is_err());

    // Mismatched PAE length returns Err
    assert!(rst_ipsae::compute_ipsae_from_arrays(
        &coords,
        &chains,
        &chain_types,
        &plddt,
        &pae[..10],
        &params,
    )
    .is_err());

    // Unrecognized chain type returns Err instead of defaulting to Protein
    let bad_types: HashMap<String, String> =
        [("A".into(), "protein".into()), ("B".into(), "dna".into())].into();
    let err =
        rst_ipsae::compute_ipsae_from_arrays(&coords, &chains, &bad_types, &plddt, &pae, &params)
            .unwrap_err();
    assert!(err.contains("dna"), "unexpected err: {err}");
}

fn make_test_mmcif_with_quoted_c1_altloc_model2_and_assembly() -> String {
    // 2 chains:
    //   Chain A: protein (2 residues), altLoc B has higher occupancy (0.8) and is close to B (dist 2.0 Å),
    //            whereas altLoc A has lower occupancy (0.2) and is far away (x=100.0).
    //   Chain B: AMBER RNA with terminal names RA5 / RU3 and quoted 'C1'' atom names.
    //   Non-polymer HETATM calcium (CA) with label_seq_id = '.' should be skipped.
    //   Model 2 atoms should be skipped.
    //   Assembly 1 metadata should NOT duplicate chains (asymmetric unit only).
    "\
data_test
loop_
_pdbx_struct_assembly_gen.assembly_id
_pdbx_struct_assembly_gen.oper_expression
_pdbx_struct_assembly_gen.asym_id_list
1 1,2 A,B
loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.matrix[1][1]
_pdbx_struct_oper_list.matrix[1][2]
_pdbx_struct_oper_list.matrix[1][3]
_pdbx_struct_oper_list.vector[1]
_pdbx_struct_oper_list.matrix[2][1]
_pdbx_struct_oper_list.matrix[2][2]
_pdbx_struct_oper_list.matrix[2][3]
_pdbx_struct_oper_list.vector[2]
_pdbx_struct_oper_list.matrix[3][1]
_pdbx_struct_oper_list.matrix[3][2]
_pdbx_struct_oper_list.matrix[3][3]
_pdbx_struct_oper_list.vector[3]
1 1 0 0 0 0 1 0 0 0 0 1 0
2 1 0 0 50 0 1 0 0 0 0 1 0
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA A ALA A 1 ? 100.000 0.000 0.000 0.20 90.0 1 A 1
ATOM 2 C CA B ALA A 1 ?   0.000 0.000 0.000 0.80 90.0 1 A 1
ATOM 3 C CA . ALA A 2 ?   3.000 0.000 0.000 1.00 85.0 2 A 1
ATOM 4 C CB . ALA A 2 ?   3.500 1.000 0.000 1.00 85.0 2 A 1
ATOM 5 C 'C1'' . RA5 B 1 ? 2.000 0.000 0.000 1.00 80.0 1 B 1
ATOM 6 C 'C1'' . RU3 B 2 ? 5.000 0.000 0.000 1.00 75.0 2 B 1
HETATM 7 CA CA . CA C . ? 1.000 0.000 0.000 1.00 50.0 101 C 1
ATOM 8 C CA . ALA A 1 ?  50.000 0.000 0.000 1.00 90.0 1 A 2
"
    .to_string()
}

#[test]
fn test_compute_ipsae_mmcif_and_ent_extensions_quoted_c1_altloc_and_amber_rna() {
    let dir = std::env::temp_dir().join("ipsae_multiformat_test");
    std::fs::create_dir_all(&dir).unwrap();

    let cif_content = make_test_mmcif_with_quoted_c1_altloc_model2_and_assembly();
    let plddt = vec![90.0, 85.0, 80.0, 75.0];
    let pae = vec![4.0; 16];
    let params = ScoringParams::default();

    // Parse via .mmcif and .CIF (case-insensitive)
    let mmcif_path = dir.join("complex.MMCIF");
    std::fs::write(&mmcif_path, &cif_content).unwrap();
    let cif_path = dir.join("complex.cif");
    std::fs::write(&cif_path, &cif_content).unwrap();

    let res_mmcif = rst_ipsae::compute_ipsae(&mmcif_path, &plddt, &pae, &params).unwrap();
    let res_cif = rst_ipsae::compute_ipsae(&cif_path, &plddt, &pae, &params).unwrap();

    assert_eq!(res_mmcif.directed_pairs.len(), 2);
    assert_eq!(res_mmcif.max_pairs.len(), 1);
    assert!((res_mmcif.max_pairs[0].ipsae - res_cif.max_pairs[0].ipsae).abs() < 1e-12);
    // altLoc B (occ 0.8, x=0) is 2 Å from chain B (x=2), so contacts exist and pDockQ > 0
    assert!(
        res_mmcif.max_pairs[0].pdockq > 0.0,
        "high-occupancy altLoc B should produce contacts"
    );

    // Compare against array scoring with explicit protein vs nucleic_acid to confirm RA5/RU3 -> NucleicAcid
    let coords = vec![
        [0.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
    ];
    let chains: Vec<String> = vec!["A".into(), "A".into(), "B".into(), "B".into()];
    let na_types: HashMap<String, String> = [
        ("A".into(), "protein".into()),
        ("B".into(), "nucleic_acid".into()),
    ]
    .into();
    let expected =
        rst_ipsae::compute_ipsae_from_arrays(&coords, &chains, &na_types, &plddt, &pae, &params)
            .unwrap();
    assert!((res_mmcif.max_pairs[0].iptm - expected.max_pairs[0].iptm).abs() < 1e-12);
    assert!((res_mmcif.max_pairs[0].ipsae - expected.max_pairs[0].ipsae).abs() < 1e-12);

    // Also test .ENT (case-insensitive PDB extension) with altLoc, MODEL 2, HETATM CA ion, and DA5/DT3
    let pdb_content = "\
MODEL        1
ATOM      1  CA AALA A   1     100.000   0.000   0.000  0.20 90.00           C
ATOM      2  CA BALA A   1       0.000   0.000   0.000  0.80 90.00           C
ATOM      3  CA  ALA A   2       3.000   0.000   0.000  1.00 85.00           C
ATOM      4  C1' DA5 B   1       2.000   0.000   0.000  1.00 80.00           C
ATOM      5  C1' DT3 B   2       5.000   0.000   0.000  1.00 75.00           C
HETATM    6 CA    CA C 101       1.000   0.000   0.000  1.00 50.00          CA
ATOM      7 CA    CA C 102       1.500   0.000   0.000  1.00 50.00          CA
ENDMDL
MODEL        2
ATOM      8  CA  ALA A   1      50.000   0.000   0.000  1.00 90.00           C
ENDMDL
END
";
    let ent_path = dir.join("complex.ENT");
    std::fs::write(&ent_path, pdb_content).unwrap();
    let res_ent = rst_ipsae::compute_ipsae(&ent_path, &plddt, &pae, &params).unwrap();
    assert!((res_ent.max_pairs[0].iptm - expected.max_pairs[0].iptm).abs() < 1e-12);
    assert!((res_ent.max_pairs[0].pdockq - expected.max_pairs[0].pdockq).abs() < 1e-12);

    // Unsupported extension returns Err
    let bad_path = dir.join("complex.xyz");
    std::fs::write(&bad_path, "not a structure").unwrap();
    assert!(rst_ipsae::compute_ipsae(&bad_path, &plddt, &pae, &params).is_err());

    std::fs::remove_dir_all(&dir).ok();
}
