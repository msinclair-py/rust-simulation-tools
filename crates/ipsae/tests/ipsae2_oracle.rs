//! Oracle-verified integration tests for ipSAE2 against `DunbrackLab/IPSAE2`.

use std::collections::HashMap;
use std::io::Write;

use flate2::write::GzEncoder;
use flate2::Compression;
use rst_ipsae::ipsae2::scoring::protein_d0;
use rst_ipsae::{
    compute_ipsae2, compute_ipsae2_from_arrays, Ipsae2ArrayOptions, Ipsae2Params, IpsaeSource,
    PaeCutoffApplied,
};
use tempfile::TempDir;
use zip::write::SimpleFileOptions;
use zip::ZipWriter;

const MODEL_PDB: &str = "\
ATOM      1 N    ALA A   1       0.000   0.000   0.000  1.00 90.00           N
ATOM      2 CA   ALA A   1       1.000   0.000   0.000  1.00 90.00           C
ATOM      3 C    ALA A   1       1.000   1.000   0.000  1.00 90.00           C
ATOM      4 N    ALA B   1      50.000   0.000   0.000  1.00 90.00           N
ATOM      5 CA   ALA B   1      51.000   0.000   0.000  1.00 90.00           C
ATOM      6 C    ALA B   1      51.000   1.000   0.000  1.00 90.00           C
HETATM    7 C1   ATP C   1       2.000   0.000   0.000  1.00 90.00           C
HETATM    8 C2   ATP C   1       2.000   1.000   0.000  1.00 90.00           C
HETATM    9 C3   ATP C   1       2.000   0.000   1.000  1.00 90.00           C
HETATM   10 MG    MG D   1       3.000   0.000   0.000  1.00 90.00          MG
END
";

const MODEL_CIF: &str = "\
data_model
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_formal_charge
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA . . . ? 0 0 0 1 90 ? 1 A 1
ATOM 2 C CA . ALA . . . ? 1 0 0 1 90 ? 1 A 1
ATOM 3 C C . ALA . . . ? 1 1 0 1 90 ? 1 A 1
ATOM 4 N N . ALA . . . ? 50 0 0 1 90 ? 1 B 1
ATOM 5 C CA . ALA . . . ? 51 0 0 1 90 ? 1 B 1
ATOM 6 C C . ALA . . . ? 51 1 0 1 90 ? 1 B 1
HETATM 7 C C1 . ATP . . . ? 2 0 0 1 90 ? 1 C 1
HETATM 8 C C2 . ATP . . . ? 2 1 0 1 90 ? 1 C 1
HETATM 9 C C3 . ATP . . . ? 2 0 1 1 90 ? 1 C 1
HETATM 10 MG MG . MG . . . ? 3 0 0 1 90 ? 1 D 1
";

const PAE_JSON: &str = r#"{"pae": [[25.0, 25.0, 1.0, 2.0, 3.0, 1.0], [25.0, 25.0, 25.0, 25.0, 25.0, 25.0], [2.0, 25.0, 25.0, 25.0, 25.0, 1.0], [2.0, 25.0, 25.0, 25.0, 25.0, 1.0], [2.0, 25.0, 25.0, 25.0, 25.0, 1.0], [25.0, 25.0, 25.0, 25.0, 25.0, 25.0]], "token_chain_ids": ["A", "B", "C", "C", "C", "D"]}"#;

const SUMMARY_JSON: &str = r#"{"chain_pair_iptm": [[0, 0.2, 0.8, 0.7], [0.2, 0, 0.1, 0.01], [0.8, 0.1, 0, 0.9], [0.7, 0.01, 0.9, 0]]}"#;

fn make_npy_f64(shape: &[usize], vals: &[f64]) -> Vec<u8> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        format!("({})", parts.join(", "))
    };
    let mut header = format!(
        "{{'descr': '<f8', 'fortran_order': False, 'shape': {}, }}",
        shape_str
    );
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::new();
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_npz(path: &std::path::Path, entries: &[(&str, Vec<u8>)]) {
    let file = std::fs::File::create(path).unwrap();
    let mut zip = ZipWriter::new(file);
    let opts = SimpleFileOptions::default();
    for (name, bytes) in entries {
        zip.start_file(format!("{}.npy", name), opts).unwrap();
        zip.write_all(bytes).unwrap();
    }
    zip.finish().unwrap();
}

#[test]
fn test_oracle_known_pdb_json_native_symmetric() {
    let dir = TempDir::new().unwrap();
    let pdb = dir.path().join("model.pdb");
    let pae = dir.path().join("pae.json");
    let summary = dir.path().join("summary.json");
    std::fs::write(&pdb, MODEL_PDB).unwrap();
    std::fs::write(&pae, PAE_JSON).unwrap();
    std::fs::write(&summary, SUMMARY_JSON).unwrap();

    let rows = compute_ipsae2(&pdb, &pae, Some(&summary), &Ipsae2Params::default()).unwrap();
    let pairs: Vec<(&str, &str)> = rows
        .iter()
        .map(|r| (r.chn1.as_str(), r.chn2.as_str()))
        .collect();
    assert_eq!(pairs, vec![("A", "C"), ("A", "D"), ("C", "D")]);

    let ac = &rows[0];
    assert_eq!(ac.type1, "prot");
    assert_eq!(ac.type2, "lig");
    assert_eq!(ac.mol1, "AA_1");
    assert_eq!(ac.mol2, "ATP");
    let expected_ac = (0.8 + 0.5 + (1.0 / (1.0 + 1.5_f64.powi(2)))) / 3.0;
    assert!((ac.ipsae.unwrap() - expected_ac).abs() < 1e-6);
    assert_eq!(ac.ipsae_source, IpsaeSource::Ipsae12);
    assert_eq!(ac.n0_12, Some(3));
    assert_eq!(ac.n_scored_contact12, Some(3));
    assert!((ac.ipae12.unwrap() - 2.0).abs() < 1e-6);
    assert!((ac.d0_12.unwrap() - 2.0).abs() < 1e-6);
    assert_eq!(ac.pae_cutoff12, PaeCutoffApplied::None);
    assert_eq!(ac.pae_cutoff21, PaeCutoffApplied::Value(10.0));
    assert!((ac.iptm.unwrap() - 0.8).abs() < 1e-6);
    assert!(ac.native_iptm12.is_none());
    assert!(ac.native_iptm21.is_none());
    assert!(ac.pdockq.is_none() && ac.pdockq2.is_none() && ac.lis.is_none());

    let ad = &rows[1];
    assert!((ad.ipsae.unwrap() - 0.8).abs() < 1e-6);
    assert!(ad.ipsae21.is_none());
    assert!(ad.n0_21.is_none());
    assert_eq!(ad.pae_cutoff21, PaeCutoffApplied::NotApplicable);
}

#[test]
fn test_oracle_no_confidence_and_all_pairs() {
    let dir = TempDir::new().unwrap();
    let pdb = dir.path().join("model.pdb");
    let pae = dir.path().join("pae.json");
    std::fs::write(&pdb, MODEL_PDB).unwrap();
    std::fs::write(&pae, PAE_JSON).unwrap();

    let rows = compute_ipsae2(&pdb, &pae, None, &Ipsae2Params::default()).unwrap();
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|r| r.iptm.is_none()));

    let params = Ipsae2Params {
        all_pairs: true,
        ..Default::default()
    };
    let all_rows = compute_ipsae2(&pdb, &pae, None, &params).unwrap();
    assert_eq!(all_rows.len(), 6);
}

#[test]
fn test_oracle_boltz_reverse_index_and_npz() {
    let dir = TempDir::new().unwrap();
    let pdb = dir.path().join("model.pdb");
    let pae_npz = dir.path().join("pae_model_0.npz");
    let conf = dir.path().join("confidence_model_0.json");
    std::fs::write(&pdb, MODEL_PDB).unwrap();

    let pae_vals: Vec<f64> = vec![
        25.0, 25.0, 1.0, 2.0, 3.0, 1.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 2.0, 25.0, 25.0, 25.0,
        25.0, 1.0, 2.0, 25.0, 25.0, 25.0, 25.0, 1.0, 2.0, 25.0, 25.0, 25.0, 25.0, 1.0, 25.0, 25.0,
        25.0, 25.0, 25.0, 25.0,
    ];
    write_npz(&pae_npz, &[("pae", make_npy_f64(&[6, 6], &pae_vals))]);
    std::fs::write(
        &conf,
        r#"{"pair_chains_iptm": {"0": {"2": 0.2}, "2": {"0": 0.9}}}"#,
    )
    .unwrap();

    let rows = compute_ipsae2(&pdb, &pae_npz, Some(&conf), &Ipsae2Params::default()).unwrap();
    let ac = rows
        .iter()
        .find(|r| r.chn1 == "A" && r.chn2 == "C")
        .unwrap();
    assert!((ac.iptm.unwrap() - 0.9).abs() < 1e-6);
    assert!((ac.native_iptm12.unwrap() - 0.9).abs() < 1e-6);
    assert!((ac.native_iptm21.unwrap() - 0.2).abs() < 1e-6);
}

#[test]
fn test_oracle_chai1_npy_pae_and_3d_npz_confidence() {
    let dir = TempDir::new().unwrap();
    let cif = dir.path().join("pred.model_idx_0.cif");
    let pae_npy = dir.path().join("pae.npy");
    let scores_npz = dir.path().join("scores.npz");
    std::fs::write(&cif, MODEL_CIF).unwrap();

    let pae_vals: Vec<f64> = vec![
        25.0, 25.0, 1.0, 2.0, 3.0, 1.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 2.0, 25.0, 25.0, 25.0,
        25.0, 1.0, 2.0, 25.0, 25.0, 25.0, 25.0, 1.0, 2.0, 25.0, 25.0, 25.0, 25.0, 1.0, 25.0, 25.0,
        25.0, 25.0, 25.0, 25.0,
    ];
    std::fs::write(&pae_npy, make_npy_f64(&[6, 6], &pae_vals)).unwrap();

    // Chai-1 per_chain_pair_iptm with shape (1, 4, 4)
    let iptm_mat = vec![
        0.0, 0.2, 0.85, 0.7, 0.2, 0.0, 0.1, 0.01, 0.75, 0.1, 0.0, 0.9, 0.7, 0.01, 0.9, 0.0,
    ];
    write_npz(
        &scores_npz,
        &[("per_chain_pair_iptm", make_npy_f64(&[1, 4, 4], &iptm_mat))],
    );

    let rows = compute_ipsae2(&cif, &pae_npy, Some(&scores_npz), &Ipsae2Params::default()).unwrap();
    let ac = rows
        .iter()
        .find(|r| r.chn1 == "A" && r.chn2 == "C")
        .unwrap();
    assert!((ac.iptm.unwrap() - 0.85).abs() < 1e-6);
    assert!((ac.native_iptm12.unwrap() - 0.85).abs() < 1e-6);
    assert!((ac.native_iptm21.unwrap() - 0.75).abs() < 1e-6);
}

#[test]
fn test_oracle_colabfold_gz_dimer_and_legacy_metrics() {
    let dir = TempDir::new().unwrap();
    let pdb_gz = dir.path().join("dimer.pdb.gz");
    let json_gz = dir.path().join("scores.json.gz");

    let dimer_pdb = "\
ATOM      1 N    ALA A   1       0.000   0.000   0.000  1.00 85.00           N
ATOM      2 CA   ALA A   1       1.000   0.000   0.000  1.00 85.00           C
ATOM      3 C    ALA A   1       1.000   1.000   0.000  1.00 85.00           C
ATOM      4 N    ALA B   1       2.000   0.000   0.000  1.00 90.00           N
ATOM      5 CA   ALA B   1       3.000   0.000   0.000  1.00 90.00           C
ATOM      6 C    ALA B   1       3.000   1.000   0.000  1.00 90.00           C
END
";
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(dimer_pdb.as_bytes()).unwrap();
    std::fs::write(&pdb_gz, enc.finish().unwrap()).unwrap();

    let cf_json = r#"{"pae": [[0.0, 2.0], [3.0, 0.0]], "iptm": 0.50, "plddt": [0.85, 0.90]}"#;
    let mut enc2 = GzEncoder::new(Vec::new(), Compression::default());
    enc2.write_all(cf_json.as_bytes()).unwrap();
    std::fs::write(&json_gz, enc2.finish().unwrap()).unwrap();

    let params = Ipsae2Params {
        include_legacy_metrics: true,
        ..Default::default()
    };
    let rows = compute_ipsae2(&pdb_gz, &json_gz, None, &params).unwrap();
    assert_eq!(rows.len(), 1);
    let r = &rows[0];
    assert_eq!((r.mol1.as_str(), r.mol2.as_str()), ("AA_1", "AA_1"));
    assert!((r.iptm.unwrap() - 0.5).abs() < 1e-6);
    assert!((r.ipsae12.unwrap() - 0.5).abs() < 1e-6);
    assert!((r.ipsae21.unwrap() - (1.0 / (1.0 + 1.5_f64.powi(2)))).abs() < 1e-6);
    assert!((r.ipsae.unwrap() - 0.5).abs() < 1e-6);
    assert!(r.native_iptm12.is_none() && r.native_iptm21.is_none());
    // Legacy metrics enabled on protein-protein pair (pLDDT auto-scaled 0-1 -> 0-100):
    assert!(r.pdockq.unwrap() > 0.0);
    assert!(r.pdockq2.unwrap() > 0.0);
    assert!((r.lis.unwrap() - 0.8).abs() < 1e-6); // (10 - 2) / 10 = 0.8
}

#[test]
fn test_oracle_quoted_cif_dna_frames_and_ion() {
    let dir = TempDir::new().unwrap();
    let cif = dir.path().join("dna_ion.cif");
    let pae = dir.path().join("pae.json");

    let cif_content = "\
data_test
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM P DA C 1 C 0.0 0.0 0.0
ATOM \"C1'\" DA C 1 C 0.0 1.0 0.0
ATOM \"C3'\" DA C 1 C 1.0 0.0 0.0
ATOM \"C4'\" DA C 1 C 0.0 0.0 1.0
ATOM P DA D 1 C 2.0 0.0 0.0
ATOM \"C1'\" DA D 1 C 2.0 1.0 0.0
ATOM \"C3'\" DA D 1 C 3.0 0.0 0.0
ATOM \"C4'\" DA D 1 C 2.0 0.0 1.0
HETATM MG MG O 1 MG 1.0 1.0 1.0
";
    std::fs::write(&cif, cif_content).unwrap();
    std::fs::write(
        &pae,
        r#"{"pae": [[0, 1, 2], [3, 0, 4], [9, 9, 0]], "token_chain_ids": ["C", "D", "O"]}"#,
    )
    .unwrap();

    let rows = compute_ipsae2(&cif, &pae, None, &Ipsae2Params::default()).unwrap();
    let co = rows
        .iter()
        .find(|r| r.chn1 == "C" && r.chn2 == "O")
        .unwrap();
    assert_eq!(co.mol1, "DNA_1");
    assert!((co.ipsae12.unwrap() - 0.5).abs() < 1e-6);
    assert!((co.ipsae.unwrap() - 0.5).abs() < 1e-6);
    assert!((co.ipae12.unwrap() - 2.0).abs() < 1e-6);
    assert_eq!(co.n0_12, Some(1));
    assert!(co.ipsae21.is_none());
    assert_eq!(co.pae_cutoff21, PaeCutoffApplied::NotApplicable);

    let cd = rows
        .iter()
        .find(|r| r.chn1 == "C" && r.chn2 == "D")
        .unwrap();
    assert!((cd.ipsae12.unwrap() - 0.8).abs() < 1e-6);
    assert!((cd.ipsae21.unwrap() - (1.0 / (1.0 + 1.5_f64.powi(2)))).abs() < 1e-6);
    assert!((cd.ipsae.unwrap() - 0.8).abs() < 1e-6);
}

#[test]
fn test_oracle_virtual_molecule_groups_and_protein_dna_duplex() {
    let dir = TempDir::new().unwrap();
    let pdb = dir.path().join("model.pdb");
    let pae = dir.path().join("pae.json");
    let summary = dir.path().join("summary.json");
    std::fs::write(&pdb, MODEL_PDB).unwrap();
    std::fs::write(&pae, PAE_JSON).unwrap();
    std::fs::write(&summary, SUMMARY_JSON).unwrap();

    let baseline = compute_ipsae2(&pdb, &pae, Some(&summary), &Ipsae2Params::default()).unwrap();
    let params = Ipsae2Params {
        groups: vec![vec!["A".into(), "B".into()], vec!["C".into(), "D".into()]],
        ..Default::default()
    };
    let grouped = compute_ipsae2(&pdb, &pae, Some(&summary), &params).unwrap();
    assert_eq!(grouped.len(), baseline.len() + 1);
    let last = grouped.last().unwrap();
    assert_eq!((last.chn1.as_str(), last.chn2.as_str()), ("A+B", "C+D"));
    assert_eq!(
        (last.type1.as_str(), last.type2.as_str()),
        ("prot+prot", "lig+ion")
    );
    assert_eq!(
        (last.mol1.as_str(), last.mol2.as_str()),
        ("AA_1+AA_1", "ATP+MG")
    );
    assert!(last.iptm.is_none());
    assert_eq!(last.n0_12, Some(4));
    assert!((last.d0_12.unwrap() - 2.0).abs() < 1e-6);
    assert_eq!(last.n_scored_contact12, Some(4));
    assert_eq!(last.pae_cutoff12, PaeCutoffApplied::None);
    assert_eq!(last.pae_cutoff21, PaeCutoffApplied::Value(10.0));
}

#[test]
fn test_oracle_modified_residue_equal_weight_and_array_api() {
    // 1 ALA in chain A, 1 atom-tokenized TPO (2 tokens) in chain B.
    let coords = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.5, 0.0, 0.0]];
    let chains = vec!["A".into(), "B".into(), "B".into()];
    let types = vec!["prot".into(), "prot".into(), "prot".into()];
    let resnames = vec!["ALA".into(), "TPO".into(), "TPO".into()];
    let resnums = vec!["1".into(), "7".into(), "7".into()];
    let atom_names = vec!["CA".into(), "P".into(), "O1P".into()];
    let pae = vec![0.0, 1.0, 3.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0];
    let mut native = HashMap::new();
    native.insert(("A".into(), "B".into()), 0.77);
    native.insert(("B".into(), "A".into()), 0.77);

    let opts = Ipsae2ArrayOptions {
        resnames: Some(&resnames),
        resnums: Some(&resnums),
        atom_names: Some(&atom_names),
        native_iptm: Some(&native),
        ..Default::default()
    };
    let rows = compute_ipsae2_from_arrays(
        &coords,
        &chains,
        &types,
        &pae,
        &opts,
        &Ipsae2Params::default(),
    )
    .unwrap();
    assert_eq!(rows.len(), 1);
    let r = &rows[0];
    assert_eq!(r.n0_12, Some(1));
    assert_eq!(r.n_scored_contact12, Some(1));
    assert!((r.ipae12.unwrap() - 2.0).abs() < 1e-6);
    assert!((r.d0_12.unwrap() - 2.0).abs() < 1e-6);
    let expected = (1.0 / (1.0 + 0.25) + 1.0 / (1.0 + 2.25)) / 2.0;
    assert!((r.ipsae12.unwrap() - expected).abs() < 1e-6);
    assert!((r.iptm.unwrap() - 0.77).abs() < 1e-6);
}

#[test]
fn test_oracle_token_mismatch_and_group_validation_errors() {
    let dir = TempDir::new().unwrap();
    let pdb = dir.path().join("model.pdb");
    let bad_pae = dir.path().join("bad.json");
    std::fs::write(&pdb, MODEL_PDB).unwrap();
    // Wrong token_chain_ids[2] = "B" instead of "C"
    std::fs::write(
        &bad_pae,
        r#"{"pae": [[0,0,0,0,0,0],[0,0,0,0,0,0],[0,0,0,0,0,0],[0,0,0,0,0,0],[0,0,0,0,0,0],[0,0,0,0,0,0]], "token_chain_ids": ["A","B","B","C","C","D"]}"#,
    )
    .unwrap();
    let err = compute_ipsae2(&pdb, &bad_pae, None, &Ipsae2Params::default()).unwrap_err();
    assert!(err.contains("token mapping"), "unexpected err: {}", err);

    // Group validation errors
    let pae = dir.path().join("pae.json");
    std::fs::write(&pae, PAE_JSON).unwrap();
    for bad_groups in [
        vec![vec!["A".into()]],
        vec![vec!["A".into(), "A".into()]],
        vec![vec!["A".into(), "X".into()]],
        vec![vec!["A".into(), "B".into()], vec!["B".into(), "C".into()]],
    ] {
        let params = Ipsae2Params {
            groups: bad_groups,
            ..Default::default()
        };
        assert!(compute_ipsae2(&pdb, &pae, None, &params).is_err());
    }
}

#[test]
fn test_oracle_multi_residue_protein_d0_above_floor_and_dna_duplex() {
    let dir = TempDir::new().unwrap();
    let num_protein = 50usize;
    let num_dna = 6usize;

    let mut cif_rows = Vec::new();
    let mut serial = 0usize;
    let mut push_atom =
        |chain: &str, seq: usize, res: &str, atom: &str, el: &str, xyz: [f64; 3]| {
            serial += 1;
            let quoted = if atom.contains('\'') {
                format!("\"{}\"", atom)
            } else {
                atom.to_string()
            };
            cif_rows.push(format!(
                "ATOM {} {} {} . {} {} {} {:.3} {:.3} {:.3} {} {}",
                serial, el, quoted, res, chain, seq, xyz[0], xyz[1], xyz[2], seq, chain
            ));
        };

    for i in 1..=num_protein {
        let x = (i as f64) * 0.08;
        push_atom("A", i, "ALA", "N", "N", [x, 0.0, 0.0]);
        push_atom("A", i, "ALA", "CA", "C", [x + 0.5, 0.0, 0.0]);
        push_atom("A", i, "ALA", "C", "C", [x + 0.5, 0.7, 0.0]);
    }
    let dna_res = ["DA", "DT", "DC", "DG", "DA", "DT"];
    for (chain, y) in [("B", 2.0), ("C", 3.0)] {
        for i in 1..=num_dna {
            let x = (i as f64) * 0.2;
            push_atom(chain, i, dna_res[i - 1], "C1'", "C", [x, y, 0.0]);
            push_atom(chain, i, dna_res[i - 1], "C3'", "C", [x + 0.6, y, 0.0]);
            push_atom(
                chain,
                i,
                dna_res[i - 1],
                "C4'",
                "C",
                [x + 0.6, y + 0.7, 0.0],
            );
        }
    }

    let cif_path = dir.path().join("protein_dna_duplex.cif");
    let header = "\
data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.auth_seq_id
_atom_site.auth_asym_id
";
    std::fs::write(&cif_path, format!("{}{}\n", header, cif_rows.join("\n"))).unwrap();

    let n = num_protein + 2 * num_dna;
    let mut pae = vec![vec![1.0_f64; n]; n];
    for p in 0..num_protein {
        for db in num_protein..(num_protein + num_dna) {
            pae[p][db] = 2.0;
            pae[db][p] = 4.0;
        }
        for dc in (num_protein + num_dna)..n {
            pae[p][dc] = 6.0;
            pae[dc][p] = 8.0;
        }
        pae[p][n - 1] = 12.0; // filtered in A -> B+C direction
    }
    let mut chain_ids = vec!["A"; num_protein];
    chain_ids.extend(vec!["B"; num_dna]);
    chain_ids.extend(vec!["C"; num_dna]);
    let pae_path = dir.path().join("duplex_pae.json");
    std::fs::write(
        &pae_path,
        serde_json::json!({ "pae": pae, "token_chain_ids": chain_ids }).to_string(),
    )
    .unwrap();

    let expected_d0_50 = protein_d0(num_protein, 2.0);
    assert!(expected_d0_50 > 2.25 && expected_d0_50 < 2.26);

    let params = Ipsae2Params {
        groups: vec![vec!["B".into(), "C".into()]],
        ..Default::default()
    };
    let rows = compute_ipsae2(&cif_path, &pae_path, None, &params).unwrap();
    let row = rows.last().unwrap();
    assert_eq!((row.chn1.as_str(), row.chn2.as_str()), ("B+C", "A"));
    assert_eq!(
        (row.type1.as_str(), row.type2.as_str()),
        ("nuc+nuc", "prot")
    );
    assert_eq!(
        (row.mol1.as_str(), row.mol2.as_str()),
        ("DNA_6+DNA_6", "AA_50")
    );
    assert_eq!((row.n0_12, row.n0_21), (Some(50), Some(11)));
    // Direction 12 scores 50 protein residues -> length-dependent d0 > 2.0 Å
    assert!((row.d0_12.unwrap() - expected_d0_50).abs() < 1e-6);
    assert!((row.d0_21.unwrap() - 2.0).abs() < 1e-6);
    let exp_12 = 1.0 / (1.0 + (4.0 / expected_d0_50).powi(2));
    let exp_21 =
        (6.0 * (1.0 / (1.0 + 1.0_f64.powi(2))) + 5.0 * (1.0 / (1.0 + 3.0_f64.powi(2)))) / 11.0;
    assert!((row.ipsae12.unwrap() - exp_12).abs() < 1e-6);
    assert!((row.ipsae21.unwrap() - exp_21).abs() < 1e-6);
    assert!((row.ipsae.unwrap() - exp_12.max(exp_21)).abs() < 1e-6);

    // Mixed protein+DNA group A+B scored against C: protein d0 counts only the 50 protein residues
    let mixed_params = Ipsae2Params {
        groups: vec![vec!["A".into(), "B".into()]],
        ..Default::default()
    };
    let mixed = compute_ipsae2(&cif_path, &pae_path, None, &mixed_params).unwrap();
    let mrow = mixed.last().unwrap();
    assert_eq!((mrow.chn1.as_str(), mrow.chn2.as_str()), ("A+B", "C"));
    assert_eq!(mrow.n0_21, Some(num_protein + num_dna));
    assert!((mrow.d0_21.unwrap() - expected_d0_50).abs() < 1e-6);

    // Non-finite coordinate rejection in array API
    let bad_coords = vec![[f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let err = compute_ipsae2_from_arrays(
        &bad_coords,
        &["A".into(), "B".into()],
        &["prot".into(), "prot".into()],
        &[0.0, 2.0, 2.0, 0.0],
        &Ipsae2ArrayOptions::default(),
        &Ipsae2Params::default(),
    )
    .unwrap_err();
    assert!(err.contains("finite"), "unexpected error: {}", err);
}

#[test]
fn test_oracle_end_to_end_modified_residue_pdb_and_cif() {
    // End-to-end file-based test matching DunbrackLab/IPSAE2's modified polymer residue
    // rules: chain A has 1 canonical ALA (1 token); chain B has 1 canonical ALA (1 token)
    // plus 1 modified TPO with 3 heavy atoms tokenized per atom (3 tokens -> 5 tokens total).
    // Equal-weight residue counting gives n0_12 = 2 (not 4), mol2 = "AA_2".
    let dir = TempDir::new().unwrap();
    let pdb_content = "\
ATOM      1 N    ALA A   1       0.000   0.000   0.000  1.00 90.00           N
ATOM      2 CA   ALA A   1       1.000   0.000   0.000  1.00 90.00           C
ATOM      3 C    ALA A   1       1.000   1.000   0.000  1.00 90.00           C
ATOM      4 N    ALA B   1       3.000   0.000   0.000  1.00 90.00           N
ATOM      5 CA   ALA B   1       4.000   0.000   0.000  1.00 90.00           C
ATOM      6 C    ALA B   1       4.000   1.000   0.000  1.00 90.00           C
HETATM    7 P    TPO B   2       2.500   0.000   0.000  1.00 90.00           P
HETATM    8 O1P  TPO B   2       2.500   1.000   0.000  1.00 90.00           O
HETATM    9 O2P  TPO B   2       2.500   0.000   1.000  1.00 90.00           O
END
";
    let cif_content = "\
data_ptm
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM N ALA A 1 N 0.0 0.0 0.0
ATOM CA ALA A 1 C 1.0 0.0 0.0
ATOM C ALA A 1 C 1.0 1.0 0.0
ATOM N ALA B 1 N 3.0 0.0 0.0
ATOM CA ALA B 1 C 4.0 0.0 0.0
ATOM C ALA B 1 C 4.0 1.0 0.0
HETATM P TPO B 2 P 2.5 0.0 0.0
HETATM O1P TPO B 2 O 2.5 1.0 0.0
HETATM O2P TPO B 2 O 2.5 0.0 1.0
";
    // Token order: [A:ALA1, B:ALA1, B:TPO2:P, B:TPO2:O1P, B:TPO2:O2P]
    let pae_json = r#"{
        "pae": [
            [0.0, 2.0, 1.0, 3.0, 15.0],
            [2.0, 0.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.5, 0.5],
            [3.0, 1.0, 0.5, 0.0, 0.5],
            [15.0, 1.0, 0.5, 0.5, 0.0]
        ],
        "token_chain_ids": ["A", "B", "B", "B", "B"]
    }"#;

    let pdb_path = dir.path().join("ptm.pdb");
    let cif_path = dir.path().join("ptm.cif");
    let pae_path = dir.path().join("ptm_pae.json");
    std::fs::write(&pdb_path, pdb_content).unwrap();
    std::fs::write(&cif_path, cif_content).unwrap();
    std::fs::write(&pae_path, pae_json).unwrap();

    // For A -> B:
    //   Unit B:ALA1 has PAE = 2.0 -> TM = 1/(1+(2/2)^2) = 0.5, mean PAE = 2.0
    //   Unit B:TPO2 has passing atom PAEs [1.0, 3.0] (15.0 filtered by <= 10.0)
    //     -> TM = mean(1/(1+0.25), 1/(1+2.25)) = (0.8 + 4/13)/2 = 0.5538461538461539
    //     -> mean PAE = 2.0
    //   Combined: n0_12 = 2, d0_12 = 2.0, ipsae12 = (0.5 + 0.5538461538461539)/2, iPAE12 = 2.0
    let expected_tpo_tm = (1.0 / (1.0 + 0.25) + 1.0 / (1.0 + 2.25)) / 2.0;
    let expected_ipsae12 = (0.5 + expected_tpo_tm) / 2.0;

    for struct_path in [&pdb_path, &cif_path] {
        let rows = compute_ipsae2(struct_path, &pae_path, None, &Ipsae2Params::default()).unwrap();
        assert_eq!(rows.len(), 1);
        let r = &rows[0];
        assert_eq!((r.mol1.as_str(), r.mol2.as_str()), ("AA_1", "AA_2"));
        assert_eq!(r.n0_12, Some(2));
        assert_eq!(r.n_scored_contact12, Some(2));
        assert!((r.d0_12.unwrap() - 2.0).abs() < 1e-6);
        assert!((r.ipae12.unwrap() - 2.0).abs() < 1e-6);
        assert!((r.ipsae12.unwrap() - expected_ipsae12).abs() < 1e-6);
        // Direction 21 aligns on TPO:P (PAE=1.0 to A:ALA1) -> TM = 0.8
        assert!((r.ipsae21.unwrap() - 0.8).abs() < 1e-6);
        assert_eq!(r.ipsae_source, IpsaeSource::Ipsae21);
        assert_eq!(r.align_token21.as_deref(), Some("TPO:2:P"));
    }
}

#[test]
fn test_contact_units_brute_force_and_cell_grid_parity() {
    use rst_ipsae::ipsae2::contacts::{contact_units, MoleculeGeometry};
    use rst_ipsae::ipsae2::tokens::UnitKey;
    use std::collections::HashSet;

    // Test both below (200 * 200 = 40,000) and above (260 * 260 = 67,600) the 50,000 threshold.
    for n in [200usize, 260usize] {
        let mut coords_a = Vec::with_capacity(n);
        let mut units_a = Vec::with_capacity(n);
        let mut coords_b = Vec::with_capacity(n);
        let mut units_b = Vec::with_capacity(n);

        for i in 0..n {
            let fi = i as f64;
            // Include negative coordinates and an exact boundary hit at i=0 (dist == 5.0).
            coords_a.push([
                fi * 1.2 - 50.0,
                (fi * 0.3).sin() * 4.0,
                (fi * 0.17).cos() * 3.0,
            ]);
            units_a.push(UnitKey::AtomToken {
                chain: "A".into(),
                token_id: i + 1,
            });
            let bx = if i == 0 {
                coords_a[0][0] + 5.0
            } else {
                fi * 1.2 - 50.0 + 4.8
            };
            let by = if i == 0 {
                coords_a[0][1]
            } else {
                (fi * 0.3).sin() * 4.0 + 1.5
            };
            let bz = if i == 0 {
                coords_a[0][2]
            } else {
                (fi * 0.17).cos() * 3.0 - 0.5
            };
            coords_b.push([bx, by, bz]);
            units_b.push(UnitKey::AtomToken {
                chain: "B".into(),
                token_id: n + i + 1,
            });
        }

        let cutoff = 5.0;
        let cutoff_sq = cutoff * cutoff;
        let mut expected_a = HashSet::new();
        let mut expected_b = HashSet::new();
        for (i, ca) in coords_a.iter().enumerate() {
            for (j, cb) in coords_b.iter().enumerate() {
                let dx = ca[0] - cb[0];
                let dy = ca[1] - cb[1];
                let dz = ca[2] - cb[2];
                if dx * dx + dy * dy + dz * dz <= cutoff_sq {
                    expected_a.insert(units_a[i].clone());
                    expected_b.insert(units_b[j].clone());
                }
            }
        }

        let ga = MoleculeGeometry::from_coords(coords_a, units_a).unwrap();
        let gb = MoleculeGeometry::from_coords(coords_b, units_b).unwrap();
        let (got_a, got_b) = contact_units(&ga, &gb, cutoff);
        assert_eq!(got_a, expected_a, "contact set A mismatch for n={n}");
        assert_eq!(got_b, expected_b, "contact set B mismatch for n={n}");
        assert!(!got_a.is_empty());
    }
}

#[test]
fn test_ipsae2_above_and_below_rayon_threshold() {
    // Test both below (200 * 200 = 40,000) and above (500 * 500 = 250,000) the 200,000 threshold.
    for half in [200usize, 500usize] {
        let n = half * 2;
        let mut coords = Vec::with_capacity(n);
        let mut chains = Vec::with_capacity(n);
        let mut token_types = Vec::with_capacity(n);
        let mut plddt = Vec::with_capacity(n);

        for i in 0..n {
            let is_b = i >= half;
            let k = (i % half) as f64;
            coords.push([if is_b { 4.0 } else { 0.0 }, k * 1.5, 0.0]);
            chains.push(if is_b {
                "B".to_string()
            } else {
                "A".to_string()
            });
            token_types.push("protein".to_string());
            plddt.push(85.0);
        }

        // Uniform interface PAE of 2.0 for first 10 residues of B from row 5 of A, 25.0 elsewhere.
        let mut pae = vec![25.0; n * n];
        for j in 0..10 {
            pae[5 * n + (half + j)] = 2.0;
        }
        // Tie at row 10 of A with identical PAE values -> row 5 (earliest) must win deterministically.
        for j in 0..10 {
            pae[10 * n + (half + j)] = 2.0;
        }
        // Reverse direction: row half+3 of B has 10 residues at PAE = 1.0 -> higher score.
        for j in 0..10 {
            pae[(half + 3) * n + j] = 1.0;
        }

        let opts = Ipsae2ArrayOptions {
            plddt: Some(&plddt),
            ..Default::default()
        };
        let params = Ipsae2Params {
            include_legacy_metrics: true,
            ..Default::default()
        };
        let rows = compute_ipsae2_from_arrays(&coords, &chains, &token_types, &pae, &opts, &params)
            .unwrap();
        assert_eq!(rows.len(), 1);
        let r = &rows[0];
        let d0 = protein_d0(10, 2.0);
        let expected_12 = 1.0 / (1.0 + (2.0 / d0).powi(2));
        let expected_21 = 1.0 / (1.0 + (1.0 / d0).powi(2));
        assert!((r.ipsae12.unwrap() - expected_12).abs() < 1e-6);
        assert!((r.ipsae21.unwrap() - expected_21).abs() < 1e-6);
        assert_eq!(r.align_token12.as_deref(), Some("ALA:6:CA"));
        assert_eq!(r.align_token21.as_deref(), Some("ALA:4:CA"));
        assert!(r.pdockq.unwrap() > 0.0);
        assert!(r.pdockq2.unwrap() > 0.0);
        assert!(r.lis.unwrap() > 0.0);
    }
}

#[test]
fn test_streaming_json_pae_edge_cases() {
    use rst_ipsae::ipsae2::pae_reader::read_pae;

    let dir = TempDir::new().unwrap();

    // 1. Valid single-element list wrapper (ColabFold/AF2) with extra ignored huge keys
    let valid_list = dir.path().join("list.json");
    std::fs::write(
        &valid_list,
        r#"[{"extra_ignored": [[1,2],[3,4]], "pae": [[0.0, 1.5], [2.5, 0.0]], "plddt": [90.0, 80.0], "token_chain_ids": ["A", "B"], "token_has_frame": [1, 0], "atom_to_token_idx": [0, 1]}]"#,
    )
    .unwrap();
    let data = read_pae(&valid_list).unwrap();
    assert_eq!(data.n, 2);
    assert_eq!(data.pae, vec![0.0, 1.5, 2.5, 0.0]);
    assert_eq!(data.metadata.plddt.as_deref(), Some(&[90.0, 80.0][..]));
    assert_eq!(
        data.metadata.token_chain_ids.as_deref(),
        Some(&["A".to_string(), "B".to_string()][..])
    );
    assert_eq!(
        data.metadata.token_has_frame.as_deref(),
        Some(&[true, false][..])
    );
    assert_eq!(
        data.metadata.atom_to_token_idx.as_deref(),
        Some(&[0usize, 1][..])
    );

    // 2. Malformed JSON, non-2D PAE, empty PAE, ragged rows, non-square matrix, multi-element list
    let bad_cases = [
        ("syntax.json", r#"{"pae": [[1.0, 2.0]"#),
        ("scalar_pae.json", r#"{"pae": 42}"#),
        ("oned_pae.json", r#"{"pae": [1.0, 2.0]}"#),
        ("empty_pae.json", r#"{"pae": []}"#),
        ("empty_row.json", r#"{"pae": [[]]}"#),
        ("ragged.json", r#"{"pae": [[1.0, 2.0], [3.0]]}"#),
        (
            "nonsquare.json",
            r#"{"pae": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]}"#,
        ),
        (
            "two_elem_list.json",
            r#"[{"pae": [[0.0]]}, {"pae": [[0.0]]}]"#,
        ),
        ("missing_pae.json", r#"{"plddt": [90.0]}"#),
    ];
    for (name, content) in bad_cases {
        let p = dir.path().join(name);
        std::fs::write(&p, content).unwrap();
        assert!(
            read_pae(&p).is_err(),
            "expected error for malformed JSON PAE case '{name}'"
        );
    }

    // 3. Selective NPZ loading skips unused arrays (pde, contact_probs)
    let npz_path = dir.path().join("selective.npz");
    write_npz(
        &npz_path,
        &[
            ("pae", make_npy_f64(&[2, 2], &[0.0, 3.0, 4.0, 0.0])),
            ("pde", make_npy_f64(&[2, 2], &[1.0, 1.0, 1.0, 1.0])),
            (
                "contact_probs",
                make_npy_f64(&[2, 2], &[0.5, 0.5, 0.5, 0.5]),
            ),
            ("plddt", make_npy_f64(&[2], &[90.0, 85.0])),
        ],
    );
    let npz_data = read_pae(&npz_path).unwrap();
    assert_eq!(npz_data.n, 2);
    assert_eq!(npz_data.pae, vec![0.0, 3.0, 4.0, 0.0]);
    assert_eq!(npz_data.metadata.plddt.as_deref(), Some(&[90.0, 85.0][..]));
}
