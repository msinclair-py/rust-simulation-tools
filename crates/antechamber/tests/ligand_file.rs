//! The ligand-from-file entry point: format dispatch and charge-method selection.

use std::path::{Path, PathBuf};

use rst_antechamber::{
    parameterize_file, parameterize_mol2, parameterize_sdf, AntechamberConfig, ChargeMethod,
    LigandFileError,
};

fn repo_file(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

/// Write `content` to a uniquely named file in the system temp dir.
fn temp_file(name: &str, content: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rst-ligand-file-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, content).unwrap();
    path
}

const METHANOL_MOL2: &str = "\
@<TRIPOS>MOLECULE
MOH
 6 5 1 0 0
SMALL
NO_CHARGES

@<TRIPOS>ATOM
      1 C1          0.0464   -0.6416    0.0000 C.3       1 MOH       0.0000
      2 O1          0.0464    0.7684    0.0000 O.3       1 MOH       0.0000
      3 H1         -0.4374   -1.0249    0.8949 H         1 MOH       0.0000
      4 H2          1.0835   -0.9902    0.0000 H         1 MOH       0.0000
      5 H3         -0.4374   -1.0249   -0.8949 H         1 MOH       0.0000
      6 H4          0.9461    1.1118    0.0000 H         1 MOH       0.0000
@<TRIPOS>BOND
     1     1     2 1
     2     1     3 1
     3     1     4 1
     4     1     5 1
     5     2     6 1
@<TRIPOS>SUBSTRUCTURE
     1 MOH         1 RESIDUE           4 A     MOH     0 ROOT
";

fn types(result: &rst_antechamber::AntechamberResult) -> Vec<String> {
    result
        .molecule
        .atoms
        .iter()
        .map(|a| a.gaff2_type.clone())
        .collect()
}

#[test]
fn sdf_ligand_is_typed_and_charged() {
    let result = parameterize_file(
        &repo_file("tests/antechamber_validation/methanol.sdf"),
        &AntechamberConfig::default(),
    )
    .unwrap();

    assert_eq!(types(&result), ["c3", "oh", "h1", "h1", "h1", "ho"]);
    let total: f64 = result.molecule.atoms.iter().map(|a| a.charge).sum();
    assert!(total.abs() < 1e-3, "net charge {total}");
}

#[test]
fn mol2_ligand_is_typed_and_charged() {
    let path = temp_file("methanol.mol2", METHANOL_MOL2);
    let result = parameterize_file(&path, &AntechamberConfig::default()).unwrap();

    assert_eq!(types(&result), ["c3", "oh", "h1", "h1", "h1", "ho"]);
    let total: f64 = result.molecule.atoms.iter().map(|a| a.charge).sum();
    assert!(total.abs() < 1e-3, "net charge {total}");
}

#[test]
fn unknown_extension_is_rejected() {
    let path = temp_file("methanol.xyz", "6\n\n");
    let err = parameterize_file(&path, &AntechamberConfig::default()).unwrap_err();

    assert_eq!(err, LigandFileError::UnsupportedFormat("xyz".into()));
    assert!(err.to_string().contains(".sdf, .mol, or .mol2"));
}

#[test]
fn charge_methods_parse_from_their_names() {
    for name in ["am1bcc", "AM1BCC", "am1-bcc", "AM1-BCC"] {
        assert_eq!(
            name.parse::<ChargeMethod>(),
            Ok(ChargeMethod::Am1Bcc),
            "{name}"
        );
    }
    for name in ["gasteiger", "Gasteiger", "GASTEIGER", "gas"] {
        assert_eq!(
            name.parse::<ChargeMethod>(),
            Ok(ChargeMethod::Gasteiger),
            "{name}"
        );
    }
}

#[test]
fn unknown_charge_method_is_rejected() {
    let err = "resp".parse::<ChargeMethod>().unwrap_err();
    assert!(err.contains("'resp'") && err.contains("am1bcc"), "{err}");
}

#[test]
fn each_charge_method_gives_its_own_charges() {
    let path = repo_file("tests/antechamber_validation/methanol.sdf");
    let charges = |method: &str| -> Vec<f64> {
        let config = AntechamberConfig {
            net_charge: 0,
            charge_method: method.parse().unwrap(),
            ..Default::default()
        };
        let result = parameterize_file(&path, &config).unwrap();
        result.molecule.atoms.iter().map(|a| a.charge).collect()
    };

    let am1bcc = charges("am1bcc");
    let gasteiger = charges("gasteiger");

    // Hydroxyl oxygen is negative under both schemes, but the values differ.
    assert!(am1bcc[1] < -0.3 && gasteiger[1] < -0.3);
    assert!(
        (am1bcc[1] - gasteiger[1]).abs() > 0.05,
        "{am1bcc:?} vs {gasteiger:?}"
    );
}

#[test]
fn optimize_geometry_defaults_true_and_preserves_input_coordinates() {
    assert!(AntechamberConfig::default().optimize_geometry);

    // Methanol with stretched C-O bond (1.75 A instead of ~1.43 A)
    let distorted_sdf = "\
methanol_distorted
     RDKit          3D

  6  5  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.7500    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
   -0.3600    1.0300    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.3600   -0.5150    0.8920 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.3600   -0.5150   -0.8920 H   0  0  0  0  0  0  0  0  0  0  0  0
    2.1000    0.9200    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  1  3  1  0
  1  4  1  0
  1  5  1  0
  2  6  1  0
M  END
$$$$
";
    let opt = parameterize_sdf(distorted_sdf, &AntechamberConfig::default()).unwrap();
    let sp = parameterize_sdf(
        distorted_sdf,
        &AntechamberConfig {
            optimize_geometry: false,
            ..Default::default()
        },
    )
    .unwrap();

    // Input coordinates are preserved even when optimize_geometry = true
    assert!((opt.molecule.atoms[1].position[0] - 1.75).abs() < 1e-6);
    // Charges differ measurably when a distorted geometry is relaxed vs single-point
    let max_diff = opt
        .molecule
        .atoms
        .iter()
        .zip(sp.molecule.atoms.iter())
        .map(|(a, b)| (a.charge - b.charge).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff > 0.01,
        "Expected geometry optimization to change charges on distorted methanol, max_diff={max_diff:.5}"
    );
}

#[test]
fn parameterize_file_to_mol2_writes_readable_mol2() {
    let input = repo_file("tests/antechamber_validation/methanol.sdf");
    let output =
        std::env::temp_dir().join(format!("rst_antechamber_out_{}.mol2", std::process::id()));

    let mol2 =
        rst_antechamber::parameterize_file_to_mol2(&input, &output, &AntechamberConfig::default())
            .unwrap();
    let parsed = rst_core::mol2::parse_mol2_file(&output).unwrap();
    let _ = std::fs::remove_file(&output);

    assert_eq!(parsed.atoms.len(), mol2.atoms.len());
    assert_eq!(parsed.bonds.len(), mol2.bonds.len());
    let parsed_types: Vec<&str> = parsed.atoms.iter().map(|a| a.atom_type.as_str()).collect();
    assert_eq!(parsed_types, ["c3", "oh", "h1", "h1", "h1", "ho"]);
}

#[test]
fn parameterize_sdf_runs_in_memory_and_rejects_empty() {
    let sdf =
        std::fs::read_to_string(repo_file("tests/antechamber_validation/methanol.sdf")).unwrap();
    let result = parameterize_sdf(&sdf, &AntechamberConfig::default()).unwrap();
    assert_eq!(types(&result), ["c3", "oh", "h1", "h1", "h1", "ho"]);

    let err = parameterize_sdf("", &AntechamberConfig::default()).unwrap_err();
    assert!(matches!(err, LigandFileError::Read(_)), "got {err:?}");
}

#[test]
fn parameterize_mol2_handles_pretyped_gaff2_with_cl_and_br() {
    // Chlorobromomethane (CH2ClBr) pre-typed with lowercase GAFF2 atom types.
    let gaff2_mol2 = "\
@<TRIPOS>MOLECULE
CBM
 5 4 1 0 0
SMALL
NO_CHARGES

@<TRIPOS>ATOM
      1 C1          0.0000    0.0000    0.0000 c3        1 CBM       0.0000
      2 CL1         1.7700    0.0000    0.0000 cl        1 CBM       0.0000
      3 BR1        -0.6400    1.8300    0.0000 br        1 CBM       0.0000
      4 H1         -0.3600   -0.5100    0.8900 h1        1 CBM       0.0000
      5 H2         -0.3600   -0.5100   -0.8900 h1        1 CBM       0.0000
@<TRIPOS>BOND
     1     1     2 1
     2     1     3 1
     3     1     4 1
     4     1     5 1
@<TRIPOS>SUBSTRUCTURE
     1 CBM         1 RESIDUE           4 A     CBM     0 ROOT
";

    let result = parameterize_mol2(gaff2_mol2, &AntechamberConfig::default()).unwrap();

    let elements: Vec<&str> = result
        .molecule
        .atoms
        .iter()
        .map(|a| a.element.as_str())
        .collect();
    let atomic_numbers: Vec<u8> = result
        .molecule
        .atoms
        .iter()
        .map(|a| a.atomic_number)
        .collect();

    assert_eq!(elements, ["C", "Cl", "Br", "H", "H"]);
    assert_eq!(atomic_numbers, [6, 17, 35, 1, 1]);
    assert_eq!(types(&result), ["c3", "cl", "br", "h2", "h2"]);
    let total: f64 = result.molecule.atoms.iter().map(|a| a.charge).sum();
    assert!(total.abs() < 1e-3, "net charge {total}");
}
