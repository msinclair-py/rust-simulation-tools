//! Integration tests for SYBYL mol2 element perception and direct
//! Antechamber -> System loading in `SystemBuilder`.

use std::path::{Path, PathBuf};

use rst_tleap::{ChargeMethod, LigandOptions, System, SystemBuilder};

fn repo_file(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn temp_file(name: &str, content: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rst-tleap-ligand-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, content).unwrap();
    path
}

#[test]
fn load_mol2_resolves_sybyl_elements_and_halogens() {
    let sybyl_mol2 = "\
@<TRIPOS>MOLECULE
SYB
 6 5 1 0 0
SMALL
NO_CHARGES

@<TRIPOS>ATOM
      1 C1          0.0000    0.0000    0.0000 C.3       1 SYB       0.0000
      2 N1          1.4500    0.0000    0.0000 N.am      1 SYB       0.0000
      3 O1          2.0500    1.1000    0.0000 O.co2     1 SYB       0.0000
      4 CL1        -0.6000    1.6500    0.0000 CL        1 SYB       0.0000
      5 BR1        -0.6500   -1.7500    0.0000 BR        1 SYB       0.0000
      6 H1         -0.5000    0.0000    0.9500 H         1 SYB       0.0000
@<TRIPOS>BOND
     1     1     2 1
     2     2     3 2
     3     1     4 1
     4     1     5 1
     5     1     6 1
@<TRIPOS>SUBSTRUCTURE
     1 SYB         1 RESIDUE           4 A     SYB     0 ROOT
";

    let path = temp_file("sybyl_halogens.mol2", sybyl_mol2);
    let builder = SystemBuilder::new();
    let sys = builder.load_mol2(&path).unwrap();

    let elements: Vec<&str> = sys.atoms.iter().map(|a| a.element.as_str()).collect();
    let atomic_numbers: Vec<i32> = sys.atoms.iter().map(|a| a.atomic_number).collect();

    assert_eq!(elements, ["C", "N", "O", "Cl", "Br", "H"]);
    assert_eq!(atomic_numbers, [6, 7, 8, 17, 35, 1]);
    assert!(sys.atoms.iter().all(|a| a.mass > 0.0));
}

#[test]
fn load_ligand_supports_default_am1bcc_and_gasteiger() {
    let path = repo_file("tests/antechamber_validation/methanol.sdf");
    let mut builder = SystemBuilder::new();

    let am1bcc = builder.load_ligand(&path, 0, None).unwrap();
    let gasteiger = builder
        .load_ligand(&path, 0, Some(ChargeMethod::Gasteiger))
        .unwrap();

    let expected_types = ["c3", "oh", "h1", "h1", "h1", "ho"];
    let expected_elements = ["C", "O", "H", "H", "H", "H"];
    let expected_z = [6, 8, 1, 1, 1, 1];

    for sys in [&am1bcc, &gasteiger] {
        let types: Vec<&str> = sys.atoms.iter().map(|a| a.atom_type.as_str()).collect();
        let elements: Vec<&str> = sys.atoms.iter().map(|a| a.element.as_str()).collect();
        let zs: Vec<i32> = sys.atoms.iter().map(|a| a.atomic_number).collect();
        assert_eq!(types, expected_types);
        assert_eq!(elements, expected_elements);
        assert_eq!(zs, expected_z);
        assert_eq!(sys.bonds.len(), 5);
        assert!(sys.total_charge().abs() < 1e-3);
    }

    // Oxygen partial charge differs meaningfully between AM1-BCC and Gasteiger.
    assert!((am1bcc.atoms[1].charge - gasteiger.atoms[1].charge).abs() > 0.05);
}

#[test]
fn load_ligand_preserves_element_and_atomic_number_for_fallback_du_atoms() {
    // End-to-end load_ligand with Gasteiger on borane (B is non-organic).
    let borane_sdf = "\
borane
     RDKit          3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 B   0  0  0  0  0  0  0  0  0  0  0  0
    1.1900    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5950    1.0306    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5950   -1.0306    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  1  3  1  0
  1  4  1  0
M  END
$$$$
";

    let path = temp_file("borane.sdf", borane_sdf);
    let mut builder = SystemBuilder::new();

    // Default (auto_fallback=true, allow_attn=false) must fail fast on ATTN terms
    let attn_err = builder
        .load_ligand(&path, 0, Some(ChargeMethod::Gasteiger))
        .unwrap_err();
    assert!(
        attn_err.contains("ATTN"),
        "Expected ATTN fail-fast error on borane, got: {attn_err}"
    );

    // Explicit allow_attn=true succeeds and preserves exact element/atomic number
    let sys = builder
        .load_ligand_with_options(
            &path,
            &LigandOptions {
                net_charge: 0,
                charge_method: ChargeMethod::Gasteiger,
                allow_attn: true,
                ..Default::default()
            },
        )
        .unwrap();

    let boron = &sys.atoms[0];
    assert_eq!(boron.element, "B");
    assert_eq!(boron.atomic_number, 5);
    assert!((boron.mass - 10.811).abs() < 0.01);

    // Direct AntechamberResult -> System conversion must preserve exact element
    // and atomic number even when an atom carries fallback type "du" (instead of
    // misclassifying it as a Z=0 virtual extra point via mol2 round-trip).
    let mut ac_result = rst_antechamber::parameterize_sdf(
        borane_sdf,
        &rst_antechamber::AntechamberConfig {
            net_charge: 0,
            charge_method: ChargeMethod::Gasteiger,
            ..Default::default()
        },
    )
    .unwrap();
    ac_result.molecule.atoms[0].gaff2_type = "du".to_string();

    let direct_sys = System::from(&ac_result);
    let du_boron = &direct_sys.atoms[0];
    assert_eq!(du_boron.atom_type, "du");
    assert_eq!(du_boron.element, "B");
    assert_eq!(du_boron.atomic_number, 5);
    assert!((du_boron.mass - 10.811).abs() < 0.01);
}

#[test]
fn load_ligand_auto_applies_empirical_fallback_and_supports_opt_out() {
    let cases = [
        ("acetaminophen", 0),
        ("benzenesulfonamide", 0),
        ("methanesulfonamide", 0),
        ("indole", 0),
        ("pyridone_2", 0),
        ("guanidinium", 1),
        ("thiophene", 0),
    ];

    for (name, net_charge) in cases {
        let path = repo_file(&format!(
            "crates/antechamber/tests/fixtures/ligands/{name}.sdf"
        ));
        let mut builder = SystemBuilder::new();
        builder.load_gaff2().unwrap();
        let sys = builder
            .load_ligand_with_options(
                &path,
                &LigandOptions {
                    net_charge,
                    charge_method: ChargeMethod::Gasteiger,
                    optimize_geometry: false,
                    auto_fallback: true,
                    allow_attn: false,
                },
            )
            .unwrap_or_else(|e| panic!("[{name}] load_ligand failed: {e}"));
        let top = builder
            .parameterize(&sys, name)
            .unwrap_or_else(|e| panic!("[{name}] parameterize failed after auto-fallback: {e}"));
        assert_eq!(top.n_atoms(), sys.atoms.len());
    }

    // Opting out of auto_fallback leaves missing parameters un-estimated
    let path = repo_file("crates/antechamber/tests/fixtures/ligands/acetaminophen.sdf");
    let mut builder = SystemBuilder::new();
    builder.load_gaff2().unwrap();
    let sys = builder
        .load_ligand_with_options(
            &path,
            &LigandOptions {
                net_charge: 0,
                charge_method: ChargeMethod::Gasteiger,
                optimize_geometry: false,
                auto_fallback: false,
                allow_attn: false,
            },
        )
        .unwrap();
    assert!(
        builder.parameterize(&sys, "acetaminophen").is_err(),
        "Expected parameterize to fail for acetaminophen when auto_fallback=false"
    );

    // Loading a protein FF (ff19SB) before load_ligand() + load_gaff2() must still
    // use GAFF2 as the fallback base rather than failing with ATTN against ff19SB.
    let mut builder_prot = SystemBuilder::new();
    builder_prot.load_protein_ff19sb().unwrap();
    let sys_prot = builder_prot
        .load_ligand_with_options(
            &path,
            &LigandOptions {
                net_charge: 0,
                charge_method: ChargeMethod::Gasteiger,
                optimize_geometry: false,
                auto_fallback: true,
                allow_attn: false,
            },
        )
        .unwrap();
    builder_prot.load_gaff2().unwrap();
    let top_prot = builder_prot
        .parameterize(&sys_prot, "acetaminophen")
        .unwrap();
    assert_eq!(top_prot.n_atoms(), sys_prot.atoms.len());
}
