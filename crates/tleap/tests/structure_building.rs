//! Integration tests for #113:
//! - Custom covalent bonding (`add_bond`, `add_bond_by_name`, `add_bond_checked`)
//! - Missing atom & hydrogen geometric reconstruction + PDB atom-name aliasing
//! - Optional residue-renaming hook
//! - Opt-out automatic disulfide (`CYX`) detection (SSBOND and SG-SG distance)

use std::path::PathBuf;

use rst_minimize::{minimize, MinimizeConfig};
use rst_tleap::SystemBuilder;

fn peptide_pdb() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ff19sb_peptide/peptide.pdb")
}

#[test]
fn add_bond_validates_deduplicates_and_parameterizes() {
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    let mut sys = builder.load_pdb(&peptide_pdb()).unwrap();
    let orig_bonds = sys.bonds.len();
    let n_atoms = sys.n_atoms();

    // Error cases: out-of-bounds and self-bond.
    assert!(builder.add_bond(&mut sys, 0, n_atoms).is_err());
    assert!(builder.add_bond(&mut sys, 0, 0).is_err());
    assert!(builder
        .add_bond_by_name(&mut sys, 999, "C", 0, "N")
        .is_err());
    assert!(builder
        .add_bond_by_name(&mut sys, 0, "NOPE", 1, "N")
        .is_err());

    // Adding an already-existing bond is idempotent (no duplicate bond).
    let existing = sys.bonds[0];
    builder
        .add_bond(&mut sys, existing.atom1, existing.atom2)
        .unwrap();
    builder
        .add_bond(&mut sys, existing.atom2, existing.atom1)
        .unwrap();
    assert_eq!(sys.bonds.len(), orig_bonds);

    // Build a two-CYX peptide without auto-disulfide and manually bond SG-SG via add_bond_by_name.
    let dir = std::env::temp_dir().join(format!("rst_sb_bond_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cyx_pdb = dir.join("two_cyx.pdb");
    std::fs::write(
        &cyx_pdb,
        "\
ATOM      1  N   CYX A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  CYX A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   CYX A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   CYX A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  CYX A   1       1.986  -0.760  -1.217  1.00  0.00           C
ATOM      6  SG  CYX A   1       1.500  -2.500  -1.200  1.00  0.00           S
ATOM      7  H1  CYX A   1      -0.300   0.950   0.000  1.00  0.00           H
ATOM      8  H2  CYX A   1      -0.300  -0.500   0.800  1.00  0.00           H
ATOM      9  H3  CYX A   1      -0.300  -0.500  -0.800  1.00  0.00           H
ATOM     10  HA  CYX A   1       1.800  -0.500   0.900  1.00  0.00           H
ATOM     11  HB2 CYX A   1       3.070  -0.700  -1.200  1.00  0.00           H
ATOM     12  HB3 CYX A   1       1.650  -0.300  -2.150  1.00  0.00           H
ATOM     13  N   CYX A   2       3.326   1.550   0.000  1.00  0.00           N
ATOM     14  CA  CYX A   2       4.010   2.830   0.000  1.00  0.00           C
ATOM     15  C   CYX A   2       5.510   2.600   0.000  1.00  0.00           C
ATOM     16  O   CYX A   2       6.050   1.500   0.000  1.00  0.00           O
ATOM     17  OXT CYX A   2       6.200   3.650   0.000  1.00  0.00           O
ATOM     18  CB  CYX A   2       3.600   3.600  -1.250  1.00  0.00           C
ATOM     19  SG  CYX A   2       3.500  -2.500  -1.200  1.00  0.00           S
ATOM     20  H   CYX A   2       3.850   0.700   0.000  1.00  0.00           H
ATOM     21  HA  CYX A   2       3.700   3.400   0.900  1.00  0.00           H
ATOM     22  HB2 CYX A   2       2.550   3.850  -1.200  1.00  0.00           H
ATOM     23  HB3 CYX A   2       4.150   4.540  -1.250  1.00  0.00           H
END
",
    )
    .unwrap();

    builder.set_auto_detect_disulfides(false);
    let mut cyx_sys = builder.load_pdb(&cyx_pdb).unwrap();
    let before_bonds = cyx_sys.bonds.len();
    builder
        .add_bond_by_name(&mut cyx_sys, 0, "SG", 1, "SG")
        .unwrap();
    assert_eq!(cyx_sys.bonds.len(), before_bonds + 1);

    let top = builder.parameterize(&cyx_sys, "cyx_manual").unwrap();
    let sg1 = cyx_sys.atoms.iter().position(|a| a.name == "SG").unwrap();
    let sg2 = cyx_sys.atoms.iter().rposition(|a| a.name == "SG").unwrap();
    assert!(
        top.bonds()
            .iter()
            .any(|b| (b.i == sg1 && b.j == sg2) || (b.i == sg2 && b.j == sg1)),
        "parameterized topology should contain the manual SG-SG bond"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn assert_reasonable_bond_lengths(sys: &rst_tleap::System) {
    for bond in &sys.bonds {
        let a = &sys.atoms[bond.atom1];
        let b = &sys.atoms[bond.atom2];
        // Skip virtual sites (EPW) which have very short O-EP distances (~0.15 Å).
        if a.atomic_number == 0 || b.atomic_number == 0 {
            continue;
        }
        let d = dist(a.position, b.position);
        assert!(
            d.is_finite() && (0.80..=2.25).contains(&d),
            "unreasonable bond length {d:.3} Å between {}({}) and {}({})",
            a.name,
            bond.atom1,
            b.name,
            bond.atom2
        );
    }
}

#[test]
fn reconstructs_stripped_hydrogens_and_minimizes_cleanly() {
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();

    let full_sys = builder.load_pdb(&peptide_pdb()).unwrap();

    // Strip all hydrogen lines from peptide.pdb.
    let pdb_text = std::fs::read_to_string(peptide_pdb()).unwrap();
    let stripped: String = pdb_text
        .lines()
        .filter(|line| {
            if !(line.starts_with("ATOM  ") || line.starts_with("HETATM")) {
                return true;
            }
            let name = line.get(12..16).unwrap_or("").trim();
            let elem = line.get(76..78).unwrap_or("").trim();
            elem != "H"
                && !name.starts_with('H')
                && !name
                    .chars()
                    .nth(1)
                    .is_some_and(|c| c == 'H' && name.starts_with(|d: char| d.is_ascii_digit()))
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";

    let dir = std::env::temp_dir().join(format!("rst_sb_noh_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let stripped_path = dir.join("stripped.pdb");
    std::fs::write(&stripped_path, &stripped).unwrap();

    let rebuilt = builder.load_pdb(&stripped_path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(rebuilt.n_atoms(), full_sys.n_atoms());
    assert_eq!(rebuilt.n_residues(), full_sys.n_residues());
    assert_eq!(rebuilt.bonds.len(), full_sys.bonds.len());
    assert!((rebuilt.total_charge() - full_sys.total_charge()).abs() < 1e-4);
    assert_reasonable_bond_lengths(&rebuilt);

    let top = builder.parameterize(&rebuilt, "rebuilt_peptide").unwrap();
    let coords = rebuilt.positions();
    let start = minimize(
        &top,
        &coords,
        None,
        &MinimizeConfig {
            max_cycles: 0,
            cutoff: 999.0,
            ..Default::default()
        },
    )
    .unwrap();
    let end = minimize(
        &top,
        &coords,
        None,
        &MinimizeConfig {
            max_cycles: 100,
            cutoff: 999.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(start.final_energy.is_finite());
    assert!(end.final_energy.is_finite());
    assert!(
        end.final_energy < start.final_energy,
        "expected minimization energy drop: start={}, end={}",
        start.final_energy,
        end.final_energy
    );
}

#[test]
fn reconstructs_missing_sidechain_heavy_atoms_and_terminal_oxt() {
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();

    // ALA-LYS-GLY with missing sidechain (LYS missing CG, CD, CE, NZ), missing OXT, and no hydrogens.
    let pdb_text = "\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.217  1.00  0.00           C
ATOM      6  N   LYS A   2       3.326   1.550   0.000  1.00  0.00           N
ATOM      7  CA  LYS A   2       4.010   2.830   0.000  1.00  0.00           C
ATOM      8  C   LYS A   2       5.510   2.600   0.000  1.00  0.00           C
ATOM      9  O   LYS A   2       6.050   1.500   0.000  1.00  0.00           O
ATOM     10  CB  LYS A   2       3.550   3.650  -1.210  1.00  0.00           C
ATOM     11  N   GLY A   3       6.180   3.740   0.000  1.00  0.00           N
ATOM     12  CA  GLY A   3       7.620   3.800   0.000  1.00  0.00           C
ATOM     13  C   GLY A   3       8.200   5.200   0.000  1.00  0.00           C
ATOM     14  O   GLY A   3       7.500   6.200   0.000  1.00  0.00           O
END
";
    let dir = std::env::temp_dir().join(format!("rst_sb_sc_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("missing_sc.pdb");
    std::fs::write(&path, pdb_text).unwrap();

    let sys = builder.load_pdb(&path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    // NALA (12) + LYS (22) + CGLY (8) = 42 atoms.
    assert_eq!(sys.n_atoms(), 42);
    assert!((sys.total_charge() - 1.0).abs() < 1e-4);

    // Verify LYS sidechain heavy atoms and C-terminal OXT were built.
    for name in ["CG", "CD", "CE", "NZ"] {
        assert!(sys.find_atom(1, name).is_ok(), "missing rebuilt LYS {name}");
    }
    assert!(sys.find_atom(2, "OXT").is_ok(), "missing rebuilt CGLY OXT");
    for name in ["H1", "H2", "H3"] {
        assert!(
            sys.find_atom(0, name).is_ok(),
            "missing rebuilt NALA {name}"
        );
    }

    assert_reasonable_bond_lengths(&sys);

    let top = builder.parameterize(&sys, "missing_sc").unwrap();
    let res = minimize(
        &top,
        &sys.positions(),
        None,
        &MinimizeConfig {
            max_cycles: 100,
            cutoff: 999.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(res.final_energy.is_finite());
}

#[test]
fn normalizes_standard_pdb_atom_name_aliases() {
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    builder.load_water_tip3p().unwrap();

    // Uses HT1/HT2/HT3, HN, ILE CD1, SER 1HB/2HB, CGLY OT1/OT2, and water OW/HW1/HW2.
    let pdb_text = "\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  HT1 ALA A   1      -0.300   0.950   0.000  1.00  0.00           H
ATOM      3  HT2 ALA A   1      -0.300  -0.500   0.800  1.00  0.00           H
ATOM      4  HT3 ALA A   1      -0.300  -0.500  -0.800  1.00  0.00           H
ATOM      5  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      6  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      7  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      8  CB  ALA A   1       1.986  -0.760  -1.217  1.00  0.00           C
ATOM      9  N   ILE A   2       3.326   1.550   0.000  1.00  0.00           N
ATOM     10  HN  ILE A   2       3.850   0.700   0.000  1.00  0.00           H
ATOM     11  CA  ILE A   2       4.010   2.830   0.000  1.00  0.00           C
ATOM     12  C   ILE A   2       5.510   2.600   0.000  1.00  0.00           C
ATOM     13  O   ILE A   2       6.050   1.500   0.000  1.00  0.00           O
ATOM     14  CB  ILE A   2       3.550   3.650  -1.210  1.00  0.00           C
ATOM     15  CG1 ILE A   2       4.100   5.070  -1.200  1.00  0.00           C
ATOM     16  CG2 ILE A   2       2.030   3.680  -1.250  1.00  0.00           C
ATOM     17  CD  ILE A   2       3.600   5.850  -2.400  1.00  0.00           C
ATOM     18  N   SER A   3       6.180   3.740   0.000  1.00  0.00           N
ATOM     19  CA  SER A   3       7.620   3.800   0.000  1.00  0.00           C
ATOM     20  C   SER A   3       8.200   5.200   0.000  1.00  0.00           C
ATOM     21  OT1 SER A   3       7.500   6.200   0.000  1.00  0.00           O
ATOM     22  OT2 SER A   3       9.450   5.250   0.000  1.00  0.00           O
ATOM     23  CB  SER A   3       8.150   3.000  -1.200  1.00  0.00           C
ATOM     24 1HB  SER A   3       9.230   3.000  -1.200  1.00  0.00           H
ATOM     25 2HB  SER A   3       7.800   1.970  -1.150  1.00  0.00           H
ATOM     26  OG  SER A   3       7.700   3.600  -2.400  1.00  0.00           O
TER
HETATM   27  OW  HOH A 100      20.000   0.000   0.000  1.00  0.00           O
HETATM   28  HW1 HOH A 100      20.757   0.586   0.000  1.00  0.00           H
HETATM   29  HW2 HOH A 100      20.757  -0.586   0.000  1.00  0.00           H
END
";
    let dir = std::env::temp_dir().join(format!("rst_sb_alias_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("aliases.pdb");
    std::fs::write(&path, pdb_text).unwrap();

    let sys = builder.load_pdb(&path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    // NALA (12) + ILE (19) + CSER (12) + TP3 (3) = 46 atoms (no duplicates from aliases).
    assert_eq!(sys.n_atoms(), 46);
    assert!(sys.find_atom(0, "H1").is_ok());
    assert!(sys.find_atom(1, "H").is_ok());
    // ILE CD should have been aliased to CD1 (amino19.lib) with preserved coordinates.
    let cd_idx = sys.find_atom(1, "CD1").unwrap();
    assert!((sys.atoms[cd_idx].position[0] - 3.600).abs() < 1e-6);
    // CSER OT1/OT2 -> O/OXT, 1HB/2HB -> HB2/HB3.
    assert!(sys.find_atom(2, "O").is_ok());
    assert!(sys.find_atom(2, "OXT").is_ok());
    assert!(sys.find_atom(2, "HB2").is_ok());
    assert!(sys.find_atom(2, "HB3").is_ok());
    // Water OW/HW1/HW2 -> O/H1/H2.
    assert!(sys.find_atom(3, "O").is_ok());
    assert!(sys.find_atom(3, "H1").is_ok());
    assert!(sys.find_atom(3, "H2").is_ok());

    builder.parameterize(&sys, "aliases").unwrap();
}

#[test]
fn non_methylene_hydrogen_is_not_shifted_onto_different_atom() {
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();

    // HIS (mapped to HIE, which has HD2 and HE2, no HD1/HD3) with HD1 appearing
    // before HD2: HD1 must NOT be shifted onto HD2.
    let pdb_text = "\
ATOM      1  N   HIS A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  HIS A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   HIS A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   HIS A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  HIS A   1       1.986  -0.760  -1.217  1.00  0.00           C
ATOM      6  CG  HIS A   1       1.500  -2.180  -1.200  1.00  0.00           C
ATOM      7  ND1 HIS A   1       0.200  -2.550  -1.350  1.00  0.00           N
ATOM      8  HD1 HIS A   1      -0.500  -1.850  -1.500  1.00  0.00           H
ATOM      9  CD2 HIS A   1       2.200  -3.350  -1.050  1.00  0.00           C
ATOM     10  HD2 HIS A   1       3.250  -3.450  -0.900  1.00  0.00           H
ATOM     11  CE1 HIS A   1       0.120  -3.880  -1.300  1.00  0.00           C
ATOM     12  NE2 HIS A   1       1.320  -4.400  -1.100  1.00  0.00           N
END
";
    let dir = std::env::temp_dir().join(format!("rst_sb_his_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("his_hd1.pdb");
    std::fs::write(&path, pdb_text).unwrap();

    let sys = builder.load_pdb(&path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let hd2_idx = sys.find_atom(0, "HD2").unwrap();
    assert!(
        (sys.atoms[hd2_idx].position[0] - 3.250).abs() < 1e-6,
        "HD2 must retain its own coordinate (3.250), not HD1's (-0.500): {:?}",
        sys.atoms[hd2_idx].position
    );
}

#[test]
fn reconstructs_missing_hydrogens_from_mmcif() {
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();

    let cif_text = "\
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
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N  . ALA A 1 ? 0.000 0.000  0.000 1.00 0.00 1 A 1
ATOM 2 C CA . ALA A 1 ? 1.458 0.000  0.000 1.00 0.00 1 A 1
ATOM 3 C C  . ALA A 1 ? 2.009 1.420  0.000 1.00 0.00 1 A 1
ATOM 4 O O  . ALA A 1 ? 1.251 2.390  0.000 1.00 0.00 1 A 1
ATOM 5 C CB . ALA A 1 ? 1.986 -0.760 -1.217 1.00 0.00 1 A 1
ATOM 6 N N  . GLY A 2 ? 3.326 1.550  0.000 1.00 0.00 2 A 1
ATOM 7 C CA . GLY A 2 ? 4.010 2.830  0.000 1.00 0.00 2 A 1
ATOM 8 C C  . GLY A 2 ? 5.510 2.600  0.000 1.00 0.00 2 A 1
ATOM 9 O O  . GLY A 2 ? 6.050 1.500  0.000 1.00 0.00 2 A 1
";
    let dir = std::env::temp_dir().join(format!("rst_sb_cif_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("dipeptide.cif");
    std::fs::write(&path, cif_text).unwrap();

    let sys = builder.load_mmcif(&path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    // NALA (12) + CGLY (8) = 20 atoms.
    assert_eq!(sys.n_atoms(), 20);
    assert!(sys.find_atom(1, "OXT").is_ok());
    assert_reasonable_bond_lengths(&sys);
    builder.parameterize(&sys, "cif_rebuilt").unwrap();
}

#[test]
fn residue_renamer_hook_assigns_protonation_states() {
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();

    let pdb_text = "\
ATOM      1  N   HIS A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  HIS A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   HIS A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   HIS A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  HIS A   1       1.986  -0.760  -1.217  1.00  0.00           C
ATOM      6  N   ASP A   2       3.326   1.550   0.000  1.00  0.00           N
ATOM      7  CA  ASP A   2       4.010   2.830   0.000  1.00  0.00           C
ATOM      8  C   ASP A   2       5.510   2.600   0.000  1.00  0.00           C
ATOM      9  O   ASP A   2       6.050   1.500   0.000  1.00  0.00           O
ATOM     10  CB  ASP A   2       3.550   3.650  -1.210  1.00  0.00           C
ATOM     11  N   ALA A   3       6.180   3.740   0.000  1.00  0.00           N
ATOM     12  CA  ALA A   3       7.620   3.800   0.000  1.00  0.00           C
ATOM     13  C   ALA A   3       8.200   5.200   0.000  1.00  0.00           C
ATOM     14  O   ALA A   3       7.500   6.200   0.000  1.00  0.00           O
END
";
    let dir = std::env::temp_dir().join(format!("rst_sb_ren_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("prot.pdb");
    std::fs::write(&path, pdb_text).unwrap();

    let sys = builder
        .load_pdb_with_renamer(&path, |chain, seq, name| match (chain, seq, name) {
            ('A', 1, "HIS") => Some("HIP".to_string()),
            ('A', 2, "ASP") => Some("ASH".to_string()),
            _ => None,
        })
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let names: Vec<&str> = sys.residues.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, vec!["NHIP", "ASH", "CALA"]);
    // NHIP has both HD1 and HE2; ASH has HD2.
    assert!(sys.find_atom(0, "HD1").is_ok());
    assert!(sys.find_atom(0, "HE2").is_ok());
    assert!(sys.find_atom(1, "HD2").is_ok());
    // NHIP (+2) + ASH (0) + CALA (-1) = +1.0.
    assert!((sys.total_charge() - 1.0).abs() < 1e-4);
    builder.parameterize(&sys, "renamed").unwrap();
}

#[test]
fn auto_detects_disulfide_from_ssbond_record() {
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();

    // SG-SG distance is 2.60 Å (> 2.5 Å) so detection comes specifically from SSBOND.
    let pdb_text = "\
SSBOND   1 CYS A    1    CYS A    3                          1555   1555  2.60
ATOM      1  N   CYS A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  CYS A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   CYS A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   CYS A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  CYS A   1       1.986  -0.760  -1.217  1.00  0.00           C
ATOM      6  SG  CYS A   1       1.500  -2.500  -1.200  1.00  0.00           S
ATOM      7  HG  CYS A   1       2.500  -3.000  -1.200  1.00  0.00           H
ATOM      8  N   ALA A   2       3.326   1.550   0.000  1.00  0.00           N
ATOM      9  CA  ALA A   2       4.010   2.830   0.000  1.00  0.00           C
ATOM     10  C   ALA A   2       5.510   2.600   0.000  1.00  0.00           C
ATOM     11  O   ALA A   2       6.050   1.500   0.000  1.00  0.00           O
ATOM     12  CB  ALA A   2       3.550   3.650  -1.210  1.00  0.00           C
ATOM     13  N   CYS A   3       6.180   3.740   0.000  1.00  0.00           N
ATOM     14  CA  CYS A   3       7.620   3.800   0.000  1.00  0.00           C
ATOM     15  C   CYS A   3       8.200   5.200   0.000  1.00  0.00           C
ATOM     16  O   CYS A   3       7.500   6.200   0.000  1.00  0.00           O
ATOM     17  CB  CYS A   3       4.500  -0.900  -1.200  1.00  0.00           C
ATOM     18  SG  CYS A   3       4.100  -2.500  -1.200  1.00  0.00           S
ATOM     19  HG  CYS A   3       4.800  -3.200  -1.200  1.00  0.00           H
END
";
    let dir = std::env::temp_dir().join(format!("rst_sb_ss_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ssbond.pdb");
    std::fs::write(&path, pdb_text).unwrap();

    let sys = builder.load_pdb(&path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let names: Vec<&str> = sys.residues.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, vec!["NCYX", "ALA", "CCYX"]);
    assert!(
        sys.find_atom(0, "HG").is_err(),
        "HG must be dropped on NCYX"
    );
    assert!(
        sys.find_atom(2, "HG").is_err(),
        "HG must be dropped on CCYX"
    );

    let sg1 = sys.find_atom(0, "SG").unwrap();
    let sg2 = sys.find_atom(2, "SG").unwrap();
    assert!(sys
        .bonds
        .iter()
        .any(|b| (b.atom1 == sg1 && b.atom2 == sg2) || (b.atom1 == sg2 && b.atom2 == sg1)));

    builder.parameterize(&sys, "ssbond").unwrap();
}

#[test]
fn auto_detects_disulfide_from_sg_distance_and_supports_opt_out() {
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();

    // No SSBOND record; SG-SG distance = 2.05 Å (< 2.5 Å).
    let close_pdb = "\
ATOM      1  N   CYS A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  CYS A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   CYS A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   CYS A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  CYS A   1       1.986  -0.760  -1.217  1.00  0.00           C
ATOM      6  SG  CYS A   1       1.500  -2.500  -1.200  1.00  0.00           S
ATOM      7  HG  CYS A   1       2.500  -3.000  -1.200  1.00  0.00           H
ATOM      8  N   ALA A   2       3.326   1.550   0.000  1.00  0.00           N
ATOM      9  CA  ALA A   2       4.010   2.830   0.000  1.00  0.00           C
ATOM     10  C   ALA A   2       5.510   2.600   0.000  1.00  0.00           C
ATOM     11  O   ALA A   2       6.050   1.500   0.000  1.00  0.00           O
ATOM     12  CB  ALA A   2       3.550   3.650  -1.210  1.00  0.00           C
ATOM     13  N   CYS A   3       6.180   3.740   0.000  1.00  0.00           N
ATOM     14  CA  CYS A   3       7.620   3.800   0.000  1.00  0.00           C
ATOM     15  C   CYS A   3       8.200   5.200   0.000  1.00  0.00           C
ATOM     16  O   CYS A   3       7.500   6.200   0.000  1.00  0.00           O
ATOM     17  CB  CYS A   3       4.000  -0.900  -1.200  1.00  0.00           C
ATOM     18  SG  CYS A   3       3.550  -2.500  -1.200  1.00  0.00           S
ATOM     19  HG  CYS A   3       4.200  -3.200  -1.200  1.00  0.00           H
END
";
    let dir = std::env::temp_dir().join(format!("rst_sb_ssdist_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("close_cys.pdb");
    std::fs::write(&path, close_pdb).unwrap();

    // Default: auto-detect enabled.
    assert!(builder.auto_detect_disulfides());
    let auto_sys = builder.load_pdb(&path).unwrap();
    let names: Vec<&str> = auto_sys.residues.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, vec!["NCYX", "ALA", "CCYX"]);
    let sg1 = auto_sys.find_atom(0, "SG").unwrap();
    let sg2 = auto_sys.find_atom(2, "SG").unwrap();
    assert!(auto_sys
        .bonds
        .iter()
        .any(|b| (b.atom1 == sg1 && b.atom2 == sg2) || (b.atom1 == sg2 && b.atom2 == sg1)));

    // Opt-out: auto-detect disabled.
    builder.set_auto_detect_disulfides(false);
    assert!(!builder.auto_detect_disulfides());
    let optout_sys = builder.load_pdb(&path).unwrap();
    let names_off: Vec<&str> = optout_sys
        .residues
        .iter()
        .map(|r| r.name.as_str())
        .collect();
    assert_eq!(names_off, vec!["NCYS", "ALA", "CCYS"]);
    assert!(optout_sys.find_atom(0, "HG").is_ok());
    assert!(optout_sys.find_atom(2, "HG").is_ok());
    let sg1_off = optout_sys.find_atom(0, "SG").unwrap();
    let sg2_off = optout_sys.find_atom(2, "SG").unwrap();
    assert!(!optout_sys.bonds.iter().any(|b| {
        (b.atom1 == sg1_off && b.atom2 == sg2_off) || (b.atom1 == sg2_off && b.atom2 == sg1_off)
    }));

    let _ = std::fs::remove_dir_all(&dir);
}
