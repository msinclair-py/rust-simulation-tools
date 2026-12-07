//! Integration tests for unified PDB and mmCIF structure loading,
//! polymer-chain segmentation (`TER` and non-polymer boundaries),
//! terminal template mapping, and crystallographic unit cells.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use rst_tleap::SystemBuilder;

fn write_temp_file(prefix: &str, ext: &str, content: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "rst_tleap_{prefix}_{}_{id}.{ext}",
        std::process::id()
    ));
    std::fs::write(&path, content).expect("write temp fixture");
    path
}

const PDB_TER_SAME_CHAIN: &str = "\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  N   GLY A   2       3.320   1.500   0.000  1.00  0.00           N
ATOM      6  CA  GLY A   2       3.950   2.810   0.000  1.00  0.00           C
ATOM      7  C   GLY A   2       5.460   2.750   0.000  1.00  0.00           C
ATOM      8  O   GLY A   2       6.100   1.700   0.000  1.00  0.00           O
ATOM      9  OXT GLY A   2       6.000   3.850   0.000  1.00  0.00           O
TER
ATOM     10  N   ALA A   3      10.000   0.000   0.000  1.00  0.00           N
ATOM     11  CA  ALA A   3      11.458   0.000   0.000  1.00  0.00           C
ATOM     12  C   ALA A   3      12.009   1.420   0.000  1.00  0.00           C
ATOM     13  O   ALA A   3      11.251   2.390   0.000  1.00  0.00           O
ATOM     14  N   GLY A   4      13.320   1.500   0.000  1.00  0.00           N
ATOM     15  CA  GLY A   4      13.950   2.810   0.000  1.00  0.00           C
ATOM     16  C   GLY A   4      15.460   2.750   0.000  1.00  0.00           C
ATOM     17  O   GLY A   4      16.100   1.700   0.000  1.00  0.00           O
ATOM     18  OXT GLY A   4      16.000   3.850   0.000  1.00  0.00           O
END
";

#[test]
fn pdb_ter_splits_polymer_chains_sharing_chain_id() {
    let path = write_temp_file("ter_same_chain", "pdb", PDB_TER_SAME_CHAIN);
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();

    let system = builder.load_pdb(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    let res_names: Vec<&str> = system.residues.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(res_names, vec!["NALA", "CGLY", "NALA", "CGLY"]);

    // Exactly two polymer molecules (no peptide bond across TER).
    let molecules = system.find_molecules();
    assert_eq!(molecules.len(), 2);
}

const PDB_TRAILING_WATER_AND_LIGAND: &str = "\
CRYST1   40.000   45.000   50.000  90.00  95.00  90.00 P 1           1
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  N   GLY A   2       3.320   1.500   0.000  1.00  0.00           N
ATOM      6  CA  GLY A   2       3.950   2.810   0.000  1.00  0.00           C
ATOM      7  C   GLY A   2       5.460   2.750   0.000  1.00  0.00           C
ATOM      8  O   GLY A   2       6.100   1.700   0.000  1.00  0.00           O
ATOM      9  OXT GLY A   2       6.000   3.850   0.000  1.00  0.00           O
HETATM   10  C1  LIG A 100      12.000   0.000   0.000  1.00  0.00           C
HETATM   11  O   HOH A 201      15.000   0.000   0.000  1.00  0.00           O
HETATM   12  H1  HOH A 201      15.800   0.500   0.000  1.00  0.00           H
HETATM   13  H2  HOH A 201      15.800  -0.500   0.000  1.00  0.00           H
END
";

#[test]
fn pdb_trailing_waters_and_ligand_do_not_suppress_c_terminal_cap() {
    let path = write_temp_file("trailing_water_lig", "pdb", PDB_TRAILING_WATER_AND_LIGAND);
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    builder.load_water_opc().unwrap();

    let system = builder.load_pdb(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    let res_names: Vec<&str> = system.residues.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(res_names, vec!["NALA", "CGLY", "LIG", "HOH"]);

    assert_eq!(system.box_dimensions, Some([40.0, 45.0, 50.0]));
    assert_eq!(system.box_angles, Some([90.0, 95.0, 90.0]));

    // Three separate molecules: dipeptide, ligand, water (no inter-residue bond to LIG or HOH).
    let molecules = system.find_molecules();
    assert_eq!(molecules.len(), 3);
}

const MMCIF_WITH_CELL_AND_TRAILING_WATER: &str = "\
data_test
_cell.entry_id    TEST
_cell.length_a    40.000
_cell.length_b    45.000
_cell.length_c    50.000
_cell.angle_alpha 90.00
_cell.angle_beta  95.00
_cell.angle_gamma 90.00
#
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
ATOM   1  N N   . ALA A 1 ?  0.000  0.000 0.000 1.00 0.00 1   A 1
ATOM   2  C CA  . ALA A 1 ?  1.458  0.000 0.000 1.00 0.00 1   A 1
ATOM   3  C C   . ALA A 1 ?  2.009  1.420 0.000 1.00 0.00 1   A 1
ATOM   4  O O   . ALA A 1 ?  1.251  2.390 0.000 1.00 0.00 1   A 1
ATOM   5  N N   . GLY A 2 ?  3.320  1.500 0.000 1.00 0.00 2   A 1
ATOM   6  C CA  . GLY A 2 ?  3.950  2.810 0.000 1.00 0.00 2   A 1
ATOM   7  C C   . GLY A 2 ?  5.460  2.750 0.000 1.00 0.00 2   A 1
ATOM   8  O O   . GLY A 2 ?  6.100  1.700 0.000 1.00 0.00 2   A 1
ATOM   9  O OXT . GLY A 2 ?  6.000  3.850 0.000 1.00 0.00 2   A 1
HETATM 10 C C1  . LIG B . ? 12.000  0.000 0.000 1.00 0.00 100 A 1
HETATM 11 O O   . HOH C . ? 15.000  0.000 0.000 1.00 0.00 201 A 1
HETATM 12 H H1  . HOH C . ? 15.800  0.500 0.000 1.00 0.00 201 A 1
HETATM 13 H H2  . HOH C . ? 15.800 -0.500 0.000 1.00 0.00 201 A 1
";

#[test]
fn mmcif_loads_unit_cell_and_matches_pdb_polymer_hierarchy() {
    let pdb_path = write_temp_file("equiv", "pdb", PDB_TRAILING_WATER_AND_LIGAND);
    let cif_path = write_temp_file("equiv", "cif", MMCIF_WITH_CELL_AND_TRAILING_WATER);

    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    builder.load_water_opc().unwrap();

    let pdb_sys = builder.load_pdb(&pdb_path).unwrap();
    let cif_sys = builder.load_mmcif(&cif_path).unwrap();
    let _ = std::fs::remove_file(&pdb_path);
    let _ = std::fs::remove_file(&cif_path);

    assert_eq!(cif_sys.box_dimensions, Some([40.0, 45.0, 50.0]));
    assert_eq!(cif_sys.box_angles, Some([90.0, 95.0, 90.0]));

    let pdb_res: Vec<&str> = pdb_sys.residues.iter().map(|r| r.name.as_str()).collect();
    let cif_res: Vec<&str> = cif_sys.residues.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(cif_res, vec!["NALA", "CGLY", "LIG", "HOH"]);
    assert_eq!(cif_res, pdb_res);
    assert_eq!(cif_sys.bonds, pdb_sys.bonds);
}

const MINI_DNA_LIB: &str = r#"!!index array str
 "DA"
 "DA5"
 "DA3"
!entry.DA.unit.atoms table  str name  str type  int typex  int resx  int flags  int seq  int elmnt  dbl chg
 "P" "P" 0 1 131072 1 15 1.1659
 "O3'" "OS" 0 1 131072 2 8 -0.5232
!entry.DA.unit.connect array int
 1
 2
!entry.DA.unit.connectivity table  int atom1x  int atom2x  int flags
 1 2 1
!entry.DA.unit.residues table  str name  int seq  int childseq  int startatomx  str restype  int imagingx
 "DA" 1 3 1 "n" 0
!entry.DA5.unit.atoms table  str name  str type  int typex  int resx  int flags  int seq  int elmnt  dbl chg
 "O5'" "OH" 0 1 131072 1 8 -0.6318
 "O3'" "OS" 0 1 131072 2 8 -0.5232
!entry.DA5.unit.connect array int
 0
 2
!entry.DA5.unit.connectivity table  int atom1x  int atom2x  int flags
 1 2 1
!entry.DA5.unit.residues table  str name  int seq  int childseq  int startatomx  str restype  int imagingx
 "DA5" 1 3 1 "n" 0
!entry.DA3.unit.atoms table  str name  str type  int typex  int resx  int flags  int seq  int elmnt  dbl chg
 "P" "P" 0 1 131072 1 15 1.1659
 "O3'" "OH" 0 1 131072 2 8 -0.6549
!entry.DA3.unit.connect array int
 1
 0
!entry.DA3.unit.connectivity table  int atom1x  int atom2x  int flags
 1 2 1
!entry.DA3.unit.residues table  str name  int seq  int childseq  int startatomx  str restype  int imagingx
 "DA3" 1 3 1 "n" 0
"#;

const PDB_DNA_WITH_WATER: &str = "\
ATOM      1  O5'  DA A   1       0.000   0.000   0.000  1.00  0.00           O
ATOM      2  O3'  DA A   1       1.500   0.000   0.000  1.00  0.00           O
ATOM      3  P    DA A   2       3.000   0.000   0.000  1.00  0.00           P
ATOM      4  O3'  DA A   2       4.500   0.000   0.000  1.00  0.00           O
ATOM      5  P    DA A   3       6.000   0.000   0.000  1.00  0.00           P
ATOM      6  O3'  DA A   3       7.500   0.000   0.000  1.00  0.00           O
HETATM    7  O   HOH A 100      20.000   0.000   0.000  1.00  0.00           O
END
";

#[test]
fn nucleic_acid_five_and_three_prime_terminals_with_trailing_water() {
    let lib_path = write_temp_file("mini_dna", "lib", MINI_DNA_LIB);
    let pdb_path = write_temp_file("dna_water", "pdb", PDB_DNA_WITH_WATER);

    let mut builder = SystemBuilder::new();
    builder.load_water_opc().unwrap();
    builder.load_custom_lib(&lib_path).unwrap();

    let system = builder.load_pdb(&pdb_path).unwrap();
    let _ = std::fs::remove_file(&lib_path);
    let _ = std::fs::remove_file(&pdb_path);

    let res_names: Vec<&str> = system.residues.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(res_names, vec!["DA5", "DA", "DA3", "HOH"]);

    // Two molecules: the 3-nucleotide DNA strand (bonded via O3'-P) and the water.
    let molecules = system.find_molecules();
    assert_eq!(molecules.len(), 2);
}
