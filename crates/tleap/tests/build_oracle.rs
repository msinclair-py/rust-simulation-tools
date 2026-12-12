//! Differential AmberTools oracle tests (ADR-0003) for #113:
//! - Stripped-hydrogen PDB reconstruction vs `tleap` + `sander`
//! - Missing sidechain heavy atoms + terminal `OXT` reconstruction vs `tleap` + `sander`
//! - Automatic `CYX` disulfide detection (`SSBOND` and `SG`–`SG < 2.5 Å`) vs `tleap` + `sander`
//! - Explicit `add_bond_by_name` covalent link vs `tleap` `bond` + `sander`
//!
//! Skips cleanly when `tleap`/`sander` are not on `PATH`, unless
//! `RST_REQUIRE_AMBERTOOLS` is set.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use rst_core::amber::inpcrd::write_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::amber::prmtop_writer::write_prmtop;
use rst_tleap::SystemBuilder;

type Energies = BTreeMap<String, f64>;

fn find_ambertool(name: &str) -> Option<PathBuf> {
    let found = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(name))
            .find(|p| p.is_file())
    });
    if found.is_none() {
        assert!(
            std::env::var_os("RST_REQUIRE_AMBERTOOLS").is_none(),
            "RST_REQUIRE_AMBERTOOLS is set but {name} is not on PATH"
        );
        eprintln!("skipping: {name} not on PATH (AmberTools not installed)");
    }
    found
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rst_build_oracle_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_tleap(tleap: &Path, dir: &Path, script: &str) {
    std::fs::write(dir.join("leap.in"), script).unwrap();
    let out = Command::new(tleap)
        .current_dir(dir)
        .args(["-f", "leap.in"])
        .output()
        .expect("run tleap");
    assert!(
        out.status.success(),
        "tleap failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

fn run_sander_job(
    sander: &Path,
    dir: &Path,
    in_name: &str,
    in_content: &str,
    out_file: &str,
    prmtop: &str,
    inpcrd: &str,
) -> Energies {
    std::fs::write(dir.join(in_name), in_content).unwrap();
    let status = Command::new(sander)
        .current_dir(dir)
        .args([
            "-O", "-i", in_name, "-p", prmtop, "-c", inpcrd, "-o", out_file,
        ])
        .status()
        .expect("run sander");
    let text = std::fs::read_to_string(dir.join(out_file)).unwrap_or_default();
    assert!(status.success(), "sander failed on {prmtop}:\n{text}");
    parse_energies(&text)
}

fn run_sander_sp(sander: &Path, dir: &Path, prmtop: &str, inpcrd: &str) -> Energies {
    let sp_in = "single point\n &cntrl\n  imin=1, maxcyc=0, ntb=0, igb=0, cut=999.0,\n /\n";
    run_sander_job(
        sander,
        dir,
        "sp.in",
        sp_in,
        &format!("sp_{prmtop}.out"),
        prmtop,
        inpcrd,
    )
}

fn run_sander_min(sander: &Path, dir: &Path, prmtop: &str, inpcrd: &str) {
    let min_in = "minimize\n &cntrl\n  imin=1, maxcyc=50, ncyc=25, ntb=0, igb=0, cut=999.0,\n /\n";
    let final_e = run_sander_job(
        sander,
        dir,
        "min.in",
        min_in,
        &format!("min_{prmtop}.out"),
        prmtop,
        inpcrd,
    );
    assert!(
        final_e.values().all(|v| v.is_finite()),
        "non-finite energy after sander minimization: {final_e:?}"
    );
}

fn parse_energies(text: &str) -> Energies {
    let start = text
        .rfind("NSTEP       ENERGY")
        .expect("sander energy block");
    let lines: Vec<&str> = text[start..]
        .lines()
        .skip(3)
        .take_while(|l| !l.trim().is_empty())
        .collect();
    let mut energies = Energies::new();
    for line in lines {
        let parts: Vec<&str> = line.split('=').collect();
        let mut name = parts[0].trim().to_string();
        for part in &parts[1..] {
            let mut words = part.split_whitespace();
            let value = words.next().expect("value after '='");
            energies.insert(name, value.parse().expect("numeric energy"));
            name = words.collect::<Vec<_>>().join(" ");
        }
    }
    energies
}

fn assert_energies_match(label: &str, ours: &Energies, reference: &Energies, tol: f64) {
    assert!(!reference.is_empty(), "{label}: empty reference energies");
    for (term, &ref_val) in reference {
        let our_val = *ours
            .get(term)
            .unwrap_or_else(|| panic!("{label}: missing term {term} in our sander output"));
        let diff = (our_val - ref_val).abs();
        assert!(
            diff <= tol,
            "{label}: term '{term}' mismatch: ours={our_val:.4}, ref={ref_val:.4}, diff={diff:.4} > {tol}"
        );
    }
}

#[test]
fn stripped_hydrogens_tleap_sander_parity() {
    let (Some(tleap), Some(sander)) = (find_ambertool("tleap"), find_ambertool("sander")) else {
        return;
    };
    let dir = scratch("stripped_h");
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ff19sb_peptide/peptide.pdb");
    let full = std::fs::read_to_string(&fixture).unwrap();
    let stripped: String = full
        .lines()
        .filter(|line| {
            if !(line.starts_with("ATOM  ") || line.starts_with("HETATM")) {
                return true;
            }
            let name = line.get(12..16).unwrap_or("").trim();
            let elem = line.get(76..78).unwrap_or("").trim();
            elem != "H" && !name.starts_with('H')
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let pdb_path = dir.join("stripped.pdb");
    std::fs::write(&pdb_path, &stripped).unwrap();

    run_tleap(
        &tleap,
        &dir,
        "\
source leaprc.protein.ff19SB
u = loadpdb stripped.pdb
saveamberparm u ref.prmtop ref.inpcrd
quit
",
    );

    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    let sys = builder.load_pdb(&pdb_path).unwrap();
    let top = builder.parameterize(&sys, "stripped_h").unwrap();
    let inpcrd = builder.generate_inpcrd(&sys, "stripped_h");
    write_prmtop(&top, &dir.join("ours.prmtop")).unwrap();
    write_inpcrd(&inpcrd, dir.join("ours.inpcrd")).unwrap();

    let ref_top = parse_prmtop(dir.join("ref.prmtop")).unwrap();
    assert_eq!(top.n_atoms(), ref_top.n_atoms());
    assert_eq!(top.bonds().len(), ref_top.bonds().len());

    let e_ref = run_sander_sp(&sander, &dir, "ref.prmtop", "ref.inpcrd");
    let e_ours = run_sander_sp(&sander, &dir, "ours.prmtop", "ref.inpcrd");
    assert_energies_match("stripped_h", &e_ours, &e_ref, 2e-3);

    // Also verify our reconstructed coordinates minimize cleanly in sander.
    run_sander_min(&sander, &dir, "ours.prmtop", "ours.inpcrd");
}

#[test]
fn missing_sidechain_and_oxt_tleap_sander_parity() {
    let (Some(tleap), Some(sander)) = (find_ambertool("tleap"), find_ambertool("sander")) else {
        return;
    };
    let dir = scratch("missing_sc");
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
    let pdb_path = dir.join("missing_sc.pdb");
    std::fs::write(&pdb_path, pdb_text).unwrap();

    let cif_text = "\
data_missing_sc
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
ATOM  1 N N  . ALA A 1 ? 0.000  0.000  0.000 1.00 0.00 1 A 1
ATOM  2 C CA . ALA A 1 ? 1.458  0.000  0.000 1.00 0.00 1 A 1
ATOM  3 C C  . ALA A 1 ? 2.009  1.420  0.000 1.00 0.00 1 A 1
ATOM  4 O O  . ALA A 1 ? 1.251  2.390  0.000 1.00 0.00 1 A 1
ATOM  5 C CB . ALA A 1 ? 1.986 -0.760 -1.217 1.00 0.00 1 A 1
ATOM  6 N N  . LYS A 2 ? 3.326  1.550  0.000 1.00 0.00 2 A 1
ATOM  7 C CA . LYS A 2 ? 4.010  2.830  0.000 1.00 0.00 2 A 1
ATOM  8 C C  . LYS A 2 ? 5.510  2.600  0.000 1.00 0.00 2 A 1
ATOM  9 O O  . LYS A 2 ? 6.050  1.500  0.000 1.00 0.00 2 A 1
ATOM 10 C CB . LYS A 2 ? 3.550  3.650 -1.210 1.00 0.00 2 A 1
ATOM 11 N N  . GLY A 3 ? 6.180  3.740  0.000 1.00 0.00 3 A 1
ATOM 12 C CA . GLY A 3 ? 7.620  3.800  0.000 1.00 0.00 3 A 1
ATOM 13 C C  . GLY A 3 ? 8.200  5.200  0.000 1.00 0.00 3 A 1
ATOM 14 O O  . GLY A 3 ? 7.500  6.200  0.000 1.00 0.00 3 A 1
";
    let cif_path = dir.join("missing_sc.cif");
    std::fs::write(&cif_path, cif_text).unwrap();

    run_tleap(
        &tleap,
        &dir,
        "\
source leaprc.protein.ff19SB
u = loadpdb missing_sc.pdb
saveamberparm u ref.prmtop ref.inpcrd
quit
",
    );

    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    let ref_top = parse_prmtop(dir.join("ref.prmtop")).unwrap();
    let e_ref = run_sander_sp(&sander, &dir, "ref.prmtop", "ref.inpcrd");

    for (label, sys) in [
        ("missing_sc_pdb", builder.load_pdb(&pdb_path).unwrap()),
        ("missing_sc_cif", builder.load_mmcif(&cif_path).unwrap()),
    ] {
        let top = builder.parameterize(&sys, label).unwrap();
        let inpcrd = builder.generate_inpcrd(&sys, label);
        let prm = format!("{label}.prmtop");
        let crd = format!("{label}.inpcrd");
        write_prmtop(&top, &dir.join(&prm)).unwrap();
        write_inpcrd(&inpcrd, dir.join(&crd)).unwrap();

        assert_eq!(top.n_atoms(), ref_top.n_atoms());
        assert_eq!(top.bonds().len(), ref_top.bonds().len());

        let e_ours = run_sander_sp(&sander, &dir, &prm, "ref.inpcrd");
        assert_energies_match(label, &e_ours, &e_ref, 2e-3);
        run_sander_min(&sander, &dir, &prm, &crd);
    }
}

#[test]
fn disulfide_auto_detection_and_explicit_add_bond_tleap_sander_parity() {
    let (Some(tleap), Some(sander)) = (find_ambertool("tleap"), find_ambertool("sander")) else {
        return;
    };
    let dir = scratch("disulfide");
    // Distance-only fixture: no SSBOND record, SG-SG = 2.05 Å (< 2.5 Å).
    let dist_only_pdb = "\
ATOM      1  N   CYS A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  CYS A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   CYS A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   CYS A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  CYS A   1       1.986  -0.760  -1.217  1.00  0.00           C
ATOM      6  SG  CYS A   1       1.500  -2.500  -1.200  1.00  0.00           S
ATOM      7  N   ALA A   2       3.326   1.550   0.000  1.00  0.00           N
ATOM      8  CA  ALA A   2       4.010   2.830   0.000  1.00  0.00           C
ATOM      9  C   ALA A   2       5.510   2.600   0.000  1.00  0.00           C
ATOM     10  O   ALA A   2       6.050   1.500   0.000  1.00  0.00           O
ATOM     11  CB  ALA A   2       3.550   3.650  -1.210  1.00  0.00           C
ATOM     12  N   CYS A   3       6.180   3.740   0.000  1.00  0.00           N
ATOM     13  CA  CYS A   3       7.620   3.800   0.000  1.00  0.00           C
ATOM     14  C   CYS A   3       8.200   5.200   0.000  1.00  0.00           C
ATOM     15  O   CYS A   3       7.500   6.200   0.000  1.00  0.00           O
ATOM     16  CB  CYS A   3       4.000  -0.900  -1.200  1.00  0.00           C
ATOM     17  SG  CYS A   3       3.550  -2.500  -1.200  1.00  0.00           S
END
";
    // SSBOND-only fixture: explicit SSBOND record with SG-SG = 2.60 Å (> 2.5 Å).
    let ssbond_only_pdb = format!(
        "SSBOND   1 CYS A    1    CYS A    3                          1555   1555  2.60\n{}",
        dist_only_pdb.replace("3.550  -2.500", "4.100  -2.500")
    );
    let cyx_pdb = dist_only_pdb.replace(" CYS ", " CYX ");
    let dist_path = dir.join("cys_dist.pdb");
    let ssbond_path = dir.join("cys_ssbond.pdb");
    let cyx_path = dir.join("cyx.pdb");
    std::fs::write(&dist_path, dist_only_pdb).unwrap();
    std::fs::write(&ssbond_path, &ssbond_only_pdb).unwrap();
    std::fs::write(&cyx_path, &cyx_pdb).unwrap();

    run_tleap(
        &tleap,
        &dir,
        "\
source leaprc.protein.ff19SB
u = loadpdb cyx.pdb
bond u.1.SG u.3.SG
saveamberparm u ref.prmtop ref.inpcrd
quit
",
    );

    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();

    // 1. Distance-only automatic disulfide detection (< 2.5 Å, no SSBOND).
    let dist_sys = builder.load_pdb(&dist_path).unwrap();
    let dist_top = builder.parameterize(&dist_sys, "dist_ss").unwrap();
    write_prmtop(&dist_top, &dir.join("dist.prmtop")).unwrap();

    // 2. SSBOND-only automatic disulfide detection (> 2.5 Å, explicit SSBOND).
    let ssbond_sys = builder.load_pdb(&ssbond_path).unwrap();
    let ssbond_top = builder.parameterize(&ssbond_sys, "ssbond_ss").unwrap();
    write_prmtop(&ssbond_top, &dir.join("ssbond.prmtop")).unwrap();

    // 3. Explicit add_bond_by_name with auto-detect disabled on CYX PDB.
    builder.set_auto_detect_disulfides(false);
    let mut manual_sys = builder.load_pdb(&cyx_path).unwrap();
    builder
        .add_bond_by_name(&mut manual_sys, 0, "SG", 2, "SG")
        .unwrap();
    let manual_top = builder.parameterize(&manual_sys, "manual_ss").unwrap();
    write_prmtop(&manual_top, &dir.join("manual.prmtop")).unwrap();

    let e_ref = run_sander_sp(&sander, &dir, "ref.prmtop", "ref.inpcrd");
    for (label, prm) in [
        ("auto_disulfide_distance", "dist.prmtop"),
        ("auto_disulfide_ssbond", "ssbond.prmtop"),
        ("manual_add_bond", "manual.prmtop"),
    ] {
        let e_ours = run_sander_sp(&sander, &dir, prm, "ref.inpcrd");
        assert_energies_match(label, &e_ours, &e_ref, 2e-3);
    }
}
