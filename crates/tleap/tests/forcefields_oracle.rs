//! Differential AmberTools oracle tests (ADR-0003) for #112:
//! - `DNA.OL15`, `DNA.OL21`, `RNA.OL3`, `RNA.Shaw`
//! - `LJEDIT` off-diagonal LJ pair override vdW energy parity
//! - `TIP3P` + `ionsjc_tip3p`
//! - `ff14SB`
//! - `phosaa19SB`
//! - Programmatic `prepare_residue` vs AmberTools `prepgen` + `tleap` + `sander`
//!
//! Skips cleanly when `tleap`/`sander` are not on `PATH`, unless
//! `RST_REQUIRE_AMBERTOOLS` is set.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use rst_antechamber::{prepare_residue, AcMolecule, PrepareResidueConfig};
use rst_core::amber::inpcrd::write_inpcrd;
use rst_core::amber::prmtop_writer::write_prmtop;
use rst_core::forcefield::residue_lib::write_lib_file;
use rst_core::mol2::parse_mol2;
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
    let dir = std::env::temp_dir().join(format!("rst_ff_oracle_{}_{name}", std::process::id()));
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

fn run_sander(sander: &Path, dir: &Path, prmtop: &str, inpcrd: &str) -> Energies {
    let sp_in = "single point\n &cntrl\n  imin=1, maxcyc=0, ntb=0, igb=0, cut=999.0,\n /\n";
    std::fs::write(dir.join("sp.in"), sp_in).unwrap();
    let out_file = format!("sp_{prmtop}.out");
    let status = Command::new(sander)
        .current_dir(dir)
        .args([
            "-O", "-i", "sp.in", "-p", prmtop, "-c", inpcrd, "-o", &out_file,
        ])
        .status()
        .expect("run sander");
    let text = std::fs::read_to_string(dir.join(&out_file)).unwrap_or_default();
    assert!(status.success(), "sander failed on {prmtop}:\n{text}");
    parse_energies(&text)
}

fn parse_energies(text: &str) -> Energies {
    let start = text
        .find("NSTEP       ENERGY")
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

/// Build a reference system with `tleap`, save `input.pdb` + `ref.prmtop` + `ref.inpcrd`,
/// then build the same `input.pdb` with `SystemBuilder`, write `ours.prmtop` + `ours.inpcrd`,
/// and verify every sander single-point energy term matches.
fn run_forcefield_parity(
    name: &str,
    tleap_script: &str,
    configure_builder: impl FnOnce(&mut SystemBuilder, &Path),
) {
    let (Some(tleap), Some(sander)) = (find_ambertool("tleap"), find_ambertool("sander")) else {
        return;
    };
    let dir = scratch(name);
    run_tleap(&tleap, &dir, tleap_script);

    let mut builder = SystemBuilder::new();
    configure_builder(&mut builder, &dir);

    let sys = builder
        .load_pdb(&dir.join("input.pdb"))
        .unwrap_or_else(|e| panic!("{name}: load_pdb failed: {e}"));
    let top = builder
        .parameterize(&sys, name)
        .unwrap_or_else(|e| panic!("{name}: parameterize failed: {e}"));
    let inpcrd = builder.generate_inpcrd(&sys, name);
    write_prmtop(&top, &dir.join("ours.prmtop")).unwrap();
    write_inpcrd(&inpcrd, dir.join("ours.inpcrd")).unwrap();

    // Evaluate both prmtops at the exact same reference coordinates (ref.inpcrd)
    // so PDB 3-decimal coordinate rounding does not introduce noise.
    let e_ref = run_sander(&sander, &dir, "ref.prmtop", "ref.inpcrd");
    let e_ours = run_sander(&sander, &dir, "ours.prmtop", "ref.inpcrd");
    assert_energies_match(name, &e_ours, &e_ref, 2e-3);
}

#[test]
fn dna_ol15_sander_parity() {
    run_forcefield_parity(
        "dna_ol15",
        "\
source leaprc.DNA.OL15
u = sequence { DA5 DC DG DT3 }
savepdb u input.pdb
saveamberparm u ref.prmtop ref.inpcrd
quit
",
        |b, _| {
            b.load_dna_ol15().unwrap();
        },
    );
}

#[test]
fn dna_ol21_sander_parity() {
    run_forcefield_parity(
        "dna_ol21",
        "\
source leaprc.DNA.OL21
u = sequence { DA5 DC DG DT3 }
savepdb u input.pdb
saveamberparm u ref.prmtop ref.inpcrd
quit
",
        |b, _| {
            b.load_dna_ol21().unwrap();
        },
    );
}

#[test]
fn rna_ol3_sander_parity() {
    run_forcefield_parity(
        "rna_ol3",
        "\
source leaprc.RNA.OL3
u = sequence { A5 C G U3 }
savepdb u input.pdb
saveamberparm u ref.prmtop ref.inpcrd
quit
",
        |b, _| {
            b.load_rna_ol3().unwrap();
        },
    );
}

#[test]
fn rna_shaw_and_ljedit_sander_parity() {
    let (Some(tleap), Some(sander)) = (find_ambertool("tleap"), find_ambertool("sander")) else {
        return;
    };
    let dir = scratch("rna_shaw_ljedit");
    // Custom LJEDIT overlay on top of RNA.Shaw to exercise off-diagonal LJEDIT
    // vdW parity directly in sander alongside RNA.Shaw parameters.
    let ljedit_frcmod = "\
custom ljedit overlay for RNA.Shaw oracle
MASS

NONBON

LJEDIT
  OQ  NR   1.6500  0.2200   1.9000  0.1500
  OR  C5   1.7000  0.1800   1.8500  0.0700
";
    std::fs::write(dir.join("ljedit.frcmod"), ljedit_frcmod).unwrap();

    run_tleap(
        &tleap,
        &dir,
        "\
source leaprc.RNA.Shaw
loadamberparams ljedit.frcmod
u = sequence { A5 C G U3 }
savepdb u input.pdb
saveamberparm u ref.prmtop ref.inpcrd
quit
",
    );

    let mut builder = SystemBuilder::new();
    builder.load_rna_shaw().unwrap();
    builder
        .load_custom_frcmod(&dir.join("ljedit.frcmod"))
        .unwrap();

    let sys = builder.load_pdb(&dir.join("input.pdb")).unwrap();
    let top = builder.parameterize(&sys, "rna_shaw_ljedit").unwrap();
    write_prmtop(&top, &dir.join("ours.prmtop")).unwrap();

    let e_ref = run_sander(&sander, &dir, "ref.prmtop", "ref.inpcrd");
    let e_ours = run_sander(&sander, &dir, "ours.prmtop", "ref.inpcrd");
    assert_energies_match("rna_shaw_ljedit", &e_ours, &e_ref, 2e-3);
}

#[test]
fn ff14sb_sander_parity() {
    run_forcefield_parity(
        "ff14sb",
        "\
source leaprc.protein.ff14SB
u = sequence { ACE ALA GLY SER NME }
savepdb u input.pdb
saveamberparm u ref.prmtop ref.inpcrd
quit
",
        |b, _| {
            b.load_protein_ff14sb().unwrap();
        },
    );
}

#[test]
fn phosaa19sb_sander_parity() {
    run_forcefield_parity(
        "phosaa19sb",
        "\
source leaprc.protein.ff19SB
source leaprc.phosaa19SB
u = sequence { ACE ALA SEP TPO PTR NME }
savepdb u input.pdb
saveamberparm u ref.prmtop ref.inpcrd
quit
",
        |b, _| {
            b.load_protein_ff19sb().unwrap();
            b.load_phosaa19sb().unwrap();
        },
    );
}

#[test]
fn tip3p_and_ionsjc_sander_parity() {
    run_forcefield_parity(
        "tip3p_ionsjc",
        "\
source leaprc.protein.ff14SB
source leaprc.water.tip3p
p = sequence { ACE ALA NME }
w = copy WAT
translate w { 6.0 0.0 0.0 }
na = copy Na+
translate na { 0.0 6.0 0.0 }
cl = copy Cl-
translate cl { 0.0 -6.0 0.0 }
u = combine { p w na cl }
savepdb u input.pdb
saveamberparm u ref.prmtop ref.inpcrd
quit
",
        |b, _| {
            b.load_protein_ff14sb().unwrap();
            b.load_water_tip3p().unwrap();
        },
    );
}

#[test]
fn prepare_residue_vs_prepgen_tleap_sander_parity() {
    let (Some(tleap), Some(sander), Some(prepgen)) = (
        find_ambertool("tleap"),
        find_ambertool("sander"),
        find_ambertool("prepgen"),
    ) else {
        return;
    };
    let dir = scratch("prepgen_parity");

    // 1. Build a capped modified residue (ACE-ALA-NME) as a single GAFF2/AMBER-typed
    //    mol2 via tleap, then strip the ACE/NME caps with BOTH AmberTools `prepgen`
    //    and our `prepare_residue(...)`, embed in ACE-COV-NME, and verify sander parity!
    run_tleap(
        &tleap,
        &dir,
        "\
source leaprc.protein.ff14SB
u = sequence { ACE ALA NME }
savemol2 u capped.mol2 1
quit
",
    );

    // Inspect capped.mol2 atom names:
    // ACE: H1, CH3, H2, H3, C, O (rename cap atoms uniquely in mol2 for prepgen .mc)
    let raw_mol2 = std::fs::read_to_string(dir.join("capped.mol2")).unwrap();
    // Rename cap atoms uniquely so both prepgen and prepare_residue identify them cleanly:
    // Atoms 1..=6 are ACE (H1,CH3,H2,H3,C,O) -> rename to AH1,AC1,AH2,AH3,AC2,AO1
    // Atoms 7..=16 are ALA (N,H,CA,HA,CB,HB1,HB2,HB3,C,O)
    // Atoms 17..=22 are NME (N,H,C,H1,H2,H3) -> rename to NN1,NH1,NC1,NH2,NH3,NH4
    let mut mol2 = parse_mol2(&raw_mol2).unwrap();
    let ace_names = ["AH1", "AC1", "AH2", "AH3", "AC2", "AO1"];
    let nme_names = ["NN1", "NH1", "NC1", "NH2", "NH3", "NH4"];
    for (i, new_name) in ace_names.iter().enumerate() {
        mol2.atoms[i].name = (*new_name).to_string();
        mol2.atoms[i].residue_name = "COV".to_string();
    }
    for atom in &mut mol2.atoms[6..16] {
        atom.residue_name = "COV".to_string();
    }
    for (k, new_name) in nme_names.iter().enumerate() {
        mol2.atoms[16 + k].name = (*new_name).to_string();
        mol2.atoms[16 + k].residue_name = "COV".to_string();
    }
    // Transfer 0.05 e from an omitted cap atom onto a retained atom so the
    // capped molecule remains neutral while retained_sum = +0.05 != 0.0,
    // genuinely exercising charge redistribution parity against prepgen.
    mol2.atoms[0].charge -= 0.05;
    mol2.atoms[8].charge += 0.05;
    // Write single-residue capped_unique.mol2 for prepgen
    mol2.substructures.clear();
    rst_core::mol2::write_mol2_file(&mol2, &dir.join("capped_unique.mol2")).unwrap();

    // 2. Run AmberTools `prepgen` to produce `cov.prepi`
    let mc = "\
HEAD_NAME N
TAIL_NAME C
MAIN_CHAIN CA
OMIT_NAME AH1
OMIT_NAME AC1
OMIT_NAME AH2
OMIT_NAME AH3
OMIT_NAME AC2
OMIT_NAME AO1
OMIT_NAME NN1
OMIT_NAME NH1
OMIT_NAME NC1
OMIT_NAME NH2
OMIT_NAME NH3
OMIT_NAME NH4
PRE_HEAD_TYPE C
POST_TAIL_TYPE N
CHARGE 0.0
";
    std::fs::write(dir.join("cov.mc"), mc).unwrap();
    let out = Command::new(&prepgen)
        .current_dir(&dir)
        .args([
            "-i",
            "capped_unique.mol2",
            "-f",
            "mol2",
            "-o",
            "cov.prepi",
            "-m",
            "cov.mc",
            "-rn",
            "COV",
        ])
        .output()
        .expect("run prepgen");
    assert!(
        out.status.success(),
        "prepgen failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );

    // 3. Build reference ACE-COV-NME in tleap using cov.prepi
    run_tleap(
        &tleap,
        &dir,
        "\
source leaprc.protein.ff14SB
loadamberprep cov.prepi
u = sequence { ACE COV NME }
savepdb u input.pdb
saveamberparm u ref.prmtop ref.inpcrd
quit
",
    );

    // 4. Prepare COV using our programmatic `prepare_residue(...)`
    let ac_mol = AcMolecule::from_mol2(&mol2);
    let omit_atoms: Vec<String> = ace_names
        .iter()
        .chain(nme_names.iter())
        .map(|s| (*s).to_string())
        .collect();
    let tmpl = prepare_residue(
        &ac_mol,
        &PrepareResidueConfig {
            residue_name: "COV".into(),
            head_atom: Some("N".into()),
            tail_atom: Some("C".into()),
            omit_atoms,
            net_charge: 0.0,
        },
    )
    .expect("prepare_residue");

    // Also verify writing to .lib/.off works and is accepted by AmberTools tleap!
    write_lib_file(&[&tmpl], &dir.join("cov.lib")).unwrap();
    run_tleap(
        &tleap,
        &dir,
        "\
source leaprc.protein.ff14SB
loadoff cov.lib
u = loadpdb input.pdb
saveamberparm u lib_ref.prmtop lib_ref.inpcrd
quit
",
    );
    let e_ref = run_sander(&sander, &dir, "ref.prmtop", "ref.inpcrd");
    let e_lib_ref = run_sander(&sander, &dir, "lib_ref.prmtop", "ref.inpcrd");
    assert_energies_match("prepgen_lib_tleap_parity", &e_lib_ref, &e_ref, 2e-3);

    // 5. Register template in-memory on SystemBuilder, load input.pdb, parameterize
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff14sb().unwrap();
    builder.register_residue_template(tmpl);

    let sys = builder.load_pdb(&dir.join("input.pdb")).unwrap();
    let top = builder.parameterize(&sys, "prepgen_parity").unwrap();
    write_prmtop(&top, &dir.join("ours.prmtop")).unwrap();

    let e_ours = run_sander(&sander, &dir, "ours.prmtop", "ref.inpcrd");
    assert_energies_match("prepgen_parity", &e_ours, &e_ref, 2e-3);
}
