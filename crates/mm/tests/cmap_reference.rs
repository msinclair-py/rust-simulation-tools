//! CMAP energy matches sander's `CMAP` term in each tleap reference fixture
//! (`crates/tleap/tests/fixtures/*/reference.energies`; see ADR 0003), and its
//! analytic forces match central finite differences on the ff19SB peptide.

use std::path::{Path, PathBuf};

use rst_core::amber::prmtop::parse_prmtop;
use rst_core::pdb::parse_pdb;
use rst_core::topology::Topology;
use rst_mm::{bonded::cmaps, MmModel};

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../tleap/tests/fixtures")
}

fn load_fixture_with_top(dir: &Path, top: Topology) -> (Topology, Vec<[f64; 3]>, f64) {
    let pdb_path = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("pdb"))
        .unwrap_or_else(|| panic!("no .pdb in {}", dir.display()));
    let pdb_text = std::fs::read_to_string(&pdb_path).expect("read fixture pdb");
    let pdb = parse_pdb(&pdb_text).expect("parse fixture pdb");
    let coords: Vec<[f64; 3]> = pdb.atoms.iter().map(|a| a.position).collect();
    assert_eq!(
        coords.len(),
        top.n_atoms(),
        "atom count mismatch in {}",
        dir.display()
    );

    let energies =
        std::fs::read_to_string(dir.join("reference.energies")).expect("read reference.energies");
    let want_cmap: f64 = energies
        .lines()
        .filter(|l| !l.starts_with('#'))
        .find_map(|l| {
            let (name, val) = l.split_once('=')?;
            (name.trim() == "CMAP").then(|| val.trim().parse().expect("numeric CMAP"))
        })
        .unwrap_or_else(|| panic!("no CMAP line in {}/reference.energies", dir.display()));
    (top, coords, want_cmap)
}

fn load_fixture(dir: &Path) -> (Topology, Vec<[f64; 3]>, f64) {
    let top = parse_prmtop(dir.join("reference.prmtop")).expect("parse reference.prmtop");
    load_fixture_with_top(dir, top)
}

#[test]
fn cmap_energy_matches_sander_on_every_tleap_reference_fixture() {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(fixtures_dir())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("reference.energies").is_file())
        .collect();
    dirs.sort();
    assert!(
        dirs.len() >= 2,
        "expected at least ff19sb_peptide and solvated_peptide, found {dirs:?}"
    );

    let mut tested = 0;
    for dir in dirs {
        let top = parse_prmtop(dir.join("reference.prmtop")).expect("parse reference.prmtop");
        if top.cmaps().is_empty() {
            continue;
        }
        tested += 1;
        let name = dir.file_name().unwrap().to_string_lossy();
        let (top, coords, want_cmap) = load_fixture_with_top(&dir, top);
        let got_cmap = MmModel::new(&top).energy(&top, &coords).cmap;
        assert!(
            (got_cmap - want_cmap).abs() <= 1e-4,
            "{name}: got CMAP {got_cmap:.6}, sander reference {want_cmap:.6}"
        );
    }
    assert!(
        tested >= 2,
        "expected at least 2 CMAP fixtures, tested {tested}"
    );
}

#[test]
fn ff19sb_peptide_cmap_forces_match_central_finite_differences() {
    let (top, mut coords, _) = load_fixture(&fixtures_dir().join("ff19sb_peptide"));
    // Perturb off the symmetric extended-chain grid knot so every φ/ψ cell has
    // non-trivial interior derivatives and cross-terms.
    for (i, c) in coords.iter_mut().enumerate() {
        c[0] += 0.03 * ((i * 7 + 1) as f64).sin();
        c[1] += 0.03 * ((i * 11 + 2) as f64).cos();
        c[2] += 0.03 * ((i * 13 + 3) as f64).sin();
    }
    let model = MmModel::new(&top);
    let mut forces = vec![[0.0; 3]; coords.len()];
    let energy = cmaps(&top, &model, &coords, Some(&mut forces));
    assert_eq!(energy, cmaps(&top, &model, &coords, None));

    let h = 1e-6;
    for atom in 0..coords.len() {
        for dim in 0..3 {
            let mut plus = coords.clone();
            let mut minus = coords.clone();
            plus[atom][dim] += h;
            minus[atom][dim] -= h;
            let numeric =
                -(cmaps(&top, &model, &plus, None) - cmaps(&top, &model, &minus, None)) / (2.0 * h);
            let analytic = forces[atom][dim];
            assert!(
                (numeric - analytic).abs() <= 1e-6 * numeric.abs().max(1.0),
                "atom {atom} dim {dim}: analytic {analytic}, numeric {numeric}"
            );
        }
    }
}
