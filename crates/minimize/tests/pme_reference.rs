//! Periodic PME single-point electrostatics matches sander's `EEL` and `1-4 EEL`
//! on the solvated peptide tleap reference fixture
//! (`crates/tleap/tests/fixtures/solvated_peptide/reference.energies`; ADR 0003).

use std::collections::HashMap;
use std::path::Path;

use rst_core::amber::prmtop::parse_prmtop;
use rst_core::pdb::parse_pdb;
use rst_minimize::force::ForceContext;

fn parse_reference_energies(path: &Path) -> HashMap<String, f64> {
    std::fs::read_to_string(path)
        .expect("read reference.energies")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let (name, val) = l.split_once('=')?;
            Some((
                name.trim().to_string(),
                val.trim().parse().expect("numeric energy"),
            ))
        })
        .collect()
}

#[test]
fn solvated_peptide_periodic_electrostatics_matches_sander() {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../tleap/tests/fixtures/solvated_peptide");
    let top = parse_prmtop(dir.join("reference.prmtop")).expect("parse reference.prmtop");
    let pdb_text = std::fs::read_to_string(dir.join("solvated.pdb")).expect("read solvated.pdb");
    let pdb = parse_pdb(&pdb_text).expect("parse solvated.pdb");
    let coords: Vec<[f64; 3]> = pdb.atoms.iter().map(|a| a.position).collect();
    assert_eq!(coords.len(), top.n_atoms());

    let cell = pdb.unit_cell.expect("solvated.pdb has CRYST1");
    let box_dims = Some([cell.a, cell.b, cell.c]);

    let want = parse_reference_energies(&dir.join("reference.energies"));
    let want_eel = want["EEL"];
    let want_14_eel = want["1-4 EEL"];

    // reference.energies was generated with cut=7.0, ntb=1.
    let mut ctx = ForceContext::new(&top, &coords, box_dims, 7.0, None);
    let mut forces = vec![[0.0; 3]; coords.len()];
    let e = ctx.compute_forces(&top, &coords, &box_dims, &mut forces);

    assert!(
        (e.elec_14 - want_14_eel).abs() < 1e-3,
        "1-4 EEL mismatch: got {:.4}, sander {want_14_eel:.4}",
        e.elec_14,
    );

    // At cut=7.0 our PME uses alpha=0.485 on a 1.0 A grid; B-spline aliasing
    // on the ~135,000 kcal/mol reciprocal sum introduces ~14 kcal/mol (~0.2%)
    // error relative to sander's EEL (compared to >100,000 kcal/mol without
    // the excluded-pair correction).
    let got_eel_7 = e.elec_direct + e.elec_recip;
    let rel_err_7 = (got_eel_7 - want_eel).abs() / want_eel.abs();
    assert!(
        rel_err_7 < 0.0025,
        "EEL(cut=7.0) mismatch: got {got_eel_7:.4} (direct={:.4}, recip={:.4}), sander {want_eel:.4}",
        e.elec_direct,
        e.elec_recip,
    );

    // With cut=9.0 (< half shortest box edge 9.93 A), alpha drops to 0.377
    // and the PME grid aliasing error shrinks to ~1.2 kcal/mol (< 0.03%).
    let mut ctx9 = ForceContext::new(&top, &coords, box_dims, 9.0, None);
    let e9 = ctx9.compute_forces(&top, &coords, &box_dims, &mut forces);
    let got_eel_9 = e9.elec_direct + e9.elec_recip;
    assert!(
        (got_eel_9 - want_eel).abs() < 2.0,
        "EEL(cut=9.0) mismatch: got {got_eel_9:.4}, sander {want_eel:.4}",
    );
}
