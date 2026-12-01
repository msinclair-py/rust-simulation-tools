//! Reference values for the MM energy of the `data/mmpbsa.prmtop` solute,
//! pinned before the kernels moved to `rst-mm`. Any change here is a change
//! in physics, not a refactor.

use rst_core::amber::{inpcrd::parse_inpcrd, prmtop::parse_prmtop};
use rst_core::topology::Topology;
use rst_mmpbsa::decomposition::decompose_binding_energy;
use rst_mmpbsa::gb_energy::GbParams;
use rst_mmpbsa::sa_energy::SaParams;

/// The protein of `data/mmpbsa.prmtop` (water and ions stripped) and its
/// `data/mmpbsa.inpcrd` coordinates.
fn solute() -> (Topology, Vec<[f64; 3]>) {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/");
    let top = parse_prmtop(format!("{root}mmpbsa.prmtop")).unwrap();
    let crd = parse_inpcrd(format!("{root}mmpbsa.inpcrd")).unwrap();
    let keep: Vec<usize> = (0..top.n_residues())
        .filter(|&r| !matches!(top.residue_labels()[r].as_str(), "WAT" | "Na+" | "Cl-"))
        .flat_map(|r| top.residue_range(r))
        .collect();
    let coords = keep.iter().map(|&i| crd.positions[i]).collect();
    (top.subset(&keep).unwrap(), coords)
}

#[track_caller]
fn assert_rel(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-9 * want.abs().max(1.0),
        "got {got}, want {want}"
    );
}

#[test]
fn mm_energy_matches_reference() {
    let (top, coords) = solute();
    assert_eq!(top.n_atoms(), 5757);
    let e = rst_mm::MmModel::new(&top).energy(&top, &coords);
    assert_rel(e.bond, 210.00492177016483);
    assert_rel(e.angle, 13960.873753544685);
    assert_rel(e.dihedral, 1479.8633978204168);
    assert_rel(e.vdw, 19206320.36274212);
    assert_rel(e.elec, -25308.351718880935);
    assert_rel(e.vdw_14, 32841.352020318176);
    assert_rel(e.elec_14, 14611.96335434194);
}

#[test]
fn decomposition_pair_terms_match_reference() {
    let (top, coords) = solute();
    let n = top.n_residues();
    let rec: Vec<usize> = (0..n / 2).collect();
    let lig: Vec<usize> = (n / 2..n).collect();
    let d = decompose_binding_energy(
        &top,
        &coords,
        &rec,
        &lig,
        &GbParams::default(),
        &SaParams::default(),
    )
    .unwrap();
    let all = || d.receptor_residues.iter().chain(&d.ligand_residues);
    assert_rel(all().map(|r| r.vdw).sum(), 19_207_004.197_283_6);
    assert_rel(all().map(|r| r.elec).sum(), -1005.8344793306);
    let res = |i| all().find(|c| c.residue_index == i).unwrap();
    assert_rel(res(181).vdw, 0.1565626079);
    assert_rel(res(181).elec, -13.1058667693);
    assert_rel(res(182).vdw, 4.2892826085);
    assert_rel(res(182).elec, -11.3806102546);
}
