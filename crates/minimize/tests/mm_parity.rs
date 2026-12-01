//! Vacuum minimization and MM-PBSA evaluate one energy model (`rst-mm`):
//! on the `data/mmpbsa.prmtop` solute, every term of a vacuum force
//! evaluation equals the MM-PBSA MM energy and the values pinned in
//! `crates/mmpbsa/tests/mm_reference.rs`.

use rst_core::amber::{inpcrd::parse_inpcrd, prmtop::parse_prmtop};
use rst_core::topology::Topology;
use rst_minimize::force::{EnergyComponents, ForceContext};
use rst_mm::MmModel;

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

fn vacuum_components(top: &Topology, coords: &[[f64; 3]]) -> EnergyComponents {
    let mut ctx = ForceContext::new(top, coords, None, 10.0, None);
    let mut forces = vec![[0.0; 3]; coords.len()];
    ctx.compute_forces(top, coords, &None, &mut forces)
}

#[test]
fn vacuum_minimize_energy_equals_mmpbsa_mm_energy_per_term() {
    let (top, coords) = solute();
    let mini = vacuum_components(&top, &coords);
    let mmpbsa = MmModel::new(&top).energy(&top, &coords);
    // (term, minimize, mmpbsa, value pinned before the refactor)
    for (name, m, p, pinned) in [
        ("bond", mini.bond, mmpbsa.bond, 210.00492177016483),
        ("angle", mini.angle, mmpbsa.angle, 13960.873753544685),
        (
            "dihedral",
            mini.dihedral,
            mmpbsa.dihedral,
            1479.8633978204168,
        ),
        ("vdw", mini.vdw, mmpbsa.vdw, 19206320.36274212),
        ("elec", mini.elec_direct, mmpbsa.elec, -25308.351718880935),
        ("vdw_14", mini.vdw_14, mmpbsa.vdw_14, 32841.352020318176),
        ("elec_14", mini.elec_14, mmpbsa.elec_14, 14611.96335434194),
    ] {
        assert!((m - p).abs() < 1e-6, "{name}: minimize {m}, mmpbsa {p}");
        assert!(
            (m - pinned).abs() <= 1e-9 * pinned.abs(),
            "{name}: minimize {m}, pinned {pinned}"
        );
    }
    assert_eq!(mini.elec_recip, 0.0);
    assert!((mini.total() - mmpbsa.total()).abs() < 1e-6);
}

#[test]
fn minimize_reports_angle_and_dihedral_separately_from_bonds() {
    let (top, coords) = solute();
    let e = vacuum_components(&top, &coords);
    assert!(
        (e.bond - 210.00492177016483).abs() < 1e-6,
        "bond {}",
        e.bond
    );
    assert!(
        (e.angle - 13960.873753544685).abs() < 1e-6,
        "angle {}",
        e.angle
    );
    assert!(
        (e.dihedral - 1479.8633978204168).abs() < 1e-6,
        "dihedral {}",
        e.dihedral
    );
}
