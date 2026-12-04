//! Lennard-Jones and Coulomb kernels.
//!
//! * LJ: `E = A/r¹² - B/r⁶` with AMBER A/B coefficients.
//! * Coulomb: `E = q_i q_j / r` with [`MmModel::scaled_charges`], i.e. in
//!   kcal/mol directly.
//! * A 1-4 pair is divided by its own SCNB (LJ) and SCEE (Coulomb).
//!
//! Pair kernels return `(E, F/r)`: the force on `i` is `F/r · (x_i - x_j)`
//! and the force on `j` its negative. Coincident atoms (`r² < 1e-10 Å²`)
//! are skipped.

use rayon::prelude::*;
use rst_core::topology::Topology;

use crate::MmModel;

/// Pairs closer than this (Å²) are treated as coincident and skipped.
pub const MIN_R2: f64 = 1e-10;

/// LJ energy and `F/r` at squared distance `r2`.
#[inline]
pub fn lj(a: f64, b: f64, r2: f64) -> (f64, f64) {
    let inv_r2 = 1.0 / r2;
    let inv_r6 = inv_r2 * inv_r2 * inv_r2;
    let inv_r12 = inv_r6 * inv_r6;
    (
        a * inv_r12 - b * inv_r6,
        (12.0 * a * inv_r12 - 6.0 * b * inv_r6) * inv_r2,
    )
}

/// Coulomb energy and `F/r` for the scaled charge product `qq` at squared
/// distance `r2`.
#[inline]
pub fn coulomb(qq: f64, r2: f64) -> (f64, f64) {
    let inv_r = 1.0 / r2.sqrt();
    let e = qq * inv_r;
    (e, e * inv_r * inv_r)
}

/// `(vdw, elec)` of one pair at squared distance `r2`, divided by its
/// `(scee, scnb)`, with `F/r` of the sum.
#[inline]
pub fn pair(
    topology: &Topology,
    model: &MmModel,
    i: usize,
    j: usize,
    r2: f64,
    (scee, scnb): (f64, f64),
) -> (f64, f64, f64) {
    let (a, b) = topology.lj_ab(i, j);
    let q = model.scaled_charges();
    let (e_lj, f_lj) = lj(a, b, r2);
    let (e_el, f_el) = coulomb(q[i] * q[j], r2);
    (e_lj / scnb, e_el / scee, f_lj / scnb + f_el / scee)
}

/// `x_i - x_j`, wrapped to the minimum image when `box_dims` (orthorhombic,
/// Å) is given.
#[inline]
pub fn delta(xi: &[f64; 3], xj: &[f64; 3], box_dims: Option<&[f64; 3]>) -> [f64; 3] {
    let mut d = [xi[0] - xj[0], xi[1] - xj[1], xi[2] - xj[2]];
    if let Some(l) = box_dims {
        for k in 0..3 {
            d[k] -= (d[k] / l[k]).round() * l[k];
        }
    }
    d
}

#[inline]
fn apply(forces: &mut [[f64; 3]], i: usize, j: usize, d: [f64; 3], f_over_r: f64) {
    for k in 0..3 {
        forces[i][k] += f_over_r * d[k];
        forces[j][k] -= f_over_r * d[k];
    }
}

/// `(vdw_14, elec_14)` of every scaled 1-4 pair, at full strength (no
/// cutoff, no Ewald splitting). With `box_dims` the minimum image is used.
pub fn pairs_14(
    topology: &Topology,
    model: &MmModel,
    coords: &[[f64; 3]],
    box_dims: Option<&[f64; 3]>,
    mut forces: Option<&mut [[f64; 3]]>,
) -> (f64, f64) {
    let (mut vdw, mut elec) = (0.0, 0.0);
    for p in topology.pairs_14() {
        let d = delta(&coords[p.i], &coords[p.j], box_dims);
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 < MIN_R2 {
            continue;
        }
        let (v, e, f) = pair(topology, model, p.i, p.j, r2, (p.scee, p.scnb));
        vdw += v;
        elec += e;
        if let Some(forces) = forces.as_deref_mut() {
            apply(forces, p.i, p.j, d, f);
        }
    }
    (vdw, elec)
}

/// `(vdw, elec)` of atom `i` with every later non-excluded atom.
#[inline]
fn row(
    topology: &Topology,
    model: &MmModel,
    coords: &[[f64; 3]],
    i: usize,
    mut forces: Option<&mut [[f64; 3]]>,
) -> (f64, f64) {
    let (mut vdw, mut elec) = (0.0, 0.0);
    let excluded = model.excluded();
    for j in (i + 1)..coords.len() {
        if excluded.contains(i, j) {
            continue;
        }
        let d = delta(&coords[i], &coords[j], None);
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 < MIN_R2 {
            continue;
        }
        let (v, e, f) = pair(topology, model, i, j, r2, (1.0, 1.0));
        vdw += v;
        elec += e;
        if let Some(forces) = forces.as_deref_mut() {
            apply(forces, i, j, d, f);
        }
    }
    (vdw, elec)
}

/// `(vdw, elec)` over every non-excluded pair, in vacuum with no cutoff.
///
/// Energies are summed row by row in atom order, so the result is
/// identical with and without forces and independent of thread count.
/// The energy-only path runs rows in parallel; the force path is serial.
pub fn all_pairs(
    topology: &Topology,
    model: &MmModel,
    coords: &[[f64; 3]],
    forces: Option<&mut [[f64; 3]]>,
) -> (f64, f64) {
    let n = coords.len();
    let rows: Vec<(f64, f64)> = match forces {
        None => (0..n)
            .into_par_iter()
            .map(|i| row(topology, model, coords, i, None))
            .collect(),
        Some(forces) => (0..n)
            .map(|i| row(topology, model, coords, i, Some(forces)))
            .collect(),
    };
    rows.iter()
        .fold((0.0, 0.0), |(v, e), &(rv, re)| (v + rv, e + re))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{assert_forces_match_gradient, builder};
    use rst_core::topology::{Bond, BondType, Dihedral, DihedralType};
    use rst_core::units::COULOMB_KCAL_ANGSTROM;

    /// A 4-atom chain 0-1-2-3 whose torsion carries the 1-4 pair (0, 3).
    fn chain_14(charges: &[f64], ab: (f64, f64), scee: f64, scnb: f64) -> Topology {
        let mut t = builder(charges, ab);
        let bt = t.add_bond_type(BondType { k: 0.0, r0: 1.5 });
        for i in 0..3 {
            t.add_bond(Bond {
                i,
                j: i + 1,
                ty: bt,
            });
        }
        let ty = t.add_dihedral_type(DihedralType {
            k: 0.0,
            periodicity: 1.0,
            phase: 0.0,
            scee,
            scnb,
        });
        t.add_dihedral(Dihedral {
            i: 0,
            j: 1,
            k: 2,
            l: 3,
            ty,
            improper: false,
            calc_14: true,
        });
        t.build().unwrap()
    }

    #[test]
    fn opposite_unit_charges_4_angstrom_apart() {
        let top = builder(&[1.0, -1.0], (0.0, 0.0)).build().unwrap();
        let model = MmModel::new(&top);
        let (vdw, elec) = all_pairs(&top, &model, &[[0.0; 3], [4.0, 0.0, 0.0]], None);
        assert_eq!(vdw, 0.0);
        assert!(
            (elec - -COULOMB_KCAL_ANGSTROM / 4.0).abs() < 1e-10,
            "{elec}"
        );
    }

    #[test]
    fn lj_energy_at_known_distance() {
        let top = builder(&[0.0, 0.0], (1.0e5, 1.0e2)).build().unwrap();
        let model = MmModel::new(&top);
        let (vdw, _) = all_pairs(&top, &model, &[[0.0; 3], [0.0, 3.0, 0.0]], None);
        let want = 1.0e5 / 3f64.powi(12) - 1.0e2 / 3f64.powi(6);
        assert!((vdw - want).abs() < 1e-12, "{vdw} vs {want}");
    }

    #[test]
    fn like_charges_repel() {
        let top = builder(&[1.0, 1.0], (0.0, 0.0)).build().unwrap();
        let model = MmModel::new(&top);
        let mut f = [[0.0; 3]; 2];
        all_pairs(&top, &model, &[[0.0; 3], [5.0, 0.0, 0.0]], Some(&mut f));
        assert!(f[0][0] < 0.0 && f[1][0] > 0.0, "{f:?}");
    }

    #[test]
    fn nonbonded_force_is_minus_gradient() {
        let top = builder(&[1.0, -0.5, 0.25], (1.0e5, 1.0e2)).build().unwrap();
        let model = MmModel::new(&top);
        let coords = [[0.0; 3], [3.0, 2.0, -1.0], [1.0, -3.0, 3.0]];
        let mut f = [[0.0; 3]; 3];
        let e = all_pairs(&top, &model, &coords, Some(&mut f));
        assert_eq!(e, all_pairs(&top, &model, &coords, None));
        let energy = |t: &Topology, c: &[[f64; 3]]| {
            let (v, e) = all_pairs(t, &model, c, None);
            v + e
        };
        assert_forces_match_gradient(&top, &coords, energy, &f, 1e-6);
    }

    #[test]
    fn excluded_pairs_have_no_regular_nonbonded_term() {
        let top = chain_14(&[1.0, 1.0, 1.0, 1.0], (1.0e5, 1.0e2), 1.2, 2.0);
        let model = MmModel::new(&top);
        let coords = [[0.0; 3], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [4.5, 0.0, 0.0]];
        assert_eq!(all_pairs(&top, &model, &coords, None), (0.0, 0.0));
    }

    #[test]
    fn one_four_pair_is_scaled_by_its_own_factors() {
        let top = chain_14(&[1.0, 0.0, 0.0, -1.0], (1.0e5, 1.0e2), 1.2, 2.0);
        let model = MmModel::new(&top);
        let coords = [[0.0; 3], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [4.5, 0.0, 0.0]];
        let (vdw, elec) = pairs_14(&top, &model, &coords, None, None);
        let r = 4.5f64;
        assert!((vdw - (1.0e5 / r.powi(12) - 1.0e2 / r.powi(6)) / 2.0).abs() < 1e-12);
        assert!((elec - -COULOMB_KCAL_ANGSTROM / r / 1.2).abs() < 1e-10);
    }

    #[test]
    fn one_four_force_is_minus_gradient() {
        let top = chain_14(&[0.7, 0.0, 0.0, -0.4], (1.0e5, 1.0e2), 1.2, 2.0);
        let model = MmModel::new(&top);
        let coords = [[0.0; 3], [1.4, 0.3, 0.0], [2.0, 1.6, 0.4], [3.1, 2.2, 1.5]];
        let mut f = [[0.0; 3]; 4];
        pairs_14(&top, &model, &coords, None, Some(&mut f));
        let energy = |t: &Topology, c: &[[f64; 3]]| {
            let (v, e) = pairs_14(t, &model, c, None, None);
            v + e
        };
        assert_forces_match_gradient(&top, &coords, energy, &f, 1e-6);
    }

    #[test]
    fn one_four_pairs_use_the_minimum_image_in_a_box() {
        let top = chain_14(&[1.0, 0.0, 0.0, -1.0], (0.0, 0.0), 1.0, 1.0);
        let model = MmModel::new(&top);
        // Atom 3 sits one box length away from its 4.5 Å image.
        let coords = [[0.0; 3], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [24.5, 0.0, 0.0]];
        let (_, elec) = pairs_14(&top, &model, &coords, Some(&[20.0; 3]), None);
        assert!(
            (elec - -COULOMB_KCAL_ANGSTROM / 4.5).abs() < 1e-10,
            "{elec}"
        );
    }

    #[test]
    fn coincident_atoms_are_skipped() {
        let top = builder(&[1.0, 1.0], (1.0e5, 1.0e2)).build().unwrap();
        let model = MmModel::new(&top);
        assert_eq!(
            all_pairs(&top, &model, &[[1.0; 3], [1.0; 3]], None),
            (0.0, 0.0)
        );
    }
}
