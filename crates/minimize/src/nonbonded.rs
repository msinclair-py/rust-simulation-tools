//! Direct-space Ewald non-bonded forces over a neighbour list (PBC only).
//!
//! The LJ kernel, exclusions and scaled charges come from [`rst_mm`]; this
//! module adds the `erfc(αr)/r` Ewald split, the cutoff and the minimum
//! image. Scaled 1-4 pairs are not handled here: they are full-strength
//! Coulomb and LJ, evaluated by [`rst_mm::nonbonded::pairs_14`].
//!
//! Energy is in kcal/mol, forces in kcal/(mol·Å), positions and box in Å.

use crate::neighbor_list::NeighborList;
use rst_core::topology::Topology;
use rst_mm::nonbonded::{delta, lj, MIN_R2};
use rst_mm::MmModel;

/// Fast rational approximation of the complementary error function.
///
/// Abramowitz & Stegun formula 7.1.26, max error ~ 1.5e-7.
#[inline]
pub(crate) fn erfc_approx(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t3 * t;
    let t5 = t4 * t;
    let poly = 0.254_829_592 * t - 0.284_496_736 * t2 + 1.421_413_741 * t3 - 1.453_152_027 * t4
        + 1.061_405_429 * t5;
    poly * (-x * x).exp()
}

/// LJ plus direct-space Ewald electrostatics for every non-excluded
/// neighbour-list pair within the cutoff, returning `(vdw, elec_direct)`.
///
/// Forces are **added** to `forces`.
pub fn compute_direct_space_forces(
    topology: &Topology,
    mm: &MmModel,
    positions: &[[f64; 3]],
    forces: &mut [[f64; 3]],
    neighbor_list: &NeighborList,
    box_dims: &[f64; 3],
    ewald_alpha: f64,
) -> (f64, f64) {
    let cutoff_sq = neighbor_list.cutoff * neighbor_list.cutoff;
    // 2α/√π
    let two_alpha_over_sqrt_pi = ewald_alpha * std::f64::consts::FRAC_2_SQRT_PI;
    let alpha_sq = ewald_alpha * ewald_alpha;
    let excluded = mm.excluded();
    let q = mm.scaled_charges();

    let mut vdw_energy = 0.0f64;
    let mut elec_energy = 0.0f64;

    for &(i, j) in &neighbor_list.pairs {
        if excluded.contains(i, j) {
            continue;
        }
        let d = delta(&positions[i], &positions[j], Some(box_dims));
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 >= cutoff_sq || r2 < MIN_R2 {
            continue;
        }

        let (a, b) = topology.lj_ab(i, j);
        let (e_lj, f_lj_over_r) = lj(a, b, r2);
        vdw_energy += e_lj;

        // E = q_i q_j erfc(αr)/r;
        // F/r = q_i q_j [erfc(αr)/r³ + 2α/√π exp(-α²r²)/r²]
        let r = r2.sqrt();
        let inv_r = 1.0 / r;
        let qq = q[i] * q[j];
        let erfc_val = erfc_approx(ewald_alpha * r);
        elec_energy += qq * erfc_val * inv_r;
        let f_elec_over_r = qq
            * (erfc_val * inv_r * inv_r * inv_r
                + two_alpha_over_sqrt_pi * (-alpha_sq * r2).exp() * inv_r * inv_r);

        let f = f_lj_over_r + f_elec_over_r;
        for k in 0..3 {
            forces[i][k] += f * d[k];
            forces[j][k] -= f * d[k];
        }
    }

    (vdw_energy, elec_energy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rst_core::topology::{Atom, Bond, BondType, LjTable, TopologyBuilder};
    use rst_core::units::COULOMB_KCAL_ANGSTROM;

    const BOX: [f64; 3] = [30.0; 3];

    /// One residue of atoms with the given charges, one LJ type with
    /// coefficients `(A, B)`, and the given bonds.
    fn topology(charges: &[f64], (a, b): (f64, f64), bonds: &[(usize, usize)]) -> Topology {
        let mut t = TopologyBuilder::new("nonbonded test");
        t.set_lj_table(LjTable::new(1, vec![0], vec![a], vec![b]));
        t.add_residue("RES");
        for &charge in charges {
            t.add_atom(Atom {
                name: "C".into(),
                amber_type: "CT".into(),
                lj_type: 0,
                charge,
                atomic_number: 6,
                mass: 12.0,
                radius: 1.7,
                screen: 0.72,
            });
        }
        let bt = t.add_bond_type(BondType { k: 300.0, r0: 1.5 });
        for &(i, j) in bonds {
            t.add_bond(Bond { i, j, ty: bt });
        }
        t.build().unwrap()
    }

    /// `(vdw, elec, forces)` of the direct-space sum with a 14 Å cutoff.
    fn direct(top: &Topology, positions: &[[f64; 3]], alpha: f64) -> (f64, f64, Vec<[f64; 3]>) {
        let mut nlist = NeighborList::new(14.0, 0.0);
        nlist.build(positions, &BOX);
        let mm = MmModel::new(top);
        let mut forces = vec![[0.0; 3]; positions.len()];
        let (vdw, elec) =
            compute_direct_space_forces(top, &mm, positions, &mut forces, &nlist, &BOX, alpha);
        (vdw, elec, forces)
    }

    #[test]
    fn lj_repels_at_short_range() {
        let top = topology(&[0.0, 0.0], (1.0e6, 1.0e3), &[]);
        let (vdw, elec, f) = direct(&top, &[[10.0, 15.0, 15.0], [12.0, 15.0, 15.0]], 0.0);
        assert!(vdw > 0.0);
        assert_eq!(elec, 0.0);
        assert!(f[0][0] < 0.0 && f[1][0] > 0.0, "{f:?}");
        assert!((f[0][0] + f[1][0]).abs() < 1e-10);
    }

    #[test]
    fn zero_alpha_gives_full_coulomb() {
        let top = topology(&[1.0, -1.0], (0.0, 0.0), &[]);
        let (_, elec, _) = direct(&top, &[[10.0, 15.0, 15.0], [14.0, 15.0, 15.0]], 0.0);
        assert!(
            (elec / (-COULOMB_KCAL_ANGSTROM / 4.0) - 1.0).abs() < 1e-6,
            "{elec}"
        ); // erfc_approx(0) ≈ 1 to 1.5e-7
    }

    #[test]
    fn pairs_interact_through_the_periodic_boundary() {
        let top = topology(&[1.0, -1.0], (0.0, 0.0), &[]);
        // 26 Å apart in the box, 4 Å through the boundary.
        let (_, elec, _) = direct(&top, &[[2.0, 15.0, 15.0], [28.0, 15.0, 15.0]], 0.0);
        assert!(
            (elec / (-COULOMB_KCAL_ANGSTROM / 4.0) - 1.0).abs() < 1e-6,
            "{elec}"
        ); // erfc_approx(0) ≈ 1 to 1.5e-7
    }

    #[test]
    fn excluded_pair_is_skipped() {
        let top = topology(&[1.0, 1.0], (1.0e6, 1.0e3), &[(0, 1)]);
        let (vdw, elec, f) = direct(&top, &[[10.0, 15.0, 15.0], [12.0, 15.0, 15.0]], 0.0);
        assert_eq!((vdw, elec), (0.0, 0.0));
        assert_eq!(f, vec![[0.0; 3]; 2]);
    }

    #[test]
    fn ewald_splitting_reduces_direct_energy() {
        let top = topology(&[1.0, 1.0], (0.0, 0.0), &[]);
        let pos = [[10.0, 15.0, 15.0], [15.0, 15.0, 15.0]];
        let (_, full, _) = direct(&top, &pos, 0.0);
        let (_, split, _) = direct(&top, &pos, 0.3);
        assert!(0.0 < split && split < full, "{split} vs {full}");
    }

    #[test]
    fn direct_force_is_minus_gradient() {
        let top = topology(&[1.0, -0.5, 0.25], (1.0e5, 1.0e2), &[]);
        let pos = [[10.0, 15.0, 15.0], [13.0, 17.0, 14.0], [11.0, 12.0, 18.0]];
        let (_, _, f) = direct(&top, &pos, 0.2);
        let h = 1e-6;
        for atom in 0..3 {
            for dim in 0..3 {
                let mut p = pos;
                let mut m = pos;
                p[atom][dim] += h;
                m[atom][dim] -= h;
                let e = |x: &[[f64; 3]]| {
                    let (v, el, _) = direct(&top, x, 0.2);
                    v + el
                };
                let numeric = -(e(&p) - e(&m)) / (2.0 * h);
                // erfc_approx is accurate to ~1e-7, so its derivative is
                // not exactly the analytic Gaussian term.
                assert!(
                    (numeric - f[atom][dim]).abs() < 1e-4 * numeric.abs().max(1.0),
                    "atom {atom} dim {dim}: {} vs {numeric}",
                    f[atom][dim]
                );
            }
        }
    }

    #[test]
    fn erfc_approx_accuracy() {
        for (x, expected) in [
            (0.0, 1.0),
            (0.5, 0.4795),
            (1.0, 0.1573),
            (2.0, 0.00468),
            (3.0, 0.0000221),
        ] {
            let rel_err = ((erfc_approx(x) - expected) / expected).abs();
            assert!(rel_err < 0.01, "erfc({x}) = {}", erfc_approx(x));
        }
    }
}
