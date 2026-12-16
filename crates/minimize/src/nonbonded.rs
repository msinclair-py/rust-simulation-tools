//! Direct-space Ewald non-bonded forces over a neighbour list (PBC only).
//!
//! The LJ kernel, exclusions and scaled charges come from [`rst_mm`]; this
//! module adds the `erfc(αr)/r` Ewald split, the cutoff and the minimum
//! image. Scaled 1-4 pairs are not handled here: they are full-strength
//! Coulomb and LJ, evaluated by [`rst_mm::nonbonded::pairs_14`].
//!
//! Energy is in kcal/mol, forces in kcal/(mol·Å), positions and box in Å.

use crate::neighbor_list::NeighborList;
use rayon::prelude::*;
use rst_core::topology::Topology;
use rst_mm::nonbonded::MIN_R2;
use rst_mm::MmModel;

/// Minimum neighbor-list pair count to engage Rayon parallelism in direct-space.
pub(crate) const DIRECT_PAR_THRESHOLD: usize = 16_384;

/// Fast rational approximation of the complementary error function and `exp(-x^2)`.
///
/// Abramowitz & Stegun formula 7.1.26 (max error ~ 1.5e-7) evaluated in Horner
/// form, returning `(erfc(x), exp(-x^2))` with a single `exp()` call.
#[inline(always)]
pub(crate) fn erfc_and_exp(x: f64) -> (f64, f64) {
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let exp_mx2 = (-x * x).exp();
    (poly * exp_mx2, exp_mx2)
}

/// Evaluate a slice of pre-filtered `(u32, u32)` nonbonded pairs, accumulating
/// forces into `forces` and returning `(vdw, elec_direct)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_direct_pairs(
    pairs: &[(u32, u32)],
    topology: &Topology,
    q: &[f64],
    positions: &[[f64; 3]],
    forces: &mut [[f64; 3]],
    box_dims: &[f64; 3],
    inv_box: &[f64; 3],
    cutoff_sq: f64,
    ewald_alpha: f64,
    two_alpha_over_sqrt_pi: f64,
) -> (f64, f64) {
    let lx = box_dims[0];
    let ly = box_dims[1];
    let lz = box_dims[2];
    let inv_lx = inv_box[0];
    let inv_ly = inv_box[1];
    let inv_lz = inv_box[2];

    let mut vdw_energy = 0.0f64;
    let mut elec_energy = 0.0f64;

    for &(i_u32, j_u32) in pairs {
        let i = i_u32 as usize;
        let j = j_u32 as usize;

        let pi = positions[i];
        let pj = positions[j];
        let mut dx = pi[0] - pj[0];
        dx -= (dx * inv_lx).round() * lx;
        let mut dy = pi[1] - pj[1];
        dy -= (dy * inv_ly).round() * ly;
        let mut dz = pi[2] - pj[2];
        dz -= (dz * inv_lz).round() * lz;

        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 >= cutoff_sq || r2 < MIN_R2 {
            continue;
        }

        let inv_r2 = 1.0 / r2;
        let mut f_over_r = 0.0f64;

        let (a, b) = topology.lj_ab(i, j);
        if a != 0.0 || b != 0.0 {
            let inv_r6 = inv_r2 * inv_r2 * inv_r2;
            let inv_r12 = inv_r6 * inv_r6;
            vdw_energy += a * inv_r12 - b * inv_r6;
            f_over_r += (12.0 * a * inv_r12 - 6.0 * b * inv_r6) * inv_r2;
        }

        let qq = q[i] * q[j];
        if qq != 0.0 {
            // E = q_i q_j erfc(αr)/r;
            // F/r = q_i q_j [erfc(αr)/r³ + 2α/√π exp(-α²r²)/r²]
            let r = r2.sqrt();
            let inv_r = 1.0 / r;
            let (erfc_val, exp_val) = erfc_and_exp(ewald_alpha * r);
            let erfc_over_r = erfc_val * inv_r;
            elec_energy += qq * erfc_over_r;
            f_over_r += qq * (erfc_over_r + two_alpha_over_sqrt_pi * exp_val) * inv_r2;
        }

        if f_over_r != 0.0 {
            let fx = f_over_r * dx;
            let fy = f_over_r * dy;
            let fz = f_over_r * dz;
            forces[i][0] += fx;
            forces[i][1] += fy;
            forces[i][2] += fz;
            forces[j][0] -= fx;
            forces[j][1] -= fy;
            forces[j][2] -= fz;
        }
    }

    (vdw_energy, elec_energy)
}

/// LJ plus direct-space Ewald electrostatics for every non-excluded
/// neighbour-list pair within the cutoff, returning `(vdw, elec_direct)`.
///
/// Forces are **added** to `forces`. When `neighbor_list.pairs.len() >= 16_384`,
/// evaluation is parallelized across threads using reusable per-thread force
/// buffers in `thread_forces`.
#[allow(clippy::too_many_arguments)]
pub fn compute_direct_space_forces(
    topology: &Topology,
    mm: &MmModel,
    positions: &[[f64; 3]],
    forces: &mut [[f64; 3]],
    neighbor_list: &NeighborList,
    box_dims: &[f64; 3],
    ewald_alpha: f64,
    thread_forces: &mut Vec<Vec<[f64; 3]>>,
) -> (f64, f64) {
    let cutoff_sq = neighbor_list.cutoff * neighbor_list.cutoff;
    let two_alpha_over_sqrt_pi = ewald_alpha * std::f64::consts::FRAC_2_SQRT_PI;
    let inv_box = [1.0 / box_dims[0], 1.0 / box_dims[1], 1.0 / box_dims[2]];
    let q = mm.scaled_charges();
    let pairs = &neighbor_list.pairs;

    let n_threads = rayon::current_num_threads();
    if pairs.len() < DIRECT_PAR_THRESHOLD || n_threads <= 1 {
        return eval_direct_pairs(
            pairs,
            topology,
            q,
            positions,
            forces,
            box_dims,
            &inv_box,
            cutoff_sq,
            ewald_alpha,
            two_alpha_over_sqrt_pi,
        );
    }

    let n_atoms = positions.len();
    let chunk_size = pairs.len().div_ceil(n_threads);
    let n_chunks = pairs.len().div_ceil(chunk_size);

    if thread_forces.len() < n_chunks {
        thread_forces.resize_with(n_chunks, || vec![[0.0; 3]; n_atoms]);
    }
    for buf in &mut thread_forces[..n_chunks] {
        if buf.len() != n_atoms {
            buf.resize(n_atoms, [0.0; 3]);
        }
    }

    let (vdw_energy, elec_energy) = pairs
        .par_chunks(chunk_size)
        .zip(thread_forces[..n_chunks].par_iter_mut())
        .map(|(chunk, local_forces)| {
            local_forces.fill([0.0; 3]);
            eval_direct_pairs(
                chunk,
                topology,
                q,
                positions,
                local_forces,
                box_dims,
                &inv_box,
                cutoff_sq,
                ewald_alpha,
                two_alpha_over_sqrt_pi,
            )
        })
        .reduce(|| (0.0, 0.0), |(v1, e1), (v2, e2)| (v1 + v2, e1 + e2));

    for buf in &thread_forces[..n_chunks] {
        for (dst, src) in forces.iter_mut().zip(buf.iter()) {
            dst[0] += src[0];
            dst[1] += src[1];
            dst[2] += src[2];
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
        nlist.build(top, positions, &BOX);
        let mm = MmModel::new(top);
        let mut forces = vec![[0.0; 3]; positions.len()];
        let mut scratch = Vec::new();
        let (vdw, elec) = compute_direct_space_forces(
            top,
            &mm,
            positions,
            &mut forces,
            &nlist,
            &BOX,
            alpha,
            &mut scratch,
        );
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
            let (erfc_v, exp_v) = erfc_and_exp(x);
            let rel_err = ((erfc_v - expected) / expected).abs();
            assert!(rel_err < 0.01, "erfc({x}) = {erfc_v}");
            assert!((exp_v - (-x * x).exp()).abs() < 1e-15);
        }
    }

    #[test]
    fn parallel_direct_space_matches_serial_above_threshold() {
        // 320 atoms on a 3D grid inside a 24 Å box with 11 Å cutoff -> > 20,000 pairs (>= 16,384).
        let mut charges = Vec::new();
        let mut positions = Vec::new();
        let box_dims = [24.0; 3];
        let mut idx = 0usize;
        for ix in 0..8 {
            for iy in 0..8 {
                for iz in 0..5 {
                    positions.push([
                        ix as f64 * 3.0 + 0.5,
                        iy as f64 * 3.0 + 0.5,
                        iz as f64 * 4.8 + 0.5,
                    ]);
                    charges.push(if idx.is_multiple_of(2) { 0.4 } else { -0.4 });
                    idx += 1;
                }
            }
        }
        let top = topology(&charges, (1.0e5, 1.0e2), &[]);
        let mm = MmModel::new(&top);
        let mut nlist = NeighborList::new(11.0, 1.0);
        nlist.build(&top, &positions, &box_dims);
        assert!(
            nlist.pairs.len() >= DIRECT_PAR_THRESHOLD,
            "expected >= {} pairs, got {}",
            DIRECT_PAR_THRESHOLD,
            nlist.pairs.len()
        );

        let alpha = 0.3;
        let inv_box = [1.0 / box_dims[0], 1.0 / box_dims[1], 1.0 / box_dims[2]];
        let mut f_serial = vec![[0.0; 3]; positions.len()];
        let (vdw_s, elec_s) = eval_direct_pairs(
            &nlist.pairs,
            &top,
            mm.scaled_charges(),
            &positions,
            &mut f_serial,
            &box_dims,
            &inv_box,
            nlist.cutoff * nlist.cutoff,
            alpha,
            alpha * std::f64::consts::FRAC_2_SQRT_PI,
        );

        let mut f_par = vec![[0.0; 3]; positions.len()];
        let mut scratch = Vec::new();
        let (vdw_p, elec_p) = compute_direct_space_forces(
            &top,
            &mm,
            &positions,
            &mut f_par,
            &nlist,
            &box_dims,
            alpha,
            &mut scratch,
        );

        assert!(
            (vdw_p - vdw_s).abs() < 1e-10 * vdw_s.abs().max(1.0),
            "vdw mismatch: par={vdw_p} vs serial={vdw_s}"
        );
        assert!(
            (elec_p - elec_s).abs() < 1e-10 * elec_s.abs().max(1.0),
            "elec mismatch: par={elec_p} vs serial={elec_s}"
        );
        for (i, (fp, fs)) in f_par.iter().zip(f_serial.iter()).enumerate() {
            for d in 0..3 {
                assert!(
                    (fp[d] - fs[d]).abs() < 1e-10 * fs[d].abs().max(1.0),
                    "force mismatch at atom {i} dim {d}: par={} vs serial={}",
                    fp[d],
                    fs[d]
                );
            }
        }
    }
}
