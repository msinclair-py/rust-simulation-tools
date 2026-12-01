//! Bond, angle and torsion kernels.
//!
//! * Bond: `E = k (r - r0)²`
//! * Angle: `E = k (θ - θ0)²`
//! * Torsion (proper and improper): `E = pk (1 + cos(nφ - γ))`, with `pk`
//!   the prmtop `DIHEDRAL_FORCE_CONSTANT` (already the half-barrier).
//!
//! Each kernel returns its energy and, given `forces`, adds `-dE/dx` into
//! it. A degenerate geometry (coincident atoms, a linear angle or torsion
//! arm) still contributes energy where it is defined but no force.

use rst_core::topology::Topology;

use crate::MmEnergy;

#[inline]
fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn add(f: &mut [f64; 3], v: [f64; 3], s: f64) {
    f[0] += v[0] * s;
    f[1] += v[1] * s;
    f[2] += v[2] * s;
}

/// Bond, angle and torsion energy of one frame; the nonbonded fields are 0.
pub fn bonded_energy(
    topology: &Topology,
    coords: &[[f64; 3]],
    mut forces: Option<&mut [[f64; 3]]>,
) -> MmEnergy {
    MmEnergy {
        bond: bonds(topology, coords, forces.as_deref_mut()),
        angle: angles(topology, coords, forces.as_deref_mut()),
        dihedral: dihedrals(topology, coords, forces),
        ..MmEnergy::default()
    }
}

/// Bond-stretch energy.
pub fn bonds(topology: &Topology, coords: &[[f64; 3]], mut forces: Option<&mut [[f64; 3]]>) -> f64 {
    let types = topology.bond_types();
    let mut energy = 0.0;
    for b in topology.bonds() {
        let t = types[b.ty];
        let rij = sub(&coords[b.i], &coords[b.j]);
        let r = dot(&rij, &rij).sqrt();
        let dr = r - t.r0;
        energy += t.k * dr * dr;
        if let Some(f) = forces.as_deref_mut() {
            if r > 1e-15 {
                let s = -2.0 * t.k * dr / r;
                add(&mut f[b.i], rij, s);
                add(&mut f[b.j], rij, -s);
            }
        }
    }
    energy
}

/// Angle-bend energy; `j` is the vertex.
pub fn angles(
    topology: &Topology,
    coords: &[[f64; 3]],
    mut forces: Option<&mut [[f64; 3]]>,
) -> f64 {
    let types = topology.angle_types();
    let mut energy = 0.0;
    for a in topology.angles() {
        let t = types[a.ty];
        let rji = sub(&coords[a.i], &coords[a.j]);
        let rjk = sub(&coords[a.k], &coords[a.j]);
        let rji_sq = dot(&rji, &rji);
        let rjk_sq = dot(&rjk, &rjk);
        let inv_len = 1.0 / (rji_sq * rjk_sq).sqrt();
        let cos_theta = (dot(&rji, &rjk) * inv_len).clamp(-1.0, 1.0);
        let dtheta = cos_theta.acos() - t.theta0;
        energy += t.k * dtheta * dtheta;

        let Some(f) = forces.as_deref_mut() else {
            continue;
        };
        let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
        if !inv_len.is_finite() || sin_theta < 1e-15 {
            continue;
        }
        // F_i = -dE/dθ · dθ/dx_i, with dθ/dx_i = -(r_jk/(|r_ji||r_jk|) -
        // cosθ r_ji/|r_ji|²) / sinθ; F_k by symmetry, F_j by translation.
        let p = -2.0 * t.k * dtheta / sin_theta;
        let fi = [0, 1, 2].map(|d| p * (cos_theta * rji[d] / rji_sq - rjk[d] * inv_len));
        let fk = [0, 1, 2].map(|d| p * (cos_theta * rjk[d] / rjk_sq - rji[d] * inv_len));
        add(&mut f[a.i], fi, 1.0);
        add(&mut f[a.k], fk, 1.0);
        add(
            &mut f[a.j],
            [fi[0] + fk[0], fi[1] + fk[1], fi[2] + fk[2]],
            -1.0,
        );
    }
    energy
}

/// Torsion energy of proper and improper dihedrals.
///
/// `φ = atan2(b̂2 · (m × n), m · n)` with `m = b1 × b2`, `n = b2 × b3`
/// (IUPAC sign); forces follow Blondel & Karplus, J. Comput. Chem. 17,
/// 1132 (1996).
pub fn dihedrals(
    topology: &Topology,
    coords: &[[f64; 3]],
    mut forces: Option<&mut [[f64; 3]]>,
) -> f64 {
    let types = topology.dihedral_types();
    let mut energy = 0.0;
    for d in topology.dihedrals() {
        let t = types[d.ty];
        let b1 = sub(&coords[d.j], &coords[d.i]);
        let b2 = sub(&coords[d.k], &coords[d.j]);
        let b3 = sub(&coords[d.l], &coords[d.k]);
        let m = cross(&b1, &b2);
        let n = cross(&b2, &b3);
        let b2_sq = dot(&b2, &b2);
        let b2_len = b2_sq.sqrt();
        let y = if b2_len > 0.0 {
            dot(&cross(&m, &n), &b2) / b2_len
        } else {
            0.0
        };
        let phi = y.atan2(dot(&m, &n));
        let arg = t.periodicity * phi - t.phase;
        energy += t.k * (1.0 + arg.cos());

        let Some(f) = forces.as_deref_mut() else {
            continue;
        };
        let m_sq = dot(&m, &m);
        let n_sq = dot(&n, &n);
        if m_sq < 1e-30 || n_sq < 1e-30 || b2_len < 1e-15 {
            continue;
        }
        let de_dphi = -t.k * t.periodicity * arg.sin();
        let c1 = dot(&b1, &b2) / b2_sq;
        let c3 = dot(&b3, &b2) / b2_sq;
        let fi = m.map(|v| v * de_dphi * b2_len / m_sq);
        let fl = n.map(|v| -v * de_dphi * b2_len / n_sq);
        add(&mut f[d.i], fi, 1.0);
        add(&mut f[d.l], fl, 1.0);
        add(&mut f[d.j], fi, -(c1 + 1.0));
        add(&mut f[d.j], fl, c3);
        add(&mut f[d.k], fl, -(c3 + 1.0));
        add(&mut f[d.k], fi, c1);
    }
    energy
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{assert_forces_match_gradient, builder};
    use rst_core::topology::{Angle, AngleType, Bond, BondType, Dihedral, DihedralType};
    use std::f64::consts::{FRAC_PI_2, PI};

    type Kernel = fn(&Topology, &[[f64; 3]], Option<&mut [[f64; 3]]>) -> f64;

    fn with_forces(kernel: Kernel, top: &Topology, coords: &[[f64; 3]]) -> (f64, Vec<[f64; 3]>) {
        let mut f = vec![[0.0; 3]; coords.len()];
        let e = kernel(top, coords, Some(&mut f));
        (e, f)
    }

    #[track_caller]
    fn assert_fd(kernel: Kernel, top: &Topology, coords: &[[f64; 3]]) {
        let (e, f) = with_forces(kernel, top, coords);
        assert_eq!(
            e,
            kernel(top, coords, None),
            "energy depends on force request"
        );
        assert_forces_match_gradient(top, coords, |t, c| kernel(t, c, None), &f, 1e-6);
    }

    fn bond_top(k: f64, r0: f64) -> Topology {
        let mut t = builder(&[0.0; 2], (0.0, 0.0));
        let ty = t.add_bond_type(BondType { k, r0 });
        t.add_bond(Bond { i: 0, j: 1, ty });
        t.build().unwrap()
    }

    fn angle_top(k: f64, theta0: f64) -> Topology {
        let mut t = builder(&[0.0; 3], (0.0, 0.0));
        let ty = t.add_angle_type(AngleType { k, theta0 });
        t.add_angle(Angle {
            i: 0,
            j: 1,
            k: 2,
            ty,
        });
        t.build().unwrap()
    }

    /// Torsions 0-1-2-3, one per `(pk, periodicity, phase)`.
    fn torsion_top(terms: &[(f64, f64, f64)], improper: bool) -> Topology {
        let mut t = builder(&[0.0; 4], (0.0, 0.0));
        for &(k, periodicity, phase) in terms {
            let ty = t.add_dihedral_type(DihedralType {
                k,
                periodicity,
                phase,
                scee: 1.2,
                scnb: 2.0,
            });
            t.add_dihedral(Dihedral {
                i: 0,
                j: 1,
                k: 2,
                l: 3,
                ty,
                improper,
                calc_14: false,
            });
        }
        t.build().unwrap()
    }

    const TORSION: [[f64; 3]; 4] = [
        [1.0, 0.3, -0.2],
        [0.0, 0.0, 0.0],
        [0.4, 0.1, 1.5],
        [-0.3, 1.2, 2.1],
    ];

    #[test]
    fn stretched_bond_energy_and_force() {
        let top = bond_top(300.0, 1.5);
        let (e, f) = with_forces(bonds, &top, &[[0.0; 3], [2.0, 0.0, 0.0]]);
        assert!((e - 75.0).abs() < 1e-12); // 300 · 0.5²
        assert_eq!(f, vec![[300.0, 0.0, 0.0], [-300.0, 0.0, 0.0]]);
    }

    #[test]
    fn bond_force_is_minus_gradient() {
        assert_fd(
            bonds,
            &bond_top(317.0, 1.522),
            &[[0.3, 0.7, -0.2], [1.1, -0.4, 0.9]],
        );
    }

    #[test]
    fn right_angle_energy() {
        let top = angle_top(50.0, PI);
        let e = angles(&top, &[[1.0, 0.0, 0.0], [0.0; 3], [0.0, 1.0, 0.0]], None);
        assert!((e - 50.0 * FRAC_PI_2 * FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn angle_force_is_minus_gradient() {
        assert_fd(
            angles,
            &angle_top(80.0, 1.9),
            &[[1.0, 0.2, 0.1], [0.0; 3], [-0.3, 0.8, 0.5]],
        );
    }

    #[test]
    fn angle_at_equilibrium_has_no_force() {
        let top = angle_top(80.0, FRAC_PI_2);
        let (e, f) = with_forces(angles, &top, &[[1.0, 0.0, 0.0], [0.0; 3], [0.0, 1.0, 0.0]]);
        assert!(e.abs() < 1e-14);
        assert!(f.iter().flatten().all(|v| v.abs() < 1e-12), "{f:?}");
    }

    #[test]
    fn trans_torsion_energy() {
        // φ = 180°: pk (1 + cos π) = 0.
        let top = torsion_top(&[(1.0, 1.0, 0.0)], false);
        let trans = [[1.0, 1.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]];
        assert!(dihedrals(&top, &trans, None).abs() < 1e-12);
    }

    #[test]
    fn torsion_sign_follows_iupac_convention() {
        // Looking down 1→2 (+z), atom 0 on +x and atom 3 on +y: φ = +90°,
        // so with γ = 90°, n = 1 the energy is pk (1 + cos 0) = 2 pk.
        let top = torsion_top(&[(1.5, 1.0, FRAC_PI_2)], false);
        let c = [[1.0, 0.0, 0.0], [0.0; 3], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]];
        assert!((dihedrals(&top, &c, None) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn torsion_force_is_minus_gradient() {
        assert_fd(dihedrals, &torsion_top(&[(2.5, 2.0, PI)], false), &TORSION);
        assert_fd(dihedrals, &torsion_top(&[(0.5, 3.0, 0.4)], false), &TORSION);
    }

    #[test]
    fn multi_term_torsion_force_is_minus_gradient() {
        let top = torsion_top(&[(1.0, 2.0, PI), (0.5, 3.0, 0.0), (0.2, 1.0, 1.1)], false);
        assert_fd(dihedrals, &top, &TORSION);
    }

    #[test]
    fn improper_force_is_minus_gradient() {
        assert_fd(dihedrals, &torsion_top(&[(10.5, 2.0, PI)], true), &TORSION);
    }

    #[test]
    fn bonded_forces_have_no_net_translation() {
        let mut t = builder(&[0.0; 4], (0.0, 0.0));
        let bt = t.add_bond_type(BondType { k: 300.0, r0: 1.5 });
        let at = t.add_angle_type(AngleType {
            k: 80.0,
            theta0: 1.91,
        });
        let dt = t.add_dihedral_type(DihedralType {
            k: 2.0,
            periodicity: 3.0,
            phase: 0.0,
            scee: 1.2,
            scnb: 2.0,
        });
        for i in 0..3 {
            t.add_bond(Bond {
                i,
                j: i + 1,
                ty: bt,
            });
        }
        for i in 0..2 {
            t.add_angle(Angle {
                i,
                j: i + 1,
                k: i + 2,
                ty: at,
            });
        }
        t.add_dihedral(Dihedral {
            i: 0,
            j: 1,
            k: 2,
            l: 3,
            ty: dt,
            improper: false,
            calc_14: false,
        });
        let top = t.build().unwrap();
        let mut f = [[0.0; 3]; 4];
        bonded_energy(&top, &TORSION, Some(&mut f));
        for d in 0..3 {
            let net: f64 = f.iter().map(|v| v[d]).sum();
            assert!(net.abs() < 1e-10, "net force {net} along {d}");
        }
    }

    #[test]
    fn empty_topology_has_zero_energy() {
        let top = builder(&[], (0.0, 0.0)).build().unwrap();
        assert_eq!(bonded_energy(&top, &[], Some(&mut [])), MmEnergy::default());
    }
}
