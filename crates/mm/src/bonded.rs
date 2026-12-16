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

use rst_core::forcefield::CmapGrid;
use rst_core::topology::Topology;

use crate::{MmEnergy, MmModel};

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

/// Bond, angle, torsion and CMAP energy of one frame; the nonbonded fields are 0.
pub fn bonded_energy(
    topology: &Topology,
    model: &MmModel,
    coords: &[[f64; 3]],
    mut forces: Option<&mut [[f64; 3]]>,
) -> MmEnergy {
    MmEnergy {
        bond: bonds(topology, coords, forces.as_deref_mut()),
        angle: angles(topology, coords, forces.as_deref_mut()),
        dihedral: dihedrals(topology, coords, forces.as_deref_mut()),
        cmap: cmaps(topology, model, coords, forces),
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

/// Geometry of torsion `i-j-k-l`: IUPAC angle `φ ∈ [-π, π]` and
/// Blondel & Karplus force projection (J. Comput. Chem. 17, 1132, 1996).
struct Torsion {
    atoms: [usize; 4],
    b1: [f64; 3],
    b2: [f64; 3],
    b3: [f64; 3],
    m: [f64; 3],
    n: [f64; 3],
    b2_sq: f64,
    b2_len: f64,
    phi: f64,
}

impl Torsion {
    #[inline]
    fn new(coords: &[[f64; 3]], atoms: [usize; 4]) -> Self {
        let [i, j, k, l] = atoms;
        let b1 = sub(&coords[j], &coords[i]);
        let b2 = sub(&coords[k], &coords[j]);
        let b3 = sub(&coords[l], &coords[k]);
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
        Self {
            atoms,
            b1,
            b2,
            b3,
            m,
            n,
            b2_sq,
            b2_len,
            phi,
        }
    }

    /// Accumulate `-dE/dx = -(dE/dφ) ∇φ` onto the four atoms.
    #[inline]
    fn add_forces(&self, f: &mut [[f64; 3]], de_dphi: f64) {
        let m_sq = dot(&self.m, &self.m);
        let n_sq = dot(&self.n, &self.n);
        if m_sq < 1e-30 || n_sq < 1e-30 || self.b2_len < 1e-15 {
            return;
        }
        let [i, j, k, l] = self.atoms;
        let c1 = dot(&self.b1, &self.b2) / self.b2_sq;
        let c3 = dot(&self.b3, &self.b2) / self.b2_sq;
        let fi = self.m.map(|v| v * de_dphi * self.b2_len / m_sq);
        let fl = self.n.map(|v| -v * de_dphi * self.b2_len / n_sq);
        add(&mut f[i], fi, 1.0);
        add(&mut f[l], fl, 1.0);
        add(&mut f[j], fi, -(c1 + 1.0));
        add(&mut f[j], fl, c3);
        add(&mut f[k], fl, -(c3 + 1.0));
        add(&mut f[k], fi, c1);
    }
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
    let dihedrals = topology.dihedrals();
    if dihedrals.is_empty() {
        return 0.0;
    }

    let mut energy = 0.0;
    let mut cached: Option<Torsion> = None;
    let mut pending_de_dphi = 0.0;

    for d in dihedrals {
        let atoms = [d.i, d.j, d.k, d.l];
        let same_quartet = cached.as_ref().is_some_and(|t| t.atoms == atoms);
        if !same_quartet {
            if let (Some(prev), Some(f)) = (cached.as_ref(), forces.as_deref_mut()) {
                if pending_de_dphi != 0.0 {
                    prev.add_forces(f, pending_de_dphi);
                }
            }
            cached = Some(Torsion::new(coords, atoms));
            pending_de_dphi = 0.0;
        }
        let tor = cached.as_ref().unwrap();
        let t = types[d.ty];
        let arg = t.periodicity * tor.phi - t.phase;
        if forces.is_some() {
            let (sin_a, cos_a) = arg.sin_cos();
            energy += t.k * (1.0 + cos_a);
            pending_de_dphi += -t.k * t.periodicity * sin_a;
        } else {
            energy += t.k * (1.0 + arg.cos());
        }
    }

    if let (Some(prev), Some(f)) = (cached.as_ref(), forces) {
        if pending_de_dphi != 0.0 {
            prev.add_forces(f, pending_de_dphi);
        }
    }

    energy
}

/// Precomputed periodic bicubic spline patches for one [`CmapGrid`].
#[derive(Debug, Clone)]
pub(crate) struct CmapSpline {
    resolution: usize,
    inv_step: f64,
    /// `resolution²` patches, each `C[a][b]` for `t1^a * t2^b` on `[0, 1]²`.
    patches: Vec<[[f64; 4]; 4]>,
}

/// Precomputed tridiagonal factorization and Sherman-Morrison auxiliary vector
/// for unit-spaced periodic cubic spline slopes on `n` knots.
struct PeriodicSplineSolver {
    n: usize,
    /// `1.0 / diag[i]` after forward elimination.
    inv_diag: Vec<f64>,
    /// Multipliers `w[i] = 1.0 / diag[i - 1]` for `i = 1..n`.
    w: Vec<f64>,
    /// Solution to `T * qq = u` for Sherman-Morrison cyclic update.
    qq: Vec<f64>,
    /// `1.0 / (1.0 + qq[0] + qq[n - 1])`.
    inv_denom: f64,
}

impl PeriodicSplineSolver {
    fn new(n: usize) -> Self {
        if n <= 2 {
            return Self {
                n,
                inv_diag: Vec::new(),
                w: Vec::new(),
                qq: Vec::new(),
                inv_denom: 0.0,
            };
        }
        let mut diag = vec![4.0; n];
        diag[0] = 3.0;
        diag[n - 1] = 3.0;
        let mut w = vec![0.0; n];
        for i in 1..n {
            let wi = 1.0 / diag[i - 1];
            w[i] = wi;
            diag[i] -= wi;
        }
        let inv_diag: Vec<f64> = diag.iter().map(|&d| 1.0 / d).collect();

        // Solve T * qq = u where u = [1, 0, ..., 0, 1].
        let mut qq = vec![0.0; n];
        qq[0] = 1.0;
        qq[n - 1] = 1.0;
        for i in 1..n {
            qq[i] -= w[i] * qq[i - 1];
        }
        qq[n - 1] *= inv_diag[n - 1];
        for i in (0..n - 1).rev() {
            qq[i] = (qq[i] - qq[i + 1]) * inv_diag[i];
        }
        let inv_denom = 1.0 / (1.0 + qq[0] + qq[n - 1]);

        Self {
            n,
            inv_diag,
            w,
            qq,
            inv_denom,
        }
    }

    /// Solve periodic cubic spline slopes for `y` into `out` (both of length `n`),
    /// reusing `out` as scratch space with zero allocations.
    #[inline]
    fn solve_into(&self, y: &[f64], out: &mut [f64]) {
        let n = self.n;
        if n <= 2 {
            out[..n].fill(0.0);
            return;
        }
        out[0] = 3.0 * (y[1] - y[n - 1]);
        for i in 1..n - 1 {
            out[i] = 3.0 * (y[i + 1] - y[i - 1]);
        }
        out[n - 1] = 3.0 * (y[0] - y[n - 2]);

        for i in 1..n {
            out[i] -= self.w[i] * out[i - 1];
        }
        out[n - 1] *= self.inv_diag[n - 1];
        for i in (0..n - 1).rev() {
            out[i] = (out[i] - out[i + 1]) * self.inv_diag[i];
        }
        let factor = (out[0] + out[n - 1]) * self.inv_denom;
        for i in 0..n {
            out[i] -= factor * self.qq[i];
        }
    }
}

impl CmapSpline {
    pub(crate) fn from_grid(grid: &CmapGrid) -> Self {
        let n = grid.resolution;
        if n == 0 {
            return Self {
                resolution: 0,
                inv_step: 0.0,
                patches: Vec::new(),
            };
        }
        let f = &grid.values;
        let solver = PeriodicSplineSolver::new(n);

        let mut col = vec![0.0; n];
        let mut slope_buf = vec![0.0; n];

        let mut f1 = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..n {
                col[i] = f[i * n + j];
            }
            solver.solve_into(&col, &mut slope_buf);
            for i in 0..n {
                f1[i * n + j] = slope_buf[i];
            }
        }

        let mut f2 = vec![0.0; n * n];
        for i in 0..n {
            let row = &f[i * n..(i + 1) * n];
            solver.solve_into(row, &mut f2[i * n..(i + 1) * n]);
        }

        let mut f12 = vec![0.0; n * n];
        for i in 0..n {
            let row = &f1[i * n..(i + 1) * n];
            solver.solve_into(row, &mut f12[i * n..(i + 1) * n]);
        }

        let mut patches = Vec::with_capacity(n * n);
        for i in 0..n {
            let ip = if i + 1 < n { i + 1 } else { 0 };
            let row_i = i * n;
            let row_ip = ip * n;
            for j in 0..n {
                let jp = if j + 1 < n { j + 1 } else { 0 };
                let g = [
                    [f[row_i + j], f[row_i + jp], f2[row_i + j], f2[row_i + jp]],
                    [
                        f[row_ip + j],
                        f[row_ip + jp],
                        f2[row_ip + j],
                        f2[row_ip + jp],
                    ],
                    [
                        f1[row_i + j],
                        f1[row_i + jp],
                        f12[row_i + j],
                        f12[row_i + jp],
                    ],
                    [
                        f1[row_ip + j],
                        f1[row_ip + jp],
                        f12[row_ip + j],
                        f12[row_ip + jp],
                    ],
                ];
                // Unrolled H * g for Hermite basis matrix H = [[1,0,0,0],[0,0,1,0],[-3,3,-2,-1],[2,-2,1,1]].
                let mut hg = [[0.0; 4]; 4];
                for b in 0..4 {
                    let g0 = g[0][b];
                    let g1 = g[1][b];
                    let g2 = g[2][b];
                    let g3 = g[3][b];
                    hg[0][b] = g0;
                    hg[1][b] = g2;
                    hg[2][b] = 3.0 * (g1 - g0) - 2.0 * g2 - g3;
                    hg[3][b] = 2.0 * (g0 - g1) + g2 + g3;
                }
                // Unrolled (H * g) * H^T.
                let mut c = [[0.0; 4]; 4];
                for a in 0..4 {
                    let h0 = hg[a][0];
                    let h1 = hg[a][1];
                    let h2 = hg[a][2];
                    let h3 = hg[a][3];
                    c[a][0] = h0;
                    c[a][1] = h2;
                    c[a][2] = 3.0 * (h1 - h0) - 2.0 * h2 - h3;
                    c[a][3] = 2.0 * (h0 - h1) + h2 + h3;
                }
                patches.push(c);
            }
        }
        Self {
            resolution: n,
            inv_step: n as f64 / std::f64::consts::TAU,
            patches,
        }
    }

    /// `(E, dE/dφ, dE/dψ)` at `(φ, ψ)` (radians) on the `[-π, π)²` periodic grid.
    #[inline]
    fn eval(&self, phi: f64, psi: f64) -> (f64, f64, f64) {
        let n = self.resolution;
        if n == 0 {
            return (0.0, 0.0, 0.0);
        }
        let s1 = ((phi + std::f64::consts::PI) * self.inv_step).rem_euclid(n as f64);
        let s2 = ((psi + std::f64::consts::PI) * self.inv_step).rem_euclid(n as f64);
        let f1 = s1.floor();
        let f2 = s2.floor();
        let i = (f1 as usize) % n;
        let j = (f2 as usize) % n;
        let t1 = s1 - f1;
        let t2 = s2 - f2;
        let c = &self.patches[i * n + j];

        // Horner evaluation along t2 for each t1 power, then along t1.
        let r0 = ((c[0][3] * t2 + c[0][2]) * t2 + c[0][1]) * t2 + c[0][0];
        let r1 = ((c[1][3] * t2 + c[1][2]) * t2 + c[1][1]) * t2 + c[1][0];
        let r2 = ((c[2][3] * t2 + c[2][2]) * t2 + c[2][1]) * t2 + c[2][0];
        let r3 = ((c[3][3] * t2 + c[3][2]) * t2 + c[3][1]) * t2 + c[3][0];

        let dr0 = (3.0 * c[0][3] * t2 + 2.0 * c[0][2]) * t2 + c[0][1];
        let dr1 = (3.0 * c[1][3] * t2 + 2.0 * c[1][2]) * t2 + c[1][1];
        let dr2 = (3.0 * c[2][3] * t2 + 2.0 * c[2][2]) * t2 + c[2][1];
        let dr3 = (3.0 * c[3][3] * t2 + 2.0 * c[3][2]) * t2 + c[3][1];

        let e = ((r3 * t1 + r2) * t1 + r1) * t1 + r0;
        let de_dt1 = (3.0 * r3 * t1 + 2.0 * r2) * t1 + r1;
        let de_dt2 = ((dr3 * t1 + dr2) * t1 + dr1) * t1 + dr0;

        (e, de_dt1 * self.inv_step, de_dt2 * self.inv_step)
    }
}

/// CMAP backbone correction energy and forces.
pub fn cmaps(
    topology: &Topology,
    model: &MmModel,
    coords: &[[f64; 3]],
    mut forces: Option<&mut [[f64; 3]]>,
) -> f64 {
    let mut energy = 0.0;
    for term in topology.cmaps() {
        let [a0, a1, a2, a3, a4] = term.atoms;
        let phi = Torsion::new(coords, [a0, a1, a2, a3]);
        let psi = Torsion::new(coords, [a1, a2, a3, a4]);
        let (e, de_dphi, de_dpsi) = model.cmap_spline(term.grid).eval(phi.phi, psi.phi);
        energy += e;
        if let Some(f) = forces.as_deref_mut() {
            phi.add_forces(f, de_dphi);
            psi.add_forces(f, de_dpsi);
        }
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
        let model = MmModel::new(&top);
        let mut f = [[0.0; 3]; 4];
        bonded_energy(&top, &model, &TORSION, Some(&mut f));
        for d in 0..3 {
            let net: f64 = f.iter().map(|v| v[d]).sum();
            assert!(net.abs() < 1e-10, "net force {net} along {d}");
        }
    }

    #[test]
    fn empty_topology_has_zero_energy() {
        let top = builder(&[], (0.0, 0.0)).build().unwrap();
        let model = MmModel::new(&top);
        assert_eq!(
            bonded_energy(&top, &model, &[], Some(&mut [])),
            MmEnergy::default()
        );
    }

    #[test]
    fn cmap_at_grid_knots_selects_phi_row_and_psi_column_with_wraparound() {
        use rst_core::forcefield::CmapGrid;
        use rst_core::topology::CmapTerm;

        let mut t = builder(&[0.0; 5], (0.0, 0.0));
        let values: Vec<f64> = (1..=16).map(f64::from).collect();
        let grid = t.add_cmap_grid(CmapGrid {
            title: "test".into(),
            resolution: 4,
            values,
        });
        t.add_cmap(CmapTerm {
            atoms: [0, 1, 2, 3, 4],
            grid,
        });
        let top = t.build().unwrap();
        let model = MmModel::new(&top);

        // φ(0-1-2-3) = +90° (row 3), ψ(1-2-3-4) = -90° (col 1) -> 3*4 + 1 + 1 = 14.0
        let at_90_neg90 = [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        assert!((cmaps(&top, &model, &at_90_neg90, None) - 14.0).abs() < 1e-12);

        // φ(0-1-2-3) = +90° (row 3), ψ(1-2-3-4) = +180° -> wraps to -180° (col 0) -> 13.0
        let at_90_pos180 = [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 2.0],
        ];
        assert!((cmaps(&top, &model, &at_90_pos180, None) - 13.0).abs() < 1e-12);
    }

    #[test]
    fn cmap_interpolates_with_periodic_bicubic_spline_across_boundary() {
        use rst_core::forcefield::CmapGrid;
        use rst_core::topology::CmapTerm;

        // Grid f(i, j) = u_i + 2 v_j + 4 u_i v_j on N = 4 (-180°, -90°, 0°, +90°)
        // with u = [0, 1, 0, -1], v = [1, 0, -1, 0].
        // Periodic cubic spline slopes are ±1.5 at the zero crossings, so at
        // cell midpoints φ = +135° (wrapping +90° -> -180°) and ψ = -45°
        // (-90° -> 0°), S_u = S_v = -11/16 and E = -11/16 - 22/16 + 4(121/256) = -11/64.
        let mut t = builder(&[0.0; 5], (0.0, 0.0));
        let grid = t.add_cmap_grid(CmapGrid {
            title: "worked".into(),
            resolution: 4,
            values: vec![
                2.0, 0.0, -2.0, 0.0, //
                7.0, 1.0, -5.0, 1.0, //
                2.0, 0.0, -2.0, 0.0, //
                -3.0, -1.0, 1.0, -1.0,
            ],
        });
        t.add_cmap(CmapTerm {
            atoms: [0, 1, 2, 3, 4],
            grid,
        });
        let top = t.build().unwrap();
        let model = MmModel::new(&top);

        let coords = [
            [1.0, -1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
        ];
        let got = cmaps(&top, &model, &coords, None);
        assert!((got - (-11.0 / 64.0)).abs() < 1e-12, "got {got}");
    }

    #[test]
    fn cmap_force_is_minus_gradient() {
        use crate::test_support::asymmetric_cmap_grid;
        use rst_core::topology::CmapTerm;

        let mut t = builder(&[0.0; 5], (0.0, 0.0));
        let grid = t.add_cmap_grid(asymmetric_cmap_grid());
        t.add_cmap(CmapTerm {
            atoms: [0, 1, 2, 3, 4],
            grid,
        });
        let top = t.build().unwrap();
        let model = MmModel::new(&top);

        // General non-symmetric 5-atom geometry, plus a geometry right on the
        // ±180° periodic seam (trans φ and near-trans ψ).
        let general = [
            [1.1, -0.7, 0.2],
            [0.0, 0.0, 0.0],
            [0.3, 0.2, 1.45],
            [-0.4, 1.3, 1.9],
            [0.8, 2.1, 1.2],
        ];
        let near_seam = [
            [-0.02, -1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.5],
            [0.0, 1.4, 1.5],
            [0.03, 1.4, 3.0],
        ];
        for coords in [&general, &near_seam] {
            let mut f = vec![[0.0; 3]; 5];
            let e = cmaps(&top, &model, coords, Some(&mut f));
            assert_eq!(e, cmaps(&top, &model, coords, None));
            assert!(f.iter().flatten().any(|&v| v.abs() > 1e-3), "{f:?}");
            assert_forces_match_gradient(
                &top,
                coords,
                |tp, c| cmaps(tp, &model, c, None),
                &f,
                1e-6,
            );
            for d in 0..3 {
                let net: f64 = f.iter().map(|v| v[d]).sum();
                assert!(net.abs() < 1e-10, "net force {net} along {d}");
            }
        }

        // Collinear / coincident atoms produce finite energy and zero force on
        // the degenerate arm (no NaN).
        let collinear = [
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ];
        let mut f = vec![[0.0; 3]; 5];
        let e = cmaps(&top, &model, &collinear, Some(&mut f));
        assert!(e.is_finite());
        assert!(f.iter().flatten().all(|v| *v == 0.0), "{f:?}");
    }
}
