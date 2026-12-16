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

use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;
use rst_core::topology::Topology;

use crate::MmModel;

/// Pairs closer than this (Å²) are treated as coincident and skipped.
pub const MIN_R2: f64 = 1e-10;

/// Atom-count threshold at which `nonbonded::all_pairs` engages `pulp` SoA `f64` SIMD.
const NB_SIMD_THRESHOLD: usize = 172;

/// Atom-count threshold at which `nonbonded::all_pairs` engages Rayon parallelism.
const RAYON_THRESHOLD: usize = 512;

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

/// `(vdw, elec)` of atom `i` with every later non-excluded atom (scalar AoS path for small `N`).
#[inline]
fn row_scalar(
    topology: &Topology,
    model: &MmModel,
    coords: &[[f64; 3]],
    i: usize,
    mut forces: Option<&mut [[f64; 3]]>,
) -> (f64, f64) {
    let n = coords.len();
    let xi = coords[i][0];
    let yi = coords[i][1];
    let zi = coords[i][2];
    let q = model.scaled_charges();
    let qi = q[i];
    let lj_types = model.lj_types();
    let ti = lj_types[i] as usize;
    let row_a = model.lj_a_row(ti);
    let row_b = model.lj_b_row(ti);

    let (mut vdw, mut elec) = (0.0, 0.0);
    let excl = topology.excluded_partners(i);
    let mut start = i + 1;

    for &ex in excl.iter().chain(std::iter::once(&n)) {
        let end = ex.min(n);
        if start < end {
            match forces.as_deref_mut() {
                None => {
                    for j in start..end {
                        let dx = xi - coords[j][0];
                        let dy = yi - coords[j][1];
                        let dz = zi - coords[j][2];
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 < MIN_R2 {
                            continue;
                        }
                        let inv_r = 1.0 / r2.sqrt();
                        let inv_r2 = inv_r * inv_r;
                        let inv_r6 = inv_r2 * inv_r2 * inv_r2;
                        let inv_r12 = inv_r6 * inv_r6;
                        let tj = lj_types[j] as usize;
                        vdw += row_a[tj] * inv_r12 - row_b[tj] * inv_r6;
                        elec += qi * q[j] * inv_r;
                    }
                }
                Some(f) => {
                    let (mut fix, mut fiy, mut fiz) = (0.0, 0.0, 0.0);
                    for j in start..end {
                        let dx = xi - coords[j][0];
                        let dy = yi - coords[j][1];
                        let dz = zi - coords[j][2];
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 < MIN_R2 {
                            continue;
                        }
                        let inv_r = 1.0 / r2.sqrt();
                        let inv_r2 = inv_r * inv_r;
                        let inv_r6 = inv_r2 * inv_r2 * inv_r2;
                        let inv_r12 = inv_r6 * inv_r6;
                        let tj = lj_types[j] as usize;
                        let a_r12 = row_a[tj] * inv_r12;
                        let b_r6 = row_b[tj] * inv_r6;
                        let e_el = qi * q[j] * inv_r;
                        vdw += a_r12 - b_r6;
                        elec += e_el;
                        let f_over_r = (12.0 * a_r12 - 6.0 * b_r6 + e_el) * inv_r2;
                        let dfx = f_over_r * dx;
                        let dfy = f_over_r * dy;
                        let dfz = f_over_r * dz;
                        fix += dfx;
                        fiy += dfy;
                        fiz += dfz;
                        f[j][0] -= dfx;
                        f[j][1] -= dfy;
                        f[j][2] -= dfz;
                    }
                    f[i][0] += fix;
                    f[i][1] += fiy;
                    f[i][2] += fiz;
                }
            }
        }
        start = start.max(end + 1);
    }
    (vdw, elec)
}

/// Structure-of-Arrays coordinates for SIMD nonbonded inner loops.
struct SoaCoords {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

impl SoaCoords {
    fn from_aos(coords: &[[f64; 3]]) -> Self {
        let n = coords.len();
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        for c in coords {
            x.push(c[0]);
            y.push(c[1]);
            z.push(c[2]);
        }
        Self { x, y, z }
    }
}

/// `pulp` SoA `f64` SIMD energy-only row kernel for atom `i`.
#[inline]
fn row_simd_energy(
    topology: &Topology,
    model: &MmModel,
    soa: &SoaCoords,
    arch: Arch,
    i: usize,
) -> (f64, f64) {
    struct Kernel<'a> {
        xi: f64,
        yi: f64,
        zi: f64,
        qi: f64,
        row_a: &'a [f64],
        row_b: &'a [f64],
        xs: &'a [f64],
        ys: &'a [f64],
        zs: &'a [f64],
        qs: &'a [f64],
        tjs: &'a [u32],
    }

    impl<'a> WithSimd for Kernel<'a> {
        type Output = (f64, f64);

        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> (f64, f64) {
            let lanes = core::mem::size_of::<S::f64s>() / 8;
            let xi = simd.splat_f64s(self.xi);
            let yi = simd.splat_f64s(self.yi);
            let zi = simd.splat_f64s(self.zi);
            let qi = simd.splat_f64s(self.qi);
            let ones = simd.splat_f64s(1.0);
            let zeros = simd.splat_f64s(0.0);
            let min_r2 = simd.splat_f64s(MIN_R2);
            let mut vdw_v = zeros;
            let mut elec_v = zeros;

            let (xv, xt) = S::as_simd_f64s(self.xs);
            let (yv, yt) = S::as_simd_f64s(self.ys);
            let (zv, zt) = S::as_simd_f64s(self.zs);
            let (qv, qt) = S::as_simd_f64s(self.qs);

            let mut a_buf = [0.0f64; 8];
            let mut b_buf = [0.0f64; 8];

            for (chunk_idx, (((&xj, &yj), &zj), &qj)) in xv
                .iter()
                .zip(yv.iter())
                .zip(zv.iter())
                .zip(qv.iter())
                .enumerate()
            {
                let base = chunk_idx * lanes;
                for l in 0..lanes {
                    let tj = self.tjs[base + l] as usize;
                    a_buf[l] = self.row_a[tj];
                    b_buf[l] = self.row_b[tj];
                }
                let av = S::as_simd_f64s(&a_buf[..lanes]).0[0];
                let bv = S::as_simd_f64s(&b_buf[..lanes]).0[0];

                let dx = simd.sub_f64s(xi, xj);
                let dy = simd.sub_f64s(yi, yj);
                let dz = simd.sub_f64s(zi, zj);
                let r2 =
                    simd.mul_add_f64s(dx, dx, simd.mul_add_f64s(dy, dy, simd.mul_f64s(dz, dz)));
                let valid = simd.greater_than_or_equal_f64s(r2, min_r2);
                let safe_r2 = simd.select_f64s(valid, r2, ones);
                let inv_r = simd.div_f64s(ones, simd.sqrt_f64s(safe_r2));
                let inv_r2 = simd.mul_f64s(inv_r, inv_r);
                let inv_r6 = simd.mul_f64s(simd.mul_f64s(inv_r2, inv_r2), inv_r2);
                let lj_e = simd.mul_f64s(inv_r6, simd.sub_f64s(simd.mul_f64s(av, inv_r6), bv));
                let el_e = simd.mul_f64s(simd.mul_f64s(qi, qj), inv_r);
                vdw_v = simd.add_f64s(vdw_v, simd.select_f64s(valid, lj_e, zeros));
                elec_v = simd.add_f64s(elec_v, simd.select_f64s(valid, el_e, zeros));
            }

            let mut vdw = simd.reduce_sum_f64s(vdw_v);
            let mut elec = simd.reduce_sum_f64s(elec_v);
            let tail_base = xv.len() * lanes;
            for (k, (((&xj, &yj), &zj), &qj)) in xt
                .iter()
                .zip(yt.iter())
                .zip(zt.iter())
                .zip(qt.iter())
                .enumerate()
            {
                let dx = self.xi - xj;
                let dy = self.yi - yj;
                let dz = self.zi - zj;
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < MIN_R2 {
                    continue;
                }
                let inv_r = 1.0 / r2.sqrt();
                let inv_r2 = inv_r * inv_r;
                let inv_r6 = inv_r2 * inv_r2 * inv_r2;
                let tj = self.tjs[tail_base + k] as usize;
                vdw += inv_r6 * (self.row_a[tj] * inv_r6 - self.row_b[tj]);
                elec += self.qi * qj * inv_r;
            }
            (vdw, elec)
        }
    }

    let n = soa.x.len();
    let q = model.scaled_charges();
    let lj_types = model.lj_types();
    let ti = lj_types[i] as usize;
    let row_a = model.lj_a_row(ti);
    let row_b = model.lj_b_row(ti);
    let mut vdw = 0.0;
    let mut elec = 0.0;
    let excl = topology.excluded_partners(i);
    let mut start = i + 1;

    for &ex in excl.iter().chain(std::iter::once(&n)) {
        let end = ex.min(n);
        if start < end {
            let (v, e) = arch.dispatch(Kernel {
                xi: soa.x[i],
                yi: soa.y[i],
                zi: soa.z[i],
                qi: q[i],
                row_a,
                row_b,
                xs: &soa.x[start..end],
                ys: &soa.y[start..end],
                zs: &soa.z[start..end],
                qs: &q[start..end],
                tjs: &lj_types[start..end],
            });
            vdw += v;
            elec += e;
        }
        start = start.max(end + 1);
    }
    (vdw, elec)
}

/// `pulp` SoA `f64` SIMD energy+forces row kernel for atom `i`, accumulating into SoA `fx, fy, fz`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn row_simd_forces(
    topology: &Topology,
    model: &MmModel,
    soa: &SoaCoords,
    arch: Arch,
    i: usize,
    fx: &mut [f64],
    fy: &mut [f64],
    fz: &mut [f64],
) -> (f64, f64) {
    struct Kernel<'a> {
        xi: f64,
        yi: f64,
        zi: f64,
        qi: f64,
        row_a: &'a [f64],
        row_b: &'a [f64],
        xs: &'a [f64],
        ys: &'a [f64],
        zs: &'a [f64],
        qs: &'a [f64],
        tjs: &'a [u32],
        fxs: &'a mut [f64],
        fys: &'a mut [f64],
        fzs: &'a mut [f64],
    }

    impl<'a> WithSimd for Kernel<'a> {
        type Output = (f64, f64, f64, f64, f64);

        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> (f64, f64, f64, f64, f64) {
            let lanes = core::mem::size_of::<S::f64s>() / 8;
            let xi = simd.splat_f64s(self.xi);
            let yi = simd.splat_f64s(self.yi);
            let zi = simd.splat_f64s(self.zi);
            let qi = simd.splat_f64s(self.qi);
            let ones = simd.splat_f64s(1.0);
            let zeros = simd.splat_f64s(0.0);
            let c12 = simd.splat_f64s(12.0);
            let c6 = simd.splat_f64s(6.0);
            let min_r2 = simd.splat_f64s(MIN_R2);
            let mut vdw_v = zeros;
            let mut elec_v = zeros;
            let mut fix_v = zeros;
            let mut fiy_v = zeros;
            let mut fiz_v = zeros;

            let (xv, xt) = S::as_simd_f64s(self.xs);
            let (yv, yt) = S::as_simd_f64s(self.ys);
            let (zv, zt) = S::as_simd_f64s(self.zs);
            let (qv, qt) = S::as_simd_f64s(self.qs);
            let (fxv, fxt) = S::as_mut_simd_f64s(self.fxs);
            let (fyv, fyt) = S::as_mut_simd_f64s(self.fys);
            let (fzv, fzt) = S::as_mut_simd_f64s(self.fzs);

            let mut a_buf = [0.0f64; 8];
            let mut b_buf = [0.0f64; 8];

            for (chunk_idx, ((((((&xj, &yj), &zj), &qj), fxj), fyj), fzj)) in xv
                .iter()
                .zip(yv.iter())
                .zip(zv.iter())
                .zip(qv.iter())
                .zip(fxv.iter_mut())
                .zip(fyv.iter_mut())
                .zip(fzv.iter_mut())
                .enumerate()
            {
                let base = chunk_idx * lanes;
                for l in 0..lanes {
                    let tj = self.tjs[base + l] as usize;
                    a_buf[l] = self.row_a[tj];
                    b_buf[l] = self.row_b[tj];
                }
                let av = S::as_simd_f64s(&a_buf[..lanes]).0[0];
                let bv = S::as_simd_f64s(&b_buf[..lanes]).0[0];

                let dx = simd.sub_f64s(xi, xj);
                let dy = simd.sub_f64s(yi, yj);
                let dz = simd.sub_f64s(zi, zj);
                let r2 =
                    simd.mul_add_f64s(dx, dx, simd.mul_add_f64s(dy, dy, simd.mul_f64s(dz, dz)));
                let valid = simd.greater_than_or_equal_f64s(r2, min_r2);
                let safe_r2 = simd.select_f64s(valid, r2, ones);
                let inv_r = simd.div_f64s(ones, simd.sqrt_f64s(safe_r2));
                let inv_r2 = simd.mul_f64s(inv_r, inv_r);
                let inv_r6 = simd.mul_f64s(simd.mul_f64s(inv_r2, inv_r2), inv_r2);

                let a_r12 = simd.mul_f64s(av, simd.mul_f64s(inv_r6, inv_r6));
                let b_r6 = simd.mul_f64s(bv, inv_r6);
                let lj_e = simd.sub_f64s(a_r12, b_r6);
                let el_e = simd.mul_f64s(simd.mul_f64s(qi, qj), inv_r);

                vdw_v = simd.add_f64s(vdw_v, simd.select_f64s(valid, lj_e, zeros));
                elec_v = simd.add_f64s(elec_v, simd.select_f64s(valid, el_e, zeros));

                let f_num = simd.add_f64s(
                    simd.sub_f64s(simd.mul_f64s(c12, a_r12), simd.mul_f64s(c6, b_r6)),
                    el_e,
                );
                let f_over_r = simd.select_f64s(valid, simd.mul_f64s(f_num, inv_r2), zeros);
                let dfx = simd.mul_f64s(f_over_r, dx);
                let dfy = simd.mul_f64s(f_over_r, dy);
                let dfz = simd.mul_f64s(f_over_r, dz);

                fix_v = simd.add_f64s(fix_v, dfx);
                fiy_v = simd.add_f64s(fiy_v, dfy);
                fiz_v = simd.add_f64s(fiz_v, dfz);
                *fxj = simd.sub_f64s(*fxj, dfx);
                *fyj = simd.sub_f64s(*fyj, dfy);
                *fzj = simd.sub_f64s(*fzj, dfz);
            }

            let mut vdw = simd.reduce_sum_f64s(vdw_v);
            let mut elec = simd.reduce_sum_f64s(elec_v);
            let mut fix = simd.reduce_sum_f64s(fix_v);
            let mut fiy = simd.reduce_sum_f64s(fiy_v);
            let mut fiz = simd.reduce_sum_f64s(fiz_v);

            let tail_base = xv.len() * lanes;
            for (k, ((((((&xj, &yj), &zj), &qj), fxj), fyj), fzj)) in xt
                .iter()
                .zip(yt.iter())
                .zip(zt.iter())
                .zip(qt.iter())
                .zip(fxt.iter_mut())
                .zip(fyt.iter_mut())
                .zip(fzt.iter_mut())
                .enumerate()
            {
                let dx = self.xi - xj;
                let dy = self.yi - yj;
                let dz = self.zi - zj;
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < MIN_R2 {
                    continue;
                }
                let inv_r = 1.0 / r2.sqrt();
                let inv_r2 = inv_r * inv_r;
                let inv_r6 = inv_r2 * inv_r2 * inv_r2;
                let tj = self.tjs[tail_base + k] as usize;
                let a_r12 = self.row_a[tj] * inv_r6 * inv_r6;
                let b_r6 = self.row_b[tj] * inv_r6;
                let e_el = self.qi * qj * inv_r;
                vdw += a_r12 - b_r6;
                elec += e_el;
                let f_over_r = (12.0 * a_r12 - 6.0 * b_r6 + e_el) * inv_r2;
                let dfx = f_over_r * dx;
                let dfy = f_over_r * dy;
                let dfz = f_over_r * dz;
                fix += dfx;
                fiy += dfy;
                fiz += dfz;
                *fxj -= dfx;
                *fyj -= dfy;
                *fzj -= dfz;
            }
            (vdw, elec, fix, fiy, fiz)
        }
    }

    let n = soa.x.len();
    let q = model.scaled_charges();
    let lj_types = model.lj_types();
    let ti = lj_types[i] as usize;
    let row_a = model.lj_a_row(ti);
    let row_b = model.lj_b_row(ti);
    let mut vdw = 0.0;
    let mut elec = 0.0;
    let (mut fix, mut fiy, mut fiz) = (0.0, 0.0, 0.0);
    let excl = topology.excluded_partners(i);
    let mut start = i + 1;

    for &ex in excl.iter().chain(std::iter::once(&n)) {
        let end = ex.min(n);
        if start < end {
            let (v, e, dfx, dfy, dfz) = arch.dispatch(Kernel {
                xi: soa.x[i],
                yi: soa.y[i],
                zi: soa.z[i],
                qi: q[i],
                row_a,
                row_b,
                xs: &soa.x[start..end],
                ys: &soa.y[start..end],
                zs: &soa.z[start..end],
                qs: &q[start..end],
                tjs: &lj_types[start..end],
                fxs: &mut fx[start..end],
                fys: &mut fy[start..end],
                fzs: &mut fz[start..end],
            });
            vdw += v;
            elec += e;
            fix += dfx;
            fiy += dfy;
            fiz += dfz;
        }
        start = start.max(end + 1);
    }
    fx[i] += fix;
    fy[i] += fiy;
    fz[i] += fiz;
    (vdw, elec)
}

/// `(vdw, elec)` over every non-excluded pair, in vacuum with no cutoff.
///
/// Uses `Topology` CSR exclusions, hoisted LJ rows, `pulp` `f64` SoA SIMD
/// for `N >= 172`, and work-gated Rayon parallelism for `N >= 512` on both
/// energy-only and energy+forces paths.
pub fn all_pairs(
    topology: &Topology,
    model: &MmModel,
    coords: &[[f64; 3]],
    forces: Option<&mut [[f64; 3]]>,
) -> (f64, f64) {
    let n = coords.len();
    if n < 2 {
        return (0.0, 0.0);
    }

    if n < NB_SIMD_THRESHOLD {
        let mut forces = forces;
        let (mut vdw, mut elec) = (0.0, 0.0);
        for i in 0..n {
            let (rv, re) = row_scalar(topology, model, coords, i, forces.as_deref_mut());
            vdw += rv;
            elec += re;
        }
        return (vdw, elec);
    }

    let arch = Arch::new();
    let soa = SoaCoords::from_aos(coords);

    match forces {
        None => {
            if n < RAYON_THRESHOLD {
                let (mut vdw, mut elec) = (0.0, 0.0);
                for i in 0..n {
                    let (rv, re) = row_simd_energy(topology, model, &soa, arch, i);
                    vdw += rv;
                    elec += re;
                }
                (vdw, elec)
            } else {
                let rows: Vec<(f64, f64)> = (0..n)
                    .into_par_iter()
                    .map(|i| row_simd_energy(topology, model, &soa, arch, i))
                    .collect();
                rows.iter()
                    .fold((0.0, 0.0), |(v, e), &(rv, re)| (v + rv, e + re))
            }
        }
        Some(forces) => {
            if n < RAYON_THRESHOLD {
                let mut fx = vec![0.0; n];
                let mut fy = vec![0.0; n];
                let mut fz = vec![0.0; n];
                let (mut vdw, mut elec) = (0.0, 0.0);
                for i in 0..n {
                    let (rv, re) =
                        row_simd_forces(topology, model, &soa, arch, i, &mut fx, &mut fy, &mut fz);
                    vdw += rv;
                    elec += re;
                }
                for i in 0..n {
                    forces[i][0] += fx[i];
                    forces[i][1] += fy[i];
                    forces[i][2] += fz[i];
                }
                (vdw, elec)
            } else {
                // Partition rows across `n_threads` workers with cyclic striding so
                // each worker gets a balanced share of the upper triangle and allocates
                // only one SoA force buffer (zero per-task Vec churn).
                let n_threads = rayon::current_num_threads().clamp(1, n);
                let partials: Vec<_> = (0..n_threads)
                    .into_par_iter()
                    .map(|tid| {
                        let mut fx = vec![0.0; n];
                        let mut fy = vec![0.0; n];
                        let mut fz = vec![0.0; n];
                        let (mut vdw, mut elec) = (0.0, 0.0);
                        let mut i = tid;
                        while i < n {
                            let (rv, re) = row_simd_forces(
                                topology, model, &soa, arch, i, &mut fx, &mut fy, &mut fz,
                            );
                            vdw += rv;
                            elec += re;
                            i += n_threads;
                        }
                        (vdw, elec, fx, fy, fz)
                    })
                    .collect();

                let (mut vdw, mut elec) = (0.0, 0.0);
                for (pv, pe, fx, fy, fz) in partials {
                    vdw += pv;
                    elec += pe;
                    for i in 0..n {
                        forces[i][0] += fx[i];
                        forces[i][1] += fy[i];
                        forces[i][2] += fz[i];
                    }
                }
                (vdw, elec)
            }
        }
    }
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

    /// Build a multi-type synthetic system of `n` atoms with 1-2/1-3/1-4 exclusions
    /// along short chains so CSR cursor and SIMD/parallel thresholds are exercised.
    fn synthetic_system(n: usize) -> (Topology, Vec<[f64; 3]>) {
        use rst_core::topology::{Atom, LjTable, TopologyBuilder};

        let mut b = TopologyBuilder::new("nb synthetic");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[
            (1.908, 0.1094),
            (1.824, 0.1700),
            (1.6612, 0.2100),
            (1.487, 0.0157),
        ]));
        b.add_residue("SYN");
        let side = (n as f64).cbrt().ceil() as usize;
        let mut coords = Vec::with_capacity(n);
        for idx in 0..n {
            let ix = idx % side;
            let iy = (idx / side) % side;
            let iz = idx / (side * side);
            coords.push([
                ix as f64 * 3.1 + ((idx % 7) as f64) * 0.19,
                iy as f64 * 3.1 + ((idx % 5) as f64) * 0.23,
                iz as f64 * 3.1 + ((idx % 11) as f64) * 0.13,
            ]);
            let q = if idx % 2 == 0 { 0.35 } else { -0.35 };
            b.add_atom(Atom {
                name: format!("A{idx}"),
                amber_type: "CT".into(),
                lj_type: idx % 4,
                charge: q,
                atomic_number: 6,
                mass: 12.0,
                radius: 1.7,
                screen: 0.72,
            });
        }
        let bt = b.add_bond_type(BondType { k: 300.0, r0: 1.5 });
        let dt = b.add_dihedral_type(DihedralType {
            k: 0.5,
            periodicity: 2.0,
            phase: 0.0,
            scee: 1.2,
            scnb: 2.0,
        });
        for i in 0..n.saturating_sub(1) {
            if i % 6 != 5 {
                b.add_bond(Bond {
                    i,
                    j: i + 1,
                    ty: bt,
                });
            }
        }
        for i in 0..n.saturating_sub(3) {
            if i % 6 <= 2 {
                b.add_dihedral(Dihedral {
                    i,
                    j: i + 1,
                    k: i + 2,
                    l: i + 3,
                    ty: dt,
                    improper: false,
                    calc_14: true,
                });
            }
        }
        (b.build().unwrap(), coords)
    }

    /// Naive O(N²) scalar reference using `PairBitmap` for parity verification.
    fn naive_all_pairs(
        top: &Topology,
        model: &MmModel,
        coords: &[[f64; 3]],
    ) -> ((f64, f64), Vec<[f64; 3]>) {
        let n = coords.len();
        let excl = model.excluded();
        let mut vdw = 0.0;
        let mut elec = 0.0;
        let mut forces = vec![[0.0; 3]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                if excl.contains(i, j) {
                    continue;
                }
                let d = delta(&coords[i], &coords[j], None);
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 < MIN_R2 {
                    continue;
                }
                let (v, e, f) = pair(top, model, i, j, r2, (1.0, 1.0));
                vdw += v;
                elec += e;
                apply(&mut forces, i, j, d, f);
            }
        }
        ((vdw, elec), forces)
    }

    #[test]
    fn all_pairs_matches_naive_reference_across_simd_and_rayon_thresholds() {
        for n in [12, 172, 520] {
            let (top, mut coords) = synthetic_system(n);
            // Make one non-excluded pair coincident to verify MIN_R2 skipping in SIMD.
            if n >= 20 {
                coords[n - 1] = coords[0];
            }
            let model = MmModel::new(&top);
            let ((ref_v, ref_e), ref_f) = naive_all_pairs(&top, &model, &coords);

            let (got_v, got_e) = all_pairs(&top, &model, &coords, None);
            assert!(
                (got_v - ref_v).abs() <= 1e-11 * ref_v.abs().max(1.0),
                "n={n} vdw: got {got_v} vs ref {ref_v}"
            );
            assert!(
                (got_e - ref_e).abs() <= 1e-11 * ref_e.abs().max(1.0),
                "n={n} elec: got {got_e} vs ref {ref_e}"
            );

            let mut got_f = vec![[0.0; 3]; n];
            let (got_vf, got_ef) = all_pairs(&top, &model, &coords, Some(&mut got_f));
            assert!(
                (got_vf - ref_v).abs() <= 1e-11 * ref_v.abs().max(1.0),
                "n={n} vdw (forces): got {got_vf} vs ref {ref_v}"
            );
            assert!(
                (got_ef - ref_e).abs() <= 1e-11 * ref_e.abs().max(1.0),
                "n={n} elec (forces): got {got_ef} vs ref {ref_e}"
            );
            for i in 0..n {
                for d in 0..3 {
                    let diff = (got_f[i][d] - ref_f[i][d]).abs();
                    let scale = ref_f[i][d].abs().max(1.0);
                    assert!(
                        diff <= 1e-11 * scale,
                        "n={n} atom {i} dim {d}: got {} vs ref {}",
                        got_f[i][d],
                        ref_f[i][d]
                    );
                }
            }
        }
    }
}
