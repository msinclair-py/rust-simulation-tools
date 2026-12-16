//! Particle Mesh Ewald (PME) reciprocal-space electrostatics.
//!
//! Implements the smooth PME method for computing long-range electrostatic
//! energies and forces in periodic systems. The algorithm decomposes Coulomb
//! interactions into a short-range real-space sum (handled elsewhere) and a
//! long-range reciprocal-space sum computed here via 3D FFT on a charge grid.
//!
//! # Algorithm
//!
//! 1. Spread atomic charges onto a regular grid using 4th-order Cardinal B-splines.
//! 2. Forward 3D FFT of the charge grid.
//! 3. Multiply by the influence function (reciprocal-space Green's function).
//! 4. Inverse 3D FFT to obtain the potential on the grid.
//! 5. Interpolate forces back to atoms using B-spline derivatives.
//! 6. Apply the self-energy correction.
//!
//! # Units
//!
//! All inputs and outputs use AMBER/ADR-0002 internal units:
//! - Positions in Angstroms
//! - Charges in elementary charge units (`e`)
//! - Energies in kcal/mol
//! - Forces in kcal/(mol*A)

use crate::nonbonded::erfc_and_exp;
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rst_core::units::COULOMB_KCAL_ANGSTROM;
use rst_mm::nonbonded::delta;
use rustfft::num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::{FRAC_2_SQRT_PI, PI};
use std::sync::Arc;

// ============================================================================
// Constants
// ============================================================================

/// Default Ewald tolerance for determining alpha.
const EWALD_TOLERANCE: f64 = 1.0e-5;

/// Default grid spacing in Angstroms.
const DEFAULT_GRID_SPACING: f64 = 1.0;

/// B-spline order (4 = cubic B-spline, standard for PME).
const PME_ORDER: usize = 4;

/// Minimum atom count to engage Rayon parallelism in `interpolate_forces`.
const PME_INTERP_PAR_THRESHOLD: usize = 1_024;

// ============================================================================
// Utility: smooth FFT grid sizes
// ============================================================================

/// Find the smallest integer >= `n` that is a product of small primes (2, 3, 5, 7).
///
/// FFT algorithms are most efficient for transform lengths that factor into
/// small primes. This function finds the next such "smooth" number.
fn next_smooth_size(n: usize) -> usize {
    if n <= 1 {
        return 2;
    }
    let mut candidate = n;
    loop {
        if is_smooth(candidate) {
            return candidate;
        }
        candidate += 1;
    }
}

/// Check whether `n` factors completely into primes 2, 3, 5, and 7.
#[inline]
fn is_smooth(mut n: usize) -> bool {
    if n == 0 {
        return false;
    }
    for &p in &[2, 3, 5, 7] {
        while n.is_multiple_of(p) {
            n /= p;
        }
    }
    n == 1
}

// ============================================================================
// 4th-order Cardinal B-spline
// ============================================================================

/// Evaluate the 4th-order Cardinal B-spline M_4(u) for u in [0, 4].
///
/// The piecewise polynomial is:
/// - `[0, 1)`: `u^3 / 6`
/// - `[1, 2)`: `(-3u^3 + 12u^2 - 12u + 4) / 6`
/// - `[2, 3)`: `(3u^3 - 24u^2 + 60u - 44) / 6`
/// - `[3, 4)`: `(4 - u)^3 / 6`
///
/// Returns 0 outside `[0, 4)`.
#[inline]
fn bspline4(u: f64) -> f64 {
    if !(0.0..4.0).contains(&u) {
        return 0.0;
    }
    if u < 1.0 {
        u * u * u / 6.0
    } else if u < 2.0 {
        let u2 = u * u;
        let u3 = u2 * u;
        (-3.0 * u3 + 12.0 * u2 - 12.0 * u + 4.0) / 6.0
    } else if u < 3.0 {
        let u2 = u * u;
        let u3 = u2 * u;
        (3.0 * u3 - 24.0 * u2 + 60.0 * u - 44.0) / 6.0
    } else {
        let t = 4.0 - u;
        t * t * t / 6.0
    }
}

/// Evaluate the derivative dM_4/du of the 4th-order Cardinal B-spline.
///
/// Computed analytically from the piecewise polynomial:
/// - `[0, 1)`: `u^2 / 2`
/// - `[1, 2)`: `(-9u^2 + 24u - 12) / 6`
/// - `[2, 3)`: `(9u^2 - 48u + 60) / 6`
/// - `[3, 4)`: `-(4 - u)^2 / 2`
///
/// Returns 0 outside `[0, 4)`.
#[cfg(test)]
#[inline]
fn bspline4_deriv(u: f64) -> f64 {
    if !(0.0..4.0).contains(&u) {
        return 0.0;
    }
    if u < 1.0 {
        u * u * 0.5
    } else if u < 2.0 {
        (-9.0 * u * u + 24.0 * u - 12.0) / 6.0
    } else if u < 3.0 {
        (9.0 * u * u - 48.0 * u + 60.0) / 6.0
    } else {
        let t = 4.0 - u;
        -t * t * 0.5
    }
}

/// Compute wrapped `[usize; 4]` grid indices starting at `i0` modulo `n` without `%`.
#[inline(always)]
fn wrapped_indices(i0: usize, n: usize) -> [usize; PME_ORDER] {
    let i1 = if i0 + 1 < n { i0 + 1 } else { 0 };
    let i2 = if i1 + 1 < n { i1 + 1 } else { 0 };
    let i3 = if i2 + 1 < n { i2 + 1 } else { 0 };
    [i0, i1, i2, i3]
}

/// Compute branchless 4th-order B-spline values and derivatives for a single
/// fractional coordinate `w`, returning the first wrapped grid index.
#[inline(always)]
fn compute_bspline_1d(
    w: f64,
    grid_dim: usize,
    spline_values: &mut [f64; PME_ORDER],
    spline_derivs: &mut [f64; PME_ORDER],
) -> usize {
    // Wrap w into [0, grid_dim)
    let gd = grid_dim as f64;
    let w_wrapped = w - (w / gd).floor() * gd;

    let iw = (w_wrapped.floor() as usize).min(grid_dim - 1);
    let f = w_wrapped - iw as f64;
    let f2 = f * f;
    let f3 = f2 * f;
    let omf = 1.0 - f;
    let omf2 = omf * omf;
    let omf3 = omf2 * omf;
    const INV6: f64 = 1.0 / 6.0;

    // Unrolled branchless M_4(3-k + f) and M_4'(3-k + f) for k = 0..4:
    //   k=0: u = 3 + f -> M_4 = (1-f)^3 / 6,             dM_4 = -(1-f)^2 / 2
    //   k=1: u = 2 + f -> M_4 = (4 - 6f^2 + 3f^3) / 6,   dM_4 = -2f + 1.5f^2
    //   k=2: u = 1 + f -> M_4 = (1 + 3f + 3f^2 - 3f^3)/6, dM_4 = 0.5 + f - 1.5f^2
    //   k=3: u = f     -> M_4 = f^3 / 6,                 dM_4 = 0.5f^2
    spline_values[0] = omf3 * INV6;
    spline_values[1] = (4.0 - 6.0 * f2 + 3.0 * f3) * INV6;
    spline_values[2] = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) * INV6;
    spline_values[3] = f3 * INV6;

    spline_derivs[0] = -0.5 * omf2;
    spline_derivs[1] = -2.0 * f + 1.5 * f2;
    spline_derivs[2] = 0.5 + f - 1.5 * f2;
    spline_derivs[3] = 0.5 * f2;

    // First grid point in the stencil: (iw - 3) mod grid_dim
    if iw >= PME_ORDER - 1 {
        iw - (PME_ORDER - 1)
    } else {
        (iw + grid_dim - (PME_ORDER - 1)) % grid_dim
    }
}

/// Cached 4th-order B-spline data for one atom, populated in `spread_charges`
/// and reused directly in `interpolate_forces`.
#[derive(Clone, Copy, Default)]
struct AtomSpline {
    /// Precomputed wrapped grid offsets along x: `((ix0 + k) % nx) * ny * nz`.
    gx: [usize; PME_ORDER],
    /// Precomputed wrapped grid offsets along y: `((iy0 + k) % ny) * nz`.
    gy: [usize; PME_ORDER],
    /// Precomputed wrapped grid indices along z: `(iz0 + k) % nz`.
    gz: [usize; PME_ORDER],
    sx: [f64; PME_ORDER],
    sy: [f64; PME_ORDER],
    sz: [f64; PME_ORDER],
    dx: [f64; PME_ORDER],
    dy: [f64; PME_ORDER],
    dz: [f64; PME_ORDER],
}

// ============================================================================
// 3D R2C FFT composed from realfft (Z) + rustfft (Y, X) with Rayon pencils
// ============================================================================

/// Plans for 3D R2C/C2R FFT (real-to-complex along Z, complex along Y and X).
struct FftPlans {
    r2c_z: Arc<dyn RealToComplex<f64>>,
    c2r_z: Arc<dyn ComplexToReal<f64>>,
    forward_y: Arc<dyn Fft<f64>>,
    inverse_y: Arc<dyn Fft<f64>>,
    forward_x: Arc<dyn Fft<f64>>,
    inverse_x: Arc<dyn Fft<f64>>,
}

impl FftPlans {
    fn new(dims: [usize; 3]) -> Self {
        let mut r_planner = RealFftPlanner::<f64>::new();
        let mut c_planner = FftPlanner::<f64>::new();
        FftPlans {
            r2c_z: r_planner.plan_fft_forward(dims[2]),
            c2r_z: r_planner.plan_fft_inverse(dims[2]),
            forward_y: c_planner.plan_fft_forward(dims[1]),
            inverse_y: c_planner.plan_fft_inverse(dims[1]),
            forward_x: c_planner.plan_fft_forward(dims[0]),
            inverse_x: c_planner.plan_fft_inverse(dims[0]),
        }
    }
}

/// Execute the fused 3D R2C PME reciprocal convolution:
///
/// 1. Parallel R2C along Z + forward C2C along Y per X-slab into `half_buf` `[nx, ny, nz_half]`.
/// 2. Parallel transpose `[nx, ny, nz_half] -> [ny, nz_half, nx]` + forward X + multiply `bc_half`
///    (accumulating the Hermitian-weighted reciprocal sum `sum |Q(k)|^2 * bc(k)`) + inverse X.
/// 3. Parallel transpose back + inverse Y + C2R along Z into `grid` (scaled by `force_prefactor`).
///
/// Returns the unscaled reciprocal sum `sum_{k != 0} |Q(k)|^2 * bc(k)`.
#[allow(clippy::too_many_arguments)]
fn pme_r2c_convolve(
    grid: &mut [f64],
    dims: [usize; 3],
    bc_half: &[f64],
    plans: &FftPlans,
    half_buf: &mut [Complex64],
    trans_buf: &mut [Complex64],
    force_prefactor: f64,
) -> f64 {
    let [nx, ny, nz] = dims;
    let nz_half = nz / 2 + 1;
    let ny_nzh = ny * nz_half;
    let ny_nz = ny * nz;
    let nz_even = nz.is_multiple_of(2);
    let nyquist_iz = nz / 2;

    debug_assert_eq!(grid.len(), nx * ny_nz);
    debug_assert_eq!(bc_half.len(), nx * ny_nzh);
    debug_assert_eq!(half_buf.len(), nx * ny_nzh);
    debug_assert_eq!(trans_buf.len(), nx * ny_nzh);

    // Stage 1: Parallel R2C along Z + forward C2C along Y per X-slab.
    {
        let grid_ref: &[f64] = grid;
        let r2c_z = &*plans.r2c_z;
        let fft_y = &*plans.forward_y;
        half_buf.par_chunks_mut(ny_nzh).enumerate().for_each_init(
            || {
                (
                    vec![0.0f64; nz],
                    r2c_z.make_scratch_vec(),
                    vec![Complex64::new(0.0, 0.0); ny],
                    vec![Complex64::new(0.0, 0.0); fft_y.get_inplace_scratch_len()],
                )
            },
            |(in_z, scr_z, col_y, scr_y), (ix, slab)| {
                let src_base = ix * ny_nz;
                for iy in 0..ny {
                    in_z.copy_from_slice(&grid_ref[src_base + iy * nz..src_base + (iy + 1) * nz]);
                    r2c_z
                        .process_with_scratch(
                            in_z,
                            &mut slab[iy * nz_half..(iy + 1) * nz_half],
                            scr_z,
                        )
                        .expect("realfft R2C failed");
                }
                for iz in 0..nz_half {
                    for iy in 0..ny {
                        col_y[iy] = slab[iy * nz_half + iz];
                    }
                    fft_y.process_with_scratch(col_y, scr_y);
                    for iy in 0..ny {
                        slab[iy * nz_half + iz] = col_y[iy];
                    }
                }
            },
        );
    }

    // Stage 2: Parallel transpose + forward X + energy & BC multiply + inverse X.
    let recip_sum: f64 = {
        let half_ref: &[Complex64] = half_buf;
        let fft_x = &*plans.forward_x;
        let ifft_x = &*plans.inverse_x;
        trans_buf
            .par_chunks_mut(nx)
            .enumerate()
            .map_init(
                || {
                    let slen = fft_x
                        .get_inplace_scratch_len()
                        .max(ifft_x.get_inplace_scratch_len());
                    vec![Complex64::new(0.0, 0.0); slen]
                },
                |scr_x, (yz, x_line)| {
                    let iy = yz / nz_half;
                    let iz = yz % nz_half;
                    // Hermitian weight: DC (iz == 0) and Nyquist (iz == nz/2 for even nz)
                    // are self-conjugate (weight 1); interior kz modes have conjugate partners (weight 2).
                    let herm_weight = if iz == 0 || (nz_even && iz == nyquist_iz) {
                        1.0
                    } else {
                        2.0
                    };
                    for ix in 0..nx {
                        x_line[ix] = half_ref[ix * ny_nzh + yz];
                    }
                    fft_x.process_with_scratch(x_line, scr_x);
                    let mut local_sum = 0.0;
                    for ix in 0..nx {
                        let bc = bc_half[(ix * ny + iy) * nz_half + iz];
                        let q_re = x_line[ix].re;
                        let q_im = x_line[ix].im;
                        local_sum += herm_weight * (q_re * q_re + q_im * q_im) * bc;
                        x_line[ix] = Complex64::new(q_re * bc, q_im * bc);
                    }
                    ifft_x.process_with_scratch(x_line, scr_x);
                    local_sum
                },
            )
            .sum()
    };

    // Stage 3: Parallel transpose back + inverse Y + C2R along Z + scale into `grid`.
    {
        let trans_ref: &[Complex64] = trans_buf;
        let ifft_y = &*plans.inverse_y;
        let c2r_z = &*plans.c2r_z;
        grid.par_chunks_mut(ny_nz).enumerate().for_each_init(
            || {
                (
                    vec![Complex64::new(0.0, 0.0); ny_nzh],
                    vec![Complex64::new(0.0, 0.0); ny],
                    vec![Complex64::new(0.0, 0.0); ifft_y.get_inplace_scratch_len()],
                    c2r_z.make_scratch_vec(),
                )
            },
            |(slab, col_y, scr_y, scr_z), (ix, out_slab)| {
                for yz in 0..ny_nzh {
                    slab[yz] = trans_ref[yz * nx + ix];
                }
                for iz in 0..nz_half {
                    for iy in 0..ny {
                        col_y[iy] = slab[iy * nz_half + iz];
                    }
                    ifft_y.process_with_scratch(col_y, scr_y);
                    for iy in 0..ny {
                        slab[iy * nz_half + iz] = col_y[iy];
                    }
                }
                for iy in 0..ny {
                    let z_in = &mut slab[iy * nz_half..(iy + 1) * nz_half];
                    // Enforce real DC & Nyquist (guards against ~1e-16 FP noise for realfft C2R).
                    z_in[0].im = 0.0;
                    if nz_even {
                        z_in[nz_half - 1].im = 0.0;
                    }
                    let z_out = &mut out_slab[iy * nz..(iy + 1) * nz];
                    c2r_z
                        .process_with_scratch(z_in, z_out, scr_z)
                        .expect("realfft C2R failed");
                    for v in z_out.iter_mut() {
                        *v *= force_prefactor;
                    }
                }
            },
        );
    }

    recip_sum
}

// ============================================================================
// Influence function (reciprocal-space Green's function)
// ============================================================================

/// Compute the B-spline structure factor squared for one axis.
///
/// For a grid of dimension `n` and B-spline order `order`, the structure
/// factor at reciprocal-space index `m` is:
///
/// ```text
/// b(m) = exp(2*pi*i*(order-1)*m/n) / sum_{k=0}^{order-1} M_order(k+1) * exp(2*pi*i*m*k/n)
/// ```
///
/// Returns `|b(m)|^2` for `m = 0..n`.
fn bspline_moduli_squared(n: usize, order: usize) -> Vec<f64> {
    let mut result = vec![0.0; n];
    let n_f = n as f64;

    for m in 0..n {
        let mut re = 0.0;
        let mut im = 0.0;
        for k in 0..order {
            let theta = 2.0 * PI * (m as f64) * (k as f64) / n_f;
            let mk = bspline4((k + 1) as f64);
            re += mk * theta.cos();
            im += mk * theta.sin();
        }
        let denom_sq = re * re + im * im;
        if denom_sq > 1.0e-30 {
            result[m] = 1.0 / denom_sq;
        } else {
            result[m] = 0.0;
        }
    }
    result
}

/// Compute the combined influence function (BC grid) on the half-spectrum
/// reciprocal-space grid `[nx, ny, nz / 2 + 1]`.
///
/// For each reciprocal-space point `(mx, my, mz)`:
/// ```text
/// BC(m) = |b_x(mx)|^2 * |b_y(my)|^2 * |b_z(mz)|^2 * exp(-k^2/(4*alpha^2)) / k^2
/// ```
///
/// where `k = 2*pi*(mx/box_x, my/box_y, mz/box_z)` and the `(0,0,0)` point
/// is set to zero (no net-charge correction needed for neutral systems).
fn compute_influence_function(dims: [usize; 3], box_dims: [f64; 3], alpha: f64) -> Vec<f64> {
    let [nx, ny, nz] = dims;
    let nz_half = nz / 2 + 1;
    let total_half = nx * ny * nz_half;

    let bmod_x = bspline_moduli_squared(nx, PME_ORDER);
    let bmod_y = bspline_moduli_squared(ny, PME_ORDER);
    let bmod_z = bspline_moduli_squared(nz, PME_ORDER);

    let inv_4alpha2 = 1.0 / (4.0 * alpha * alpha);
    let two_pi_over_box = [
        2.0 * PI / box_dims[0],
        2.0 * PI / box_dims[1],
        2.0 * PI / box_dims[2],
    ];

    let mut bc = vec![0.0; total_half];

    for ix in 0..nx {
        let mx = if ix <= nx / 2 {
            ix as f64
        } else {
            ix as f64 - nx as f64
        };
        let kx = mx * two_pi_over_box[0];

        for iy in 0..ny {
            let my = if iy <= ny / 2 {
                iy as f64
            } else {
                iy as f64 - ny as f64
            };
            let ky = my * two_pi_over_box[1];

            for iz in 0..nz_half {
                let mz = iz as f64;
                let kz = mz * two_pi_over_box[2];

                let k2 = kx * kx + ky * ky + kz * kz;
                let idx = (ix * ny + iy) * nz_half + iz;

                if k2 < 1.0e-30 {
                    bc[idx] = 0.0;
                } else {
                    let gaussian = (-k2 * inv_4alpha2).exp();
                    let bmod = bmod_x[ix] * bmod_y[iy] * bmod_z[iz];
                    bc[idx] = bmod * gaussian / k2;
                }
            }
        }
    }

    bc
}

// ============================================================================
// PME Calculator
// ============================================================================

/// Particle Mesh Ewald calculator for reciprocal-space electrostatics.
///
/// Precomputes R2C/C2R FFT plans, half-spectrum influence functions, and
/// working buffers. Created once for a given box geometry and reused across
/// force evaluations.
///
/// # Units
///
/// - Charges in elementary charge units (`e`).
/// - Positions in Angstroms.
/// - Returned energies in kcal/mol.
/// - Forces accumulated in kcal/(mol*A).
pub struct PmeCalculator {
    /// Ewald splitting parameter (1/Angstrom).
    alpha: f64,
    /// FFT grid dimensions `[nx, ny, nz]`.
    grid_dims: [usize; 3],
    /// Real-valued charge/potential grid, length `nx * ny * nz`.
    charge_grid: Vec<f64>,
    /// Half-spectrum complex buffer `[nx, ny, nz/2 + 1]`.
    half_buf: Vec<Complex64>,
    /// Transposed half-spectrum complex buffer `[ny, nz/2 + 1, nx]` for contiguous X pencils.
    trans_buf: Vec<Complex64>,
    /// Influence function (BC values) on the half-spectrum reciprocal grid `[nx, ny, nz/2 + 1]`.
    bc_grid: Vec<f64>,
    /// FFT plans for forward and inverse transforms.
    fft_plans: FftPlans,
    /// Cached per-atom B-spline weights, derivatives, and wrapped grid offsets.
    splines: Vec<AtomSpline>,
    /// Box dimensions used to compute the current influence function.
    current_box: [f64; 3],
}

impl PmeCalculator {
    /// Create a new PME calculator.
    ///
    /// # Panics
    ///
    /// Panics if `charges.len() != n_atoms` or if `cutoff <= 0`.
    pub fn new(box_dims: [f64; 3], cutoff: f64, n_atoms: usize, charges: &[f64]) -> Self {
        assert_eq!(
            charges.len(),
            n_atoms,
            "charges length {} != n_atoms {}",
            charges.len(),
            n_atoms,
        );
        assert!(cutoff > 0.0, "cutoff must be positive, got {cutoff}");

        let alpha = (-EWALD_TOLERANCE.ln()).sqrt() / cutoff;

        let grid_dims = [
            next_smooth_size((box_dims[0] / DEFAULT_GRID_SPACING).ceil() as usize),
            next_smooth_size((box_dims[1] / DEFAULT_GRID_SPACING).ceil() as usize),
            next_smooth_size((box_dims[2] / DEFAULT_GRID_SPACING).ceil() as usize),
        ];

        let total = grid_dims[0] * grid_dims[1] * grid_dims[2];
        let total_half = grid_dims[0] * grid_dims[1] * (grid_dims[2] / 2 + 1);

        let fft_plans = FftPlans::new(grid_dims);
        let bc_grid = compute_influence_function(grid_dims, box_dims, alpha);

        log::debug!(
            "PME initialized: alpha={:.6}, grid={:?}, total_points={}",
            alpha,
            grid_dims,
            total,
        );

        PmeCalculator {
            alpha,
            grid_dims,
            charge_grid: vec![0.0; total],
            half_buf: vec![Complex64::new(0.0, 0.0); total_half],
            trans_buf: vec![Complex64::new(0.0, 0.0); total_half],
            bc_grid,
            fft_plans,
            splines: vec![AtomSpline::default(); n_atoms],
            current_box: box_dims,
        }
    }

    /// Get the Ewald splitting parameter alpha (1/Angstrom).
    #[inline]
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Get the FFT grid dimensions.
    #[cfg(test)]
    #[inline]
    pub fn grid_dims(&self) -> [usize; 3] {
        self.grid_dims
    }

    /// Recompute the influence function if the box dimensions have changed.
    pub fn update_box(&mut self, box_dims: &[f64; 3]) {
        if (self.current_box[0] - box_dims[0]).abs() > 1.0e-10
            || (self.current_box[1] - box_dims[1]).abs() > 1.0e-10
            || (self.current_box[2] - box_dims[2]).abs() > 1.0e-10
        {
            self.bc_grid = compute_influence_function(self.grid_dims, *box_dims, self.alpha);
            self.current_box = *box_dims;
        }
    }

    /// Compute reciprocal-space energy and forces.
    ///
    /// Forces are **added** to the `forces` array (not overwritten).
    /// Returns the reciprocal-space energy including the self-energy correction
    /// term, in kcal/mol.
    pub fn compute_reciprocal_forces(
        &mut self,
        positions: &[[f64; 3]],
        charges: &[f64],
        box_dims: &[f64; 3],
        forces: &mut [[f64; 3]],
    ) -> f64 {
        let n_atoms = positions.len();
        assert_eq!(charges.len(), n_atoms);
        assert_eq!(forces.len(), n_atoms);

        self.update_box(box_dims);

        // Step 1: Zero the charge grid and spread charges (caching B-splines).
        self.charge_grid.fill(0.0);
        self.spread_charges(positions, charges, box_dims);

        // Steps 2–4: Fused 3D R2C forward FFT, energy + influence multiply, and C2R inverse FFT.
        let volume = box_dims[0] * box_dims[1] * box_dims[2];
        let energy_prefactor = COULOMB_KCAL_ANGSTROM * 2.0 * PI / volume;
        let force_prefactor = 2.0 * energy_prefactor;

        let recip_sum = pme_r2c_convolve(
            &mut self.charge_grid,
            self.grid_dims,
            &self.bc_grid,
            &self.fft_plans,
            &mut self.half_buf,
            &mut self.trans_buf,
            force_prefactor,
        );
        let e_recip = recip_sum * energy_prefactor;

        // Step 5: Interpolate forces back to atoms using cached B-splines.
        self.interpolate_forces(charges, box_dims, forces);

        // Step 6: Self-energy correction.
        let e_self = self.self_energy_correction(charges);

        e_recip + e_self
    }

    /// Spread atomic charges onto the FFT grid using 4th-order B-splines,
    /// caching spline values, derivatives, and wrapped grid offsets for
    /// reuse in [`interpolate_forces`](Self::interpolate_forces).
    #[inline]
    fn spread_charges(&mut self, positions: &[[f64; 3]], charges: &[f64], box_dims: &[f64; 3]) {
        let [nx, ny, nz] = self.grid_dims;
        let ny_nz = ny * nz;
        let scale_x = nx as f64 / box_dims[0];
        let scale_y = ny as f64 / box_dims[1];
        let scale_z = nz as f64 / box_dims[2];

        if self.splines.len() != positions.len() {
            self.splines.resize(positions.len(), AtomSpline::default());
        }

        for ((atom_idx, pos), spline) in positions.iter().enumerate().zip(self.splines.iter_mut()) {
            let q = charges[atom_idx];
            if q.abs() < 1.0e-20 {
                continue;
            }

            let ix0 = compute_bspline_1d(pos[0] * scale_x, nx, &mut spline.sx, &mut spline.dx);
            let iy0 = compute_bspline_1d(pos[1] * scale_y, ny, &mut spline.sy, &mut spline.dy);
            let iz0 = compute_bspline_1d(pos[2] * scale_z, nz, &mut spline.sz, &mut spline.dz);

            let gx_raw = wrapped_indices(ix0, nx);
            let gy_raw = wrapped_indices(iy0, ny);
            let gz = wrapped_indices(iz0, nz);

            spline.gx = [
                gx_raw[0] * ny_nz,
                gx_raw[1] * ny_nz,
                gx_raw[2] * ny_nz,
                gx_raw[3] * ny_nz,
            ];
            spline.gy = [
                gy_raw[0] * nz,
                gy_raw[1] * nz,
                gy_raw[2] * nz,
                gy_raw[3] * nz,
            ];
            spline.gz = gz;

            let sx = &spline.sx;
            let sy = &spline.sy;
            let sz = &spline.sz;

            for kx in 0..PME_ORDER {
                let base_x = spline.gx[kx];
                let qsx = q * sx[kx];
                for ky in 0..PME_ORDER {
                    let base_xy = base_x + spline.gy[ky];
                    let qsxy = qsx * sy[ky];
                    self.charge_grid[base_xy + gz[0]] += qsxy * sz[0];
                    self.charge_grid[base_xy + gz[1]] += qsxy * sz[1];
                    self.charge_grid[base_xy + gz[2]] += qsxy * sz[2];
                    self.charge_grid[base_xy + gz[3]] += qsxy * sz[3];
                }
            }
        }
    }

    /// Interpolate forces from the potential grid back to atoms using the
    /// B-spline tables cached during `spread_charges`.
    #[inline]
    fn interpolate_forces(&self, charges: &[f64], box_dims: &[f64; 3], forces: &mut [[f64; 3]]) {
        let [nx, ny, nz] = self.grid_dims;
        let scale_x = nx as f64 / box_dims[0];
        let scale_y = ny as f64 / box_dims[1];
        let scale_z = nz as f64 / box_dims[2];
        let grid = &self.charge_grid;
        let splines = &self.splines[..charges.len()];

        let eval_atom = |q: f64, spline: &AtomSpline, f_out: &mut [f64; 3]| {
            if q.abs() < 1.0e-20 {
                return;
            }
            let gx = &spline.gx;
            let gy = &spline.gy;
            let gz = &spline.gz;
            let sx = &spline.sx;
            let sy = &spline.sy;
            let sz = &spline.sz;
            let dx = &spline.dx;
            let dy = &spline.dy;
            let dz = &spline.dz;

            let mut fx = 0.0;
            let mut fy = 0.0;
            let mut fz = 0.0;

            for kx in 0..PME_ORDER {
                let base_x = gx[kx];
                let sx_k = sx[kx];
                let dx_k = dx[kx];
                for ky in 0..PME_ORDER {
                    let base_xy = base_x + gy[ky];
                    let t0 = grid[base_xy + gz[0]];
                    let t1 = grid[base_xy + gz[1]];
                    let t2 = grid[base_xy + gz[2]];
                    let t3 = grid[base_xy + gz[3]];

                    let sum_s = t0 * sz[0] + t1 * sz[1] + t2 * sz[2] + t3 * sz[3];
                    let sum_d = t0 * dz[0] + t1 * dz[1] + t2 * dz[2] + t3 * dz[3];

                    fx += dx_k * sy[ky] * sum_s;
                    fy += sx_k * dy[ky] * sum_s;
                    fz += sx_k * sy[ky] * sum_d;
                }
            }

            f_out[0] -= q * fx * scale_x;
            f_out[1] -= q * fy * scale_y;
            f_out[2] -= q * fz * scale_z;
        };

        if charges.len() >= PME_INTERP_PAR_THRESHOLD && rayon::current_num_threads() > 1 {
            forces
                .par_iter_mut()
                .zip(charges.par_iter())
                .zip(splines.par_iter())
                .for_each(|((f_out, &q), spline)| eval_atom(q, spline, f_out));
        } else {
            for ((f_out, &q), spline) in forces.iter_mut().zip(charges.iter()).zip(splines.iter()) {
                eval_atom(q, spline, f_out);
            }
        }
    }

    /// Compute the self-energy correction term.
    pub fn self_energy_correction(&self, charges: &[f64]) -> f64 {
        let sum_q2: f64 = charges.iter().map(|&q| q * q).sum();
        -COULOMB_KCAL_ANGSTROM * self.alpha / PI.sqrt() * sum_q2
    }

    /// Subtract the reciprocal-space Ewald interaction of excluded pairs
    /// (1-2, 1-3, 1-4):
    ///
    /// ```text
    /// E_corr = -COULOMB_KCAL_ANGSTROM * sum_{(i,j) excluded} q_i * q_j * erf(alpha * r_ij) / r_ij
    /// ```
    pub fn compute_excluded_correction(
        &self,
        positions: &[[f64; 3]],
        charges: &[f64],
        box_dims: &[f64; 3],
        excluded_pairs: impl IntoIterator<Item = (usize, usize)>,
        forces: &mut [[f64; 3]],
    ) -> f64 {
        let n_atoms = positions.len();
        assert_eq!(charges.len(), n_atoms);
        assert_eq!(forces.len(), n_atoms);

        let alpha = self.alpha;
        let alpha_sq = alpha * alpha;
        let two_alpha_over_sqrt_pi = alpha * FRAC_2_SQRT_PI;

        let mut e_corr = 0.0;
        for (i, j) in excluded_pairs {
            let qq = COULOMB_KCAL_ANGSTROM * charges[i] * charges[j];
            if qq == 0.0 {
                continue;
            }
            let d = delta(&positions[i], &positions[j], Some(box_dims));
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let x2 = alpha_sq * r2;
            let f_over_r = if x2 < 1.0e-4 {
                e_corr -= qq * two_alpha_over_sqrt_pi * (1.0 - x2 / 3.0 + 0.1 * x2 * x2);
                -qq * (2.0 / 3.0) * two_alpha_over_sqrt_pi * alpha_sq * (1.0 - 0.6 * x2)
            } else {
                let r = r2.sqrt();
                let x = alpha * r;
                let (erfc_val, exp_val) = erfc_and_exp(x);
                let erf_val = 1.0 - erfc_val;
                let inv_r = 1.0 / r;
                let inv_r2 = 1.0 / r2;
                e_corr -= qq * erf_val * inv_r;
                qq * (two_alpha_over_sqrt_pi * exp_val - erf_val * inv_r) * inv_r2
            };
            for k in 0..3 {
                forces[i][k] += f_over_r * d[k];
                forces[j][k] -= f_over_r * d[k];
            }
        }
        e_corr
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
#[allow(clippy::identity_op, clippy::erasing_op)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-10;

    // ------------------------------------------------------------------
    // Utility function tests
    // ------------------------------------------------------------------

    #[test]
    fn test_next_smooth_size() {
        assert_eq!(next_smooth_size(1), 2);
        assert_eq!(next_smooth_size(2), 2);
        assert_eq!(next_smooth_size(3), 3);
        assert_eq!(next_smooth_size(4), 4);
        assert_eq!(next_smooth_size(11), 12); // 12 = 2^2 * 3
        assert_eq!(next_smooth_size(13), 14); // 14 = 2 * 7
        assert_eq!(next_smooth_size(17), 18); // 18 = 2 * 3^2
        assert_eq!(next_smooth_size(23), 24); // 24 = 2^3 * 3
        assert_eq!(next_smooth_size(29), 30); // 30 = 2 * 3 * 5
        assert_eq!(next_smooth_size(31), 32); // 32 = 2^5
    }

    #[test]
    fn test_is_smooth() {
        assert!(is_smooth(1));
        assert!(is_smooth(2));
        assert!(is_smooth(6)); // 2 * 3
        assert!(is_smooth(210)); // 2 * 3 * 5 * 7
        assert!(!is_smooth(11));
        assert!(!is_smooth(13));
        assert!(!is_smooth(0));
    }

    // ------------------------------------------------------------------
    // B-spline tests
    // ------------------------------------------------------------------

    #[test]
    fn test_bspline4_partition_of_unity() {
        // The Cardinal B-spline of order 4 satisfies sum_{k in Z} M_4(u - k) = 1
        // for any u. M_4 has support [0, 4), so for a given u we need to sum
        // over all integers k where (u - k) falls in [0, 4).
        for i in 0..100 {
            let u = 2.0 + (i as f64) * 0.01;
            // Sum over enough integer translates to cover the support.
            // For u in [2, 3], the contributing k values are -1, 0, 1, 2.
            let sum: f64 = (-4..8).map(|k| bspline4(u - k as f64)).sum();
            assert!(
                (sum - 1.0).abs() < 1e-12,
                "Partition of unity failed at u={}: sum={}",
                u,
                sum
            );
        }
    }

    #[test]
    fn test_bspline4_nonnegative() {
        for i in 0..400 {
            let u = i as f64 * 0.01;
            assert!(
                bspline4(u) >= -1e-15,
                "B-spline negative at u={}: {}",
                u,
                bspline4(u)
            );
        }
    }

    #[test]
    fn test_bspline4_boundary_values() {
        assert!((bspline4(0.0) - 0.0).abs() < TOL);
        assert!((bspline4(4.0) - 0.0).abs() < TOL); // M_4(4) = 0 (open interval)
                                                    // M_4(2) = maximum, should be 4/6 = 2/3
        assert!(
            (bspline4(2.0) - 2.0 / 3.0).abs() < TOL,
            "M_4(2) = {} expected {}",
            bspline4(2.0),
            2.0 / 3.0,
        );
    }

    #[test]
    fn test_bspline4_symmetry() {
        // M_4(u) is symmetric about u=2: M_4(2+t) = M_4(2-t)
        for i in 0..20 {
            let t = i as f64 * 0.1;
            let a = bspline4(2.0 + t);
            let b = bspline4(2.0 - t);
            assert!(
                (a - b).abs() < 1e-12,
                "Symmetry failed: M4({})={} vs M4({})={}",
                2.0 + t,
                a,
                2.0 - t,
                b,
            );
        }
    }

    #[test]
    fn test_bspline4_continuity() {
        // Check continuity at knot points u = 1, 2, 3 by comparing left and right limits.
        for &knot in &[1.0, 2.0, 3.0] {
            let eps = 1e-8;
            let left = bspline4(knot - eps);
            let right = bspline4(knot);
            assert!(
                (left - right).abs() < 1e-6,
                "Discontinuity at u={}: left={} right={}",
                knot,
                left,
                right,
            );
        }
    }

    #[test]
    fn test_bspline4_deriv_numerical() {
        // Verify the analytical derivative against numerical differentiation.
        let eps = 1e-6;
        for i in 1..39 {
            let u = i as f64 * 0.1;
            let numerical = (bspline4(u + eps) - bspline4(u - eps)) / (2.0 * eps);
            let analytical = bspline4_deriv(u);
            assert!(
                (numerical - analytical).abs() < 1e-4,
                "Derivative mismatch at u={}: numerical={} analytical={}",
                u,
                numerical,
                analytical,
            );
        }
    }

    #[test]
    fn test_bspline4_deriv_continuity() {
        // Derivative should be continuous at knots 1, 2, 3.
        for &knot in &[1.0, 2.0, 3.0] {
            let eps = 1e-8;
            let left = bspline4_deriv(knot - eps);
            let right = bspline4_deriv(knot);
            assert!(
                (left - right).abs() < 1e-5,
                "Derivative discontinuity at u={}: left={} right={}",
                knot,
                left,
                right,
            );
        }
    }

    // ------------------------------------------------------------------
    // B-spline moduli tests
    // ------------------------------------------------------------------

    #[test]
    fn test_bspline_moduli_squared_positive() {
        let n = 32;
        let bmod = bspline_moduli_squared(n, PME_ORDER);
        assert_eq!(bmod.len(), n);
        // All entries should be non-negative (they are |b|^(-2))
        for (i, &v) in bmod.iter().enumerate() {
            assert!(v >= 0.0, "Negative modulus at index {}: {}", i, v);
        }
    }

    // ------------------------------------------------------------------
    // compute_bspline_1d tests
    // ------------------------------------------------------------------

    #[test]
    fn test_compute_bspline_1d_weights_sum_to_one() {
        // For any fractional coordinate, the B-spline weights should sum to 1.
        let grid_dim = 32;
        for i in 0..100 {
            let w = i as f64 * 0.37; // Arbitrary fractional coords
            let mut sv = [0.0; PME_ORDER];
            let mut sd = [0.0; PME_ORDER];
            let _ = compute_bspline_1d(w, grid_dim, &mut sv, &mut sd);
            let sum: f64 = sv.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-12,
                "Weights don't sum to 1 at w={}: sum={}",
                w,
                sum,
            );
        }
    }

    // ------------------------------------------------------------------
    // 3D R2C FFT vs C2C reference tests
    // ------------------------------------------------------------------

    /// Standalone serial C2C 3D convolution reference for parity testing.
    fn reference_c2c_convolve(
        grid: &[f64],
        dims: [usize; 3],
        bc_full: &[f64],
        force_prefactor: f64,
    ) -> (f64, Vec<f64>) {
        let [nx, ny, nz] = dims;
        let total = nx * ny * nz;
        let mut planner = FftPlanner::<f64>::new();
        let fx = planner.plan_fft_forward(nx);
        let fy = planner.plan_fft_forward(ny);
        let fz = planner.plan_fft_forward(nz);
        let ix_p = planner.plan_fft_inverse(nx);
        let iy_p = planner.plan_fft_inverse(ny);
        let iz_p = planner.plan_fft_inverse(nz);

        let mut buf: Vec<Complex64> = grid.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        let mut scr = Vec::new();

        // Forward Z, Y, X
        scr.resize(fz.get_inplace_scratch_len(), Complex64::new(0.0, 0.0));
        for ix in 0..nx {
            for iy in 0..ny {
                let off = (ix * ny + iy) * nz;
                fz.process_with_scratch(&mut buf[off..off + nz], &mut scr);
            }
        }
        scr.resize(fy.get_inplace_scratch_len(), Complex64::new(0.0, 0.0));
        let mut col = vec![Complex64::new(0.0, 0.0); ny];
        for ix in 0..nx {
            for iz in 0..nz {
                for iy in 0..ny {
                    col[iy] = buf[(ix * ny + iy) * nz + iz];
                }
                fy.process_with_scratch(&mut col, &mut scr);
                for iy in 0..ny {
                    buf[(ix * ny + iy) * nz + iz] = col[iy];
                }
            }
        }
        scr.resize(fx.get_inplace_scratch_len(), Complex64::new(0.0, 0.0));
        let mut col_x = vec![Complex64::new(0.0, 0.0); nx];
        for iy in 0..ny {
            for iz in 0..nz {
                for ix in 0..nx {
                    col_x[ix] = buf[(ix * ny + iy) * nz + iz];
                }
                fx.process_with_scratch(&mut col_x, &mut scr);
                for ix in 0..nx {
                    buf[(ix * ny + iy) * nz + iz] = col_x[ix];
                }
            }
        }

        let mut recip_sum = 0.0;
        for i in 0..total {
            let re = buf[i].re;
            let im = buf[i].im;
            recip_sum += (re * re + im * im) * bc_full[i];
            buf[i] = Complex64::new(re * bc_full[i], im * bc_full[i]);
        }

        // Inverse X, Y, Z
        scr.resize(ix_p.get_inplace_scratch_len(), Complex64::new(0.0, 0.0));
        for iy in 0..ny {
            for iz in 0..nz {
                for ix in 0..nx {
                    col_x[ix] = buf[(ix * ny + iy) * nz + iz];
                }
                ix_p.process_with_scratch(&mut col_x, &mut scr);
                for ix in 0..nx {
                    buf[(ix * ny + iy) * nz + iz] = col_x[ix];
                }
            }
        }
        scr.resize(iy_p.get_inplace_scratch_len(), Complex64::new(0.0, 0.0));
        for ix in 0..nx {
            for iz in 0..nz {
                for iy in 0..ny {
                    col[iy] = buf[(ix * ny + iy) * nz + iz];
                }
                iy_p.process_with_scratch(&mut col, &mut scr);
                for iy in 0..ny {
                    buf[(ix * ny + iy) * nz + iz] = col[iy];
                }
            }
        }
        scr.resize(iz_p.get_inplace_scratch_len(), Complex64::new(0.0, 0.0));
        for ix in 0..nx {
            for iy in 0..ny {
                let off = (ix * ny + iy) * nz;
                iz_p.process_with_scratch(&mut buf[off..off + nz], &mut scr);
            }
        }

        let out: Vec<f64> = buf.iter().map(|c| c.re * force_prefactor).collect();
        (recip_sum, out)
    }

    #[test]
    fn test_r2c_fft3d_roundtrip() {
        // With bc_half = 1 everywhere and force_prefactor = 1 / N, convolution is identity.
        for dims in [[4, 6, 8], [6, 8, 9]] {
            let [nx, ny, nz] = dims;
            let total = nx * ny * nz;
            let nz_half = nz / 2 + 1;
            let plans = FftPlans::new(dims);
            let bc_half = vec![1.0; nx * ny * nz_half];
            let mut half_buf = vec![Complex64::new(0.0, 0.0); nx * ny * nz_half];
            let mut trans_buf = vec![Complex64::new(0.0, 0.0); nx * ny * nz_half];

            let original: Vec<f64> = (0..total).map(|i| ((i as f64) * 0.13).sin()).collect();
            let mut grid = original.clone();
            let energy_time: f64 = original.iter().map(|&v| v * v).sum();

            let recip_sum = pme_r2c_convolve(
                &mut grid,
                dims,
                &bc_half,
                &plans,
                &mut half_buf,
                &mut trans_buf,
                1.0 / total as f64,
            );

            // Parseval's theorem: sum |x|^2 = (1/N) sum |X|^2
            assert!(
                (energy_time - recip_sum / total as f64).abs() < 1e-11,
                "Parseval failed for {dims:?}: time={energy_time} freq/N={}",
                recip_sum / total as f64,
            );

            for (i, (&got, &exp)) in grid.iter().zip(original.iter()).enumerate() {
                assert!(
                    (got - exp).abs() < 1e-13,
                    "R2C roundtrip mismatch for {dims:?} at {i}: got={got} exp={exp}",
                );
            }
        }
    }

    #[test]
    fn test_r2c_convolution_matches_c2c_reference() {
        // Verify R2C matches C2C within <= 1e-15 relative on both even and odd nz grids.
        for dims in [[12, 16, 18], [12, 14, 15]] {
            let [nx, ny, nz] = dims;
            let nz_half = nz / 2 + 1;
            let total = nx * ny * nz;
            let box_dims = [nx as f64, ny as f64, nz as f64];
            let alpha = 0.32;

            let bc_half = compute_influence_function(dims, box_dims, alpha);
            // Expand symmetric bc_half to full [nx, ny, nz] for C2C reference.
            let mut bc_full = vec![0.0; total];
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        let iz_sym = if iz <= nz / 2 { iz } else { nz - iz };
                        bc_full[(ix * ny + iy) * nz + iz] =
                            bc_half[(ix * ny + iy) * nz_half + iz_sym];
                    }
                }
            }

            let input: Vec<f64> = (0..total).map(|i| ((i as f64) * 0.037).sin()).collect();
            let inv_n = 1.0 / total as f64;
            let (e_c2c, out_c2c) = reference_c2c_convolve(&input, dims, &bc_full, inv_n);

            let plans = FftPlans::new(dims);
            let mut half_buf = vec![Complex64::new(0.0, 0.0); nx * ny * nz_half];
            let mut trans_buf = vec![Complex64::new(0.0, 0.0); nx * ny * nz_half];
            let mut out_r2c = input.clone();
            let e_r2c = pme_r2c_convolve(
                &mut out_r2c,
                dims,
                &bc_half,
                &plans,
                &mut half_buf,
                &mut trans_buf,
                inv_n,
            );

            let rel_e = (e_r2c - e_c2c).abs() / e_c2c.abs().max(1.0);
            assert!(
                rel_e < 1e-14,
                "R2C vs C2C energy mismatch for {dims:?}: rel={rel_e:.3e}"
            );
            let max_diff = out_r2c
                .iter()
                .zip(out_c2c.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            let max_val = out_c2c.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
            assert!(
                max_diff / max_val < 1e-14,
                "R2C vs C2C grid mismatch for {dims:?}: max_rel={:.3e}",
                max_diff / max_val
            );
        }
    }

    #[test]
    fn test_pme_large_system_parallel_interpolation_matches_c2c_reference() {
        // Exercise parallel interpolate_forces (N >= 1,024) and verify R2C PME
        // energy and forces match C2C reference within <= 1e-12.
        let n_atoms = 1_152;
        let box_dims = [24.0, 24.0, 24.0];
        let cutoff = 8.0;
        let mut positions = Vec::with_capacity(n_atoms);
        let mut charges = Vec::with_capacity(n_atoms);
        for i in 0..n_atoms {
            let x = ((i * 37) % 240) as f64 * 0.1 + 0.03;
            let y = ((i * 73) % 240) as f64 * 0.1 + 0.07;
            let z = ((i * 113) % 240) as f64 * 0.1 + 0.05;
            positions.push([x, y, z]);
            charges.push(if i % 2 == 0 { 0.42 } else { -0.42 });
        }

        let mut pme = PmeCalculator::new(box_dims, cutoff, n_atoms, &charges);
        let mut f_r2c = vec![[0.0; 3]; n_atoms];
        let e_r2c = pme.compute_reciprocal_forces(&positions, &charges, &box_dims, &mut f_r2c);

        // Compute C2C reference on the exact same spread charge grid.
        let [nx, ny, nz] = pme.grid_dims;
        let nz_half = nz / 2 + 1;
        let mut bc_full = vec![0.0; nx * ny * nz];
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let iz_sym = if iz <= nz / 2 { iz } else { nz - iz };
                    bc_full[(ix * ny + iy) * nz + iz] =
                        pme.bc_grid[(ix * ny + iy) * nz_half + iz_sym];
                }
            }
        }
        pme.charge_grid.fill(0.0);
        pme.spread_charges(&positions, &charges, &box_dims);
        let volume = box_dims[0] * box_dims[1] * box_dims[2];
        let energy_prefactor = COULOMB_KCAL_ANGSTROM * 2.0 * PI / volume;
        let (recip_c2c, phi_c2c) = reference_c2c_convolve(
            &pme.charge_grid,
            pme.grid_dims,
            &bc_full,
            2.0 * energy_prefactor,
        );
        let e_c2c = recip_c2c * energy_prefactor + pme.self_energy_correction(&charges);

        assert!(
            (e_r2c - e_c2c).abs() < 1e-12 * e_c2c.abs().max(1.0),
            "PME R2C vs C2C energy mismatch: r2c={e_r2c} vs c2c={e_c2c}"
        );

        // Verify cached parallel interpolation matches uncached serial B-spline interpolation.
        let scale_x = nx as f64 / box_dims[0];
        let scale_y = ny as f64 / box_dims[1];
        let scale_z = nz as f64 / box_dims[2];
        for (atom_idx, pos) in positions.iter().enumerate() {
            let q = charges[atom_idx];
            let mut sx = [0.0; PME_ORDER];
            let mut sy = [0.0; PME_ORDER];
            let mut sz = [0.0; PME_ORDER];
            let mut dx = [0.0; PME_ORDER];
            let mut dy = [0.0; PME_ORDER];
            let mut dz = [0.0; PME_ORDER];
            let ix0 = compute_bspline_1d(pos[0] * scale_x, nx, &mut sx, &mut dx);
            let iy0 = compute_bspline_1d(pos[1] * scale_y, ny, &mut sy, &mut dy);
            let iz0 = compute_bspline_1d(pos[2] * scale_z, nz, &mut sz, &mut dz);
            let (mut fx, mut fy, mut fz) = (0.0, 0.0, 0.0);
            for kx in 0..PME_ORDER {
                let gx = (ix0 + kx) % nx;
                for ky in 0..PME_ORDER {
                    let gy = (iy0 + ky) % ny;
                    for kz in 0..PME_ORDER {
                        let gz = (iz0 + kz) % nz;
                        let theta = phi_c2c[(gx * ny + gy) * nz + gz];
                        fx += theta * dx[kx] * sy[ky] * sz[kz];
                        fy += theta * sx[kx] * dy[ky] * sz[kz];
                        fz += theta * sx[kx] * sy[ky] * dz[kz];
                    }
                }
            }
            let expected = [-q * fx * scale_x, -q * fy * scale_y, -q * fz * scale_z];
            for d in 0..3 {
                assert!(
                    (f_r2c[atom_idx][d] - expected[d]).abs() < 1e-12 * expected[d].abs().max(1.0),
                    "force mismatch at atom {atom_idx} dim {d}: r2c={} vs ref={}",
                    f_r2c[atom_idx][d],
                    expected[d]
                );
            }
        }
    }

    // ------------------------------------------------------------------
    // Influence function tests
    // ------------------------------------------------------------------

    #[test]
    fn test_influence_function_zero_at_origin() {
        let dims = [8, 8, 8];
        let box_dims = [10.0, 10.0, 10.0];
        let alpha = 0.3;
        let bc = compute_influence_function(dims, box_dims, alpha);
        assert!(bc[0].abs() < 1e-30, "BC at origin should be zero");
    }

    #[test]
    fn test_influence_function_symmetry() {
        // For a cubic box and cubic grid, G should have cubic symmetry.
        let n = 8;
        let nz_half = n / 2 + 1;
        let dims = [n, n, n];
        let box_dims = [10.0, 10.0, 10.0];
        let alpha = 0.3;
        let bc = compute_influence_function(dims, box_dims, alpha);

        // G(1,0,0) should equal G(0,1,0) and G(0,0,1)
        let g100 = bc[(1 * n + 0) * nz_half + 0];
        let g010 = bc[(0 * n + 1) * nz_half + 0];
        let g001 = bc[(0 * n + 0) * nz_half + 1];
        assert!(
            (g100 - g010).abs() < 1e-12,
            "Cubic symmetry violated: G(1,0,0)={} vs G(0,1,0)={}",
            g100,
            g010,
        );
        assert!(
            (g100 - g001).abs() < 1e-12,
            "Cubic symmetry violated: G(1,0,0)={} vs G(0,0,1)={}",
            g100,
            g001,
        );
    }

    #[test]
    fn test_influence_function_decay() {
        // Higher-frequency components should have smaller influence
        // (Gaussian decay dominates at large k).
        let n = 16;
        let nz_half = n / 2 + 1;
        let dims = [n, n, n];
        let box_dims = [20.0, 20.0, 20.0];
        let alpha = 0.3;
        let bc = compute_influence_function(dims, box_dims, alpha);

        let g1 = bc[1 * n * nz_half]; // k = (1,0,0)
        let g2 = bc[2 * n * nz_half]; // k = (2,0,0)
        let g3 = bc[3 * n * nz_half]; // k = (3,0,0)

        assert!(
            g1 > g2,
            "Influence should decay: G(1,0,0)={} > G(2,0,0)={}",
            g1,
            g2,
        );
        assert!(
            g2 > g3,
            "Influence should decay: G(2,0,0)={} > G(3,0,0)={}",
            g2,
            g3,
        );
    }

    // ------------------------------------------------------------------
    // PmeCalculator construction tests
    // ------------------------------------------------------------------

    #[test]
    fn test_pme_calculator_new() {
        let box_dims = [30.0, 30.0, 30.0];
        let cutoff = 10.0;
        let n_atoms = 3;
        let charges = vec![1.0, -1.0, 0.5];

        let pme = PmeCalculator::new(box_dims, cutoff, n_atoms, &charges);

        // Alpha should be sqrt(-ln(1e-5)) / 10
        let expected_alpha = (-EWALD_TOLERANCE.ln()).sqrt() / cutoff;
        assert!(
            (pme.alpha() - expected_alpha).abs() < 1e-12,
            "alpha mismatch: {} vs {}",
            pme.alpha(),
            expected_alpha,
        );

        // Grid dims should be smooth numbers >= 30
        for &d in &pme.grid_dims() {
            assert!(d >= 30, "Grid dim {} < 30", d);
            assert!(is_smooth(d), "Grid dim {} is not smooth", d);
        }
    }

    #[test]
    #[should_panic(expected = "charges length")]
    fn test_pme_calculator_new_mismatched_charges() {
        let charges = vec![1.0, -1.0]; // 2 charges but 3 atoms
        PmeCalculator::new([30.0, 30.0, 30.0], 10.0, 3, &charges);
    }

    #[test]
    #[should_panic(expected = "cutoff must be positive")]
    fn test_pme_calculator_new_zero_cutoff() {
        let charges = vec![1.0];
        PmeCalculator::new([30.0, 30.0, 30.0], 0.0, 1, &charges);
    }

    // ------------------------------------------------------------------
    // Self-energy correction tests
    // ------------------------------------------------------------------

    #[test]
    fn test_self_energy_correction() {
        let box_dims = [30.0, 30.0, 30.0];
        let cutoff = 10.0;
        let q = 1.0; // elementary charge (e)
        let charges = vec![q];
        let pme = PmeCalculator::new(box_dims, cutoff, 1, &charges);

        let e_self = pme.self_energy_correction(&charges);

        // E_self = -COULOMB_KCAL_ANGSTROM * alpha / sqrt(pi) * q^2
        let expected = -COULOMB_KCAL_ANGSTROM * pme.alpha() / PI.sqrt() * q * q;
        assert!(
            (e_self - expected).abs() < 1e-10,
            "Self energy: {} vs expected {}",
            e_self,
            expected,
        );

        // Should be negative (removing self-interaction)
        assert!(e_self < 0.0, "Self energy should be negative");
    }

    #[test]
    fn test_self_energy_zero_charges() {
        let charges = vec![0.0, 0.0, 0.0];
        let pme = PmeCalculator::new([30.0; 3], 10.0, 3, &charges);
        let e_self = pme.self_energy_correction(&charges);
        assert!(e_self.abs() < 1e-20, "Zero charges => zero self energy");
    }

    // ------------------------------------------------------------------
    // Charge spreading tests
    // ------------------------------------------------------------------

    #[test]
    fn test_charge_spreading_conservation() {
        // Total charge on the grid should equal the sum of atomic charges.
        let box_dims = [10.0, 10.0, 10.0];
        let charges = vec![1.5, -0.7, 0.3];
        let positions = [[2.0, 3.0, 4.0], [5.0, 6.0, 7.0], [8.0, 1.0, 3.0]];
        let mut pme = PmeCalculator::new(box_dims, 5.0, 3, &charges);

        pme.charge_grid.iter_mut().for_each(|v| *v = 0.0);
        pme.spread_charges(&positions, &charges, &box_dims);

        let grid_total: f64 = pme.charge_grid.iter().sum();
        let charge_total: f64 = charges.iter().sum();

        assert!(
            (grid_total - charge_total).abs() < 1e-10,
            "Charge not conserved: grid={} atoms={}",
            grid_total,
            charge_total,
        );
    }

    #[test]
    fn test_charge_spreading_nonnegative_for_positive_charge() {
        // A single positive charge should produce only non-negative grid values.
        let box_dims = [10.0, 10.0, 10.0];
        let charges = vec![1.0];
        let positions = [[5.0, 5.0, 5.0]];
        let mut pme = PmeCalculator::new(box_dims, 5.0, 1, &charges);

        pme.charge_grid.iter_mut().for_each(|v| *v = 0.0);
        pme.spread_charges(&positions, &charges, &box_dims);

        for (i, &v) in pme.charge_grid.iter().enumerate() {
            assert!(v >= -1e-15, "Negative grid value at index {}: {}", i, v,);
        }
    }

    #[test]
    fn test_charge_spreading_periodic_wrapping() {
        // An atom near the box edge should spread charge that wraps around.
        let box_dims = [10.0, 10.0, 10.0];
        let charges = vec![1.0];
        // Place atom very close to box boundary
        let positions = [[0.1, 0.1, 0.1]];
        let mut pme = PmeCalculator::new(box_dims, 5.0, 1, &charges);

        pme.charge_grid.iter_mut().for_each(|v| *v = 0.0);
        pme.spread_charges(&positions, &charges, &box_dims);

        // Verify charge conservation still holds
        let grid_total: f64 = pme.charge_grid.iter().sum();
        assert!(
            (grid_total - 1.0).abs() < 1e-10,
            "Charge not conserved at boundary: {}",
            grid_total,
        );

        // Verify some charge landed on high-index grid points (wrapping)
        let [nx, ny, nz] = pme.grid_dims;
        let last_x_slice_sum: f64 = (0..ny)
            .flat_map(|iy| (0..nz).map(move |iz| (iy, iz)))
            .map(|(iy, iz)| pme.charge_grid[(nx - 1) * ny * nz + iy * nz + iz])
            .sum();
        assert!(last_x_slice_sum > 0.0, "No charge wrapped to last x slice",);
    }

    // ------------------------------------------------------------------
    // Full reciprocal energy/force tests
    // ------------------------------------------------------------------

    #[test]
    fn test_neutral_system_energy_finite() {
        // A simple neutral dipole should produce a finite energy.
        let box_dims = [20.0, 20.0, 20.0];
        let cutoff = 8.0;
        // Two opposite charges separated by 3 Angstroms
        let q = 1.0; // elementary charge (e)
        let charges = vec![q, -q];
        let positions = [[10.0, 10.0, 10.0], [10.0, 10.0, 13.0]];
        let mut forces = [[0.0; 3]; 2];

        let mut pme = PmeCalculator::new(box_dims, cutoff, 2, &charges);
        let energy = pme.compute_reciprocal_forces(&positions, &charges, &box_dims, &mut forces);

        // Energy should be finite and not NaN
        assert!(energy.is_finite(), "Energy is not finite: {}", energy);

        // For a dipole in PME, the reciprocal energy should be negative
        // (attractive interaction dominates in reciprocal space after self-correction).
    }

    #[test]
    fn test_zero_charges_zero_energy() {
        let box_dims = [20.0, 20.0, 20.0];
        let charges = vec![0.0, 0.0, 0.0];
        let positions = [[5.0, 5.0, 5.0], [10.0, 10.0, 10.0], [15.0, 15.0, 15.0]];
        let mut forces = [[0.0; 3]; 3];

        let mut pme = PmeCalculator::new(box_dims, 8.0, 3, &charges);
        let energy = pme.compute_reciprocal_forces(&positions, &charges, &box_dims, &mut forces);

        assert!(
            energy.abs() < 1e-15,
            "Zero charges should give zero energy: {}",
            energy,
        );

        for (i, f) in forces.iter().enumerate() {
            for (d, &fval) in f.iter().enumerate() {
                assert!(
                    fval.abs() < 1e-15,
                    "Zero charges should give zero force: atom {} dim {} = {}",
                    i,
                    d,
                    fval,
                );
            }
        }
    }

    #[test]
    fn test_forces_are_accumulated() {
        // Forces should be ADDED to existing values, not overwritten.
        let box_dims = [20.0, 20.0, 20.0];
        let q = 1.0;
        let charges = vec![q, -q];
        let positions = [[10.0, 10.0, 10.0], [10.0, 10.0, 13.0]];

        let mut forces1 = [[0.0; 3]; 2];
        let mut pme = PmeCalculator::new(box_dims, 8.0, 2, &charges);
        let _ = pme.compute_reciprocal_forces(&positions, &charges, &box_dims, &mut forces1);

        // Now start with non-zero forces
        let mut forces2 = [[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]];
        let _ = pme.compute_reciprocal_forces(&positions, &charges, &box_dims, &mut forces2);

        for i in 0..2 {
            for d in 0..3 {
                let base = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0][i * 3 + d];
                let expected = base + forces1[i][d];
                assert!(
                    (forces2[i][d] - expected).abs() < 1e-10,
                    "Forces not accumulated: atom {} dim {}: {} vs expected {}",
                    i,
                    d,
                    forces2[i][d],
                    expected,
                );
            }
        }
    }

    #[test]
    fn test_forces_newton_third_law_dipole() {
        // For a two-atom system, forces should sum to zero (Newton's third law)
        // within numerical precision.
        let box_dims = [20.0, 20.0, 20.0];
        let q = 1.0;
        let charges = vec![q, -q];
        let positions = [[10.0, 10.0, 10.0], [10.0, 10.0, 13.0]];
        let mut forces = [[0.0; 3]; 2];

        let mut pme = PmeCalculator::new(box_dims, 8.0, 2, &charges);
        let _ = pme.compute_reciprocal_forces(&positions, &charges, &box_dims, &mut forces);

        for d in 0..3 {
            let total = forces[0][d] + forces[1][d];
            assert!(
                total.abs() < 1e-6,
                "Newton's 3rd law violated in dim {}: F1={} F2={} sum={}",
                d,
                forces[0][d],
                forces[1][d],
                total,
            );
        }
    }

    #[test]
    fn test_forces_along_separation_axis() {
        // For two charges separated along z, the force should be primarily along z.
        let box_dims = [20.0, 20.0, 20.0];
        let q = 1.0;
        let charges = vec![q, -q];
        let positions = [[10.0, 10.0, 9.0], [10.0, 10.0, 11.0]];
        let mut forces = [[0.0; 3]; 2];

        let mut pme = PmeCalculator::new(box_dims, 8.0, 2, &charges);
        let _ = pme.compute_reciprocal_forces(&positions, &charges, &box_dims, &mut forces);

        // Z-force should dominate
        let fz_mag = forces[0][2].abs();
        let fx_mag = forces[0][0].abs();
        let fy_mag = forces[0][1].abs();

        assert!(
            fz_mag > fx_mag * 100.0 || fx_mag < 1e-10,
            "x-force should be negligible: fx={} fz={}",
            fx_mag,
            fz_mag,
        );
        assert!(
            fz_mag > fy_mag * 100.0 || fy_mag < 1e-10,
            "y-force should be negligible: fy={} fz={}",
            fy_mag,
            fz_mag,
        );
    }

    #[test]
    fn test_energy_translational_invariance() {
        // Energy should not depend on where in the box the system is placed
        // (periodic boundary conditions).
        let box_dims = [20.0, 20.0, 20.0];
        let q = 1.0;
        let charges = vec![q, -q];

        let mut forces = [[0.0; 3]; 2];
        let mut pme = PmeCalculator::new(box_dims, 8.0, 2, &charges);

        // Position 1: centered
        let positions1 = [[10.0, 10.0, 10.0], [10.0, 10.0, 13.0]];
        let e1 = pme.compute_reciprocal_forces(&positions1, &charges, &box_dims, &mut forces);

        // Position 2: shifted
        forces = [[0.0; 3]; 2];
        let positions2 = [[3.0, 7.0, 2.0], [3.0, 7.0, 5.0]];
        let e2 = pme.compute_reciprocal_forces(&positions2, &charges, &box_dims, &mut forces);

        // Energies should be nearly identical
        assert!(
            (e1 - e2).abs() < 0.01 * e1.abs().max(1.0),
            "Translational invariance violated: e1={} e2={}",
            e1,
            e2,
        );
    }

    #[test]
    fn test_update_box() {
        // Changing box dimensions should update the influence function.
        let charges = vec![1.0, -1.0];
        let mut pme = PmeCalculator::new([20.0, 20.0, 20.0], 8.0, 2, &charges);

        let old_bc_sum: f64 = pme.bc_grid.iter().sum();

        pme.update_box(&[25.0, 25.0, 25.0]);

        let new_bc_sum: f64 = pme.bc_grid.iter().sum();

        // The sums should differ since the box changed.
        assert!(
            (old_bc_sum - new_bc_sum).abs() > 1e-10,
            "BC grid did not change when box changed",
        );
    }

    #[test]
    fn test_update_box_no_change() {
        // If box hasn't changed, BC grid should remain identical.
        let charges = vec![1.0, -1.0];
        let mut pme = PmeCalculator::new([20.0, 20.0, 20.0], 8.0, 2, &charges);

        let old_bc: Vec<f64> = pme.bc_grid.clone();

        pme.update_box(&[20.0, 20.0, 20.0]);

        assert_eq!(
            pme.bc_grid, old_bc,
            "BC grid changed when box was identical"
        );
    }

    // ------------------------------------------------------------------
    // Numerical gradient test (forces vs finite-difference energy)
    // ------------------------------------------------------------------

    #[test]
    fn test_forces_vs_finite_difference() {
        // Verify that the analytical forces match numerical finite differences
        // of the energy. This is the most rigorous correctness test.
        let box_dims = [20.0, 20.0, 20.0];
        let q = 1.0;
        let charges = vec![q, -q, 0.5 * q];
        let mut pme = PmeCalculator::new(box_dims, 8.0, 3, &charges);

        let positions = [[8.0, 10.0, 10.0], [12.0, 10.0, 10.0], [10.0, 13.0, 10.0]];

        // Compute analytical forces
        let mut forces = [[0.0; 3]; 3];
        let _ = pme.compute_reciprocal_forces(&positions, &charges, &box_dims, &mut forces);

        // Numerical gradient via central differences
        let h = 1e-4;
        for atom in 0..3 {
            for dim in 0..3 {
                let mut pos_plus = positions;
                let mut pos_minus = positions;
                pos_plus[atom][dim] += h;
                pos_minus[atom][dim] -= h;

                let mut f_dummy = [[0.0; 3]; 3];
                let e_plus =
                    pme.compute_reciprocal_forces(&pos_plus, &charges, &box_dims, &mut f_dummy);
                f_dummy = [[0.0; 3]; 3];
                let e_minus =
                    pme.compute_reciprocal_forces(&pos_minus, &charges, &box_dims, &mut f_dummy);

                let numerical_force = -(e_plus - e_minus) / (2.0 * h);
                let analytical_force = forces[atom][dim];

                // Allow some tolerance due to finite grid interpolation
                let tol = 0.05 * analytical_force.abs().max(0.1);
                assert!(
                    (numerical_force - analytical_force).abs() < tol,
                    "Force mismatch atom {} dim {}: analytical={:.6} numerical={:.6} diff={:.6}",
                    atom,
                    dim,
                    analytical_force,
                    numerical_force,
                    (numerical_force - analytical_force).abs(),
                );
            }
        }
    }

    // ------------------------------------------------------------------
    // Excluded-pair correction tests
    // ------------------------------------------------------------------

    #[test]
    fn excluded_correction_energy_and_force_gradient() {
        let box_dims = [20.0, 20.0, 20.0];
        let q = 1.0;
        let charges = [q, -0.5 * q];
        let pme = PmeCalculator::new(box_dims, 8.0, 2, &charges);

        // Place pair at r = 1 / alpha so alpha * r = 1.0, where erf(1) = 0.8427007929497149.
        let r = 1.0 / pme.alpha();
        let positions = [[5.0, 10.0, 10.0], [5.0 + r, 10.0, 10.0]];
        let mut forces = [[0.0; 3]; 2];

        let e =
            pme.compute_excluded_correction(&positions, &charges, &box_dims, [(0, 1)], &mut forces);

        let erf_1 = 0.842_700_792_949_714_9;
        let expected_e = -COULOMB_KCAL_ANGSTROM * (charges[0] * charges[1]) * erf_1 / r;
        assert!(
            (e - expected_e).abs() < 1e-4 * expected_e.abs(),
            "energy mismatch: got {e}, expected {expected_e}"
        );

        // Newton's third law and central finite-difference gradient check.
        assert!((forces[0][0] + forces[1][0]).abs() < 1e-10);
        let h = 1e-6;
        for atom in 0..2 {
            for dim in 0..3 {
                let mut pos_p = positions;
                let mut pos_m = positions;
                pos_p[atom][dim] += h;
                pos_m[atom][dim] -= h;
                let mut dummy = [[0.0; 3]; 2];
                let ep = pme.compute_excluded_correction(
                    &pos_p,
                    &charges,
                    &box_dims,
                    [(0, 1)],
                    &mut dummy,
                );
                let em = pme.compute_excluded_correction(
                    &pos_m,
                    &charges,
                    &box_dims,
                    [(0, 1)],
                    &mut dummy,
                );
                let numeric = -(ep - em) / (2.0 * h);
                assert!(
                    (numeric - forces[atom][dim]).abs() < 1e-4 * numeric.abs().max(1.0),
                    "atom {atom} dim {dim}: analytic {}, numeric {numeric}",
                    forces[atom][dim]
                );
            }
        }
    }

    #[test]
    fn excluded_correction_small_r_and_zero_distance_limit() {
        let box_dims = [20.0, 20.0, 20.0];
        let q = 1.0;
        let charges = [q, -q];
        let pme = PmeCalculator::new(box_dims, 8.0, 2, &charges);
        let expected_limit =
            -COULOMB_KCAL_ANGSTROM * (charges[0] * charges[1]) * pme.alpha() * FRAC_2_SQRT_PI;

        // Exact r = 0: erf(alpha*r)/r -> 2*alpha/sqrt(pi), force -> 0.
        let pos_zero = [[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]];
        let mut forces_zero = [[0.0; 3]; 2];
        let e_zero = pme.compute_excluded_correction(
            &pos_zero,
            &charges,
            &box_dims,
            [(0, 1)],
            &mut forces_zero,
        );
        assert!(e_zero.is_finite(), "e_zero is not finite: {e_zero}");
        assert!(
            (e_zero - expected_limit).abs() < 1e-10 * expected_limit.abs(),
            "e_zero={e_zero}, expected={expected_limit}"
        );
        assert_eq!(forces_zero, [[0.0; 3]; 2]);

        // Very small r = 1e-6: smooth limit, no catastrophic cancellation in force.
        let r = 1e-6;
        let pos_small = [[10.0, 10.0, 10.0], [10.0 + r, 10.0, 10.0]];
        let mut forces_small = [[0.0; 3]; 2];
        let e_small = pme.compute_excluded_correction(
            &pos_small,
            &charges,
            &box_dims,
            [(0, 1)],
            &mut forces_small,
        );
        assert!(
            (e_small - expected_limit).abs() < 1e-9 * expected_limit.abs(),
            "e_small={e_small}, expected={expected_limit}"
        );
        // Leading force term: F_0x = -q0*q1 * (-4*alpha^3 / (3*sqrt(pi))) * (-r)
        // Here d = r_0 - r_1 = [-r, 0, 0], f_over_r = -qq * 4*alpha^3/(3*sqrt(pi)),
        // so F_0x = f_over_r * (-r) = qq * 4*alpha^3/(3*sqrt(pi)) * r.
        let expected_f0x = COULOMB_KCAL_ANGSTROM
            * charges[0]
            * charges[1]
            * (4.0 * pme.alpha().powi(3) / (3.0 * PI.sqrt()))
            * r;
        assert!(
            (forces_small[0][0] - expected_f0x).abs() < 1e-10,
            "forces_small[0][0]={}, expected={expected_f0x}",
            forces_small[0][0]
        );
    }

    #[test]
    fn excluded_correction_uses_minimum_image() {
        let box_dims = [20.0, 20.0, 20.0];
        let q = 1.0;
        let charges = [q, -0.5 * q];
        let pme = PmeCalculator::new(box_dims, 8.0, 2, &charges);

        let pos_interior = [[5.0, 10.0, 10.0], [6.5, 10.0, 10.0]];
        let pos_wrapped = [[19.5, 10.0, 10.0], [1.0, 10.0, 10.0]];
        let mut f_interior = [[0.0; 3]; 2];
        let mut f_wrapped = [[0.0; 3]; 2];

        let e_interior = pme.compute_excluded_correction(
            &pos_interior,
            &charges,
            &box_dims,
            [(0, 1)],
            &mut f_interior,
        );
        let e_wrapped = pme.compute_excluded_correction(
            &pos_wrapped,
            &charges,
            &box_dims,
            [(0, 1)],
            &mut f_wrapped,
        );

        assert!((e_interior - e_wrapped).abs() < 1e-12);
        for atom in 0..2 {
            for dim in 0..3 {
                assert!((f_interior[atom][dim] - f_wrapped[atom][dim]).abs() < 1e-12);
            }
        }
    }
}
