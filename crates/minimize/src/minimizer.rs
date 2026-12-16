//! Steepest descent and conjugate gradient minimization.
//!
//! Implements a two-phase energy minimization algorithm:
//!
//! 1. **Steepest descent** (SD) for the first `config.sd_cycles` cycles,
//!    with an adaptive step size that grows on downhill steps and shrinks
//!    on uphill steps.
//! 2. **Conjugate gradient** (CG) using the Polak-Ribiere formula for
//!    the remaining cycles, which converges faster near a minimum.
//!
//! The minimizer creates its own [`ForceContext`] internally and handles
//! both periodic (PBC with PME) and vacuum (all-pairs Coulomb) systems
//! based on whether box dimensions are provided.

use std::collections::VecDeque;

use log::info;

use rst_core::topology::Topology;

use crate::config::{MinimizeConfig, MinimizeMethod};
use crate::force::{EnergyComponents, ForceContext, ForceOptions};
use crate::restraints::PositionalRestraints;

/// Maximum deviation (in degrees) from 90° allowed for orthorhombic PME boxes.
pub(crate) const ORTHORHOMBIC_ANGLE_TOL_DEG: f64 = 1e-3;

/// Armijo sufficient-decrease constant for Strong Wolfe line search.
const WOLFE_C1: f64 = 1e-4;
/// Strong curvature constant for Polak-Ribière+ CG (Nocedal & Wright Ch. 5: c2 < 0.5).
const WOLFE_C2: f64 = 0.1;
/// Maximum force evaluations per CG line search.
const MAX_LINE_SEARCH_EVALS: usize = 10;
/// Maximum single-atom displacement (Å) for an initial CG line-search probe.
/// Kept well below O–H bond length (~0.96 Å) to prevent zero-LJ atoms (H, EPW)
/// from tunneling through steric shells into 1/r Coulomb singularities.
const MAX_INIT_ATOM_STEP: f64 = 0.1;
/// Maximum single-atom displacement (Å) during line-search bracketing expansion.
const MAX_BRACKET_ATOM_STEP: f64 = 0.2;
/// Fractional margin from bracket endpoints below which cubic interpolation falls back to bisection.
const CUBIC_SAFEGUARD: f64 = 0.1;
/// Maximum single-atom displacement (Å) per L-BFGS trial step.
const LBFGS_MAX_ATOM_STEP: f64 = 0.25;

/// Verify that all periodic box angles are within [`ORTHORHOMBIC_ANGLE_TOL_DEG`] of 90°.
pub(crate) fn validate_orthorhombic_angles(angles: [f64; 3]) -> Result<(), String> {
    for (label, angle) in [
        ("alpha", angles[0]),
        ("beta", angles[1]),
        ("gamma", angles[2]),
    ] {
        if !angle.is_finite() || (angle - 90.0).abs() > ORTHORHOMBIC_ANGLE_TOL_DEG {
            return Err(format!(
                "Non-orthorhombic periodic box is not supported by orthorhombic PME minimization: {label} = {angle}° (expected 90° ± {ORTHORHOMBIC_ANGLE_TOL_DEG}°)"
            ));
        }
    }
    Ok(())
}

// ============================================================================
// Result type
// ============================================================================

/// Result of a minimization run.
#[derive(Debug, Clone)]
pub struct MinimizeResult {
    /// Minimized atomic coordinates in Angstroms.
    pub positions: Vec<[f64; 3]>,
    /// Final energy in kcal/mol.
    pub final_energy: f64,
    /// Final RMS gradient in kcal/(mol*A).
    pub final_rms: f64,
    /// Number of minimization cycles performed.
    pub cycles: usize,
    /// Whether the minimization converged (RMS gradient <= criterion).
    pub converged: bool,
    /// Energy components at the final step.
    pub energy_components: EnergyComponents,
}

// ============================================================================
// RMS gradient
// ============================================================================

/// Compute the RMS gradient from a force array.
///
/// ```text
/// RMS = sqrt( sum(fx^2 + fy^2 + fz^2) / (3 * n_atoms) )
/// ```
///
/// Forces are the negative gradient, so the RMS of the forces equals the
/// RMS of the gradient.
fn compute_rms_gradient(forces: &[[f64; 3]]) -> f64 {
    if forces.is_empty() {
        return 0.0;
    }
    let n = forces.len();
    let sum_sq: f64 = forces
        .iter()
        .map(|f| f[0] * f[0] + f[1] * f[1] + f[2] * f[2])
        .sum();
    (sum_sq / (3.0 * n as f64)).sqrt()
}

/// Compute the dot product of two force/vector arrays.
fn forces_dot(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(fa, fb)| fa[0] * fb[0] + fa[1] * fb[1] + fa[2] * fb[2])
        .sum()
}

/// Compute the norm of a force/vector array.
fn forces_norm(f: &[[f64; 3]]) -> f64 {
    forces_dot(f, f).sqrt()
}

/// Compute the maximum single-atom Euclidean norm in a 3N vector.
fn max_atom_norm(v: &[[f64; 3]]) -> f64 {
    v.iter()
        .map(|a| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt())
        .fold(0.0_f64, f64::max)
}

/// 4-point water virtual site (e.g., OPC / TIP4P `EPW`) constrained to the
/// O–H1–H2 bisector at fixed distance `r0` from `o`.
struct WaterExtraPoint {
    ep: usize,
    o: usize,
    h1: usize,
    h2: usize,
    r0: f64,
}

/// Detect 4-point water extra points (`atomic_number == 0`, `mass == 0.0`)
/// bonded to an oxygen with two hydrogen neighbors.
fn find_water_extra_points(topology: &Topology) -> Vec<WaterExtraPoint> {
    let z = topology.atomic_numbers();
    let masses = topology.masses();
    let bond_types = topology.bond_types();
    let n_atoms = topology.n_atoms();

    let has_ep = (0..n_atoms).any(|i| z[i] == 0 && masses[i] == 0.0);
    if !has_ep {
        return Vec::new();
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_atoms];
    for b in topology.bonds() {
        adj[b.i].push(b.j);
        adj[b.j].push(b.i);
    }

    let mut eps = Vec::new();
    for b in topology.bonds() {
        let (o, ep) = if z[b.j] == 0 && masses[b.j] == 0.0 {
            (b.i, b.j)
        } else if z[b.i] == 0 && masses[b.i] == 0.0 {
            (b.j, b.i)
        } else {
            continue;
        };
        let r0 = bond_types[b.ty].r0;
        let hs: Vec<usize> = adj[o]
            .iter()
            .copied()
            .filter(|&nb| nb != ep && z[nb] == 1)
            .collect();
        if hs.len() == 2 && r0 > 0.0 {
            eps.push(WaterExtraPoint {
                ep,
                o,
                h1: hs[0],
                h2: hs[1],
                r0,
            });
        }
    }
    eps
}

/// Project every 4-point water extra point onto its exact O–H1–H2 bisector frame:
/// `r_ep = r_o + r0 * b / |b|` where `b = (r_h1 - r_o) + (r_h2 - r_o)`.
fn project_water_extra_points(eps: &[WaterExtraPoint], positions: &mut [[f64; 3]]) {
    for w in eps {
        let o = positions[w.o];
        let h1 = positions[w.h1];
        let h2 = positions[w.h2];
        let bx = (h1[0] - o[0]) + (h2[0] - o[0]);
        let by = (h1[1] - o[1]) + (h2[1] - o[1]);
        let bz = (h1[2] - o[2]) + (h2[2] - o[2]);
        let norm = (bx * bx + by * by + bz * bz).sqrt();
        if norm > 1e-12 {
            let s = w.r0 / norm;
            positions[w.ep] = [o[0] + bx * s, o[1] + by * s, o[2] + bz * s];
        }
    }
}

/// Redistribute forces on 4-point water extra points onto their parent `(O, H1, H2)`
/// atoms via the exact chain rule of `project_water_extra_points`, then zero `F_ep`.
fn redistribute_extra_point_forces(
    eps: &[WaterExtraPoint],
    positions: &[[f64; 3]],
    forces: &mut [[f64; 3]],
) {
    for w in eps {
        let f_ep = forces[w.ep];
        let o = positions[w.o];
        let h1 = positions[w.h1];
        let h2 = positions[w.h2];
        let bx = (h1[0] - o[0]) + (h2[0] - o[0]);
        let by = (h1[1] - o[1]) + (h2[1] - o[1]);
        let bz = (h1[2] - o[2]) + (h2[2] - o[2]);
        let norm = (bx * bx + by * by + bz * bz).sqrt();
        if norm > 1e-12 {
            let inv_norm = 1.0 / norm;
            let bhat = [bx * inv_norm, by * inv_norm, bz * inv_norm];
            let f_dot_bhat = f_ep[0] * bhat[0] + f_ep[1] * bhat[1] + f_ep[2] * bhat[2];
            let scale = w.r0 * inv_norm;
            let g = [
                scale * (f_ep[0] - f_dot_bhat * bhat[0]),
                scale * (f_ep[1] - f_dot_bhat * bhat[1]),
                scale * (f_ep[2] - f_dot_bhat * bhat[2]),
            ];
            for d in 0..3 {
                forces[w.h1][d] += g[d];
                forces[w.h2][d] += g[d];
                forces[w.o][d] += f_ep[d] - 2.0 * g[d];
            }
        }
        forces[w.ep] = [0.0; 3];
    }
}

/// Evaluate forces after projecting any 4-point water extra points onto their
/// bisector frames, and redistribute extra-point forces onto `(O, H1, H2)`.
fn eval_projected_forces(
    topology: &Topology,
    ctx: &mut ForceContext,
    eps: &[WaterExtraPoint],
    positions: &mut [[f64; 3]],
    forces: &mut [[f64; 3]],
) -> EnergyComponents {
    if !eps.is_empty() {
        project_water_extra_points(eps, positions);
    }
    let comp = ctx.compute_forces(topology, positions, forces);
    if !eps.is_empty() {
        redistribute_extra_point_forces(eps, positions, forces);
    }
    comp
}

/// Safeguarded cubic Hermite interpolation minimum between `(lo, phi_lo, dphi_lo)`
/// and `(hi, phi_hi, dphi_hi)` (Nocedal & Wright eq. 3.59).
///
/// Falls back to bisection if the cubic discriminant is invalid or the
/// minimizer falls within [`CUBIC_SAFEGUARD`] of either endpoint (protecting
/// against steep `1/r^12` steric walls).
fn cubic_interpolate(
    lo: f64,
    phi_lo: f64,
    dphi_lo: f64,
    hi: f64,
    phi_hi: f64,
    dphi_hi: f64,
) -> f64 {
    let mid = 0.5 * (lo + hi);
    let span = hi - lo;
    let scale = lo.abs().max(hi.abs()).max(f64::MIN_POSITIVE);
    if span.abs() < 1e-15 * scale
        || !phi_lo.is_finite()
        || !phi_hi.is_finite()
        || !dphi_lo.is_finite()
        || !dphi_hi.is_finite()
    {
        return mid;
    }

    let d1 = dphi_lo + dphi_hi - 3.0 * (phi_lo - phi_hi) / (lo - hi);
    let disc = d1 * d1 - dphi_lo * dphi_hi;
    if !disc.is_finite() || disc < 0.0 {
        return mid;
    }

    let d2 = span.signum() * disc.sqrt();
    let denom = dphi_hi - dphi_lo + 2.0 * d2;
    if denom.abs() < 1e-30 {
        return mid;
    }

    let alpha = hi - span * (dphi_hi + d2 - d1) / denom;
    let margin = CUBIC_SAFEGUARD * span.abs();
    let min_bound = lo.min(hi) + margin;
    let max_bound = lo.max(hi) - margin;
    if !alpha.is_finite() || alpha < min_bound || alpha > max_bound {
        mid
    } else {
        alpha
    }
}

/// Outcome of a Strong Wolfe line search.
struct LineSearchResult {
    /// Accepted step length along `search_dir` (0.0 if no downhill point found).
    alpha: f64,
    /// Energy at the accepted step (or initial energy if not accepted).
    energy: f64,
    /// Energy components at the accepted step.
    components: EnergyComponents,
    /// Number of force evaluations consumed.
    evals: usize,
    /// Whether a strictly downhill step was accepted (`positions` and `forces` updated).
    accepted: bool,
}

/// Strong Wolfe line search with cubic Hermite interpolation (Nocedal & Wright
/// Algorithms 3.5 & 3.6).
///
/// Evaluates `phi(alpha) = E(coords + alpha * search_dir)` and
/// `phi'(alpha) = -F(coords + alpha * search_dir) . search_dir`.
/// On acceptance, writes the winning coordinates and forces into `best_positions`
/// and `best_forces`.
#[allow(clippy::too_many_arguments)]
fn wolfe_line_search(
    topology: &Topology,
    ctx: &mut ForceContext,
    extra_points: &[WaterExtraPoint],
    coords: &[[f64; 3]],
    search_dir: &[[f64; 3]],
    energy0: f64,
    dphi0: f64,
    alpha_init: f64,
    alpha_max: f64,
    max_evals: usize,
    trial_positions: &mut Vec<[f64; 3]>,
    trial_forces: &mut Vec<[f64; 3]>,
    best_positions: &mut Vec<[f64; 3]>,
    best_forces: &mut Vec<[f64; 3]>,
) -> LineSearchResult {
    let n_atoms = coords.len();
    let mut evals = 0usize;

    let mut best_alpha = 0.0_f64;
    let mut best_energy = energy0;
    let mut best_components = EnergyComponents::default();

    let eval_at = |alpha: f64,
                   ctx: &mut ForceContext,
                   t_pos: &mut [[f64; 3]],
                   t_frc: &mut [[f64; 3]]|
     -> (f64, f64, EnergyComponents) {
        for i in 0..n_atoms {
            t_pos[i][0] = coords[i][0] + alpha * search_dir[i][0];
            t_pos[i][1] = coords[i][1] + alpha * search_dir[i][1];
            t_pos[i][2] = coords[i][2] + alpha * search_dir[i][2];
        }
        let comp = eval_projected_forces(topology, ctx, extra_points, t_pos, t_frc);
        let phi = comp.total();
        let dphi = -forces_dot(t_frc, search_dir);
        (phi, dphi, comp)
    };

    let mut alpha_prev = 0.0_f64;
    let mut phi_prev = energy0;
    let mut dphi_prev = dphi0;

    let alpha_min = (1e-12 * alpha_max).max(f64::MIN_POSITIVE);
    let mut alpha = if alpha_init.is_finite() {
        alpha_init.max(alpha_min).min(alpha_max)
    } else {
        alpha_min
    };

    // Bracket endpoints if Phase A brackets a minimum: (lo, phi_lo, dphi_lo, hi, phi_hi, dphi_hi).
    let mut bracket: Option<(f64, f64, f64, f64, f64, f64)> = None;

    // --- Phase A: Bracketing ---
    while evals < max_evals {
        let (phi, dphi, comp) = eval_at(alpha, ctx, trial_positions, trial_forces);
        evals += 1;

        let mut swapped_best = false;
        if phi.is_finite() && phi < best_energy {
            best_alpha = alpha;
            best_energy = phi;
            best_components = comp.clone();
            std::mem::swap(best_positions, trial_positions);
            std::mem::swap(best_forces, trial_forces);
            swapped_best = true;
        }

        if !phi.is_finite()
            || phi > energy0 + WOLFE_C1 * alpha * dphi0
            || (evals > 1 && phi >= phi_prev)
        {
            bracket = Some((alpha_prev, phi_prev, dphi_prev, alpha, phi, dphi));
            break;
        }

        if dphi.abs() <= -WOLFE_C2 * dphi0 {
            if !swapped_best {
                std::mem::swap(best_positions, trial_positions);
                std::mem::swap(best_forces, trial_forces);
            }
            return LineSearchResult {
                alpha,
                energy: phi,
                components: comp,
                evals,
                accepted: true,
            };
        }

        if dphi >= 0.0 {
            bracket = Some((alpha, phi, dphi, alpha_prev, phi_prev, dphi_prev));
            break;
        }

        if alpha >= alpha_max {
            break;
        }

        alpha_prev = alpha;
        phi_prev = phi;
        dphi_prev = dphi;
        alpha = (2.0 * alpha).min(alpha_max);
    }

    // --- Phase B: Zoom with safeguarded cubic Hermite interpolation ---
    if let Some((mut lo, mut phi_lo, mut dphi_lo, mut hi, mut phi_hi, mut dphi_hi)) = bracket {
        while evals < max_evals {
            let scale = lo.abs().max(hi.abs()).max(f64::MIN_POSITIVE);
            if (hi - lo).abs() < 1e-14 * scale {
                break;
            }

            let alpha_j = cubic_interpolate(lo, phi_lo, dphi_lo, hi, phi_hi, dphi_hi);
            let (phi_j, dphi_j, comp_j) = eval_at(alpha_j, ctx, trial_positions, trial_forces);
            evals += 1;

            let mut swapped_best = false;
            if phi_j.is_finite() && phi_j < best_energy {
                best_alpha = alpha_j;
                best_energy = phi_j;
                best_components = comp_j.clone();
                std::mem::swap(best_positions, trial_positions);
                std::mem::swap(best_forces, trial_forces);
                swapped_best = true;
            }

            if !phi_j.is_finite() || phi_j > energy0 + WOLFE_C1 * alpha_j * dphi0 || phi_j >= phi_lo
            {
                hi = alpha_j;
                phi_hi = phi_j;
                dphi_hi = dphi_j;
            } else {
                if dphi_j.abs() <= -WOLFE_C2 * dphi0 {
                    if !swapped_best {
                        std::mem::swap(best_positions, trial_positions);
                        std::mem::swap(best_forces, trial_forces);
                    }
                    return LineSearchResult {
                        alpha: alpha_j,
                        energy: phi_j,
                        components: comp_j,
                        evals,
                        accepted: true,
                    };
                }
                if dphi_j * (hi - lo) >= 0.0 {
                    hi = lo;
                    phi_hi = phi_lo;
                    dphi_hi = dphi_lo;
                }
                lo = alpha_j;
                phi_lo = phi_j;
                dphi_lo = dphi_j;
            }
        }
    }

    LineSearchResult {
        alpha: best_alpha,
        energy: best_energy,
        components: best_components,
        evals,
        accepted: best_alpha > 0.0 && best_energy < energy0,
    }
}

/// Phase 2b: Two-loop L-BFGS with Armijo backtracking and a `0.25 Å` per-atom step cap.
///
/// Evaluates forces through [`eval_projected_forces`] and zeroes virtual-site
/// components in every `(s, y)` curvature pair so 4-point water models (OPC/TIP4P)
/// remain strictly in the independent DOF subspace.
#[allow(clippy::too_many_arguments)]
fn run_lbfgs_phase(
    topology: &Topology,
    ctx: &mut ForceContext,
    extra_points: &[WaterExtraPoint],
    config: &MinimizeConfig,
    history: usize,
    coords: &mut Vec<[f64; 3]>,
    forces: &mut Vec<[f64; 3]>,
    trial_coords: &mut Vec<[f64; 3]>,
    trial_forces: &mut Vec<[f64; 3]>,
    energy: &mut f64,
    energy_components: &mut EnergyComponents,
    cycle: &mut usize,
    total_cycles: usize,
) {
    let n_atoms = coords.len();
    let m_max = history.max(1);

    let mut s_hist: VecDeque<Vec<[f64; 3]>> = VecDeque::with_capacity(m_max);
    let mut y_hist: VecDeque<Vec<[f64; 3]>> = VecDeque::with_capacity(m_max);
    let mut rho_hist: VecDeque<f64> = VecDeque::with_capacity(m_max);
    let mut dir = vec![[0.0f64; 3]; n_atoms];
    let mut q_vec = vec![[0.0f64; 3]; n_atoms];
    let mut alphas = vec![0.0f64; m_max];
    let mut last_log_bucket = *cycle / 100;

    while *cycle < total_cycles {
        let rms = compute_rms_gradient(forces);
        if rms <= config.convergence_rms {
            info!(
                "Converged at L-BFGS cycle {}: RMS = {:.6} <= {:.6}",
                *cycle, rms, config.convergence_rms
            );
            return;
        }

        // Two-loop L-BFGS recursion: g = -forces, dir = -H * g = H * forces.
        q_vec.copy_from_slice(forces);
        let m = s_hist.len();
        for i in (0..m).rev() {
            let a = rho_hist[i] * forces_dot(&s_hist[i], &q_vec);
            alphas[i] = a;
            let yi = &y_hist[i];
            for j in 0..n_atoms {
                q_vec[j][0] -= a * yi[j][0];
                q_vec[j][1] -= a * yi[j][1];
                q_vec[j][2] -= a * yi[j][2];
            }
        }

        let gamma = if m > 0 {
            let yy = forces_dot(&y_hist[m - 1], &y_hist[m - 1]);
            let sy = forces_dot(&s_hist[m - 1], &y_hist[m - 1]);
            if yy > 1e-30 && sy > 0.0 {
                sy / yy
            } else {
                0.01
            }
        } else {
            let fnrm = forces_norm(forces).max(1.0);
            (0.05 / fnrm).min(1.0)
        };

        for j in 0..n_atoms {
            dir[j][0] = gamma * q_vec[j][0];
            dir[j][1] = gamma * q_vec[j][1];
            dir[j][2] = gamma * q_vec[j][2];
        }

        for i in 0..m {
            let beta = rho_hist[i] * forces_dot(&y_hist[i], &dir);
            let diff = alphas[i] - beta;
            let si = &s_hist[i];
            for j in 0..n_atoms {
                dir[j][0] += diff * si[j][0];
                dir[j][1] += diff * si[j][1];
                dir[j][2] += diff * si[j][2];
            }
        }

        // Ensure descent: g . dir = -forces . dir < 0  <=>  forces . dir > 0.
        let mut f_dot_d = forces_dot(forces, &dir);
        if !f_dot_d.is_finite() || f_dot_d <= 0.0 {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            let fnrm = forces_norm(forces);
            if !fnrm.is_finite() || fnrm < 1e-30 {
                break;
            }
            let sc = (0.05 / fnrm.max(1.0)).min(1.0);
            for j in 0..n_atoms {
                dir[j][0] = sc * forces[j][0];
                dir[j][1] = sc * forces[j][1];
                dir[j][2] = sc * forces[j][2];
            }
            f_dot_d = forces_dot(forces, &dir);
            if !f_dot_d.is_finite() || f_dot_d <= 0.0 {
                break;
            }
        }

        // Cap maximum single-atom displacement per trial step to 0.25 Å.
        let max_disp = max_atom_norm(&dir);
        if !max_disp.is_finite() || max_disp < 1e-30 {
            break;
        }
        let mut alpha = if max_disp > LBFGS_MAX_ATOM_STEP {
            LBFGS_MAX_ATOM_STEP / max_disp
        } else {
            1.0
        };

        let mut accepted = false;
        for _ in 0..MAX_LINE_SEARCH_EVALS {
            if *cycle >= total_cycles {
                break;
            }
            for i in 0..n_atoms {
                trial_coords[i][0] = coords[i][0] + alpha * dir[i][0];
                trial_coords[i][1] = coords[i][1] + alpha * dir[i][1];
                trial_coords[i][2] = coords[i][2] + alpha * dir[i][2];
            }
            let comp =
                eval_projected_forces(topology, ctx, extra_points, trial_coords, trial_forces);
            let e_new = comp.total();
            *cycle += 1;

            if e_new.is_finite() && e_new <= *energy - WOLFE_C1 * alpha * f_dot_d {
                // Reuse evicted history buffers when full to avoid per-step allocations.
                let mut s = if s_hist.len() == m_max {
                    s_hist.pop_front().unwrap()
                } else {
                    vec![[0.0f64; 3]; n_atoms]
                };
                let mut y = if y_hist.len() == m_max {
                    y_hist.pop_front().unwrap()
                } else {
                    vec![[0.0f64; 3]; n_atoms]
                };
                if rho_hist.len() == m_max {
                    rho_hist.pop_front();
                }

                for i in 0..n_atoms {
                    s[i][0] = trial_coords[i][0] - coords[i][0];
                    s[i][1] = trial_coords[i][1] - coords[i][1];
                    s[i][2] = trial_coords[i][2] - coords[i][2];
                    y[i][0] = forces[i][0] - trial_forces[i][0];
                    y[i][1] = forces[i][1] - trial_forces[i][1];
                    y[i][2] = forces[i][2] - trial_forces[i][2];
                }
                // Zero virtual-site components in (s, y) so L-BFGS curvature stays
                // strictly in the independent DOF subspace.
                for w in extra_points {
                    s[w.ep] = [0.0; 3];
                    y[w.ep] = [0.0; 3];
                }

                let sy = forces_dot(&s, &y);
                if sy.is_finite() && sy > 1e-14 {
                    s_hist.push_back(s);
                    y_hist.push_back(y);
                    rho_hist.push_back(1.0 / sy);
                }

                std::mem::swap(coords, trial_coords);
                std::mem::swap(forces, trial_forces);
                *energy = e_new;
                *energy_components = comp;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }

        if !accepted {
            if s_hist.is_empty() {
                break;
            }
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
        }

        if *cycle / 100 > last_log_bucket {
            last_log_bucket = *cycle / 100;
            let rms = compute_rms_gradient(forces);
            info!(
                "  L-BFGS {:>6}: energy = {:>14.4}  RMS = {:>12.6}",
                *cycle, *energy, rms
            );
        }
    }
}

// ============================================================================
// Minimizer
// ============================================================================

/// Run energy minimization.
///
/// Performs steepest descent for the first `config.sd_cycles` cycles, then
/// switches to conjugate gradient (Polak-Ribiere) for the remainder up to
/// `config.max_cycles`.
///
/// # Arguments
///
/// * `topology` - AMBER topology with force field parameters.
/// * `positions` - Initial atomic positions in Angstroms. Borrowed immutably;
///   the minimized coordinates are returned on [`MinimizeResult::positions`].
/// * `box_dims` - Periodic box dimensions in Angstroms. Pass `None` for vacuum
///   simulations (no PBC, no PME, all-pairs Coulomb).
/// * `config` - Minimization parameters (cycles, convergence, step size,
///   restraints, etc.).
///
/// # Returns
///
/// A [`MinimizeResult`] with the minimized positions, final energy, RMS
/// gradient, cycle count, and convergence status.
///
/// # Errors
///
/// Returns `Err(String)` if the system has no atoms, position count mismatches
/// the topology, or a periodic system has non-orthorhombic box angles.
pub fn minimize(
    topology: &Topology,
    positions: &[[f64; 3]],
    box_dims: Option<[f64; 3]>,
    config: &MinimizeConfig,
) -> Result<MinimizeResult, String> {
    let n_atoms = positions.len();
    if n_atoms == 0 {
        return Err("Cannot minimize a system with zero atoms".to_string());
    }
    if n_atoms != topology.n_atoms() {
        return Err(format!(
            "Position count ({}) does not match topology atom count ({})",
            n_atoms,
            topology.n_atoms()
        ));
    }

    if box_dims.is_some() {
        if config.gb_params.is_some() {
            return Err(
                "Implicit-solvent Generalized Born (gb_params) minimization is not supported with a periodic box"
                    .to_string(),
            );
        }
        if let Some(box_info) = topology.box_info() {
            validate_orthorhombic_angles([90.0, box_info.beta, 90.0])?;
        }
    }

    // --- Set up restraints if requested ---
    let restraints = if let Some(ref sel) = config.restraints {
        if config.restraint_weight > 0.0 {
            Some(
                PositionalRestraints::from_selection(
                    topology,
                    positions,
                    sel,
                    config.restraint_weight,
                )
                .map_err(|e| e.to_string())?,
            )
        } else {
            None
        }
    } else {
        None
    };

    // --- Create force context ---
    let extra_points = find_water_extra_points(topology);
    let mut coords = positions.to_vec();
    if !extra_points.is_empty() {
        project_water_extra_points(&extra_points, &mut coords);
    }
    let mut ctx = ForceContext::with_options(
        topology,
        &coords,
        ForceOptions {
            box_dims,
            cutoff: config.cutoff,
            restraints,
            gb_params: config.gb_params.clone(),
        },
    );

    // --- Allocate SD working arrays (CG/L-BFGS buffers are allocated lazily only if needed) ---
    let mut forces = vec![[0.0f64; 3]; n_atoms];
    let mut new_positions = vec![[0.0f64; 3]; n_atoms];
    let mut new_forces = vec![[0.0f64; 3]; n_atoms];

    let mut step_size = config.initial_step_size;
    let mut energy_components;
    let mut energy;
    let mut rms;

    // --- Initial force evaluation ---
    energy_components =
        eval_projected_forces(topology, &mut ctx, &extra_points, &mut coords, &mut forces);
    energy = energy_components.total();
    rms = compute_rms_gradient(&forces);

    info!(
        "Minimization starting: energy = {:.4} kcal/mol, RMS = {:.6}",
        energy, rms
    );

    if rms <= config.convergence_rms {
        info!("Already converged at start.");
        return Ok(MinimizeResult {
            positions: coords,
            final_energy: energy,
            final_rms: rms,
            cycles: 0,
            converged: true,
            energy_components,
        });
    }

    let total_cycles = config.max_cycles;
    let sd_cycles = config.sd_cycles.min(total_cycles);
    let mut cycle = 0;

    // ====================================================================
    // Phase 1: Steepest Descent
    // ====================================================================
    while cycle < sd_cycles {
        // Compute step direction (normalized forces).
        let grad_norm = forces_norm(&forces);
        if grad_norm < 1e-30 {
            break;
        }

        let scale = step_size / grad_norm;
        for i in 0..n_atoms {
            new_positions[i][0] = coords[i][0] + scale * forces[i][0];
            new_positions[i][1] = coords[i][1] + scale * forces[i][1];
            new_positions[i][2] = coords[i][2] + scale * forces[i][2];
        }

        // Evaluate energy at new positions.
        let new_components = eval_projected_forces(
            topology,
            &mut ctx,
            &extra_points,
            &mut new_positions,
            &mut new_forces,
        );
        let new_energy = new_components.total();

        if new_energy < energy {
            // Accept step, grow step size.
            std::mem::swap(&mut coords, &mut new_positions);
            std::mem::swap(&mut forces, &mut new_forces);
            energy = new_energy;
            energy_components = new_components;
            step_size *= 1.2;
        } else {
            // Reject step, shrink step size.
            step_size *= 0.5;
        }

        rms = compute_rms_gradient(&forces);
        cycle += 1;

        if cycle % 100 == 0 || cycle == 1 {
            info!(
                "  SD  {:>6}: energy = {:>14.4}  RMS = {:>12.6}  step = {:.6}",
                cycle, energy, rms, step_size
            );
        }

        if rms <= config.convergence_rms {
            info!(
                "Converged at SD cycle {}: RMS = {:.6} <= {:.6}",
                cycle, rms, config.convergence_rms
            );
            return Ok(MinimizeResult {
                positions: coords,
                final_energy: energy,
                final_rms: rms,
                cycles: cycle,
                converged: true,
                energy_components,
            });
        }
    }

    // ====================================================================
    // Phase 2: Conjugate Gradient (default) or L-BFGS (opt-in)
    // ====================================================================
    if cycle < total_cycles {
        match config.method {
            MinimizeMethod::SdCg => {
                if sd_cycles > 0 {
                    info!(
                        "Switching from SD to CG at cycle {}: energy = {:.4}, RMS = {:.6}",
                        cycle, energy, rms
                    );
                }

                let mut search_dir = vec![[0.0f64; 3]; n_atoms];
                let mut prev_forces = vec![[0.0f64; 3]; n_atoms];
                let mut best_positions = vec![[0.0f64; 3]; n_atoms];
                let mut best_forces = vec![[0.0f64; 3]; n_atoms];
                let mut cg_initialized = false;
                let mut prev_alpha: Option<f64> = None;
                let mut prev_dphi0: Option<f64> = None;
                let mut last_log_bucket = cycle / 100;

                while cycle < total_cycles {
                    rms = compute_rms_gradient(&forces);

                    if rms <= config.convergence_rms {
                        info!(
                            "Converged at CG cycle {}: RMS = {:.6} <= {:.6}",
                            cycle, rms, config.convergence_rms
                        );
                        return Ok(MinimizeResult {
                            positions: coords,
                            final_energy: energy,
                            final_rms: rms,
                            cycles: cycle,
                            converged: true,
                            energy_components,
                        });
                    }

                    let mut used_cg = false;
                    if !cg_initialized {
                        search_dir[..n_atoms].copy_from_slice(&forces[..n_atoms]);
                        cg_initialized = true;
                    } else {
                        let prev_dot = forces_dot(&prev_forces, &prev_forces);

                        let beta = if prev_dot.abs() < 1e-30 {
                            0.0
                        } else {
                            let mut numerator = 0.0;
                            for i in 0..n_atoms {
                                for d in 0..3 {
                                    numerator += forces[i][d] * (forces[i][d] - prev_forces[i][d]);
                                }
                            }
                            (numerator / prev_dot).max(0.0)
                        };

                        if beta > 0.0 {
                            for i in 0..n_atoms {
                                search_dir[i][0] = forces[i][0] + beta * search_dir[i][0];
                                search_dir[i][1] = forces[i][1] + beta * search_dir[i][1];
                                search_dir[i][2] = forces[i][2] + beta * search_dir[i][2];
                            }
                            used_cg = true;
                        } else {
                            search_dir[..n_atoms].copy_from_slice(&forces[..n_atoms]);
                        }
                    }

                    // Directional derivative phi'(0) = -F . d must be strictly negative.
                    let mut dphi0 = -forces_dot(&forces, &search_dir);
                    if dphi0 >= 0.0 {
                        if used_cg {
                            search_dir[..n_atoms].copy_from_slice(&forces[..n_atoms]);
                            dphi0 = -forces_dot(&forces, &search_dir);
                            used_cg = false;
                            prev_alpha = None;
                            prev_dphi0 = None;
                        }
                        if dphi0 >= 0.0 {
                            break;
                        }
                    }

                    let dir_norm = forces_norm(&search_dir);
                    let max_d = max_atom_norm(&search_dir);
                    if !dir_norm.is_finite()
                        || !max_d.is_finite()
                        || dir_norm < 1e-30
                        || max_d < 1e-30
                    {
                        break;
                    }

                    let alpha_init_max = (MAX_INIT_ATOM_STEP / max_d).max(f64::MIN_POSITIVE);
                    let alpha_max = (MAX_BRACKET_ATOM_STEP / max_d).max(alpha_init_max);
                    let alpha_init_min = (1e-12 * alpha_init_max).max(f64::MIN_POSITIVE);
                    let raw_alpha = match (prev_alpha, prev_dphi0) {
                        (Some(pa), Some(pd)) if pd < 0.0 => pa * pd / dphi0,
                        _ => step_size / dir_norm,
                    };
                    let alpha_init = if raw_alpha.is_finite() {
                        raw_alpha.max(alpha_init_min).min(alpha_init_max)
                    } else {
                        alpha_init_min
                    };

                    let remaining = total_cycles - cycle;
                    let max_evals = MAX_LINE_SEARCH_EVALS.min(remaining);
                    let ls = wolfe_line_search(
                        topology,
                        &mut ctx,
                        &extra_points,
                        &coords,
                        &search_dir,
                        energy,
                        dphi0,
                        alpha_init,
                        alpha_max,
                        max_evals,
                        &mut new_positions,
                        &mut new_forces,
                        &mut best_positions,
                        &mut best_forces,
                    );
                    cycle += ls.evals;

                    if ls.accepted {
                        std::mem::swap(&mut prev_forces, &mut forces);
                        std::mem::swap(&mut coords, &mut best_positions);
                        std::mem::swap(&mut forces, &mut best_forces);
                        energy = ls.energy;
                        energy_components = ls.components;
                        prev_alpha = Some(ls.alpha);
                        prev_dphi0 = Some(dphi0);
                        step_size = (ls.alpha * dir_norm).clamp(1e-8, 1.0);
                    } else if used_cg {
                        cg_initialized = false;
                        prev_alpha = None;
                        prev_dphi0 = None;
                        step_size *= 0.5;
                    } else {
                        break;
                    }

                    if cycle / 100 > last_log_bucket {
                        last_log_bucket = cycle / 100;
                        rms = compute_rms_gradient(&forces);
                        info!(
                            "  CG  {:>6}: energy = {:>14.4}  RMS = {:>12.6}  step = {:.6}",
                            cycle, energy, rms, step_size
                        );
                    }
                }
            }
            MinimizeMethod::Lbfgs { history } => {
                if sd_cycles > 0 {
                    info!(
                        "Switching from SD to L-BFGS (m={}) at cycle {}: energy = {:.4}, RMS = {:.6}",
                        history.max(1),
                        cycle,
                        energy,
                        rms
                    );
                }
                run_lbfgs_phase(
                    topology,
                    &mut ctx,
                    &extra_points,
                    config,
                    history,
                    &mut coords,
                    &mut forces,
                    &mut new_positions,
                    &mut new_forces,
                    &mut energy,
                    &mut energy_components,
                    &mut cycle,
                    total_cycles,
                );
            }
        }
    }

    // Final state.
    rms = compute_rms_gradient(&forces);
    let converged = rms <= config.convergence_rms;

    if converged {
        info!(
            "Minimization converged at cycle {}: energy = {:.4}, RMS = {:.6}",
            cycle, energy, rms
        );
    } else {
        info!(
            "Minimization did NOT converge after {} cycles: energy = {:.4}, RMS = {:.6}",
            cycle, energy, rms
        );
    }

    Ok(MinimizeResult {
        positions: coords,
        final_energy: energy,
        final_rms: rms,
        cycles: cycle,
        converged,
        energy_components,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_gradient_zero_forces() {
        let forces = vec![[0.0; 3]; 10];
        assert!((compute_rms_gradient(&forces)).abs() < 1e-15);
    }

    #[test]
    fn rms_gradient_uniform() {
        // All forces = [1, 1, 1].
        // sum = n * 3, rms = sqrt(3n / (3n)) = 1.0.
        let forces = vec![[1.0, 1.0, 1.0]; 5];
        let rms = compute_rms_gradient(&forces);
        assert!((rms - 1.0).abs() < 1e-10);
    }

    #[test]
    fn rms_gradient_single_atom() {
        let forces = vec![[3.0, 4.0, 0.0]];
        // sum_sq = 9 + 16 = 25, rms = sqrt(25 / 3) = sqrt(8.333..)
        let rms = compute_rms_gradient(&forces);
        let expected = (25.0_f64 / 3.0).sqrt();
        assert!((rms - expected).abs() < 1e-10);
    }

    #[test]
    fn rms_gradient_empty() {
        let forces: Vec<[f64; 3]> = vec![];
        assert!((compute_rms_gradient(&forces)).abs() < 1e-15);
    }

    #[test]
    fn forces_dot_orthogonal() {
        let a = vec![[1.0, 0.0, 0.0]];
        let b = vec![[0.0, 1.0, 0.0]];
        assert!((forces_dot(&a, &b)).abs() < 1e-15);
    }

    #[test]
    fn forces_dot_parallel() {
        let a = vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let b = vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        // dot = 1+4+9+16+25+36 = 91
        assert!((forces_dot(&a, &b) - 91.0).abs() < 1e-10);
    }

    #[test]
    fn forces_norm_unit() {
        let f = vec![[1.0, 0.0, 0.0]];
        assert!((forces_norm(&f) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn minimize_result_fields() {
        let result = MinimizeResult {
            positions: vec![[0.0, 0.0, 0.0]],
            final_energy: -100.0,
            final_rms: 0.005,
            cycles: 500,
            converged: true,
            energy_components: EnergyComponents::default(),
        };
        assert_eq!(result.positions.len(), 1);
        assert!((result.final_energy - (-100.0)).abs() < 1e-10);
        assert_eq!(result.cycles, 500);
        assert!(result.converged);
    }

    #[test]
    fn cubic_interpolate_exact_quadratic_both_orientations() {
        // phi(a) = (a - 1)^2, phi'(a) = 2(a - 1), exact minimizer at a = 1.0.
        let phi = |a: f64| (a - 1.0).powi(2);
        let dphi = |a: f64| 2.0 * (a - 1.0);

        let a_fwd = cubic_interpolate(0.0, phi(0.0), dphi(0.0), 3.0, phi(3.0), dphi(3.0));
        assert!((a_fwd - 1.0).abs() < 1e-12, "forward got {a_fwd}");

        let a_rev = cubic_interpolate(3.0, phi(3.0), dphi(3.0), 0.0, phi(0.0), dphi(0.0));
        assert!((a_rev - 1.0).abs() < 1e-12, "reversed got {a_rev}");
    }

    #[test]
    fn cubic_interpolate_exact_cubic() {
        // phi(a) = a^3 - 3a^2 + 2 -> phi'(a) = 3a^2 - 6a, local min at a = 2.0.
        let phi = |a: f64| a.powi(3) - 3.0 * a.powi(2) + 2.0;
        let dphi = |a: f64| 3.0 * a.powi(2) - 6.0 * a;

        let a = cubic_interpolate(0.5, phi(0.5), dphi(0.5), 3.5, phi(3.5), dphi(3.5));
        assert!((a - 2.0).abs() < 1e-12, "cubic min got {a}");
    }

    #[test]
    fn cubic_interpolate_safeguards_nonfinite_and_wall() {
        // Non-finite high endpoint (e.g., 1/r^12 clash) falls back to midpoint.
        let a_inf = cubic_interpolate(0.0, -10.0, -5.0, 2.0, f64::INFINITY, f64::INFINITY);
        assert!((a_inf - 1.0).abs() < 1e-12);

        // Extreme steep wall keeps result strictly inside [lo + 10%, hi - 10%].
        let a_wall = cubic_interpolate(0.0, -10.0, -1.0, 1.0, 1e12, 1e14);
        assert!((0.1..=0.9).contains(&a_wall), "wall safeguard got {a_wall}");
    }

    #[test]
    fn extra_point_force_redistribution_matches_finite_difference_gradient() {
        let ep = WaterExtraPoint {
            ep: 3,
            o: 0,
            h1: 1,
            h2: 2,
            r0: 0.1594,
        };
        let eps = [ep];
        let mut pos = [
            [0.1, -0.2, 0.3],
            [0.85, 0.38, 0.41],
            [-0.51, 0.42, 0.52],
            [0.0, 0.0, 0.0],
        ];
        project_water_extra_points(&eps, &mut pos);

        // Linear test potential E(r_ep) = -f_ep . r_ep so analytical force on EP is f_ep.
        let f_ep = [3.7, -2.1, 1.4];
        let mut forces = [[0.0; 3]; 4];
        forces[3] = f_ep;
        redistribute_extra_point_forces(&eps, &pos, &mut forces);

        // EP force must be zeroed and total force conserved.
        assert_eq!(forces[3], [0.0; 3]);
        for d in 0..3 {
            let sum = forces[0][d] + forces[1][d] + forces[2][d];
            assert!(
                (sum - f_ep[d]).abs() < 1e-12,
                "dim {d}: {sum} vs {}",
                f_ep[d]
            );
        }

        // Central finite difference for every coordinate of O, H1, H2.
        let h = 1e-6;
        let eval_e = |p: &[[f64; 3]; 4]| -> f64 {
            let mut q = *p;
            project_water_extra_points(&eps, &mut q);
            -(f_ep[0] * q[3][0] + f_ep[1] * q[3][1] + f_ep[2] * q[3][2])
        };
        for atom in 0..3 {
            for d in 0..3 {
                let mut p_plus = pos;
                let mut p_minus = pos;
                p_plus[atom][d] += h;
                p_minus[atom][d] -= h;
                let fd_force = -(eval_e(&p_plus) - eval_e(&p_minus)) / (2.0 * h);
                assert!(
                    (forces[atom][d] - fd_force).abs() < 1e-8,
                    "atom {atom} dim {d}: analytic={} fd={fd_force}",
                    forces[atom][d]
                );
            }
        }
    }

    fn charged_triatomic_topology() -> (Topology, Vec<[f64; 3]>) {
        use rst_core::topology::{
            Angle, AngleType, Atom, Bond, BondType, LjTable, TopologyBuilder,
        };
        let mut b = TopologyBuilder::new("charged triatomic");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[
            (1.7683, 0.1520),
            (0.0, 0.0),
        ]));
        b.add_residue("WAT");
        b.add_atom(Atom {
            name: "O".into(),
            amber_type: "OW".into(),
            lj_type: 0,
            charge: -0.834,
            atomic_number: 8,
            mass: 16.0,
            radius: 1.50,
            screen: 0.85,
        });
        b.add_atom(Atom {
            name: "H1".into(),
            amber_type: "HW".into(),
            lj_type: 1,
            charge: 0.417,
            atomic_number: 1,
            mass: 1.008,
            radius: 1.20,
            screen: 0.85,
        });
        b.add_atom(Atom {
            name: "H2".into(),
            amber_type: "HW".into(),
            lj_type: 1,
            charge: 0.417,
            atomic_number: 1,
            mass: 1.008,
            radius: 1.20,
            screen: 0.85,
        });
        let bt = b.add_bond_type(BondType {
            k: 450.0,
            r0: 0.9572,
        });
        b.add_bond(Bond { i: 0, j: 1, ty: bt });
        b.add_bond(Bond { i: 0, j: 2, ty: bt });
        let at = b.add_angle_type(AngleType {
            k: 55.0,
            theta0: 104.52_f64.to_radians(),
        });
        b.add_angle(Angle {
            i: 1,
            j: 0,
            k: 2,
            ty: at,
        });
        // Stretched and bent geometry so initial forces are large.
        let coords = vec![[0.0, 0.0, 0.0], [1.15, 0.0, 0.0], [-0.40, 1.05, 0.0]];
        (b.build().unwrap(), coords)
    }

    #[test]
    fn implicit_solvent_minimization_decreases_mm_plus_gb_energy_and_reports_gb_component() {
        use rst_mm::gb::{compute_gb_energy, GbModel, GbParams};

        let (top, coords) = charged_triatomic_topology();
        let gb_params = GbParams::for_model(GbModel::GbNeck2);
        let initial_mm = rst_mm::MmModel::new(&top).energy(&top, &coords).total();
        let initial_gb = compute_gb_energy(&top, &coords, &gb_params).total;
        let initial_total = initial_mm + initial_gb;

        let config = MinimizeConfig {
            max_cycles: 100,
            sd_cycles: 15,
            convergence_rms: 1e-4,
            gb_params: Some(gb_params.clone()),
            ..MinimizeConfig::default()
        };

        let res = minimize(&top, &coords, None, &config).expect("GB minimization failed");
        assert!(
            res.energy_components.gb < -1.0,
            "expected negative GB energy, got {}",
            res.energy_components.gb
        );
        assert!(
            res.final_energy < initial_total,
            "final energy {} should be < initial {}",
            res.final_energy,
            initial_total
        );
        // Reported GB component matches standalone GB evaluation at final positions.
        let recomputed_gb = compute_gb_energy(&top, &res.positions, &gb_params).total;
        assert!((res.energy_components.gb - recomputed_gb).abs() < 1e-10);
        assert!(res.converged, "expected convergence, rms={}", res.final_rms);
    }

    #[test]
    fn implicit_solvent_minimization_rejects_periodic_box() {
        use rst_mm::gb::GbParams;

        let (top, coords) = charged_triatomic_topology();
        let config = MinimizeConfig {
            gb_params: Some(GbParams::default()),
            ..MinimizeConfig::default()
        };
        let err = minimize(&top, &coords, Some([30.0, 30.0, 30.0]), &config)
            .expect_err("expected validation error for periodic + GB");
        assert!(
            err.to_lowercase().contains("periodic"),
            "error should mention periodic box: {err}"
        );
    }
}
