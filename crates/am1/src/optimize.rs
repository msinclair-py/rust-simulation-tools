//! Quasi-Newton geometry optimization for AM1 (full BFGS / L-BFGS).
//!
//! Minimizes the AM1 total energy (equivalently heat of formation, in kcal/mol)
//! with respect to Cartesian coordinates (in Angstroms) using analytical AM1
//! gradients, dense inverse-Hessian BFGS (for `3 * n_atoms <= 300`) or
//! limited-memory BFGS (`m = 25` fallback for larger systems), per-atom step
//! trust clamping, energy-only Armijo backtracking line search, and adaptive
//! SCF convergence tolerance with a final tight polish.

use std::collections::VecDeque;

use crate::gradient::compute_analytical_gradient;
use crate::molecule::Am1Molecule;
use crate::params::EV_TO_KCAL;
use crate::scf::{run_scf_with_guess, Am1Result, ScfConfig};
use nalgebra::DMatrix;

/// Configuration for AM1 L-BFGS geometry optimization.
#[derive(Debug, Clone)]
pub struct Am1OptConfig {
    /// Maximum number of L-BFGS optimization steps (default: 200).
    pub max_steps: usize,
    /// RMS gradient convergence threshold in kcal/(mol * Angstrom) (default: 0.05, matching SQM).
    pub grad_rms_tol: f64,
    /// Maximum gradient component convergence threshold in kcal/(mol * Angstrom) (default: 0.1).
    pub grad_max_tol: f64,
    /// Energy change tolerance in kcal/mol for line-search stagnation fallback (default: 1e-5).
    pub energy_tol: f64,
    /// Number of L-BFGS curvature pairs to retain (default: 10).
    pub lbfgs_history: usize,
    /// Maximum single-step atomic displacement in Angstroms (default: 0.2).
    pub max_step_size: f64,
    /// SCF configuration used at each geometry evaluation.
    pub scf_config: ScfConfig,
}

impl Default for Am1OptConfig {
    fn default() -> Self {
        Self {
            max_steps: 200,
            grad_rms_tol: 0.05,
            grad_max_tol: 0.1,
            energy_tol: 1.0e-5,
            lbfgs_history: 10,
            max_step_size: 0.2,
            scf_config: ScfConfig::default(),
        }
    }
}

/// Result of an AM1 geometry optimization.
#[derive(Debug, Clone)]
pub struct Am1OptResult {
    /// Optimized Cartesian coordinates in Angstroms.
    pub coords: Vec<[f64; 3]>,
    /// Final converged SCF result at the optimized geometry.
    pub scf: Am1Result,
    /// Final analytical gradient in kcal/(mol * Angstrom).
    pub gradient_kcal: Vec<[f64; 3]>,
    /// Final RMS gradient in kcal/(mol * Angstrom).
    pub rms_gradient_kcal: f64,
    /// Final maximum absolute gradient component in kcal/(mol * Angstrom).
    pub max_gradient_kcal: f64,
    /// Number of optimization steps taken.
    pub n_steps: usize,
    /// Whether the gradient convergence criteria were satisfied.
    pub converged: bool,
}

/// Evaluate AM1 SCF only (for energy-only line-search trials).
fn eval_energy_only(
    atomic_numbers: &[u8],
    coords: &[[f64; 3]],
    charge: i32,
    scf_cfg: &ScfConfig,
    density_guess: Option<&DMatrix<f64>>,
) -> Result<(Am1Molecule, Am1Result), String> {
    let mol = Am1Molecule::new(atomic_numbers, coords, charge)?;
    let mut scf = run_scf_with_guess(&mol, scf_cfg, density_guess)?;
    // If warm-start failed to converge, retry from fresh neutral-atom density guess
    if !scf.converged && density_guess.is_some() {
        scf = run_scf_with_guess(&mol, scf_cfg, None)?;
    }
    if !scf.converged {
        return Err(format!(
            "AM1 SCF failed to converge after {} iterations (rms density change: {:.3e})",
            scf.n_iterations, scf.rms_density_change
        ));
    }
    Ok((mol, scf))
}

fn eval_grad_from_scf(mol: &Am1Molecule, density: &DMatrix<f64>) -> Vec<f64> {
    let grad_ev = compute_analytical_gradient(mol, density);
    let mut grad_flat = Vec::with_capacity(mol.atoms.len() * 3);
    for g in &grad_ev {
        grad_flat.push(g[0] * EV_TO_KCAL);
        grad_flat.push(g[1] * EV_TO_KCAL);
        grad_flat.push(g[2] * EV_TO_KCAL);
    }
    grad_flat
}

/// Evaluate AM1 SCF and analytical gradient (in kcal/mol and kcal/(mol*A)).
fn eval_energy_and_grad(
    atomic_numbers: &[u8],
    coords: &[[f64; 3]],
    charge: i32,
    scf_cfg: &ScfConfig,
    density_guess: Option<&DMatrix<f64>>,
) -> Result<(Am1Result, Vec<f64>), String> {
    let (mol, scf) = eval_energy_only(atomic_numbers, coords, charge, scf_cfg, density_guess)?;
    let grad_flat = eval_grad_from_scf(&mol, &scf.density);
    Ok((scf, grad_flat))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn grad_norms(g: &[f64]) -> (f64, f64) {
    if g.is_empty() {
        return (0.0, 0.0);
    }
    let sum_sq: f64 = g.iter().map(|v| v * v).sum();
    let rms = (sum_sq / (g.len() as f64)).sqrt();
    let max_abs = g.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    (rms, max_abs)
}

fn unflatten_grad(g: &[f64]) -> Vec<[f64; 3]> {
    g.as_chunks::<3>().0.to_vec()
}

/// Two-loop L-BFGS search direction `d = -H_k * g`.
fn lbfgs_direction(
    g: &[f64],
    s_hist: &VecDeque<Vec<f64>>,
    y_hist: &VecDeque<Vec<f64>>,
) -> Vec<f64> {
    let n = g.len();
    let m = s_hist.len();
    if m == 0 {
        // Initial inverse Hessian scale: typical bond force constant ~1000 kcal/(mol*A^2)
        // so initial step scale ~0.002 A / (kcal/(mol*A)).
        let g_norm = dot(g, g).sqrt();
        let scale = if g_norm > 1.0e-12 {
            (0.05 / g_norm).min(0.002)
        } else {
            0.002
        };
        return g.iter().map(|&gi| -scale * gi).collect();
    }

    let mut q = g.to_vec();
    let mut alphas = vec![0.0; m];
    let mut rhos = vec![0.0; m];

    for i in (0..m).rev() {
        let sy = dot(&s_hist[i], &y_hist[i]);
        let rho = if sy.abs() > 1.0e-20 { 1.0 / sy } else { 0.0 };
        rhos[i] = rho;
        let alpha = rho * dot(&s_hist[i], &q);
        alphas[i] = alpha;
        for k in 0..n {
            q[k] -= alpha * y_hist[i][k];
        }
    }

    // Initial Hessian scaling gamma = (s_{m-1} . y_{m-1}) / (y_{m-1} . y_{m-1})
    let sy_last = dot(&s_hist[m - 1], &y_hist[m - 1]);
    let yy_last = dot(&y_hist[m - 1], &y_hist[m - 1]);
    let gamma = if yy_last > 1.0e-20 && sy_last > 0.0 {
        (sy_last / yy_last).clamp(1.0e-6, 1.0)
    } else {
        0.002
    };

    let mut r: Vec<f64> = q.iter().map(|&qi| gamma * qi).collect();

    for i in 0..m {
        let beta = rhos[i] * dot(&y_hist[i], &r);
        let diff = alphas[i] - beta;
        for k in 0..n {
            r[k] += s_hist[i][k] * diff;
        }
    }

    // Return descent direction -r
    for v in &mut r {
        *v = -*v;
    }
    r
}

/// Dimension threshold (`3 * n_atoms`) up to which full dense BFGS is used;
/// larger molecules fall back to L-BFGS with history at least `LARGE_LBFGS_HISTORY`.
const FULL_BFGS_MAX_DIM: usize = 300;
const LARGE_LBFGS_HISTORY: usize = 25;

/// Dense inverse-Hessian BFGS state with Nocedal & Wright initial-step scaling.
struct FullBfgsState {
    dim: usize,
    inv_h: Vec<f64>,
    initialized: bool,
}

impl FullBfgsState {
    fn new(dim: usize) -> Self {
        let mut state = Self {
            dim,
            inv_h: vec![0.0; dim * dim],
            initialized: false,
        };
        state.reset();
        state
    }

    fn reset(&mut self) {
        self.inv_h.fill(0.0);
        for i in 0..self.dim {
            self.inv_h[i * self.dim + i] = 1.0 / 250.0;
        }
        self.initialized = false;
    }

    fn matvec(&self, v: &[f64]) -> Vec<f64> {
        let dim = self.dim;
        let mut out = vec![0.0; dim];
        for i in 0..dim {
            let row = &self.inv_h[i * dim..(i + 1) * dim];
            let mut sum = 0.0;
            for j in 0..dim {
                sum += row[j] * v[j];
            }
            out[i] = sum;
        }
        out
    }

    fn direction(&self, g: &[f64]) -> Vec<f64> {
        if !self.initialized {
            let g_norm = dot(g, g).sqrt();
            let sc = if g_norm > 1.0 { 0.05 / g_norm } else { 0.05 };
            return g.iter().map(|&gi| -sc * gi).collect();
        }
        let mut d = self.matvec(g);
        for v in &mut d {
            *v = -*v;
        }
        d
    }

    fn update(&mut self, s: &[f64], y: &[f64], sy: f64) {
        let dim = self.dim;
        if !self.initialized {
            let yy = dot(y, y);
            let gamma = if yy > 1.0e-30 { sy / yy } else { 1.0 / 250.0 };
            self.inv_h.fill(0.0);
            for i in 0..dim {
                self.inv_h[i * dim + i] = gamma;
            }
            self.initialized = true;
        }
        let rho = 1.0 / sy;
        let hy = self.matvec(y);
        let yhy = dot(y, &hy);
        let c_ss = rho * (1.0 + rho * yhy);
        for i in 0..dim {
            let row = &mut self.inv_h[i * dim..(i + 1) * dim];
            let si = s[i];
            let hyi = hy[i];
            for j in 0..dim {
                row[j] += c_ss * si * s[j] - rho * (hyi * s[j] + si * hy[j]);
            }
        }
    }
}

/// Quasi-Newton Hessian model: dense BFGS for small/medium molecules (`3N <= 300`),
/// L-BFGS (`m >= 25`) fallback for larger systems.
enum QuasiNewton {
    Full(FullBfgsState),
    Limited {
        s_hist: VecDeque<Vec<f64>>,
        y_hist: VecDeque<Vec<f64>>,
        cap: usize,
    },
}

impl QuasiNewton {
    fn new(dim: usize, lbfgs_history: usize) -> Self {
        if dim <= FULL_BFGS_MAX_DIM {
            Self::Full(FullBfgsState::new(dim))
        } else {
            let cap = lbfgs_history.max(LARGE_LBFGS_HISTORY);
            Self::Limited {
                s_hist: VecDeque::with_capacity(cap),
                y_hist: VecDeque::with_capacity(cap),
                cap,
            }
        }
    }

    fn direction(&self, g: &[f64]) -> Vec<f64> {
        match self {
            Self::Full(bfgs) => bfgs.direction(g),
            Self::Limited { s_hist, y_hist, .. } => lbfgs_direction(g, s_hist, y_hist),
        }
    }

    fn has_history(&self) -> bool {
        match self {
            Self::Full(bfgs) => bfgs.initialized,
            Self::Limited { s_hist, .. } => !s_hist.is_empty(),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Full(bfgs) => bfgs.reset(),
            Self::Limited { s_hist, y_hist, .. } => {
                s_hist.clear();
                y_hist.clear();
            }
        }
    }

    fn update(&mut self, s: Vec<f64>, y: Vec<f64>, sy: f64) {
        match self {
            Self::Full(bfgs) => bfgs.update(&s, &y, sy),
            Self::Limited {
                s_hist,
                y_hist,
                cap,
            } => {
                if s_hist.len() == *cap {
                    s_hist.pop_front();
                    y_hist.pop_front();
                }
                s_hist.push_back(s);
                y_hist.push_back(y);
            }
        }
    }
}

/// Optimize molecular geometry with AM1 using full BFGS (for `3 * n_atoms <= 300`)
/// or L-BFGS (`m = 25` fallback for larger molecules) and analytical gradients.
///
/// # Arguments
/// * `atomic_numbers` - Atomic numbers for each atom.
/// * `coords` - Initial Cartesian coordinates in Angstroms, one `[x, y, z]` per atom.
/// * `charge` - Net molecular charge.
/// * `config` - Optional optimizer configuration. Uses defaults if `None`.
pub fn optimize_am1_geometry(
    atomic_numbers: &[u8],
    coords: &[[f64; 3]],
    charge: i32,
    config: Option<Am1OptConfig>,
) -> Result<Am1OptResult, String> {
    let cfg = config.unwrap_or_default();
    let n_atoms = coords.len();
    let mut cur_coords = coords.to_vec();

    // Evaluate initial point
    let (mut cur_scf, mut cur_g) =
        eval_energy_and_grad(atomic_numbers, &cur_coords, charge, &cfg.scf_config, None)?;
    let (mut rms_g, mut max_g) = grad_norms(&cur_g);

    // Single atom or already converged
    if n_atoms <= 1 || (rms_g <= cfg.grad_rms_tol && max_g <= cfg.grad_max_tol) {
        return Ok(Am1OptResult {
            coords: cur_coords,
            scf: cur_scf,
            gradient_kcal: unflatten_grad(&cur_g),
            rms_gradient_kcal: rms_g,
            max_gradient_kcal: max_g,
            n_steps: 0,
            converged: true,
        });
    }

    let mut qn = QuasiNewton::new(n_atoms * 3, cfg.lbfgs_history);
    let mut n_steps = 0;
    let mut converged = false;
    let mut last_used_loose_scf = false;

    for step in 0..cfg.max_steps {
        let mut dir = qn.direction(&cur_g);

        // Ensure descent direction; if not, reset Hessian / history and fall back to steepest descent
        let mut dg = dot(&dir, &cur_g);
        if dg >= 0.0 {
            qn.reset();
            dir = qn.direction(&cur_g);
            dg = dot(&dir, &cur_g);
        }

        // Clamp maximum per-atom displacement to max_step_size
        let mut max_atom_disp = 0.0_f64;
        for a in 0..n_atoms {
            let disp =
                (dir[3 * a].powi(2) + dir[3 * a + 1].powi(2) + dir[3 * a + 2].powi(2)).sqrt();
            max_atom_disp = max_atom_disp.max(disp);
        }
        if max_atom_disp > cfg.max_step_size {
            let scale = cfg.max_step_size / max_atom_disp;
            for v in &mut dir {
                *v *= scale;
            }
            dg *= scale;
        }

        // Adaptive SCF convergence tolerance: looser when far from minimum, tight near convergence
        let mut step_scf_cfg = cfg.scf_config.clone();
        let adaptive_tol = (1.0e-4 * rms_g).clamp(
            cfg.scf_config.convergence,
            cfg.scf_config.convergence.max(1.0e-5),
        );
        step_scf_cfg.convergence = adaptive_tol;

        // Energy-only Armijo backtracking line search on total energy (in kcal/mol)
        let cur_e_kcal = cur_scf.total_energy * EV_TO_KCAL;
        let c1 = 1.0e-4;
        let mut alpha = 1.0;
        let mut accepted = None;

        for _ls in 0..12 {
            let mut trial_coords = cur_coords.clone();
            for a in 0..n_atoms {
                trial_coords[a][0] += alpha * dir[3 * a];
                trial_coords[a][1] += alpha * dir[3 * a + 1];
                trial_coords[a][2] += alpha * dir[3 * a + 2];
            }

            if let Ok((trial_mol, trial_scf)) = eval_energy_only(
                atomic_numbers,
                &trial_coords,
                charge,
                &step_scf_cfg,
                Some(&cur_scf.density),
            ) {
                let trial_e_kcal = trial_scf.total_energy * EV_TO_KCAL;
                if trial_e_kcal <= cur_e_kcal + c1 * alpha * dg
                    || (cur_e_kcal - trial_e_kcal).abs() < cfg.energy_tol
                {
                    let trial_g = eval_grad_from_scf(&trial_mol, &trial_scf.density);
                    accepted = Some((trial_coords, trial_scf, trial_g, alpha));
                    break;
                }
            }
            alpha *= 0.5;
        }

        let Some((next_coords, next_scf, next_g, step_alpha)) = accepted else {
            // Line search failed: if we had curvature history, reset and retry with steepest descent
            if qn.has_history() {
                qn.reset();
                continue;
            }
            break;
        };

        last_used_loose_scf = adaptive_tol > cfg.scf_config.convergence;
        n_steps = step + 1;

        // Record curvature pair (s, y)
        let s: Vec<f64> = dir.iter().map(|&d| step_alpha * d).collect();
        let y: Vec<f64> = next_g
            .iter()
            .zip(cur_g.iter())
            .map(|(gn, go)| gn - go)
            .collect();

        let sy = dot(&s, &y);
        if sy > 1.0e-12 {
            qn.update(s, y, sy);
        }

        cur_coords = next_coords;
        cur_scf = next_scf;
        cur_g = next_g;
        (rms_g, max_g) = grad_norms(&cur_g);

        if rms_g <= cfg.grad_rms_tol && max_g <= cfg.grad_max_tol {
            converged = true;
            break;
        }
    }

    // If the final accepted step used a looser adaptive SCF tolerance, polish with tight SCF
    if last_used_loose_scf {
        if let Ok((tight_scf, tight_g)) = eval_energy_and_grad(
            atomic_numbers,
            &cur_coords,
            charge,
            &cfg.scf_config,
            Some(&cur_scf.density),
        ) {
            cur_scf = tight_scf;
            cur_g = tight_g;
            (rms_g, max_g) = grad_norms(&cur_g);
        }
    }

    Ok(Am1OptResult {
        coords: cur_coords,
        scf: cur_scf,
        gradient_kcal: unflatten_grad(&cur_g),
        rms_gradient_kcal: rms_g,
        max_gradient_kcal: max_g,
        n_steps,
        converged,
    })
}
