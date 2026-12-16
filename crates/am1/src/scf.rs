//! Self-consistent field (SCF) procedure for AM1.
//!
//! Iterative solution: build Fock matrix, diagonalize, fill orbitals,
//! build new density matrix, check convergence. Uses simple damping
//! for initial cold-start iterations, then switches to DIIS.
//!
//! Internally uses pure-Rust `faer` (`Par::Seq`) with preallocated
//! `MemBuffer` scratch space for blocked symmetric eigendecomposition
//! and GEMM density/commutator builds, converting back to
//! `nalgebra::DMatrix<f64>` only at the public `Am1Result` boundary.

use crate::fock::{build_fock_into, FockScratch, RotatedTei};
use crate::hamiltonian::build_core_hamiltonian;
use crate::molecule::Am1Molecule;
use crate::nuclear::compute_nuclear_repulsion;
use crate::overlap::compute_overlap_matrix;
use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{self_adjoint_evd, self_adjoint_evd_scratch, ComputeEigenvectors};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use nalgebra::{DMatrix, DVector};

/// SCF configuration.
#[derive(Debug, Clone)]
pub struct ScfConfig {
    /// Maximum number of SCF iterations.
    pub max_iter: usize,
    /// RMS density change convergence threshold.
    pub convergence: f64,
    /// Number of initial iterations to use simple damping.
    pub damping_iters: usize,
    /// Damping factor for initial iterations (0 = no damping, 1 = full damping).
    pub damping_factor: f64,
    /// Maximum number of DIIS vectors to store.
    pub diis_size: usize,
}

impl Default for ScfConfig {
    fn default() -> Self {
        Self {
            max_iter: 200,
            convergence: 1.0e-8,
            damping_iters: 3,
            damping_factor: 0.5,
            diis_size: 6,
        }
    }
}

/// Result of an AM1 calculation.
#[derive(Debug, Clone)]
pub struct Am1Result {
    /// Total energy in eV.
    pub total_energy: f64,
    /// Electronic energy in eV.
    pub electronic_energy: f64,
    /// Nuclear repulsion energy in eV.
    pub nuclear_repulsion: f64,
    /// Heat of formation in kcal/mol.
    pub heat_of_formation: f64,
    /// Mulliken charges per atom.
    pub charges: Vec<f64>,
    /// Orbital energies in eV.
    pub orbital_energies: Vec<f64>,
    /// Whether SCF converged.
    pub converged: bool,
    /// Number of SCF iterations.
    pub n_iterations: usize,
    /// Final RMS density change.
    pub rms_density_change: f64,
    /// Density matrix.
    pub density: DMatrix<f64>,
}

/// Incremental DIIS history storing Fock/commutator matrices and the cached
/// error inner-product matrix `B(i, j) = Tr(e_i^T e_j)`.
struct DiisState {
    max_size: usize,
    focks: Vec<Mat<f64>>,
    errors: Vec<Mat<f64>>,
    b_cache: Vec<Vec<f64>>,
}

impl DiisState {
    fn new(max_size: usize) -> Self {
        Self {
            max_size: max_size.max(1),
            focks: Vec::with_capacity(max_size.max(1)),
            errors: Vec::with_capacity(max_size.max(1)),
            b_cache: Vec::with_capacity(max_size.max(1)),
        }
    }

    /// Inner product of two skew-symmetric commutator matrices:
    /// `sum_{r, c} a[r, c] * b[r, c] = 2 * sum_{c} sum_{r < c} a[r, c] * b[r, c]`.
    #[inline]
    fn skew_dot(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
        let n = a.nrows();
        let mut sum = 0.0;
        for c in 1..n {
            for r in 0..c {
                sum += a[(r, c)] * b[(r, c)];
            }
        }
        2.0 * sum
    }

    /// Push a new `(fock, error)` pair and incrementally update `b_cache`.
    fn push(&mut self, fock: Mat<f64>, error: Mat<f64>) {
        if self.focks.len() >= self.max_size {
            self.focks.remove(0);
            self.errors.remove(0);
            self.b_cache.remove(0);
            for row in &mut self.b_cache {
                row.remove(0);
            }
        }

        let old_m = self.errors.len();
        let mut new_row = Vec::with_capacity(old_m + 1);
        for i in 0..old_m {
            let d = Self::skew_dot(&self.errors[i], &error);
            self.b_cache[i].push(d);
            new_row.push(d);
        }
        new_row.push(Self::skew_dot(&error, &error));
        self.b_cache.push(new_row);

        self.focks.push(fock);
        self.errors.push(error);
    }

    /// Most recently pushed un-extrapolated Fock matrix `F(P_old)`, if any.
    fn last_fock(&self) -> Option<&Mat<f64>> {
        self.focks.last()
    }

    /// Extrapolate the Fock matrix directly into `out` if at least 2 vectors are stored.
    fn extrapolate_into(&self, out: &mut Mat<f64>) -> bool {
        let m = self.focks.len();
        if m < 2 {
            return false;
        }
        let dim = m + 1;
        let mut b = DMatrix::<f64>::zeros(dim, dim);
        for i in 0..m {
            for j in 0..m {
                b[(i, j)] = self.b_cache[i][j];
            }
            b[(i, m)] = -1.0;
            b[(m, i)] = -1.0;
        }
        let mut rhs = DVector::<f64>::zeros(dim);
        rhs[m] = -1.0;
        let Some(coeffs) = b.lu().solve(&rhs) else {
            return false;
        };

        let n = out.nrows();
        for c in 0..n {
            for r in 0..n {
                out[(r, c)] = 0.0;
            }
        }
        for k in 0..m {
            let ck = coeffs[k];
            let fk = &self.focks[k];
            for c in 0..n {
                for r in 0..n {
                    out[(r, c)] += ck * fk[(r, c)];
                }
            }
        }
        true
    }
}

/// Run the SCF procedure.
pub fn run_scf(mol: &Am1Molecule, config: &ScfConfig) -> Result<Am1Result, String> {
    run_scf_with_guess(mol, config, None)
}

/// Run the SCF procedure with an optional initial density matrix guess (for warm-starting
/// geometry optimization steps).
pub(crate) fn run_scf_with_guess(
    mol: &Am1Molecule,
    config: &ScfConfig,
    initial_density: Option<&DMatrix<f64>>,
) -> Result<Am1Result, String> {
    let n = mol.n_basis;
    let n_occ = mol.n_occupied();

    if n == 0 {
        return Err("No basis functions".into());
    }
    if n_occ == 0 {
        return Err("No occupied orbitals".into());
    }
    if n_occ > n {
        return Err(format!(
            "Occupied orbitals ({n_occ}) exceed basis size ({n})"
        ));
    }

    // Compute overlap matrix, pre-rotated TEIs (i < j), and core Hamiltonian
    let overlap = compute_overlap_matrix(mol);
    let rtei = RotatedTei::build(mol);
    let h_core = build_core_hamiltonian(mol, &overlap, &rtei);

    // Initial guess: warm-start density if provided and compatible, otherwise
    // diagonal neutral-atom density matrix (standard MOPAC/SQM guess).
    let is_warm_start = matches!(initial_density, Some(d) if d.nrows() == n && d.ncols() == n);
    let mut density = if is_warm_start {
        let d = initial_density.unwrap();
        let mut mat = Mat::<f64>::zeros(n, n);
        for j in 0..n {
            for i in 0..n {
                mat[(i, j)] = d[(i, j)];
            }
        }
        mat
    } else {
        build_initial_density(mol)
    };
    let mut old_density = density.clone();
    let mut fock = Mat::<f64>::zeros(n, n);
    let mut fd_buf = Mat::<f64>::zeros(n, n);

    // Preallocated scratch buffers for Fock construction and faer EVD
    let mut fock_scratch = FockScratch::new(mol.atoms.len());

    let mut evals = Diag::<f64>::zeros(n);
    let mut evecs = Mat::<f64>::zeros(n, n);
    let evd_params = Default::default();
    let evd_scratch =
        self_adjoint_evd_scratch::<f64>(n, ComputeEigenvectors::Yes, Par::Seq, evd_params);
    let mut evd_mem = MemBuffer::new(evd_scratch);

    // Disable damping on warm-started SCF (avoids retarding convergence & wasting Fock builds)
    let eff_damping_iters = if is_warm_start {
        0
    } else {
        config.damping_iters
    };

    let mut diis = DiisState::new(config.diis_size);

    let mut converged = false;
    let mut n_iter = 0;
    let mut rms_change = f64::MAX;

    for iter in 0..config.max_iter {
        n_iter = iter + 1;

        if iter < eff_damping_iters && iter > 0 {
            let alpha = config.damping_factor;
            let om_alpha = 1.0 - alpha;
            for j in 0..n {
                for i in 0..n {
                    density[(i, j)] = om_alpha * density[(i, j)] + alpha * old_density[(i, j)];
                }
            }
        }

        build_fock_into(mol, &h_core, &density, &rtei, &mut fock_scratch, &mut fock);

        if iter >= eff_damping_iters {
            // Single-matmul commutator: F*D - D*F = M - M^T since F and D are symmetric
            matmul(
                fd_buf.as_mut(),
                Accum::Replace,
                fock.as_ref(),
                density.as_ref(),
                1.0,
                Par::Seq,
            );
            let mut error = Mat::<f64>::zeros(n, n);
            for j in 0..n {
                for i in 0..n {
                    error[(i, j)] = fd_buf[(i, j)] - fd_buf[(j, i)];
                }
            }

            diis.push(fock.clone(), error);
            diis.extrapolate_into(&mut fock);
        }

        // Diagonalize symmetric Fock matrix with faer (eigenvalues sorted ascending)
        self_adjoint_evd(
            fock.as_ref(),
            evals.as_mut(),
            Some(evecs.as_mut()),
            Par::Seq,
            MemStack::new(&mut evd_mem),
            evd_params,
        )
        .map_err(|_| "faer self_adjoint_eigen failed".to_string())?;

        // Build new density matrix: P = 2 * C_occ * C_occ^T via faer GEMM
        let u_occ = evecs.as_ref().subcols(0, n_occ);
        std::mem::swap(&mut old_density, &mut density);
        matmul(
            density.as_mut(),
            Accum::Replace,
            u_occ,
            u_occ.transpose(),
            2.0,
            Par::Seq,
        );

        // Check convergence
        let mut rms = 0.0;
        for j in 0..n {
            for i in 0..n {
                let diff = density[(i, j)] - old_density[(i, j)];
                rms += diff * diff;
            }
        }
        rms_change = (rms / (n * n) as f64).sqrt();

        if rms_change < config.convergence {
            converged = true;
            break;
        }
    }

    // Compute final electronic energy without a redundant post-convergence Fock build or
    // diagonalization: on a converged iteration, `F(old_density)` is already available
    // (either as `diis.last_fock()` or `fock` during damping), and by variationality
    // E_elec(old_density) agrees with E_elec(density) to O(rms_change^2).
    let (e_density, e_fock): (&Mat<f64>, &Mat<f64>) = if converged {
        let f_of_old = diis.last_fock().unwrap_or(&fock);
        (&old_density, f_of_old)
    } else {
        build_fock_into(mol, &h_core, &density, &rtei, &mut fock_scratch, &mut fock);
        (&density, &fock)
    };
    let mut electronic_energy = 0.0;
    for j in 0..n {
        for i in 0..n {
            electronic_energy += e_density[(i, j)] * (h_core[(i, j)] + e_fock[(i, j)]);
        }
    }
    electronic_energy *= 0.5;
    let nuclear_repulsion = compute_nuclear_repulsion(mol);
    let total_energy = electronic_energy + nuclear_repulsion;
    let heat_of_formation = compute_heat_of_formation(mol, total_energy);

    // Convert final density to DMatrix<f64> to preserve public Am1Result API
    let mut density_na = DMatrix::<f64>::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            density_na[(i, j)] = density[(i, j)];
        }
    }
    let charges = crate::charges::compute_mulliken_charges(mol, &density_na);
    let orbital_energies = (0..n).map(|i| evals[i]).collect();

    Ok(Am1Result {
        total_energy,
        electronic_energy,
        nuclear_repulsion,
        heat_of_formation,
        charges,
        orbital_energies,
        converged,
        n_iterations: n_iter,
        rms_density_change: rms_change,
        density: density_na,
    })
}

/// Build the standard NDDO diagonal initial density matrix.
///
/// Each atom starts neutral (`Z_core / n_orb` on each of its basis diagonals),
/// with any net molecular charge distributed uniformly across basis functions
/// so that `Tr(P) = 2 * n_occ`.
fn build_initial_density(mol: &Am1Molecule) -> Mat<f64> {
    let n = mol.n_basis;
    let charge_per_orb = (mol.charge as f64) / (n as f64);
    let mut p = Mat::<f64>::zeros(n, n);
    for atom in &mol.atoms {
        let n_orb = atom.params.n_orbitals as usize;
        let diag = (atom.params.core_charge as f64) / (n_orb as f64) - charge_per_orb;
        for offset in 0..n_orb {
            let idx = atom.basis_offset + offset;
            p[(idx, idx)] = diag;
        }
    }
    p
}

/// Compute heat of formation from total energy.
fn compute_heat_of_formation(mol: &Am1Molecule, total_energy: f64) -> f64 {
    // Heat of formation = total_energy - sum(atomic_electronic_energies) + sum(atomic_heats_of_formation)
    let mut atomic_energy = 0.0;
    let mut atomic_hof = 0.0;

    for atom in &mol.atoms {
        atomic_energy += compute_isolated_atom_energy(atom.params);
        atomic_hof += atom.params.heat_of_form;
    }

    // Convert total energy from eV to kcal/mol for comparison
    let total_kcal = total_energy * crate::params::EV_TO_KCAL;
    let atomic_kcal = atomic_energy * crate::params::EV_TO_KCAL;

    (total_kcal - atomic_kcal) + atomic_hof
}

/// Compute the electronic energy of an isolated atom.
///
/// This matches the SQM/MOPAC EISOL formula exactly:
///
///   EISOL = USS*IOS + UPP*IOP + GSS*GSSC + GSP*GSPC + GPP*GPPC + GP2*GP2C + HSP*HSPC
///
/// where IOS = number of s electrons, IOP = number of p electrons, and the
/// coefficients are:
///   GSSC = max(IOS - 1, 0)
///   GSPC = IOS * IOP
///   GP2C = IOP*(IOP-1)/2 + 0.5 * min(IOP, 6-IOP) * (min(IOP, 6-IOP) - 1) / 2
///   GPPC = -0.5 * min(IOP, 6-IOP) * (min(IOP, 6-IOP) - 1) / 2
///   HSPC = -IOP
///
/// Reference: qm2_load_params_and_allocate.F90 in SQM.
fn compute_isolated_atom_energy(p: &crate::params::Am1Element) -> f64 {
    // Determine electron configuration: IOS = s electrons, IOP = p electrons
    let (ios, iop) = match p.core_charge {
        1 => (1_i32, 0_i32), // H: 1 s-electron
        _ => {
            // For sp atoms with core_charge >= 2: IOS=2, IOP = core_charge - 2
            (2_i32, p.core_charge as i32 - 2)
        }
    };

    // One-electron part
    let e_one = (ios as f64) * p.uss + (iop as f64) * p.upp;

    // Two-electron coefficients (exact SQM formula)
    let gssc = (ios - 1).max(0) as f64;
    let gspc = (ios * iop) as f64;
    let min_iop = iop.min(6 - iop);
    let gppc = -0.5 * (min_iop * (min_iop - 1) / 2) as f64;
    let gp2c = (iop * (iop - 1) / 2) as f64 + 0.5 * (min_iop * (min_iop - 1) / 2) as f64;
    let hspc = -(iop as f64);

    let e_two = p.gss * gssc + p.gsp * gspc + p.gpp * gppc + p.gp2 * gp2c + p.hsp * hspc;

    e_one + e_two
}
