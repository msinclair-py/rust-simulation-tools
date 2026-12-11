//! Analytical energy gradients for AM1 (NDDO).
//!
//! For a converged closed-shell RHF/NDDO wavefunction (where the basis is
//! orthonormal, S = I, so there is no Pulay overlap-derivative term), the
//! nuclear gradient of the total energy is the sum of pairwise derivatives:
//!
//!   dE / dR_B = dE_nuc / dR_B
//!             + sum_{mu in A, nu in B} P_{mu,nu} (beta_mu + beta_nu) dS_{mu,nu}/dR_B
//!             - Z_B sum_{mu,nu in A} P_{mu,nu} d(mu nu | s_B s_B)/dR_B
//!             - Z_A sum_{lam,sig in B} P_{lam,sig} d(s_A s_A | lam sig)/dR_B
//!             + sum_{mu,nu in A} sum_{lam,sig in B}
//!                 (P_{mu,nu} P_{lam,sig} - 0.5 P_{mu,lam} P_{nu,sig})
//!                 d(mu nu | lam sig)/dR_B
//!
//! We evaluate each pair's gradient in a singularity-free local diatomic frame
//! `(e1, e2, e3)` with `e1 = (R_A - R_B) / R` (pointing B -> A, matching SQM's
//! TEI convention):
//! - Radial component (`dE/dR`): contracts local density blocks with exact
//!   analytical radial derivatives of nuclear repulsion, local overlaps, and
//!   the 22 local two-electron integrals.
//! - Transverse components (`(1/R) dE/dtheta_2`, `(1/R) dE/dtheta_3`): uses
//!   rotational invariance via the exact `so(3)` commutator
//!   `dP_loc/dtheta_k = P_loc G_k - G_k P_loc` contracted with the already
//!   computed local overlaps and 22 local two-electron integrals.

use crate::molecule::Am1Molecule;
use crate::nuclear::core_core_pair_deriv;
use crate::overlap::{compute_local_overlaps_and_deriv, principal_quantum_number, LocalOverlaps};
use crate::params::{Am1Element, EV_TO_KCAL};
use crate::scf::{run_scf, Am1Result, ScfConfig};
use crate::two_electron::{compute_charge_params, compute_local_tei_and_deriv, ChargeParams};
use nalgebra::DMatrix;

/// Result of an AM1 energy + analytical gradient calculation.
#[derive(Debug, Clone)]
pub struct Am1GradientResult {
    /// Converged SCF result (energy, heat of formation, Mulliken charges, etc.).
    pub scf: Am1Result,
    /// Analytical Cartesian gradient of `total_energy` in eV / Angstrom.
    pub gradient_ev: Vec<[f64; 3]>,
    /// Analytical Cartesian gradient in kcal / (mol * Angstrom).
    pub gradient_kcal: Vec<[f64; 3]>,
}

/// Compute AM1 energy, Mulliken charges, and analytical Cartesian gradient.
///
/// # Arguments
/// * `atomic_numbers` - Atomic numbers for each atom.
/// * `coords` - Cartesian coordinates in Angstroms, one `[x, y, z]` per atom.
/// * `charge` - Net molecular charge.
/// * `config` - Optional SCF configuration. Uses defaults if `None`.
pub fn compute_am1_gradient(
    atomic_numbers: &[u8],
    coords: &[[f64; 3]],
    charge: i32,
    config: Option<ScfConfig>,
) -> Result<Am1GradientResult, String> {
    let mol = Am1Molecule::new(atomic_numbers, coords, charge)?;
    let cfg = config.unwrap_or_default();
    let scf = run_scf(&mol, &cfg)?;
    if !scf.converged {
        return Err(format!(
            "AM1 SCF failed to converge after {} iterations (rms density change: {:.3e})",
            scf.n_iterations, scf.rms_density_change
        ));
    }

    let gradient_ev = compute_analytical_gradient(&mol, &scf.density);
    let gradient_kcal = gradient_ev
        .iter()
        .map(|g| [g[0] * EV_TO_KCAL, g[1] * EV_TO_KCAL, g[2] * EV_TO_KCAL])
        .collect();

    Ok(Am1GradientResult {
        scf,
        gradient_ev,
        gradient_kcal,
    })
}

/// Build a singularity-free right-handed orthonormal frame `(e1, e2, e3)`
/// where `e1 = (R_A - R_B) / R` points from atom B to atom A.
fn build_local_frame(e1: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    // Pick the coordinate axis least aligned with e1 for cross product
    let ax = e1[0].abs();
    let ay = e1[1].abs();
    let az = e1[2].abs();
    let ref_axis = if ax <= ay && ax <= az {
        [1.0, 0.0, 0.0]
    } else if ay <= az {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };

    // e2 = normalize(e1 x ref_axis)
    let c = [
        e1[1] * ref_axis[2] - e1[2] * ref_axis[1],
        e1[2] * ref_axis[0] - e1[0] * ref_axis[2],
        e1[0] * ref_axis[1] - e1[1] * ref_axis[0],
    ];
    let norm = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    let e2 = [c[0] / norm, c[1] / norm, c[2] / norm];

    // e3 = e1 x e2
    let e3 = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];

    (e1, e2, e3)
}

/// Transform a global-frame density block `P[off_a..off_a+na, off_b..off_b+nb]`
/// into the local frame `Q = [e1, e2, e3]` via `Q_tilde^T * P_block * Q_tilde`.
fn rotate_density_block(
    density: &DMatrix<f64>,
    off_a: usize,
    na: usize,
    off_b: usize,
    nb: usize,
    q: &[[f64; 3]; 3],
) -> [[f64; 4]; 4] {
    // q[col][row_global] where col = 0,1,2 corresponds to local e1, e2, e3.
    // Q_tilde is 4x4: (0,0) = 1, (row_g+1, col_l+1) = q[col_l][row_g].
    let mut tmp = [[0.0; 4]; 4];
    for i in 0..na {
        for j in 0..nb {
            tmp[i][j] = density[(off_a + i, off_b + j)];
        }
    }

    // Left multiply by Q_tilde^T: (Q_tilde^T * tmp)[a_l][j]
    let mut left = [[0.0; 4]; 4];
    for j in 0..nb {
        left[0][j] = tmp[0][j];
        if na == 4 {
            for al in 0..3 {
                left[al + 1][j] =
                    q[al][0] * tmp[1][j] + q[al][1] * tmp[2][j] + q[al][2] * tmp[3][j];
            }
        }
    }

    // Right multiply by Q_tilde: (left * Q_tilde)[a_l][b_l]
    let mut out = [[0.0; 4]; 4];
    for al in 0..na {
        out[al][0] = left[al][0];
        if nb == 4 {
            for bl in 0..3 {
                out[al][bl + 1] =
                    left[al][1] * q[bl][0] + left[al][2] * q[bl][1] + left[al][3] * q[bl][2];
            }
        }
    }
    out
}

/// Compute commutator `M * G_k - G_k * M` for infinitesimal rotation generator
/// `G_k` mixing local axis 1 (sigma, index 1) and local axis `k` (pi, index `k` in {2, 3}),
/// where `(G_k)_{1, k} = +1` and `(G_k)_{k, 1} = -1`.
fn commutator_with_generator(m: &[[f64; 4]; 4], na: usize, nb: usize, k: usize) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    // (M * G_k)[i][j]: only nonzero columns j=1 (from col k, sign -1) and j=k (from col 1, sign +1)
    if nb == 4 {
        for i in 0..na {
            out[i][1] -= m[i][k];
            out[i][k] += m[i][1];
        }
    }
    // -(G_k * M)[i][j]: (G_k * M)[1][j] = +M[k][j], (G_k * M)[k][j] = -M[1][j]
    if na == 4 {
        for j in 0..nb {
            out[1][j] -= m[k][j];
            out[k][j] += m[1][j];
        }
    }
    out
}

/// Local-frame overlap element `S_loc(mu, nu)` with `e1 = -dc` (pointing B -> A).
#[inline]
fn local_overlap_elem(ov: &LocalOverlaps, mu: usize, nu: usize) -> f64 {
    match (mu, nu) {
        (0, 0) => ov.ss,
        (0, 1) => -ov.sp,
        (1, 0) => -ov.ps,
        (1, 1) => ov.pp_sigma,
        (2, 2) | (3, 3) => ov.pp_pi,
        _ => 0.0,
    }
}

/// Local-frame two-electron integral `(mu nu | lam sig)` with `e1 = -dc`.
#[inline]
fn local_tei_elem(ri: &[f64; 22], mu: usize, nu: usize, lam: usize, sig: usize) -> f64 {
    let (a, b) = if mu <= nu { (mu, nu) } else { (nu, mu) };
    let (c, d) = if lam <= sig { (lam, sig) } else { (sig, lam) };
    match ((a, b), (c, d)) {
        ((0, 0), (0, 0)) => ri[0],
        ((0, 1), (0, 0)) => ri[1],
        ((1, 1), (0, 0)) => ri[2],
        ((2, 2), (0, 0)) | ((3, 3), (0, 0)) => ri[3],
        ((0, 0), (0, 1)) => ri[4],
        ((0, 1), (0, 1)) => ri[5],
        ((0, 2), (0, 2)) | ((0, 3), (0, 3)) => ri[6],
        ((1, 1), (0, 1)) => ri[7],
        ((2, 2), (0, 1)) | ((3, 3), (0, 1)) => ri[8],
        ((1, 2), (0, 2)) | ((1, 3), (0, 3)) => ri[9],
        ((0, 0), (1, 1)) => ri[10],
        ((0, 0), (2, 2)) | ((0, 0), (3, 3)) => ri[11],
        ((0, 1), (1, 1)) => ri[12],
        ((0, 1), (2, 2)) | ((0, 1), (3, 3)) => ri[13],
        ((0, 2), (1, 2)) | ((0, 3), (1, 3)) => ri[14],
        ((1, 1), (1, 1)) => ri[15],
        ((2, 2), (1, 1)) | ((3, 3), (1, 1)) => ri[16],
        ((1, 1), (2, 2)) | ((1, 1), (3, 3)) => ri[17],
        ((2, 2), (2, 2)) | ((3, 3), (3, 3)) => ri[18],
        ((1, 2), (1, 2)) | ((1, 3), (1, 3)) => ri[19],
        ((2, 2), (3, 3)) | ((3, 3), (2, 2)) => ri[20],
        ((2, 3), (2, 3)) => ri[21],
        _ => 0.0,
    }
}

/// Contract local density blocks with local overlaps (or their derivatives)
/// and local two-electron integrals (or their derivatives) to get either
/// the pairwise electronic energy or its radial derivative `dE_elec/dR`.
#[allow(clippy::too_many_arguments)]
fn contract_radial_elec(
    pa: &Am1Element,
    pb: &Am1Element,
    na: usize,
    nb: usize,
    p_aa: &[[f64; 4]; 4],
    p_bb: &[[f64; 4]; 4],
    p_ab: &[[f64; 4]; 4],
    dov: &LocalOverlaps,
    dri: &[f64; 22],
) -> f64 {
    let za = pa.core_charge as f64;
    let zb = pb.core_charge as f64;
    let mut total = 0.0;

    // 1. Resonance: sum_{mu in A, nu in B} P_ab[mu,nu] * (beta_mu + beta_nu) * dS_loc(mu,nu)
    for mu in 0..na {
        let beta_mu = if mu == 0 { pa.beta_s } else { pa.beta_p };
        for nu in 0..nb {
            let ds = local_overlap_elem(dov, mu, nu);
            if ds != 0.0 {
                let beta_nu = if nu == 0 { pb.beta_s } else { pb.beta_p };
                total += p_ab[mu][nu] * (beta_mu + beta_nu) * ds;
            }
        }
    }

    // 2. Core-electron attraction on A from core B: -Z_B * sum_{mu,nu} P_aa[mu,nu] * d(mu nu | s_B s_B)
    for mu in 0..na {
        for nu in 0..na {
            let v = local_tei_elem(dri, mu, nu, 0, 0);
            if v != 0.0 {
                total -= zb * p_aa[mu][nu] * v;
            }
        }
    }

    // 3. Core-electron attraction on B from core A: -Z_A * sum_{lam,sig} P_bb[lam,sig] * d(s_A s_A | lam sig)
    for lam in 0..nb {
        for sig in 0..nb {
            let v = local_tei_elem(dri, 0, 0, lam, sig);
            if v != 0.0 {
                total -= za * p_bb[lam][sig] * v;
            }
        }
    }

    // 4. Two-center two-electron Coulomb + Exchange:
    //    sum_{mu,nu,lam,sig} (P_aa[mu,nu]*P_bb[lam,sig] - 0.5*P_ab[mu,lam]*P_ab[nu,sig]) * d(mu nu | lam sig)
    for mu in 0..na {
        for nu in 0..na {
            for lam in 0..nb {
                for sig in 0..nb {
                    let g = local_tei_elem(dri, mu, nu, lam, sig);
                    if g != 0.0 {
                        let coeff =
                            p_aa[mu][nu] * p_bb[lam][sig] - 0.5 * p_ab[mu][lam] * p_ab[nu][sig];
                        total += coeff * g;
                    }
                }
            }
        }
    }

    total
}

/// Contract rotated density derivatives `(dp_aa, dp_bb, dp_ab)` with local
/// overlaps `ov` and local TEIs `ri` to compute `dE_elec / dtheta_k`.
#[allow(clippy::too_many_arguments)]
fn contract_angular_elec(
    pa: &Am1Element,
    pb: &Am1Element,
    na: usize,
    nb: usize,
    p_aa: &[[f64; 4]; 4],
    p_bb: &[[f64; 4]; 4],
    p_ab: &[[f64; 4]; 4],
    dp_aa: &[[f64; 4]; 4],
    dp_bb: &[[f64; 4]; 4],
    dp_ab: &[[f64; 4]; 4],
    ov: &LocalOverlaps,
    ri: &[f64; 22],
) -> f64 {
    let za = pa.core_charge as f64;
    let zb = pb.core_charge as f64;
    let mut total = 0.0;

    // 1. Resonance
    for mu in 0..na {
        let beta_mu = if mu == 0 { pa.beta_s } else { pa.beta_p };
        for nu in 0..nb {
            let s = local_overlap_elem(ov, mu, nu);
            if s != 0.0 {
                let beta_nu = if nu == 0 { pb.beta_s } else { pb.beta_p };
                total += dp_ab[mu][nu] * (beta_mu + beta_nu) * s;
            }
        }
    }

    // 2. Core-electron attraction on A
    for mu in 0..na {
        for nu in 0..na {
            let v = local_tei_elem(ri, mu, nu, 0, 0);
            if v != 0.0 {
                total -= zb * dp_aa[mu][nu] * v;
            }
        }
    }

    // 3. Core-electron attraction on B
    for lam in 0..nb {
        for sig in 0..nb {
            let v = local_tei_elem(ri, 0, 0, lam, sig);
            if v != 0.0 {
                total -= za * dp_bb[lam][sig] * v;
            }
        }
    }

    // 4. Two-center two-electron Coulomb + Exchange (product rule on P)
    for mu in 0..na {
        for nu in 0..na {
            for lam in 0..nb {
                for sig in 0..nb {
                    let g = local_tei_elem(ri, mu, nu, lam, sig);
                    if g != 0.0 {
                        let dcoeff = dp_aa[mu][nu] * p_bb[lam][sig]
                            + p_aa[mu][nu] * dp_bb[lam][sig]
                            - 0.5
                                * (dp_ab[mu][lam] * p_ab[nu][sig] + p_ab[mu][lam] * dp_ab[nu][sig]);
                        total += dcoeff * g;
                    }
                }
            }
        }
    }

    total
}

/// Compute the analytical Cartesian gradient `dE_total / dR` (eV / Angstrom)
/// for a molecule with a converged RHF density matrix `density`.
pub(crate) fn compute_analytical_gradient(
    mol: &Am1Molecule,
    density: &DMatrix<f64>,
) -> Vec<[f64; 3]> {
    let n_atoms = mol.atoms.len();
    let mut grad = vec![[0.0; 3]; n_atoms];

    let charge_params: Vec<ChargeParams> = mol
        .atoms
        .iter()
        .map(|a| compute_charge_params(a.params))
        .collect();

    for i in 0..n_atoms {
        let ai = &mol.atoms[i];
        let pi = ai.params;
        let ni = pi.n_orbitals as usize;
        let off_i = ai.basis_offset;
        let nqn_i = principal_quantum_number(ai.atomic_number);

        for j in (i + 1)..n_atoms {
            let aj = &mol.atoms[j];
            let pj = aj.params;
            let nj = pj.n_orbitals as usize;
            let off_j = aj.basis_offset;
            let nqn_j = principal_quantum_number(aj.atomic_number);

            // R_vec = R_j - R_i
            let dx = aj.position[0] - ai.position[0];
            let dy = aj.position[1] - ai.position[1];
            let dz = aj.position[2] - ai.position[2];
            let r_ang = (dx * dx + dy * dy + dz * dz).sqrt();
            if r_ang < 1.0e-10 {
                continue;
            }

            // Local frame with e1 = (R_i - R_j) / R = -R_vec / R
            let e1 = [-dx / r_ang, -dy / r_ang, -dz / r_ang];
            let (e1, e2, e3) = build_local_frame(e1);
            let q = [e1, e2, e3];

            // Rotate density blocks into local frame
            let p_aa = rotate_density_block(density, off_i, ni, off_i, ni, &q);
            let p_bb = rotate_density_block(density, off_j, nj, off_j, nj, &q);
            let p_ab = rotate_density_block(density, off_i, ni, off_j, nj, &q);

            // Local overlaps and radial derivatives (1/Angstrom)
            let (ov, dov) = compute_local_overlaps_and_deriv(
                pi.zeta_s,
                pi.zeta_p,
                pi.n_orbitals,
                nqn_i,
                pj.zeta_s,
                pj.zeta_p,
                pj.n_orbitals,
                nqn_j,
                r_ang,
            );

            // Local TEIs and radial derivatives (eV and eV/Angstrom)
            let (ri, dri) =
                compute_local_tei_and_deriv(pi, pj, &charge_params[i], &charge_params[j], r_ang);

            // Radial derivative dE_pair / dR_ang
            let de_nuc_dr = core_core_pair_deriv(pi, pj, r_ang);
            let de_elec_dr = contract_radial_elec(pi, pj, ni, nj, &p_aa, &p_bb, &p_ab, &dov, &dri);
            let de_dr = de_nuc_dr + de_elec_dr;

            // Transverse derivatives (only nonzero if at least one atom has p-orbitals)
            let (g2, g3) = if ni == 4 || nj == 4 {
                let dp_aa_2 = commutator_with_generator(&p_aa, ni, ni, 2);
                let dp_bb_2 = commutator_with_generator(&p_bb, nj, nj, 2);
                let dp_ab_2 = commutator_with_generator(&p_ab, ni, nj, 2);
                let de_dtheta2 = contract_angular_elec(
                    pi, pj, ni, nj, &p_aa, &p_bb, &p_ab, &dp_aa_2, &dp_bb_2, &dp_ab_2, &ov, &ri,
                );

                let dp_aa_3 = commutator_with_generator(&p_aa, ni, ni, 3);
                let dp_bb_3 = commutator_with_generator(&p_bb, nj, nj, 3);
                let dp_ab_3 = commutator_with_generator(&p_ab, ni, nj, 3);
                let de_dtheta3 = contract_angular_elec(
                    pi, pj, ni, nj, &p_aa, &p_bb, &p_ab, &dp_aa_3, &dp_bb_3, &dp_ab_3, &ov, &ri,
                );

                (de_dtheta2 / r_ang, de_dtheta3 / r_ang)
            } else {
                (0.0, 0.0)
            };

            // Map back to global gradient wrt R_vec = R_j - R_i:
            // Since R_vec = -R * e1, dE/dR_vec = (-dE/dR)*e1 + g2*e2 + g3*e3
            let g1 = -de_dr;
            let gx = g1 * e1[0] + g2 * e2[0] + g3 * e3[0];
            let gy = g1 * e1[1] + g2 * e2[1] + g3 * e3[1];
            let gz = g1 * e1[2] + g2 * e2[2] + g3 * e3[2];

            grad[j][0] += gx;
            grad[j][1] += gy;
            grad[j][2] += gz;

            grad[i][0] -= gx;
            grad[i][1] -= gy;
            grad[i][2] -= gz;
        }
    }

    grad
}
