//! Core Hamiltonian construction for AM1.
//!
//! The core Hamiltonian H has:
//! - Diagonal: U_ss/U_pp + core-electron attraction from other atoms
//! - Off-diagonal same-atom: core-electron attraction terms
//! - Off-diagonal two-center: resonance integrals (0.5 * (beta_mu + beta_nu) * S_mu_nu)

use crate::fock::{n_orbital_pairs, RotatedTei, PAIR_ORBS};
use crate::molecule::Am1Molecule;
use faer::Mat;
use nalgebra::DMatrix;

/// Build the core Hamiltonian matrix directly into a `faer::Mat<f64>` using
/// pre-rotated two-electron integrals `rtei` (exploiting `W_ji = W_ij^T` for `i < j`).
///
/// H_core(mu,mu) = U_mu + sum_B V_AB(mu,mu)
/// H_core(mu,nu) same atom = V_AB(mu,nu) terms
/// H_core(mu,nu) different atoms = 0.5*(beta_mu + beta_nu)*S(mu,nu)
///
/// The core-electron attraction term for each orbital pair (mu_A, nu_A)
/// from atom B's nuclear charge is:
///
///   V_AB(mu, nu) = -Z_B * (mu_A nu_A | s_B s_B)
pub(crate) fn build_core_hamiltonian(
    mol: &Am1Molecule,
    overlap: &DMatrix<f64>,
    rtei: &RotatedTei,
) -> Mat<f64> {
    let n = mol.n_basis;
    let mut h = Mat::<f64>::zeros(n, n);

    // Diagonal one-center terms: orbital energies U_ss, U_pp
    for atom_a in mol.atoms.iter() {
        let pa = atom_a.params;
        let offset = atom_a.basis_offset;

        h[(offset, offset)] = pa.uss;
        if pa.n_orbitals >= 4 {
            for k in 1..4 {
                h[(offset + k, offset + k)] = pa.upp;
            }
        }
    }

    // Core-electron attraction from other atoms using pre-rotated W_ij (i < j):
    //   V_ij(mu, nu) = -Z_j * W_ij[pa * npb + 0]   (lam=0, sig=0 -> pb=0)
    //   V_ji(lam, sig) = -Z_i * W_ij[0 * npb + pb] (mu=0, nu=0 -> pa=0)
    let n_atoms = mol.atoms.len();
    let mut pair_idx = 0usize;
    for i in 0..n_atoms {
        let ai = &mol.atoms[i];
        let offi = ai.basis_offset;
        let ni = ai.params.n_orbitals as usize;
        let npa = n_orbital_pairs(ni);
        let za = ai.params.core_charge as f64;

        for j in (i + 1)..n_atoms {
            let aj = &mol.atoms[j];
            let offj = aj.basis_offset;
            let nj = aj.params.n_orbitals as usize;
            let npb = n_orbital_pairs(nj);
            let zb = aj.params.core_charge as f64;

            let w = rtei.pair_block(pair_idx, npa, npb);
            pair_idx += 1;

            // Atom i attracted to core j
            for pa in 0..npa {
                let (mu, nu) = PAIR_ORBS[pa];
                let v = -zb * w[pa * npb];
                h[(offi + mu, offi + nu)] += v;
                if mu != nu {
                    h[(offi + nu, offi + mu)] += v;
                }
            }

            // Atom j attracted to core i
            for pb in 0..npb {
                let (lam, sig) = PAIR_ORBS[pb];
                let v = -za * w[pb];
                h[(offj + lam, offj + sig)] += v;
                if lam != sig {
                    h[(offj + sig, offj + lam)] += v;
                }
            }

            // Off-diagonal two-center elements: resonance integrals
            for mu in 0..ni {
                let gi = offi + mu;
                let beta_mu = if mu == 0 {
                    ai.params.beta_s
                } else {
                    ai.params.beta_p
                };
                for nu in 0..nj {
                    let gj = offj + nu;
                    let beta_nu = if nu == 0 {
                        aj.params.beta_s
                    } else {
                        aj.params.beta_p
                    };
                    let h_val = 0.5 * (beta_mu + beta_nu) * overlap[(gi, gj)];
                    h[(gi, gj)] = h_val;
                    h[(gj, gi)] = h_val;
                }
            }
        }
    }

    h
}
