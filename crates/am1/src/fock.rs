//! Fock matrix construction for AM1.
//!
//! F = H_core + G(P)
//! where G has one-center and two-center electron-electron repulsion terms.
//!
//! Two-center global-frame two-electron integral blocks `W_ij[10][10]` are
//! pre-rotated once per geometry for unordered pairs `i < j` (exploiting
//! `W_ji = W_ij^T`), and one-center Fock terms use closed-form NDDO formulas.

use crate::molecule::Am1Molecule;
use crate::params::BOHR_TO_ANG;
use crate::two_electron::{compute_charge_params, compute_tei_block, get_tei_global};
use faer::Mat;

/// Symmetric orbital-pair index for 4-orbital (s, px, py, pz) basis:
/// (0,0)->0, (0,1)->1, (0,2)->2, (0,3)->3, (1,1)->4, (1,2)->5, (1,3)->6, (2,2)->7, (2,3)->8, (3,3)->9.
const PAIR_IDX: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]];

/// Ordered orbital pairs `(mu, nu)` with `mu <= nu` corresponding to `PAIR_IDX`.
pub(crate) const PAIR_ORBS: [(usize, usize); 10] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 2),
    (2, 3),
    (3, 3),
];

/// Pre-rotated global-frame two-electron integral blocks for all unordered pairs `i < j`.
pub(crate) struct RotatedTei {
    /// Flat storage of `W_ij[pa * npb + pb]` for `i < j`.
    data: Vec<f64>,
    /// Offset into `data` for each unordered pair `(i, j)` with `i < j`.
    pair_offsets: Vec<usize>,
    n_atoms: usize,
}

impl RotatedTei {
    /// Compute local two-electron integrals and rotate them to the global frame
    /// once per geometry for all unordered atom pairs `i < j`.
    pub(crate) fn build(mol: &Am1Molecule) -> Self {
        let n_atoms = mol.atoms.len();
        let n_pairs = n_atoms * (n_atoms.saturating_sub(1)) / 2;
        let mut pair_offsets = Vec::with_capacity(n_pairs);
        let mut data = Vec::with_capacity(n_pairs * 100);

        let charge_params: Vec<_> = mol
            .atoms
            .iter()
            .map(|a| compute_charge_params(a.params))
            .collect();

        for i in 0..n_atoms {
            let pi = mol.atoms[i].params;
            let ni = pi.n_orbitals as usize;
            let npa = if ni == 4 { 10 } else { 1 };
            let cpi = &charge_params[i];
            for j in (i + 1)..n_atoms {
                pair_offsets.push(data.len());
                let pj = mol.atoms[j].params;
                let nj = pj.n_orbitals as usize;
                let npb = if nj == 4 { 10 } else { 1 };
                let r_bohr = mol.distance(i, j) / BOHR_TO_ANG;
                let block = compute_tei_block(pi, pj, cpi, &charge_params[j], r_bohr);
                let dc = mol.direction_cosines(i, j);
                for pa in 0..npa {
                    let (mu, nu) = PAIR_ORBS[pa];
                    for pb in 0..npb {
                        let (lam, sig) = PAIR_ORBS[pb];
                        data.push(get_tei_global(&block, pi, pj, &dc, mu, nu, lam, sig));
                    }
                }
            }
        }
        Self {
            data,
            pair_offsets,
            n_atoms,
        }
    }

    /// Visit every unordered atom pair `(i, j)` with `i < j`, passing `(i, j, npa, npb, w_ij)`.
    /// Encapsulates the triangular `pair_offsets` layout so callers never track `pair_idx`.
    #[inline]
    pub(crate) fn for_each_pair(
        &self,
        mol: &Am1Molecule,
        mut visit: impl FnMut(usize, usize, usize, usize, &[f64]),
    ) {
        let mut pair_idx = 0usize;
        for i in 0..self.n_atoms {
            let npa = n_orbital_pairs(mol.atoms[i].params.n_orbitals as usize);
            for j in (i + 1)..self.n_atoms {
                let npb = n_orbital_pairs(mol.atoms[j].params.n_orbitals as usize);
                let start = self.pair_offsets[pair_idx];
                let w = &self.data[start..start + npa * npb];
                pair_idx += 1;
                visit(i, j, npa, npb, w);
            }
        }
    }
}

/// Reusable per-atom scratch buffers for allocation-free Fock construction.
pub(crate) struct FockScratch {
    p_vecs: Vec<[f64; 10]>,
    g_coul: Vec<[f64; 10]>,
}

impl FockScratch {
    pub(crate) fn new(n_atoms: usize) -> Self {
        Self {
            p_vecs: vec![[0.0; 10]; n_atoms],
            g_coul: vec![[0.0; 10]; n_atoms],
        }
    }
}

/// Number of unique symmetric orbital pairs for `norb` (1 for s-only, 10 for sp).
#[inline]
pub(crate) fn n_orbital_pairs(norb: usize) -> usize {
    if norb == 4 {
        10
    } else {
        1
    }
}

/// Build the symmetric Fock matrix directly into `f` using pre-rotated `RotatedTei`.
pub(crate) fn build_fock_into(
    mol: &Am1Molecule,
    h_core: &Mat<f64>,
    density: &Mat<f64>,
    rtei: &RotatedTei,
    scratch: &mut FockScratch,
    f: &mut Mat<f64>,
) {
    let n = h_core.nrows();
    for j in 0..n {
        for i in 0..n {
            f[(i, j)] = h_core[(i, j)];
        }
    }

    // Pre-pack symmetric on-atom density vectors: P_vec[pa] = (1 or 2) * P(mu, nu)
    for (a_idx, atom) in mol.atoms.iter().enumerate() {
        let off = atom.basis_offset;
        let norb = atom.params.n_orbitals as usize;
        let pv = &mut scratch.p_vecs[a_idx];
        if norb == 1 {
            pv[0] = density[(off, off)];
        } else {
            pv[0] = density[(off, off)];
            pv[1] = 2.0 * density[(off, off + 1)];
            pv[2] = 2.0 * density[(off, off + 2)];
            pv[3] = 2.0 * density[(off, off + 3)];
            pv[4] = density[(off + 1, off + 1)];
            pv[5] = 2.0 * density[(off + 1, off + 2)];
            pv[6] = 2.0 * density[(off + 1, off + 3)];
            pv[7] = density[(off + 2, off + 2)];
            pv[8] = 2.0 * density[(off + 2, off + 3)];
            pv[9] = density[(off + 3, off + 3)];
        }
        scratch.g_coul[a_idx] = [0.0; 10];
    }

    // Closed-form one-center Fock terms
    for atom in mol.atoms.iter() {
        let pa = atom.params;
        let off = atom.basis_offset;
        let norb = pa.n_orbitals as usize;
        let gss = pa.gss;
        if norb == 1 {
            f[(off, off)] += 0.5 * density[(off, off)] * gss;
        } else {
            let gsp = pa.gsp;
            let gpp = pa.gpp;
            let gp2 = pa.gp2;
            let hsp = pa.hsp;
            let hpp = 0.5 * (gpp - gp2);
            let pss = density[(off, off)];
            let pxx = density[(off + 1, off + 1)];
            let pyy = density[(off + 2, off + 2)];
            let pzz = density[(off + 3, off + 3)];
            let p_ptot = pxx + pyy + pzz;

            // Diagonals
            f[(off, off)] += 0.5 * pss * gss + p_ptot * (gsp - 0.5 * hsp);
            f[(off + 1, off + 1)] +=
                pss * (gsp - 0.5 * hsp) + 0.5 * pxx * gpp + (pyy + pzz) * (gp2 - 0.5 * hpp);
            f[(off + 2, off + 2)] +=
                pss * (gsp - 0.5 * hsp) + 0.5 * pyy * gpp + (pxx + pzz) * (gp2 - 0.5 * hpp);
            f[(off + 3, off + 3)] +=
                pss * (gsp - 0.5 * hsp) + 0.5 * pzz * gpp + (pxx + pyy) * (gp2 - 0.5 * hpp);

            // Off-diagonals: s-p and p-p
            let sp_fac = 1.5 * hsp - 0.5 * gsp;
            let pp_fac = 1.5 * hpp - 0.5 * gp2;
            for p in 1..4 {
                let v = density[(off, off + p)] * sp_fac;
                f[(off, off + p)] += v;
                f[(off + p, off)] += v;
            }
            for (p1, p2) in [(1, 2), (1, 3), (2, 3)] {
                let v = density[(off + p1, off + p2)] * pp_fac;
                f[(off + p1, off + p2)] += v;
                f[(off + p2, off + p1)] += v;
            }
        }
    }

    // Two-center Coulomb & Exchange for unordered pairs i < j
    rtei.for_each_pair(mol, |i, j, npa, npb, w| {
        let offi = mol.atoms[i].basis_offset;
        let ni = mol.atoms[i].params.n_orbitals as usize;
        let offj = mol.atoms[j].basis_offset;
        let nj = mol.atoms[j].params.n_orbitals as usize;
        let pi_vec = scratch.p_vecs[i];
        let pj_vec = scratch.p_vecs[j];

        // Two-center Coulomb (both i and j in one pass over w)
        for pa in 0..npa {
            let w_row = &w[pa * npb..(pa + 1) * npb];
            let mut sum_i = 0.0;
            let pi_pa = pi_vec[pa];
            for pb in 0..npb {
                let w_ab = w_row[pb];
                sum_i += w_ab * pj_vec[pb];
                scratch.g_coul[j][pb] += w_ab * pi_pa;
            }
            scratch.g_coul[i][pa] += sum_i;
        }

        // Two-center Exchange: F(gmu, glam) -= 0.5 * sum_{nu,sig} P(gnu, gsig) * W[pair(mu,nu), pair(lam,sig)]
        if ni == 1 && nj == 1 {
            let v = -0.5 * density[(offi, offj)] * w[0];
            f[(offi, offj)] += v;
            f[(offj, offi)] += v;
        } else {
            for mu in 0..ni {
                let gmu = offi + mu;
                for lam in 0..nj {
                    let glam = offj + lam;
                    let mut ex = 0.0;
                    for nu in 0..ni {
                        let pa = PAIR_IDX[mu][nu];
                        let w_row = &w[pa * npb..(pa + 1) * npb];
                        let gnu = offi + nu;
                        for sig in 0..nj {
                            let pb = PAIR_IDX[lam][sig];
                            ex += density[(gnu, offj + sig)] * w_row[pb];
                        }
                    }
                    let v = -0.5 * ex;
                    f[(gmu, glam)] += v;
                    f[(glam, gmu)] += v;
                }
            }
        }
    });

    // Scatter accumulated two-center Coulomb back into F
    for (a_idx, atom) in mol.atoms.iter().enumerate() {
        let off = atom.basis_offset;
        let norb = atom.params.n_orbitals as usize;
        let npa = n_orbital_pairs(norb);
        let g = &scratch.g_coul[a_idx];
        for pa in 0..npa {
            let (mu, nu) = PAIR_ORBS[pa];
            f[(off + mu, off + nu)] += g[pa];
            if mu != nu {
                f[(off + nu, off + mu)] += g[pa];
            }
        }
    }
}
