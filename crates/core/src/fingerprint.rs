//! Fingerprint calculation module for molecular dynamics energy decomposition.
//!
//! This module provides efficient computation of per-residue interaction energies
//! using cell lists for neighbor searching and reaction field electrostatics.

mod session;

pub use session::{FingerprintMode, FrameFingerprint, Session, SessionError};

use rayon::prelude::*;
use std::fmt;

use crate::units::COULOMB_KCAL_ANGSTROM;
use crate::util::distance_squared;

// Physical constants (ADR-0002: Å, kcal/mol, elementary charges)
const ELEMENTARY_CHARGE: f64 = 1.0; // in e
const EPSILON_SOLVENT: f64 = 80.0;
const CUTOFF_DISTANCE: f64 = 10.0; // Å
const CUTOFF_SQUARED: f64 = CUTOFF_DISTANCE * CUTOFF_DISTANCE;

/// Minimum residue count and pair work (`resmap_atoms * binder_atoms`) before dispatching to Rayon.
const FINGERPRINT_RAYON_MIN_RESIDUES: usize = 32;
const FINGERPRINT_RAYON_WORK_THRESHOLD: usize = 50_000;
/// Maximum flat CSR cell count before falling back to direct scan.
const MAX_CSR_CELLS: usize = 262_144;

/// Compile-time reaction field electrostatic parameters for `CUTOFF_DISTANCE` and `EPSILON_SOLVENT`.
const RF_KRF: f64 = (1.0 / (CUTOFF_DISTANCE * CUTOFF_DISTANCE * CUTOFF_DISTANCE))
    * ((EPSILON_SOLVENT - 1.0) / (2.0 * EPSILON_SOLVENT + 1.0));
const RF_CRF: f64 =
    (1.0 / CUTOFF_DISTANCE) * ((3.0 * EPSILON_SOLVENT) / (2.0 * EPSILON_SOLVENT + 1.0));
const COULOMB_Q_SCALE: f64 = COULOMB_KCAL_ANGSTROM * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE;

/// Why [`compute_fingerprints`] rejected its inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FingerprintError {
    /// A per-atom parameter slice did not match `positions.len()`.
    LengthMismatch {
        parameter: &'static str,
        expected: usize,
        got: usize,
    },
    /// `resmap_offsets` has fewer than 2 entries (empty residue map).
    EmptyResidueMap,
    /// `resmap_offsets` is not monotonically non-decreasing.
    NonMonotonicOffsets {
        index: usize,
        prev: usize,
        next: usize,
    },
    /// A `resmap_offsets` entry exceeds `resmap_indices.len()`.
    OffsetOutOfBounds { offset: usize, resmap_len: usize },
    /// An atom index in `resmap_indices` or `binder_indices` is out of bounds.
    AtomIndexOutOfBounds {
        source: &'static str,
        index: usize,
        n_atoms: usize,
    },
}

impl fmt::Display for FingerprintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                parameter,
                expected,
                got,
            } => write!(
                f,
                "{parameter} length ({got}) does not match positions length ({expected})"
            ),
            Self::EmptyResidueMap => {
                write!(f, "resmap_offsets must contain at least 2 entries (1 residue)")
            }
            Self::NonMonotonicOffsets { index, prev, next } => write!(
                f,
                "resmap_offsets must be monotonically non-decreasing: offset[{index}] ({prev}) > offset[{}] ({next})",
                index + 1
            ),
            Self::OffsetOutOfBounds { offset, resmap_len } => write!(
                f,
                "resmap_offsets entry {offset} exceeds resmap_indices length ({resmap_len})"
            ),
            Self::AtomIndexOutOfBounds {
                source,
                index,
                n_atoms,
            } => write!(
                f,
                "{source} atom index {index} out of bounds for {n_atoms} atoms"
            ),
        }
    }
}

impl std::error::Error for FingerprintError {}

/// Flat CSR 3D cell list for neighbor searching over partner atoms.
///
/// Stores global atom indices directly in a contiguous `entries` buffer with
/// `offsets[cell..cell+1]` slicing each cell, avoiding per-cell `Vec` allocations.
/// Supports in-place [`CsrCellList::rebuild`] to reuse backing buffers across frames.
#[derive(Debug, Default)]
pub(crate) struct CsrCellList {
    inv_cell_size: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    min_coords: [f64; 3],
    max_coords: [f64; 3],
    /// `true` when using the CSR grid in `offsets`; `false` when falling back to direct scan of `entries`.
    use_grid: bool,
    offsets: Vec<u32>,
    cursor: Vec<u32>,
    entries: Vec<usize>,
}

impl CsrCellList {
    #[cfg(test)]
    pub(crate) fn build(positions: &[[f64; 3]], partner_indices: &[usize], cell_size: f64) -> Self {
        let mut list = Self::default();
        list.rebuild(positions, partner_indices, cell_size);
        list
    }

    pub(crate) fn rebuild(
        &mut self,
        positions: &[[f64; 3]],
        partner_indices: &[usize],
        cell_size: f64,
    ) {
        self.inv_cell_size = 1.0 / cell_size;
        if partner_indices.is_empty() {
            self.nx = 1;
            self.ny = 1;
            self.nz = 1;
            self.min_coords = [0.0; 3];
            self.max_coords = [0.0; 3];
            self.use_grid = true;
            self.offsets.clear();
            self.offsets.resize(2, 0);
            self.entries.clear();
            return;
        }

        let first = positions[partner_indices[0]];
        let mut min_coords = first;
        let mut max_coords = first;
        for &idx in &partner_indices[1..] {
            let pos = positions[idx];
            for dim in 0..3 {
                if pos[dim] < min_coords[dim] {
                    min_coords[dim] = pos[dim];
                }
                if pos[dim] > max_coords[dim] {
                    max_coords[dim] = pos[dim];
                }
            }
        }

        let inv_cell_size = self.inv_cell_size;
        let nx = ((max_coords[0] - min_coords[0]) * inv_cell_size).ceil() as usize + 1;
        let ny = ((max_coords[1] - min_coords[1]) * inv_cell_size).ceil() as usize + 1;
        let nz = ((max_coords[2] - min_coords[2]) * inv_cell_size).ceil() as usize + 1;
        let total_cells = nx.saturating_mul(ny).saturating_mul(nz);

        self.nx = nx;
        self.ny = ny;
        self.nz = nz;
        self.min_coords = min_coords;
        self.max_coords = max_coords;

        if total_cells > MAX_CSR_CELLS {
            self.use_grid = false;
            self.entries.clear();
            self.entries.extend_from_slice(partner_indices);
            return;
        }

        self.use_grid = true;
        self.offsets.clear();
        self.offsets.resize(total_cells + 1, 0);
        for &idx in partner_indices {
            let cell = Self::cell_index(&positions[idx], &min_coords, inv_cell_size, nx, ny, nz);
            self.offsets[cell + 1] += 1;
        }
        for c in 1..=total_cells {
            self.offsets[c] += self.offsets[c - 1];
        }

        self.cursor.clear();
        self.cursor.extend_from_slice(&self.offsets[..total_cells]);
        self.entries.resize(partner_indices.len(), 0);
        for &idx in partner_indices {
            let cell = Self::cell_index(&positions[idx], &min_coords, inv_cell_size, nx, ny, nz);
            let dst = self.cursor[cell] as usize;
            self.entries[dst] = idx;
            self.cursor[cell] += 1;
        }
    }

    #[inline]
    fn cell_index(
        pos: &[f64; 3],
        min_coords: &[f64; 3],
        inv_cell_size: f64,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> usize {
        let ix = (((pos[0] - min_coords[0]) * inv_cell_size) as usize).min(nx - 1);
        let iy = (((pos[1] - min_coords[1]) * inv_cell_size) as usize).min(ny - 1);
        let iz = (((pos[2] - min_coords[2]) * inv_cell_size) as usize).min(nz - 1);
        (iz * ny + iy) * nx + ix
    }
}

/// Borrowed per-atom coordinates and force-field parameters for fingerprint evaluation.
pub(crate) struct AtomParams<'a> {
    pub positions: &'a [[f64; 3]],
    pub charges: &'a [f64],
    pub sigmas: &'a [f64],
    pub sqrt_eps: &'a [f64],
}

/// Accumulate interaction energy between a single residue's atoms and the partner cell list.
///
/// Fuses the 27-cell neighbor traversal directly into the LJ + reaction-field energy loop,
/// reading `positions`, `charges`, `sigmas`, and precomputed `sqrt_eps` by global atom index.
fn compute_residue_energy_direct(
    res_atoms: &[usize],
    atoms: &AtomParams<'_>,
    cell_list: &CsrCellList,
) -> (f64, f64) {
    if cell_list.entries.is_empty() {
        return (0.0, 0.0);
    }

    let positions = atoms.positions;
    let charges = atoms.charges;
    let sigmas = atoms.sigmas;
    let sqrt_eps = atoms.sqrt_eps;

    let mut total_vdw = 0.0_f64;
    let mut total_elec = 0.0_f64;

    let min_c = cell_list.min_coords;
    let max_c = cell_list.max_coords;
    let inv_cs = cell_list.inv_cell_size;
    let nx = cell_list.nx;
    let ny = cell_list.ny;
    let nz = cell_list.nz;
    let nxi = nx as isize;
    let nyi = ny as isize;
    let nzi = nz as isize;

    for &i in res_atoms {
        let pos_i = positions[i];
        // Quick AABB rejection against partner bounding box expanded by CUTOFF_DISTANCE.
        if pos_i[0] < min_c[0] - CUTOFF_DISTANCE
            || pos_i[0] > max_c[0] + CUTOFF_DISTANCE
            || pos_i[1] < min_c[1] - CUTOFF_DISTANCE
            || pos_i[1] > max_c[1] + CUTOFF_DISTANCE
            || pos_i[2] < min_c[2] - CUTOFF_DISTANCE
            || pos_i[2] > max_c[2] + CUTOFF_DISTANCE
        {
            continue;
        }

        let qi_scaled = COULOMB_Q_SCALE * charges[i];
        let sigma_i = sigmas[i];
        let sqrt_eps_i = sqrt_eps[i];

        if cell_list.use_grid {
            let offsets = &cell_list.offsets;
            let ix = (((pos_i[0] - min_c[0]) * inv_cs).floor() as isize).clamp(0, nxi - 1);
            let iy = (((pos_i[1] - min_c[1]) * inv_cs).floor() as isize).clamp(0, nyi - 1);
            let iz = (((pos_i[2] - min_c[2]) * inv_cs).floor() as isize).clamp(0, nzi - 1);

            let x0 = (ix - 1).max(0) as usize;
            let x1 = (ix + 1).min(nxi - 1) as usize;
            let y0 = (iy - 1).max(0) as usize;
            let y1 = (iy + 1).min(nyi - 1) as usize;
            let z0 = (iz - 1).max(0) as usize;
            let z1 = (iz + 1).min(nzi - 1) as usize;

            for cz in z0..=z1 {
                let z_base = cz * ny;
                for cy in y0..=y1 {
                    let yz_base = (z_base + cy) * nx;
                    let start = offsets[yz_base + x0] as usize;
                    let end = offsets[yz_base + x1 + 1] as usize;
                    for &j in &cell_list.entries[start..end] {
                        let r_sq = distance_squared(&pos_i, &positions[j]);
                        if r_sq > CUTOFF_SQUARED {
                            continue;
                        }
                        let inv_r = 1.0 / r_sq.sqrt();
                        total_elec += qi_scaled * charges[j] * (inv_r + RF_KRF * r_sq - RF_CRF);

                        let eps_ij = sqrt_eps_i * sqrt_eps[j];
                        if eps_ij > 0.0 {
                            let sigma = (sigma_i + sigmas[j]) * 0.5;
                            let ratio_sq = (sigma * sigma) / r_sq;
                            let ratio_6 = ratio_sq * ratio_sq * ratio_sq;
                            total_vdw += 4.0 * eps_ij * (ratio_6 * ratio_6 - ratio_6);
                        }
                    }
                }
            }
        } else {
            for &j in &cell_list.entries {
                let r_sq = distance_squared(&pos_i, &positions[j]);
                if r_sq > CUTOFF_SQUARED {
                    continue;
                }
                let inv_r = 1.0 / r_sq.sqrt();
                total_elec += qi_scaled * charges[j] * (inv_r + RF_KRF * r_sq - RF_CRF);

                let eps_ij = sqrt_eps_i * sqrt_eps[j];
                if eps_ij > 0.0 {
                    let sigma = (sigma_i + sigmas[j]) * 0.5;
                    let ratio_sq = (sigma * sigma) / r_sq;
                    let ratio_6 = ratio_sq * ratio_sq * ratio_sq;
                    total_vdw += 4.0 * eps_ij * (ratio_6 * ratio_6 - ratio_6);
                }
            }
        }
    }

    (total_vdw, total_elec)
}

/// Internal entry point accepting precomputed `sqrt_eps` and a reusable `CsrCellList`.
pub(crate) fn compute_fingerprints_precomputed(
    atoms: &AtomParams<'_>,
    resmap_indices: &[usize],
    resmap_offsets: &[usize],
    binder_indices: &[usize],
    cell_list: &mut CsrCellList,
) -> (Vec<f64>, Vec<f64>) {
    let n_res = resmap_offsets.len() - 1;
    cell_list.rebuild(atoms.positions, binder_indices, CUTOFF_DISTANCE);
    let cell_list: &CsrCellList = cell_list;
    let work = resmap_indices.len().saturating_mul(binder_indices.len());

    if n_res >= FINGERPRINT_RAYON_MIN_RESIDUES && work >= FINGERPRINT_RAYON_WORK_THRESHOLD {
        let results: Vec<(f64, f64)> = (0..n_res)
            .into_par_iter()
            .map(|r| {
                let res_atoms = &resmap_indices[resmap_offsets[r]..resmap_offsets[r + 1]];
                compute_residue_energy_direct(res_atoms, atoms, cell_list)
            })
            .collect();
        let mut vdw = Vec::with_capacity(n_res);
        let mut elec = Vec::with_capacity(n_res);
        for (v, e) in results {
            vdw.push(v);
            elec.push(e);
        }
        (vdw, elec)
    } else {
        let mut vdw = Vec::with_capacity(n_res);
        let mut elec = Vec::with_capacity(n_res);
        for r in 0..n_res {
            let res_atoms = &resmap_indices[resmap_offsets[r]..resmap_offsets[r + 1]];
            let (v, e) = compute_residue_energy_direct(res_atoms, atoms, cell_list);
            vdw.push(v);
            elec.push(e);
        }
        (vdw, elec)
    }
}

/// Compute per-residue `(vdw, elec)` interaction fingerprints in kcal/mol.
///
/// `positions` and `sigmas` are in Å; `epsilons` is in kcal/mol; `charges` is in
/// elementary charge units (`e`). `resmap_indices` and `resmap_offsets` describe the
/// fingerprinted residues in CSR layout; `binder_indices` are the partner atom indices.
pub fn compute_fingerprints(
    positions: &[[f64; 3]],
    charges: &[f64],
    sigmas: &[f64],
    epsilons: &[f64],
    resmap_indices: &[usize],
    resmap_offsets: &[usize],
    binder_indices: &[usize],
) -> Result<(Vec<f64>, Vec<f64>), FingerprintError> {
    let n_atoms = positions.len();
    for (parameter, len) in [
        ("charges", charges.len()),
        ("sigmas", sigmas.len()),
        ("epsilons", epsilons.len()),
    ] {
        if len != n_atoms {
            return Err(FingerprintError::LengthMismatch {
                parameter,
                expected: n_atoms,
                got: len,
            });
        }
    }

    if resmap_offsets.len() < 2 {
        return Err(FingerprintError::EmptyResidueMap);
    }

    let resmap_len = resmap_indices.len();
    for (i, pair) in resmap_offsets.windows(2).enumerate() {
        let (prev, next) = (pair[0], pair[1]);
        if prev > next {
            return Err(FingerprintError::NonMonotonicOffsets {
                index: i,
                prev,
                next,
            });
        }
        if next > resmap_len {
            return Err(FingerprintError::OffsetOutOfBounds {
                offset: next,
                resmap_len,
            });
        }
    }
    if resmap_offsets[0] > resmap_len {
        return Err(FingerprintError::OffsetOutOfBounds {
            offset: resmap_offsets[0],
            resmap_len,
        });
    }

    for &idx in resmap_indices {
        if idx >= n_atoms {
            return Err(FingerprintError::AtomIndexOutOfBounds {
                source: "resmap_indices",
                index: idx,
                n_atoms,
            });
        }
    }

    for &idx in binder_indices {
        if idx >= n_atoms {
            return Err(FingerprintError::AtomIndexOutOfBounds {
                source: "binder_indices",
                index: idx,
                n_atoms,
            });
        }
    }

    let sqrt_eps: Vec<f64> = epsilons
        .iter()
        .map(|&e| if e > 0.0 { e.sqrt() } else { 0.0 })
        .collect();

    let atoms = AtomParams {
        positions,
        charges,
        sigmas,
        sqrt_eps: &sqrt_eps,
    };
    let mut cell_list = CsrCellList::default();
    Ok(compute_fingerprints_precomputed(
        &atoms,
        resmap_indices,
        resmap_offsets,
        binder_indices,
        &mut cell_list,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reaction_field_constants() {
        const { assert!(RF_KRF > 0.0) };
        const { assert!(RF_CRF > 0.0) };
    }

    #[test]
    fn test_csr_cell_list_creation() {
        let positions = vec![[0.0, 0.0, 0.0], [5.0, 5.0, 5.0], [10.0, 10.0, 10.0]];
        let indices = [0, 1, 2];
        let cell_list = CsrCellList::build(&positions, &indices, 10.0);
        assert!(cell_list.nx > 0);
        assert!(cell_list.ny > 0);
        assert!(cell_list.nz > 0);
        assert_eq!(cell_list.entries.len(), 3);
    }

    #[test]
    fn test_compute_fingerprints_direct() {
        let positions = vec![[0.0, 0.0, 0.0], [50.0, 50.0, 50.0], [5.0, 0.0, 0.0]];
        let charges = vec![1.0, 1.0, -1.0];
        let sigmas = vec![3.0, 3.0, 3.0];
        let epsilons = vec![0.12, 0.12, 0.12];
        let resmap_indices = [0, 1];
        let resmap_offsets = [0, 1, 2];
        let binder_indices = [2];

        let (vdw, elec) = compute_fingerprints(
            &positions,
            &charges,
            &sigmas,
            &epsilons,
            &resmap_indices,
            &resmap_offsets,
            &binder_indices,
        )
        .unwrap();

        assert_eq!(vdw.len(), 2);
        assert_eq!(elec.len(), 2);
        assert!(vdw[0].abs() > 0.0);
        assert!(elec[0] < 0.0);
        assert_eq!(vdw[1], 0.0);
        assert_eq!(elec[1], 0.0);
    }

    #[test]
    fn test_empty_cell_list() {
        let positions: Vec<[f64; 3]> = vec![];
        let cell_list = CsrCellList::build(&positions, &[], 10.0);

        assert_eq!(cell_list.nx, 1);
        assert_eq!(cell_list.ny, 1);
        assert_eq!(cell_list.nz, 1);
        assert!(cell_list.entries.is_empty());
    }
}
