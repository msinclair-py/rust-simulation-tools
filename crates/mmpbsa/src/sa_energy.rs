//! Non-polar solvation energy via linear SASA (`inp=1`) or cavity + WCA
//! attractive dispersion (`inp=2`).
//!
//! - `LinearSasa` (`inp=1`): `ΔG_nonpolar = γ · SASA + β`
//! - `CavityDispersion` (`inp=2`): `ΔG_nonpolar = (γ · SASA + β) + ΔG_disp`
//!
//! Uses the Shrake-Rupley SASA evaluator from `rst_sasa` and numerical WCA
//! attractive dispersion integration over the solvent-excluded volume.

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::subsystem::extract_single_subsystem;
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;
use rst_sasa::{SasaConfig, SasaModel};

/// Bulk water number density (Å⁻³) used by AMBER `inp=2` (Tan et al. 2007).
const WATER_NUMBER_DENSITY: f64 = 0.033428;
/// TIP3P water oxygen LJ σ (Å) (`2 * 1.7683 / 2^(1/6)`).
const WATER_SIGMA: f64 = 3.15061;
/// TIP3P water oxygen LJ ε (kcal/mol).
const WATER_EPSILON: f64 = 0.1520;
/// AMBER `pbsa` `inp=2` dispersion probe radius `sprob` (Å).
const DISPERSION_PROBE_RADIUS: f64 = 0.557;
/// Grid spacing (Å) for numerical WCA integration over the solvent-excluded volume.
const DISPERSION_GRID_SPACING: f64 = 0.5;
/// Spatial cutoff (Å) for numerical WCA integration over solvent-excluded voxels.
/// Beyond 12 Å, `(σ/r)^6 < 1e-3`, so distant solute voxels contribute < 0.5% to
/// total dispersion while cutting complexity from O(N · V) to O(N).
const DISPERSION_CUTOFF: f64 = 12.0;
/// `2^(1/6)` factor converting LJ σ to r_min.
const TWO_POW_ONE_SIXTH: f64 = 1.122_462_048_309_373;

/// Non-polar solvation model selection (matching AMBER `inp=1` vs `inp=2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NonpolarModel {
    /// Linear SASA model (`inp=1`): `ΔG_np = γ · SASA + β`.
    #[default]
    LinearSasa,
    /// Cavity SASA + numerical WCA attractive dispersion (`inp=2`):
    /// `ΔG_np = (γ · SASA + β) + ΔG_disp`.
    CavityDispersion,
}

/// Parameters for the SA non-polar solvation calculation.
#[derive(Debug, Clone)]
pub struct SaParams {
    /// Surface tension coefficient γ in kcal/(mol·Å²). Default: 0.0072 (`inp=1`).
    pub surface_tension: f64,
    /// Offset β in kcal/mol. Default: 0.0 (`inp=1`).
    pub offset: f64,
    /// Solvent probe radius in Å. Default: 1.4.
    pub probe_radius: f64,
    /// Number of sphere points for SASA calculation. Default: 480.
    pub n_sphere_points: usize,
    /// Non-polar solvation model (`LinearSasa` / `inp=1` default, or `CavityDispersion` / `inp=2`).
    pub nonpolar_model: NonpolarModel,
}

impl Default for SaParams {
    fn default() -> Self {
        Self {
            surface_tension: 0.0072,
            offset: 0.0,
            probe_radius: 1.4,
            n_sphere_points: 480,
            nonpolar_model: NonpolarModel::LinearSasa,
        }
    }
}

impl SaParams {
    /// Construct [`SaParams`] configured for AMBER `inp=2` (`CavityDispersion`)
    /// with default AMBER cavity parameters (`γ = 0.0378 kcal/(mol·Å²)`,
    /// `β = -0.5692 kcal/mol`, `probe_radius = 1.4 Å`).
    pub fn cavity_dispersion() -> Self {
        Self {
            surface_tension: 0.0378,
            offset: -0.5692,
            probe_radius: 1.4,
            n_sphere_points: 480,
            nonpolar_model: NonpolarModel::CavityDispersion,
        }
    }

    /// Construct [`SaParams`] with AMBER defaults for the given [`NonpolarModel`].
    pub fn from_model(model: NonpolarModel) -> Self {
        match model {
            NonpolarModel::LinearSasa => Self::default(),
            NonpolarModel::CavityDispersion => Self::cavity_dispersion(),
        }
    }

    /// SASA probe configuration for this non-polar solvation term.
    pub fn sasa_config(&self) -> SasaConfig {
        SasaConfig {
            probe_radius: self.probe_radius,
            n_sphere_points: self.n_sphere_points,
        }
    }
}

/// Result of SA non-polar solvation energy calculation.
#[derive(Debug, Clone)]
pub struct SaEnergy {
    /// Total non-polar solvation energy (`cavity + dispersion`) in kcal/mol.
    pub total: f64,
    /// Total SASA in Å².
    pub total_sasa: f64,
    /// Per-atom SASA in Å².
    pub per_atom_sasa: Vec<f64>,
    /// Cavity energy (`γ · SASA + β`) in kcal/mol.
    pub cavity: f64,
    /// WCA attractive dispersion energy in kcal/mol (`0.0` for `LinearSasa`).
    pub dispersion: f64,
    /// Per-atom WCA dispersion energy in kcal/mol (empty for `LinearSasa`).
    pub per_atom_dispersion: Vec<f64>,
}

/// Compute per-atom WCA attractive dispersion energies (kcal/mol) by
/// subtracting the numerical solvent-excluded-volume integral from the exact
/// full-space analytical WCA integral.
fn compute_wca_dispersion_per_atom(topology: &Topology, coords: &[[f64; 3]]) -> Vec<f64> {
    let n = coords.len();
    if n == 0 {
        return Vec::new();
    }

    let radii = topology.radii();
    let h = DISPERSION_GRID_SPACING;
    let dv = h * h * h;

    let mut min_pt = [f64::INFINITY; 3];
    let mut max_pt = [f64::NEG_INFINITY; 3];
    let mut max_r_eff = 0.0f64;
    for (c, &r) in coords.iter().zip(radii.iter()) {
        let r_eff = (r + DISPERSION_PROBE_RADIUS).max(0.0);
        max_r_eff = max_r_eff.max(r_eff);
        for d in 0..3 {
            min_pt[d] = min_pt[d].min(c[d]);
            max_pt[d] = max_pt[d].max(c[d]);
        }
    }

    let pad = max_r_eff + h;
    let origin = [min_pt[0] - pad, min_pt[1] - pad, min_pt[2] - pad];
    let dims = [
        ((max_pt[0] + pad - origin[0]) / h).ceil() as usize + 1,
        ((max_pt[1] + pad - origin[1]) / h).ceil() as usize + 1,
        ((max_pt[2] + pad - origin[2]) / h).ceil() as usize + 1,
    ];

    let [nx, ny, nz] = dims;
    let mut inside = vec![false; nx * ny * nz];

    // Rasterize the union of solvent-excluded spheres B(r_j, r_j + sprob).
    for (c, &r) in coords.iter().zip(radii.iter()) {
        let r_eff = r + DISPERSION_PROBE_RADIUS;
        if r_eff <= 0.0 {
            continue;
        }
        let r_eff_sq = r_eff * r_eff;
        let ix0 = (((c[0] - r_eff - origin[0]) / h).floor().max(0.0) as usize).min(nx - 1);
        let ix1 = (((c[0] + r_eff - origin[0]) / h).ceil().max(0.0) as usize).min(nx - 1);
        let iy0 = (((c[1] - r_eff - origin[1]) / h).floor().max(0.0) as usize).min(ny - 1);
        let iy1 = (((c[1] + r_eff - origin[1]) / h).ceil().max(0.0) as usize).min(ny - 1);
        let iz0 = (((c[2] - r_eff - origin[2]) / h).floor().max(0.0) as usize).min(nz - 1);
        let iz1 = (((c[2] + r_eff - origin[2]) / h).ceil().max(0.0) as usize).min(nz - 1);

        for iz in iz0..=iz1 {
            let dz = origin[2] + iz as f64 * h - c[2];
            let dz2 = dz * dz;
            if dz2 > r_eff_sq {
                continue;
            }
            for iy in iy0..=iy1 {
                let dy = origin[1] + iy as f64 * h - c[1];
                let dyz2 = dz2 + dy * dy;
                if dyz2 > r_eff_sq {
                    continue;
                }
                let row_offset = nx * (iy + ny * iz);
                for ix in ix0..=ix1 {
                    let dx = origin[0] + ix as f64 * h - c[0];
                    if dyz2 + dx * dx <= r_eff_sq {
                        inside[row_offset + ix] = true;
                    }
                }
            }
        }
    }

    // Build a CSR index mapping each (iz, iy) grid row to its sorted x-coordinates
    // of solvent-excluded voxels. This lets each atom visit only voxels within
    // DISPERSION_CUTOFF in O(1) per atom instead of scanning the entire protein.
    let n_rows = ny * nz;
    let mut row_starts: Vec<usize> = Vec::with_capacity(n_rows + 1);
    let mut sev_x: Vec<f64> = Vec::new();
    for iz in 0..nz {
        for iy in 0..ny {
            row_starts.push(sev_x.len());
            let row_offset = nx * (iy + ny * iz);
            for ix in 0..nx {
                if inside[row_offset + ix] {
                    sev_x.push(origin[0] + ix as f64 * h);
                }
            }
        }
    }
    row_starts.push(sev_x.len());

    let r_cut = DISPERSION_CUTOFF;
    let r_cut_sq = r_cut * r_cut;
    let inv_h = 1.0 / h;

    let eval_atom = |i: usize| -> f64 {
        let (sigma_i, eps_i) = topology.lj_sigma_epsilon(i);
        if eps_i <= 0.0 || sigma_i <= 0.0 {
            return 0.0;
        }
        let sigma_iw = 0.5 * (sigma_i + WATER_SIGMA);
        let eps_iw = (eps_i * WATER_EPSILON).sqrt();
        let rmin_iw = sigma_iw * TWO_POW_ONE_SIXTH;
        let rmin_iw_sq = rmin_iw * rmin_iw;
        let sigma6 = sigma_iw.powi(6);

        let i_full = -(32.0 * PI / 9.0) * eps_iw * rmin_iw.powi(3);
        let [cx, cy, cz] = coords[i];

        let iz0 = (((cz - r_cut - origin[2]) * inv_h).floor().max(0.0) as usize).min(nz);
        let iz1 = ((((cz + r_cut - origin[2]) * inv_h).ceil().max(0.0) as usize) + 1).min(nz);

        let mut i_sev = 0.0;
        for iz in iz0..iz1 {
            let dz = origin[2] + iz as f64 * h - cz;
            let dz2 = dz * dz;
            let rem_yz = r_cut_sq - dz2;
            if rem_yz < 0.0 {
                continue;
            }
            let dy_max = rem_yz.sqrt();
            let iy0 = (((cy - dy_max - origin[1]) * inv_h).floor().max(0.0) as usize).min(ny);
            let iy1 = ((((cy + dy_max - origin[1]) * inv_h).ceil().max(0.0) as usize) + 1).min(ny);
            let z_row_base = iz * ny;

            for iy in iy0..iy1 {
                let row_idx = z_row_base + iy;
                let start = row_starts[row_idx];
                let end = row_starts[row_idx + 1];
                if start == end {
                    continue;
                }
                let dy = origin[1] + iy as f64 * h - cy;
                let dyz2 = dz2 + dy * dy;
                let rem_x = r_cut_sq - dyz2;
                if rem_x < 0.0 {
                    continue;
                }
                let dx_max = rem_x.sqrt();
                let x_lo = cx - dx_max;
                let x_hi = cx + dx_max;
                let row = &sev_x[start..end];
                if row[row.len() - 1] < x_lo || row[0] > x_hi {
                    continue;
                }
                for &x in row {
                    if x < x_lo {
                        continue;
                    }
                    if x > x_hi {
                        break;
                    }
                    let dx = x - cx;
                    let r2 = dyz2 + dx * dx;
                    let u = if r2 <= rmin_iw_sq {
                        -eps_iw
                    } else {
                        let inv_r6 = 1.0 / (r2 * r2 * r2);
                        let sr6 = sigma6 * inv_r6;
                        4.0 * eps_iw * (sr6 * sr6 - sr6)
                    };
                    i_sev += u;
                }
            }
        }
        WATER_NUMBER_DENSITY * (i_full - i_sev * dv)
    };

    if n >= 32 {
        (0..n).into_par_iter().map(eval_atom).collect()
    } else {
        (0..n).map(eval_atom).collect()
    }
}

/// Compute the non-polar solvation energy using a prebuilt [`SasaModel`].
pub(crate) fn compute_sa_energy_with_model(
    topology: &Topology,
    model: &SasaModel,
    coords: &[[f64; 3]],
    params: &SaParams,
) -> SaEnergy {
    let per_atom_sasa = model.per_atom(coords);
    let total_sasa: f64 = per_atom_sasa.iter().sum();
    let cavity = params.surface_tension * total_sasa + params.offset;

    let (dispersion, per_atom_dispersion) = match params.nonpolar_model {
        NonpolarModel::LinearSasa => (0.0, Vec::new()),
        NonpolarModel::CavityDispersion => {
            let per_atom = compute_wca_dispersion_per_atom(topology, coords);
            let sum: f64 = per_atom.iter().sum();
            (sum, per_atom)
        }
    };

    SaEnergy {
        total: cavity + dispersion,
        total_sasa,
        per_atom_sasa,
        cavity,
        dispersion,
        per_atom_dispersion,
    }
}

/// Compute the non-polar solvation energy from SASA (and optional WCA dispersion).
///
/// # Arguments
/// * `topology` - AMBER topology (used for radii, LJ parameters, and residue mapping)
/// * `coords` - Atomic coordinates in Angstroms
/// * `params` - SA calculation parameters
pub fn compute_sa_energy(topology: &Topology, coords: &[[f64; 3]], params: &SaParams) -> SaEnergy {
    let model = SasaModel::from_radii(topology.radii(), params.sasa_config());
    compute_sa_energy_with_model(topology, &model, coords, params)
}

/// Compute SA non-polar solvation energy on `topology` or an optional subset `selection`,
/// returning `(energy, warnings)`.
pub fn compute_sa_energy_subset(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &SaParams,
    selection: Option<&SubsetSelection>,
) -> Result<(SaEnergy, Vec<crate::CovalentCutWarning>), crate::SubsystemError> {
    let sub = extract_single_subsystem(topology, coords, selection)?;
    Ok((
        compute_sa_energy(&sub.topology, &sub.coords, params),
        sub.warnings,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_single_atom_sa() {
        // Single atom: SASA = 4π(r + probe)²
        let top = crate::single_atom_topology("C", 0.0, 1.7, 0.72, 12.0);

        let coords = [[0.0, 0.0, 0.0]];
        let params = SaParams::default();
        let result = compute_sa_energy(&top, &coords, &params);

        let expected_sasa = 4.0 * std::f64::consts::PI * (1.7 + 1.4_f64).powi(2);
        assert!(
            (result.total_sasa - expected_sasa).abs() / expected_sasa < 0.02,
            "SASA = {}, expected ~{}",
            result.total_sasa,
            expected_sasa
        );

        let expected_energy = 0.0072 * expected_sasa;
        assert!(
            (result.total - expected_energy).abs() < 0.1,
            "SA energy = {}, expected ~{}",
            result.total,
            expected_energy
        );
    }

    #[test]
    fn test_sa_with_reference_topology() {
        let path = "/Users/msinclair/testing_grounds/mmpbsa/tutorial_files/ras-raf.prmtop";
        if !std::path::Path::new(path).exists() {
            return;
        }

        let top = rst_core::amber::prmtop::parse_prmtop(path).expect("Failed to parse prmtop");
        assert_eq!(top.radii().len(), top.n_atoms());
    }
}
