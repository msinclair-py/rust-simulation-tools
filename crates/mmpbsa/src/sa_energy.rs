//! Non-polar solvation energy via the SA (solvent-accessible surface area) term.
//!
//! ΔG_nonpolar = γ · SASA + β
//!
//! Uses the Shrake-Rupley SASA evaluator from `rst_sasa`.

use crate::subsystem::extract_single_subsystem;
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;
use rst_sasa::{SasaConfig, SasaModel};

/// Parameters for the SA non-polar solvation calculation.
#[derive(Debug, Clone)]
pub struct SaParams {
    /// Surface tension coefficient γ in kcal/(mol·Å²). Default: 0.0072.
    pub surface_tension: f64,
    /// Offset β in kcal/mol. Default: 0.0.
    pub offset: f64,
    /// Solvent probe radius in Å. Default: 1.4.
    pub probe_radius: f64,
    /// Number of sphere points for SASA calculation. Default: 480.
    pub n_sphere_points: usize,
}

impl Default for SaParams {
    fn default() -> Self {
        Self {
            surface_tension: 0.0072,
            offset: 0.0,
            probe_radius: 1.4,
            n_sphere_points: 480,
        }
    }
}

impl SaParams {
    /// SASA probe configuration for this non-polar solvation term.
    pub fn sasa_config(&self) -> SasaConfig {
        SasaConfig {
            probe_radius: self.probe_radius,
            n_sphere_points: self.n_sphere_points,
        }
    }
}

/// Result of SA energy calculation.
#[derive(Debug, Clone)]
pub struct SaEnergy {
    /// Total non-polar solvation energy in kcal/mol.
    pub total: f64,
    /// Total SASA in Å².
    pub total_sasa: f64,
    /// Per-atom SASA in Å².
    pub per_atom_sasa: Vec<f64>,
}

/// Compute the non-polar solvation energy using a prebuilt [`SasaModel`].
pub(crate) fn compute_sa_energy_with_model(
    model: &SasaModel,
    coords: &[[f64; 3]],
    params: &SaParams,
) -> SaEnergy {
    let per_atom_sasa = model.per_atom(coords);
    let total_sasa: f64 = per_atom_sasa.iter().sum();
    let total = params.surface_tension * total_sasa + params.offset;

    SaEnergy {
        total,
        total_sasa,
        per_atom_sasa,
    }
}

/// Compute the non-polar solvation energy from SASA.
///
/// # Arguments
/// * `topology` - AMBER topology (used for radii and residue mapping)
/// * `coords` - Atomic coordinates in Angstroms
/// * `params` - SA calculation parameters
pub fn compute_sa_energy(topology: &Topology, coords: &[[f64; 3]], params: &SaParams) -> SaEnergy {
    let model = SasaModel::from_radii(topology.radii(), params.sasa_config());
    compute_sa_energy_with_model(&model, coords, params)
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
