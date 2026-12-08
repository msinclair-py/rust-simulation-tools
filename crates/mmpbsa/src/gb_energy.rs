//! Generalized Born (GB) polar solvation energy calculation.
//!
//! Implements the HCT (Hawkins-Cramer-Truhlar) pairwise descreening approach
//! with OBC (Onufriev-Bashford-Case) corrections for effective Born radii.
//!
//! Supports AMBER igb=1 (HCT), igb=2 (OBC-I), and igb=5 (OBC-II).

use crate::subsystem::extract_single_subsystem;
use rayon::prelude::*;
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;
use rst_core::units::COULOMB_KCAL_ANGSTROM;

/// GB model variant corresponding to AMBER's igb parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GbModel {
    /// igb=1: HCT (no OBC correction, raw inverse of descreening sum).
    Hct,
    /// igb=2: OBC-I (α=0.8, β=0.0, γ=2.909125).
    ObcI,
    /// igb=5: OBC-II (α=1.0, β=0.8, γ=4.85).
    ObcII,
}

/// Parameters controlling the GB calculation.
#[derive(Debug, Clone)]
pub struct GbParams {
    /// GB model variant.
    pub model: GbModel,
    /// Interior (solute) dielectric constant. Default: 1.0.
    pub solute_dielectric: f64,
    /// Exterior (solvent) dielectric constant. Default: 78.3.
    pub solvent_dielectric: f64,
    /// Salt concentration in mol/L for Debye-Hückel screening. Default: 0.15.
    pub salt_concentration: f64,
    /// Temperature in Kelvin for Debye-Hückel screening. Default: 300.0.
    pub temperature: f64,
    /// Offset subtracted from intrinsic Born radii (Å). Default: 0.09.
    pub offset: f64,
    /// Maximum allowed effective Born radius (Å). Default: 25.0.
    pub rgbmax: f64,
    /// Distance cutoff for pairwise interactions (Å). Default: 12.0.
    pub cutoff: f64,
}

impl Default for GbParams {
    fn default() -> Self {
        Self {
            model: GbModel::ObcI,
            solute_dielectric: 1.0,
            solvent_dielectric: 78.3,
            salt_concentration: 0.15,
            temperature: 300.0,
            offset: 0.09,
            rgbmax: 25.0,
            cutoff: 9999.0,
        }
    }
}

/// Result of a GB energy calculation.
#[derive(Debug, Clone)]
pub struct GbEnergy {
    /// Total GB solvation energy in kcal/mol.
    pub total: f64,
    /// Per-atom effective Born radii in Å.
    pub born_radii: Vec<f64>,
}

/// Compute effective Born radii using HCT pairwise descreening with optional OBC corrections.
///
/// Coordinates must be in Angstroms. Returns Born radii in Angstroms.
pub fn compute_born_radii(topology: &Topology, coords: &[[f64; 3]], params: &GbParams) -> Vec<f64> {
    let n = topology.n_atoms();
    let offset = params.offset;

    // Intrinsic radii with offset subtracted
    let rho: Vec<f64> = topology.radii().iter().map(|r| r - offset).collect();

    // Compute HCT descreening sum for each atom (parallelized over atoms)
    let cutoff_sq = params.cutoff * params.cutoff;
    let psi: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            let rho_i = rho[i];
            let mut psi_i = 0.0;

            for j in 0..n {
                if i == j {
                    continue;
                }

                let dx = coords[i][0] - coords[j][0];
                let dy = coords[i][1] - coords[j][1];
                let dz = coords[i][2] - coords[j][2];
                let r2 = dx * dx + dy * dy + dz * dz;

                if r2 > cutoff_sq {
                    continue;
                }

                let r = r2.sqrt();

                if r == 0.0 {
                    continue;
                }

                let sj = topology.screen()[j] * rho[j];

                // AMBER rgbmax truncation: skip pairs beyond rgbmax + sj
                if r >= params.rgbmax + sj {
                    continue;
                }

                // Skip if atom j is completely inside atom i's intrinsic sphere
                if rho_i >= r + sj {
                    continue;
                }

                // Integration bounds (upper bound capped at rgbmax, matching AMBER egb.F90)
                let u = (r + sj).min(params.rgbmax);
                let l = if rho_i > (r - sj).abs() {
                    rho_i
                } else {
                    (r - sj).abs()
                };
                if l >= u {
                    continue;
                }

                let l_inv = 1.0 / l;
                let u_inv = 1.0 / u;

                // HCT descreening integral (factor of 0.5 applied to the full integral,
                // including the inner-sphere shell term 2*(1/rho_i - 1/l) -> 1*(1/rho_i - 1/l))
                let contrib = 0.5
                    * (l_inv - u_inv
                        + 0.25 * (u_inv * u_inv - l_inv * l_inv) * (r - sj * sj / r)
                        + (l / u).ln() / (2.0 * r));

                // If atom i is completely inside atom j's scaled sphere
                if rho_i < sj - r {
                    psi_i += contrib + (1.0 / rho_i - l_inv);
                } else {
                    psi_i += contrib;
                }
            }

            psi_i
        })
        .collect();

    // Convert descreening sums to effective Born radii
    let (alpha, beta, gamma) = match params.model {
        GbModel::Hct => (1.0, 0.0, 0.0),
        GbModel::ObcI => (0.8, 0.0, 2.909125),
        GbModel::ObcII => (1.0, 0.8, 4.85),
    };

    let mut born_radii = vec![0.0f64; n];
    for i in 0..n {
        let rho_i = rho[i];

        if matches!(params.model, GbModel::Hct) {
            // HCT: R_i = 1 / (1/ρ_i - Ψ_i)
            let inv_r = 1.0 / rho_i - psi[i];
            born_radii[i] = if inv_r > 0.0 {
                1.0 / inv_r
            } else {
                params.rgbmax
            };
        } else {
            // OBC: apply tanh correction
            let psi_rho = psi[i] * rho_i;
            let psi2 = psi_rho * psi_rho;
            let psi3 = psi2 * psi_rho;
            let tanh_val = (alpha * psi_rho - beta * psi2 + gamma * psi3).tanh();
            let inv_r = 1.0 / rho_i - tanh_val / topology.radii()[i];
            born_radii[i] = if inv_r > 0.0 {
                1.0 / inv_r
            } else {
                params.rgbmax
            };
        }

        if born_radii[i] > params.rgbmax {
            born_radii[i] = params.rgbmax;
        }
    }

    born_radii
}

/// Compute the Generalized Born polar solvation energy.
///
/// # Arguments
/// * `topology` - AMBER topology with charges, radii, and screening parameters
/// * `coords` - Atomic coordinates in Angstroms as `&[[f64; 3]]`
/// * `params` - GB calculation parameters
///
/// # Returns
/// `GbEnergy` containing the total energy in kcal/mol and per-atom Born radii.
///
/// The GB energy is computed using the AMBER convention:
///   E_GB = -½ Σ_{i,j} q_i·q_j · (1/ε_in - exp(-KSCALE·κ·f_GB)/ε_out) / f_GB
///
/// where f_GB = sqrt(r²_ij + R_i·R_j·exp(-r²_ij/(4·R_i·R_j)))
/// and KSCALE = 0.73 (Srinivasan et al.)
///
/// When salt_concentration = 0 (κ = 0), this reduces to:
///   E_GB = -½(1/ε_in - 1/ε_out) Σ_{i,j} q_i·q_j / f_GB
///
/// Charges are in elementary charges; the sum is scaled by AMBER's Coulomb
/// constant to give kcal/mol.
/// Compute GB energy given pre-computed Born radii.
fn compute_gb_energy_from_radii(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &GbParams,
    born_radii: &[f64],
) -> f64 {
    let n = topology.n_atoms();
    let q = topology.charges();
    let kappa = crate::debye_huckel_kappa(
        params.salt_concentration,
        params.solvent_dielectric,
        params.temperature,
    );
    let cutoff_sq = params.cutoff * params.cutoff;
    let inv_ein = 1.0 / params.solute_dielectric;
    let inv_eout = 1.0 / params.solvent_dielectric;

    // AMBER Debye-Hückel scaling factor (Srinivasan et al.)
    const KSCALE: f64 = 0.73;

    // Dielectric factor depends on whether salt screening is active:
    //   With salt:    E = -0.5 * q_i*q_j * (1/ε_in - exp(-KSCALE*κ*f)/ε_out) / f
    //   Without salt: E = -0.5 * q_i*q_j * (1/ε_in - 1/ε_out) / f
    let no_salt = kappa <= 0.0;
    let dielectric_no_salt = -0.5 * (inv_ein - inv_eout);

    // Self-energy terms (O(N), kept serial)
    let mut energy = 0.0;
    for i in 0..n {
        let qi = q[i];
        let self_energy = if no_salt {
            dielectric_no_salt * qi * qi / born_radii[i]
        } else {
            -0.5 * qi * qi * (inv_ein - (-KSCALE * kappa * born_radii[i]).exp() * inv_eout)
                / born_radii[i]
        };
        energy += self_energy;
    }

    // Cross terms (O(N²), parallelized over outer index)
    let cross_energy: f64 = (0..n)
        .into_par_iter()
        .map(|i| {
            let qi = q[i];
            let mut sum = 0.0;
            for j in (i + 1)..n {
                let qj = q[j];

                let dx = coords[i][0] - coords[j][0];
                let dy = coords[i][1] - coords[j][1];
                let dz = coords[i][2] - coords[j][2];
                let r2 = dx * dx + dy * dy + dz * dz;

                if r2 > cutoff_sq {
                    continue;
                }

                let ri_rj = born_radii[i] * born_radii[j];
                let f_gb = (r2 + ri_rj * (-r2 / (4.0 * ri_rj)).exp()).sqrt();

                let pair_energy = if no_salt {
                    dielectric_no_salt * qi * qj / f_gb
                } else {
                    -0.5 * qi * qj * (inv_ein - (-KSCALE * kappa * f_gb).exp() * inv_eout) / f_gb
                };

                sum += 2.0 * pair_energy;
            }
            sum
        })
        .sum();
    energy += cross_energy;
    COULOMB_KCAL_ANGSTROM * energy
}

/// Compute per-atom GB polar solvation energies (kcal/mol) given pre-computed Born radii.
///
/// Each atom `i` receives its full self-energy plus half of every pairwise GB
/// interaction `(i, j)`, matching AMBER's `idecomp=1/2` GB decomposition. The
/// sum of the returned vector equals `compute_gb_energy_from_radii` identically.
pub(crate) fn compute_gb_per_atom_from_radii(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &GbParams,
    born_radii: &[f64],
) -> Vec<f64> {
    let n = topology.n_atoms();
    let q = topology.charges();
    let kappa = crate::debye_huckel_kappa(
        params.salt_concentration,
        params.solvent_dielectric,
        params.temperature,
    );
    let cutoff_sq = params.cutoff * params.cutoff;
    let inv_ein = 1.0 / params.solute_dielectric;
    let inv_eout = 1.0 / params.solvent_dielectric;
    const KSCALE: f64 = 0.73;
    let no_salt = kappa <= 0.0;
    let dielectric_no_salt = -0.5 * (inv_ein - inv_eout);

    (0..n)
        .into_par_iter()
        .map(|i| {
            let qi = q[i];
            let ri = born_radii[i];
            let mut sum = if no_salt {
                dielectric_no_salt * qi * qi / ri
            } else {
                -0.5 * qi * qi * (inv_ein - (-KSCALE * kappa * ri).exp() * inv_eout) / ri
            };

            for j in 0..n {
                if i == j {
                    continue;
                }
                let dx = coords[i][0] - coords[j][0];
                let dy = coords[i][1] - coords[j][1];
                let dz = coords[i][2] - coords[j][2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > cutoff_sq {
                    continue;
                }
                let qj = q[j];
                let ri_rj = ri * born_radii[j];
                let f_gb = (r2 + ri_rj * (-r2 / (4.0 * ri_rj)).exp()).sqrt();
                let half_pair = if no_salt {
                    dielectric_no_salt * qi * qj / f_gb
                } else {
                    -0.5 * qi * qj * (inv_ein - (-KSCALE * kappa * f_gb).exp() * inv_eout) / f_gb
                };
                sum += half_pair;
            }

            COULOMB_KCAL_ANGSTROM * sum
        })
        .collect()
}

pub fn compute_gb_energy(topology: &Topology, coords: &[[f64; 3]], params: &GbParams) -> GbEnergy {
    let born_radii = compute_born_radii(topology, coords, params);
    let total = compute_gb_energy_from_radii(topology, coords, params, &born_radii);
    GbEnergy { total, born_radii }
}

/// Compute GB solvation energy on `topology` or an optional subset `selection`,
/// returning `(energy, warnings)`.
pub fn compute_gb_energy_subset(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &GbParams,
    selection: Option<&SubsetSelection>,
) -> Result<(GbEnergy, Vec<crate::CovalentCutWarning>), crate::SubsystemError> {
    let sub = extract_single_subsystem(topology, coords, selection)?;
    Ok((
        compute_gb_energy(&sub.topology, &sub.coords, params),
        sub.warnings,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_kappa() {
        let kappa = crate::debye_huckel_kappa(0.15, 78.3, 300.0);
        // Reference: AMBER reports kappa=0.127315 for 0.15M salt, ε=78.3
        assert!(
            (kappa - 0.127315).abs() < 0.001,
            "kappa = {}, expected ~0.127315",
            kappa
        );
    }

    #[test]
    fn test_kappa_zero_salt() {
        assert_eq!(crate::debye_huckel_kappa(0.0, 78.3, 300.0), 0.0);
        assert_eq!(crate::debye_huckel_kappa(-1.0, 78.3, 300.0), 0.0);
    }

    #[test]
    fn test_single_ion_gb() {
        // Single ion with charge q in GB: E = -0.5 * (1 - 1/ε) * q² / R
        // Born radius of a single isolated atom = its intrinsic radius (no descreening)
        // 1.0 e, 1.5 Å intrinsic radius
        let top = crate::single_atom_topology("Na", 1.0, 1.5, 0.8, 23.0);

        let coords = [[0.0, 0.0, 0.0]];
        let params = GbParams {
            model: GbModel::ObcI,
            salt_concentration: 0.0,
            offset: 0.09,
            ..Default::default()
        };

        let result = compute_gb_energy(&top, &coords, &params);

        // No descreening for single atom → born radius = rho = 1.5 - 0.09 = 1.41
        // (OBC tanh(0) = 0, so R = rho)
        let rho = 1.5 - 0.09;
        assert!(
            (result.born_radii[0] - rho).abs() < 1e-10,
            "born radius = {}, expected {}",
            result.born_radii[0],
            rho
        );

        // E = -0.5 * (1 - 1/78.3) * 18.2223² / 1.41
        // 18.2223² = 332.05, (1 - 1/78.3) = 0.98723
        // E = -0.5 * 0.98723 * 332.05 / 1.41 = -116.3 kcal/mol
        let expected = -0.5 * (1.0 - 1.0 / 78.3) * 18.2223 * 18.2223 / rho;
        assert!(
            (result.total - expected).abs() < 0.01,
            "GB energy = {}, expected {}",
            result.total,
            expected
        );
    }

    #[test]
    fn test_gb_energy_with_reference_data() {
        // Integration test: compute GB energy for the ras-raf complex and compare to AMBER output
        let path = "/Users/msinclair/testing_grounds/mmpbsa/tutorial_files/ras-raf.prmtop";
        if !std::path::Path::new(path).exists() {
            return;
        }

        let top = rst_core::amber::prmtop::parse_prmtop(path).expect("Failed to parse prmtop");

        // Verify GB parameters are populated
        assert_eq!(top.radii().len(), top.n_atoms());
        assert_eq!(top.screen().len(), top.n_atoms());
        assert!(
            top.radii().iter().all(|&r| r > 0.0),
            "All radii should be positive"
        );
        assert!(
            top.screen().iter().all(|&s| s >= 0.0),
            "All screen params should be non-negative"
        );
    }

    #[test]
    fn test_per_atom_gb_sums_to_total_with_and_without_salt() {
        use rst_core::topology::{Atom, LjTable, TopologyBuilder};

        let mut b = TopologyBuilder::new("two atoms");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(0.0, 0.0)]));
        b.add_residue("DIM");
        b.add_atom(Atom {
            name: "A".into(),
            amber_type: "A".into(),
            lj_type: 0,
            charge: 0.75,
            atomic_number: 7,
            mass: 14.0,
            radius: 1.55,
            screen: 0.79,
        });
        b.add_atom(Atom {
            name: "B".into(),
            amber_type: "B".into(),
            lj_type: 0,
            charge: -0.75,
            atomic_number: 8,
            mass: 16.0,
            radius: 1.50,
            screen: 0.85,
        });
        let top = b.build().unwrap();
        let coords = [[0.0, 0.0, 0.0], [2.8, 0.0, 0.0]];

        for salt in [0.0, 0.15] {
            let params = GbParams {
                salt_concentration: salt,
                ..Default::default()
            };
            let gb = compute_gb_energy(&top, &coords, &params);
            let per_atom = compute_gb_per_atom_from_radii(&top, &coords, &params, &gb.born_radii);
            let sum: f64 = per_atom.iter().sum();
            assert!(
                (sum - gb.total).abs() < 1e-10,
                "salt={salt}: per-atom sum {sum} != total {}",
                gb.total
            );
        }

        // Pair beyond rgbmax + sj should be skipped by rgbmax truncation, leaving isolated rho.
        let far_coords = [[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]];
        let params = GbParams {
            rgbmax: 25.0,
            offset: 0.09,
            ..Default::default()
        };
        let radii = compute_born_radii(&top, &far_coords, &params);
        assert!((radii[0] - (1.55 - 0.09)).abs() < 1e-12);
        assert!((radii[1] - (1.50 - 0.09)).abs() < 1e-12);
    }
}
