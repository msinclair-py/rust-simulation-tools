//! MM-PBSA calculation engine.
//!
//! Provides Generalized Born (GB) and Poisson-Boltzmann (PB) solvation
//! calculations with per-residue decomposition.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::len_without_is_empty)]
#![allow(clippy::doc_lazy_continuation)]

pub mod alanine_scan;
pub mod binding;
pub mod decomposition;
pub mod entropy;
pub mod gb_energy;
pub mod mm_energy;
pub mod pb_energy;
pub(crate) mod pb_grid;
pub(crate) mod pb_solver;
pub mod sa_energy;
pub(crate) mod subsystem;

pub use binding::{BindingModel, BindingSpec, TrajectoryOptions};
pub use subsystem::{CovalentCutWarning, SubsystemError};

/// Top-level error type for MM-PBSA / MM-GBSA calculations.
#[derive(Debug, Clone, thiserror::Error)]
pub enum MmpbsaError {
    #[error(transparent)]
    Subsystem(#[from] SubsystemError),
    #[error("{0}")]
    TrajectoryIo(String),
    #[error("No frames found in trajectory")]
    EmptyTrajectory,
    #[error("Cannot mutate residue {residue_index} ({residue_label}) to alanine: {reason}")]
    UnsupportedAlanineMutation {
        residue_index: usize,
        residue_label: String,
        reason: String,
    },
    #[error("Invalid alanine scanning target: {0}")]
    InvalidAlanineTarget(String),
}

/// Compute the Debye-Hückel screening parameter κ in Å⁻¹.
///
/// Uses κ = sqrt(8π · l_B · N_A · c · 10⁻²⁷) where the Bjerrum length is
/// `l_B = COULOMB_KCAL_ANGSTROM / (ε_r · k_B · T)` in Å.
pub(crate) fn debye_huckel_kappa(salt_conc: f64, solvent_dielectric: f64, temperature: f64) -> f64 {
    if salt_conc <= 0.0 {
        return 0.0;
    }
    const KB_KCAL_MOL_K: f64 = 0.00198688;
    const NA_ANGSTROM3_PER_L: f64 = 6.022e-4; // N_A * 1e-27
    let factor =
        8.0 * std::f64::consts::PI * rst_core::units::COULOMB_KCAL_ANGSTROM * NA_ANGSTROM3_PER_L;
    (factor * salt_conc / (solvent_dielectric * KB_KCAL_MOL_K * temperature)).sqrt()
}

/// A one-atom, one-residue topology without LJ, for solvation tests.
#[cfg(test)]
pub(crate) fn single_atom_topology(
    name: &str,
    charge: f64,
    radius: f64,
    screen: f64,
    mass: f64,
) -> rst_core::topology::Topology {
    use rst_core::topology::{Atom, LjTable, TopologyBuilder};
    let mut b = TopologyBuilder::new("single atom");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(0.0, 0.0)]));
    b.add_residue(name);
    b.add_atom(Atom {
        name: name.into(),
        amber_type: name.into(),
        lj_type: 0,
        charge,
        atomic_number: 0,
        mass,
        radius,
        screen,
    });
    b.build().unwrap()
}
