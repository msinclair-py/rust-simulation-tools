//! Molecular mechanics energy evaluation for a [`Topology`] or subset selection.

use crate::subsystem::{extract_single_subsystem, CovalentCutWarning, SubsystemError};
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;
use rst_mm::{MmEnergy, MmModel};

/// Evaluate vacuum molecular mechanics energy for `topology` and `coords`.
pub fn compute_mm_energy(topology: &Topology, coords: &[[f64; 3]]) -> MmEnergy {
    MmModel::new(topology).energy(topology, coords)
}

/// Evaluate molecular mechanics energy on `topology` or an optional subset `selection`,
/// returning `(energy, warnings)`.
pub fn compute_mm_energy_subset(
    topology: &Topology,
    coords: &[[f64; 3]],
    selection: Option<&SubsetSelection>,
) -> Result<(MmEnergy, Vec<CovalentCutWarning>), SubsystemError> {
    let sub = extract_single_subsystem(topology, coords, selection)?;
    Ok((compute_mm_energy(&sub.topology, &sub.coords), sub.warnings))
}
