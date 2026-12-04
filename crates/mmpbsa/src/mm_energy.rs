//! Molecular mechanics energy evaluation for a [`Topology`] or fragment subset.

use crate::subsystem::extract_single_subsystem;
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;
use rst_mm::{MmEnergy, MmModel};

/// Evaluate vacuum molecular mechanics energy for `topology` and `coords`.
pub fn compute_mm_energy(topology: &Topology, coords: &[[f64; 3]]) -> MmEnergy {
    MmModel::new(topology).energy(topology, coords)
}

/// Evaluate molecular mechanics energy on `topology` or an optional fragment `selection`.
pub fn compute_mm_energy_subset(
    topology: &Topology,
    coords: &[[f64; 3]],
    selection: Option<&SubsetSelection>,
) -> Result<MmEnergy, String> {
    let (sub_top, sub_coords) = extract_single_subsystem(topology, coords, selection)?;
    Ok(compute_mm_energy(&sub_top, &sub_coords))
}
