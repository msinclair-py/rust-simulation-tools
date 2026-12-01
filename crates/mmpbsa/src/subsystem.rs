//! Coordinate extraction for receptor/ligand subsystems.
//!
//! The matching topologies come from [`rst_core::topology::Topology::subset`].

/// Extract coordinates for a subset of atoms.
pub fn extract_coords(coords: &[[f64; 3]], atom_indices: &[usize]) -> Vec<[f64; 3]> {
    atom_indices.iter().map(|&i| coords[i]).collect()
}

/// Extract coordinates into an existing buffer, avoiding allocation.
/// Buffer is resized if necessary but retains capacity between calls.
pub fn extract_coords_into(coords: &[[f64; 3]], atom_indices: &[usize], buf: &mut Vec<[f64; 3]>) {
    buf.clear();
    buf.extend(atom_indices.iter().map(|&i| coords[i]));
}
