//! Atom selection language for VMD/MDAnalysis-style queries.
//!
//! # Examples
//!
//! ```ignore
//! use rst_core::selection::{select, select_full};
//!
//! // Index-based selection (backward compatible)
//! let indices = select(&topology, "name CA and resid 1-50")?;
//! let near = select_with_coordinates(&topology, "within 5.0 of resname LIG", &coords)?;
//!
//! // Object-oriented selection with property access
//! let sel = select_full(&topology, "protein and name CA")?;
//! println!("Selected {} atoms from {} residues", sel.n_atoms, sel.n_residues);
//! println!("Total mass: {:.2}", sel.total_mass());
//! ```

pub mod ast;
pub mod error;
pub mod eval;
pub mod keywords;
pub mod parser;
pub mod selection;
pub mod token;

pub use error::SelectionError;
pub use eval::SelectionContext;
pub use selection::Selection;

use crate::topology::Topology;

/// Select atoms using a VMD-style selection expression (topology only).
/// Returns a vector of atom indices.
pub fn select(topology: &Topology, expression: &str) -> Result<Vec<usize>, SelectionError> {
    let ctx = SelectionContext::new(topology);
    ctx.eval_str(expression)
}

/// Select atoms using a VMD-style selection expression with coordinates
/// (required for `within` selections). Returns a vector of atom indices.
pub fn select_with_coordinates(
    topology: &Topology,
    expression: &str,
    coordinates: &[[f64; 3]],
) -> Result<Vec<usize>, SelectionError> {
    let ctx = SelectionContext::with_coordinates(topology, coordinates);
    ctx.eval_str(expression)
}

/// Select atoms and return a Selection object with direct property access.
///
/// This is the object-oriented alternative to `select()` that provides
/// direct access to atom properties like names, masses, and charges.
///
/// # Arguments
/// * `topology` - The Topology to select from
/// * `expression` - VMD-style selection expression
///
/// # Returns
/// A `Selection` containing the selected atoms with their properties
pub fn select_full(topology: &Topology, expression: &str) -> Result<Selection, SelectionError> {
    let indices = select(topology, expression)?;
    Ok(Selection::from_indices(topology, indices))
}

/// Select atoms with coordinates and return a Selection object.
///
/// This is the object-oriented alternative to `select_with_coordinates()`
/// required for `within` selections. The resulting Selection will include
/// the positions of selected atoms.
///
/// # Arguments
/// * `topology` - The Topology to select from
/// * `expression` - VMD-style selection expression
/// * `coordinates` - Atom coordinates for spatial queries (also stored in Selection)
///
/// # Returns
/// A `Selection` containing the selected atoms with their properties and positions
pub fn select_full_with_coordinates(
    topology: &Topology,
    expression: &str,
    coordinates: &[[f64; 3]],
) -> Result<Selection, SelectionError> {
    let indices = select_with_coordinates(topology, expression, coordinates)?;
    Ok(Selection::from_indices_with_coordinates(
        topology,
        indices,
        coordinates,
    ))
}

/// Mini topology for selection tests: 6 atoms, 2 residues (ALA with 3
/// atoms, WAT with 3 atoms).
#[cfg(test)]
pub(crate) fn test_topology() -> crate::topology::Topology {
    use crate::topology::{Atom, LjTable, TopologyBuilder};
    let mut b = TopologyBuilder::new("selection test");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.9, 0.12), (1.5, 0.07)]));
    let atoms = [
        ("N", 0, 0.1, 14.0, 1.5),
        ("CA", 1, -0.2, 12.0, 1.7),
        ("C", 0, 0.3, 12.0, 1.7),
        ("O", 1, -0.4, 16.0, 1.5),
        ("H1", 0, 0.5, 1.008, 1.2),
        ("H2", 0, 0.5, 1.008, 1.2),
    ];
    for (i, (name, lj_type, charge, mass, radius)) in atoms.into_iter().enumerate() {
        if i == 0 {
            b.add_residue("ALA");
        } else if i == 3 {
            b.add_residue("WAT");
        }
        b.add_atom(Atom {
            name: name.into(),
            amber_type: String::new(),
            lj_type,
            charge,
            atomic_number: 0,
            mass,
            radius,
            screen: 0.0,
        });
    }
    b.build().unwrap()
}
