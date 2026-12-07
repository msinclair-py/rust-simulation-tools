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

use crate::topology::{AtomSelection, Topology};
use std::collections::{BTreeSet, HashSet};
use std::fmt;

/// Why resolving a [`SubsetSelection`] against a [`Topology`] failed.
#[derive(Debug, Clone)]
pub enum SubsetSelectionError {
    /// Atom index is out of bounds for the [`Topology`].
    AtomOutOfRange { index: usize, n_atoms: usize },
    /// Residue index lookup failed on the [`Topology`].
    Residue(String),
    /// Evaluating a VMD selection expression failed.
    Expression(SelectionError),
    /// A coordinate-dependent expression was given wrong-length coordinates.
    CoordinateMismatch {
        expected: usize,
        got: usize,
        source: SelectionError,
    },
}

impl fmt::Display for SubsetSelectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AtomOutOfRange { index, n_atoms } => write!(
                f,
                "Atom index {index} out of range (0-{})",
                n_atoms.saturating_sub(1)
            ),
            Self::Residue(msg) => f.write_str(msg),
            Self::Expression(err) => Display::fmt(err, f),
            Self::CoordinateMismatch {
                expected,
                got,
                source,
            } => write!(
                f,
                "{source} (coordinate-dependent selections require full-topology coordinates of {expected} atoms, got {got})"
            ),
        }
    }
}

impl std::error::Error for SubsetSelectionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Expression(err) => Some(err),
            Self::CoordinateMismatch { source, .. } => Some(source),
            Self::AtomOutOfRange { .. } | Self::Residue(_) => None,
        }
    }
}

use std::fmt::Display;

/// Specification of a subset of atoms or residues within a [`Topology`].
#[derive(Debug, Clone)]
pub enum SubsetSelection {
    /// 0-based atom indices in the [`Topology`].
    Atoms(Vec<usize>),
    /// 0-based residue indices in the [`Topology`].
    Residues(Vec<usize>),
    /// Pre-built [`Selection`] object.
    Selection(Box<Selection>),
    /// VMD-style selection expression (evaluated with coordinates when supplied).
    Expr(String),
}

impl From<Selection> for SubsetSelection {
    fn from(sel: Selection) -> Self {
        Self::Selection(Box::new(sel))
    }
}

impl SubsetSelection {
    /// Resolve this target against `topology` (and optional full-topology `coordinates`
    /// for spatial queries such as `within`), preserving first-seen atom order.
    pub fn resolve_atoms(
        &self,
        topology: &Topology,
        coordinates: Option<&[[f64; 3]]>,
    ) -> Result<Vec<usize>, SubsetSelectionError> {
        let n_atoms = topology.n_atoms();
        let raw: Vec<usize> = match self {
            Self::Atoms(atoms) => {
                if let Some(bad) = topology.first_atom_out_of_range(atoms) {
                    return Err(SubsetSelectionError::AtomOutOfRange {
                        index: bad,
                        n_atoms,
                    });
                }
                atoms.clone()
            }
            Self::Residues(residues) => topology
                .get_atom_indices_for_residues(residues)
                .map_err(SubsetSelectionError::Residue)?,
            Self::Selection(sel) => {
                if let Some(bad) = topology.first_atom_out_of_range(&sel.indices) {
                    return Err(SubsetSelectionError::AtomOutOfRange {
                        index: bad,
                        n_atoms,
                    });
                }
                sel.indices.clone()
            }
            Self::Expr(expr) => match coordinates {
                Some(coords) if coords.len() == n_atoms => {
                    select_with_coordinates(topology, expr, coords)
                        .map_err(SubsetSelectionError::Expression)?
                }
                Some(coords) => select(topology, expr).map_err(|source| {
                    SubsetSelectionError::CoordinateMismatch {
                        expected: n_atoms,
                        got: coords.len(),
                        source,
                    }
                })?,
                None => select(topology, expr).map_err(SubsetSelectionError::Expression)?,
            },
        };

        let mut seen = HashSet::with_capacity(raw.len());
        let mut deduped = Vec::with_capacity(raw.len());
        for idx in raw {
            if seen.insert(idx) {
                deduped.push(idx);
            }
        }
        Ok(deduped)
    }

    /// Resolve this target into canonical ascending [`Topology`] atom order
    /// (guaranteeing that atoms of each residue are contiguous for [`Topology::subset`]).
    pub fn resolve_canonical(
        &self,
        topology: &Topology,
        coordinates: Option<&[[f64; 3]]>,
    ) -> Result<Vec<usize>, SubsetSelectionError> {
        let atoms = self.resolve_atoms(topology, coordinates)?;
        let sorted: BTreeSet<usize> = atoms.into_iter().collect();
        Ok(sorted.into_iter().collect())
    }

    /// Resolve this target into a validated, contiguous residue-grouped [`AtomSelection`].
    pub fn resolve_residue_grouped(
        &self,
        topology: &Topology,
        coordinates: Option<&[[f64; 3]]>,
    ) -> Result<AtomSelection, SubsetSelectionError> {
        match self {
            Self::Residues(residues) => {
                let mut seen = HashSet::with_capacity(residues.len());
                let unique: Vec<usize> = residues
                    .iter()
                    .copied()
                    .filter(|&r| seen.insert(r))
                    .collect();
                topology
                    .build_selection(&unique)
                    .map_err(SubsetSelectionError::Residue)
            }
            Self::Atoms(_) | Self::Selection(_) | Self::Expr(_) => {
                let canonical = self.resolve_canonical(topology, coordinates)?;
                Ok(topology.group_canonical_atoms(canonical))
            }
        }
    }
}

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
    Selection::from_indices(topology, indices)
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
    Selection::from_indices_with_coordinates(topology, indices, coordinates)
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
