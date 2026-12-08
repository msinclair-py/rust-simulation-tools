//! Force field data structures and parsers.
//!
//! This module provides the core data structures for representing molecular mechanics
//! force field parameters (bonds, angles, dihedrals, Lennard-Jones, etc.) along with
//! parsers for AMBER-format parameter files.
//!
//! # Sub-modules
//!
//! - [`atom_types`] - Atom type definitions and element lookup utilities
//! - [`parameters`] - Force field parameter structures (`ParameterSet`, `BondParam`, etc.)
//! - [`parm_dat`] - Parser for AMBER parm .dat files (parm19.dat, gaff2.dat)
//! - [`frcmod`] - Parser for AMBER frcmod files
//! - [`residue_lib`] - Parser for AMBER .lib/.off residue template files
//! - [`data`] - Embedded force field data files

pub mod atom_types;
pub mod data;
mod fields;
pub mod frcmod;
pub mod parameters;
pub mod parm_dat;
pub mod residue_lib;

// Re-export key types for convenience
pub use atom_types::{element_from_type, element_from_type_or_name};
pub use parameters::{
    AngleParam, AtomType, BondParam, CmapGrid, DihedralParam, DihedralTerm, ImproperParam, LjParam,
    NbEquiv, ParameterSet,
};
pub use residue_lib::{ResidueLibrary, ResidueTemplate};
