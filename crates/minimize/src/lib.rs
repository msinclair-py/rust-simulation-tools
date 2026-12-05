//! Energy minimization library (sander replacement).
//!
//! Provides steepest descent and conjugate gradient minimization
//! with full AMBER force field evaluation including PME electrostatics.

#![allow(clippy::needless_range_loop)]

pub mod config;
pub mod force;
pub mod io;
pub mod minimizer;
mod neighbor_list;
mod nonbonded;
mod pme;
mod restraints;

pub use config::MinimizeConfig;
pub use io::{minimize_file, MinimizeFileError};
pub use minimizer::{minimize, MinimizeResult};
