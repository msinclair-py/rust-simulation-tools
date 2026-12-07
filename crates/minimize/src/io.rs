//! Coordinate file I/O for minimization, and the file-level entry point
//! [`minimize_file`].
//!
//! Writes AMBER inpcrd/rst7 coordinate files with positions in Å. Reading
//! goes through `rst_core::amber::inpcrd::parse_inpcrd`, which also returns Å.

use std::borrow::Cow;
use std::path::Path;

use rst_core::amber::inpcrd::{parse_inpcrd, write_inpcrd, Inpcrd};
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::topology::Topology;

use crate::config::MinimizeConfig;
use crate::minimizer::{minimize, validate_orthorhombic_angles, MinimizeResult};

/// Topology source for [`minimize_with_options`].
pub enum TopologyInput<'a> {
    /// Pre-loaded in-memory topology.
    Topology(&'a Topology),
    /// Path to an AMBER prmtop file on disk.
    PrmtopPath(&'a Path),
}

/// Coordinate source for [`minimize_with_options`].
pub enum CoordinatesInput<'a> {
    /// In-memory atomic positions in Å.
    Positions(&'a [[f64; 3]]),
    /// Path to an AMBER inpcrd/rst7 file on disk.
    InpcrdPath(&'a Path),
}

/// Why [`minimize_file`] or [`minimize_with_options`] failed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum MinimizeFileError {
    /// Reading the topology/coordinates or writing the result failed.
    #[error("{0}")]
    Io(String),
    /// The minimization itself rejected the input.
    #[error("{0}")]
    Minimize(String),
}

/// Unified minimization entry point accepting either an in-memory [`Topology`]
/// or a prmtop path, and either borrowed coordinates (Å) or an inpcrd path.
///
/// Box dimensions default to:
/// - `box_dimensions` if explicitly provided;
/// - otherwise the inpcrd's `box_dimensions` for [`CoordinatesInput::InpcrdPath`];
/// - otherwise the topology's `box_info().dimensions` for [`CoordinatesInput::Positions`].
///
/// If `output` is given, the minimized coordinates and effective periodic box
/// (preserving near-90° `box_angles` from inpcrd inputs) are written there.
pub fn minimize_with_options(
    topology: TopologyInput<'_>,
    coordinates: CoordinatesInput<'_>,
    config: &MinimizeConfig,
    output: Option<&Path>,
    box_dimensions: Option<[f64; 3]>,
) -> Result<MinimizeResult, MinimizeFileError> {
    let owned_topology: Topology;
    let topo: &Topology = match topology {
        TopologyInput::Topology(t) => t,
        TopologyInput::PrmtopPath(p) => {
            owned_topology = parse_prmtop(p).map_err(MinimizeFileError::Io)?;
            &owned_topology
        }
    };

    let (positions, effective_box, out_box_angles) = match coordinates {
        CoordinatesInput::InpcrdPath(p) => {
            let crd = parse_inpcrd(p).map_err(MinimizeFileError::Io)?;
            match box_dimensions {
                Some(explicit) => (Cow::Owned(crd.positions), Some(explicit), None),
                None => {
                    if crd.box_dimensions.is_some() {
                        if let Some(angles) = crd.box_angles {
                            validate_orthorhombic_angles(angles)
                                .map_err(MinimizeFileError::Minimize)?;
                        }
                    }
                    (
                        Cow::Owned(crd.positions),
                        crd.box_dimensions,
                        crd.box_angles,
                    )
                }
            }
        }
        CoordinatesInput::Positions(pos) => {
            let dims = box_dimensions.or_else(|| topo.box_info().map(|b| b.dimensions));
            (Cow::Borrowed(pos), dims, None)
        }
    };

    let result =
        minimize(topo, &positions, effective_box, config).map_err(MinimizeFileError::Minimize)?;

    if let Some(path) = output {
        let out = Inpcrd {
            title: "minimized coordinates".to_string(),
            positions: result.positions.clone(),
            box_dimensions: effective_box,
            box_angles: out_box_angles,
        };
        write_inpcrd(&out, path).map_err(MinimizeFileError::Io)?;
    }

    Ok(result)
}

/// Minimize the coordinates in `inpcrd_path` (Å) against `topology` and, if
/// `output` is given, write the minimized coordinates and box there.
pub fn minimize_file(
    topology: &Topology,
    inpcrd_path: &Path,
    config: &MinimizeConfig,
    output: Option<&Path>,
) -> Result<MinimizeResult, MinimizeFileError> {
    minimize_with_options(
        TopologyInput::Topology(topology),
        CoordinatesInput::InpcrdPath(inpcrd_path),
        config,
        output,
        None,
    )
}

/// Write minimized coordinates to an inpcrd file.
///
/// Uses the `rst_core` inpcrd writer to produce a properly formatted AMBER
/// restart file.  Coordinates and box dimensions must be in Angstroms.
///
/// # Arguments
///
/// * `path` - Destination file path.
/// * `positions` - Atomic coordinates as `[x, y, z]` triples in Angstroms.
/// * `box_dims` - Optional periodic box dimensions `[x, y, z]` in Angstroms.
/// * `title` - Title line for the file header.
///
/// # Errors
///
/// Returns `Err(String)` if the file cannot be created or written.
pub fn write_minimized_coords(
    path: &Path,
    positions: &[[f64; 3]],
    box_dims: Option<[f64; 3]>,
    title: &str,
) -> Result<(), String> {
    let data = Inpcrd {
        title: title.to_string(),
        positions: positions.to_vec(),
        box_dimensions: box_dims,
        box_angles: None, // defaults to [90, 90, 90] in the writer
    };
    write_inpcrd(&data, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_and_read_roundtrip() {
        let dir = tempfile::tempdir().expect("failed to create temp dir");
        let path = dir.path().join("roundtrip.inpcrd");

        let positions = vec![[1.1234567, 2.2345678, 3.3456789], [4.0, 5.0, 6.0]];
        let box_dims = Some([50.0, 60.0, 70.0]);

        write_minimized_coords(&path, &positions, box_dims, "roundtrip test")
            .expect("write failed");

        let crd = parse_inpcrd(&path).expect("read failed");
        assert_eq!(crd.positions.len(), 2);
        assert!((crd.positions[0][0] - 1.1234567).abs() < 1e-6);
        assert!((crd.positions[1][1] - 5.0).abs() < 1e-6);
        let dims = crd.box_dimensions.expect("box dimensions missing");
        assert!((dims[0] - 50.0).abs() < 1e-6);
    }
}
