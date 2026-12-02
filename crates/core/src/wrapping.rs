//! Periodic boundary unwrapping for trajectory continuity.

use std::path::Path;

use crate::trajectory::dcd::{DcdReader, FrameRange};

/// Why [`unwrap_dcd`] failed.
#[derive(Debug, Clone, PartialEq)]
pub enum UnwrapDcdError {
    /// The file could not be opened or a frame could not be read.
    Io(String),
    /// The request or the trajectory cannot be unwrapped (bad range, no unit cell).
    Invalid(String),
}

impl std::fmt::Display for UnwrapDcdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(m) | Self::Invalid(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for UnwrapDcdError {}

/// An unwrapped trajectory: positions and per-frame box edge lengths, in Å.
#[derive(Debug, Clone, PartialEq)]
pub struct UnwrappedTrajectory {
    pub positions: Vec<Vec<[f64; 3]>>,
    pub box_lengths: Vec<[f64; 3]>,
}

/// Read `range` of a DCD file and unwrap it with [`unwrap_system`].
///
/// Every selected frame must carry a unit cell.
pub fn unwrap_dcd(
    path: impl AsRef<Path>,
    range: FrameRange,
) -> Result<UnwrappedTrajectory, UnwrapDcdError> {
    let mut reader = DcdReader::open(path)
        .map_err(|e| UnwrapDcdError::Io(format!("Failed to open DCD: {}", e)))?;
    if !reader.header().has_unit_cell {
        return Err(UnwrapDcdError::Invalid(
            "DCD file does not contain unit cell information required for unwrapping".into(),
        ));
    }

    let mut trajectory = Vec::new();
    let mut box_lengths = Vec::new();
    for frame in reader.frames(range).map_err(UnwrapDcdError::Invalid)? {
        let frame = frame.map_err(UnwrapDcdError::Io)?;
        let lengths = frame.box_lengths().ok_or_else(|| {
            UnwrapDcdError::Invalid(format!(
                "Frame {} missing unit cell information",
                frame.index
            ))
        })?;
        trajectory.push(frame.positions);
        box_lengths.push(lengths);
    }

    let positions = unwrap_system(&trajectory, &box_lengths)
        .map_err(|e| UnwrapDcdError::Invalid(format!("Unwrapping failed: {}", e)))?;
    Ok(UnwrappedTrajectory {
        positions,
        box_lengths,
    })
}

/// Unwrap a trajectory to remove periodic boundary artifacts.
///
/// # Arguments
/// * `trajectory` - Frames of [n_atoms] positions
/// * `box_dimensions` - Box [x, y, z] per frame
///
/// # Returns
/// Unwrapped trajectory
pub fn unwrap_system(
    trajectory: &[Vec<[f64; 3]>],
    box_dimensions: &[[f64; 3]],
) -> Result<Vec<Vec<[f64; 3]>>, String> {
    let num_frames = trajectory.len();
    if box_dimensions.len() != num_frames {
        return Err("Number of box dimensions must match number of frames".to_string());
    }
    if num_frames == 0 {
        return Ok(Vec::new());
    }

    let num_atoms = trajectory[0].len();
    let mut result = Vec::with_capacity(num_frames);

    // First frame: copy directly
    result.push(trajectory[0].clone());

    let mut shifts_x = vec![0.0f64; num_atoms];
    let mut shifts_y = vec![0.0f64; num_atoms];
    let mut shifts_z = vec![0.0f64; num_atoms];

    for frame_idx in 1..num_frames {
        let box_dims = &box_dimensions[frame_idx];
        let half_box = [box_dims[0] / 2.0, box_dims[1] / 2.0, box_dims[2] / 2.0];

        let mut frame = Vec::with_capacity(num_atoms);

        for atom_idx in 0..num_atoms {
            let curr = &trajectory[frame_idx][atom_idx];
            let prev = &trajectory[frame_idx - 1][atom_idx];

            let delta_x = curr[0] - prev[0];
            let delta_y = curr[1] - prev[1];
            let delta_z = curr[2] - prev[2];

            if delta_x > half_box[0] {
                shifts_x[atom_idx] -= box_dims[0];
            } else if delta_x < -half_box[0] {
                shifts_x[atom_idx] += box_dims[0];
            }

            if delta_y > half_box[1] {
                shifts_y[atom_idx] -= box_dims[1];
            } else if delta_y < -half_box[1] {
                shifts_y[atom_idx] += box_dims[1];
            }

            if delta_z > half_box[2] {
                shifts_z[atom_idx] -= box_dims[2];
            } else if delta_z < -half_box[2] {
                shifts_z[atom_idx] += box_dims[2];
            }

            frame.push([
                curr[0] + shifts_x[atom_idx],
                curr[1] + shifts_y[atom_idx],
                curr[2] + shifts_z[atom_idx],
            ]);
        }

        result.push(frame);
    }

    Ok(result)
}
