//! Coordinate file I/O utilities for minimization.
//!
//! Writes AMBER inpcrd/rst7 coordinate files with positions in Å. Reading
//! goes through `rst_core::amber::inpcrd::parse_inpcrd`, which also returns Å.

use std::path::Path;

use rst_core::amber::inpcrd_writer::{write_inpcrd, InpcrdData};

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
    let data = InpcrdData {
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
    use rst_core::amber::inpcrd::parse_inpcrd;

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
