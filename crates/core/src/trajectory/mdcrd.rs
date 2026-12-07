//! AMBER ASCII trajectory (`.mdcrd` / `.crd`) reader.
//!
//! Reads AMBER/cpptraj-generated `.mdcrd` files frame by frame.
//! Format: title line, then coordinate values in `%8.3f` format (10 per line),
//! with `n_atoms * 3` values per frame, optionally followed by 3 box lengths.
//! Coordinates and box lengths are returned in Å (ADR-0002).

use std::fs::File;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::Path;

/// Streaming reader for AMBER ASCII trajectory files.
pub struct MdcrdReader {
    reader: BufReader<File>,
    n_atoms: usize,
    has_box: bool,
    current_frame: usize,
    first_frame_offset: u64,
}

impl MdcrdReader {
    /// Open an mdcrd file for reading.
    ///
    /// # Arguments
    /// * `path` - Path to the mdcrd file
    /// * `n_atoms` - Number of atoms (must be known from the topology)
    /// * `has_box` - Whether the trajectory contains box dimensions
    pub fn open<P: AsRef<Path>>(path: P, n_atoms: usize, has_box: bool) -> Result<Self, String> {
        let file = File::open(path.as_ref()).map_err(|e| format!("Failed to open mdcrd: {}", e))?;
        let mut reader = BufReader::new(file);

        // Skip title line
        let mut title = String::new();
        reader
            .read_line(&mut title)
            .map_err(|e| format!("Failed to read mdcrd title: {}", e))?;
        let first_frame_offset = reader
            .stream_position()
            .map_err(|e| format!("Failed to record mdcrd start offset: {}", e))?;

        Ok(Self {
            reader,
            n_atoms,
            has_box,
            current_frame: 0,
            first_frame_offset,
        })
    }

    /// Rewind to frame 0 (immediately after the title line).
    pub(crate) fn rewind(&mut self) -> Result<(), String> {
        self.reader
            .seek(SeekFrom::Start(self.first_frame_offset))
            .map_err(|e| format!("Failed to rewind mdcrd: {}", e))?;
        self.current_frame = 0;
        Ok(())
    }

    /// Number of atoms per frame.
    pub fn n_atoms(&self) -> usize {
        self.n_atoms
    }

    /// Whether frames include periodic box dimensions.
    pub fn has_box(&self) -> bool {
        self.has_box
    }

    /// Read the next frame. Returns `None` at EOF.
    ///
    /// Returns `(coordinates, box_dimensions)` where coordinates are in Å
    /// and `box_dimensions` (if present) are `[X, Y, Z]` in Å.
    pub fn read_frame(&mut self) -> Result<Option<(Vec<[f64; 3]>, Option<[f64; 3]>)>, String> {
        let n_values = self.n_atoms * 3 + if self.has_box { 3 } else { 0 };
        let mut values = Vec::with_capacity(n_values);
        let mut line = String::new();

        while values.len() < n_values {
            line.clear();
            let bytes = self
                .reader
                .read_line(&mut line)
                .map_err(|e| format!("Failed to read mdcrd line: {}", e))?;
            if bytes == 0 {
                if values.is_empty() {
                    return Ok(None);
                } else {
                    return Err(format!(
                        "Unexpected EOF at frame {} (got {}/{} values)",
                        self.current_frame,
                        values.len(),
                        n_values
                    ));
                }
            }

            // Parse fixed-width 8-character fields
            let trimmed = line.trim_end_matches('\n').trim_end_matches('\r');
            let mut pos = 0;
            while pos < trimmed.len() && values.len() < n_values {
                let end = (pos + 8).min(trimmed.len());
                let field = &trimmed[pos..end];
                let val: f64 = field.trim().parse().map_err(|e| {
                    format!(
                        "Failed to parse mdcrd value '{}' at frame {}: {}",
                        field.trim(),
                        self.current_frame,
                        e
                    )
                })?;
                values.push(val);
                pos = end;
            }
        }

        let mut coords = Vec::with_capacity(self.n_atoms);
        for i in 0..self.n_atoms {
            coords.push([values[i * 3], values[i * 3 + 1], values[i * 3 + 2]]);
        }

        let box_dims = if self.has_box {
            let base = self.n_atoms * 3;
            Some([values[base], values[base + 1], values[base + 2]])
        } else {
            None
        };

        self.current_frame += 1;
        Ok(Some((coords, box_dims)))
    }

    /// Current 0-based frame index (number of frames read so far).
    pub fn current_frame(&self) -> usize {
        self.current_frame
    }
}
