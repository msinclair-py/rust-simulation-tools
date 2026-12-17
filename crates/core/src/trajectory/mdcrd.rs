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
    /// Reusable line buffer to avoid per-frame/per-line allocations.
    line_buf: String,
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
        let mut reader = BufReader::with_capacity(64 * 1024, file);

        // Skip title line
        let mut line_buf = String::with_capacity(128);
        reader
            .read_line(&mut line_buf)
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
            line_buf,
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

    /// Skip one frame without parsing floats or allocating coordinate buffers.
    /// Returns `Ok(true)` if a frame was skipped, or `Ok(false)` at clean EOF.
    pub(crate) fn skip_frame(&mut self) -> Result<bool, String> {
        let n_values = self.n_atoms * 3 + if self.has_box { 3 } else { 0 };
        let mut seen = 0usize;

        while seen < n_values {
            self.line_buf.clear();
            let bytes = self
                .reader
                .read_line(&mut self.line_buf)
                .map_err(|e| format!("Failed to read mdcrd line: {}", e))?;
            if bytes == 0 {
                if seen == 0 {
                    return Ok(false);
                } else {
                    return Err(format!(
                        "Unexpected EOF at frame {} (got {}/{} values)",
                        self.current_frame, seen, n_values
                    ));
                }
            }
            let trimmed = self.line_buf.trim_end_matches('\n').trim_end_matches('\r');
            let fields = trimmed.len().div_ceil(8);
            seen += fields.min(n_values - seen);
        }

        self.current_frame += 1;
        Ok(true)
    }

    /// Read the next frame. Returns `None` at EOF.
    ///
    /// Returns `(coordinates, box_dimensions)` where coordinates are in Å
    /// and `box_dimensions` (if present) are `[X, Y, Z]` in Å.
    pub fn read_frame(&mut self) -> Result<Option<(Vec<[f64; 3]>, Option<[f64; 3]>)>, String> {
        let n_coord_vals = self.n_atoms * 3;
        let n_values = n_coord_vals + if self.has_box { 3 } else { 0 };
        let mut coords = vec![[0.0; 3]; self.n_atoms];
        let mut box_arr = [0.0; 3];
        let mut count = 0usize;

        while count < n_values {
            self.line_buf.clear();
            let bytes = self
                .reader
                .read_line(&mut self.line_buf)
                .map_err(|e| format!("Failed to read mdcrd line: {}", e))?;
            if bytes == 0 {
                if count == 0 {
                    return Ok(None);
                } else {
                    return Err(format!(
                        "Unexpected EOF at frame {} (got {}/{} values)",
                        self.current_frame, count, n_values
                    ));
                }
            }

            // Parse fixed-width 8-character fields
            let trimmed = self.line_buf.trim_end_matches('\n').trim_end_matches('\r');
            let mut pos = 0;
            while pos < trimmed.len() && count < n_values {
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
                if count < n_coord_vals {
                    coords[count / 3][count % 3] = val;
                } else {
                    box_arr[count - n_coord_vals] = val;
                }
                count += 1;
                pos = end;
            }
        }

        let box_dims = self.has_box.then_some(box_arr);
        self.current_frame += 1;
        Ok(Some((coords, box_dims)))
    }

    /// Current 0-based frame index (number of frames read so far).
    pub fn current_frame(&self) -> usize {
        self.current_frame
    }
}
