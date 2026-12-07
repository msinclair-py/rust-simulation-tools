//! AMBER inpcrd/rst7 coordinate file parser and writer.
//!
//! Provides a single [`Inpcrd`] representation for AMBER ASCII coordinate and
//! restart files, with both file and in-memory string parsing and writing.
//! Positions and box lengths are in Å and box angles are in degrees (ADR-0002).

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

/// Maximum length for the title line in an inpcrd file.
const MAX_TITLE_LENGTH: usize = 80;

/// Number of coordinate values per line in the inpcrd `(6F12.7)` format.
const VALUES_PER_LINE: usize = 6;

/// AMBER coordinate/restart (`inpcrd`/`rst7`) frame data.
#[derive(Debug, Clone, PartialEq)]
pub struct Inpcrd {
    /// Title line (truncated to 80 characters on write).
    pub title: String,
    /// Atomic coordinates in Å, one `[x, y, z]` per atom.
    pub positions: Vec<[f64; 3]>,
    /// Periodic box dimensions `[lx, ly, lz]` in Å (if present).
    pub box_dimensions: Option<[f64; 3]>,
    /// Periodic box angles `[alpha, beta, gamma]` in degrees (defaults to
    /// `[90.0, 90.0, 90.0]` on write when `box_dimensions` is `Some` and
    /// `box_angles` is `None`).
    pub box_angles: Option<[f64; 3]>,
}

impl Inpcrd {
    /// Number of atoms in this frame.
    pub fn n_atoms(&self) -> usize {
        self.positions.len()
    }

    /// Parse an inpcrd/rst7 file from disk.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        parse_inpcrd(path)
    }

    /// Parse an inpcrd/rst7 document from an in-memory string.
    pub fn parse_str(content: &str) -> Result<Self, String> {
        parse_inpcrd_str(content)
    }

    /// Write this frame to an inpcrd file on disk.
    pub fn write_file<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        write_inpcrd(self, path)
    }

    /// Format this frame as an inpcrd string.
    pub fn to_inpcrd_string(&self) -> Result<String, String> {
        write_inpcrd_string(self)
    }
}

/// Parse an AMBER inpcrd/rst7 coordinate file from disk.
///
/// Positions and box lengths are returned in Å, and box angles in degrees.
pub fn parse_inpcrd<P: AsRef<Path>>(path: P) -> Result<Inpcrd, String> {
    let mut file =
        File::open(path.as_ref()).map_err(|e| format!("Failed to open inpcrd file: {}", e))?;
    let mut content = String::new();
    file.read_to_string(&mut content)
        .map_err(|e| format!("Failed to read inpcrd file: {}", e))?;
    parse_inpcrd_str(&content)
}

/// Parse an AMBER inpcrd/rst7 document from an in-memory string.
///
/// # Format
/// - Line 1: Title
/// - Line 2: Number of atoms (and optionally simulation time)
/// - Lines 3+: Coordinates in Fortran `(6F12.7)` or whitespace-separated format
/// - Optional trailing box line: `lx ly lz [alpha beta gamma]`
pub fn parse_inpcrd_str(content: &str) -> Result<Inpcrd, String> {
    let mut lines = content.lines();

    // Line 1: Title
    let title = lines.next().ok_or("Empty file")?.to_string();

    // Line 2: Number of atoms (optionally followed by time)
    let header = lines.next().ok_or("Missing atom count line")?;
    let mut header_tokens = header.split_whitespace();
    let n_atoms: usize = header_tokens
        .next()
        .ok_or("No atom count found")?
        .parse()
        .map_err(|e| format!("Failed to parse atom count: {}", e))?;
    let has_time = header_tokens.next().is_some();

    let n_values_needed = n_atoms * 3;
    let mut values: Vec<f64> = Vec::with_capacity(n_values_needed);

    while values.len() < n_values_needed {
        let Some(line) = lines.next() else {
            break;
        };
        let line_vals = parse_float_line(line)?;
        values.extend(line_vals);
    }

    if values.len() < n_values_needed {
        return Err(format!(
            "Expected {} coordinate values, found {}",
            n_values_needed,
            values.len()
        ));
    }
    values.truncate(n_values_needed);

    let rem_lines: Vec<&str> = lines.filter(|l| !l.trim().is_empty()).collect();
    let (box_dimensions, box_angles) =
        parse_trailing_sections(&rem_lines, n_values_needed, has_time)?;

    let positions: Vec<[f64; 3]> = values.as_chunks::<3>().0.to_vec();

    Ok(Inpcrd {
        title,
        positions,
        box_dimensions,
        box_angles,
    })
}

/// Parse optional `.rst7` velocity block (`3 * n_atoms` floats) and optional
/// trailing box line (`3` or `6` floats) from the non-empty lines following
/// the coordinate block.
fn parse_trailing_sections(
    rem_lines: &[&str],
    n_coord_values: usize,
    has_time: bool,
) -> Result<(Option<[f64; 3]>, Option<[f64; 3]>), String> {
    if rem_lines.is_empty() {
        return Ok((None, None));
    }

    if rem_lines.len() == 1 {
        let vals = parse_float_line(rem_lines[0])?;
        if has_time && vals.len() == n_coord_values {
            // 1–2 atom .rst7 restart file with velocities only and no periodic box.
            return Ok((None, None));
        }
        return extract_box(&vals);
    }

    let mut rem_vals = Vec::new();
    for &line in rem_lines {
        rem_vals.extend(parse_float_line(line)?);
    }

    if rem_vals.len() == n_coord_values {
        // Velocity block only, no periodic box.
        Ok((None, None))
    } else if rem_vals.len() == n_coord_values + 6 || rem_vals.len() == n_coord_values + 3 {
        extract_box(&rem_vals[n_coord_values..])
    } else {
        Err(format!(
            "Unexpected trailing section after coordinates: found {} values (expected {} velocities with optional 3 or 6 box values)",
            rem_vals.len(),
            n_coord_values
        ))
    }
}

fn extract_box(box_vals: &[f64]) -> Result<(Option<[f64; 3]>, Option<[f64; 3]>), String> {
    match box_vals.len() {
        6 => Ok((
            Some([box_vals[0], box_vals[1], box_vals[2]]),
            Some([box_vals[3], box_vals[4], box_vals[5]]),
        )),
        3 => Ok((
            Some([box_vals[0], box_vals[1], box_vals[2]]),
            Some([90.0, 90.0, 90.0]),
        )),
        n => Err(format!(
            "Malformed periodic box line: expected 3 or 6 values, found {}",
            n
        )),
    }
}

/// Write an [`Inpcrd`] frame to disk.
pub fn write_inpcrd<P: AsRef<Path>>(data: &Inpcrd, path: P) -> Result<(), String> {
    let content = write_inpcrd_string(data)?;
    let mut file =
        File::create(path.as_ref()).map_err(|e| format!("Failed to create inpcrd file: {}", e))?;
    file.write_all(content.as_bytes())
        .map_err(|e| format!("Failed to write inpcrd file: {}", e))?;
    Ok(())
}

/// Format an [`Inpcrd`] frame as an AMBER ASCII coordinate string.
pub fn write_inpcrd_string(data: &Inpcrd) -> Result<String, String> {
    let n_atoms = data.positions.len();

    let coord_lines = (n_atoms * 3).div_ceil(VALUES_PER_LINE);
    let estimated_capacity = MAX_TITLE_LENGTH + 10 + coord_lines * 74 + 80;
    let mut output = String::with_capacity(estimated_capacity);

    // Line 1: Title (truncated to 80 characters).
    let title: String = data.title.chars().take(MAX_TITLE_LENGTH).collect();
    writeln!(output, "{}", title).map_err(|e| format!("Format error: {}", e))?;

    // Line 2: Atom count, right-justified in 6 characters.
    writeln!(output, "{:>6}", n_atoms).map_err(|e| format!("Format error: {}", e))?;

    // Lines 3+: Coordinates in Fortran (6F12.7) format.
    write_coordinates(&mut output, &data.positions)?;

    // Optional box line.
    if let Some(dims) = &data.box_dimensions {
        let angles = data.box_angles.unwrap_or([90.0, 90.0, 90.0]);
        writeln!(
            output,
            "{:12.7}{:12.7}{:12.7}{:12.7}{:12.7}{:12.7}",
            dims[0], dims[1], dims[2], angles[0], angles[1], angles[2],
        )
        .map_err(|e| format!("Format error: {}", e))?;
    }

    Ok(output)
}

/// Parse a line of floats in Fortran `(6F12.7)` fixed-width format, falling back
/// to whitespace-separated floats when fields do not align on 12-char columns.
fn parse_float_line(line: &str) -> Result<Vec<f64>, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    if let Some(fixed) = try_parse_fixed_width_12(line) {
        return Ok(fixed);
    }

    trimmed
        .split_whitespace()
        .map(|word| {
            word.parse::<f64>()
                .map_err(|e| format!("Failed to parse float '{}': {}", word, e))
        })
        .collect()
}

/// Attempt to parse a line as 12-character fixed-width Fortran fields.
/// Returns `None` if any 12-char chunk contains internal whitespace or fails to
/// parse, signaling the caller to fall back to whitespace splitting.
fn try_parse_fixed_width_12(line: &str) -> Option<Vec<f64>> {
    if !line.is_ascii() || line.len() < 12 {
        return None;
    }
    let bytes = line.as_bytes();
    let mut vals = Vec::with_capacity(bytes.len().div_ceil(12));
    let mut pos = 0;
    while pos < bytes.len() {
        let end = (pos + 12).min(bytes.len());
        let chunk = line[pos..end].trim();
        if !chunk.is_empty() {
            if chunk.contains(char::is_whitespace) {
                return None;
            }
            vals.push(chunk.parse::<f64>().ok()?);
        }
        pos = end;
    }
    if vals.is_empty() {
        None
    } else {
        Some(vals)
    }
}

fn write_coordinates(output: &mut String, positions: &[[f64; 3]]) -> Result<(), String> {
    let mut count = 0;
    for pos in positions {
        for &val in pos {
            write!(output, "{:12.7}", val).map_err(|e| format!("Format error: {}", e))?;
            count += 1;
            if count % VALUES_PER_LINE == 0 {
                output.push('\n');
            }
        }
    }
    if count % VALUES_PER_LINE != 0 {
        output.push('\n');
    }
    Ok(())
}
