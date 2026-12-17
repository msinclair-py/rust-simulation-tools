//! DCD trajectory file reader.
//!
//! Reads CHARMM/NAMD/X-PLOR DCD binary trajectory format.
//! Positions and box lengths are returned in Å, as stored in the file (ADR-0002).

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub use super::FrameRange;

// ============================================================================
// Data Structures
// ============================================================================

/// DCD file header information.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct DcdHeader {
    /// Number of frames in trajectory
    pub n_frames: usize,
    /// Number of atoms
    pub n_atoms: usize,
    /// Starting timestep
    pub start_timestep: i32,
    /// Timestep interval between frames
    pub timestep_interval: i32,
    /// Integration timestep in AKMA units
    pub timestep: f32,
    /// Whether unit cell information is present
    pub has_unit_cell: bool,
    /// Whether this is a CHARMM format DCD
    pub is_charmm: bool,
    /// Whether coordinates are stored as 64-bit (CHARMM extended)
    pub is_64bit: bool,
    /// Whether the file is big-endian
    pub is_big_endian: bool,
    /// Title strings from header
    pub titles: Vec<String>,
    /// File byte offset where frame data begins
    pub first_frame_offset: u64,
    /// Size in bytes of each frame (for seeking)
    pub frame_size: usize,
}

/// Complete DCD trajectory loaded into a single flat coordinate buffer (positions in Å).
#[derive(Debug, Clone, PartialEq)]
pub struct FlatDcdTrajectory {
    /// Flattened positions of length `n_frames * n_atoms` in frame-major order (Å).
    pub positions: Vec<[f64; 3]>,
    /// Number of frames.
    pub n_frames: usize,
    /// Number of atoms per frame.
    pub n_atoms: usize,
    /// Packed unit cells `[a, b, c, alpha, beta, gamma]` (Å, degrees) per frame, if present.
    pub unit_cells: Option<Vec<[f64; 6]>>,
}

/// Complete DCD trajectory loaded into memory (positions in Å, optional packed unit cells).
#[derive(Debug, Clone, PartialEq)]
pub struct DcdTrajectory {
    /// Positions with shape `(n_frames, n_atoms, 3)` in Å.
    pub positions: Vec<Vec<[f64; 3]>>,
    /// Packed unit cells `[a, b, c, alpha, beta, gamma]` (Å, degrees) per frame, if present.
    pub unit_cells: Option<Vec<[f64; 6]>>,
}

/// Why [`DcdReader::read_all`] failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadAllError {
    /// The trajectory contains no frames.
    Empty,
    /// An I/O or format error occurred while seeking or reading frames.
    Io(String),
}

impl std::fmt::Display for ReadAllError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => f.write_str("No frames to read"),
            Self::Io(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for ReadAllError {}

/// One frame read from a DCD file.
#[derive(Debug, Clone, PartialEq)]
pub struct DcdFrame {
    /// Index of this frame in the file.
    pub index: usize,
    /// Positions in Å.
    pub positions: Vec<[f64; 3]>,
    /// Unit cell `[a, b, c, alpha, beta, gamma]` (Å, degrees), if stored.
    pub unit_cell: Option<[f64; 6]>,
}

impl DcdFrame {
    /// Box edge lengths `[a, b, c]` in Å, if the frame has a unit cell.
    pub fn box_lengths(&self) -> Option<[f64; 3]> {
        self.unit_cell.map(|c| [c[0], c[1], c[2]])
    }
}

/// Iterator over a [`FrameRange`] of a [`DcdReader`]; see [`DcdReader::frames`].
pub struct Frames<'a> {
    reader: &'a mut DcdReader,
    indices: std::iter::StepBy<std::ops::Range<usize>>,
}

impl Iterator for Frames<'_> {
    type Item = Result<DcdFrame, String>;

    fn next(&mut self) -> Option<Self::Item> {
        let index = self.indices.next()?;
        Some(self.reader.read_frame_at_index(index))
    }
}

/// Default `BufReader` capacity for DCD streaming I/O (256 KiB).
const DCD_BUF_CAPACITY: usize = 256 * 1024;

/// DCD trajectory reader with streaming capability.
pub struct DcdReader {
    reader: BufReader<File>,
    header: DcdHeader,
    current_frame: usize,
    /// Reusable raw frame buffer (`header.frame_size` bytes) for single-read bulk frame I/O.
    frame_buf: Vec<u8>,
}

impl DcdReader {
    /// Open a DCD file for reading.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file =
            File::open(path.as_ref()).map_err(|e| format!("Failed to open DCD file: {}", e))?;
        let mut reader = BufReader::with_capacity(DCD_BUF_CAPACITY, file);
        let header = read_dcd_header_internal(&mut reader)?;
        let frame_buf = vec![0u8; header.frame_size];

        Ok(Self {
            reader,
            header,
            current_frame: 0,
            frame_buf,
        })
    }

    /// Get the header information.
    pub fn header(&self) -> &DcdHeader {
        &self.header
    }

    /// Get the number of frames.
    pub fn n_frames(&self) -> usize {
        self.header.n_frames
    }

    /// Get the number of atoms.
    pub fn n_atoms(&self) -> usize {
        self.header.n_atoms
    }

    /// Read the next frame into a caller-provided slice of length `n_atoms`.
    /// Returns `Ok(None)` at end of trajectory, or `Ok(Some(unit_cell))`.
    pub(crate) fn read_frame_into(
        &mut self,
        dst: &mut [[f64; 3]],
    ) -> Result<Option<Option<[f64; 6]>>, String> {
        if self.current_frame >= self.header.n_frames {
            return Ok(None);
        }
        if let Err(e) = self.reader.read_exact(&mut self.frame_buf) {
            self.current_frame = usize::MAX;
            return Err(format!("Failed to read DCD frame: {}", e));
        }
        let box_info = decode_frame_buf(&self.frame_buf, &self.header, dst);
        self.current_frame += 1;
        Ok(Some(box_info))
    }

    /// Read the next frame: positions in Å and, if present, the unit cell as
    /// `[a, b, c, alpha, beta, gamma]` (lengths in Å, angles in degrees).
    /// Returns None if at end of trajectory.
    pub fn read_frame(&mut self) -> Result<Option<(Vec<[f64; 3]>, Option<[f64; 6]>)>, String> {
        if self.current_frame >= self.header.n_frames {
            return Ok(None);
        }
        let mut positions = vec![[0.0; 3]; self.header.n_atoms];
        let Some(box_info) = self.read_frame_into(&mut positions)? else {
            return Ok(None);
        };
        Ok(Some((positions, box_info)))
    }

    /// Seek to a specific frame. Skips the underlying seek syscall if already positioned there.
    pub fn seek_frame(&mut self, frame: usize) -> Result<(), String> {
        if self.header.n_frames == 0 {
            return Err(format!(
                "Frame {} out of range (trajectory has 0 frames)",
                frame
            ));
        }
        if frame >= self.header.n_frames {
            return Err(format!(
                "Frame {} out of range (0-{})",
                frame,
                self.header.n_frames - 1
            ));
        }
        if self.current_frame == frame {
            return Ok(());
        }

        let offset =
            self.header.first_frame_offset + (frame as u64) * (self.header.frame_size as u64);
        self.reader
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Seek failed: {}", e))?;
        self.current_frame = frame;
        Ok(())
    }

    /// Seek to `index` (no-op when reading sequentially) and decode directly into `dst`.
    pub(crate) fn read_frame_at_index_into(
        &mut self,
        index: usize,
        dst: &mut [[f64; 3]],
    ) -> Result<Option<[f64; 6]>, String> {
        if self.current_frame != index {
            self.seek_frame(index)
                .map_err(|e| format!("Failed to read frame {}: {}", index, e))?;
        }
        self.read_frame_into(dst)
            .and_then(|opt| opt.ok_or_else(|| format!("Frame {} not found", index)))
            .map_err(|e| format!("Failed to read frame {}: {}", index, e))
    }

    /// Seek to `index` in O(1) (skipping seek on sequential `stride == 1`) and read that frame as a [`DcdFrame`].
    pub(crate) fn read_frame_at_index(&mut self, index: usize) -> Result<DcdFrame, String> {
        let mut positions = vec![[0.0; 3]; self.header.n_atoms];
        let unit_cell = self.read_frame_at_index_into(index, &mut positions)?;
        Ok(DcdFrame {
            index,
            positions,
            unit_cell,
        })
    }

    /// Iterate over the frames selected by `range`.
    ///
    /// Errors if `stride` is zero or the clamped range is empty.
    pub fn frames(&mut self, range: FrameRange) -> Result<Frames<'_>, String> {
        if range.stride == 0 {
            return Err("stride must be at least 1".to_string());
        }
        let end = range
            .end
            .unwrap_or(self.header.n_frames)
            .min(self.header.n_frames);
        if range.start >= end {
            return Err(format!(
                "start_frame ({}) must be less than end_frame ({})",
                range.start, end
            ));
        }
        Ok(Frames {
            reader: self,
            indices: (range.start..end).step_by(range.stride),
        })
    }

    /// Read all frames into a single contiguous flat buffer `(n_frames * n_atoms)`,
    /// avoiding `Vec<Vec<[f64; 3]>>` per-frame allocations and intermediate copies.
    pub fn read_all_flat(&mut self) -> Result<FlatDcdTrajectory, ReadAllError> {
        let n_frames = self.header.n_frames;
        let n_atoms = self.header.n_atoms;
        if n_frames == 0 {
            return Err(ReadAllError::Empty);
        }
        self.seek_frame(0).map_err(ReadAllError::Io)?;

        let total = n_frames
            .checked_mul(n_atoms)
            .ok_or_else(|| ReadAllError::Io("Trajectory size overflows usize".to_string()))?;
        let mut positions = vec![[0.0; 3]; total];
        let mut unit_cells = self
            .header
            .has_unit_cell
            .then(|| Vec::with_capacity(n_frames));

        for f in 0..n_frames {
            let dst = &mut positions[f * n_atoms..(f + 1) * n_atoms];
            let box_info = self
                .read_frame_into(dst)
                .map_err(ReadAllError::Io)?
                .ok_or_else(|| {
                    ReadAllError::Io(format!("Unexpected EOF at frame {f}/{n_frames}"))
                })?;
            if let Some(ref mut cells) = unit_cells {
                cells.push(box_info.unwrap_or([0.0; 6]));
            }
        }

        Ok(FlatDcdTrajectory {
            positions,
            n_frames,
            n_atoms,
            unit_cells,
        })
    }

    /// Read all frames into memory, validating non-empty trajectories and packing
    /// unit-cell metadata into a single `Option<Vec<[f64; 6]>>`.
    pub fn read_all(&mut self) -> Result<DcdTrajectory, ReadAllError> {
        if self.header.n_frames == 0 {
            return Err(ReadAllError::Empty);
        }
        let (positions, raw_boxes) = self.read_all_frames().map_err(ReadAllError::Io)?;
        if positions.is_empty() {
            return Err(ReadAllError::Empty);
        }

        let unit_cells = if raw_boxes.iter().any(Option::is_some) {
            Some(
                raw_boxes
                    .into_iter()
                    .map(|b| b.unwrap_or([0.0; 6]))
                    .collect(),
            )
        } else {
            None
        };

        Ok(DcdTrajectory {
            positions,
            unit_cells,
        })
    }

    /// Read all frames into memory.
    /// Returns (positions, box_info) where positions has shape (n_frames, n_atoms, 3).
    pub fn read_all_frames(
        &mut self,
    ) -> Result<(Vec<Vec<[f64; 3]>>, Vec<Option<[f64; 6]>>), String> {
        self.seek_frame(0)?;

        let mut all_positions = Vec::with_capacity(self.header.n_frames);
        let mut all_boxes = Vec::with_capacity(self.header.n_frames);

        while let Some((positions, box_info)) = self.read_frame()? {
            all_positions.push(positions);
            all_boxes.push(box_info);
        }

        Ok((all_positions, all_boxes))
    }

    /// Current frame index.
    pub fn current_frame(&self) -> usize {
        self.current_frame
    }
}

// ============================================================================
// Internal Implementation
// ============================================================================

/// Read a 4-byte integer (little-endian).
fn read_i32<R: Read>(reader: &mut R) -> Result<i32, String> {
    let mut buf = [0u8; 4];
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("Failed to read i32: {}", e))?;
    Ok(i32::from_le_bytes(buf))
}

/// Read a 4-byte float (little-endian).
fn read_f32<R: Read>(reader: &mut R) -> Result<f32, String> {
    let mut buf = [0u8; 4];
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("Failed to read f32: {}", e))?;
    Ok(f32::from_le_bytes(buf))
}

/// Read a 4-byte integer (big-endian).
fn read_i32_be<R: Read>(reader: &mut R) -> Result<i32, String> {
    let mut buf = [0u8; 4];
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("Failed to read i32: {}", e))?;
    Ok(i32::from_be_bytes(buf))
}

/// Detect endianness by checking the first block size (should be 84).
fn detect_endianness<R: Read + Seek>(reader: &mut R) -> Result<bool, String> {
    let mut buf = [0u8; 4];
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("Failed to read block size: {}", e))?;

    let le_val = i32::from_le_bytes(buf);
    let be_val = i32::from_be_bytes(buf);

    // Seek back to start
    reader
        .seek(SeekFrom::Current(-4))
        .map_err(|e| format!("Failed to seek: {}", e))?;

    // The first block size should be 84
    if le_val == 84 {
        Ok(false) // Little-endian
    } else if be_val == 84 {
        Ok(true) // Big-endian
    } else {
        Err(format!(
            "Invalid DCD header: first block size is {} (LE) or {} (BE), expected 84",
            le_val, be_val
        ))
    }
}

/// Read the DCD header.
fn read_dcd_header_internal<R: Read + Seek>(reader: &mut R) -> Result<DcdHeader, String> {
    // Detect endianness
    let is_big_endian = detect_endianness(reader)?;

    // Helper macro to read i32 with correct endianness
    macro_rules! read_int {
        ($reader:expr) => {
            if is_big_endian {
                read_i32_be($reader)?
            } else {
                read_i32($reader)?
            }
        };
    }

    // First block: main header
    let block1_size = read_int!(reader);
    if block1_size != 84 {
        return Err(format!("Invalid DCD header size: {}", block1_size));
    }

    // Magic number "CORD"
    let mut magic = [0u8; 4];
    reader
        .read_exact(&mut magic)
        .map_err(|e| format!("Failed to read magic: {}", e))?;
    if &magic != b"CORD" {
        return Err(format!("Invalid DCD magic: {:?}", magic));
    }

    // Read header values
    let n_frames_i32 = read_int!(reader);
    if n_frames_i32 < 0 {
        return Err(format!("Invalid number of frames: {}", n_frames_i32));
    }
    let n_frames = n_frames_i32 as usize;

    let start_timestep = read_int!(reader);
    let timestep_interval = read_int!(reader);
    let _n_timesteps = read_int!(reader);
    let _unused1 = read_int!(reader);
    let _unused2 = read_int!(reader);
    let _unused3 = read_int!(reader);
    let _unused4 = read_int!(reader);
    let _n_fixed = read_int!(reader);

    // Timestep is always stored as little-endian float in most implementations
    let timestep = read_f32(reader)?;
    let has_unit_cell = read_int!(reader) != 0;

    // Read CHARMM version info
    let mut is_charmm = false;
    let mut is_64bit = false;

    // Skip to CHARMM version position
    let mut skip_buf = [0u8; 32];
    reader
        .read_exact(&mut skip_buf)
        .map_err(|e| format!("Failed to skip: {}", e))?;

    let charmm_version = read_int!(reader);
    if charmm_version != 0 {
        is_charmm = true;
        // Check for 64-bit flag in position 20 (already read)
        is_64bit = skip_buf[16..20] != [0, 0, 0, 0];
    }

    // End of first block
    let _block1_end = read_int!(reader);

    // Second block: titles
    let block2_size = read_int!(reader);
    if block2_size < 4 {
        return Err(format!("Invalid title block size: {}", block2_size));
    }

    let n_titles = read_int!(reader);
    if n_titles < 0 {
        return Err(format!("Invalid number of titles: {}", n_titles));
    }

    // Validate that block size is consistent with number of titles
    let expected_title_bytes = 4 + n_titles * 80;
    if expected_title_bytes > block2_size {
        return Err(format!(
            "Title block size mismatch: block says {} bytes but {} titles need {} bytes",
            block2_size, n_titles, expected_title_bytes
        ));
    }

    let mut titles = Vec::with_capacity(n_titles as usize);
    for _ in 0..n_titles {
        let mut title_buf = [0u8; 80];
        reader
            .read_exact(&mut title_buf)
            .map_err(|e| format!("Failed to read title: {}", e))?;
        let title = String::from_utf8_lossy(&title_buf).trim().to_string();
        titles.push(title);
    }

    // Skip any remaining bytes in the title block
    let title_bytes_read = 4 + n_titles * 80;
    let remaining = block2_size - title_bytes_read;
    if remaining > 0 {
        let mut skip = vec![0u8; remaining as usize];
        reader.read_exact(&mut skip).ok();
    }
    let _block2_end = read_int!(reader);

    // Third block: number of atoms
    let _block3_size = read_int!(reader);
    let n_atoms_i32 = read_int!(reader);
    if n_atoms_i32 < 0 {
        return Err(format!("Invalid number of atoms: {}", n_atoms_i32));
    }
    let n_atoms = n_atoms_i32 as usize;
    if n_atoms > 100_000_000 {
        return Err(format!(
            "Atom count {} exceeds maximum supported (100,000,000)",
            n_atoms
        ));
    }
    let _block3_end = read_int!(reader);

    // Record position for frame data
    let first_frame_offset = reader
        .stream_position()
        .map_err(|e| format!("Failed to get position: {}", e))?;

    // Calculate frame size with overflow checks
    let coord_size = n_atoms
        .checked_mul(4)
        .ok_or_else(|| format!("Frame size overflow: n_atoms={}", n_atoms))?;
    let coord_block_size = coord_size
        .checked_add(8)
        .ok_or_else(|| format!("Frame size overflow: coord_size={}", coord_size))?;
    let unit_cell_size = if has_unit_cell { 4 + 48 + 4 } else { 0 }; // 6 doubles
    let frame_size = coord_block_size
        .checked_mul(3)
        .and_then(|v| v.checked_add(unit_cell_size))
        .ok_or_else(|| format!("Frame size overflow: coord_block_size={}", coord_block_size))?;

    Ok(DcdHeader {
        n_frames,
        n_atoms,
        start_timestep,
        timestep_interval,
        timestep,
        has_unit_cell,
        is_charmm,
        is_64bit,
        is_big_endian,
        titles,
        first_frame_offset,
        frame_size,
    })
}

/// Decode a bulk-read DCD frame buffer directly into `dst` (length `header.n_atoms`).
fn decode_frame_buf(buf: &[u8], header: &DcdHeader, dst: &mut [[f64; 3]]) -> Option<[f64; 6]> {
    let n_atoms = header.n_atoms;
    let (box_info, coord_offset) = if header.has_unit_cell {
        let cell_bytes = &buf[4..52];
        let a = f64::from_le_bytes(cell_bytes[0..8].try_into().unwrap());
        let gamma = f64::from_le_bytes(cell_bytes[8..16].try_into().unwrap());
        let b = f64::from_le_bytes(cell_bytes[16..24].try_into().unwrap());
        let beta = f64::from_le_bytes(cell_bytes[24..32].try_into().unwrap());
        let alpha = f64::from_le_bytes(cell_bytes[32..40].try_into().unwrap());
        let c = f64::from_le_bytes(cell_bytes[40..48].try_into().unwrap());
        (Some([a, b, c, alpha, beta, gamma]), 56)
    } else {
        (None, 0)
    };

    let coord_bytes = n_atoms * 4;
    let block_stride = coord_bytes + 8;
    let x_start = coord_offset + 4;
    let y_start = x_start + block_stride;
    let z_start = y_start + block_stride;

    let x_chunks = buf[x_start..x_start + coord_bytes].as_chunks::<4>().0;
    let y_chunks = buf[y_start..y_start + coord_bytes].as_chunks::<4>().0;
    let z_chunks = buf[z_start..z_start + coord_bytes].as_chunks::<4>().0;

    for i in 0..n_atoms {
        dst[i] = [
            f32::from_le_bytes(x_chunks[i]) as f64,
            f32::from_le_bytes(y_chunks[i]) as f64,
            f32::from_le_bytes(z_chunks[i]) as f64,
        ];
    }

    box_info
}

// ============================================================================
// Public API
// ============================================================================

/// Read the header from a DCD file.
pub fn read_dcd_header<P: AsRef<Path>>(path: P) -> Result<DcdHeader, String> {
    let file = File::open(path.as_ref()).map_err(|e| format!("Failed to open DCD file: {}", e))?;
    let mut reader = BufReader::new(file);
    read_dcd_header_internal(&mut reader)
}

/// Read a specific frame from a DCD file.
#[allow(dead_code)]
pub fn read_dcd_frame<P: AsRef<Path>>(
    path: P,
    frame: usize,
) -> Result<(Vec<[f64; 3]>, Option<[f64; 6]>), String> {
    let mut reader = DcdReader::open(path)?;
    reader.seek_frame(frame)?;
    reader
        .read_frame()?
        .ok_or_else(|| "Frame not found".to_string())
}
