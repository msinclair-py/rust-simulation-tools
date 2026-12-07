//! Trajectory file format readers.
//!
//! Provides native Rust readers for molecular dynamics trajectory files:
//! - DCD: CHARMM/NAMD/LAMMPS binary trajectory format
//! - mdcrd: AMBER ASCII trajectory format

use std::path::Path;

pub mod dcd;
pub mod mdcrd;

pub use dcd::DcdReader;
pub use mdcrd::MdcrdReader;

/// Trajectory file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrajectoryFormat {
    /// Infer format from the trajectory file path extension (`.dcd`, `.mdcrd`, `.crd`, or
    /// numbered `.mdcrd.<N>`). `has_box` applies when an `mdcrd` path is detected.
    Auto {
        /// Whether an auto-detected `mdcrd` file contains periodic box lengths.
        has_box: bool,
    },
    /// AMBER ASCII `mdcrd` / `crd` format.
    Mdcrd {
        /// Whether the mdcrd file contains periodic box lengths.
        has_box: bool,
    },
    /// CHARMM/NAMD/X-PLOR binary DCD format. Coordinates are read in Å.
    Dcd,
}

impl Default for TrajectoryFormat {
    fn default() -> Self {
        Self::Auto { has_box: false }
    }
}

impl TrajectoryFormat {
    /// Resolve a trajectory format from an optional explicit format name or the file path.
    ///
    /// Explicit names match `"dcd"` and `"mdcrd"` case-insensitively. When `format` is `None`,
    /// `.dcd` dispatches as [`Self::Dcd`] while `.mdcrd`, `.crd`, and numbered `.mdcrd.<N>`
    /// suffixes dispatch as [`Self::Mdcrd`] (all case-insensitively).
    pub fn resolve(path: &Path, format: Option<&str>, has_box: bool) -> Result<Self, String> {
        if let Some(name) = format {
            return Self::from_name(name, has_box);
        }
        Self::from_path(path, has_box)
    }

    /// Parse an explicit trajectory format name (`"dcd"` or `"mdcrd"`, case-insensitive).
    pub fn from_name(name: &str, has_box: bool) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "dcd" => Ok(Self::Dcd),
            "mdcrd" => Ok(Self::Mdcrd { has_box }),
            other => Err(format!(
                "Unsupported trajectory format '{other}': expected 'dcd' or 'mdcrd'"
            )),
        }
    }

    /// Infer the trajectory format from a file path extension.
    pub fn from_path(path: &Path, has_box: bool) -> Result<Self, String> {
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();

        if file_name.ends_with(".dcd") {
            return Ok(Self::Dcd);
        }
        if file_name.ends_with(".mdcrd")
            || file_name.ends_with(".crd")
            || has_numbered_mdcrd_suffix(&file_name)
        {
            return Ok(Self::Mdcrd { has_box });
        }

        Err(format!(
            "Unsupported trajectory format for path '{}': expected .dcd, .mdcrd, .crd, or numbered .mdcrd.<N>",
            path.display()
        ))
    }
}

fn has_numbered_mdcrd_suffix(lower_name: &str) -> bool {
    match lower_name.rsplit_once(".mdcrd.") {
        Some((_, suffix)) => !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()),
        None => false,
    }
}

/// Which frames to read: `start..end` (end exclusive, clamped to the
/// trajectory length; `None` means to the end), every `stride`-th frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRange {
    pub start: usize,
    pub end: Option<usize>,
    pub stride: usize,
}

impl Default for FrameRange {
    fn default() -> Self {
        Self {
            start: 0,
            end: None,
            stride: 1,
        }
    }
}

/// One frame yielded by [`TrajectoryReader`].
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryFrame {
    /// 0-based frame index in the trajectory file.
    pub index: usize,
    /// Atom positions in Å.
    pub positions: Vec<[f64; 3]>,
    /// Periodic box edge lengths `[a, b, c]` in Å, if present.
    pub box_lengths: Option<[f64; 3]>,
    /// Full unit cell `[a, b, c, alpha, beta, gamma]` (Å, degrees), when available (DCD).
    pub unit_cell: Option<[f64; 6]>,
}

/// Unified streaming reader over DCD and AMBER `mdcrd` trajectories.
pub enum TrajectoryReader {
    Dcd(DcdReader),
    Mdcrd(MdcrdReader),
}

impl TrajectoryReader {
    /// Open a trajectory file using the specified [`TrajectoryFormat`].
    ///
    /// `n_atoms` is required for `mdcrd` (which has no atom-count header) and ignored for DCD.
    pub fn open<P: AsRef<Path>>(
        path: P,
        format: TrajectoryFormat,
        n_atoms: usize,
    ) -> Result<Self, String> {
        let resolved = match format {
            TrajectoryFormat::Auto { has_box } => {
                TrajectoryFormat::from_path(path.as_ref(), has_box)?
            }
            concrete => concrete,
        };
        match resolved {
            TrajectoryFormat::Dcd => Ok(Self::Dcd(DcdReader::open(path)?)),
            TrajectoryFormat::Mdcrd { has_box } => {
                Ok(Self::Mdcrd(MdcrdReader::open(path, n_atoms, has_box)?))
            }
            TrajectoryFormat::Auto { .. } => unreachable!(),
        }
    }

    /// Stream frames matching `range`.
    ///
    /// For DCD trajectories, skipped frames are jumped over in O(1) via `seek_frame`
    /// rather than reading and allocating skipped coordinate records.
    /// Returns an error if `range.stride == 0`.
    pub fn frames(&mut self, range: FrameRange) -> Result<TrajectoryFrames<'_>, String> {
        if range.stride == 0 {
            return Err("stride must be at least 1".to_string());
        }
        match self {
            Self::Dcd(reader) => {
                let n_frames = reader.n_frames();
                let end = range.end.unwrap_or(n_frames).min(n_frames);
                let indices = if range.start >= end {
                    (0..0).step_by(range.stride)
                } else {
                    (range.start..end).step_by(range.stride)
                };
                Ok(TrajectoryFrames::Dcd { reader, indices })
            }
            Self::Mdcrd(reader) => {
                if reader.current_frame() > range.start {
                    reader.rewind()?;
                }
                Ok(TrajectoryFrames::Mdcrd {
                    reader,
                    next_target: range.start,
                    end: range.end,
                    stride: range.stride,
                })
            }
        }
    }
}

/// Iterator over a [`FrameRange`] of a [`TrajectoryReader`]; see [`TrajectoryReader::frames`].
pub enum TrajectoryFrames<'a> {
    Dcd {
        reader: &'a mut DcdReader,
        indices: std::iter::StepBy<std::ops::Range<usize>>,
    },
    Mdcrd {
        reader: &'a mut MdcrdReader,
        next_target: usize,
        end: Option<usize>,
        stride: usize,
    },
}

impl Iterator for TrajectoryFrames<'_> {
    type Item = Result<TrajectoryFrame, String>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Dcd { reader, indices } => {
                let index = indices.next()?;
                Some(reader.read_frame_at_index(index).map(|frame| {
                    let box_lengths = frame.box_lengths();
                    TrajectoryFrame {
                        index: frame.index,
                        positions: frame.positions,
                        box_lengths,
                        unit_cell: frame.unit_cell,
                    }
                }))
            }
            Self::Mdcrd {
                reader,
                next_target,
                end,
                stride,
            } => {
                if let Some(end_frame) = *end {
                    if *next_target >= end_frame {
                        return None;
                    }
                }
                while reader.current_frame() < *next_target {
                    match reader.read_frame() {
                        Ok(Some(_)) => {}
                        Ok(None) => return None,
                        Err(e) => return Some(Err(e)),
                    }
                }
                let index = reader.current_frame();
                match reader.read_frame() {
                    Ok(Some((positions, box_lengths))) => {
                        *next_target = next_target.saturating_add(*stride);
                        Some(Ok(TrajectoryFrame {
                            index,
                            positions,
                            box_lengths,
                            unit_cell: None,
                        }))
                    }
                    Ok(None) => None,
                    Err(e) => Some(Err(e)),
                }
            }
        }
    }
}
