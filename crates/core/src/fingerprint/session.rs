//! A stateful fingerprint calculation over a topology and an optional DCD
//! trajectory: target/binder selections, the fingerprinting direction, and
//! per-frame evaluation.

use std::collections::HashSet;
use std::path::Path;

use super::{compute_fingerprints_from_residues, lj_params_nm_kj, PartnerData, ResidueData};
use crate::amber::prmtop::parse_prmtop;
use crate::topology::{AtomSelection, Topology};
use crate::trajectory::dcd::DcdReader;
use crate::units::{scale_coords, ANGSTROM_TO_NM};

/// Which selection is fingerprinted; the other one is the interaction partner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FingerprintMode {
    #[default]
    Target,
    Binder,
}

/// Per-residue interaction energies (kJ/mol) of the fingerprinted selection.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameFingerprint {
    pub vdw: Vec<f64>,
    pub elec: Vec<f64>,
}

/// Why a [`Session`] operation failed.
#[derive(Debug, Clone, PartialEq)]
pub enum SessionError {
    /// A file could not be opened, read, or seeked.
    Io(String),
    /// The request is invalid for the session's current state.
    Invalid(String),
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(m) | Self::Invalid(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for SessionError {}

/// Fingerprints frames of a trajectory for a target/binder pair of residue
/// selections. Positions go in as Å; fingerprints follow OpenMM conventions
/// (nm, kJ/mol) internally.
pub struct Session {
    topology: Topology,
    /// Per-atom LJ σ (nm) and ε (kJ/mol).
    sigmas: Vec<f64>,
    epsilons: Vec<f64>,
    trajectory: Option<DcdReader>,
    mode: FingerprintMode,
    target_residues: Vec<usize>,
    target: Option<AtomSelection>,
    binder_residues: Vec<usize>,
    binder: Option<AtomSelection>,
}

impl Session {
    /// A session over `topology`, optionally stepping through `trajectory`.
    pub fn new(topology: Topology, trajectory: Option<DcdReader>) -> Self {
        let (sigmas, epsilons) = lj_params_nm_kj(&topology);
        Self {
            topology,
            sigmas,
            epsilons,
            trajectory,
            mode: FingerprintMode::default(),
            target_residues: Vec::new(),
            target: None,
            binder_residues: Vec::new(),
            binder: None,
        }
    }

    /// Read a prmtop and, if given, open a DCD trajectory.
    pub fn open(
        topology_path: impl AsRef<Path>,
        dcd_path: Option<&Path>,
    ) -> Result<Self, SessionError> {
        let topology = parse_prmtop(topology_path)
            .map_err(|e| SessionError::Io(format!("Failed to read topology: {}", e)))?;
        let trajectory = dcd_path
            .map(DcdReader::open)
            .transpose()
            .map_err(|e| SessionError::Io(format!("Failed to open DCD: {}", e)))?;
        Ok(Self::new(topology, trajectory))
    }

    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    pub fn set_target_residues(&mut self, residues: Vec<usize>) -> Result<(), SessionError> {
        let selection = self
            .topology
            .build_selection(&residues)
            .map_err(SessionError::Invalid)?;
        self.target_residues = residues;
        self.target = Some(selection);
        Ok(())
    }

    /// Set the binder residues; they must not overlap the target residues.
    pub fn set_binder_residues(&mut self, residues: Vec<usize>) -> Result<(), SessionError> {
        let target: HashSet<usize> = self.target_residues.iter().copied().collect();
        if let Some(&idx) = residues.iter().find(|r| target.contains(r)) {
            return Err(SessionError::Invalid(format!(
                "Binder and target selections overlap at residue {}",
                idx
            )));
        }
        let selection = self
            .topology
            .build_selection(&residues)
            .map_err(SessionError::Invalid)?;
        self.binder_residues = residues;
        self.binder = Some(selection);
        Ok(())
    }

    pub fn target_residues(&self) -> &[usize] {
        &self.target_residues
    }

    pub fn binder_residues(&self) -> &[usize] {
        &self.binder_residues
    }

    pub fn mode(&self) -> FingerprintMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: FingerprintMode) {
        self.mode = mode;
    }

    /// Residues fingerprinted under the current mode.
    pub fn fingerprint_residues(&self) -> &[usize] {
        match self.mode {
            FingerprintMode::Target => &self.target_residues,
            FingerprintMode::Binder => &self.binder_residues,
        }
    }

    pub fn fingerprint_residue_labels(&self) -> Vec<&str> {
        self.labels(self.fingerprint_residues())
    }

    pub fn target_residue_labels(&self) -> Vec<&str> {
        self.labels(&self.target_residues)
    }

    pub fn binder_residue_labels(&self) -> Vec<&str> {
        self.labels(&self.binder_residues)
    }

    fn labels(&self, residues: &[usize]) -> Vec<&str> {
        let all = self.topology.residue_labels();
        residues
            .iter()
            .filter_map(|&i| all.get(i).map(String::as_str))
            .collect()
    }

    /// Frames in the trajectory (0 without one).
    pub fn n_frames(&self) -> usize {
        self.trajectory.as_ref().map_or(0, DcdReader::n_frames)
    }

    /// Index of the next frame [`Session::next_frame`] will read.
    pub fn current_frame(&self) -> usize {
        self.trajectory.as_ref().map_or(0, DcdReader::current_frame)
    }

    pub fn seek(&mut self, frame: usize) -> Result<(), SessionError> {
        self.trajectory_mut()?
            .seek_frame(frame)
            .map_err(SessionError::Io)
    }

    /// Fingerprint the next trajectory frame; `None` at the end.
    pub fn next_frame(&mut self) -> Result<Option<FrameFingerprint>, SessionError> {
        // Validate before reading so a misconfigured call doesn't consume a frame.
        self.selections()?;
        let frame = self
            .trajectory_mut()?
            .read_frame()
            .map_err(SessionError::Io)?;
        frame
            .map(|(positions, _)| self.compute_frame(&positions))
            .transpose()
    }

    /// Fingerprint one set of positions (Å) under the current mode.
    pub fn compute_frame(
        &self,
        positions_angstrom: &[[f64; 3]],
    ) -> Result<FrameFingerprint, SessionError> {
        if positions_angstrom.len() != self.topology.n_atoms() {
            return Err(SessionError::Invalid(format!(
                "Frame has {} atoms but topology has {}",
                positions_angstrom.len(),
                self.topology.n_atoms()
            )));
        }
        let (fingerprinted, partner) = self.sides()?;

        let positions = scale_coords(positions_angstrom, ANGSTROM_TO_NM);
        let charges = self.topology.charges();
        let residues: Vec<ResidueData> = fingerprinted
            .residue_offsets
            .windows(2)
            .map(|w| {
                ResidueData::from_global_indices(
                    &positions,
                    charges,
                    &self.sigmas,
                    &self.epsilons,
                    &fingerprinted.atom_indices[w[0]..w[1]],
                )
            })
            .collect();
        let partner = PartnerData::new(
            &positions,
            charges,
            &self.sigmas,
            &self.epsilons,
            &partner.atom_indices,
        );

        let (elec, vdw) = compute_fingerprints_from_residues(&residues, &partner);
        Ok(FrameFingerprint { vdw, elec })
    }

    /// `(fingerprinted, partner)` selections under the current mode.
    fn sides(&self) -> Result<(&AtomSelection, &AtomSelection), SessionError> {
        let (target, binder) = self.selections()?;
        Ok(match self.mode {
            FingerprintMode::Target => (target, binder),
            FingerprintMode::Binder => (binder, target),
        })
    }

    fn selections(&self) -> Result<(&AtomSelection, &AtomSelection), SessionError> {
        let target = self
            .target
            .as_ref()
            .ok_or_else(|| SessionError::Invalid("Target selection not set".into()))?;
        // An empty binder has no partner atoms, so treat it as unset.
        let binder = self
            .binder
            .as_ref()
            .filter(|b| !b.atom_indices.is_empty())
            .ok_or_else(|| SessionError::Invalid("Binder selection not set".into()))?;
        Ok((target, binder))
    }

    fn trajectory_mut(&mut self) -> Result<&mut DcdReader, SessionError> {
        self.trajectory
            .as_mut()
            .ok_or_else(|| SessionError::Invalid("No DCD trajectory loaded".into()))
    }
}
