//! A stateful fingerprint calculation over a topology and an optional DCD
//! trajectory: target/binder selections, the fingerprinting direction, and
//! per-frame evaluation.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Mutex;

use super::{compute_fingerprints_precomputed, AtomParams, CsrCellList};
use crate::amber::prmtop::parse_prmtop;
use crate::selection::SubsetSelection;
use crate::topology::{AtomSelection, Topology};
use crate::trajectory::dcd::DcdReader;

/// Which selection is fingerprinted; the other one is the interaction partner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FingerprintMode {
    #[default]
    Target,
    Binder,
}

/// Per-residue interaction energies (kcal/mol) of the fingerprinted selection.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameFingerprint {
    pub vdw: Vec<f64>,
    pub elec: Vec<f64>,
    /// Populated when [`Session::return_residue_names`] is enabled.
    pub residue_labels: Option<Vec<String>>,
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
/// selections (positions and σ in Å, interaction energies and ε in kcal/mol).
pub struct Session {
    topology: Topology,
    /// Per-atom LJ σ (Å) and precomputed √ε (√(kcal/mol)).
    sigmas: Vec<f64>,
    sqrt_eps: Vec<f64>,
    trajectory: Option<DcdReader>,
    mode: FingerprintMode,
    return_residue_names: bool,
    target: Option<AtomSelection>,
    binder: Option<AtomSelection>,
    /// Reusable flat CSR cell list buffers across frames.
    cell_list: Mutex<CsrCellList>,
}

impl Session {
    /// A session over `topology`, optionally stepping through `trajectory`.
    pub fn new(topology: Topology, trajectory: Option<DcdReader>) -> Self {
        let sigmas = topology.sigmas();
        let sqrt_eps = topology
            .epsilons()
            .into_iter()
            .map(|e| if e > 0.0 { e.sqrt() } else { 0.0 })
            .collect();
        Self {
            topology,
            sigmas,
            sqrt_eps,
            trajectory,
            mode: FingerprintMode::default(),
            return_residue_names: false,
            target: None,
            binder: None,
            cell_list: Mutex::new(CsrCellList::default()),
        }
    }

    /// A session over an in-memory `topology`, opening `dcd_path` if given.
    pub fn from_topology(
        topology: Topology,
        dcd_path: Option<&Path>,
    ) -> Result<Self, SessionError> {
        let trajectory = dcd_path
            .map(DcdReader::open)
            .transpose()
            .map_err(|e| SessionError::Io(format!("Failed to open DCD: {}", e)))?;
        Ok(Self::new(topology, trajectory))
    }

    /// Read a prmtop and, if given, open a DCD trajectory.
    pub fn open(
        topology_path: impl AsRef<Path>,
        dcd_path: Option<&Path>,
    ) -> Result<Self, SessionError> {
        let topology = parse_prmtop(topology_path)
            .map_err(|e| SessionError::Io(format!("Failed to read topology: {}", e)))?;
        Self::from_topology(topology, dcd_path)
    }

    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    /// Set the target using a general [`SubsetSelection`], optionally resolving
    /// spatial (`within`) expressions once against setup `coordinates` (Å).
    /// Target atoms must not overlap binder atoms.
    pub fn set_target_selection(
        &mut self,
        selection: &SubsetSelection,
        coordinates: Option<&[[f64; 3]]>,
    ) -> Result<(), SessionError> {
        let resolved = self.resolve_selection(selection, coordinates)?;
        Self::check_disjoint_atoms(&resolved, self.binder.as_ref())?;
        self.target = Some(resolved);
        Ok(())
    }

    /// Set the binder using a general [`SubsetSelection`], optionally resolving
    /// spatial (`within`) expressions once against setup `coordinates` (Å).
    /// Binder atoms must not overlap target atoms.
    pub fn set_binder_selection(
        &mut self,
        selection: &SubsetSelection,
        coordinates: Option<&[[f64; 3]]>,
    ) -> Result<(), SessionError> {
        let resolved = self.resolve_selection(selection, coordinates)?;
        Self::check_disjoint_atoms(&resolved, self.target.as_ref())?;
        self.binder = Some(resolved);
        Ok(())
    }

    /// Set the target residues; their atoms must not overlap the binder selection.
    pub fn set_target_residues(&mut self, residues: Vec<usize>) -> Result<(), SessionError> {
        self.set_target_selection(&SubsetSelection::Residues(residues), None)
    }

    /// Set the binder residues; their atoms must not overlap the target selection.
    pub fn set_binder_residues(&mut self, residues: Vec<usize>) -> Result<(), SessionError> {
        self.set_binder_selection(&SubsetSelection::Residues(residues), None)
    }

    fn resolve_selection(
        &self,
        selection: &SubsetSelection,
        coordinates: Option<&[[f64; 3]]>,
    ) -> Result<AtomSelection, SessionError> {
        if let Some(coords) = coordinates {
            if coords.len() != self.topology.n_atoms() {
                return Err(SessionError::Invalid(format!(
                    "Setup coordinates have {} atoms but topology has {}",
                    coords.len(),
                    self.topology.n_atoms()
                )));
            }
        }
        selection
            .resolve_residue_grouped(&self.topology, coordinates)
            .map_err(|e| SessionError::Invalid(e.to_string()))
    }

    fn check_disjoint_atoms(
        candidate: &AtomSelection,
        other: Option<&AtomSelection>,
    ) -> Result<(), SessionError> {
        let Some(other) = other else {
            return Ok(());
        };
        let other_atoms: HashSet<usize> = other.atom_indices.iter().copied().collect();
        if let Some(&atom_idx) = candidate
            .atom_indices
            .iter()
            .find(|a| other_atoms.contains(a))
        {
            return Err(SessionError::Invalid(format!(
                "Target and binder selections overlap at atom {}",
                atom_idx
            )));
        }
        Ok(())
    }

    pub fn target_residues(&self) -> &[usize] {
        self.target
            .as_ref()
            .map_or(&[], |sel| sel.residue_indices.as_slice())
    }

    pub fn binder_residues(&self) -> &[usize] {
        self.binder
            .as_ref()
            .map_or(&[], |sel| sel.residue_indices.as_slice())
    }

    pub fn mode(&self) -> FingerprintMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: FingerprintMode) {
        self.mode = mode;
    }

    pub fn return_residue_names(&self) -> bool {
        self.return_residue_names
    }

    pub fn set_return_residue_names(&mut self, value: bool) {
        self.return_residue_names = value;
    }

    /// Residues fingerprinted under the current mode.
    pub fn fingerprint_residues(&self) -> &[usize] {
        match self.mode {
            FingerprintMode::Target => self.target_residues(),
            FingerprintMode::Binder => self.binder_residues(),
        }
    }

    pub fn fingerprint_residue_labels(&self) -> Vec<&str> {
        match self.mode {
            FingerprintMode::Target => self.target_residue_labels(),
            FingerprintMode::Binder => self.binder_residue_labels(),
        }
    }

    pub fn target_residue_labels(&self) -> Vec<&str> {
        self.target.as_ref().map_or_else(Vec::new, |sel| {
            sel.residue_labels.iter().map(String::as_str).collect()
        })
    }

    pub fn binder_residue_labels(&self) -> Vec<&str> {
        self.binder.as_ref().map_or_else(Vec::new, |sel| {
            sel.residue_labels.iter().map(String::as_str).collect()
        })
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
    pub fn compute_frame(&self, positions: &[[f64; 3]]) -> Result<FrameFingerprint, SessionError> {
        if positions.len() != self.topology.n_atoms() {
            return Err(SessionError::Invalid(format!(
                "Frame has {} atoms but topology has {}",
                positions.len(),
                self.topology.n_atoms()
            )));
        }
        let (fingerprinted, partner) = self.sides()?;

        let atoms = AtomParams {
            positions,
            charges: self.topology.charges(),
            sigmas: &self.sigmas,
            sqrt_eps: &self.sqrt_eps,
        };
        let mut cell_list = self.cell_list.lock().unwrap_or_else(|e| e.into_inner());
        let (vdw, elec) = compute_fingerprints_precomputed(
            &atoms,
            &fingerprinted.atom_indices,
            &fingerprinted.residue_offsets,
            &partner.atom_indices,
            &mut cell_list,
        );
        let residue_labels = self
            .return_residue_names
            .then(|| fingerprinted.residue_labels.clone());
        Ok(FrameFingerprint {
            vdw,
            elec,
            residue_labels,
        })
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
            .filter(|t| !t.atom_indices.is_empty())
            .ok_or_else(|| SessionError::Invalid("Target selection not set".into()))?;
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
