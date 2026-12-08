//! MM-GBSA binding free energy workflow.
//!
//! Implements the 1-trajectory approach:
//!   ΔG_bind = G(complex) - G(receptor) - G(ligand)
//!
//! For each frame, computes MM energy, GB polar solvation, and SA non-polar
//! solvation for the complex, receptor, and ligand subsystems.

use crate::decomposition::{decompose_from_inputs, DecompositionResult, FrameDecompositionInputs};
use crate::gb_energy::{
    compute_born_radii, compute_gb_energy, compute_gb_per_atom_from_radii, GbParams,
};
use crate::pb_energy::{compute_pb_energy, PbParams};
use crate::sa_energy::{compute_sa_energy_with_model, SaEnergy, SaParams};
use crate::subsystem::{
    build_complex_subsystem_targets, extract_coords, ComplexLayout, CovalentCutWarning,
};
use crate::MmpbsaError;
use rayon::prelude::*;
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;
pub use rst_core::trajectory::TrajectoryFormat;
use rst_core::trajectory::{FrameRange, TrajectoryReader};
use rst_core::wrapping::reimage_frame;
use rst_mm::MmModel;
use rst_sasa::{SasaConfig, SasaModel};
use std::path::Path;

/// Solvation method selection for polar solvation energy.
#[derive(Debug, Clone)]
pub enum SolvationMethod {
    /// Generalized Born (fast, approximate).
    GB(GbParams),
    /// Poisson-Boltzmann (slower, more accurate).
    PB(PbParams),
}

/// Energy components for a single subsystem in one frame.
#[derive(Debug, Clone, Default)]
pub struct SubsystemEnergy {
    pub mm: f64,
    pub polar: f64,
    pub sa: f64,
}

impl SubsystemEnergy {
    pub fn total(&self) -> f64 {
        self.mm + self.polar + self.sa
    }
}

/// Per-frame binding energy decomposition.
#[derive(Debug, Clone, Default)]
pub struct FrameEnergy {
    pub complex: SubsystemEnergy,
    pub receptor: SubsystemEnergy,
    pub ligand: SubsystemEnergy,
    pub delta_mm: f64,
    pub delta_polar: f64,
    pub delta_sa: f64,
    pub delta_total: f64,
    pub warnings: Vec<CovalentCutWarning>,
}

/// Summary statistics for binding energy over multiple frames.
#[derive(Debug, Clone)]
pub struct BindingResult {
    pub frames: Vec<FrameEnergy>,
    pub mean_delta_mm: f64,
    pub mean_delta_polar: f64,
    pub mean_delta_sa: f64,
    pub mean_delta_total: f64,
    pub std_delta_total: f64,
    pub std_delta_mm: f64,
    pub std_delta_polar: f64,
    pub std_delta_sa: f64,
    /// Standard error of the mean for delta_total.
    pub sem_delta_total: f64,
    /// Coordinates from the last trajectory frame (Angstroms), retained so
    /// callers can run follow-up analyses (e.g. decomposition) without
    /// re-reading the trajectory.
    pub last_frame_coords: Vec<[f64; 3]>,
    pub warnings: Vec<CovalentCutWarning>,
}

/// Physical binding model specification (independent of trajectory reader settings).
#[derive(Debug, Clone)]
pub struct BindingSpec {
    pub receptor: SubsetSelection,
    pub ligand: SubsetSelection,
    pub allow_covalent_cuts: bool,
    pub solvation_method: SolvationMethod,
    pub sa_params: SaParams,
}

impl BindingSpec {
    /// Construct a [`BindingSpec`] with default GB and SA parameters.
    pub fn new(receptor: SubsetSelection, ligand: SubsetSelection) -> Self {
        Self {
            receptor,
            ligand,
            allow_covalent_cuts: false,
            solvation_method: SolvationMethod::GB(GbParams::default()),
            sa_params: SaParams::default(),
        }
    }

    /// Construct a [`BindingSpec`] from 0-based receptor and ligand residue indices
    /// with default GB and SA parameters.
    pub fn from_residues(receptor: impl Into<Vec<usize>>, ligand: impl Into<Vec<usize>>) -> Self {
        Self::new(
            SubsetSelection::Residues(receptor.into()),
            SubsetSelection::Residues(ligand.into()),
        )
    }
}

/// Trajectory reader and frame-slicing options for [`compute_binding_energy`] and
/// [`BindingModel::evaluate_trajectory`].
#[derive(Debug, Clone, Default)]
pub struct TrajectoryOptions {
    /// Trajectory format (`Auto` infers from `trajectory_path`).
    pub format: TrajectoryFormat,
    /// Which frames to evaluate (`start..end`, every `stride`-th frame).
    pub range: FrameRange,
}

/// Prebuilt topology, MM, and SASA evaluators for a single subsystem
/// (complex, receptor, or ligand).
struct PreparedSubsystem {
    topology: Topology,
    mm: MmModel,
    sasa: SasaModel,
}

impl PreparedSubsystem {
    fn new(topology: Topology, sasa_cfg: SasaConfig) -> Self {
        let mm = MmModel::new(&topology);
        let sasa = SasaModel::from_radii(topology.radii(), sasa_cfg);
        Self { topology, mm, sasa }
    }

    fn evaluate(
        &self,
        coords: &[[f64; 3]],
        solvation_method: &SolvationMethod,
        sa_params: &SaParams,
    ) -> SubsystemEnergy {
        let mm = self.mm.energy(&self.topology, coords);
        let polar = compute_polar_energy(&self.topology, coords, solvation_method);
        let sa = self.compute_sa(coords, sa_params);
        SubsystemEnergy {
            mm: mm.total(),
            polar,
            sa: sa.total,
        }
    }

    fn compute_gb_per_atom(&self, coords: &[[f64; 3]], gb_params: &GbParams) -> Vec<f64> {
        let born_radii = compute_born_radii(&self.topology, coords, gb_params);
        compute_gb_per_atom_from_radii(&self.topology, coords, gb_params, &born_radii)
    }

    fn compute_sa(&self, coords: &[[f64; 3]], sa_params: &SaParams) -> SaEnergy {
        compute_sa_energy_with_model(&self.sasa, coords, sa_params)
    }
}

/// Prepared MM-PBSA/GBSA binding model.
///
/// Owns the stripped complex, receptor, and ligand [`Topology`] instances along
/// with prebuilt [`MmModel`] and [`SasaModel`] evaluators so single-frame
/// evaluation, trajectory evaluation, and per-residue decomposition share the
/// same prepared subsystems without rebuilding them per frame.
pub struct BindingModel {
    layout: ComplexLayout,
    source_residue_labels: Vec<String>,
    complex: PreparedSubsystem,
    receptor: PreparedSubsystem,
    ligand: PreparedSubsystem,
    solvation_method: SolvationMethod,
    sa_params: SaParams,
}

impl BindingModel {
    /// Prepare a binding model from `complex_top`, `spec`, and optional
    /// reference coordinates (used when `spec.receptor` or `spec.ligand`
    /// contains coordinate-dependent selections such as `within`).
    pub fn new(
        complex_top: &Topology,
        spec: &BindingSpec,
        ref_coords: Option<&[[f64; 3]]>,
    ) -> Result<Self, MmpbsaError> {
        let (complex_sub_top, receptor_top, ligand_top, layout) = build_complex_subsystem_targets(
            complex_top,
            &spec.receptor,
            &spec.ligand,
            ref_coords,
            spec.allow_covalent_cuts,
        )?
        .into_parts()?;

        log::info!(
            "Complex: {} atoms, Receptor: {} atoms ({} residues), Ligand: {} atoms ({} residues)",
            complex_sub_top.n_atoms(),
            receptor_top.n_atoms(),
            layout.receptor.residues.len(),
            ligand_top.n_atoms(),
            layout.ligand.residues.len(),
        );

        let sasa_cfg = spec.sa_params.sasa_config();
        let complex = PreparedSubsystem::new(complex_sub_top, sasa_cfg);
        let receptor = PreparedSubsystem::new(receptor_top, sasa_cfg);
        let ligand = PreparedSubsystem::new(ligand_top, sasa_cfg);

        Ok(Self {
            layout,
            source_residue_labels: complex_top.residue_labels().to_vec(),
            complex,
            receptor,
            ligand,
            solvation_method: spec.solvation_method.clone(),
            sa_params: spec.sa_params.clone(),
        })
    }

    /// Stripped complex topology (solute atoms only).
    pub fn complex_topology(&self) -> &Topology {
        &self.complex.topology
    }

    /// Stripped receptor topology.
    pub fn receptor_topology(&self) -> &Topology {
        &self.receptor.topology
    }

    /// Stripped ligand topology.
    pub fn ligand_topology(&self) -> &Topology {
        &self.ligand.topology
    }

    /// Covalent-cut boundary warnings emitted during subsystem construction.
    pub fn warnings(&self) -> &[CovalentCutWarning] {
        &self.layout.warnings
    }

    /// Evaluate binding energy for a single frame.
    ///
    /// Accepts either full-topology coordinates or pre-sliced complex coordinates.
    pub fn evaluate_frame(&self, coords: &[[f64; 3]]) -> Result<FrameEnergy, MmpbsaError> {
        let complex_coords = self.layout.extract_frame_coords(coords)?;
        let mut frame = self.evaluate_complex_coords(&complex_coords);
        frame.warnings = self.layout.warnings.clone();
        Ok(frame)
    }

    /// Compute per-residue GB/SA decomposition for a single frame.
    ///
    /// Returns [`MmpbsaError::DecompositionRequiresGb`] if this model is
    /// configured with PB solvation.
    pub fn decompose_frame(&self, coords: &[[f64; 3]]) -> Result<DecompositionResult, MmpbsaError> {
        let gb_params = match &self.solvation_method {
            SolvationMethod::GB(gb) => gb,
            SolvationMethod::PB(_) => return Err(MmpbsaError::DecompositionRequiresGb),
        };

        let complex_coords = self.layout.extract_frame_coords(coords)?;
        let rec_coords = extract_coords(&complex_coords, &self.layout.receptor.sel.atom_indices);
        let lig_coords = extract_coords(&complex_coords, &self.layout.ligand.sel.atom_indices);

        let inputs = FrameDecompositionInputs {
            complex_top: &self.complex.topology,
            complex_mm: &self.complex.mm,
            complex_coords: &complex_coords,
            complex_gb_per_atom: self.complex.compute_gb_per_atom(&complex_coords, gb_params),
            receptor_gb_per_atom: self.receptor.compute_gb_per_atom(&rec_coords, gb_params),
            ligand_gb_per_atom: self.ligand.compute_gb_per_atom(&lig_coords, gb_params),
            complex_sa: self.complex.compute_sa(&complex_coords, &self.sa_params),
            receptor_sa: self.receptor.compute_sa(&rec_coords, &self.sa_params),
            ligand_sa: self.ligand.compute_sa(&lig_coords, &self.sa_params),
            receptor: &self.layout.receptor,
            ligand: &self.layout.ligand,
            source_residue_labels: &self.source_residue_labels,
            sa_params: &self.sa_params,
            warnings: &self.layout.warnings,
        };
        Ok(decompose_from_inputs(inputs))
    }

    fn evaluate_complex_coords(&self, complex_coords: &[[f64; 3]]) -> FrameEnergy {
        let r_coords = extract_coords(complex_coords, &self.layout.receptor.sel.atom_indices);
        let l_coords = extract_coords(complex_coords, &self.layout.ligand.sel.atom_indices);

        let (complex_e, (receptor_e, ligand_e)) = rayon::join(
            || {
                self.complex
                    .evaluate(complex_coords, &self.solvation_method, &self.sa_params)
            },
            || {
                rayon::join(
                    || {
                        self.receptor
                            .evaluate(&r_coords, &self.solvation_method, &self.sa_params)
                    },
                    || {
                        self.ligand
                            .evaluate(&l_coords, &self.solvation_method, &self.sa_params)
                    },
                )
            },
        );

        let delta_mm = complex_e.mm - receptor_e.mm - ligand_e.mm;
        let delta_polar = complex_e.polar - receptor_e.polar - ligand_e.polar;
        let delta_sa = complex_e.sa - receptor_e.sa - ligand_e.sa;
        let delta_total = delta_mm + delta_polar + delta_sa;

        FrameEnergy {
            complex: complex_e,
            receptor: receptor_e,
            ligand: ligand_e,
            delta_mm,
            delta_polar,
            delta_sa,
            delta_total,
            warnings: Vec::new(),
        }
    }

    fn process_frame(&self, complex_coords: &[[f64; 3]], frame_index: usize) -> FrameEnergy {
        let energy = self.evaluate_complex_coords(complex_coords);
        log::debug!(
            "Frame {}: ΔG = {:.2} (ΔMM={:.2}, ΔPolar={:.2}, ΔSA={:.2})",
            frame_index + 1,
            energy.delta_total,
            energy.delta_mm,
            energy.delta_polar,
            energy.delta_sa,
        );
        energy
    }

    fn process_batch(&self, batch: &[Vec<[f64; 3]>], start_idx: usize) -> Vec<FrameEnergy> {
        let n_threads = rayon::current_num_threads();
        if batch.len() >= n_threads {
            batch
                .par_iter()
                .enumerate()
                .map(|(idx, coords)| self.process_frame(coords, start_idx + idx))
                .collect()
        } else {
            let mut results = Vec::with_capacity(batch.len());
            for (idx, coords) in batch.iter().enumerate() {
                results.push(self.process_frame(coords, start_idx + idx));
            }
            results
        }
    }

    /// Evaluate binding energy over a trajectory file using this prepared model.
    pub fn evaluate_trajectory(
        &self,
        trajectory_path: &Path,
        traj: &TrajectoryOptions,
    ) -> Result<BindingResult, MmpbsaError> {
        let range = FrameRange {
            stride: traj.range.stride.max(1),
            ..traj.range
        };
        let mut reader =
            TrajectoryReader::open(trajectory_path, traj.format, self.layout.source_n_atoms)
                .map_err(MmpbsaError::TrajectoryIo)?;
        let iter = reader
            .frames(range)
            .map_err(MmpbsaError::TrajectoryIo)?
            .map(|r| {
                r.map(|f| (f.positions, f.box_lengths))
                    .map_err(MmpbsaError::TrajectoryIo)
            });
        self.evaluate_frame_stream(iter, range)
    }

    fn evaluate_frame_stream<I>(
        &self,
        frames_iter: I,
        range: FrameRange,
    ) -> Result<BindingResult, MmpbsaError>
    where
        I: Iterator<Item = Result<(Vec<[f64; 3]>, Option<[f64; 3]>), MmpbsaError>>,
    {
        const BATCH_SIZE: usize = 64;
        let mut frames: Vec<FrameEnergy> = Vec::new();
        let mut last_frame_coords: Vec<[f64; 3]> = Vec::new();
        let mut global_frame_idx: usize = 0;
        let mut batch: Vec<Vec<[f64; 3]>> = Vec::with_capacity(BATCH_SIZE);

        for item in frames_iter {
            let (raw_coords, box_dims) = item?;
            let mut coords = self.layout.extract_frame_coords(&raw_coords)?;
            if let Some(box_dims) = box_dims {
                reimage_frame(&mut coords, self.complex.topology.bonds(), box_dims);
            }
            last_frame_coords = coords.clone();
            batch.push(coords);

            if batch.len() >= BATCH_SIZE {
                let batch_results = self.process_batch(&batch, global_frame_idx);
                global_frame_idx += batch.len();
                frames.extend(batch_results);
                batch.clear();
            }
        }

        if !batch.is_empty() {
            let batch_results = self.process_batch(&batch, global_frame_idx);
            frames.extend(batch_results);
        }

        log::info!(
            "Processed {} frames in batches of {} (start={}, end={:?}, stride={})",
            frames.len(),
            BATCH_SIZE,
            range.start,
            range.end,
            range.stride,
        );

        if frames.is_empty() {
            return Err(MmpbsaError::EmptyTrajectory);
        }

        let n = frames.len() as f64;
        let mean_delta_mm: f64 = frames.iter().map(|f| f.delta_mm).sum::<f64>() / n;
        let mean_delta_polar: f64 = frames.iter().map(|f| f.delta_polar).sum::<f64>() / n;
        let mean_delta_sa: f64 = frames.iter().map(|f| f.delta_sa).sum::<f64>() / n;
        let mean_delta_total: f64 = frames.iter().map(|f| f.delta_total).sum::<f64>() / n;

        let sample_std = |values: &[f64], mean: f64| -> f64 {
            if values.len() <= 1 {
                return 0.0;
            }
            let n_minus_1 = (values.len() - 1) as f64;
            let variance: f64 = values.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n_minus_1;
            variance.sqrt()
        };

        let delta_totals: Vec<f64> = frames.iter().map(|f| f.delta_total).collect();
        let delta_mms: Vec<f64> = frames.iter().map(|f| f.delta_mm).collect();
        let delta_polars: Vec<f64> = frames.iter().map(|f| f.delta_polar).collect();
        let delta_sas: Vec<f64> = frames.iter().map(|f| f.delta_sa).collect();

        let std_delta_total = sample_std(&delta_totals, mean_delta_total);
        let std_delta_mm = sample_std(&delta_mms, mean_delta_mm);
        let std_delta_polar = sample_std(&delta_polars, mean_delta_polar);
        let std_delta_sa = sample_std(&delta_sas, mean_delta_sa);
        let sem_delta_total = std_delta_total / n.sqrt();

        Ok(BindingResult {
            frames,
            mean_delta_mm,
            mean_delta_polar,
            mean_delta_sa,
            mean_delta_total,
            std_delta_total,
            std_delta_mm,
            std_delta_polar,
            std_delta_sa,
            sem_delta_total,
            last_frame_coords,
            warnings: self.layout.warnings.clone(),
        })
    }
}

/// Compute polar solvation energy for a subsystem using the selected method.
fn compute_polar_energy(top: &Topology, coords: &[[f64; 3]], method: &SolvationMethod) -> f64 {
    match method {
        SolvationMethod::GB(gb_params) => compute_gb_energy(top, coords, gb_params).total,
        SolvationMethod::PB(pb_params) => compute_pb_energy(top, coords, pb_params).total,
    }
}

/// Run the full MM-PBSA/GBSA binding free energy calculation over a trajectory
/// from [`BindingSpec`] and [`TrajectoryOptions`].
pub fn compute_binding_energy(
    complex_top: &Topology,
    trajectory_path: &Path,
    spec: &BindingSpec,
    traj: &TrajectoryOptions,
) -> Result<BindingResult, MmpbsaError> {
    let range = FrameRange {
        stride: traj.range.stride.max(1),
        ..traj.range
    };

    let mut reader = TrajectoryReader::open(trajectory_path, traj.format, complex_top.n_atoms())
        .map_err(MmpbsaError::TrajectoryIo)?;
    let mut iter = reader
        .frames(range)
        .map_err(MmpbsaError::TrajectoryIo)?
        .map(|r| {
            r.map(|f| (f.positions, f.box_lengths))
                .map_err(MmpbsaError::TrajectoryIo)
        });

    let Some(first_res) = iter.next() else {
        let _ = BindingModel::new(complex_top, spec, None)?;
        return Err(MmpbsaError::EmptyTrajectory);
    };
    let (first_coords, first_box) = first_res?;

    let init_coords: std::borrow::Cow<'_, [[f64; 3]]> = match first_box {
        Some(b) if first_coords.len() == complex_top.n_atoms() => {
            let mut reimaged = first_coords.clone();
            reimage_frame(&mut reimaged, complex_top.bonds(), b);
            std::borrow::Cow::Owned(reimaged)
        }
        _ => std::borrow::Cow::Borrowed(&first_coords),
    };
    let model = BindingModel::new(complex_top, spec, Some(&init_coords))?;
    let chained = std::iter::once(Ok((first_coords, first_box))).chain(iter);
    model.evaluate_frame_stream(chained, range)
}

/// Compute binding energy for a single frame from a [`BindingSpec`].
pub fn compute_binding_energy_single_frame(
    complex_top: &Topology,
    coords: &[[f64; 3]],
    spec: &BindingSpec,
) -> Result<FrameEnergy, MmpbsaError> {
    let model = BindingModel::new(complex_top, spec, Some(coords))?;
    model.evaluate_frame(coords)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gb_energy::GbModel;

    #[test]
    fn test_binding_energy_single_frame() {
        let prmtop_path = "/Users/msinclair/testing_grounds/mmpbsa/tutorial_files/ras-raf.prmtop";
        let mdcrd_path =
            "/Users/msinclair/testing_grounds/mmpbsa/tutorial_files/_MMPBSA_complex.mdcrd.0";
        if !Path::new(prmtop_path).exists() || !Path::new(mdcrd_path).exists() {
            return;
        }

        let top =
            rst_core::amber::prmtop::parse_prmtop(prmtop_path).expect("Failed to parse prmtop");

        // Read first frame
        let mut reader = rst_core::trajectory::MdcrdReader::open(mdcrd_path, top.n_atoms(), false)
            .expect("Failed to open mdcrd");
        let (coords, _box_dims) = reader
            .read_frame()
            .expect("Failed to read frame")
            .expect("No frames");

        // Ras = residues 0..165, Raf = residues 166..end (approximate split)
        // For testing, just use a small split
        let receptor_residues: Vec<usize> = (0..166).collect();
        let ligand_residues: Vec<usize> = (166..top.n_residues()).collect();

        let spec = BindingSpec {
            solvation_method: SolvationMethod::GB(GbParams {
                model: GbModel::ObcI,
                salt_concentration: 0.15,
                ..GbParams::default()
            }),
            ..BindingSpec::from_residues(receptor_residues, ligand_residues)
        };

        let result = compute_binding_energy_single_frame(&top, &coords, &spec)
            .expect("Failed to compute binding energy");

        // Sanity checks: delta values should be finite and in a reasonable range
        assert!(result.delta_total.is_finite(), "Total energy is not finite");
        assert!(result.delta_mm.is_finite(), "MM energy is not finite");
        assert!(result.delta_polar.is_finite(), "Polar energy is not finite");
        assert!(result.delta_sa.is_finite(), "SA energy is not finite");

        // SA should be negative (buried surface upon binding)
        assert!(
            result.delta_sa <= 0.0,
            "ΔSA should be ≤ 0 (buried surface), got {}",
            result.delta_sa
        );

        println!(
            "ΔG = {:.2} kcal/mol (ΔMM={:.2}, ΔPolar={:.2}, ΔSA={:.2})",
            result.delta_total, result.delta_mm, result.delta_polar, result.delta_sa
        );
    }
}
