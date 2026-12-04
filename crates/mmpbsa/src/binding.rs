//! MM-GBSA binding free energy workflow.
//!
//! Implements the 1-trajectory approach:
//!   ΔG_bind = G(complex) - G(receptor) - G(ligand)
//!
//! For each frame, computes MM energy, GB polar solvation, and SA non-polar
//! solvation for the complex, receptor, and ligand subsystems.

use crate::gb_energy::{compute_gb_energy, GbParams};
use crate::mdcrd::MdcrdReader;
use crate::pb_energy::{compute_pb_energy, PbParams};
use crate::sa_energy::{compute_sa_energy, SaParams};
use crate::subsystem::{
    build_complex_subsystem_targets, extract_coords, ComplexSubsystem, CovalentCutWarning,
};
use crate::MmpbsaError;
use rayon::prelude::*;
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;
use rst_core::trajectory::dcd::DcdReader;
use rst_core::wrapping::reimage_frame;
use rst_mm::MmModel;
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

/// Trajectory file format.
#[derive(Debug, Clone)]
pub enum TrajectoryFormat {
    /// AMBER mdcrd (ASCII) format.
    Mdcrd {
        /// Whether the mdcrd file contains box dimensions.
        has_box: bool,
    },
    /// DCD (binary) format. Coordinates are read in Å.
    Dcd,
}

impl TrajectoryFormat {
    /// Select a trajectory format from an optional format name (`"dcd"` or `"mdcrd"`).
    pub fn from_name(format: Option<&str>, has_box: bool) -> Self {
        match format.unwrap_or("mdcrd") {
            "dcd" => Self::Dcd,
            _ => Self::Mdcrd { has_box },
        }
    }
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

/// Trajectory reader and frame-slicing options for [`compute_binding_energy_with_spec`].
#[derive(Debug, Clone)]
pub struct TrajectoryOptions {
    pub format: TrajectoryFormat,
    pub stride: usize,
    pub start_frame: usize,
    pub end_frame: usize,
}

impl Default for TrajectoryOptions {
    fn default() -> Self {
        Self {
            format: TrajectoryFormat::Mdcrd { has_box: false },
            stride: 1,
            start_frame: 0,
            end_frame: usize::MAX,
        }
    }
}

/// Configuration for the binding free energy calculation.
#[derive(Debug, Clone)]
pub struct BindingConfig {
    /// 0-based residue indices for the receptor (used when `receptor_selection` is `None`).
    pub receptor_residues: Vec<usize>,
    /// 0-based residue indices for the ligand (used when `ligand_selection` is `None`).
    pub ligand_residues: Vec<usize>,
    /// Optional general subset selection for the receptor (overrides `receptor_residues`).
    pub receptor_selection: Option<SubsetSelection>,
    /// Optional general subset selection for the ligand (overrides `ligand_residues`).
    pub ligand_selection: Option<SubsetSelection>,
    /// Whether covalent bonds crossing between receptor and ligand are permitted.
    pub allow_covalent_cuts: bool,
    /// Polar solvation method (GB or PB).
    pub solvation_method: SolvationMethod,
    /// SA calculation parameters.
    pub sa_params: SaParams,
    /// Trajectory file format (defaults to Mdcrd without box).
    pub trajectory_format: TrajectoryFormat,
    /// Process every Nth frame. Default: 1 (every frame).
    pub stride: usize,
    /// First frame to process (0-based). Default: 0.
    pub start_frame: usize,
    /// Last frame to process (exclusive). Default: usize::MAX (all frames).
    pub end_frame: usize,
}

impl Default for BindingConfig {
    fn default() -> Self {
        let traj = TrajectoryOptions::default();
        Self {
            receptor_residues: Vec::new(),
            ligand_residues: Vec::new(),
            receptor_selection: None,
            ligand_selection: None,
            allow_covalent_cuts: false,
            solvation_method: SolvationMethod::GB(GbParams::default()),
            sa_params: SaParams::default(),
            trajectory_format: traj.format,
            stride: traj.stride,
            start_frame: traj.start_frame,
            end_frame: traj.end_frame,
        }
    }
}

impl BindingConfig {
    /// Construct a [`BindingConfig`] with general [`SubsetSelection`] selections.
    pub fn with_selections(receptor: SubsetSelection, ligand: SubsetSelection) -> Self {
        Self {
            receptor_selection: Some(receptor),
            ligand_selection: Some(ligand),
            ..Self::default()
        }
    }

    /// Extract the trajectory-independent [`BindingSpec`].
    pub fn spec(&self) -> BindingSpec {
        let receptor = self
            .receptor_selection
            .clone()
            .unwrap_or_else(|| SubsetSelection::Residues(self.receptor_residues.clone()));
        let ligand = self
            .ligand_selection
            .clone()
            .unwrap_or_else(|| SubsetSelection::Residues(self.ligand_residues.clone()));
        BindingSpec {
            receptor,
            ligand,
            allow_covalent_cuts: self.allow_covalent_cuts,
            solvation_method: self.solvation_method.clone(),
            sa_params: self.sa_params.clone(),
        }
    }

    /// Extract the [`TrajectoryOptions`] for streaming trajectory evaluation.
    pub fn trajectory_options(&self) -> TrajectoryOptions {
        TrajectoryOptions {
            format: self.trajectory_format.clone(),
            stride: self.stride,
            start_frame: self.start_frame,
            end_frame: self.end_frame,
        }
    }
}

/// Pre-built MM models for complex, receptor, and ligand topologies.
struct PrebuiltModels {
    complex: MmModel,
    receptor: MmModel,
    ligand: MmModel,
}

/// Compute polar solvation energy for a subsystem using the selected method.
fn compute_polar_energy(top: &Topology, coords: &[[f64; 3]], method: &SolvationMethod) -> f64 {
    match method {
        SolvationMethod::GB(gb_params) => compute_gb_energy(top, coords, gb_params).total,
        SolvationMethod::PB(pb_params) => compute_pb_energy(top, coords, pb_params).total,
    }
}

fn compute_frame_energy(
    complex_top: &Topology,
    receptor_top: &Topology,
    ligand_top: &Topology,
    receptor_atoms: &[usize],
    ligand_atoms: &[usize],
    coords: &[[f64; 3]],
    solvation_method: &SolvationMethod,
    sa_params: &SaParams,
    models: &PrebuiltModels,
) -> FrameEnergy {
    // Extract receptor and ligand coordinates upfront
    let r_coords = extract_coords(coords, receptor_atoms);
    let l_coords = extract_coords(coords, ligand_atoms);

    // Compute all three subsystems in parallel using nested rayon::join
    let (complex_e, (receptor_e, ligand_e)) = rayon::join(
        || {
            let c_mm = models.complex.energy(complex_top, coords);
            let c_polar = compute_polar_energy(complex_top, coords, solvation_method);
            let c_sa = compute_sa_energy(complex_top, coords, sa_params);
            SubsystemEnergy {
                mm: c_mm.total(),
                polar: c_polar,
                sa: c_sa.total,
            }
        },
        || {
            rayon::join(
                || {
                    let r_mm = models.receptor.energy(receptor_top, &r_coords);
                    let r_polar = compute_polar_energy(receptor_top, &r_coords, solvation_method);
                    let r_sa = compute_sa_energy(receptor_top, &r_coords, sa_params);
                    SubsystemEnergy {
                        mm: r_mm.total(),
                        polar: r_polar,
                        sa: r_sa.total,
                    }
                },
                || {
                    let l_mm = models.ligand.energy(ligand_top, &l_coords);
                    let l_polar = compute_polar_energy(ligand_top, &l_coords, solvation_method);
                    let l_sa = compute_sa_energy(ligand_top, &l_coords, sa_params);
                    SubsystemEnergy {
                        mm: l_mm.total(),
                        polar: l_polar,
                        sa: l_sa.total,
                    }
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

/// Process a single frame and log the result.
fn process_frame(
    complex_top: &Topology,
    receptor_top: &Topology,
    ligand_top: &Topology,
    receptor_sel: &rst_core::topology::AtomSelection,
    ligand_sel: &rst_core::topology::AtomSelection,
    coords: &[[f64; 3]],
    solvation_method: &SolvationMethod,
    sa_params: &SaParams,
    frame_index: usize,
    models: &PrebuiltModels,
) -> FrameEnergy {
    let energy = compute_frame_energy(
        complex_top,
        receptor_top,
        ligand_top,
        &receptor_sel.atom_indices,
        &ligand_sel.atom_indices,
        coords,
        solvation_method,
        sa_params,
        models,
    );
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

struct PreparedPipeline {
    sub: ComplexSubsystem,
    receptor_top: Topology,
    ligand_top: Topology,
    models: PrebuiltModels,
}

fn prepare_pipeline(
    complex_top: &Topology,
    spec: &BindingSpec,
    ref_coords: Option<&[[f64; 3]]>,
) -> Result<PreparedPipeline, MmpbsaError> {
    let sub = build_complex_subsystem_targets(
        complex_top,
        &spec.receptor,
        &spec.ligand,
        ref_coords,
        spec.allow_covalent_cuts,
    )?;
    let (receptor_top, ligand_top) = sub.partner_topologies()?;

    log::info!(
        "Complex: {} atoms, Receptor: {} atoms ({} residues), Ligand: {} atoms ({} residues)",
        sub.topology.n_atoms(),
        receptor_top.n_atoms(),
        sub.receptor.residues.len(),
        ligand_top.n_atoms(),
        sub.ligand.residues.len(),
    );

    let models = PrebuiltModels {
        complex: MmModel::new(&sub.topology),
        receptor: MmModel::new(&receptor_top),
        ligand: MmModel::new(&ligand_top),
    };

    Ok(PreparedPipeline {
        sub,
        receptor_top,
        ligand_top,
        models,
    })
}

/// Run the full MM-PBSA/GBSA binding free energy calculation over a trajectory
/// from decoupled [`BindingSpec`] and [`TrajectoryOptions`].
pub fn compute_binding_energy_with_spec(
    complex_top: &Topology,
    trajectory_path: &Path,
    spec: &BindingSpec,
    traj: &TrajectoryOptions,
) -> Result<BindingResult, MmpbsaError> {
    let stride = traj.stride.max(1);
    let start_frame = traj.start_frame;
    let end_frame = traj.end_frame;

    const BATCH_SIZE: usize = 64;
    let mut pipeline: Option<PreparedPipeline> = None;
    let mut frames: Vec<FrameEnergy> = Vec::new();
    let mut last_frame_coords: Vec<[f64; 3]> = Vec::new();
    let mut global_frame_idx: usize = 0;

    let process_batch =
        |batch: &[Vec<[f64; 3]>], start_idx: usize, pipe: &PreparedPipeline| -> Vec<FrameEnergy> {
            let n_threads = rayon::current_num_threads();
            if batch.len() >= n_threads {
                batch
                    .par_iter()
                    .enumerate()
                    .map(|(idx, coords)| {
                        process_frame(
                            &pipe.sub.topology,
                            &pipe.receptor_top,
                            &pipe.ligand_top,
                            &pipe.sub.receptor.sel,
                            &pipe.sub.ligand.sel,
                            coords,
                            &spec.solvation_method,
                            &spec.sa_params,
                            start_idx + idx,
                            &pipe.models,
                        )
                    })
                    .collect()
            } else {
                let mut results = Vec::with_capacity(batch.len());
                for (idx, coords) in batch.iter().enumerate() {
                    results.push(process_frame(
                        &pipe.sub.topology,
                        &pipe.receptor_top,
                        &pipe.ligand_top,
                        &pipe.sub.receptor.sel,
                        &pipe.sub.ligand.sel,
                        coords,
                        &spec.solvation_method,
                        &spec.sa_params,
                        start_idx + idx,
                        &pipe.models,
                    ));
                }
                results
            }
        };

    let mut ingest_frame = |raw_coords: Vec<[f64; 3]>,
                            box_dims: Option<[f64; 3]>,
                            batch: &mut Vec<Vec<[f64; 3]>>|
     -> Result<(), MmpbsaError> {
        if pipeline.is_none() {
            let init_coords: std::borrow::Cow<'_, [[f64; 3]]> = match box_dims {
                Some(b) if raw_coords.len() == complex_top.n_atoms() => {
                    let mut reimaged = raw_coords.clone();
                    reimage_frame(&mut reimaged, complex_top.bonds(), b);
                    std::borrow::Cow::Owned(reimaged)
                }
                _ => std::borrow::Cow::Borrowed(&raw_coords),
            };
            pipeline = Some(prepare_pipeline(complex_top, spec, Some(&init_coords))?);
        }
        let pipe = pipeline.as_ref().unwrap();
        let mut coords = pipe.sub.extract_frame_coords(&raw_coords)?;
        if let Some(box_dims) = box_dims {
            reimage_frame(&mut coords, pipe.sub.topology.bonds(), box_dims);
        }
        last_frame_coords = coords.clone();
        batch.push(coords);

        if batch.len() >= BATCH_SIZE {
            let batch_results = process_batch(batch, global_frame_idx, pipe);
            global_frame_idx += batch.len();
            frames.extend(batch_results);
            batch.clear();
        }
        Ok(())
    };

    let mut batch: Vec<Vec<[f64; 3]>> = Vec::with_capacity(BATCH_SIZE);
    match &traj.format {
        TrajectoryFormat::Mdcrd { has_box } => {
            let mut reader = MdcrdReader::open(trajectory_path, complex_top.n_atoms(), *has_box)
                .map_err(MmpbsaError::TrajectoryIo)?;
            let mut frame_idx: usize = 0;
            while let Some((coords, box_dims)) =
                reader.read_frame().map_err(MmpbsaError::TrajectoryIo)?
            {
                if frame_idx >= end_frame {
                    break;
                }
                if frame_idx >= start_frame && (frame_idx - start_frame).is_multiple_of(stride) {
                    ingest_frame(coords, box_dims, &mut batch)?;
                }
                frame_idx += 1;
            }
        }
        TrajectoryFormat::Dcd => {
            let mut reader = DcdReader::open(trajectory_path).map_err(MmpbsaError::TrajectoryIo)?;
            let mut frame_idx: usize = 0;
            while let Some((coords, box_info)) =
                reader.read_frame().map_err(MmpbsaError::TrajectoryIo)?
            {
                if frame_idx >= end_frame {
                    break;
                }
                if frame_idx >= start_frame && (frame_idx - start_frame).is_multiple_of(stride) {
                    let box_dims = box_info.map(|b| [b[0], b[1], b[2]]);
                    ingest_frame(coords, box_dims, &mut batch)?;
                }
                frame_idx += 1;
            }
        }
    }

    if !batch.is_empty() {
        let pipe = pipeline.as_ref().unwrap();
        let batch_results = process_batch(&batch, global_frame_idx, pipe);
        frames.extend(batch_results);
    }

    if pipeline.is_none() {
        let _ = prepare_pipeline(complex_top, spec, None)?;
    }

    log::info!(
        "Processed {} frames in batches of {} (start={}, end={}, stride={})",
        frames.len(),
        BATCH_SIZE,
        start_frame,
        end_frame,
        stride,
    );

    if frames.is_empty() {
        return Err(MmpbsaError::EmptyTrajectory);
    }

    // Compute statistics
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

    let warnings = pipeline
        .as_ref()
        .map(|p| p.sub.warnings.clone())
        .unwrap_or_default();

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
        warnings,
    })
}

/// Run the full MM-GBSA binding free energy calculation over a trajectory.
pub fn compute_binding_energy(
    complex_top: &Topology,
    trajectory_path: &Path,
    config: &BindingConfig,
) -> Result<BindingResult, MmpbsaError> {
    compute_binding_energy_with_spec(
        complex_top,
        trajectory_path,
        &config.spec(),
        &config.trajectory_options(),
    )
}

/// Compute binding energy for a single frame from a [`BindingSpec`].
pub fn compute_binding_energy_single_frame_spec(
    complex_top: &Topology,
    coords: &[[f64; 3]],
    spec: &BindingSpec,
) -> Result<FrameEnergy, MmpbsaError> {
    let pipe = prepare_pipeline(complex_top, spec, Some(coords))?;
    let complex_coords = pipe.sub.extract_frame_coords(coords)?;

    let mut frame = compute_frame_energy(
        &pipe.sub.topology,
        &pipe.receptor_top,
        &pipe.ligand_top,
        &pipe.sub.receptor.sel.atom_indices,
        &pipe.sub.ligand.sel.atom_indices,
        &complex_coords,
        &spec.solvation_method,
        &spec.sa_params,
        &pipe.models,
    );
    frame.warnings = pipe.sub.warnings;
    Ok(frame)
}

/// Compute binding energy for a single frame from pre-loaded coordinates.
///
/// Useful when coordinates are already in memory (e.g., from DCD or inpcrd).
pub fn compute_binding_energy_single_frame(
    complex_top: &Topology,
    coords: &[[f64; 3]],
    config: &BindingConfig,
) -> Result<FrameEnergy, MmpbsaError> {
    compute_binding_energy_single_frame_spec(complex_top, coords, &config.spec())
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
        let mut reader =
            MdcrdReader::open(mdcrd_path, top.n_atoms(), false).expect("Failed to open mdcrd");
        let (coords, _box_dims) = reader
            .read_frame()
            .expect("Failed to read frame")
            .expect("No frames");

        // Ras = residues 0..165, Raf = residues 166..end (approximate split)
        // For testing, just use a small split
        let receptor_residues: Vec<usize> = (0..166).collect();
        let ligand_residues: Vec<usize> = (166..top.n_residues()).collect();

        let config = BindingConfig {
            receptor_residues,
            ligand_residues,
            solvation_method: SolvationMethod::GB(GbParams {
                model: GbModel::ObcI,
                salt_concentration: 0.15,
                ..GbParams::default()
            }),
            sa_params: SaParams::default(),
            trajectory_format: TrajectoryFormat::Mdcrd { has_box: false },
            stride: 1,
            start_frame: 0,
            end_frame: usize::MAX,
            ..BindingConfig::default()
        };

        let result = compute_binding_energy_single_frame(&top, &coords, &config)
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
