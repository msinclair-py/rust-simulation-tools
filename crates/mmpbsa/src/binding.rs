//! MM-GBSA binding free energy workflow.
//!
//! Implements the 1-trajectory approach:
//!   ΔG_bind = G(complex) - G(receptor) - G(ligand)
//!
//! For each frame, computes MM energy, GB polar solvation, and SA non-polar
//! solvation for the complex, receptor, and ligand subsystems.

use crate::decomposition::{decompose_from_inputs, DecompositionResult, FrameDecompositionInputs};
use crate::gb_energy::GbParams;
use crate::mm_energy::{compute_partitioned_mm_energy, PartnerCmapInputs, SubsystemCmapInput};
use crate::pb_energy::{compute_pb_energy, compute_pb_per_atom_and_total, PbParams};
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
use rst_mm::gb::GbEvaluator;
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

impl From<GbParams> for SolvationMethod {
    fn from(params: GbParams) -> Self {
        Self::GB(params)
    }
}

impl From<&GbParams> for SolvationMethod {
    fn from(params: &GbParams) -> Self {
        Self::GB(params.clone())
    }
}

impl From<PbParams> for SolvationMethod {
    fn from(params: PbParams) -> Self {
        Self::PB(params)
    }
}

impl From<&PbParams> for SolvationMethod {
    fn from(params: &PbParams) -> Self {
        Self::PB(params.clone())
    }
}

impl From<&SolvationMethod> for SolvationMethod {
    fn from(method: &SolvationMethod) -> Self {
        method.clone()
    }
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

/// Whether multi-frame trajectory batches should run frames in parallel via Rayon.
///
/// PB solves already use internal Rayon parallelism over z-slabs and allocate
/// large 3D f64 grids, so running multiple PB frames concurrently causes nested
/// thread oversubscription and multiplies peak memory by the thread count.
pub(crate) fn should_parallelize_frames(
    solvation_method: &SolvationMethod,
    batch_len: usize,
) -> bool {
    if matches!(solvation_method, SolvationMethod::PB(_)) {
        return false;
    }
    batch_len >= rayon::current_num_threads()
}

/// Precomputed polar-solvation evaluator for a [`PreparedSubsystem`].
enum PreparedPolar {
    Gb(Box<GbEvaluator>),
    Pb(PbParams),
}

/// Prebuilt topology, MM, polar-solvation, and SASA evaluators for a single subsystem
/// (complex, receptor, or ligand).
struct PreparedSubsystem {
    topology: Topology,
    mm: Option<MmModel>,
    polar: PreparedPolar,
    sasa: SasaModel,
}

impl PreparedSubsystem {
    fn new(
        topology: Topology,
        solvation_method: &SolvationMethod,
        sasa_cfg: SasaConfig,
        build_mm: bool,
    ) -> Self {
        let mm = build_mm.then(|| MmModel::new(&topology));
        let polar = match solvation_method {
            SolvationMethod::GB(gb_params) => {
                PreparedPolar::Gb(Box::new(GbEvaluator::new(&topology, gb_params.clone())))
            }
            SolvationMethod::PB(pb_params) => PreparedPolar::Pb(pb_params.clone()),
        };
        let sasa = SasaModel::from_radii(topology.radii(), sasa_cfg);
        Self {
            topology,
            mm,
            polar,
            sasa,
        }
    }

    fn mm_model(&self) -> &MmModel {
        self.mm
            .as_ref()
            .expect("MmModel not built for this subsystem")
    }

    fn evaluate_polar(&self, coords: &[[f64; 3]]) -> f64 {
        match &self.polar {
            PreparedPolar::Gb(gb) => gb.energy(coords).total,
            PreparedPolar::Pb(pb_params) => {
                compute_pb_energy(&self.topology, coords, pb_params).total
            }
        }
    }

    fn evaluate(
        &self,
        coords: &[[f64; 3]],
        _solvation_method: &SolvationMethod,
        sa_params: &SaParams,
    ) -> SubsystemEnergy {
        let mm = self.mm_model().energy(&self.topology, coords);
        let polar = self.evaluate_polar(coords);
        let sa = self.compute_sa(coords, sa_params);
        SubsystemEnergy {
            mm: mm.total(),
            polar,
            sa: sa.total,
        }
    }

    fn evaluate_solvation(
        &self,
        coords: &[[f64; 3]],
        _solvation_method: &SolvationMethod,
        sa_params: &SaParams,
    ) -> (f64, f64) {
        let polar = self.evaluate_polar(coords);
        let sa = self.compute_sa(coords, sa_params);
        (polar, sa.total)
    }

    fn compute_polar_per_atom_and_total(
        &self,
        coords: &[[f64; 3]],
        _solvation_method: &SolvationMethod,
    ) -> (f64, Vec<f64>) {
        match &self.polar {
            PreparedPolar::Gb(gb) => {
                let born_radii = gb.born_radii(coords);
                let per_atom = gb.per_atom_energy_from_radii(coords, &born_radii);
                let total: f64 = per_atom.iter().sum();
                (total, per_atom)
            }
            PreparedPolar::Pb(pb_params) => {
                compute_pb_per_atom_and_total(&self.topology, coords, pb_params)
            }
        }
    }

    fn compute_polar_per_atom(
        &self,
        coords: &[[f64; 3]],
        solvation_method: &SolvationMethod,
    ) -> Vec<f64> {
        self.compute_polar_per_atom_and_total(coords, solvation_method)
            .1
    }

    fn compute_sa(&self, coords: &[[f64; 3]], sa_params: &SaParams) -> SaEnergy {
        compute_sa_energy_with_model(&self.topology, &self.sasa, coords, sa_params)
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
    is_receptor: Vec<bool>,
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
        Self::build_internal(complex_top, spec, ref_coords, false)
    }

    /// Internal constructor used by standalone decomposition entrypoints, which
    /// never need partner `MmModel` instances even under `allow_covalent_cuts`.
    pub(crate) fn new_for_decomposition(
        complex_top: &Topology,
        spec: &BindingSpec,
        ref_coords: Option<&[[f64; 3]]>,
    ) -> Result<Self, MmpbsaError> {
        Self::build_internal(complex_top, spec, ref_coords, true)
    }

    fn build_internal(
        complex_top: &Topology,
        spec: &BindingSpec,
        ref_coords: Option<&[[f64; 3]]>,
        for_decomposition_only: bool,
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

        let mut is_receptor = vec![false; complex_sub_top.n_atoms()];
        for &idx in &layout.receptor.sel.atom_indices {
            is_receptor[idx] = true;
        }

        // Single-pass 1-trajectory MM only needs complex.mm unless covalent cuts
        // cross the partner boundary or both partners contain CMAP terms.
        let both_have_cmaps = !complex_sub_top.cmaps().is_empty()
            && !receptor_top.cmaps().is_empty()
            && !ligand_top.cmaps().is_empty();
        let need_partner_mm =
            !for_decomposition_only && (layout.has_partner_covalent_cuts || both_have_cmaps);

        let sasa_cfg = spec.sa_params.sasa_config();
        let complex =
            PreparedSubsystem::new(complex_sub_top, &spec.solvation_method, sasa_cfg, true);
        let receptor = PreparedSubsystem::new(
            receptor_top,
            &spec.solvation_method,
            sasa_cfg,
            need_partner_mm,
        );
        let ligand = PreparedSubsystem::new(
            ligand_top,
            &spec.solvation_method,
            sasa_cfg,
            need_partner_mm,
        );

        Ok(Self {
            layout,
            is_receptor,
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

    fn partner_cmap_inputs<'a>(
        &'a self,
        rec_coords: &'a [[f64; 3]],
        lig_coords: &'a [[f64; 3]],
    ) -> Option<PartnerCmapInputs<'a>> {
        match (self.receptor.mm.as_ref(), self.ligand.mm.as_ref()) {
            (Some(rm), Some(lm)) => Some(PartnerCmapInputs {
                receptor: SubsystemCmapInput {
                    topology: &self.receptor.topology,
                    model: rm,
                    coords: rec_coords,
                },
                ligand: SubsystemCmapInput {
                    topology: &self.ligand.topology,
                    model: lm,
                    coords: lig_coords,
                },
            }),
            _ => None,
        }
    }

    fn compute_sa_triple(
        &self,
        complex_coords: &[[f64; 3]],
        rec_coords: &[[f64; 3]],
        lig_coords: &[[f64; 3]],
    ) -> (SaEnergy, SaEnergy, SaEnergy) {
        let (c_sa, (r_sa, l_sa)) = rayon::join(
            || self.complex.compute_sa(complex_coords, &self.sa_params),
            || {
                rayon::join(
                    || self.receptor.compute_sa(rec_coords, &self.sa_params),
                    || self.ligand.compute_sa(lig_coords, &self.sa_params),
                )
            },
        );
        (c_sa, r_sa, l_sa)
    }

    /// Compute per-residue GB/SA or PB/SA decomposition for a single frame.
    pub fn decompose_frame(&self, coords: &[[f64; 3]]) -> Result<DecompositionResult, MmpbsaError> {
        let complex_coords = self.layout.extract_frame_coords(coords)?;
        let rec_coords = extract_coords(&complex_coords, &self.layout.receptor.sel.atom_indices);
        let lig_coords = extract_coords(&complex_coords, &self.layout.ligand.sel.atom_indices);

        let (
            (complex_polar_per_atom, (receptor_polar_per_atom, ligand_polar_per_atom)),
            (complex_sa, receptor_sa, ligand_sa),
        ) = rayon::join(
            || {
                rayon::join(
                    || {
                        self.complex
                            .compute_polar_per_atom(&complex_coords, &self.solvation_method)
                    },
                    || {
                        rayon::join(
                            || {
                                self.receptor
                                    .compute_polar_per_atom(&rec_coords, &self.solvation_method)
                            },
                            || {
                                self.ligand
                                    .compute_polar_per_atom(&lig_coords, &self.solvation_method)
                            },
                        )
                    },
                )
            },
            || self.compute_sa_triple(&complex_coords, &rec_coords, &lig_coords),
        );

        let inputs = FrameDecompositionInputs {
            complex_top: &self.complex.topology,
            complex_mm: self.complex.mm_model(),
            complex_coords: &complex_coords,
            complex_polar_per_atom,
            receptor_polar_per_atom,
            ligand_polar_per_atom,
            complex_sa,
            receptor_sa,
            ligand_sa,
            receptor: &self.layout.receptor,
            ligand: &self.layout.ligand,
            has_partner_covalent_cuts: self.layout.has_partner_covalent_cuts,
            source_residue_labels: &self.source_residue_labels,
            sa_params: &self.sa_params,
            warnings: &self.layout.warnings,
        };
        Ok(decompose_from_inputs(inputs))
    }

    /// Evaluate both total binding free energy and per-residue decomposition
    /// for a single frame, sharing polar (GB/PB) and SA evaluations.
    ///
    /// Produces the same [`FrameEnergy`] and [`DecompositionResult`] as calling
    /// [`Self::evaluate_frame`] and [`Self::decompose_frame`] separately, at
    /// roughly half the cost when polar solvation (especially PB) dominates.
    pub fn evaluate_and_decompose_frame(
        &self,
        coords: &[[f64; 3]],
    ) -> Result<(FrameEnergy, DecompositionResult), MmpbsaError> {
        let complex_coords = self.layout.extract_frame_coords(coords)?;
        let rec_coords = extract_coords(&complex_coords, &self.layout.receptor.sel.atom_indices);
        let lig_coords = extract_coords(&complex_coords, &self.layout.ligand.sel.atom_indices);

        let eval_mm = || -> (f64, f64, f64, f64) {
            if self.layout.has_partner_covalent_cuts {
                let c_mm = self
                    .complex
                    .mm_model()
                    .energy(&self.complex.topology, &complex_coords)
                    .total();
                let r_mm = self
                    .receptor
                    .mm_model()
                    .energy(&self.receptor.topology, &rec_coords)
                    .total();
                let l_mm = self
                    .ligand
                    .mm_model()
                    .energy(&self.ligand.topology, &lig_coords)
                    .total();
                (c_mm, r_mm, l_mm, c_mm - r_mm - l_mm)
            } else {
                let part = compute_partitioned_mm_energy(
                    &self.complex.topology,
                    self.complex.mm_model(),
                    &complex_coords,
                    &self.is_receptor,
                    None,
                    None,
                    self.partner_cmap_inputs(&rec_coords, &lig_coords),
                );
                (part.complex, part.receptor, part.ligand, part.delta)
            }
        };

        let (
            (c_mm, r_mm, l_mm, delta_mm),
            (
                ((c_polar, c_polar_pa), ((r_polar, r_polar_pa), (l_polar, l_polar_pa))),
                (complex_sa, receptor_sa, ligand_sa),
            ),
        ) = rayon::join(eval_mm, || {
            rayon::join(
                || {
                    rayon::join(
                        || {
                            self.complex.compute_polar_per_atom_and_total(
                                &complex_coords,
                                &self.solvation_method,
                            )
                        },
                        || {
                            rayon::join(
                                || {
                                    self.receptor.compute_polar_per_atom_and_total(
                                        &rec_coords,
                                        &self.solvation_method,
                                    )
                                },
                                || {
                                    self.ligand.compute_polar_per_atom_and_total(
                                        &lig_coords,
                                        &self.solvation_method,
                                    )
                                },
                            )
                        },
                    )
                },
                || self.compute_sa_triple(&complex_coords, &rec_coords, &lig_coords),
            )
        });

        let c_sa = complex_sa.total;
        let r_sa = receptor_sa.total;
        let l_sa = ligand_sa.total;
        let delta_polar = c_polar - r_polar - l_polar;
        let delta_sa = c_sa - r_sa - l_sa;
        let delta_total = delta_mm + delta_polar + delta_sa;

        let frame = FrameEnergy {
            complex: SubsystemEnergy {
                mm: c_mm,
                polar: c_polar,
                sa: c_sa,
            },
            receptor: SubsystemEnergy {
                mm: r_mm,
                polar: r_polar,
                sa: r_sa,
            },
            ligand: SubsystemEnergy {
                mm: l_mm,
                polar: l_polar,
                sa: l_sa,
            },
            delta_mm,
            delta_polar,
            delta_sa,
            delta_total,
            warnings: self.layout.warnings.clone(),
        };

        let decomp = decompose_from_inputs(FrameDecompositionInputs {
            complex_top: &self.complex.topology,
            complex_mm: self.complex.mm_model(),
            complex_coords: &complex_coords,
            complex_polar_per_atom: c_polar_pa,
            receptor_polar_per_atom: r_polar_pa,
            ligand_polar_per_atom: l_polar_pa,
            complex_sa,
            receptor_sa,
            ligand_sa,
            receptor: &self.layout.receptor,
            ligand: &self.layout.ligand,
            has_partner_covalent_cuts: self.layout.has_partner_covalent_cuts,
            source_residue_labels: &self.source_residue_labels,
            sa_params: &self.sa_params,
            warnings: &self.layout.warnings,
        });

        Ok((frame, decomp))
    }

    /// Evaluate binding energy for a single frame, optionally reusing an
    /// already-evaluated partner's energies (used by alanine scanning).
    pub(crate) fn evaluate_frame_with_cached_partner(
        &self,
        coords: &[[f64; 3]],
        cached_receptor: Option<&SubsystemEnergy>,
        cached_ligand: Option<&SubsystemEnergy>,
    ) -> Result<FrameEnergy, MmpbsaError> {
        let complex_coords = self.layout.extract_frame_coords(coords)?;
        let mut frame = self.evaluate_complex_coords_with_cache(
            &complex_coords,
            cached_receptor,
            cached_ligand,
        );
        frame.warnings = self.layout.warnings.clone();
        Ok(frame)
    }

    pub(crate) fn partner_contains_residue(&self, orig_residue_index: usize) -> (bool, bool) {
        let in_rec = self
            .layout
            .receptor
            .residues
            .iter()
            .any(|r| r.original == orig_residue_index);
        let in_lig = self
            .layout
            .ligand
            .residues
            .iter()
            .any(|r| r.original == orig_residue_index);
        (in_rec, in_lig)
    }

    fn evaluate_complex_coords(&self, complex_coords: &[[f64; 3]]) -> FrameEnergy {
        self.evaluate_complex_coords_with_cache(complex_coords, None, None)
    }

    fn evaluate_complex_coords_with_cache(
        &self,
        complex_coords: &[[f64; 3]],
        cached_receptor: Option<&SubsystemEnergy>,
        cached_ligand: Option<&SubsystemEnergy>,
    ) -> FrameEnergy {
        let r_coords = extract_coords(complex_coords, &self.layout.receptor.sel.atom_indices);
        let l_coords = extract_coords(complex_coords, &self.layout.ligand.sel.atom_indices);

        if self.layout.has_partner_covalent_cuts {
            let (complex_e, (receptor_e, ligand_e)) = rayon::join(
                || {
                    self.complex
                        .evaluate(complex_coords, &self.solvation_method, &self.sa_params)
                },
                || {
                    rayon::join(
                        || match cached_receptor {
                            Some(e) => e.clone(),
                            None => self.receptor.evaluate(
                                &r_coords,
                                &self.solvation_method,
                                &self.sa_params,
                            ),
                        },
                        || match cached_ligand {
                            Some(e) => e.clone(),
                            None => self.ligand.evaluate(
                                &l_coords,
                                &self.solvation_method,
                                &self.sa_params,
                            ),
                        },
                    )
                },
            );

            let delta_mm = complex_e.mm - receptor_e.mm - ligand_e.mm;
            let delta_polar = complex_e.polar - receptor_e.polar - ligand_e.polar;
            let delta_sa = complex_e.sa - receptor_e.sa - ligand_e.sa;
            let delta_total = delta_mm + delta_polar + delta_sa;

            return FrameEnergy {
                complex: complex_e,
                receptor: receptor_e,
                ligand: ligand_e,
                delta_mm,
                delta_polar,
                delta_sa,
                delta_total,
                warnings: Vec::new(),
            };
        }

        // Standard 1-trajectory non-covalent binding: single-pass MM split +
        // parallel solvation (skipping any cached unmutated partner).
        let (mm_part, ((c_polar, c_sa), ((r_polar, r_sa), (l_polar, l_sa)))) = rayon::join(
            || {
                compute_partitioned_mm_energy(
                    &self.complex.topology,
                    self.complex.mm_model(),
                    complex_coords,
                    &self.is_receptor,
                    cached_receptor.map(|e| e.mm),
                    cached_ligand.map(|e| e.mm),
                    self.partner_cmap_inputs(&r_coords, &l_coords),
                )
            },
            || {
                rayon::join(
                    || {
                        self.complex.evaluate_solvation(
                            complex_coords,
                            &self.solvation_method,
                            &self.sa_params,
                        )
                    },
                    || {
                        rayon::join(
                            || match cached_receptor {
                                Some(e) => (e.polar, e.sa),
                                None => self.receptor.evaluate_solvation(
                                    &r_coords,
                                    &self.solvation_method,
                                    &self.sa_params,
                                ),
                            },
                            || match cached_ligand {
                                Some(e) => (e.polar, e.sa),
                                None => self.ligand.evaluate_solvation(
                                    &l_coords,
                                    &self.solvation_method,
                                    &self.sa_params,
                                ),
                            },
                        )
                    },
                )
            },
        );

        let complex_e = SubsystemEnergy {
            mm: mm_part.complex,
            polar: c_polar,
            sa: c_sa,
        };
        let receptor_e = SubsystemEnergy {
            mm: mm_part.receptor,
            polar: r_polar,
            sa: r_sa,
        };
        let ligand_e = SubsystemEnergy {
            mm: mm_part.ligand,
            polar: l_polar,
            sa: l_sa,
        };
        let delta_mm = mm_part.delta;
        let delta_polar = c_polar - r_polar - l_polar;
        let delta_sa = c_sa - r_sa - l_sa;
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
        if should_parallelize_frames(&self.solvation_method, batch.len()) {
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
            let mut coords = self.layout.extract_frame_coords_owned(raw_coords)?;
            if let Some(box_dims) = box_dims {
                reimage_frame(&mut coords, self.complex.topology.bonds(), box_dims);
            }
            batch.push(coords);

            if batch.len() >= BATCH_SIZE {
                let batch_results = self.process_batch(&batch, global_frame_idx);
                global_frame_idx += batch.len();
                frames.extend(batch_results);
                if let Some(last) = batch.pop() {
                    last_frame_coords = last;
                }
                batch.clear();
            }
        }

        if !batch.is_empty() {
            let batch_results = self.process_batch(&batch, global_frame_idx);
            frames.extend(batch_results);
            if let Some(last) = batch.pop() {
                last_frame_coords = last;
            }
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

/// Summary statistics for a single subsystem evaluated over a trajectory.
#[derive(Debug, Clone)]
pub struct SubsystemTrajectoryResult {
    pub frames: Vec<SubsystemEnergy>,
    pub mean_mm: f64,
    pub mean_polar: f64,
    pub mean_sa: f64,
    pub mean_total: f64,
    pub std_mm: f64,
    pub std_polar: f64,
    pub std_sa: f64,
    pub std_total: f64,
    pub sem_mm: f64,
    pub sem_polar: f64,
    pub sem_sa: f64,
    pub sem_total: f64,
    pub last_frame_coords: Vec<[f64; 3]>,
    pub warnings: Vec<CovalentCutWarning>,
}

/// Result of a 3-trajectory MM-PBSA/GBSA binding free energy calculation.
///
/// Complex, receptor, and ligand trajectories are evaluated independently
/// (supporting differing frame counts and non-canceling bonded MM terms),
/// with ensemble-mean binding uncertainties propagated in quadrature:
/// `σ_Δ² = σ_c² + σ_r² + σ_l²`.
#[derive(Debug, Clone)]
pub struct ThreeTrajectoryBindingResult {
    pub complex: SubsystemTrajectoryResult,
    pub receptor: SubsystemTrajectoryResult,
    pub ligand: SubsystemTrajectoryResult,
    pub mean_delta_mm: f64,
    pub mean_delta_polar: f64,
    pub mean_delta_sa: f64,
    pub mean_delta_total: f64,
    pub std_delta_mm: f64,
    pub std_delta_polar: f64,
    pub std_delta_sa: f64,
    pub std_delta_total: f64,
    pub sem_delta_mm: f64,
    pub sem_delta_polar: f64,
    pub sem_delta_sa: f64,
    pub sem_delta_total: f64,
}

/// Independent `(Topology, trajectory)` input for one subsystem in a
/// 3-trajectory binding calculation.
#[derive(Debug, Clone)]
pub struct SubsystemTrajectoryInput<'a> {
    pub topology: &'a Topology,
    pub trajectory_path: &'a Path,
    pub traj: TrajectoryOptions,
    pub selection: Option<SubsetSelection>,
}

impl<'a> SubsystemTrajectoryInput<'a> {
    pub fn new(topology: &'a Topology, trajectory_path: &'a Path, traj: TrajectoryOptions) -> Self {
        Self {
            topology,
            trajectory_path,
            traj,
            selection: None,
        }
    }

    pub fn with_selection(mut self, selection: SubsetSelection) -> Self {
        self.selection = Some(selection);
        self
    }
}

/// Solvation and nonpolar parameters for a 3-trajectory binding calculation.
#[derive(Debug, Clone)]
pub struct ThreeTrajectorySpec {
    pub solvation_method: SolvationMethod,
    pub sa_params: SaParams,
}

impl Default for ThreeTrajectorySpec {
    fn default() -> Self {
        Self {
            solvation_method: SolvationMethod::GB(GbParams::default()),
            sa_params: SaParams::default(),
        }
    }
}

pub(crate) fn sample_std(values: &[f64], mean: f64) -> f64 {
    if values.len() <= 1 {
        return 0.0;
    }
    let n_minus_1 = (values.len() - 1) as f64;
    let variance: f64 = values.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n_minus_1;
    variance.sqrt()
}

fn quadrature(a: f64, b: f64, c: f64) -> f64 {
    (a * a + b * b + c * c).sqrt()
}

fn evaluate_subsystem_trajectory(
    input: &SubsystemTrajectoryInput<'_>,
    spec: &ThreeTrajectorySpec,
) -> Result<SubsystemTrajectoryResult, MmpbsaError> {
    use crate::subsystem::extract_single_subsystem;

    let range = FrameRange {
        stride: input.traj.range.stride.max(1),
        ..input.traj.range
    };

    let mut reader = TrajectoryReader::open(
        input.trajectory_path,
        input.traj.format,
        input.topology.n_atoms(),
    )
    .map_err(MmpbsaError::TrajectoryIo)?;
    let mut iter = reader
        .frames(range)
        .map_err(MmpbsaError::TrajectoryIo)?
        .map(|r| {
            r.map(|f| (f.positions, f.box_lengths))
                .map_err(MmpbsaError::TrajectoryIo)
        });

    let Some(first_res) = iter.next() else {
        return Err(MmpbsaError::EmptyTrajectory);
    };
    let (first_coords, first_box) = first_res?;

    let init_coords: std::borrow::Cow<'_, [[f64; 3]]> = match first_box {
        Some(b) if first_coords.len() == input.topology.n_atoms() => {
            let mut reimaged = first_coords.clone();
            reimage_frame(&mut reimaged, input.topology.bonds(), b);
            std::borrow::Cow::Owned(reimaged)
        }
        _ => std::borrow::Cow::Borrowed(&first_coords),
    };

    let (sub_top, atom_indices, warnings): (Topology, Option<Vec<usize>>, Vec<CovalentCutWarning>) =
        if let Some(sel) = &input.selection {
            let single = extract_single_subsystem(input.topology, &init_coords, Some(sel))?;
            let indices = sel
                .resolve_canonical(input.topology, Some(&init_coords))
                .map_err(crate::SubsystemError::from)?;
            (single.topology.into_owned(), Some(indices), single.warnings)
        } else {
            (input.topology.clone(), None, Vec::new())
        };

    let prepared = PreparedSubsystem::new(
        sub_top,
        &spec.solvation_method,
        spec.sa_params.sasa_config(),
        true,
    );

    const BATCH_SIZE: usize = 64;
    let mut frames: Vec<SubsystemEnergy> = Vec::new();
    let mut last_frame_coords: Vec<[f64; 3]> = Vec::new();
    let mut batch: Vec<Vec<[f64; 3]>> = Vec::with_capacity(BATCH_SIZE);

    let eval_batch = |batch: &[Vec<[f64; 3]>]| -> Vec<SubsystemEnergy> {
        if should_parallelize_frames(&spec.solvation_method, batch.len()) {
            batch
                .par_iter()
                .map(|c| prepared.evaluate(c, &spec.solvation_method, &spec.sa_params))
                .collect()
        } else {
            batch
                .iter()
                .map(|c| prepared.evaluate(c, &spec.solvation_method, &spec.sa_params))
                .collect()
        }
    };

    let chained = std::iter::once(Ok((first_coords, first_box))).chain(iter);
    for item in chained {
        let (raw_coords, box_dims) = item?;
        if raw_coords.len() != input.topology.n_atoms() {
            return Err(crate::SubsystemError::CoordinateCountMismatch {
                got: raw_coords.len(),
                expected: input.topology.n_atoms(),
            }
            .into());
        }
        let mut coords = match &atom_indices {
            Some(indices) => extract_coords(&raw_coords, indices),
            None => raw_coords,
        };
        if let Some(box_dims) = box_dims {
            reimage_frame(&mut coords, prepared.topology.bonds(), box_dims);
        }
        batch.push(coords);

        if batch.len() >= BATCH_SIZE {
            frames.extend(eval_batch(&batch));
            if let Some(last) = batch.pop() {
                last_frame_coords = last;
            }
            batch.clear();
        }
    }
    if !batch.is_empty() {
        frames.extend(eval_batch(&batch));
        if let Some(last) = batch.pop() {
            last_frame_coords = last;
        }
    }

    if frames.is_empty() {
        return Err(MmpbsaError::EmptyTrajectory);
    }

    let n = frames.len() as f64;
    let sqrt_n = n.sqrt();

    let mms: Vec<f64> = frames.iter().map(|f| f.mm).collect();
    let polars: Vec<f64> = frames.iter().map(|f| f.polar).collect();
    let sas: Vec<f64> = frames.iter().map(|f| f.sa).collect();
    let totals: Vec<f64> = frames.iter().map(SubsystemEnergy::total).collect();

    let mean_mm = mms.iter().sum::<f64>() / n;
    let mean_polar = polars.iter().sum::<f64>() / n;
    let mean_sa = sas.iter().sum::<f64>() / n;
    let mean_total = totals.iter().sum::<f64>() / n;

    let std_mm = sample_std(&mms, mean_mm);
    let std_polar = sample_std(&polars, mean_polar);
    let std_sa = sample_std(&sas, mean_sa);
    let std_total = sample_std(&totals, mean_total);

    Ok(SubsystemTrajectoryResult {
        frames,
        mean_mm,
        mean_polar,
        mean_sa,
        mean_total,
        std_mm,
        std_polar,
        std_sa,
        std_total,
        sem_mm: std_mm / sqrt_n,
        sem_polar: std_polar / sqrt_n,
        sem_sa: std_sa / sqrt_n,
        sem_total: std_total / sqrt_n,
        last_frame_coords,
        warnings,
    })
}

/// Run a 3-trajectory MM-PBSA/GBSA binding free energy calculation from
/// independent complex, receptor, and ligand `(Topology, trajectory)` inputs.
pub fn compute_binding_energy_three_trajectory(
    complex: &SubsystemTrajectoryInput<'_>,
    receptor: &SubsystemTrajectoryInput<'_>,
    ligand: &SubsystemTrajectoryInput<'_>,
    spec: &ThreeTrajectorySpec,
) -> Result<ThreeTrajectoryBindingResult, MmpbsaError> {
    let complex_res = evaluate_subsystem_trajectory(complex, spec)?;
    let receptor_res = evaluate_subsystem_trajectory(receptor, spec)?;
    let ligand_res = evaluate_subsystem_trajectory(ligand, spec)?;

    let mean_delta_mm = complex_res.mean_mm - receptor_res.mean_mm - ligand_res.mean_mm;
    let mean_delta_polar = complex_res.mean_polar - receptor_res.mean_polar - ligand_res.mean_polar;
    let mean_delta_sa = complex_res.mean_sa - receptor_res.mean_sa - ligand_res.mean_sa;
    let mean_delta_total = complex_res.mean_total - receptor_res.mean_total - ligand_res.mean_total;

    let std_delta_mm = quadrature(complex_res.std_mm, receptor_res.std_mm, ligand_res.std_mm);
    let std_delta_polar = quadrature(
        complex_res.std_polar,
        receptor_res.std_polar,
        ligand_res.std_polar,
    );
    let std_delta_sa = quadrature(complex_res.std_sa, receptor_res.std_sa, ligand_res.std_sa);
    let std_delta_total = quadrature(
        complex_res.std_total,
        receptor_res.std_total,
        ligand_res.std_total,
    );

    let sem_delta_mm = quadrature(complex_res.sem_mm, receptor_res.sem_mm, ligand_res.sem_mm);
    let sem_delta_polar = quadrature(
        complex_res.sem_polar,
        receptor_res.sem_polar,
        ligand_res.sem_polar,
    );
    let sem_delta_sa = quadrature(complex_res.sem_sa, receptor_res.sem_sa, ligand_res.sem_sa);
    let sem_delta_total = quadrature(
        complex_res.sem_total,
        receptor_res.sem_total,
        ligand_res.sem_total,
    );

    Ok(ThreeTrajectoryBindingResult {
        complex: complex_res,
        receptor: receptor_res,
        ligand: ligand_res,
        mean_delta_mm,
        mean_delta_polar,
        mean_delta_sa,
        mean_delta_total,
        std_delta_mm,
        std_delta_polar,
        std_delta_sa,
        std_delta_total,
        sem_delta_mm,
        sem_delta_polar,
        sem_delta_sa,
        sem_delta_total,
    })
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
