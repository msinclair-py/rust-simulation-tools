//! Solvent-accessible surface area (SASA) via the Shrake-Rupley algorithm.
//!
//! [`SasaModel`] owns per-atom radii, precomputed extended radii, residue
//! assignments, and Fibonacci sphere sample points so single-frame and
//! multi-frame evaluations share setup and rebuild only the flat CSR 3D cell
//! grid per frame.
//!
//! Units: Å and Å².

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

use rayon::prelude::*;
use rst_core::element::{self, Element};
use rst_core::residues::is_solute_residue;
use rst_core::selection::{SubsetSelection, SubsetSelectionError};
use rst_core::topology::Topology;

/// Why configuring or evaluating SASA failed.
#[derive(Debug, Clone)]
pub enum SasaError {
    ContextWithoutInContext,
    InContextWithoutTarget,
    ResidueIndicesLengthMismatch {
        got: usize,
        expected: usize,
    },
    EmptySelection,
    TargetAtomOutOfRange {
        index: usize,
        n_atoms: usize,
    },
    ContextAtomOutOfRange {
        index: usize,
        n_atoms: usize,
    },
    CoordinateCountMismatch {
        frame: Option<usize>,
        got: usize,
        expected: usize,
    },
    Selection(SubsetSelectionError),
}

impl fmt::Display for SasaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ContextWithoutInContext => f.write_str("SASA context requires in_context=true"),
            Self::InContextWithoutTarget => {
                f.write_str("SASA in_context/context requires a target selection")
            }
            Self::ResidueIndicesLengthMismatch { got, expected } => write!(
                f,
                "residue_indices length ({got}) must match radii length ({expected})"
            ),
            Self::EmptySelection => f.write_str("SASA target selection matched 0 atoms"),
            Self::TargetAtomOutOfRange { index, n_atoms } => {
                write!(f, "SASA target atom index {index} out of range (0..{n_atoms})")
            }
            Self::ContextAtomOutOfRange { index, n_atoms } => {
                write!(f, "SASA context atom index {index} out of range (0..{n_atoms})")
            }
            Self::CoordinateCountMismatch {
                frame: Some(idx),
                got,
                expected,
            } => write!(
                f,
                "Trajectory frame {idx} coordinate count ({got}) does not match model atom count ({expected})"
            ),
            Self::CoordinateCountMismatch {
                frame: None,
                got,
                expected,
            } => write!(
                f,
                "Coordinate count ({got}) does not match model atom count ({expected})"
            ),
            Self::Selection(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for SasaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Selection(err) => Some(err),
            _ => None,
        }
    }
}

impl From<SubsetSelectionError> for SasaError {
    fn from(err: SubsetSelectionError) -> Self {
        Self::Selection(err)
    }
}

/// Parameters for Shrake-Rupley SASA evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SasaConfig {
    /// Solvent probe radius in Å (default: 1.4 for water).
    pub probe_radius: f64,
    /// Number of Fibonacci sphere test points per atom (default: 960).
    pub n_sphere_points: usize,
}

impl SasaConfig {
    pub fn new(probe_radius: f64, n_sphere_points: usize) -> Self {
        Self {
            probe_radius,
            n_sphere_points,
        }
    }
}

impl Default for SasaConfig {
    fn default() -> Self {
        Self {
            probe_radius: 1.4,
            n_sphere_points: 960,
        }
    }
}

/// Physical environment mode when evaluating SASA on a subset of atoms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SasaMode<C = Vec<usize>> {
    /// Evaluate selected atoms in isolation, ignoring non-selected atoms.
    Isolated,
    /// Evaluate selected atoms while occluded by surrounding context atoms.
    /// When `context` is `None`, the model's default context is used.
    InContext { context: Option<C> },
}

impl<C> SasaMode<C> {
    /// Construct a [`SasaMode`] from boolean/optional parameters, rejecting `context` when `!in_context`.
    pub fn from_options(in_context: bool, context: Option<C>) -> Result<Self, SasaError> {
        if !in_context && context.is_some() {
            return Err(SasaError::ContextWithoutInContext);
        }
        Ok(if in_context {
            Self::InContext { context }
        } else {
            Self::Isolated
        })
    }
}

/// Environment mode for [`Topology`]-backed SASA subset evaluation.
pub type TopologySasaMode = SasaMode<SubsetSelection>;

/// Subset and occlusion options for array-backed SASA evaluation.
#[derive(Debug, Clone)]
pub struct ArraySasaOptions {
    pub target_atoms: Option<Vec<usize>>,
    pub mode: SasaMode,
}

impl Default for ArraySasaOptions {
    fn default() -> Self {
        Self {
            target_atoms: None,
            mode: SasaMode::Isolated,
        }
    }
}

impl ArraySasaOptions {
    pub fn new(
        target_atoms: Option<Vec<usize>>,
        in_context: bool,
        context: Option<Vec<usize>>,
    ) -> Result<Self, SasaError> {
        Ok(Self {
            target_atoms,
            mode: SasaMode::from_options(in_context, context)?,
        })
    }
}

/// Single-frame SASA result in Å².
#[derive(Debug, Clone, PartialEq)]
pub struct FrameSasa {
    /// Per-atom SASA (`n_target_atoms`) in Å².
    pub per_atom: Vec<f64>,
    /// Sparse per-residue SASA (`residue_idx -> sasa`) in Å².
    pub per_residue: HashMap<usize, f64>,
    /// Total SASA across evaluated atoms in Å².
    pub total: f64,
    /// Full residue span (`0..n_residues`) for dense output sizing.
    n_residues: usize,
}

impl FrameSasa {
    /// Dense per-residue SASA (`0..n_residues`), filling unoccupied indices with `0.0`.
    pub fn dense_per_residue(&self) -> Vec<f64> {
        let len = self
            .per_residue
            .keys()
            .copied()
            .max()
            .map_or(self.n_residues, |m| self.n_residues.max(m + 1));
        let mut dense = vec![0.0; len];
        for (&k, &v) in &self.per_residue {
            dense[k] = v;
        }
        dense
    }
}

/// Minimum `n_target_atoms * n_sphere_points` work before dispatching intra-frame Rayon.
const INTRA_FRAME_RAYON_WORK_THRESHOLD: usize = 40_000;

/// Upper bound on 3D cell grid allocation to guard against extreme sparse bounding boxes.
const MAX_GRID_CELLS: usize = 2_000_000;

/// Flat CSR 3D spatial cell list rebuilt in O(N) per coordinate frame.
struct CsrCellList {
    min: [f64; 3],
    inv_cell: f64,
    dims: [usize; 3],
    offsets: Vec<u32>,
    atoms: Vec<u32>,
    cell_of: Vec<u32>,
}

impl CsrCellList {
    fn new() -> Self {
        Self {
            min: [0.0; 3],
            inv_cell: 0.0,
            dims: [1, 1, 1],
            offsets: vec![0, 0],
            atoms: Vec::new(),
            cell_of: Vec::new(),
        }
    }

    fn rebuild(&mut self, coords: &[[f64; 3]], occluder_atoms: &[usize], base_cell_size: f64) {
        let n = occluder_atoms.len();
        if n == 0 {
            self.min = [0.0; 3];
            self.inv_cell = 0.0;
            self.dims = [1, 1, 1];
            self.offsets.clear();
            self.offsets.extend_from_slice(&[0, 0]);
            self.atoms.clear();
            return;
        }

        let first = coords[occluder_atoms[0]];
        let mut min = first;
        let mut max = first;
        for &idx in occluder_atoms.iter().skip(1) {
            let c = coords[idx];
            for d in 0..3 {
                if c[d] < min[d] {
                    min[d] = c[d];
                }
                if c[d] > max[d] {
                    max[d] = c[d];
                }
            }
        }

        let span = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        let valid_extents = base_cell_size.is_finite()
            && base_cell_size > 0.0
            && min.iter().all(|v| v.is_finite())
            && span.iter().all(|v| v.is_finite());

        let (dims, inv_cell) = if !valid_extents {
            ([1, 1, 1], 0.0)
        } else {
            let max_cells = (n.saturating_mul(64)).clamp(4096, MAX_GRID_CELLS) as f64;
            let mut cell_size = base_cell_size;
            let mut inv_c = 1.0 / cell_size;
            loop {
                let dx = (span[0] * inv_c).floor() + 1.0;
                let dy = (span[1] * inv_c).floor() + 1.0;
                let dz = (span[2] * inv_c).floor() + 1.0;
                let prod = dx * dy * dz;
                if prod.is_finite() && prod <= max_cells {
                    break (
                        [
                            (dx as usize).max(1),
                            (dy as usize).max(1),
                            (dz as usize).max(1),
                        ],
                        inv_c,
                    );
                }
                cell_size *= 2.0;
                if !cell_size.is_finite() {
                    break ([1, 1, 1], 0.0);
                }
                inv_c = 1.0 / cell_size;
            }
        };

        let n_cells = dims[0] * dims[1] * dims[2];
        self.min = min;
        self.inv_cell = inv_cell;
        self.dims = dims;
        self.offsets.clear();
        self.offsets.resize(n_cells + 1, 0);
        self.cell_of.clear();
        self.cell_of.reserve(n);

        for &atom_idx in occluder_atoms {
            let [ix, iy, iz] = self.cell_coords(&coords[atom_idx]);
            let cid = (iz * dims[1] + iy) * dims[0] + ix;
            self.cell_of.push(cid as u32);
            self.offsets[cid + 1] += 1;
        }
        for i in 1..=n_cells {
            self.offsets[i] += self.offsets[i - 1];
        }

        self.atoms.resize(n, 0);
        for (&atom_idx, &cid) in occluder_atoms.iter().zip(self.cell_of.iter()) {
            let c = cid as usize;
            let pos = self.offsets[c] as usize;
            self.atoms[pos] = atom_idx as u32;
            self.offsets[c] = (pos + 1) as u32;
        }
        self.offsets.copy_within(0..n_cells, 1);
        self.offsets[0] = 0;
    }

    #[inline]
    fn cell_coords(&self, c: &[f64; 3]) -> [usize; 3] {
        [
            (((c[0] - self.min[0]) * self.inv_cell).max(0.0) as usize).min(self.dims[0] - 1),
            (((c[1] - self.min[1]) * self.inv_cell).max(0.0) as usize).min(self.dims[1] - 1),
            (((c[2] - self.min[2]) * self.inv_cell).max(0.0) as usize).min(self.dims[2] - 1),
        ]
    }

    /// Visit every atom index stored in the 3×3×3 cell neighborhood around `coord`,
    /// stopping early if `visit` returns `ControlFlow::Break(())`.
    #[inline]
    fn try_for_each_neighbor(
        &self,
        coord: &[f64; 3],
        mut visit: impl FnMut(usize) -> std::ops::ControlFlow<()>,
    ) -> std::ops::ControlFlow<()> {
        let [cx, cy, cz] = self.cell_coords(coord);
        let x0 = cx.saturating_sub(1);
        let x1 = (cx + 1).min(self.dims[0] - 1);
        let y0 = cy.saturating_sub(1);
        let y1 = (cy + 1).min(self.dims[1] - 1);
        let z0 = cz.saturating_sub(1);
        let z1 = (cz + 1).min(self.dims[2] - 1);

        for kz in z0..=z1 {
            let z_off = kz * self.dims[1];
            for ky in y0..=y1 {
                let y_off = (z_off + ky) * self.dims[0];
                for kx in x0..=x1 {
                    let cid = y_off + kx;
                    let start = self.offsets[cid] as usize;
                    let end = self.offsets[cid + 1] as usize;
                    for &j_u32 in &self.atoms[start..end] {
                        visit(j_u32 as usize)?;
                    }
                }
            }
        }
        std::ops::ControlFlow::Continue(())
    }
}

/// Pre-filtered overlapping neighbor for dot-product sphere-point occlusion (`u . d >= thresh`).
#[derive(Clone, Copy)]
struct Neighbor {
    dx: f64,
    dy: f64,
    dz: f64,
    thresh: f64,
    dist_sq: f64,
}

/// Generate Fibonacci sphere points for uniform sampling on the unit sphere.
pub fn generate_fibonacci_sphere(n_points: usize) -> Vec<[f64; 3]> {
    if n_points == 0 {
        return Vec::new();
    }
    if n_points == 1 {
        return vec![[0.0, 1.0, 0.0]];
    }
    let mut points = Vec::with_capacity(n_points);
    let phi = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());

    for i in 0..n_points {
        let y = 1.0 - (i as f64 / (n_points - 1) as f64) * 2.0;
        let radius = (1.0 - y * y).sqrt();
        let theta = phi * i as f64;
        points.push([theta.cos() * radius, y, theta.sin() * radius]);
    }

    points
}

/// Reusable Shrake-Rupley SASA evaluator for a molecular system.
#[derive(Debug, Clone)]
pub struct SasaModel {
    radii: Vec<f64>,
    extended_radii: Vec<f64>,
    extended_radii_sq: Vec<f64>,
    residue_indices: Vec<usize>,
    target_residues: Vec<usize>,
    n_residues: usize,
    default_context_atoms: Option<Vec<usize>>,
    target_atoms: Vec<usize>,
    occluder_atoms: Vec<usize>,
    sphere_points: Vec<[f64; 3]>,
    n_sphere_points: usize,
    max_extended_radius: f64,
}

fn unique_target_residues(target_atoms: &[usize], residue_indices: &[usize]) -> Vec<usize> {
    let mut residues: Vec<usize> = target_atoms.iter().map(|&a| residue_indices[a]).collect();
    residues.sort_unstable();
    residues.dedup();
    residues
}

impl SasaModel {
    /// Create a SASA evaluator from explicit atomic radii and 0-based residue indices.
    pub fn new(radii: &[f64], residue_indices: &[usize], config: SasaConfig) -> Self {
        let sphere_points = generate_fibonacci_sphere(config.n_sphere_points);
        let extended_radii: Vec<f64> = radii.iter().map(|&r| r + config.probe_radius).collect();
        let extended_radii_sq: Vec<f64> = extended_radii.iter().map(|&r| r * r).collect();
        let max_extended_radius = extended_radii.iter().copied().fold(0.0_f64, f64::max);
        let n_residues = residue_indices.iter().copied().max().map_or(0, |m| m + 1);
        let all_atoms: Vec<usize> = (0..radii.len()).collect();
        let target_residues = unique_target_residues(&all_atoms, residue_indices);
        Self {
            radii: radii.to_vec(),
            extended_radii,
            extended_radii_sq,
            residue_indices: residue_indices.to_vec(),
            target_residues,
            n_residues,
            default_context_atoms: None,
            occluder_atoms: all_atoms.clone(),
            target_atoms: all_atoms,
            sphere_points,
            n_sphere_points: config.n_sphere_points,
            max_extended_radius,
        }
    }

    /// Create a SASA evaluator for atom-level/total queries where residue grouping is unused.
    pub fn from_radii(radii: &[f64], config: SasaConfig) -> Self {
        let residue_indices: Vec<usize> = (0..radii.len()).collect();
        Self::new(radii, &residue_indices, config)
    }

    /// Create a SASA evaluator from a [`Topology`]'s atomic radii and residue indices.
    ///
    /// Default in-context occlusion excludes explicit water and mobile counterion
    /// residues (per [`rst_core::residues::is_solute_residue`]).
    pub fn from_topology(topology: &Topology, config: SasaConfig) -> Self {
        let residue_indices = topology.atom_residue_indices();
        let mut model = Self::new(topology.radii(), &residue_indices, config);
        model.n_residues = topology.n_residues();
        let labels = topology.residue_labels();
        let solute_atoms: Vec<usize> = (0..topology.n_atoms())
            .filter(|&a| is_solute_residue(&labels[residue_indices[a]]))
            .collect();
        model.default_context_atoms = Some(solute_atoms);
        model
    }

    /// Create a SASA evaluator from a [`Topology`] with optional subset selection
    /// and isolated vs. in-context occlusion.
    pub fn from_topology_selection(
        topology: &Topology,
        target: Option<&SubsetSelection>,
        mode: TopologySasaMode,
        ref_coords: Option<&[[f64; 3]]>,
        config: SasaConfig,
    ) -> Result<Self, SasaError> {
        let model = Self::from_topology(topology, config);
        let Some(target_spec) = target else {
            if !matches!(mode, TopologySasaMode::Isolated) {
                return Err(SasaError::InContextWithoutTarget);
            }
            return Ok(model);
        };
        let target_atoms = target_spec.resolve_canonical(topology, ref_coords)?;
        if target_atoms.is_empty() {
            return Err(SasaError::EmptySelection);
        }
        let sasa_mode = match mode {
            TopologySasaMode::Isolated => SasaMode::Isolated,
            TopologySasaMode::InContext { context: ctx_opt } => {
                let context = match ctx_opt {
                    Some(ctx_spec) => Some(ctx_spec.resolve_canonical(topology, ref_coords)?),
                    None => None,
                };
                SasaMode::InContext { context }
            }
        };
        model.with_subset(&target_atoms, sasa_mode)
    }

    /// Restrict evaluation to `target_atoms` (canonicalized in ascending order) under
    /// [`SasaMode::Isolated`] or [`SasaMode::InContext`].
    pub fn with_subset(
        mut self,
        target_atoms: &[usize],
        mode: SasaMode,
    ) -> Result<Self, SasaError> {
        let n_atoms = self.radii.len();
        if target_atoms.is_empty() {
            return Err(SasaError::EmptySelection);
        }
        let mut canonical_set = BTreeSet::new();
        for &idx in target_atoms {
            if idx >= n_atoms {
                return Err(SasaError::TargetAtomOutOfRange {
                    index: idx,
                    n_atoms,
                });
            }
            canonical_set.insert(idx);
        }
        let canonical_targets: Vec<usize> = canonical_set.iter().copied().collect();

        let occluders = match mode {
            SasaMode::Isolated => canonical_targets.clone(),
            SasaMode::InContext { context } => {
                let mut set = canonical_set;
                match context {
                    Some(ctx) => {
                        for idx in ctx {
                            if idx >= n_atoms {
                                return Err(SasaError::ContextAtomOutOfRange {
                                    index: idx,
                                    n_atoms,
                                });
                            }
                            set.insert(idx);
                        }
                    }
                    None => {
                        if let Some(ref def_ctx) = self.default_context_atoms {
                            set.extend(def_ctx.iter().copied());
                        } else {
                            set.extend(0..n_atoms);
                        }
                    }
                }
                set.into_iter().collect()
            }
        };

        self.max_extended_radius = occluders
            .iter()
            .map(|&i| self.extended_radii[i])
            .fold(0.0_f64, f64::max);
        self.target_residues = unique_target_residues(&canonical_targets, &self.residue_indices);
        self.target_atoms = canonical_targets;
        self.occluder_atoms = occluders;
        Ok(self)
    }

    /// Restrict evaluation to all atoms belonging to `target_residues`.
    pub fn with_residue_subset(
        self,
        target_residues: &[usize],
        mode: SasaMode,
    ) -> Result<Self, SasaError> {
        let want: HashSet<usize> = target_residues.iter().copied().collect();
        let atoms: Vec<usize> = self
            .residue_indices
            .iter()
            .enumerate()
            .filter_map(|(atom_idx, r)| want.contains(r).then_some(atom_idx))
            .collect();
        if atoms.is_empty() {
            return Err(SasaError::EmptySelection);
        }
        self.with_subset(&atoms, mode)
    }

    #[inline]
    fn use_intra_frame_parallelism(&self) -> bool {
        self.target_atoms.len().saturating_mul(self.n_sphere_points)
            >= INTRA_FRAME_RAYON_WORK_THRESHOLD
    }

    /// Gather overlapping neighbors from the 27 cells around `atom_idx`, sorted by ascending
    /// distance. Returns `true` if `atom_idx` is completely engulfed by a neighbor (SASA = 0).
    #[inline]
    fn gather_neighbors(
        &self,
        grid: &CsrCellList,
        coords: &[[f64; 3]],
        atom_idx: usize,
        nbrs: &mut Vec<Neighbor>,
    ) -> bool {
        nbrs.clear();
        let ci = coords[atom_idx];
        let ri = self.extended_radii[atom_idx];
        let ri_sq = self.extended_radii_sq[atom_idx];
        let inv_2ri = 0.5 / ri;

        let engulfed = grid
            .try_for_each_neighbor(&ci, |j| {
                if j == atom_idx {
                    return std::ops::ControlFlow::Continue(());
                }
                let cj = coords[j];
                let dx = cj[0] - ci[0];
                let dy = cj[1] - ci[1];
                let dz = cj[2] - ci[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                let rj = self.extended_radii[j];
                let r_sum = ri + rj;
                if d2 >= r_sum * r_sum {
                    return std::ops::ControlFlow::Continue(());
                }
                let r_diff = rj - ri;
                let r_diff_sq = r_diff * r_diff;
                if r_diff >= 0.0 && d2 <= r_diff_sq {
                    return std::ops::ControlFlow::Break(());
                }
                if r_diff < 0.0 && d2 < r_diff_sq {
                    return std::ops::ControlFlow::Continue(());
                }
                let thresh = (ri_sq + d2 - self.extended_radii_sq[j]) * inv_2ri;
                nbrs.push(Neighbor {
                    dx,
                    dy,
                    dz,
                    thresh,
                    dist_sq: d2,
                });
                std::ops::ControlFlow::Continue(())
            })
            .is_break();
        if engulfed {
            return true;
        }
        nbrs.sort_unstable_by(|a, b| a.dist_sq.total_cmp(&b.dist_sq));
        false
    }

    #[inline]
    fn atom_sasa(
        &self,
        grid: &CsrCellList,
        coords: &[[f64; 3]],
        atom_idx: usize,
        nbrs: &mut Vec<Neighbor>,
    ) -> f64 {
        let ri = self.extended_radii[atom_idx];
        if ri <= 0.0 || self.n_sphere_points == 0 {
            return 0.0;
        }
        if self.gather_neighbors(grid, coords, atom_idx, nbrs) {
            return 0.0;
        }
        let ri_sq = self.extended_radii_sq[atom_idx];
        let full_area = 4.0 * std::f64::consts::PI * ri_sq;
        if nbrs.is_empty() {
            return full_area;
        }

        let mut accessible_points = 0usize;
        let mut last_occ = 0usize;
        for u in &self.sphere_points {
            let ux = u[0];
            let uy = u[1];
            let uz = u[2];
            let hint = &nbrs[last_occ];
            if ux * hint.dx + uy * hint.dy + uz * hint.dz >= hint.thresh {
                continue;
            }
            let mut occluded = false;
            for (k, nb) in nbrs.iter().enumerate() {
                if k == last_occ {
                    continue;
                }
                if ux * nb.dx + uy * nb.dy + uz * nb.dz >= nb.thresh {
                    last_occ = k;
                    occluded = true;
                    break;
                }
            }
            if !occluded {
                accessible_points += 1;
            }
        }

        (accessible_points as f64 / self.n_sphere_points as f64) * full_area
    }

    fn per_atom_serial(
        &self,
        coords: &[[f64; 3]],
        grid: &mut CsrCellList,
        nbrs: &mut Vec<Neighbor>,
    ) -> Vec<f64> {
        grid.rebuild(coords, &self.occluder_atoms, 2.0 * self.max_extended_radius);
        self.target_atoms
            .iter()
            .map(|&atom_idx| self.atom_sasa(grid, coords, atom_idx, nbrs))
            .collect()
    }

    fn per_atom_with_grid(&self, coords: &[[f64; 3]], grid: &mut CsrCellList) -> Vec<f64> {
        grid.rebuild(coords, &self.occluder_atoms, 2.0 * self.max_extended_radius);
        if self.use_intra_frame_parallelism() {
            self.target_atoms
                .par_iter()
                .map_init(
                    || Vec::with_capacity(64),
                    |nbrs, &atom_idx| self.atom_sasa(grid, coords, atom_idx, nbrs),
                )
                .collect()
        } else {
            let mut nbrs = Vec::with_capacity(64);
            self.target_atoms
                .iter()
                .map(|&atom_idx| self.atom_sasa(grid, coords, atom_idx, &mut nbrs))
                .collect()
        }
    }

    fn accumulate_per_residue(&self, per_atom: &[f64]) -> Vec<f64> {
        let mut dense = vec![0.0; self.n_residues];
        for (&atom_idx, &sasa) in self.target_atoms.iter().zip(per_atom.iter()) {
            let res = self.residue_indices[atom_idx];
            if res >= dense.len() {
                dense.resize(res + 1, 0.0);
            }
            dense[res] += sasa;
        }
        dense
    }

    fn frame_from_per_atom(&self, per_atom: Vec<f64>) -> FrameSasa {
        let dense = self.accumulate_per_residue(&per_atom);
        let mut per_residue = HashMap::with_capacity(self.target_residues.len());
        for &res in &self.target_residues {
            per_residue.insert(res, dense[res]);
        }
        let total = per_atom.iter().sum();
        FrameSasa {
            per_atom,
            per_residue,
            total,
            n_residues: self.n_residues,
        }
    }

    /// Per-atom SASA in Å² for one coordinate frame.
    pub fn per_atom(&self, coords: &[[f64; 3]]) -> Vec<f64> {
        let mut grid = CsrCellList::new();
        self.per_atom_with_grid(coords, &mut grid)
    }

    /// Dense per-residue SASA (`0..n_residues`) in Å² for one coordinate frame.
    pub fn per_residue(&self, coords: &[[f64; 3]]) -> Vec<f64> {
        let per_atom = self.per_atom(coords);
        self.accumulate_per_residue(&per_atom)
    }

    /// Total SASA in Å² for one coordinate frame.
    pub fn total(&self, coords: &[[f64; 3]]) -> f64 {
        self.per_atom(coords).iter().sum()
    }

    /// Evaluate per-atom, per-residue, and total SASA for a single coordinate frame.
    pub fn evaluate(&self, coords: &[[f64; 3]]) -> FrameSasa {
        let per_atom = self.per_atom(coords);
        self.frame_from_per_atom(per_atom)
    }

    fn validate_coords(&self, coords: &[[f64; 3]], frame: Option<usize>) -> Result<(), SasaError> {
        let n_model = self.radii.len();
        if coords.len() == n_model {
            Ok(())
        } else {
            Err(SasaError::CoordinateCountMismatch {
                frame,
                got: coords.len(),
                expected: n_model,
            })
        }
    }

    /// Validated single-frame evaluation returning an error on coordinate count mismatch.
    pub fn try_evaluate(&self, coords: &[[f64; 3]]) -> Result<FrameSasa, SasaError> {
        self.validate_coords(coords, None)?;
        Ok(self.evaluate(coords))
    }

    /// Validated per-atom SASA in Å² returning an error on coordinate count mismatch.
    pub fn try_per_atom(&self, coords: &[[f64; 3]]) -> Result<Vec<f64>, SasaError> {
        self.validate_coords(coords, None)?;
        Ok(self.per_atom(coords))
    }

    /// Validated dense per-residue SASA in Å² returning an error on coordinate count mismatch.
    pub fn try_per_residue(&self, coords: &[[f64; 3]]) -> Result<Vec<f64>, SasaError> {
        self.validate_coords(coords, None)?;
        Ok(self.per_residue(coords))
    }

    /// Validated total SASA in Å² returning an error on coordinate count mismatch.
    pub fn try_total(&self, coords: &[[f64; 3]]) -> Result<f64, SasaError> {
        self.validate_coords(coords, None)?;
        Ok(self.total(coords))
    }

    /// Validated trajectory evaluation returning an error on coordinate count mismatch.
    pub fn try_evaluate_trajectory(
        &self,
        trajectory: &[Vec<[f64; 3]>],
    ) -> Result<Vec<FrameSasa>, SasaError> {
        for (idx, frame) in trajectory.iter().enumerate() {
            self.validate_coords(frame, Some(idx))?;
        }
        Ok(self.evaluate_trajectory(trajectory))
    }

    /// Evaluate per-atom, per-residue, and total SASA over a trajectory of frames.
    pub fn evaluate_trajectory(&self, trajectory: &[Vec<[f64; 3]>]) -> Vec<FrameSasa> {
        if !self.use_intra_frame_parallelism() && trajectory.len() > 1 {
            trajectory
                .par_iter()
                .map_init(
                    || (CsrCellList::new(), Vec::with_capacity(64)),
                    |(grid, nbrs), frame| {
                        let per_atom = self.per_atom_serial(frame, grid, nbrs);
                        self.frame_from_per_atom(per_atom)
                    },
                )
                .collect()
        } else {
            let mut grid = CsrCellList::new();
            trajectory
                .iter()
                .map(|frame| {
                    let per_atom = self.per_atom_with_grid(frame, &mut grid);
                    self.frame_from_per_atom(per_atom)
                })
                .collect()
        }
    }

    fn validate_flat_trajectory(
        &self,
        coords: &[[f64; 3]],
        n_atoms: usize,
    ) -> Result<usize, SasaError> {
        validate_flat_coords(coords, n_atoms, self.radii.len())
    }

    /// Validated trajectory evaluation over a flat `(n_frames * n_atoms, 3)` coordinate slice.
    pub fn try_evaluate_flat_trajectory(
        &self,
        coords: &[[f64; 3]],
        n_atoms: usize,
    ) -> Result<Vec<FrameSasa>, SasaError> {
        let n_frames = self.validate_flat_trajectory(coords, n_atoms)?;
        if n_frames == 0 {
            return Ok(Vec::new());
        }
        let frames = if !self.use_intra_frame_parallelism() && n_frames > 1 {
            coords
                .par_chunks_exact(n_atoms)
                .map_init(
                    || (CsrCellList::new(), Vec::with_capacity(64)),
                    |(grid, nbrs), frame| {
                        let per_atom = self.per_atom_serial(frame, grid, nbrs);
                        self.frame_from_per_atom(per_atom)
                    },
                )
                .collect()
        } else {
            let mut grid = CsrCellList::new();
            coords
                .chunks_exact(n_atoms)
                .map(|frame| {
                    let per_atom = self.per_atom_with_grid(frame, &mut grid);
                    self.frame_from_per_atom(per_atom)
                })
                .collect()
        };
        Ok(frames)
    }

    /// Validated per-frame total SASA over a flat `(n_frames * n_atoms, 3)` coordinate slice.
    pub fn try_totals_flat_trajectory(
        &self,
        coords: &[[f64; 3]],
        n_atoms: usize,
    ) -> Result<Vec<f64>, SasaError> {
        let n_frames = self.validate_flat_trajectory(coords, n_atoms)?;
        if n_frames == 0 {
            return Ok(Vec::new());
        }
        let totals = if !self.use_intra_frame_parallelism() && n_frames > 1 {
            coords
                .par_chunks_exact(n_atoms)
                .map_init(
                    || (CsrCellList::new(), Vec::with_capacity(64)),
                    |(grid, nbrs), frame| {
                        grid.rebuild(frame, &self.occluder_atoms, 2.0 * self.max_extended_radius);
                        self.target_atoms
                            .iter()
                            .map(|&atom_idx| self.atom_sasa(grid, frame, atom_idx, nbrs))
                            .sum()
                    },
                )
                .collect()
        } else {
            let mut grid = CsrCellList::new();
            let use_par = self.use_intra_frame_parallelism();
            let mut nbrs = Vec::with_capacity(64);
            coords
                .chunks_exact(n_atoms)
                .map(|frame| {
                    grid.rebuild(frame, &self.occluder_atoms, 2.0 * self.max_extended_radius);
                    if use_par {
                        self.target_atoms
                            .par_iter()
                            .map_init(
                                || Vec::with_capacity(64),
                                |n, &atom_idx| self.atom_sasa(&grid, frame, atom_idx, n),
                            )
                            .sum()
                    } else {
                        self.target_atoms
                            .iter()
                            .map(|&atom_idx| self.atom_sasa(&grid, frame, atom_idx, &mut nbrs))
                            .sum()
                    }
                })
                .collect()
        };
        Ok(totals)
    }
}

fn build_array_model(
    radii: &[f64],
    residue_indices: Option<&[usize]>,
    config: SasaConfig,
    options: ArraySasaOptions,
) -> Result<SasaModel, SasaError> {
    let model = match residue_indices {
        Some(res) => {
            if res.len() != radii.len() {
                return Err(SasaError::ResidueIndicesLengthMismatch {
                    got: res.len(),
                    expected: radii.len(),
                });
            }
            SasaModel::new(radii, res, config)
        }
        None => SasaModel::from_radii(radii, config),
    };
    match options.target_atoms {
        None => {
            if !matches!(options.mode, SasaMode::Isolated) {
                return Err(SasaError::InContextWithoutTarget);
            }
            Ok(model)
        }
        Some(atoms) => model.with_subset(&atoms, options.mode),
    }
}

/// Evaluate single-frame SASA from explicit arrays with optional subset targeting.
pub fn evaluate_sasa(
    coords: &[[f64; 3]],
    radii: &[f64],
    residue_indices: Option<&[usize]>,
    config: SasaConfig,
    options: ArraySasaOptions,
) -> Result<FrameSasa, SasaError> {
    build_array_model(radii, residue_indices, config, options)?.try_evaluate(coords)
}

/// Evaluate multi-frame SASA from explicit arrays with optional subset targeting.
pub fn evaluate_sasa_trajectory(
    trajectory: &[Vec<[f64; 3]>],
    radii: &[f64],
    residue_indices: &[usize],
    config: SasaConfig,
    options: ArraySasaOptions,
) -> Result<Vec<FrameSasa>, SasaError> {
    build_array_model(radii, Some(residue_indices), config, options)?
        .try_evaluate_trajectory(trajectory)
}

/// Evaluate multi-frame SASA from a flat `(n_frames * n_atoms, 3)` coordinate slice.
pub fn evaluate_sasa_flat_trajectory(
    coords: &[[f64; 3]],
    n_atoms: usize,
    radii: &[f64],
    residue_indices: &[usize],
    config: SasaConfig,
    options: ArraySasaOptions,
) -> Result<Vec<FrameSasa>, SasaError> {
    build_array_model(radii, Some(residue_indices), config, options)?
        .try_evaluate_flat_trajectory(coords, n_atoms)
}

/// Evaluate single-frame SASA from a [`Topology`] with optional subset selection and mode.
pub fn compute_sasa_from_topology(
    topology: &Topology,
    coords: &[[f64; 3]],
    config: SasaConfig,
    selection: Option<&SubsetSelection>,
    mode: TopologySasaMode,
) -> Result<FrameSasa, SasaError> {
    if coords.len() != topology.n_atoms() {
        return Err(SasaError::CoordinateCountMismatch {
            frame: None,
            got: coords.len(),
            expected: topology.n_atoms(),
        });
    }
    SasaModel::from_topology_selection(topology, selection, mode, Some(coords), config)?
        .try_evaluate(coords)
}

/// Evaluate trajectory SASA from a [`Topology`] with optional subset selection and mode.
pub fn compute_sasa_trajectory_from_topology(
    topology: &Topology,
    trajectory: &[Vec<[f64; 3]>],
    config: SasaConfig,
    selection: Option<&SubsetSelection>,
    mode: TopologySasaMode,
) -> Result<Vec<FrameSasa>, SasaError> {
    for (idx, frame) in trajectory.iter().enumerate() {
        if frame.len() != topology.n_atoms() {
            return Err(SasaError::CoordinateCountMismatch {
                frame: Some(idx),
                got: frame.len(),
                expected: topology.n_atoms(),
            });
        }
    }
    let ref_coords = trajectory.first().map(|f| f.as_slice());
    SasaModel::from_topology_selection(topology, selection, mode, ref_coords, config)?
        .try_evaluate_trajectory(trajectory)
}

fn validate_flat_coords(
    coords: &[[f64; 3]],
    n_atoms: usize,
    expected_atoms: usize,
) -> Result<usize, SasaError> {
    if coords.is_empty() {
        return Ok(0);
    }
    if n_atoms != expected_atoms {
        return Err(SasaError::CoordinateCountMismatch {
            frame: Some(0),
            got: n_atoms,
            expected: expected_atoms,
        });
    }
    if n_atoms == 0 {
        return Err(SasaError::CoordinateCountMismatch {
            frame: Some(0),
            got: coords.len(),
            expected: expected_atoms,
        });
    }
    let rem = coords.len() % n_atoms;
    if rem != 0 {
        return Err(SasaError::CoordinateCountMismatch {
            frame: Some(coords.len() / n_atoms),
            got: rem,
            expected: n_atoms,
        });
    }
    Ok(coords.len() / n_atoms)
}

/// Evaluate trajectory SASA from a [`Topology`] over a flat `(n_frames * n_atoms, 3)` slice.
pub fn compute_sasa_flat_trajectory_from_topology(
    topology: &Topology,
    coords: &[[f64; 3]],
    n_atoms: usize,
    config: SasaConfig,
    selection: Option<&SubsetSelection>,
    mode: TopologySasaMode,
) -> Result<Vec<FrameSasa>, SasaError> {
    let n_frames = validate_flat_coords(coords, n_atoms, topology.n_atoms())?;
    let ref_coords = (n_frames > 0).then(|| &coords[..n_atoms]);
    SasaModel::from_topology_selection(topology, selection, mode, ref_coords, config)?
        .try_evaluate_flat_trajectory(coords, n_atoms)
}

/// Default van der Waals radius in Å (carbon, 1.70 Å) used when an element has no tabulated entry.
pub const DEFAULT_VDW_RADIUS: f64 = 1.70;

/// Tabulated Bondi van der Waals radius in Å for a known [`Element`], if present.
pub fn vdw_radius(element: &Element) -> Option<f64> {
    match element.atomic_number {
        1 => Some(1.20),  // H
        5 => Some(1.92),  // B
        6 => Some(1.70),  // C
        7 => Some(1.55),  // N
        8 => Some(1.52),  // O
        9 => Some(1.47),  // F
        11 => Some(2.27), // Na
        12 => Some(1.73), // Mg
        14 => Some(2.10), // Si
        15 => Some(1.80), // P
        16 => Some(1.80), // S
        17 => Some(1.75), // Cl
        19 => Some(2.75), // K
        20 => Some(2.31), // Ca
        25 => Some(1.61), // Mn
        26 => Some(1.32), // Fe
        29 => Some(1.40), // Cu
        30 => Some(1.39), // Zn
        33 => Some(1.85), // As
        34 => Some(1.90), // Se
        35 => Some(1.85), // Br
        53 => Some(1.98), // I
        80 => Some(1.55), // Hg
        _ => None,
    }
}

/// Van der Waals radius in Å for an element symbol (case-insensitive),
/// falling back to [`DEFAULT_VDW_RADIUS`] when unknown or untabulated.
pub fn vdw_radius_from_symbol(symbol: &str) -> f64 {
    element::from_symbol(symbol)
        .and_then(vdw_radius)
        .unwrap_or(DEFAULT_VDW_RADIUS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rst_core::util::distance_squared;

    #[test]
    fn single_frame_evaluate_computes_atom_residue_and_total_sasa() {
        let coords = [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0]];
        let model = SasaModel::new(
            &[1.7, 1.5, 1.7],
            &[0, 0, 2],
            SasaConfig {
                probe_radius: 1.4,
                n_sphere_points: 1000,
            },
        );

        let out = model.evaluate(&coords);
        let dense = out.dense_per_residue();

        let area_17 = 4.0 * std::f64::consts::PI * (1.7_f64 + 1.4).powi(2);
        let area_15 = 4.0 * std::f64::consts::PI * (1.5_f64 + 1.4).powi(2);
        assert_eq!(out.per_atom.len(), 3);
        assert!((out.per_atom[0] - area_17).abs() / area_17 < 0.02);
        assert!((out.per_atom[1] - area_15).abs() / area_15 < 0.02);
        assert!((out.per_atom[2] - area_17).abs() / area_17 < 0.02);

        assert_eq!(dense.len(), 3);
        assert!((dense[0] - (out.per_atom[0] + out.per_atom[1])).abs() < 1e-12);
        assert_eq!(dense[1], 0.0);
        assert!((dense[2] - out.per_atom[2]).abs() < 1e-12);
        assert!((out.total - (out.per_atom[0] + out.per_atom[1] + out.per_atom[2])).abs() < 1e-12);
    }

    #[test]
    fn trajectory_evaluate_aggregates_frames_and_sparse_residue_maps() {
        let frames = vec![
            vec![[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0]],
            vec![[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [3.2, 1.5, 0.0]],
        ];
        let model = SasaModel::new(&[1.7, 1.5, 1.7], &[0, 0, 2], SasaConfig::default());

        let traj = model.evaluate_trajectory(&frames);

        let area_17 = 4.0 * std::f64::consts::PI * (1.7_f64 + 1.4).powi(2);
        let area_15 = 4.0 * std::f64::consts::PI * (1.5_f64 + 1.4).powi(2);
        assert_eq!(traj.len(), 2);
        assert_eq!(traj[0].per_atom.len(), 3);
        assert!((traj[0].total - (2.0 * area_17 + area_15)).abs() / traj[0].total < 0.02);
        assert!(traj[1].total < traj[0].total);

        assert_eq!(traj[0].per_residue.len(), 2);
        assert!(!traj[0].per_residue.contains_key(&1));
        assert!(
            (traj[0].per_residue[&0] - (traj[0].per_atom[0] + traj[0].per_atom[1])).abs() < 1e-12
        );
        assert!((traj[0].per_residue[&2] - traj[0].per_atom[2]).abs() < 1e-12);
    }

    #[test]
    fn from_topology_uses_topology_radii_and_residue_assignments() {
        use rst_core::topology::{Atom, LjTable, TopologyBuilder};

        let mut b = TopologyBuilder::new("two_res");
        b.set_lj_table(LjTable::new(1, vec![0], vec![0.0], vec![0.0]));
        let mk_atom = |name: &str, radius: f64| Atom {
            name: name.to_string(),
            amber_type: "C".to_string(),
            lj_type: 0,
            charge: 0.0,
            atomic_number: 6,
            mass: 12.0,
            radius,
            screen: 0.72,
        };
        b.add_residue("RES1");
        b.add_atom(mk_atom("C1", 1.7));
        b.add_atom(mk_atom("O1", 1.5));
        b.add_residue("RES2");
        b.add_atom(mk_atom("C2", 1.7));
        let topo = b.build().expect("valid topology");

        let coords = [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [3.2, 1.5, 0.0]];
        let config = SasaConfig {
            probe_radius: 1.2,
            n_sphere_points: 480,
        };
        let from_topo = SasaModel::from_topology(&topo, config).evaluate(&coords);
        let explicit = SasaModel::new(&[1.7, 1.5, 1.7], &[0, 0, 1], config).evaluate(&coords);

        assert_eq!(from_topo, explicit);
    }

    #[test]
    fn vdw_radii_and_fibonacci_sphere_match_expected_properties() {
        use rst_core::element::from_symbol;

        assert_eq!(vdw_radius(from_symbol("C").unwrap()), Some(1.70));
        assert_eq!(vdw_radius(from_symbol("c").unwrap()), Some(1.70));
        assert_eq!(vdw_radius(from_symbol("N").unwrap()), Some(1.55));
        assert_eq!(vdw_radius(from_symbol("O").unwrap()), Some(1.52));
        assert_eq!(vdw_radius(from_symbol("H").unwrap()), Some(1.20));
        assert_eq!(vdw_radius(from_symbol("S").unwrap()), Some(1.80));
        assert_eq!(vdw_radius(from_symbol("As").unwrap()), Some(1.85));
        assert_eq!(vdw_radius(from_symbol("Hg").unwrap()), Some(1.55));
        assert_eq!(vdw_radius(from_symbol("He").unwrap()), None);
        assert_eq!(vdw_radius_from_symbol("c"), 1.70);
        assert_eq!(vdw_radius_from_symbol("He"), DEFAULT_VDW_RADIUS);
        assert_eq!(vdw_radius_from_symbol("UNKNOWN"), DEFAULT_VDW_RADIUS);
        assert_eq!(DEFAULT_VDW_RADIUS, 1.70);

        let points = generate_fibonacci_sphere(100);
        assert_eq!(points.len(), 100);
        for p in points {
            let norm = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((norm - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn subset_isolated_vs_in_context_matches_analytical_spherical_cap() {
        let r_ext = 3.1_f64;
        let coords = [[0.0, 0.0, 0.0], [r_ext, 0.0, 0.0]];
        let config = SasaConfig {
            probe_radius: 1.4,
            n_sphere_points: 2000,
        };
        let base = SasaModel::new(&[1.7, 1.7], &[2, 5], config);

        let isolated = base
            .clone()
            .with_residue_subset(&[2], SasaMode::Isolated)
            .unwrap()
            .evaluate(&coords);
        let in_context = base
            .with_subset(&[1], SasaMode::InContext { context: None })
            .unwrap()
            .evaluate(&coords);

        let expected_isolated = 4.0 * std::f64::consts::PI * r_ext * r_ext;
        let expected_occluded = 3.0 * std::f64::consts::PI * r_ext * r_ext;

        // Dense per-residue preserves full model residue length (0..=5 -> len 6) even when targeting residue 2!
        assert_eq!(isolated.dense_per_residue().len(), 6);
        assert!((isolated.total - expected_isolated).abs() / expected_isolated < 0.015);
        assert_eq!(
            isolated.per_residue.keys().copied().collect::<Vec<_>>(),
            vec![2]
        );

        assert_eq!(in_context.per_atom.len(), 1);
        assert!((in_context.total - expected_occluded).abs() / expected_occluded < 0.015);
        assert_eq!(
            in_context.per_residue.keys().copied().collect::<Vec<_>>(),
            vec![5]
        );
    }

    #[test]
    fn from_topology_selection_strips_solvent_ions_preserves_dense_len_and_validates_context_mode()
    {
        use rst_core::selection::select_full;
        use rst_core::topology::{Atom, LjTable, TopologyBuilder};

        let mut b = TopologyBuilder::new("solvated_complex");
        b.set_lj_table(LjTable::new(1, vec![0], vec![0.0], vec![0.0]));
        let mk_atom = |name: &str| Atom {
            name: name.to_string(),
            amber_type: "C".to_string(),
            lj_type: 0,
            charge: 0.0,
            atomic_number: 6,
            mass: 12.0,
            radius: 1.7,
            screen: 0.72,
        };
        for (res, atom_name) in [("ALA", "CA"), ("LIG", "C1"), ("WAT", "O"), ("Na+", "Na+")] {
            b.add_residue(res);
            b.add_atom(mk_atom(atom_name));
        }
        let topo = b.build().unwrap();

        let r_ext = 3.1_f64;
        let coords = [
            [0.0, 0.0, 0.0],
            [r_ext, 0.0, 0.0],
            [-r_ext, 0.0, 0.0],
            [0.0, r_ext, 0.0],
        ];
        let cfg = SasaConfig::new(1.4, 2000);

        let ala_sel = SubsetSelection::from(select_full(&topo, "resname ALA").unwrap());
        let iso = compute_sasa_from_topology(
            &topo,
            &coords,
            cfg,
            Some(&ala_sel),
            TopologySasaMode::Isolated,
        )
        .unwrap();
        // Dense per-residue keeps full 4-residue Topology length even when only residue 0 is selected.
        assert_eq!(iso.dense_per_residue().len(), 4);

        let in_solute_ctx = compute_sasa_from_topology(
            &topo,
            &coords,
            cfg,
            Some(&SubsetSelection::Residues(vec![0])),
            TopologySasaMode::InContext { context: None },
        )
        .unwrap();

        let in_all_ctx = compute_sasa_trajectory_from_topology(
            &topo,
            &[coords.to_vec()],
            cfg,
            Some(&SubsetSelection::Expr(
                "within 4.0 of resname LIG and resname ALA".into(),
            )),
            TopologySasaMode::InContext {
                context: Some(SubsetSelection::Expr("all".into())),
            },
        )
        .unwrap();

        assert!(
            TopologySasaMode::from_options(false, Some(SubsetSelection::Expr("all".into())))
                .is_err()
        );
        // in_context=true without a target selection must be rejected rather than silently evaluating solvent.
        assert!(compute_sasa_from_topology(
            &topo,
            &coords,
            cfg,
            None,
            TopologySasaMode::InContext { context: None },
        )
        .is_err());
        assert!(evaluate_sasa(
            &coords,
            &[1.7, 1.7, 1.7, 1.7],
            None,
            cfg,
            ArraySasaOptions {
                target_atoms: None,
                mode: SasaMode::InContext { context: None },
            },
        )
        .is_err());

        let full_sphere = 4.0 * std::f64::consts::PI * r_ext * r_ext;
        let one_cap_occluded = 3.0 * std::f64::consts::PI * r_ext * r_ext;

        assert!((iso.total - full_sphere).abs() / full_sphere < 0.015);
        assert!((in_solute_ctx.total - one_cap_occluded).abs() / one_cap_occluded < 0.015);
        assert!(in_all_ctx[0].total < one_cap_occluded * 0.7);
    }

    /// Independent O(N^2) brute-force Shrake-Rupley reference for machine-epsilon parity checks.
    fn brute_force_per_atom_sasa(
        coords: &[[f64; 3]],
        radii: &[f64],
        target_atoms: &[usize],
        occluder_atoms: &[usize],
        config: SasaConfig,
    ) -> Vec<f64> {
        let sphere_points = generate_fibonacci_sphere(config.n_sphere_points);
        target_atoms
            .iter()
            .map(|&i| {
                let ci = coords[i];
                let ri = radii[i] + config.probe_radius;
                if ri <= 0.0 || sphere_points.is_empty() {
                    return 0.0;
                }
                let mut accessible = 0usize;
                for u in &sphere_points {
                    let pt = [ci[0] + u[0] * ri, ci[1] + u[1] * ri, ci[2] + u[2] * ri];
                    let ok = occluder_atoms.iter().all(|&j| {
                        if j == i {
                            return true;
                        }
                        let rj = radii[j] + config.probe_radius;
                        distance_squared(&pt, &coords[j]) > rj * rj
                    });
                    if ok {
                        accessible += 1;
                    }
                }
                (accessible as f64 / sphere_points.len() as f64)
                    * (4.0 * std::f64::consts::PI * ri * ri)
            })
            .collect()
    }

    fn make_dense_packing(n_atoms: usize, seed: u64) -> (Vec<[f64; 3]>, Vec<f64>, Vec<usize>) {
        let side = (n_atoms as f64).cbrt().ceil() as usize;
        let spacing = 2.23;
        let mut coords = Vec::with_capacity(n_atoms);
        let mut state = seed;
        let mut next_jitter = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f64) / (u32::MAX as f64) - 0.5;
            u * 0.6
        };
        'outer: for iz in 0..side {
            for iy in 0..side {
                for ix in 0..side {
                    coords.push([
                        ix as f64 * spacing + next_jitter(),
                        iy as f64 * spacing + next_jitter(),
                        iz as f64 * spacing + next_jitter(),
                    ]);
                    if coords.len() == n_atoms {
                        break 'outer;
                    }
                }
            }
        }
        let radii: Vec<f64> = (0..n_atoms)
            .map(|i| match i % 4 {
                0 => 1.70,
                1 => 1.55,
                2 => 1.52,
                _ => 1.20,
            })
            .collect();
        let residue_indices: Vec<usize> = (0..n_atoms).map(|i| i / 5).collect();
        (coords, radii, residue_indices)
    }

    #[test]
    fn dense_packing_matches_brute_force_below_and_above_rayon_threshold() {
        let config = SasaConfig::default(); // 960 sphere points
                                            // Below threshold: 20 * 960 = 19,200 < 40,000
                                            // Above threshold: 80 * 960 = 76,800 >= 40,000
        for &n_atoms in &[20usize, 80usize] {
            let (coords, radii, res_idx) = make_dense_packing(n_atoms, 0x1234_5678_9abc_def0);
            let all_atoms: Vec<usize> = (0..n_atoms).collect();
            let expected =
                brute_force_per_atom_sasa(&coords, &radii, &all_atoms, &all_atoms, config);

            let model = SasaModel::new(&radii, &res_idx, config);
            let got_atom = model.per_atom(&coords);
            let got_res = model.per_residue(&coords);
            let got_frame = model.evaluate(&coords);
            let got_total = model.total(&coords);

            assert_eq!(got_atom.len(), n_atoms);
            for (i, (&g, &e)) in got_atom.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-12,
                    "n_atoms={n_atoms} atom {i}: got {g}, expected {e}, diff={}",
                    (g - e).abs()
                );
            }
            assert_eq!(got_res.len(), got_frame.dense_per_residue().len());
            for (r, (&a, &b)) in got_res
                .iter()
                .zip(got_frame.dense_per_residue().iter())
                .enumerate()
            {
                assert!(
                    (a - b).abs() <= 1e-12,
                    "n_atoms={n_atoms} residue {r}: per_residue={a} vs evaluate={b}"
                );
            }
            let expected_total: f64 = expected.iter().sum();
            assert!((got_total - expected_total).abs() <= 1e-11);
            assert!((got_frame.total - expected_total).abs() <= 1e-11);
        }
    }

    #[test]
    fn engulfed_engulfing_and_coincident_atoms_match_brute_force() {
        let config = SasaConfig::new(1.4, 960);
        // Atom 0: small (r=1.0 -> ext=2.4) at origin, completely inside Atom 1 (r=3.0 -> ext=4.4) at (0.5, 0, 0)
        // Atom 2 & 3: coincident identical spheres at (20, 0, 0) -> both 0.0
        // Atom 4: isolated atom at (40, 0, 0)
        let coords = [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [20.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
            [40.0, 0.0, 0.0],
        ];
        let radii = [1.0, 3.0, 1.7, 1.7, 1.5];
        let res_idx = [0, 1, 2, 2, 4];
        let all_atoms: Vec<usize> = (0..5).collect();

        let expected = brute_force_per_atom_sasa(&coords, &radii, &all_atoms, &all_atoms, config);
        let model = SasaModel::new(&radii, &res_idx, config);
        let frame = model.evaluate(&coords);

        assert_eq!(frame.per_atom[0], 0.0, "engulfed atom must have 0.0 SASA");
        assert_eq!(
            frame.per_atom[2], 0.0,
            "coincident atom 2 must have 0.0 SASA"
        );
        assert_eq!(
            frame.per_atom[3], 0.0,
            "coincident atom 3 must have 0.0 SASA"
        );
        // Residue 0 is occupied (by buried atom 0) so its key must remain in FrameSasa::per_residue.
        assert_eq!(frame.per_residue.get(&0), Some(&0.0));
        assert!(!frame.per_residue.contains_key(&3));

        for &i in &[0usize, 1, 4] {
            let g = frame.per_atom[i];
            let e = expected[i];
            assert!(
                (g - e).abs() <= 1e-12,
                "atom {i}: got {g}, expected {e}, diff={}",
                (g - e).abs()
            );
        }
    }

    #[test]
    fn fully_buried_central_atom_has_zero_sasa() {
        let config = SasaConfig::new(1.4, 960);
        // Central atom at origin surrounded closely on all 6 cardinal axes
        let coords = [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [-1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, -1.5, 0.0],
            [0.0, 0.0, 1.5],
            [0.0, 0.0, -1.5],
        ];
        let radii = [1.7; 7];
        let res_idx = [0, 1, 1, 1, 1, 1, 1];
        let all_atoms: Vec<usize> = (0..7).collect();
        let expected = brute_force_per_atom_sasa(&coords, &radii, &all_atoms, &all_atoms, config);
        let model = SasaModel::new(&radii, &res_idx, config);
        let frame = model.evaluate(&coords);

        assert_eq!(frame.per_atom[0], 0.0);
        assert_eq!(frame.per_residue.get(&0), Some(&0.0));
        for (i, (&g, &e)) in frame.per_atom.iter().zip(expected.iter()).enumerate() {
            assert!((g - e).abs() <= 1e-12, "buried shell atom {i}: {g} vs {e}");
        }
    }

    #[test]
    fn flat_trajectory_methods_match_nested_and_validate_lengths() {
        let config = SasaConfig::new(1.4, 480);
        for &n_atoms in &[12usize, 100usize] {
            let (base_coords, radii, res_idx) = make_dense_packing(n_atoms, 0xabcd_1234_5678_ef01);
            let nested: Vec<Vec<[f64; 3]>> = (0..5)
                .map(|f| {
                    let shift = f as f64 * 0.2;
                    base_coords
                        .iter()
                        .map(|c| [c[0] + shift, c[1], c[2]])
                        .collect()
                })
                .collect();
            let flat: Vec<[f64; 3]> = nested.iter().flatten().copied().collect();

            let model = SasaModel::new(&radii, &res_idx, config);
            let expected = model.try_evaluate_trajectory(&nested).unwrap();
            let got_frames = model.try_evaluate_flat_trajectory(&flat, n_atoms).unwrap();
            let got_totals = model.try_totals_flat_trajectory(&flat, n_atoms).unwrap();
            let got_free = evaluate_sasa_flat_trajectory(
                &flat,
                n_atoms,
                &radii,
                &res_idx,
                config,
                ArraySasaOptions::default(),
            )
            .unwrap();

            assert_eq!(got_frames, expected);
            assert_eq!(got_free, expected);
            assert_eq!(got_totals.len(), expected.len());
            for (t, f) in got_totals.iter().zip(expected.iter()) {
                assert!((t - f.total).abs() <= 1e-12);
            }
        }

        // Validation: empty trajectory returns empty Vec; mismatched atom count or ragged slice returns Err.
        let model = SasaModel::new(&[1.7, 1.5], &[0, 1], config);
        assert!(model
            .try_evaluate_flat_trajectory(&[], 2)
            .unwrap()
            .is_empty());
        assert!(model.try_totals_flat_trajectory(&[], 2).unwrap().is_empty());
        assert!(model
            .try_evaluate_flat_trajectory(&[[0.0; 3]; 3], 3)
            .is_err());
        assert!(model
            .try_evaluate_flat_trajectory(&[[0.0; 3]; 3], 2)
            .is_err());
        assert!(model.try_totals_flat_trajectory(&[[0.0; 3]; 3], 2).is_err());
    }

    #[test]
    fn compute_sasa_flat_trajectory_from_topology_matches_nested() {
        use rst_core::topology::{Atom, LjTable, TopologyBuilder};

        let mut b = TopologyBuilder::new("flat_traj_topo");
        b.set_lj_table(LjTable::new(1, vec![0], vec![0.0], vec![0.0]));
        let mk_atom = |name: &str, radius: f64| Atom {
            name: name.to_string(),
            amber_type: "C".to_string(),
            lj_type: 0,
            charge: 0.0,
            atomic_number: 6,
            mass: 12.0,
            radius,
            screen: 0.72,
        };
        b.add_residue("ALA");
        b.add_atom(mk_atom("CA", 1.7));
        b.add_residue("GLY");
        b.add_atom(mk_atom("CA", 1.5));
        let topo = b.build().unwrap();

        let nested = vec![
            vec![[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        ];
        let flat: Vec<[f64; 3]> = nested.iter().flatten().copied().collect();
        let cfg = SasaConfig::new(1.4, 480);

        let expected = compute_sasa_trajectory_from_topology(
            &topo,
            &nested,
            cfg,
            Some(&SubsetSelection::Residues(vec![0])),
            TopologySasaMode::InContext { context: None },
        )
        .unwrap();
        let got = compute_sasa_flat_trajectory_from_topology(
            &topo,
            &flat,
            2,
            cfg,
            Some(&SubsetSelection::Residues(vec![0])),
            TopologySasaMode::InContext { context: None },
        )
        .unwrap();

        assert_eq!(got, expected);
    }

    #[test]
    fn sparse_extreme_bounding_box_handles_far_apart_atoms_without_oom() {
        let config = SasaConfig::new(1.4, 480);
        // Cluster of 3 atoms near origin + 1 extreme outlier 1e7 Å away
        let coords = [
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [1.2, 2.0, 0.0],
            [1.0e7, -1.0e7, 1.0e7],
        ];
        let radii = [1.7, 1.5, 1.6, 1.7];
        let res_idx = [0, 0, 1, 2];
        let all_atoms = [0, 1, 2, 3];

        let expected = brute_force_per_atom_sasa(&coords, &radii, &all_atoms, &all_atoms, config);
        let model = SasaModel::new(&radii, &res_idx, config);
        let got = model.per_atom(&coords);

        for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() <= 1e-12,
                "sparse atom {i}: got {g}, expected {e}"
            );
        }
        let isolated_expected = 4.0 * std::f64::consts::PI * (1.7 + 1.4_f64).powi(2);
        assert!((got[3] - isolated_expected).abs() <= 1e-12);
    }

    #[test]
    fn evaluate_trajectory_frame_parallel_and_intra_frame_parallel_match_single_frame() {
        let config = SasaConfig::new(1.4, 480);
        // 12 atoms * 480 = 5,760 < 40,000 (frame-parallel path)
        // 100 atoms * 480 = 48,000 >= 40,000 (intra-frame-parallel path)
        for &n_atoms in &[12usize, 100usize] {
            let (base_coords, radii, res_idx) = make_dense_packing(n_atoms, 0xfeed_face_cafe_beef);
            let frames: Vec<Vec<[f64; 3]>> = (0..6)
                .map(|f| {
                    let shift = f as f64 * 0.25;
                    base_coords
                        .iter()
                        .enumerate()
                        .map(|(i, c)| {
                            let s = if i % 2 == 0 { shift } else { -shift * 0.5 };
                            [c[0] + s, c[1], c[2]]
                        })
                        .collect()
                })
                .collect();

            let model = SasaModel::new(&radii, &res_idx, config);
            let traj = model.evaluate_trajectory(&frames);
            assert_eq!(traj.len(), frames.len());
            for (f, (got, frame_coords)) in traj.iter().zip(frames.iter()).enumerate() {
                let single = model.evaluate(frame_coords);
                assert_eq!(got.per_atom.len(), single.per_atom.len());
                for (i, (&a, &b)) in got.per_atom.iter().zip(single.per_atom.iter()).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-12,
                        "n_atoms={n_atoms} frame {f} atom {i}: {a} vs {b}"
                    );
                }
                assert!((got.total - single.total).abs() <= 1e-11);
                assert_eq!(got.per_residue.len(), single.per_residue.len());
                for (&k, &v) in &single.per_residue {
                    assert!((got.per_residue[&k] - v).abs() <= 1e-11);
                }
            }
        }
    }
}
