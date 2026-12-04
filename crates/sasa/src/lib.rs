//! Solvent-accessible surface area (SASA) via the Shrake-Rupley algorithm.
//!
//! [`SasaModel`] owns per-atom radii, residue assignments, and precomputed
//! Fibonacci sphere sample points so single-frame and multi-frame evaluations
//! share setup and build only the per-frame spatial KD-tree.
//!
//! Units: Å and Å².

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

use rayon::prelude::*;
use rst_core::element::{self, Element};
use rst_core::residues::is_solute_residue;
use rst_core::selection::{SubsetSelection, SubsetSelectionError};
use rst_core::topology::Topology;
use rst_core::util::distance_squared;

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

/// KD-tree node for 3D spatial neighbor queries.
#[derive(Debug, Clone)]
struct KDNode {
    point_idx: usize,
    split_dim: usize,
    split_value: f64,
    left: Option<Box<KDNode>>,
    right: Option<Box<KDNode>>,
}

/// Borrowed 3D KD-tree built per coordinate frame.
struct KDTree<'a> {
    root: Option<Box<KDNode>>,
    coords: &'a [[f64; 3]],
}

impl<'a> KDTree<'a> {
    fn from_indices(coords: &'a [[f64; 3]], atom_indices: &[usize]) -> Self {
        let mut indices = atom_indices.to_vec();
        let root = Self::build_tree(coords, &mut indices, 0);
        Self { root, coords }
    }

    fn build_tree(coords: &[[f64; 3]], indices: &mut [usize], depth: usize) -> Option<Box<KDNode>> {
        if indices.is_empty() {
            return None;
        }
        let split_dim = depth % 3;
        if indices.len() == 1 {
            let idx = indices[0];
            return Some(Box::new(KDNode {
                point_idx: idx,
                split_dim,
                split_value: coords[idx][split_dim],
                left: None,
                right: None,
            }));
        }

        indices.sort_unstable_by(|&a, &b| {
            coords[a][split_dim]
                .partial_cmp(&coords[b][split_dim])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let median = indices.len() / 2;
        let median_idx = indices[median];
        let split_value = coords[median_idx][split_dim];

        let (left_indices, right_and_median) = indices.split_at_mut(median);
        let right_indices = &mut right_and_median[1..];

        Some(Box::new(KDNode {
            point_idx: median_idx,
            split_dim,
            split_value,
            left: Self::build_tree(coords, left_indices, depth + 1),
            right: Self::build_tree(coords, right_indices, depth + 1),
        }))
    }

    #[inline]
    fn query_radius_into(&self, target: &[f64; 3], radius: f64, result: &mut Vec<usize>) {
        result.clear();
        if let Some(ref root) = self.root {
            self.query_radius_recursive(root, target, radius * radius, result);
        }
    }

    #[inline]
    fn query_radius_recursive(
        &self,
        node: &KDNode,
        target: &[f64; 3],
        radius_sq: f64,
        result: &mut Vec<usize>,
    ) {
        let point = &self.coords[node.point_idx];
        if distance_squared(point, target) <= radius_sq {
            result.push(node.point_idx);
        }

        let diff = target[node.split_dim] - node.split_value;
        let diff_sq = diff * diff;

        if diff < 0.0 {
            if let Some(ref left) = node.left {
                self.query_radius_recursive(left, target, radius_sq, result);
            }
            if diff_sq <= radius_sq {
                if let Some(ref right) = node.right {
                    self.query_radius_recursive(right, target, radius_sq, result);
                }
            }
        } else {
            if let Some(ref right) = node.right {
                self.query_radius_recursive(right, target, radius_sq, result);
            }
            if diff_sq <= radius_sq {
                if let Some(ref left) = node.left {
                    self.query_radius_recursive(left, target, radius_sq, result);
                }
            }
        }
    }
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
    residue_indices: Vec<usize>,
    n_residues: usize,
    default_context_atoms: Option<Vec<usize>>,
    target_atoms: Vec<usize>,
    occluder_atoms: Vec<usize>,
    probe_radius: f64,
    sphere_points: Vec<[f64; 3]>,
    n_sphere_points: usize,
    max_extended_radius: f64,
}

impl SasaModel {
    /// Create a SASA evaluator from explicit atomic radii and 0-based residue indices.
    pub fn new(radii: &[f64], residue_indices: &[usize], config: SasaConfig) -> Self {
        let sphere_points = generate_fibonacci_sphere(config.n_sphere_points);
        let max_extended_radius =
            radii.iter().copied().fold(0.0_f64, f64::max) + config.probe_radius;
        let n_residues = residue_indices.iter().copied().max().map_or(0, |m| m + 1);
        let all_atoms: Vec<usize> = (0..radii.len()).collect();
        Self {
            radii: radii.to_vec(),
            residue_indices: residue_indices.to_vec(),
            n_residues,
            default_context_atoms: None,
            occluder_atoms: all_atoms.clone(),
            target_atoms: all_atoms,
            probe_radius: config.probe_radius,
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
            .map(|&i| self.radii[i])
            .fold(0.0_f64, f64::max)
            + self.probe_radius;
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
    fn atom_sasa(
        &self,
        kdtree: &KDTree<'_>,
        coords: &[[f64; 3]],
        atom_idx: usize,
        neighbors: &mut Vec<usize>,
    ) -> f64 {
        let atom_coord = &coords[atom_idx];
        let extended_radius = self.radii[atom_idx] + self.probe_radius;
        let extended_radius_sq = extended_radius * extended_radius;
        let search_radius = extended_radius + self.max_extended_radius;

        kdtree.query_radius_into(atom_coord, search_radius, neighbors);

        let mut accessible_points = 0usize;
        for point in &self.sphere_points {
            let test_point = [
                atom_coord[0] + point[0] * extended_radius,
                atom_coord[1] + point[1] * extended_radius,
                atom_coord[2] + point[2] * extended_radius,
            ];

            let is_accessible = neighbors.iter().all(|&j| {
                if j == atom_idx {
                    return true;
                }
                let other_extended_radius = self.radii[j] + self.probe_radius;
                distance_squared(&test_point, &coords[j])
                    > other_extended_radius * other_extended_radius
            });

            if is_accessible {
                accessible_points += 1;
            }
        }

        let fraction_accessible = accessible_points as f64 / self.n_sphere_points as f64;
        fraction_accessible * (4.0 * std::f64::consts::PI * extended_radius_sq)
    }

    /// Per-atom SASA in Å² for one coordinate frame.
    pub fn per_atom(&self, coords: &[[f64; 3]]) -> Vec<f64> {
        let kdtree = KDTree::from_indices(coords, &self.occluder_atoms);
        self.target_atoms
            .par_iter()
            .map_init(
                || Vec::with_capacity(100),
                |neighbors, &atom_idx| self.atom_sasa(&kdtree, coords, atom_idx, neighbors),
            )
            .collect()
    }

    /// Dense per-residue SASA (`0..n_residues`) in Å² for one coordinate frame.
    pub fn per_residue(&self, coords: &[[f64; 3]]) -> Vec<f64> {
        self.evaluate(coords).dense_per_residue()
    }

    /// Total SASA in Å² for one coordinate frame.
    pub fn total(&self, coords: &[[f64; 3]]) -> f64 {
        self.per_atom(coords).iter().sum()
    }

    /// Evaluate per-atom, per-residue, and total SASA for a single coordinate frame.
    pub fn evaluate(&self, coords: &[[f64; 3]]) -> FrameSasa {
        let per_atom = self.per_atom(coords);
        let mut per_residue = HashMap::new();
        for (&atom_idx, &sasa) in self.target_atoms.iter().zip(per_atom.iter()) {
            *per_residue
                .entry(self.residue_indices[atom_idx])
                .or_insert(0.0) += sasa;
        }
        let total = per_atom.iter().sum();
        FrameSasa {
            per_atom,
            per_residue,
            total,
            n_residues: self.n_residues,
        }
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
        trajectory
            .iter()
            .map(|frame| self.evaluate(frame))
            .collect()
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
}
