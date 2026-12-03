//! Solvent-accessible surface area (SASA) via the Shrake-Rupley algorithm.
//!
//! [`SasaModel`] owns per-atom radii, residue assignments, and precomputed
//! Fibonacci sphere sample points so single-frame and multi-frame evaluations
//! share setup and build only the per-frame spatial KD-tree.
//!
//! Units: Å and Å².

use std::collections::HashMap;

use rayon::prelude::*;
use rst_core::element::{self, Element};
use rst_core::topology::Topology;
use rst_core::util::distance_squared;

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

/// Single-frame SASA result in Å².
#[derive(Debug, Clone, PartialEq)]
pub struct FrameSasa {
    /// Per-atom SASA (`n_atoms`) in Å².
    pub per_atom: Vec<f64>,
    /// Sparse per-residue SASA (`residue_idx -> sasa`) in Å².
    pub per_residue: HashMap<usize, f64>,
    /// Total SASA across all atoms in Å².
    pub total: f64,
}

impl FrameSasa {
    /// Dense per-residue SASA (`0..=max_residue_idx`), filling unoccupied indices with `0.0`.
    pub fn dense_per_residue(&self) -> Vec<f64> {
        let Some(&max_key) = self.per_residue.keys().max() else {
            return Vec::new();
        };
        let mut dense = vec![0.0; max_key + 1];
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
    fn new(coords: &'a [[f64; 3]]) -> Self {
        let mut indices: Vec<usize> = (0..coords.len()).collect();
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
        Self {
            radii: radii.to_vec(),
            residue_indices: residue_indices.to_vec(),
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
    pub fn from_topology(topology: &Topology, config: SasaConfig) -> Self {
        let residue_indices = topology.atom_residue_indices();
        Self::new(topology.radii(), &residue_indices, config)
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
        let kdtree = KDTree::new(coords);
        (0..coords.len())
            .into_par_iter()
            .map_init(
                || Vec::with_capacity(100),
                |neighbors, i| self.atom_sasa(&kdtree, coords, i, neighbors),
            )
            .collect()
    }

    /// Dense per-residue SASA (`0..=max_residue_idx`) in Å² for one coordinate frame.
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
        for (atom_idx, &sasa) in per_atom.iter().enumerate() {
            *per_residue
                .entry(self.residue_indices[atom_idx])
                .or_insert(0.0) += sasa;
        }
        let total = per_atom.iter().sum();
        FrameSasa {
            per_atom,
            per_residue,
            total,
        }
    }

    /// Evaluate per-atom, per-residue, and total SASA over a trajectory of frames.
    pub fn evaluate_trajectory(&self, trajectory: &[Vec<[f64; 3]>]) -> Vec<FrameSasa> {
        trajectory
            .iter()
            .map(|frame| self.evaluate(frame))
            .collect()
    }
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
}
