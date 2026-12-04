//! Periodic boundary unwrapping for trajectory continuity.

use std::collections::{HashMap, VecDeque};
use std::path::Path;

use crate::topology::{Bond, Topology};
use crate::trajectory::dcd::{DcdReader, FrameRange};

/// Why [`unwrap_dcd`] failed.
#[derive(Debug, Clone, PartialEq)]
pub enum UnwrapDcdError {
    /// The file could not be opened or a frame could not be read.
    Io(String),
    /// The request or the trajectory cannot be unwrapped (bad range, no unit cell).
    Invalid(String),
}

impl std::fmt::Display for UnwrapDcdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(m) | Self::Invalid(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for UnwrapDcdError {}

/// An unwrapped trajectory: positions and per-frame box edge lengths, in Å.
#[derive(Debug, Clone, PartialEq)]
pub struct UnwrappedTrajectory {
    pub positions: Vec<Vec<[f64; 3]>>,
    pub box_lengths: Vec<[f64; 3]>,
}

/// Read `range` of a DCD file and unwrap it with [`unwrap_system`].
///
/// Every selected frame must carry a unit cell.
pub fn unwrap_dcd(
    path: impl AsRef<Path>,
    range: FrameRange,
) -> Result<UnwrappedTrajectory, UnwrapDcdError> {
    unwrap_dcd_fragments(path, range, None, None)
}

/// Read `range` of a DCD file and unwrap it with [`unwrap_system_fragments`].
///
/// Every selected frame must carry a unit cell.
pub fn unwrap_dcd_fragments(
    path: impl AsRef<Path>,
    range: FrameRange,
    fragment_indices: Option<&[usize]>,
    topology: Option<&Topology>,
) -> Result<UnwrappedTrajectory, UnwrapDcdError> {
    let mut reader = DcdReader::open(path)
        .map_err(|e| UnwrapDcdError::Io(format!("Failed to open DCD: {}", e)))?;
    if !reader.header().has_unit_cell {
        return Err(UnwrapDcdError::Invalid(
            "DCD file does not contain unit cell information required for unwrapping".into(),
        ));
    }

    let mut trajectory = Vec::new();
    let mut box_lengths = Vec::new();
    for frame in reader.frames(range).map_err(UnwrapDcdError::Invalid)? {
        let frame = frame.map_err(UnwrapDcdError::Io)?;
        let lengths = frame.box_lengths().ok_or_else(|| {
            UnwrapDcdError::Invalid(format!(
                "Frame {} missing unit cell information",
                frame.index
            ))
        })?;
        trajectory.push(frame.positions);
        box_lengths.push(lengths);
    }

    let positions = unwrap_system_fragments(&trajectory, &box_lengths, fragment_indices, topology)
        .map_err(|e| UnwrapDcdError::Invalid(format!("Unwrapping failed: {}", e)))?;
    Ok(UnwrappedTrajectory {
        positions,
        box_lengths,
    })
}

/// Infer 0-based connected-component fragment indices from [`Topology::bonds`].
pub fn fragment_indices_from_topology(topology: &Topology) -> Vec<usize> {
    let n = topology.n_atoms();
    let adj = bond_adjacency(n, topology.bonds());
    let mut visited = vec![false; n];
    let mut fragments = vec![0usize; n];
    let mut next_frag = 0usize;

    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut queue = VecDeque::new();
        visited[start] = true;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            fragments[u] = next_frag;
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        next_frag += 1;
    }

    fragments
}

fn bond_adjacency(n: usize, bonds: &[Bond]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); n];
    for &Bond { i, j, .. } in bonds {
        if i < n && j < n {
            adj[i].push(j);
            adj[j].push(i);
        }
    }
    adj
}

fn build_spanning_forest(
    num_atoms: usize,
    fragment_indices: Option<&[usize]>,
    topology: Option<&Topology>,
) -> (Vec<usize>, Vec<(usize, usize)>) {
    let mut anchors = Vec::new();
    let mut edges = Vec::new();

    match (fragment_indices, topology) {
        (None, None) => {
            anchors.extend(0..num_atoms);
        }
        (None, Some(topo)) => {
            let adj = bond_adjacency(num_atoms, topo.bonds());
            let mut visited = vec![false; num_atoms];
            for start in 0..num_atoms {
                if visited[start] {
                    continue;
                }
                anchors.push(start);
                visited[start] = true;
                let mut queue = VecDeque::new();
                queue.push_back(start);
                while let Some(u) = queue.pop_front() {
                    for &v in &adj[u] {
                        if !visited[v] {
                            visited[v] = true;
                            edges.push((u, v));
                            queue.push_back(v);
                        }
                    }
                }
            }
        }
        (Some(frags), None) => {
            let mut last_in_frag: HashMap<usize, usize> = HashMap::new();
            for (atom, &frag_id) in frags.iter().enumerate() {
                if let Some(prev_atom) = last_in_frag.insert(frag_id, atom) {
                    edges.push((prev_atom, atom));
                } else {
                    anchors.push(atom);
                }
            }
        }
        (Some(frags), Some(topo)) => {
            let adj = bond_adjacency(num_atoms, topo.bonds());
            let mut groups: Vec<Vec<usize>> = Vec::new();
            let mut frag_to_group: HashMap<usize, usize> = HashMap::new();
            for (atom, &frag_id) in frags.iter().enumerate() {
                let g = *frag_to_group.entry(frag_id).or_insert_with(|| {
                    groups.push(Vec::new());
                    groups.len() - 1
                });
                groups[g].push(atom);
            }
            let mut visited = vec![false; num_atoms];
            for group in groups {
                let primary_anchor = group[0];
                anchors.push(primary_anchor);
                for &start in &group {
                    if visited[start] {
                        continue;
                    }
                    visited[start] = true;
                    if start != primary_anchor {
                        edges.push((primary_anchor, start));
                    }
                    let mut queue = VecDeque::new();
                    queue.push_back(start);
                    while let Some(u) = queue.pop_front() {
                        for &v in &adj[u] {
                            if !visited[v] && frags[v] == frags[primary_anchor] {
                                visited[v] = true;
                                edges.push((u, v));
                                queue.push_back(v);
                            }
                        }
                    }
                }
            }
        }
    }

    (anchors, edges)
}

#[inline]
fn nearest_image_shift(diff: f64, box_len: f64) -> f64 {
    if diff.abs() <= 0.5 * box_len {
        0.0
    } else {
        -(diff / box_len).round() * box_len
    }
}

/// Unwrap a trajectory to remove periodic boundary artifacts.
///
/// # Arguments
/// * `trajectory` - Frames of [n_atoms] positions
/// * `box_dimensions` - Box [x, y, z] per frame
///
/// # Returns
/// Unwrapped trajectory
pub fn unwrap_system(
    trajectory: &[Vec<[f64; 3]>],
    box_dimensions: &[[f64; 3]],
) -> Result<Vec<Vec<[f64; 3]>>, String> {
    unwrap_system_fragments(trajectory, box_dimensions, None, None)
}

/// Unwrap a trajectory using optional explicit `fragment_indices` and/or [`Topology`] bonds.
pub fn unwrap_system_fragments(
    trajectory: &[Vec<[f64; 3]>],
    box_dimensions: &[[f64; 3]],
    fragment_indices: Option<&[usize]>,
    topology: Option<&Topology>,
) -> Result<Vec<Vec<[f64; 3]>>, String> {
    let num_frames = trajectory.len();
    if box_dimensions.len() != num_frames {
        return Err("Number of box dimensions must match number of frames".to_string());
    }
    if num_frames == 0 {
        return Ok(Vec::new());
    }

    let num_atoms = trajectory[0].len();
    for (idx, frame) in trajectory.iter().enumerate() {
        if frame.len() != num_atoms {
            return Err(format!(
                "Frame {idx} has {} atoms, expected {num_atoms}",
                frame.len()
            ));
        }
    }
    if num_atoms > 0 {
        for (idx, b) in box_dimensions.iter().enumerate() {
            if b.iter().any(|&len| !len.is_finite() || len <= 0.0) {
                return Err(format!(
                    "Frame {idx} has invalid box dimensions {b:?}; lengths must be positive"
                ));
            }
        }
    }
    if let Some(frags) = fragment_indices {
        if frags.len() != num_atoms {
            return Err(format!(
                "fragment_indices length ({}) must match number of atoms ({})",
                frags.len(),
                num_atoms
            ));
        }
    }
    if let Some(topo) = topology {
        if topo.n_atoms() != num_atoms {
            return Err(format!(
                "topology atom count ({}) must match trajectory atom count ({})",
                topo.n_atoms(),
                num_atoms
            ));
        }
    }

    let (anchors, edges) = build_spanning_forest(num_atoms, fragment_indices, topology);

    let mut result = Vec::with_capacity(num_frames);

    // Frame 0: make each fragment whole using minimum-image shifts.
    let mut frame0 = trajectory[0].clone();
    let box0 = &box_dimensions[0];
    for &(parent, child) in &edges {
        for d in 0..3 {
            let diff = frame0[child][d] - frame0[parent][d];
            frame0[child][d] += nearest_image_shift(diff, box0[d]);
        }
    }
    result.push(frame0);

    for frame_idx in 1..num_frames {
        let box_dims = &box_dimensions[frame_idx];
        let prev = &result[frame_idx - 1];
        let mut frame = trajectory[frame_idx].clone();

        for &anchor in &anchors {
            for d in 0..3 {
                let diff = frame[anchor][d] - prev[anchor][d];
                frame[anchor][d] += nearest_image_shift(diff, box_dims[d]);
            }
        }
        for &(parent, child) in &edges {
            for d in 0..3 {
                let dr_prev = prev[child][d] - prev[parent][d];
                let dr_curr = frame[child][d] - frame[parent][d];
                frame[child][d] += nearest_image_shift(dr_curr - dr_prev, box_dims[d]);
            }
        }

        result.push(frame);
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwrap_system_fragments_makes_broken_frame0_whole_and_tracks_frames() {
        // Box is 10x10x10 Å.
        // Fragment 0 (atoms 0, 1) is split across x-boundary in frame 0:
        // true positions [9.6, 10.4] wrapped to [9.6, 0.4] (bond length 0.8 Å).
        // Fragment 1 (atom 2) is an independent molecule at x = 2.0.
        // In frame 1, fragment 0 moves +0.6 Å to true [10.2, 11.0], wrapped to [0.2, 1.0].
        let trajectory = vec![
            vec![[9.6, 5.0, 5.0], [0.4, 5.0, 5.0], [2.0, 5.0, 5.0]],
            vec![[0.2, 5.0, 5.0], [1.0, 5.0, 5.0], [2.3, 5.0, 5.0]],
        ];
        let boxes = vec![[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]];
        let fragments = [0usize, 0, 1];

        let out = unwrap_system_fragments(&trajectory, &boxes, Some(&fragments), None)
            .expect("unwrap_system_fragments should succeed");

        assert!((out[0][0][0] - 9.6).abs() < 1e-12);
        assert!((out[0][1][0] - 10.4).abs() < 1e-12);
        assert!((out[0][2][0] - 2.0).abs() < 1e-12);

        assert!((out[1][0][0] - 10.2).abs() < 1e-12);
        assert!((out[1][1][0] - 11.0).abs() < 1e-12);
        assert!((out[1][2][0] - 2.3).abs() < 1e-12);
    }

    #[test]
    fn unwrap_system_infers_fragments_and_bfs_spanning_tree_from_topology_bonds() {
        use crate::topology::{Atom, Bond, BondType, LjTable, TopologyBuilder};

        // 4 atoms:
        // - Branched molecule: atom 0 bonded to atom 2 AND atom 0 bonded to atom 3,
        //   placed so atoms 2 and 3 are > half_box apart from each other acrossatom 0!
        //   (Sequential chain 0 -> 2 -> 3 would see |x3 - x2| = 6.0 > 5.0 and wrap atom 3 wrong,
        //   whereas bond BFS 0 -> 2 and 0 -> 3 sees |3.0| <= 5.0 on each bond!)
        // - Separate ion: atom 1 (no bonds).
        let mut b = TopologyBuilder::new("branched_plus_ion");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.7, 0.1)]));
        b.add_residue("MOL");
        for name in ["C0", "NA", "C2", "C3"] {
            b.add_atom(Atom {
                name: name.into(),
                amber_type: "C".into(),
                lj_type: 0,
                charge: 0.0,
                atomic_number: 6,
                mass: 12.0,
                radius: 1.7,
                screen: 0.72,
            });
        }
        let bt = b.add_bond_type(BondType { k: 300.0, r0: 3.0 });
        b.add_bond(Bond { i: 0, j: 2, ty: bt });
        b.add_bond(Bond { i: 0, j: 3, ty: bt });
        let topo = b.build().unwrap();

        assert_eq!(fragment_indices_from_topology(&topo), vec![0, 1, 0, 0]);

        // True frame 0: atom 0 at x=9.0, atom 2 at x=6.0 (-3.0 from 0), atom 3 at x=12.0 (+3.0 from 0, wrapped to 2.0).
        // Notice |x3_true - x2_true| = 6.0 > half_box (5.0), so only bond-graph BFS from 0 places atom 3 at 12.0!
        let trajectory = vec![vec![
            [9.0, 5.0, 5.0],
            [1.0, 5.0, 5.0],
            [6.0, 5.0, 5.0],
            [2.0, 5.0, 5.0],
        ]];
        let boxes = vec![[10.0, 10.0, 10.0]];

        let out = unwrap_system_fragments(&trajectory, &boxes, None, Some(&topo)).unwrap();
        assert!((out[0][0][0] - 9.0).abs() < 1e-12);
        assert!((out[0][1][0] - 1.0).abs() < 1e-12);
        assert!((out[0][2][0] - 6.0).abs() < 1e-12);
        assert!((out[0][3][0] - 12.0).abs() < 1e-12);
    }

    #[test]
    fn unwrap_system_fragments_keeps_fragment_coherent_at_half_box_branch_cut_and_validates_inputs()
    {
        // Anchor moves +4.9 Å (4.5 -> 9.4), partner moves +5.2 Å (6.0 -> 11.2, wrapped to 1.2)
        // in a 10 Å -> 10.2 Å NPT box: frame 1 wrapped is [9.4, 1.0].
        // Without fragment coherence, atom 1 sees 1.0 - 6.0 = -5.0 (> -5.1) and stays at 1.0 (8.4 Å tear!).
        let traj = vec![
            vec![[4.5, 0.0, 0.0], [6.0, 0.0, 0.0]],
            vec![[9.4, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ];
        let boxes = vec![[10.0, 10.0, 10.0], [10.2, 10.2, 10.2]];
        let out = unwrap_system_fragments(&traj, &boxes, Some(&[0, 0]), None).unwrap();
        assert!((out[1][0][0] - 9.4).abs() < 1e-12);
        assert!((out[1][1][0] - 11.2).abs() < 1e-12);

        // Zero or negative box dimensions must error instead of producing NaN.
        assert!(unwrap_system_fragments(
            &traj,
            &[[0.0, 10.0, 10.0], [10.0, 10.0, 10.0]],
            None,
            None
        )
        .is_err());
        // Mismatched atom count across frames must error instead of panicking.
        let ragged = vec![
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            vec![[0.0, 0.0, 0.0]],
        ];
        assert!(unwrap_system_fragments(&ragged, &boxes, None, None).is_err());
        // Bad fragment_indices length must error.
        assert!(unwrap_system_fragments(&traj, &boxes, Some(&[0]), None).is_err());
    }
}
