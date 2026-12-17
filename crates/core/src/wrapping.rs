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

/// An unwrapped trajectory in flat frame-major layout: positions and per-frame box edge lengths, in Å.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatUnwrappedTrajectory {
    /// Flattened positions of length `n_frames * n_atoms` in frame-major order (Å).
    pub positions: Vec<[f64; 3]>,
    pub n_frames: usize,
    pub n_atoms: usize,
    pub box_lengths: Vec<[f64; 3]>,
}

/// An unwrapped trajectory: positions and per-frame box edge lengths, in Å.
#[derive(Debug, Clone, PartialEq)]
pub struct UnwrappedTrajectory {
    pub positions: Vec<Vec<[f64; 3]>>,
    pub box_lengths: Vec<[f64; 3]>,
}

/// Read `range` of a DCD file and unwrap it directly into a single flat coordinate buffer
/// `(n_frames * n_atoms)`, avoiding `Vec<Vec<[f64; 3]>>` per-frame allocations.
pub fn unwrap_dcd_flat(
    path: impl AsRef<Path>,
    range: FrameRange,
    fragment_indices: Option<&[usize]>,
    topology: Option<&Topology>,
) -> Result<FlatUnwrappedTrajectory, UnwrapDcdError> {
    let mut reader = DcdReader::open(path)
        .map_err(|e| UnwrapDcdError::Io(format!("Failed to open DCD: {}", e)))?;
    if !reader.header().has_unit_cell {
        return Err(UnwrapDcdError::Invalid(
            "DCD file does not contain unit cell information required for unwrapping".into(),
        ));
    }
    if range.stride == 0 {
        return Err(UnwrapDcdError::Invalid(
            "stride must be at least 1".to_string(),
        ));
    }
    let end = range
        .end
        .unwrap_or(reader.n_frames())
        .min(reader.n_frames());
    if range.start >= end {
        return Err(UnwrapDcdError::Invalid(format!(
            "start_frame ({}) must be less than end_frame ({})",
            range.start, end
        )));
    }

    let indices = (range.start..end).step_by(range.stride);
    let n_frames = indices.len();
    let n_atoms = reader.n_atoms();
    let total = n_frames.checked_mul(n_atoms).ok_or_else(|| {
        UnwrapDcdError::Invalid("Unwrapped trajectory size overflows usize".to_string())
    })?;

    let mut positions = vec![[0.0; 3]; total];
    let mut box_lengths = Vec::with_capacity(n_frames);
    let mut unwrapper = FragmentUnwrapper::new(n_atoms, fragment_indices, topology)
        .map_err(|e| UnwrapDcdError::Invalid(format!("Unwrapping failed: {}", e)))?;

    for (out_idx, frame_idx) in indices.enumerate() {
        let frame_slice = &mut positions[out_idx * n_atoms..(out_idx + 1) * n_atoms];
        let unit_cell = reader
            .read_frame_at_index_into(frame_idx, frame_slice)
            .map_err(UnwrapDcdError::Io)?;
        let lengths = unit_cell.map(|c| [c[0], c[1], c[2]]).ok_or_else(|| {
            UnwrapDcdError::Invalid(format!("Frame {} missing unit cell information", frame_idx))
        })?;
        unwrapper
            .unwrap_frame_in_place(frame_slice, lengths)
            .map_err(|e| UnwrapDcdError::Invalid(format!("Unwrapping failed: {}", e)))?;
        box_lengths.push(lengths);
    }

    Ok(FlatUnwrappedTrajectory {
        positions,
        n_frames,
        n_atoms,
        box_lengths,
    })
}

/// Read `range` of a DCD file and unwrap it with [`FragmentUnwrapper`].
///
/// Every selected frame must carry a unit cell. Optional `fragment_indices` and/or `topology`
/// reconstruct broken covalent Fragments in the initial frame and unwrap multi-atom Fragments
/// coherently across frames.
pub fn unwrap_dcd(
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

    let mut positions = Vec::new();
    let mut box_lengths = Vec::new();
    let mut unwrapper: Option<FragmentUnwrapper> = None;

    for frame in reader.frames(range).map_err(UnwrapDcdError::Invalid)? {
        let mut frame = frame.map_err(UnwrapDcdError::Io)?;
        let lengths = frame.box_lengths().ok_or_else(|| {
            UnwrapDcdError::Invalid(format!(
                "Frame {} missing unit cell information",
                frame.index
            ))
        })?;
        let state = match unwrapper.as_mut() {
            Some(u) => u,
            None => {
                let u = FragmentUnwrapper::new(frame.positions.len(), fragment_indices, topology)
                    .map_err(|e| {
                    UnwrapDcdError::Invalid(format!("Unwrapping failed: {}", e))
                })?;
                unwrapper.insert(u)
            }
        };
        state
            .unwrap_frame_in_place(&mut frame.positions, lengths)
            .map_err(|e| UnwrapDcdError::Invalid(format!("Unwrapping failed: {}", e)))?;
        positions.push(frame.positions);
        box_lengths.push(lengths);
    }

    Ok(UnwrappedTrajectory {
        positions,
        box_lengths,
    })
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

fn bfs_component(
    start: usize,
    adj: &[Vec<usize>],
    visited: &mut [bool],
    queue: &mut VecDeque<usize>,
    mut allow_neighbor: impl FnMut(usize) -> bool,
    mut on_edge: impl FnMut(usize, usize),
) {
    visited[start] = true;
    queue.clear();
    queue.push_back(start);
    while let Some(u) = queue.pop_front() {
        for &v in &adj[u] {
            if !visited[v] && allow_neighbor(v) {
                visited[v] = true;
                on_edge(u, v);
                queue.push_back(v);
            }
        }
    }
}

/// Infer 0-based connected-component fragment indices from [`Topology::bonds`].
pub fn fragment_indices_from_topology(topology: &Topology) -> Vec<usize> {
    let n = topology.n_atoms();
    let adj = bond_adjacency(n, topology.bonds());
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut fragments = vec![0usize; n];
    let mut next_frag = 0usize;

    for start in 0..n {
        if visited[start] {
            continue;
        }
        fragments[start] = next_frag;
        bfs_component(
            start,
            &adj,
            &mut visited,
            &mut queue,
            |_| true,
            |_, v| fragments[v] = next_frag,
        );
        next_frag += 1;
    }

    fragments
}

struct SpanningForest {
    anchors: Vec<usize>,
    edges: Vec<(usize, usize)>,
    /// Inter-component `(primary_anchor, secondary_anchor)` links tracked incrementally
    /// across frames `1..num_frames` after frame-0 centroid assembly.
    complex_links: Vec<(usize, usize)>,
    /// Multi-component groups sharing a single `fragment_indices` ID when `topology` is present,
    /// assembled in frame 0 by centroid minimum-image around `components[0]`.
    complex_groups: Vec<Vec<Vec<usize>>>,
}

fn geometric_center(coords: &[[f64; 3]], atoms: &[usize]) -> [f64; 3] {
    let inv_n = 1.0 / (atoms.len() as f64);
    let mut c = [0.0; 3];
    for &a in atoms {
        c[0] += coords[a][0];
        c[1] += coords[a][1];
        c[2] += coords[a][2];
    }
    [c[0] * inv_n, c[1] * inv_n, c[2] * inv_n]
}

fn build_spanning_forest(
    num_atoms: usize,
    fragment_indices: Option<&[usize]>,
    topology: Option<&Topology>,
) -> SpanningForest {
    let mut anchors = Vec::new();
    let mut edges = Vec::new();
    let mut complex_links = Vec::new();
    let mut complex_groups = Vec::new();

    match (fragment_indices, topology) {
        (None, None) => {
            anchors.extend(0..num_atoms);
        }
        (None, Some(topo)) => {
            let adj = bond_adjacency(num_atoms, topo.bonds());
            let mut visited = vec![false; num_atoms];
            let mut queue = VecDeque::new();
            for start in 0..num_atoms {
                if visited[start] {
                    continue;
                }
                anchors.push(start);
                bfs_component(
                    start,
                    &adj,
                    &mut visited,
                    &mut queue,
                    |_| true,
                    |u, v| edges.push((u, v)),
                );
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
            let mut queue = VecDeque::new();
            for group in groups {
                let primary_anchor = group[0];
                let target_frag = frags[primary_anchor];
                anchors.push(primary_anchor);
                let mut components = Vec::new();
                for &start in &group {
                    if visited[start] {
                        continue;
                    }
                    if start != primary_anchor {
                        complex_links.push((primary_anchor, start));
                    }
                    let mut comp = vec![start];
                    bfs_component(
                        start,
                        &adj,
                        &mut visited,
                        &mut queue,
                        |v| frags[v] == target_frag,
                        |u, v| {
                            edges.push((u, v));
                            comp.push(v);
                        },
                    );
                    components.push(comp);
                }
                if components.len() > 1 {
                    complex_groups.push(components);
                }
            }
        }
    }

    SpanningForest {
        anchors,
        edges,
        complex_links,
        complex_groups,
    }
}

#[derive(Clone, Copy)]
struct FrameBox {
    dims: [f64; 3],
    half: [f64; 3],
    inv: [f64; 3],
}

impl FrameBox {
    #[inline]
    fn new(dims: [f64; 3]) -> Self {
        Self {
            dims,
            half: [0.5 * dims[0], 0.5 * dims[1], 0.5 * dims[2]],
            inv: [1.0 / dims[0], 1.0 / dims[1], 1.0 / dims[2]],
        }
    }

    #[inline]
    fn shift(&self, diff: f64, d: usize) -> f64 {
        if diff.abs() <= self.half[d] {
            0.0
        } else {
            -(diff * self.inv[d]).round() * self.dims[d]
        }
    }
}

fn assemble_components_by_centroid(
    coords: &mut [[f64; 3]],
    components: &[Vec<usize>],
    frame_box: &FrameBox,
) {
    if components.len() <= 1 {
        return;
    }
    let ref_center = geometric_center(coords, &components[0]);
    for comp in &components[1..] {
        let comp_center = geometric_center(coords, comp);
        let shift = [
            frame_box.shift(comp_center[0] - ref_center[0], 0),
            frame_box.shift(comp_center[1] - ref_center[1], 1),
            frame_box.shift(comp_center[2] - ref_center[2], 2),
        ];
        for &atom in comp {
            coords[atom][0] += shift[0];
            coords[atom][1] += shift[1];
            coords[atom][2] += shift[2];
        }
    }
}

/// Re-image a single coordinate frame in place using `bonds` and orthorhombic `box_dims` (Å).
///
/// Each bonded component is unwrapped internally via minimum-image shifts, then all secondary
/// components are shifted by box multiples so their centroids lie in the nearest image of the
/// first component's centroid.
pub fn reimage_frame(coords: &mut [[f64; 3]], bonds: &[Bond], box_dims: [f64; 3]) {
    let n_atoms = coords.len();
    if n_atoms <= 1 || box_dims.iter().any(|&l| !l.is_finite() || l <= 0.0) {
        return;
    }
    let frame_box = FrameBox::new(box_dims);
    let adj = bond_adjacency(n_atoms, bonds);
    let mut visited = vec![false; n_atoms];
    let mut queue = VecDeque::new();
    let mut components = Vec::new();

    for start in 0..n_atoms {
        if visited[start] {
            continue;
        }
        let mut comp = vec![start];
        bfs_component(
            start,
            &adj,
            &mut visited,
            &mut queue,
            |_| true,
            |u, v| {
                for d in 0..3 {
                    let diff = coords[v][d] - coords[u][d];
                    coords[v][d] += frame_box.shift(diff, d);
                }
                comp.push(v);
            },
        );
        components.push(comp);
    }

    assemble_components_by_centroid(coords, &components, &frame_box);
}

/// Why [`unwrap_system`] failed.
#[derive(Debug, Clone, PartialEq)]
pub enum UnwrapError {
    BoxFrameMismatch {
        boxes: usize,
        frames: usize,
    },
    AtomCountMismatch {
        frame: usize,
        got: usize,
        expected: usize,
    },
    InvalidBoxDimensions {
        frame: usize,
        dims: [f64; 3],
    },
    FragmentIndicesLengthMismatch {
        got: usize,
        expected: usize,
    },
    TopologyAtomMismatch {
        got: usize,
        expected: usize,
    },
    BufferLengthMismatch {
        got: usize,
        expected: usize,
    },
}

impl std::fmt::Display for UnwrapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BoxFrameMismatch { boxes, frames } => write!(
                f,
                "Number of box dimensions ({boxes}) must match number of frames ({frames})"
            ),
            Self::AtomCountMismatch {
                frame,
                got,
                expected,
            } => write!(f, "Frame {frame} has {got} atoms, expected {expected}"),
            Self::InvalidBoxDimensions { frame, dims } => write!(
                f,
                "Frame {frame} has invalid box dimensions {dims:?}; lengths must be positive"
            ),
            Self::FragmentIndicesLengthMismatch { got, expected } => write!(
                f,
                "fragment_indices length ({got}) must match number of atoms ({expected})"
            ),
            Self::TopologyAtomMismatch { got, expected } => write!(
                f,
                "topology atom count ({got}) must match trajectory atom count ({expected})"
            ),
            Self::BufferLengthMismatch { got, expected } => write!(
                f,
                "coordinate buffer length ({got}) does not match expected length ({expected})"
            ),
        }
    }
}

impl std::error::Error for UnwrapError {}

fn validate_box_dims(frame: usize, dims: [f64; 3]) -> Result<(), UnwrapError> {
    if dims.iter().any(|&len| !len.is_finite() || len <= 0.0) {
        return Err(UnwrapError::InvalidBoxDimensions { frame, dims });
    }
    Ok(())
}

fn validate_all_boxes(n_atoms: usize, box_dimensions: &[[f64; 3]]) -> Result<(), UnwrapError> {
    if n_atoms > 0 {
        for (idx, &b) in box_dimensions.iter().enumerate() {
            validate_box_dims(idx, b)?;
        }
    }
    Ok(())
}

fn validate_fragment_and_topology(
    n_atoms: usize,
    fragment_indices: Option<&[usize]>,
    topology: Option<&Topology>,
) -> Result<(), UnwrapError> {
    if let Some(frags) = fragment_indices {
        if frags.len() != n_atoms {
            return Err(UnwrapError::FragmentIndicesLengthMismatch {
                got: frags.len(),
                expected: n_atoms,
            });
        }
    }
    if let Some(topo) = topology {
        if topo.n_atoms() != n_atoms {
            return Err(UnwrapError::TopologyAtomMismatch {
                got: topo.n_atoms(),
                expected: n_atoms,
            });
        }
    }
    Ok(())
}

fn unwrap_frame_0(forest: &SpanningForest, frame0: &mut [[f64; 3]], frame_box: &FrameBox) {
    for &(parent, child) in &forest.edges {
        for d in 0..3 {
            let diff = frame0[child][d] - frame0[parent][d];
            frame0[child][d] += frame_box.shift(diff, d);
        }
    }
    for components in &forest.complex_groups {
        assemble_components_by_centroid(frame0, components, frame_box);
    }
}

fn unwrap_frame_next(
    forest: &SpanningForest,
    prev_raw: &[[f64; 3]],
    prev_unwrapped: &[[f64; 3]],
    curr_raw: &[[f64; 3]],
    out: &mut [[f64; 3]],
    frame_box: &FrameBox,
) {
    for &anchor in &forest.anchors {
        for d in 0..3 {
            let raw_delta = curr_raw[anchor][d] - prev_raw[anchor][d];
            let step = raw_delta + frame_box.shift(raw_delta, d);
            out[anchor][d] = prev_unwrapped[anchor][d] + step;
        }
    }
    for &(parent, child) in forest.complex_links.iter().chain(&forest.edges) {
        for d in 0..3 {
            let dr_prev = prev_unwrapped[child][d] - prev_unwrapped[parent][d];
            let dr_raw = curr_raw[child][d] - curr_raw[parent][d];
            let dr_curr = dr_raw + frame_box.shift(dr_raw - dr_prev, d);
            out[child][d] = out[parent][d] + dr_curr;
        }
    }
}

/// Stateful streaming periodic boundary unwrapper for covalent Fragments.
///
/// Precomputes the spanning forest once and unwraps frames sequentially in place
/// without per-frame allocations.
pub struct FragmentUnwrapper {
    num_atoms: usize,
    forest: SpanningForest,
    prev_raw: Vec<[f64; 3]>,
    curr_raw: Vec<[f64; 3]>,
    prev_unwrapped: Vec<[f64; 3]>,
    frame_index: usize,
}

impl FragmentUnwrapper {
    /// Create a streaming unwrapper for `num_atoms` atoms.
    pub fn new(
        num_atoms: usize,
        fragment_indices: Option<&[usize]>,
        topology: Option<&Topology>,
    ) -> Result<Self, UnwrapError> {
        validate_fragment_and_topology(num_atoms, fragment_indices, topology)?;
        let forest = build_spanning_forest(num_atoms, fragment_indices, topology);
        Ok(Self {
            num_atoms,
            forest,
            prev_raw: vec![[0.0; 3]; num_atoms],
            curr_raw: vec![[0.0; 3]; num_atoms],
            prev_unwrapped: vec![[0.0; 3]; num_atoms],
            frame_index: 0,
        })
    }

    /// Unwrap the next trajectory frame in place using orthorhombic `box_dims` (Å).
    pub fn unwrap_frame_in_place(
        &mut self,
        coords: &mut [[f64; 3]],
        box_dims: [f64; 3],
    ) -> Result<(), UnwrapError> {
        if coords.len() != self.num_atoms {
            return Err(UnwrapError::AtomCountMismatch {
                frame: self.frame_index,
                got: coords.len(),
                expected: self.num_atoms,
            });
        }
        if self.num_atoms == 0 {
            self.frame_index += 1;
            return Ok(());
        }
        validate_box_dims(self.frame_index, box_dims)?;
        let frame_box = FrameBox::new(box_dims);

        if self.frame_index == 0 {
            self.prev_raw.copy_from_slice(coords);
            unwrap_frame_0(&self.forest, coords, &frame_box);
            self.prev_unwrapped.copy_from_slice(coords);
        } else {
            self.curr_raw.copy_from_slice(coords);
            unwrap_frame_next(
                &self.forest,
                &self.prev_raw,
                &self.prev_unwrapped,
                &self.curr_raw,
                coords,
                &frame_box,
            );
            std::mem::swap(&mut self.prev_raw, &mut self.curr_raw);
            self.prev_unwrapped.copy_from_slice(coords);
        }
        self.frame_index += 1;
        Ok(())
    }
}

/// Unwrap a contiguous trajectory into a preallocated output slice.
///
/// `coords` and `out` store `n_frames * n_atoms` positions with `n_atoms` stride per frame.
pub fn unwrap_system_into(
    coords: &[[f64; 3]],
    n_atoms: usize,
    box_dimensions: &[[f64; 3]],
    fragment_indices: Option<&[usize]>,
    topology: Option<&Topology>,
    out: &mut [[f64; 3]],
) -> Result<(), UnwrapError> {
    let num_frames = box_dimensions.len();
    let expected_len = num_frames.saturating_mul(n_atoms);
    if coords.len() != expected_len {
        return Err(UnwrapError::BufferLengthMismatch {
            got: coords.len(),
            expected: expected_len,
        });
    }
    if out.len() != expected_len {
        return Err(UnwrapError::BufferLengthMismatch {
            got: out.len(),
            expected: expected_len,
        });
    }
    if num_frames == 0 {
        return Ok(());
    }
    validate_all_boxes(n_atoms, box_dimensions)?;
    validate_fragment_and_topology(n_atoms, fragment_indices, topology)?;
    if n_atoms == 0 {
        return Ok(());
    }

    let forest = build_spanning_forest(n_atoms, fragment_indices, topology);

    let frame0_out = &mut out[..n_atoms];
    frame0_out.copy_from_slice(&coords[..n_atoms]);
    let box0 = FrameBox::new(box_dimensions[0]);
    unwrap_frame_0(&forest, frame0_out, &box0);

    for frame_idx in 1..num_frames {
        let prev_start = (frame_idx - 1) * n_atoms;
        let curr_start = frame_idx * n_atoms;
        let curr_end = curr_start + n_atoms;
        let prev_raw = &coords[prev_start..curr_start];
        let curr_raw = &coords[curr_start..curr_end];
        let (done, rest) = out.split_at_mut(curr_start);
        let prev_unwrapped = &done[prev_start..curr_start];
        let curr_out = &mut rest[..n_atoms];
        let frame_box = FrameBox::new(box_dimensions[frame_idx]);
        unwrap_frame_next(
            &forest,
            prev_raw,
            prev_unwrapped,
            curr_raw,
            curr_out,
            &frame_box,
        );
    }

    Ok(())
}

/// Unwrap a contiguous trajectory in place.
///
/// `coords` stores `n_frames * n_atoms` positions with `n_atoms` stride per frame.
pub fn unwrap_system_in_place(
    coords: &mut [[f64; 3]],
    n_atoms: usize,
    box_dimensions: &[[f64; 3]],
    fragment_indices: Option<&[usize]>,
    topology: Option<&Topology>,
) -> Result<(), UnwrapError> {
    let num_frames = box_dimensions.len();
    let expected_len = num_frames.saturating_mul(n_atoms);
    if coords.len() != expected_len {
        return Err(UnwrapError::BufferLengthMismatch {
            got: coords.len(),
            expected: expected_len,
        });
    }
    if num_frames == 0 {
        return Ok(());
    }
    validate_all_boxes(n_atoms, box_dimensions)?;
    let mut unwrapper = FragmentUnwrapper::new(n_atoms, fragment_indices, topology)?;
    if n_atoms == 0 {
        return Ok(());
    }
    for (frame, &box_dims) in coords.chunks_exact_mut(n_atoms).zip(box_dimensions.iter()) {
        unwrapper.unwrap_frame_in_place(frame, box_dims)?;
    }
    Ok(())
}

/// Unwrap a trajectory to remove periodic boundary artifacts.
///
/// When `fragment_indices` and/or `topology` is supplied, fragments are made whole in frame 0
/// and unwrapped coherently across frames using incremental minimum-image displacements.
pub fn unwrap_system(
    trajectory: &[Vec<[f64; 3]>],
    box_dimensions: &[[f64; 3]],
    fragment_indices: Option<&[usize]>,
    topology: Option<&Topology>,
) -> Result<Vec<Vec<[f64; 3]>>, UnwrapError> {
    let num_frames = trajectory.len();
    if box_dimensions.len() != num_frames {
        return Err(UnwrapError::BoxFrameMismatch {
            boxes: box_dimensions.len(),
            frames: num_frames,
        });
    }
    if num_frames == 0 {
        return Ok(Vec::new());
    }

    let num_atoms = trajectory[0].len();
    for (idx, frame) in trajectory.iter().enumerate() {
        if frame.len() != num_atoms {
            return Err(UnwrapError::AtomCountMismatch {
                frame: idx,
                got: frame.len(),
                expected: num_atoms,
            });
        }
    }
    validate_all_boxes(num_atoms, box_dimensions)?;
    validate_fragment_and_topology(num_atoms, fragment_indices, topology)?;

    let forest = build_spanning_forest(num_atoms, fragment_indices, topology);
    let mut result = Vec::with_capacity(num_frames);

    // Frame 0: make each bonded component whole using minimum-image shifts, then assemble
    // multi-component fragments by centroid minimum-image around their primary component.
    let mut frame0 = trajectory[0].clone();
    if num_atoms > 0 {
        let box0 = FrameBox::new(box_dimensions[0]);
        unwrap_frame_0(&forest, &mut frame0, &box0);
    }
    result.push(frame0);

    // Subsequent frames: accumulate frame-to-frame minimum-image anchor displacements
    // (immune to NPT box-size drift across many boundary crossings) and preserve
    // intra-fragment bond/edge continuity relative to the prior frame.
    for frame_idx in 1..num_frames {
        let mut frame = vec![[0.0; 3]; num_atoms];
        if num_atoms > 0 {
            let frame_box = FrameBox::new(box_dimensions[frame_idx]);
            unwrap_frame_next(
                &forest,
                &trajectory[frame_idx - 1],
                &result[frame_idx - 1],
                &trajectory[frame_idx],
                &mut frame,
                &frame_box,
            );
        }
        result.push(frame);
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwrap_system_makes_broken_frame0_whole_and_tracks_frames() {
        let trajectory = vec![
            vec![[9.6, 5.0, 5.0], [0.4, 5.0, 5.0], [2.0, 5.0, 5.0]],
            vec![[0.2, 5.0, 5.0], [1.0, 5.0, 5.0], [2.3, 5.0, 5.0]],
        ];
        let boxes = vec![[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]];
        let fragments = [0usize, 0, 1];

        let out = unwrap_system(&trajectory, &boxes, Some(&fragments), None)
            .expect("unwrap_system should succeed");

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

        let trajectory = vec![vec![
            [9.0, 5.0, 5.0],
            [1.0, 5.0, 5.0],
            [6.0, 5.0, 5.0],
            [2.0, 5.0, 5.0],
        ]];
        let boxes = vec![[10.0, 10.0, 10.0]];

        let out = unwrap_system(&trajectory, &boxes, None, Some(&topo)).unwrap();
        assert!((out[0][0][0] - 9.0).abs() < 1e-12);
        assert!((out[0][1][0] - 1.0).abs() < 1e-12);
        assert!((out[0][2][0] - 6.0).abs() < 1e-12);
        assert!((out[0][3][0] - 12.0).abs() < 1e-12);
    }

    #[test]
    fn unwrap_system_keeps_fragment_coherent_at_half_box_branch_cut_and_validates_inputs() {
        // True positions: frame 0 [4.5, 6.0] in L=10.0; frame 1 moves [+4.9, +5.2] to [9.4, 11.2] in L=10.2 => wrapped [9.4, 1.0].
        let traj = vec![
            vec![[4.5, 0.0, 0.0], [6.0, 0.0, 0.0]],
            vec![[9.4, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ];
        let boxes = vec![[10.0, 10.0, 10.0], [10.2, 10.2, 10.2]];
        let out = unwrap_system(&traj, &boxes, Some(&[0, 0]), None).unwrap();
        assert!((out[1][0][0] - 9.4).abs() < 1e-12);
        assert!((out[1][1][0] - 11.2).abs() < 1e-12);

        assert!(
            unwrap_system(&traj, &[[0.0, 10.0, 10.0], [10.0, 10.0, 10.0]], None, None).is_err()
        );
        let ragged = vec![
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            vec![[0.0, 0.0, 0.0]],
        ];
        assert!(unwrap_system(&ragged, &boxes, None, None).is_err());
        assert!(unwrap_system(&traj, &boxes, Some(&[0]), None).is_err());
    }

    #[test]
    fn unwrap_system_has_no_npt_drift_across_many_box_crossings() {
        // Step-by-step NPT MD trajectory: a 2-atom fragment (bond 1.2 Å) advances +3.0 Å per frame
        // for 40 frames (crossing ~11 periodic boundaries) while the box expands from 10.0 Å to 12.0 Å
        // (so k * ΔL > 11 Å > 0.5 * L_t, which causes curr_wrapped - prev_unwrapped to jump images!).
        let mut raw_traj = Vec::new();
        let mut boxes = Vec::new();
        let mut expected_x0 = Vec::new();

        let mut x0_wrapped = 9.6_f64; // split across frame-0 boundary (bond partner at 10.8 -> 0.8)
        let l0 = 10.0_f64;
        raw_traj.push(vec![
            [x0_wrapped, 0.0, 0.0],
            [(x0_wrapped + 1.2).rem_euclid(l0), 0.0, 0.0],
        ]);
        boxes.push([l0, l0, l0]);
        expected_x0.push(x0_wrapped);

        let mut x0_true = x0_wrapped;
        for t in 1..=40 {
            let l = 10.0 + (t as f64) * 0.05;
            x0_true += 3.0;
            x0_wrapped = (x0_wrapped + 3.0).rem_euclid(l);
            let x1_wrapped = (x0_wrapped + 1.2).rem_euclid(l);
            raw_traj.push(vec![[x0_wrapped, 0.0, 0.0], [x1_wrapped, 0.0, 0.0]]);
            boxes.push([l, l, l]);
            expected_x0.push(x0_true);
        }

        let out = unwrap_system(&raw_traj, &boxes, Some(&[0, 0]), None).unwrap();
        for (t, frame) in out.iter().enumerate() {
            assert!(
                (frame[0][0] - expected_x0[t]).abs() < 1e-10,
                "frame {t}: got {}, expected {}",
                frame[0][0],
                expected_x0[t]
            );
            assert!(
                ((frame[1][0] - frame[0][0]) - 1.2).abs() < 1e-10,
                "frame {t}: bond drifted to {}",
                frame[1][0] - frame[0][0]
            );
        }
    }

    #[test]
    fn unwrap_system_preserves_elongated_receptor_ligand_complex_via_centroid_assembly() {
        use crate::topology::{Atom, Bond, BondType, LjTable, TopologyBuilder};

        // Elongated 5-atom chain spanning x = 3..47 Å (centroid = 25 Å) in a 70 Å box,
        // plus a 2-atom ligand bound near the C-terminus at x = 46..48 Å (centroid = 47 Å).
        // Note: 46 - 3 = 43 > 35 (half-box), so anchor-to-anchor linking would wrongly shift
        // the ligand by -70 Å out of the pocket; centroid linking (47 - 25 = 22 <= 35) keeps it intact!
        let mut b = TopologyBuilder::new("elongated_complex");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.7, 0.1)]));
        let bt = b.add_bond_type(BondType { k: 300.0, r0: 11.0 });
        b.add_residue("PRO");
        for i in 0..5 {
            b.add_atom(Atom {
                name: format!("C{i}"),
                amber_type: "C".into(),
                lj_type: 0,
                charge: 0.0,
                atomic_number: 6,
                mass: 12.0,
                radius: 1.7,
                screen: 0.72,
            });
            if i > 0 {
                b.add_bond(Bond {
                    i: i - 1,
                    j: i,
                    ty: bt,
                });
            }
        }
        b.add_residue("LIG");
        for i in 0..2 {
            b.add_atom(Atom {
                name: format!("L{i}"),
                amber_type: "C".into(),
                lj_type: 0,
                charge: 0.0,
                atomic_number: 6,
                mass: 12.0,
                radius: 1.7,
                screen: 0.72,
            });
        }
        b.add_bond(Bond { i: 5, j: 6, ty: bt });
        let topo = b.build().unwrap();

        let intact = vec![vec![
            [3.0, 0.0, 0.0],
            [14.0, 0.0, 0.0],
            [25.0, 0.0, 0.0],
            [36.0, 0.0, 0.0],
            [47.0, 0.0, 0.0],
            [46.0, 2.0, 0.0],
            [48.0, 2.0, 0.0],
        ]];
        let boxes = vec![[70.0, 70.0, 70.0]];
        let same_complex = [0usize; 7];

        let out_intact = unwrap_system(&intact, &boxes, Some(&same_complex), Some(&topo)).unwrap();
        assert!((out_intact[0][5][0] - 46.0).abs() < 1e-12);
        assert!((out_intact[0][6][0] - 48.0).abs() < 1e-12);

        // Multi-frame NPT trajectory starting wrapped across x = 70 Å, advancing across the
        // half-box branch cut (+34.8 Å receptor vs +35.2 Å ligand) while box expands 70 -> 74 Å:
        // verifies both frame-0 centroid assembly AND zero NPT/half-box drift across frames 1..N!
        let base_offsets = [0.0_f64, 11.0, 22.0, 33.0, 44.0, 43.0, 45.0];
        let mut raw_traj = Vec::new();
        let mut npt_boxes = Vec::new();
        let mut expected = Vec::new();

        let mut x0_true = 28.0_f64;
        let mut x0_wrapped = 28.0_f64;
        for t in 0..=15 {
            let l = 70.0 + (t as f64) * 0.25;
            if t > 0 {
                x0_true += 34.8;
                x0_wrapped = (x0_wrapped + 34.8).rem_euclid(l);
            }
            let lig_wiggle = if t % 2 == 1 { 0.4 } else { 0.0 }; // pushes ligand step to 35.2 > 0.5*L!
            let mut true_frame = Vec::with_capacity(7);
            let mut wrapped_frame = Vec::with_capacity(7);
            for (i, &dx) in base_offsets.iter().enumerate() {
                let y = if i >= 5 { 2.0 } else { 0.0 };
                let rel = dx + if i >= 5 { lig_wiggle } else { 0.0 };
                true_frame.push([x0_true + rel, y, 0.0]);
                wrapped_frame.push([(x0_wrapped + rel).rem_euclid(l), y, 0.0]);
            }
            expected.push(true_frame);
            raw_traj.push(wrapped_frame);
            npt_boxes.push([l, l, l]);
        }

        let out_wrapped =
            unwrap_system(&raw_traj, &npt_boxes, Some(&same_complex), Some(&topo)).unwrap();
        for (t, (got, exp)) in out_wrapped.iter().zip(expected.iter()).enumerate() {
            for a in 0..7 {
                assert!(
                    (got[a][0] - exp[a][0]).abs() < 1e-10,
                    "frame {t} atom {a}: got {}, expected {}",
                    got[a][0],
                    exp[a][0]
                );
            }
        }
    }

    #[test]
    fn flat_into_in_place_and_fragment_unwrapper_match_unwrap_system() {
        use crate::topology::{Atom, Bond, BondType, LjTable, TopologyBuilder};

        let mut b = TopologyBuilder::new("flat_unwrap_complex");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.7, 0.1)]));
        let bt = b.add_bond_type(BondType { k: 300.0, r0: 1.5 });
        b.add_residue("MOL");
        for i in 0..4 {
            b.add_atom(Atom {
                name: format!("C{i}"),
                amber_type: "C".into(),
                lj_type: 0,
                charge: 0.0,
                atomic_number: 6,
                mass: 12.0,
                radius: 1.7,
                screen: 0.72,
            });
        }
        b.add_bond(Bond { i: 0, j: 1, ty: bt });
        b.add_bond(Bond { i: 2, j: 3, ty: bt });
        let topo = b.into_topology().unwrap();

        let n_atoms = 4;
        let n_frames = 8;
        let mut nested = Vec::with_capacity(n_frames);
        let mut flat = Vec::with_capacity(n_frames * n_atoms);
        let mut boxes = Vec::with_capacity(n_frames);
        let mut x0 = 9.4_f64;
        for t in 0..n_frames {
            let l = 10.0 + 0.1 * (t as f64);
            let frame = vec![
                [x0.rem_euclid(l), 1.0, 2.0],
                [(x0 + 1.2).rem_euclid(l), 1.0, 2.0],
                [(x0 + 2.5).rem_euclid(l), 2.0, 2.0],
                [(x0 + 3.7).rem_euclid(l), 2.0, 2.0],
            ];
            flat.extend_from_slice(&frame);
            nested.push(frame);
            boxes.push([l, l, l]);
            x0 += 2.8;
        }

        let frags = [0usize, 0, 0, 0];
        let modes: [(Option<&[usize]>, Option<&Topology>); 4] = [
            (None, None),
            (Some(&frags), None),
            (None, Some(&topo)),
            (Some(&frags), Some(&topo)),
        ];

        for (frag_opt, topo_opt) in modes {
            let expected = unwrap_system(&nested, &boxes, frag_opt, topo_opt).unwrap();

            let mut out = vec![[0.0; 3]; flat.len()];
            unwrap_system_into(&flat, n_atoms, &boxes, frag_opt, topo_opt, &mut out).unwrap();

            let mut in_place = flat.clone();
            unwrap_system_in_place(&mut in_place, n_atoms, &boxes, frag_opt, topo_opt).unwrap();

            let mut streamed = flat.clone();
            let mut unwrapper = FragmentUnwrapper::new(n_atoms, frag_opt, topo_opt).unwrap();
            for (t, frame) in streamed.chunks_exact_mut(n_atoms).enumerate() {
                unwrapper.unwrap_frame_in_place(frame, boxes[t]).unwrap();
            }

            for f in 0..n_frames {
                for a in 0..n_atoms {
                    let idx = f * n_atoms + a;
                    for d in 0..3 {
                        assert!(
                            (out[idx][d] - expected[f][a][d]).abs() < 1e-12,
                            "into mismatch at frame {f} atom {a} dim {d}"
                        );
                        assert!(
                            (in_place[idx][d] - expected[f][a][d]).abs() < 1e-12,
                            "in_place mismatch at frame {f} atom {a} dim {d}"
                        );
                        assert!(
                            (streamed[idx][d] - expected[f][a][d]).abs() < 1e-12,
                            "streamed mismatch at frame {f} atom {a} dim {d}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn flat_unwrap_validates_buffer_lengths_and_boxes() {
        let coords = vec![[1.0, 2.0, 3.0]; 6]; // 2 frames x 3 atoms
        let boxes = [[10.0, 10.0, 10.0]; 2];
        let mut out = [[0.0; 3]; 6];

        // Wrong coords length for n_frames * n_atoms
        assert!(unwrap_system_into(&coords[..5], 3, &boxes, None, None, &mut out[..5]).is_err());
        assert!(unwrap_system_in_place(&mut coords[..5].to_vec(), 3, &boxes, None, None).is_err());
        // Wrong output buffer length
        assert!(unwrap_system_into(&coords, 3, &boxes, None, None, &mut out[..3]).is_err());
        // Invalid box dimensions
        assert!(unwrap_system_in_place(
            &mut coords.clone(),
            3,
            &[[0.0, 10.0, 10.0], [10.0; 3]],
            None,
            None
        )
        .is_err());
        // Empty trajectory is valid
        assert!(unwrap_system_into(&[], 3, &[], None, None, &mut []).is_ok());
        assert!(unwrap_system_in_place(&mut [], 3, &[], None, None).is_ok());
    }
}
