//! Molecular graph with ring perception.
//!
//! Provides a generic adjacency-list representation of molecular topology
//! with ring detection (SSSR + relevant rings) and planarity checking.

use std::collections::{HashMap, HashSet, VecDeque};

use nalgebra::Matrix3;

// ============================================================================
// Data Structures
// ============================================================================

/// A ring: ordered list of atom indices forming a cycle.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Ring {
    /// Atom indices in traversal order.
    pub atoms: Vec<usize>,
}

/// Molecular graph with adjacency list representation.
#[derive(Debug, Clone)]
pub struct MolGraph {
    /// Number of atoms.
    pub n_atoms: usize,
    /// Adjacency list: for each atom, the list of bonded atom indices.
    pub neighbors: Vec<Vec<usize>>,
    /// Bond pairs (atom1, atom2) with atom1 < atom2.
    pub bonds: Vec<(usize, usize)>,
}

// ============================================================================
// Construction
// ============================================================================

impl MolGraph {
    /// Create a new molecular graph from atom count and bond pairs.
    ///
    /// Bond pairs should be 0-based atom indices. Duplicate/self bonds are ignored.
    pub fn new(n_atoms: usize, bonds: &[(usize, usize)]) -> Self {
        let mut neighbors = vec![Vec::new(); n_atoms];
        let mut bond_set = Vec::new();

        for &(a, b) in bonds {
            if a == b || a >= n_atoms || b >= n_atoms {
                continue;
            }
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            if !neighbors[lo].contains(&hi) {
                neighbors[lo].push(hi);
                neighbors[hi].push(lo);
                bond_set.push((lo, hi));
            }
        }

        Self {
            n_atoms,
            neighbors,
            bonds: bond_set,
        }
    }

    /// Find all relevant rings (union of all Minimum Cycle Bases) up to `max_size` atoms.
    ///
    /// Runs in polynomial time by peeling the 2-core, decomposing into biconnected
    /// components, generating shortest-path candidate cycles per block, and filtering
    /// via incremental GF(2) Gaussian elimination by cycle length.
    /// Returns rings sorted by size.
    pub fn find_rings(&self, max_size: usize) -> Vec<Ring> {
        if self.n_atoms < 3 || self.bonds.len() < 3 || max_size < 3 {
            return Vec::new();
        }

        let core_adj = self.peel_2_core();
        let blocks = biconnected_components(&core_adj);

        let mut all_rings = Vec::new();
        for block_edges in blocks {
            if block_edges.len() < 3 {
                continue;
            }
            relevant_rings_in_block(&block_edges, max_size, &mut all_rings);
        }

        all_rings.sort_by_key(|r| r.atoms.len());
        all_rings
    }

    /// Iteratively peel degree-0 and degree-1 vertices, returning adjacency lists
    /// of the 2-core (vertices with degree >= 2 in the remaining graph).
    fn peel_2_core(&self) -> Vec<Vec<usize>> {
        let n = self.n_atoms;
        let mut deg: Vec<usize> = self.neighbors.iter().map(Vec::len).collect();
        let mut removed = vec![false; n];
        let mut queue = VecDeque::new();

        for (v, &d) in deg.iter().enumerate() {
            if d <= 1 {
                removed[v] = true;
                queue.push_back(v);
            }
        }

        while let Some(v) = queue.pop_front() {
            for &u in &self.neighbors[v] {
                if !removed[u] {
                    deg[u] -= 1;
                    if deg[u] <= 1 {
                        removed[u] = true;
                        queue.push_back(u);
                    }
                }
            }
        }

        let mut core_adj = vec![Vec::new(); n];
        for v in 0..n {
            if removed[v] {
                continue;
            }
            for &u in &self.neighbors[v] {
                if !removed[u] {
                    core_adj[v].push(u);
                }
            }
        }
        core_adj
    }

    /// Canonicalize a ring by rotating to start with the smallest index
    /// and choosing the lexicographically smallest direction.
    fn canonicalize_ring(atoms: &[usize]) -> Vec<usize> {
        let n = atoms.len();
        if n == 0 {
            return Vec::new();
        }

        // Find position of minimum element
        let min_pos = atoms.iter().enumerate().min_by_key(|(_, &v)| v).unwrap().0;

        // Try both directions from min_pos
        let forward: Vec<usize> = (0..n).map(|i| atoms[(min_pos + i) % n]).collect();
        let reverse: Vec<usize> = (0..n).map(|i| atoms[(min_pos + n - i) % n]).collect();

        if forward <= reverse {
            forward
        } else {
            reverse
        }
    }
}

/// Decompose an undirected graph into biconnected components (blocks) using
/// iterative Tarjan's algorithm. Returns the edge list of each block.
fn biconnected_components(adj: &[Vec<usize>]) -> Vec<Vec<(usize, usize)>> {
    let n = adj.len();
    let mut disc = vec![0usize; n];
    let mut low = vec![0usize; n];
    let mut parent = vec![usize::MAX; n];
    let mut timer = 0usize;
    let mut edge_stack: Vec<(usize, usize)> = Vec::new();
    let mut blocks: Vec<Vec<(usize, usize)>> = Vec::new();
    // Explicit DFS stack: (vertex, next_neighbor_index)
    let mut call_stack: Vec<(usize, usize)> = Vec::new();

    for start in 0..n {
        if adj[start].is_empty() || disc[start] != 0 {
            continue;
        }
        timer += 1;
        disc[start] = timer;
        low[start] = timer;
        call_stack.push((start, 0));

        while let Some((u, idx)) = call_stack.last_mut() {
            let u = *u;
            if *idx < adj[u].len() {
                let v = adj[u][*idx];
                *idx += 1;

                if disc[v] == 0 {
                    parent[v] = u;
                    edge_stack.push((u, v));
                    timer += 1;
                    disc[v] = timer;
                    low[v] = timer;
                    call_stack.push((v, 0));
                } else if v != parent[u] && disc[v] < disc[u] {
                    edge_stack.push((u, v));
                    low[u] = low[u].min(disc[v]);
                }
            } else {
                call_stack.pop();
                let p = parent[u];
                if p != usize::MAX {
                    low[p] = low[p].min(low[u]);
                    if low[u] >= disc[p] {
                        let mut block = Vec::new();
                        while let Some(e) = edge_stack.pop() {
                            block.push(e);
                            if e == (p, u) || e == (u, p) {
                                break;
                            }
                        }
                        blocks.push(block);
                    }
                }
            }
        }
    }

    blocks
}

/// Bitvector over GF(2) for cycle-space linear independence checks.
#[derive(Clone)]
struct BitVec {
    words: Vec<u64>,
}

impl BitVec {
    fn zeros(n_bits: usize) -> Self {
        Self {
            words: vec![0u64; n_bits.div_ceil(64)],
        }
    }

    #[inline]
    fn set(&mut self, bit: usize) {
        self.words[bit / 64] |= 1u64 << (bit % 64);
    }

    #[inline]
    fn xor_assign(&mut self, other: &Self) {
        for (a, &b) in self.words.iter_mut().zip(other.words.iter()) {
            *a ^= b;
        }
    }

    #[inline]
    fn highest_bit(&self) -> Option<usize> {
        for (wi, &w) in self.words.iter().enumerate().rev() {
            if w != 0 {
                return Some(wi * 64 + (63 - w.leading_zeros() as usize));
            }
        }
        None
    }
}

/// Incremental GF(2) echelon basis keyed by pivot bit.
struct Gf2Basis {
    pivots: Vec<(usize, BitVec)>,
}

impl Gf2Basis {
    fn new() -> Self {
        Self { pivots: Vec::new() }
    }

    fn rank(&self) -> usize {
        self.pivots.len()
    }

    /// Reduce `vec` against the current basis; returns the reduced vector and its
    /// highest set bit (`None` if linearly dependent on the basis).
    fn reduce(&self, mut vec: BitVec) -> (BitVec, Option<usize>) {
        for &(pivot_bit, ref basis_vec) in &self.pivots {
            if (vec.words[pivot_bit / 64] >> (pivot_bit % 64)) & 1 != 0 {
                vec.xor_assign(basis_vec);
            }
        }
        let hb = vec.highest_bit();
        (vec, hb)
    }

    fn is_independent(&self, vec: &BitVec) -> bool {
        self.reduce(vec.clone()).1.is_some()
    }

    fn insert(&mut self, vec: BitVec) {
        let (reduced, hb) = self.reduce(vec);
        if let Some(pivot) = hb {
            self.pivots.push((pivot, reduced));
            // Keep pivots sorted descending so reduction is a single linear pass.
            self.pivots.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        }
    }
}

/// Enumerate all shortest paths from `start` back to `root` in the BFS DAG `preds`,
/// returning each path in order `[start, ..., child_of_root]` (excluding `root`).
fn collect_shortest_paths(
    start: usize,
    root: usize,
    preds: &[Vec<usize>],
    current: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    if start == root {
        out.push(current.clone());
        return;
    }
    current.push(start);
    for &p in &preds[start] {
        collect_shortest_paths(p, root, preds, current, out);
    }
    current.pop();
}

/// Find all relevant rings of length <= `max_size` in a single biconnected component.
fn relevant_rings_in_block(block_edges: &[(usize, usize)], max_size: usize, out: &mut Vec<Ring>) {
    // Map global atom indices in this block to compact local indices 0..n_b.
    let mut local_to_global: Vec<usize> = Vec::new();
    let mut global_to_local: HashMap<usize, usize> = HashMap::new();
    for &(u, v) in block_edges {
        for x in [u, v] {
            global_to_local.entry(x).or_insert_with(|| {
                let id = local_to_global.len();
                local_to_global.push(x);
                id
            });
        }
    }
    let n_b = local_to_global.len();
    let m_b = block_edges.len();
    if n_b < 3 || m_b < 3 {
        return;
    }

    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_b];
    let mut local_edges: Vec<(usize, usize)> = Vec::with_capacity(m_b);
    let mut edge_lookup: HashMap<(usize, usize), usize> = HashMap::with_capacity(m_b);
    for (ei, &(gu, gv)) in block_edges.iter().enumerate() {
        let u = global_to_local[&gu];
        let v = global_to_local[&gv];
        let (lo, hi) = if u < v { (u, v) } else { (v, u) };
        adj[u].push((v, ei));
        adj[v].push((u, ei));
        local_edges.push((lo, hi));
        edge_lookup.insert((lo, hi), ei);
    }

    // Fast path: a biconnected component with m_b == n_b is a single simple cycle.
    if m_b == n_b {
        if n_b <= max_size {
            let mut cycle = Vec::with_capacity(n_b);
            let mut prev = usize::MAX;
            let mut curr = 0usize;
            for _ in 0..n_b {
                cycle.push(local_to_global[curr]);
                let next = adj[curr]
                    .iter()
                    .map(|&(nb, _)| nb)
                    .find(|&nb| nb != prev)
                    .unwrap();
                prev = curr;
                curr = next;
            }
            out.push(Ring { atoms: cycle });
        }
        return;
    }

    let cyclomatic_number = m_b - n_b + 1;
    let max_half = max_size / 2;

    // A Vismara prototype family: (root, u, v, optional apex, ring length, representative bitvector).
    struct Prototype {
        root: usize,
        u: usize,
        v: usize,
        apex: Option<usize>,
        len: usize,
        rep_bv: BitVec,
    }

    // Run BFS per root r and keep each root's predecessor DAG so we can expand
    // all symmetry-equivalent shortest paths ONLY for prototypes proven relevant.
    let mut all_preds: Vec<Vec<Vec<usize>>> = Vec::with_capacity(n_b);
    let mut prototypes: Vec<Prototype> = Vec::new();
    let mut dist = vec![usize::MAX; n_b];
    let mut parent = vec![usize::MAX; n_b];
    let mut queue = VecDeque::new();
    let mut in_path = vec![false; n_b];
    let mut path_a = Vec::new();
    let mut path_b = Vec::new();

    let build_cycle_bv = |local_cycle: &[usize]| -> BitVec {
        let len = local_cycle.len();
        let mut bv = BitVec::zeros(m_b);
        for i in 0..len {
            let a = local_cycle[i];
            let b = local_cycle[(i + 1) % len];
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&ei) = edge_lookup.get(&key) {
                bv.set(ei);
            }
        }
        bv
    };

    for r in 0..n_b {
        dist.fill(usize::MAX);
        parent.fill(usize::MAX);
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_b];
        queue.clear();

        dist[r] = 0;
        queue.push_back(r);

        while let Some(u) = queue.pop_front() {
            let du = dist[u];
            if du >= max_half {
                continue;
            }
            for &(v, _) in &adj[u] {
                if v < r {
                    continue;
                }
                if dist[v] == usize::MAX {
                    dist[v] = du + 1;
                    parent[v] = u;
                    preds[v].push(u);
                    queue.push_back(v);
                } else if dist[v] == du + 1 {
                    preds[v].push(u);
                }
            }
        }

        let mut try_add_prototype = |u: usize, v: usize, apex: Option<usize>| {
            path_a.clear();
            let mut cur = u;
            while cur != r {
                path_a.push(cur);
                in_path[cur] = true;
                cur = parent[cur];
            }

            path_b.clear();
            let mut disjoint = true;
            let mut cur = v;
            while cur != r {
                if in_path[cur] {
                    disjoint = false;
                    break;
                }
                path_b.push(cur);
                cur = parent[cur];
            }

            for &node in &path_a {
                in_path[node] = false;
            }
            if !disjoint {
                return;
            }

            let len = 1 + path_a.len() + usize::from(apex.is_some()) + path_b.len();
            if len < 3 || len > max_size {
                return;
            }
            let mut local_cycle = Vec::with_capacity(len);
            local_cycle.push(r);
            for &node in path_a.iter().rev() {
                local_cycle.push(node);
            }
            if let Some(x) = apex {
                local_cycle.push(x);
            }
            for &node in &path_b {
                local_cycle.push(node);
            }
            let rep_bv = build_cycle_bv(&local_cycle);
            prototypes.push(Prototype {
                root: r,
                u,
                v,
                apex,
                len,
                rep_bv,
            });
        };

        // Even cycles: apex x at depth d >= 2 with two distinct predecessors p, q at depth d - 1.
        for x in (r + 1)..n_b {
            let dx = dist[x];
            if dx == usize::MAX || dx < 2 || 2 * dx > max_size {
                continue;
            }
            let ps = &preds[x];
            for i in 0..ps.len() {
                for j in (i + 1)..ps.len() {
                    try_add_prototype(ps[i], ps[j], Some(x));
                }
            }
        }

        // Odd cycles: edge (u, v) with dist[u] == dist[v] == d >= 1 and 2*d + 1 <= max_size.
        for &(u, v) in &local_edges {
            if u <= r || v <= r {
                continue;
            }
            let du = dist[u];
            if du != usize::MAX && du == dist[v] && du >= 1 && 2 * du < max_size {
                try_add_prototype(u, v, None);
            }
        }

        all_preds.push(preds);
    }

    // Sort prototypes by ring length ascending, then filter via Vismara's criterion:
    // a prototype family of length L contains relevant rings iff its representative is
    // linearly independent of all cycles of length < L.
    prototypes.sort_by_key(|p| p.len);

    let mut seen_canonical: HashSet<Vec<usize>> = HashSet::new();
    let mut basis = Gf2Basis::new();
    let mut paths_u: Vec<Vec<usize>> = Vec::new();
    let mut paths_v: Vec<Vec<usize>> = Vec::new();
    let mut scratch = Vec::new();
    let mut i = 0;

    while i < prototypes.len() && basis.rank() < cyclomatic_number {
        let len = prototypes[i].len;
        let mut j = i;
        while j < prototypes.len() && prototypes[j].len == len {
            j += 1;
        }

        // First test all prototypes of length `len` against the basis of length < `len`.
        let mut relevant_protos = Vec::new();
        for idx in i..j {
            if basis.is_independent(&prototypes[idx].rep_bv) {
                relevant_protos.push(idx);
            }
        }

        // Expand every relevant prototype through its root's shortest-path DAG so all
        // symmetry-equivalent relevant rings (e.g. pinene / bicyclo[3.1.1]heptane) are emitted.
        let mut new_basis_vecs = Vec::new();
        for idx in relevant_protos {
            let p = &prototypes[idx];
            let preds = &all_preds[p.root];
            paths_u.clear();
            paths_v.clear();
            scratch.clear();
            collect_shortest_paths(p.u, p.root, preds, &mut scratch, &mut paths_u);
            scratch.clear();
            collect_shortest_paths(p.v, p.root, preds, &mut scratch, &mut paths_v);

            for pu in &paths_u {
                for &node in pu {
                    in_path[node] = true;
                }
                for pv in &paths_v {
                    if pv.iter().any(|&node| in_path[node]) {
                        continue;
                    }
                    let mut local_cycle = Vec::with_capacity(p.len);
                    local_cycle.push(p.root);
                    for &node in pu.iter().rev() {
                        local_cycle.push(node);
                    }
                    if let Some(x) = p.apex {
                        local_cycle.push(x);
                    }
                    for &node in pv {
                        local_cycle.push(node);
                    }
                    let global_cycle: Vec<usize> =
                        local_cycle.iter().map(|&l| local_to_global[l]).collect();
                    let canonical = MolGraph::canonicalize_ring(&global_cycle);
                    if seen_canonical.insert(canonical) {
                        new_basis_vecs.push(build_cycle_bv(&local_cycle));
                        out.push(Ring {
                            atoms: global_cycle,
                        });
                    }
                }
                for &node in pu {
                    in_path[node] = false;
                }
            }
        }

        for bv in new_basis_vecs {
            basis.insert(bv);
        }

        i = j;
    }
}

// ============================================================================
// Ring utilities
// ============================================================================

impl Ring {
    /// Check if this ring is approximately planar.
    ///
    /// Uses a stack-allocated 3×3 symmetric scatter matrix eigensolve to compute
    /// the smallest singular value of the centered coordinate matrix (zero heap
    /// allocations). The ring is planar if that value is below `tolerance` (in Å).
    pub fn is_planar(&self, coords: &[[f64; 3]], tolerance: f64) -> bool {
        let n = self.atoms.len();
        if n < 3 {
            return true;
        }

        // Compute centroid
        let inv_n = 1.0 / (n as f64);
        let mut cx = 0.0;
        let mut cy = 0.0;
        let mut cz = 0.0;
        for &idx in &self.atoms {
            cx += coords[idx][0];
            cy += coords[idx][1];
            cz += coords[idx][2];
        }
        cx *= inv_n;
        cy *= inv_n;
        cz *= inv_n;

        // Build 3×3 symmetric scatter matrix M^T M on the stack.
        let mut s00 = 0.0;
        let mut s01 = 0.0;
        let mut s02 = 0.0;
        let mut s11 = 0.0;
        let mut s12 = 0.0;
        let mut s22 = 0.0;
        for &idx in &self.atoms {
            let dx = coords[idx][0] - cx;
            let dy = coords[idx][1] - cy;
            let dz = coords[idx][2] - cz;
            s00 += dx * dx;
            s01 += dx * dy;
            s02 += dx * dz;
            s11 += dy * dy;
            s12 += dy * dz;
            s22 += dz * dz;
        }

        let scatter = Matrix3::new(s00, s01, s02, s01, s11, s12, s02, s12, s22);
        let eigenvalues = scatter.symmetric_eigenvalues();
        let min_ev = eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .max(0.0);

        min_ev.sqrt() < tolerance
    }

    /// Check if this ring contains the given atom index.
    pub fn contains(&self, atom: usize) -> bool {
        self.atoms.contains(&atom)
    }

    /// Get the size of this ring.
    pub fn size(&self) -> usize {
        self.atoms.len()
    }

    /// Check whether two rings share at least one atom (fused rings).
    pub fn is_fused_with(&self, other: &Ring) -> bool {
        self.atoms.iter().any(|a| other.atoms.contains(a))
    }

    /// Get the shared atoms between two rings.
    pub fn shared_atoms(&self, other: &Ring) -> Vec<usize> {
        self.atoms
            .iter()
            .filter(|a| other.atoms.contains(a))
            .copied()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_rings_honors_exact_max_size_and_peels_acyclic_chains() {
        // Benzene (0..6) with an ethyl side chain (5-6-7)
        let bonds = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 0),
            (5, 6),
            (6, 7),
        ];
        let g = MolGraph::new(8, &bonds);
        assert!(g.find_rings(2).is_empty());
        assert!(g.find_rings(5).is_empty());
        let rings6 = g.find_rings(6);
        assert_eq!(rings6.len(), 1);
        assert_eq!(rings6[0].size(), 6);
    }

    #[test]
    fn find_rings_detects_relevant_rings_in_caged_and_fused_polycycles() {
        // Norbornane (bicyclo[2.2.1]heptane): bridgeheads 0, 3; two 2-carbon bridges 0-1-2-3 & 0-4-5-3; 1-carbon bridge 0-6-3.
        let norbornane = MolGraph::new(
            7,
            &[
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
                (4, 5),
                (5, 0),
                (0, 6),
                (6, 3),
            ],
        );
        let norb_rings = norbornane.find_rings(9);
        assert_eq!(norb_rings.len(), 2);
        assert!(norb_rings.iter().all(|r| r.size() == 5));

        // Adamantane: 4 bridgeheads (0, 2, 4, 6) + 6 methylenes (1, 3, 5, 7, 8, 9), 12 bonds.
        // Contains 4 symmetry-equivalent 6-membered relevant rings (cyclomatic number = 3).
        let adamantane = MolGraph::new(
            10,
            &[
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
                (4, 5),
                (5, 0),
                (0, 7),
                (7, 6),
                (2, 8),
                (8, 6),
                (4, 9),
                (9, 6),
            ],
        );
        let adam_rings = adamantane.find_rings(9);
        assert_eq!(adam_rings.len(), 4);
        assert!(adam_rings.iter().all(|r| r.size() == 6));

        // Cubane: 8 vertices, 12 edges -> 6 four-membered relevant rings.
        let cubane = MolGraph::new(
            8,
            &[
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            ],
        );
        let cub_rings = cubane.find_rings(9);
        assert_eq!(cub_rings.len(), 6);
        assert!(cub_rings.iter().all(|r| r.size() == 4));

        // Bicyclo[3.1.1]heptane (pinene skeleton): bridgeheads 0 and 3 joined by two
        // 1-atom bridges (1, 2) and one 3-atom bridge (4-5-6). Has 1 four-ring and
        // 2 symmetry-equivalent 6-membered relevant rings (multiple shortest paths 0->3).
        let pinene = MolGraph::new(
            7,
            &[
                (0, 1),
                (1, 3),
                (0, 2),
                (2, 3),
                (0, 4),
                (4, 5),
                (5, 6),
                (6, 3),
            ],
        );
        let pinene_rings = pinene.find_rings(9);
        assert_eq!(pinene_rings.len(), 3);
        assert_eq!(pinene_rings.iter().filter(|r| r.size() == 4).count(), 1);
        assert_eq!(pinene_rings.iter().filter(|r| r.size() == 6).count(), 2);
    }

    #[test]
    fn find_rings_handles_porphyrin_and_fused_hexagonal_grid_in_polynomial_time() {
        // Porphyrin core: 4 pyrrole 5-rings (atoms 0..5, 5..10, 10..15, 15..20)
        // connected by 4 methine bridges (20, 21, 22, 23).
        // In each pyrrole k: N = 5k, alpha1 = 5k+1, beta1 = 5k+2, beta2 = 5k+3, alpha2 = 5k+4.
        let mut bonds = Vec::new();
        for k in 0..4 {
            let b = 5 * k;
            bonds.extend([
                (b, b + 1),
                (b + 1, b + 2),
                (b + 2, b + 3),
                (b + 3, b + 4),
                (b + 4, b),
            ]);
            let next_b = 5 * ((k + 1) % 4);
            let methine = 20 + k;
            bonds.push((b + 4, methine));
            bonds.push((methine, next_b + 1));
        }
        let porphyrin = MolGraph::new(24, &bonds);
        let small = porphyrin.find_rings(9);
        assert_eq!(small.len(), 4);
        assert!(small.iter().all(|r| r.size() == 5));

        let with_macro = porphyrin.find_rings(16);
        assert!(with_macro.iter().filter(|r| r.size() == 5).count() == 4);
        assert!(with_macro.iter().any(|r| r.size() == 16));

        // 4x4 fused hexagonal grid (16 six-membered rings) — would blow up under DFS with max_size=14.
        let rows = 4usize;
        let cols = 4usize;
        let mut grid_bonds = Vec::new();
        // Brick-wall representation of hexagonal lattice: (rows+1) x (2*cols+2) vertices
        let w = 2 * cols + 2;
        let vid = |r: usize, c: usize| r * w + c;
        for r in 0..=rows {
            for c in 0..(w - 1) {
                grid_bonds.push((vid(r, c), vid(r, c + 1)));
            }
        }
        for r in 0..rows {
            for c in 0..w {
                if (r + c) % 2 == 0 {
                    grid_bonds.push((vid(r, c), vid(r + 1, c)));
                }
            }
        }
        let graphene = MolGraph::new((rows + 1) * w, &grid_bonds);
        let hex_rings = graphene.find_rings(14);
        assert_eq!(hex_rings.len(), rows * cols);
        assert!(hex_rings.iter().all(|r| r.size() == 6));
    }

    #[test]
    fn ring_is_planar_distinguishes_planar_and_puckered_rings() {
        let ring = Ring {
            atoms: vec![0, 1, 2, 3, 4, 5],
        };
        let planar_coords: Vec<[f64; 3]> = (0..6)
            .map(|i| {
                let a = (i as f64) * std::f64::consts::FRAC_PI_3;
                [1.4 * a.cos(), 1.4 * a.sin(), 0.01 * ((i % 2) as f64)]
            })
            .collect();
        assert!(ring.is_planar(&planar_coords, 0.3));

        let chair_coords: Vec<[f64; 3]> = (0..6)
            .map(|i| {
                let a = (i as f64) * std::f64::consts::FRAC_PI_3;
                let z = if i % 2 == 0 { 0.25 } else { -0.25 };
                [1.4 * a.cos(), 1.4 * a.sin(), z]
            })
            .collect();
        // Smallest singular value of z = +/-0.25 across 6 atoms is sqrt(6 * 0.25^2) = sqrt(0.375) ≈ 0.6124
        assert!(!ring.is_planar(&chair_coords, 0.3));
        assert!(ring.is_planar(&chair_coords, 0.65));
    }
}
