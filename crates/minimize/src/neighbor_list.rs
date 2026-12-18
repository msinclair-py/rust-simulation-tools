//! Cell-list based neighbor list for non-bonded interactions.
//!
//! Provides an efficient O(N) neighbor list construction algorithm using
//! spatial hashing (cell lists) with periodic boundary conditions.  The list
//! stores unique non-excluded pairs `(i, j)` with `i < j` whose minimum-image
//! distance is less than `cutoff + skin`.  A skin distance allows reusing the
//! list across several force evaluations -- the list only needs rebuilding
//! when any atom has displaced by more than `skin / 2` from the position it
//! had when the list was last built.

use rst_core::topology::Topology;

/// The 14 half-shell neighbor cell offsets: `(0, 0, 0)` (self-cell) plus the
/// 13 lexicographically positive directions `(dx, dy, dz) > (0, 0, 0)`.
const HALF_SHELL: [(i32, i32, i32); 14] = [
    (0, 0, 0),
    (0, 0, 1),
    (0, 1, -1),
    (0, 1, 0),
    (0, 1, 1),
    (1, -1, -1),
    (1, -1, 0),
    (1, -1, 1),
    (1, 0, -1),
    (1, 0, 0),
    (1, 0, 1),
    (1, 1, -1),
    (1, 1, 0),
    (1, 1, 1),
];

/// Sentinel value for empty linked-list slots in `heads` and `next`.
const EMPTY: u32 = u32::MAX;

/// Check whether pair `(lo, hi)` (with `lo < hi`) is excluded in `topology`'s
/// sorted CSR exclusion list.
#[inline]
fn is_excluded(topology: &Topology, lo: usize, hi: usize) -> bool {
    let partners = topology.excluded_partners(lo);
    if partners.is_empty() {
        return false;
    }
    partners.binary_search(&hi).is_ok()
}

/// A neighbor list storing non-excluded pairs of atoms within cutoff + skin.
///
/// Pairs are built using a cell-list (spatial hashing) algorithm with
/// minimum-image periodic boundary conditions and filtered against
/// `Topology` CSR exclusions at build time.  The optional *skin* distance
/// widens the search radius so the list can be reused across multiple
/// minimization iterations without rebuilding.
pub struct NeighborList {
    /// Non-excluded pairs of atom indices `(i, j)` where `i < j`.
    pub pairs: Vec<(u32, u32)>,
    /// Cutoff distance used to build this list.
    pub cutoff: f64,
    /// Skin distance for list rebuilding.
    pub skin: f64,
    /// Positions at the time the list was last built (for displacement checking).
    last_positions: Vec<[f64; 3]>,
    /// Reusable cell linked-list heads (length `n_cells_total`).
    heads: Vec<u32>,
    /// Reusable atom linked-list next pointers (length `n_atoms`).
    next: Vec<u32>,
}

impl NeighborList {
    /// Create a new empty neighbor list with the given cutoff and skin distances.
    pub fn new(cutoff: f64, skin: f64) -> Self {
        Self {
            pairs: Vec::new(),
            cutoff,
            skin,
            last_positions: Vec::new(),
            heads: Vec::new(),
            next: Vec::new(),
        }
    }

    /// Build (or rebuild) the neighbor list from scratch, pre-filtering
    /// excluded pairs using `topology`'s CSR exclusion table.
    ///
    /// Uses a cell-list algorithm for O(N) construction with periodic
    /// boundary conditions.  After building, `last_positions` is updated
    /// so that [`needs_rebuild`](Self::needs_rebuild) can check displacement.
    pub fn build(&mut self, topology: &Topology, positions: &[[f64; 3]], box_dims: &[f64; 3]) {
        let n_atoms = positions.len();
        debug_assert!(
            n_atoms < u32::MAX as usize,
            "NeighborList supports fewer than u32::MAX atoms"
        );
        let r_list = self.cutoff + self.skin;
        let r_list_sq = r_list * r_list;

        self.pairs.clear();

        if n_atoms == 0 {
            self.last_positions.clear();
            return;
        }

        // 1. Determine cell grid dimensions (each cell side >= r_list).
        let n_cells_x = (box_dims[0] / r_list).floor().max(1.0) as usize;
        let n_cells_y = (box_dims[1] / r_list).floor().max(1.0) as usize;
        let n_cells_z = (box_dims[2] / r_list).floor().max(1.0) as usize;
        let n_cells_yz = n_cells_y * n_cells_z;
        let n_cells_total = n_cells_x * n_cells_yz;

        // 2. Assign atoms to cells, reusing `heads` and `next` buffers.
        let inv_box = [1.0 / box_dims[0], 1.0 / box_dims[1], 1.0 / box_dims[2]];

        self.heads.clear();
        self.heads.resize(n_cells_total, EMPTY);
        self.next.clear();
        self.next.resize(n_atoms, EMPTY);

        let ncx_f = n_cells_x as f64;
        let ncy_f = n_cells_y as f64;
        let ncz_f = n_cells_z as f64;

        for (i, pos) in positions.iter().enumerate() {
            let fx = pos[0] * inv_box[0];
            let fx = fx - fx.floor();
            let fy = pos[1] * inv_box[1];
            let fy = fy - fy.floor();
            let fz = pos[2] * inv_box[2];
            let fz = fz - fz.floor();

            let cx = ((fx * ncx_f) as usize).min(n_cells_x - 1);
            let cy = ((fy * ncy_f) as usize).min(n_cells_y - 1);
            let cz = ((fz * ncz_f) as usize).min(n_cells_z - 1);

            let cell_idx = cx * n_cells_yz + cy * n_cells_z + cz;
            self.next[i] = self.heads[cell_idx];
            self.heads[cell_idx] = i as u32;
        }

        // 3. Iterate over cells and half-shell neighbors to find pairs.
        let nc_x = n_cells_x as i32;
        let nc_y = n_cells_y as i32;
        let nc_z = n_cells_z as i32;
        let lx = box_dims[0];
        let ly = box_dims[1];
        let lz = box_dims[2];
        let inv_lx = inv_box[0];
        let inv_ly = inv_box[1];
        let inv_lz = inv_box[2];

        for cx in 0..n_cells_x {
            for cy in 0..n_cells_y {
                for cz in 0..n_cells_z {
                    let cell_a = cx * n_cells_yz + cy * n_cells_z + cz;
                    let head_a = self.heads[cell_a];
                    if head_a == EMPTY {
                        continue;
                    }

                    for &(dx, dy, dz) in &HALF_SHELL {
                        let nx = (cx as i32 + dx).rem_euclid(nc_x) as usize;
                        let ny = (cy as i32 + dy).rem_euclid(nc_y) as usize;
                        let nz = (cz as i32 + dz).rem_euclid(nc_z) as usize;
                        let cell_b = nx * n_cells_yz + ny * n_cells_z + nz;

                        let is_self_offset = dx == 0 && dy == 0 && dz == 0;
                        if cell_b == cell_a && !is_self_offset {
                            continue;
                        }

                        let head_b = self.heads[cell_b];
                        if head_b == EMPTY {
                            continue;
                        }

                        let mut atom_i = head_a;
                        while atom_i != EMPTY {
                            let i = atom_i as usize;
                            let pi = positions[i];
                            let mut atom_j = if is_self_offset { self.next[i] } else { head_b };

                            while atom_j != EMPTY {
                                let j = atom_j as usize;
                                let pj = positions[j];

                                let mut d0 = pi[0] - pj[0];
                                d0 -= (d0 * inv_lx).round() * lx;
                                let mut d1 = pi[1] - pj[1];
                                d1 -= (d1 * inv_ly).round() * ly;
                                let mut d2 = pi[2] - pj[2];
                                d2 -= (d2 * inv_lz).round() * lz;

                                let r2 = d0 * d0 + d1 * d1 + d2 * d2;
                                if r2 < r_list_sq {
                                    let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                                    if !is_excluded(topology, lo, hi) {
                                        self.pairs.push((lo as u32, hi as u32));
                                    }
                                }

                                atom_j = self.next[j];
                            }

                            atom_i = self.next[i];
                        }
                    }
                }
            }
        }

        // 4. Save positions for displacement checking.
        self.last_positions.clear();
        self.last_positions.extend_from_slice(positions);

        // 5. Deduplicate only when any grid dimension has < 3 cells (where
        //    periodic wrap-around of half-shell offsets can visit a cell pair twice).
        if n_cells_x < 3 || n_cells_y < 3 || n_cells_z < 3 {
            self.pairs.sort_unstable();
            self.pairs.dedup();
        }
    }

    /// Check if the list needs rebuilding.
    ///
    /// Returns `true` if any atom has moved more than `skin / 2` from the
    /// position it had when the list was last built, or if the list has
    /// never been built.
    pub fn needs_rebuild(&self, positions: &[[f64; 3]]) -> bool {
        if self.last_positions.len() != positions.len() {
            return true;
        }
        let half_skin_sq = (self.skin * 0.5) * (self.skin * 0.5);
        for (cur, old) in positions.iter().zip(self.last_positions.iter()) {
            let dx = cur[0] - old[0];
            let dy = cur[1] - old[1];
            let dz = cur[2] - old[2];
            if dx * dx + dy * dy + dz * dz > half_skin_sq {
                return true;
            }
        }
        false
    }

    /// Rebuild the list only if the displacement criterion is exceeded.
    pub fn update_if_needed(
        &mut self,
        topology: &Topology,
        positions: &[[f64; 3]],
        box_dims: &[f64; 3],
    ) {
        if self.needs_rebuild(positions) {
            self.build(topology, positions, box_dims);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rst_core::topology::{Atom, Bond, BondType, LjTable, TopologyBuilder};

    fn make_topology(n_atoms: usize, bonds: &[(usize, usize)]) -> Topology {
        let mut t = TopologyBuilder::new("nlist test");
        t.set_lj_table(LjTable::new(1, vec![0], vec![0.0], vec![0.0]));
        if n_atoms > 0 {
            t.add_residue("RES");
        }
        for i in 0..n_atoms {
            t.add_atom(Atom {
                name: format!("A{i}"),
                amber_type: "CT".into(),
                lj_type: 0,
                charge: 0.0,
                atomic_number: 6,
                mass: 12.0,
                radius: 1.7,
                screen: 0.72,
            });
        }
        if !bonds.is_empty() {
            let bt = t.add_bond_type(BondType { k: 300.0, r0: 1.5 });
            for &(i, j) in bonds {
                t.add_bond(Bond { i, j, ty: bt });
            }
        }
        t.build().unwrap()
    }

    #[test]
    fn two_atoms_within_cutoff() {
        let top = make_topology(2, &[]);
        let mut nlist = NeighborList::new(10.0, 2.0);
        let positions = [[1.0, 1.0, 1.0], [5.0, 1.0, 1.0]];
        let box_dims = [30.0, 30.0, 30.0];
        nlist.build(&top, &positions, &box_dims);
        assert_eq!(nlist.pairs.len(), 1);
        assert_eq!(nlist.pairs[0], (0, 1));
    }

    #[test]
    fn two_atoms_beyond_cutoff() {
        let top = make_topology(2, &[]);
        let mut nlist = NeighborList::new(5.0, 1.0);
        let positions = [[1.0, 1.0, 1.0], [20.0, 1.0, 1.0]];
        let box_dims = [30.0, 30.0, 30.0];
        nlist.build(&top, &positions, &box_dims);
        assert!(nlist.pairs.is_empty());
    }

    #[test]
    fn pbc_wrap_around() {
        let top = make_topology(2, &[]);
        let mut nlist = NeighborList::new(5.0, 1.0);
        let positions = [[1.0, 15.0, 15.0], [29.0, 15.0, 15.0]];
        let box_dims = [30.0, 30.0, 30.0];
        nlist.build(&top, &positions, &box_dims);
        assert_eq!(nlist.pairs.len(), 1, "PBC wrap-around pair missing");
        assert_eq!(nlist.pairs[0], (0, 1));
    }

    #[test]
    fn pair_ordering_i_lt_j() {
        let top = make_topology(3, &[]);
        let mut nlist = NeighborList::new(100.0, 0.0);
        let positions = [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [3.0, 1.0, 1.0]];
        let box_dims = [200.0, 200.0, 200.0];
        nlist.build(&top, &positions, &box_dims);
        for &(i, j) in &nlist.pairs {
            assert!(i < j, "pair ({}, {}) violates i < j", i, j);
        }
    }

    #[test]
    fn no_duplicate_pairs_small_and_large_grids() {
        // Test both n_cells < 3 (dedup path) and n_cells >= 3 (no-dedup path).
        for &(cutoff, box_l) in &[(100.0, 200.0), (5.0, 25.0)] {
            let mut positions = Vec::new();
            for ix in 0..4 {
                for iy in 0..4 {
                    for iz in 0..2 {
                        positions.push([
                            ix as f64 * 4.5 + 1.0,
                            iy as f64 * 4.5 + 1.0,
                            iz as f64 * 4.5 + 1.0,
                        ]);
                    }
                }
            }
            let top = make_topology(positions.len(), &[]);
            let mut nlist = NeighborList::new(cutoff, 0.0);
            let box_dims = [box_l; 3];
            nlist.build(&top, &positions, &box_dims);

            let mut sorted = nlist.pairs.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(
                nlist.pairs.len(),
                sorted.len(),
                "duplicate pairs detected for cutoff={cutoff}, box_l={box_l}"
            );

            // Compare against brute-force reference.
            let mut expected = Vec::new();
            for i in 0..positions.len() {
                for j in (i + 1)..positions.len() {
                    let mut r2 = 0.0;
                    for d in 0..3 {
                        let mut delta = positions[i][d] - positions[j][d];
                        delta -= (delta / box_l).round() * box_l;
                        r2 += delta * delta;
                    }
                    if r2 < cutoff * cutoff {
                        expected.push((i as u32, j as u32));
                    }
                }
            }
            assert_eq!(
                sorted, expected,
                "mismatch vs brute-force for box_l={box_l}"
            );
        }
    }

    #[test]
    fn csr_exclusions_are_filtered_at_build_time() {
        // 5-atom chain 0-1-2-3-4: pairs within 3 bonds are excluded; only (0, 4) is non-excluded.
        let top = make_topology(5, &[(0, 1), (1, 2), (2, 3), (3, 4)]);
        let positions = [
            [1.0, 1.0, 1.0],
            [2.0, 1.0, 1.0],
            [3.0, 1.0, 1.0],
            [4.0, 1.0, 1.0],
            [5.0, 1.0, 1.0],
        ];
        let mut nlist = NeighborList::new(8.0, 1.0);
        nlist.build(&top, &positions, &[30.0; 3]);
        assert_eq!(nlist.pairs, vec![(0, 4)]);
    }

    #[test]
    fn needs_rebuild_after_large_displacement() {
        let top = make_topology(2, &[]);
        let mut nlist = NeighborList::new(10.0, 2.0);
        let positions_a = [[1.0, 1.0, 1.0], [5.0, 1.0, 1.0]];
        let box_dims = [30.0, 30.0, 30.0];
        nlist.build(&top, &positions_a, &box_dims);
        assert!(!nlist.needs_rebuild(&positions_a));

        let positions_b = [[2.5, 1.0, 1.0], [5.0, 1.0, 1.0]];
        assert!(nlist.needs_rebuild(&positions_b));
    }

    #[test]
    fn needs_rebuild_false_for_small_displacement() {
        let top = make_topology(2, &[]);
        let mut nlist = NeighborList::new(10.0, 4.0);
        let positions_a = [[1.0, 1.0, 1.0], [5.0, 1.0, 1.0]];
        let box_dims = [30.0, 30.0, 30.0];
        nlist.build(&top, &positions_a, &box_dims);

        let positions_b = [[1.5, 1.0, 1.0], [5.0, 1.0, 1.0]];
        assert!(!nlist.needs_rebuild(&positions_b));
    }

    #[test]
    fn update_if_needed_skips_rebuild() {
        let top = make_topology(2, &[]);
        let mut nlist = NeighborList::new(10.0, 4.0);
        let positions = [[1.0, 1.0, 1.0], [5.0, 1.0, 1.0]];
        let box_dims = [30.0, 30.0, 30.0];
        nlist.build(&top, &positions, &box_dims);
        let count_before = nlist.pairs.len();

        let positions2 = [[1.1, 1.0, 1.0], [5.0, 1.0, 1.0]];
        nlist.update_if_needed(&top, &positions2, &box_dims);
        assert_eq!(nlist.pairs.len(), count_before);
    }

    #[test]
    fn empty_system() {
        let top = make_topology(0, &[]);
        let mut nlist = NeighborList::new(10.0, 2.0);
        let positions: &[[f64; 3]] = &[];
        let box_dims = [30.0, 30.0, 30.0];
        nlist.build(&top, positions, &box_dims);
        assert!(nlist.pairs.is_empty());
    }

    #[test]
    fn single_atom() {
        let top = make_topology(1, &[]);
        let mut nlist = NeighborList::new(10.0, 2.0);
        let positions = [[5.0, 5.0, 5.0]];
        let box_dims = [30.0, 30.0, 30.0];
        nlist.build(&top, &positions, &box_dims);
        assert!(nlist.pairs.is_empty());
    }

    #[test]
    fn all_pairs_found_small_system() {
        let top = make_topology(4, &[]);
        let mut nlist = NeighborList::new(100.0, 0.0);
        let positions = [
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
            [4.0, 4.0, 4.0],
        ];
        let box_dims = [200.0, 200.0, 200.0];
        nlist.build(&top, &positions, &box_dims);
        assert_eq!(nlist.pairs.len(), 6);
    }

    #[test]
    fn small_box_single_cell() {
        let top = make_topology(2, &[]);
        let mut nlist = NeighborList::new(10.0, 2.0);
        let positions = [[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]];
        let box_dims = [5.0, 5.0, 5.0];
        nlist.build(&top, &positions, &box_dims);
        assert_eq!(nlist.pairs.len(), 1);
        assert_eq!(nlist.pairs[0], (0, 1));
    }
}
