//! The AMBER molecular-mechanics energy model, shared by minimization and
//! MM-PBSA.
//!
//! [`MmModel`] owns the per-topology data every evaluation needs (the
//! excluded-pair bitmap, 1-4 scaling, Coulomb-scaled charges) and evaluates
//! the vacuum MM energy of a frame term by term, optionally accumulating
//! forces. The individual kernels ([`bonded`], [`nonbonded`]) are public so
//! callers that layer something on top (PME and a neighbour list in
//! `rst-minimize`, per-residue pair sums in `rst-mmpbsa`) evaluate exactly the
//! same physics.
//!
//! Units: Å, kcal/mol, kcal/(mol·Å). Forces are `-dE/dx` and are always
//! **added** to the caller's array, never overwritten.

pub mod bonded;
pub mod exclusions;
pub mod gb;
mod gb_neck_tables;
pub mod nonbonded;

use std::collections::HashMap;
use std::sync::OnceLock;

use rst_core::topology::{Pair14, Topology};
use rst_core::units::COULOMB_KCAL_ANGSTROM;

pub use exclusions::PairBitmap;

/// Per-term MM energy in kcal/mol.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MmEnergy {
    pub bond: f64,
    pub angle: f64,
    /// Proper and improper torsions.
    pub dihedral: f64,
    pub cmap: f64,
    pub vdw: f64,
    pub elec: f64,
    pub vdw_14: f64,
    pub elec_14: f64,
}

impl MmEnergy {
    /// Sum of all terms.
    pub fn total(&self) -> f64 {
        self.bond
            + self.angle
            + self.dihedral
            + self.cmap
            + self.vdw
            + self.elec
            + self.vdw_14
            + self.elec_14
    }
}

/// Per-topology data for MM evaluation.
///
/// Built once from a [`Topology`] and reused for every frame of that
/// topology; every method takes the same topology it was built from.
#[derive(Debug, Clone)]
pub struct MmModel {
    /// Compact CSR exclusions (`j > i`, sorted ascending per atom) retained so
    /// [`Self::excluded`] and [`Self::pair_scaling`] can operate lazily without
    /// allocating the dense `O(N²)` [`PairBitmap`] up front.
    excl_offsets: Vec<usize>,
    excl_partners: Vec<u32>,
    /// Raw 1-4 pairs kept so `scale_14` is only hashed if [`Self::pair_scaling`] is called.
    pairs_14: Vec<Pair14>,
    excluded: OnceLock<PairBitmap>,
    scale_14: OnceLock<HashMap<(usize, usize), (f64, f64)>>,
    charges: Vec<f64>,
    /// Flat row-major Lennard-Jones A/B tables (`lj_n_types × lj_n_types`) and
    /// compact per-atom LJ type indices for hoisted inner loops.
    lj_n_types: usize,
    lj_types: Vec<u32>,
    lj_a: Vec<f64>,
    lj_b: Vec<f64>,
    cmap_splines: Vec<bonded::CmapSpline>,
}

impl MmModel {
    pub fn new(topology: &Topology) -> Self {
        let n = topology.n_atoms();
        let total_excl: usize = (0..n).map(|i| topology.excluded_partners(i).len()).sum();
        let mut excl_offsets = Vec::with_capacity(n + 1);
        let mut excl_partners = Vec::with_capacity(total_excl);
        excl_offsets.push(0);
        for i in 0..n {
            for &j in topology.excluded_partners(i) {
                excl_partners.push(j as u32);
            }
            excl_offsets.push(excl_partners.len());
        }

        let scale = COULOMB_KCAL_ANGSTROM.sqrt();
        let charges = topology.charges().iter().map(|q| q * scale).collect();

        let lj_table = topology.lj_table();
        let lj_n_types = lj_table.n_types();
        let mut lj_a = vec![0.0; lj_n_types * lj_n_types];
        let mut lj_b = vec![0.0; lj_n_types * lj_n_types];
        for ti in 0..lj_n_types {
            for tj in 0..lj_n_types {
                let (a, b) = lj_table.ab(ti, tj);
                lj_a[ti * lj_n_types + tj] = a;
                lj_b[ti * lj_n_types + tj] = b;
            }
        }
        let lj_types = topology.lj_types().iter().map(|&t| t as u32).collect();

        Self {
            excl_offsets,
            excl_partners,
            pairs_14: topology.pairs_14().to_vec(),
            excluded: OnceLock::new(),
            scale_14: OnceLock::new(),
            charges,
            lj_n_types,
            lj_types,
            lj_a,
            lj_b,
            cmap_splines: topology
                .cmap_grids()
                .iter()
                .map(bonded::CmapSpline::from_grid)
                .collect(),
        }
    }

    /// Number of atoms of the topology this model was built from.
    pub fn n_atoms(&self) -> usize {
        self.charges.len()
    }

    /// Pairs within three bonds (1-2, 1-3, 1-4): no regular nonbonded term.
    ///
    /// Built lazily on first access so large systems that only evaluate
    /// energies/forces never allocate the `O(N²)` bitmap.
    pub fn excluded(&self) -> &PairBitmap {
        self.excluded.get_or_init(|| {
            let n = self.n_atoms();
            let mut bm = PairBitmap::new(n);
            for i in 0..n {
                let start = self.excl_offsets[i];
                let end = self.excl_offsets[i + 1];
                for &j in &self.excl_partners[start..end] {
                    bm.set(i, j as usize);
                }
            }
            bm
        })
    }

    /// Charges scaled by `sqrt(COULOMB_KCAL_ANGSTROM)`, so `q_i * q_j / r`
    /// is in kcal/mol.
    pub fn scaled_charges(&self) -> &[f64] {
        &self.charges
    }

    #[inline]
    pub(crate) fn lj_types(&self) -> &[u32] {
        &self.lj_types
    }

    #[inline]
    pub(crate) fn lj_a_row(&self, ti: usize) -> &[f64] {
        let off = ti * self.lj_n_types;
        &self.lj_a[off..off + self.lj_n_types]
    }

    #[inline]
    pub(crate) fn lj_b_row(&self, ti: usize) -> &[f64] {
        let off = ti * self.lj_n_types;
        &self.lj_b[off..off + self.lj_n_types]
    }

    pub(crate) fn cmap_spline(&self, grid: usize) -> &bonded::CmapSpline {
        &self.cmap_splines[grid]
    }

    #[inline]
    fn is_excluded(&self, i: usize, j: usize) -> bool {
        debug_assert!(i < j);
        let row = &self.excl_partners[self.excl_offsets[i]..self.excl_offsets[i + 1]];
        row.binary_search(&(j as u32)).is_ok()
    }

    /// How the nonbonded interaction of `i` and `j` is scaled, as
    /// `(scee, scnb)`: `(1, 1)` for an ordinary pair, the pair's own 1-4
    /// factors for a 1-4 pair, `None` for a 1-2 or 1-3 pair.
    pub fn pair_scaling(&self, i: usize, j: usize) -> Option<(f64, f64)> {
        let (i, j) = if i < j { (i, j) } else { (j, i) };
        let scale_14 = self.scale_14.get_or_init(|| {
            self.pairs_14
                .iter()
                .map(|p| ((p.i, p.j), (p.scee, p.scnb)))
                .collect()
        });
        if let Some(&s) = scale_14.get(&(i, j)) {
            Some(s)
        } else if self.is_excluded(i, j) {
            None
        } else {
            Some((1.0, 1.0))
        }
    }

    /// Vacuum MM energy of one frame: every term, all nonbonded pairs, no
    /// cutoff. The nonbonded sum runs in parallel but is deterministic.
    pub fn energy(&self, topology: &Topology, coords: &[[f64; 3]]) -> MmEnergy {
        self.evaluate(topology, coords, None)
    }

    /// Evaluate vacuum MM energy across a flat trajectory (`n_frames * n_atoms` coordinates).
    pub fn energy_trajectory(&self, topology: &Topology, frames: &[[f64; 3]]) -> Vec<MmEnergy> {
        let n_atoms = self.n_atoms();
        assert_eq!(topology.n_atoms(), n_atoms, "model/topology mismatch");
        if frames.is_empty() {
            return Vec::new();
        }
        assert!(
            n_atoms > 0 && frames.len().is_multiple_of(n_atoms),
            "trajectory length ({}) is not a multiple of atom count ({})",
            frames.len(),
            n_atoms
        );
        frames
            .chunks_exact(n_atoms)
            .map(|frame| self.energy(topology, frame))
            .collect()
    }

    /// [`energy`](Self::energy), also adding `-dE/dx` into `forces`.
    pub fn energy_forces(
        &self,
        topology: &Topology,
        coords: &[[f64; 3]],
        forces: &mut [[f64; 3]],
    ) -> MmEnergy {
        self.evaluate(topology, coords, Some(forces))
    }

    fn evaluate(
        &self,
        topology: &Topology,
        coords: &[[f64; 3]],
        mut forces: Option<&mut [[f64; 3]]>,
    ) -> MmEnergy {
        assert_eq!(
            topology.n_atoms(),
            self.n_atoms(),
            "model/topology mismatch"
        );
        assert_eq!(coords.len(), self.n_atoms(), "coordinate count mismatch");
        let mut e = bonded::bonded_energy(topology, self, coords, forces.as_deref_mut());
        (e.vdw_14, e.elec_14) =
            nonbonded::pairs_14(topology, self, coords, None, forces.as_deref_mut());
        (e.vdw, e.elec) = nonbonded::all_pairs(topology, self, coords, forces);
        e
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use rst_core::forcefield::CmapGrid;
    use rst_core::topology::{Atom, LjTable, Topology, TopologyBuilder};

    /// Asymmetric 4×4 CMAP grid with non-zero first and mixed derivatives.
    pub fn asymmetric_cmap_grid() -> CmapGrid {
        CmapGrid {
            title: "asym".into(),
            resolution: 4,
            values: vec![
                0.8, -1.2, 2.5, 0.3, //
                -0.4, 3.1, -1.7, 1.9, //
                2.2, 0.5, -0.9, -2.4, //
                -1.5, 1.4, 0.7, -0.6,
            ],
        }
    }

    /// A builder with one residue of `charges.len()` carbon-like atoms of a
    /// single LJ type with coefficients `(a, b)`.
    pub fn builder(charges: &[f64], (a, b): (f64, f64)) -> TopologyBuilder {
        let mut t = TopologyBuilder::new("mm test");
        t.set_lj_table(LjTable::new(1, vec![0], vec![a], vec![b]));
        if !charges.is_empty() {
            t.add_residue("RES");
        }
        for (n, &charge) in charges.iter().enumerate() {
            t.add_atom(Atom {
                name: format!("A{n}"),
                amber_type: "CT".into(),
                lj_type: 0,
                charge,
                atomic_number: 6,
                mass: 12.0,
                radius: 1.7,
                screen: 0.72,
            });
        }
        t
    }

    /// Central-difference check of `forces` against `-dE/dx` of `energy`
    /// for every coordinate.
    #[track_caller]
    pub fn assert_forces_match_gradient(
        top: &Topology,
        coords: &[[f64; 3]],
        energy: impl Fn(&Topology, &[[f64; 3]]) -> f64,
        forces: &[[f64; 3]],
        tol: f64,
    ) {
        let h = 1e-6;
        for atom in 0..coords.len() {
            for dim in 0..3 {
                let mut plus = coords.to_vec();
                let mut minus = coords.to_vec();
                plus[atom][dim] += h;
                minus[atom][dim] -= h;
                let numeric = -(energy(top, &plus) - energy(top, &minus)) / (2.0 * h);
                let analytic = forces[atom][dim];
                assert!(
                    (numeric - analytic).abs() <= tol * numeric.abs().max(1.0),
                    "atom {atom} dim {dim}: analytic {analytic}, numeric {numeric}"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;
    use rst_core::topology::{
        Angle, AngleType, Bond, BondType, CmapTerm, Dihedral, DihedralType, TopologyBuilder,
    };

    /// Adds the terms of a chain of `n` atoms starting at atom `off`:
    /// bonds, angles, torsions that each carry a 1-4 pair (the first
    /// AMBER-scaled 1.2 / 2.0, the rest unscaled) and one improper.
    fn add_chain(t: &mut TopologyBuilder, off: usize, n: usize) {
        let bt = t.add_bond_type(BondType { k: 300.0, r0: 1.5 });
        let at = t.add_angle_type(AngleType {
            k: 60.0,
            theta0: 1.9,
        });
        for i in off..off + n - 1 {
            t.add_bond(Bond {
                i,
                j: i + 1,
                ty: bt,
            });
        }
        for i in off..(off + n).saturating_sub(2) {
            t.add_angle(Angle {
                i,
                j: i + 1,
                k: i + 2,
                ty: at,
            });
        }
        for i in off..(off + n).saturating_sub(3) {
            let (scee, scnb) = if i == off { (1.2, 2.0) } else { (1.0, 1.0) };
            let ty = t.add_dihedral_type(DihedralType {
                k: 1.4,
                periodicity: 3.0,
                phase: 0.3,
                scee,
                scnb,
            });
            t.add_dihedral(Dihedral {
                i,
                j: i + 1,
                k: i + 2,
                l: i + 3,
                ty,
                improper: false,
                calc_14: true,
            });
        }
        if n >= 4 {
            let ty = t.add_dihedral_type(DihedralType {
                k: 10.5,
                periodicity: 2.0,
                phase: std::f64::consts::PI,
                scee: 1.2,
                scnb: 2.0,
            });
            t.add_dihedral(Dihedral {
                i: off,
                j: off + 2,
                k: off + 1,
                l: off + 3,
                ty,
                improper: true,
                calc_14: false,
            });
        }
        if n >= 5 {
            let grid = t.add_cmap_grid(asymmetric_cmap_grid());
            t.add_cmap(CmapTerm {
                atoms: [off, off + 1, off + 2, off + 3, off + 4],
                grid,
            });
        }
    }

    const CHAIN: [[f64; 3]; 5] = [
        [0.0, 0.0, 0.0],
        [1.4, 0.3, -0.1],
        [2.0, 1.6, 0.2],
        [3.5, 1.7, 0.9],
        [4.1, 3.0, 1.4],
    ];

    /// A charged 5-atom chain with every bonded term and two 1-4 pairs
    /// with different scaling, in a non-symmetric geometry.
    fn chain() -> (Topology, Vec<[f64; 3]>) {
        let mut t = builder(&[0.4, -0.3, 0.1, -0.5, 0.3], (1.0e5, 1.0e2));
        add_chain(&mut t, 0, 5);
        (t.build().unwrap(), CHAIN.to_vec())
    }

    /// The chain plus a separate 3-atom fragment, so ordinary nonbonded
    /// pairs exist too.
    fn two_chains() -> (Topology, Vec<[f64; 3]>) {
        let mut t = builder(
            &[0.4, -0.3, 0.1, -0.5, 0.3, 0.2, -0.6, 0.35],
            (1.0e5, 1.0e2),
        );
        add_chain(&mut t, 0, 5);
        add_chain(&mut t, 5, 3);
        let mut coords = CHAIN.to_vec();
        coords.extend(
            CHAIN[..3]
                .iter()
                .map(|p| [p[0] + 0.7, p[1] - 3.1, p[2] + 2.2]),
        );
        (t.build().unwrap(), coords)
    }

    #[test]
    fn total_is_sum_of_terms() {
        let e = MmEnergy {
            bond: 1.0,
            angle: 2.0,
            dihedral: 3.0,
            cmap: 8.0,
            vdw: 4.0,
            elec: 5.0,
            vdw_14: 6.0,
            elec_14: 7.0,
        };
        assert_eq!(e.total(), 36.0);
    }

    #[test]
    fn energy_forces_reports_the_same_energy_as_energy() {
        let (top, coords) = two_chains();
        let model = MmModel::new(&top);
        let mut f = vec![[0.0; 3]; coords.len()];
        assert_eq!(
            model.energy(&top, &coords),
            model.energy_forces(&top, &coords, &mut f)
        );
    }

    #[test]
    fn every_term_is_present_in_the_test_system() {
        let (top, coords) = two_chains();
        let e = MmModel::new(&top).energy(&top, &coords);
        for (name, v) in [
            ("bond", e.bond),
            ("angle", e.angle),
            ("dihedral", e.dihedral),
            ("cmap", e.cmap),
            ("vdw", e.vdw),
            ("elec", e.elec),
            ("vdw_14", e.vdw_14),
            ("elec_14", e.elec_14),
        ] {
            assert!(v != 0.0 && v.is_finite(), "{name} = {v}");
        }
    }

    #[test]
    fn total_force_is_minus_gradient_of_total_energy() {
        let (top, coords) = two_chains();
        let model = MmModel::new(&top);
        let mut f = vec![[0.0; 3]; coords.len()];
        model.energy_forces(&top, &coords, &mut f);
        assert_forces_match_gradient(&top, &coords, |t, c| model.energy(t, c).total(), &f, 1e-6);
    }

    #[test]
    fn forces_accumulate_into_the_callers_array() {
        let (top, coords) = chain();
        let model = MmModel::new(&top);
        let mut fresh = vec![[0.0; 3]; coords.len()];
        model.energy_forces(&top, &coords, &mut fresh);
        let mut seeded = vec![[1.0, -2.0, 3.0]; coords.len()];
        model.energy_forces(&top, &coords, &mut seeded);
        for (s, f) in seeded.iter().zip(&fresh) {
            assert!((s[0] - (f[0] + 1.0)).abs() < 1e-9);
            assert!((s[1] - (f[1] - 2.0)).abs() < 1e-9);
            assert!((s[2] - (f[2] + 3.0)).abs() < 1e-9);
        }
    }

    #[test]
    fn pair_scaling_distinguishes_ordinary_excluded_and_14_pairs() {
        let (top, _) = two_chains();
        let model = MmModel::new(&top);
        assert_eq!(model.pair_scaling(0, 1), None); // 1-2
        assert_eq!(model.pair_scaling(2, 0), None); // 1-3
        assert_eq!(model.pair_scaling(3, 0), Some((1.2, 2.0))); // 1-4
        assert_eq!(model.pair_scaling(1, 4), Some((1.0, 1.0))); // 1-4, GLYCAM-like
        assert_eq!(model.pair_scaling(0, 4), Some((1.0, 1.0))); // 1-5
        assert_eq!(model.pair_scaling(0, 6), Some((1.0, 1.0))); // other molecule
    }

    #[test]
    fn lazy_excluded_bitmap_matches_topology_excluded_pairs() {
        let (top, _) = two_chains();
        let model = MmModel::new(&top);
        let bm = model.excluded();
        let expected: std::collections::HashSet<(usize, usize)> = top.excluded_pairs().collect();
        for i in 0..top.n_atoms() {
            for j in (i + 1)..top.n_atoms() {
                assert_eq!(
                    bm.contains(i, j),
                    expected.contains(&(i, j)),
                    "mismatch for pair ({i}, {j})"
                );
            }
        }
    }

    #[test]
    fn energy_trajectory_matches_frame_by_frame_energy() {
        let (top, coords0) = two_chains();
        let coords1: Vec<[f64; 3]> = coords0
            .iter()
            .map(|c| [c[0] + 0.15, c[1] - 0.1, c[2] + 0.25])
            .collect();
        let model = MmModel::new(&top);
        let mut flat = Vec::new();
        flat.extend_from_slice(&coords0);
        flat.extend_from_slice(&coords1);

        let traj = model.energy_trajectory(&top, &flat);
        assert_eq!(traj.len(), 2);
        assert_eq!(traj[0], model.energy(&top, &coords0));
        assert_eq!(traj[1], model.energy(&top, &coords1));
        assert!(model.energy_trajectory(&top, &[]).is_empty());
    }
}
