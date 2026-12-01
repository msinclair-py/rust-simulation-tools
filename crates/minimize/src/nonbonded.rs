//! Direct-space non-bonded force evaluation (LJ + Ewald direct).
//!
//! Computes Lennard-Jones (van der Waals) and direct-space Ewald
//! electrostatic forces for all pairs in a [`NeighborList`], plus
//! scaled 1-4 interactions from the dihedral topology.
//!
//! Energy is returned in kcal/mol and forces in kcal/(mol*A).
//! Positions and box dimensions are in Angstroms.
//!
//! # AMBER conventions
//!
//! * LJ parameters use the A/B coefficient form:
//!   `E_lj = A_ij / r^12 - B_ij / r^6`
//!
//! * [`NonbondedParams::charges`] are the topology's charges scaled by
//!   `sqrt(COULOMB_KCAL_ANGSTROM)`, so the Coulomb energy in kcal/mol is
//!   simply `E_elec = q_i * q_j / r`.
//!
//! * Each 1-4 pair is scaled by its own `1/SCEE` (electrostatics) and
//!   `1/SCNB` (LJ), taken from the dihedral term that carries it.

use crate::neighbor_list::NeighborList;
use rst_core::topology::{Pair14, Topology};
use rst_core::units::COULOMB_KCAL_ANGSTROM;

// ---------------------------------------------------------------------------
// PairBitmap -- identical to the one in mmpbsa/mm_energy.rs
// ---------------------------------------------------------------------------

/// Flat triangular bitmap for O(1) pair lookups without hashing.
///
/// For a pair (i, j) where i < j, the bit index is `j*(j-1)/2 + i`.
pub struct PairBitmap {
    data: Vec<u64>,
    _n_atoms: usize,
}

impl PairBitmap {
    /// Create a new empty bitmap for `n_atoms` atoms.
    pub fn new(n_atoms: usize) -> Self {
        let n_bits = if n_atoms >= 2 {
            n_atoms * (n_atoms - 1) / 2
        } else {
            0
        };
        let n_words = if n_bits > 0 { n_bits.div_ceil(64) } else { 1 };
        Self {
            data: vec![0u64; n_words],
            _n_atoms: n_atoms,
        }
    }

    /// Set the bit for pair (i, j) where i < j.
    #[inline]
    pub fn set(&mut self, i: usize, j: usize) {
        debug_assert!(i < j);
        let idx = j * (j - 1) / 2 + i;
        self.data[idx / 64] |= 1u64 << (idx % 64);
    }

    /// Test whether pair (i, j) is set, where i < j.
    #[inline]
    pub fn contains(&self, i: usize, j: usize) -> bool {
        debug_assert!(i < j);
        let idx = j * (j - 1) / 2 + i;
        (self.data[idx / 64] >> (idx % 64)) & 1 != 0
    }
}

// ---------------------------------------------------------------------------
// NonbondedParams
// ---------------------------------------------------------------------------

/// Precomputed non-bonded parameters for fast lookup during force evaluation.
pub struct NonbondedParams {
    /// Excluded pairs: everything within three bonds, so 1-4 pairs too.
    pub excluded: PairBitmap,
    /// Scaled 1-4 pairs, each with its own SCEE/SCNB.
    pub pairs_14: Vec<Pair14>,
    /// Charges scaled so that `q_i * q_j / r` is in kcal/mol.
    pub charges: Vec<f64>,
}

impl NonbondedParams {
    /// Build non-bonded parameters from a topology.
    pub fn from_topology(topology: &Topology) -> Self {
        let mut excluded = PairBitmap::new(topology.n_atoms().max(2));
        for (i, j) in topology.excluded_pairs() {
            excluded.set(i, j);
        }
        let scale = COULOMB_KCAL_ANGSTROM.sqrt();
        Self {
            excluded,
            pairs_14: topology.pairs_14().to_vec(),
            charges: topology.charges().iter().map(|q| q * scale).collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// Minimum-image helper
// ---------------------------------------------------------------------------

/// Compute the minimum-image displacement vector and squared distance.
///
/// Returns `(dx, dy, dz, r2)` where `dx, dy, dz` point from atom `j`
/// to atom `i` (i.e. `pos_i - pos_j`) after applying minimum image.
#[inline]
fn min_image_dr(pos_i: &[f64; 3], pos_j: &[f64; 3], box_dims: &[f64; 3]) -> (f64, f64, f64, f64) {
    let mut dx = pos_i[0] - pos_j[0];
    let mut dy = pos_i[1] - pos_j[1];
    let mut dz = pos_i[2] - pos_j[2];
    dx -= (dx / box_dims[0]).round() * box_dims[0];
    dy -= (dy / box_dims[1]).round() * box_dims[1];
    dz -= (dz / box_dims[2]).round() * box_dims[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    (dx, dy, dz, r2)
}

// ---------------------------------------------------------------------------
// erfc approximation
// ---------------------------------------------------------------------------

/// Fast rational approximation of the complementary error function.
///
/// Abramowitz & Stegun formula 7.1.26, max error ~ 1.5e-7.
/// This is sufficient for molecular simulation energy/force accuracy.
#[inline]
fn erfc_approx(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t3 * t;
    let t5 = t4 * t;
    let poly = 0.254_829_592 * t - 0.284_496_736 * t2 + 1.421_413_741 * t3 - 1.453_152_027 * t4
        + 1.061_405_429 * t5;
    poly * (-x * x).exp()
}

// ---------------------------------------------------------------------------
// Main force routine
// ---------------------------------------------------------------------------

/// Compute direct-space non-bonded forces (LJ + direct-space Ewald electrostatics).
///
/// Also evaluates 1-4 interactions with appropriate scaling.
///
/// Forces are **added** to the `forces` array (not overwritten) so that
/// bonded contributions can be accumulated in the same array beforehand.
///
/// # Returns
///
/// A tuple `(vdw_energy, elec_direct_energy, vdw_14_energy, elec_14_energy)`
/// with all components in kcal/mol.
///
/// # Arguments
///
/// * `topology`      - AMBER topology with LJ params and charges.
/// * `positions`     - Atom positions in Angstroms.
/// * `forces`        - Mutable force array; contributions are added in-place.
/// * `neighbor_list` - Pre-built cell-list neighbor list.
/// * `nb_params`     - Precomputed exclusion / 1-4 bitmaps and scale factors.
/// * `box_dims`      - Orthorhombic box dimensions in Angstroms.
/// * `ewald_alpha`   - Ewald splitting parameter (1/Angstrom).
pub fn compute_nonbonded_forces(
    topology: &Topology,
    positions: &[[f64; 3]],
    forces: &mut [[f64; 3]],
    neighbor_list: &NeighborList,
    nb_params: &NonbondedParams,
    box_dims: &[f64; 3],
    ewald_alpha: f64,
) -> (f64, f64, f64, f64) {
    let cutoff_sq = neighbor_list.cutoff * neighbor_list.cutoff;
    let two_alpha_over_sqrt_pi = 2.0 * ewald_alpha * std::f64::consts::FRAC_2_SQRT_PI * 0.5;
    // Note: FRAC_2_SQRT_PI = 2/sqrt(pi), so 2*alpha/sqrt(pi) = alpha * FRAC_2_SQRT_PI
    let alpha_sq = ewald_alpha * ewald_alpha;

    let mut vdw_energy = 0.0f64;
    let mut elec_energy = 0.0f64;
    let mut vdw_14_energy = 0.0f64;
    let mut elec_14_energy = 0.0f64;

    // ------------------------------------------------------------------
    // Process neighbor-list pairs (non-bonded + 1-4 that happen to be
    // in range, though 1-4 pairs may also be beyond cutoff -- we handle
    // them separately below).
    // ------------------------------------------------------------------
    for &(i, j) in &neighbor_list.pairs {
        let (dx, dy, dz, r2) = min_image_dr(&positions[i], &positions[j], box_dims);

        // Excluded pairs (1-2, 1-3, 1-4); 1-4 pairs are handled below.
        if nb_params.excluded.contains(i, j) {
            continue;
        }

        // Regular non-bonded pair.
        if r2 >= cutoff_sq || r2 < 1.0e-10 {
            continue;
        }

        let r = r2.sqrt();
        let inv_r = 1.0 / r;
        let r6 = r2 * r2 * r2;
        let r12 = r6 * r6;
        let inv_r6 = 1.0 / r6;
        let inv_r12 = 1.0 / r12;

        // ----- LJ -----
        let (a, b) = topology.lj_ab(i, j);
        let e_lj = a * inv_r12 - b * inv_r6;
        vdw_energy += e_lj;

        // LJ force magnitude (divided by r for convenience):
        // F_lj = (12*A/r^13 - 6*B/r^7) directed along r_ij
        // F_lj / r = 12*A/r^14 - 6*B/r^8
        let f_lj_over_r = (12.0 * a * inv_r12 - 6.0 * b * inv_r6) * inv_r * inv_r;

        // ----- Direct-space Ewald electrostatics -----
        let qi = nb_params.charges[i];
        let qj = nb_params.charges[j];
        let alpha_r = ewald_alpha * r;
        let erfc_val = erfc_approx(alpha_r);
        let exp_val = (-alpha_sq * r2).exp();

        // E_direct = q_i * q_j * erfc(alpha*r) / r
        let e_elec = qi * qj * erfc_val * inv_r;
        elec_energy += e_elec;

        // F_direct / r = q_i * q_j * [erfc(alpha*r)/r^2 + 2*alpha/sqrt(pi) * exp(-alpha^2*r^2)/r] / r
        //             = q_i * q_j * [erfc(alpha*r)/r^3 + 2*alpha/sqrt(pi) * exp(-alpha^2*r^2)/r^2]
        let f_elec_over_r = qi
            * qj
            * (erfc_val * inv_r * inv_r * inv_r + two_alpha_over_sqrt_pi * exp_val * inv_r * inv_r);

        let f_total_over_r = f_lj_over_r + f_elec_over_r;

        // Apply Newton's third law.
        forces[i][0] += f_total_over_r * dx;
        forces[i][1] += f_total_over_r * dy;
        forces[i][2] += f_total_over_r * dz;
        forces[j][0] -= f_total_over_r * dx;
        forces[j][1] -= f_total_over_r * dy;
        forces[j][2] -= f_total_over_r * dz;
    }

    // ------------------------------------------------------------------
    // Scaled 1-4 pairs: full Coulomb (no Ewald splitting) and LJ, each
    // divided by the pair's own SCEE / SCNB, regardless of cutoff.
    // ------------------------------------------------------------------
    for p in &nb_params.pairs_14 {
        let (lo, hi) = (p.i, p.j);
        let (dx, dy, dz, r2) = min_image_dr(&positions[lo], &positions[hi], box_dims);
        if r2 < 1.0e-10 {
            continue;
        }

        let r = r2.sqrt();
        let inv_r = 1.0 / r;
        let r6 = r2 * r2 * r2;
        let r12 = r6 * r6;
        let inv_r6 = 1.0 / r6;
        let inv_r12 = 1.0 / r12;

        let (a, b) = topology.lj_ab(lo, hi);
        let e_lj = (a * inv_r12 - b * inv_r6) / p.scnb;
        vdw_14_energy += e_lj;

        let f_lj = (12.0 * a * inv_r12 - 6.0 * b * inv_r6) * inv_r * inv_r / p.scnb;

        let qi = nb_params.charges[lo];
        let qj = nb_params.charges[hi];
        let e_elec = qi * qj * inv_r / p.scee;
        elec_14_energy += e_elec;

        let f_elec = qi * qj * inv_r * inv_r * inv_r / p.scee;

        let f_total = f_lj + f_elec;
        forces[lo][0] += f_total * dx;
        forces[lo][1] += f_total * dy;
        forces[lo][2] += f_total * dz;
        forces[hi][0] -= f_total * dx;
        forces[hi][1] -= f_total * dy;
        forces[hi][2] -= f_total * dz;
    }

    (vdw_energy, elec_energy, vdw_14_energy, elec_14_energy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rst_core::topology::{
        Atom, Bond, BondType, Dihedral, DihedralType, LjTable, TopologyBuilder,
    };

    /// One residue of atoms with the given charges (e), a single LJ type
    /// with coefficients `(A, B)`, bonds, and torsions that each carry a
    /// 1-4 pair scaled by `(scee, scnb)`.
    fn topology(
        charges: &[f64],
        (a, b): (f64, f64),
        bonds: &[(usize, usize)],
        torsions_14: &[([usize; 4], f64, f64)],
    ) -> Topology {
        let mut t = TopologyBuilder::new("nonbonded test");
        t.set_lj_table(LjTable::new(1, vec![0], vec![a], vec![b]));
        t.add_residue("RES");
        for &charge in charges {
            t.add_atom(Atom {
                name: "C".into(),
                amber_type: "CT".into(),
                lj_type: 0,
                charge,
                atomic_number: 6,
                mass: 12.0,
                radius: 1.7,
                screen: 0.72,
            });
        }
        let bt = t.add_bond_type(BondType { k: 300.0, r0: 1.5 });
        for &(i, j) in bonds {
            t.add_bond(Bond { i, j, ty: bt });
        }
        for &([i, j, k, l], scee, scnb) in torsions_14 {
            let ty = t.add_dihedral_type(DihedralType {
                k: 1.0,
                periodicity: 2.0,
                phase: std::f64::consts::PI,
                scee,
                scnb,
            });
            t.add_dihedral(Dihedral {
                i,
                j,
                k,
                l,
                ty,
                improper: false,
                calc_14: true,
            });
        }
        t.build().unwrap()
    }

    #[test]
    fn pair_bitmap_basic() {
        let mut bm = PairBitmap::new(10);
        assert!(!bm.contains(2, 5));
        bm.set(2, 5);
        assert!(bm.contains(2, 5));
        assert!(!bm.contains(1, 5));
    }

    #[test]
    fn nonbonded_params_from_empty_topology() {
        let top = topology(&[0.0; 4], (0.0, 0.0), &[], &[]);
        let params = NonbondedParams::from_topology(&top);
        // No exclusions and no 1-4 pairs in an unbonded topology.
        assert!(!params.excluded.contains(0, 1));
        assert!(params.pairs_14.is_empty());
    }

    #[test]
    fn lj_force_repulsive_at_short_range() {
        // Two neutral atoms with LJ parameters close together.
        // At short range, the repulsive A/r^12 term dominates, pushing apart.
        // A = 1.0e6, B = 1.0e3 (arbitrary but gives a nice potential);
        // no electrostatics.
        let top = topology(&[0.0, 0.0], (1.0e6, 1.0e3), &[], &[]);

        let positions = [[10.0, 15.0, 15.0], [12.0, 15.0, 15.0]]; // 2 A apart
        let box_dims = [30.0, 30.0, 30.0];

        let mut nlist = NeighborList::new(14.0, 0.0);
        nlist.build(&positions, &box_dims);

        let params = NonbondedParams::from_topology(&top);
        let mut forces = [[0.0f64; 3]; 2];

        let (vdw, elec, vdw_14, elec_14) = compute_nonbonded_forces(
            &top,
            &positions,
            &mut forces,
            &nlist,
            &params,
            &box_dims,
            0.0,
        );

        // VDW energy should be large and positive (repulsive regime).
        assert!(vdw > 0.0, "vdw energy = {} should be > 0", vdw);
        // No charges, so electrostatic should be zero.
        assert!(elec.abs() < 1e-15, "elec energy = {} should be ~0", elec);
        assert!(vdw_14.abs() < 1e-15);
        assert!(elec_14.abs() < 1e-15);

        // Force on atom 0 should be in -x direction (pushed left by atom 1
        // which is to the right), and force on atom 1 in +x.
        // Wait -- the displacement vector is pos[0] - pos[1] = (-2, 0, 0).
        // For repulsive force: atom 0 is pushed in the -x direction? No:
        // The displacement from j to i is pos_i - pos_j. If LJ is repulsive,
        // force on i is along +displacement (away from j), so atom 0 gets
        // pushed in -x direction and atom 1 in +x direction.
        // Actually: dx = pos[0] - pos[1] = -2. Force = f_over_r * dx.
        // For repulsion at short range, f_over_r > 0 (12A/r^14 dominates).
        // So force on i: f_over_r * (-2) < 0 => atom 0 pushed in -x. Good.
        assert!(
            forces[0][0] < 0.0,
            "atom 0 should be pushed in -x, got {}",
            forces[0][0]
        );
        assert!(
            forces[1][0] > 0.0,
            "atom 1 should be pushed in +x, got {}",
            forces[1][0]
        );

        // Newton's 3rd law.
        assert!(
            (forces[0][0] + forces[1][0]).abs() < 1e-10,
            "Newton's 3rd law violated: {} + {} != 0",
            forces[0][0],
            forces[1][0]
        );
    }

    #[test]
    fn coulomb_force_between_like_charges() {
        // Two atoms with positive AMBER charges, no LJ.
        let top = topology(&[1.0, 1.0], (0.0, 0.0), &[], &[]);

        let positions = [[10.0, 15.0, 15.0], [15.0, 15.0, 15.0]]; // 5 A apart
        let box_dims = [30.0, 30.0, 30.0];

        let mut nlist = NeighborList::new(14.0, 0.0);
        nlist.build(&positions, &box_dims);

        let params = NonbondedParams::from_topology(&top);
        let mut forces = [[0.0f64; 3]; 2];

        // alpha = 0 => erfc(0) = 1 => full Coulomb (no splitting).
        let (vdw, elec, _, _) = compute_nonbonded_forces(
            &top,
            &positions,
            &mut forces,
            &nlist,
            &params,
            &box_dims,
            0.0,
        );

        // E = q_i_amber * q_j_amber / r = 18.2223^2 / 5 = 332.0637 / 5 = 66.41274
        let expected_elec = 18.2223 * 18.2223 / 5.0;
        assert!(
            (elec - expected_elec).abs() < 0.01,
            "elec = {}, expected {}",
            elec,
            expected_elec
        );
        assert!(vdw.abs() < 1e-15);

        // Like charges repel: atom 0 pushed in -x direction.
        assert!(
            forces[0][0] < 0.0,
            "atom 0 force_x = {} should be < 0 (repulsive)",
            forces[0][0]
        );
    }

    #[test]
    fn excluded_pair_skipped() {
        // Pair (0,1) is excluded by its 1-2 bond.
        let top = topology(&[1.0, 1.0], (1.0e6, 1.0e3), &[(0, 1)], &[]);

        let positions = [[10.0, 15.0, 15.0], [12.0, 15.0, 15.0]];
        let box_dims = [30.0, 30.0, 30.0];

        let mut nlist = NeighborList::new(14.0, 0.0);
        nlist.build(&positions, &box_dims);

        let params = NonbondedParams::from_topology(&top);
        let mut forces = [[0.0f64; 3]; 2];

        let (vdw, elec, vdw_14, elec_14) = compute_nonbonded_forces(
            &top,
            &positions,
            &mut forces,
            &nlist,
            &params,
            &box_dims,
            0.0,
        );

        // Excluded pair: all energies and forces should be zero.
        assert!(vdw.abs() < 1e-15, "vdw should be 0 for excluded pair");
        assert!(elec.abs() < 1e-15, "elec should be 0 for excluded pair");
        assert!(vdw_14.abs() < 1e-15);
        assert!(elec_14.abs() < 1e-15);
        assert!(forces[0][0].abs() < 1e-15);
        assert!(forces[1][0].abs() < 1e-15);
    }

    #[test]
    fn one_four_pair_scaled() {
        // Set up a 4-atom chain with a dihedral that defines a 1-4 pair.
        // Bonds 0-1, 1-2, 2-3 exclude every pair, the 1-4 pair (0,3)
        // included; dihedral 0-1-2-3 carries it, scaled by 1.2 / 2.0.
        let top = topology(
            &[1.0, 0.0, 0.0, 1.0],
            (1.0e5, 1.0e2),
            &[(0, 1), (1, 2), (2, 3)],
            &[([0, 1, 2, 3], 1.2, 2.0)],
        );

        let positions = [
            [10.0, 15.0, 15.0], // atom 0
            [11.5, 15.0, 15.0], // atom 1
            [13.0, 15.0, 15.0], // atom 2
            [14.5, 15.0, 15.0], // atom 3
        ];
        let box_dims = [30.0, 30.0, 30.0];

        let mut nlist = NeighborList::new(14.0, 0.0);
        nlist.build(&positions, &box_dims);

        let params = NonbondedParams::from_topology(&top);
        let mut forces = [[0.0f64; 3]; 4];

        let (vdw, elec, vdw_14, elec_14) = compute_nonbonded_forces(
            &top,
            &positions,
            &mut forces,
            &nlist,
            &params,
            &box_dims,
            0.0,
        );

        // Regular VDW and elec should be zero (all pairs excluded).
        assert!(
            vdw.abs() < 1e-15,
            "vdw should be 0 (all excluded), got {}",
            vdw
        );
        assert!(
            elec.abs() < 1e-15,
            "elec should be 0 (all excluded), got {}",
            elec
        );

        // 1-4 VDW and elec should be non-zero (scaled).
        let r: f64 = 4.5; // distance between atoms 0 and 3
        let r6 = r.powi(6);
        let r12 = r.powi(12);
        let expected_vdw_14 = (1.0e5 / r12 - 1.0e2 / r6) / 2.0;
        let expected_elec_14 = 18.2223 * 18.2223 / r / 1.2;

        assert!(
            (vdw_14 - expected_vdw_14).abs() < 1e-6,
            "vdw_14 = {}, expected {}",
            vdw_14,
            expected_vdw_14
        );
        assert!(
            (elec_14 - expected_elec_14).abs() < 0.01,
            "elec_14 = {}, expected {}",
            elec_14,
            expected_elec_14
        );
    }

    #[test]
    fn each_14_pair_uses_its_own_scaling() {
        // Chain 0-1-2-3-4: pair (0,3) is AMBER-scaled (1.2 / 2.0), pair
        // (1,4) GLYCAM-scaled (1.0 / 1.0).
        let top = topology(
            &[1.0, 1.0, 0.0, 1.0, 1.0],
            (1.0e5, 1.0e2),
            &[(0, 1), (1, 2), (2, 3), (3, 4)],
            &[([0, 1, 2, 3], 1.2, 2.0), ([1, 2, 3, 4], 1.0, 1.0)],
        );
        let positions = [
            [10.0, 15.0, 15.0],
            [11.5, 15.0, 15.0],
            [13.0, 15.0, 15.0],
            [14.5, 15.0, 15.0],
            [16.0, 15.0, 15.0],
        ];
        let box_dims = [30.0, 30.0, 30.0];
        let mut nlist = NeighborList::new(14.0, 0.0);
        nlist.build(&positions, &box_dims);
        let params = NonbondedParams::from_topology(&top);
        let mut forces = [[0.0f64; 3]; 5];
        let (_, _, vdw_14, elec_14) = compute_nonbonded_forces(
            &top,
            &positions,
            &mut forces,
            &nlist,
            &params,
            &box_dims,
            0.0,
        );
        // Both pairs are 4.5 Å apart with unit charges.
        let r: f64 = 4.5;
        let lj = 1.0e5 / r.powi(12) - 1.0e2 / r.powi(6);
        let coul = 18.2223 * 18.2223 / r;
        assert!(
            (vdw_14 - (lj / 2.0 + lj / 1.0)).abs() < 1e-9,
            "vdw_14 = {vdw_14}"
        );
        assert!(
            (elec_14 - (coul / 1.2 + coul / 1.0)).abs() < 1e-6,
            "elec_14 = {elec_14}"
        );
    }

    #[test]
    fn ewald_splitting_reduces_energy() {
        // With alpha > 0, erfc(alpha*r) < 1, so direct-space energy should
        // be smaller than the full Coulomb energy.
        let top = topology(&[1.0, 1.0], (0.0, 0.0), &[], &[]);

        let positions = [[10.0, 15.0, 15.0], [15.0, 15.0, 15.0]];
        let box_dims = [30.0, 30.0, 30.0];

        let mut nlist = NeighborList::new(14.0, 0.0);
        nlist.build(&positions, &box_dims);
        let params = NonbondedParams::from_topology(&top);

        // Full Coulomb (alpha=0).
        let mut forces_full = [[0.0f64; 3]; 2];
        let (_, elec_full, _, _) = compute_nonbonded_forces(
            &top,
            &positions,
            &mut forces_full,
            &nlist,
            &params,
            &box_dims,
            0.0,
        );

        // Ewald split (alpha = 0.3).
        let mut forces_ewald = [[0.0f64; 3]; 2];
        let (_, elec_ewald, _, _) = compute_nonbonded_forces(
            &top,
            &positions,
            &mut forces_ewald,
            &nlist,
            &params,
            &box_dims,
            0.3,
        );

        assert!(
            elec_ewald < elec_full,
            "Ewald direct ({}) should be < full Coulomb ({})",
            elec_ewald,
            elec_full
        );
        assert!(elec_ewald > 0.0, "Ewald direct should still be positive");
    }

    #[test]
    fn newton_third_law_multi_atom() {
        // Total force on the system should be zero.
        let top = topology(&[1.0, -0.5, 0.25], (1.0e5, 1.0e2), &[], &[]);

        let positions = [[10.0, 15.0, 15.0], [13.0, 17.0, 14.0], [11.0, 12.0, 18.0]];
        let box_dims = [30.0, 30.0, 30.0];

        let mut nlist = NeighborList::new(14.0, 0.0);
        nlist.build(&positions, &box_dims);
        let params = NonbondedParams::from_topology(&top);
        let mut forces = [[0.0f64; 3]; 3];

        compute_nonbonded_forces(
            &top,
            &positions,
            &mut forces,
            &nlist,
            &params,
            &box_dims,
            0.2,
        );

        let total_x: f64 = forces.iter().map(|f| f[0]).sum();
        let total_y: f64 = forces.iter().map(|f| f[1]).sum();
        let total_z: f64 = forces.iter().map(|f| f[2]).sum();

        assert!(
            total_x.abs() < 1e-8,
            "total force x = {} (should be ~0)",
            total_x
        );
        assert!(
            total_y.abs() < 1e-8,
            "total force y = {} (should be ~0)",
            total_y
        );
        assert!(
            total_z.abs() < 1e-8,
            "total force z = {} (should be ~0)",
            total_z
        );
    }

    #[test]
    fn erfc_approx_accuracy() {
        // Compare our erfc approximation against known values.
        let test_cases: [(f64, f64); 5] = [
            (0.0, 1.0),
            (0.5, 0.4795),
            (1.0, 0.1573),
            (2.0, 0.00468),
            (3.0, 0.0000221),
        ];
        for (x, expected) in test_cases {
            let result = erfc_approx(x);
            let rel_err = if expected.abs() > 1e-10 {
                ((result - expected) / expected).abs()
            } else {
                (result - expected).abs()
            };
            assert!(
                rel_err < 0.01,
                "erfc({}) = {}, expected ~{}, rel_err = {}",
                x,
                result,
                expected,
                rel_err
            );
        }
    }

    #[test]
    fn zero_alpha_gives_full_coulomb() {
        // With alpha = 0, erfc(0) = 1, so we should get full Coulomb.
        let top = topology(&[1.0, -1.0], (0.0, 0.0), &[], &[]);

        let positions = [[10.0, 15.0, 15.0], [14.0, 15.0, 15.0]]; // 4 A apart
        let box_dims = [30.0, 30.0, 30.0];

        let mut nlist = NeighborList::new(14.0, 0.0);
        nlist.build(&positions, &box_dims);
        let params = NonbondedParams::from_topology(&top);
        let mut forces = [[0.0f64; 3]; 2];

        let (_, elec, _, _) = compute_nonbonded_forces(
            &top,
            &positions,
            &mut forces,
            &nlist,
            &params,
            &box_dims,
            0.0,
        );

        // E = qi*qj/r = 18.2223 * (-18.2223) / 4 = -332.0637 / 4 = -83.016
        let expected = 18.2223 * (-18.2223) / 4.0;
        assert!(
            (elec - expected).abs() < 0.01,
            "elec = {}, expected {}",
            elec,
            expected
        );
    }
}
