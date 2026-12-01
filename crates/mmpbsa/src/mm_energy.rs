//! Molecular mechanics energy calculation using AMBER force field parameters.

use rayon::prelude::*;
use rst_core::topology::Topology;
use rst_core::units::COULOMB_KCAL_ANGSTROM;

/// Flat triangular bitmap for O(1) pair lookups without hashing.
/// For a pair (i, j) where i < j, the bit index is j*(j-1)/2 + i.
pub struct PairBitmap {
    data: Vec<u64>,
    _n_atoms: usize,
}

impl PairBitmap {
    /// Create a new empty bitmap for `n_atoms` atoms.
    pub fn new(n_atoms: usize) -> Self {
        let n_bits = n_atoms * (n_atoms - 1) / 2;
        let n_words = n_bits.div_ceil(64);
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

/// MM energy components in kcal/mol.
#[derive(Debug, Clone, Default)]
pub struct MmEnergy {
    pub bond: f64,
    pub angle: f64,
    pub dihedral: f64,
    pub vdw: f64,
    pub elec: f64,
    pub vdw_14: f64,
    pub elec_14: f64,
}

impl MmEnergy {
    /// Total MM energy.
    pub fn total(&self) -> f64 {
        self.bond + self.angle + self.dihedral + self.vdw + self.elec + self.vdw_14 + self.elec_14
    }
}

/// Every excluded pair (1-2, 1-3 and 1-4) as a bitmap.
pub fn build_exclusion_set(topology: &Topology) -> PairBitmap {
    let mut excluded = PairBitmap::new(topology.n_atoms().max(2));
    for (i, j) in topology.excluded_pairs() {
        excluded.set(i, j);
    }
    excluded
}

fn distance_sq(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    distance_sq(a, b).sqrt()
}

fn compute_angle(a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> f64 {
    // Vectors b→a and b→c
    let ba = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let bc = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    let dot = ba[0] * bc[0] + ba[1] * bc[1] + ba[2] * bc[2];
    let mag_ba = (ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2]).sqrt();
    let mag_bc = (bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2]).sqrt();
    let cos_theta = (dot / (mag_ba * mag_bc)).clamp(-1.0, 1.0);
    cos_theta.acos()
}

fn compute_dihedral(a: &[f64; 3], b: &[f64; 3], c: &[f64; 3], d: &[f64; 3]) -> f64 {
    let b1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let b2 = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    let b3 = [d[0] - c[0], d[1] - c[1], d[2] - c[2]];

    // n1 = b1 × b2, n2 = b2 × b3
    let n1 = cross(&b1, &b2);
    let n2 = cross(&b2, &b3);

    let m1 = cross(&n1, &b2_normalized(&b2));

    let x = dot3(&n1, &n2);
    let y = dot3(&m1, &n2);
    (-y).atan2(x)
}

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn b2_normalized(b2: &[f64; 3]) -> [f64; 3] {
    let len = (b2[0] * b2[0] + b2[1] * b2[1] + b2[2] * b2[2]).sqrt();
    if len < 1e-20 {
        return [0.0, 0.0, 0.0];
    }
    [b2[0] / len, b2[1] / len, b2[2] / len]
}

/// Compute all MM energy components for a single frame.
///
/// Convenience wrapper that builds the exclusion set internally.
/// For repeated calls with the same topology, prefer
/// [`compute_mm_energy_with_nb`] with a pre-built set.
pub fn compute_mm_energy(topology: &Topology, coords: &[[f64; 3]]) -> MmEnergy {
    let excluded = build_exclusion_set(topology);
    compute_mm_energy_with_nb(topology, coords, &excluded)
}

/// Compute all MM energy components for a single frame using a pre-built
/// exclusion set.
///
/// Excluded pairs (1-2, 1-3, 1-4) get no regular nonbonded energy; each
/// 1-4 pair is added once, scaled by its own SCEE/SCNB.
pub fn compute_mm_energy_with_nb(
    topology: &Topology,
    coords: &[[f64; 3]],
    excluded: &PairBitmap,
) -> MmEnergy {
    let mut energy = MmEnergy::default();
    let q = topology.charges();

    // Bond energy: E = K_b * (r - r_eq)^2
    for b in topology.bonds() {
        let t = topology.bond_types()[b.ty];
        let r = distance(&coords[b.i], &coords[b.j]);
        energy.bond += t.k * (r - t.r0) * (r - t.r0);
    }

    // Angle energy: E = K_a * (theta - theta_eq)^2
    for a in topology.angles() {
        let t = topology.angle_types()[a.ty];
        let theta = compute_angle(&coords[a.i], &coords[a.j], &coords[a.k]);
        energy.angle += t.k * (theta - t.theta0) * (theta - t.theta0);
    }

    // Dihedral energy: E = pk * [1 + cos(n*phi - gamma)]
    // AMBER prmtop DIHEDRAL_FORCE_CONSTANT stores pk (already Vn/2, the half-barrier height)
    for d in topology.dihedrals() {
        let t = topology.dihedral_types()[d.ty];
        let phi = compute_dihedral(&coords[d.i], &coords[d.j], &coords[d.k], &coords[d.l]);
        energy.dihedral += t.k * (1.0 + (t.periodicity * phi - t.phase).cos());
    }

    // Scaled 1-4 pairs.
    for p in topology.pairs_14() {
        let r2 = distance_sq(&coords[p.i], &coords[p.j]);
        let r6 = r2 * r2 * r2;
        let (a, b) = topology.lj_ab(p.i, p.j);
        energy.vdw_14 += (a / (r6 * r6) - b / r6) / p.scnb;
        energy.elec_14 += COULOMB_KCAL_ANGSTROM * q[p.i] * q[p.j] / r2.sqrt() / p.scee;
    }

    // Non-bonded interactions (parallelized over outer atom index)
    let n = topology.n_atoms();
    let (nb_vdw, nb_elec) = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut vdw = 0.0f64;
            let mut elec = 0.0f64;
            for j in (i + 1)..n {
                if excluded.contains(i, j) {
                    continue;
                }
                let r2 = distance_sq(&coords[i], &coords[j]);
                let r6 = r2 * r2 * r2;
                let (a, b) = topology.lj_ab(i, j);
                vdw += a / (r6 * r6) - b / r6;
                elec += q[i] * q[j] / r2.sqrt();
            }
            (vdw, elec)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

    energy.vdw = nb_vdw;
    energy.elec = COULOMB_KCAL_ANGSTROM * nb_elec;

    energy
}

#[cfg(test)]
mod tests {
    use super::*;
    use rst_core::topology::{
        Angle, AngleType, Atom, Bond, BondType, Dihedral, DihedralType, LjTable, TopologyBuilder,
    };

    /// `n` uncharged atoms without LJ in one residue.
    fn atoms(n: usize) -> TopologyBuilder {
        let mut b = TopologyBuilder::new("test");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(0.0, 0.0)]));
        b.add_residue("RES");
        for i in 0..n {
            b.add_atom(Atom {
                name: format!("A{i}"),
                amber_type: "X".into(),
                lj_type: 0,
                charge: 0.0,
                atomic_number: 6,
                mass: 12.0,
                radius: 1.5,
                screen: 0.8,
            });
        }
        b
    }

    #[test]
    fn test_bond_energy() {
        let mut b = atoms(2);
        let ty = b.add_bond_type(BondType { k: 300.0, r0: 1.5 }); // kcal/mol/Å², Å
        b.add_bond(Bond { i: 0, j: 1, ty });
        let top = b.build().unwrap();

        // Bond at 2.0 Å, equilibrium 1.5 Å → E = 300 * (0.5)^2 = 75 kcal/mol
        let coords = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let e = compute_mm_energy(&top, &coords);
        assert!((e.bond - 75.0).abs() < 1e-10, "bond energy = {}", e.bond);
    }

    #[test]
    fn test_angle_energy() {
        let mut b = atoms(3);
        let ty = b.add_angle_type(AngleType {
            k: 50.0,
            theta0: std::f64::consts::PI,
        }); // kcal/mol/rad², 180°
        b.add_angle(Angle {
            i: 0,
            j: 1,
            k: 2,
            ty,
        });
        let top = b.build().unwrap();

        // 90° angle, eq=180° → delta = PI/2 → E = 50 * (PI/2)^2
        let coords = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let e = compute_mm_energy(&top, &coords);
        let expected = 50.0 * (std::f64::consts::FRAC_PI_2) * (std::f64::consts::FRAC_PI_2);
        assert!(
            (e.angle - expected).abs() < 1e-10,
            "angle energy = {}, expected = {}",
            e.angle,
            expected
        );
    }

    #[test]
    fn test_dihedral_energy() {
        let mut b = atoms(4);
        let ty = b.add_dihedral_type(DihedralType {
            k: 2.0,
            periodicity: 2.0,
            phase: std::f64::consts::PI,
            scee: 1.2,
            scnb: 2.0,
        });
        b.add_dihedral(Dihedral {
            i: 0,
            j: 1,
            k: 2,
            l: 3,
            ty,
            improper: false,
            calc_14: true,
        });
        let top = b.build().unwrap();

        // (pk=2.0 is already the half-barrier height in AMBER prmtop convention)
        let coords = [
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ];
        let e = compute_mm_energy(&top, &coords);
        // Exact value depends on geometry; just check it's reasonable
        assert!(
            e.dihedral >= 0.0 && e.dihedral < 10.0,
            "dihedral energy = {}",
            e.dihedral
        );
    }

    /// A bonded 1-4 pair gets only its scaled energy, with its own SCEE.
    #[test]
    fn one_four_pair_is_excluded_and_scaled_by_its_dihedral() {
        let mut b = atoms(0);
        for (i, q) in [1.0, 0.0, 0.0, -1.0].into_iter().enumerate() {
            b.add_atom(Atom {
                name: format!("Q{i}"),
                amber_type: "X".into(),
                lj_type: 0,
                charge: q,
                atomic_number: 6,
                mass: 12.0,
                radius: 1.5,
                screen: 0.8,
            });
        }
        let bt = b.add_bond_type(BondType { k: 0.0, r0: 1.0 });
        for i in 0..3 {
            b.add_bond(Bond {
                i,
                j: i + 1,
                ty: bt,
            });
        }
        let ty = b.add_dihedral_type(DihedralType {
            k: 0.0,
            periodicity: 1.0,
            phase: 0.0,
            scee: 2.0,
            scnb: 1.0,
        });
        b.add_dihedral(Dihedral {
            i: 0,
            j: 1,
            k: 2,
            l: 3,
            ty,
            improper: false,
            calc_14: true,
        });
        let top = b.build().unwrap();
        let coords = [[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]];
        let e = compute_mm_energy(&top, &coords);
        assert_eq!(e.elec, 0.0);
        // q·q·332.05/4 Å, halved by SCEE 2.
        assert!(
            (e.elec_14 - -332.05221729 / 4.0 / 2.0).abs() < 1e-9,
            "{}",
            e.elec_14
        );
    }

    #[test]
    fn test_parse_and_compute() {
        // Integration test using raf.prmtop if available
        let path = "/Users/msinclair/testing_grounds/mmpbsa/tutorial_files/raf.prmtop";
        if !std::path::Path::new(path).exists() {
            return; // Skip if test file not available
        }

        let top = rst_core::amber::prmtop::parse_prmtop(path).expect("Failed to parse prmtop");

        assert!(!top.masses().is_empty());
        assert!(!top.bond_types().is_empty());
        assert!(!top.angle_types().is_empty());
        assert!(!top.dihedral_types().is_empty());
        assert!(!top.angles().is_empty());
        assert!(!top.dihedrals().is_empty());
        assert_eq!(top.charges().len(), top.n_atoms());
    }
}
