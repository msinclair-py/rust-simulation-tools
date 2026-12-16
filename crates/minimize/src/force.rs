//! Main force evaluation pipeline.
//!
//! Orchestrates the complete AMBER force field evaluation for energy
//! minimization: bonded terms (bonds, angles, dihedrals), non-bonded
//! van der Waals and direct-space electrostatics, PME reciprocal-space
//! electrostatics, 1-4 interactions, and positional restraints.
//!
//! The MM terms themselves come from [`rst_mm`]; this module layers PME and
//! the neighbour list on top for periodic systems. In vacuum the energy is
//! exactly [`MmModel::energy_forces`]: all pairs, no cutoff.
//!
//! The [`ForceContext`] struct holds all precomputed data (neighbor lists,
//! PME grids, the MM model) and provides a single
//! [`compute_forces`](ForceContext::compute_forces) entry point that zeros
//! the force array and accumulates all contributions.

use rst_core::topology::Topology;

use rst_mm::{
    bonded::bonded_energy,
    gb::{GbEvaluator, GbParams},
    nonbonded::pairs_14,
    MmEnergy, MmModel,
};

use crate::neighbor_list::NeighborList;
use crate::nonbonded::compute_direct_space_forces;
use crate::pme::PmeCalculator;
use crate::restraints::PositionalRestraints;

// ============================================================================
// Constants
// ============================================================================

/// Neighbor list skin distance in Angstroms (tightened for minimization).
const NEIGHBOR_LIST_SKIN: f64 = 1.0;

// ============================================================================
// Energy Components
// ============================================================================

/// Energy components from a single force evaluation.
///
/// All values are in kcal/mol.
#[derive(Debug, Clone, Default)]
pub struct EnergyComponents {
    /// Bond stretching energy.
    pub bond: f64,
    /// Angle bending energy.
    pub angle: f64,
    /// Dihedral (proper + improper) torsion energy.
    pub dihedral: f64,
    /// CMAP backbone correction energy.
    pub cmap: f64,
    /// Van der Waals (Lennard-Jones) energy from direct-space pairs.
    pub vdw: f64,
    /// Direct-space electrostatic energy.
    pub elec_direct: f64,
    /// Reciprocal-space electrostatic energy (PME, including self-energy and
    /// excluded-pair corrections).
    pub elec_recip: f64,
    /// 1-4 van der Waals energy.
    pub vdw_14: f64,
    /// 1-4 electrostatic energy.
    pub elec_14: f64,
    /// Generalized Born polar solvation energy (`EGB`), `0.0` when GB is disabled.
    pub gb: f64,
    /// Positional restraint energy.
    pub restraint: f64,
}

impl EnergyComponents {
    /// Total potential energy (sum of all components).
    pub fn total(&self) -> f64 {
        self.bond
            + self.angle
            + self.dihedral
            + self.cmap
            + self.vdw
            + self.elec_direct
            + self.elec_recip
            + self.vdw_14
            + self.elec_14
            + self.gb
            + self.restraint
    }
}

/// The MM terms; `elec` is the full (unsplit) Coulomb sum.
impl From<MmEnergy> for EnergyComponents {
    fn from(e: MmEnergy) -> Self {
        Self {
            bond: e.bond,
            angle: e.angle,
            dihedral: e.dihedral,
            cmap: e.cmap,
            vdw: e.vdw,
            elec_direct: e.elec,
            vdw_14: e.vdw_14,
            elec_14: e.elec_14,
            ..Self::default()
        }
    }
}

impl std::fmt::Display for EnergyComponents {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "BOND={:.4}  ANGLE={:.4}  DIHED={:.4}  CMAP={:.4}  VDW={:.4}  \
             EELEC={:.4}  PME={:.4}  1-4VDW={:.4}  1-4EEL={:.4}  \
             EGB={:.4}  RESTRAINT={:.4}  TOTAL={:.4}",
            self.bond,
            self.angle,
            self.dihedral,
            self.cmap,
            self.vdw,
            self.elec_direct,
            self.elec_recip,
            self.vdw_14,
            self.elec_14,
            self.gb,
            self.restraint,
            self.total()
        )
    }
}

// ============================================================================
// ForceContext
// ============================================================================

/// Complete force evaluation context holding precomputed data.
///
/// Encapsulates everything needed to evaluate the full AMBER force field
/// in a single call: the MM model, and for periodic systems the neighbor
/// list and PME calculator, plus optional positional restraints.
pub struct ForceContext {
    /// Exclusions, 1-4 scaling and Coulomb-scaled charges.
    pub mm: MmModel,
    /// Neighbour list and PME for periodic systems; `None` in vacuum.
    periodic: Option<Periodic>,
    /// Optional positional restraints.
    restraints: Option<PositionalRestraints>,
    /// Optional Generalized Born implicit-solvent evaluator (vacuum only).
    gb: Option<GbEvaluator>,
}

/// The long-range machinery of a periodic system.
struct Periodic {
    /// Orthorhombic periodic box dimensions in Angstroms.
    box_dims: [f64; 3],
    /// Cell-list neighbour list for the direct-space sum.
    neighbor_list: NeighborList,
    /// Reciprocal-space electrostatics.
    pme: PmeCalculator,
    /// Reusable per-thread force scratch buffers for parallel direct-space evaluation.
    direct_scratch: Vec<Vec<[f64; 3]>>,
}

/// Configuration for constructing a [`ForceContext`].
#[derive(Debug, Clone)]
pub struct ForceOptions {
    /// Orthorhombic periodic box dimensions in Angstroms (`None` = non-periodic).
    pub box_dims: Option<[f64; 3]>,
    /// Direct-space cutoff in Angstroms (periodic only; default `10.0`).
    pub cutoff: f64,
    /// Optional harmonic positional restraints.
    pub restraints: Option<PositionalRestraints>,
    /// Optional Generalized Born implicit-solvent parameters (non-periodic only).
    pub gb_params: Option<GbParams>,
}

impl Default for ForceOptions {
    fn default() -> Self {
        Self {
            box_dims: None,
            cutoff: 10.0,
            restraints: None,
            gb_params: None,
        }
    }
}

impl ForceContext {
    /// Create a new force evaluation context without positional restraints.
    ///
    /// # Arguments
    ///
    /// * `topology` - AMBER topology with force field parameters.
    /// * `positions` - Initial atomic positions in Angstroms.
    /// * `box_dims` - Orthorhombic box dimensions.  Pass `None` for vacuum
    ///   (no PBC, no PME, all-pairs Coulomb with no cutoff).
    /// * `cutoff` - Direct-space cutoff in Angstroms (periodic only).
    pub fn new(
        topology: &Topology,
        positions: &[[f64; 3]],
        box_dims: Option<[f64; 3]>,
        cutoff: f64,
    ) -> Self {
        Self::with_options(
            topology,
            positions,
            ForceOptions {
                box_dims,
                cutoff,
                ..ForceOptions::default()
            },
        )
    }

    /// Create a new force evaluation context with optional positional restraints.
    pub fn with_restraints(
        topology: &Topology,
        positions: &[[f64; 3]],
        box_dims: Option<[f64; 3]>,
        cutoff: f64,
        restraints: Option<PositionalRestraints>,
    ) -> Self {
        Self::with_options(
            topology,
            positions,
            ForceOptions {
                box_dims,
                cutoff,
                restraints,
                gb_params: None,
            },
        )
    }

    /// Create a new force evaluation context from [`ForceOptions`].
    ///
    /// # Panics
    ///
    /// Panics if both `options.box_dims` and `options.gb_params` are `Some`.
    pub fn with_options(
        topology: &Topology,
        positions: &[[f64; 3]],
        options: ForceOptions,
    ) -> Self {
        assert!(
            options.box_dims.is_none() || options.gb_params.is_none(),
            "ForceContext does not support combining a periodic box with Generalized Born implicit solvent"
        );
        let mm = MmModel::new(topology);
        let periodic = options.box_dims.map(|dims| {
            let mut neighbor_list = NeighborList::new(options.cutoff, NEIGHBOR_LIST_SKIN);
            neighbor_list.build(topology, positions, &dims);
            let pme =
                PmeCalculator::new(dims, options.cutoff, topology.n_atoms(), topology.charges());
            Periodic {
                box_dims: dims,
                neighbor_list,
                pme,
                direct_scratch: Vec::new(),
            }
        });
        let gb = options
            .gb_params
            .map(|params| GbEvaluator::new(topology, params));
        Self {
            mm,
            periodic,
            restraints: options.restraints,
            gb,
        }
    }

    /// Evaluate all forces and return energy components.
    ///
    /// The `forces` array is zeroed first, then every contribution is
    /// accumulated:
    ///
    /// * Vacuum: the full MM energy from [`MmModel::energy_forces`].
    /// * Periodic: bonded terms and 1-4 pairs from [`rst_mm`], then the
    ///   direct-space LJ + Ewald sum over the neighbour list (updated if
    ///   atoms moved past the skin) and PME reciprocal space, using the
    ///   periodic box dimensions owned by this context.
    /// * Positional restraints, if configured.
    pub fn compute_forces(
        &mut self,
        topology: &Topology,
        positions: &[[f64; 3]],
        forces: &mut [[f64; 3]],
    ) -> EnergyComponents {
        forces.fill([0.0; 3]);

        let mut components: EnergyComponents = match &mut self.periodic {
            None => {
                let mut c: EnergyComponents =
                    self.mm.energy_forces(topology, positions, forces).into();
                if let Some(ref gb) = self.gb {
                    c.gb = gb.energy_forces(positions, forces).total;
                }
                c
            }
            Some(Periodic {
                box_dims,
                neighbor_list,
                pme,
                direct_scratch,
            }) => {
                let dims = box_dims;
                let bonded = bonded_energy(topology, &self.mm, positions, Some(forces));
                let (vdw_14, elec_14) =
                    pairs_14(topology, &self.mm, positions, Some(dims), Some(forces));
                neighbor_list.update_if_needed(topology, positions, dims);
                let (vdw, elec_direct) = compute_direct_space_forces(
                    topology,
                    &self.mm,
                    positions,
                    forces,
                    neighbor_list,
                    dims,
                    pme.alpha(),
                    direct_scratch,
                );
                let elec_recip =
                    pme.compute_reciprocal_forces(positions, topology.charges(), dims, forces)
                        + pme.compute_excluded_correction(
                            positions,
                            topology.charges(),
                            dims,
                            topology.excluded_pairs(),
                            forces,
                        );
                EnergyComponents {
                    vdw,
                    elec_direct,
                    elec_recip,
                    vdw_14,
                    elec_14,
                    ..bonded.into()
                }
            }
        };

        if let Some(ref restraints) = self.restraints {
            components.restraint = restraints.compute_forces(positions, forces);
        }

        components
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rst_core::forcefield::CmapGrid;
    use rst_core::topology::{
        Atom, Bond, BondType, CmapTerm, Dihedral, DihedralType, LjTable, TopologyBuilder,
    };

    /// Charged chains in a periodic box: a 5-atom chain with a CMAP term, plus
    /// a 4-atom chain straddling the periodic boundary, each carrying a 1-4 pair.
    fn periodic_system() -> (Topology, Vec<[f64; 3]>, [f64; 3]) {
        let mut t = TopologyBuilder::new("periodic test");
        t.set_lj_table(LjTable::new(1, vec![0], vec![1.0e5], vec![1.0e2]));
        t.add_residue("RES");
        for (n, charge) in [0.4, -0.3, 0.2, -0.5, 0.1, 0.3, -0.2, 0.35, -0.15]
            .into_iter()
            .enumerate()
        {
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
        let bt = t.add_bond_type(BondType { k: 300.0, r0: 1.5 });
        let dt = t.add_dihedral_type(DihedralType {
            k: 1.4,
            periodicity: 3.0,
            phase: 0.3,
            scee: 1.2,
            scnb: 2.0,
        });
        for (off, len) in [(0, 5), (5, 4)] {
            for i in off..off + len - 1 {
                t.add_bond(Bond {
                    i,
                    j: i + 1,
                    ty: bt,
                });
            }
            t.add_dihedral(Dihedral {
                i: off,
                j: off + 1,
                k: off + 2,
                l: off + 3,
                ty: dt,
                improper: false,
                calc_14: true,
            });
        }
        let grid = t.add_cmap_grid(CmapGrid {
            title: "periodic cmap".into(),
            resolution: 4,
            values: vec![
                0.8, -1.2, 2.5, 0.3, //
                -0.4, 3.1, -1.7, 1.9, //
                2.2, 0.5, -0.9, -2.4, //
                -1.5, 1.4, 0.7, -0.6,
            ],
        });
        t.add_cmap(CmapTerm {
            atoms: [0, 1, 2, 3, 4],
            grid,
        });
        let coords = vec![
            [3.0, 10.0, 10.0],
            [4.4, 10.3, 9.9],
            [5.0, 11.6, 10.2],
            [6.5, 11.7, 10.9],
            [7.1, 13.0, 11.4],
            [23.1, 14.0, 12.0],
            [24.5, 14.2, 12.6],
            [0.6, 15.4, 12.3],
            [2.0, 15.6, 13.1],
        ];
        (t.build().unwrap(), coords, [25.0; 3])
    }

    #[test]
    fn periodic_forces_are_minus_gradient_of_total_energy() {
        let (top, coords, dims) = periodic_system();
        assert!(top.excluded_pairs().count() > 0);
        let box_dims = Some(dims);
        let mut ctx = ForceContext::new(&top, &coords, box_dims, 9.0);
        let mut forces = vec![[0.0; 3]; coords.len()];
        let e = ctx.compute_forces(&top, &coords, &mut forces);
        assert!(e.cmap != 0.0 && e.elec_recip != 0.0 && e.elec_14 != 0.0 && e.vdw != 0.0);

        let h = 1e-5;
        let mut scratch = vec![[0.0; 3]; coords.len()];
        for atom in 0..coords.len() {
            for dim in 0..3 {
                let mut energy = |shift: f64| {
                    let mut x = coords.clone();
                    x[atom][dim] += shift;
                    ctx.compute_forces(&top, &x, &mut scratch).total()
                };
                let numeric = -(energy(h) - energy(-h)) / (2.0 * h);
                // PME interpolation and erfc_approx make the forces
                // consistent with the energy only to ~1e-3 kcal/(mol·Å).
                assert!(
                    (numeric - forces[atom][dim]).abs() < 1e-2 * numeric.abs().max(1.0),
                    "atom {atom} dim {dim}: analytic {}, numeric {numeric}",
                    forces[atom][dim]
                );
            }
        }
    }

    #[test]
    fn bonded_pair_in_large_box_has_near_zero_electrostatics() {
        // Two oppositely charged bonded atoms (1-2 excluded) in a large box.
        // With the excluded-pair correction, direct + reciprocal electrostatics
        // cancels to within the tiny periodic-image dipole + PME grid residual.
        let mut t = TopologyBuilder::new("bonded dipole");
        t.set_lj_table(LjTable::new(1, vec![0], vec![0.0], vec![0.0]));
        t.add_residue("RES");
        for (name, charge) in [("A0", 1.0), ("A1", -1.0)] {
            t.add_atom(Atom {
                name: name.into(),
                amber_type: "CT".into(),
                lj_type: 0,
                charge,
                atomic_number: 6,
                mass: 12.0,
                radius: 1.7,
                screen: 0.72,
            });
        }
        let bt = t.add_bond_type(BondType { k: 0.0, r0: 1.5 });
        t.add_bond(Bond { i: 0, j: 1, ty: bt });
        let top = t.build().unwrap();

        let dims = [40.0; 3];
        let box_dims = Some(dims);
        let coords = vec![[20.0, 20.0, 20.0], [21.5, 20.0, 20.0]];
        let mut ctx = ForceContext::new(&top, &coords, box_dims, 9.0);
        let mut forces = vec![[0.0; 3]; 2];
        let e = ctx.compute_forces(&top, &coords, &mut forces);

        let total_elec = e.elec_direct + e.elec_recip;
        assert!(
            total_elec.abs() < 0.05,
            "excluded bonded pair should have ~0 electrostatics, got {total_elec} (direct={}, recip={})",
            e.elec_direct,
            e.elec_recip
        );
    }

    const TOL: f64 = 1e-8;

    #[test]
    fn energy_components_default_is_zero() {
        let e = EnergyComponents::default();
        assert!((e.total()).abs() < TOL);
    }

    #[test]
    fn energy_components_total() {
        let e = EnergyComponents {
            bond: 1.0,
            angle: 2.0,
            dihedral: 3.0,
            cmap: 10.0,
            vdw: 4.0,
            elec_direct: 5.0,
            elec_recip: 6.0,
            vdw_14: 7.0,
            elec_14: 8.0,
            gb: 11.0,
            restraint: 9.0,
        };
        assert!((e.total() - 66.0).abs() < TOL);
    }

    #[test]
    fn energy_components_display() {
        let e = EnergyComponents {
            bond: 1.0,
            ..EnergyComponents::default()
        };
        let s = format!("{}", e);
        assert!(s.contains("BOND="));
        assert!(s.contains("CMAP="));
        assert!(s.contains("EGB="));
        assert!(s.contains("TOTAL="));
    }

    #[test]
    fn energy_components_clone() {
        let e = EnergyComponents {
            bond: 42.0,
            ..EnergyComponents::default()
        };
        let e2 = e.clone();
        assert!((e2.bond - 42.0).abs() < TOL);
        assert!((e2.total() - 42.0).abs() < TOL);
    }
}
