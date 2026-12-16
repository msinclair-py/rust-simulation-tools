//! Immutable Hydrogen Mass Repartitioning (HMR) on [`Topology`], matching
//! ParmEd's `HMassRepartition`.

use super::Topology;

/// Default target hydrogen mass in amu for Hydrogen Mass Repartitioning
/// (3× standard hydrogen mass, matching ParmEd's `HMassRepartition`).
pub const DEFAULT_HMR_MASS: f64 = 3.024;

impl Topology {
    /// Return a new [`Topology`] with hydrogen masses repartitioned to
    /// `target_h_mass` (amu), transferring mass from each hydrogen's bonded
    /// heavy atom so total molecular mass is conserved.
    ///
    /// Water residues (recognized by [`crate::residues::is_water_residue`])
    /// are left untouched unless `repartition_water` is `true`.
    ///
    /// # Errors
    /// Returns `Err` if `target_h_mass` is not finite or not strictly positive,
    /// or if repartitioning would leave any heavy atom with a non-positive mass.
    pub fn repartition_hydrogen_masses(
        &self,
        target_h_mass: f64,
        repartition_water: bool,
    ) -> Result<Topology, String> {
        if !target_h_mass.is_finite() || target_h_mass <= 0.0 {
            return Err(format!(
                "target_h_mass must be finite and strictly positive, got {target_h_mass}"
            ));
        }

        let n = self.n_atoms();
        let mut heavy_partner: Vec<Option<usize>> = vec![None; n];
        for b in &self.bonds {
            let z_i = self.atomic_numbers[b.i];
            let z_j = self.atomic_numbers[b.j];
            if z_i == 1 && z_j > 1 && heavy_partner[b.i].is_none() {
                heavy_partner[b.i] = Some(b.j);
            } else if z_j == 1 && z_i > 1 && heavy_partner[b.j].is_none() {
                heavy_partner[b.j] = Some(b.i);
            }
        }

        let res_of = self.atom_residue_indices_slice();
        let mut masses = self.masses.clone();
        let mut touched_heavy = vec![false; n];

        for i in 0..n {
            if self.atomic_numbers[i] != 1 {
                continue;
            }
            if !repartition_water
                && crate::residues::is_water_residue(&self.residue_labels[res_of[i]])
            {
                continue;
            }
            let Some(heavy) = heavy_partner[i] else {
                continue;
            };
            let delta = target_h_mass - masses[i];
            masses[i] = target_h_mass;
            masses[heavy] -= delta;
            touched_heavy[heavy] = true;
        }

        for i in 0..n {
            if touched_heavy[i] && (!masses[i].is_finite() || masses[i] <= 0.0) {
                return Err(format!(
                    "hydrogen mass repartitioning to {target_h_mass} amu produced non-positive mass ({:.4} amu) on heavy atom {} ({} in residue {})",
                    masses[i],
                    i,
                    self.atom_names[i],
                    self.residue_labels[res_of[i]],
                ));
            }
        }

        let mut out = self.clone();
        out.masses = masses;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::{Atom, Bond, BondType, LjTable, TopologyBuilder};

    fn make_atom(name: &str, atomic_number: i32, mass: f64) -> Atom {
        Atom {
            name: name.into(),
            amber_type: "X".into(),
            lj_type: 0,
            charge: 0.0,
            atomic_number,
            mass,
            radius: 1.5,
            screen: 0.8,
        }
    }

    /// Methanol (CH3OH) + rigid water (WAT with O-H1, O-H2, H1-H2 SETTLE bond, plus EPW).
    fn methanol_and_water() -> Topology {
        let mut b = TopologyBuilder::new("hmr_test");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.9, 0.1)]));
        let bt = b.add_bond_type(BondType { k: 300.0, r0: 1.0 });

        b.add_residue("MOH");
        let c = b.add_atom(make_atom("C", 6, 12.01));
        let h1 = b.add_atom(make_atom("H1", 1, 1.008));
        let h2 = b.add_atom(make_atom("H2", 1, 1.008));
        let h3 = b.add_atom(make_atom("H3", 1, 1.008));
        let o = b.add_atom(make_atom("O", 8, 16.00));
        let ho = b.add_atom(make_atom("HO", 1, 1.008));
        for (i, j) in [(c, h1), (c, h2), (c, h3), (c, o), (o, ho)] {
            b.add_bond(Bond { i, j, ty: bt });
        }

        b.add_residue("WAT");
        let ow = b.add_atom(make_atom("O", 8, 16.00));
        let hw1 = b.add_atom(make_atom("H1", 1, 1.008));
        let hw2 = b.add_atom(make_atom("H2", 1, 1.008));
        let _epw = b.add_atom(make_atom("EPW", 0, 0.0));
        for (i, j) in [(ow, hw1), (ow, hw2), (hw1, hw2)] {
            b.add_bond(Bond { i, j, ty: bt });
        }

        b.build().unwrap()
    }

    #[test]
    fn hmr_transfers_mass_conserves_total_and_skips_water_by_default() {
        let orig = methanol_and_water();
        let orig_total: f64 = orig.masses().iter().sum();

        let hmr = orig
            .repartition_hydrogen_masses(DEFAULT_HMR_MASS, false)
            .expect("hmr succeeds");

        // Original topology is untouched.
        assert_eq!(orig.masses()[0], 12.01);
        assert_eq!(orig.masses()[1], 1.008);

        // Solute H masses set to 3.024, heavy atoms reduced accordingly.
        let delta = DEFAULT_HMR_MASS - 1.008;
        assert!((hmr.masses()[0] - (12.01 - 3.0 * delta)).abs() < 1e-12);
        assert!((hmr.masses()[1] - DEFAULT_HMR_MASS).abs() < 1e-12);
        assert!((hmr.masses()[2] - DEFAULT_HMR_MASS).abs() < 1e-12);
        assert!((hmr.masses()[3] - DEFAULT_HMR_MASS).abs() < 1e-12);
        assert!((hmr.masses()[4] - (16.00 - delta)).abs() < 1e-12);
        assert!((hmr.masses()[5] - DEFAULT_HMR_MASS).abs() < 1e-12);

        // Water is untouched when repartition_water == false.
        assert_eq!(hmr.masses()[6], 16.00);
        assert_eq!(hmr.masses()[7], 1.008);
        assert_eq!(hmr.masses()[8], 1.008);
        assert_eq!(hmr.masses()[9], 0.0);

        let hmr_total: f64 = hmr.masses().iter().sum();
        assert!((hmr_total - orig_total).abs() < 1e-12);
    }

    #[test]
    fn hmr_repartitions_rigid_water_when_enabled() {
        let orig = methanol_and_water();
        let orig_total: f64 = orig.masses().iter().sum();

        let hmr = orig
            .repartition_hydrogen_masses(DEFAULT_HMR_MASS, true)
            .expect("hmr with water succeeds");

        let delta = DEFAULT_HMR_MASS - 1.008;
        assert!((hmr.masses()[6] - (16.00 - 2.0 * delta)).abs() < 1e-12);
        assert!((hmr.masses()[7] - DEFAULT_HMR_MASS).abs() < 1e-12);
        assert!((hmr.masses()[8] - DEFAULT_HMR_MASS).abs() < 1e-12);
        assert_eq!(hmr.masses()[9], 0.0);

        let hmr_total: f64 = hmr.masses().iter().sum();
        assert!((hmr_total - orig_total).abs() < 1e-12);
    }

    #[test]
    fn hmr_rejects_invalid_target_mass_and_non_positive_heavy_mass() {
        let top = methanol_and_water();

        assert!(top.repartition_hydrogen_masses(f64::NAN, false).is_err());
        assert!(top
            .repartition_hydrogen_masses(f64::INFINITY, false)
            .is_err());
        assert!(top
            .repartition_hydrogen_masses(f64::NEG_INFINITY, false)
            .is_err());
        assert!(top.repartition_hydrogen_masses(0.0, false).is_err());
        assert!(top.repartition_hydrogen_masses(-1.0, false).is_err());

        // C (12.01) bonded to 3 H (1.008): target 5.5 -> 12.01 - 3*(5.5 - 1.008) = -1.466 <= 0
        let err = top
            .repartition_hydrogen_masses(5.5, false)
            .expect_err("negative heavy-atom mass must fail");
        assert!(
            err.contains("non-positive") || err.contains("negative"),
            "unexpected error message: {err}"
        );
    }
}
