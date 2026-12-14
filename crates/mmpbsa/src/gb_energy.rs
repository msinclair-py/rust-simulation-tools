//! Generalized Born (GB) polar solvation energy calculation.
//!
//! Core GB types and kernels live in [`rst_mm::gb`] and are re-exported here
//! for backwards compatibility, alongside [`compute_gb_energy_subset`].

use crate::subsystem::extract_single_subsystem;
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;

pub use rst_mm::gb::{
    compute_born_radii, compute_gb_energy, compute_gb_per_atom_from_radii, debye_huckel_kappa,
    GbEnergy, GbModel, GbParams, DEFAULT_GB_OFFSET, GBNECK2_DEFAULT_OFFSET,
};

/// Compute GB solvation energy on `topology` or an optional subset `selection`,
/// returning `(energy, warnings)`.
pub fn compute_gb_energy_subset(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &GbParams,
    selection: Option<&SubsetSelection>,
) -> Result<(GbEnergy, Vec<crate::CovalentCutWarning>), crate::SubsystemError> {
    let sub = extract_single_subsystem(topology, coords, selection)?;
    Ok((
        compute_gb_energy(&sub.topology, &sub.coords, params),
        sub.warnings,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_kappa() {
        let kappa = crate::debye_huckel_kappa(0.15, 78.3, 300.0);
        // Reference: AMBER reports kappa=0.127315 for 0.15M salt, ε=78.3
        assert!(
            (kappa - 0.127315).abs() < 0.001,
            "kappa = {}, expected ~0.127315",
            kappa
        );
    }

    #[test]
    fn test_kappa_zero_salt() {
        assert_eq!(crate::debye_huckel_kappa(0.0, 78.3, 300.0), 0.0);
        assert_eq!(crate::debye_huckel_kappa(-1.0, 78.3, 300.0), 0.0);
    }

    #[test]
    fn test_single_ion_gb() {
        let top = crate::single_atom_topology("Na", 1.0, 1.5, 0.8, 23.0);
        let coords = [[0.0, 0.0, 0.0]];
        let params = GbParams {
            model: GbModel::ObcI,
            salt_concentration: 0.0,
            offset: 0.09,
            ..Default::default()
        };

        let result = compute_gb_energy(&top, &coords, &params);
        let rho = 1.5 - 0.09;
        assert!(
            (result.born_radii[0] - rho).abs() < 1e-10,
            "born radius = {}, expected {}",
            result.born_radii[0],
            rho
        );

        let expected = -0.5 * (1.0 - 1.0 / 78.3) * 18.2223 * 18.2223 / rho;
        assert!(
            (result.total - expected).abs() < 0.01,
            "GB energy = {}, expected {}",
            result.total,
            expected
        );
    }

    #[test]
    fn test_per_atom_gb_sums_to_total_with_and_without_salt() {
        use rst_core::topology::{Atom, LjTable, TopologyBuilder};

        let mut b = TopologyBuilder::new("two atoms");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(0.0, 0.0)]));
        b.add_residue("DIM");
        b.add_atom(Atom {
            name: "A".into(),
            amber_type: "A".into(),
            lj_type: 0,
            charge: 0.75,
            atomic_number: 7,
            mass: 14.0,
            radius: 1.55,
            screen: 0.79,
        });
        b.add_atom(Atom {
            name: "B".into(),
            amber_type: "B".into(),
            lj_type: 0,
            charge: -0.75,
            atomic_number: 8,
            mass: 16.0,
            radius: 1.50,
            screen: 0.85,
        });
        let top = b.build().unwrap();
        let coords = [[0.0, 0.0, 0.0], [2.8, 0.0, 0.0]];

        for salt in [0.0, 0.15] {
            let params = GbParams {
                salt_concentration: salt,
                ..Default::default()
            };
            let gb = compute_gb_energy(&top, &coords, &params);
            let per_atom = compute_gb_per_atom_from_radii(&top, &coords, &params, &gb.born_radii);
            let sum: f64 = per_atom.iter().sum();
            assert!(
                (sum - gb.total).abs() < 1e-10,
                "salt={salt}: per-atom sum {sum} != total {}",
                gb.total
            );
        }

        // Pair beyond rgbmax + sj should be skipped by rgbmax truncation, leaving isolated rho.
        let far_coords = [[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]];
        let params = GbParams {
            rgbmax: 25.0,
            offset: 0.09,
            ..Default::default()
        };
        let radii = compute_born_radii(&top, &far_coords, &params);
        assert!((radii[0] - (1.55 - 0.09)).abs() < 1e-12);
        assert!((radii[1] - (1.50 - 0.09)).abs() < 1e-12);
    }
}
