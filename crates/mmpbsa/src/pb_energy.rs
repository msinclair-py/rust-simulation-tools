//! Poisson-Boltzmann polar solvation energy calculation.
//!
//! Performs two finite-difference PB solves (solvated and vacuum/reference)
//! and returns the reaction field energy ΔG_PB = E_solv - E_ref.

use rayon;

use crate::pb_grid::{assign_dielectrics, assign_kappa, auto_grid, map_charges, PbGrid};
use crate::pb_solver::{
    compute_elec_energy, compute_elec_energy_per_atom, interpolated_boundary, solve_lpbe_multigrid,
    solve_lpbe_multigrid_uniform, BoundaryCondition, PbSolveResult,
};
use crate::subsystem::extract_single_subsystem;
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;

/// Parameters for PB solvation energy calculation.
#[derive(Debug, Clone)]
pub struct PbParams {
    /// Grid spacing in Angstroms. Default: 0.5.
    pub grid_spacing: f64,
    /// Buffer around molecule in Angstroms. Default: 10.0.
    pub grid_buffer: f64,
    /// Interior (solute) dielectric constant. Default: 1.0.
    pub solute_dielectric: f64,
    /// Exterior (solvent) dielectric constant. Default: 80.0.
    pub solvent_dielectric: f64,
    /// Salt concentration in mol/L. Default: 0.15.
    pub salt_concentration: f64,
    /// Temperature in Kelvin. Default: 300.0.
    pub temperature: f64,
    /// Probe radius for molecular surface in Angstroms. Default: 1.4.
    pub probe_radius: f64,
    /// Ion exclusion radius in Angstroms. Default: 2.0.
    pub ion_radius: f64,
    /// SOR convergence tolerance. Default: 1e-6.
    pub tolerance: f64,
    /// Maximum SOR iterations. Default: 10000.
    pub max_iterations: usize,
    /// Ratio of coarse grid extent to molecule extent for focusing. Default: 4.0.
    /// Set to 0.0 to disable focusing (not recommended for large molecules).
    pub fillratio: f64,
    /// Ratio of coarse grid spacing to fine grid spacing. Default: 8.
    pub fscale: usize,
}

impl Default for PbParams {
    fn default() -> Self {
        Self {
            grid_spacing: 0.5,
            grid_buffer: 10.0,
            solute_dielectric: 1.0,
            solvent_dielectric: 80.0,
            salt_concentration: 0.15,
            temperature: 300.0,
            probe_radius: 1.4,
            ion_radius: 2.0,
            tolerance: 1e-6,
            max_iterations: 10000,
            fillratio: 4.0,
            fscale: 8,
        }
    }
}

/// Result of a PB energy calculation.
#[derive(Debug, Clone)]
pub struct PbEnergy {
    /// Reaction field energy (ΔG_PB) in kcal/mol.
    pub total: f64,
}

/// Build a coarse grid for focusing.
///
/// The coarse grid covers `fillratio` × the molecule extent, with spacing
/// equal to `fscale` × the fine grid spacing.
fn build_coarse_grid(
    coords: &[[f64; 3]],
    fine_spacing: f64,
    fillratio: f64,
    fscale: usize,
) -> PbGrid {
    let mut min = [f64::MAX; 3];
    let mut max = [f64::MIN; 3];
    for c in coords {
        for d in 0..3 {
            if c[d] < min[d] {
                min[d] = c[d];
            }
            if c[d] > max[d] {
                max[d] = c[d];
            }
        }
    }

    let coarse_spacing = fine_spacing * fscale as f64;
    let mut dims = [0usize; 3];
    let mut origin = [0.0f64; 3];
    for d in 0..3 {
        let mol_extent = max[d] - min[d];
        let grid_extent = mol_extent * fillratio;
        let n = (grid_extent / coarse_spacing).ceil() as usize + 1;
        dims[d] = if n.is_multiple_of(2) { n + 1 } else { n };
        let actual_extent = (dims[d] - 1) as f64 * coarse_spacing;
        let center = 0.5 * (min[d] + max[d]);
        origin[d] = center - 0.5 * actual_extent;
    }

    PbGrid::descriptor(dims, [coarse_spacing; 3], origin)
}

/// Perform a single PB solve (solvated or reference) with optional focusing.
///
/// If `coarse_grid` is provided, first solves on the coarse grid, then
/// interpolates boundary conditions for the fine grid.
///
/// `fine_charge_map` is the pre-computed charge map for the fine grid,
/// shared between solvated and reference solves to avoid duplicate work.
fn pb_solve_with_focusing(
    fine_grid: &PbGrid,
    fine_charge_map: &[f64],
    coarse_grid: Option<&PbGrid>,
    coords: &[[f64; 3]],
    charges: &[f64],
    radii: &[f64],
    params: &PbParams,
    eps_in: f64,
    eps_out: f64,
    kappa: f64,
    use_ionic: bool,
) -> (PbSolveResult, f64) {
    let bc_kappa = if use_ionic { kappa } else { 0.0 };

    let is_uniform_zero_ionic = (eps_in - eps_out).abs() < f64::EPSILON && !use_ionic;

    let solve_on_grid =
        |grid: &PbGrid, charge_map: &[f64], bc: BoundaryCondition, tol: f64| -> PbSolveResult {
            if is_uniform_zero_ionic {
                return solve_lpbe_multigrid_uniform(
                    grid,
                    charge_map,
                    eps_in,
                    bc,
                    coords,
                    charges,
                    tol,
                    params.max_iterations,
                );
            }

            let diel =
                assign_dielectrics(grid, coords, radii, params.probe_radius, eps_in, eps_out);
            let kappa_map = if use_ionic {
                assign_kappa(
                    grid,
                    coords,
                    radii,
                    params.ion_radius,
                    kappa,
                    params.solvent_dielectric,
                )
            } else {
                vec![0.0; grid.len()]
            };

            solve_lpbe_multigrid(
                grid,
                charge_map,
                &diel,
                &kappa_map,
                bc,
                coords,
                charges,
                bc_kappa,
                eps_out,
                tol,
                params.max_iterations,
            )
        };

    let fine_bc = match coarse_grid {
        Some(cgrid) => {
            let coarse_charges = map_charges(cgrid, coords, charges);
            let coarse_result = solve_on_grid(
                cgrid,
                &coarse_charges,
                BoundaryCondition::DebyeHuckel,
                params.tolerance * 10.0,
            );

            // Validate coarse solve before using for focusing BCs.
            let coarse_ok = coarse_result.converged && {
                let max_pot = coarse_result
                    .potential
                    .iter()
                    .fold(0.0f64, |mx, &v| mx.max(v.abs()));
                max_pot.is_finite() && max_pot < 1e10
            };

            if coarse_ok {
                BoundaryCondition::Interpolated(interpolated_boundary(
                    fine_grid,
                    cgrid,
                    &coarse_result.potential,
                ))
            } else {
                log::warn!(
                    "Coarse focusing solve failed (converged={}, residual={:.2e}), falling back to non-focusing",
                    coarse_result.converged,
                    coarse_result.final_residual,
                );
                BoundaryCondition::DebyeHuckel
            }
        }
        None => BoundaryCondition::DebyeHuckel,
    };

    let result = solve_on_grid(fine_grid, fine_charge_map, fine_bc, params.tolerance);
    let energy = compute_elec_energy(fine_grid, &result.potential, coords, charges);
    (result, energy)
}

/// Solve paired solvated and reference PB equations and return the fine grid
/// along with both solve results and total energies.
fn solve_pb_pair(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &PbParams,
) -> (PbGrid, (PbSolveResult, f64), (PbSolveResult, f64)) {
    let charges = topology.charges();
    let radii = topology.radii();

    let kappa = crate::debye_huckel_kappa(
        params.salt_concentration,
        params.solvent_dielectric,
        params.temperature,
    );

    // Build fine grid (centered on molecule with buffer)
    let fine_grid = auto_grid(coords, params.grid_spacing, params.grid_buffer);

    // Build coarse grid for focusing (if enabled)
    let coarse_grid = if params.fillratio > 0.0 && params.fscale > 1 {
        let cg = build_coarse_grid(coords, params.grid_spacing, params.fillratio, params.fscale);
        log::info!(
            "PB focusing: coarse {}x{}x{} (spacing {:.1}), fine {}x{}x{} (spacing {:.1}) for {} atoms",
            cg.dims[0], cg.dims[1], cg.dims[2], cg.spacing[0],
            fine_grid.dims[0], fine_grid.dims[1], fine_grid.dims[2], fine_grid.spacing[0],
            coords.len()
        );
        Some(cg)
    } else {
        log::info!(
            "PB grid: {}x{}x{} ({} points) for {} atoms",
            fine_grid.dims[0],
            fine_grid.dims[1],
            fine_grid.dims[2],
            fine_grid.len(),
            coords.len()
        );
        None
    };

    // Compute fine-grid charge map once and share between both solves
    let fine_charge_map = map_charges(&fine_grid, coords, charges);

    // Grid-point threshold below which solvated and reference solves run
    // concurrently via rayon::join. On larger grids (>= 500,000 points), running
    // sequentially avoids nested-Rayon L3 cache thrashing and halves peak RAM.
    const CONCURRENT_SOLVE_GRID_LIMIT: usize = 500_000;

    let run_solv = || {
        pb_solve_with_focusing(
            &fine_grid,
            &fine_charge_map,
            coarse_grid.as_ref(),
            coords,
            charges,
            radii,
            params,
            params.solute_dielectric,
            params.solvent_dielectric,
            kappa,
            true, // use ionic strength
        )
    };
    let run_ref = || {
        pb_solve_with_focusing(
            &fine_grid,
            &fine_charge_map,
            coarse_grid.as_ref(),
            coords,
            charges,
            radii,
            params,
            params.solute_dielectric,
            params.solute_dielectric, // uniform ε_in for reference
            kappa,
            false, // no ionic strength
        )
    };

    let ((result_solv, e_solv), (result_ref, e_ref)) =
        if fine_grid.len() < CONCURRENT_SOLVE_GRID_LIMIT {
            rayon::join(run_solv, run_ref)
        } else {
            (run_solv(), run_ref())
        };

    if !result_solv.converged {
        log::warn!(
            "PB solvated solve did not converge after {} iterations (residual: {:.2e})",
            result_solv.iterations,
            result_solv.final_residual
        );
    }

    if !result_ref.converged {
        log::warn!(
            "PB reference solve did not converge after {} iterations (residual: {:.2e})",
            result_ref.iterations,
            result_ref.final_residual
        );
    }

    log::debug!(
        "PB energies: E_solv = {:.4} (iters={}, res={:.2e}), E_ref = {:.4} (iters={}, res={:.2e}), delta = {:.4}",
        e_solv,
        result_solv.iterations,
        result_solv.final_residual,
        e_ref,
        result_ref.iterations,
        result_ref.final_residual,
        e_solv - e_ref
    );

    (fine_grid, (result_solv, e_solv), (result_ref, e_ref))
}

/// Compute PB polar solvation energy for a molecular system.
///
/// Uses two-level focusing (when `fillratio > 0`):
/// 1. Coarse solve on a large grid with DH/Coulomb boundary conditions
/// 2. Fine solve with boundary conditions interpolated from the coarse solution
///
/// Performs paired solves (solvated + reference) and returns
/// ΔG_PB = E_solvated - E_reference (reaction field energy).
pub fn compute_pb_energy(topology: &Topology, coords: &[[f64; 3]], params: &PbParams) -> PbEnergy {
    let (_grid, (_result_solv, e_solv), (_result_ref, e_ref)) =
        solve_pb_pair(topology, coords, params);

    PbEnergy {
        total: e_solv - e_ref,
    }
}

/// Compute total and per-atom PB reaction-field energies in a single solve pair.
pub(crate) fn compute_pb_per_atom_and_total(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &PbParams,
) -> (f64, Vec<f64>) {
    let (fine_grid, (result_solv, e_solv), (result_ref, e_ref)) =
        solve_pb_pair(topology, coords, params);
    let charges = topology.charges();
    let e_solv_per_atom =
        compute_elec_energy_per_atom(&fine_grid, &result_solv.potential, coords, charges);
    let e_ref_per_atom =
        compute_elec_energy_per_atom(&fine_grid, &result_ref.potential, coords, charges);
    let per_atom = e_solv_per_atom
        .into_iter()
        .zip(e_ref_per_atom)
        .map(|(s, r)| s - r)
        .collect();
    (e_solv - e_ref, per_atom)
}

/// Compute per-atom PB reaction-field energy `0.5 * q_i * (phi_solv(r_i) - phi_ref(r_i))`
/// in kcal/mol. The sum over all atoms equals [`compute_pb_energy`]`(...).total`.
pub fn compute_pb_per_atom(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &PbParams,
) -> Vec<f64> {
    compute_pb_per_atom_and_total(topology, coords, params).1
}

/// Compute PB polar solvation energy on `topology` or an optional subset `selection`,
/// returning `(energy, warnings)`.
pub fn compute_pb_energy_subset(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &PbParams,
    selection: Option<&SubsetSelection>,
) -> Result<(PbEnergy, Vec<crate::CovalentCutWarning>), crate::SubsystemError> {
    let sub = extract_single_subsystem(topology, coords, selection)?;
    Ok((
        compute_pb_energy(&sub.topology, &sub.coords, params),
        sub.warnings,
    ))
}

/// Compute PB polar solvation energy, automatically stripping solvent if
/// `solute_residues` is provided.
///
/// If `solute_residues` is `None`, the full topology is used as-is (assumes
/// it is already stripped or you want all atoms included).
pub fn compute_pb_energy_solvated(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &PbParams,
    solute_residues: Option<&[usize]>,
) -> Result<PbEnergy, crate::SubsystemError> {
    let target = solute_residues.map(|r| SubsetSelection::Residues(r.to_vec()));
    Ok(compute_pb_energy_subset(topology, coords, params, target.as_ref())?.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn single_ion_topology(charge: f64, radius: f64) -> Topology {
        crate::single_atom_topology("Na", charge, radius, 0.8, 23.0)
    }

    #[test]
    fn test_born_ion_pb() {
        // Analytical Born energy: ΔG = -0.5 * (1/ε_in - 1/ε_out) * q²/R * 332.0522
        let q = 1.0; // elementary charge
        let r = 2.0; // Angstroms
        let eps_in = 1.0;
        let eps_out = 80.0;

        let analytical = -0.5 * (1.0 / eps_in - 1.0 / eps_out) * q * q / r
            * rst_core::units::COULOMB_KCAL_ANGSTROM;

        let top = single_ion_topology(q, r);
        let coords = vec![[0.0, 0.0, 0.0]];

        let params = PbParams {
            grid_spacing: 0.25,
            grid_buffer: 15.0,
            solute_dielectric: eps_in,
            solvent_dielectric: eps_out,
            salt_concentration: 0.0,
            probe_radius: 0.0, // No probe for Born ion test
            ion_radius: 0.0,
            tolerance: 1e-8,
            max_iterations: 20000,
            ..Default::default()
        };

        let result = compute_pb_energy(&top, &coords, &params);

        let error_pct = ((result.total - analytical) / analytical * 100.0).abs();
        println!(
            "Born ion test: PB = {:.4}, analytical = {:.4}, error = {:.2}%",
            result.total, analytical, error_pct
        );
        // Allow up to 15% error — the sharp dielectric boundary at the atomic
        // radius causes grid-discretization error that decreases with finer spacing.
        assert!(
            error_pct < 15.0,
            "PB Born ion energy error too large: {:.2}% (PB={:.4}, analytical={:.4})",
            error_pct,
            result.total,
            analytical,
        );
    }

    #[test]
    fn test_pb_convergence_across_spacings_and_salt_regimes() {
        let top = single_ion_topology(1.0, 2.0);
        let coords = vec![[0.0, 0.0, 0.0]];

        let cases = [
            (1.00, 10.0, 0.0, false),
            (1.00, 10.0, 0.15, false),
            (0.50, 10.0, 0.0, false),
            (0.50, 10.0, 0.15, false),
            (0.25, 10.0, 0.0, true),
            (0.25, 10.0, 0.15, true),
        ];

        let mut energies_zero = Vec::new();
        let mut energies_salt = Vec::new();
        for (spacing, buffer, salt, expect_large_grid) in cases {
            let params = PbParams {
                grid_spacing: spacing,
                grid_buffer: buffer,
                salt_concentration: salt,
                ..Default::default()
            };
            let (grid, (res_solv, e_solv), (res_ref, e_ref)) =
                solve_pb_pair(&top, &coords, &params);
            if expect_large_grid {
                assert!(
                    grid.len() >= 500_000,
                    "Expected large grid (>= 500k points) at spacing {spacing}, got {}",
                    grid.len()
                );
            } else {
                assert!(
                    grid.len() < 500_000,
                    "Expected small grid (< 500k points) at spacing {spacing}, got {}",
                    grid.len()
                );
            }
            assert!(
            res_solv.converged && res_solv.iterations <= 30,
            "Solvated solve failed or fell back to SOR at h={spacing}, salt={salt}: conv={}, iters={}, res={:.2e}",
            res_solv.converged,
            res_solv.iterations,
            res_solv.final_residual
        );
            assert!(
            res_ref.converged && res_ref.iterations <= 30,
            "Reference solve failed or fell back to SOR at h={spacing}, salt={salt}: conv={}, iters={}, res={:.2e}",
            res_ref.converged,
            res_ref.iterations,
            res_ref.final_residual
        );
            let dg = e_solv - e_ref;
            assert!(
                dg.is_finite() && dg < -50.0 && dg > -120.0,
                "Unexpected Born ion PB energy at h={spacing}, salt={salt}: {dg:.4}"
            );
            if salt > 0.0 {
                energies_salt.push((spacing, dg));
            } else {
                energies_zero.push((spacing, dg));
            }
        }

        // Verify cross-spacing consistency (0.50 A within 10% of 0.25 A, 1.00 A within 20% of 0.25 A)
        // and salt stabilization (dg_salt < dg_zero) at every spacing.
        for (label, list) in [
            ("zero-salt", &energies_zero),
            ("0.15M-salt", &energies_salt),
        ] {
            let e_100 = list[0].1;
            let e_050 = list[1].1;
            let e_025 = list[2].1;
            let rel_050 = ((e_050 - e_025) / e_025).abs();
            let rel_100 = ((e_100 - e_025) / e_025).abs();
            assert!(
                rel_050 < 0.10,
                "{label}: 0.50 A ({e_050:.4}) and 0.25 A ({e_025:.4}) differ by {:.1}%",
                rel_050 * 100.0
            );
            assert!(
                rel_100 < 0.20,
                "{label}: 1.00 A ({e_100:.4}) and 0.25 A ({e_025:.4}) differ by {:.1}%",
                rel_100 * 100.0
            );
        }

        for (&(h, dg_zero), &(_, dg_salt)) in energies_zero.iter().zip(energies_salt.iter()) {
            assert!(
            dg_salt < dg_zero,
            "At h={h}: expected nonzero salt ({dg_salt:.4}) to stabilize ion relative to zero salt ({dg_zero:.4})"
        );
        }
    }
}
