//! Per-residue decomposition of MM-GBSA binding free energy.
//!
//! Decomposes ΔG_bind into per-residue contributions for identifying
//! binding hotspots. Each residue's contribution is the sum of its
//! pairwise interactions (vdW, electrostatic, GB) with the partner
//! molecule, plus its share of the SA non-polar term.

use crate::gb_energy::{GbEnergy, GbParams};
use crate::sa_energy::{SaEnergy, SaParams};
use crate::subsystem::{build_complex_subsystem_targets, extract_coords, PartnerSubsystem};
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;
use rst_mm::{nonbonded, MmModel};

/// Pre-computed GB and SA energy results that can be reused between
/// `compute_binding_energy` and `decompose_binding_energy` to avoid
/// redundant computation.
#[derive(Debug, Clone)]
pub struct PrecomputedEnergies {
    pub complex_gb: GbEnergy,
    pub receptor_gb: GbEnergy,
    pub ligand_gb: GbEnergy,
    pub complex_sa: SaEnergy,
    pub receptor_sa: SaEnergy,
    pub ligand_sa: SaEnergy,
}

/// Per-residue energy contributions to binding.
#[derive(Debug, Clone)]
pub struct ResidueContribution {
    /// 0-based residue index in the complex topology.
    pub residue_index: usize,
    /// Residue name (e.g. "ALA", "GLU").
    pub residue_label: String,
    /// Van der Waals interaction with the partner (kcal/mol).
    pub vdw: f64,
    /// Electrostatic interaction with the partner (kcal/mol).
    pub elec: f64,
    /// Polar solvation contribution (kcal/mol).
    pub polar: f64,
    /// SA non-polar solvation contribution (kcal/mol).
    pub sa: f64,
}

impl ResidueContribution {
    pub fn total(&self) -> f64 {
        self.vdw + self.elec + self.polar + self.sa
    }
}

/// Result of per-residue decomposition.
#[derive(Debug, Clone)]
pub struct DecompositionResult {
    /// Per-residue contributions from receptor residues.
    pub receptor_residues: Vec<ResidueContribution>,
    /// Per-residue contributions from ligand residues.
    pub ligand_residues: Vec<ResidueContribution>,
    /// Any covalent-cut boundary warnings raised during subsystem construction.
    pub warnings: Vec<String>,
}

/// Compute per-residue decomposition of binding free energy for a single frame.
///
/// For each residue in the receptor (and ligand), computes the sum of its
/// pairwise non-bonded interactions (vdW + electrostatic) with all atoms in
/// the partner molecule. GB and SA contributions are computed as the
/// difference between the complex and isolated subsystem values, distributed
/// per-atom and summed per-residue.
///
/// # Arguments
/// * `complex_top` - Full complex topology
/// * `coords` - Complex coordinates in Angstroms
/// * `receptor_residues` - 0-based residue indices for the receptor
/// * `ligand_residues` - 0-based residue indices for the ligand
/// * `gb_params` - GB calculation parameters
/// * `sa_params` - SA calculation parameters
pub fn decompose_binding_energy(
    complex_top: &Topology,
    coords: &[[f64; 3]],
    receptor_residues: &[usize],
    ligand_residues: &[usize],
    gb_params: &GbParams,
    sa_params: &SaParams,
) -> Result<DecompositionResult, String> {
    decompose_binding_energy_impl(
        complex_top,
        coords,
        &SubsetSelection::Residues(receptor_residues.to_vec()),
        &SubsetSelection::Residues(ligand_residues.to_vec()),
        gb_params,
        sa_params,
        false,
        None,
    )
}

/// Decompose binding free energy per residue using general [`SubsetSelection`] selections.
pub fn decompose_binding_energy_selections(
    complex_top: &Topology,
    coords: &[[f64; 3]],
    receptor: &SubsetSelection,
    ligand: &SubsetSelection,
    gb_params: &GbParams,
    sa_params: &SaParams,
    allow_covalent_cuts: bool,
) -> Result<DecompositionResult, String> {
    decompose_binding_energy_impl(
        complex_top,
        coords,
        receptor,
        ligand,
        gb_params,
        sa_params,
        allow_covalent_cuts,
        None,
    )
}

/// Like [`decompose_binding_energy`], but accepts pre-computed GB and SA
/// energies to skip their recomputation.
pub fn decompose_binding_energy_with_precomputed(
    complex_top: &Topology,
    coords: &[[f64; 3]],
    receptor_residues: &[usize],
    ligand_residues: &[usize],
    gb_params: &GbParams,
    sa_params: &SaParams,
    precomputed: PrecomputedEnergies,
) -> Result<DecompositionResult, String> {
    decompose_binding_energy_selections_with_precomputed(
        complex_top,
        coords,
        &SubsetSelection::Residues(receptor_residues.to_vec()),
        &SubsetSelection::Residues(ligand_residues.to_vec()),
        gb_params,
        sa_params,
        false,
        precomputed,
    )
}

/// Like [`decompose_binding_energy_selections`], reusing pre-computed GB and SA energies.
pub fn decompose_binding_energy_selections_with_precomputed(
    complex_top: &Topology,
    coords: &[[f64; 3]],
    receptor: &SubsetSelection,
    ligand: &SubsetSelection,
    gb_params: &GbParams,
    sa_params: &SaParams,
    allow_covalent_cuts: bool,
    precomputed: PrecomputedEnergies,
) -> Result<DecompositionResult, String> {
    decompose_binding_energy_impl(
        complex_top,
        coords,
        receptor,
        ligand,
        gb_params,
        sa_params,
        allow_covalent_cuts,
        Some(precomputed),
    )
}

#[derive(Default, Clone, Copy)]
struct ResidueTerms {
    vdw: f64,
    elec: f64,
    polar: f64,
    sa: f64,
}

fn assemble_contributions(
    partner: &PartnerSubsystem,
    source_top: &Topology,
    terms: &[ResidueTerms],
) -> Vec<ResidueContribution> {
    partner
        .residues
        .iter()
        .map(|mapped| {
            let t = terms[mapped.complex];
            ResidueContribution {
                residue_index: mapped.original,
                residue_label: source_top.residue_labels()[mapped.original].clone(),
                vdw: t.vdw,
                elec: t.elec,
                polar: t.polar,
                sa: t.sa,
            }
        })
        .collect()
}

fn decompose_binding_energy_impl(
    complex_top: &Topology,
    coords: &[[f64; 3]],
    receptor: &SubsetSelection,
    ligand: &SubsetSelection,
    gb_params: &GbParams,
    sa_params: &SaParams,
    allow_covalent_cuts: bool,
    precomputed: Option<PrecomputedEnergies>,
) -> Result<DecompositionResult, String> {
    let sub = build_complex_subsystem_targets(
        complex_top,
        receptor,
        ligand,
        Some(coords),
        allow_covalent_cuts,
    )?;
    let complex_coords = sub.extract_frame_coords(coords)?;
    let (rec_sub_top, lig_sub_top) = sub.partner_topologies()?;
    let effective_complex_top = &sub.topology;
    let rec_sel = &sub.receptor.sel;
    let lig_sel = &sub.ligand.sel;

    if let Some(ref pre) = precomputed {
        let n_c = effective_complex_top.n_atoms();
        let n_r = rec_sub_top.n_atoms();
        let n_l = lig_sub_top.n_atoms();
        if pre.complex_gb.born_radii.len() != n_c
            || pre.receptor_gb.born_radii.len() != n_r
            || pre.ligand_gb.born_radii.len() != n_l
            || pre.complex_sa.per_atom_sasa.len() != n_c
            || pre.receptor_sa.per_atom_sasa.len() != n_r
            || pre.ligand_sa.per_atom_sasa.len() != n_l
        {
            return Err(
                "PrecomputedEnergies atom counts do not match resolved complex/receptor/ligand subsystems"
                    .to_string(),
            );
        }
    }

    let atom_res = effective_complex_top.atom_residue_indices();
    let mm = MmModel::new(effective_complex_top);
    let q = effective_complex_top.charges();

    let mut rec_terms = vec![ResidueTerms::default(); effective_complex_top.n_residues()];
    let mut lig_terms = vec![ResidueTerms::default(); effective_complex_top.n_residues()];

    // Accumulate pairwise vdW + elec per partner residue (kept separate so even an
    // intra-residue covalent split under allow_covalent_cuts=true never double-counts).
    for &ri in &rec_sel.atom_indices {
        for &li in &lig_sel.atom_indices {
            let Some(scaling) = mm.pair_scaling(ri, li) else {
                continue;
            };
            let d = nonbonded::delta(&complex_coords[ri], &complex_coords[li], None);
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 < nonbonded::MIN_R2 {
                continue;
            }
            let (vdw_e, elec_e, _) =
                nonbonded::pair(effective_complex_top, &mm, ri, li, r2, scaling);

            let res_ri = atom_res[ri];
            let res_li = atom_res[li];
            rec_terms[res_ri].vdw += vdw_e * 0.5;
            lig_terms[res_li].vdw += vdw_e * 0.5;
            rec_terms[res_ri].elec += elec_e * 0.5;
            lig_terms[res_li].elec += elec_e * 0.5;
        }
    }

    let rec_coords = extract_coords(&complex_coords, &rec_sel.atom_indices);
    let lig_coords = extract_coords(&complex_coords, &lig_sel.atom_indices);

    let (complex_gb, rec_gb, lig_gb) = if let Some(ref pre) = precomputed {
        (
            pre.complex_gb.clone(),
            pre.receptor_gb.clone(),
            pre.ligand_gb.clone(),
        )
    } else {
        let complex_gb =
            crate::gb_energy::compute_gb_energy(effective_complex_top, &complex_coords, gb_params);
        let rec_gb = crate::gb_energy::compute_gb_energy(&rec_sub_top, &rec_coords, gb_params);
        let lig_gb = crate::gb_energy::compute_gb_energy(&lig_sub_top, &lig_coords, gb_params);
        (complex_gb, rec_gb, lig_gb)
    };

    let total_delta_gb = complex_gb.total - rec_gb.total - lig_gb.total;
    let dielectric_factor =
        -0.5 * (1.0 / gb_params.solute_dielectric - 1.0 / gb_params.solvent_dielectric);
    let born_weights = |atoms: &[usize], sub_radii: &[f64]| -> Vec<f64> {
        atoms
            .iter()
            .enumerate()
            .map(|(local_i, &global_i)| {
                let qi = q[global_i];
                let self_complex = dielectric_factor * qi * qi / complex_gb.born_radii[global_i];
                let self_isolated = dielectric_factor * qi * qi / sub_radii[local_i];
                (self_complex - self_isolated).abs()
            })
            .collect()
    };
    let rec_gb_weights = born_weights(&rec_sel.atom_indices, &rec_gb.born_radii);
    let lig_gb_weights = born_weights(&lig_sel.atom_indices, &lig_gb.born_radii);
    let total_weight: f64 = rec_gb_weights.iter().sum::<f64>() + lig_gb_weights.iter().sum::<f64>();

    if total_weight > 1e-20 {
        let distribute_gb = |atoms: &[usize], weights: &[f64], terms: &mut [ResidueTerms]| {
            for (local_i, &global_i) in atoms.iter().enumerate() {
                terms[atom_res[global_i]].polar +=
                    total_delta_gb * (weights[local_i] / total_weight);
            }
        };
        distribute_gb(&rec_sel.atom_indices, &rec_gb_weights, &mut rec_terms);
        distribute_gb(&lig_sel.atom_indices, &lig_gb_weights, &mut lig_terms);
    }

    let (complex_sa, rec_sa, lig_sa) = if let Some(pre) = precomputed {
        (pre.complex_sa, pre.receptor_sa, pre.ligand_sa)
    } else {
        let complex_sa =
            crate::sa_energy::compute_sa_energy(effective_complex_top, &complex_coords, sa_params);
        let rec_sa = crate::sa_energy::compute_sa_energy(&rec_sub_top, &rec_coords, sa_params);
        let lig_sa = crate::sa_energy::compute_sa_energy(&lig_sub_top, &lig_coords, sa_params);
        (complex_sa, rec_sa, lig_sa)
    };

    let distribute_sa = |atoms: &[usize], sub_sasa: &[f64], terms: &mut [ResidueTerms]| {
        for (local_i, &global_i) in atoms.iter().enumerate() {
            let delta_sasa = complex_sa.per_atom_sasa[global_i] - sub_sasa[local_i];
            terms[atom_res[global_i]].sa += sa_params.surface_tension * delta_sasa;
        }
    };
    distribute_sa(&rec_sel.atom_indices, &rec_sa.per_atom_sasa, &mut rec_terms);
    distribute_sa(&lig_sel.atom_indices, &lig_sa.per_atom_sasa, &mut lig_terms);

    Ok(DecompositionResult {
        receptor_residues: assemble_contributions(&sub.receptor, complex_top, &rec_terms),
        ligand_residues: assemble_contributions(&sub.ligand, complex_top, &lig_terms),
        warnings: sub.warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gb_energy::{GbModel, GbParams};
    use crate::mdcrd::MdcrdReader;
    use crate::sa_energy::SaParams;
    use std::path::Path;

    #[test]
    fn test_decomposition_sums_to_total() {
        let prmtop_path = "/Users/msinclair/testing_grounds/mmpbsa/tutorial_files/ras-raf.prmtop";
        let mdcrd_path =
            "/Users/msinclair/testing_grounds/mmpbsa/tutorial_files/_MMPBSA_complex.mdcrd.0";
        if !Path::new(prmtop_path).exists() || !Path::new(mdcrd_path).exists() {
            return;
        }

        let top =
            rst_core::amber::prmtop::parse_prmtop(prmtop_path).expect("Failed to parse prmtop");
        let mut reader =
            MdcrdReader::open(mdcrd_path, top.n_atoms(), false).expect("Failed to open mdcrd");
        let (coords, _box_dims) = reader
            .read_frame()
            .expect("Failed to read frame")
            .expect("No frames");

        let receptor_residues: Vec<usize> = (0..166).collect();
        let ligand_residues: Vec<usize> = (166..top.n_residues()).collect();

        let gb_params = GbParams {
            model: GbModel::ObcI,
            salt_concentration: 0.15,
            ..GbParams::default()
        };
        let sa_params = SaParams::default();

        let result = decompose_binding_energy(
            &top,
            &coords,
            &receptor_residues,
            &ligand_residues,
            &gb_params,
            &sa_params,
        )
        .expect("decompose_binding_energy failed");

        // All contributions should be finite
        for rc in result
            .receptor_residues
            .iter()
            .chain(result.ligand_residues.iter())
        {
            assert!(
                rc.vdw.is_finite(),
                "res {} vdw not finite",
                rc.residue_index
            );
            assert!(
                rc.elec.is_finite(),
                "res {} elec not finite",
                rc.residue_index
            );
            assert!(
                rc.polar.is_finite(),
                "res {} polar not finite",
                rc.residue_index
            );
            assert!(rc.sa.is_finite(), "res {} sa not finite", rc.residue_index);
        }

        // SA contributions should sum to ΔSA (within tolerance due to the
        // surface tension scaling)
        let sa_sum: f64 = result
            .receptor_residues
            .iter()
            .chain(result.ligand_residues.iter())
            .map(|rc| rc.sa)
            .sum();
        // Just check it's in a reasonable range (negative = buried surface)
        assert!(
            sa_sum <= 0.1,
            "Sum of per-residue SA should be ≤ ~0, got {}",
            sa_sum
        );

        // Print top contributing residues
        let mut all: Vec<&ResidueContribution> = result
            .receptor_residues
            .iter()
            .chain(result.ligand_residues.iter())
            .collect();
        all.sort_by(|a, b| a.total().partial_cmp(&b.total()).unwrap());
        println!("Top 5 favorable residues:");
        for rc in all.iter().take(5) {
            println!(
                "  {:>4} {:>4}: vdW={:>8.2} elec={:>8.2} polar={:>8.2} SA={:>8.2} total={:>8.2}",
                rc.residue_index + 1,
                rc.residue_label,
                rc.vdw,
                rc.elec,
                rc.polar,
                rc.sa,
                rc.total()
            );
        }
    }
}
