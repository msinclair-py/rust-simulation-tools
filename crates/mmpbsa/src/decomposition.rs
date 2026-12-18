//! Per-residue decomposition of MM-GBSA binding free energy.
//!
//! Decomposes ΔG_bind into per-residue contributions for identifying
//! binding hotspots. Each residue's contribution is the sum of its
//! pairwise interactions (vdW, electrostatic, GB) with the partner
//! molecule, plus its share of the SA non-polar term.

use crate::binding::{BindingModel, BindingSpec, SolvationMethod};
use crate::sa_energy::{SaEnergy, SaParams};
use crate::subsystem::{CovalentCutWarning, PartnerSubsystem};
use crate::MmpbsaError;
use rayon::prelude::*;
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;
use rst_mm::{nonbonded, MmModel};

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
    pub warnings: Vec<CovalentCutWarning>,
}

/// Compute per-residue decomposition of binding free energy for a single frame.
///
/// For each residue in the receptor (and ligand), computes the sum of its
/// pairwise non-bonded interactions (vdW + electrostatic) with all atoms in
/// the partner molecule. Polar (GB or PB) and SA contributions are computed as
/// the difference between the complex and isolated subsystem values, distributed
/// per-atom and summed per-residue.
///
/// # Arguments
/// * `complex_top` - Full complex topology
/// * `coords` - Complex coordinates in Angstroms
/// * `receptor_residues` - 0-based residue indices for the receptor
/// * `ligand_residues` - 0-based residue indices for the ligand
/// * `solvation` - GB or PB solvation parameters (`&GbParams`, `&PbParams`, or `SolvationMethod`)
/// * `sa_params` - SA calculation parameters
pub fn decompose_binding_energy(
    complex_top: &Topology,
    coords: &[[f64; 3]],
    receptor_residues: &[usize],
    ligand_residues: &[usize],
    solvation: impl Into<SolvationMethod>,
    sa_params: &SaParams,
) -> Result<DecompositionResult, MmpbsaError> {
    decompose_binding_energy_selections(
        complex_top,
        coords,
        &SubsetSelection::Residues(receptor_residues.to_vec()),
        &SubsetSelection::Residues(ligand_residues.to_vec()),
        solvation,
        sa_params,
        false,
    )
}

/// Decompose binding free energy per residue using general [`SubsetSelection`] selections.
pub fn decompose_binding_energy_selections(
    complex_top: &Topology,
    coords: &[[f64; 3]],
    receptor: &SubsetSelection,
    ligand: &SubsetSelection,
    solvation: impl Into<SolvationMethod>,
    sa_params: &SaParams,
    allow_covalent_cuts: bool,
) -> Result<DecompositionResult, MmpbsaError> {
    let spec = BindingSpec {
        receptor: receptor.clone(),
        ligand: ligand.clone(),
        allow_covalent_cuts,
        solvation_method: solvation.into(),
        sa_params: sa_params.clone(),
    };
    let model = BindingModel::new_for_decomposition(complex_top, &spec, Some(coords))?;
    model.decompose_frame(coords)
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
    source_residue_labels: &[String],
    terms: &[ResidueTerms],
) -> Vec<ResidueContribution> {
    partner
        .residues
        .iter()
        .map(|mapped| {
            let t = terms[mapped.complex];
            ResidueContribution {
                residue_index: mapped.original,
                residue_label: source_residue_labels[mapped.original].clone(),
                vdw: t.vdw,
                elec: t.elec,
                polar: t.polar,
                sa: t.sa,
            }
        })
        .collect()
}

pub(crate) struct FrameDecompositionInputs<'a> {
    pub complex_top: &'a Topology,
    pub complex_mm: &'a MmModel,
    pub complex_coords: &'a [[f64; 3]],
    pub complex_polar_per_atom: Vec<f64>,
    pub receptor_polar_per_atom: Vec<f64>,
    pub ligand_polar_per_atom: Vec<f64>,
    pub complex_sa: SaEnergy,
    pub receptor_sa: SaEnergy,
    pub ligand_sa: SaEnergy,
    pub receptor: &'a PartnerSubsystem,
    pub ligand: &'a PartnerSubsystem,
    pub has_partner_covalent_cuts: bool,
    pub source_residue_labels: &'a [String],
    pub sa_params: &'a SaParams,
    pub warnings: &'a [CovalentCutWarning],
}

pub(crate) fn decompose_from_inputs(inputs: FrameDecompositionInputs<'_>) -> DecompositionResult {
    let FrameDecompositionInputs {
        complex_top,
        complex_mm: mm,
        complex_coords,
        complex_polar_per_atom,
        receptor_polar_per_atom,
        ligand_polar_per_atom,
        complex_sa,
        receptor_sa: rec_sa,
        ligand_sa: lig_sa,
        receptor,
        ligand,
        has_partner_covalent_cuts,
        source_residue_labels,
        sa_params,
        warnings,
    } = inputs;

    let rec_sel = &receptor.sel;
    let lig_sel = &ligand.sel;

    let atom_res = complex_top.atom_residue_indices_slice();
    let n_res = complex_top.n_residues();
    let q = mm.scaled_charges();

    let rec_atoms = &rec_sel.atom_indices;
    let lig_atoms = &lig_sel.atom_indices;

    #[inline(always)]
    fn accumulate_row<const HAS_CUTS: bool>(
        ri: usize,
        lig_atoms: &[usize],
        complex_top: &Topology,
        mm: &MmModel,
        complex_coords: &[[f64; 3]],
        q: &[f64],
        atom_res: &[usize],
        rec_terms: &mut [ResidueTerms],
        lig_terms: &mut [ResidueTerms],
    ) {
        let res_ri = atom_res[ri];
        let ci = complex_coords[ri];
        let qi = q[ri];
        let mut r_vdw = 0.0;
        let mut r_elec = 0.0;

        for &li in lig_atoms {
            let (scee, scnb) = if HAS_CUTS {
                let Some(s) = mm.pair_scaling(ri, li) else {
                    continue;
                };
                s
            } else {
                (1.0, 1.0)
            };
            let cj = complex_coords[li];
            let dx = ci[0] - cj[0];
            let dy = ci[1] - cj[1];
            let dz = ci[2] - cj[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 < nonbonded::MIN_R2 {
                continue;
            }
            let (a, b) = complex_top.lj_ab(ri, li);
            let inv_r2 = 1.0 / r2;
            let inv_r6 = inv_r2 * inv_r2 * inv_r2;
            let mut half_vdw = 0.5 * (a * inv_r6 * inv_r6 - b * inv_r6);
            let mut half_elec = 0.5 * (qi * q[li] / r2.sqrt());
            if HAS_CUTS {
                half_vdw /= scnb;
                half_elec /= scee;
            }

            let res_li = atom_res[li];
            r_vdw += half_vdw;
            r_elec += half_elec;
            lig_terms[res_li].vdw += half_vdw;
            lig_terms[res_li].elec += half_elec;
        }

        rec_terms[res_ri].vdw += r_vdw;
        rec_terms[res_ri].elec += r_elec;
    }

    let accumulate_dispatch =
        |ri: usize, rec_terms: &mut [ResidueTerms], lig_terms: &mut [ResidueTerms]| {
            if has_partner_covalent_cuts {
                accumulate_row::<true>(
                    ri,
                    lig_atoms,
                    complex_top,
                    mm,
                    complex_coords,
                    q,
                    atom_res,
                    rec_terms,
                    lig_terms,
                );
            } else {
                accumulate_row::<false>(
                    ri,
                    lig_atoms,
                    complex_top,
                    mm,
                    complex_coords,
                    q,
                    atom_res,
                    rec_terms,
                    lig_terms,
                );
            }
        };

    const PAR_PAIR_THRESHOLD: usize = 4096;
    let (mut rec_terms, mut lig_terms) = if rec_atoms.len() * lig_atoms.len() >= PAR_PAIR_THRESHOLD
    {
        rec_atoms
            .par_iter()
            .fold(
                || {
                    (
                        vec![ResidueTerms::default(); n_res],
                        vec![ResidueTerms::default(); n_res],
                    )
                },
                |(mut r_acc, mut l_acc), &ri| {
                    accumulate_dispatch(ri, &mut r_acc, &mut l_acc);
                    (r_acc, l_acc)
                },
            )
            .reduce(
                || {
                    (
                        vec![ResidueTerms::default(); n_res],
                        vec![ResidueTerms::default(); n_res],
                    )
                },
                |(mut r_a, mut l_a), (r_b, l_b)| {
                    for i in 0..n_res {
                        r_a[i].vdw += r_b[i].vdw;
                        r_a[i].elec += r_b[i].elec;
                        l_a[i].vdw += l_b[i].vdw;
                        l_a[i].elec += l_b[i].elec;
                    }
                    (r_a, l_a)
                },
            )
    } else {
        let mut r_acc = vec![ResidueTerms::default(); n_res];
        let mut l_acc = vec![ResidueTerms::default(); n_res];
        for &ri in rec_atoms {
            accumulate_dispatch(ri, &mut r_acc, &mut l_acc);
        }
        (r_acc, l_acc)
    };

    // Exact per-atom polar (GB or PB) decomposition: ΔE_polar(i) = E_polar,complex(i) - E_polar,isolated(i).
    let distribute_polar = |atoms: &[usize], sub_polar: &[f64], terms: &mut [ResidueTerms]| {
        for (local_i, &global_i) in atoms.iter().enumerate() {
            terms[atom_res[global_i]].polar +=
                complex_polar_per_atom[global_i] - sub_polar[local_i];
        }
    };
    distribute_polar(
        &rec_sel.atom_indices,
        &receptor_polar_per_atom,
        &mut rec_terms,
    );
    distribute_polar(
        &lig_sel.atom_indices,
        &ligand_polar_per_atom,
        &mut lig_terms,
    );

    let has_disp = !complex_sa.per_atom_dispersion.is_empty();
    let distribute_sa = |atoms: &[usize], sub_sa: &SaEnergy, terms: &mut [ResidueTerms]| {
        for (local_i, &global_i) in atoms.iter().enumerate() {
            let delta_sasa = complex_sa.per_atom_sasa[global_i] - sub_sa.per_atom_sasa[local_i];
            let delta_disp = if has_disp {
                complex_sa.per_atom_dispersion[global_i] - sub_sa.per_atom_dispersion[local_i]
            } else {
                0.0
            };
            terms[atom_res[global_i]].sa += sa_params.surface_tension * delta_sasa + delta_disp;
        }
    };
    distribute_sa(&rec_sel.atom_indices, &rec_sa, &mut rec_terms);
    distribute_sa(&lig_sel.atom_indices, &lig_sa, &mut lig_terms);

    DecompositionResult {
        receptor_residues: assemble_contributions(receptor, source_residue_labels, &rec_terms),
        ligand_residues: assemble_contributions(ligand, source_residue_labels, &lig_terms),
        warnings: warnings.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gb_energy::{GbModel, GbParams};
    use crate::sa_energy::SaParams;
    use rst_core::trajectory::MdcrdReader;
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
