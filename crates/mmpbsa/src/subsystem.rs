//! Coordinate and sub-topology extraction for receptor/ligand subsystems.
//!
//! Explicit water and mobile counterion residues (per [`rst_core::residues`])
//! are stripped from `receptor_residues` and `ligand_residues` before
//! constructing the effective complex [`Topology`].

use std::collections::{BTreeSet, HashMap};

use rst_core::residues::{is_mobile_ion_residue, is_water_residue};
use rst_core::topology::{AtomSelection, Topology};

/// Extract coordinates for a subset of atoms.
pub fn extract_coords(coords: &[[f64; 3]], atom_indices: &[usize]) -> Vec<[f64; 3]> {
    atom_indices.iter().map(|&i| coords[i]).collect()
}

/// Extract coordinates into an existing buffer, avoiding allocation.
/// Buffer is resized if necessary but retains capacity between calls.
pub fn extract_coords_into(coords: &[[f64; 3]], atom_indices: &[usize], buf: &mut Vec<[f64; 3]>) {
    buf.clear();
    buf.extend(atom_indices.iter().map(|&i| coords[i]));
}

/// One solute residue's 0-based index in the original [`Topology`] paired with
/// its 0-based index in the extracted complex [`Topology`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct MappedResidue {
    pub original: usize,
    pub complex: usize,
}

/// Atom selection and residue-index mapping for one binding partner
/// (receptor or ligand) after stripping explicit water and mobile ions.
pub(crate) struct PartnerSubsystem {
    pub sel: AtomSelection,
    pub residues: Vec<MappedResidue>,
}

/// Extracted complex sub-topology and remapped receptor/ligand selections
/// after stripping explicit water and mobile ions.
pub(crate) struct ComplexSubsystem {
    pub topology: Topology,
    source_n_atoms: usize,
    /// `None` when the stripped complex covers all atoms in the input topology.
    pub complex_atom_indices: Option<Vec<usize>>,
    pub receptor: PartnerSubsystem,
    pub ligand: PartnerSubsystem,
}

impl ComplexSubsystem {
    /// Sub-topologies `(receptor_top, ligand_top)` relative to `self.topology`.
    pub fn partner_topologies(&self) -> Result<(Topology, Topology), String> {
        let receptor_top = self.topology.subset(&self.receptor.sel.atom_indices)?;
        let ligand_top = self.topology.subset(&self.ligand.sel.atom_indices)?;
        Ok((receptor_top, ligand_top))
    }

    /// Extract complex coordinates from `coords`.
    ///
    /// Accepts either full-topology coordinates (`coords.len() == source_n_atoms`)
    /// or pre-sliced complex coordinates (`coords.len() == self.topology.n_atoms()`,
    /// such as [`crate::binding::BindingResult::last_frame_coords`]).
    pub fn extract_frame_coords(&self, coords: &[[f64; 3]]) -> Result<Vec<[f64; 3]>, String> {
        if coords.len() == self.source_n_atoms {
            Ok(match &self.complex_atom_indices {
                Some(indices) => extract_coords(coords, indices),
                None => coords.to_vec(),
            })
        } else if coords.len() == self.topology.n_atoms() {
            Ok(coords.to_vec())
        } else {
            Err(format!(
                "coordinate count ({}) does not match topology atoms ({}) or stripped complex atoms ({})",
                coords.len(),
                self.source_n_atoms,
                self.topology.n_atoms(),
            ))
        }
    }
}

fn filter_solute_residues(
    topology: &Topology,
    residues: &[usize],
    role: &str,
) -> Result<Vec<usize>, String> {
    if residues.is_empty() {
        return Err(format!("{role} residue selection is empty"));
    }
    let n_res = topology.n_residues();
    let labels = topology.residue_labels();
    let mut kept = Vec::with_capacity(residues.len());
    for &r in residues {
        if r >= n_res {
            return Err(format!(
                "Residue index {r} out of range (0-{})",
                n_res.saturating_sub(1)
            ));
        }
        let label = &labels[r];
        if !is_water_residue(label) && !is_mobile_ion_residue(label) {
            kept.push(r);
        }
    }
    if kept.is_empty() {
        return Err(format!(
            "{role} has no solute residues remaining after stripping water and mobile ions"
        ));
    }
    Ok(kept)
}

fn build_partner(
    complex_top: &Topology,
    kept_residues: &[usize],
    orig_to_complex_res: Option<&HashMap<usize, usize>>,
) -> Result<PartnerSubsystem, String> {
    let residues: Vec<MappedResidue> = kept_residues
        .iter()
        .map(|&original| MappedResidue {
            original,
            complex: orig_to_complex_res.map_or(original, |m| m[&original]),
        })
        .collect();
    let complex_indices: Vec<usize> = residues.iter().map(|r| r.complex).collect();
    let sel = complex_top.build_selection(&complex_indices)?;
    Ok(PartnerSubsystem { sel, residues })
}

pub(crate) fn build_complex_subsystem(
    topology: &Topology,
    receptor_residues: &[usize],
    ligand_residues: &[usize],
) -> Result<ComplexSubsystem, String> {
    let source_n_atoms = topology.n_atoms();
    let kept_receptor = filter_solute_residues(topology, receptor_residues, "receptor")?;
    let kept_ligand = filter_solute_residues(topology, ligand_residues, "ligand")?;

    let complex_residues: Vec<usize> = {
        let mut set = BTreeSet::new();
        set.extend(kept_receptor.iter().copied());
        set.extend(kept_ligand.iter().copied());
        set.into_iter().collect()
    };

    let complex_sel = topology.build_selection(&complex_residues)?;

    if complex_sel.atom_indices.len() == source_n_atoms {
        let receptor = build_partner(topology, &kept_receptor, None)?;
        let ligand = build_partner(topology, &kept_ligand, None)?;
        return Ok(ComplexSubsystem {
            topology: topology.clone(),
            source_n_atoms,
            complex_atom_indices: None,
            receptor,
            ligand,
        });
    }

    log::info!(
        "Solvated topology detected ({} total atoms). Extracting complex sub-topology ({} atoms from {} solute residues).",
        source_n_atoms,
        complex_sel.atom_indices.len(),
        complex_residues.len(),
    );
    let complex_top = topology.subset(&complex_sel.atom_indices)?;

    let orig_to_complex_res: HashMap<usize, usize> = complex_residues
        .iter()
        .enumerate()
        .map(|(new, &orig)| (orig, new))
        .collect();

    let receptor = build_partner(&complex_top, &kept_receptor, Some(&orig_to_complex_res))?;
    let ligand = build_partner(&complex_top, &kept_ligand, Some(&orig_to_complex_res))?;

    Ok(ComplexSubsystem {
        topology: complex_top,
        source_n_atoms,
        complex_atom_indices: Some(complex_sel.atom_indices),
        receptor,
        ligand,
    })
}
