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

/// Slice frame coordinates to only the complex atoms.
/// If `complex_atom_indices` is `None`, returns the coordinates as-is.
pub fn slice_frame_to_complex(
    coords: &[[f64; 3]],
    complex_atom_indices: &Option<Vec<usize>>,
) -> Vec<[f64; 3]> {
    match complex_atom_indices {
        Some(indices) => extract_coords(coords, indices),
        None => coords.to_vec(),
    }
}

/// Extracted complex sub-topology and remapped receptor/ligand selections
/// after stripping explicit water and mobile ions.
pub(crate) struct ComplexSubsystem {
    pub topology: Topology,
    /// `None` when the stripped complex covers all atoms in the input topology.
    pub complex_atom_indices: Option<Vec<usize>>,
    pub receptor_sel: AtomSelection,
    pub ligand_sel: AtomSelection,
    /// Kept (non-water, non-mobile-ion) receptor residue indices in the original topology.
    pub kept_receptor_residues: Vec<usize>,
    /// Kept (non-water, non-mobile-ion) ligand residue indices in the original topology.
    pub kept_ligand_residues: Vec<usize>,
    /// Receptor residue indices numbered relative to `self.topology`.
    pub remapped_receptor_residues: Vec<usize>,
    /// Ligand residue indices numbered relative to `self.topology`.
    pub remapped_ligand_residues: Vec<usize>,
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

pub(crate) fn build_complex_subsystem(
    topology: &Topology,
    receptor_residues: &[usize],
    ligand_residues: &[usize],
) -> Result<ComplexSubsystem, String> {
    let kept_receptor_residues = filter_solute_residues(topology, receptor_residues, "receptor")?;
    let kept_ligand_residues = filter_solute_residues(topology, ligand_residues, "ligand")?;

    let complex_residues: Vec<usize> = {
        let mut set = BTreeSet::new();
        set.extend(kept_receptor_residues.iter().copied());
        set.extend(kept_ligand_residues.iter().copied());
        set.into_iter().collect()
    };

    let complex_sel = topology.build_selection(&complex_residues)?;

    if complex_sel.atom_indices.len() == topology.n_atoms() {
        let receptor_sel = topology.build_selection(&kept_receptor_residues)?;
        let ligand_sel = topology.build_selection(&kept_ligand_residues)?;
        let remapped_receptor_residues = kept_receptor_residues.clone();
        let remapped_ligand_residues = kept_ligand_residues.clone();
        return Ok(ComplexSubsystem {
            topology: topology.clone(),
            complex_atom_indices: None,
            receptor_sel,
            ligand_sel,
            kept_receptor_residues,
            kept_ligand_residues,
            remapped_receptor_residues,
            remapped_ligand_residues,
        });
    }

    log::info!(
        "Solvated topology detected ({} total atoms). Extracting complex sub-topology ({} atoms from {} solute residues).",
        topology.n_atoms(),
        complex_sel.atom_indices.len(),
        complex_residues.len(),
    );
    let complex_top = topology.subset(&complex_sel.atom_indices)?;

    let orig_to_complex_res: HashMap<usize, usize> = complex_residues
        .iter()
        .enumerate()
        .map(|(new, &orig)| (orig, new))
        .collect();

    let remapped_receptor_residues: Vec<usize> = kept_receptor_residues
        .iter()
        .map(|r| orig_to_complex_res[r])
        .collect();
    let remapped_ligand_residues: Vec<usize> = kept_ligand_residues
        .iter()
        .map(|r| orig_to_complex_res[r])
        .collect();

    let receptor_sel = complex_top.build_selection(&remapped_receptor_residues)?;
    let ligand_sel = complex_top.build_selection(&remapped_ligand_residues)?;

    Ok(ComplexSubsystem {
        topology: complex_top,
        complex_atom_indices: Some(complex_sel.atom_indices),
        receptor_sel,
        ligand_sel,
        kept_receptor_residues,
        kept_ligand_residues,
        remapped_receptor_residues,
        remapped_ligand_residues,
    })
}
