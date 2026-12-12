//! Programmatic `prepgen`-style custom/covalent [`ResidueTemplate`] preparation.
//!
//! Converts a parameterized capped molecule (e.g. ACE/NME-capped modified amino
//! acid or covalent warhead) into an in-memory [`ResidueTemplate`] by omitting
//! specified capping atoms, remapping internal bonds and head/tail attachment
//! points, and redistributing omitted-atom charge uniformly onto retained atoms
//! to enforce an exact target net charge.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rst_core::forcefield::residue_lib::{
    ResidueTemplate, TemplateAtom, TemplateBond, TemplateResidue,
};

use crate::AcMolecule;

/// Configuration for programmatic custom/covalent residue template preparation.
#[derive(Debug, Clone)]
pub struct PrepareResidueConfig {
    /// Residue template name (e.g. `"COV"`, `"MSE"`).
    pub residue_name: String,
    /// Optional head connection atom name (e.g. `Some("N")` for amino acids).
    pub head_atom: Option<String>,
    /// Optional tail connection atom name (e.g. `Some("C")` for amino acids).
    pub tail_atom: Option<String>,
    /// Atom names of capping groups to omit from the final residue template.
    pub omit_atoms: Vec<String>,
    /// Target net charge of the resulting residue template in elementary charge units (`e`).
    pub net_charge: f64,
}

/// Prepare an in-memory [`ResidueTemplate`] from a parameterized capped molecule.
///
/// Matches AmberTools `prepgen` semantics without legacy `.mc` text files:
/// 1. Validates `residue_name`, `omit_atoms`, `head_atom`, and `tail_atom`.
/// 2. Omits the listed cap atoms and remaps internal bonds and coordinates.
/// 3. Redistributes `(net_charge - sum_retained_charges) / n_retained` uniformly
///    onto every retained atom so the template sums to `net_charge` exactly.
/// 4. Sets `head_atom` and `tail_atom` indices for polymer chain assembly.
pub fn prepare_residue(
    molecule: &AcMolecule,
    config: &PrepareResidueConfig,
) -> Result<ResidueTemplate, String> {
    let res_name = config.residue_name.trim();
    if res_name.is_empty() {
        return Err("residue_name must not be empty".to_string());
    }
    if !config.net_charge.is_finite() {
        return Err(format!(
            "net_charge must be finite, got {}",
            config.net_charge
        ));
    }

    let atom_names: HashSet<&str> = molecule.atoms.iter().map(|a| a.name.as_str()).collect();
    let mut omit_set: HashSet<&str> = HashSet::with_capacity(config.omit_atoms.len());
    for omit in &config.omit_atoms {
        let name = omit.trim();
        if !atom_names.contains(name) {
            return Err(format!(
                "omit_atoms contains unknown atom '{name}' (not present in molecule '{}')",
                molecule.name
            ));
        }
        omit_set.insert(name);
    }

    if let Some(ref head) = config.head_atom {
        let h = head.trim();
        if !atom_names.contains(h) {
            return Err(format!(
                "head_atom '{h}' not found in molecule '{}'",
                molecule.name
            ));
        }
        if omit_set.contains(h) {
            return Err(format!("head_atom '{h}' cannot also be in omit_atoms"));
        }
    }

    if let Some(ref tail) = config.tail_atom {
        let t = tail.trim();
        if !atom_names.contains(t) {
            return Err(format!(
                "tail_atom '{t}' not found in molecule '{}'",
                molecule.name
            ));
        }
        if omit_set.contains(t) {
            return Err(format!("tail_atom '{t}' cannot also be in omit_atoms"));
        }
    }

    // Build old_index -> new_index map for retained atoms.
    let mut old_to_new: HashMap<usize, usize> = HashMap::new();
    let mut retained_indices: Vec<usize> = Vec::new();
    for (old_idx, atom) in molecule.atoms.iter().enumerate() {
        if !omit_set.contains(atom.name.as_str()) {
            let new_idx = retained_indices.len();
            old_to_new.insert(old_idx, new_idx);
            retained_indices.push(old_idx);
        }
    }

    if retained_indices.is_empty() {
        return Err("all atoms were omitted; residue template would be empty".to_string());
    }

    // Redistribute omitted charge uniformly onto retained atoms so net charge is exact.
    let retained_sum: f64 = retained_indices
        .iter()
        .map(|&idx| molecule.atoms[idx].charge)
        .sum();
    let delta = (config.net_charge - retained_sum) / retained_indices.len() as f64;

    let mut atoms = Vec::with_capacity(retained_indices.len());
    let mut positions = Vec::with_capacity(retained_indices.len());
    let mut head_idx: Option<usize> = None;
    let mut tail_idx: Option<usize> = None;

    for (new_idx, &old_idx) in retained_indices.iter().enumerate() {
        let src = &molecule.atoms[old_idx];
        if config.head_atom.as_deref().map(str::trim) == Some(src.name.as_str()) {
            head_idx = Some(new_idx);
        }
        if config.tail_atom.as_deref().map(str::trim) == Some(src.name.as_str()) {
            tail_idx = Some(new_idx);
        }
        if src.gaff2_type.trim().is_empty() {
            return Err(format!(
                "retained atom '{}' has no assigned atom type; parameterize the molecule first",
                src.name
            ));
        }
        atoms.push(TemplateAtom {
            name: src.name.clone(),
            atom_type: src.gaff2_type.clone(),
            charge: src.charge + delta,
            element_number: src.atomic_number as i32,
            residue_index: 1,
        });
        positions.push(src.position);
    }

    // Keep internal bonds whose endpoints are both retained.
    let mut bonds = Vec::new();
    for b in &molecule.bonds {
        if let (Some(&a1), Some(&a2)) = (old_to_new.get(&b.atom1), old_to_new.get(&b.atom2)) {
            bonds.push(TemplateBond {
                atom1: a1,
                atom2: a2,
            });
        }
    }

    let res_type = if head_idx.is_some() || tail_idx.is_some() {
        'p'
    } else {
        '?'
    };

    Ok(ResidueTemplate {
        name: res_name.to_string(),
        atoms,
        bonds,
        positions,
        head_atom: head_idx,
        tail_atom: tail_idx,
        residues: vec![TemplateResidue {
            name: res_name.to_string(),
            res_type,
            start_atom: 0,
            atom_count: retained_indices.len(),
        }],
        box_dimensions: None,
        box_angle: None,
    })
}

/// Read a parameterized `.mol2` file from disk and prepare an in-memory [`ResidueTemplate`].
pub fn prepare_residue_from_mol2_file(
    path: &Path,
    config: &PrepareResidueConfig,
) -> Result<ResidueTemplate, String> {
    let mol2 = rst_core::mol2::parse_mol2_file(path)?;
    let ac = AcMolecule::from_mol2(&mol2);
    prepare_residue(&ac, config)
}
