use std::collections::{HashMap, HashSet};
use std::path::Path;

use rst_core::mmcif::{parse_mmcif_assembly, CifStructure};
use rst_core::pdb::{parse_pdb, PdbStructure};
use rst_core::residues::{
    is_ion_residue, is_nucleic_acid_residue, is_protein_residue, is_water_residue,
};

use crate::{ChainType, Structure};

pub fn parse_structure(path: &Path) -> Result<Structure, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let content =
        std::fs::read_to_string(path).map_err(|e| format!("Failed to read file: {}", e))?;

    match ext.as_str() {
        "pdb" | "ent" => {
            let pdb = parse_pdb(&content)?;
            Ok(from_pdb(&pdb))
        }
        "cif" | "mmcif" => {
            let cif = parse_mmcif_assembly(&content, None)?;
            Ok(from_cif(&cif))
        }
        _ => Err(format!("Unsupported file extension: {}", ext)),
    }
}

fn is_representative_atom(atom_name: &str) -> bool {
    atom_name == "CA" || atom_name == "C1'"
}

fn build_structure(atoms: impl Iterator<Item = ([f64; 3], String, String)>) -> Structure {
    let mut coords = Vec::new();
    let mut chains = Vec::new();
    let mut residue_names = Vec::new();

    for (position, chain_id, residue_name) in atoms {
        coords.push(position);
        chains.push(chain_id);
        residue_names.push(residue_name);
    }

    let chain_types = classify_chains(&chains, &residue_names);

    Structure {
        coords,
        chains,
        chain_types,
    }
}

fn from_pdb(pdb: &PdbStructure) -> Structure {
    build_structure(pdb.atoms.iter().filter_map(|atom| {
        let is_polymer = (!atom.is_hetatm
            || is_protein_residue(&atom.residue_name)
            || is_nucleic_acid_residue(&atom.residue_name))
            && !is_ion_residue(&atom.residue_name)
            && !is_water_residue(&atom.residue_name);
        if !is_polymer || !is_representative_atom(&atom.name) {
            return None;
        }
        Some((
            atom.position,
            atom.chain_id.to_string(),
            atom.residue_name.clone(),
        ))
    }))
}

fn from_cif(cif: &CifStructure) -> Structure {
    build_structure(cif.atoms.iter().filter_map(|atom| {
        let is_polymer = atom.label_seq_id.is_some()
            && !is_ion_residue(&atom.residue_name)
            && !is_water_residue(&atom.residue_name);
        if !is_polymer || !is_representative_atom(&atom.name) {
            return None;
        }
        let chain_id = if atom.chain_id.is_empty() {
            atom.auth_chain_id.clone()
        } else {
            atom.chain_id.clone()
        };
        Some((atom.position, chain_id, atom.residue_name.clone()))
    }))
}

fn classify_chains(chains: &[String], residue_names: &[String]) -> HashMap<String, ChainType> {
    let mut chain_types = HashMap::new();

    let unique_chains: Vec<&String> = {
        let mut seen = HashSet::new();
        chains.iter().filter(|c| seen.insert(*c)).collect()
    };

    for chain in unique_chains {
        let has_na = chains
            .iter()
            .zip(residue_names.iter())
            .filter(|(c, _)| *c == chain)
            .any(|(_, res)| is_nucleic_acid_residue(res));

        chain_types.insert(
            chain.clone(),
            if has_na {
                ChainType::NucleicAcid
            } else {
                ChainType::Protein
            },
        );
    }

    chain_types
}
