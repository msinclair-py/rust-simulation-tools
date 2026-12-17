//! Molecular classification, PAE token-policy inference, and alignment-frame validity.
//!
//! Matches `DunbrackLab/IPSAE2` (`readers.py`):
//! - Classifies chains into `prot`, `nuc`, `lig`, `ion`
//! - Infers token ordering against PAE dimension and predictor chain/atom metadata
//! - Computes 3-atom alignment frame validity (predictor mask or geometry fallback)

use std::collections::{HashMap, HashSet};

use super::pae_reader::PaeMetadata;
use super::structure_reader::AtomRecord;
use super::MolType;

const PROT: &[&str] = &[
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
    "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "SEC", "PYL",
];

const NUC: &[&str] = &["A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DI", "DU"];

pub(crate) const IONS: &[&str] = &[
    "LI", "NA", "K", "RB", "CS", "MG", "CA", "SR", "BA", "MN", "FE", "FE2", "FE3", "CO", "NI",
    "CU", "CU1", "CU2", "ZN", "CD", "AL", "GA", "HG", "PB", "F", "CL", "BR", "IOD", "I",
];

/// Canonical residue identity preserving chain, residue number (with insertion code), and name.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ResidueKey {
    pub chain: String,
    pub resnum: String,
    pub resname: String,
}

/// Typed scored-unit identity: polymer residues are grouped by residue even when
/// atom-tokenized (modified residues); ligands and ions are identified per token.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum UnitKey {
    PolymerResidue {
        chain: String,
        resnum: String,
        resname: String,
    },
    AtomToken {
        chain: String,
        token_id: usize,
    },
}

impl Default for UnitKey {
    fn default() -> Self {
        UnitKey::AtomToken {
            chain: String::new(),
            token_id: 0,
        }
    }
}

impl UnitKey {
    /// Construct the canonical `UnitKey` for a token.
    pub fn for_token(
        chain: &str,
        resnum: &str,
        resname: &str,
        mol_type: MolType,
        token_id: usize,
    ) -> Self {
        match mol_type {
            MolType::Protein | MolType::NucleicAcid => UnitKey::PolymerResidue {
                chain: chain.to_string(),
                resnum: resnum.to_string(),
                resname: resname.to_string(),
            },
            MolType::Ligand | MolType::Ion => UnitKey::AtomToken {
                chain: chain.to_string(),
                token_id,
            },
        }
    }
}

/// A single PAE token inferred from the coordinate model.
#[derive(Debug, Clone)]
pub struct TokenRecord {
    pub token_id: usize, // 1-based, matching DunbrackLab/IPSAE2
    pub chain: String,
    pub resnum: String,
    pub resname: String,
    pub mol_type: MolType,
    pub is_atom_token: bool,
    pub atom_name: String,
    pub coords: [f64; 3],
    pub b_factor: f64,
    pub frame_valid: bool,
    pub unit_key: UnitKey,
}

/// Classify each chain into `Protein`, `NucleicAcid`, `Ligand`, or `Ion`.
pub fn classify_atoms(atoms: &mut [AtomRecord]) -> Result<(), String> {
    struct ResSummary {
        resname: String,
        atom_count: usize,
        first_atom_idx: usize,
    }
    struct ChainSummary {
        atom_count: usize,
        first_atom_idx: usize,
        residues: Vec<ResSummary>,
    }

    let mut chain_order: Vec<String> = Vec::new();
    let mut chain_summaries: HashMap<String, ChainSummary> = HashMap::new();
    let mut res_to_pos: HashMap<(&str, &str, &str), (usize, usize)> = HashMap::new();

    // First pass: collect chain & residue stats without O(N_atoms) rescans.
    let mut chain_idx_map: HashMap<&str, usize> = HashMap::new();
    let mut summaries: Vec<ChainSummary> = Vec::new();
    for (idx, atom) in atoms.iter().enumerate() {
        let c_idx = *chain_idx_map.entry(atom.chain.as_str()).or_insert_with(|| {
            let next = chain_order.len();
            chain_order.push(atom.chain.clone());
            summaries.push(ChainSummary {
                atom_count: 0,
                first_atom_idx: idx,
                residues: Vec::new(),
            });
            next
        });
        summaries[c_idx].atom_count += 1;

        let rkey = (
            atom.chain.as_str(),
            atom.resnum.as_str(),
            atom.resname.as_str(),
        );
        if let Some(&(ci, ri)) = res_to_pos.get(&rkey) {
            summaries[ci].residues[ri].atom_count += 1;
        } else {
            let ri = summaries[c_idx].residues.len();
            summaries[c_idx].residues.push(ResSummary {
                resname: atom.resname.clone(),
                atom_count: 1,
                first_atom_idx: idx,
            });
            res_to_pos.insert(rkey, (c_idx, ri));
        }
    }
    drop(res_to_pos);
    drop(chain_idx_map);

    for (chain, summary) in chain_order.iter().zip(summaries) {
        chain_summaries.insert(chain.clone(), summary);
    }

    let mut chain_types: HashMap<String, MolType> = HashMap::with_capacity(chain_order.len());
    for chain in &chain_order {
        let summary = &chain_summaries[chain];
        let has_p = summary
            .residues
            .iter()
            .any(|r| PROT.contains(&r.resname.as_str()));
        let has_n = summary
            .residues
            .iter()
            .any(|r| NUC.contains(&r.resname.as_str()));
        let ctype = if has_p && !has_n {
            MolType::Protein
        } else if has_n && !has_p {
            MolType::NucleicAcid
        } else if has_p && has_n {
            return Err(format!(
                "Chain {} mixes protein and nucleic acid residues",
                chain
            ));
        } else {
            if summary.residues.len() > 1 {
                return Err(format!(
                    "Chain {} has multiple nonpolymer residues. Split the molecules into unique chain IDs (one per ligand/ion).",
                    chain
                ));
            }
            let first = &atoms[summary.first_atom_idx];
            let elem = first.element.trim().to_ascii_uppercase();
            let res_upper = summary.residues[0].resname.to_ascii_uppercase();
            if summary.atom_count == 1
                && (IONS.contains(&res_upper.as_str()) || IONS.contains(&elem.as_str()))
            {
                MolType::Ion
            } else {
                MolType::Ligand
            }
        };
        chain_types.insert(chain.clone(), ctype);
    }

    // Reject ions sharing a protein chain (O(N_residues), no O(N_atoms) rescan).
    for chain in &chain_order {
        if chain_types[chain] == MolType::Protein {
            for res in &chain_summaries[chain].residues {
                if !PROT.contains(&res.resname.as_str()) && res.atom_count == 1 {
                    let a = &atoms[res.first_atom_idx];
                    if a.record == "HETATM"
                        && IONS.contains(&a.element.trim().to_ascii_uppercase().as_str())
                    {
                        return Err(format!(
                            "Ion {} shares protein chain {}; use unique per-molecule chain IDs",
                            res.resname, chain
                        ));
                    }
                }
            }
        }
    }

    for atom in atoms.iter_mut() {
        atom.mol_type = chain_types[&atom.chain];
    }

    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ModMode {
    Atom,
    Residue,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LigMode {
    Atom,
    Residue,
    None,
}

/// Infer PAE tokens from heavy atoms, matching `pae_len` and optional predictor metadata.
pub fn infer_tokens(
    atoms: &mut [AtomRecord],
    pae_len: usize,
    metadata: &PaeMetadata,
) -> Result<Vec<TokenRecord>, String> {
    let mut residue_order: Vec<ResidueKey> = Vec::new();
    let mut residue_atoms: HashMap<ResidueKey, Vec<usize>> = HashMap::new();
    for (idx, atom) in atoms.iter().enumerate() {
        let key = ResidueKey {
            chain: atom.chain.clone(),
            resnum: atom.resnum.clone(),
            resname: atom.resname.clone(),
        };
        if !residue_atoms.contains_key(&key) {
            residue_order.push(key.clone());
            residue_atoms.insert(key.clone(), Vec::new());
        }
        residue_atoms.get_mut(&key).unwrap().push(idx);
    }

    let mut n_canonical = 0usize;
    let mut mod_count = 0usize;
    let mut mod_atoms = 0usize;
    let mut lig_count = 0usize;
    let mut lig_atoms = 0usize;

    for key in &residue_order {
        let idxs = &residue_atoms[key];
        let first = &atoms[idxs[0]];
        match first.mol_type {
            MolType::Protein | MolType::NucleicAcid => {
                let is_canonical = match first.mol_type {
                    MolType::Protein => PROT.contains(&first.resname.as_str()),
                    MolType::NucleicAcid => NUC.contains(&first.resname.as_str()),
                    _ => false,
                };
                if is_canonical {
                    n_canonical += 1;
                } else {
                    mod_count += 1;
                    mod_atoms += idxs.len();
                }
            }
            MolType::Ligand | MolType::Ion => {
                lig_count += 1;
                lig_atoms += idxs.len();
            }
        }
    }

    let chain_meta: Option<(&[String], bool)> = if let Some(ref c) = metadata.token_chain_ids {
        if c.len() == pae_len {
            Some((c.as_slice(), true))
        } else {
            None
        }
    } else if let Some(ref c) = metadata.token_asym_id {
        if c.len() == pae_len {
            Some((c.as_slice(), false))
        } else {
            None
        }
    } else {
        None
    };

    let mut built: HashMap<(ModMode, LigMode), (Vec<TokenRecord>, Vec<usize>)> = HashMap::new();
    let mut matches: Vec<(Vec<TokenRecord>, Vec<usize>)> = Vec::new();
    let mut descriptions: Vec<String> = Vec::new();

    for m in [ModMode::Atom, ModMode::Residue] {
        for l in [LigMode::Atom, LigMode::Residue] {
            let estimated = n_canonical
                + if m == ModMode::Atom {
                    mod_atoms
                } else {
                    mod_count
                }
                + if l == LigMode::Atom {
                    lig_atoms
                } else {
                    lig_count
                };
            descriptions.push(format!(
                "modified={:?},ligand={:?}: {} tokens",
                m, l, estimated
            ));
            if estimated != pae_len {
                continue;
            }
            let eff_m = if mod_count > 0 { m } else { ModMode::None };
            let eff_l = if lig_count > 0 { l } else { LigMode::None };
            let (tokens, atom_to_tok) = built.entry((eff_m, eff_l)).or_insert_with(|| {
                build_token_candidates(atoms, &residue_order, &residue_atoms, m, l)
            });

            if let Some((meta_chains, is_names)) = chain_meta {
                let chain_seq: Vec<&str> = tokens.iter().map(|t| t.chain.as_str()).collect();
                if is_names {
                    let meta_refs: Vec<&str> = meta_chains.iter().map(|s| s.as_str()).collect();
                    if chain_seq != meta_refs {
                        continue;
                    }
                } else {
                    let seen = unique_preserving_order(meta_chains.iter().map(|s| s.as_str()));
                    let chains = unique_preserving_order(chain_seq.iter().copied());
                    if seen.len() != chains.len() {
                        continue;
                    }
                    let map: HashMap<&str, &str> = seen.into_iter().zip(chains).collect();
                    let mapped: Vec<Option<&str>> = meta_chains
                        .iter()
                        .map(|c| map.get(c.as_str()).copied())
                        .collect();
                    let expected: Vec<Option<&str>> = chain_seq.iter().map(|&c| Some(c)).collect();
                    if mapped != expected {
                        continue;
                    }
                }
            }
            matches.push((tokens.clone(), atom_to_tok.clone()));
        }
    }

    if matches.is_empty() {
        return Err(format!(
            "No token mapping matches PAE dimensions ({}) / chain metadata: {}",
            pae_len,
            descriptions.join("; ")
        ));
    }

    if matches.len() > 1 {
        let mut distinct_sigs: HashSet<Vec<(&str, &str, &str, &str)>> = HashSet::new();
        for (t, _) in &matches {
            let sig: Vec<(&str, &str, &str, &str)> = t
                .iter()
                .map(|tok| {
                    (
                        tok.chain.as_str(),
                        tok.resnum.as_str(),
                        tok.resname.as_str(),
                        tok.atom_name.as_str(),
                    )
                })
                .collect();
            distinct_sigs.insert(sig);
        }
        if distinct_sigs.len() != 1 {
            return Err(format!(
                "Ambiguous token order: {} count-compatible mappings. Provide source token metadata or a supported predictor format.",
                distinct_sigs.len()
            ));
        }
    }

    let (mut tokens, atom_to_tok) = matches.into_iter().next().unwrap();

    for (atom_idx, &tok_id) in atom_to_tok.iter().enumerate() {
        atoms[atom_idx].token_id = tok_id;
        atoms[atom_idx].unit_key = tokens[tok_id - 1].unit_key.clone();
    }

    if let Some(ref src_map) = metadata.atom_to_token_idx {
        if src_map.len() == atoms.len() {
            let max_idx = src_map.iter().copied().max().unwrap_or(0);
            if max_idx < tokens.len() {
                let inferred: Vec<usize> = atoms.iter().map(|a| a.token_id - 1).collect();
                if *src_map != inferred {
                    return Err(
                        "Predictor atom_to_token_idx metadata disagrees with inferred PAE token ordering"
                            .to_string(),
                    );
                }
            }
        }
    }

    let valid_mask = compute_frame_validity(atoms, &tokens, &residue_atoms, metadata);
    for (tok, valid) in tokens.iter_mut().zip(valid_mask) {
        tok.frame_valid = valid;
    }

    Ok(tokens)
}

fn build_token_candidates(
    atoms: &[AtomRecord],
    residue_order: &[ResidueKey],
    residue_atoms: &HashMap<ResidueKey, Vec<usize>>,
    mod_mode: ModMode,
    lig_mode: LigMode,
) -> (Vec<TokenRecord>, Vec<usize>) {
    let mut records = Vec::new();
    let mut atom_to_token = vec![0usize; atoms.len()];

    for key in residue_order {
        let idxs = &residue_atoms[key];
        let first = &atoms[idxs[0]];
        let ctype = first.mol_type;
        let modified = match ctype {
            MolType::Protein => !PROT.contains(&first.resname.as_str()),
            MolType::NucleicAcid => !NUC.contains(&first.resname.as_str()),
            MolType::Ligand | MolType::Ion => false,
        };
        let atom_tokens = match ctype {
            MolType::Ligand | MolType::Ion => lig_mode == LigMode::Atom,
            MolType::Protein | MolType::NucleicAcid => modified && mod_mode == ModMode::Atom,
        };

        let chunks: Vec<Vec<usize>> = if atom_tokens {
            idxs.iter().map(|&i| vec![i]).collect()
        } else {
            vec![idxs.clone()]
        };

        for chunk in chunks {
            let rep_idx = if chunk.len() == 1 {
                chunk[0]
            } else {
                let choices: &[&str] = match ctype {
                    MolType::Protein => &["CA", "C", "N"],
                    MolType::NucleicAcid => &["C3'", "C3*", "P"],
                    _ => &[],
                };
                choices
                    .iter()
                    .find_map(|&name| chunk.iter().copied().find(|&i| atoms[i].atom_name == name))
                    .unwrap_or(chunk[0])
            };
            let rep = &atoms[rep_idx];
            let token_id = records.len() + 1;
            let is_atom_token = chunk.len() == 1
                && (atom_tokens || matches!(ctype, MolType::Ligand | MolType::Ion));
            let unit_key =
                UnitKey::for_token(&rep.chain, &rep.resnum, &rep.resname, ctype, token_id);
            records.push(TokenRecord {
                token_id,
                chain: rep.chain.clone(),
                resnum: rep.resnum.clone(),
                resname: rep.resname.clone(),
                mol_type: ctype,
                is_atom_token,
                atom_name: rep.atom_name.clone(),
                coords: rep.coords,
                b_factor: rep.b_factor,
                frame_valid: false,
                unit_key,
            });
            for &atom_i in &chunk {
                atom_to_token[atom_i] = token_id;
            }
        }
    }

    (records, atom_to_token)
}

fn compute_frame_validity(
    atoms: &[AtomRecord],
    tokens: &[TokenRecord],
    residue_atoms: &HashMap<ResidueKey, Vec<usize>>,
    metadata: &PaeMetadata,
) -> Vec<bool> {
    if let Some(ref mask) = metadata.token_has_frame {
        if mask.len() == tokens.len() {
            return mask
                .iter()
                .zip(tokens.iter())
                .map(|(&m, t)| m && t.mol_type != MolType::Ion)
                .collect();
        }
    }

    tokens
        .iter()
        .map(|tok| {
            if tok.mol_type == MolType::Ion {
                return false;
            }
            let key = ResidueKey {
                chain: tok.chain.clone(),
                resnum: tok.resnum.clone(),
                resname: tok.resname.clone(),
            };
            let Some(idxs) = residue_atoms.get(&key) else {
                return false;
            };
            if !tok.is_atom_token && matches!(tok.mol_type, MolType::Protein | MolType::NucleicAcid)
            {
                let required: [&str; 3] = match tok.mol_type {
                    MolType::Protein => ["N", "CA", "C"],
                    MolType::NucleicAcid => ["C1'", "C3'", "C4'"],
                    _ => unreachable!(),
                };
                let mut pts: [Option<[f64; 3]>; 3] = [None, None, None];
                for &idx in idxs {
                    let a = &atoms[idx];
                    for (k, &req) in required.iter().enumerate() {
                        if a.atom_name == req && pts[k].is_none() {
                            pts[k] = Some(a.coords);
                        }
                    }
                }
                match (pts[0], pts[1], pts[2]) {
                    (Some(p0), Some(p1), Some(p2)) => cross_norm(sub3(p1, p0), sub3(p2, p0)) > 1e-4,
                    _ => false,
                }
            } else {
                let origin = tok.coords;
                let mut others: Vec<(f64, [f64; 3])> = idxs
                    .iter()
                    .map(|&idx| {
                        let c = atoms[idx].coords;
                        (norm3(sub3(c, origin)), c)
                    })
                    .filter(|&(d, _)| d > 1e-5)
                    .collect();
                if others.len() < 2 {
                    return false;
                }
                others.sort_by(|a, b| a.0.total_cmp(&b.0));
                cross_norm(sub3(others[0].1, origin), sub3(others[1].1, origin)) > 1e-4
            }
        })
        .collect()
}

fn unique_preserving_order<'a>(iter: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for item in iter {
        if seen.insert(item) {
            out.push(item);
        }
    }
    out
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

#[inline]
fn cross_norm(u: [f64; 3], v: [f64; 3]) -> f64 {
    let cx = u[1] * v[2] - u[2] * v[1];
    let cy = u[2] * v[0] - u[0] * v[2];
    let cz = u[0] * v[1] - u[1] * v[0];
    (cx * cx + cy * cy + cz * cz).sqrt()
}
