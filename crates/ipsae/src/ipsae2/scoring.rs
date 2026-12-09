//! Directional ipSAE2 scoring engine.
//!
//! Matches `DunbrackLab/IPSAE2` (`scores.py`) numerically:
//! - Type hierarchy: `prot < nuc < lig < ion`
//! - Same-type pairs and virtual-molecule pairs use `max(ipsae12, ipsae21)`
//! - Mixed-type single-chain pairs align on the higher-ranked molecule (`ipsae12`)
//! - Modified polymer residues contribute equally as one unit even when atom-tokenized
//! - Optional legacy metrics (`pDockQ`, `pDockQ2`, `LIS`) when opted in

use std::collections::{HashMap, HashSet};

use super::contacts::{contact_units, entity_contacts, MoleculeGeometry};
use super::native_iptm::NativeConfidences;
use super::readers::TokenRecord;
use super::{Ipsae2PairScore, Ipsae2Params, MolType, PaeCutoffApplied};
use crate::scoring::{compute_distance_matrix, compute_lis, compute_pdockq};

const DNA_BASES: &[&str] = &["DA", "DC", "DG", "DT", "DI", "DU"];
const RNA_BASES: &[&str] = &["A", "C", "G", "U", "I"];

/// Length-dependent TM-score $d_0$ for protein interfaces (default minimum `2.0` Å).
#[inline]
pub fn protein_d0(n: usize, minimum: f64) -> f64 {
    if n < 1 {
        return minimum;
    }
    (1.24 * ((n as f64) - 15.0).cbrt() - 1.8).max(minimum)
}

/// Compact modeled-molecule description (`AA_N`, `DNA_N`, `RNA_N`, `NUC_N`, `NA_N`, or resnames).
pub fn molecule_label(tokens: &[TokenRecord], chain: &str, mol_type: MolType) -> String {
    let chain_tokens: Vec<&TokenRecord> = tokens.iter().filter(|t| t.chain == chain).collect();
    match mol_type {
        MolType::Protein | MolType::NucleicAcid => {
            let mut seen = HashSet::new();
            let mut unique_res: Vec<&TokenRecord> = Vec::new();
            for t in chain_tokens {
                if seen.insert(t.unit_key.as_str()) {
                    unique_res.push(t);
                }
            }
            let length = unique_res.len();
            if mol_type == MolType::Protein {
                return format!("AA_{}", length);
            }
            let mut has_dna = false;
            let mut has_rna = false;
            for r in unique_res {
                let upper = r.resname.to_ascii_uppercase();
                if DNA_BASES.contains(&upper.as_str()) {
                    has_dna = true;
                }
                if RNA_BASES.contains(&upper.as_str()) {
                    has_rna = true;
                }
            }
            let kind = match (has_dna, has_rna) {
                (true, true) => "NUC",
                (true, false) => "DNA",
                (false, true) => "RNA",
                (false, false) => "NA",
            };
            format!("{}_{}", kind, length)
        }
        MolType::Ligand | MolType::Ion => {
            let mut seen = HashSet::new();
            let mut names = Vec::new();
            for t in chain_tokens {
                if seen.insert(t.resname.as_str()) {
                    names.push(t.resname.as_str());
                }
            }
            if names.is_empty() {
                "-".to_string()
            } else {
                names.join("+")
            }
        }
    }
}

/// Result of scoring a single direction (align on `aligned_idx`, score `scored_idx`).
#[derive(Debug, Clone, Default)]
pub struct DirectionResult {
    pub score: Option<f64>,
    pub ipae: Option<f64>,
    pub n0: Option<usize>,
    pub d0: Option<f64>,
    pub ncontact: Option<usize>,
    pub best_token: Option<String>,
}

/// Compute directional ipSAE2 score: max over valid alignment frames, mean over scored units.
#[allow(clippy::too_many_arguments)]
pub fn score_direction(
    pae: &[f64],
    n: usize,
    tokens: &[TokenRecord],
    aligned_idx: &[usize],
    scored_idx: &[usize],
    scored_contact_units: &HashSet<String>,
    pae_cutoff: f64,
    fixed_d0: f64,
    protein_min_d0: f64,
    include_chain: bool,
    protein_fixed_d0: Option<f64>,
) -> Result<DirectionResult, String> {
    let possible: Vec<usize> = aligned_idx
        .iter()
        .copied()
        .filter(|&i| tokens[i].frame_valid)
        .collect();
    if possible.is_empty() {
        return Ok(DirectionResult::default());
    }

    let use_cutoff = scored_idx
        .iter()
        .any(|&j| matches!(tokens[j].mol_type, MolType::Protein | MolType::NucleicAcid));
    let has_protein = scored_idx
        .iter()
        .any(|&j| tokens[j].mol_type == MolType::Protein);

    // Check whether all scored tokens have distinct unit_keys (fast path).
    let mut unique_keys = HashSet::with_capacity(scored_idx.len());
    let all_unique = scored_idx
        .iter()
        .all(|&j| unique_keys.insert(tokens[j].unit_key.as_str()));

    if all_unique {
        let mut best_score = f64::NEG_INFINITY;
        let mut best_pos = 0usize;
        let mut best_d0 = fixed_d0;
        let mut best_n0 = 0usize;

        for (pos_idx, &i) in possible.iter().enumerate() {
            let row_offset = i * n;
            let mut count = 0usize;
            let mut prot_count = 0usize;

            for &j in scored_idx {
                let val = pae[row_offset + j];
                if use_cutoff {
                    if val.is_finite() && val <= pae_cutoff {
                        count += 1;
                        if tokens[j].mol_type == MolType::Protein {
                            prot_count += 1;
                        }
                    }
                } else {
                    if !val.is_finite() {
                        return Err(
                            "Nonfinite ligand/ion PAE: cannot score the whole molecule".to_string()
                        );
                    }
                    count += 1;
                }
            }

            let d0 = if has_protein {
                protein_fixed_d0.unwrap_or_else(|| protein_d0(prot_count, protein_min_d0))
            } else {
                fixed_d0
            };

            let mean = if count > 0 {
                let mut sum = 0.0;
                for &j in scored_idx {
                    let val = pae[row_offset + j];
                    if !use_cutoff || (val.is_finite() && val <= pae_cutoff) {
                        let ratio = val / d0;
                        sum += 1.0 / (1.0 + ratio * ratio);
                    }
                }
                sum / (count as f64)
            } else {
                0.0
            };

            if pos_idx == 0 || mean > best_score {
                best_score = mean;
                best_pos = pos_idx;
                best_d0 = d0;
                best_n0 = count;
            }
        }

        let best_i = possible[best_pos];
        let row_offset = best_i * n;
        let mut ipae_sum = 0.0;
        let mut ncontacts = 0usize;
        for &j in scored_idx {
            let val = pae[row_offset + j];
            if !use_cutoff || (val.is_finite() && val <= pae_cutoff) {
                ipae_sum += val;
                if scored_contact_units.contains(&tokens[j].unit_key) {
                    ncontacts += 1;
                }
            }
        }
        let ipae = if best_n0 > 0 {
            Some(ipae_sum / (best_n0 as f64))
        } else {
            None
        };

        let tok = &tokens[best_i];
        let label = format_align_token(tok, include_chain);
        return Ok(DirectionResult {
            score: Some(best_score),
            ipae,
            n0: Some(best_n0),
            d0: Some(best_d0),
            ncontact: Some(ncontacts),
            best_token: Some(label),
        });
    }

    // Grouped-unit path (modified polymer residues with multiple atom tokens per residue).
    let mut unit_order: Vec<&str> = Vec::new();
    let mut unit_groups: HashMap<&str, (MolType, Vec<usize>)> = HashMap::new();
    for &j in scored_idx {
        let key = tokens[j].unit_key.as_str();
        if !unit_groups.contains_key(key) {
            unit_order.push(key);
            unit_groups.insert(key, (tokens[j].mol_type, Vec::new()));
        }
        unit_groups.get_mut(key).unwrap().1.push(j);
    }

    let mut best: Option<DirectionResult> = None;

    for &i in &possible {
        let row_offset = i * n;
        let mut selected: Vec<(&str, MolType, Vec<f64>)> = Vec::new();

        for &key in &unit_order {
            let (mtype, idxs) = &unit_groups[key];
            let mut vals = Vec::with_capacity(idxs.len());
            for &j in idxs {
                let val = pae[row_offset + j];
                if use_cutoff {
                    if val.is_finite() && val <= pae_cutoff {
                        vals.push(val);
                    }
                } else {
                    if !val.is_finite() {
                        return Err(
                            "Nonfinite ligand/ion PAE: cannot score the whole molecule".to_string()
                        );
                    }
                    vals.push(val);
                }
            }
            if !vals.is_empty() {
                selected.push((key, *mtype, vals));
            }
        }

        let n0 = selected.len();
        let d0 = if has_protein {
            let n_prot = selected
                .iter()
                .filter(|(_, mt, _)| *mt == MolType::Protein)
                .count();
            protein_fixed_d0.unwrap_or_else(|| protein_d0(n_prot, protein_min_d0))
        } else {
            fixed_d0
        };

        let mut score_sum = 0.0;
        let mut pae_sum = 0.0;
        let mut ncontacts = 0usize;
        for (key, _, vals) in &selected {
            let unit_tm = vals
                .iter()
                .map(|&v| {
                    let r = v / d0;
                    1.0 / (1.0 + r * r)
                })
                .sum::<f64>()
                / (vals.len() as f64);
            let unit_pae = vals.iter().sum::<f64>() / (vals.len() as f64);
            score_sum += unit_tm;
            pae_sum += unit_pae;
            if scored_contact_units.contains(*key) {
                ncontacts += 1;
            }
        }

        let value = if n0 > 0 { score_sum / (n0 as f64) } else { 0.0 };
        let ipae = if n0 > 0 {
            Some(pae_sum / (n0 as f64))
        } else {
            None
        };
        let label = format_align_token(&tokens[i], include_chain);
        let rec = DirectionResult {
            score: Some(value),
            ipae,
            n0: Some(n0),
            d0: Some(d0),
            ncontact: Some(ncontacts),
            best_token: Some(label),
        };
        let is_better = match &best {
            None => true,
            Some(prev) => rec.score.unwrap() > prev.score.unwrap(),
        };
        if is_better {
            best = Some(rec);
        }
    }

    Ok(best.unwrap_or_default())
}

fn format_align_token(tok: &TokenRecord, include_chain: bool) -> String {
    if include_chain {
        format!(
            "{}/{}:{}:{}",
            tok.chain, tok.resname, tok.resnum, tok.atom_name
        )
    } else {
        format!("{}:{}:{}", tok.resname, tok.resnum, tok.atom_name)
    }
}

/// Validate disjoint virtual molecule groups and return `(label, member_chains)` list
/// (requested groups first, followed by ungrouped chains in coordinate order).
fn resolve_groups(
    tokens: &[TokenRecord],
    groups: &[Vec<String>],
) -> Result<Vec<(String, Vec<String>)>, String> {
    let mut chains: Vec<String> = Vec::new();
    let mut known: HashSet<String> = HashSet::new();
    for t in tokens {
        if known.insert(t.chain.clone()) {
            chains.push(t.chain.clone());
        }
    }

    let mut used: HashSet<String> = HashSet::new();
    let mut entities: Vec<(String, Vec<String>)> = Vec::new();

    for members in groups {
        let label = members.join("+");
        if members.len() < 2 || members.iter().any(|m| m.is_empty() || m != m.trim()) {
            return Err(format!(
                "Invalid group {:?}; supply two or more non-empty chain IDs, e.g. [\"H\", \"L\"]",
                members
            ));
        }
        let uniq: HashSet<&String> = members.iter().collect();
        if uniq.len() != members.len() {
            return Err(format!(
                "Invalid group '{}': a chain cannot appear twice in one group",
                label
            ));
        }
        let mut unknown: Vec<&str> = members
            .iter()
            .filter(|m| !known.contains(m.as_str()))
            .map(|s| s.as_str())
            .collect();
        if !unknown.is_empty() {
            unknown.sort_unstable();
            return Err(format!(
                "Unknown chain(s) {} in group '{}'. Available chain IDs: {}. mmCIF uses label_asym_id; PDB uses author chain IDs.",
                unknown.join(", "),
                label,
                chains.join(", ")
            ));
        }
        let mut overlap: Vec<&str> = members
            .iter()
            .filter(|m| used.contains(m.as_str()))
            .map(|s| s.as_str())
            .collect();
        if !overlap.is_empty() {
            overlap.sort_unstable();
            return Err(format!(
                "Chain(s) {} occur in multiple groups",
                overlap.join(", ")
            ));
        }
        for m in members {
            used.insert(m.clone());
        }
        entities.push((label, members.clone()));
    }

    for c in chains {
        if !used.contains(&c) {
            entities.push((c.clone(), vec![c]));
        }
    }

    Ok(entities)
}

/// Normalize pLDDT values to `[0, 100]` (auto-scaling `[0, 1]` predictor outputs).
pub fn normalize_plddt(raw: &[f64]) -> Vec<f64> {
    let max_val = raw
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    if max_val > 0.0 && max_val <= 1.0 {
        raw.iter().map(|&v| v * 100.0).collect()
    } else {
        raw.to_vec()
    }
}

/// Compute all ipSAE2 pair scores (individual chain pairs + optional virtual molecule pairs).
pub fn calculate_scores(
    pae: &[f64],
    n: usize,
    tokens: &[TokenRecord],
    geometries: &HashMap<String, MoleculeGeometry>,
    native: &NativeConfidences,
    plddt: Option<&[f64]>,
    params: &Ipsae2Params,
) -> Result<Vec<Ipsae2PairScore>, String> {
    if tokens.len() != n {
        return Err(format!(
            "PAE/token count mismatch: {} tokens vs {}x{} PAE",
            tokens.len(),
            n,
            n
        ));
    }

    // Collect chains in coordinate-file order and their MolTypes.
    let mut molecule_order: Vec<String> = Vec::new();
    let mut molecule_type: HashMap<String, MolType> = HashMap::new();
    for t in tokens {
        if !molecule_type.contains_key(&t.chain) {
            molecule_order.push(t.chain.clone());
            molecule_type.insert(t.chain.clone(), t.mol_type);
        }
    }

    // Stable sort by TYPE_ORDER (prot=0, nuc=1, lig=2, ion=3).
    let mut molecules = molecule_order.clone();
    molecules.sort_by_key(|c| molecule_type[c].order_rank());

    let token_idxs: HashMap<&str, Vec<usize>> = molecules
        .iter()
        .map(|c| {
            let idxs: Vec<usize> = tokens
                .iter()
                .enumerate()
                .filter(|(_, t)| t.chain == *c)
                .map(|(i, _)| i)
                .collect();
            (c.as_str(), idxs)
        })
        .collect();

    // Optional legacy-metrics setup (distance matrix + normalized pLDDT).
    let legacy_ctx: Option<(Vec<f64>, Vec<f64>)> = if params.include_legacy_metrics {
        let coords: Vec<[f64; 3]> = tokens.iter().map(|t| t.coords).collect();
        let dist = compute_distance_matrix(&coords);
        let plddt_vec = match plddt {
            Some(p) if p.len() == n => normalize_plddt(p),
            _ => {
                let bfacs: Vec<f64> = tokens.iter().map(|t| t.b_factor).collect();
                normalize_plddt(&bfacs)
            }
        };
        Some((dist, plddt_vec))
    } else {
        None
    };

    let mut rows: Vec<Ipsae2PairScore> = Vec::new();

    // 1. Original single-chain pairs.
    for ai in 0..molecules.len() {
        for bi in (ai + 1)..molecules.len() {
            let chain1 = &molecules[ai];
            let chain2 = &molecules[bi];

            let (c1, c2) = match (geometries.get(chain1), geometries.get(chain2)) {
                (Some(g1), Some(g2)) => contact_units(g1, g2, params.contact_cutoff),
                _ => (HashSet::new(), HashSet::new()),
            };
            if (c1.is_empty() || c2.is_empty()) && !params.all_pairs {
                continue;
            }

            let type1 = molecule_type[chain1];
            let type2 = molecule_type[chain2];
            if type1 == MolType::Ion && type2 == MolType::Ion {
                continue;
            }

            let idx1 = &token_idxs[chain1.as_str()];
            let idx2 = &token_idxs[chain2.as_str()];

            let a = score_direction(
                pae,
                n,
                tokens,
                idx1,
                idx2,
                &c2,
                params.pae_cutoff,
                params.fixed_d0,
                params.protein_min_d0,
                false,
                params.protein_fixed_d0,
            )?;
            let b = score_direction(
                pae,
                n,
                tokens,
                idx2,
                idx1,
                &c1,
                params.pae_cutoff,
                params.fixed_d0,
                params.protein_min_d0,
                false,
                params.protein_fixed_d0,
            )?;

            let (ipsae, source) = if type1 == type2 {
                if let Some(bs) = b.score {
                    if a.score.is_none_or(|as_| bs > as_) {
                        (Some(bs), "ipsae21")
                    } else {
                        (a.score, "ipsae12")
                    }
                } else {
                    (a.score, if a.score.is_some() { "ipsae12" } else { "NA" })
                }
            } else {
                (a.score, if a.score.is_some() { "ipsae12" } else { "NA" })
            };

            let (iptm, native_iptm12, native_iptm21) = native.lookup(chain1, chain2);
            let cutoff12 = cutoff_applied(
                a.score.is_some(),
                matches!(type2, MolType::Protein | MolType::NucleicAcid),
                params.pae_cutoff,
            );
            let cutoff21 = cutoff_applied(
                b.score.is_some(),
                matches!(type1, MolType::Protein | MolType::NucleicAcid),
                params.pae_cutoff,
            );

            let (pdockq, pdockq2, lis) = compute_optional_legacy(
                legacy_ctx.as_ref(),
                idx1,
                idx2,
                pae,
                n,
                type1 == MolType::Protein && type2 == MolType::Protein,
                source,
                params,
            );

            rows.push(Ipsae2PairScore {
                chn1: chain1.clone(),
                chn2: chain2.clone(),
                type1: type1.as_str().to_string(),
                type2: type2.as_str().to_string(),
                mol1: molecule_label(tokens, chain1, type1),
                mol2: molecule_label(tokens, chain2, type2),
                iptm,
                ipsae,
                ipsae12: a.score,
                ipsae21: b.score,
                ipsae_source: source.to_string(),
                align_token12: a.best_token,
                align_token21: b.best_token,
                ipae12: a.ipae,
                ipae21: b.ipae,
                n0_12: a.n0,
                n0_21: b.n0,
                d0_12: a.d0,
                d0_21: b.d0,
                n_scored_contact12: a.ncontact,
                n_scored_contact21: b.ncontact,
                pae_cutoff12: cutoff12,
                pae_cutoff21: cutoff21,
                native_iptm12,
                native_iptm21,
                pdockq,
                pdockq2,
                lis,
            });
        }
    }

    // 2. Virtual molecule group pairs (appended, preserving original single-chain rows).
    if !params.groups.is_empty() {
        let entities = resolve_groups(tokens, &params.groups)?;
        let n_groups = params.groups.len();

        let entity_idxs: Vec<Vec<usize>> = entities
            .iter()
            .map(|(_, members)| {
                let member_set: HashSet<&str> = members.iter().map(|s| s.as_str()).collect();
                tokens
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| member_set.contains(t.chain.as_str()))
                    .map(|(i, _)| i)
                    .collect()
            })
            .collect();

        let entity_type_labels: Vec<String> = entities
            .iter()
            .map(|(_, members)| {
                members
                    .iter()
                    .map(|c| molecule_type[c].as_str())
                    .collect::<Vec<_>>()
                    .join("+")
            })
            .collect();

        let entity_mol_labels: Vec<String> = entities
            .iter()
            .map(|(_, members)| {
                members
                    .iter()
                    .map(|c| molecule_label(tokens, c, molecule_type[c]))
                    .collect::<Vec<_>>()
                    .join("+")
            })
            .collect();

        for ai in 0..entities.len() {
            if ai >= n_groups {
                break;
            }
            for bi in (ai + 1)..entities.len() {
                let (name1, m1) = &entities[ai];
                let (name2, m2) = &entities[bi];

                let (c1, c2) = entity_contacts(geometries, m1, m2, params.contact_cutoff);
                if (c1.is_empty() || c2.is_empty()) && !params.all_pairs {
                    continue;
                }

                let idx1 = &entity_idxs[ai];
                let idx2 = &entity_idxs[bi];

                let a = score_direction(
                    pae,
                    n,
                    tokens,
                    idx1,
                    idx2,
                    &c2,
                    params.pae_cutoff,
                    params.fixed_d0,
                    params.protein_min_d0,
                    m1.len() > 1,
                    params.protein_fixed_d0,
                )?;
                let b = score_direction(
                    pae,
                    n,
                    tokens,
                    idx2,
                    idx1,
                    &c1,
                    params.pae_cutoff,
                    params.fixed_d0,
                    params.protein_min_d0,
                    m2.len() > 1,
                    params.protein_fixed_d0,
                )?;

                let (ipsae, source) = if let Some(bs) = b.score {
                    if a.score.is_none_or(|as_| bs > as_) {
                        (Some(bs), "ipsae21")
                    } else {
                        (a.score, "ipsae12")
                    }
                } else {
                    (a.score, if a.score.is_some() { "ipsae12" } else { "NA" })
                };

                let t1_has_poly = m1
                    .iter()
                    .any(|c| matches!(molecule_type[c], MolType::Protein | MolType::NucleicAcid));
                let t2_has_poly = m2
                    .iter()
                    .any(|c| matches!(molecule_type[c], MolType::Protein | MolType::NucleicAcid));
                let cutoff12 = cutoff_applied(a.score.is_some(), t2_has_poly, params.pae_cutoff);
                let cutoff21 = cutoff_applied(b.score.is_some(), t1_has_poly, params.pae_cutoff);

                let all_prot = m1.iter().all(|c| molecule_type[c] == MolType::Protein)
                    && m2.iter().all(|c| molecule_type[c] == MolType::Protein);
                let (pdockq, pdockq2, lis) = compute_optional_legacy(
                    legacy_ctx.as_ref(),
                    idx1,
                    idx2,
                    pae,
                    n,
                    all_prot,
                    source,
                    params,
                );

                rows.push(Ipsae2PairScore {
                    chn1: name1.clone(),
                    chn2: name2.clone(),
                    type1: entity_type_labels[ai].clone(),
                    type2: entity_type_labels[bi].clone(),
                    mol1: entity_mol_labels[ai].clone(),
                    mol2: entity_mol_labels[bi].clone(),
                    iptm: None,
                    ipsae,
                    ipsae12: a.score,
                    ipsae21: b.score,
                    ipsae_source: source.to_string(),
                    align_token12: a.best_token,
                    align_token21: b.best_token,
                    ipae12: a.ipae,
                    ipae21: b.ipae,
                    n0_12: a.n0,
                    n0_21: b.n0,
                    d0_12: a.d0,
                    d0_21: b.d0,
                    n_scored_contact12: a.ncontact,
                    n_scored_contact21: b.ncontact,
                    pae_cutoff12: cutoff12,
                    pae_cutoff21: cutoff21,
                    native_iptm12: None,
                    native_iptm21: None,
                    pdockq,
                    pdockq2,
                    lis,
                });
            }
        }
    }

    Ok(rows)
}

fn cutoff_applied(has_score: bool, has_polymer: bool, pae_cutoff: f64) -> PaeCutoffApplied {
    if !has_score {
        PaeCutoffApplied::NotApplicable
    } else if has_polymer {
        PaeCutoffApplied::Value(pae_cutoff)
    } else {
        PaeCutoffApplied::None
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_optional_legacy(
    legacy_ctx: Option<&(Vec<f64>, Vec<f64>)>,
    idx1: &[usize],
    idx2: &[usize],
    pae: &[f64],
    n: usize,
    is_protein_protein: bool,
    ipsae_source: &str,
    params: &Ipsae2Params,
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let Some((dist, plddt)) = legacy_ctx else {
        return (None, None, None);
    };

    let (m1, m2) = if ipsae_source == "ipsae21" {
        (idx2, idx1)
    } else {
        (idx1, idx2)
    };

    let (pdockq, pdockq2) = if is_protein_protein {
        let (p1, p2) = compute_pdockq(m1, m2, dist, plddt, pae, n, params.pdockq_cutoff);
        (Some(p1), Some(p2))
    } else {
        (None, None)
    };

    let lis = Some(compute_lis(m1, m2, pae, n, params.pae_cutoff));
    (pdockq, pdockq2, lis)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_protein_d0_values() {
        assert!((protein_d0(1, 2.0) - 2.0).abs() < 1e-12);
        assert!((protein_d0(15, 2.0) - 2.0).abs() < 1e-12);
        assert!((protein_d0(26, 2.0) - 2.0).abs() < 1e-12);
        assert!((protein_d0(43, 2.0) - 2.0).abs() < 1e-12);
        assert!(protein_d0(44, 2.0) > 2.0);
        assert!((protein_d0(1, 1.0) - 1.0).abs() < 1e-12);
        assert!((protein_d0(26, 1.0) - 1.0).abs() < 1e-12);
        assert!(protein_d0(300, 2.0) > 4.0);
    }
}
