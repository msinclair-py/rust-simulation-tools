//! Directional ipSAE2 scoring engine.
//!
//! Matches `DunbrackLab/IPSAE2` (`scores.py`) numerically:
//! - Type hierarchy: `prot < nuc < lig < ion`
//! - Same-type pairs and virtual-molecule pairs use `max(ipsae12, ipsae21)`
//! - Mixed-type single-chain pairs align on the higher-ranked molecule (`ipsae12`)
//! - Modified polymer residues contribute equally as one unit even when atom-tokenized
//! - Optional legacy metrics (`pDockQ`, `pDockQ2`, `LIS`) when opted in

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use super::contacts::{mark_contact_unit_ids, CompactGeometry, MoleculeGeometry};
use super::native_iptm::NativeConfidences;
use super::tokens::{TokenRecord, UnitKey};
use super::{Ipsae2PairScore, Ipsae2Params, IpsaeSource, MolType, PaeCutoffApplied};
use crate::scoring::{compute_lis, compute_pdockq_from_coords};

const DNA_BASES: &[&str] = &["DA", "DC", "DG", "DT", "DI", "DU"];
const RNA_BASES: &[&str] = &["A", "C", "G", "U", "I"];

/// Minimum work (`possible * scored` or total pair work) before dispatching ipSAE2 to Rayon.
const IPSAE2_RAYON_WORK_THRESHOLD: usize = 200_000;

/// Compact internal token representation using integer chain and unit identifiers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompactToken {
    pub chain_idx: usize,
    pub unit_id: u32,
    pub mol_type: MolType,
    pub frame_valid: bool,
    pub coords: [f64; 3],
    pub b_factor: f64,
}

/// Shared read-only context for scoring all pairs in a model.
struct ScoringContext<'a> {
    pae: &'a [f64],
    n: usize,
    tokens: &'a [CompactToken],
    n_units: usize,
    params: &'a Ipsae2Params,
    format_token: &'a (dyn Fn(usize, bool) -> String + Sync),
}

/// Inputs for scoring one direction (align on `aligned_idx`, score `scored_idx`).
struct DirectionInput<'a> {
    aligned_idx: &'a [usize],
    scored_idx: &'a [usize],
    scored_contact_units: &'a [bool],
    include_chain: bool,
}

/// Length-dependent TM-score $d_0$ for protein interfaces (default minimum `2.0` Å).
#[inline]
pub fn protein_d0(n: usize, minimum: f64) -> f64 {
    if n < 1 {
        return minimum;
    }
    (1.24 * ((n as f64) - 15.0).cbrt() - 1.8).max(minimum)
}

#[inline]
fn compute_direction_d0(has_protein: bool, n_protein: usize, params: &Ipsae2Params) -> f64 {
    if has_protein {
        params
            .protein_fixed_d0
            .unwrap_or_else(|| protein_d0(n_protein, params.protein_min_d0))
    } else {
        params.fixed_d0
    }
}

#[inline]
fn tm_term_inv(pae_val: f64, inv_d0: f64) -> f64 {
    let ratio = pae_val * inv_d0;
    1.0 / (1.0 + ratio * ratio)
}

/// Compact modeled-molecule description (`AA_N`, `DNA_N`, `RNA_N`, `NUC_N`, `NA_N`, or resnames).
pub fn molecule_label(tokens: &[TokenRecord], chain: &str, mol_type: MolType) -> String {
    let chain_tokens: Vec<&TokenRecord> = tokens.iter().filter(|t| t.chain == chain).collect();
    match mol_type {
        MolType::Protein | MolType::NucleicAcid => {
            let mut seen = HashSet::new();
            let mut unique_res: Vec<&TokenRecord> = Vec::new();
            for t in chain_tokens {
                if seen.insert(&t.unit_key) {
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

fn score_direction(
    ctx: &ScoringContext<'_>,
    input: &DirectionInput<'_>,
) -> Result<DirectionResult, String> {
    let possible: Vec<usize> = input
        .aligned_idx
        .iter()
        .copied()
        .filter(|&i| ctx.tokens[i].frame_valid)
        .collect();
    if possible.is_empty() {
        return Ok(DirectionResult::default());
    }

    let mut use_cutoff = false;
    let mut has_protein = false;
    let mut all_protein = !input.scored_idx.is_empty();
    let mut seen_units = vec![false; ctx.n_units];
    let mut all_unique = true;

    for &j in input.scored_idx {
        let tok = &ctx.tokens[j];
        match tok.mol_type {
            MolType::Protein => {
                use_cutoff = true;
                has_protein = true;
            }
            MolType::NucleicAcid => {
                use_cutoff = true;
                all_protein = false;
            }
            MolType::Ligand | MolType::Ion => {
                all_protein = false;
            }
        }
        let uid = tok.unit_id as usize;
        if seen_units[uid] {
            all_unique = false;
        } else {
            seen_units[uid] = true;
        }
    }

    if all_unique {
        score_direction_unique(ctx, input, &possible, use_cutoff, has_protein, all_protein)
    } else {
        score_direction_grouped(ctx, input, &possible, use_cutoff, has_protein)
    }
}

#[derive(Clone, Copy)]
struct BestRow {
    score: f64,
    pos_idx: usize,
    d0: f64,
    n0: usize,
}

impl BestRow {
    fn better_than(self, other: Self) -> bool {
        self.score > other.score || (self.score == other.score && self.pos_idx < other.pos_idx)
    }
}

#[allow(clippy::too_many_arguments)]
fn score_unique_row(
    ctx: &ScoringContext<'_>,
    scored_idx: &[usize],
    contiguous_start: Option<usize>,
    i: usize,
    use_cutoff: bool,
    has_protein: bool,
    all_protein: bool,
    passing_pae: &mut Vec<f64>,
) -> Result<(f64, f64, usize), String> {
    let row_offset = i * ctx.n;
    let pae_cutoff = ctx.params.pae_cutoff;
    passing_pae.clear();
    let mut prot_count = 0usize;

    if use_cutoff {
        if all_protein {
            if let Some(start) = contiguous_start {
                let row_slice = &ctx.pae[row_offset + start..row_offset + start + scored_idx.len()];
                for &val in row_slice {
                    if val.is_finite() && val <= pae_cutoff {
                        passing_pae.push(val);
                    }
                }
            } else {
                let row = &ctx.pae[row_offset..row_offset + ctx.n];
                for &j in scored_idx {
                    let val = row[j];
                    if val.is_finite() && val <= pae_cutoff {
                        passing_pae.push(val);
                    }
                }
            }
            prot_count = passing_pae.len();
        } else {
            let row = &ctx.pae[row_offset..row_offset + ctx.n];
            for &j in scored_idx {
                let val = row[j];
                if val.is_finite() && val <= pae_cutoff {
                    passing_pae.push(val);
                    if ctx.tokens[j].mol_type == MolType::Protein {
                        prot_count += 1;
                    }
                }
            }
        }
    } else if let Some(start) = contiguous_start {
        let row_slice = &ctx.pae[row_offset + start..row_offset + start + scored_idx.len()];
        for (offset, &val) in row_slice.iter().enumerate() {
            if !val.is_finite() {
                return Err("Nonfinite ligand/ion PAE: cannot score the whole molecule".to_string());
            }
            passing_pae.push(val);
            if has_protein && ctx.tokens[start + offset].mol_type == MolType::Protein {
                prot_count += 1;
            }
        }
    } else {
        let row = &ctx.pae[row_offset..row_offset + ctx.n];
        for &j in scored_idx {
            let val = row[j];
            if !val.is_finite() {
                return Err("Nonfinite ligand/ion PAE: cannot score the whole molecule".to_string());
            }
            passing_pae.push(val);
            if has_protein && ctx.tokens[j].mol_type == MolType::Protein {
                prot_count += 1;
            }
        }
    }

    let count = passing_pae.len();
    let d0 = compute_direction_d0(has_protein, prot_count, ctx.params);
    let mean = if count > 0 {
        let inv_d0 = 1.0 / d0;
        let mut sum = 0.0_f64;
        for &val in passing_pae.iter() {
            let ratio = val * inv_d0;
            sum += 1.0 / (1.0 + ratio * ratio);
        }
        sum / (count as f64)
    } else {
        0.0
    };

    Ok((mean, d0, count))
}

fn score_direction_unique(
    ctx: &ScoringContext<'_>,
    input: &DirectionInput<'_>,
    possible: &[usize],
    use_cutoff: bool,
    has_protein: bool,
    all_protein: bool,
) -> Result<DirectionResult, String> {
    let contiguous_start =
        if !input.scored_idx.is_empty() && input.scored_idx.windows(2).all(|w| w[1] == w[0] + 1) {
            Some(input.scored_idx[0])
        } else {
            None
        };

    let work = possible.len().saturating_mul(input.scored_idx.len());
    let best = if work >= IPSAE2_RAYON_WORK_THRESHOLD && possible.len() > 1 {
        let chunk_size = (possible.len() / rayon::current_num_threads().max(1)).max(16);
        let chunk_results: Result<Vec<BestRow>, String> = possible
            .par_chunks(chunk_size)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let base_pos = chunk_idx * chunk_size;
                let mut passing_pae = Vec::with_capacity(input.scored_idx.len());
                let mut local_best = BestRow {
                    score: f64::NEG_INFINITY,
                    pos_idx: usize::MAX,
                    d0: ctx.params.fixed_d0,
                    n0: 0,
                };
                for (offset, &i) in chunk.iter().enumerate() {
                    let pos_idx = base_pos + offset;
                    let (mean, d0, count) = score_unique_row(
                        ctx,
                        input.scored_idx,
                        contiguous_start,
                        i,
                        use_cutoff,
                        has_protein,
                        all_protein,
                        &mut passing_pae,
                    )?;
                    let cand = BestRow {
                        score: mean,
                        pos_idx,
                        d0,
                        n0: count,
                    };
                    if offset == 0 || cand.better_than(local_best) {
                        local_best = cand;
                    }
                }
                Ok(local_best)
            })
            .collect();
        let results = chunk_results?;
        let mut overall = results[0];
        for cand in results.into_iter().skip(1) {
            if cand.better_than(overall) {
                overall = cand;
            }
        }
        overall
    } else {
        let mut passing_pae = Vec::with_capacity(input.scored_idx.len());
        let mut best_row = BestRow {
            score: f64::NEG_INFINITY,
            pos_idx: 0,
            d0: ctx.params.fixed_d0,
            n0: 0,
        };
        for (pos_idx, &i) in possible.iter().enumerate() {
            let (mean, d0, count) = score_unique_row(
                ctx,
                input.scored_idx,
                contiguous_start,
                i,
                use_cutoff,
                has_protein,
                all_protein,
                &mut passing_pae,
            )?;
            if pos_idx == 0 || mean > best_row.score {
                best_row = BestRow {
                    score: mean,
                    pos_idx,
                    d0,
                    n0: count,
                };
            }
        }
        best_row
    };

    let best_i = possible[best.pos_idx];
    let row = &ctx.pae[best_i * ctx.n..(best_i + 1) * ctx.n];
    let mut ipae_sum = 0.0;
    let mut ncontacts = 0usize;
    let pae_cutoff = ctx.params.pae_cutoff;
    for &j in input.scored_idx {
        let val = row[j];
        if !use_cutoff || (val.is_finite() && val <= pae_cutoff) {
            ipae_sum += val;
            if input.scored_contact_units[ctx.tokens[j].unit_id as usize] {
                ncontacts += 1;
            }
        }
    }
    let ipae = if best.n0 > 0 {
        Some(ipae_sum / (best.n0 as f64))
    } else {
        None
    };

    Ok(DirectionResult {
        score: Some(best.score),
        ipae,
        n0: Some(best.n0),
        d0: Some(best.d0),
        ncontact: Some(ncontacts),
        best_token: Some((ctx.format_token)(best_i, input.include_chain)),
    })
}

struct GroupedRowEval {
    score: f64,
    d0: f64,
    n0: usize,
}

fn score_grouped_row(
    ctx: &ScoringContext<'_>,
    unit_groups: &[(u32, MolType, Vec<usize>)],
    i: usize,
    use_cutoff: bool,
    has_protein: bool,
    vals_scratch: &mut Vec<f64>,
    selected_ranges: &mut Vec<(usize, usize)>,
) -> Result<GroupedRowEval, String> {
    let row = &ctx.pae[i * ctx.n..(i + 1) * ctx.n];
    let pae_cutoff = ctx.params.pae_cutoff;
    vals_scratch.clear();
    selected_ranges.clear();
    let mut n_prot = 0usize;

    for &(_, mtype, ref idxs) in unit_groups {
        let start = vals_scratch.len();
        if use_cutoff {
            for &j in idxs {
                let val = row[j];
                if val.is_finite() && val <= pae_cutoff {
                    vals_scratch.push(val);
                }
            }
        } else {
            for &j in idxs {
                let val = row[j];
                if !val.is_finite() {
                    return Err(
                        "Nonfinite ligand/ion PAE: cannot score the whole molecule".to_string()
                    );
                }
                vals_scratch.push(val);
            }
        }
        let end = vals_scratch.len();
        if end > start {
            selected_ranges.push((start, end));
            if mtype == MolType::Protein {
                n_prot += 1;
            }
        }
    }

    let n0 = selected_ranges.len();
    let d0 = compute_direction_d0(has_protein, n_prot, ctx.params);
    let score = if n0 > 0 {
        let inv_d0 = 1.0 / d0;
        let mut score_sum = 0.0_f64;
        for &(start, end) in selected_ranges.iter() {
            let slice = &vals_scratch[start..end];
            let mut unit_sum = 0.0_f64;
            for &v in slice {
                unit_sum += tm_term_inv(v, inv_d0);
            }
            score_sum += unit_sum / (slice.len() as f64);
        }
        score_sum / (n0 as f64)
    } else {
        0.0
    };

    Ok(GroupedRowEval { score, d0, n0 })
}

fn score_direction_grouped(
    ctx: &ScoringContext<'_>,
    input: &DirectionInput<'_>,
    possible: &[usize],
    use_cutoff: bool,
    has_protein: bool,
) -> Result<DirectionResult, String> {
    let mut unit_to_group = vec![usize::MAX; ctx.n_units];
    let mut unit_groups: Vec<(u32, MolType, Vec<usize>)> = Vec::new();
    for &j in input.scored_idx {
        let tok = &ctx.tokens[j];
        let uid = tok.unit_id;
        let gidx = unit_to_group[uid as usize];
        if gidx == usize::MAX {
            let next = unit_groups.len();
            unit_to_group[uid as usize] = next;
            unit_groups.push((uid, tok.mol_type, vec![j]));
        } else {
            unit_groups[gidx].2.push(j);
        }
    }

    let work = possible.len().saturating_mul(input.scored_idx.len());
    let best = if work >= IPSAE2_RAYON_WORK_THRESHOLD && possible.len() > 1 {
        let chunk_size = (possible.len() / rayon::current_num_threads().max(1)).max(16);
        let chunk_results: Result<Vec<BestRow>, String> = possible
            .par_chunks(chunk_size)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let base_pos = chunk_idx * chunk_size;
                let mut vals_scratch = Vec::with_capacity(input.scored_idx.len());
                let mut selected_ranges = Vec::with_capacity(unit_groups.len());
                let mut local_best = BestRow {
                    score: f64::NEG_INFINITY,
                    pos_idx: usize::MAX,
                    d0: ctx.params.fixed_d0,
                    n0: 0,
                };
                for (offset, &i) in chunk.iter().enumerate() {
                    let pos_idx = base_pos + offset;
                    let eval = score_grouped_row(
                        ctx,
                        &unit_groups,
                        i,
                        use_cutoff,
                        has_protein,
                        &mut vals_scratch,
                        &mut selected_ranges,
                    )?;
                    let cand = BestRow {
                        score: eval.score,
                        pos_idx,
                        d0: eval.d0,
                        n0: eval.n0,
                    };
                    if offset == 0 || cand.better_than(local_best) {
                        local_best = cand;
                    }
                }
                Ok(local_best)
            })
            .collect();
        let results = chunk_results?;
        let mut overall = results[0];
        for cand in results.into_iter().skip(1) {
            if cand.better_than(overall) {
                overall = cand;
            }
        }
        overall
    } else {
        let mut vals_scratch = Vec::with_capacity(input.scored_idx.len());
        let mut selected_ranges = Vec::with_capacity(unit_groups.len());
        let mut best_row = BestRow {
            score: f64::NEG_INFINITY,
            pos_idx: 0,
            d0: ctx.params.fixed_d0,
            n0: 0,
        };
        for (pos_idx, &i) in possible.iter().enumerate() {
            let eval = score_grouped_row(
                ctx,
                &unit_groups,
                i,
                use_cutoff,
                has_protein,
                &mut vals_scratch,
                &mut selected_ranges,
            )?;
            if pos_idx == 0 || eval.score > best_row.score {
                best_row = BestRow {
                    score: eval.score,
                    pos_idx,
                    d0: eval.d0,
                    n0: eval.n0,
                };
            }
        }
        best_row
    };

    // Compute ipae and ncontacts once for the winning alignment token.
    let best_i = possible[best.pos_idx];
    let row = &ctx.pae[best_i * ctx.n..(best_i + 1) * ctx.n];
    let pae_cutoff = ctx.params.pae_cutoff;
    let mut pae_sum = 0.0_f64;
    let mut ncontacts = 0usize;
    for &(uid, _, ref idxs) in &unit_groups {
        let mut unit_pae_sum = 0.0_f64;
        let mut unit_count = 0usize;
        for &j in idxs {
            let val = row[j];
            if !use_cutoff || (val.is_finite() && val <= pae_cutoff) {
                unit_pae_sum += val;
                unit_count += 1;
            }
        }
        if unit_count > 0 {
            pae_sum += unit_pae_sum / (unit_count as f64);
            if input.scored_contact_units[uid as usize] {
                ncontacts += 1;
            }
        }
    }
    let ipae = if best.n0 > 0 {
        Some(pae_sum / (best.n0 as f64))
    } else {
        None
    };

    Ok(DirectionResult {
        score: Some(best.score),
        ipae,
        n0: Some(best.n0),
        d0: Some(best.d0),
        ncontact: Some(ncontacts),
        best_token: Some((ctx.format_token)(best_i, input.include_chain)),
    })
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

/// Validate disjoint virtual molecule groups and return `(label, member_chain_indices)` list
/// (requested groups first, followed by ungrouped chains in coordinate order).
fn resolve_groups_compact(
    chain_names: &[String],
    groups: &[Vec<String>],
) -> Result<Vec<(String, Vec<usize>)>, String> {
    let known: HashMap<&str, usize> = chain_names
        .iter()
        .enumerate()
        .map(|(i, c)| (c.as_str(), i))
        .collect();

    let mut used = vec![false; chain_names.len()];
    let mut entities: Vec<(String, Vec<usize>)> = Vec::new();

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
            .filter(|m| !known.contains_key(m.as_str()))
            .map(|s| s.as_str())
            .collect();
        if !unknown.is_empty() {
            unknown.sort_unstable();
            return Err(format!(
                "Unknown chain(s) {} in group '{}'. Available chain IDs: {}. mmCIF uses label_asym_id; PDB uses author chain IDs.",
                unknown.join(", "),
                label,
                chain_names.join(", ")
            ));
        }
        let mut overlap: Vec<&str> = members
            .iter()
            .filter(|m| used[known[m.as_str()]])
            .map(|s| s.as_str())
            .collect();
        if !overlap.is_empty() {
            overlap.sort_unstable();
            return Err(format!(
                "Chain(s) {} occur in multiple groups",
                overlap.join(", ")
            ));
        }
        let mut member_idxs = Vec::with_capacity(members.len());
        for m in members {
            let idx = known[m.as_str()];
            used[idx] = true;
            member_idxs.push(idx);
        }
        entities.push((label, member_idxs));
    }

    for (idx, c) in chain_names.iter().enumerate() {
        if !used[idx] {
            entities.push((c.clone(), vec![idx]));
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

struct LegacyContext {
    coords: Vec<[f64; 3]>,
    plddt: Vec<f64>,
}

struct EntityPairSpec<'a> {
    chn1: &'a str,
    chn2: &'a str,
    type1: &'a str,
    type2: &'a str,
    mol1: &'a str,
    mol2: &'a str,
    idx1: &'a [usize],
    idx2: &'a [usize],
    contacts1: &'a [bool],
    contacts2: &'a [bool],
    include_chain1: bool,
    include_chain2: bool,
    use_max_direction: bool,
    t1_has_polymer: bool,
    t2_has_polymer: bool,
    is_protein_protein: bool,
    native_scores: (Option<f64>, Option<f64>, Option<f64>),
}

fn score_entity_pair(
    ctx: &ScoringContext<'_>,
    spec: &EntityPairSpec<'_>,
    legacy_ctx: Option<&LegacyContext>,
) -> Result<Ipsae2PairScore, String> {
    let a = score_direction(
        ctx,
        &DirectionInput {
            aligned_idx: spec.idx1,
            scored_idx: spec.idx2,
            scored_contact_units: spec.contacts2,
            include_chain: spec.include_chain1,
        },
    )?;
    let b = score_direction(
        ctx,
        &DirectionInput {
            aligned_idx: spec.idx2,
            scored_idx: spec.idx1,
            scored_contact_units: spec.contacts1,
            include_chain: spec.include_chain2,
        },
    )?;

    let (ipsae, source) = if spec.use_max_direction {
        if let Some(bs) = b.score {
            if a.score.is_none_or(|as_| bs > as_) {
                (Some(bs), IpsaeSource::Ipsae21)
            } else {
                (a.score, IpsaeSource::Ipsae12)
            }
        } else {
            (
                a.score,
                if a.score.is_some() {
                    IpsaeSource::Ipsae12
                } else {
                    IpsaeSource::NotApplicable
                },
            )
        }
    } else {
        (
            a.score,
            if a.score.is_some() {
                IpsaeSource::Ipsae12
            } else {
                IpsaeSource::NotApplicable
            },
        )
    };

    let (iptm, native_iptm12, native_iptm21) = spec.native_scores;
    let cutoff12 = cutoff_applied(
        a.score.is_some(),
        spec.t2_has_polymer,
        ctx.params.pae_cutoff,
    );
    let cutoff21 = cutoff_applied(
        b.score.is_some(),
        spec.t1_has_polymer,
        ctx.params.pae_cutoff,
    );

    let (pdockq, pdockq2, lis) = compute_optional_legacy(ctx, spec, source, legacy_ctx);

    Ok(Ipsae2PairScore {
        chn1: spec.chn1.to_string(),
        chn2: spec.chn2.to_string(),
        type1: spec.type1.to_string(),
        type2: spec.type2.to_string(),
        mol1: spec.mol1.to_string(),
        mol2: spec.mol2.to_string(),
        iptm,
        ipsae,
        ipsae12: a.score,
        ipsae21: b.score,
        ipsae_source: source,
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
    })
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

    // Assign compact chain_idx and unit_id once.
    let mut chain_names: Vec<String> = Vec::new();
    let mut chain_mol_types: Vec<MolType> = Vec::new();
    let mut chain_to_idx: HashMap<&str, usize> = HashMap::new();
    let mut unit_to_id: HashMap<&UnitKey, u32> = HashMap::with_capacity(n);
    let mut compact_tokens = Vec::with_capacity(n);

    for t in tokens {
        let chain_idx = *chain_to_idx.entry(t.chain.as_str()).or_insert_with(|| {
            let next = chain_names.len();
            chain_names.push(t.chain.clone());
            chain_mol_types.push(t.mol_type);
            next
        });
        let next_uid = unit_to_id.len() as u32;
        let unit_id = *unit_to_id.entry(&t.unit_key).or_insert(next_uid);
        compact_tokens.push(CompactToken {
            chain_idx,
            unit_id,
            mol_type: t.mol_type,
            frame_valid: t.frame_valid,
            coords: t.coords,
            b_factor: t.b_factor,
        });
    }

    // Build compact geometries in chain_idx order, mapping any extra unit_keys if present.
    let mut n_units = unit_to_id.len();
    let mut compact_geoms: Vec<Option<CompactGeometry>> = Vec::with_capacity(chain_names.len());
    for chain_name in &chain_names {
        if let Some(g) = geometries.get(chain_name) {
            let mut uids = Vec::with_capacity(g.unit_ids.len());
            for uk in &g.unit_ids {
                let id = *unit_to_id.entry(uk).or_insert_with(|| {
                    let next = n_units as u32;
                    n_units += 1;
                    next
                });
                uids.push(id);
            }
            compact_geoms.push(Some(CompactGeometry {
                coords: g.coords.clone(),
                unit_ids: uids,
                lo: g.lo,
                hi: g.hi,
            }));
        } else {
            compact_geoms.push(None);
        }
    }

    // Precompute molecule_label once per chain.
    let chain_mol_labels: Vec<String> = chain_names
        .iter()
        .zip(chain_mol_types.iter())
        .map(|(c, &mt)| molecule_label(tokens, c, mt))
        .collect();

    let format_token =
        |idx: usize, include_chain: bool| format_align_token(&tokens[idx], include_chain);

    calculate_scores_compact(
        pae,
        n,
        &compact_tokens,
        n_units,
        &chain_names,
        &chain_mol_types,
        &chain_mol_labels,
        &compact_geoms,
        native,
        plddt,
        params,
        &format_token,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn calculate_scores_compact(
    pae: &[f64],
    n: usize,
    tokens: &[CompactToken],
    n_units: usize,
    chain_names: &[String],
    chain_mol_types: &[MolType],
    chain_mol_labels: &[String],
    geometries: &[Option<CompactGeometry>],
    native: &NativeConfidences,
    plddt: Option<&[f64]>,
    params: &Ipsae2Params,
    format_token: &(dyn Fn(usize, bool) -> String + Sync),
) -> Result<Vec<Ipsae2PairScore>, String> {
    if tokens.len() != n {
        return Err(format!(
            "PAE/token count mismatch: {} tokens vs {}x{} PAE",
            tokens.len(),
            n,
            n
        ));
    }

    let ctx = ScoringContext {
        pae,
        n,
        tokens,
        n_units,
        params,
        format_token,
    };

    let n_chains = chain_names.len();
    let mut molecules: Vec<usize> = (0..n_chains).collect();
    molecules.sort_by_key(|&c| chain_mol_types[c].order_rank());

    let mut token_idxs: Vec<Vec<usize>> = vec![Vec::new(); n_chains];
    for (i, t) in tokens.iter().enumerate() {
        token_idxs[t.chain_idx].push(i);
    }

    let legacy_ctx: Option<LegacyContext> = if params.include_legacy_metrics {
        let coords: Vec<[f64; 3]> = tokens.iter().map(|t| t.coords).collect();
        let plddt_vec = match plddt {
            Some(p) if p.len() == n => normalize_plddt(p),
            _ => {
                let bfacs: Vec<f64> = tokens.iter().map(|t| t.b_factor).collect();
                normalize_plddt(&bfacs)
            }
        };
        Some(LegacyContext {
            coords,
            plddt: plddt_vec,
        })
    } else {
        None
    };

    // 1. Original single-chain pairs.
    let mut candidate_pairs: Vec<(usize, usize, Vec<bool>, Vec<bool>)> = Vec::new();
    let mut total_pair_work = 0usize;

    for ai in 0..molecules.len() {
        for bi in (ai + 1)..molecules.len() {
            let c1_idx = molecules[ai];
            let c2_idx = molecules[bi];

            let type1 = chain_mol_types[c1_idx];
            let type2 = chain_mol_types[c2_idx];
            if type1 == MolType::Ion && type2 == MolType::Ion {
                continue;
            }

            let mut c1_contacts = vec![false; n_units];
            let mut c2_contacts = vec![false; n_units];
            let has_contact = match (&geometries[c1_idx], &geometries[c2_idx]) {
                (Some(g1), Some(g2)) => mark_contact_unit_ids(
                    g1,
                    g2,
                    params.contact_cutoff,
                    &mut c1_contacts,
                    &mut c2_contacts,
                ),
                _ => false,
            };
            if !has_contact && !params.all_pairs {
                continue;
            }

            total_pair_work =
                total_pair_work.saturating_add(token_idxs[c1_idx].len() * token_idxs[c2_idx].len());
            candidate_pairs.push((c1_idx, c2_idx, c1_contacts, c2_contacts));
        }
    }

    let score_single_pair =
        |(c1_idx, c2_idx, c1_contacts, c2_contacts): &(usize, usize, Vec<bool>, Vec<bool>)| {
            let chain1 = &chain_names[*c1_idx];
            let chain2 = &chain_names[*c2_idx];
            let type1 = chain_mol_types[*c1_idx];
            let type2 = chain_mol_types[*c2_idx];
            let spec = EntityPairSpec {
                chn1: chain1,
                chn2: chain2,
                type1: type1.as_str(),
                type2: type2.as_str(),
                mol1: &chain_mol_labels[*c1_idx],
                mol2: &chain_mol_labels[*c2_idx],
                idx1: &token_idxs[*c1_idx],
                idx2: &token_idxs[*c2_idx],
                contacts1: c1_contacts,
                contacts2: c2_contacts,
                include_chain1: false,
                include_chain2: false,
                use_max_direction: type1 == type2,
                t1_has_polymer: matches!(type1, MolType::Protein | MolType::NucleicAcid),
                t2_has_polymer: matches!(type2, MolType::Protein | MolType::NucleicAcid),
                is_protein_protein: type1 == MolType::Protein && type2 == MolType::Protein,
                native_scores: native.lookup(chain1, chain2),
            };
            score_entity_pair(&ctx, &spec, legacy_ctx.as_ref())
        };

    let mut rows: Vec<Ipsae2PairScore> =
        if candidate_pairs.len() > 1 && total_pair_work >= IPSAE2_RAYON_WORK_THRESHOLD {
            candidate_pairs
                .par_iter()
                .map(score_single_pair)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            candidate_pairs
                .iter()
                .map(score_single_pair)
                .collect::<Result<Vec<_>, _>>()?
        };

    // 2. Virtual molecule pairs (appended, preserving original single-chain rows).
    if !params.groups.is_empty() {
        let entities = resolve_groups_compact(chain_names, &params.groups)?;
        let n_groups = params.groups.len();

        let entity_idxs: Vec<Vec<usize>> = entities
            .iter()
            .map(|(_, members)| {
                let mut is_member = vec![false; n_chains];
                for &m in members {
                    is_member[m] = true;
                }
                tokens
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| is_member[t.chain_idx])
                    .map(|(i, _)| i)
                    .collect()
            })
            .collect();

        let entity_type_labels: Vec<String> = entities
            .iter()
            .map(|(_, members)| {
                members
                    .iter()
                    .map(|&c| chain_mol_types[c].as_str())
                    .collect::<Vec<_>>()
                    .join("+")
            })
            .collect();

        let entity_mol_labels: Vec<String> = entities
            .iter()
            .map(|(_, members)| {
                members
                    .iter()
                    .map(|&c| chain_mol_labels[c].as_str())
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

                let mut c1_contacts = vec![false; n_units];
                let mut c2_contacts = vec![false; n_units];
                let mut has_contact = false;
                for &g1_idx in m1 {
                    let Some(g1) = geometries[g1_idx].as_ref() else {
                        continue;
                    };
                    for &g2_idx in m2 {
                        let Some(g2) = geometries[g2_idx].as_ref() else {
                            continue;
                        };
                        if mark_contact_unit_ids(
                            g1,
                            g2,
                            params.contact_cutoff,
                            &mut c1_contacts,
                            &mut c2_contacts,
                        ) {
                            has_contact = true;
                        }
                    }
                }
                if !has_contact && !params.all_pairs {
                    continue;
                }

                let spec = EntityPairSpec {
                    chn1: name1,
                    chn2: name2,
                    type1: &entity_type_labels[ai],
                    type2: &entity_type_labels[bi],
                    mol1: &entity_mol_labels[ai],
                    mol2: &entity_mol_labels[bi],
                    idx1: &entity_idxs[ai],
                    idx2: &entity_idxs[bi],
                    contacts1: &c1_contacts,
                    contacts2: &c2_contacts,
                    include_chain1: m1.len() > 1,
                    include_chain2: m2.len() > 1,
                    use_max_direction: true,
                    t1_has_polymer: m1.iter().any(|&c| {
                        matches!(chain_mol_types[c], MolType::Protein | MolType::NucleicAcid)
                    }),
                    t2_has_polymer: m2.iter().any(|&c| {
                        matches!(chain_mol_types[c], MolType::Protein | MolType::NucleicAcid)
                    }),
                    is_protein_protein: m1.iter().all(|&c| chain_mol_types[c] == MolType::Protein)
                        && m2.iter().all(|&c| chain_mol_types[c] == MolType::Protein),
                    native_scores: (None, None, None),
                };
                rows.push(score_entity_pair(&ctx, &spec, legacy_ctx.as_ref())?);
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

fn compute_optional_legacy(
    ctx: &ScoringContext<'_>,
    spec: &EntityPairSpec<'_>,
    ipsae_source: IpsaeSource,
    legacy_ctx: Option<&LegacyContext>,
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let Some(legacy) = legacy_ctx else {
        return (None, None, None);
    };

    let (m1, m2) = match ipsae_source {
        IpsaeSource::Ipsae21 => (spec.idx2, spec.idx1),
        IpsaeSource::Ipsae12 | IpsaeSource::NotApplicable => (spec.idx1, spec.idx2),
    };

    let (pdockq, pdockq2) = if spec.is_protein_protein {
        let (p1, p2) = compute_pdockq_from_coords(
            m1,
            m2,
            &legacy.coords,
            &legacy.plddt,
            ctx.pae,
            ctx.n,
            ctx.params.pdockq_cutoff,
        );
        (Some(p1), Some(p2))
    } else {
        (None, None)
    };

    let lis = Some(compute_lis(m1, m2, ctx.pae, ctx.n, ctx.params.pae_cutoff));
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
