#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;

use rayon::prelude::*;

use crate::{ChainPairScore, ChainType, IpsaeResult, ScoringParams, Structure};

/// Minimum pairwise work (`sum(|mask1| * |mask2|)`) before dispatching v1 chain pairs to Rayon.
const V1_RAYON_WORK_THRESHOLD: usize = 100_000;

pub fn compute_ipsae_scores(
    structure: &Structure,
    plddt: &[f64],
    pae: &[f64],
    params: &ScoringParams,
) -> Result<IpsaeResult, String> {
    compute_ipsae_scores_slices(
        &structure.coords,
        &structure.chains,
        &structure.chain_types,
        plddt,
        pae,
        params,
    )
}

pub(crate) fn compute_ipsae_scores_slices(
    coords: &[[f64; 3]],
    chains: &[String],
    chain_types: &HashMap<String, ChainType>,
    plddt: &[f64],
    pae: &[f64],
    params: &ScoringParams,
) -> Result<IpsaeResult, String> {
    let n = coords.len();

    if chains.len() != n {
        return Err(format!(
            "Chains length ({}) does not match number of coordinates ({})",
            chains.len(),
            n
        ));
    }
    if plddt.len() != n {
        return Err(format!(
            "pLDDT length ({}) does not match number of residues ({})",
            plddt.len(),
            n
        ));
    }
    let expected_pae = n
        .checked_mul(n)
        .ok_or_else(|| format!("Number of residues ({}) overflows PAE matrix size", n))?;
    if pae.len() != expected_pae {
        return Err(format!(
            "PAE length ({}) does not match N*N ({})",
            pae.len(),
            expected_pae
        ));
    }

    // Get unique chains preserving order, and build per-chain masks in one pass
    let mut unique_chains: Vec<&str> = Vec::new();
    let mut chain_to_idx: HashMap<&str, usize> = HashMap::new();
    let mut chain_masks: Vec<Vec<usize>> = Vec::new();
    for (i, c) in chains.iter().enumerate() {
        let idx = *chain_to_idx.entry(c.as_str()).or_insert_with(|| {
            let next = unique_chains.len();
            unique_chains.push(c.as_str());
            chain_masks.push(Vec::new());
            next
        });
        chain_masks[idx].push(i);
    }

    if unique_chains.len() < 2 {
        return Ok(IpsaeResult {
            directed_pairs: Vec::new(),
            max_pairs: Vec::new(),
        });
    }

    // Generate directed pairs (permutations of 2)
    let mut chain_pairs: Vec<(usize, usize)> =
        Vec::with_capacity(unique_chains.len() * (unique_chains.len() - 1));
    let mut total_work = 0usize;
    for i in 0..unique_chains.len() {
        for j in 0..unique_chains.len() {
            if i != j {
                chain_pairs.push((i, j));
                total_work = total_work.saturating_add(chain_masks[i].len() * chain_masks[j].len());
            }
        }
    }

    let score_pair = |&(i1, i2): &(usize, usize)| {
        let c1 = unique_chains[i1];
        let c2 = unique_chains[i2];
        let mask1 = &chain_masks[i1];
        let mask2 = &chain_masks[i2];

        let (pdockq, pdockq2) =
            compute_pdockq_from_coords(mask1, mask2, coords, plddt, pae, n, params.pdockq_cutoff);
        let lis = compute_lis(mask1, mask2, pae, n, params.pae_cutoff);
        let (iptm, ipsae) =
            compute_iptm_ipsae(mask1, mask2, pae, n, chain_types, c1, c2, params.pae_cutoff);

        ChainPairScore {
            chain1: c1.to_string(),
            chain2: c2.to_string(),
            pdockq,
            pdockq2,
            lis,
            iptm,
            ipsae,
        }
    };

    let directed_pairs: Vec<ChainPairScore> =
        if chain_pairs.len() > 1 && total_work >= V1_RAYON_WORK_THRESHOLD {
            chain_pairs.par_iter().map(score_pair).collect()
        } else {
            chain_pairs.iter().map(score_pair).collect()
        };

    let max_pairs = extract_max_pairs(&directed_pairs);

    Ok(IpsaeResult {
        directed_pairs,
        max_pairs,
    })
}

pub(crate) fn compute_pdockq_from_coords(
    mask1: &[usize],
    mask2: &[usize],
    coords: &[[f64; 3]],
    plddt: &[f64],
    pae: &[f64],
    n: usize,
    cutoff: f64,
) -> (f64, f64) {
    let cutoff_sq = cutoff * cutoff;
    let mut n_contacts = 0u64;
    let mut c1_has_contact = vec![false; mask1.len()];
    let mut c2_has_contact = vec![false; mask2.len()];
    let mut ptm_sum = 0.0_f64;

    for (mi, &i) in mask1.iter().enumerate() {
        let ci = coords[i];
        let row = &pae[i * n..(i + 1) * n];
        let mut hit_i = false;
        for (mj, &j) in mask2.iter().enumerate() {
            let cj = coords[j];
            let dx = ci[0] - cj[0];
            let dy = ci[1] - cj[1];
            let dz = ci[2] - cj[2];
            if dx * dx + dy * dy + dz * dz <= cutoff_sq {
                n_contacts += 1;
                hit_i = true;
                c2_has_contact[mj] = true;
                let ratio = row[j] * 0.1; // d0 = 10.0
                ptm_sum += 1.0 / (1.0 + ratio * ratio);
            }
        }
        if hit_i {
            c1_has_contact[mi] = true;
        }
    }

    if n_contacts == 0 {
        return (0.0, 0.0);
    }

    // Mean pLDDT of contacting residues
    let mut plddt_sum = 0.0;
    let mut plddt_count = 0usize;
    for (mi, &i) in mask1.iter().enumerate() {
        if c1_has_contact[mi] {
            plddt_sum += plddt[i];
            plddt_count += 1;
        }
    }
    for (mj, &j) in mask2.iter().enumerate() {
        if c2_has_contact[mj] {
            plddt_sum += plddt[j];
            plddt_count += 1;
        }
    }
    let mean_plddt = plddt_sum / plddt_count as f64;

    // pDockQ
    let x = mean_plddt * (n_contacts as f64).log10();
    let pdockq = pdockq_sigmoid(x);

    // pDockQ2: pTM of PAE at contact positions with d0=10
    let mean_ptm = ptm_sum / n_contacts as f64;
    let x2 = mean_plddt * mean_ptm;
    let pdockq2 = pdockq2_sigmoid(x2);

    (pdockq, pdockq2)
}

pub(crate) fn compute_lis(
    mask1: &[usize],
    mask2: &[usize],
    pae: &[f64],
    n: usize,
    cutoff: f64,
) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;

    for &i in mask1 {
        let row = &pae[i * n..(i + 1) * n];
        for &j in mask2 {
            let val = row[j];
            if val < cutoff {
                sum += cutoff - val;
                count += 1;
            }
        }
    }

    if count == 0 {
        0.0
    } else {
        sum / (count as f64 * cutoff)
    }
}

fn compute_iptm_ipsae(
    mask1: &[usize],
    mask2: &[usize],
    pae: &[f64],
    n: usize,
    chain_types: &HashMap<String, ChainType>,
    chain1: &str,
    chain2: &str,
    pae_cutoff: f64,
) -> (f64, f64) {
    let pair_type = if chain_types.get(chain1) == Some(&ChainType::NucleicAcid)
        || chain_types.get(chain2) == Some(&ChainType::NucleicAcid)
    {
        ChainType::NucleicAcid
    } else {
        ChainType::Protein
    };

    let l = mask1.len() + mask2.len();
    let d0 = compute_d0(l, pair_type);
    let inv_d0 = 1.0 / d0;

    if mask2.is_empty() {
        return (0.0, 0.0);
    }

    // Single row-major pass for both ipTM (row means) and ipSAE (column means where pae < cutoff)
    let inv_m2 = 1.0 / mask2.len() as f64;
    let mut max_iptm = 0.0_f64;
    let mut col_sum = vec![0.0_f64; mask2.len()];
    let mut col_count = vec![0usize; mask2.len()];

    for &i in mask1 {
        let row = &pae[i * n..(i + 1) * n];
        let mut row_sum = 0.0;
        for (mj, &j) in mask2.iter().enumerate() {
            let pae_val = row[j];
            let ratio = pae_val * inv_d0;
            let ptm = 1.0 / (1.0 + ratio * ratio);
            row_sum += ptm;
            if pae_val < pae_cutoff {
                col_sum[mj] += ptm;
                col_count[mj] += 1;
            }
        }
        let row_mean = row_sum * inv_m2;
        if row_mean > max_iptm {
            max_iptm = row_mean;
        }
    }

    let mut max_ipsae = 0.0_f64;
    for mj in 0..mask2.len() {
        let c = col_count[mj];
        if c > 0 {
            let col_mean = col_sum[mj] / c as f64;
            if col_mean > max_ipsae {
                max_ipsae = col_mean;
            }
        }
    }

    (max_iptm, max_ipsae)
}

fn extract_max_pairs(directed: &[ChainPairScore]) -> Vec<ChainPairScore> {
    let mut best: HashMap<(String, String), &ChainPairScore> = HashMap::new();

    for score in directed {
        let key = if score.chain1 < score.chain2 {
            (score.chain1.clone(), score.chain2.clone())
        } else {
            (score.chain2.clone(), score.chain1.clone())
        };

        let entry = best.entry(key).or_insert(score);
        if score.ipsae > entry.ipsae {
            *entry = score;
        }
    }

    best.into_values().cloned().collect()
}

#[inline]
pub fn compute_ptm_value(pae: f64, d0: f64) -> f64 {
    1.0 / (1.0 + (pae / d0).powi(2))
}

pub fn compute_d0(l: usize, chain_type: ChainType) -> f64 {
    let l = l.max(27) as f64;
    let min_val = match chain_type {
        ChainType::Protein => 1.0,
        ChainType::NucleicAcid => 2.0,
    };
    (1.24 * (l - 15.0).cbrt() - 1.8).max(min_val)
}

fn pdockq_sigmoid(x: f64) -> f64 {
    0.724 / (1.0 + (-0.052 * (x - 152.611)).exp()) + 0.018
}

fn pdockq2_sigmoid(x: f64) -> f64 {
    1.31 / (1.0 + (-0.075 * (x - 84.733)).exp()) + 0.005
}

#[cfg(test)]
#[allow(clippy::identity_op, clippy::erasing_op)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_d0_protein() {
        // L=27: d0 = max(1.0, 1.24 * (12)^(1/3) - 1.8)
        let d0 = compute_d0(27, ChainType::Protein);
        let expected = 1.24 * 12.0_f64.cbrt() - 1.8;
        assert!((d0 - expected).abs() < 1e-10);
        assert!(d0 > 1.0);
    }

    #[test]
    fn test_compute_d0_protein_small_l() {
        // L < 27 should be clamped to 27
        let d0_small = compute_d0(10, ChainType::Protein);
        let d0_27 = compute_d0(27, ChainType::Protein);
        assert!((d0_small - d0_27).abs() < 1e-10);
    }

    #[test]
    fn test_compute_d0_nucleic_acid() {
        let d0 = compute_d0(27, ChainType::NucleicAcid);
        // min_val=2.0 for nucleic acid, formula gives ~1.04 which is < 2.0
        assert!((d0 - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_compute_d0_large_l() {
        let d0 = compute_d0(100, ChainType::Protein);
        let expected = 1.24 * 85.0_f64.cbrt() - 1.8;
        assert!((d0 - expected).abs() < 1e-10);
    }

    #[test]
    fn test_ptm_value() {
        // pTM(0, d0) = 1.0
        assert!((compute_ptm_value(0.0, 5.0) - 1.0).abs() < 1e-10);

        // pTM(d0, d0) = 0.5
        assert!((compute_ptm_value(5.0, 5.0) - 0.5).abs() < 1e-10);

        // pTM(10, 5) = 1/(1+(10/5)^2) = 1/(1+4) = 0.2
        assert!((compute_ptm_value(10.0, 5.0) - 0.2).abs() < 1e-10);
    }

    #[test]
    fn test_pdockq_sigmoid() {
        // At x=152.611, sigmoid midpoint: 0.724/2 + 0.018 = 0.38
        let val = pdockq_sigmoid(152.611);
        assert!((val - 0.38).abs() < 1e-6);
    }

    #[test]
    fn test_pdockq2_sigmoid() {
        // At x=84.733, sigmoid midpoint: 1.31/2 + 0.005 = 0.66
        let val = pdockq2_sigmoid(84.733);
        assert!((val - 0.66).abs() < 1e-6);
    }

    #[test]
    fn test_pdockq_from_coords_boundary() {
        let coords = vec![[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 5.01]];
        let plddt = vec![90.0, 85.0, 80.0];
        let pae = vec![0.0; 9];
        // Distance 0->1 is exactly 5.0 (<= 5.0); 0->2 is 5.01 (> 5.0)
        let (p1, p2) = compute_pdockq_from_coords(&[0], &[1, 2], &coords, &plddt, &pae, 3, 5.0);
        assert!(p1 > 0.0);
        assert!(p2 > 0.0);
        let (p1_only, p2_only) =
            compute_pdockq_from_coords(&[0], &[1], &coords, &plddt, &pae, 3, 5.0);
        assert!((p1 - p1_only).abs() < 1e-12);
        assert!((p2 - p2_only).abs() < 1e-12);
    }

    #[test]
    fn test_lis_known_values() {
        // 2 residues in chain1 (indices 0,1), 2 in chain2 (indices 2,3)
        // PAE matrix (4x4):
        let n = 4;
        let mut pae = vec![0.0; n * n];
        // PAE[0,2] = 6.0, PAE[0,3] = 15.0 (above cutoff)
        // PAE[1,2] = 3.0, PAE[1,3] = 9.0
        pae[0 * n + 2] = 6.0;
        pae[0 * n + 3] = 15.0;
        pae[1 * n + 2] = 3.0;
        pae[1 * n + 3] = 9.0;

        let mask1 = vec![0, 1];
        let mask2 = vec![2, 3];
        let cutoff = 12.0;

        let lis = compute_lis(&mask1, &mask2, &pae, n, cutoff);
        // Valid: (6, 3, 9). Scores: (6/12, 9/12, 3/12) = (0.5, 0.75, 0.25)
        // Mean = 1.5 / 3 = 0.5
        assert!((lis - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_zero_contacts() {
        // All distances > cutoff
        let mask1 = vec![0];
        let mask2 = vec![1];
        let n = 2;
        let coords = vec![[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]];
        let plddt = vec![90.0, 85.0];
        let pae = vec![0.0; 4];

        let (pdockq, pdockq2) =
            compute_pdockq_from_coords(&mask1, &mask2, &coords, &plddt, &pae, n, 8.0);
        assert!((pdockq).abs() < 1e-10);
        assert!((pdockq2).abs() < 1e-10);
    }

    #[test]
    fn test_single_chain_no_pairs() {
        let structure = Structure {
            coords: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            chains: vec!["A".into(), "A".into()],
            chain_types: [("A".into(), ChainType::Protein)].into(),
        };
        let plddt = vec![90.0, 85.0];
        let pae = vec![0.0; 4];
        let params = ScoringParams::default();

        let result = compute_ipsae_scores(&structure, &plddt, &pae, &params).unwrap();
        assert!(result.directed_pairs.is_empty());
        assert!(result.max_pairs.is_empty());
    }

    #[test]
    fn test_full_pipeline_two_chains() {
        // Chain A: residues 0,1 at (0,0,0) and (3,0,0)
        // Chain B: residues 2,3 at (6,0,0) and (9,0,0)
        let structure = Structure {
            coords: vec![
                [0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [6.0, 0.0, 0.0],
                [9.0, 0.0, 0.0],
            ],
            chains: vec!["A".into(), "A".into(), "B".into(), "B".into()],
            chain_types: [
                ("A".into(), ChainType::Protein),
                ("B".into(), ChainType::Protein),
            ]
            .into(),
        };

        let plddt = vec![90.0, 85.0, 80.0, 75.0];
        // PAE: low for nearby, high for far
        let n = 4;
        let mut pae = vec![10.0; n * n];
        // Set diagonal to 0
        for i in 0..n {
            pae[i * n + i] = 0.0;
        }
        // Set interface PAE values
        pae[1 * n + 2] = 3.0; // A[1] -> B[2]: close, low PAE
        pae[2 * n + 1] = 3.5;

        let params = ScoringParams::default();
        let result = compute_ipsae_scores(&structure, &plddt, &pae, &params).unwrap();

        // Should have 2 directed pairs: A->B, B->A
        assert_eq!(result.directed_pairs.len(), 2);
        // Should have 1 max pair
        assert_eq!(result.max_pairs.len(), 1);

        // All scores should be finite
        for pair in &result.directed_pairs {
            assert!(pair.pdockq.is_finite());
            assert!(pair.pdockq2.is_finite());
            assert!(pair.lis.is_finite());
            assert!(pair.iptm.is_finite());
            assert!(pair.ipsae.is_finite());
        }

        // Distance from A[1] to B[2] = 3.0, which is < 8.0, so there are contacts
        // pDockQ should be > 0
        let ab = result
            .directed_pairs
            .iter()
            .find(|p| p.chain1 == "A" && p.chain2 == "B")
            .unwrap();
        assert!(ab.pdockq > 0.0);
        assert!(ab.pdockq2 > 0.0);

        // LIS should be > 0 (we have PAE values < 12 in the interface)
        assert!(ab.lis > 0.0);
    }
}
