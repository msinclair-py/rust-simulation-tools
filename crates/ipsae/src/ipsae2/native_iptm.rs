//! Native pairwise ipTM extraction across cofolding predictor formats.
//!
//! Matches `DunbrackLab/IPSAE2` (`native_iptm.py`):
//! - AlphaFold 3 / Protenix: `chain_pair_iptm` 2D matrix
//! - Boltz-1 / Boltz-2: `pair_chains_iptm` nested numeric dict (`[scored][aligned]`, intentionally swapped)
//! - Chai-1: `per_chain_pair_iptm` array (including shape `(1, N, N)`)
//! - OpenFold3: `chain_pair_iptm` dict with `"(A, B)"` keys
//! - Promera: `iptm` dict with `"A_B"` or `"A-B"` keys
//! - ESMFold2: `pair_chains_iptm` 2D matrix
//! - AlphaFold 2 / ColabFold: scalar `iptm` (applied only to 2-chain dimers)

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use flate2::read::GzDecoder;
use serde_json::Value;

use super::npy::{read_npz_file, NpyArray};

pub const PAIR_IPTM_KEYS: &[&str] = &[
    "chain_pair_iptm",
    "pair_chains_iptm",
    "per_chain_pair_iptm",
    "iptm",
];

/// A single directed native ipTM entry (`chain_i` aligned, `chain_j` scored).
#[derive(Debug, Clone)]
pub struct NativePairEntry {
    pub chain_i: String,
    pub chain_j: String,
    pub native_iptm: f64,
    pub directional: bool,
}

/// Collection of native pairwise ipTM scores parsed from a confidence or PAE file.
#[derive(Debug, Clone, Default)]
pub struct NativeConfidences {
    pub entries: Vec<NativePairEntry>,
    pub plddt: Option<Vec<f64>>,
}

impl NativeConfidences {
    /// Build a `NativeConfidences` from an explicit `(chain_i, chain_j) -> iptm` map.
    pub fn from_pair_map(map: &HashMap<(String, String), f64>) -> Self {
        let mut directional = false;
        for ((ci, cj), &v) in map {
            if let Some(&rev) = map.get(&(cj.clone(), ci.clone())) {
                if !approx_eq(v, rev) {
                    directional = true;
                }
            } else {
                directional = true;
            }
        }
        let entries = map
            .iter()
            .filter(|((ci, cj), &v)| ci != cj && v.is_finite())
            .map(|((ci, cj), &v)| NativePairEntry {
                chain_i: ci.clone(),
                chain_j: cj.clone(),
                native_iptm: v,
                directional,
            })
            .collect();
        Self {
            entries,
            plddt: None,
        }
    }

    /// Look up `(iptm, native_iptm12, native_iptm21)` for an unordered chain pair.
    ///
    /// Matches `DunbrackLab/IPSAE2` (`scores.py::native_pair`): never invents
    /// directional scores from symmetric matrices.
    pub fn lookup(&self, chain1: &str, chain2: &str) -> (Option<f64>, Option<f64>, Option<f64>) {
        let matching: Vec<&NativePairEntry> = self
            .entries
            .iter()
            .filter(|e| {
                (e.chain_i == chain1 && e.chain_j == chain2)
                    || (e.chain_i == chain2 && e.chain_j == chain1)
            })
            .collect();
        if matching.is_empty() {
            return (None, None, None);
        }
        let max_val = matching
            .iter()
            .map(|e| e.native_iptm)
            .fold(f64::NEG_INFINITY, f64::max);
        let val = if max_val.is_finite() {
            Some(max_val)
        } else {
            None
        };
        if !matching.iter().any(|e| e.directional) {
            return (val, None, None);
        }
        let v12 = matching
            .iter()
            .find(|e| e.chain_i == chain1 && e.chain_j == chain2)
            .map(|e| e.native_iptm);
        let v21 = matching
            .iter()
            .find(|e| e.chain_i == chain2 && e.chain_j == chain1)
            .map(|e| e.native_iptm);
        (val, v12, v21)
    }
}

/// Embedded confidence payload extracted while reading a PAE file (avoids re-parsing).
#[derive(Debug, Clone)]
pub enum EmbeddedConfidence {
    Json(serde_json::Map<String, Value>),
    Npz(HashMap<String, NpyArray>),
}

/// Read native confidences from a file (`.json`, `.json.gz`, `.npz`) or embedded payload.
pub fn read_native_confidences(
    path: Option<&Path>,
    chain_ids: &[String],
    embedded: Option<&EmbeddedConfidence>,
) -> Result<NativeConfidences, String> {
    if let Some(p) = path {
        let lower = p.to_string_lossy().to_ascii_lowercase();
        if lower.ends_with(".npz") {
            let arrays = read_npz_file(p)?;
            return extract_from_npz(&arrays, chain_ids);
        } else if lower.ends_with(".json") || lower.ends_with(".json.gz") {
            let obj = read_json_object(p)?;
            return extract_from_json(&obj, chain_ids);
        } else {
            return Err(format!(
                "Confidence file must be .json, .json.gz, or .npz: {}",
                p.display()
            ));
        }
    }

    match embedded {
        Some(EmbeddedConfidence::Json(obj)) => extract_from_json(obj, chain_ids),
        Some(EmbeddedConfidence::Npz(arrays)) => extract_from_npz(arrays, chain_ids),
        None => Ok(NativeConfidences::default()),
    }
}

pub(crate) fn read_json_object(path: &Path) -> Result<serde_json::Map<String, Value>, String> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let content = if lower.ends_with(".gz") {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("Failed to open '{}': {}", path.display(), e))?;
        let mut decoder = GzDecoder::new(file);
        let mut s = String::new();
        decoder
            .read_to_string(&mut s)
            .map_err(|e| format!("Failed to decompress '{}': {}", path.display(), e))?;
        s
    } else {
        std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read '{}': {}", path.display(), e))?
    };

    let val: Value = serde_json::from_str(&content)
        .map_err(|e| format!("Failed to parse JSON '{}': {}", path.display(), e))?;
    match val {
        Value::Object(map) => Ok(map),
        Value::Array(mut arr) if arr.len() == 1 => match arr.pop().unwrap() {
            Value::Object(map) => Ok(map),
            _ => Err(format!(
                "Expected JSON object inside single-element list in '{}'",
                path.display()
            )),
        },
        _ => Err(format!(
            "Expected JSON dictionary (or one-element list) in '{}'",
            path.display()
        )),
    }
}

fn extract_from_json(
    obj: &serde_json::Map<String, Value>,
    chain_ids: &[String],
) -> Result<NativeConfidences, String> {
    let plddt = obj.get("plddt").and_then(json_to_f64_vec);

    for &key in PAIR_IPTM_KEYS {
        let Some(val) = obj.get(key) else {
            continue;
        };

        // Ignore scalar overall ipTM in the first pass (handled for dimers below).
        if key == "iptm" && !val.is_object() {
            if val.is_number() {
                continue;
            }
            if let Some(arr) = val.as_array() {
                if arr.len() <= 1 && !arr.first().is_some_and(|v| v.is_array()) {
                    continue;
                }
            }
        }

        if let Some(map) = val.as_object() {
            if !map.is_empty() && map.keys().all(|k| k.chars().all(|c| c.is_ascii_digit())) {
                if key == "pair_chains_iptm" {
                    let entries = boltz_nested_pair_entries(map, chain_ids)?;
                    return Ok(NativeConfidences { entries, plddt });
                } else {
                    let mat = nested_index_dict_to_matrix(map, chain_ids.len())?;
                    let entries = matrix_to_entries(&mat, chain_ids.len(), chain_ids, key)?;
                    return Ok(NativeConfidences { entries, plddt });
                }
            }

            // OpenFold3 "(A, B)" or Promera "A_B" / "A-B" pair dictionaries.
            let mut entries = Vec::new();
            for (pair_label, score_val) in map {
                let Some((ci, cj)) = parse_pair_key(pair_label) else {
                    continue;
                };
                let Some(score) = score_val.as_f64() else {
                    continue;
                };
                entries.push(NativePairEntry {
                    chain_i: ci.clone(),
                    chain_j: cj.clone(),
                    native_iptm: score,
                    directional: false,
                });
                entries.push(NativePairEntry {
                    chain_i: cj,
                    chain_j: ci,
                    native_iptm: score,
                    directional: false,
                });
            }
            if !entries.is_empty() {
                return Ok(NativeConfidences { entries, plddt });
            }
            continue;
        }

        if let Some((mat, n)) = json_to_square_matrix(val)? {
            let entries = matrix_to_entries(&mat, n, chain_ids, key)?;
            return Ok(NativeConfidences { entries, plddt });
        }
    }

    // AF2 / ColabFold scalar overall ipTM: valid only for 2-chain dimers.
    if chain_ids.len() == 2 {
        if let Some(raw) = obj.get("iptm") {
            let scalar = raw.as_f64().or_else(|| {
                raw.as_array()
                    .filter(|a| a.len() == 1)
                    .and_then(|a| a[0].as_f64())
            });
            if let Some(v) = scalar.filter(|v| v.is_finite()) {
                return Ok(NativeConfidences {
                    entries: vec![
                        NativePairEntry {
                            chain_i: chain_ids[0].clone(),
                            chain_j: chain_ids[1].clone(),
                            native_iptm: v,
                            directional: false,
                        },
                        NativePairEntry {
                            chain_i: chain_ids[1].clone(),
                            chain_j: chain_ids[0].clone(),
                            native_iptm: v,
                            directional: false,
                        },
                    ],
                    plddt,
                });
            }
        }
    }

    Ok(NativeConfidences {
        entries: Vec::new(),
        plddt,
    })
}

fn extract_from_npz(
    arrays: &HashMap<String, NpyArray>,
    chain_ids: &[String],
) -> Result<NativeConfidences, String> {
    let plddt = arrays.get("plddt").and_then(|a| a.as_f64_vec().ok());

    for &key in PAIR_IPTM_KEYS {
        let Some(arr) = arrays.get(key) else {
            continue;
        };
        let squeezed: Vec<usize> = arr.shape.iter().copied().filter(|&d| d != 1).collect();
        if key == "iptm" && squeezed.len() < 2 {
            continue;
        }
        if squeezed.len() == 2 {
            if squeezed[0] != squeezed[1] {
                return Err(format!(
                    "{} must reduce to a square matrix; got shape {:?}",
                    key, arr.shape
                ));
            }
            let vals = arr.as_f64_vec()?;
            let entries = matrix_to_entries(&vals, squeezed[0], chain_ids, key)?;
            return Ok(NativeConfidences { entries, plddt });
        }
    }

    if chain_ids.len() == 2 {
        if let Some(arr) = arrays.get("iptm") {
            if arr.len() == 1 {
                if let Ok(vals) = arr.as_f64_vec() {
                    let v = vals[0];
                    if v.is_finite() {
                        return Ok(NativeConfidences {
                            entries: vec![
                                NativePairEntry {
                                    chain_i: chain_ids[0].clone(),
                                    chain_j: chain_ids[1].clone(),
                                    native_iptm: v,
                                    directional: false,
                                },
                                NativePairEntry {
                                    chain_i: chain_ids[1].clone(),
                                    chain_j: chain_ids[0].clone(),
                                    native_iptm: v,
                                    directional: false,
                                },
                            ],
                            plddt,
                        });
                    }
                }
            }
        }
    }

    Ok(NativeConfidences {
        entries: Vec::new(),
        plddt,
    })
}

fn boltz_nested_pair_entries(
    map: &serde_json::Map<String, Value>,
    chain_ids: &[String],
) -> Result<Vec<NativePairEntry>, String> {
    let mut entries = Vec::new();
    for (scored_key, row_val) in map {
        let scored_idx: usize = scored_key
            .parse()
            .map_err(|_| format!("Invalid Boltz chain index '{}'", scored_key))?;
        if scored_idx >= chain_ids.len() {
            return Err(format!("Boltz chain index out of range: {}", scored_idx));
        }
        let row = row_val
            .as_object()
            .ok_or_else(|| "Expected nested dictionary for pair_chains_iptm".to_string())?;
        for (aligned_key, score_val) in row {
            let aligned_idx: usize = aligned_key
                .parse()
                .map_err(|_| format!("Invalid Boltz chain index '{}'", aligned_key))?;
            if aligned_idx >= chain_ids.len() {
                return Err(format!("Boltz chain index out of range: {}", aligned_idx));
            }
            if scored_idx == aligned_idx {
                continue;
            }
            let score = score_val
                .as_f64()
                .ok_or_else(|| "Expected numeric score in pair_chains_iptm".to_string())?;
            // Intentionally swapped: Boltz stores [scored][aligned], ipSAE uses (aligned, scored).
            entries.push(NativePairEntry {
                chain_i: chain_ids[aligned_idx].clone(),
                chain_j: chain_ids[scored_idx].clone(),
                native_iptm: score,
                directional: true,
            });
        }
    }
    Ok(entries)
}

fn nested_index_dict_to_matrix(
    map: &serde_json::Map<String, Value>,
    n_chains: usize,
) -> Result<Vec<f64>, String> {
    let mut mat = vec![f64::NAN; n_chains * n_chains];
    for (i_key, row_val) in map {
        let i: usize = i_key
            .parse()
            .map_err(|_| format!("Invalid matrix index '{}'", i_key))?;
        let row = row_val
            .as_object()
            .ok_or_else(|| "Expected nested dictionary for pairwise ipTM".to_string())?;
        for (j_key, score_val) in row {
            let j: usize = j_key
                .parse()
                .map_err(|_| format!("Invalid matrix index '{}'", j_key))?;
            if i < n_chains && j < n_chains {
                if let Some(s) = score_val.as_f64() {
                    mat[i * n_chains + j] = s;
                }
            }
        }
    }
    Ok(mat)
}

fn matrix_to_entries(
    mat: &[f64],
    n: usize,
    chain_ids: &[String],
    source_key: &str,
) -> Result<Vec<NativePairEntry>, String> {
    if n != chain_ids.len() {
        return Err(format!(
            "{} has {} chains, but coordinates have {} chains: {:?}",
            source_key,
            n,
            chain_ids.len(),
            chain_ids
        ));
    }

    let mut symmetric = true;
    'outer: for i in 0..n {
        for j in (i + 1)..n {
            let a = mat[i * n + j];
            let b = mat[j * n + i];
            if !(a.is_nan() && b.is_nan()) && !approx_eq(a, b) {
                symmetric = false;
                break 'outer;
            }
        }
    }

    let mut entries = Vec::new();
    for (i, chain_i) in chain_ids.iter().enumerate() {
        for (j, chain_j) in chain_ids.iter().enumerate() {
            if i == j {
                continue;
            }
            let val = mat[i * n + j];
            if val.is_nan() {
                continue;
            }
            entries.push(NativePairEntry {
                chain_i: chain_i.clone(),
                chain_j: chain_j.clone(),
                native_iptm: val,
                directional: !symmetric,
            });
        }
    }
    Ok(entries)
}

fn approx_eq(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-8 + 1e-6 * b.abs()
}

fn parse_pair_key(key: &str) -> Option<(String, String)> {
    let s = key.trim();
    if s.starts_with('(') && s.ends_with(')') {
        let inner = &s[1..s.len() - 1];
        let mut parts = inner.split(',');
        let left = parts.next()?.trim();
        let right = parts.next()?.trim();
        if parts.next().is_none() && !left.is_empty() && !right.is_empty() {
            return Some((left.to_string(), right.to_string()));
        }
    }
    for sep in ['_', '-'] {
        if let Some((left, right)) = s.split_once(sep) {
            let l = left.trim();
            let r = right.trim();
            if !l.is_empty() && !r.is_empty() {
                return Some((l.to_string(), r.to_string()));
            }
        }
    }
    None
}

fn json_to_f64_vec(val: &Value) -> Option<Vec<f64>> {
    let arr = val.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_f64()?);
    }
    Some(out)
}

fn json_to_square_matrix(val: &Value) -> Result<Option<(Vec<f64>, usize)>, String> {
    let Some(outer) = val.as_array() else {
        return Ok(None);
    };
    // Squeeze leading 1-dim (e.g. Chai-1 shape (1, N, N))
    let rows = if outer.len() == 1
        && outer[0]
            .as_array()
            .is_some_and(|r| r.first().is_some_and(|c| c.is_array()))
    {
        outer[0].as_array().unwrap()
    } else {
        outer
    };
    if rows.is_empty() || !rows[0].is_array() {
        return Ok(None);
    }
    let n = rows.len();
    let mut flat = Vec::with_capacity(n * n);
    for row in rows {
        let cols = row
            .as_array()
            .ok_or_else(|| "Expected 2D array for pairwise ipTM matrix".to_string())?;
        if cols.len() != n {
            return Err(format!(
                "Pairwise ipTM matrix must be square; got {}x{}",
                n,
                cols.len()
            ));
        }
        for cell in cols {
            flat.push(cell.as_f64().unwrap_or(f64::NAN));
        }
    }
    Ok(Some((flat, n)))
}
