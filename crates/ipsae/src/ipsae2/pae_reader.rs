//! Predictor PAE matrix readers (`.json`, `.json.gz`, `.npz`, `.npy`).
//!
//! Supports AlphaFold 3, Boltz-1/2, ColabFold/AF2 (including single-element JSON lists),
//! Chai-1, and Protenix outputs, extracting embedded confidence metadata in one pass.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use flate2::read::GzDecoder;
use serde_json::Value;

use super::native_iptm::{read_json_object, EmbeddedConfidence, PAIR_IPTM_KEYS};
use super::npy::{read_npy_file, read_npz_file, NpyArray};

const PAE_KEYS: &[&str] = &["pae", "token_pair_pae", "predicted_aligned_error"];

/// Metadata extracted alongside a PAE matrix.
#[derive(Debug, Clone, Default)]
pub struct PaeMetadata {
    pub token_chain_ids: Option<Vec<String>>,
    pub token_asym_id: Option<Vec<String>>,
    pub token_has_frame: Option<Vec<bool>>,
    pub atom_to_token_idx: Option<Vec<usize>>,
    pub plddt: Option<Vec<f64>>,
    pub embedded_confidence: Option<EmbeddedConfidence>,
}

/// Parsed square PAE matrix (row-major `n * n`) and optional metadata.
#[derive(Debug, Clone)]
pub struct PaeData {
    pub pae: Vec<f64>,
    pub n: usize,
    pub metadata: PaeMetadata,
}

/// Read a UTF-8 text file, transparently decompressing `.gz` files.
pub(crate) fn read_text_maybe_gz(path: &Path) -> Result<String, String> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if lower.ends_with(".gz") {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("Failed to open '{}': {}", path.display(), e))?;
        let mut decoder = GzDecoder::new(file);
        let mut s = String::new();
        decoder
            .read_to_string(&mut s)
            .map_err(|e| format!("Failed to decompress '{}': {}", path.display(), e))?;
        Ok(s)
    } else {
        std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read '{}': {}", path.display(), e))
    }
}

/// Read a PAE matrix from `.json`, `.json.gz`, `.npz`, or `.npy`.
pub fn read_pae(path: &Path) -> Result<PaeData, String> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if lower.ends_with(".npy") {
        let arr = read_npy_file(path)?;
        let (pae, n) = extract_square_npy(&arr)?;
        return Ok(PaeData {
            pae,
            n,
            metadata: PaeMetadata::default(),
        });
    }

    if lower.ends_with(".npz") {
        let arrays = read_npz_file(path)?;
        let pae_key = PAE_KEYS
            .iter()
            .copied()
            .find(|&k| arrays.contains_key(k))
            .ok_or_else(|| {
                let mut keys: Vec<&String> = arrays.keys().collect();
                keys.sort();
                format!(
                    "No PAE array found in '{}'. Keys: {:?}",
                    path.display(),
                    keys
                )
            })?;
        let (pae, n) = extract_square_npy(&arrays[pae_key])?;
        let metadata = extract_npz_metadata(&arrays);
        return Ok(PaeData { pae, n, metadata });
    }

    if lower.ends_with(".json") || lower.ends_with(".json.gz") {
        let obj = read_json_object(path)?;
        let pae_key = PAE_KEYS
            .iter()
            .copied()
            .find(|&k| obj.contains_key(k))
            .ok_or_else(|| {
                let keys: Vec<&String> = obj.keys().collect();
                format!(
                    "No PAE array found in '{}'. Keys: {:?}",
                    path.display(),
                    keys
                )
            })?;
        let (pae, n) = parse_json_pae_matrix(&obj[pae_key])?;
        let metadata = extract_json_metadata(&obj);
        return Ok(PaeData { pae, n, metadata });
    }

    Err(format!(
        "PAE file must be .json, .json.gz, .npz, or .npy: {}",
        path.display()
    ))
}

fn extract_square_npy(arr: &NpyArray) -> Result<(Vec<f64>, usize), String> {
    if arr.shape.len() != 2 || arr.shape[0] != arr.shape[1] || arr.shape[0] == 0 {
        return Err(format!(
            "PAE must be a nonempty square matrix; got shape {:?}",
            arr.shape
        ));
    }
    Ok((arr.as_f64_vec()?, arr.shape[0]))
}

fn first_matching<'a, V>(keys: &[&str], lookup: impl Fn(&str) -> Option<&'a V>) -> Option<&'a V> {
    keys.iter().find_map(|&k| lookup(k))
}

fn extract_npz_metadata(arrays: &HashMap<String, NpyArray>) -> PaeMetadata {
    let get_1d = |k: &str| arrays.get(k).filter(|a| a.shape.len() == 1);
    let embedded: HashMap<String, NpyArray> = PAIR_IPTM_KEYS
        .iter()
        .filter_map(|&k| arrays.get(k).map(|a| (k.to_string(), a.clone())))
        .collect();

    PaeMetadata {
        token_chain_ids: get_1d("token_chain_ids").map(NpyArray::as_string_vec),
        token_asym_id: first_matching(&["token_asym_id", "asym_id"], get_1d)
            .map(NpyArray::as_string_vec),
        token_has_frame: first_matching(&["token_has_frame", "frame_mask"], get_1d)
            .and_then(|a| a.as_bool_vec().ok()),
        atom_to_token_idx: None,
        plddt: get_1d("plddt").and_then(|a| a.as_f64_vec().ok()),
        embedded_confidence: (!embedded.is_empty()).then_some(EmbeddedConfidence::Npz(embedded)),
    }
}

fn extract_json_metadata(obj: &serde_json::Map<String, Value>) -> PaeMetadata {
    let get_arr = |k: &str| obj.get(k).and_then(|v| v.as_array());
    let embedded: serde_json::Map<String, Value> = PAIR_IPTM_KEYS
        .iter()
        .filter_map(|&k| obj.get(k).map(|v| (k.to_string(), v.clone())))
        .collect();

    PaeMetadata {
        token_chain_ids: get_arr("token_chain_ids")
            .map(|arr| arr.iter().map(json_scalar_to_string).collect()),
        token_asym_id: first_matching(&["token_asym_id", "asym_id"], get_arr)
            .map(|arr| arr.iter().map(json_scalar_to_string).collect()),
        token_has_frame: first_matching(&["token_has_frame", "frame_mask"], get_arr)
            .and_then(|arr| arr.iter().map(json_scalar_to_bool).collect()),
        atom_to_token_idx: get_arr("atom_to_token_idx")
            .and_then(|arr| arr.iter().map(|v| v.as_u64().map(|x| x as usize)).collect()),
        plddt: get_arr("plddt").and_then(|arr| arr.iter().map(Value::as_f64).collect()),
        embedded_confidence: (!embedded.is_empty()).then_some(EmbeddedConfidence::Json(embedded)),
    }
}

fn parse_json_pae_matrix(val: &Value) -> Result<(Vec<f64>, usize), String> {
    let rows = val
        .as_array()
        .ok_or_else(|| "PAE field must be a 2D JSON array".to_string())?;
    let n = rows.len();
    if n == 0 {
        return Err("PAE must be a nonempty square matrix; got (0, 0)".to_string());
    }
    let mut flat = Vec::with_capacity(n * n);
    for row in rows {
        let cols = row
            .as_array()
            .ok_or_else(|| "PAE field must be a 2D JSON array".to_string())?;
        if cols.len() != n {
            return Err(format!(
                "PAE must be a nonempty square matrix; got ({}, {})",
                n,
                cols.len()
            ));
        }
        for cell in cols {
            flat.push(cell.as_f64().unwrap_or(f64::NAN));
        }
    }
    Ok((flat, n))
}

fn json_scalar_to_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        _ => String::new(),
    }
}

fn json_scalar_to_bool(v: &Value) -> Option<bool> {
    match v {
        Value::Bool(b) => Some(*b),
        Value::Number(n) => n.as_f64().map(|x| x != 0.0),
        _ => None,
    }
}
