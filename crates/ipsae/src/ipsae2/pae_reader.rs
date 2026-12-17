//! Predictor PAE matrix readers (`.json`, `.json.gz`, `.npz`, `.npy`).
//!
//! Supports AlphaFold 3, Boltz-1/2, ColabFold/AF2 (including single-element JSON lists),
//! Chai-1, and Protenix outputs, extracting embedded confidence metadata in one pass.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use flate2::read::GzDecoder;
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

use super::native_iptm::{EmbeddedConfidence, PAIR_IPTM_KEYS};
use super::npy::{read_npy_file, read_npz_selected, NpyArray};

const PAE_KEYS: &[&str] = &["pae", "token_pair_pae", "predicted_aligned_error"];

const NPZ_WANTED_KEYS: &[&str] = &[
    "pae",
    "token_pair_pae",
    "predicted_aligned_error",
    "token_chain_ids",
    "token_asym_id",
    "asym_id",
    "token_has_frame",
    "frame_mask",
    "plddt",
    "chain_pair_iptm",
    "pair_chains_iptm",
    "per_chain_pair_iptm",
    "iptm",
];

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
        let (pae, n) = extract_square_npy_owned(arr)?;
        return Ok(PaeData {
            pae,
            n,
            metadata: PaeMetadata::default(),
        });
    }

    if lower.ends_with(".npz") {
        let (mut arrays, mut all_keys) = read_npz_selected(path, NPZ_WANTED_KEYS)?;
        let pae_key = PAE_KEYS
            .iter()
            .copied()
            .find(|&k| arrays.contains_key(k))
            .ok_or_else(|| {
                all_keys.sort();
                format!(
                    "No PAE array found in '{}'. Keys: {:?}",
                    path.display(),
                    all_keys
                )
            })?;
        let pae_arr = arrays.remove(pae_key).unwrap();
        let (pae, n) = extract_square_npy_owned(pae_arr)?;
        let metadata = extract_npz_metadata(&arrays);
        return Ok(PaeData { pae, n, metadata });
    }

    if lower.ends_with(".json") || lower.ends_with(".json.gz") {
        let file =
            File::open(path).map_err(|e| format!("Failed to open '{}': {}", path.display(), e))?;
        let buf = BufReader::with_capacity(64 * 1024, file);
        return if lower.ends_with(".gz") {
            let gz = BufReader::with_capacity(64 * 1024, GzDecoder::new(buf));
            read_pae_json_reader(gz, path)
        } else {
            read_pae_json_reader(buf, path)
        };
    }

    Err(format!(
        "PAE file must be .json, .json.gz, .npz, or .npy: {}",
        path.display()
    ))
}

fn extract_square_npy_owned(arr: NpyArray) -> Result<(Vec<f64>, usize), String> {
    if arr.shape.len() != 2 || arr.shape[0] != arr.shape[1] || arr.shape[0] == 0 {
        return Err(format!(
            "PAE must be a nonempty square matrix; got shape {:?}",
            arr.shape
        ));
    }
    let n = arr.shape[0];
    Ok((arr.into_f64_vec()?, n))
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

fn read_pae_json_reader<R: Read>(reader: R, path: &Path) -> Result<PaeData, String> {
    let mut de = serde_json::Deserializer::from_reader(reader);
    let parsed = TopLevelPaeSeed
        .deserialize(&mut de)
        .map_err(|e| format!("Failed to parse JSON '{}': {}", path.display(), e))?;
    de.end()
        .map_err(|e| format!("Failed to parse JSON '{}': {}", path.display(), e))?;

    let (pae, n) = match parsed.pae {
        Some((_, Ok(pair))) => pair,
        Some((_, Err(msg))) => return Err(msg),
        None => {
            return Err(format!(
                "No PAE array found in '{}'. Keys: {:?}",
                path.display(),
                parsed.keys
            ));
        }
    };

    let metadata = PaeMetadata {
        token_chain_ids: parsed.token_chain_ids,
        token_asym_id: parsed.token_asym_id.or(parsed.asym_id),
        token_has_frame: parsed.token_has_frame.or(parsed.frame_mask),
        atom_to_token_idx: parsed.atom_to_token_idx,
        plddt: parsed.plddt,
        embedded_confidence: (!parsed.embedded.is_empty())
            .then_some(EmbeddedConfidence::Json(parsed.embedded)),
    };

    Ok(PaeData { pae, n, metadata })
}

type PaeMatrixResult = Result<(Vec<f64>, usize), String>;

struct ParsedJsonPae {
    pae: Option<(usize, PaeMatrixResult)>,
    keys: Vec<String>,
    token_chain_ids: Option<Vec<String>>,
    token_asym_id: Option<Vec<String>>,
    asym_id: Option<Vec<String>>,
    token_has_frame: Option<Vec<bool>>,
    frame_mask: Option<Vec<bool>>,
    atom_to_token_idx: Option<Vec<usize>>,
    plddt: Option<Vec<f64>>,
    embedded: serde_json::Map<String, Value>,
}

struct TopLevelPaeSeed;

impl<'de> DeserializeSeed<'de> for TopLevelPaeSeed {
    type Value = ParsedJsonPae;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(TopLevelPaeVisitor)
    }
}

struct TopLevelPaeVisitor;

impl<'de> Visitor<'de> for TopLevelPaeVisitor {
    type Value = ParsedJsonPae;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object or single-element array containing a JSON object")
    }

    fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
        PaeObjectVisitor.visit_map(map)
    }

    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Self::Value, S::Error> {
        let first = seq.next_element_seed(PaeObjectSeed)?;
        let Some(obj) = first else {
            return Err(de::Error::custom(
                "Expected JSON dictionary (or one-element list)",
            ));
        };
        if seq.next_element::<IgnoredAny>()?.is_some() {
            return Err(de::Error::custom(
                "Expected JSON dictionary (or one-element list)",
            ));
        }
        Ok(obj)
    }
}

struct PaeObjectSeed;

impl<'de> DeserializeSeed<'de> for PaeObjectSeed {
    type Value = ParsedJsonPae;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_map(PaeObjectVisitor)
    }
}

struct PaeObjectVisitor;

impl<'de> Visitor<'de> for PaeObjectVisitor {
    type Value = ParsedJsonPae;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object with PAE matrix and optional metadata")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        let mut out = ParsedJsonPae {
            pae: None,
            keys: Vec::new(),
            token_chain_ids: None,
            token_asym_id: None,
            asym_id: None,
            token_has_frame: None,
            frame_mask: None,
            atom_to_token_idx: None,
            plddt: None,
            embedded: serde_json::Map::new(),
        };

        while let Some(key) = map.next_key::<String>()? {
            if let Some(prio) = PAE_KEYS.iter().position(|&k| k == key) {
                let take = out.pae.as_ref().is_none_or(|(p, _)| prio < *p);
                if take {
                    let res = map.next_value_seed(PaeMatrixSeed)?;
                    out.pae = Some((prio, res));
                } else {
                    let _: IgnoredAny = map.next_value()?;
                }
                out.keys.push(key);
                continue;
            }

            match key.as_str() {
                "token_chain_ids" => {
                    out.token_chain_ids = map.next_value_seed(OptStringVecSeed)?;
                }
                "token_asym_id" => {
                    out.token_asym_id = map.next_value_seed(OptStringVecSeed)?;
                }
                "asym_id" => {
                    out.asym_id = map.next_value_seed(OptStringVecSeed)?;
                }
                "token_has_frame" => {
                    out.token_has_frame = map.next_value_seed(OptBoolVecSeed)?;
                }
                "frame_mask" => {
                    out.frame_mask = map.next_value_seed(OptBoolVecSeed)?;
                }
                "atom_to_token_idx" => {
                    out.atom_to_token_idx = map.next_value_seed(OptUsizeVecSeed)?;
                }
                "plddt" => {
                    out.plddt = map.next_value_seed(OptF64VecSeed)?;
                }
                k if PAIR_IPTM_KEYS.contains(&k) => {
                    let val: Value = map.next_value()?;
                    out.embedded.insert(key.clone(), val);
                }
                _ => {
                    let _: IgnoredAny = map.next_value()?;
                }
            }
            out.keys.push(key);
        }

        Ok(out)
    }
}

/// Streams a 2D JSON array directly into a flat row-major `Vec<f64>`.
struct PaeMatrixSeed;

impl<'de> DeserializeSeed<'de> for PaeMatrixSeed {
    type Value = Result<(Vec<f64>, usize), String>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(PaeMatrixVisitor)
    }
}

struct PaeMatrixVisitor;

impl<'de> Visitor<'de> for PaeMatrixVisitor {
    type Value = Result<(Vec<f64>, usize), String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a 2D JSON array of numbers")
    }

    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Self::Value, S::Error> {
        let mut flat: Vec<f64> = Vec::new();
        let mut n_cols: Option<usize> = None;
        let mut n_rows = 0usize;
        let mut err: Option<String> = None;

        while let Some(row_res) = seq.next_element_seed(PaeRowSeed {
            flat: &mut flat,
            expected_cols: n_cols,
        })? {
            if err.is_some() {
                continue;
            }
            match row_res {
                Ok(cols) => {
                    if let Some(expected) = n_cols {
                        if cols != expected {
                            err = Some(format!(
                                "PAE must be a nonempty square matrix; got ragged row of length {} (expected {})",
                                cols, expected
                            ));
                        }
                    } else {
                        if cols == 0 {
                            err = Some(
                                "PAE must be a nonempty square matrix; got row of length 0"
                                    .to_string(),
                            );
                        } else {
                            n_cols = Some(cols);
                            if let Some(total) = cols.checked_mul(cols) {
                                flat.reserve(total.saturating_sub(flat.len()));
                            }
                        }
                    }
                    n_rows += 1;
                }
                Err(msg) => {
                    err = Some(msg);
                }
            }
        }

        if let Some(msg) = err {
            return Ok(Err(msg));
        }
        let Some(n) = n_cols else {
            return Ok(Err(
                "PAE must be a nonempty square matrix; got (0, 0)".to_string()
            ));
        };
        if n_rows != n {
            return Ok(Err(format!(
                "PAE must be a nonempty square matrix; got ({}, {})",
                n_rows, n
            )));
        }
        Ok(Ok((flat, n)))
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
}

struct PaeRowSeed<'a> {
    flat: &'a mut Vec<f64>,
    expected_cols: Option<usize>,
}

impl<'de> DeserializeSeed<'de> for PaeRowSeed<'_> {
    type Value = Result<usize, String>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(PaeRowVisitor {
            flat: self.flat,
            expected_cols: self.expected_cols,
        })
    }
}

struct PaeRowVisitor<'a> {
    flat: &'a mut Vec<f64>,
    expected_cols: Option<usize>,
}

impl<'de> Visitor<'de> for PaeRowVisitor<'_> {
    type Value = Result<usize, String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON array of numbers representing one PAE row")
    }

    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Self::Value, S::Error> {
        if let Some(expected) = self.expected_cols {
            self.flat.reserve(expected);
        }
        let mut count = 0usize;
        while let Some(v) = seq.next_element_seed(PaeCellSeed)? {
            self.flat.push(v);
            count += 1;
        }
        Ok(Ok(count))
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(Err("PAE field must be a 2D JSON array".to_string()))
    }
}

struct PaeCellSeed;

impl<'de> DeserializeSeed<'de> for PaeCellSeed {
    type Value = f64;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<f64, D::Error> {
        deserializer.deserialize_any(PaeCellVisitor)
    }
}

struct PaeCellVisitor;

impl<'de> Visitor<'de> for PaeCellVisitor {
    type Value = f64;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a number or null")
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<f64, E> {
        Ok(v)
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<f64, E> {
        Ok(v as f64)
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<f64, E> {
        Ok(v as f64)
    }
    fn visit_unit<E: de::Error>(self) -> Result<f64, E> {
        Ok(f64::NAN)
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> Result<f64, E> {
        Ok(f64::NAN)
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<f64, E> {
        Ok(f64::NAN)
    }
    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<f64, S::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(f64::NAN)
    }
    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<f64, M::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(f64::NAN)
    }
}

struct OptStringVecSeed;
impl<'de> DeserializeSeed<'de> for OptStringVecSeed {
    type Value = Option<Vec<String>>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(OptStringVecVisitor)
    }
}
struct OptStringVecVisitor;
impl<'de> Visitor<'de> for OptStringVecVisitor {
    type Value = Option<Vec<String>>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an array of scalar values")
    }
    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Self::Value, S::Error> {
        let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
        while let Some(s) = seq.next_element_seed(ScalarStringSeed)? {
            out.push(s);
        }
        Ok(Some(out))
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> Result<Self::Value, M::Error> {
        while m.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

struct ScalarStringSeed;
impl<'de> DeserializeSeed<'de> for ScalarStringSeed {
    type Value = String;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<String, D::Error> {
        d.deserialize_any(ScalarStringVisitor)
    }
}
struct ScalarStringVisitor;
impl<'de> Visitor<'de> for ScalarStringVisitor {
    type Value = String;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a scalar value")
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<String, E> {
        Ok(v.to_string())
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<String, E> {
        Ok(v)
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<String, E> {
        Ok(v.to_string())
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<String, E> {
        Ok(v.to_string())
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<String, E> {
        Ok(v.to_string())
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<String, E> {
        Ok(v.to_string())
    }
    fn visit_unit<E: de::Error>(self) -> Result<String, E> {
        Ok(String::new())
    }
    fn visit_seq<S: SeqAccess<'de>>(self, mut s: S) -> Result<String, S::Error> {
        while s.next_element::<IgnoredAny>()?.is_some() {}
        Ok(String::new())
    }
    fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> Result<String, M::Error> {
        while m.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(String::new())
    }
}

struct OptBoolVecSeed;
impl<'de> DeserializeSeed<'de> for OptBoolVecSeed {
    type Value = Option<Vec<bool>>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(OptBoolVecVisitor)
    }
}
struct OptBoolVecVisitor;
impl<'de> Visitor<'de> for OptBoolVecVisitor {
    type Value = Option<Vec<bool>>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an array of booleans or numbers")
    }
    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Self::Value, S::Error> {
        let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
        let mut valid = true;
        while let Some(b) = seq.next_element_seed(ScalarBoolSeed)? {
            match b {
                Some(v) if valid => out.push(v),
                _ => valid = false,
            }
        }
        Ok(valid.then_some(out))
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> Result<Self::Value, M::Error> {
        while m.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

struct ScalarBoolSeed;
impl<'de> DeserializeSeed<'de> for ScalarBoolSeed {
    type Value = Option<bool>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(ScalarBoolVisitor)
    }
}
struct ScalarBoolVisitor;
impl<'de> Visitor<'de> for ScalarBoolVisitor {
    type Value = Option<bool>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a boolean or number")
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Ok(Some(v))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(Some(v != 0))
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Some(v != 0))
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        Ok(Some(v != 0.0))
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_seq<S: SeqAccess<'de>>(self, mut s: S) -> Result<Self::Value, S::Error> {
        while s.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }
    fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> Result<Self::Value, M::Error> {
        while m.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

struct OptUsizeVecSeed;
impl<'de> DeserializeSeed<'de> for OptUsizeVecSeed {
    type Value = Option<Vec<usize>>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(OptUsizeVecVisitor)
    }
}
struct OptUsizeVecVisitor;
impl<'de> Visitor<'de> for OptUsizeVecVisitor {
    type Value = Option<Vec<usize>>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an array of unsigned integers")
    }
    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Self::Value, S::Error> {
        let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
        let mut valid = true;
        while let Some(v) = seq.next_element_seed(ScalarUsizeSeed)? {
            match v {
                Some(u) if valid => out.push(u),
                _ => valid = false,
            }
        }
        Ok(valid.then_some(out))
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> Result<Self::Value, M::Error> {
        while m.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

struct ScalarUsizeSeed;
impl<'de> DeserializeSeed<'de> for ScalarUsizeSeed {
    type Value = Option<usize>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(ScalarUsizeVisitor)
    }
}
struct ScalarUsizeVisitor;
impl<'de> Visitor<'de> for ScalarUsizeVisitor {
    type Value = Option<usize>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an unsigned integer")
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Some(v as usize))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(usize::try_from(v).ok())
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_seq<S: SeqAccess<'de>>(self, mut s: S) -> Result<Self::Value, S::Error> {
        while s.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }
    fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> Result<Self::Value, M::Error> {
        while m.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

struct OptF64VecSeed;
impl<'de> DeserializeSeed<'de> for OptF64VecSeed {
    type Value = Option<Vec<f64>>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(OptF64VecVisitor)
    }
}
struct OptF64VecVisitor;
impl<'de> Visitor<'de> for OptF64VecVisitor {
    type Value = Option<Vec<f64>>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an array of numbers")
    }
    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Self::Value, S::Error> {
        let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
        let mut valid = true;
        while let Some(v) = seq.next_element_seed(ScalarF64Seed)? {
            match v {
                Some(x) if valid => out.push(x),
                _ => valid = false,
            }
        }
        Ok(valid.then_some(out))
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> Result<Self::Value, M::Error> {
        while m.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

struct ScalarF64Seed;
impl<'de> DeserializeSeed<'de> for ScalarF64Seed {
    type Value = Option<f64>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(ScalarF64Visitor)
    }
}
struct ScalarF64Visitor;
impl<'de> Visitor<'de> for ScalarF64Visitor {
    type Value = Option<f64>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a number")
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        Ok(Some(v))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(Some(v as f64))
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Some(v as f64))
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_seq<S: SeqAccess<'de>>(self, mut s: S) -> Result<Self::Value, S::Error> {
        while s.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }
    fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> Result<Self::Value, M::Error> {
        while m.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}
