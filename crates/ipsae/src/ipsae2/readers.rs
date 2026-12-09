//! Structure, PAE, and token-inference readers for ipSAE2.
//!
//! Matches `DunbrackLab/IPSAE2` (`readers.py`):
//! - Structures: `.pdb`, `.ent`, `.cif`, `.mmcif` (+ `.gz` variants)
//! - PAE files: `.json`, `.json.gz`, `.npz`, `.npy` (AF3, Boltz-1/2, ColabFold/AF2, Chai-1, Protenix)
//! - Molecular classification: `prot`, `nuc`, `lig`, `ion` (excluding waters and hydrogens)
//! - Automatic token-policy inference (canonical polymer = 1 token; modified residues/ligands/ions = per heavy atom or residue)
//! - 3-atom frame validity (predictor mask or cross-product geometry fallback)

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::Path;

use flate2::read::GzDecoder;
use serde_json::Value;

use super::native_iptm::{read_json_object, EmbeddedConfidence, PAIR_IPTM_KEYS};
use super::npy::{read_npy_file, read_npz_file};
use super::MolType;

const PROT: &[&str] = &[
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
    "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "SEC", "PYL",
];

const NUC: &[&str] = &["A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DI", "DU"];

const IONS: &[&str] = &[
    "LI", "NA", "K", "RB", "CS", "MG", "CA", "SR", "BA", "MN", "FE", "FE2", "FE3", "CO", "NI",
    "CU", "CU1", "CU2", "ZN", "CD", "AL", "GA", "HG", "PB", "F", "CL", "BR", "IOD", "I",
];

const WATER: &[&str] = &["HOH", "WAT", "DOD"];

fn in_set(val: &str, set: &[&str]) -> bool {
    set.contains(&val)
}

/// A parsed heavy atom from a PDB or mmCIF structure.
#[derive(Debug, Clone)]
pub struct AtomRecord {
    pub record: String,
    pub chain: String,
    pub resnum: String,
    pub resname: String,
    pub atom_name: String,
    pub element: String,
    pub coords: [f64; 3],
    pub b_factor: f64,
    pub mol_type: MolType,
    pub token_id: usize,
    pub unit_key: String,
}

impl AtomRecord {
    pub fn residue_key(&self) -> (&str, &str, &str) {
        (&self.chain, &self.resnum, &self.resname)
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
    pub unit_key: String,
}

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

/// Read a PAE matrix from `.json`, `.json.gz`, `.npz`, or `.npy`.
pub fn read_pae(path: &Path, key: &str) -> Result<PaeData, String> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if lower.ends_with(".npy") {
        let arr = read_npy_file(path)?;
        if arr.shape.len() != 2 || arr.shape[0] != arr.shape[1] || arr.shape[0] == 0 {
            return Err(format!(
                "PAE must be a nonempty square matrix; got shape {:?}",
                arr.shape
            ));
        }
        let n = arr.shape[0];
        let pae = arr.as_f64_vec()?;
        return Ok(PaeData {
            pae,
            n,
            metadata: PaeMetadata::default(),
        });
    }

    if lower.ends_with(".npz") {
        let arrays = read_npz_file(path)?;
        let pae_key = [key, "token_pair_pae", "predicted_aligned_error"]
            .into_iter()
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
        let arr = &arrays[pae_key];
        if arr.shape.len() != 2 || arr.shape[0] != arr.shape[1] || arr.shape[0] == 0 {
            return Err(format!(
                "PAE must be a nonempty square matrix; got shape {:?}",
                arr.shape
            ));
        }
        let n = arr.shape[0];
        let pae = arr.as_f64_vec()?;

        let mut metadata = PaeMetadata::default();
        if let Some(a) = arrays.get("token_chain_ids") {
            if a.shape.len() == 1 {
                metadata.token_chain_ids = Some(a.as_string_vec());
            }
        }
        for k in ["token_asym_id", "asym_id"] {
            if metadata.token_asym_id.is_none() {
                if let Some(a) = arrays.get(k) {
                    if a.shape.len() == 1 {
                        metadata.token_asym_id = Some(a.as_string_vec());
                    }
                }
            }
        }
        for k in ["token_has_frame", "frame_mask"] {
            if metadata.token_has_frame.is_none() {
                if let Some(a) = arrays.get(k) {
                    if a.shape.len() == 1 {
                        if let Ok(v) = a.as_bool_vec() {
                            metadata.token_has_frame = Some(v);
                        }
                    }
                }
            }
        }
        if let Some(a) = arrays.get("plddt") {
            if a.shape.len() == 1 {
                if let Ok(v) = a.as_f64_vec() {
                    metadata.plddt = Some(v);
                }
            }
        }
        let mut embedded = HashMap::new();
        for &k in PAIR_IPTM_KEYS {
            if let Some(a) = arrays.get(k) {
                embedded.insert(k.to_string(), a.clone());
            }
        }
        if !embedded.is_empty() {
            metadata.embedded_confidence = Some(EmbeddedConfidence::Npz(embedded));
        }

        return Ok(PaeData { pae, n, metadata });
    }

    if lower.ends_with(".json") || lower.ends_with(".json.gz") {
        let obj = read_json_object(path)?;
        let pae_key = [key, "token_pair_pae", "predicted_aligned_error"]
            .into_iter()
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
        let mut metadata = PaeMetadata::default();
        if let Some(arr) = obj.get("token_chain_ids").and_then(|v| v.as_array()) {
            metadata.token_chain_ids = Some(arr.iter().map(json_scalar_to_string).collect());
        }
        for k in ["token_asym_id", "asym_id"] {
            if metadata.token_asym_id.is_none() {
                if let Some(arr) = obj.get(k).and_then(|v| v.as_array()) {
                    metadata.token_asym_id = Some(arr.iter().map(json_scalar_to_string).collect());
                }
            }
        }
        for k in ["token_has_frame", "frame_mask"] {
            if metadata.token_has_frame.is_none() {
                if let Some(arr) = obj.get(k).and_then(|v| v.as_array()) {
                    let bools: Option<Vec<bool>> = arr.iter().map(json_scalar_to_bool).collect();
                    metadata.token_has_frame = bools;
                }
            }
        }
        if let Some(arr) = obj.get("atom_to_token_idx").and_then(|v| v.as_array()) {
            let idxs: Option<Vec<usize>> =
                arr.iter().map(|v| v.as_u64().map(|x| x as usize)).collect();
            metadata.atom_to_token_idx = idxs;
        }
        if let Some(arr) = obj.get("plddt").and_then(|v| v.as_array()) {
            let vals: Option<Vec<f64>> = arr.iter().map(|v| v.as_f64()).collect();
            metadata.plddt = vals;
        }
        let mut embedded = serde_json::Map::new();
        for &k in PAIR_IPTM_KEYS {
            if let Some(v) = obj.get(k) {
                embedded.insert(k.to_string(), v.clone());
            }
        }
        if !embedded.is_empty() {
            metadata.embedded_confidence = Some(EmbeddedConfidence::Json(embedded));
        }

        return Ok(PaeData { pae, n, metadata });
    }

    Err(format!(
        "PAE file must be .json, .json.gz, .npz, or .npy: {}",
        path.display()
    ))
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

/// Canonical residue identity preserving chain, residue number (with insertion code), and name.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ResidueKey {
    chain: String,
    resnum: String,
    resname: String,
}

/// Format the canonical scored-unit key (equal-weighting polymer residues across atom tokens).
pub(crate) fn format_unit_key(
    chain: &str,
    resnum: &str,
    resname: &str,
    mol_type: MolType,
    token_id: usize,
) -> String {
    match mol_type {
        MolType::Protein | MolType::NucleicAcid => format!("{}:res:{}:{}", chain, resnum, resname),
        MolType::Ligand | MolType::Ion => format!("{}:token:{}", chain, token_id),
    }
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

/// Read heavy atoms from a `.pdb`, `.ent`, `.cif`, or `.mmcif` file (optionally `.gz`).
pub fn read_atoms(path: &Path) -> Result<Vec<AtomRecord>, String> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let content = read_text_maybe_gz(path)?;

    let stripped = lower.strip_suffix(".gz").unwrap_or(&lower);
    let mut atoms = if stripped.ends_with(".pdb") || stripped.ends_with(".ent") {
        parse_pdb_atoms(&content)?
    } else if stripped.ends_with(".cif") || stripped.ends_with(".mmcif") {
        parse_cif_atoms(&content)?
    } else {
        return Err(format!(
            "Unsupported structure file extension: {}",
            path.display()
        ));
    };

    if atoms.is_empty() {
        return Err(format!("No coordinate atoms in {}", path.display()));
    }

    // Infer blank element fields and strip explicit hydrogens/deuterium.
    for atom in &mut atoms {
        if atom.element.trim().is_empty() {
            atom.element = infer_element(&atom.atom_name, &atom.resname);
        }
    }
    atoms.retain(|a| {
        let el = a.element.trim().to_ascii_uppercase();
        el != "H" && el != "D"
    });

    if atoms.is_empty() {
        return Err(format!("No heavy coordinate atoms in {}", path.display()));
    }

    Ok(atoms)
}

fn infer_element(atom_name: &str, resname: &str) -> String {
    let upper = atom_name.trim().to_ascii_uppercase();
    let trimmed = upper.trim_start_matches(|c: char| c.is_ascii_digit());
    if trimmed.starts_with('H') || trimmed.starts_with('D') {
        return "H".to_string();
    }
    let res_upper = resname.trim().to_ascii_uppercase();
    if in_set(&res_upper, IONS) {
        return res_upper;
    }
    trimmed
        .chars()
        .next()
        .map(|c| c.to_string())
        .unwrap_or_default()
}

fn parse_pdb_atoms(content: &str) -> Result<Vec<AtomRecord>, String> {
    let mut rows = Vec::new();
    for line in content.lines() {
        let rec = line.get(0..6).unwrap_or("").trim();
        if rec == "ENDMDL" {
            break;
        }
        if rec != "ATOM" && rec != "HETATM" {
            continue;
        }
        let alt = line.get(16..17).unwrap_or("").trim();
        if !alt.is_empty() && alt != "A" && alt != "1" {
            continue;
        }
        let resname = line.get(17..20).unwrap_or("").trim();
        if in_set(resname, WATER) {
            continue;
        }
        let chain_raw = line.get(21..22).unwrap_or("").trim();
        let chain = if chain_raw.is_empty() { "_" } else { chain_raw };
        let resnum_raw = line.get(22..27).unwrap_or("").trim();
        let resnum = if resnum_raw.is_empty() {
            "1"
        } else {
            resnum_raw
        };
        let atom_name = line.get(12..16).unwrap_or("").trim();
        let element = line.get(76..78).unwrap_or("").trim();

        let x: f64 = line
            .get(30..38)
            .unwrap_or("")
            .trim()
            .parse()
            .map_err(|_| format!("Invalid PDB x coordinate in line: {}", line))?;
        let y: f64 = line
            .get(38..46)
            .unwrap_or("")
            .trim()
            .parse()
            .map_err(|_| format!("Invalid PDB y coordinate in line: {}", line))?;
        let z: f64 = line
            .get(46..54)
            .unwrap_or("")
            .trim()
            .parse()
            .map_err(|_| format!("Invalid PDB z coordinate in line: {}", line))?;
        let b_factor: f64 = line.get(60..66).unwrap_or("").trim().parse().unwrap_or(0.0);

        rows.push(AtomRecord {
            record: rec.to_string(),
            chain: chain.to_string(),
            resnum: resnum.to_string(),
            resname: resname.to_string(),
            atom_name: atom_name.to_string(),
            element: element.to_string(),
            coords: [x, y, z],
            b_factor,
            mol_type: MolType::Protein,
            token_id: 0,
            unit_key: String::new(),
        });
    }
    Ok(rows)
}

/// Tokenize a single mmCIF data line, handling `'...'` and `"..."` quoted strings
/// (crucial for nucleotide atom names like `"C1'"`, `"C3'"`, `"C4'"`).
fn tokenize_cif_line(line: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || bytes[i] == b'#' {
            break;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let quote = bytes[i];
            i += 1;
            let start = i;
            // In mmCIF, a closing quote is followed by whitespace or EOL.
            while i < len {
                if bytes[i] == quote && (i + 1 == len || bytes[i + 1].is_ascii_whitespace()) {
                    break;
                }
                i += 1;
            }
            tokens.push(line[start..i].to_string());
            if i < len {
                i += 1;
            }
        } else {
            let start = i;
            while i < len && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            tokens.push(line[start..i].to_string());
        }
    }
    tokens
}

fn clean_cif_val(s: &str) -> &str {
    if s == "." || s == "?" {
        ""
    } else {
        s
    }
}

fn parse_cif_atoms(content: &str) -> Result<Vec<AtomRecord>, String> {
    let lines: Vec<&str> = content.lines().collect();
    let mut i = 0;
    let mut headers: Vec<String> = Vec::new();
    let mut found_atom_site = false;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed == "loop_" {
            i += 1;
            let mut loop_headers = Vec::new();
            while i < lines.len() {
                let h = lines[i].trim();
                if h.starts_with('_') {
                    loop_headers.push(h.to_string());
                    i += 1;
                } else {
                    break;
                }
            }
            if loop_headers.iter().any(|h| h.starts_with("_atom_site.")) {
                headers = loop_headers;
                found_atom_site = true;
                break;
            }
        } else {
            i += 1;
        }
    }

    if !found_atom_site {
        return Err("mmCIF missing required _atom_site loop".to_string());
    }

    let col = |name: &str| headers.iter().position(|h| h == name);
    let idx_group = col("_atom_site.group_PDB")
        .ok_or_else(|| "mmCIF missing _atom_site.group_PDB".to_string())?;
    let idx_atom = col("_atom_site.label_atom_id")
        .ok_or_else(|| "mmCIF missing _atom_site.label_atom_id".to_string())?;
    let idx_comp = col("_atom_site.label_comp_id")
        .ok_or_else(|| "mmCIF missing _atom_site.label_comp_id".to_string())?;
    let idx_asym = col("_atom_site.label_asym_id")
        .ok_or_else(|| "mmCIF missing _atom_site.label_asym_id".to_string())?;
    let idx_x =
        col("_atom_site.Cartn_x").ok_or_else(|| "mmCIF missing _atom_site.Cartn_x".to_string())?;
    let idx_y =
        col("_atom_site.Cartn_y").ok_or_else(|| "mmCIF missing _atom_site.Cartn_y".to_string())?;
    let idx_z =
        col("_atom_site.Cartn_z").ok_or_else(|| "mmCIF missing _atom_site.Cartn_z".to_string())?;

    let idx_label_seq = col("_atom_site.label_seq_id");
    let idx_auth_seq = col("_atom_site.auth_seq_id");
    let idx_auth_asym = col("_atom_site.auth_asym_id");
    let idx_elem = col("_atom_site.type_symbol");
    let idx_alt = col("_atom_site.label_alt_id");
    let idx_bfac = col("_atom_site.B_iso_or_equiv");
    let idx_model = col("_atom_site.pdbx_PDB_model_num");

    let n_cols = headers.len();
    let mut rows = Vec::new();
    let mut first_model: Option<String> = None;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            i += 1;
            continue;
        }
        if trimmed == "loop_" || trimmed.starts_with('_') || trimmed.starts_with("data_") {
            break;
        }
        let tokens = tokenize_cif_line(trimmed);
        i += 1;
        if tokens.len() < n_cols {
            continue;
        }

        if let Some(m_idx) = idx_model {
            let model_num = &tokens[m_idx];
            match &first_model {
                None => first_model = Some(model_num.clone()),
                Some(first) if first != model_num => break,
                _ => {}
            }
        }

        let record = tokens[idx_group].as_str();
        let resname = clean_cif_val(&tokens[idx_comp]);
        if in_set(resname, WATER) {
            continue;
        }
        if let Some(a_idx) = idx_alt {
            let alt = clean_cif_val(&tokens[a_idx]);
            if !alt.is_empty() && alt != "A" && alt != "1" {
                continue;
            }
        }

        let seq = idx_label_seq
            .map(|k| clean_cif_val(&tokens[k]))
            .filter(|s| !s.is_empty())
            .or_else(|| {
                idx_auth_seq
                    .map(|k| clean_cif_val(&tokens[k]))
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or("1");

        let chain = {
            let c = clean_cif_val(&tokens[idx_asym]);
            if !c.is_empty() {
                c
            } else {
                idx_auth_asym
                    .map(|k| clean_cif_val(&tokens[k]))
                    .filter(|s| !s.is_empty())
                    .unwrap_or("_")
            }
        };

        let atom_name = clean_cif_val(&tokens[idx_atom]);
        let element = idx_elem.map(|k| clean_cif_val(&tokens[k])).unwrap_or("");
        let x: f64 = tokens[idx_x]
            .parse()
            .map_err(|_| format!("Invalid mmCIF Cartn_x '{}'", tokens[idx_x]))?;
        let y: f64 = tokens[idx_y]
            .parse()
            .map_err(|_| format!("Invalid mmCIF Cartn_y '{}'", tokens[idx_y]))?;
        let z: f64 = tokens[idx_z]
            .parse()
            .map_err(|_| format!("Invalid mmCIF Cartn_z '{}'", tokens[idx_z]))?;
        let b_factor: f64 = idx_bfac
            .and_then(|k| tokens[k].parse::<f64>().ok())
            .unwrap_or(0.0);

        rows.push(AtomRecord {
            record: record.to_string(),
            chain: chain.to_string(),
            resnum: seq.to_string(),
            resname: resname.to_string(),
            atom_name: atom_name.to_string(),
            element: element.to_string(),
            coords: [x, y, z],
            b_factor,
            mol_type: MolType::Protein,
            token_id: 0,
            unit_key: String::new(),
        });
    }

    Ok(rows)
}

/// Classify each chain into `Protein`, `NucleicAcid`, `Ligand`, or `Ion`.
///
/// Matches `DunbrackLab/IPSAE2` (`readers.py::classify`): rejects mixed protein+NA chains,
/// multiple nonpolymer residues on one chain, and ions sharing a protein chain.
pub fn classify_atoms(atoms: &mut [AtomRecord]) -> Result<(), String> {
    // Collect distinct residues per chain in coordinate-file order.
    let mut chain_order: Vec<String> = Vec::new();
    let mut chain_residues: HashMap<String, Vec<(String, String)>> = HashMap::new();
    let mut seen_res: HashSet<ResidueKey> = HashSet::new();

    for atom in atoms.iter() {
        if !chain_residues.contains_key(&atom.chain) {
            chain_order.push(atom.chain.clone());
            chain_residues.insert(atom.chain.clone(), Vec::new());
        }
        let key = ResidueKey {
            chain: atom.chain.clone(),
            resnum: atom.resnum.clone(),
            resname: atom.resname.clone(),
        };
        if seen_res.insert(key) {
            chain_residues
                .get_mut(&atom.chain)
                .unwrap()
                .push((atom.resnum.clone(), atom.resname.clone()));
        }
    }

    let mut chain_types: HashMap<String, MolType> = HashMap::new();
    for chain in &chain_order {
        let residues = &chain_residues[chain];
        let has_p = residues.iter().any(|(_, rn)| in_set(rn, PROT));
        let has_n = residues.iter().any(|(_, rn)| in_set(rn, NUC));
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
            if residues.len() > 1 {
                return Err(format!(
                    "Chain {} has multiple nonpolymer residues. Split the molecules into unique chain IDs (one per ligand/ion).",
                    chain
                ));
            }
            let chain_atoms: Vec<&AtomRecord> =
                atoms.iter().filter(|a| &a.chain == chain).collect();
            let elem = chain_atoms[0].element.trim().to_ascii_uppercase();
            let res_upper = residues[0].1.to_ascii_uppercase();
            if chain_atoms.len() == 1 && (in_set(&res_upper, IONS) || in_set(&elem, IONS)) {
                MolType::Ion
            } else {
                MolType::Ligand
            }
        };
        chain_types.insert(chain.clone(), ctype);
    }

    for atom in atoms.iter_mut() {
        atom.mol_type = chain_types[&atom.chain];
    }

    // Reject ions sharing a protein chain.
    for chain in &chain_order {
        if chain_types[chain] == MolType::Protein {
            for (resnum, resname) in &chain_residues[chain] {
                if !in_set(resname, PROT) {
                    let res_atoms: Vec<&AtomRecord> = atoms
                        .iter()
                        .filter(|a| {
                            &a.chain == chain && &a.resnum == resnum && &a.resname == resname
                        })
                        .collect();
                    if res_atoms.len() == 1
                        && res_atoms[0].record == "HETATM"
                        && in_set(&res_atoms[0].element.trim().to_ascii_uppercase(), IONS)
                    {
                        return Err(format!(
                            "Ion {} shares protein chain {}; use unique per-molecule chain IDs",
                            resname, chain
                        ));
                    }
                }
            }
        }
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
    // Group atom indices by residue_key preserving first-appearance order.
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
                    MolType::Protein => in_set(&first.resname, PROT),
                    MolType::NucleicAcid => in_set(&first.resname, NUC),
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

    // Metadata chain validation info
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

    // Disambiguate signatures: all matching candidates must agree on token order.
    let mut distinct_sigs: HashSet<Vec<(String, String, String, String)>> = HashSet::new();
    for (t, _) in &matches {
        let sig: Vec<(String, String, String, String)> = t
            .iter()
            .map(|tok| {
                (
                    tok.chain.clone(),
                    tok.resnum.clone(),
                    tok.resname.clone(),
                    tok.atom_name.clone(),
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

    let (mut tokens, atom_to_tok) = matches.into_iter().next().unwrap();

    // Assign token_id and unit_key back onto atoms.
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

    // Compute frame validity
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
            MolType::Protein => !in_set(&first.resname, PROT),
            MolType::NucleicAcid => !in_set(&first.resname, NUC),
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
            let unit_key = format_unit_key(&rep.chain, &rep.resnum, &rep.resname, ctype, token_id);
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
                let p1 = others[0].1;
                let p2 = others[1].1;
                cross_norm(sub3(p1, origin), sub3(p2, origin)) > 1e-4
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
