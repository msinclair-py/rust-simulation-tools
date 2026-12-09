//! Coordinate structure readers (`.pdb`, `.ent`, `.cif`, `.mmcif`, plus `.gz` variants).
//!
//! Matches `DunbrackLab/IPSAE2` (`readers.py`): uses `label_asym_id` in mmCIF with
//! quoted atom-name handling, infers blank elements, excludes waters, and strips explicit
//! hydrogens/deuterium.

use std::path::Path;

use super::pae_reader::read_text_maybe_gz;
use super::tokens::{UnitKey, IONS};
use super::MolType;

const WATER: &[&str] = &["HOH", "WAT", "DOD"];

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
    pub unit_key: UnitKey,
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
    if IONS.contains(&res_upper.as_str()) {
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
        if WATER.contains(&resname) {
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
            unit_key: UnitKey::default(),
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
        if WATER.contains(&resname) {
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
            unit_key: UnitKey::default(),
        });
    }

    Ok(rows)
}
