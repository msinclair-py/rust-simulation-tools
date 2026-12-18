//! Directional ipSAE2 interface scoring across proteins, nucleic acids, ligands, and ions.
//!
//! Numerically matches `DunbrackLab/IPSAE2` (`https://github.com/DunbrackLab/IPSAE2`),
//! supporting AlphaFold 3, Boltz-1/2, ColabFold/AF2, Chai-1, and Protenix outputs as well
//! as direct in-memory array inputs.

pub mod contacts;
pub mod native_iptm;
pub mod npy;
pub mod pae_reader;
pub mod scoring;
pub mod structure_reader;
pub mod tokens;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::str::FromStr;

use contacts::{prepare_geometry, CompactGeometry};
use native_iptm::{read_native_confidences, NativeConfidences};
use pae_reader::read_pae;
use scoring::{calculate_scores, calculate_scores_compact, CompactModel, CompactToken};
use structure_reader::read_atoms;
use tokens::{classify_atoms, infer_tokens};

/// Molecular category in ipSAE2, ordered by alignment hierarchy (`prot < nuc < lig < ion`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MolType {
    Protein,
    NucleicAcid,
    Ligand,
    Ion,
}

impl MolType {
    /// Canonical short label used by `DunbrackLab/IPSAE2` (`"prot"`, `"nuc"`, `"lig"`, `"ion"`).
    pub fn as_str(self) -> &'static str {
        match self {
            MolType::Protein => "prot",
            MolType::NucleicAcid => "nuc",
            MolType::Ligand => "lig",
            MolType::Ion => "ion",
        }
    }

    /// Alignment hierarchy rank (`prot=0, nuc=1, lig=2, ion=3`).
    pub fn order_rank(self) -> u8 {
        match self {
            MolType::Protein => 0,
            MolType::NucleicAcid => 1,
            MolType::Ligand => 2,
            MolType::Ion => 3,
        }
    }
}

impl FromStr for MolType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "prot" | "protein" => Ok(MolType::Protein),
            "nuc" | "dna" | "rna" | "nucleic_acid" | "nucleic" => Ok(MolType::NucleicAcid),
            "lig" | "ligand" => Ok(MolType::Ligand),
            "ion" => Ok(MolType::Ion),
            _ => Err(format!(
                "Unrecognized molecule type '{}'; expected 'prot'/'protein', 'nuc'/'dna'/'rna'/'nucleic_acid', 'lig'/'ligand', or 'ion'",
                s
            )),
        }
    }
}

/// Selected direction for the resolved `ipsae` value of an entity pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpsaeSource {
    /// Alignment on entity 1, scoring entity 2 (`"ipsae12"`).
    Ipsae12,
    /// Alignment on entity 2, scoring entity 1 (`"ipsae21"`).
    Ipsae21,
    /// Neither direction had valid alignment frames (`"NA"`).
    NotApplicable,
}

impl IpsaeSource {
    /// Canonical string label matching `DunbrackLab/IPSAE2` (`"ipsae12"`, `"ipsae21"`, `"NA"`).
    pub fn as_str(self) -> &'static str {
        match self {
            IpsaeSource::Ipsae12 => "ipsae12",
            IpsaeSource::Ipsae21 => "ipsae21",
            IpsaeSource::NotApplicable => "NA",
        }
    }
}

/// PAE cutoff applied to a scored direction in ipSAE2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PaeCutoffApplied {
    /// Numeric PAE cutoff in Å (applied when scoring proteins or nucleic acids).
    Value(f64),
    /// No PAE cutoff applied (when scoring ligands or ions).
    None,
    /// Direction had no valid alignment frames (`"NA"`).
    NotApplicable,
}

/// Configuration parameters for [`compute_ipsae2`] and [`compute_ipsae2_from_arrays`].
#[derive(Debug, Clone)]
pub struct Ipsae2Params {
    /// PAE cutoff in Å for scored protein/nucleic-acid tokens (default `10.0`).
    pub pae_cutoff: f64,
    /// Heavy-atom contact cutoff in Å (default `5.0`, inclusive).
    pub contact_cutoff: f64,
    /// Fixed $d_0$ in Å for non-protein scored entities (default `2.0`).
    pub fixed_d0: f64,
    /// Minimum $d_0$ floor in Å for protein scored entities (default `2.0`).
    pub protein_min_d0: f64,
    /// Optional fixed $d_0$ in Å overriding length-dependent protein $d_0$ (default `None`).
    pub protein_fixed_d0: Option<f64>,
    /// Include non-contacting pairs in output (default `false`).
    pub all_pairs: bool,
    /// Optional virtual molecule groups (e.g., `vec![vec!["H".into(), "L".into()]]`).
    pub groups: Vec<Vec<String>>,
    /// Include optional legacy `pDockQ`, `pDockQ2`, and `LIS` fields (default `false`).
    pub include_legacy_metrics: bool,
    /// Distance cutoff in Å for legacy `pDockQ` / `pDockQ2` when enabled (default `8.0`).
    pub pdockq_cutoff: f64,
}

impl Default for Ipsae2Params {
    fn default() -> Self {
        Self {
            pae_cutoff: 10.0,
            contact_cutoff: 5.0,
            fixed_d0: 2.0,
            protein_min_d0: 2.0,
            protein_fixed_d0: None,
            all_pairs: false,
            groups: Vec::new(),
            include_legacy_metrics: false,
            pdockq_cutoff: 8.0,
        }
    }
}

/// Directional ipSAE2 score record for one unordered chain or virtual-molecule pair.
#[derive(Debug, Clone)]
pub struct Ipsae2PairScore {
    pub chn1: String,
    pub chn2: String,
    pub type1: String,
    pub type2: String,
    pub mol1: String,
    pub mol2: String,
    pub iptm: Option<f64>,
    pub ipsae: Option<f64>,
    pub ipsae12: Option<f64>,
    pub ipsae21: Option<f64>,
    pub ipsae_source: IpsaeSource,
    pub align_token12: Option<String>,
    pub align_token21: Option<String>,
    pub ipae12: Option<f64>,
    pub ipae21: Option<f64>,
    pub n0_12: Option<usize>,
    pub n0_21: Option<usize>,
    pub d0_12: Option<f64>,
    pub d0_21: Option<f64>,
    pub n_scored_contact12: Option<usize>,
    pub n_scored_contact21: Option<usize>,
    pub pae_cutoff12: PaeCutoffApplied,
    pub pae_cutoff21: PaeCutoffApplied,
    pub native_iptm12: Option<f64>,
    pub native_iptm21: Option<f64>,
    pub pdockq: Option<f64>,
    pub pdockq2: Option<f64>,
    pub lis: Option<f64>,
}

/// Compute directional ipSAE2 scores from structure and predictor PAE/confidence files.
///
/// Supports `.pdb`, `.ent`, `.cif`, `.mmcif` (optionally `.gz`) for `structure_path`,
/// `.json`, `.json.gz`, `.npz`, `.npy` for `pae_path`, and optional `.json`, `.json.gz`,
/// or `.npz` for `confidence_path` (AF3, Boltz-1/2, ColabFold/AF2, Chai-1, Protenix).
pub fn compute_ipsae2(
    structure_path: &Path,
    pae_path: &Path,
    confidence_path: Option<&Path>,
    params: &Ipsae2Params,
) -> Result<Vec<Ipsae2PairScore>, String> {
    let pae_data = read_pae(pae_path)?;
    let mut atoms = read_atoms(structure_path)?;
    classify_atoms(&mut atoms)?;
    let tokens = infer_tokens(&mut atoms, pae_data.n, &pae_data.metadata)?;
    let geometries = prepare_geometry(&atoms)?;

    let mut chain_order = Vec::new();
    let mut seen = HashSet::new();
    for t in &tokens {
        if seen.insert(t.chain.as_str()) {
            chain_order.push(t.chain.clone());
        }
    }

    let native = read_native_confidences(
        confidence_path,
        &chain_order,
        if confidence_path.is_none() {
            pae_data.metadata.embedded_confidence.as_ref()
        } else {
            None
        },
    )?;

    let plddt = native
        .plddt
        .as_deref()
        .or(pae_data.metadata.plddt.as_deref());

    calculate_scores(
        &pae_data.pae,
        pae_data.n,
        &tokens,
        &geometries,
        &native,
        plddt,
        params,
    )
}

/// Optional per-token metadata for [`compute_ipsae2_from_arrays`].
#[derive(Debug, Default)]
pub struct Ipsae2ArrayOptions<'a> {
    pub resnames: Option<&'a [String]>,
    pub resnums: Option<&'a [String]>,
    pub atom_names: Option<&'a [String]>,
    pub frame_valid: Option<&'a [bool]>,
    pub plddt: Option<&'a [f64]>,
    pub native_iptm: Option<&'a HashMap<(String, String), f64>>,
}

/// Compute directional ipSAE2 scores from in-memory token arrays.
///
/// `coords` has length `N` (token positions in Å), `chains` and `token_types` have length `N`,
/// and `pae` is a flattened row-major `N * N` PAE matrix in Å.
pub fn compute_ipsae2_from_arrays(
    coords: &[[f64; 3]],
    chains: &[String],
    token_types: &[String],
    pae: &[f64],
    options: &Ipsae2ArrayOptions<'_>,
    params: &Ipsae2Params,
) -> Result<Vec<Ipsae2PairScore>, String> {
    let n = coords.len();
    if n == 0 {
        return Err("coords must be nonempty".to_string());
    }
    if coords.iter().any(|c| !c.iter().all(|v| v.is_finite())) {
        return Err("coords must contain only finite coordinates".to_string());
    }
    check_len("chains", chains.len(), n)?;
    check_len("token_types", token_types.len(), n)?;
    let expected_pae = n
        .checked_mul(n)
        .ok_or_else(|| format!("Number of tokens ({}) overflows PAE matrix size", n))?;
    if pae.len() != expected_pae {
        return Err(format!(
            "PAE length ({}) does not match N*N ({})",
            pae.len(),
            expected_pae
        ));
    }
    check_opt_len("resnames", options.resnames, n)?;
    check_opt_len("resnums", options.resnums, n)?;
    check_opt_len("atom_names", options.atom_names, n)?;
    check_opt_len("frame_valid", options.frame_valid, n)?;
    check_opt_len("plddt", options.plddt, n)?;

    let parsed_types: Vec<MolType> = token_types
        .iter()
        .map(|s| s.parse::<MolType>())
        .collect::<Result<_, _>>()?;

    let default_resname = |i: usize, mtype: MolType| -> &str {
        if let Some(r) = options.resnames {
            return r[i].as_str();
        }
        match mtype {
            MolType::Protein => "ALA",
            MolType::NucleicAcid => {
                let t = token_types[i].trim();
                if t.eq_ignore_ascii_case("dna") {
                    "DA"
                } else if t.eq_ignore_ascii_case("rna") {
                    "A"
                } else {
                    "NUC"
                }
            }
            MolType::Ligand => "LIG",
            MolType::Ion => "ION",
        }
    };

    // Assign compact chain_idx, per-chain 1-based counter, and compact unit_id without per-token Strings.
    let mut chain_names: Vec<String> = Vec::new();
    let mut chain_mol_types: Vec<MolType> = Vec::new();
    let mut chain_counts: Vec<usize> = Vec::new();
    let mut chain_to_idx: HashMap<&str, usize> = HashMap::new();
    let mut per_token_chain_pos: Vec<u32> = Vec::with_capacity(n);
    let mut compact_tokens: Vec<CompactToken> = Vec::with_capacity(n);

    // Only needed when custom resnums are provided (which may group multiple tokens into one residue unit).
    let mut polymer_unit_map: HashMap<(usize, &str, &str), u32> = if options.resnums.is_some() {
        HashMap::with_capacity(n)
    } else {
        HashMap::new()
    };
    let mut next_unit_id: u32 = 0;

    let mut grouped_coords: Vec<(Vec<[f64; 3]>, Vec<u32>)> = Vec::new();

    for i in 0..n {
        let mtype = parsed_types[i];
        let chain = &chains[i];
        let chain_idx = *chain_to_idx.entry(chain.as_str()).or_insert_with(|| {
            let next = chain_names.len();
            chain_names.push(chain.clone());
            chain_mol_types.push(mtype);
            chain_counts.push(0);
            grouped_coords.push((Vec::new(), Vec::new()));
            next
        });
        chain_counts[chain_idx] += 1;
        per_token_chain_pos.push(chain_counts[chain_idx] as u32);

        let unit_id = if let Some(resnums) = options.resnums {
            match mtype {
                MolType::Protein | MolType::NucleicAcid => {
                    let rn = default_resname(i, mtype);
                    let key = (chain_idx, resnums[i].as_str(), rn);
                    *polymer_unit_map.entry(key).or_insert_with(|| {
                        let id = next_unit_id;
                        next_unit_id += 1;
                        id
                    })
                }
                MolType::Ligand | MolType::Ion => {
                    let id = next_unit_id;
                    next_unit_id += 1;
                    id
                }
            }
        } else {
            let id = next_unit_id;
            next_unit_id += 1;
            id
        };

        let frame_valid = options
            .frame_valid
            .map(|f| f[i] && mtype != MolType::Ion)
            .unwrap_or(mtype != MolType::Ion);

        compact_tokens.push(CompactToken {
            chain_idx,
            unit_id,
            mol_type: mtype,
            frame_valid,
            coords: coords[i],
            b_factor: options.plddt.map(|p| p[i]).unwrap_or(0.0),
        });

        let g = &mut grouped_coords[chain_idx];
        g.0.push(coords[i]);
        g.1.push(unit_id);
    }

    let n_units = next_unit_id as usize;

    let mut geometries: Vec<Option<CompactGeometry>> = Vec::with_capacity(chain_names.len());
    for (c, u) in grouped_coords {
        geometries.push(Some(CompactGeometry::from_coords(c, u)?));
    }

    // Precompute molecule_label once per chain without allocating TokenRecords.
    let dna_bases: &[&str] = &["DA", "DC", "DG", "DT", "DI", "DU"];
    let rna_bases: &[&str] = &["A", "C", "G", "U", "I"];
    let mut chain_mol_labels: Vec<String> = Vec::with_capacity(chain_names.len());
    for (c_idx, &mtype) in chain_mol_types.iter().enumerate() {
        let label = match mtype {
            MolType::Protein => {
                let mut seen = HashSet::new();
                for t in compact_tokens.iter().filter(|t| t.chain_idx == c_idx) {
                    seen.insert(t.unit_id);
                }
                format!("AA_{}", seen.len())
            }
            MolType::NucleicAcid => {
                let mut seen = HashSet::new();
                let mut has_dna = false;
                let mut has_rna = false;
                for (i, t) in compact_tokens.iter().enumerate() {
                    if t.chain_idx == c_idx && seen.insert(t.unit_id) {
                        let upper = default_resname(i, t.mol_type).to_ascii_uppercase();
                        if dna_bases.contains(&upper.as_str()) {
                            has_dna = true;
                        }
                        if rna_bases.contains(&upper.as_str()) {
                            has_rna = true;
                        }
                    }
                }
                let kind = match (has_dna, has_rna) {
                    (true, true) => "NUC",
                    (true, false) => "DNA",
                    (false, true) => "RNA",
                    (false, false) => "NA",
                };
                format!("{}_{}", kind, seen.len())
            }
            MolType::Ligand | MolType::Ion => {
                let mut seen = HashSet::new();
                let mut names = Vec::new();
                for (i, t) in compact_tokens.iter().enumerate() {
                    if t.chain_idx == c_idx {
                        let rn = default_resname(i, t.mol_type);
                        if seen.insert(rn) {
                            names.push(rn);
                        }
                    }
                }
                if names.is_empty() {
                    "-".to_string()
                } else {
                    names.join("+")
                }
            }
        };
        chain_mol_labels.push(label);
    }

    let native = options
        .native_iptm
        .map(NativeConfidences::from_pair_map)
        .unwrap_or_default();

    let format_token = |idx: usize, include_chain: bool| -> String {
        let mtype = parsed_types[idx];
        let resname = default_resname(idx, mtype);
        let resnum_owned;
        let resnum: &str = match options.resnums {
            Some(r) => r[idx].as_str(),
            None => {
                resnum_owned = per_token_chain_pos[idx].to_string();
                &resnum_owned
            }
        };
        let atom_owned;
        let atom_name: &str = match options.atom_names {
            Some(a) => a[idx].as_str(),
            None => match mtype {
                MolType::Protein => "CA",
                MolType::NucleicAcid => "C3'",
                MolType::Ligand | MolType::Ion => {
                    atom_owned = format!("A{}", idx + 1);
                    &atom_owned
                }
            },
        };
        if include_chain {
            format!("{}/{}:{}:{}", chains[idx], resname, resnum, atom_name)
        } else {
            format!("{}:{}:{}", resname, resnum, atom_name)
        }
    };

    let model = CompactModel {
        tokens: &compact_tokens,
        n_units,
        chain_names: &chain_names,
        chain_mol_types: &chain_mol_types,
        chain_mol_labels: &chain_mol_labels,
        geometries: &geometries,
    };

    calculate_scores_compact(
        pae,
        n,
        &model,
        &native,
        options.plddt,
        params,
        &format_token,
    )
}

fn check_len(name: &str, len: usize, expected: usize) -> Result<(), String> {
    if len != expected {
        return Err(format!(
            "{} length ({}) does not match coords length ({})",
            name, len, expected
        ));
    }
    Ok(())
}

fn check_opt_len<T>(name: &str, slice: Option<&[T]>, expected: usize) -> Result<(), String> {
    if let Some(s) = slice {
        check_len(name, s.len(), expected)?;
    }
    Ok(())
}
