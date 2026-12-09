//! Directional ipSAE2 interface scoring across proteins, nucleic acids, ligands, and ions.
//!
//! Numerically matches `DunbrackLab/IPSAE2` (`https://github.com/DunbrackLab/IPSAE2`),
//! supporting AlphaFold 3, Boltz-1/2, ColabFold/AF2, Chai-1, and Protenix outputs as well
//! as direct in-memory array inputs.

pub mod contacts;
pub mod native_iptm;
pub mod npy;
pub mod readers;
pub mod scoring;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::str::FromStr;

use contacts::{prepare_geometry, MoleculeGeometry};
use native_iptm::{read_native_confidences, NativeConfidences};
use readers::{classify_atoms, format_unit_key, infer_tokens, read_atoms, read_pae, TokenRecord};
use scoring::calculate_scores;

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
    let pae_data = read_pae(pae_path, "pae")?;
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
    if chains.len() != n {
        return Err(format!(
            "chains length ({}) does not match coords length ({})",
            chains.len(),
            n
        ));
    }
    if token_types.len() != n {
        return Err(format!(
            "token_types length ({}) does not match coords length ({})",
            token_types.len(),
            n
        ));
    }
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
    if let Some(rn) = options.resnames {
        if rn.len() != n {
            return Err(format!(
                "resnames length ({}) does not match coords length ({})",
                rn.len(),
                n
            ));
        }
    }
    if let Some(rnum) = options.resnums {
        if rnum.len() != n {
            return Err(format!(
                "resnums length ({}) does not match coords length ({})",
                rnum.len(),
                n
            ));
        }
    }
    if let Some(an) = options.atom_names {
        if an.len() != n {
            return Err(format!(
                "atom_names length ({}) does not match coords length ({})",
                an.len(),
                n
            ));
        }
    }
    if let Some(fv) = options.frame_valid {
        if fv.len() != n {
            return Err(format!(
                "frame_valid length ({}) does not match coords length ({})",
                fv.len(),
                n
            ));
        }
    }
    if let Some(p) = options.plddt {
        if p.len() != n {
            return Err(format!(
                "plddt length ({}) does not match coords length ({})",
                p.len(),
                n
            ));
        }
    }

    let parsed_types: Vec<MolType> = token_types
        .iter()
        .map(|s| s.parse::<MolType>())
        .collect::<Result<_, _>>()?;

    // Track per-chain residue counter for default resnums.
    let mut chain_counts: HashMap<&str, usize> = HashMap::new();
    let mut tokens = Vec::with_capacity(n);

    for i in 0..n {
        let mtype = parsed_types[i];
        let chain = &chains[i];
        let count = chain_counts.entry(chain.as_str()).or_insert(0);
        *count += 1;

        let resname = options
            .resnames
            .map(|r| r[i].clone())
            .unwrap_or_else(|| match mtype {
                MolType::Protein => "ALA".to_string(),
                MolType::NucleicAcid => {
                    let lower = token_types[i].trim().to_ascii_lowercase();
                    if lower == "dna" {
                        "DA".to_string()
                    } else if lower == "rna" {
                        "A".to_string()
                    } else {
                        "NUC".to_string()
                    }
                }
                MolType::Ligand => "LIG".to_string(),
                MolType::Ion => "ION".to_string(),
            });

        let resnum = options
            .resnums
            .map(|r| r[i].clone())
            .unwrap_or_else(|| count.to_string());

        let atom_name = options
            .atom_names
            .map(|a| a[i].clone())
            .unwrap_or_else(|| match mtype {
                MolType::Protein => "CA".to_string(),
                MolType::NucleicAcid => "C3'".to_string(),
                MolType::Ligand | MolType::Ion => format!("A{}", i + 1),
            });

        let frame_valid = options
            .frame_valid
            .map(|f| f[i] && mtype != MolType::Ion)
            .unwrap_or(mtype != MolType::Ion);

        let token_id = i + 1;
        let is_atom_token = matches!(mtype, MolType::Ligand | MolType::Ion);
        let unit_key = format_unit_key(chain, &resnum, &resname, mtype, token_id);

        tokens.push(TokenRecord {
            token_id,
            chain: chain.clone(),
            resnum,
            resname,
            mol_type: mtype,
            is_atom_token,
            atom_name,
            coords: coords[i],
            b_factor: options.plddt.map(|p| p[i]).unwrap_or(0.0),
            frame_valid,
            unit_key,
        });
    }

    // Build per-chain geometries from token coordinates.
    let mut grouped_coords: HashMap<String, (Vec<[f64; 3]>, Vec<String>)> = HashMap::new();
    for tok in &tokens {
        let entry = grouped_coords
            .entry(tok.chain.clone())
            .or_insert_with(|| (Vec::new(), Vec::new()));
        entry.0.push(tok.coords);
        entry.1.push(tok.unit_key.clone());
    }
    let mut geometries = HashMap::with_capacity(grouped_coords.len());
    for (chain, (c, u)) in grouped_coords {
        geometries.insert(chain, MoleculeGeometry::from_coords(c, u)?);
    }

    let native = options
        .native_iptm
        .map(NativeConfidences::from_pair_map)
        .unwrap_or_default();

    calculate_scores(pae, n, &tokens, &geometries, &native, options.plddt, params)
}
