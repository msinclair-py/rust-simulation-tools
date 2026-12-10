pub mod ipsae2;
pub mod parser;
pub mod scoring;

pub use ipsae2::{
    compute_ipsae2, compute_ipsae2_from_arrays, Ipsae2ArrayOptions, Ipsae2PairScore, Ipsae2Params,
    IpsaeSource, MolType, PaeCutoffApplied,
};

use std::collections::HashMap;
use std::path::Path;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChainType {
    Protein,
    NucleicAcid,
}

impl FromStr for ChainType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("protein") {
            Ok(ChainType::Protein)
        } else if trimmed.eq_ignore_ascii_case("nucleic_acid") {
            Ok(ChainType::NucleicAcid)
        } else {
            Err(format!(
                "Unrecognized chain type '{}'; expected 'protein' or 'nucleic_acid'",
                s
            ))
        }
    }
}

pub struct Structure {
    pub coords: Vec<[f64; 3]>,
    pub chains: Vec<String>,
    pub chain_types: HashMap<String, ChainType>,
}

pub struct ScoringParams {
    pub pdockq_cutoff: f64,
    pub pae_cutoff: f64,
}

impl Default for ScoringParams {
    fn default() -> Self {
        Self {
            pdockq_cutoff: 8.0,
            pae_cutoff: 12.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChainPairScore {
    pub chain1: String,
    pub chain2: String,
    pub pdockq: f64,
    pub pdockq2: f64,
    pub lis: f64,
    pub iptm: f64,
    pub ipsae: f64,
}

#[derive(Debug, Clone)]
pub struct IpsaeResult {
    pub directed_pairs: Vec<ChainPairScore>,
    pub max_pairs: Vec<ChainPairScore>,
}

pub fn compute_ipsae(
    structure_path: &Path,
    plddt: &[f64],
    pae: &[f64],
    params: &ScoringParams,
) -> Result<IpsaeResult, String> {
    let structure = parser::parse_structure(structure_path)?;
    scoring::compute_ipsae_scores(&structure, plddt, pae, params)
}

pub fn compute_ipsae_from_arrays(
    coords: &[[f64; 3]],
    chains: &[String],
    chain_types: &HashMap<String, String>,
    plddt: &[f64],
    pae: &[f64],
    params: &ScoringParams,
) -> Result<IpsaeResult, String> {
    let parsed_chain_types: HashMap<String, ChainType> = chain_types
        .iter()
        .map(|(chain, ty)| Ok((chain.clone(), ty.parse::<ChainType>()?)))
        .collect::<Result<_, String>>()?;

    let structure = Structure {
        coords: coords.to_vec(),
        chains: chains.to_vec(),
        chain_types: parsed_chain_types,
    };

    scoring::compute_ipsae_scores(&structure, plddt, pae, params)
}
