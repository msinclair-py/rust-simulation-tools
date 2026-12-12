#![allow(dead_code)]

//! GAFF2 atom typing, bond typing, ring/aromaticity detection, and charge calculation.
//!
//! Provides a pure-Rust replacement for AmberTools antechamber.
//! Supports GAFF2 atom typing, Gasteiger charges, and AM1-BCC charges.

pub(crate) mod aromatic;
pub(crate) mod atomtype;
pub(crate) mod bcc;
pub(crate) mod bondtype;
pub(crate) mod data;
pub(crate) mod equivalence;
pub(crate) mod gasteiger;
pub(crate) mod molecule;
pub mod parmchk2;
pub mod prepgen;

pub use molecule::{AcAtom, AcBond, AcMolecule, AromaticType, BondOrder};
pub use parmchk2::{
    generate_frcmod, generate_frcmod_file, generate_frcmod_from_file, generate_frcmod_with_base,
    EstimatedTerm, Parmchk2Config, Parmchk2Result, ParmchkTermKind,
};
pub use prepgen::{prepare_residue, prepare_residue_from_mol2_file, PrepareResidueConfig};

/// Charge calculation method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChargeMethod {
    /// AM1-BCC charges (AM1 Mulliken + bond charge corrections).
    Am1Bcc,
    /// Gasteiger electronegativity equalization charges.
    Gasteiger,
}

impl std::str::FromStr for ChargeMethod {
    type Err = String;

    /// Accepts `am1bcc`/`am1-bcc` and `gasteiger`/`gas` (in their common casings).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "am1bcc" | "AM1BCC" | "am1-bcc" | "AM1-BCC" => Ok(Self::Am1Bcc),
            "gasteiger" | "Gasteiger" | "GASTEIGER" | "gas" => Ok(Self::Gasteiger),
            _ => Err(format!(
                "Unknown charge method '{s}'. Use 'am1bcc' or 'gasteiger'"
            )),
        }
    }
}

/// Configuration for antechamber parameterization.
#[derive(Debug, Clone)]
pub struct AntechamberConfig {
    /// Net molecular charge.
    pub net_charge: i32,
    /// Charge calculation method.
    pub charge_method: ChargeMethod,
    /// Whether to optimize ligand geometry with AM1 before computing AM1-BCC
    /// charges (default: `true`, matching AmberTools `antechamber -c bcc` / `sqm`).
    ///
    /// Set to `false` for fast single-point AM1-BCC charges (`sqm` with `maxcyc=0`).
    /// Input 3D coordinates on the returned molecule are always preserved.
    pub optimize_geometry: bool,
}

impl Default for AntechamberConfig {
    fn default() -> Self {
        Self {
            net_charge: 0,
            charge_method: ChargeMethod::Am1Bcc,
            optimize_geometry: true,
        }
    }
}

/// Result of antechamber parameterization.
#[derive(Debug, Clone)]
pub struct AntechamberResult {
    /// The parameterized molecule with atom types and charges.
    pub molecule: AcMolecule,
}

/// Run the full antechamber pipeline.
///
/// Pipeline: ring detection -> aromaticity -> bond typing -> atom typing -> charges -> equivalence
pub fn run_antechamber(
    mut mol: AcMolecule,
    config: &AntechamberConfig,
) -> Result<AntechamberResult, String> {
    // Step 1: Ring detection
    let graph = rst_core::graph::MolGraph::new(
        mol.atoms.len(),
        &mol.bonds
            .iter()
            .map(|b| (b.atom1, b.atom2))
            .collect::<Vec<_>>(),
    );
    let rings = graph.find_rings(9);

    // Store ring membership (keep multiplicity so rules like `1RG6` can distinguish
    // single-ring atoms such as biphenyl from fused bridgeheads such as naphthalene).
    for ring in &rings {
        for &atom_idx in &ring.atoms {
            mol.atoms[atom_idx].ring_sizes.push(ring.atoms.len());
        }
        for i in 0..ring.atoms.len() {
            let a1 = ring.atoms[i];
            let a2 = ring.atoms[(i + 1) % ring.atoms.len()];
            for bond in &mut mol.bonds {
                if (bond.atom1 == a1 && bond.atom2 == a2) || (bond.atom1 == a2 && bond.atom2 == a1)
                {
                    bond.in_ring = true;
                }
            }
        }
    }

    // Step 2: Bond type perception
    bondtype::perceive_bond_types(&mut mol)?;

    // Step 3: Aromaticity detection
    let coords: Vec<[f64; 3]> = mol.atoms.iter().map(|a| a.position).collect();
    aromatic::detect_aromaticity(&mut mol, &rings, &coords)?;

    // Step 4: GAFF2 atom typing
    atomtype::assign_gaff2_types(&mut mol)?;

    // Step 5: BCC atom typing
    atomtype::assign_bcc_types(&mut mol)?;

    // Step 6: Charge calculation
    match config.charge_method {
        ChargeMethod::Am1Bcc => {
            bcc::compute_am1bcc_charges(&mut mol, config.net_charge, config.optimize_geometry)?;
        }
        ChargeMethod::Gasteiger => {
            gasteiger::compute_gasteiger_charges(&mut mol)?;
        }
    }

    // Step 7: Equivalence averaging
    equivalence::average_equivalent_charges(&mut mol);

    Ok(AntechamberResult { molecule: mol })
}

/// Why a ligand file could not be parameterized.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LigandFileError {
    /// The file extension is not one of `sdf`, `mol`, `mol2` (holds the extension).
    UnsupportedFormat(String),
    /// The file could not be read or parsed.
    Read(String),
    /// The file parsed but contained no molecules.
    Empty,
    /// The antechamber pipeline rejected the molecule.
    Parameterize(String),
    /// The output mol2 file could not be written.
    Write(String),
}

impl std::fmt::Display for LigandFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedFormat(ext) => write!(
                f,
                "Unsupported ligand format '{ext}'. Use .sdf, .mol, or .mol2"
            ),
            Self::Read(msg) | Self::Parameterize(msg) | Self::Write(msg) => f.write_str(msg),
            Self::Empty => f.write_str("No molecules found in ligand file"),
        }
    }
}

impl std::error::Error for LigandFileError {}

fn parse_sdf_ligand(content: &str) -> Result<AcMolecule, LigandFileError> {
    let mols = rst_core::sdf::parse_sdf(content).map_err(LigandFileError::Read)?;
    let first = mols.first().ok_or(LigandFileError::Empty)?;
    Ok(AcMolecule::from_sdf(first))
}

fn parse_mol2_ligand(content: &str) -> Result<AcMolecule, LigandFileError> {
    let mol2 = rst_core::mol2::parse_mol2(content).map_err(LigandFileError::Read)?;
    Ok(AcMolecule::from_mol2(&mol2))
}

/// Read the first molecule from an SDF (`.sdf`, `.mol`) or mol2 (`.mol2`) file.
pub fn read_ligand(path: &std::path::Path) -> Result<AcMolecule, LigandFileError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    match ext.as_str() {
        "sdf" | "mol" => {
            let content = std::fs::read_to_string(path)
                .map_err(|e| LigandFileError::Read(format!("Failed to read SDF file: {e}")))?;
            parse_sdf_ligand(&content)
        }
        "mol2" => {
            let content = std::fs::read_to_string(path)
                .map_err(|e| LigandFileError::Read(format!("Failed to read mol2 file: {e}")))?;
            parse_mol2_ligand(&content)
        }
        _ => Err(LigandFileError::UnsupportedFormat(ext)),
    }
}

/// Parse an SDF string and run the full antechamber pipeline on the first molecule.
pub fn parameterize_sdf(
    content: &str,
    config: &AntechamberConfig,
) -> Result<AntechamberResult, LigandFileError> {
    let mol = parse_sdf_ligand(content)?;
    run_antechamber(mol, config).map_err(LigandFileError::Parameterize)
}

/// Parse a mol2 string and run the full antechamber pipeline on it.
pub fn parameterize_mol2(
    content: &str,
    config: &AntechamberConfig,
) -> Result<AntechamberResult, LigandFileError> {
    let mol = parse_mol2_ligand(content)?;
    run_antechamber(mol, config).map_err(LigandFileError::Parameterize)
}

/// Read a ligand file and run the full antechamber pipeline on it.
pub fn parameterize_file(
    path: &std::path::Path,
    config: &AntechamberConfig,
) -> Result<AntechamberResult, LigandFileError> {
    let mol = read_ligand(path)?;
    run_antechamber(mol, config).map_err(LigandFileError::Parameterize)
}

/// Read a ligand file, run the antechamber pipeline, and write the result as a mol2 file.
pub fn parameterize_file_to_mol2(
    input_path: &std::path::Path,
    output_path: &std::path::Path,
    config: &AntechamberConfig,
) -> Result<rst_core::mol2::Mol2Molecule, LigandFileError> {
    let result = parameterize_file(input_path, config)?;
    let mol2 = to_mol2(&result);
    rst_core::mol2::write_mol2_file(&mol2, output_path).map_err(LigandFileError::Write)?;
    Ok(mol2)
}

/// Convert an antechamber result to a mol2 molecule for output.
pub fn to_mol2(result: &AntechamberResult) -> rst_core::mol2::Mol2Molecule {
    let mol = &result.molecule;

    let atoms: Vec<rst_core::mol2::Mol2Atom> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| rst_core::mol2::Mol2Atom {
            id: i + 1,
            name: a.name.clone(),
            position: a.position,
            atom_type: a.gaff2_type.clone(),
            residue_id: 1,
            residue_name: mol.name.clone(),
            charge: a.charge,
        })
        .collect();

    let bonds: Vec<rst_core::mol2::Mol2Bond> = mol
        .bonds
        .iter()
        .map(|b| {
            let bt = match b.order {
                molecule::BondOrder::Single => "1".to_string(),
                molecule::BondOrder::Double => "2".to_string(),
                molecule::BondOrder::Triple => "3".to_string(),
                molecule::BondOrder::Aromatic => "ar".to_string(),
                molecule::BondOrder::Amide => "am".to_string(),
                molecule::BondOrder::Deloc => "du".to_string(),
            };
            rst_core::mol2::Mol2Bond {
                atom1: b.atom1,
                atom2: b.atom2,
                bond_type: bt,
            }
        })
        .collect();

    rst_core::mol2::Mol2Molecule {
        name: mol.name.clone(),
        atoms,
        bonds,
        substructures: vec![rst_core::mol2::Mol2Substructure {
            id: 1,
            name: mol.name.clone(),
            root_atom: 0,
        }],
    }
}
