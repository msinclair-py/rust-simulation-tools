//! High-level system builder API (tleap replacement).
//!
//! [`SystemBuilder`] provides a programmatic, builder-pattern interface for
//! constructing solvated, parameterized molecular systems from PDB, mol2,
//! and mmCIF input files. The output is a set of AMBER prmtop/inpcrd/PDB
//! files ready for simulation or minimization.
//!
//! # Example (Rust)
//!
//! ```no_run
//! use rst_tleap::SystemBuilder;
//! use rst_tleap::ions::IonCount;
//! use std::path::Path;
//!
//! let mut builder = SystemBuilder::new();
//! builder.load_protein_ff19sb().unwrap();
//! builder.load_water_opc().unwrap();
//!
//! let mut system = builder.load_pdb(Path::new("protein.pdb")).unwrap();
//! builder.solvate_box(&mut system, 12.0, 1.0).unwrap();
//! builder.add_ions(&mut system, "Na+", IonCount::Neutralize).unwrap();
//! builder.write_amber(&system, Path::new("system")).unwrap();
//! ```

use std::path::Path;
use std::sync::OnceLock;

use rst_core::amber::inpcrd::{write_inpcrd, Inpcrd};
use rst_core::amber::prmtop_writer::write_prmtop;
use rst_core::element;
use rst_core::forcefield::atom_types::element_from_type_or_name;
use rst_core::forcefield::data;
use rst_core::forcefield::frcmod::parse_frcmod;
use rst_core::forcefield::parameters::ParameterSet;
use rst_core::forcefield::parm_dat::parse_parm_dat;
use rst_core::forcefield::residue_lib::{
    parse_lib, parse_lib_templates, ResidueLibrary, ResidueTemplate,
};
use rst_core::mmcif::{parse_mmcif_file, CifStructure};
use rst_core::mol2::{parse_mol2_file, Mol2Molecule};
use rst_core::pdb::{parse_pdb_file, PdbSsbond, PdbStructure, UnitCell};
use rst_core::pdb_writer::{write_pdb, PdbCryst1, PdbWriteAtom, PdbWriteData};
use rst_core::residues;
use rst_core::topology::{BornRadiiSet, Topology};

use crate::ions::{add_ions, add_salt, IonConfig, IonCount};
use crate::parameterize::{build_topology_with_born_radii, generate_inpcrd_data};
use crate::reconstruct::{build_residue_from_template, RawInputAtom};
use crate::solvate::{solvate_box, SolvateConfig};
use crate::system::{Atom, Bond, System};

// ===========================================================================
// Cached embedded force fields (parsed once per process via OnceLock)
// ===========================================================================

fn cached_atomic_ions_lib() -> &'static ResidueLibrary {
    static LIB: OnceLock<ResidueLibrary> = OnceLock::new();
    LIB.get_or_init(|| parse_lib(data::ATOMIC_IONS_LIB).expect("embedded atomic_ions.lib"))
}

fn cached_ff19sb() -> &'static (ParameterSet, ResidueLibrary) {
    static FF: OnceLock<(ParameterSet, ResidueLibrary)> = OnceLock::new();
    FF.get_or_init(|| {
        let mut params = parse_parm_dat(data::PARM19_DAT).expect("embedded parm19.dat");
        params.overlay(&parse_frcmod(data::FRCMOD_FF19SB).expect("embedded frcmod.ff19SB"));
        let mut lib = parse_lib(data::AMINO19_LIB).expect("embedded amino19.lib");
        lib.merge(&parse_lib(data::AMINOCT12_LIB).expect("embedded aminoct12.lib"));
        lib.merge(&parse_lib(data::AMINONT12_LIB).expect("embedded aminont12.lib"));
        (params, lib)
    })
}

fn cached_ff14sb() -> &'static (ParameterSet, ResidueLibrary) {
    static FF: OnceLock<(ParameterSet, ResidueLibrary)> = OnceLock::new();
    FF.get_or_init(|| {
        let mut params = parse_parm_dat(data::PARM10_DAT).expect("embedded parm10.dat");
        params.overlay(&parse_frcmod(data::FRCMOD_FF14SB).expect("embedded frcmod.ff14SB"));
        let mut lib = parse_lib(data::AMINO12_LIB).expect("embedded amino12.lib");
        lib.merge(&parse_lib(data::AMINOCT12_LIB).expect("embedded aminoct12.lib"));
        lib.merge(&parse_lib(data::AMINONT12_LIB).expect("embedded aminont12.lib"));
        (params, lib)
    })
}

fn cached_phosaa19sb() -> &'static (ParameterSet, ResidueLibrary) {
    static FF: OnceLock<(ParameterSet, ResidueLibrary)> = OnceLock::new();
    FF.get_or_init(|| {
        let params = parse_frcmod(data::FRCMOD_PHOSAA19SB).expect("embedded frcmod.phosaa19SB");
        let lib = parse_lib(data::PHOSAA19SB_LIB).expect("embedded phosaa19SB.lib");
        (params, lib)
    })
}

fn cached_dna_ol15() -> &'static (ParameterSet, ResidueLibrary) {
    static FF: OnceLock<(ParameterSet, ResidueLibrary)> = OnceLock::new();
    FF.get_or_init(|| {
        let mut params = parse_parm_dat(data::PARM10_DAT).expect("embedded parm10.dat");
        params.overlay(&parse_frcmod(data::FRCMOD_DNA_OL15).expect("embedded frcmod.DNA.OL15"));
        let lib = parse_lib(data::DNA_OL15_LIB).expect("embedded DNA.OL15.lib");
        (params, lib)
    })
}

fn cached_dna_ol21() -> &'static (ParameterSet, ResidueLibrary) {
    static FF: OnceLock<(ParameterSet, ResidueLibrary)> = OnceLock::new();
    FF.get_or_init(|| {
        let mut params = parse_parm_dat(data::PARM10_DAT).expect("embedded parm10.dat");
        params.overlay(
            &parse_frcmod(data::FRCMOD_DNA_OL21).expect("embedded ff-nucleic-OL21.frcmod"),
        );
        let lib = parse_lib(data::DNA_OL21_LIB).expect("embedded ff-nucleic-OL21.lib");
        (params, lib)
    })
}

fn cached_rna_ol3() -> &'static (ParameterSet, ResidueLibrary) {
    static FF: OnceLock<(ParameterSet, ResidueLibrary)> = OnceLock::new();
    FF.get_or_init(|| {
        let params = parse_parm_dat(data::PARM10_DAT).expect("embedded parm10.dat");
        let lib = parse_lib(data::RNA_LIB).expect("embedded RNA.lib");
        (params, lib)
    })
}

fn cached_rna_shaw() -> &'static (ParameterSet, ResidueLibrary) {
    static FF: OnceLock<(ParameterSet, ResidueLibrary)> = OnceLock::new();
    FF.get_or_init(|| {
        let mut params = parse_parm_dat(data::PARM10_DAT).expect("embedded parm10.dat");
        params.overlay(&parse_frcmod(data::FRCMOD_SHAW).expect("embedded frcmod.shaw"));
        let lib = parse_lib(data::RNA_SHAW_LIB).expect("embedded RNA_Shaw.lib");
        (params, lib)
    })
}

fn cached_lipid21() -> &'static (ParameterSet, ResidueLibrary) {
    static FF: OnceLock<(ParameterSet, ResidueLibrary)> = OnceLock::new();
    FF.get_or_init(|| {
        let params = parse_parm_dat(data::LIPID21_DAT).expect("embedded lipid21.dat");
        let lib = parse_lib(data::LIPID21_LIB).expect("embedded lipid21.lib");
        (params, lib)
    })
}

fn cached_gaff2() -> &'static ParameterSet {
    static FF: OnceLock<ParameterSet> = OnceLock::new();
    FF.get_or_init(|| parse_parm_dat(data::GAFF2_DAT).expect("embedded gaff2.dat"))
}

fn build_water_and_ions_lib(water_name: &str, box_name: &str) -> ResidueLibrary {
    let mut lib = parse_lib_templates(data::SOLVENTS_LIB, &[water_name, box_name])
        .expect("embedded solvents.lib");
    let tmpl = lib
        .get(water_name)
        .cloned()
        .unwrap_or_else(|| panic!("solvents.lib has no {water_name} template"));
    for alias in ["WAT", "HOH"] {
        lib.templates.insert(alias.to_string(), tmpl.clone());
    }
    lib.merge(cached_atomic_ions_lib());
    lib
}

fn cached_water_opc() -> &'static (ParameterSet, ResidueLibrary) {
    static FF: OnceLock<(ParameterSet, ResidueLibrary)> = OnceLock::new();
    FF.get_or_init(|| {
        let mut params = parse_frcmod(data::FRCMOD_OPC).expect("embedded frcmod.opc");
        params
            .overlay(&parse_frcmod(data::FRCMOD_IONS_OPC).expect("embedded frcmod.ionslm_126_opc"));
        let lib = build_water_and_ions_lib("OPC", "OPCBOX");
        (params, lib)
    })
}

fn cached_water_tip3p() -> &'static (ParameterSet, ResidueLibrary) {
    static FF: OnceLock<(ParameterSet, ResidueLibrary)> = OnceLock::new();
    FF.get_or_init(|| {
        let mut params = parse_frcmod(data::FRCMOD_TIP3P).expect("embedded frcmod.tip3p");
        params.overlay(
            &parse_frcmod(data::FRCMOD_IONS1LM_TIP3P).expect("embedded frcmod.ions1lm_126_tip3p"),
        );
        params.overlay(
            &parse_frcmod(data::FRCMOD_IONSJC_TIP3P).expect("embedded frcmod.ionsjc_tip3p"),
        );
        params.overlay(
            &parse_frcmod(data::FRCMOD_IONS234LM_TIP3P)
                .expect("embedded frcmod.ions234lm_126_tip3p"),
        );
        let lib = build_water_and_ions_lib("TP3", "TIP3PBOX");
        (params, lib)
    })
}

// ===========================================================================
// SystemBuilder
// ===========================================================================

/// Active water model loaded on a [`SystemBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaterModel {
    /// 4-point OPC water model (`OPCBOX`, `WAT`/`HOH` -> `OPC`).
    Opc,
    /// 3-point TIP3P water model (`TIP3PBOX`, `WAT`/`HOH` -> `TP3`).
    Tip3p,
}

/// Terminal position along a polymer chain (N-terminal / 5' vs C-terminal / 3').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TerminalPosition {
    Head,
    Tail,
}

/// PDB residue name mapping for terminal residues: `(position, pdb_name, amber_name)`.
type PdbResMap = Vec<(TerminalPosition, String, String)>;

/// Optional callback invoked during PDB/mmCIF loading to override residue names.
type ResidueRenamer<'a> = &'a mut dyn FnMut(char, i32, &str) -> Option<String>;

/// Options for loading and parameterizing a small-molecule ligand in [`SystemBuilder`].
#[derive(Debug, Clone)]
pub struct LigandOptions {
    /// Net molecular charge (default: `0`).
    pub net_charge: i32,
    /// Charge calculation method (default: `ChargeMethod::Am1Bcc`).
    pub charge_method: rst_antechamber::ChargeMethod,
    /// Optimize ligand geometry with AM1 before computing AM1-BCC charges
    /// (default: `true`, matching AmberTools `antechamber -c bcc` / `sqm`).
    pub optimize_geometry: bool,
    /// Automatically apply Empirical parameter fallback (`parmchk2`) for any
    /// missing GAFF2 bonded parameters and overlay them onto this builder's
    /// [`ParameterSet`] (default: `true`).
    pub auto_fallback: bool,
    /// Allow unresolved `ATTN, need revision` terms when `auto_fallback` is
    /// enabled instead of failing fast (default: `false`).
    pub allow_attn: bool,
}

impl Default for LigandOptions {
    fn default() -> Self {
        Self {
            net_charge: 0,
            charge_method: rst_antechamber::ChargeMethod::Am1Bcc,
            optimize_geometry: true,
            auto_fallback: true,
            allow_attn: false,
        }
    }
}

/// High-level builder for constructing molecular systems.
///
/// Stages force-field parameters, residue templates, and terminal residue
/// mappings directly, and exposes a clean API for the full tleap workflow:
/// load force fields, load structures, combine, solvate, add ions,
/// parameterize, and write output files.
pub struct SystemBuilder {
    /// Merged force-field parameter set (parm.dat + frcmod overlays).
    params: ParameterSet,
    /// Loaded residue template library (.lib / .off files).
    residue_lib: ResidueLibrary,
    /// Terminal residue name mapping (0 = N-terminal, 1 = C-terminal).
    pdb_res_map: PdbResMap,
    /// Born radii set assigned during parameterization (defaults to `Mbondi`).
    born_radii: BornRadiiSet,
    /// Whether GAFF2 parameters have been loaded into `self.params`.
    gaff2_loaded: bool,
    /// Active water model (`None` until `load_water_opc` or `load_water_tip3p` is called).
    water_model: Option<WaterModel>,
    /// Automatically detect disulfide bridges (`SSBOND` and/or `SG`–`SG < 2.5 Å`)
    /// during PDB/mmCIF loading, renaming `CYS` → `CYX`, dropping `HG`, and
    /// adding the `SG`–`SG` covalent bond (default: `true`).
    auto_detect_disulfides: bool,
}

impl SystemBuilder {
    /// Create a new builder with no force fields loaded.
    pub fn new() -> Self {
        Self {
            params: ParameterSet::new(),
            residue_lib: ResidueLibrary::new(),
            pdb_res_map: Vec::new(),
            born_radii: BornRadiiSet::Mbondi,
            gaff2_loaded: false,
            water_model: None,
            auto_detect_disulfides: true,
        }
    }

    /// Return the active water model, if one has been loaded.
    pub fn water_model(&self) -> Option<WaterModel> {
        self.water_model
    }

    /// Return whether automatic disulfide detection on structure loading is enabled.
    pub fn auto_detect_disulfides(&self) -> bool {
        self.auto_detect_disulfides
    }

    /// Enable or disable automatic disulfide detection (`SSBOND` records and/or
    /// `SG`–`SG < 2.5 Å` → `CYX`, drop `HG`, add `SG`–`SG` bond) on `load_pdb`
    /// and `load_mmcif` (default: `true`).
    pub fn set_auto_detect_disulfides(&mut self, enabled: bool) -> &mut Self {
        self.auto_detect_disulfides = enabled;
        self
    }

    /// Set the Born radii set assigned during parameterization (default: [`BornRadiiSet::Mbondi`]).
    pub fn set_born_radii(&mut self, set: BornRadiiSet) -> &mut Self {
        self.born_radii = set;
        self
    }

    // -----------------------------------------------------------------------
    // Force field loading
    // -----------------------------------------------------------------------

    fn extend_protein_terminal_map(&mut self) {
        self.pdb_res_map.extend([
            (TerminalPosition::Head, "ALA".into(), "NALA".into()),
            (TerminalPosition::Tail, "ALA".into(), "CALA".into()),
            (TerminalPosition::Head, "ARG".into(), "NARG".into()),
            (TerminalPosition::Tail, "ARG".into(), "CARG".into()),
            (TerminalPosition::Head, "ASN".into(), "NASN".into()),
            (TerminalPosition::Tail, "ASN".into(), "CASN".into()),
            (TerminalPosition::Head, "ASP".into(), "NASP".into()),
            (TerminalPosition::Tail, "ASP".into(), "CASP".into()),
            (TerminalPosition::Head, "CYS".into(), "NCYS".into()),
            (TerminalPosition::Tail, "CYS".into(), "CCYS".into()),
            (TerminalPosition::Head, "CYX".into(), "NCYX".into()),
            (TerminalPosition::Tail, "CYX".into(), "CCYX".into()),
            (TerminalPosition::Head, "GLN".into(), "NGLN".into()),
            (TerminalPosition::Tail, "GLN".into(), "CGLN".into()),
            (TerminalPosition::Head, "GLU".into(), "NGLU".into()),
            (TerminalPosition::Tail, "GLU".into(), "CGLU".into()),
            (TerminalPosition::Head, "GLY".into(), "NGLY".into()),
            (TerminalPosition::Tail, "GLY".into(), "CGLY".into()),
            (TerminalPosition::Head, "HID".into(), "NHID".into()),
            (TerminalPosition::Tail, "HID".into(), "CHID".into()),
            (TerminalPosition::Head, "HIE".into(), "NHIE".into()),
            (TerminalPosition::Tail, "HIE".into(), "CHIE".into()),
            (TerminalPosition::Head, "HIP".into(), "NHIP".into()),
            (TerminalPosition::Tail, "HIP".into(), "CHIP".into()),
            (TerminalPosition::Head, "HYP".into(), "NHYP".into()),
            (TerminalPosition::Tail, "HYP".into(), "CHYP".into()),
            (TerminalPosition::Head, "ILE".into(), "NILE".into()),
            (TerminalPosition::Tail, "ILE".into(), "CILE".into()),
            (TerminalPosition::Head, "LEU".into(), "NLEU".into()),
            (TerminalPosition::Tail, "LEU".into(), "CLEU".into()),
            (TerminalPosition::Head, "LYS".into(), "NLYS".into()),
            (TerminalPosition::Tail, "LYS".into(), "CLYS".into()),
            (TerminalPosition::Head, "MET".into(), "NMET".into()),
            (TerminalPosition::Tail, "MET".into(), "CMET".into()),
            (TerminalPosition::Head, "PHE".into(), "NPHE".into()),
            (TerminalPosition::Tail, "PHE".into(), "CPHE".into()),
            (TerminalPosition::Head, "PRO".into(), "NPRO".into()),
            (TerminalPosition::Tail, "PRO".into(), "CPRO".into()),
            (TerminalPosition::Head, "SER".into(), "NSER".into()),
            (TerminalPosition::Tail, "SER".into(), "CSER".into()),
            (TerminalPosition::Head, "THR".into(), "NTHR".into()),
            (TerminalPosition::Tail, "THR".into(), "CTHR".into()),
            (TerminalPosition::Head, "TRP".into(), "NTRP".into()),
            (TerminalPosition::Tail, "TRP".into(), "CTRP".into()),
            (TerminalPosition::Head, "TYR".into(), "NTYR".into()),
            (TerminalPosition::Tail, "TYR".into(), "CTYR".into()),
            (TerminalPosition::Head, "VAL".into(), "NVAL".into()),
            (TerminalPosition::Tail, "VAL".into(), "CVAL".into()),
            (TerminalPosition::Head, "HIS".into(), "NHIE".into()),
            (TerminalPosition::Tail, "HIS".into(), "CHIE".into()),
        ]);
    }

    fn extend_dna_terminal_map(&mut self) {
        self.pdb_res_map.extend([
            (TerminalPosition::Head, "DG".into(), "DG5".into()),
            (TerminalPosition::Tail, "DG".into(), "DG3".into()),
            (TerminalPosition::Head, "DA".into(), "DA5".into()),
            (TerminalPosition::Tail, "DA".into(), "DA3".into()),
            (TerminalPosition::Head, "DC".into(), "DC5".into()),
            (TerminalPosition::Tail, "DC".into(), "DC3".into()),
            (TerminalPosition::Head, "DT".into(), "DT5".into()),
            (TerminalPosition::Tail, "DT".into(), "DT3".into()),
        ]);
    }

    fn extend_rna_terminal_map(&mut self) {
        self.pdb_res_map.extend([
            (TerminalPosition::Head, "G".into(), "G5".into()),
            (TerminalPosition::Tail, "G".into(), "G3".into()),
            (TerminalPosition::Head, "A".into(), "A5".into()),
            (TerminalPosition::Tail, "A".into(), "A3".into()),
            (TerminalPosition::Head, "C".into(), "C5".into()),
            (TerminalPosition::Tail, "C".into(), "C3".into()),
            (TerminalPosition::Head, "U".into(), "U5".into()),
            (TerminalPosition::Tail, "U".into(), "U3".into()),
        ]);
    }

    /// Load the ff19SB protein force field (parm19.dat + frcmod.ff19SB + amino acid libraries).
    pub fn load_protein_ff19sb(&mut self) -> Result<&mut Self, String> {
        let (params, lib) = cached_ff19sb();
        self.params.overlay(params);
        self.residue_lib.merge(lib);
        self.extend_protein_terminal_map();
        Ok(self)
    }

    /// Load the ff14SB protein force field (parm10.dat + frcmod.ff14SB + amino12 libraries).
    pub fn load_protein_ff14sb(&mut self) -> Result<&mut Self, String> {
        let (params, lib) = cached_ff14sb();
        self.params.overlay(params);
        self.residue_lib.merge(lib);
        self.extend_protein_terminal_map();
        Ok(self)
    }

    /// Load phosphorylated amino acid parameters (`phosaa19SB`: SEP, TPO, PTR, S1P, T1P, Y1P, H1D, H2D, H1E, H2E).
    pub fn load_phosaa19sb(&mut self) -> Result<&mut Self, String> {
        let (params, lib) = cached_phosaa19sb();
        self.params.overlay(params);
        self.residue_lib.merge(lib);
        Ok(self)
    }

    /// Load the DNA.OL15 force field (parm10.dat + frcmod.DNA.OL15 + DNA.OL15.lib).
    pub fn load_dna_ol15(&mut self) -> Result<&mut Self, String> {
        let (params, lib) = cached_dna_ol15();
        self.params.overlay(params);
        self.residue_lib.merge(lib);
        self.extend_dna_terminal_map();
        Ok(self)
    }

    /// Load the DNA.OL21 force field (parm10.dat + ff-nucleic-OL21.frcmod + ff-nucleic-OL21.lib).
    pub fn load_dna_ol21(&mut self) -> Result<&mut Self, String> {
        let (params, lib) = cached_dna_ol21();
        self.params.overlay(params);
        self.residue_lib.merge(lib);
        self.extend_dna_terminal_map();
        Ok(self)
    }

    /// Load the RNA.OL3 force field (parm10.dat + RNA.lib).
    pub fn load_rna_ol3(&mut self) -> Result<&mut Self, String> {
        let (params, lib) = cached_rna_ol3();
        self.params.overlay(params);
        self.residue_lib.merge(lib);
        self.extend_rna_terminal_map();
        Ok(self)
    }

    /// Load the RNA.Shaw force field (parm10.dat + frcmod.shaw + RNA_Shaw.lib).
    pub fn load_rna_shaw(&mut self) -> Result<&mut Self, String> {
        let (params, lib) = cached_rna_shaw();
        self.params.overlay(params);
        self.residue_lib.merge(lib);
        self.extend_rna_terminal_map();
        Ok(self)
    }

    /// Load the Lipid21 force field (lipid21.dat + lipid21.lib).
    pub fn load_lipid21(&mut self) -> Result<&mut Self, String> {
        let (params, lib) = cached_lipid21();
        self.params.overlay(params);
        self.residue_lib.merge(lib);
        Ok(self)
    }

    /// Load the GAFF2 general force field (gaff2.dat).
    pub fn load_gaff2(&mut self) -> Result<&mut Self, String> {
        self.params.overlay(cached_gaff2());
        self.gaff2_loaded = true;
        Ok(self)
    }

    /// Load the OPC water model and associated ion parameters.
    pub fn load_water_opc(&mut self) -> Result<&mut Self, String> {
        let (params, lib) = cached_water_opc();
        self.params.overlay(params);
        self.residue_lib.merge(lib);
        self.water_model = Some(WaterModel::Opc);
        Ok(self)
    }

    /// Load the TIP3P water model and associated Joung–Cheatham / Li–Merz ion parameters.
    pub fn load_water_tip3p(&mut self) -> Result<&mut Self, String> {
        let (params, lib) = cached_water_tip3p();
        self.params.overlay(params);
        self.residue_lib.merge(lib);
        self.water_model = Some(WaterModel::Tip3p);
        Ok(self)
    }

    /// Load a custom `.lib` or `.off` residue library file from disk.
    pub fn load_custom_lib(&mut self, path: &Path) -> Result<&mut Self, String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
        let lib = parse_lib(&content)?;
        self.residue_lib.merge(&lib);
        Ok(self)
    }

    /// Register an in-memory [`ResidueTemplate`] directly (e.g. from `prepare_residue`).
    ///
    /// Replaces any existing template with the same residue name.
    pub fn register_residue_template(&mut self, template: ResidueTemplate) -> &mut Self {
        self.residue_lib.insert(template);
        self
    }

    /// Load a custom `frcmod` parameter modification file from disk.
    pub fn load_custom_frcmod(&mut self, path: &Path) -> Result<&mut Self, String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
        let params = parse_frcmod(&content)?;
        self.params.overlay(&params);
        Ok(self)
    }

    /// Load a custom `parm.dat` parameter file from disk.
    pub fn load_custom_parm_dat(&mut self, path: &Path) -> Result<&mut Self, String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
        let params = parse_parm_dat(&content)?;
        self.params.overlay(&params);
        Ok(self)
    }

    // -----------------------------------------------------------------------
    // Structure loading
    // -----------------------------------------------------------------------

    /// Load a PDB file and convert it to a [`System`].
    ///
    /// Residues are matched against the loaded force field templates to assign
    /// atom types, charges, masses, and intra-residue bonds. Missing hydrogens,
    /// terminal atoms, and sidechain heavy atoms are reconstructed from template
    /// reference coordinates, and disulfides are detected automatically unless
    /// disabled via [`SystemBuilder::set_auto_detect_disulfides`].
    pub fn load_pdb(&self, path: &Path) -> Result<System, String> {
        let pdb = parse_pdb_file(path)?;
        let mut input = input_from_pdb(&pdb);
        self.structure_to_system(&mut input, None)
    }

    /// Load a PDB file with an optional residue-renaming hook invoked as
    /// `renamer(chain_id, res_seq, res_name) -> Option<String>` before
    /// disulfide detection and template matching.
    ///
    /// Returning `Some(new_name)` overrides the residue name (e.g. `HIS` → `HID`/`HIP`,
    /// `ASP` → `ASH`, `GLU` → `GLH`, `CYS` → `CYM`); returning `None` keeps the original.
    pub fn load_pdb_with_renamer<F>(&self, path: &Path, mut renamer: F) -> Result<System, String>
    where
        F: FnMut(char, i32, &str) -> Option<String>,
    {
        let pdb = parse_pdb_file(path)?;
        let mut input = input_from_pdb(&pdb);
        self.structure_to_system(&mut input, Some(&mut renamer))
    }

    /// Load a mol2 file (pre-parameterized by antechamber) and convert to a [`System`].
    ///
    /// Atom types and charges are taken directly from the mol2 file. Bonds are
    /// taken from the `@<TRIPOS>BOND` section.
    pub fn load_mol2(&self, path: &Path) -> Result<System, String> {
        let mol2 = parse_mol2_file(path)?;
        mol2_to_system(&mol2)
    }

    /// Load a ligand file (SDF or mol2) and parameterize it automatically.
    ///
    /// Runs the antechamber pipeline internally to assign GAFF2 atom types
    /// and partial charges (`Am1Bcc` with AM1 geometry optimization by default,
    /// or `Gasteiger`), auto-applies Empirical parameter fallback (`parmchk2`)
    /// into this builder's [`ParameterSet`] (failing fast on `ATTN` terms),
    /// and converts directly to a [`System`] in memory without round-tripping
    /// through mol2.
    ///
    /// For fine-grained control over `optimize_geometry`, `auto_fallback`, or
    /// `allow_attn`, use [`SystemBuilder::load_ligand_with_options`].
    ///
    /// # Arguments
    /// * `path` - Path to the input file (.sdf, .mol, or .mol2).
    /// * `net_charge` - Net molecular charge.
    /// * `charge_method` - Optional charge method (defaults to `ChargeMethod::Am1Bcc`).
    pub fn load_ligand(
        &mut self,
        path: &Path,
        net_charge: i32,
        charge_method: Option<rst_antechamber::ChargeMethod>,
    ) -> Result<System, String> {
        self.load_ligand_with_options(
            path,
            &LigandOptions {
                net_charge,
                charge_method: charge_method.unwrap_or(rst_antechamber::ChargeMethod::Am1Bcc),
                ..Default::default()
            },
        )
    }

    /// Load a ligand file (SDF or mol2) with explicit [`LigandOptions`].
    pub fn load_ligand_with_options(
        &mut self,
        path: &Path,
        options: &LigandOptions,
    ) -> Result<System, String> {
        let config = rst_antechamber::AntechamberConfig {
            net_charge: options.net_charge,
            charge_method: options.charge_method,
            optimize_geometry: options.optimize_geometry,
        };
        let result =
            rst_antechamber::parameterize_file(path, &config).map_err(|e| e.to_string())?;

        if options.auto_fallback {
            self.apply_empirical_fallback(&result.molecule, options.allow_attn)?;
        }

        Ok(System::from(&result))
    }

    /// Run Empirical parameter fallback (`parmchk2`) on a GAFF2-typed molecule
    /// and overlay any estimated missing parameters onto this builder's
    /// [`ParameterSet`].
    pub fn apply_empirical_fallback(
        &mut self,
        mol: &rst_antechamber::AcMolecule,
        allow_attn: bool,
    ) -> Result<rst_antechamber::Parmchk2Result, String> {
        let pchk_cfg = rst_antechamber::Parmchk2Config { allow_attn };
        // Check against `self.params` only if GAFF2 is already loaded; otherwise
        // fall back to embedded `gaff2.dat` so calling `load_protein_ff19sb()`
        // before `load_ligand()` + `load_gaff2()` does not falsely flag GAFF2
        // terms as ATTN.
        let frcmod = if self.gaff2_loaded {
            rst_antechamber::generate_frcmod_with_base(mol, &self.params, &pchk_cfg)?
        } else {
            rst_antechamber::generate_frcmod(mol, &pchk_cfg)?
        };
        self.params.overlay(&frcmod.params);
        Ok(frcmod)
    }

    /// Load an mmCIF file and convert to a [`System`].
    ///
    /// If the file contains biological assembly information, the first
    /// assembly is constructed automatically (symmetry operations are applied).
    pub fn load_mmcif(&self, path: &Path) -> Result<System, String> {
        let cif = parse_mmcif_file(path)?;
        let mut input = input_from_cif(&cif);
        self.structure_to_system(&mut input, None)
    }

    /// Load an mmCIF file with a residue-renaming hook invoked as
    /// `renamer(chain_id, res_seq, res_name) -> Option<String>` before
    /// disulfide detection and template matching.
    pub fn load_mmcif_with_renamer<F>(&self, path: &Path, mut renamer: F) -> Result<System, String>
    where
        F: FnMut(char, i32, &str) -> Option<String>,
    {
        let cif = parse_mmcif_file(path)?;
        let mut input = input_from_cif(&cif);
        self.structure_to_system(&mut input, Some(&mut renamer))
    }

    // -----------------------------------------------------------------------
    // System operations
    // -----------------------------------------------------------------------

    /// Add an explicit covalent bond between two global 0-based atom indices
    /// (matching `tleap`'s `bond` command).
    ///
    /// Validates atom bounds, rejects self-bonds, and deduplicates existing bonds.
    pub fn add_bond(&self, system: &mut System, atom1: usize, atom2: usize) -> Result<(), String> {
        system.add_bond_checked(atom1, atom2)
    }

    /// Add an explicit covalent bond between two atoms identified by 0-based
    /// residue index and atom name (e.g. for disulfides, cyclic peptides, or
    /// covalent protein–ligand links).
    pub fn add_bond_by_name(
        &self,
        system: &mut System,
        res1: usize,
        atom1: &str,
        res2: usize,
        atom2: &str,
    ) -> Result<(), String> {
        system.add_bond_by_name(res1, atom1, res2, atom2)
    }

    /// Combine multiple systems into one.
    ///
    /// All atoms, bonds, and residues are concatenated. Bond indices and
    /// residue atom ranges are offset appropriately.
    pub fn combine(&self, systems: Vec<System>) -> System {
        let mut combined = System::new();

        for sys in systems {
            let atom_offset = combined.atoms.len();
            let residue_offset = combined.residues.len();

            // Copy atoms, updating residue_idx.
            for mut atom in sys.atoms {
                atom.residue_idx += residue_offset;
                combined.atoms.push(atom);
            }

            // Copy residues, updating atom_range.
            for mut res in sys.residues {
                res.atom_range =
                    (res.atom_range.start + atom_offset)..(res.atom_range.end + atom_offset);
                combined.residues.push(res);
            }

            // Copy bonds, updating atom indices.
            for mut bond in sys.bonds {
                bond.atom1 += atom_offset;
                bond.atom2 += atom_offset;
                combined.bonds.push(bond);
            }
        }

        combined
    }

    /// Solvate the system in a rectangular water box matching the active water model
    /// (`OPCBOX` for OPC, `TIP3PBOX` for TIP3P).
    ///
    /// # Arguments
    /// * `system` - System to solvate (modified in place).
    /// * `buffer` - Buffer distance in Angstroms on each side of the solute.
    /// * `closeness` - Scale factor on the sum of solute and solvent van der
    ///   Waals radii below which a water is rejected (tleap's default is 1.0).
    pub fn solvate_box(
        &self,
        system: &mut System,
        buffer: f64,
        closeness: f64,
    ) -> Result<(), String> {
        let water_template = match self.water_model {
            Some(WaterModel::Opc) => self
                .residue_lib
                .get("OPCBOX")
                .or_else(|| self.residue_lib.get("TP4EWBOX"))
                .ok_or("No OPC water box template found. Did you call load_water_opc()?")?,
            Some(WaterModel::Tip3p) => self
                .residue_lib
                .get("TIP3PBOX")
                .ok_or("No TIP3P water box template found. Did you call load_water_tip3p()?")?,
            None => self
                .residue_lib
                .get("OPCBOX")
                .or_else(|| self.residue_lib.get("TIP3PBOX"))
                .or_else(|| self.residue_lib.get("TP4EWBOX"))
                .ok_or("No water box template found. Call load_water_opc() or load_water_tip3p() first.")?,
        };

        let config = SolvateConfig { buffer, closeness };
        let params = &self.params;
        solvate_box(system, water_template, &config, &|t| {
            params.lj(t).map(|lj| lj.radius)
        })
    }

    /// Add ions to a solvated system by replacing water molecules.
    ///
    /// # Arguments
    /// * `system` - The solvated system.
    /// * `ion_name` - Ion residue name (e.g. `"Na+"`, `"Cl-"`, `"K+"`).
    /// * `count` - Number of ions or [`IonCount::Neutralize`].
    pub fn add_ions(
        &self,
        system: &mut System,
        ion_name: &str,
        count: IonCount,
    ) -> Result<usize, String> {
        let config = IonConfig::default();
        add_ions(system, &self.residue_lib, ion_name, count, &config, None)
    }

    /// Add a 1:1 salt (e.g. NaCl, KCl) at a target molar concentration.
    ///
    /// This is a convenience wrapper around [`add_ions`] that:
    /// 1. Neutralizes the system charge with the appropriate counterion.
    /// 2. Adds equal numbers of cation and anion to reach the target
    ///    concentration.
    ///
    /// # Arguments
    /// * `system` - The solvated system.
    /// * `cation` - Cation residue name (e.g. `"Na+"`, `"K+"`).
    /// * `anion` - Anion residue name (e.g. `"Cl-"`).
    /// * `concentration` - Target salt concentration in mol/L (e.g. `0.150`
    ///   for 150 mM).
    ///
    /// # Returns
    /// A tuple `(n_cation, n_anion)` with the total number of each ion placed
    /// (neutralization + excess).
    pub fn add_salt(
        &self,
        system: &mut System,
        cation: &str,
        anion: &str,
        concentration: f64,
    ) -> Result<(usize, usize), String> {
        let config = IonConfig::default();
        add_salt(
            system,
            &self.residue_lib,
            cation,
            anion,
            concentration,
            &config,
            None,
        )
    }

    /// Add ions with custom configuration.
    pub fn add_ions_with_config(
        &self,
        system: &mut System,
        ion_name: &str,
        count: IonCount,
        config: &IonConfig,
        rng_seed: Option<u64>,
    ) -> Result<usize, String> {
        add_ions(system, &self.residue_lib, ion_name, count, config, rng_seed)
    }

    // -----------------------------------------------------------------------
    // Parameterization and output
    // -----------------------------------------------------------------------

    /// Parameterize the system and write prmtop + inpcrd files.
    ///
    /// The `base_path` is used as a prefix: `base_path.prmtop` and
    /// `base_path.inpcrd` are written.
    pub fn write_amber(&self, system: &System, base_path: &Path) -> Result<(), String> {
        let prmtop_path = base_path.with_extension("prmtop");
        let inpcrd_path = base_path.with_extension("inpcrd");
        self.write_amber_files(system, &prmtop_path, &inpcrd_path)
    }

    /// Parameterize the system and write prmtop + inpcrd files to explicit paths.
    pub fn write_amber_files(
        &self,
        system: &System,
        prmtop_path: &Path,
        inpcrd_path: &Path,
    ) -> Result<(), String> {
        let title = prmtop_path
            .file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or("system");

        let topology = self.parameterize(system, title)?;
        let inpcrd_data = generate_inpcrd_data(system, title);

        write_prmtop(&topology, prmtop_path)?;
        write_inpcrd(&inpcrd_data, inpcrd_path)?;

        log::info!(
            "Wrote {} ({} atoms, {} residues)",
            prmtop_path.display(),
            system.n_atoms(),
            system.n_residues(),
        );

        Ok(())
    }

    /// Write only the prmtop file.
    pub fn write_prmtop(&self, system: &System, path: &Path) -> Result<(), String> {
        let title = path
            .file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or("system");
        let topology = self.parameterize(system, title)?;
        write_prmtop(&topology, path)
    }

    /// Write only the inpcrd file.
    pub fn write_inpcrd(&self, system: &System, path: &Path) -> Result<(), String> {
        let title = path
            .file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or("system");
        let inpcrd_data = generate_inpcrd_data(system, title);
        write_inpcrd(&inpcrd_data, path)
    }

    /// Write a PDB file from the system.
    pub fn write_pdb(&self, system: &System, path: &Path) -> Result<(), String> {
        let pdb_data = system_to_pdb_write_data(system);
        write_pdb(&pdb_data, path)
    }

    /// Run the parameterization pipeline and return the system's Topology,
    /// ready to minimize, analyse or write.
    pub fn parameterize(&self, system: &System, title: &str) -> Result<Topology, String> {
        build_topology_with_born_radii(system, &self.params, title, self.born_radii)
    }

    /// Generate inpcrd data without writing to disk.
    pub fn generate_inpcrd(&self, system: &System, title: &str) -> Inpcrd {
        generate_inpcrd_data(system, title)
    }

    /// Read-only access to the staged force-field parameter set.
    pub fn params(&self) -> &ParameterSet {
        &self.params
    }

    /// Read-only access to the staged residue template library.
    pub fn residue_lib(&self) -> &ResidueLibrary {
        &self.residue_lib
    }

    /// Map a standard PDB residue name to its default AMBER residue name.
    fn map_residue_name<'a>(&self, pdb_name: &'a str) -> &'a str {
        match pdb_name {
            "HIS" => "HIE",
            other => other,
        }
    }

    /// Look up the AMBER residue name for a PDB residue at a terminal position.
    fn map_terminal_residue(&self, pdb_name: &str, position: TerminalPosition) -> Option<&str> {
        self.pdb_res_map
            .iter()
            .find(|(pos, name, _)| *pos == position && name == pdb_name)
            .map(|(_, _, amber_name)| amber_name.as_str())
    }

    // -----------------------------------------------------------------------
    // Internal conversion: normalized InputStructure -> System
    // -----------------------------------------------------------------------

    /// Resolve a single normalized residue against the staged templates and
    /// append it to `system`, returning `(system_residue_index, template)`.
    fn append_input_residue<'a>(
        &'a self,
        system: &mut System,
        res: &InputResidue,
        terminal_pos: Option<TerminalPosition>,
        prev_tail_pos: Option<[f64; 3]>,
    ) -> (usize, Option<&'a ResidueTemplate>) {
        let amber_name = self.resolve_residue_name(&res.name, terminal_pos);
        let template = self.residue_lib.get(&amber_name);
        let (atoms, internal_bonds) =
            build_residue_atoms(&res.atoms, template, &amber_name, prev_tail_pos);
        let res_sys_idx = system.add_residue(
            &amber_name,
            res.chain_id,
            res.res_seq,
            atoms,
            internal_bonds,
        );
        (res_sys_idx, template)
    }

    /// Look up the Cartesian coordinate of `res_idx`'s tail atom in `system`, if any.
    fn residue_tail_position(&self, system: &System, res_idx: usize) -> Option<[f64; 3]> {
        let res = &system.residues[res_idx];
        let tmpl = self.residue_lib.get(&res.name)?;
        let tail_name = &tmpl.atoms[tmpl.tail_atom?].name;
        let global_idx = find_atom_by_name(system, res, tail_name)?;
        Some(system.atoms[global_idx].position)
    }

    /// Convert a normalized PDB or mmCIF structure into a [`System`].
    ///
    /// Applies the optional residue-renaming hook, optional automatic disulfide
    /// detection (`SSBOND` and/or `SG`–`SG < 2.5 Å`), polymer-chain segmentation,
    /// template matching + missing-atom reconstruction, and inter-residue +
    /// disulfide covalent bonding.
    fn structure_to_system(
        &self,
        input: &mut InputStructure,
        mut renamer: Option<ResidueRenamer<'_>>,
    ) -> Result<System, String> {
        if let Some(ref mut hook) = renamer {
            for res in &mut input.residues {
                if let Some(new_name) = hook(res.chain_id, res.res_seq, &res.name) {
                    res.name = new_name;
                }
            }
        }

        let disulfide_pairs = if self.auto_detect_disulfides {
            detect_and_prepare_disulfides(input)
        } else {
            Vec::new()
        };

        let mut system = System::new();
        let mut input_to_sys_res: Vec<usize> = vec![0; input.residues.len()];
        let segments = self.segment_polymer_chains(&input.residues);

        for segment in segments {
            match segment {
                ResidueSegment::NonPolymer(res_idx) => {
                    let (sys_idx, _) = self.append_input_residue(
                        &mut system,
                        &input.residues[res_idx],
                        None,
                        None,
                    );
                    input_to_sys_res[res_idx] = sys_idx;
                }
                ResidueSegment::Polymer(indices) => {
                    let n_in_chain = indices.len();
                    let mut prev_res_sys_idx: Option<usize> = None;
                    for (pos_in_chain, &res_idx) in indices.iter().enumerate() {
                        let terminal_pos = if n_in_chain > 1 {
                            if pos_in_chain == 0 {
                                Some(TerminalPosition::Head)
                            } else if pos_in_chain == n_in_chain - 1 {
                                Some(TerminalPosition::Tail)
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        let prev_tail_pos =
                            prev_res_sys_idx.and_then(|pi| self.residue_tail_position(&system, pi));

                        let (res_sys_idx, template) = self.append_input_residue(
                            &mut system,
                            &input.residues[res_idx],
                            terminal_pos,
                            prev_tail_pos,
                        );
                        input_to_sys_res[res_idx] = res_sys_idx;

                        if let Some(prev_idx) = prev_res_sys_idx {
                            self.add_inter_residue_bond(
                                &mut system,
                                prev_idx,
                                res_sys_idx,
                                template,
                            );
                        }
                        prev_res_sys_idx = Some(res_sys_idx);
                    }
                }
            }
        }

        for (r1, r2) in disulfide_pairs {
            let sys_r1 = input_to_sys_res[r1];
            let sys_r2 = input_to_sys_res[r2];
            if let (Ok(sg1), Ok(sg2)) = (
                system.find_atom(sys_r1, "SG"),
                system.find_atom(sys_r2, "SG"),
            ) {
                let _ = system.add_bond_checked(sg1, sg2);
            }
        }

        // A CRYST1 (PDB) or _cell.* (mmCIF) unit cell makes the system periodic.
        if let Some(cell) = &input.unit_cell {
            system.box_dimensions = Some([cell.a, cell.b, cell.c]);
            system.box_angles = Some([cell.alpha, cell.beta, cell.gamma]);
        }

        Ok(system)
    }

    /// Whether a residue participates in polymer chains.
    ///
    /// Waters and ions are always non-polymer. Otherwise, if a template is
    /// loaded for the residue (or its mapped name), polymer membership requires
    /// head or tail connectivity (`head_atom` or `tail_atom`). When no template
    /// is loaded, fall back to `rst_core::residues` polymer classification.
    fn is_polymer_residue(&self, raw_name: &str) -> bool {
        if residues::is_water_residue(raw_name) || residues::is_ion_residue(raw_name) {
            return false;
        }
        let mapped = self.map_residue_name(raw_name);
        if let Some(tmpl) = self.residue_lib.get(mapped) {
            return tmpl.head_atom.is_some() || tmpl.tail_atom.is_some();
        }
        residues::is_protein_residue(mapped)
            || residues::is_nucleic_acid_residue(mapped)
            || residues::is_terminal_cap_residue(mapped)
    }

    /// Whether a residue's loaded template lacks a tail connection (so no
    /// subsequent residue can bond to it, e.g. `NME`, `CALA`, `DA3`).
    fn terminates_polymer_after(&self, raw_name: &str) -> bool {
        let mapped = self.map_residue_name(raw_name);
        self.residue_lib
            .get(mapped)
            .is_some_and(|t| t.tail_atom.is_none())
    }

    /// Whether a residue's loaded template lacks a head connection (so it must
    /// start a new polymer chain, e.g. `ACE`, `NALA`, `DA5`).
    fn starts_new_polymer(&self, raw_name: &str) -> bool {
        let mapped = self.map_residue_name(raw_name);
        self.residue_lib
            .get(mapped)
            .is_some_and(|t| t.head_atom.is_none())
    }

    /// Partition residues into contiguous polymer chains and standalone
    /// non-polymer residues.
    fn segment_polymer_chains(&self, input_residues: &[InputResidue]) -> Vec<ResidueSegment> {
        let mut segments: Vec<ResidueSegment> = Vec::new();
        let mut current_chain: Vec<usize> = Vec::new();
        let mut current_key: Option<&ChainKey> = None;

        for (idx, res) in input_residues.iter().enumerate() {
            if !self.is_polymer_residue(&res.name) {
                if !current_chain.is_empty() {
                    segments.push(ResidueSegment::Polymer(std::mem::take(&mut current_chain)));
                    current_key = None;
                }
                segments.push(ResidueSegment::NonPolymer(idx));
                continue;
            }

            let must_break = current_key.is_some_and(|k| k != &res.chain_key)
                || (!current_chain.is_empty() && self.starts_new_polymer(&res.name));

            if must_break && !current_chain.is_empty() {
                segments.push(ResidueSegment::Polymer(std::mem::take(&mut current_chain)));
            }

            current_chain.push(idx);
            current_key = Some(&res.chain_key);

            if res.ter_after || self.terminates_polymer_after(&res.name) {
                segments.push(ResidueSegment::Polymer(std::mem::take(&mut current_chain)));
                current_key = None;
            }
        }

        if !current_chain.is_empty() {
            segments.push(ResidueSegment::Polymer(current_chain));
        }

        segments
    }

    /// Determine the AMBER residue name, using terminal variants when
    /// `terminal_pos` is `Some(Head)` (N-terminal / 5') or `Some(Tail)` (C-terminal / 3').
    fn resolve_residue_name(
        &self,
        pdb_name: &str,
        terminal_pos: Option<TerminalPosition>,
    ) -> String {
        // Map common PDB names first (e.g. HIS -> HIE).
        let mapped = self.map_residue_name(pdb_name);

        if let Some(pos) = terminal_pos {
            if let Some(term_name) = self.map_terminal_residue(mapped, pos) {
                if self.residue_lib.get(term_name).is_some() {
                    return term_name.to_string();
                }
            }
            if residues::is_nucleic_acid_residue(mapped) {
                let suffix = match pos {
                    TerminalPosition::Head => '5',
                    TerminalPosition::Tail => '3',
                };
                let candidate = format!("{mapped}{suffix}");
                if self.residue_lib.get(&candidate).is_some() {
                    return candidate;
                }
            }
        }

        // Check if the mapped name exists in the library.
        if self.residue_lib.get(mapped).is_some() {
            return mapped.to_string();
        }

        // Fall back to the original PDB name.
        pdb_name.to_string()
    }

    /// Add a backbone bond between the tail atom of the previous residue and
    /// the head atom of the current residue.
    fn add_inter_residue_bond(
        &self,
        system: &mut System,
        prev_res_idx: usize,
        curr_res_idx: usize,
        curr_template: Option<&ResidueTemplate>,
    ) {
        let prev_res = &system.residues[prev_res_idx];
        let curr_res = &system.residues[curr_res_idx];

        // Look up templates for both residues.
        let prev_template = self.residue_lib.get(&prev_res.name);

        // Find tail atom of previous residue.
        let tail_atom = prev_template
            .and_then(|t| t.tail_atom)
            .and_then(|tail_idx| {
                let tail_name = &prev_template.unwrap().atoms[tail_idx].name;
                find_atom_by_name(system, prev_res, tail_name)
            });

        // Find head atom of current residue.
        let head_atom = curr_template
            .and_then(|t| t.head_atom)
            .and_then(|head_idx| {
                let head_name = &curr_template.unwrap().atoms[head_idx].name;
                find_atom_by_name(system, curr_res, head_name)
            });

        if let (Some(tail), Some(head)) = (tail_atom, head_atom) {
            // Newly appended adjacent polymer residues cannot already share a bond.
            system.bonds.push(Bond {
                atom1: tail,
                atom2: head,
            });
        }
    }
}

impl Default for SystemBuilder {
    fn default() -> Self {
        Self::new()
    }
}

// ===========================================================================
// Helpers: mol2 -> System
// ===========================================================================

/// Convert a mol2 molecule (pre-parameterized by antechamber) to a System.
fn mol2_to_system(mol2: &Mol2Molecule) -> Result<System, String> {
    let mut system = System::new();

    // Group atoms by substructure (residue).
    if mol2.substructures.is_empty() {
        // Single residue: all atoms belong to one residue.
        let mut atoms = Vec::with_capacity(mol2.atoms.len());
        for ma in &mol2.atoms {
            atoms.push(mol2_atom_to_system_atom(ma));
        }

        let bonds: Vec<(usize, usize)> = mol2.bonds.iter().map(|b| (b.atom1, b.atom2)).collect();

        let res_name = if mol2.atoms.is_empty() {
            "UNK"
        } else {
            &mol2.atoms[0].residue_name
        };

        system.add_residue(res_name, ' ', 1, atoms, bonds);
    } else {
        // Multiple substructures.
        for (sub_idx, sub) in mol2.substructures.iter().enumerate() {
            // Determine atom range for this substructure.
            let start = sub.root_atom;
            let end = if sub_idx + 1 < mol2.substructures.len() {
                mol2.substructures[sub_idx + 1].root_atom
            } else {
                mol2.atoms.len()
            };

            let mut atoms = Vec::with_capacity(end - start);
            for ma in &mol2.atoms[start..end] {
                atoms.push(mol2_atom_to_system_atom(ma));
            }

            // Collect bonds within this substructure (offset to local indices).
            let mut local_bonds = Vec::new();
            for b in &mol2.bonds {
                if b.atom1 >= start && b.atom1 < end && b.atom2 >= start && b.atom2 < end {
                    local_bonds.push((b.atom1 - start, b.atom2 - start));
                }
            }

            system.add_residue(&sub.name, ' ', sub.id as i32, atoms, local_bonds);
        }

        // Add inter-substructure bonds as system bonds.
        for b in &mol2.bonds {
            let in_same_sub = mol2.substructures.iter().enumerate().any(|(sub_idx, sub)| {
                let start = sub.root_atom;
                let end = if sub_idx + 1 < mol2.substructures.len() {
                    mol2.substructures[sub_idx + 1].root_atom
                } else {
                    mol2.atoms.len()
                };
                b.atom1 >= start && b.atom1 < end && b.atom2 >= start && b.atom2 < end
            });

            if !in_same_sub {
                system.add_bond(b.atom1, b.atom2);
            }
        }
    }

    Ok(system)
}

/// Convert an [`rst_antechamber::AntechamberResult`] directly into a [`System`]
/// without round-tripping through a mol2 intermediate.
impl From<&rst_antechamber::AntechamberResult> for System {
    fn from(result: &rst_antechamber::AntechamberResult) -> Self {
        let mol = &result.molecule;
        let mut system = System::new();

        let atoms: Vec<Atom> = mol
            .atoms
            .iter()
            .map(|a| {
                let elem_entry = element::from_atomic_number(a.atomic_number);
                let symbol = elem_entry.map_or(a.element.as_str(), |e| e.symbol);
                let mass = elem_entry.map_or_else(|| element::mass(symbol), |e| e.mass);
                Atom {
                    name: a.name.clone(),
                    atom_type: a.gaff2_type.clone(),
                    element: symbol.to_string(),
                    charge: a.charge,
                    mass,
                    atomic_number: a.atomic_number as i32,
                    position: a.position,
                    residue_idx: 0,
                }
            })
            .collect();

        let bonds: Vec<(usize, usize)> = mol.bonds.iter().map(|b| (b.atom1, b.atom2)).collect();
        let res_name = if mol.name.trim().is_empty() {
            "UNK"
        } else {
            mol.name.trim()
        };

        system.add_residue(res_name, ' ', 1, atoms, bonds);
        system
    }
}

/// Convert a single mol2 atom to a system atom.
fn mol2_atom_to_system_atom(ma: &rst_core::mol2::Mol2Atom) -> Atom {
    let element = element_from_type_or_name(&ma.atom_type, &ma.name).unwrap_or("X");
    Atom {
        name: ma.name.clone(),
        atom_type: ma.atom_type.clone(),
        element: element.to_string(),
        charge: ma.charge,
        mass: element::mass(element),
        atomic_number: element::atomic_number(element) as i32,
        position: ma.position,
        residue_idx: 0,
    }
}

// ===========================================================================
// Helpers: normalized PDB / mmCIF representation
// ===========================================================================

struct InputAtom {
    name: String,
    element: String,
    position: [f64; 3],
}

#[derive(PartialEq, Eq)]
struct ChainKey {
    auth: String,
    label: String,
}

struct InputResidue {
    name: String,
    chain_id: char,
    chain_key: ChainKey,
    res_seq: i32,
    i_code: char,
    atoms: Vec<InputAtom>,
    ter_after: bool,
}

struct InputStructure {
    residues: Vec<InputResidue>,
    ssbonds: Vec<PdbSsbond>,
    unit_cell: Option<UnitCell>,
}

/// SG–SG distance cutoff in Angstroms for automatic disulfide detection.
const DISULFIDE_SG_CUTOFF_ANGSTROM: f64 = 2.5;

fn is_disulfide_candidate_name(name: &str) -> bool {
    matches!(name, "CYS" | "NCYS" | "CCYS" | "CYX" | "NCYX" | "CCYX")
}

fn rename_to_cyx(name: &str) -> &'static str {
    match name {
        "NCYS" | "NCYX" => "NCYX",
        "CCYS" | "CCYX" => "CCYX",
        _ => "CYX",
    }
}

/// Detect disulfide pairs from PDB `SSBOND` records and/or `SG`–`SG` distance
/// `< 2.5 Å`, rename participating `CYS` residues to `CYX`, drop their `HG`
/// atoms, and return the matched `(res_idx1, res_idx2)` pairs.
fn detect_and_prepare_disulfides(input: &mut InputStructure) -> Vec<(usize, usize)> {
    let n = input.residues.len();
    let mut paired = vec![false; n];
    let mut pairs: Vec<(usize, usize)> = Vec::new();

    // 1. Explicit PDB SSBOND records (skipping crystallographic symmetry-mate bonds).
    for ss in &input.ssbonds {
        if let (Some(s1), Some(s2)) = (&ss.sym1, &ss.sym2) {
            if s1 != s2 {
                continue;
            }
        }
        let r1 = input.residues.iter().position(|r| {
            r.chain_id == ss.chain1 && r.res_seq == ss.res_seq1 && r.i_code == ss.i_code1
        });
        let r2 = input.residues.iter().position(|r| {
            r.chain_id == ss.chain2 && r.res_seq == ss.res_seq2 && r.i_code == ss.i_code2
        });
        if let (Some(i), Some(j)) = (r1, r2) {
            if i != j
                && !paired[i]
                && !paired[j]
                && is_disulfide_candidate_name(&input.residues[i].name)
                && is_disulfide_candidate_name(&input.residues[j].name)
            {
                paired[i] = true;
                paired[j] = true;
                pairs.push((i.min(j), i.max(j)));
            }
        }
    }

    // 2. Geometric SG–SG distance < 2.5 Å among remaining unpaired cysteine candidates.
    let sg_positions: Vec<(usize, [f64; 3])> = input
        .residues
        .iter()
        .enumerate()
        .filter(|&(idx, r)| !paired[idx] && is_disulfide_candidate_name(&r.name))
        .filter_map(|(idx, r)| {
            r.atoms
                .iter()
                .find(|a| a.name == "SG")
                .map(|a| (idx, a.position))
        })
        .collect();

    let cutoff_sq = DISULFIDE_SG_CUTOFF_ANGSTROM * DISULFIDE_SG_CUTOFF_ANGSTROM;
    let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
    for a in 0..sg_positions.len() {
        let (i, pi) = sg_positions[a];
        for &(j, pj) in &sg_positions[a + 1..] {
            let dx = pi[0] - pj[0];
            let dy = pi[1] - pj[1];
            let dz = pi[2] - pj[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < cutoff_sq {
                candidates.push((d2, i, j));
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

    for (_, i, j) in candidates {
        if !paired[i] && !paired[j] {
            paired[i] = true;
            paired[j] = true;
            pairs.push((i.min(j), i.max(j)));
        }
    }

    // Rename CYS -> CYX and drop HG atoms for all paired residues.
    for &(i, j) in &pairs {
        for idx in [i, j] {
            let res = &mut input.residues[idx];
            res.name = rename_to_cyx(&res.name).to_string();
            res.atoms.retain(|a| a.name != "HG");
        }
    }

    pairs
}

enum ResidueSegment {
    Polymer(Vec<usize>),
    NonPolymer(usize),
}

fn input_from_pdb(pdb: &PdbStructure) -> InputStructure {
    let residues = pdb
        .residues
        .iter()
        .map(|res| InputResidue {
            name: res.name.clone(),
            chain_id: res.chain_id,
            chain_key: ChainKey {
                auth: res.chain_id.to_string(),
                label: String::new(),
            },
            res_seq: res.res_seq,
            i_code: res.i_code,
            atoms: res
                .atom_indices
                .iter()
                .map(|&idx| {
                    let a = &pdb.atoms[idx];
                    InputAtom {
                        name: a.name.trim().to_string(),
                        element: a.element.clone(),
                        position: a.position,
                    }
                })
                .collect(),
            ter_after: res.ter_after,
        })
        .collect();

    InputStructure {
        residues,
        ssbonds: pdb.ssbonds.clone(),
        unit_cell: pdb.unit_cell.clone(),
    }
}

fn input_from_cif(cif: &CifStructure) -> InputStructure {
    let mut residues: Vec<InputResidue> = Vec::new();
    let mut current_key: Option<(String, String, i32, String)> = None;

    for cif_atom in &cif.atoms {
        let key = (
            cif_atom.auth_chain_id.clone(),
            cif_atom.chain_id.clone(),
            cif_atom.res_seq,
            cif_atom.ins_code.clone(),
        );

        if current_key.as_ref() != Some(&key) {
            residues.push(InputResidue {
                name: cif_atom.residue_name.clone(),
                chain_id: cif_atom.auth_chain_id.chars().next().unwrap_or(' '),
                chain_key: ChainKey {
                    auth: cif_atom.auth_chain_id.clone(),
                    label: cif_atom.chain_id.clone(),
                },
                res_seq: cif_atom.res_seq,
                i_code: cif_atom.ins_code.chars().next().unwrap_or(' '),
                atoms: Vec::new(),
                ter_after: false,
            });
            current_key = Some(key);
        }

        if let Some(res) = residues.last_mut() {
            res.atoms.push(InputAtom {
                name: cif_atom.name.trim().to_string(),
                element: cif_atom.element.clone(),
                position: cif_atom.position,
            });
        }
    }

    InputStructure {
        residues,
        ssbonds: Vec::new(),
        unit_cell: cif.unit_cell.clone(),
    }
}

/// Build system atoms and internal bonds for a single normalized residue.
fn build_residue_atoms(
    input_atoms: &[InputAtom],
    template: Option<&ResidueTemplate>,
    amber_name: &str,
    prev_tail_pos: Option<[f64; 3]>,
) -> (Vec<Atom>, Vec<(usize, usize)>) {
    if let Some(tmpl) = template {
        let raw: Vec<RawInputAtom<'_>> = input_atoms
            .iter()
            .map(|a| RawInputAtom {
                name: a.name.as_str(),
                element: a.element.as_str(),
                position: a.position,
            })
            .collect();
        return build_residue_from_template(&raw, tmpl, amber_name, prev_tail_pos, guess_atom_type);
    }

    log::warn!(
        "No template found for residue '{}' - using structure atom data",
        amber_name,
    );

    let atoms = input_atoms
        .iter()
        .map(|src_atom| {
            let atom_name = src_atom.name.as_str();
            Atom {
                name: atom_name.to_string(),
                atom_type: guess_atom_type(atom_name, &src_atom.element),
                element: src_atom.element.clone(),
                charge: 0.0,
                mass: element::mass(&src_atom.element),
                atomic_number: element::atomic_number(&src_atom.element) as i32,
                position: src_atom.position,
                residue_idx: 0,
            }
        })
        .collect();

    (atoms, Vec::new())
}

// ===========================================================================
// System -> PDB writer data
// ===========================================================================

/// Convert a System to PDB writer data.
fn system_to_pdb_write_data(system: &System) -> PdbWriteData {
    let mut atoms = Vec::with_capacity(system.n_atoms());

    for (idx, atom) in system.atoms.iter().enumerate() {
        let res = &system.residues[atom.residue_idx];
        let is_hetatm = !is_standard_residue(&res.name);

        atoms.push(PdbWriteAtom {
            serial: idx + 1,
            name: atom.name.clone(),
            residue_name: res.name.clone(),
            chain_id: res.chain_id,
            res_seq: res.seq_num,
            i_code: ' ',
            position: atom.position,
            occupancy: 1.0,
            temp_factor: 0.0,
            element: atom.element.clone(),
            is_hetatm,
        });
    }

    let cryst1 = system.box_dimensions.map(|dims| {
        let angles = system.box_angles.unwrap_or([90.0, 90.0, 90.0]);
        PdbCryst1 {
            a: dims[0],
            b: dims[1],
            c: dims[2],
            alpha: angles[0],
            beta: angles[1],
            gamma: angles[2],
        }
    });

    PdbWriteData {
        atoms,
        bonds: Vec::new(),
        cryst1,
    }
}

// ===========================================================================
// Utility functions
// ===========================================================================

/// Find a global atom index by name within a residue.
fn find_atom_by_name(system: &System, res: &crate::system::Residue, name: &str) -> Option<usize> {
    system.atoms[res.atom_range.clone()]
        .iter()
        .enumerate()
        .find(|(_, a)| a.name == name)
        .map(|(local_idx, _)| res.atom_range.start + local_idx)
}

/// Check whether a residue name is a standard amino acid, nucleotide, terminal cap, or water.
fn is_standard_residue(name: &str) -> bool {
    rst_core::residues::is_protein_residue(name)
        || rst_core::residues::is_nucleic_acid_residue(name)
        || rst_core::residues::is_terminal_cap_residue(name)
        || rst_core::residues::is_water_residue(name)
}

/// Guess a basic AMBER atom type from an atom name and element.
fn guess_atom_type(atom_name: &str, element: &str) -> String {
    match element {
        "C" => {
            if atom_name == "CA" {
                "CA".to_string()
            } else {
                "CT".to_string()
            }
        }
        "N" => "N".to_string(),
        "O" => "O".to_string(),
        "H" => "H".to_string(),
        "S" => "S".to_string(),
        "P" => "P".to_string(),
        _ => element.to_string(),
    }
}
