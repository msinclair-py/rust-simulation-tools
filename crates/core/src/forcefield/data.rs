//! Embedded force field data files.
//!
//! All standard AMBER force field files are compiled into the binary
//! using `include_str!()` for zero-dependency deployment.

// Parameter files
pub const PARM10_DAT: &str = include_str!("../../data/parm/parm10.dat");
pub const PARM19_DAT: &str = include_str!("../../data/parm/parm19.dat");
pub const FRCMOD_FF14SB: &str = include_str!("../../data/parm/frcmod.ff14SB");
pub const FRCMOD_FF19SB: &str = include_str!("../../data/parm/frcmod.ff19SB");
pub const FRCMOD_PHOSAA19SB: &str = include_str!("../../data/parm/frcmod.phosaa19SB");
pub const FRCMOD_DNA_OL15: &str = include_str!("../../data/parm/frcmod.DNA.OL15");
pub const FRCMOD_DNA_OL21: &str = include_str!("../../data/parm/ff-nucleic-OL21.frcmod");
pub const FRCMOD_SHAW: &str = include_str!("../../data/parm/frcmod.shaw");
pub const GAFF2_DAT: &str = include_str!("../../data/parm/gaff2.dat");
pub const LIPID21_DAT: &str = include_str!("../../data/parm/lipid21.dat");
pub const FRCMOD_OPC: &str = include_str!("../../data/parm/frcmod.opc");
pub const FRCMOD_IONS_OPC: &str = include_str!("../../data/parm/frcmod.ionslm_126_opc");
pub const FRCMOD_TIP3P: &str = include_str!("../../data/parm/frcmod.tip3p");
pub const FRCMOD_IONS1LM_TIP3P: &str = include_str!("../../data/parm/frcmod.ions1lm_126_tip3p");
pub const FRCMOD_IONSJC_TIP3P: &str = include_str!("../../data/parm/frcmod.ionsjc_tip3p");
pub const FRCMOD_IONS234LM_TIP3P: &str = include_str!("../../data/parm/frcmod.ions234lm_126_tip3p");

// Library files
pub const AMINO12_LIB: &str = include_str!("../../data/lib/amino12.lib");
pub const AMINO19_LIB: &str = include_str!("../../data/lib/amino19.lib");
pub const AMINOCT12_LIB: &str = include_str!("../../data/lib/aminoct12.lib");
pub const AMINONT12_LIB: &str = include_str!("../../data/lib/aminont12.lib");
pub const PHOSAA19SB_LIB: &str = include_str!("../../data/lib/phosaa19SB.lib");
pub const DNA_OL15_LIB: &str = include_str!("../../data/lib/DNA.OL15.lib");
pub const DNA_OL21_LIB: &str = include_str!("../../data/lib/ff-nucleic-OL21.lib");
pub const RNA_LIB: &str = include_str!("../../data/lib/RNA.lib");
pub const RNA_SHAW_LIB: &str = include_str!("../../data/lib/RNA_Shaw.lib");
pub const LIPID21_LIB: &str = include_str!("../../data/lib/lipid21.lib");
pub const SOLVENTS_LIB: &str = include_str!("../../data/lib/solvents.lib");
pub const ATOMIC_IONS_LIB: &str = include_str!("../../data/lib/atomic_ions.lib");
