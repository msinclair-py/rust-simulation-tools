//! In-memory alanine scanning mutagenesis for MM-PBSA / MM-GBSA.
//!
//! Mutates a single target residue (excluding `GLY`, `PRO`, and `ALA`) to
//! alanine (`ALA` / `NALA` / `CALA`), truncates sidechain coordinates at `CB`
//! with the attached heavy atom converted to `HB3` at 1.09 Å, and evaluates
//! wild-type, mutant, and `ΔΔG = ΔG_mut - ΔG_wt` binding free energies on the
//! same trajectory frames.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

use rayon::prelude::*;

use rst_core::element;
use rst_core::forcefield::data::{
    AMINO12_LIB, AMINO19_LIB, AMINOCT12_LIB, AMINONT12_LIB, FRCMOD_FF14SB, FRCMOD_FF19SB,
    PARM10_DAT, PARM19_DAT,
};
use rst_core::forcefield::frcmod::parse_frcmod;
use rst_core::forcefield::parm_dat::parse_parm_dat;
use rst_core::forcefield::residue_lib::{parse_lib, ResidueLibrary, ResidueTemplate};
use rst_core::forcefield::ParameterSet;
use rst_core::selection::SubsetSelection;
use rst_core::topology::{
    Angle, AngleType, Atom, Bond, BondType, CmapTerm, Dihedral, DihedralType, LjTable, Topology,
    TopologyBuilder,
};
use rst_core::trajectory::{FrameRange, TrajectoryReader};
use rst_core::wrapping::reimage_frame;

use crate::binding::{
    sample_std, should_parallelize_frames, BindingModel, BindingResult, BindingSpec, FrameEnergy,
    TrajectoryOptions,
};
use crate::MmpbsaError;

/// Target residue specification for alanine scanning: either a 0-based residue
/// index or a single-residue [`SubsetSelection`].
#[derive(Debug, Clone)]
pub enum AlanineTarget {
    Residue(usize),
    Selection(SubsetSelection),
}

impl From<usize> for AlanineTarget {
    fn from(index: usize) -> Self {
        Self::Residue(index)
    }
}

impl From<SubsetSelection> for AlanineTarget {
    fn from(selection: SubsetSelection) -> Self {
        Self::Selection(selection)
    }
}

impl From<&SubsetSelection> for AlanineTarget {
    fn from(selection: &SubsetSelection) -> Self {
        Self::Selection(selection.clone())
    }
}

/// Standard C–H bond length (Å) used when converting a `CB`-attached heavy atom
/// into `HB3` (matching AMBER `MMPBSA.py` / `alamdcrd.py`).
pub const CB_HB_BOND_LENGTH: f64 = 1.09;

/// Options for alanine scanning calculations.
#[derive(Debug, Clone, Default)]
pub struct AlanineScanOptions<'a> {
    /// Optional caller-supplied mutant complex [`Topology`] override (e.g. for
    /// custom force fields). When `None`, the mutant topology is derived
    /// automatically from the matching `ALA` / `NALA` / `CALA` template.
    pub mutant_topology: Option<&'a Topology>,
}

/// How each atom in the mutant topology gets its coordinates from a wild-type frame.
#[derive(Debug, Clone, Copy)]
enum AtomCoordRule {
    Copy(usize),
    ScaledFromCb {
        cb: usize,
        heavy: usize,
        distance: f64,
    },
}

/// Result of mutating a single residue to alanine in memory, together with
/// the coordinate mapping from wild-type frames to mutant frames.
#[derive(Debug, Clone)]
pub struct AlanineMutation {
    pub residue_index: usize,
    pub original_residue: String,
    pub mutant_residue: String,
    pub topology: Topology,
    coord_rules: Vec<AtomCoordRule>,
}

impl AlanineMutation {
    /// Transform wild-type complex coordinates into mutant complex coordinates.
    pub fn transform_coords(&self, wt_coords: &[[f64; 3]]) -> Result<Vec<[f64; 3]>, MmpbsaError> {
        let mut out = Vec::with_capacity(self.coord_rules.len());
        for &rule in &self.coord_rules {
            match rule {
                AtomCoordRule::Copy(i) => {
                    let c = *wt_coords.get(i).ok_or_else(|| {
                        MmpbsaError::InvalidAlanineTarget(format!(
                            "wild-type atom index {i} out of bounds for {} coordinates",
                            wt_coords.len()
                        ))
                    })?;
                    out.push(c);
                }
                AtomCoordRule::ScaledFromCb {
                    cb,
                    heavy,
                    distance,
                } => {
                    let p_cb = *wt_coords.get(cb).ok_or_else(|| {
                        MmpbsaError::InvalidAlanineTarget(format!(
                            "wild-type CB index {cb} out of bounds"
                        ))
                    })?;
                    let p_h = *wt_coords.get(heavy).ok_or_else(|| {
                        MmpbsaError::InvalidAlanineTarget(format!(
                            "wild-type heavy atom index {heavy} out of bounds"
                        ))
                    })?;
                    let dx = p_h[0] - p_cb[0];
                    let dy = p_h[1] - p_cb[1];
                    let dz = p_h[2] - p_cb[2];
                    let len = (dx * dx + dy * dy + dz * dz).sqrt();
                    if len < 1e-12 {
                        return Err(MmpbsaError::InvalidAlanineTarget(
                            "degenerate CB-heavy bond vector during alanine coordinate truncation"
                                .into(),
                        ));
                    }
                    let scale = distance / len;
                    out.push([
                        p_cb[0] + dx * scale,
                        p_cb[1] + dy * scale,
                        p_cb[2] + dz * scale,
                    ]);
                }
            }
        }
        Ok(out)
    }
}

/// Result of an in-memory alanine scanning calculation.
#[derive(Debug, Clone)]
pub struct AlanineScanResult {
    pub residue_index: usize,
    pub original_residue: String,
    pub mutant_residue: String,
    pub wild_type: BindingResult,
    pub mutant: BindingResult,
    /// `ΔΔG_mm = mean_delta_mm(mutant) - mean_delta_mm(wild_type)` (kcal/mol).
    pub delta_delta_mm: f64,
    /// `ΔΔG_polar = mean_delta_polar(mutant) - mean_delta_polar(wild_type)` (kcal/mol).
    pub delta_delta_polar: f64,
    /// `ΔΔG_sa = mean_delta_sa(mutant) - mean_delta_sa(wild_type)` (kcal/mol).
    pub delta_delta_sa: f64,
    /// `ΔΔG_total = mean_delta_total(mutant) - mean_delta_total(wild_type)` (kcal/mol).
    pub delta_delta_total: f64,
    /// Sample standard deviation of per-frame `ΔΔG_total = ΔG_mut(t) - ΔG_wt(t)`.
    pub std_delta_delta_total: f64,
    /// Standard error of the mean of per-frame `ΔΔG_total`.
    pub sem_delta_delta_total: f64,
}

fn validate_target_residue(top: &Topology, residue_index: usize) -> Result<String, MmpbsaError> {
    if residue_index >= top.n_residues() {
        return Err(MmpbsaError::InvalidAlanineTarget(format!(
            "residue index {residue_index} out of bounds (topology has {} residues)",
            top.n_residues()
        )));
    }
    let label = top.residue_labels()[residue_index].trim().to_string();
    let upper = label.to_ascii_uppercase();
    match upper.as_str() {
        "GLY" | "NGLY" | "CGLY" => {
            return Err(MmpbsaError::UnsupportedAlanineMutation {
                residue_index,
                residue_label: label,
                reason: "glycine has no CB sidechain atom".into(),
            });
        }
        "PRO" | "NPRO" | "CPRO" => {
            return Err(MmpbsaError::UnsupportedAlanineMutation {
                residue_index,
                residue_label: label,
                reason: "proline has a cyclic backbone ring".into(),
            });
        }
        "ALA" | "NALA" | "CALA" => {
            return Err(MmpbsaError::UnsupportedAlanineMutation {
                residue_index,
                residue_label: label,
                reason: "residue is already alanine".into(),
            });
        }
        _ => {}
    }

    let range = top.residue_range(residue_index);
    let has_cb = range
        .clone()
        .any(|i| top.atom_names()[i].trim().eq_ignore_ascii_case("CB"));
    if !has_cb {
        return Err(MmpbsaError::UnsupportedAlanineMutation {
            residue_index,
            residue_label: label,
            reason: "target residue does not contain a CB atom".into(),
        });
    }
    Ok(label)
}

fn resolve_single_target_residue(
    top: &Topology,
    target: &AlanineTarget,
    ref_coords: Option<&[[f64; 3]]>,
) -> Result<usize, MmpbsaError> {
    match target {
        AlanineTarget::Residue(idx) => Ok(*idx),
        AlanineTarget::Selection(sel) => {
            let atoms = sel
                .resolve_canonical(top, ref_coords)
                .map_err(crate::SubsystemError::from)?;
            if atoms.is_empty() {
                return Err(MmpbsaError::InvalidAlanineTarget(
                    "target selection matched 0 atoms".into(),
                ));
            }
            let atom_res = top.atom_residue_indices_slice();
            let residues: BTreeSet<usize> = atoms.iter().map(|&a| atom_res[a]).collect();
            if residues.len() != 1 {
                return Err(MmpbsaError::InvalidAlanineTarget(format!(
                    "alanine scanning requires exactly 1 target residue, but selection matched {} residues",
                    residues.len()
                )));
            }
            Ok(*residues.iter().next().unwrap())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResidueTerminus {
    Internal,
    NTerminal,
    CTerminal,
}

fn detect_terminus(top: &Topology, residue_index: usize) -> ResidueTerminus {
    let range = top.residue_range(residue_index);
    let names: HashSet<&str> = range.clone().map(|i| top.atom_names()[i].trim()).collect();
    if names.contains("H1") && names.contains("H2") && names.contains("H3") {
        return ResidueTerminus::NTerminal;
    }
    if names.contains("OXT") {
        return ResidueTerminus::CTerminal;
    }
    ResidueTerminus::Internal
}

fn cached_template(
    slot: &'static OnceLock<Result<ResidueTemplate, String>>,
    lib_str: &str,
    template_name: &'static str,
) -> Result<&'static ResidueTemplate, MmpbsaError> {
    slot.get_or_init(|| {
        let lib: ResidueLibrary = parse_lib(lib_str)
            .map_err(|e| format!("failed to parse embedded residue library: {e}"))?;
        lib.get(template_name).cloned().ok_or_else(|| {
            format!("template `{template_name}` not found in embedded residue library")
        })
    })
    .as_ref()
    .map_err(|e| MmpbsaError::InvalidAlanineTarget(e.clone()))
}

fn cached_params(
    slot: &'static OnceLock<Result<ParameterSet, String>>,
    parm_dat: &str,
    frcmod_str: &str,
) -> Result<&'static ParameterSet, MmpbsaError> {
    slot.get_or_init(|| {
        let mut params = parse_parm_dat(parm_dat)
            .map_err(|e| format!("failed to parse embedded parm.dat: {e}"))?;
        let frcmod = parse_frcmod(frcmod_str)
            .map_err(|e| format!("failed to parse embedded frcmod: {e}"))?;
        params.overlay(&frcmod);
        Ok(params)
    })
    .as_ref()
    .map_err(|e| MmpbsaError::InvalidAlanineTarget(e.clone()))
}

fn load_ala_template_and_params(
    wt_top: &Topology,
    terminus: ResidueTerminus,
) -> Result<
    (
        &'static ResidueTemplate,
        &'static ParameterSet,
        &'static str,
    ),
    MmpbsaError,
> {
    static ALA_14: OnceLock<Result<ResidueTemplate, String>> = OnceLock::new();
    static ALA_19: OnceLock<Result<ResidueTemplate, String>> = OnceLock::new();
    static NALA: OnceLock<Result<ResidueTemplate, String>> = OnceLock::new();
    static CALA: OnceLock<Result<ResidueTemplate, String>> = OnceLock::new();
    static PARAMS_14: OnceLock<Result<ParameterSet, String>> = OnceLock::new();
    static PARAMS_19: OnceLock<Result<ParameterSet, String>> = OnceLock::new();

    let is_ff19sb =
        !wt_top.cmap_grids().is_empty() || wt_top.amber_types().iter().any(|t| t.trim() == "XC");

    let (template, template_name) = match terminus {
        ResidueTerminus::Internal => {
            if is_ff19sb {
                (cached_template(&ALA_19, AMINO19_LIB, "ALA")?, "ALA")
            } else {
                (cached_template(&ALA_14, AMINO12_LIB, "ALA")?, "ALA")
            }
        }
        ResidueTerminus::NTerminal => (cached_template(&NALA, AMINONT12_LIB, "NALA")?, "NALA"),
        ResidueTerminus::CTerminal => (cached_template(&CALA, AMINOCT12_LIB, "CALA")?, "CALA"),
    };

    let params = if is_ff19sb {
        cached_params(&PARAMS_19, PARM19_DAT, FRCMOD_FF19SB)?
    } else {
        cached_params(&PARAMS_14, PARM10_DAT, FRCMOD_FF14SB)?
    };

    Ok((template, params, template_name))
}

fn build_coord_rules(
    wt_top: &Topology,
    mut_top: &Topology,
    target_res: usize,
) -> Result<Vec<AtomCoordRule>, MmpbsaError> {
    if wt_top.n_residues() != mut_top.n_residues() {
        return Err(MmpbsaError::InvalidAlanineTarget(format!(
            "mutant topology residue count ({}) does not match wild-type ({})",
            mut_top.n_residues(),
            wt_top.n_residues()
        )));
    }

    let wt_range = wt_top.residue_range(target_res);
    let wt_cb = wt_range
        .clone()
        .find(|&i| wt_top.atom_names()[i].trim().eq_ignore_ascii_case("CB"))
        .ok_or_else(|| {
            MmpbsaError::InvalidAlanineTarget("wild-type target residue has no CB atom".into())
        })?;
    let wt_ca = wt_range
        .clone()
        .find(|&i| wt_top.atom_names()[i].trim().eq_ignore_ascii_case("CA"));

    let mut cb_hydrogens = Vec::new();
    let mut cb_heavies = Vec::new();
    for bond in wt_top.bonds() {
        let other = if bond.i == wt_cb {
            bond.j
        } else if bond.j == wt_cb {
            bond.i
        } else {
            continue;
        };
        if !wt_range.contains(&other) || Some(other) == wt_ca {
            continue;
        }
        if wt_top.atomic_numbers()[other] == 1 {
            cb_hydrogens.push(other);
        } else {
            cb_heavies.push(other);
        }
    }

    let mut rules = Vec::with_capacity(mut_top.n_atoms());
    for r in 0..mut_top.n_residues() {
        let m_range = mut_top.residue_range(r);
        let w_range = wt_top.residue_range(r);
        if r != target_res {
            if m_range.len() != w_range.len() {
                return Err(MmpbsaError::InvalidAlanineTarget(format!(
                    "non-target residue {r} atom count differs between mutant ({}) and wild-type ({})",
                    m_range.len(),
                    w_range.len()
                )));
            }
            for w_idx in w_range {
                rules.push(AtomCoordRule::Copy(w_idx));
            }
            continue;
        }

        let mut wt_by_name: HashMap<String, usize> = HashMap::new();
        for w_idx in w_range {
            wt_by_name.insert(
                wt_top.atom_names()[w_idx].trim().to_ascii_uppercase(),
                w_idx,
            );
        }

        let mut h_iter = cb_hydrogens.iter().copied();
        let mut heavy_iter = cb_heavies.iter().copied();

        for m_idx in m_range {
            let m_name = mut_top.atom_names()[m_idx].trim().to_ascii_uppercase();
            if matches!(m_name.as_str(), "HB1" | "HB2" | "HB3") {
                if let Some(h_idx) = h_iter.next() {
                    rules.push(AtomCoordRule::Copy(h_idx));
                } else if let Some(heavy_idx) = heavy_iter.next() {
                    rules.push(AtomCoordRule::ScaledFromCb {
                        cb: wt_cb,
                        heavy: heavy_idx,
                        distance: CB_HB_BOND_LENGTH,
                    });
                } else {
                    return Err(MmpbsaError::InvalidAlanineTarget(format!(
                        "insufficient CB-bonded atoms in wild-type residue {target_res} to place {m_name}"
                    )));
                }
            } else if let Some(&w_idx) = wt_by_name.get(&m_name) {
                rules.push(AtomCoordRule::Copy(w_idx));
            } else {
                return Err(MmpbsaError::InvalidAlanineTarget(format!(
                    "mutant residue {target_res} atom `{m_name}` not found in wild-type residue"
                )));
            }
        }
    }

    Ok(rules)
}

fn extend_lj_table(
    wt_lj: &LjTable,
    new_params: &[(f64, f64)], // (rmin_half, epsilon)
) -> LjTable {
    if new_params.is_empty() {
        return wt_lj.clone();
    }
    let old_n = wt_lj.n_types();
    let total_n = old_n + new_params.len();

    // Recover (rmin_half, epsilon) for existing types from their diagonal entries.
    let mut rmin_eps: Vec<(f64, f64)> = Vec::with_capacity(total_n);
    for t in 0..old_n {
        let (sigma, eps) = wt_lj.sigma_epsilon(t);
        let rmin_half = sigma * 2.0_f64.powf(1.0 / 6.0) * 0.5;
        rmin_eps.push((rmin_half, eps));
    }
    rmin_eps.extend_from_slice(new_params);

    let mut pair_index = vec![0usize; total_n * total_n];
    let mut acoef = Vec::new();
    let mut bcoef = Vec::new();

    for i in 0..total_n {
        for j in i..total_n {
            let (a, b) = if i < old_n && j < old_n {
                wt_lj.ab(i, j)
            } else {
                let (ri, ei) = rmin_eps[i];
                let (rj, ej) = rmin_eps[j];
                let rmin = ri + rj;
                let eps = (ei * ej).sqrt();
                let r6 = rmin.powi(6);
                (eps * r6 * r6, 2.0 * eps * r6)
            };
            let idx = acoef.len();
            acoef.push(a);
            bcoef.push(b);
            pair_index[i * total_n + j] = idx;
            pair_index[j * total_n + i] = idx;
        }
    }
    LjTable::new(total_n, pair_index, acoef, bcoef)
}

/// Derive a mutant [`Topology`] with `residue_index` mutated to `ALA` / `NALA` / `CALA`,
/// along with the coordinate transformation from wild-type frames.
pub fn mutate_residue_to_alanine(
    wt_top: &Topology,
    residue_index: usize,
) -> Result<AlanineMutation, MmpbsaError> {
    let original_residue = validate_target_residue(wt_top, residue_index)?;
    let terminus = detect_terminus(wt_top, residue_index);
    let (template, params, template_name) = load_ala_template_and_params(wt_top, terminus)?;

    // Map existing AMBER atom types to their LJ type index and representative (radius, screen).
    let mut amber_type_to_lj: HashMap<String, usize> = HashMap::new();
    let mut amber_type_to_born: HashMap<String, (f64, f64)> = HashMap::new();
    for i in 0..wt_top.n_atoms() {
        let ty = wt_top.amber_types()[i].trim().to_string();
        amber_type_to_lj
            .entry(ty.clone())
            .or_insert(wt_top.lj_types()[i]);
        amber_type_to_born
            .entry(ty)
            .or_insert((wt_top.radii()[i], wt_top.screen()[i]));
    }

    // Collect any new LJ types introduced by the ALA template.
    let mut new_lj_params: Vec<(f64, f64)> = Vec::new();
    let old_n_lj = wt_top.lj_table().n_types();
    for ta in &template.atoms {
        let ty = ta.atom_type.trim().to_string();
        amber_type_to_lj.entry(ty.clone()).or_insert_with(|| {
            let lj_idx = old_n_lj + new_lj_params.len();
            let (rmin_half, eps) = params
                .lj(&ty)
                .map(|p| (p.radius, p.well_depth))
                .unwrap_or((1.487, 0.0157));
            new_lj_params.push((rmin_half, eps));
            lj_idx
        });
    }
    let lj_table = extend_lj_table(wt_top.lj_table(), &new_lj_params);

    // Representative WT residue atom lookup for preserving Born radii/screen.
    let wt_target_range = wt_top.residue_range(residue_index);
    let mut wt_target_born_by_name: HashMap<String, (f64, f64)> = HashMap::new();
    let mut wt_hb_born: Option<(f64, f64)> = None;
    for i in wt_target_range.clone() {
        let nm = wt_top.atom_names()[i].trim().to_ascii_uppercase();
        let rs = (wt_top.radii()[i], wt_top.screen()[i]);
        if nm.starts_with("HB") && wt_hb_born.is_none() {
            wt_hb_born = Some(rs);
        }
        wt_target_born_by_name.insert(nm, rs);
    }

    let mut builder = TopologyBuilder::new(&format!(
        "{} ({original_residue}->{template_name})",
        wt_top.title()
    ));
    builder.set_lj_table(lj_table);
    builder.set_box(wt_top.box_info().cloned());
    if !wt_top.radius_set_label().is_empty() {
        builder.set_radius_set_label(wt_top.radius_set_label());
    }

    // Map WT atom index -> mutant atom index (None for deleted sidechain atoms).
    let mut wt_to_mut: Vec<Option<usize>> = vec![None; wt_top.n_atoms()];
    let mut mut_target_start = 0usize;

    for r in 0..wt_top.n_residues() {
        if r != residue_index {
            builder.add_residue(&wt_top.residue_labels()[r]);
            for w_idx in wt_top.residue_range(r) {
                let m_idx = builder.add_atom(wt_top.atom(w_idx));
                wt_to_mut[w_idx] = Some(m_idx);
            }
        } else {
            builder.add_residue("ALA");
            let mut wt_by_name: HashMap<String, usize> = HashMap::new();
            for w_idx in wt_target_range.clone() {
                wt_by_name.insert(
                    wt_top.atom_names()[w_idx].trim().to_ascii_uppercase(),
                    w_idx,
                );
            }

            for (t_idx, ta) in template.atoms.iter().enumerate() {
                let nm_upper = ta.name.trim().to_ascii_uppercase();
                let ty = ta.atom_type.trim();
                let lj_type = *amber_type_to_lj.get(ty).unwrap();
                let mass = params.atom_type(ty).map(|at| at.mass).unwrap_or_else(|| {
                    element::from_atomic_number(ta.element_number.max(0) as u8)
                        .map(|e| e.mass)
                        .unwrap_or(12.01)
                });
                let (radius, screen) = if let Some(&rs) = wt_target_born_by_name.get(&nm_upper) {
                    rs
                } else if nm_upper.starts_with("HB") {
                    wt_hb_born
                        .or_else(|| amber_type_to_born.get(ty).copied())
                        .unwrap_or((1.20, 0.85))
                } else {
                    amber_type_to_born
                        .get(ty)
                        .copied()
                        .unwrap_or(if ta.element_number == 1 {
                            (1.20, 0.85)
                        } else {
                            (1.70, 0.72)
                        })
                };

                let m_idx = builder.add_atom(Atom {
                    name: ta.name.clone(),
                    amber_type: ta.atom_type.clone(),
                    lj_type,
                    charge: ta.charge,
                    atomic_number: ta.element_number,
                    mass,
                    radius,
                    screen,
                });
                if t_idx == 0 {
                    mut_target_start = m_idx;
                }
                if let Some(&w_idx) = wt_by_name.get(&nm_upper) {
                    wt_to_mut[w_idx] = Some(m_idx);
                }
            }
        }
    }

    let mut_target_range = mut_target_start..(mut_target_start + template.atoms.len());

    // Copy existing bond/angle/dihedral/CMAP type tables first.
    for &bt in wt_top.bond_types() {
        builder.add_bond_type(bt);
    }
    for &at in wt_top.angle_types() {
        builder.add_angle_type(at);
    }
    for &dt in wt_top.dihedral_types() {
        builder.add_dihedral_type(dt);
    }
    for g in wt_top.cmap_grids() {
        builder.add_cmap_grid(g.clone());
    }

    // Track bonds added so we can build the adjacency list for target-residue angles/dihedrals.
    let mut bond_set: HashSet<(usize, usize)> = HashSet::new();
    let mut add_unique_bond = |b: &mut TopologyBuilder, i: usize, j: usize, ty: usize| {
        let key = if i < j { (i, j) } else { (j, i) };
        if bond_set.insert(key) {
            b.add_bond(Bond { i, j, ty });
        }
    };

    // Preserve all WT bonds that do not have both endpoints inside target_res (keeps all
    // non-target bonds AND inter-residue peptide bonds connecting target_res to neighbors).
    for bond in wt_top.bonds() {
        let i_in = wt_target_range.contains(&bond.i);
        let j_in = wt_target_range.contains(&bond.j);
        if i_in && j_in {
            continue;
        }
        if let (Some(mi), Some(mj)) = (wt_to_mut[bond.i], wt_to_mut[bond.j]) {
            add_unique_bond(&mut builder, mi, mj, bond.ty);
        }
    }

    // Add intra-residue bonds from the ALA template.
    let mut mut_atom_types: Vec<String> = Vec::new();
    for r in 0..wt_top.n_residues() {
        if r != residue_index {
            for w_idx in wt_top.residue_range(r) {
                mut_atom_types.push(wt_top.amber_types()[w_idx].trim().to_string());
            }
        } else {
            for ta in &template.atoms {
                mut_atom_types.push(ta.atom_type.trim().to_string());
            }
        }
    }

    let mut bond_type_cache: HashMap<(String, String), usize> = HashMap::new();
    let mut next_bond_type_idx = wt_top.bond_types().len();
    for tb in &template.bonds {
        let mi = mut_target_start + tb.atom1;
        let mj = mut_target_start + tb.atom2;
        let t1 = mut_atom_types[mi].clone();
        let t2 = mut_atom_types[mj].clone();
        let key = if t1 <= t2 {
            (t1.clone(), t2.clone())
        } else {
            (t2.clone(), t1.clone())
        };
        let ty = *bond_type_cache.entry(key).or_insert_with(|| {
            let (k, r0) = params
                .bond(&t1, &t2)
                .map(|p| (p.force_constant, p.eq_length))
                .unwrap_or((340.0, 1.09));
            let idx = next_bond_type_idx;
            next_bond_type_idx += 1;
            builder.add_bond_type(BondType { k, r0 });
            idx
        });
        add_unique_bond(&mut builder, mi, mj, ty);
    }

    // Preserve all WT angles completely outside target_res.
    for ang in wt_top.angles() {
        if wt_target_range.contains(&ang.i)
            || wt_target_range.contains(&ang.j)
            || wt_target_range.contains(&ang.k)
        {
            continue;
        }
        if let (Some(mi), Some(mj), Some(mk)) =
            (wt_to_mut[ang.i], wt_to_mut[ang.j], wt_to_mut[ang.k])
        {
            builder.add_angle(Angle {
                i: mi,
                j: mj,
                k: mk,
                ty: ang.ty,
            });
        }
    }

    // Preserve all WT dihedrals completely outside target_res, plus any improper
    // dihedrals touching target_res whose 4 atoms all survive into the mutant
    // (preserving backbone peptide-plane impropers).
    for dih in wt_top.dihedrals() {
        let touches_target = wt_target_range.contains(&dih.i)
            || wt_target_range.contains(&dih.j)
            || wt_target_range.contains(&dih.k)
            || wt_target_range.contains(&dih.l);
        if touches_target && !dih.improper {
            continue;
        }
        if let (Some(mi), Some(mj), Some(mk), Some(ml)) = (
            wt_to_mut[dih.i],
            wt_to_mut[dih.j],
            wt_to_mut[dih.k],
            wt_to_mut[dih.l],
        ) {
            builder.add_dihedral(Dihedral {
                i: mi,
                j: mj,
                k: mk,
                l: ml,
                ty: dih.ty,
                improper: dih.improper,
                calc_14: dih.calc_14,
            });
        }
    }

    // Build adjacency list from bond_set to generate all angles and dihedrals touching target_res.
    let n_mut_atoms = mut_atom_types.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_mut_atoms];
    for &(u, v) in &bond_set {
        adj[u].push(v);
        adj[v].push(u);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
    }

    // Angles touching target_res.
    let mut angle_type_cache: HashMap<(String, String, String), usize> = HashMap::new();
    let mut next_angle_type_idx = wt_top.angle_types().len();
    let mut seen_angles: HashSet<(usize, usize, usize)> = HashSet::new();
    for j in 0..n_mut_atoms {
        let nbrs = &adj[j];
        for a in 0..nbrs.len() {
            for b in (a + 1)..nbrs.len() {
                let i = nbrs[a];
                let k = nbrs[b];
                if !(mut_target_range.contains(&i)
                    || mut_target_range.contains(&j)
                    || mut_target_range.contains(&k))
                {
                    continue;
                }
                let canonical = if i < k { (i, j, k) } else { (k, j, i) };
                if !seen_angles.insert(canonical) {
                    continue;
                }
                let (t1, t2, t3) = (
                    mut_atom_types[i].clone(),
                    mut_atom_types[j].clone(),
                    mut_atom_types[k].clone(),
                );
                let key = if t1 <= t3 {
                    (t1.clone(), t2.clone(), t3.clone())
                } else {
                    (t3.clone(), t2.clone(), t1.clone())
                };
                let ty = *angle_type_cache.entry(key).or_insert_with(|| {
                    let (k_val, theta0) = params
                        .angle(&t1, &t2, &t3)
                        .map(|p| (p.force_constant, p.eq_angle.to_radians()))
                        .unwrap_or((50.0, 109.5_f64.to_radians()));
                    let idx = next_angle_type_idx;
                    next_angle_type_idx += 1;
                    builder.add_angle_type(AngleType { k: k_val, theta0 });
                    idx
                });
                builder.add_angle(Angle { i, j, k, ty });
            }
        }
    }

    // Proper dihedrals touching target_res (ensures exact 1-4 pairs and exclusions).
    let mut next_dih_type_idx = wt_top.dihedral_types().len();
    let mut seen_dihedrals: HashSet<(usize, usize, usize, usize)> = HashSet::new();
    let mut seen_14: HashSet<(usize, usize)> = HashSet::new();
    for &(j, k) in &bond_set {
        for &i in &adj[j] {
            if i == k {
                continue;
            }
            for &l in &adj[k] {
                if l == j || l == i {
                    continue;
                }
                if !(mut_target_range.contains(&i)
                    || mut_target_range.contains(&j)
                    || mut_target_range.contains(&k)
                    || mut_target_range.contains(&l))
                {
                    continue;
                }
                let canonical = if (i, j) <= (l, k) {
                    (i, j, k, l)
                } else {
                    (l, k, j, i)
                };
                if !seen_dihedrals.insert(canonical) {
                    continue;
                }
                let pair14 = if i < l { (i, l) } else { (l, i) };
                let first_14 = seen_14.insert(pair14);
                let (t1, t2, t3, t4) = (
                    &mut_atom_types[i],
                    &mut_atom_types[j],
                    &mut_atom_types[k],
                    &mut_atom_types[l],
                );
                if let Some(dp) = params.dihedral(t1, t2, t3, t4) {
                    for (term_idx, term) in dp.terms.iter().enumerate() {
                        let ty = next_dih_type_idx;
                        next_dih_type_idx += 1;
                        builder.add_dihedral_type(DihedralType {
                            k: term.force_constant / dp.divider.max(1.0),
                            periodicity: term.periodicity.abs(),
                            phase: term.phase.to_radians(),
                            scee: term.scee,
                            scnb: term.scnb,
                        });
                        builder.add_dihedral(Dihedral {
                            i,
                            j,
                            k,
                            l,
                            ty,
                            improper: false,
                            calc_14: first_14 && term_idx == 0,
                        });
                    }
                } else {
                    let ty = next_dih_type_idx;
                    next_dih_type_idx += 1;
                    builder.add_dihedral_type(DihedralType {
                        k: 0.0,
                        periodicity: 1.0,
                        phase: 0.0,
                        scee: 1.2,
                        scnb: 2.0,
                    });
                    builder.add_dihedral(Dihedral {
                        i,
                        j,
                        k,
                        l,
                        ty,
                        improper: false,
                        calc_14: first_14,
                    });
                }
            }
        }
    }

    // Preserve CMAP terms (remapping atom indices).
    for cm in wt_top.cmaps() {
        if let (Some(a1), Some(a2), Some(a3), Some(a4), Some(a5)) = (
            wt_to_mut[cm.atoms[0]],
            wt_to_mut[cm.atoms[1]],
            wt_to_mut[cm.atoms[2]],
            wt_to_mut[cm.atoms[3]],
            wt_to_mut[cm.atoms[4]],
        ) {
            builder.add_cmap(CmapTerm {
                atoms: [a1, a2, a3, a4, a5],
                grid: cm.grid,
            });
        }
    }

    let topology = builder.build().map_err(|e| {
        MmpbsaError::InvalidAlanineTarget(format!("failed to build mutant topology: {e}"))
    })?;
    let coord_rules = build_coord_rules(wt_top, &topology, residue_index)?;

    Ok(AlanineMutation {
        residue_index,
        original_residue,
        mutant_residue: "ALA".into(),
        topology,
        coord_rules,
    })
}

fn binding_result_from_frames(
    frames: Vec<FrameEnergy>,
    last_frame_coords: Vec<[f64; 3]>,
    warnings: Vec<crate::CovalentCutWarning>,
) -> Result<BindingResult, MmpbsaError> {
    if frames.is_empty() {
        return Err(MmpbsaError::EmptyTrajectory);
    }
    let n = frames.len() as f64;
    let mean_delta_mm: f64 = frames.iter().map(|f| f.delta_mm).sum::<f64>() / n;
    let mean_delta_polar: f64 = frames.iter().map(|f| f.delta_polar).sum::<f64>() / n;
    let mean_delta_sa: f64 = frames.iter().map(|f| f.delta_sa).sum::<f64>() / n;
    let mean_delta_total: f64 = frames.iter().map(|f| f.delta_total).sum::<f64>() / n;

    let totals: Vec<f64> = frames.iter().map(|f| f.delta_total).collect();
    let mms: Vec<f64> = frames.iter().map(|f| f.delta_mm).collect();
    let polars: Vec<f64> = frames.iter().map(|f| f.delta_polar).collect();
    let sas: Vec<f64> = frames.iter().map(|f| f.delta_sa).collect();

    let std_delta_total = sample_std(&totals, mean_delta_total);
    let std_delta_mm = sample_std(&mms, mean_delta_mm);
    let std_delta_polar = sample_std(&polars, mean_delta_polar);
    let std_delta_sa = sample_std(&sas, mean_delta_sa);
    let sem_delta_total = std_delta_total / n.sqrt();

    Ok(BindingResult {
        frames,
        mean_delta_mm,
        mean_delta_polar,
        mean_delta_sa,
        mean_delta_total,
        std_delta_total,
        std_delta_mm,
        std_delta_polar,
        std_delta_sa,
        sem_delta_total,
        last_frame_coords,
        warnings,
    })
}

fn assemble_scan_result(
    residue_index: usize,
    original_residue: String,
    mutant_residue: String,
    wild_type: BindingResult,
    mutant: BindingResult,
) -> AlanineScanResult {
    let delta_delta_mm = mutant.mean_delta_mm - wild_type.mean_delta_mm;
    let delta_delta_polar = mutant.mean_delta_polar - wild_type.mean_delta_polar;
    let delta_delta_sa = mutant.mean_delta_sa - wild_type.mean_delta_sa;
    let delta_delta_total = mutant.mean_delta_total - wild_type.mean_delta_total;

    let ddg_frames: Vec<f64> = mutant
        .frames
        .iter()
        .zip(wild_type.frames.iter())
        .map(|(m, w)| m.delta_total - w.delta_total)
        .collect();
    let n = ddg_frames.len() as f64;
    let std_delta_delta_total = sample_std(&ddg_frames, delta_delta_total);
    let sem_delta_delta_total = if n > 0.0 {
        std_delta_delta_total / n.sqrt()
    } else {
        0.0
    };

    AlanineScanResult {
        residue_index,
        original_residue,
        mutant_residue,
        wild_type,
        mutant,
        delta_delta_mm,
        delta_delta_polar,
        delta_delta_sa,
        delta_delta_total,
        std_delta_delta_total,
        sem_delta_delta_total,
    }
}

fn prepare_mutation<'a>(
    wt_top: &Topology,
    residue_index: usize,
    options: &AlanineScanOptions<'a>,
) -> Result<(String, String, Cow<'a, Topology>, Vec<AtomCoordRule>), MmpbsaError> {
    let original_residue = validate_target_residue(wt_top, residue_index)?;
    if let Some(mut_top) = options.mutant_topology {
        let rules = build_coord_rules(wt_top, mut_top, residue_index)?;
        let mutant_residue = mut_top.residue_labels()[residue_index].trim().to_string();
        Ok((
            original_residue,
            mutant_residue,
            Cow::Borrowed(mut_top),
            rules,
        ))
    } else {
        let mutation = mutate_residue_to_alanine(wt_top, residue_index)?;
        Ok((
            mutation.original_residue,
            mutation.mutant_residue,
            Cow::Owned(mutation.topology),
            mutation.coord_rules,
        ))
    }
}

fn remap_selection_for_mutant(
    sel: &SubsetSelection,
    wt_top: &Topology,
    mut_top: &Topology,
    target_res: usize,
) -> SubsetSelection {
    match sel {
        SubsetSelection::Atoms(wt_atoms) => {
            let wt_set: HashSet<usize> = wt_atoms.iter().copied().collect();
            let mut mut_atoms = Vec::new();
            for r in 0..wt_top.n_residues() {
                let w_range = wt_top.residue_range(r);
                let m_range = mut_top.residue_range(r);
                if r != target_res {
                    for (offset, w_idx) in w_range.enumerate() {
                        if wt_set.contains(&w_idx) {
                            mut_atoms.push(m_range.start + offset);
                        }
                    }
                } else if w_range.clone().any(|w_idx| wt_set.contains(&w_idx)) {
                    mut_atoms.extend(m_range);
                }
            }
            SubsetSelection::Atoms(mut_atoms)
        }
        other => other.clone(),
    }
}

fn remap_spec_for_mutant(
    spec: &BindingSpec,
    wt_top: &Topology,
    mut_top: &Topology,
    target_res: usize,
) -> BindingSpec {
    BindingSpec {
        receptor: remap_selection_for_mutant(&spec.receptor, wt_top, mut_top, target_res),
        ligand: remap_selection_for_mutant(&spec.ligand, wt_top, mut_top, target_res),
        allow_covalent_cuts: spec.allow_covalent_cuts,
        solvation_method: spec.solvation_method.clone(),
        sa_params: spec.sa_params.clone(),
    }
}

/// Which partner is guaranteed identical between wild-type and mutant, so its
/// subsystem energies can be reused without recomputation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnmutatedPartner {
    None,
    Receptor,
    Ligand,
}

fn topologies_match_for_reuse(a: &Topology, b: &Topology) -> bool {
    a.n_atoms() == b.n_atoms()
        && a.charges() == b.charges()
        && a.radii() == b.radii()
        && a.screen() == b.screen()
        && a.bonds().len() == b.bonds().len()
        && a.angles().len() == b.angles().len()
        && a.dihedrals().len() == b.dihedrals().len()
}

fn detect_unmutated_partner(
    wt_model: &BindingModel,
    mut_model: &BindingModel,
    residue_index: usize,
) -> UnmutatedPartner {
    let (in_rec, in_lig) = wt_model.partner_contains_residue(residue_index);
    if in_rec
        && !in_lig
        && topologies_match_for_reuse(wt_model.ligand_topology(), mut_model.ligand_topology())
    {
        UnmutatedPartner::Ligand
    } else if in_lig
        && !in_rec
        && topologies_match_for_reuse(wt_model.receptor_topology(), mut_model.receptor_topology())
    {
        UnmutatedPartner::Receptor
    } else {
        UnmutatedPartner::None
    }
}

fn evaluate_wt_and_mutant_frame(
    wt_model: &BindingModel,
    mut_model: &BindingModel,
    wt_coords: &[[f64; 3]],
    mut_coords: &[[f64; 3]],
    reuse: UnmutatedPartner,
) -> Result<(FrameEnergy, FrameEnergy), MmpbsaError> {
    let wt_frame = wt_model.evaluate_frame(wt_coords)?;
    let (cached_rec, cached_lig) = match reuse {
        UnmutatedPartner::Receptor => (Some(&wt_frame.receptor), None),
        UnmutatedPartner::Ligand => (None, Some(&wt_frame.ligand)),
        UnmutatedPartner::None => (None, None),
    };
    let mut_frame =
        mut_model.evaluate_frame_with_cached_partner(mut_coords, cached_rec, cached_lig)?;
    Ok((wt_frame, mut_frame))
}

/// Run in-memory alanine scanning on a single coordinate frame.
pub fn compute_alanine_scan_single_frame(
    complex_top: &Topology,
    coords: &[[f64; 3]],
    target: impl Into<AlanineTarget>,
    spec: &BindingSpec,
    options: &AlanineScanOptions<'_>,
) -> Result<AlanineScanResult, MmpbsaError> {
    let target = target.into();
    let residue_index = resolve_single_target_residue(complex_top, &target, Some(coords))?;
    let (original_residue, mutant_residue, mut_top, coord_rules) =
        prepare_mutation(complex_top, residue_index, options)?;
    let mutation_view = AlanineMutation {
        residue_index,
        original_residue: original_residue.clone(),
        mutant_residue: mutant_residue.clone(),
        topology: mut_top.as_ref().clone(),
        coord_rules,
    };
    let mut_coords = mutation_view.transform_coords(coords)?;
    let mut_spec = remap_spec_for_mutant(spec, complex_top, mut_top.as_ref(), residue_index);

    let wt_model = BindingModel::new(complex_top, spec, Some(coords))?;
    let mut_model = BindingModel::new(mut_top.as_ref(), &mut_spec, Some(&mut_coords))?;
    let reuse = detect_unmutated_partner(&wt_model, &mut_model, residue_index);

    let (wt_frame, mut_frame) =
        evaluate_wt_and_mutant_frame(&wt_model, &mut_model, coords, &mut_coords, reuse)?;

    let wt_result = binding_result_from_frames(
        vec![wt_frame],
        coords.to_vec(),
        wt_model.warnings().to_vec(),
    )?;
    let mut_result =
        binding_result_from_frames(vec![mut_frame], mut_coords, mut_model.warnings().to_vec())?;

    Ok(assemble_scan_result(
        residue_index,
        original_residue,
        mutant_residue,
        wt_result,
        mut_result,
    ))
}

/// Run in-memory alanine scanning over a trajectory file.
pub fn compute_alanine_scan(
    complex_top: &Topology,
    trajectory_path: &Path,
    target: impl Into<AlanineTarget>,
    spec: &BindingSpec,
    traj: &TrajectoryOptions,
    options: &AlanineScanOptions<'_>,
) -> Result<AlanineScanResult, MmpbsaError> {
    let target = target.into();
    let range = FrameRange {
        stride: traj.range.stride.max(1),
        ..traj.range
    };

    let mut reader = TrajectoryReader::open(trajectory_path, traj.format, complex_top.n_atoms())
        .map_err(MmpbsaError::TrajectoryIo)?;
    let mut iter = reader
        .frames(range)
        .map_err(MmpbsaError::TrajectoryIo)?
        .map(|r| {
            r.map(|f| (f.positions, f.box_lengths))
                .map_err(MmpbsaError::TrajectoryIo)
        });

    let Some(first_res) = iter.next() else {
        return Err(MmpbsaError::EmptyTrajectory);
    };
    let (first_coords, first_box) = first_res?;

    let init_coords: Cow<'_, [[f64; 3]]> = match first_box {
        Some(b) if first_coords.len() == complex_top.n_atoms() => {
            let mut reimaged = first_coords.clone();
            reimage_frame(&mut reimaged, complex_top.bonds(), b);
            Cow::Owned(reimaged)
        }
        _ => Cow::Borrowed(&first_coords),
    };

    let residue_index = resolve_single_target_residue(complex_top, &target, Some(&init_coords))?;
    let (original_residue, mutant_residue, mut_top, coord_rules) =
        prepare_mutation(complex_top, residue_index, options)?;
    let mutation_view = AlanineMutation {
        residue_index,
        original_residue: original_residue.clone(),
        mutant_residue: mutant_residue.clone(),
        topology: mut_top.as_ref().clone(),
        coord_rules,
    };

    let first_mut_coords = mutation_view.transform_coords(&init_coords)?;
    let mut_spec = remap_spec_for_mutant(spec, complex_top, mut_top.as_ref(), residue_index);
    let wt_model = BindingModel::new(complex_top, spec, Some(&init_coords))?;
    let mut_model = BindingModel::new(mut_top.as_ref(), &mut_spec, Some(&first_mut_coords))?;
    let reuse = detect_unmutated_partner(&wt_model, &mut_model, residue_index);

    const BATCH_SIZE: usize = 64;
    let mut wt_frames: Vec<FrameEnergy> = Vec::new();
    let mut mut_frames: Vec<FrameEnergy> = Vec::new();
    let mut last_wt_coords: Vec<[f64; 3]> = Vec::new();
    let mut last_mut_coords: Vec<[f64; 3]> = Vec::new();
    let mut batch: Vec<(Vec<[f64; 3]>, Vec<[f64; 3]>)> = Vec::with_capacity(BATCH_SIZE);

    let mut flush_batch =
        |batch: &mut Vec<(Vec<[f64; 3]>, Vec<[f64; 3]>)>| -> Result<(), MmpbsaError> {
            if batch.is_empty() {
                return Ok(());
            }
            let results: Result<Vec<(FrameEnergy, FrameEnergy)>, MmpbsaError> =
                if should_parallelize_frames(&spec.solvation_method, batch.len()) {
                    batch
                        .par_iter()
                        .map(|(wt_c, mut_c)| {
                            evaluate_wt_and_mutant_frame(&wt_model, &mut_model, wt_c, mut_c, reuse)
                        })
                        .collect()
                } else {
                    batch
                        .iter()
                        .map(|(wt_c, mut_c)| {
                            evaluate_wt_and_mutant_frame(&wt_model, &mut_model, wt_c, mut_c, reuse)
                        })
                        .collect()
                };
            for (wt_f, mut_f) in results? {
                wt_frames.push(wt_f);
                mut_frames.push(mut_f);
            }
            if let Some((last_w, last_m)) = batch.pop() {
                last_wt_coords = last_w;
                last_mut_coords = last_m;
            }
            batch.clear();
            Ok(())
        };

    let chained = std::iter::once(Ok((first_coords, first_box))).chain(iter);
    for item in chained {
        let (mut raw_coords, box_dims) = item?;
        if let Some(b) = box_dims {
            if raw_coords.len() == complex_top.n_atoms() {
                reimage_frame(&mut raw_coords, complex_top.bonds(), b);
            }
        }
        let mut_coords = mutation_view.transform_coords(&raw_coords)?;
        batch.push((raw_coords, mut_coords));

        if batch.len() >= BATCH_SIZE {
            flush_batch(&mut batch)?;
        }
    }

    flush_batch(&mut batch)?;

    let wt_result =
        binding_result_from_frames(wt_frames, last_wt_coords, wt_model.warnings().to_vec())?;
    let mut_result =
        binding_result_from_frames(mut_frames, last_mut_coords, mut_model.warnings().to_vec())?;

    Ok(assemble_scan_result(
        residue_index,
        original_residue,
        mutant_residue,
        wt_result,
        mut_result,
    ))
}
