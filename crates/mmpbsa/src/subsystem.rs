//! Coordinate and sub-topology extraction for single-state and receptor/ligand subsystems.
//!
//! Explicit water and mobile counterion residues (per [`rst_core::residues::is_solute_residue`])
//! are stripped from receptor and ligand selections before constructing the effective
//! complex [`Topology`].

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};

use rst_core::residues::is_solute_residue;
use rst_core::selection::{SubsetSelection, SubsetSelectionError};
use rst_core::topology::{AtomSelection, Topology};

/// Diagnostic warning emitted when a subset selection severs covalent bonds.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CovalentCutWarning {
    #[error("MM-PBSA: subset selection severs {severed_bonds} covalent bond(s) to unselected topology atoms; boundary bonded terms and 1-2/1-3/1-4 exclusions are omitted in single-state evaluation.")]
    SingleStateBoundary { severed_bonds: usize },
    #[error("MM-PBSA: excising subset severs {severed_bonds} covalent bond(s) to unselected topology atoms; internal bonded terms within the excised subset cancel identically in 1-trajectory ΔG.")]
    ExcisedComplexBoundary { severed_bonds: usize },
    #[error("MM-PBSA: severing covalent interactions between receptor and ligand ({severed_bonds} bond(s), {excluded_pairs} 1-2/1-3/1-4 pair(s); allow_covalent_cuts=true); cross-boundary bonded terms do not cancel in 1-trajectory ΔMM.")]
    PartnerInterface {
        severed_bonds: usize,
        excluded_pairs: usize,
    },
}

/// Why extracting a single-state or receptor/ligand subsystem failed.
#[derive(Debug, Clone, thiserror::Error)]
pub enum SubsystemError {
    #[error("Coordinate count ({got}) does not match topology atom count ({expected})")]
    CoordinateCountMismatch { got: usize, expected: usize },
    #[error("coordinate count ({got}) does not match topology atoms ({source_atoms}) or stripped complex atoms ({complex_atoms})")]
    ComplexCoordinateCountMismatch {
        got: usize,
        source_atoms: usize,
        complex_atoms: usize,
    },
    #[error("Subset selection matched 0 atoms")]
    EmptySelection,
    #[error("{role} residue selection is empty")]
    EmptyPartnerSelection { role: &'static str },
    #[error("{role} has no solute residues remaining after stripping water and mobile ions")]
    EmptyPartnerAfterSolventStrip { role: &'static str },
    #[error("Receptor and ligand selections overlap (share atoms)")]
    OverlappingPartners,
    #[error("Receptor and ligand selections are connected by covalent interactions ({bonds} bond(s), {excluded_pairs} 1-2/1-3/1-4 pair(s)); set allow_covalent_cuts=true to evaluate across covalent cuts")]
    PartnerCovalentCut { bonds: usize, excluded_pairs: usize },
    #[error("{0}")]
    TopologySubset(String),
    #[error(transparent)]
    Selection(#[from] SubsetSelectionError),
}

/// Extract coordinates for a subset of atoms.
pub fn extract_coords(coords: &[[f64; 3]], atom_indices: &[usize]) -> Vec<[f64; 3]> {
    atom_indices.iter().map(|&i| coords[i]).collect()
}

/// Extracted single-state [`Topology`], coordinates, and boundary covalent-cut warnings.
pub struct SingleSubsystem<'a> {
    pub topology: Cow<'a, Topology>,
    pub coords: Cow<'a, [[f64; 3]]>,
    pub warnings: Vec<CovalentCutWarning>,
}

/// Extract a single subsystem `(sub_topology, sub_coords, warnings)` for optional `selection`.
///
/// Requires `coords.len() == topology.n_atoms()`. When `selection` is `Some`, canonicalizes
/// selected atoms (so residues remain contiguous), extracts the sub-topology, slices
/// full-system coordinates, and records a warning if covalent bonds to unselected atoms
/// are severed.
pub fn extract_single_subsystem<'a>(
    topology: &'a Topology,
    coords: &'a [[f64; 3]],
    selection: Option<&SubsetSelection>,
) -> Result<SingleSubsystem<'a>, SubsystemError> {
    let n_atoms = topology.n_atoms();
    if coords.len() != n_atoms {
        return Err(SubsystemError::CoordinateCountMismatch {
            got: coords.len(),
            expected: n_atoms,
        });
    }
    let Some(target) = selection else {
        return Ok(SingleSubsystem {
            topology: Cow::Borrowed(topology),
            coords: Cow::Borrowed(coords),
            warnings: Vec::new(),
        });
    };

    let canonical_atoms = target.resolve_canonical(topology, Some(coords))?;
    if canonical_atoms.is_empty() {
        return Err(SubsystemError::EmptySelection);
    }

    let mut in_subset = vec![false; n_atoms];
    for &a in &canonical_atoms {
        in_subset[a] = true;
    }
    let severed_bonds = topology
        .bonds()
        .iter()
        .filter(|b| in_subset[b.i] != in_subset[b.j])
        .count();
    let mut warnings = Vec::new();
    if severed_bonds > 0 {
        let w = CovalentCutWarning::SingleStateBoundary { severed_bonds };
        log::warn!("{w}");
        warnings.push(w);
    }

    let sub_top = topology
        .subset(&canonical_atoms)
        .map_err(SubsystemError::TopologySubset)?;
    let sub_coords = extract_coords(coords, &canonical_atoms);

    Ok(SingleSubsystem {
        topology: Cow::Owned(sub_top),
        coords: Cow::Owned(sub_coords),
        warnings,
    })
}

/// One solute residue's 0-based index in the original [`Topology`] paired with
/// its 0-based index in the extracted complex [`Topology`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct MappedResidue {
    pub original: usize,
    pub complex: usize,
}

/// Atom selection and residue-index mapping for one binding partner
/// (receptor or ligand) after stripping explicit water and mobile ions.
pub(crate) struct PartnerSubsystem {
    pub sel: AtomSelection,
    pub residues: Vec<MappedResidue>,
}

/// Remapped receptor/ligand selections and coordinate-slicing metadata for a
/// prepared complex subsystem (without owning the [`Topology`]).
pub(crate) struct ComplexLayout {
    pub source_n_atoms: usize,
    pub complex_n_atoms: usize,
    /// `None` when the stripped complex covers all atoms in the input topology.
    pub complex_atom_indices: Option<Vec<usize>>,
    pub receptor: PartnerSubsystem,
    pub ligand: PartnerSubsystem,
    /// True when covalent bonds or 1-2/1-3/1-4 exclusions cross between receptor and ligand.
    pub has_partner_covalent_cuts: bool,
    pub warnings: Vec<CovalentCutWarning>,
}

impl ComplexLayout {
    /// Extract complex coordinates from `coords`, borrowing when no slicing is needed.
    ///
    /// Accepts either full-topology coordinates (`coords.len() == source_n_atoms`)
    /// or pre-sliced complex coordinates (`coords.len() == complex_n_atoms`,
    /// such as [`crate::binding::BindingResult::last_frame_coords`]).
    pub fn extract_frame_coords<'a>(
        &self,
        coords: &'a [[f64; 3]],
    ) -> Result<Cow<'a, [[f64; 3]]>, SubsystemError> {
        if coords.len() == self.source_n_atoms {
            Ok(match &self.complex_atom_indices {
                Some(indices) => Cow::Owned(extract_coords(coords, indices)),
                None => Cow::Borrowed(coords),
            })
        } else if coords.len() == self.complex_n_atoms {
            Ok(Cow::Borrowed(coords))
        } else {
            Err(SubsystemError::ComplexCoordinateCountMismatch {
                got: coords.len(),
                source_atoms: self.source_n_atoms,
                complex_atoms: self.complex_n_atoms,
            })
        }
    }

    /// Extract owned complex coordinates from an owned coordinate buffer,
    /// moving without cloning when no slicing is needed.
    pub fn extract_frame_coords_owned(
        &self,
        coords: Vec<[f64; 3]>,
    ) -> Result<Vec<[f64; 3]>, SubsystemError> {
        if coords.len() == self.source_n_atoms {
            Ok(match &self.complex_atom_indices {
                Some(indices) => extract_coords(&coords, indices),
                None => coords,
            })
        } else if coords.len() == self.complex_n_atoms {
            Ok(coords)
        } else {
            Err(SubsystemError::ComplexCoordinateCountMismatch {
                got: coords.len(),
                source_atoms: self.source_n_atoms,
                complex_atoms: self.complex_n_atoms,
            })
        }
    }
}

/// Extracted complex sub-topology and remapped receptor/ligand selections
/// after stripping explicit water and mobile ions.
pub(crate) struct ComplexSubsystem {
    pub topology: Topology,
    pub source_n_atoms: usize,
    /// `None` when the stripped complex covers all atoms in the input topology.
    pub complex_atom_indices: Option<Vec<usize>>,
    pub receptor: PartnerSubsystem,
    pub ligand: PartnerSubsystem,
    pub warnings: Vec<CovalentCutWarning>,
}

impl ComplexSubsystem {
    /// Sub-topologies `(receptor_top, ligand_top)` relative to `self.topology`.
    pub fn partner_topologies(&self) -> Result<(Topology, Topology), SubsystemError> {
        let receptor_top = self
            .topology
            .subset(&self.receptor.sel.atom_indices)
            .map_err(SubsystemError::TopologySubset)?;
        let ligand_top = self
            .topology
            .subset(&self.ligand.sel.atom_indices)
            .map_err(SubsystemError::TopologySubset)?;
        Ok((receptor_top, ligand_top))
    }

    /// Consume this subsystem into `(complex_top, receptor_top, ligand_top, layout)`.
    pub fn into_parts(
        self,
    ) -> Result<(Topology, Topology, Topology, ComplexLayout), SubsystemError> {
        let (receptor_top, ligand_top) = self.partner_topologies()?;
        let complex_n_atoms = self.topology.n_atoms();
        let has_partner_covalent_cuts = self
            .warnings
            .iter()
            .any(|w| matches!(w, CovalentCutWarning::PartnerInterface { .. }));
        let layout = ComplexLayout {
            source_n_atoms: self.source_n_atoms,
            complex_n_atoms,
            complex_atom_indices: self.complex_atom_indices,
            receptor: self.receptor,
            ligand: self.ligand,
            has_partner_covalent_cuts,
            warnings: self.warnings,
        };
        Ok((self.topology, receptor_top, ligand_top, layout))
    }
}

fn resolve_partner_solute(
    topology: &Topology,
    target: &SubsetSelection,
    ref_coords: Option<&[[f64; 3]]>,
    role: &'static str,
) -> Result<(Vec<usize>, Vec<usize>), SubsystemError> {
    let raw_atoms = target.resolve_canonical(topology, ref_coords)?;
    if raw_atoms.is_empty() {
        return Err(SubsystemError::EmptyPartnerSelection { role });
    }
    let atom_res = topology.atom_residue_indices();
    let labels = topology.residue_labels();
    let kept_atoms: Vec<usize> = raw_atoms
        .into_iter()
        .filter(|&a| is_solute_residue(&labels[atom_res[a]]))
        .collect();
    if kept_atoms.is_empty() {
        return Err(SubsystemError::EmptyPartnerAfterSolventStrip { role });
    }

    let ordered_residues: Vec<usize> = match target {
        SubsetSelection::Residues(residues) => {
            let mut seen = HashSet::new();
            let mut out = Vec::new();
            for &r in residues {
                if is_solute_residue(&labels[r]) && seen.insert(r) {
                    out.push(r);
                }
            }
            out
        }
        _ => {
            let set: BTreeSet<usize> = kept_atoms.iter().map(|&a| atom_res[a]).collect();
            set.into_iter().collect()
        }
    };

    Ok((kept_atoms, ordered_residues))
}

fn build_partner_from_atoms(
    complex_top: &Topology,
    kept_orig_atoms: &[usize],
    ordered_orig_residues: &[usize],
    orig_to_complex_atom: Option<&HashMap<usize, usize>>,
    orig_to_complex_res: Option<&HashMap<usize, usize>>,
) -> Result<PartnerSubsystem, SubsystemError> {
    let complex_atoms: Vec<usize> = kept_orig_atoms
        .iter()
        .map(|&a| orig_to_complex_atom.map_or(a, |m| m[&a]))
        .collect();
    let residues: Vec<MappedResidue> = ordered_orig_residues
        .iter()
        .map(|&original| MappedResidue {
            original,
            complex: orig_to_complex_res.map_or(original, |m| m[&original]),
        })
        .collect();
    let sel = complex_top
        .atom_selection_from_atoms(complex_atoms)
        .map_err(SubsystemError::TopologySubset)?;
    Ok(PartnerSubsystem { sel, residues })
}

pub(crate) fn build_complex_subsystem_targets(
    topology: &Topology,
    receptor_target: &SubsetSelection,
    ligand_target: &SubsetSelection,
    ref_coords: Option<&[[f64; 3]]>,
    allow_covalent_cuts: bool,
) -> Result<ComplexSubsystem, SubsystemError> {
    let source_n_atoms = topology.n_atoms();
    let (rec_atoms, rec_residues) =
        resolve_partner_solute(topology, receptor_target, ref_coords, "receptor")?;
    let (lig_atoms, lig_residues) =
        resolve_partner_solute(topology, ligand_target, ref_coords, "ligand")?;

    let rec_set: HashSet<usize> = rec_atoms.iter().copied().collect();
    let lig_set: HashSet<usize> = lig_atoms.iter().copied().collect();
    if rec_atoms.iter().any(|a| lig_set.contains(a)) {
        return Err(SubsystemError::OverlappingPartners);
    }

    let mut partner_bonds = 0usize;
    let mut env_cuts = 0usize;
    for b in topology.bonds() {
        let i_rec = rec_set.contains(&b.i);
        let j_rec = rec_set.contains(&b.j);
        let i_lig = lig_set.contains(&b.i);
        let j_lig = lig_set.contains(&b.j);
        if (i_rec && j_lig) || (i_lig && j_rec) {
            partner_bonds += 1;
        } else if (i_rec || i_lig) != (j_rec || j_lig) {
            env_cuts += 1;
        }
    }

    // Also check 1-2, 1-3, and 1-4 excluded pairs across partners so omitting 1-2 linker
    // atoms cannot silently break covalent exclusions unless allow_covalent_cuts=true.
    let mut partner_excluded = 0usize;
    for (i, j) in topology.excluded_pairs() {
        if (rec_set.contains(&i) && lig_set.contains(&j))
            || (lig_set.contains(&i) && rec_set.contains(&j))
        {
            partner_excluded += 1;
        }
    }

    let mut warnings = Vec::new();
    if partner_excluded > 0 {
        if !allow_covalent_cuts {
            return Err(SubsystemError::PartnerCovalentCut {
                bonds: partner_bonds,
                excluded_pairs: partner_excluded,
            });
        }
        let w = CovalentCutWarning::PartnerInterface {
            severed_bonds: partner_bonds,
            excluded_pairs: partner_excluded,
        };
        log::warn!("{w}");
        warnings.push(w);
    }
    if env_cuts > 0 {
        let w = CovalentCutWarning::ExcisedComplexBoundary {
            severed_bonds: env_cuts,
        };
        log::warn!("{w}");
        warnings.push(w);
    }

    let complex_atoms: Vec<usize> = {
        let mut set = BTreeSet::new();
        set.extend(rec_atoms.iter().copied());
        set.extend(lig_atoms.iter().copied());
        set.into_iter().collect()
    };

    if complex_atoms.len() == source_n_atoms {
        let receptor = build_partner_from_atoms(topology, &rec_atoms, &rec_residues, None, None)?;
        let ligand = build_partner_from_atoms(topology, &lig_atoms, &lig_residues, None, None)?;
        return Ok(ComplexSubsystem {
            topology: topology.clone(),
            source_n_atoms,
            complex_atom_indices: None,
            receptor,
            ligand,
            warnings,
        });
    }

    let atom_res = topology.atom_residue_indices();
    let complex_residues: Vec<usize> = {
        let set: BTreeSet<usize> = complex_atoms.iter().map(|&a| atom_res[a]).collect();
        set.into_iter().collect()
    };

    log::info!(
        "Solvated/subset topology detected ({} total atoms). Extracting complex sub-topology ({} atoms from {} solute residues).",
        source_n_atoms,
        complex_atoms.len(),
        complex_residues.len(),
    );
    let complex_top = topology
        .subset(&complex_atoms)
        .map_err(SubsystemError::TopologySubset)?;

    let orig_to_complex_atom: HashMap<usize, usize> = complex_atoms
        .iter()
        .enumerate()
        .map(|(new, &orig)| (orig, new))
        .collect();
    let orig_to_complex_res: HashMap<usize, usize> = complex_residues
        .iter()
        .enumerate()
        .map(|(new, &orig)| (orig, new))
        .collect();

    let receptor = build_partner_from_atoms(
        &complex_top,
        &rec_atoms,
        &rec_residues,
        Some(&orig_to_complex_atom),
        Some(&orig_to_complex_res),
    )?;
    let ligand = build_partner_from_atoms(
        &complex_top,
        &lig_atoms,
        &lig_residues,
        Some(&orig_to_complex_atom),
        Some(&orig_to_complex_res),
    )?;

    Ok(ComplexSubsystem {
        topology: complex_top,
        source_n_atoms,
        complex_atom_indices: Some(complex_atoms),
        receptor,
        ligand,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gb_energy::{compute_gb_energy, compute_gb_energy_subset, GbParams};
    use crate::mm_energy::{compute_mm_energy, compute_mm_energy_subset};
    use crate::pb_energy::{compute_pb_energy, compute_pb_energy_subset, PbParams};
    use crate::sa_energy::{compute_sa_energy, compute_sa_energy_subset, SaParams};
    use rst_core::selection::select_full;
    use rst_core::topology::{Angle, AngleType, Atom, Bond, BondType, LjTable, TopologyBuilder};

    fn three_residue_topology() -> Topology {
        let mut b = TopologyBuilder::new("three_res");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.7, 0.10), (1.5, 0.15)]));
        let mk = |name: &str, lj_type: usize, charge: f64, radius: f64| Atom {
            name: name.into(),
            amber_type: "C".into(),
            lj_type,
            charge,
            atomic_number: 6,
            mass: 12.0,
            radius,
            screen: 0.72,
        };
        b.add_residue("ALA");
        b.add_atom(mk("N", 1, -0.3, 1.55));
        b.add_atom(mk("CA", 0, 0.3, 1.70));
        b.add_residue("GLY");
        b.add_atom(mk("N", 1, -0.25, 1.55));
        b.add_atom(mk("CA", 0, 0.25, 1.70));
        b.add_residue("WAT");
        b.add_atom(mk("O", 1, -0.8, 1.52));
        b.add_atom(mk("H1", 0, 0.8, 1.20));

        let bt = b.add_bond_type(BondType { k: 300.0, r0: 1.5 });
        b.add_bond(Bond { i: 0, j: 1, ty: bt });
        b.add_bond(Bond { i: 1, j: 2, ty: bt });
        b.add_bond(Bond { i: 2, j: 3, ty: bt });
        b.add_bond(Bond { i: 4, j: 5, ty: bt });
        let at = b.add_angle_type(AngleType {
            k: 50.0,
            theta0: 1.9,
        });
        b.add_angle(Angle {
            i: 0,
            j: 1,
            k: 2,
            ty: at,
        });
        b.build().unwrap()
    }

    #[test]
    fn single_subsystem_evaluators_match_manual_subtopology_for_all_subset_forms() {
        let topo = three_residue_topology();
        let coords = [
            [0.0, 0.0, 0.0],
            [1.48, 0.0, 0.0],
            [2.40, 1.15, 0.0],
            [3.85, 1.15, 0.0],
            [25.0, 0.0, 0.0],
            [25.96, 0.0, 0.0],
        ];

        let manual_top = topo.subset(&[0, 1, 2, 3]).unwrap();
        let manual_coords = extract_coords(&coords, &[0, 1, 2, 3]);

        let expected_mm = compute_mm_energy(&manual_top, &manual_coords);
        let gb_params = GbParams::default();
        let expected_gb = compute_gb_energy(&manual_top, &manual_coords, &gb_params);
        let sa_params = SaParams::default();
        let expected_sa = compute_sa_energy(&manual_top, &manual_coords, &sa_params);
        let pb_params = PbParams {
            grid_spacing: 1.0,
            grid_buffer: 6.0,
            fillratio: 0.0,
            ..PbParams::default()
        };
        let expected_pb = compute_pb_energy(&manual_top, &manual_coords, &pb_params);

        let sel_obj = select_full(&topo, "resname ALA or resname GLY").unwrap();
        let targets = [
            SubsetSelection::Residues(vec![0, 1]),
            SubsetSelection::from(sel_obj),
            SubsetSelection::Expr("within 6.0 of resid 1".into()),
            SubsetSelection::Atoms(vec![3, 0, 2, 1]),
        ];

        for target in &targets {
            let (mm, _) = compute_mm_energy_subset(&topo, &coords, Some(target)).unwrap();
            let (gb, _) =
                compute_gb_energy_subset(&topo, &coords, &gb_params, Some(target)).unwrap();
            let (sa, _) =
                compute_sa_energy_subset(&topo, &coords, &sa_params, Some(target)).unwrap();
            let (pb, _) =
                compute_pb_energy_subset(&topo, &coords, &pb_params, Some(target)).unwrap();

            assert!((mm.total() - expected_mm.total()).abs() < 1e-10);
            assert!((gb.total - expected_gb.total).abs() < 1e-10);
            assert!((sa.total - expected_sa.total).abs() < 1e-10);
            assert!((pb.total - expected_pb.total).abs() < 1e-10);
        }
    }
}
