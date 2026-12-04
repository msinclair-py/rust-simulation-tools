//! Coordinate and sub-topology extraction for receptor/ligand subsystems.
//!
//! Explicit water and mobile counterion residues (per [`rst_core::residues`])
//! are stripped from `receptor_residues` and `ligand_residues` before
//! constructing the effective complex [`Topology`].

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};

use rst_core::residues::{is_mobile_ion_residue, is_water_residue};
use rst_core::selection::FragmentTarget;
use rst_core::topology::{AtomSelection, Topology};
use rst_mm::{MmEnergy, MmModel};

/// Extract a single subsystem `(sub_topology, sub_coords)` for optional `selection`.
///
/// When `selection` is `None`, validates coordinate length and borrows `topology` and `coords`.
/// When `selection` is `Some`, canonicalizes selected atoms (so residues remain contiguous),
/// extracts the sub-topology, and slices full-system coordinates (or accepts pre-sliced
/// coordinates when input atom order is already ascending).
pub fn extract_single_subsystem<'a>(
    topology: &'a Topology,
    coords: &'a [[f64; 3]],
    selection: Option<&FragmentTarget>,
) -> Result<(Cow<'a, Topology>, Cow<'a, [[f64; 3]]>), String> {
    let n_atoms = topology.n_atoms();
    let Some(target) = selection else {
        if coords.len() != n_atoms {
            return Err(format!(
                "Coordinate count ({}) does not match topology atom count ({n_atoms})",
                coords.len()
            ));
        }
        return Ok((Cow::Borrowed(topology), Cow::Borrowed(coords)));
    };

    let ref_coords = (coords.len() == n_atoms).then_some(coords);
    let raw_atoms = target.resolve_atoms(topology, ref_coords)?;
    if raw_atoms.is_empty() {
        return Err("Fragment selection matched 0 atoms".to_string());
    }
    let canonical_atoms: Vec<usize> = {
        let set: BTreeSet<usize> = raw_atoms.iter().copied().collect();
        set.into_iter().collect()
    };
    let sub_top = topology.subset(&canonical_atoms)?;

    let sub_coords = if coords.len() == n_atoms {
        Cow::Owned(extract_coords(coords, &canonical_atoms))
    } else if coords.len() == canonical_atoms.len() {
        if raw_atoms == canonical_atoms {
            Cow::Borrowed(coords)
        } else {
            let pos_in_raw: HashMap<usize, usize> =
                raw_atoms.iter().enumerate().map(|(i, &a)| (a, i)).collect();
            Cow::Owned(
                canonical_atoms
                    .iter()
                    .map(|a| coords[pos_in_raw[a]])
                    .collect(),
            )
        }
    } else {
        return Err(format!(
            "Coordinate count ({}) does not match topology ({n_atoms}) or selected fragment ({} atoms)",
            coords.len(),
            canonical_atoms.len(),
        ));
    };

    Ok((Cow::Owned(sub_top), sub_coords))
}

/// Evaluate molecular mechanics energy on `topology` or an optional fragment `selection`.
pub fn compute_mm_energy_subset(
    topology: &Topology,
    coords: &[[f64; 3]],
    selection: Option<&FragmentTarget>,
) -> Result<MmEnergy, String> {
    let (sub_top, sub_coords) = extract_single_subsystem(topology, coords, selection)?;
    Ok(MmModel::new(&sub_top).energy(&sub_top, &sub_coords))
}

/// Extract coordinates for a subset of atoms.
pub fn extract_coords(coords: &[[f64; 3]], atom_indices: &[usize]) -> Vec<[f64; 3]> {
    atom_indices.iter().map(|&i| coords[i]).collect()
}

/// Extract coordinates into an existing buffer, avoiding allocation.
/// Buffer is resized if necessary but retains capacity between calls.
pub fn extract_coords_into(coords: &[[f64; 3]], atom_indices: &[usize], buf: &mut Vec<[f64; 3]>) {
    buf.clear();
    buf.extend(atom_indices.iter().map(|&i| coords[i]));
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

/// Extracted complex sub-topology and remapped receptor/ligand selections
/// after stripping explicit water and mobile ions.
pub(crate) struct ComplexSubsystem {
    pub topology: Topology,
    source_n_atoms: usize,
    /// `None` when the stripped complex covers all atoms in the input topology.
    pub complex_atom_indices: Option<Vec<usize>>,
    pub receptor: PartnerSubsystem,
    pub ligand: PartnerSubsystem,
}

impl ComplexSubsystem {
    /// Sub-topologies `(receptor_top, ligand_top)` relative to `self.topology`.
    pub fn partner_topologies(&self) -> Result<(Topology, Topology), String> {
        let receptor_top = self.topology.subset(&self.receptor.sel.atom_indices)?;
        let ligand_top = self.topology.subset(&self.ligand.sel.atom_indices)?;
        Ok((receptor_top, ligand_top))
    }

    /// Extract complex coordinates from `coords`.
    ///
    /// Accepts either full-topology coordinates (`coords.len() == source_n_atoms`)
    /// or pre-sliced complex coordinates (`coords.len() == self.topology.n_atoms()`,
    /// such as [`crate::binding::BindingResult::last_frame_coords`]).
    pub fn extract_frame_coords(&self, coords: &[[f64; 3]]) -> Result<Vec<[f64; 3]>, String> {
        if coords.len() == self.source_n_atoms {
            Ok(match &self.complex_atom_indices {
                Some(indices) => extract_coords(coords, indices),
                None => coords.to_vec(),
            })
        } else if coords.len() == self.topology.n_atoms() {
            Ok(coords.to_vec())
        } else {
            Err(format!(
                "coordinate count ({}) does not match topology atoms ({}) or stripped complex atoms ({})",
                coords.len(),
                self.source_n_atoms,
                self.topology.n_atoms(),
            ))
        }
    }
}

fn resolve_partner_solute(
    topology: &Topology,
    target: &FragmentTarget,
    ref_coords: Option<&[[f64; 3]]>,
    role: &str,
) -> Result<(Vec<usize>, Vec<usize>), String> {
    let raw_atoms = target.resolve_canonical(topology, ref_coords)?;
    if raw_atoms.is_empty() {
        return Err(format!("{role} residue selection is empty"));
    }
    let atom_res = topology.atom_residue_indices();
    let labels = topology.residue_labels();
    let kept_atoms: Vec<usize> = raw_atoms
        .into_iter()
        .filter(|&a| {
            let label = &labels[atom_res[a]];
            !is_water_residue(label) && !is_mobile_ion_residue(label)
        })
        .collect();
    if kept_atoms.is_empty() {
        return Err(format!(
            "{role} has no solute residues remaining after stripping water and mobile ions"
        ));
    }

    let ordered_residues: Vec<usize> = match target {
        FragmentTarget::Residues(residues) => {
            let mut seen = std::collections::HashSet::new();
            let mut out = Vec::new();
            for &r in residues {
                let label = &labels[r];
                if !is_water_residue(label) && !is_mobile_ion_residue(label) && seen.insert(r) {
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

fn build_atom_selection(complex_top: &Topology, complex_atoms: Vec<usize>) -> AtomSelection {
    let atom_res = complex_top.atom_residue_indices();
    let labels = complex_top.residue_labels();
    let mut residue_offsets = Vec::new();
    let mut residue_labels = Vec::new();
    let mut last_res = None;
    for (pos, &a) in complex_atoms.iter().enumerate() {
        let r = atom_res[a];
        if last_res != Some(r) {
            residue_offsets.push(pos);
            residue_labels.push(labels[r].clone());
            last_res = Some(r);
        }
    }
    residue_offsets.push(complex_atoms.len());
    AtomSelection {
        atom_indices: complex_atoms,
        residue_offsets,
        residue_labels,
    }
}

fn build_partner_from_atoms(
    complex_top: &Topology,
    kept_orig_atoms: &[usize],
    ordered_orig_residues: &[usize],
    orig_to_complex_atom: Option<&HashMap<usize, usize>>,
    orig_to_complex_res: Option<&HashMap<usize, usize>>,
) -> PartnerSubsystem {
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
    let sel = build_atom_selection(complex_top, complex_atoms);
    PartnerSubsystem { sel, residues }
}

pub(crate) fn build_complex_subsystem_targets(
    topology: &Topology,
    receptor_target: &FragmentTarget,
    ligand_target: &FragmentTarget,
    ref_coords: Option<&[[f64; 3]]>,
    allow_covalent_cuts: bool,
) -> Result<ComplexSubsystem, String> {
    let source_n_atoms = topology.n_atoms();
    let (rec_atoms, rec_residues) =
        resolve_partner_solute(topology, receptor_target, ref_coords, "receptor")?;
    let (lig_atoms, lig_residues) =
        resolve_partner_solute(topology, ligand_target, ref_coords, "ligand")?;

    let rec_set: std::collections::HashSet<usize> = rec_atoms.iter().copied().collect();
    let lig_set: std::collections::HashSet<usize> = lig_atoms.iter().copied().collect();
    if rec_atoms.iter().any(|a| lig_set.contains(a)) {
        return Err("Receptor and ligand selections overlap (share atoms)".to_string());
    }

    let mut partner_cuts = 0usize;
    let mut env_cuts = 0usize;
    for b in topology.bonds() {
        let i_rec = rec_set.contains(&b.i);
        let j_rec = rec_set.contains(&b.j);
        let i_lig = lig_set.contains(&b.i);
        let j_lig = lig_set.contains(&b.j);
        if (i_rec && j_lig) || (i_lig && j_rec) {
            partner_cuts += 1;
        } else if (i_rec || i_lig) != (j_rec || j_lig) {
            env_cuts += 1;
        }
    }

    if partner_cuts > 0 {
        if !allow_covalent_cuts {
            return Err(format!(
                "Receptor and ligand selections are connected by {partner_cuts} covalent bond(s); set allow_covalent_cuts=true to evaluate across covalent cuts"
            ));
        }
        log::warn!(
            "MM-PBSA: severing {partner_cuts} covalent bond(s) between receptor and ligand (allow_covalent_cuts=true); cross-boundary bonded terms do not cancel in 1-trajectory ΔMM."
        );
    }
    if env_cuts > 0 {
        log::warn!(
            "MM-PBSA: excising fragment severs {env_cuts} covalent bond(s) to unselected topology atoms; internal bonded terms within the excised fragment cancel identically in 1-trajectory ΔG."
        );
    }

    let complex_atoms: Vec<usize> = {
        let mut set = BTreeSet::new();
        set.extend(rec_atoms.iter().copied());
        set.extend(lig_atoms.iter().copied());
        set.into_iter().collect()
    };

    if complex_atoms.len() == source_n_atoms {
        let receptor = build_partner_from_atoms(topology, &rec_atoms, &rec_residues, None, None);
        let ligand = build_partner_from_atoms(topology, &lig_atoms, &lig_residues, None, None);
        return Ok(ComplexSubsystem {
            topology: topology.clone(),
            source_n_atoms,
            complex_atom_indices: None,
            receptor,
            ligand,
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
    let complex_top = topology.subset(&complex_atoms)?;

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
    );
    let ligand = build_partner_from_atoms(
        &complex_top,
        &lig_atoms,
        &lig_residues,
        Some(&orig_to_complex_atom),
        Some(&orig_to_complex_res),
    );

    Ok(ComplexSubsystem {
        topology: complex_top,
        source_n_atoms,
        complex_atom_indices: Some(complex_atoms),
        receptor,
        ligand,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gb_energy::{compute_gb_energy, compute_gb_energy_subset, GbParams};
    use crate::pb_energy::{compute_pb_energy, compute_pb_energy_subset, PbParams};
    use crate::sa_energy::{compute_sa_energy, compute_sa_energy_subset, SaParams};
    use rst_core::selection::{select_full, FragmentTarget};
    use rst_core::topology::{Angle, AngleType, Atom, Bond, BondType, LjTable, TopologyBuilder};
    use rst_mm::MmModel;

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
        // Residue 0: ALA (atoms 0, 1)
        b.add_residue("ALA");
        b.add_atom(mk("N", 1, -0.3, 1.55));
        b.add_atom(mk("CA", 0, 0.3, 1.70));
        // Residue 1: GLY (atoms 2, 3)
        b.add_residue("GLY");
        b.add_atom(mk("N", 1, -0.25, 1.55));
        b.add_atom(mk("CA", 0, 0.25, 1.70));
        // Residue 2: WAT (atoms 4, 5)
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
    fn single_subsystem_evaluators_match_manual_subtopology_for_all_fragment_forms() {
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

        let expected_mm = MmModel::new(&manual_top).energy(&manual_top, &manual_coords);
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
            FragmentTarget::Residues(vec![0, 1]),
            FragmentTarget::from(sel_obj),
            FragmentTarget::Expr("within 6.0 of resid 1".into()),
            // Interleaved across residues 1 and 0: canonical resolver sorts & slices together!
            FragmentTarget::Atoms(vec![3, 0, 2, 1]),
        ];

        for target in &targets {
            let mm = compute_mm_energy_subset(&topo, &coords, Some(target)).unwrap();
            let gb = compute_gb_energy_subset(&topo, &coords, &gb_params, Some(target)).unwrap();
            let sa = compute_sa_energy_subset(&topo, &coords, &sa_params, Some(target)).unwrap();
            let pb = compute_pb_energy_subset(&topo, &coords, &pb_params, Some(target)).unwrap();

            assert!((mm.total() - expected_mm.total()).abs() < 1e-10);
            assert!((gb.total - expected_gb.total).abs() < 1e-10);
            assert!((sa.total - expected_sa.total).abs() < 1e-10);
            assert!((pb.total - expected_pb.total).abs() < 1e-10);
        }
    }
}
