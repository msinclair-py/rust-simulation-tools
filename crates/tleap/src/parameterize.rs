//! Parameterization pipeline: assigns AMBER force field parameters to a [`System`]
//! and builds its [`Topology`].
//!
//! The main entry point is [`build_topology`], which takes a fully built
//! [`System`] (atoms, bonds, residues, coordinates already populated from template
//! matching) and a [`ParameterSet`] database, then enumerates all bonded
//! interactions, looks up parameters, assigns LJ types, and hands everything
//! to the [`TopologyBuilder`].

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::system::System;
use rst_core::amber::inpcrd::Inpcrd;
use rst_core::forcefield::parameters::ParameterSet;
use rst_core::forcefield::CmapGrid;
use rst_core::topology::{
    self as topo, Angle, Atom, Bond, BornRadiiSet, BoxInfo, CmapTerm, Dihedral, LjTable, Topology,
    TopologyBuilder,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Degrees-to-radians conversion factor.
const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;

/// Whether an atom belongs to a (rigid) water residue. Angles and torsions
/// never leave a water molecule, so checking one atom is enough.
fn in_rigid_water(system: &System, atom: usize) -> bool {
    system.residues[system.atoms[atom].residue_idx].is_water()
}

// ---------------------------------------------------------------------------
// Helper types for parameter deduplication
// ---------------------------------------------------------------------------

/// A unique bond parameter type, identified by force constant and equilibrium value.
#[derive(Debug, Clone)]
struct BondType {
    force_constant: f64,
    eq_value: f64,
}

/// A unique angle parameter type.
#[derive(Debug, Clone)]
struct AngleType {
    force_constant: f64,
    eq_value: f64, // in radians
}

/// A unique dihedral parameter type (single Fourier term).
#[derive(Debug, Clone)]
struct DihedralType {
    force_constant: f64,
    periodicity: f64,
    phase: f64, // in radians
    scee: f64,
    scnb: f64,
}

/// A resolved dihedral entry: atom quad plus the list of parameter-type indices
/// for each Fourier term.
struct ResolvedDihedral {
    i: usize,
    j: usize,
    k: usize,
    l: usize,
    /// Indices into the dihedral-type array, one per Fourier term.
    type_indices: Vec<usize>,
}

/// A resolved improper entry.
struct ResolvedImproper {
    i: usize,
    j: usize,
    k: usize,
    l: usize,
    type_idx: usize,
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Build the [`Topology`] of a parameterized system using `tleap`'s default
/// `mbondi` Born radii set.
pub fn build_topology(
    system: &System,
    ff_params: &ParameterSet,
    title: &str,
) -> Result<Topology, String> {
    build_topology_with_born_radii(system, ff_params, title, BornRadiiSet::Mbondi)
}

/// Build the [`Topology`] of a parameterized system with an explicit [`BornRadiiSet`].
///
/// The system must already have all atom types, charges, and masses assigned
/// (from template matching during structure loading).
///
/// This function:
/// 1. Enumerates all angles, proper dihedrals and impropers from the bond graph
/// 2. Looks up force field parameters for each bonded term
/// 3. Marks which dihedral term carries each scaled 1-4 pair
/// 4. Assigns LJ types, CMAP terms, Born radii and screening parameters
/// 5. Hands everything to the [`TopologyBuilder`], which derives the
///    exclusions and 1-4 pairs and checks consistency
///
/// # Errors
///
/// Returns `Err(String)` if any required force field parameter is missing for
/// a bonded interaction present in the system.
pub fn build_topology_with_born_radii(
    system: &System,
    ff_params: &ParameterSet,
    title: &str,
    born_radii: BornRadiiSet,
) -> Result<Topology, String> {
    let n_atoms = system.n_atoms();
    let adj = build_adjacency_list(n_atoms, &system.bonds);

    // Water is rigid (tleap's default, with FlexibleWater off): its geometry
    // is held by bonds alone, including the H-H bond SETTLE uses, so it gets
    // no angle or torsion terms.
    let mut angles = enumerate_angles(n_atoms, &adj);
    angles.retain(|&(i, _, _)| !in_rigid_water(system, i));
    let mut dihedrals = enumerate_dihedrals(n_atoms, &adj);
    dihedrals.retain(|&(i, _, _, _)| !in_rigid_water(system, i));
    let impropers = enumerate_impropers(system, &adj, ff_params);

    let (bond_types, resolved_bonds) = resolve_bond_params(system, ff_params)?;
    let (angle_types, resolved_angles) = resolve_angle_params(system, &angles, ff_params)?;
    let (dihedral_types, resolved_dihedrals) =
        resolve_dihedral_params(system, &dihedrals, ff_params)?;
    let (imp_dihedral_types, resolved_impropers) =
        resolve_improper_params(system, &impropers, ff_params)?;

    let (lj_types, lj_table) = build_lj_table(system, ff_params)?;
    let masses = atom_type_masses(system, ff_params)?;
    let (cmap_grids, cmaps) = assign_cmaps(system, &adj, ff_params);

    let mut b = TopologyBuilder::new(title);
    b.set_lj_table(lj_table);
    let mut residues = system.residues.iter().peekable();
    for (i, atom) in system.atoms.iter().enumerate() {
        while let Some(res) = residues.next_if(|r| r.atom_range.start == i) {
            b.add_residue(&res.name);
        }
        b.add_atom(Atom {
            name: atom.name.clone(),
            amber_type: atom.atom_type.clone(),
            lj_type: lj_types[i],
            charge: atom.charge,
            atomic_number: atom.atomic_number,
            mass: masses[i],
            radius: 0.0,
            screen: 0.0,
        });
    }

    for t in &bond_types {
        b.add_bond_type(topo::BondType {
            k: t.force_constant,
            r0: t.eq_value,
        });
    }
    for &(i, j, ty) in &resolved_bonds {
        b.add_bond(Bond { i, j, ty });
    }
    for t in &angle_types {
        b.add_angle_type(topo::AngleType {
            k: t.force_constant,
            theta0: t.eq_value,
        });
    }
    for &(i, j, k, ty) in &resolved_angles {
        b.add_angle(Angle { i, j, k, ty });
    }

    // Improper types follow the proper ones.
    let improper_offset = dihedral_types.len();
    for t in dihedral_types.iter().chain(&imp_dihedral_types) {
        b.add_dihedral_type(topo::DihedralType {
            k: t.force_constant,
            periodicity: t.periodicity,
            phase: t.phase,
            scee: t.scee,
            scnb: t.scnb,
        });
    }
    // Each 1-4 pair is computed exactly once: on the first term of the first
    // torsion that reaches it, and never for pairs that are also 1-2 or 1-3
    // (small rings).
    let mut counted_14: HashSet<(usize, usize)> = HashSet::new();
    let within_two_bonds =
        |a: usize, c: usize| adj[a].contains(&c) || adj[a].iter().any(|&m| adj[m].contains(&c));
    for rd in &resolved_dihedrals {
        let pair = (rd.i.min(rd.l), rd.i.max(rd.l));
        let mut calc_14 = !within_two_bonds(rd.i, rd.l) && counted_14.insert(pair);
        for &ty in &rd.type_indices {
            b.add_dihedral(Dihedral {
                i: rd.i,
                j: rd.j,
                k: rd.k,
                l: rd.l,
                ty,
                improper: false,
                calc_14,
            });
            calc_14 = false;
        }
    }
    for ri in &resolved_impropers {
        b.add_dihedral(Dihedral {
            i: ri.i,
            j: ri.j,
            k: ri.k,
            l: ri.l,
            ty: ri.type_idx + improper_offset,
            improper: true,
            calc_14: false,
        });
    }

    for g in cmap_grids {
        b.add_cmap_grid(g);
    }
    for c in cmaps {
        b.add_cmap(c);
    }
    b.set_box(build_box_info(system));
    b.build().map(|top| top.with_born_radii(born_radii))
}

/// CMAP terms on C(i-1)-N-CA-C-N(i+1) for every residue whose name has a
/// CMAP grid and that is bonded to both neighbours (so never a terminus).
///
/// Terms are in residue order. Only the grids used are returned, in the
/// order they were defined in the force field, as tleap writes them.
fn assign_cmaps(
    system: &System,
    adj: &[Vec<usize>],
    ff_params: &ParameterSet,
) -> (Vec<CmapGrid>, Vec<CmapTerm>) {
    let mut found: Vec<([usize; 5], usize)> = Vec::new();
    let mut used: BTreeMap<usize, &CmapGrid> = BTreeMap::new();
    for res in &system.residues {
        let Some((rank, grid)) = ff_params.cmap(&res.name) else {
            continue;
        };
        let own = |name: &str| {
            res.atom_range
                .clone()
                .find(|&a| system.atoms[a].name == name)
        };
        let neighbour = |atom: usize, name: &str| {
            adj[atom]
                .iter()
                .copied()
                .find(|&b| !res.atom_range.contains(&b) && system.atoms[b].name == name)
        };
        let (Some(n), Some(ca), Some(c)) = (own("N"), own("CA"), own("C")) else {
            continue;
        };
        let (Some(prev_c), Some(next_n)) = (neighbour(n, "C"), neighbour(c, "N")) else {
            continue;
        };
        found.push(([prev_c, n, ca, c, next_n], rank));
        used.insert(rank, grid);
    }
    let position: HashMap<usize, usize> = used.keys().enumerate().map(|(i, &r)| (r, i)).collect();
    let grids = used.into_values().cloned().collect();
    let terms = found
        .into_iter()
        .map(|(atoms, rank)| CmapTerm {
            atoms,
            grid: position[&rank],
        })
        .collect();
    (grids, terms)
}

/// Generate inpcrd data from a system.
///
/// Extracts atomic positions and box information into the [`Inpcrd`]
/// structure ready for writing to an inpcrd/rst7 file.
pub fn generate_inpcrd_data(system: &System, title: &str) -> Inpcrd {
    Inpcrd {
        title: title.to_owned(),
        positions: system.positions(),
        box_dimensions: system.box_dimensions,
        box_angles: system.box_angles,
    }
}

// ===========================================================================
// Step 1: Adjacency list
// ===========================================================================

/// Build a symmetric adjacency list from the system's bond list.
fn build_adjacency_list(n_atoms: usize, bonds: &[crate::system::Bond]) -> Vec<Vec<usize>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_atoms];
    for bond in bonds {
        adj[bond.atom1].push(bond.atom2);
        adj[bond.atom2].push(bond.atom1);
    }
    // Sort each neighbor list for deterministic enumeration.
    for neighbors in &mut adj {
        neighbors.sort_unstable();
    }
    adj
}

// ===========================================================================
// Step 2: Enumerate angles
// ===========================================================================

/// Enumerate all unique angle triplets (i, j, k) where i-j and j-k are bonded,
/// with i < k to avoid duplicates.
fn enumerate_angles(_n_atoms: usize, adj: &[Vec<usize>]) -> Vec<(usize, usize, usize)> {
    let mut angles = Vec::new();
    for (j, neighbors) in adj.iter().enumerate() {
        for (idx_a, &i) in neighbors.iter().enumerate() {
            for &k in &neighbors[idx_a + 1..] {
                // Since neighbors are sorted and we iterate idx_a < idx_k, i < k is guaranteed.
                angles.push((i, j, k));
            }
        }
    }
    angles
}

// ===========================================================================
// Step 3: Enumerate proper dihedrals
// ===========================================================================

/// Enumerate all proper dihedral quartets (i, j, k, l) from the bond graph.
///
/// Each central bond j-k is traversed once (j < k). For each such bond, all
/// neighbors i of j (i != k) and l of k (l != j) form a dihedral.
fn enumerate_dihedrals(n_atoms: usize, adj: &[Vec<usize>]) -> Vec<(usize, usize, usize, usize)> {
    let mut dihedrals = Vec::new();
    for j in 0..n_atoms {
        for &k in &adj[j] {
            if k <= j {
                continue; // each central bond once
            }
            for &i in &adj[j] {
                if i == k {
                    continue;
                }
                for &l in &adj[k] {
                    if l == j {
                        continue;
                    }
                    dihedrals.push((i, j, k, l));
                }
            }
        }
    }
    dihedrals
}

// ===========================================================================
// Step 4: Enumerate improper dihedrals
// ===========================================================================

/// Assign the three outer atoms of an improper to the given 3-slot type
/// pattern: named types take their slot (lowest atom index first on ties), and
/// `"X"` wildcard slots are filled with the remaining atoms in index order.
fn order_improper_atoms(system: &System, neighbors: &[usize], pattern: [&str; 3]) -> [usize; 3] {
    let mut remaining: Vec<usize> = neighbors.to_vec();
    remaining.sort_unstable();
    let mut slots: [Option<usize>; 3] = [None; 3];
    for (slot, ty) in slots.iter_mut().zip(pattern) {
        if ty == "X" {
            continue;
        }
        if let Some(pos) = remaining
            .iter()
            .position(|&a| system.atoms[a].atom_type == ty)
        {
            *slot = Some(remaining.remove(pos));
        }
    }
    let mut rest = remaining.into_iter();
    slots.map(|s| s.or_else(|| rest.next()).expect("three neighbours"))
}

/// For each atom that has exactly 3 bonds and is a plausible sp2 center
/// (C, N, or similar), check whether the force field defines an improper
/// parameter for the combination. Returns (i, j, k, l) tuples in AMBER
/// convention where the third atom (index 2, 0-based) is the central sp2 atom.
///
/// Outer atoms are ordered the way tleap does (`zbUnitIOIndexTorsionParameters`
/// in `unitio.c`): the first time a parameter is matched in a unit its outer
/// atoms follow the parameter file's written order (`type1`, `type2`, `type4`).
/// LEaP then caches the entry in the unit's local parameter set via
/// `iParmSetAddImproperTerm` using the already-sorted types, resetting `sOrder`
/// to `"0123"`. Every subsequent improper matching the same parameter therefore
/// uses LEaP's canonical sorted order (wildcards `"X"` first, then alphabetical
/// by type).
fn enumerate_impropers(
    system: &System,
    adj: &[Vec<usize>],
    ff_params: &ParameterSet,
) -> Vec<(usize, usize, usize, usize)> {
    let mut impropers = Vec::new();
    let mut seen_params: HashSet<(&str, &str, &str, &str)> = HashSet::new();

    for (center, neighbors) in adj.iter().enumerate() {
        if neighbors.len() != 3 {
            continue;
        }

        let element = &system.atoms[center].element;
        // Only consider sp2-like centers.
        if !matches!(element.as_str(), "C" | "N" | "P") {
            continue;
        }

        let t = |i: usize| system.atoms[i].atom_type.as_str();
        let [n0, n1, n2] = [neighbors[0], neighbors[1], neighbors[2]];
        if let Some(param) =
            ff_params.improper(t(n0), t(n1), &system.atoms[center].atom_type, t(n2))
        {
            let first_use = seen_params.insert((
                param.type1.as_str(),
                param.type2.as_str(),
                param.type3.as_str(),
                param.type4.as_str(),
            ));
            let mut pattern = [
                param.type1.as_str(),
                param.type2.as_str(),
                param.type4.as_str(),
            ];
            if !first_use {
                pattern.sort_unstable_by_key(|&ty| (ty != "X", ty));
            }
            let [p1, p2, p4] = order_improper_atoms(system, neighbors, pattern);
            impropers.push((p1, p2, center, p4));
        }
    }

    impropers
}

// ===========================================================================
// Step 5a: Resolve bond parameters
// ===========================================================================

/// Look up force field parameters for every bond and deduplicate bond types.
///
/// Returns (unique bond types, list of (atom_i, atom_j, type_index) tuples).
#[allow(clippy::type_complexity)]
fn resolve_bond_params(
    system: &System,
    ff_params: &ParameterSet,
) -> Result<(Vec<BondType>, Vec<(usize, usize, usize)>), String> {
    let mut bond_types: Vec<BondType> = Vec::new();
    let mut bond_type_map: HashMap<String, usize> = HashMap::new();
    let mut resolved: Vec<(usize, usize, usize)> = Vec::new();

    for bond in &system.bonds {
        let t1 = &system.atoms[bond.atom1].atom_type;
        let t2 = &system.atoms[bond.atom2].atom_type;

        let param = ff_params.bond(t1, t2).ok_or_else(|| {
            format!(
                "Missing bond parameter for {}-{} (atoms {} {}, {} {})",
                t1,
                t2,
                bond.atom1,
                system.atoms[bond.atom1].name,
                bond.atom2,
                system.atoms[bond.atom2].name,
            )
        })?;

        let key = canonical_bond_key(t1, t2);
        let type_idx = *bond_type_map.entry(key).or_insert_with(|| {
            let idx = bond_types.len();
            bond_types.push(BondType {
                force_constant: param.force_constant,
                eq_value: param.eq_length,
            });
            idx
        });

        resolved.push((bond.atom1, bond.atom2, type_idx));
    }

    Ok((bond_types, resolved))
}

// ===========================================================================
// Step 5b: Resolve angle parameters
// ===========================================================================

/// Look up force field parameters for every angle and deduplicate angle types.
#[allow(clippy::type_complexity)]
fn resolve_angle_params(
    system: &System,
    angles: &[(usize, usize, usize)],
    ff_params: &ParameterSet,
) -> Result<(Vec<AngleType>, Vec<(usize, usize, usize, usize)>), String> {
    let mut angle_types: Vec<AngleType> = Vec::new();
    let mut angle_type_map: HashMap<String, usize> = HashMap::new();
    let mut resolved: Vec<(usize, usize, usize, usize)> = Vec::new();

    for &(i, j, k) in angles {
        let t1 = &system.atoms[i].atom_type;
        let t2 = &system.atoms[j].atom_type;
        let t3 = &system.atoms[k].atom_type;

        let param = ff_params.angle(t1, t2, t3).ok_or_else(|| {
            format!(
                "Missing angle parameter for {}-{}-{} (atoms {}, {}, {})",
                t1, t2, t3, i, j, k,
            )
        })?;

        let key = canonical_angle_key(t1, t2, t3);
        let type_idx = *angle_type_map.entry(key).or_insert_with(|| {
            let idx = angle_types.len();
            angle_types.push(AngleType {
                force_constant: param.force_constant,
                eq_value: param.eq_angle * DEG_TO_RAD,
            });
            idx
        });

        resolved.push((i, j, k, type_idx));
    }

    Ok((angle_types, resolved))
}

// ===========================================================================
// Step 5c: Resolve dihedral parameters
// ===========================================================================

/// Look up force field parameters for every proper dihedral.
///
/// A single dihedral quartet may produce multiple Fourier terms, each getting
/// its own dihedral-type entry. The returned `ResolvedDihedral` records which
/// type indices each quartet maps to.
fn resolve_dihedral_params(
    system: &System,
    dihedrals: &[(usize, usize, usize, usize)],
    ff_params: &ParameterSet,
) -> Result<(Vec<DihedralType>, Vec<ResolvedDihedral>), String> {
    let mut dihedral_types: Vec<DihedralType> = Vec::new();
    let mut dihedral_type_map: HashMap<String, usize> = HashMap::new();
    let mut resolved: Vec<ResolvedDihedral> = Vec::new();

    for &(i, j, k, l) in dihedrals {
        let t1 = &system.atoms[i].atom_type;
        let t2 = &system.atoms[j].atom_type;
        let t3 = &system.atoms[k].atom_type;
        let t4 = &system.atoms[l].atom_type;

        let dp = ff_params.dihedral(t1, t2, t3, t4).ok_or_else(|| {
            format!(
                "Missing dihedral parameter for {}-{}-{}-{} (atoms {}, {}, {}, {})",
                t1, t2, t3, t4, i, j, k, l,
            )
        })?;

        let mut type_indices = Vec::new();
        {
            let divider = if dp.divider > 0.0 { dp.divider } else { 1.0 };
            for term in &dp.terms {
                let effective_fc = term.force_constant / divider;
                let key = format!(
                    "{:.6}_{:.1}_{:.6}_{:.4}_{:.4}",
                    effective_fc, term.periodicity, term.phase, term.scee, term.scnb,
                );
                let type_idx = *dihedral_type_map.entry(key).or_insert_with(|| {
                    let idx = dihedral_types.len();
                    dihedral_types.push(DihedralType {
                        force_constant: effective_fc,
                        periodicity: term.periodicity,
                        phase: term.phase * DEG_TO_RAD,
                        scee: term.scee,
                        scnb: term.scnb,
                    });
                    idx
                });
                type_indices.push(type_idx);
            }
        }

        resolved.push(ResolvedDihedral {
            i,
            j,
            k,
            l,
            type_indices,
        });
    }

    Ok((dihedral_types, resolved))
}

// ===========================================================================
// Step 5d: Resolve improper parameters
// ===========================================================================

/// Look up force field parameters for every improper dihedral.
fn resolve_improper_params(
    system: &System,
    impropers: &[(usize, usize, usize, usize)],
    ff_params: &ParameterSet,
) -> Result<(Vec<DihedralType>, Vec<ResolvedImproper>), String> {
    let mut imp_types: Vec<DihedralType> = Vec::new();
    let mut imp_type_map: HashMap<String, usize> = HashMap::new();
    let mut resolved: Vec<ResolvedImproper> = Vec::new();

    for &(i, j, k, l) in impropers {
        let t1 = &system.atoms[i].atom_type;
        let t2 = &system.atoms[j].atom_type;
        let t3 = &system.atoms[k].atom_type; // central atom
        let t4 = &system.atoms[l].atom_type;

        let param = match ff_params.improper(t1, t2, t3, t4) {
            Some(p) => p,
            // Like tleap, an improper with no parameters is skipped.
            None => continue,
        };

        let key = format!(
            "{:.6}_{:.1}_{:.6}_{:.4}_{:.4}",
            param.force_constant, param.periodicity, param.phase, param.scee, param.scnb,
        );
        let type_idx = *imp_type_map.entry(key).or_insert_with(|| {
            let idx = imp_types.len();
            imp_types.push(DihedralType {
                force_constant: param.force_constant,
                periodicity: param.periodicity,
                phase: param.phase * DEG_TO_RAD,
                scee: param.scee,
                scnb: param.scnb,
            });
            idx
        });

        resolved.push(ResolvedImproper {
            i,
            j,
            k,
            l,
            type_idx,
        });
    }

    Ok((imp_types, resolved))
}

/// Per-atom masses from the force-field atom types, as tleap writes them.
fn atom_type_masses(system: &System, ff_params: &ParameterSet) -> Result<Vec<f64>, String> {
    system
        .atoms
        .iter()
        .map(|a| {
            ff_params
                .atom_type(&a.atom_type)
                .map(|t| t.mass)
                .ok_or_else(|| format!("No mass for atom type '{}' (atom {})", a.atom_type, a.name))
        })
        .collect()
}

// ===========================================================================
// Step 6: Build LJ parameter tables
// ===========================================================================

/// Assign atom type indices and compute the NONBONDED_PARM_INDEX and LJ A/B
/// coefficient arrays.
///
/// Returns `(atom_type_indices, n_types, nb_parm_index, lj_acoef, lj_bcoef)`.
/// Number the atom types in order of first appearance and build their
/// Lorentz-Berthelot LJ table. Extra points (EP, LP) have no LJ.
fn build_lj_table(
    system: &System,
    ff_params: &ParameterSet,
) -> Result<(Vec<usize>, LjTable), String> {
    let mut type_index: HashMap<&str, usize> = HashMap::new();
    let mut type_names: Vec<&str> = Vec::new();
    let mut params: Vec<(f64, f64)> = Vec::new();
    let mut lj_types = Vec::with_capacity(system.atoms.len());
    for atom in &system.atoms {
        let name = atom.atom_type.as_str();
        let t = match type_index.get(name) {
            Some(&t) => t,
            None => {
                let p = match ff_params.lj(name) {
                    Some(lj) => (lj.radius, lj.well_depth),
                    None if name == "EP" || name == "LP" => (0.0, 0.0),
                    None => return Err(format!("Missing LJ parameters for atom type '{}'", name)),
                };
                let idx = params.len();
                params.push(p);
                type_names.push(name);
                type_index.insert(name, idx);
                idx
            }
        };
        lj_types.push(t);
    }
    let mut table = LjTable::from_rmin_half_epsilon(&params);
    for (i, &name_i) in type_names.iter().enumerate() {
        for (j, &name_j) in type_names.iter().enumerate().take(i + 1) {
            if let Some(ov) = ff_params.lj_pair_override(name_i, name_j) {
                table.set_pair_rmin_epsilon(i, j, ov.rmin, ov.well_depth);
            }
        }
    }
    Ok((lj_types, table))
}

// ===========================================================================
// Step 9: Box info
// ===========================================================================

/// Build the `BoxInfo` structure if the system has periodic box dimensions.
fn build_box_info(system: &System) -> Option<BoxInfo> {
    let dims = system.box_dimensions?;

    let molecules = system.find_molecules();
    let atoms_per_molecule: Vec<usize> = molecules.iter().map(|m| m.atom_indices.len()).collect();

    // Determine last solute residue (1-based) and first solvent molecule (1-based).
    // A residue is considered solvent if its name matches a known water or ion name.
    let last_solute_residue = find_last_solute_residue(system);
    let first_solvent_molecule = find_first_solvent_molecule(system, &molecules);

    // Count virtual sites (extra points with atomic_number == 0).
    let num_extra_points = system.atoms.iter().filter(|a| a.atomic_number == 0).count();

    let beta = system.box_angles.map_or(90.0, |angles| angles[1]);

    Some(BoxInfo {
        beta,
        dimensions: dims,
        last_solute_residue,
        atoms_per_molecule,
        first_solvent_molecule,
        num_extra_points,
    })
}

/// Find the 1-based index of the last non-water (solute) residue.
///
/// Matches AMBER tleap's `SOLVENT_POINTERS`: ions placed before water are
/// counted as solute, and only water residues are counted as solvent.
fn find_last_solute_residue(system: &System) -> usize {
    let mut last_solute: usize = 0; // default: no solute residues

    for (idx, res) in system.residues.iter().enumerate() {
        if !res.is_water() {
            last_solute = idx + 1; // 1-based
        }
    }

    // If everything is solute (no solvent), return the total number of residues.
    if last_solute == 0 {
        system.residues.len()
    } else {
        last_solute
    }
}

/// Find the 1-based index of the first solvent (water) molecule.
fn find_first_solvent_molecule(system: &System, molecules: &[crate::system::Molecule]) -> usize {
    let solvent_residues: HashSet<usize> = system
        .residues
        .iter()
        .enumerate()
        .filter(|(_, r)| r.is_water())
        .map(|(idx, _)| idx)
        .collect();

    if solvent_residues.is_empty() {
        // No solvent; return total molecules + 1 (meaning "no solvent" in AMBER).
        return molecules.len() + 1;
    }

    // Find the first molecule that contains an atom belonging to a solvent residue.
    for (mol_idx, mol) in molecules.iter().enumerate() {
        if let Some(&first_atom) = mol.atom_indices.first() {
            let res_idx = system.atoms[first_atom].residue_idx;
            if solvent_residues.contains(&res_idx) {
                return mol_idx + 1; // 1-based
            }
        }
    }

    molecules.len() + 1
}

// ===========================================================================
// Canonical key helpers
// ===========================================================================

/// Produce a canonical key for a bond type pair (alphabetically sorted).
fn canonical_bond_key(t1: &str, t2: &str) -> String {
    if t1 <= t2 {
        format!("{}-{}", t1, t2)
    } else {
        format!("{}-{}", t2, t1)
    }
}

/// Produce a canonical key for an angle type triple (central type fixed,
/// end types alphabetically sorted).
fn canonical_angle_key(t1: &str, t2: &str, t3: &str) -> String {
    if t1 <= t3 {
        format!("{}-{}-{}", t1, t2, t3)
    } else {
        format!("{}-{}-{}", t3, t2, t1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system;
    use rst_core::forcefield::frcmod::parse_frcmod;

    fn make_atom(name: &str, atom_type: &str, element: &str) -> system::Atom {
        let atomic_number = rst_core::element::atomic_number(element) as i32;
        system::Atom {
            name: name.into(),
            atom_type: atom_type.into(),
            element: element.into(),
            charge: 0.0,
            mass: 12.0,
            atomic_number,
            position: [0.0, 0.0, 0.0],
            residue_idx: 0,
        }
    }

    fn improper_atom_names(top: &Topology) -> Vec<[String; 4]> {
        let names = top.atom_names();
        top.dihedrals()
            .iter()
            .filter(|d| d.improper)
            .map(|d| {
                [
                    names[d.i].clone(),
                    names[d.j].clone(),
                    names[d.k].clone(),
                    names[d.l].clone(),
                ]
            })
            .collect()
    }

    /// Build a minimal two-center peptide-like system and parameter set to test
    /// first-vs-subsequent ordering for a single N-centered improper parameter.
    fn two_n_centers(ca_type: &str, improper_line: &str) -> (System, ParameterSet) {
        let frcmod = format!(
            "\
test params
MASS
N   14.01
C   12.01
{ca_type:<3} 12.01
H   1.008

BOND
N -C   490.0  1.335
N -{ca_type:<2}  337.0  1.449
N -H   434.0  1.010

ANGLE
C -N -{ca_type:<2}  50.0  121.9
C -N -H   50.0  120.0
{ca_type:<2}-N -H   50.0  118.0

DIHE

IMPROPER
{improper_line}

NONBON
N   1.8240  0.1700
C   1.9080  0.0860
{ca_type:<3} 1.9080  0.1094
H   0.6000  0.0157
"
        );
        let params = parse_frcmod(&frcmod).expect("parse frcmod");

        let mut sys = System::new();
        for (seq, suffix) in [(1, "1"), (2, "2")] {
            sys.add_residue(
                "PEP",
                'A',
                seq,
                vec![
                    make_atom(&format!("N{suffix}"), "N", "N"),
                    make_atom(&format!("H{suffix}"), "H", "H"),
                    make_atom(&format!("CA{suffix}"), ca_type, "C"),
                    make_atom(&format!("C{suffix}"), "C", "C"),
                ],
                vec![(0, 1), (0, 2), (0, 3)],
            );
        }
        (sys, params)
    }

    #[test]
    fn first_improper_uses_written_order_and_subsequent_uses_canonical_order() {
        let (sys, params) =
            two_n_centers("XC", "C -XC-N -H          1.1          180.          2.");
        let top = build_topology(&sys, &params, "test").expect("build topology");
        assert_eq!(
            improper_atom_names(&top),
            vec![
                // First occurrence: written order C - XC - N - H
                ["C1", "CA1", "N1", "H1"].map(str::to_string),
                // Second occurrence: canonical alphabetical order C - H - N - XC
                ["C2", "H2", "N2", "CA2"].map(str::to_string),
            ]
        );
    }

    #[test]
    fn subsequent_wildcard_improper_sorts_wildcards_before_named_types() {
        let (sys, params) =
            two_n_centers("CT", "H -X -N -C          1.1          180.          2.");
        let top = build_topology(&sys, &params, "test").expect("build topology");
        assert_eq!(
            improper_atom_names(&top),
            vec![
                // First occurrence: written order H - X - N - C
                ["H1", "CA1", "N1", "C1"].map(str::to_string),
                // Second occurrence: canonical order puts X before C and H -> X - C - N - H
                ["CA2", "C2", "N2", "H2"].map(str::to_string),
            ]
        );
    }

    #[test]
    fn canonical_parameter_order_is_stable_and_ties_break_by_atom_index() {
        let frcmod = "\
test params
MASS
C   12.01
O   16.00
N   14.01
CT  12.01
CA  12.01
HA  1.008

BOND
C -O   570.0  1.229
C -N   490.0  1.335
C -CT  317.0  1.522
CA-CA  469.0  1.400
CA-HA  367.0  1.080

ANGLE
O -C -N   80.0  122.9
O -C -CT  80.0  120.4
N -C -CT  70.0  116.6
CA-CA-CA  63.0  120.0
CA-CA-HA  50.0  120.0

DIHE

IMPROPER
X -X -C -O          10.5         180.          2.
CA-CA-CA-HA          1.1         180.          2.

NONBON
C   1.9080  0.0860
O   1.6612  0.2100
N   1.8240  0.1700
CT  1.9080  0.1094
CA  1.9080  0.0860
HA  1.4590  0.0150
";
        let params = parse_frcmod(frcmod).expect("parse frcmod");

        let mut sys = System::new();
        for (seq, suffix) in [(1, "1"), (2, "2")] {
            // Wildcard tie-break: N has lower atom index than CT in res 1,
            // CT has lower atom index than N in res 2.
            let atoms = if seq == 1 {
                vec![
                    make_atom("C1", "C", "C"),
                    make_atom("N1", "N", "N"),
                    make_atom("CT1", "CT", "C"),
                    make_atom("O1", "O", "O"),
                ]
            } else {
                vec![
                    make_atom("C2", "C", "C"),
                    make_atom("CT2", "CT", "C"),
                    make_atom("N2", "N", "N"),
                    make_atom("O2", "O", "O"),
                ]
            };
            sys.add_residue("CAR", 'A', seq, atoms, vec![(0, 1), (0, 2), (0, 3)]);

            // Repeated named type CA: lower atom index goes first.
            sys.add_residue(
                "ARO",
                'A',
                seq + 2,
                vec![
                    make_atom(&format!("CG{suffix}"), "CA", "C"),
                    make_atom(&format!("CE{suffix}"), "CA", "C"),
                    make_atom(&format!("CD{suffix}"), "CA", "C"),
                    make_atom(&format!("HD{suffix}"), "HA", "H"),
                ],
                vec![(2, 0), (2, 1), (2, 3)],
            );
        }

        let top = build_topology(&sys, &params, "test").expect("build topology");
        assert_eq!(
            improper_atom_names(&top),
            vec![
                ["N1", "CT1", "C1", "O1"].map(str::to_string),
                ["CG1", "CE1", "CD1", "HD1"].map(str::to_string),
                ["CT2", "N2", "C2", "O2"].map(str::to_string),
                ["CG2", "CE2", "CD2", "HD2"].map(str::to_string),
            ]
        );
    }

    #[test]
    fn build_topology_carries_per_dihedral_scee_scnb_onto_types_and_14_pairs() {
        let frcmod = "\
test per-dihedral scaling
MASS
cD  12.01
cA  12.01

BOND
cD-cD  300.0  1.52
cD-cA  300.0  1.52

ANGLE
cD-cD-cD  60.0  109.5
cD-cD-cA  60.0  109.5

DIHE
cD-cD-cD-cD    1    0.100    0.000   3.0    SCEE=1.2 SCNB=6.0
cD-cD-cD-cA    1    0.100    0.000   3.0

NONBON
cD  1.9080  0.1094
cA  1.9080  0.1094
";
        let params = parse_frcmod(frcmod).expect("parse frcmod");

        let mut sys = System::new();
        sys.add_residue(
            "LIP",
            'A',
            1,
            vec![
                make_atom("C1", "cD", "C"),
                make_atom("C2", "cD", "C"),
                make_atom("C3", "cD", "C"),
                make_atom("C4", "cD", "C"),
                make_atom("C5", "cA", "C"),
            ],
            vec![(0, 1), (1, 2), (2, 3), (3, 4)],
        );

        let top = build_topology(&sys, &params, "test").expect("build topology");
        assert_eq!(top.dihedral_types().len(), 2);

        let pair_03 = top
            .pairs_14()
            .iter()
            .find(|p| (p.i, p.j) == (0, 3))
            .expect("1-4 pair (0, 3)");
        assert_eq!((pair_03.scee, pair_03.scnb), (1.2, 6.0));

        let pair_14 = top
            .pairs_14()
            .iter()
            .find(|p| (p.i, p.j) == (1, 4))
            .expect("1-4 pair (1, 4)");
        assert_eq!((pair_14.scee, pair_14.scnb), (1.2, 2.0));
    }

    #[test]
    fn born_radii_and_screen_match_tleap_mbondi_defaults() {
        let frcmod = "\
test born defaults
MASS
CT  12.01
HC   1.008
N   14.01
H    1.008
OH  16.00
HO   1.008
SH  32.06
HS   1.008
P   30.97
F   19.00
Cl- 35.45
Na+ 22.99

BOND
CT-HC  340.0  1.09
N -H   434.0  1.01
OH-HO  553.0  0.96
SH-HS  274.0  1.336

ANGLE

DIHE

IMPROPER

NONBON
CT   1.9080  0.1094
HC   1.4870  0.0157
N    1.8240  0.1700
H    0.6000  0.0157
OH   1.7210  0.2104
HO   0.0000  0.0000
SH   2.0000  0.2500
HS   0.6000  0.0157
P    2.1000  0.2000
F    1.7500  0.0610
Cl-  2.4700  0.1000
Na+  1.3690  0.0874
";
        let params = parse_frcmod(frcmod).expect("parse frcmod");
        let mut sys = System::new();
        // C-HC, N-HN, O-HO, S-HS, P, F, Cl, Na+
        sys.add_residue(
            "TST",
            'A',
            1,
            vec![
                make_atom("C1", "CT", "C"),
                make_atom("HC", "HC", "H"),
                make_atom("N1", "N", "N"),
                make_atom("HN", "H", "H"),
                make_atom("O1", "OH", "O"),
                make_atom("HO", "HO", "H"),
                make_atom("S1", "SH", "S"),
                make_atom("HS", "HS", "H"),
                make_atom("P1", "P", "P"),
                make_atom("F1", "F", "F"),
                make_atom("CL", "Cl-", "Cl"),
                make_atom("NA", "Na+", "Na"),
            ],
            vec![(0, 1), (2, 3), (4, 5), (6, 7)],
        );
        let top = build_topology(&sys, &params, "test").expect("build topology");
        let radii = top.radii();
        let screen = top.screen();

        assert_eq!(radii[1], 1.30, "H bonded to C");
        assert_eq!(radii[3], 1.30, "H bonded to N");
        assert_eq!(radii[5], 0.80, "H bonded to O");
        assert_eq!(radii[7], 0.80, "H bonded to S");
        assert_eq!(radii[8], 1.85, "P");
        assert_eq!(radii[9], 1.50, "F");
        assert_eq!(radii[10], 1.70, "Cl");
        assert_eq!(radii[11], 1.50, "Na+");

        assert_eq!(screen[8], 0.86, "P screen");
        assert_eq!(screen[9], 0.88, "F screen");
    }

    #[test]
    fn solvent_pointers_treat_ions_as_solute_like_tleap() {
        let mut sys = System::new();
        sys.box_dimensions = Some([20.0, 20.0, 20.0]);
        // Residue 1: solute peptide (2 atoms)
        sys.add_residue(
            "ALA",
            'A',
            1,
            vec![make_atom("N", "N", "N"), make_atom("CA", "CX", "C")],
            vec![(0, 1)],
        );
        // Residue 2: Na+ ion (1 atom)
        sys.add_residue("Na+", ' ', 2, vec![make_atom("Na+", "Na+", "Na")], vec![]);
        // Residue 3: Cl- ion (1 atom)
        sys.add_residue("Cl-", ' ', 3, vec![make_atom("Cl-", "Cl-", "Cl")], vec![]);
        // Residue 4: WAT (3 atoms)
        sys.add_residue(
            "WAT",
            'W',
            4,
            vec![
                make_atom("O", "OW", "O"),
                make_atom("H1", "HW", "H"),
                make_atom("H2", "HW", "H"),
            ],
            vec![(0, 1), (0, 2)],
        );

        let box_info = build_box_info(&sys).expect("box info");
        assert_eq!(box_info.last_solute_residue, 3);
        assert_eq!(box_info.atoms_per_molecule, vec![2, 1, 1, 3]);
        assert_eq!(box_info.first_solvent_molecule, 4);
    }

    #[test]
    fn ljedit_overrides_off_diagonal_lj_table_coefficients() {
        let frcmod = "\
test ljedit
MASS
CA 12.01
OW 16.00

NONBON
  CA  1.9080  0.0860
  OW  1.7683  0.1520

LJEDIT
  CA  OW  1.5000  0.1000  2.0000  0.2500
";
        let params = parse_frcmod(frcmod).expect("parse frcmod");
        let mut sys = System::new();
        sys.add_residue(
            "TST",
            ' ',
            1,
            vec![make_atom("C1", "CA", "C"), make_atom("O1", "OW", "O")],
            vec![],
        );

        let top = build_topology(&sys, &params, "ljedit").expect("build topology");
        let lj = top.lj_table();
        let t_ca = top.lj_types()[0];
        let t_ow = top.lj_types()[1];

        // Off-diagonal CA-OW must match AmberTools tleap LJEDIT values:
        // Rmin = 1.5 + 2.0 = 3.5, eps = sqrt(0.1 * 0.25)
        let (a_ca_ow, b_ca_ow) = lj.ab(t_ca, t_ow);
        let (a_ow_ca, b_ow_ca) = lj.ab(t_ow, t_ca);
        assert_eq!((a_ca_ow, b_ca_ow), (a_ow_ca, b_ow_ca));
        assert!(
            (a_ca_ow - 5.34301676e5).abs() < 1.0,
            "expected A ~ 5.34301676e5, got {a_ca_ow}"
        );
        assert!(
            (b_ca_ow - 5.81310632e2).abs() < 1e-4,
            "expected B ~ 5.81310632e2, got {b_ca_ow}"
        );

        // Diagonal CA-CA and OW-OW remain standard Lorentz-Berthelot
        let (a_ca_ca, b_ca_ca) = lj.ab(t_ca, t_ca);
        assert!((a_ca_ca - 8.19971662e5).abs() < 1.0);
        assert!((b_ca_ca - 5.31102864e2).abs() < 1e-4);

        let (a_ow_ow, b_ow_ow) = lj.ab(t_ow, t_ow);
        assert!((a_ow_ow - 5.81935564e5).abs() < 1.0);
        assert!((b_ow_ow - 5.94825035e2).abs() < 1e-4);
    }
}
