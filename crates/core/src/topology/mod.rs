//! The in-memory Topology: atoms, connectivity, and assigned force-field terms.
//!
//! A [`Topology`] is produced by the system builder (tleap), the prmtop
//! reader, or [`Topology::subset`], and is only ever constructed through the
//! validating [`TopologyBuilder`]. Its fields are private; read it through
//! the slice accessors.
//!
//! Units follow ADR-0002: Å, kcal/mol, radians and elementary charges.
//! Indices are 0-based throughout.

mod born;
mod builder;
mod hmr;

use std::ops::Range;

use crate::forcefield::CmapGrid;

pub use born::BornRadiiSet;
pub use builder::TopologyBuilder;
pub use hmr::DEFAULT_HMR_MASS;

/// One atom, as handed to [`TopologyBuilder::add_atom`].
#[derive(Debug, Clone, PartialEq)]
pub struct Atom {
    pub name: String,
    /// AMBER atom type name, e.g. `"CX"`.
    pub amber_type: String,
    /// Index into the [`LjTable`] types.
    pub lj_type: usize,
    /// Partial charge in elementary charges.
    pub charge: f64,
    /// Atomic number; 0 for extra points.
    pub atomic_number: i32,
    /// Mass in amu.
    pub mass: f64,
    /// Born radius in Å.
    pub radius: f64,
    /// GB screening parameter.
    pub screen: f64,
}

/// Harmonic bond parameters: `E = k (r - r0)²`, kcal/mol/Å² and Å.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondType {
    pub k: f64,
    pub r0: f64,
}

/// Harmonic angle parameters: `E = k (θ - θ0)²`, kcal/mol/rad² and radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngleType {
    pub k: f64,
    pub theta0: f64,
}

/// One Fourier term `E = k (1 + cos(n φ - phase))` and the 1-4 scaling of
/// the pair it carries, if any.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DihedralType {
    /// kcal/mol.
    pub k: f64,
    pub periodicity: f64,
    /// Radians.
    pub phase: f64,
    /// 1-4 electrostatic scaling: the 1-4 energy is divided by this.
    pub scee: f64,
    /// 1-4 van der Waals scaling: the 1-4 energy is divided by this.
    pub scnb: f64,
}

/// A bond between atoms `i` and `j` with parameters `bond_types()[ty]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bond {
    pub i: usize,
    pub j: usize,
    pub ty: usize,
}

/// An angle `i-j-k` (vertex `j`) with parameters `angle_types()[ty]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Angle {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub ty: usize,
}

/// One Fourier term of a torsion `i-j-k-l` with parameters
/// `dihedral_types()[ty]`. A multi-term torsion is several `Dihedral`s on
/// the same atoms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dihedral {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub l: usize,
    pub ty: usize,
    /// An improper torsion (central atom `k`).
    pub improper: bool,
    /// This term carries the scaled 1-4 nonbonded pair `(i, l)`. One term
    /// per 1-4 pair should set it; if several do, the first one's scaling
    /// is used and the pair is still computed once.
    pub calc_14: bool,
}

/// A scaled 1-4 nonbonded pair (`i < j`), derived from the dihedrals that
/// set [`Dihedral::calc_14`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pair14 {
    pub i: usize,
    pub j: usize,
    pub scee: f64,
    pub scnb: f64,
}

/// One CMAP term: the five backbone atoms C(i-1), N, CA, C, N(i+1)
/// whose φ/ψ select an energy from `cmap_grids()[grid]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CmapTerm {
    pub atoms: [usize; 5],
    pub grid: usize,
}

/// Lennard-Jones pair coefficients by atom type: `E = A/r¹² - B/r⁶`
/// (kcal/mol·Å¹² and kcal/mol·Å⁶).
#[derive(Debug, Clone, PartialEq)]
pub struct LjTable {
    n_types: usize,
    /// `n_types²` entries: index into `acoef`/`bcoef` for each type pair.
    pair_index: Vec<usize>,
    acoef: Vec<f64>,
    bcoef: Vec<f64>,
}

impl LjTable {
    /// A table from explicit coefficients. `pair_index[n_types * ti + tj]`
    /// indexes `acoef`/`bcoef` (0-based). Checked by [`TopologyBuilder::build`].
    pub fn new(n_types: usize, pair_index: Vec<usize>, acoef: Vec<f64>, bcoef: Vec<f64>) -> Self {
        Self {
            n_types,
            pair_index,
            acoef,
            bcoef,
        }
    }

    /// A table from per-type `(Rmin/2 in Å, ε in kcal/mol)` with
    /// Lorentz-Berthelot combining, laid out as tleap writes it (lower
    /// triangle, row by row).
    pub fn from_rmin_half_epsilon(params: &[(f64, f64)]) -> Self {
        let n = params.len();
        let mut pair_index = vec![0; n * n];
        let mut acoef = Vec::with_capacity(n * (n + 1) / 2);
        let mut bcoef = Vec::with_capacity(n * (n + 1) / 2);
        for i in 0..n {
            for j in 0..=i {
                let rmin = params[i].0 + params[j].0;
                let eps = (params[i].1 * params[j].1).sqrt();
                let rmin6 = rmin.powi(6);
                pair_index[n * i + j] = acoef.len();
                pair_index[n * j + i] = acoef.len();
                acoef.push(eps * rmin6 * rmin6);
                bcoef.push(2.0 * eps * rmin6);
            }
        }
        Self::new(n, pair_index, acoef, bcoef)
    }

    pub fn n_types(&self) -> usize {
        self.n_types
    }

    /// `n_types²` entries indexing [`Self::acoef`]/[`Self::bcoef`].
    pub fn pair_index(&self) -> &[usize] {
        &self.pair_index
    }

    pub fn acoef(&self) -> &[f64] {
        &self.acoef
    }

    pub fn bcoef(&self) -> &[f64] {
        &self.bcoef
    }

    /// `(A, B)` for a pair of atom types.
    #[inline]
    pub fn ab(&self, ti: usize, tj: usize) -> (f64, f64) {
        let idx = self.pair_index[self.n_types * ti + tj];
        (self.acoef[idx], self.bcoef[idx])
    }

    /// Override the `(A, B)` coefficients for the unordered pair `(ti, tj)`
    /// from a combined `(Rmin in Å, ε in kcal/mol)` pair (e.g. `LJEDIT`).
    pub fn set_pair_rmin_epsilon(&mut self, ti: usize, tj: usize, rmin: f64, eps: f64) {
        let idx = self.pair_index[self.n_types * ti + tj];
        let rmin6 = rmin.powi(6);
        self.acoef[idx] = eps * rmin6 * rmin6;
        self.bcoef[idx] = 2.0 * eps * rmin6;
    }

    /// `(σ in Å, ε in kcal/mol)` of a type, from its self-interaction; zero
    /// for a type without LJ (e.g. an extra point).
    pub fn sigma_epsilon(&self, t: usize) -> (f64, f64) {
        let (a, b) = self.ab(t, t);
        if a.abs() > 1e-20 && b.abs() > 1e-20 {
            ((a / b).powf(1.0 / 6.0), b * b / (4.0 * a))
        } else {
            (0.0, 0.0)
        }
    }
}

/// Periodic box and solvent layout, as recorded in a prmtop's
/// SOLVENT_POINTERS, ATOMS_PER_MOLECULE and BOX_DIMENSIONS.
#[derive(Debug, Clone, PartialEq)]
pub struct BoxInfo {
    /// Box angle β in degrees (90 for orthorhombic).
    pub beta: f64,
    /// Box lengths in Å.
    pub dimensions: [f64; 3],
    /// Last solute residue (1-based).
    pub last_solute_residue: usize,
    /// Number of atoms in each molecule, in order; sums to the atom count.
    pub atoms_per_molecule: Vec<usize>,
    /// First solvent molecule (1-based).
    pub first_solvent_molecule: usize,
    /// Number of extra points (virtual sites).
    pub num_extra_points: usize,
}

/// Atom indices grouped contiguously by residue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtomSelection {
    /// Flat list of atom indices grouped contiguously by residue.
    pub atom_indices: Vec<usize>,
    /// Start offset of each residue in `atom_indices`, plus a final end.
    pub residue_offsets: Vec<usize>,
    /// 0-based residue index in the [`Topology`] for each grouped residue.
    pub residue_indices: Vec<usize>,
    pub residue_labels: Vec<String>,
}

/// The in-memory description of a molecular system. See the module docs.
#[derive(Debug, Clone)]
pub struct Topology {
    title: String,

    atom_names: Vec<String>,
    amber_types: Vec<String>,
    lj_types: Vec<usize>,
    charges: Vec<f64>,
    atomic_numbers: Vec<i32>,
    masses: Vec<f64>,
    radii: Vec<f64>,
    screen: Vec<f64>,
    radius_set_label: String,

    residue_labels: Vec<String>,
    residue_starts: Vec<usize>,

    lj: LjTable,

    bond_types: Vec<BondType>,
    bonds: Vec<Bond>,
    angle_types: Vec<AngleType>,
    angles: Vec<Angle>,
    dihedral_types: Vec<DihedralType>,
    dihedrals: Vec<Dihedral>,
    cmap_grids: Vec<CmapGrid>,
    cmaps: Vec<CmapTerm>,

    box_info: Option<BoxInfo>,

    // Derived by the builder.
    atom_residue_indices: Vec<usize>,
    exclusion_offsets: Vec<usize>,
    exclusion_partners: Vec<usize>,
    pairs_14: Vec<Pair14>,
}

impl Topology {
    pub fn title(&self) -> &str {
        &self.title
    }

    // ---- atoms ----

    pub fn n_atoms(&self) -> usize {
        self.atom_names.len()
    }

    pub fn atom_names(&self) -> &[String] {
        &self.atom_names
    }

    /// AMBER atom type names.
    pub fn amber_types(&self) -> &[String] {
        &self.amber_types
    }

    /// Per-atom index into [`Self::lj_table`].
    pub fn lj_types(&self) -> &[usize] {
        &self.lj_types
    }

    /// Partial charges in elementary charges.
    pub fn charges(&self) -> &[f64] {
        &self.charges
    }

    pub fn atomic_numbers(&self) -> &[i32] {
        &self.atomic_numbers
    }

    /// Masses in amu.
    pub fn masses(&self) -> &[f64] {
        &self.masses
    }

    /// Born radii in Å.
    pub fn radii(&self) -> &[f64] {
        &self.radii
    }

    /// GB screening parameters.
    pub fn screen(&self) -> &[f64] {
        &self.screen
    }

    /// The `RADIUS_SET` header label (e.g. `"modified Bondi radii (mbondi)"`).
    pub fn radius_set_label(&self) -> &str {
        &self.radius_set_label
    }

    // ---- residues ----

    pub fn n_residues(&self) -> usize {
        self.residue_labels.len()
    }

    pub fn residue_labels(&self) -> &[String] {
        &self.residue_labels
    }

    /// First atom of each residue.
    pub fn residue_starts(&self) -> &[usize] {
        &self.residue_starts
    }

    /// Atoms of residue `r`.
    pub fn residue_range(&self, r: usize) -> Range<usize> {
        let end = self
            .residue_starts
            .get(r + 1)
            .copied()
            .unwrap_or(self.n_atoms());
        self.residue_starts[r]..end
    }

    /// The residue index of each atom.
    pub fn atom_residue_indices(&self) -> Vec<usize> {
        self.atom_residue_indices.clone()
    }

    /// Cached slice mapping each atom index to its 0-based residue index.
    pub fn atom_residue_indices_slice(&self) -> &[usize] {
        &self.atom_residue_indices
    }

    // ---- nonbonded ----

    pub fn lj_table(&self) -> &LjTable {
        &self.lj
    }

    /// `(A, B)` LJ coefficients for a pair of atoms.
    #[inline]
    pub fn lj_ab(&self, i: usize, j: usize) -> (f64, f64) {
        self.lj.ab(self.lj_types[i], self.lj_types[j])
    }

    /// `(σ in Å, ε in kcal/mol)` of an atom's LJ type.
    pub fn lj_sigma_epsilon(&self, atom: usize) -> (f64, f64) {
        self.lj.sigma_epsilon(self.lj_types[atom])
    }

    /// Per-atom Lennard-Jones σ in Å.
    pub fn sigmas(&self) -> Vec<f64> {
        (0..self.n_atoms())
            .map(|i| self.lj_sigma_epsilon(i).0)
            .collect()
    }

    /// Per-atom Lennard-Jones ε in kcal/mol.
    pub fn epsilons(&self) -> Vec<f64> {
        (0..self.n_atoms())
            .map(|i| self.lj_sigma_epsilon(i).1)
            .collect()
    }

    /// Atoms excluded from the regular nonbonded interaction with atom `i`
    /// that have a higher index: every atom within three bonds, so 1-4
    /// pairs are excluded here and handled by [`Self::pairs_14`].
    #[inline]
    pub fn excluded_partners(&self, i: usize) -> &[usize] {
        let start = self.exclusion_offsets[i];
        let end = self.exclusion_offsets[i + 1];
        &self.exclusion_partners[start..end]
    }

    /// Every excluded pair `(i, j)` with `i < j`.
    pub fn excluded_pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.n_atoms())
            .flat_map(move |i| self.excluded_partners(i).iter().map(move |&j| (i, j)))
    }

    /// Scaled 1-4 pairs, each once, with the scaling of the dihedral term
    /// that carries it.
    pub fn pairs_14(&self) -> &[Pair14] {
        &self.pairs_14
    }

    // ---- bonded ----

    pub fn bonds(&self) -> &[Bond] {
        &self.bonds
    }

    pub fn bond_types(&self) -> &[BondType] {
        &self.bond_types
    }

    pub fn angles(&self) -> &[Angle] {
        &self.angles
    }

    pub fn angle_types(&self) -> &[AngleType] {
        &self.angle_types
    }

    pub fn dihedrals(&self) -> &[Dihedral] {
        &self.dihedrals
    }

    pub fn dihedral_types(&self) -> &[DihedralType] {
        &self.dihedral_types
    }

    pub fn cmap_grids(&self) -> &[CmapGrid] {
        &self.cmap_grids
    }

    pub fn cmaps(&self) -> &[CmapTerm] {
        &self.cmaps
    }

    pub fn box_info(&self) -> Option<&BoxInfo> {
        self.box_info.as_ref()
    }

    // ---- residue-based queries ----

    fn check_residue(&self, r: usize) -> Result<(), String> {
        if r >= self.n_residues() {
            return Err(format!(
                "Residue index {r} out of range (0-{})",
                self.n_residues().saturating_sub(1)
            ));
        }
        Ok(())
    }

    pub(crate) fn first_atom_out_of_range(&self, atom_indices: &[usize]) -> Option<usize> {
        let n_atoms = self.n_atoms();
        atom_indices.iter().copied().find(|&a| a >= n_atoms)
    }

    pub(crate) fn check_atoms(&self, atom_indices: &[usize]) -> Result<(), String> {
        if let Some(bad) = self.first_atom_out_of_range(atom_indices) {
            return Err(format!(
                "Atom index {bad} out of range (0-{})",
                self.n_atoms().saturating_sub(1)
            ));
        }
        Ok(())
    }

    /// `(atom indices, residue offsets)` covering every residue, with a
    /// final end offset.
    pub fn build_resmap(&self) -> (Vec<i64>, Vec<i64>) {
        let indices = (0..self.n_atoms() as i64).collect();
        let mut offsets: Vec<i64> = self.residue_starts.iter().map(|&s| s as i64).collect();
        offsets.push(self.n_atoms() as i64);
        (indices, offsets)
    }

    /// Atoms of the given residues, grouped by residue.
    pub fn build_selection(&self, residue_indices: &[usize]) -> Result<AtomSelection, String> {
        let mut atom_indices = Vec::new();
        let mut residue_offsets = Vec::with_capacity(residue_indices.len() + 1);
        let mut residue_labels = Vec::with_capacity(residue_indices.len());
        for &r in residue_indices {
            self.check_residue(r)?;
            residue_offsets.push(atom_indices.len());
            atom_indices.extend(self.residue_range(r));
            residue_labels.push(self.residue_labels[r].clone());
        }
        residue_offsets.push(atom_indices.len());
        Ok(AtomSelection {
            atom_indices,
            residue_offsets,
            residue_indices: residue_indices.to_vec(),
            residue_labels,
        })
    }

    /// Validate, deduplicate, and canonicalize atom indices into a contiguous residue-grouped [`AtomSelection`].
    pub fn atom_selection_from_atoms(
        &self,
        atom_indices: Vec<usize>,
    ) -> Result<AtomSelection, String> {
        self.check_atoms(&atom_indices)?;
        let sorted: std::collections::BTreeSet<usize> = atom_indices.into_iter().collect();
        Ok(self.group_canonical_atoms(sorted.into_iter().collect()))
    }

    pub(crate) fn group_canonical_atoms(&self, canonical_atoms: Vec<usize>) -> AtomSelection {
        let atom_res = self.atom_residue_indices_slice();
        let mut residue_offsets = Vec::new();
        let mut residue_indices = Vec::new();
        let mut residue_labels = Vec::new();
        let mut last_res = None;
        for (pos, &a) in canonical_atoms.iter().enumerate() {
            let r = atom_res[a];
            if last_res != Some(r) {
                residue_offsets.push(pos);
                residue_indices.push(r);
                residue_labels.push(self.residue_labels[r].clone());
                last_res = Some(r);
            }
        }
        residue_offsets.push(canonical_atoms.len());
        AtomSelection {
            atom_indices: canonical_atoms,
            residue_offsets,
            residue_indices,
            residue_labels,
        }
    }

    /// Atoms of the given residues, as one flat list.
    pub fn get_atom_indices_for_residues(
        &self,
        residue_indices: &[usize],
    ) -> Result<Vec<usize>, String> {
        let mut atoms = Vec::new();
        for &r in residue_indices {
            self.check_residue(r)?;
            atoms.extend(self.residue_range(r));
        }
        Ok(atoms)
    }

    /// Bonds with both atoms in residue `r`, as atom pairs.
    pub fn get_bonds_for_residue(&self, r: usize) -> Result<Vec<(usize, usize)>, String> {
        self.get_bonds_for_residues(&[r])
    }

    /// Bonds with both atoms in the given residues, as atom pairs.
    pub fn get_bonds_for_residues(
        &self,
        residue_indices: &[usize],
    ) -> Result<Vec<(usize, usize)>, String> {
        let atoms: std::collections::HashSet<usize> = self
            .get_atom_indices_for_residues(residue_indices)?
            .into_iter()
            .collect();
        Ok(self
            .bonds
            .iter()
            .filter(|b| atoms.contains(&b.i) && atoms.contains(&b.j))
            .map(|b| (b.i, b.j))
            .collect())
    }

    /// The Topology of a subset of atoms, renumbered from 0 in the given
    /// order. Keeps every term whose atoms are all in the subset, all the
    /// parameter types, and the residues the atoms belong to; drops the box.
    ///
    /// `atoms` must be distinct; a new residue starts wherever consecutive
    /// atoms come from different residues. Exclusions are re-derived from
    /// the bonds that survive, so two kept atoms joined only through a
    /// dropped atom are no longer excluded: subset whole molecules or
    /// residues to keep the original physics.
    pub fn subset(&self, atoms: &[usize]) -> Result<Topology, String> {
        let mut old_to_new = vec![usize::MAX; self.n_atoms()];
        for (n, &o) in atoms.iter().enumerate() {
            if o >= self.n_atoms() {
                return Err(format!("subset atom {o} out of range"));
            }
            if old_to_new[o] != usize::MAX {
                return Err("subset atoms must be distinct".into());
            }
            old_to_new[o] = n;
        }
        let map = |old: usize| {
            let v = old_to_new[old];
            (v != usize::MAX).then_some(v)
        };

        let mut b = TopologyBuilder::new(&self.title);
        b.set_lj_table(self.lj.clone());
        b.set_radius_set_label(self.radius_set_label.clone());
        let residue_of = self.atom_residue_indices_slice();
        let mut last_residue = None;
        let mut closed_residues = vec![false; self.n_residues()];
        for &old in atoms {
            let r = residue_of[old];
            if last_residue != Some(r) {
                if closed_residues[r] {
                    return Err(format!(
                        "subset atoms of residue {r} ({}) must be contiguous",
                        self.residue_labels[r]
                    ));
                }
                if let Some(prev) = last_residue {
                    closed_residues[prev] = true;
                }
                b.add_residue(&self.residue_labels[r]);
                last_residue = Some(r);
            }
            b.add_atom(self.atom(old));
        }
        for &t in &self.bond_types {
            b.add_bond_type(t);
        }
        for &t in &self.angle_types {
            b.add_angle_type(t);
        }
        for &t in &self.dihedral_types {
            b.add_dihedral_type(t);
        }
        for g in &self.cmap_grids {
            b.add_cmap_grid(g.clone());
        }
        for x in &self.bonds {
            if let (Some(i), Some(j)) = (map(x.i), map(x.j)) {
                b.add_bond(Bond { i, j, ty: x.ty });
            }
        }
        for x in &self.angles {
            if let (Some(i), Some(j), Some(k)) = (map(x.i), map(x.j), map(x.k)) {
                b.add_angle(Angle { i, j, k, ty: x.ty });
            }
        }
        for x in &self.dihedrals {
            if let (Some(i), Some(j), Some(k), Some(l)) = (map(x.i), map(x.j), map(x.k), map(x.l)) {
                b.add_dihedral(Dihedral { i, j, k, l, ..*x });
            }
        }
        for x in &self.cmaps {
            let mapped: Option<Vec<usize>> = x.atoms.iter().map(|&a| map(a)).collect();
            if let Some(m) = mapped {
                b.add_cmap(CmapTerm {
                    atoms: [m[0], m[1], m[2], m[3], m[4]],
                    grid: x.grid,
                });
            }
        }
        b.into_topology()
    }

    /// Write this topology to an AMBER7-format prmtop file.
    pub fn write_prmtop<P: AsRef<std::path::Path>>(&self, path: P) -> Result<(), String> {
        crate::amber::prmtop_writer::write_prmtop(self, path.as_ref())
    }

    /// Atom `i` as a builder [`Atom`].
    pub fn atom(&self, i: usize) -> Atom {
        Atom {
            name: self.atom_names[i].clone(),
            amber_type: self.amber_types[i].clone(),
            lj_type: self.lj_types[i],
            charge: self.charges[i],
            atomic_number: self.atomic_numbers[i],
            mass: self.masses[i],
            radius: self.radii[i],
            screen: self.screen[i],
        }
    }
}
