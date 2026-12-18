//! The Parameter set: merged AMBER force-field parameters with tleap's
//! precedence rules applied.
//!
//! Parameters are keyed by an orientation-normalised tuple of atom types.
//! Loading a later file ([`ParameterSet::overlay`]) replaces the whole entry
//! for an exact key, including every Fourier term of a dihedral. Wildcard
//! (`X`) entries are distinct keys; at lookup time the most specific matching
//! entry wins.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

/// Compact atom-type key: stores types up to 7 bytes inline on the stack
/// (covering all standard AMBER/GAFF2 atom types with zero heap allocation)
/// and falls back to a boxed string slice for longer custom types.
#[derive(Debug, Clone)]
enum TypeKey {
    Inline { len: u8, buf: [u8; 7] },
    Heap(Box<str>),
}

impl TypeKey {
    #[inline]
    fn from_str(s: &str) -> Self {
        let bytes = s.as_bytes();
        if bytes.len() <= 7 {
            let mut buf = [0u8; 7];
            buf[..bytes.len()].copy_from_slice(bytes);
            Self::Inline {
                len: bytes.len() as u8,
                buf,
            }
        } else {
            Self::Heap(s.into())
        }
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Inline { len, buf } => &buf[..*len as usize],
            Self::Heap(s) => s.as_bytes(),
        }
    }
}

impl PartialEq for TypeKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for TypeKey {}

impl Hash for TypeKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_bytes().hash(state);
    }
}

/// A single atom type definition.
#[derive(Debug, Clone)]
pub struct AtomType {
    /// AMBER atom type name (e.g., "CT", "CA", "N")
    pub name: String,
    /// Element symbol (e.g., "C", "N", "O")
    pub element: String,
    /// Atomic mass in atomic mass units (amu)
    pub mass: f64,
    /// Atomic polarizability in Angstroms^3 (often 0.0)
    pub polarizability: f64,
    /// Hybridization state (e.g., "sp2", "sp3")
    pub hybridization: String,
}

/// Bond stretching parameters: E = k * (r - r_eq)^2
#[derive(Debug, Clone)]
pub struct BondParam {
    /// First atom type
    pub type1: String,
    /// Second atom type
    pub type2: String,
    /// Force constant in kcal/(mol*A^2)
    pub force_constant: f64,
    /// Equilibrium bond length in Angstroms
    pub eq_length: f64,
}

/// Angle bending parameters: E = k * (theta - theta_eq)^2
#[derive(Debug, Clone)]
pub struct AngleParam {
    /// First atom type
    pub type1: String,
    /// Central atom type
    pub type2: String,
    /// Third atom type
    pub type3: String,
    /// Force constant in kcal/(mol*rad^2)
    pub force_constant: f64,
    /// Equilibrium angle in degrees (converted to radians when needed)
    pub eq_angle: f64,
}

/// A single term in a Fourier dihedral expansion.
///
/// Dihedrals may have multiple terms per type combination, each with a
/// different periodicity and phase.
#[derive(Debug, Clone)]
pub struct DihedralTerm {
    /// Barrier height V_n/2 in kcal/mol (the divisor of 2 is already applied
    /// in the `.dat` file, i.e., this is the PK value)
    pub force_constant: f64,
    /// Periodicity n (integer stored as f64 in AMBER format)
    pub periodicity: f64,
    /// Phase angle gamma in degrees
    pub phase: f64,
    /// 1-4 electrostatic scaling factor (divide by this).
    pub scee: f64,
    /// 1-4 van der Waals scaling factor (divide by this).
    pub scnb: f64,
}

/// Dihedral (torsion) parameters.
///
/// A dihedral may have multiple Fourier terms stored in [`DihedralTerm`].
/// Atom types may be `"X"` to indicate a wildcard match.
#[derive(Debug, Clone)]
pub struct DihedralParam {
    /// First atom type (can be `"X"` for wildcard)
    pub type1: String,
    /// Second atom type (central bond atom)
    pub type2: String,
    /// Third atom type (central bond atom)
    pub type3: String,
    /// Fourth atom type (can be `"X"` for wildcard)
    pub type4: String,
    /// IDIVF: number of paths through the dihedral (force constant is divided by this)
    pub divider: f64,
    /// Fourier terms for this dihedral
    pub terms: Vec<DihedralTerm>,
}

/// Improper dihedral parameters.
///
/// In AMBER convention, `type3` is always the central (sp2) atom.
/// `type1` and `type4` are frequently `"X"` wildcards.
#[derive(Debug, Clone)]
pub struct ImproperParam {
    /// First atom type (can be `"X"` for wildcard)
    pub type1: String,
    /// Second atom type
    pub type2: String,
    /// Central (sp2) atom type -- always position 3 in AMBER convention
    pub type3: String,
    /// Fourth atom type (can be `"X"` for wildcard)
    pub type4: String,
    /// Force constant in kcal/mol
    pub force_constant: f64,
    /// Periodicity
    pub periodicity: f64,
    /// Phase angle in degrees
    pub phase: f64,
    /// 1-4 electrostatic scaling factor (divide by this).
    pub scee: f64,
    /// 1-4 van der Waals scaling factor (divide by this).
    pub scnb: f64,
}

/// Lennard-Jones (van der Waals) parameters for a single atom type.
///
/// Uses Lorentz-Berthelot combining rules:
///   sigma_ij = (sigma_i + sigma_j) / 2,
///   epsilon_ij = sqrt(eps_i * eps_j)
#[derive(Debug, Clone)]
pub struct LjParam {
    /// Atom type name
    pub atom_type: String,
    /// R* (half the minimum-energy distance) in Angstroms (Rmin/2 in AMBER notation)
    pub radius: f64,
    /// Well depth epsilon in kcal/mol
    pub well_depth: f64,
}

/// An off-diagonal Lennard-Jones pair override (`LJEDIT` in a Frcmod).
///
/// Overrides the standard Lorentz-Berthelot combining rule for the specific
/// pair `(type1, type2)` with combined minimum-energy distance `rmin` (Å)
/// and well depth `well_depth` (kcal/mol).
#[derive(Debug, Clone, PartialEq)]
pub struct LjPairOverride {
    /// First atom type
    pub type1: String,
    /// Second atom type
    pub type2: String,
    /// Combined minimum-energy distance Rmin = R1 + R2 in Angstroms
    pub rmin: f64,
    /// Combined well depth epsilon = sqrt(eps1 * eps2) in kcal/mol
    pub well_depth: f64,
}

/// Equivalencing of atom types for non-bonded parameters.
///
/// In parm `.dat` files, certain atom types are mapped to share the same
/// van der Waals parameters. The first entry in [`Self::types`] is the "master"
/// type whose LJ parameters are used.
#[derive(Debug, Clone)]
pub struct NbEquiv {
    /// List of atom types sharing the same vdW parameters.
    /// The first entry is the "master" type.
    pub types: Vec<String>,
}

/// A CMAP correction grid: energy (kcal/mol) on a periodic φ/ψ grid.
///
/// `values` has `resolution²` entries in the order they appear in the
/// parameter file (the same order a prmtop stores them).
#[derive(Debug, Clone, PartialEq)]
pub struct CmapGrid {
    /// Title from the parameter file (e.g. "Ala CMAP").
    pub title: String,
    /// Grid points per dimension (24 for ff19SB, i.e. 15° spacing).
    pub resolution: usize,
    /// Grid energies in kcal/mol.
    pub values: Vec<f64>,
}

/// Merged force-field parameters with AMBER/tleap precedence applied.
///
/// See the module docs for the precedence rules. Construct one by parsing a
/// parm `.dat` or frcmod file, then [`overlay`](Self::overlay) later files on
/// top.
#[derive(Debug, Clone)]
pub struct ParameterSet {
    atom_types: HashMap<String, AtomType>,
    bonds: HashMap<[TypeKey; 2], BondParam>,
    angles: HashMap<[TypeKey; 3], AngleParam>,
    dihedrals: HashMap<[TypeKey; 4], DihedralParam>,
    impropers: HashMap<ImproperKey, ImproperParam>,
    lj: HashMap<String, LjParam>,
    lj_pair_overrides: HashMap<[TypeKey; 2], LjPairOverride>,
    nb_equivalences: Vec<NbEquiv>,
    /// CMAP grids in definition order.
    cmap_grids: Vec<CmapGrid>,
    /// Residue name -> index into `cmap_grids`.
    cmap_residues: HashMap<String, usize>,
    /// 1-4 electrostatic scaling factor (divide by this).
    pub scee: f64,
    /// 1-4 van der Waals scaling factor (divide by this).
    pub scnb: f64,
}

/// Improper key: the three outer types sorted, then the central type.
type ImproperKey = ([TypeKey; 3], TypeKey);

const WILDCARD: &str = "X";

/// Bitmasks over the 3 outer improper slots ordered by increasing wildcard count
/// (0, 1, 2, then 3 wildcards), matching stable sort of `0u8..8` by popcount.
const IMPROPER_MASKS: [u8; 8] = [0b000, 0b001, 0b010, 0b100, 0b011, 0b101, 0b110, 0b111];

impl Default for ParameterSet {
    fn default() -> Self {
        Self::new()
    }
}

impl ParameterSet {
    /// An empty parameter set with AMBER default 1-4 scaling (1.2, 2.0).
    pub fn new() -> Self {
        Self {
            atom_types: HashMap::new(),
            bonds: HashMap::new(),
            angles: HashMap::new(),
            dihedrals: HashMap::new(),
            impropers: HashMap::new(),
            lj: HashMap::new(),
            lj_pair_overrides: HashMap::new(),
            nb_equivalences: Vec::new(),
            cmap_grids: Vec::new(),
            cmap_residues: HashMap::new(),
            scee: 1.2,
            scnb: 2.0,
        }
    }

    /// Apply a later-loaded parameter set on top of this one.
    ///
    /// Every entry in `later` replaces the entry with the same exact key here
    /// (for dihedrals, the whole multi-term set). Wildcard keys are separate
    /// keys, so a specific entry never deletes a wildcard one or vice versa.
    pub fn overlay(&mut self, later: &ParameterSet) {
        if self.atom_types.is_empty()
            && self.bonds.is_empty()
            && self.angles.is_empty()
            && self.dihedrals.is_empty()
            && self.impropers.is_empty()
            && self.lj.is_empty()
            && self.lj_pair_overrides.is_empty()
            && self.nb_equivalences.is_empty()
            && self.cmap_grids.is_empty()
        {
            let (scee, scnb) = (self.scee, self.scnb);
            *self = later.clone();
            self.scee = scee;
            self.scnb = scnb;
            return;
        }
        self.atom_types.reserve(later.atom_types.len());
        for (k, v) in &later.atom_types {
            self.atom_types.insert(k.clone(), v.clone());
        }
        self.bonds.reserve(later.bonds.len());
        for (k, v) in &later.bonds {
            self.bonds.insert(k.clone(), v.clone());
        }
        self.angles.reserve(later.angles.len());
        for (k, v) in &later.angles {
            self.angles.insert(k.clone(), v.clone());
        }
        self.dihedrals.reserve(later.dihedrals.len());
        for (k, v) in &later.dihedrals {
            self.dihedrals.insert(k.clone(), v.clone());
        }
        self.impropers.reserve(later.impropers.len());
        for (k, v) in &later.impropers {
            self.impropers.insert(k.clone(), v.clone());
        }
        self.lj.reserve(later.lj.len());
        for (k, v) in &later.lj {
            self.lj.insert(k.clone(), v.clone());
        }
        self.lj_pair_overrides
            .reserve(later.lj_pair_overrides.len());
        for (k, v) in &later.lj_pair_overrides {
            self.lj_pair_overrides.insert(k.clone(), v.clone());
        }
        self.nb_equivalences
            .extend(later.nb_equivalences.iter().cloned());
        let offset = self.cmap_grids.len();
        self.cmap_grids.extend(later.cmap_grids.iter().cloned());
        for (res, &i) in &later.cmap_residues {
            self.cmap_residues.insert(res.clone(), offset + i);
        }
    }

    // ----- construction (parsers & empirical parameter fallback) ------------

    /// Insert or replace an atom type definition.
    pub fn insert_atom_type(&mut self, at: AtomType) {
        self.atom_types.insert(at.name.clone(), at);
    }

    /// Insert or replace a bond parameter entry.
    pub fn insert_bond(&mut self, p: BondParam) {
        self.bonds.insert(bond_key(&p.type1, &p.type2), p);
    }

    /// Insert or replace an angle parameter entry.
    pub fn insert_angle(&mut self, p: AngleParam) {
        self.angles
            .insert(angle_key(&p.type1, &p.type2, &p.type3), p);
    }

    /// Insert a dihedral entry, replacing any existing entry with the same key.
    pub fn insert_dihedral(&mut self, p: DihedralParam) {
        self.dihedrals
            .insert(dihedral_key(&p.type1, &p.type2, &p.type3, &p.type4), p);
    }

    /// Insert or replace an improper dihedral parameter entry.
    pub fn insert_improper(&mut self, p: ImproperParam) {
        self.impropers
            .insert(improper_key(&p.type1, &p.type2, &p.type3, &p.type4), p);
    }

    /// Insert or replace a Lennard-Jones parameter entry.
    pub fn insert_lj(&mut self, p: LjParam) {
        self.lj.insert(p.atom_type.clone(), p);
    }

    pub(crate) fn insert_lj_pair_override(&mut self, p: LjPairOverride) {
        self.lj_pair_overrides
            .insert(bond_key(&p.type1, &p.type2), p);
    }

    /// Iterate over all bond parameter entries.
    pub fn all_bonds(&self) -> impl Iterator<Item = &BondParam> {
        self.bonds.values()
    }

    /// Iterate over all angle parameter entries.
    pub fn all_angles(&self) -> impl Iterator<Item = &AngleParam> {
        self.angles.values()
    }

    /// Iterate over all proper dihedral parameter entries.
    pub fn all_dihedrals(&self) -> impl Iterator<Item = &DihedralParam> {
        self.dihedrals.values()
    }

    /// Iterate over all improper dihedral parameter entries.
    pub fn all_impropers(&self) -> impl Iterator<Item = &ImproperParam> {
        self.impropers.values()
    }

    pub(crate) fn push_nb_equivalence(&mut self, eq: NbEquiv) {
        self.nb_equivalences.push(eq);
    }

    /// Add a CMAP grid applying to `residues`, replacing any earlier grid
    /// for those residue names.
    pub(crate) fn push_cmap(&mut self, grid: CmapGrid, residues: &[String]) {
        let i = self.cmap_grids.len();
        self.cmap_grids.push(grid);
        for r in residues {
            self.cmap_residues.insert(r.clone(), i);
        }
    }

    // ----- queries ----------------------------------------------------------

    /// Atom type definition (mass, element, ...).
    pub fn atom_type(&self, name: &str) -> Option<&AtomType> {
        self.atom_types.get(name)
    }

    /// Bond parameters for two atom types (order-independent).
    pub fn bond(&self, t1: &str, t2: &str) -> Option<&BondParam> {
        self.bonds.get(&bond_key(t1, t2))
    }

    /// Angle parameters; `t2` is the central type.
    pub fn angle(&self, t1: &str, t2: &str, t3: &str) -> Option<&AngleParam> {
        self.angles.get(&angle_key(t1, t2, t3))
    }

    /// The effective dihedral entry for a proper torsion `t1-t2-t3-t4`.
    ///
    /// The most specific entry wins: an exact match, then a wildcard at one
    /// end, then wildcards at both ends. The returned entry carries all of
    /// its Fourier terms; entries are never combined.
    pub fn dihedral(&self, t1: &str, t2: &str, t3: &str, t4: &str) -> Option<&DihedralParam> {
        let x = WILDCARD;
        [
            [t1, t2, t3, t4],
            [x, t2, t3, t4],
            [t1, t2, t3, x],
            [x, t2, t3, x],
        ]
        .iter()
        .find_map(|[a, b, c, d]| self.dihedrals.get(&dihedral_key(a, b, c, d)))
    }

    /// The effective improper entry for outer types `t1`, `t2`, `t4` around
    /// central type `t3`.
    ///
    /// Outer types match in any order. The entry with the fewest wildcards
    /// wins.
    pub fn improper(&self, t1: &str, t2: &str, t3: &str, t4: &str) -> Option<&ImproperParam> {
        let outer = [t1, t2, t4];
        IMPROPER_MASKS.iter().find_map(|&mask| {
            let a = if mask & 1 != 0 { WILDCARD } else { outer[0] };
            let b = if mask & 2 != 0 { WILDCARD } else { outer[1] };
            let d = if mask & 4 != 0 { WILDCARD } else { outer[2] };
            self.impropers.get(&improper_key(a, b, t3, d))
        })
    }

    /// The CMAP grid for a residue name, with its definition rank.
    ///
    /// The rank orders grids as they were defined across loaded files;
    /// tleap writes the grids a system uses in this order.
    pub fn cmap(&self, residue: &str) -> Option<(usize, &CmapGrid)> {
        let &i = self.cmap_residues.get(residue)?;
        Some((i, &self.cmap_grids[i]))
    }

    /// Lennard-Jones parameters for an atom type, following non-bonded
    /// equivalences (the first type of an equivalence group is the master).
    pub fn lj(&self, atom_type: &str) -> Option<&LjParam> {
        if let Some(lj) = self.lj.get(atom_type) {
            return Some(lj);
        }
        self.nb_equivalences
            .iter()
            .filter(|eq| eq.types.iter().any(|t| t == atom_type))
            .find_map(|eq| self.lj.get(&eq.types[0]))
    }

    /// Off-diagonal Lennard-Jones pair override (`LJEDIT`) for `(t1, t2)`, if any.
    pub fn lj_pair_override(&self, t1: &str, t2: &str) -> Option<&LjPairOverride> {
        self.lj_pair_overrides.get(&bond_key(t1, t2))
    }
}

fn bond_key(t1: &str, t2: &str) -> [TypeKey; 2] {
    let (a, b) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
    [TypeKey::from_str(a), TypeKey::from_str(b)]
}

/// The central type stays in the middle; the ends are sorted.
fn angle_key(t1: &str, t2: &str, t3: &str) -> [TypeKey; 3] {
    let (a, c) = if t1 <= t3 { (t1, t3) } else { (t3, t1) };
    [
        TypeKey::from_str(a),
        TypeKey::from_str(t2),
        TypeKey::from_str(c),
    ]
}

/// A torsion and its reverse are the same key.
fn dihedral_key(t1: &str, t2: &str, t3: &str, t4: &str) -> [TypeKey; 4] {
    let fwd = [t1, t2, t3, t4];
    let rev = [t4, t3, t2, t1];
    let k = if fwd <= rev { fwd } else { rev };
    k.map(TypeKey::from_str)
}

fn improper_key(t1: &str, t2: &str, t3: &str, t4: &str) -> ImproperKey {
    let mut outer = [t1, t2, t4];
    outer.sort_unstable();
    (outer.map(TypeKey::from_str), TypeKey::from_str(t3))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dih(t: [&str; 4], terms: &[(f64, f64)]) -> DihedralParam {
        DihedralParam {
            type1: t[0].into(),
            type2: t[1].into(),
            type3: t[2].into(),
            type4: t[3].into(),
            divider: 1.0,
            terms: terms
                .iter()
                .map(|&(k, n)| DihedralTerm {
                    force_constant: k,
                    periodicity: n,
                    phase: 0.0,
                    scee: 1.2,
                    scnb: 2.0,
                })
                .collect(),
        }
    }

    fn imp(t: [&str; 4], k: f64) -> ImproperParam {
        ImproperParam {
            type1: t[0].into(),
            type2: t[1].into(),
            type3: t[2].into(),
            type4: t[3].into(),
            force_constant: k,
            periodicity: 2.0,
            phase: 180.0,
            scee: 1.2,
            scnb: 2.0,
        }
    }

    fn ks(p: &DihedralParam) -> Vec<f64> {
        p.terms.iter().map(|t| t.force_constant).collect()
    }

    #[test]
    fn overlay_replaces_all_terms_of_a_dihedral() {
        let mut base = ParameterSet::new();
        base.insert_dihedral(dih(["C", "N", "CX", "CT"], &[(0.2, 1.0), (0.4, 3.0)]));
        let mut frcmod = ParameterSet::new();
        frcmod.insert_dihedral(dih(["CT", "CX", "N", "C"], &[(0.0, 4.0)]));
        base.overlay(&frcmod);
        // Reverse orientation in the frcmod still replaces the base entry.
        assert_eq!(ks(base.dihedral("C", "N", "CX", "CT").unwrap()), vec![0.0]);
    }

    #[test]
    fn specific_dihedral_beats_wildcard_and_wildcard_survives_overlay() {
        let mut base = ParameterSet::new();
        base.insert_dihedral(dih(["X", "C", "N", "X"], &[(2.5, 2.0)]));
        let mut frcmod = ParameterSet::new();
        frcmod.insert_dihedral(dih(["H", "N", "C", "O"], &[(2.0, 1.0), (2.5, 2.0)]));
        base.overlay(&frcmod);
        assert_eq!(
            ks(base.dihedral("O", "C", "N", "H").unwrap()),
            vec![2.0, 2.5]
        );
        assert_eq!(ks(base.dihedral("CT", "C", "N", "CT").unwrap()), vec![2.5]);
        assert!(base.dihedral("CT", "CT", "CT", "CT").is_none());
    }

    #[test]
    fn dihedral_single_end_wildcard() {
        let mut ps = ParameterSet::new();
        ps.insert_dihedral(dih(["X", "C", "N", "X"], &[(1.0, 2.0)]));
        ps.insert_dihedral(dih(["X", "C", "N", "H"], &[(3.0, 2.0)]));
        assert_eq!(ks(ps.dihedral("H", "N", "C", "O").unwrap()), vec![3.0]);
    }

    #[test]
    fn most_specific_improper_wins_regardless_of_load_order() {
        let mut base = ParameterSet::new();
        base.insert_improper(imp(["C", "CX", "N", "H"], 1.1));
        let mut later = ParameterSet::new();
        later.insert_improper(imp(["X", "X", "N", "H"], 1.0));
        base.overlay(&later);
        // Outer types in any order.
        assert_eq!(
            base.improper("H", "C", "N", "CX").unwrap().force_constant,
            1.1
        );
        assert_eq!(
            base.improper("CT", "H", "N", "CT").unwrap().force_constant,
            1.0
        );
        assert!(base.improper("CT", "H", "C", "CT").is_none());
    }

    #[test]
    fn overlay_replaces_improper_with_same_key() {
        let mut base = ParameterSet::new();
        base.insert_improper(imp(["X", "X", "N", "H"], 1.0));
        let mut later = ParameterSet::new();
        later.insert_improper(imp(["X", "H", "N", "X"], 1.5));
        base.overlay(&later);
        assert_eq!(
            base.improper("CT", "H", "N", "C").unwrap().force_constant,
            1.5
        );
    }

    #[test]
    fn bonds_angles_and_lj_equivalence() {
        let mut ps = ParameterSet::new();
        ps.insert_bond(BondParam {
            type1: "N".into(),
            type2: "CT".into(),
            force_constant: 337.0,
            eq_length: 1.449,
        });
        ps.insert_angle(AngleParam {
            type1: "N".into(),
            type2: "CT".into(),
            type3: "C".into(),
            force_constant: 63.0,
            eq_angle: 110.1,
        });
        ps.insert_lj(LjParam {
            atom_type: "N".into(),
            radius: 1.824,
            well_depth: 0.17,
        });
        ps.push_nb_equivalence(NbEquiv {
            types: vec!["N".into(), "NA".into()],
        });
        assert!(ps.bond("CT", "N").is_some());
        assert!(ps.angle("C", "CT", "N").is_some());
        assert!(ps.angle("CT", "N", "C").is_none());
        assert_eq!(ps.lj("NA").unwrap().radius, 1.824);
        assert!(ps.lj("ZZ").is_none());
    }

    #[test]
    fn later_cmap_replaces_grid_for_residue_and_keeps_order() {
        let grid = |t: &str| CmapGrid {
            title: t.into(),
            resolution: 1,
            values: vec![0.0],
        };
        let mut base = ParameterSet::new();
        base.push_cmap(grid("Gly"), &["GLY".into()]);
        base.push_cmap(grid("Ala"), &["ALA".into(), "SER".into()]);
        let mut later = ParameterSet::new();
        later.push_cmap(grid("Ser2"), &["SER".into()]);
        base.overlay(&later);

        let (gly, g) = base.cmap("GLY").unwrap();
        let (ala, a) = base.cmap("ALA").unwrap();
        let (ser, s) = base.cmap("SER").unwrap();
        assert_eq!(
            (g.title.as_str(), a.title.as_str(), s.title.as_str()),
            ("Gly", "Ala", "Ser2")
        );
        assert!(gly < ala && ala < ser);
        assert!(base.cmap("PRO").is_none());
    }

    #[test]
    fn long_custom_atom_types_round_trip_through_queries() {
        let mut ps = ParameterSet::new();
        ps.insert_bond(BondParam {
            type1: "LONG_TYPE_A".into(),
            type2: "LONG_TYPE_B".into(),
            force_constant: 250.0,
            eq_length: 1.5,
        });
        assert_eq!(
            ps.bond("LONG_TYPE_B", "LONG_TYPE_A")
                .unwrap()
                .force_constant,
            250.0
        );
    }
}
