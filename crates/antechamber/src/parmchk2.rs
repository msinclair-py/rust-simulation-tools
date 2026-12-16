//! Empirical parameter fallback (`parmchk2`-equivalent) for missing GAFF2
//! bonded force-field parameters.
//!
//! Given a GAFF2-typed [`AcMolecule`] and a base [`ParameterSet`] (defaulting to
//! the embedded `gaff2.dat`), identifies missing bonds, angles, proper dihedrals,
//! and planar impropers, estimates them using embedded `PARMCHK2` atom-type
//! equivalence/substitution tables and empirical rules, and returns:
//! - an in-memory [`ParameterSet`] overlay (ready for `ParameterSet::overlay`),
//! - per-term penalty scores and `ATTN` indicators, and
//! - AMBER `.frcmod` file serialization.
//!
//! By default (`allow_attn = false`), fails fast if any missing bond, angle, or
//! proper dihedral has no valid empirical analogue (`ATTN, need revision`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::OnceLock;

use rst_core::forcefield::data::GAFF2_DAT;
use rst_core::forcefield::parameters::{
    AngleParam, BondParam, DihedralParam, DihedralTerm, ImproperParam, ParameterSet,
};
use rst_core::forcefield::parm_dat::parse_parm_dat;

use crate::molecule::AcMolecule;

/// Cached parsed `gaff2.dat` base parameter set.
fn default_gaff2_params() -> &'static ParameterSet {
    static GAFF2: OnceLock<ParameterSet> = OnceLock::new();
    GAFF2.get_or_init(|| parse_parm_dat(GAFF2_DAT).expect("embedded gaff2.dat must parse cleanly"))
}

/// Configuration for Empirical parameter fallback (`parmchk2`).
#[derive(Debug, Clone, Default)]
pub struct Parmchk2Config {
    /// Whether to allow unresolved terms (`ATTN, need revision`) instead of
    /// failing fast (default: `false`).
    pub allow_attn: bool,
}

/// Kind of bonded force-field term estimated by Empirical parameter fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ParmchkTermKind {
    Bond,
    Angle,
    Dihedral,
    Improper,
}

impl std::fmt::Display for ParmchkTermKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bond => f.write_str("BOND"),
            Self::Angle => f.write_str("ANGLE"),
            Self::Dihedral => f.write_str("DIHE"),
            Self::Improper => f.write_str("IMPROPER"),
        }
    }
}

/// Provenance and penalty score for a single estimated parameter term.
#[derive(Debug, Clone)]
pub struct EstimatedTerm {
    /// Term category (`Bond`, `Angle`, `Dihedral`, or `Improper`).
    pub kind: ParmchkTermKind,
    /// Atom types of the missing term (2 for bond, 3 for angle, 4 for dihedral/improper).
    pub atom_types: Vec<String>,
    /// Similarity penalty score (0.0 for exact/empirical rules; higher means more distant analogue).
    pub penalty: f64,
    /// Human-readable source note (e.g. `"same as ca-cc"`, `"empirical"`, or `"ATTN, need revision"`).
    pub source: String,
    /// Whether no valid empirical analogue was found (`ATTN, need revision`).
    pub attn: bool,
}

impl EstimatedTerm {
    fn attn(kind: ParmchkTermKind, atom_types: Vec<String>) -> Self {
        Self {
            kind,
            atom_types,
            penalty: 0.0,
            source: "ATTN, need revision".to_string(),
            attn: true,
        }
    }
}

/// Result of Empirical parameter fallback (`parmchk2`).
#[derive(Debug, Clone)]
pub struct Parmchk2Result {
    /// In-memory `Frcmod` / `ParameterSet` overlay containing only the estimated terms.
    pub params: ParameterSet,
    /// Per-term provenance, penalty scores, and `ATTN` indicators.
    pub terms: Vec<EstimatedTerm>,
    /// Whether any estimated term is flagged `ATTN, need revision`.
    pub has_attn: bool,
    /// Maximum penalty score across all estimated terms (0.0 if none).
    pub max_penalty: f64,
    // Ordered records for deterministic `.frcmod` formatting
    bonds: Vec<(BondParam, EstimatedTerm)>,
    angles: Vec<(AngleParam, EstimatedTerm)>,
    dihedrals: Vec<(DihedralParam, EstimatedTerm)>,
    impropers: Vec<(ImproperParam, EstimatedTerm)>,
}

impl Parmchk2Result {
    /// Serialize the estimated parameters to an AMBER `.frcmod` string.
    pub fn to_frcmod_string(&self) -> String {
        let mut out = String::new();
        out.push_str("Remark line goes here\n");
        out.push_str("MASS\n\n");

        out.push_str("BOND\n");
        for (bp, term) in &self.bonds {
            let comment = format_comment(term);
            let _ = writeln!(
                out,
                "{:<2}-{:<2}  {:6.2}  {:6.3}       {comment}",
                bp.type1, bp.type2, bp.force_constant, bp.eq_length
            );
        }
        out.push('\n');

        out.push_str("ANGLE\n");
        for (ap, term) in &self.angles {
            let comment = format_comment(term);
            let _ = writeln!(
                out,
                "{:<2}-{:<2}-{:<2}  {:7.3}  {:7.3}   {comment}",
                ap.type1, ap.type2, ap.type3, ap.force_constant, ap.eq_angle
            );
        }
        out.push('\n');

        out.push_str("DIHE\n");
        for (dp, term) in &self.dihedrals {
            let comment = format_comment(term);
            let n_terms = dp.terms.len();
            for (idx, t) in dp.terms.iter().enumerate() {
                let pn = if idx + 1 < n_terms {
                    -t.periodicity.abs()
                } else {
                    t.periodicity.abs()
                };
                let note = if idx == 0 { comment.as_str() } else { "" };
                let _ = writeln!(
                    out,
                    "{:<2}-{:<2}-{:<2}-{:<2} {:3}  {:7.3}  {:7.3}  {:7.3}   {note}",
                    dp.type1,
                    dp.type2,
                    dp.type3,
                    dp.type4,
                    dp.divider.round() as i32,
                    t.force_constant,
                    t.phase,
                    pn
                );
            }
        }
        out.push('\n');

        out.push_str("IMPROPER\n");
        for (ip, term) in &self.impropers {
            let comment = format_comment(term);
            let _ = writeln!(
                out,
                "{:<2}-{:<2}-{:<2}-{:<2}      {:6.2}  {:6.2}  {:6.2}   {comment}",
                ip.type1, ip.type2, ip.type3, ip.type4, ip.force_constant, ip.phase, ip.periodicity
            );
        }
        out.push('\n');

        out.push_str("NONBON\n\n");
        out
    }

    /// Write the estimated parameters to an AMBER `.frcmod` file.
    pub fn write_frcmod(&self, path: &Path) -> Result<(), String> {
        std::fs::write(path, self.to_frcmod_string())
            .map_err(|e| format!("Failed to write frcmod '{}': {e}", path.display()))
    }
}

fn format_comment(term: &EstimatedTerm) -> String {
    if term.attn {
        "ATTN, need revision".to_string()
    } else {
        format!("{}, penalty score={:5.1}", term.source, term.penalty)
    }
}

/// Run Empirical parameter fallback (`parmchk2`) against the embedded `gaff2.dat`.
pub fn generate_frcmod(
    mol: &AcMolecule,
    config: &Parmchk2Config,
) -> Result<Parmchk2Result, String> {
    generate_frcmod_with_base(mol, default_gaff2_params(), config)
}

/// Run Empirical parameter fallback (`parmchk2`) against a caller-supplied base
/// [`ParameterSet`] (e.g., `gaff2.dat` plus user-loaded frcmods).
pub fn generate_frcmod_with_base(
    mol: &AcMolecule,
    base: &ParameterSet,
    config: &Parmchk2Config,
) -> Result<Parmchk2Result, String> {
    let n = mol.atoms.len();
    // Reuse pre-built `mol.atoms[*].neighbors` when populated; only build a
    // fallback adjacency list for manually constructed molecules without neighbors.
    let fallback_adj: Option<Vec<Vec<usize>>> =
        if !mol.bonds.is_empty() && mol.atoms.iter().all(|a| a.neighbors.is_empty()) {
            let mut adj = vec![Vec::new(); n];
            for b in &mol.bonds {
                adj[b.atom1].push(b.atom2);
                adj[b.atom2].push(b.atom1);
            }
            for nbrs in &mut adj {
                nbrs.sort_unstable();
                nbrs.dedup();
            }
            Some(adj)
        } else {
            None
        };
    let neighbors_of = |i: usize| -> &[usize] {
        match &fallback_adj {
            Some(adj) => &adj[i],
            None => &mol.atoms[i].neighbors,
        }
    };

    let mut overlay = ParameterSet::new();
    let mut terms = Vec::new();
    let mut bonds_out = Vec::new();
    let mut angles_out = Vec::new();
    let mut dihedrals_out = Vec::new();
    let mut impropers_out = Vec::new();

    // 1. Missing bonds
    let mut seen_bonds: BTreeSet<(&str, &str)> = BTreeSet::new();
    for b in &mol.bonds {
        let t1 = mol.atoms[b.atom1].gaff2_type.as_str();
        let t2 = mol.atoms[b.atom2].gaff2_type.as_str();
        let key = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        if !seen_bonds.insert(key) {
            continue;
        }
        if base.bond(key.0, key.1).is_some() {
            continue;
        }
        let (bp, term) = estimate_bond(key.0, key.1, base);
        overlay.insert_bond(bp.clone());
        terms.push(term.clone());
        bonds_out.push((bp, term));
    }

    // 2. Missing angles
    let mut seen_angles: BTreeSet<(&str, &str, &str)> = BTreeSet::new();
    for j in 0..n {
        let t2 = mol.atoms[j].gaff2_type.as_str();
        let nbrs = neighbors_of(j);
        for a in 0..nbrs.len() {
            for b in (a + 1)..nbrs.len() {
                let t1 = mol.atoms[nbrs[a]].gaff2_type.as_str();
                let t3 = mol.atoms[nbrs[b]].gaff2_type.as_str();
                let key = if t1 <= t3 { (t1, t2, t3) } else { (t3, t2, t1) };
                if !seen_angles.insert(key) {
                    continue;
                }
                if base.angle(key.0, key.1, key.2).is_some() {
                    continue;
                }
                let (ap, term) = estimate_angle(key.0, key.1, key.2, base);
                overlay.insert_angle(ap.clone());
                terms.push(term.clone());
                angles_out.push((ap, term));
            }
        }
    }

    // 3. Missing proper dihedrals
    let mut seen_dihedrals: BTreeSet<(&str, &str, &str, &str)> = BTreeSet::new();
    for b in &mol.bonds {
        let (j, k) = (b.atom1, b.atom2);
        let t2 = mol.atoms[j].gaff2_type.as_str();
        let t3 = mol.atoms[k].gaff2_type.as_str();
        for &i in neighbors_of(j) {
            if i == k {
                continue;
            }
            let t1 = mol.atoms[i].gaff2_type.as_str();
            for &l in neighbors_of(k) {
                if l == j || l == i {
                    continue;
                }
                let t4 = mol.atoms[l].gaff2_type.as_str();
                let fwd = (t1, t2, t3, t4);
                let rev = (t4, t3, t2, t1);
                let key = if fwd <= rev { fwd } else { rev };
                if !seen_dihedrals.insert(key) {
                    continue;
                }
                if base.dihedral(key.0, key.1, key.2, key.3).is_some() {
                    continue;
                }
                let (dp, term) = estimate_dihedral(key.0, key.1, key.2, key.3, base);
                overlay.insert_dihedral(dp.clone());
                terms.push(term.clone());
                dihedrals_out.push((dp, term));
            }
        }
    }

    // 4. Missing planar improper dihedrals
    let mut seen_impropers: BTreeSet<([&str; 3], &str)> = BTreeSet::new();
    for c in 0..n {
        let nbrs = neighbors_of(c);
        if nbrs.len() != 3 {
            continue;
        }
        let tc = mol.atoms[c].gaff2_type.as_str();
        if !is_planar_improper_center(tc) {
            continue;
        }
        let mut outer = [
            mol.atoms[nbrs[0]].gaff2_type.as_str(),
            mol.atoms[nbrs[1]].gaff2_type.as_str(),
            mol.atoms[nbrs[2]].gaff2_type.as_str(),
        ];
        outer.sort_unstable();
        let key = (outer, tc);
        if !seen_impropers.insert(key) {
            continue;
        }
        if base.improper(outer[0], outer[1], tc, outer[2]).is_some() {
            continue;
        }
        if let Some((ip, term)) = estimate_improper(outer[0], outer[1], tc, outer[2], base) {
            overlay.insert_improper(ip.clone());
            terms.push(term.clone());
            impropers_out.push((ip, term));
        }
    }

    let has_attn = terms.iter().any(|t| t.attn);
    let max_penalty = terms.iter().map(|t| t.penalty).fold(0.0_f64, f64::max);

    if has_attn && !config.allow_attn {
        let attn_list: Vec<String> = terms
            .iter()
            .filter(|t| t.attn)
            .map(|t| format!("{} {}", t.kind, t.atom_types.join("-")))
            .collect();
        return Err(format!(
            "Empirical parameter fallback found {} unresolved term(s) requiring revision (ATTN, need revision): {}. \
             Pass `allow_attn = true` to emit placeholder zero parameters.",
            attn_list.len(),
            attn_list.join(", ")
        ));
    }

    Ok(Parmchk2Result {
        params: overlay,
        terms,
        has_attn,
        max_penalty,
        bonds: bonds_out,
        angles: angles_out,
        dihedrals: dihedrals_out,
        impropers: impropers_out,
    })
}

/// Read a GAFF2-typed `.mol2` file and run Empirical parameter fallback (`parmchk2`).
pub fn generate_frcmod_from_file(
    path: &Path,
    config: &Parmchk2Config,
) -> Result<Parmchk2Result, String> {
    let mol = crate::read_ligand(path).map_err(|e| e.to_string())?;
    generate_frcmod(&mol, config)
}

/// Read a GAFF2-typed `.mol2` file, run Empirical parameter fallback (`parmchk2`),
/// and optionally write the resulting `.frcmod` to `output_path`.
pub fn generate_frcmod_file(
    input_path: &Path,
    output_path: Option<&Path>,
    config: &Parmchk2Config,
) -> Result<Parmchk2Result, String> {
    let res = generate_frcmod_from_file(input_path, config)?;
    if let Some(out) = output_path {
        res.write_frcmod(out)?;
    }
    Ok(res)
}

// ============================================================================
// Estimation algorithms
// ============================================================================

fn estimate_bond(t1: &str, t2: &str, base: &ParameterSet) -> (BondParam, EstimatedTerm) {
    let eq1 = atom_equivalents(t1);
    let eq2 = atom_equivalents(t2);

    let mut best: Option<(f64, &BondParam)> = None;
    for &(s1, p1) in &eq1 {
        for &(s2, p2) in &eq2 {
            if let Some(bp) = base.bond(s1, s2) {
                let score = p1 + p2;
                if best.is_none_or(|(bs, _)| score < bs) {
                    best = Some((score, bp));
                }
            }
        }
    }

    if let Some((score, bp)) = best {
        let est = BondParam {
            type1: t1.to_string(),
            type2: t2.to_string(),
            force_constant: bp.force_constant,
            eq_length: bp.eq_length,
        };
        let term = EstimatedTerm {
            kind: ParmchkTermKind::Bond,
            atom_types: vec![t1.to_string(), t2.to_string()],
            penalty: score,
            source: format!("same as {}-{}", bp.type1, bp.type2),
            attn: false,
        };
        return (est, term);
    }

    // Empirical rule: combine symmetric A-A and B-B bonds when both exist
    if let (Some(b1), Some(b2)) = (base.bond(t1, t1), base.bond(t2, t2)) {
        let est = BondParam {
            type1: t1.to_string(),
            type2: t2.to_string(),
            force_constant: (b1.force_constant * b2.force_constant).sqrt(),
            eq_length: 0.5 * (b1.eq_length + b2.eq_length),
        };
        let term = EstimatedTerm {
            kind: ParmchkTermKind::Bond,
            atom_types: vec![t1.to_string(), t2.to_string()],
            penalty: 0.0,
            source: "empirical".to_string(),
            attn: false,
        };
        return (est, term);
    }

    let est = BondParam {
        type1: t1.to_string(),
        type2: t2.to_string(),
        force_constant: 0.0,
        eq_length: 0.0,
    };
    let term = EstimatedTerm::attn(ParmchkTermKind::Bond, vec![t1.to_string(), t2.to_string()]);
    (est, term)
}

fn estimate_angle(
    t1: &str,
    t2: &str,
    t3: &str,
    base: &ParameterSet,
) -> (AngleParam, EstimatedTerm) {
    let eq1 = atom_equivalents(t1);
    let eq2 = atom_equivalents(t2);
    let eq3 = atom_equivalents(t3);

    let mut best: Option<(f64, &AngleParam)> = None;
    for &(s2, p2) in &eq2 {
        for &(s1, p1) in &eq1 {
            for &(s3, p3) in &eq3 {
                if let Some(ap) = base.angle(s1, s2, s3) {
                    // Central atom substitution carries 2x penalty weight
                    let score = p1 + 2.0 * p2 + p3;
                    if best.is_none_or(|(bs, _)| score < bs) {
                        best = Some((score, ap));
                    }
                }
            }
        }
    }

    if let Some((score, ap)) = best {
        let est = AngleParam {
            type1: t1.to_string(),
            type2: t2.to_string(),
            type3: t3.to_string(),
            force_constant: ap.force_constant,
            eq_angle: ap.eq_angle,
        };
        let term = EstimatedTerm {
            kind: ParmchkTermKind::Angle,
            atom_types: vec![t1.to_string(), t2.to_string(), t3.to_string()],
            penalty: score,
            source: format!("same as {}-{}-{}", ap.type1, ap.type2, ap.type3),
            attn: false,
        };
        return (est, term);
    }

    // Empirical rule: average of symmetric A-B-A and C-B-C angles when both exist
    if let (Some(a1), Some(a3)) = (base.angle(t1, t2, t1), base.angle(t3, t2, t3)) {
        let est = AngleParam {
            type1: t1.to_string(),
            type2: t2.to_string(),
            type3: t3.to_string(),
            force_constant: (a1.force_constant * a3.force_constant).sqrt(),
            eq_angle: 0.5 * (a1.eq_angle + a3.eq_angle),
        };
        let term = EstimatedTerm {
            kind: ParmchkTermKind::Angle,
            atom_types: vec![t1.to_string(), t2.to_string(), t3.to_string()],
            penalty: 0.0,
            source: "empirical".to_string(),
            attn: false,
        };
        return (est, term);
    }

    let est = AngleParam {
        type1: t1.to_string(),
        type2: t2.to_string(),
        type3: t3.to_string(),
        force_constant: 0.0,
        eq_angle: 0.0,
    };
    let term = EstimatedTerm::attn(
        ParmchkTermKind::Angle,
        vec![t1.to_string(), t2.to_string(), t3.to_string()],
    );
    (est, term)
}

fn estimate_dihedral(
    t1: &str,
    t2: &str,
    t3: &str,
    t4: &str,
    base: &ParameterSet,
) -> (DihedralParam, EstimatedTerm) {
    let eq1 = atom_equivalents(t1);
    let eq2 = atom_equivalents(t2);
    let eq3 = atom_equivalents(t3);
    let eq4 = atom_equivalents(t4);

    let eq1_map: BTreeMap<&str, f64> = eq1.iter().copied().collect();
    let eq2_map: BTreeMap<&str, f64> = eq2.iter().copied().collect();
    let eq3_map: BTreeMap<&str, f64> = eq3.iter().copied().collect();
    let eq4_map: BTreeMap<&str, f64> = eq4.iter().copied().collect();

    type TypeQuad<'a> = (&'a str, &'a str, &'a str, &'a str);
    let eqs = [&eq1_map, &eq2_map, &eq3_map, &eq4_map];
    let mut best: Option<(f64, TypeQuad<'_>, &DihedralParam)> = None;

    for dp in base.all_dihedrals() {
        let tie_key = (
            dp.type1.as_str(),
            dp.type2.as_str(),
            dp.type3.as_str(),
            dp.type4.as_str(),
        );
        let fwd = [tie_key.0, tie_key.1, tie_key.2, tie_key.3];
        let rev = [tie_key.3, tie_key.2, tie_key.1, tie_key.0];
        let best_orient = match (
            score_dihedral_match(&fwd, &eqs),
            score_dihedral_match(&rev, &eqs),
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        if let Some(score) = best_orient {
            let is_better = match best {
                None => true,
                Some((bs, bk, _)) => {
                    score < bs - 1.0e-12 || ((score - bs).abs() <= 1.0e-12 && tie_key < bk)
                }
            };
            if is_better {
                best = Some((score, tie_key, dp));
            }
        }
    }

    if let Some((score, _, dp)) = best {
        let est = DihedralParam {
            type1: t1.to_string(),
            type2: t2.to_string(),
            type3: t3.to_string(),
            type4: t4.to_string(),
            divider: dp.divider,
            terms: dp.terms.clone(),
        };
        let term = EstimatedTerm {
            kind: ParmchkTermKind::Dihedral,
            atom_types: vec![
                t1.to_string(),
                t2.to_string(),
                t3.to_string(),
                t4.to_string(),
            ],
            penalty: score,
            source: format!(
                "same as {}-{}-{}-{}",
                dp.type1, dp.type2, dp.type3, dp.type4
            ),
            attn: false,
        };
        (est, term)
    } else {
        let est = DihedralParam {
            type1: t1.to_string(),
            type2: t2.to_string(),
            type3: t3.to_string(),
            type4: t4.to_string(),
            divider: 1.0,
            terms: vec![DihedralTerm {
                force_constant: 0.0,
                periodicity: 2.0,
                phase: 0.0,
                scee: 1.2,
                scnb: 2.0,
            }],
        };
        let term = EstimatedTerm::attn(
            ParmchkTermKind::Dihedral,
            vec![
                t1.to_string(),
                t2.to_string(),
                t3.to_string(),
                t4.to_string(),
            ],
        );
        (est, term)
    }
}

fn score_dihedral_match(types: &[&str; 4], eqs: &[&BTreeMap<&str, f64>; 4]) -> Option<f64> {
    let p2 = *eqs[1].get(types[1])?;
    let p3 = *eqs[2].get(types[2])?;
    let p1 = if types[0] == "X" {
        0.5
    } else {
        *eqs[0].get(types[0])?
    };
    let p4 = if types[3] == "X" {
        0.5
    } else {
        *eqs[3].get(types[3])?
    };
    Some(p1 + 2.0 * p2 + 2.0 * p3 + p4)
}

fn estimate_improper(
    t1: &str,
    t2: &str,
    tc: &str,
    t4: &str,
    base: &ParameterSet,
) -> Option<(ImproperParam, EstimatedTerm)> {
    let eq1: BTreeMap<&str, f64> = atom_equivalents(t1).into_iter().collect();
    let eq2: BTreeMap<&str, f64> = atom_equivalents(t2).into_iter().collect();
    let eqc: BTreeMap<&str, f64> = atom_equivalents(tc).into_iter().collect();
    let eq4: BTreeMap<&str, f64> = atom_equivalents(t4).into_iter().collect();

    let outer_maps = [&eq1, &eq2, &eq4];
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    type TypeQuad<'a> = (&'a str, &'a str, &'a str, &'a str);
    let mut best: Option<(f64, TypeQuad<'_>, &ImproperParam)> = None;
    for ip in base.all_impropers() {
        let Some(&pc) = eqc.get(ip.type3.as_str()) else {
            continue;
        };
        let tie_key = (
            ip.type1.as_str(),
            ip.type2.as_str(),
            ip.type3.as_str(),
            ip.type4.as_str(),
        );
        let ip_outer = [tie_key.0, tie_key.1, tie_key.3];
        for p in perms {
            let mut sum = 2.0 * pc;
            let mut ok = true;
            for slot in 0..3 {
                let candidate = ip_outer[slot];
                if candidate == "X" {
                    sum += 0.5;
                } else if let Some(&pen) = outer_maps[p[slot]].get(candidate) {
                    sum += pen;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                let is_better = match best {
                    None => true,
                    Some((bs, bk, _)) => {
                        sum < bs - 1.0e-12 || ((sum - bs).abs() <= 1.0e-12 && tie_key < bk)
                    }
                };
                if is_better {
                    best = Some((sum, tie_key, ip));
                }
            }
        }
    }

    let (score, _, ip) = best?;
    let est = ImproperParam {
        type1: t1.to_string(),
        type2: t2.to_string(),
        type3: tc.to_string(),
        type4: t4.to_string(),
        force_constant: ip.force_constant,
        periodicity: ip.periodicity,
        phase: ip.phase,
        scee: ip.scee,
        scnb: ip.scnb,
    };
    let term = EstimatedTerm {
        kind: ParmchkTermKind::Improper,
        atom_types: vec![
            t1.to_string(),
            t2.to_string(),
            tc.to_string(),
            t4.to_string(),
        ],
        penalty: score,
        source: format!(
            "same as {}-{}-{}-{}",
            ip.type1, ip.type2, ip.type3, ip.type4
        ),
        attn: false,
    };
    Some((est, term))
}

/// Whether a GAFF2 atom type represents a planar 3-coordinate sp2 center
/// that expects an improper torsion in AMBER/GAFF2.
fn is_planar_improper_center(atom_type: &str) -> bool {
    matches!(
        atom_type,
        "c" | "cs"
            | "c2"
            | "ca"
            | "cc"
            | "cd"
            | "ce"
            | "cf"
            | "cp"
            | "cq"
            | "cu"
            | "cv"
            | "cz"
            | "n"
            | "na"
            | "nb"
            | "nc"
            | "nd"
            | "ne"
            | "nf"
            | "nh"
            | "no"
            | "ns"
            | "nt"
            | "nu"
            | "nv"
            | "n2"
    )
}

// ============================================================================
// Embedded PARMCHK2 GAFF2 equivalence / substitution table
// ============================================================================

/// Return `(substitute_type, penalty_score)` pairs for a GAFF2 atom type,
/// starting with `(atom_type, 0.0)`.
///
/// Unknown / dummy types (such as `"du"`) return only `[(atom_type, 0.0)]`
/// so they never silently receive bogus parameters and instead trigger `ATTN`.
fn atom_equivalents(atom_type: &str) -> Vec<(&str, f64)> {
    let mut out = vec![(atom_type, 0.0)];
    let subs: &[(&str, f64)] = match atom_type {
        // ---- Carbons ----
        "c" => &[
            ("cs", 2.0),
            ("cz", 3.0),
            ("c2", 5.0),
            ("ca", 6.0),
            ("cc", 6.0),
            ("cd", 6.0),
        ],
        "cs" => &[
            ("c", 2.0),
            ("c2", 5.0),
            ("ca", 6.0),
            ("cc", 6.0),
            ("cd", 6.0),
        ],
        "cz" => &[
            ("c", 2.0),
            ("ca", 3.0),
            ("cc", 3.0),
            ("cd", 3.0),
            ("c2", 4.0),
        ],
        "c1" => &[("cg", 1.0), ("ch", 1.0), ("c2", 6.0)],
        "cg" => &[("ch", 0.0), ("c1", 1.0), ("c2", 6.0)],
        "ch" => &[("cg", 0.0), ("c1", 1.0), ("c2", 6.0)],
        "c2" => &[
            ("ce", 1.5),
            ("cf", 1.5),
            ("cc", 2.0),
            ("cd", 2.0),
            ("ca", 3.0),
            ("cu", 3.0),
            ("cv", 3.0),
            ("c", 5.0),
            ("c3", 8.0),
        ],
        "c3" => &[
            ("c5", 1.0),
            ("c6", 1.0),
            ("cx", 2.0),
            ("cy", 2.0),
            ("c2", 8.0),
        ],
        "c5" => &[("c6", 0.5), ("c3", 1.0), ("cy", 2.0), ("cx", 2.5)],
        "c6" => &[("c5", 0.5), ("c3", 1.0), ("cy", 2.0), ("cx", 2.5)],
        "cx" => &[("cy", 1.5), ("c3", 2.0), ("c5", 2.5), ("c6", 2.5)],
        "cy" => &[("cx", 1.5), ("c3", 2.0), ("c5", 2.0), ("c6", 2.0)],
        "cu" => &[
            ("cv", 1.5),
            ("c2", 2.5),
            ("cc", 3.0),
            ("cd", 3.0),
            ("ca", 4.0),
        ],
        "cv" => &[
            ("cu", 1.5),
            ("c2", 2.5),
            ("cc", 3.0),
            ("cd", 3.0),
            ("ca", 4.0),
        ],
        "ca" => &[
            ("cp", 1.0),
            ("cq", 1.0),
            ("cc", 1.5),
            ("cd", 1.5),
            ("ce", 2.5),
            ("cf", 2.5),
            ("c2", 3.0),
            ("c", 6.0),
        ],
        "cp" => &[
            ("cq", 0.0),
            ("ca", 1.0),
            ("cc", 2.0),
            ("cd", 2.0),
            ("c2", 3.5),
        ],
        "cq" => &[
            ("cp", 0.0),
            ("ca", 1.0),
            ("cc", 2.0),
            ("cd", 2.0),
            ("c2", 3.5),
        ],
        "cc" => &[
            ("cd", 0.0),
            ("ca", 1.5),
            ("ce", 1.5),
            ("cf", 1.5),
            ("c2", 2.0),
            ("cp", 2.0),
            ("cq", 2.0),
            ("c", 5.0),
        ],
        "cd" => &[
            ("cc", 0.0),
            ("ca", 1.5),
            ("ce", 1.5),
            ("cf", 1.5),
            ("c2", 2.0),
            ("cp", 2.0),
            ("cq", 2.0),
            ("c", 5.0),
        ],
        "ce" => &[
            ("cf", 0.0),
            ("c2", 1.5),
            ("cc", 1.5),
            ("cd", 1.5),
            ("ca", 2.5),
            ("c", 5.0),
        ],
        "cf" => &[
            ("ce", 0.0),
            ("c2", 1.5),
            ("cc", 1.5),
            ("cd", 1.5),
            ("ca", 2.5),
            ("c", 5.0),
        ],

        // ---- Hydrogens ----
        "hc" => &[
            ("h1", 1.0),
            ("h2", 1.5),
            ("h3", 2.0),
            ("hx", 2.0),
            ("ha", 2.5),
            ("h4", 2.5),
            ("h5", 3.0),
        ],
        "h1" => &[
            ("hc", 1.0),
            ("h2", 1.0),
            ("h3", 1.5),
            ("hx", 1.5),
            ("ha", 2.0),
            ("h4", 2.0),
            ("h5", 2.5),
        ],
        "h2" => &[
            ("h1", 1.0),
            ("h3", 1.0),
            ("hc", 1.5),
            ("hx", 1.5),
            ("h4", 2.0),
            ("h5", 2.0),
            ("ha", 2.5),
        ],
        "h3" => &[
            ("h2", 1.0),
            ("h1", 1.5),
            ("hc", 2.0),
            ("h5", 2.0),
            ("h4", 2.5),
            ("ha", 3.0),
        ],
        "hx" => &[("h1", 1.0), ("h2", 1.5), ("hc", 2.0), ("h4", 2.5)],
        "ha" => &[
            ("h4", 1.0),
            ("h5", 1.5),
            ("h1", 2.0),
            ("hc", 2.5),
            ("h2", 2.5),
        ],
        "h4" => &[
            ("ha", 1.0),
            ("h5", 1.0),
            ("h1", 2.0),
            ("h2", 2.0),
            ("hc", 2.5),
        ],
        "h5" => &[
            ("h4", 1.0),
            ("ha", 1.5),
            ("h2", 2.0),
            ("h3", 2.0),
            ("h1", 2.5),
        ],
        "hn" => &[("ho", 4.0), ("hs", 5.0), ("hp", 5.0)],
        "ho" => &[("hw", 1.0), ("hn", 4.0), ("hs", 4.0)],
        "hw" => &[("ho", 1.0), ("hn", 4.0)],
        "hs" => &[("hp", 3.0), ("ho", 4.0), ("hn", 5.0)],
        "hp" => &[("hs", 3.0), ("hc", 4.0)],

        // ---- Halogens ----
        "f" => &[("cl", 4.0), ("br", 5.0), ("i", 6.0)],
        "cl" => &[("br", 2.0), ("i", 3.0), ("f", 4.0)],
        "br" => &[("cl", 2.0), ("i", 2.0), ("f", 5.0)],
        "i" => &[("br", 2.0), ("cl", 3.0), ("f", 6.0)],

        // ---- Nitrogens ----
        "n" => &[
            ("ns", 1.0),
            ("nt", 1.0),
            ("ni", 2.0),
            ("nj", 2.0),
            ("nh", 2.0),
            ("nu", 2.0),
            ("nv", 2.0),
            ("na", 2.5),
            ("n7", 3.0),
            ("n8", 3.0),
            ("n3", 4.0),
        ],
        "ns" => &[
            ("nt", 0.5),
            ("n", 1.0),
            ("nu", 1.5),
            ("nv", 1.5),
            ("nh", 2.0),
            ("na", 2.5),
            ("n7", 2.5),
            ("n8", 2.5),
            ("n3", 4.0),
        ],
        "nt" => &[
            ("ns", 0.5),
            ("n", 1.0),
            ("nv", 1.5),
            ("nu", 1.5),
            ("nh", 2.0),
            ("na", 2.5),
            ("n8", 2.5),
            ("n7", 2.5),
            ("n3", 4.0),
        ],
        "ni" => &[("nj", 1.0), ("n", 2.0), ("ns", 2.0), ("nh", 2.5)],
        "nj" => &[("ni", 1.0), ("n", 2.0), ("ns", 2.0), ("nh", 2.5)],
        "nh" => &[
            ("nu", 1.0),
            ("nv", 1.0),
            ("nm", 1.5),
            ("nn", 1.5),
            ("n", 2.0),
            ("ns", 2.0),
            ("nt", 2.0),
            ("na", 2.5),
            ("n7", 2.5),
            ("n8", 2.5),
            ("n3", 3.0),
        ],
        "nu" => &[
            ("nv", 0.5),
            ("nh", 1.0),
            ("ns", 1.5),
            ("nt", 1.5),
            ("n", 2.0),
            ("na", 2.5),
            ("n7", 2.0),
            ("n8", 2.0),
            ("n3", 3.0),
        ],
        "nv" => &[
            ("nu", 0.5),
            ("nh", 1.0),
            ("nt", 1.5),
            ("ns", 1.5),
            ("n", 2.0),
            ("na", 2.5),
            ("n8", 2.0),
            ("n7", 2.0),
            ("n3", 3.0),
        ],
        "nm" => &[("nn", 1.0), ("nh", 1.5), ("nu", 2.0), ("n", 2.5)],
        "nn" => &[("nm", 1.0), ("nh", 1.5), ("nu", 2.0), ("n", 2.5)],
        "na" => &[
            ("nh", 2.0),
            ("n", 2.5),
            ("ns", 2.5),
            ("nt", 2.5),
            ("nu", 2.5),
            ("nv", 2.5),
            ("nc", 4.0),
            ("nd", 4.0),
            ("nb", 5.0),
            ("n2", 5.0),
        ],
        "nb" => &[
            ("nc", 1.5),
            ("nd", 1.5),
            ("ne", 2.0),
            ("nf", 2.0),
            ("n2", 2.0),
            ("na", 5.0),
        ],
        "nc" => &[
            ("nd", 0.0),
            ("ne", 1.0),
            ("nf", 1.0),
            ("nb", 1.5),
            ("n2", 1.5),
            ("na", 4.0),
        ],
        "nd" => &[
            ("nc", 0.0),
            ("ne", 1.0),
            ("nf", 1.0),
            ("nb", 1.5),
            ("n2", 1.5),
            ("na", 4.0),
        ],
        "ne" => &[
            ("nf", 0.0),
            ("nc", 1.0),
            ("nd", 1.0),
            ("n2", 1.0),
            ("nb", 2.0),
        ],
        "nf" => &[
            ("ne", 0.0),
            ("nc", 1.0),
            ("nd", 1.0),
            ("n2", 1.0),
            ("nb", 2.0),
        ],
        "n2" => &[
            ("ne", 1.0),
            ("nf", 1.0),
            ("nc", 1.5),
            ("nd", 1.5),
            ("nb", 2.0),
            ("n", 5.0),
        ],
        "n1" => &[("n2", 4.0), ("nc", 4.0)],
        "no" => &[("n2", 3.0), ("n", 4.0), ("na", 4.0), ("nb", 4.0)],
        "n3" => &[
            ("n7", 1.0),
            ("n8", 1.0),
            ("n9", 1.0),
            ("np", 1.5),
            ("nq", 1.5),
            ("n5", 1.5),
            ("n6", 1.5),
            ("nh", 3.0),
            ("nu", 3.0),
            ("nv", 3.0),
            ("n4", 4.0),
            ("n", 4.0),
        ],
        "n7" => &[
            ("n8", 0.5),
            ("n9", 0.5),
            ("n3", 1.0),
            ("n5", 1.5),
            ("n6", 1.5),
            ("nu", 2.0),
            ("nv", 2.0),
            ("ns", 2.5),
            ("nt", 2.5),
            ("nh", 2.5),
            ("n", 3.0),
        ],
        "n8" => &[
            ("n7", 0.5),
            ("n9", 0.5),
            ("n3", 1.0),
            ("n5", 1.5),
            ("n6", 1.5),
            ("nv", 2.0),
            ("nu", 2.0),
            ("nt", 2.5),
            ("ns", 2.5),
            ("nh", 2.5),
            ("n", 3.0),
        ],
        "n9" => &[("n7", 0.5), ("n8", 0.5), ("n3", 1.0)],
        "n5" => &[("n6", 0.5), ("n7", 1.5), ("n8", 1.5), ("n3", 1.5)],
        "n6" => &[("n5", 0.5), ("n7", 1.5), ("n8", 1.5), ("n3", 1.5)],
        "np" => &[("nq", 1.0), ("n3", 1.5), ("n7", 2.0)],
        "nq" => &[("np", 1.0), ("n3", 1.5), ("n7", 2.0)],
        "n4" => &[
            ("nx", 1.0),
            ("ny", 1.0),
            ("nz", 1.0),
            ("n+", 1.5),
            ("nk", 1.5),
            ("nl", 1.5),
            ("n3", 4.0),
        ],
        "nx" => &[
            ("ny", 0.5),
            ("nz", 0.5),
            ("n4", 1.0),
            ("n+", 1.5),
            ("nk", 1.5),
            ("nl", 1.5),
            ("n3", 4.0),
        ],
        "ny" => &[
            ("nx", 0.5),
            ("nz", 0.5),
            ("n4", 1.0),
            ("n+", 1.5),
            ("nk", 1.5),
            ("nl", 1.5),
            ("n3", 4.0),
        ],
        "nz" => &[
            ("ny", 0.5),
            ("nx", 0.5),
            ("n4", 1.0),
            ("n+", 1.5),
            ("n3", 4.0),
        ],
        "n+" => &[("nz", 1.0), ("ny", 1.0), ("nx", 1.0), ("n4", 1.5)],
        "nk" => &[("nl", 1.0), ("n4", 1.5), ("nx", 1.5), ("ny", 1.5)],
        "nl" => &[("nk", 1.0), ("n4", 1.5), ("nx", 1.5), ("ny", 1.5)],

        // ---- Oxygens ----
        "o" => &[("os", 5.0), ("oh", 5.0), ("op", 5.0), ("oq", 5.0)],
        "oh" => &[
            ("ow", 1.5),
            ("os", 2.0),
            ("op", 3.0),
            ("oq", 3.0),
            ("o", 5.0),
        ],
        "os" => &[("op", 1.5), ("oq", 1.5), ("oh", 2.0), ("o", 5.0)],
        "op" => &[("oq", 1.0), ("os", 1.5), ("oh", 3.0)],
        "oq" => &[("op", 1.0), ("os", 1.5), ("oh", 3.0)],
        "ow" => &[("oh", 1.5), ("os", 3.0)],

        // ---- Sulfurs ----
        "s" => &[("s2", 2.0), ("ss", 4.0), ("sh", 4.0)],
        "s2" => &[("s", 2.0), ("ss", 4.0), ("sh", 4.0)],
        "sh" => &[
            ("ss", 1.5),
            ("sp", 2.5),
            ("sq", 2.5),
            ("s4", 5.0),
            ("s6", 6.0),
        ],
        "ss" => &[
            ("sh", 1.5),
            ("sp", 1.5),
            ("sq", 1.5),
            ("sy", 3.0),
            ("s4", 5.0),
            ("s6", 6.0),
        ],
        "sp" => &[("sq", 1.0), ("ss", 1.5), ("sh", 2.5)],
        "sq" => &[("sp", 1.0), ("ss", 1.5), ("sh", 2.5)],
        "s4" => &[("sx", 1.5), ("s6", 2.0), ("sy", 2.5), ("ss", 5.0)],
        "s6" => &[("sy", 1.5), ("s4", 2.0), ("sx", 2.5), ("ss", 6.0)],
        "sx" => &[("s4", 1.5), ("sy", 2.0), ("s6", 2.5)],
        "sy" => &[("s6", 1.5), ("sx", 2.0), ("s4", 2.5), ("ss", 3.0)],

        // ---- Phosphorus ----
        "p2" => &[
            ("pc", 1.0),
            ("pd", 1.0),
            ("pe", 1.5),
            ("pf", 1.5),
            ("pb", 2.0),
        ],
        "p3" => &[("p4", 3.0), ("px", 3.0), ("p5", 4.0), ("py", 4.0)],
        "p4" => &[("px", 1.0), ("p5", 2.0), ("py", 2.0), ("p3", 3.0)],
        "p5" => &[("py", 1.0), ("p4", 2.0), ("px", 2.0), ("p3", 4.0)],
        "px" => &[("p4", 1.0), ("py", 1.5), ("p5", 2.0)],
        "py" => &[("p5", 1.0), ("px", 1.5), ("p4", 2.0)],
        "pb" => &[("pc", 1.5), ("pd", 1.5), ("p2", 2.0)],
        "pc" => &[
            ("pd", 0.0),
            ("pe", 1.0),
            ("pf", 1.0),
            ("p2", 1.0),
            ("pb", 1.5),
        ],
        "pd" => &[
            ("pc", 0.0),
            ("pe", 1.0),
            ("pf", 1.0),
            ("p2", 1.0),
            ("pb", 1.5),
        ],
        "pe" => &[("pf", 0.0), ("pc", 1.0), ("pd", 1.0), ("p2", 1.5)],
        "pf" => &[("pe", 0.0), ("pc", 1.0), ("pd", 1.0), ("p2", 1.5)],

        _ => &[],
    };
    out.extend_from_slice(subs);
    out
}
