//! Standard PDB atom-name aliasing and geometric reconstruction of missing
//! atoms and hydrogens from [`ResidueTemplate`] reference coordinates.

use std::borrow::Cow;
use std::collections::VecDeque;

use rst_core::element;
use rst_core::forcefield::atom_types::element_from_type;
use rst_core::forcefield::residue_lib::ResidueTemplate;
use rst_core::kabsch::{compute_centroid, compute_kabsch_rotation};

use crate::system::Atom;

/// Raw atom input from a PDB or mmCIF residue prior to template matching.
pub(crate) struct RawInputAtom<'a> {
    pub name: &'a str,
    pub element: &'a str,
    pub position: [f64; 3],
}

/// Build system atoms and internal bonds for a residue against its matched
/// [`ResidueTemplate`], normalizing standard PDB atom-name aliases and
/// geometrically reconstructing any missing template atoms (hydrogens,
/// terminal `OXT`/`H1`–`H3`, missing sidechain heavy atoms, virtual sites).
///
/// `prev_tail_pos` is the Cartesian coordinate of the preceding polymer
/// residue's tail atom (e.g., `C(i-1)`), used to place a missing backbone
/// amide `H` in the `C(i-1)–N–CA` peptide plane.
pub(crate) fn build_residue_from_template(
    input_atoms: &[RawInputAtom<'_>],
    tmpl: &ResidueTemplate,
    amber_name: &str,
    prev_tail_pos: Option<[f64; 3]>,
    fallback_atom_type: impl Fn(&str, &str) -> String,
) -> (Vec<Atom>, Vec<(usize, usize)>) {
    let n_tmpl = tmpl.atoms.len();
    let has_ref_coords = tmpl.positions.len() == n_tmpl;

    // Pre-scan normalized input names to detect 1/2 -> 2/3 methylene hydrogen numbering.
    let normalized_inputs: Vec<Cow<'_, str>> = input_atoms
        .iter()
        .map(|a| rotate_leading_digit(a.name.trim()))
        .collect();

    let mut matched_pos: Vec<Option<[f64; 3]>> = vec![None; n_tmpl];
    let mut unmatched_inputs: Vec<usize> = Vec::new();

    for (in_idx, src) in input_atoms.iter().enumerate() {
        let raw_name = src.name.trim();
        let rotated = normalized_inputs[in_idx].as_ref();
        if let Some(t_idx) =
            match_template_atom(raw_name, rotated, &normalized_inputs, tmpl, &matched_pos)
        {
            matched_pos[t_idx] = Some(src.position);
        } else {
            unmatched_inputs.push(in_idx);
        }
    }

    // Reconstruct missing template atoms when reference coordinates are available.
    if has_ref_coords && matched_pos.iter().any(Option::is_none) {
        reconstruct_missing_positions(tmpl, &mut matched_pos, prev_tail_pos);
    }

    let mut atoms = Vec::with_capacity(n_tmpl + unmatched_inputs.len());
    let mut tmpl_to_local: Vec<Option<usize>> = vec![None; n_tmpl];

    for (t_idx, ta) in tmpl.atoms.iter().enumerate() {
        let Some(position) = matched_pos[t_idx] else {
            // Only reachable when the template lacks reference coordinates.
            continue;
        };
        let elem = element_from_type(&ta.atom_type).unwrap_or("");
        let mass = element::mass(elem);
        let atomic_number = if ta.element_number >= 0 {
            ta.element_number
        } else {
            element::atomic_number(elem) as i32
        };
        let local_idx = atoms.len();
        tmpl_to_local[t_idx] = Some(local_idx);
        atoms.push(Atom {
            name: ta.name.clone(),
            atom_type: ta.atom_type.clone(),
            element: elem.to_string(),
            charge: ta.charge,
            mass,
            atomic_number,
            position,
            residue_idx: 0,
        });
    }

    for in_idx in unmatched_inputs {
        let src = &input_atoms[in_idx];
        let atom_name = src.name.trim();
        log::debug!(
            "Atom '{}' in residue '{}' not found in template - using defaults",
            atom_name,
            amber_name,
        );
        atoms.push(Atom {
            name: atom_name.to_string(),
            atom_type: fallback_atom_type(atom_name, src.element),
            element: src.element.to_string(),
            charge: 0.0,
            mass: element::mass(src.element),
            atomic_number: element::atomic_number(src.element) as i32,
            position: src.position,
            residue_idx: 0,
        });
    }

    let mut internal_bonds = Vec::with_capacity(tmpl.bonds.len());
    for tb in &tmpl.bonds {
        if let (Some(i1), Some(i2)) = (tmpl_to_local[tb.atom1], tmpl_to_local[tb.atom2]) {
            internal_bonds.push((i1, i2));
        }
    }

    (atoms, internal_bonds)
}

// ===========================================================================
// Standard PDB atom-name aliasing
// ===========================================================================

/// Rotate a leading ASCII digit to the end (PDB v2 -> IUPAC/AMBER),
/// e.g. `"1HB"` -> `"HB1"`, `"2HG1"` -> `"HG12"`, `"1H"` -> `"H1"`.
fn rotate_leading_digit(name: &str) -> Cow<'_, str> {
    let bytes = name.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_digit() && bytes[1].is_ascii_alphabetic() {
        let mut s = String::with_capacity(name.len());
        s.push_str(&name[1..]);
        s.push(bytes[0] as char);
        Cow::Owned(s)
    } else {
        Cow::Borrowed(name)
    }
}

/// Return whether `name` equals `prefix` followed by the single ASCII byte `suffix_byte`.
#[inline]
fn matches_prefix_suffix(name: &str, prefix: &str, suffix_byte: u8) -> bool {
    let ab = name.as_bytes();
    let pb = prefix.as_bytes();
    ab.len() == pb.len() + 1 && ab[..pb.len()] == *pb && ab[pb.len()] == suffix_byte
}

/// Check if a template contains an atom whose name equals `prefix` followed by `suffix_byte`.
fn template_has_with_suffix(tmpl: &ResidueTemplate, prefix: &str, suffix_byte: u8) -> bool {
    tmpl.atoms
        .iter()
        .any(|a| matches_prefix_suffix(&a.name, prefix, suffix_byte))
}

/// Find an unmatched template atom whose name equals `prefix` followed by `suffix_byte`.
fn find_unmatched_with_suffix(
    tmpl: &ResidueTemplate,
    matched: &[Option<[f64; 3]>],
    prefix: &str,
    suffix_byte: u8,
) -> Option<usize> {
    tmpl.atoms
        .iter()
        .enumerate()
        .find(|&(i, a)| matched[i].is_none() && matches_prefix_suffix(&a.name, prefix, suffix_byte))
        .map(|(i, _)| i)
}

/// Find an unmatched template atom with exact `name`.
fn find_unmatched(
    tmpl: &ResidueTemplate,
    matched: &[Option<[f64; 3]>],
    name: &str,
) -> Option<usize> {
    tmpl.atoms
        .iter()
        .enumerate()
        .find(|&(i, a)| matched[i].is_none() && a.name == name)
        .map(|(i, _)| i)
}

/// Match a PDB/mmCIF atom name to an unmatched atom in `tmpl`, applying
/// standard PDB / CHARMM / GROMACS / IUPAC atom-name aliases.
fn match_template_atom(
    raw_name: &str,
    rotated: &str,
    all_rotated: &[Cow<'_, str>],
    tmpl: &ResidueTemplate,
    matched: &[Option<[f64; 3]>],
) -> Option<usize> {
    // 1. Exact match fast path (when not a candidate for 1/2 -> 2/3 methylene shifting).
    let maybe_methylene = rotated.len() >= 3
        && rotated.as_bytes()[0] == b'H'
        && matches!(rotated.as_bytes()[rotated.len() - 1], b'1' | b'2');
    if maybe_methylene {
        if let Some(idx) = match_methylene_shifted(rotated, all_rotated, tmpl, matched) {
            return Some(idx);
        }
    }
    if let Some(idx) = find_unmatched(tmpl, matched, raw_name) {
        return Some(idx);
    }

    // 2. Direct standard alias table.
    let direct_aliases: &[&str] = match raw_name {
        "HN" => &["H"],
        "OT1" | "OCT1" | "O1" => &["O"],
        "OT2" | "OCT2" | "O2" => &["OXT"],
        "HT1" | "HN1" | "1H" => &["H1"],
        "HT2" | "HN2" | "2H" => &["H2"],
        "HT3" | "HN3" | "3H" => &["H3"],
        "CD1" => &["CD"], // older AMBER ILE template uses CD
        "CD" => &["CD1"], // CHARMM/GROMACS ILE uses CD -> amino19.lib CD1
        "HD1" => &["HD11"],
        "HD2" => &["HD12"],
        "HD3" => &["HD13"],
        "OP1" => &["O1P"],
        "O1P" => &["OP1"],
        "OP2" => &["O2P"],
        "O2P" => &["OP2"],
        "C5M" => &["C7"],
        "C7" => &["C5M"],
        "OW" | "OH2" => &["O"],
        "HW1" | "1HW" => &["H1"],
        "HW2" | "2HW" => &["H2"],
        _ => &[],
    };
    for &alias in direct_aliases {
        if let Some(idx) = find_unmatched(tmpl, matched, alias) {
            return Some(idx);
        }
    }

    // 3. Nucleic acid '*' -> '\'' alias (e.g. C1* -> C1', O5* -> O5').
    if raw_name.contains('*') {
        let primed = raw_name.replace('*', "'");
        if let Some(idx) = find_unmatched(tmpl, matched, &primed) {
            return Some(idx);
        }
    }

    // 4. Leading-digit rotation (e.g. 1HB -> HB1, 2HG1 -> HG12).
    if rotated != raw_name {
        if let Some(idx) = find_unmatched(tmpl, matched, rotated) {
            return Some(idx);
        }
    }

    // 5. ILE methyl hydrogens on CD1: HD11/HD12/HD13 (or 1HD1/2HD1/3HD1) -> HD1/HD2/HD3.
    if let Some(suffix) = rotated.strip_prefix("HD1") {
        let cand = match suffix {
            "1" => Some("HD1"),
            "2" => Some("HD2"),
            "3" => Some("HD3"),
            _ => None,
        };
        if let Some(cand) = cand {
            if let Some(idx) = find_unmatched(tmpl, matched, cand) {
                return Some(idx);
            }
        }
    }

    // 6. Fallback methylene +1 shift only when the template defines a 2/3
    // methylene pair (no `prefix1`, both `prefix2` and `prefix3` present).
    if maybe_methylene {
        let prefix = &rotated[..rotated.len() - 1];
        let last = rotated.as_bytes()[rotated.len() - 1];
        if !template_has_with_suffix(tmpl, prefix, b'1')
            && template_has_with_suffix(tmpl, prefix, b'2')
            && template_has_with_suffix(tmpl, prefix, b'3')
        {
            if let Some(idx) = find_unmatched_with_suffix(tmpl, matched, prefix, last + 1) {
                return Some(idx);
            }
        }
    }

    None
}

/// Detect when the input uses `1`/`2` numbering (e.g. `HB1`/`HB2` or `1HB`/`2HB`)
/// for a methylene pair that the AMBER template numbers `2`/`3` (`HB2`/`HB3`).
/// When `prefix1` is present in the input and absent from the template while
/// `prefix2` and `prefix3` are both in the template, deterministically map
/// `prefix1 -> prefix2` and `prefix2 -> prefix3`.
fn match_methylene_shifted(
    rotated: &str,
    all_rotated: &[Cow<'_, str>],
    tmpl: &ResidueTemplate,
    matched: &[Option<[f64; 3]>],
) -> Option<usize> {
    let last = rotated.as_bytes()[rotated.len() - 1];
    let prefix = &rotated[..rotated.len() - 1];

    if !template_has_with_suffix(tmpl, prefix, b'1')
        && template_has_with_suffix(tmpl, prefix, b'2')
        && template_has_with_suffix(tmpl, prefix, b'3')
        && all_rotated
            .iter()
            .any(|s| matches_prefix_suffix(s, prefix, b'1'))
    {
        let target_suffix = if last == b'1' { b'2' } else { b'3' };
        return find_unmatched_with_suffix(tmpl, matched, prefix, target_suffix);
    }
    None
}

// ===========================================================================
// Geometric coordinate reconstruction
// ===========================================================================

fn reconstruct_missing_positions(
    tmpl: &ResidueTemplate,
    positions: &mut [Option<[f64; 3]>],
    prev_tail_pos: Option<[f64; 3]>,
) {
    let n = tmpl.atoms.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in &tmpl.bonds {
        adj[b.atom1].push(b.atom2);
        adj[b.atom2].push(b.atom1);
    }

    // Special case: backbone amide H on the head atom (N) lies in the
    // C(i-1)–N–CA peptide plane rather than following the template's phi angle.
    if let (Some(prev_c), Some(head_idx)) = (prev_tail_pos, tmpl.head_atom) {
        if let Some(n_pos) = positions[head_idx] {
            if let Some(&h_idx) = adj[head_idx].iter().find(|&&nbr| {
                positions[nbr].is_none()
                    && (tmpl.atoms[nbr].element_number == 1 || tmpl.atoms[nbr].name == "H")
            }) {
                if let Some(&ca_idx) = adj[head_idx].iter().find(|&&nbr| {
                    positions[nbr].is_some() && tmpl.atoms[nbr].element_number != 1 && nbr != h_idx
                }) {
                    let ca_pos = positions[ca_idx].unwrap();
                    let v1 = normalize(sub(n_pos, prev_c));
                    let v2 = normalize(sub(n_pos, ca_pos));
                    let bisector = add(v1, v2);
                    if norm(bisector) > 1e-6 {
                        let d_nh = dist(tmpl.positions[head_idx], tmpl.positions[h_idx]);
                        let bond_len = if d_nh > 0.5 { d_nh } else { 1.01 };
                        positions[h_idx] = Some(add(n_pos, scale(normalize(bisector), bond_len)));
                    }
                }
            }
        }
    }

    // Iteratively place missing atoms outward from known atoms along template bonds.
    // Heavy atoms are placed before hydrogens so scaffolds are complete before H placement.
    loop {
        let next_target = (0..n)
            .filter(|&i| positions[i].is_none())
            .filter_map(|i| {
                let anchor = adj[i]
                    .iter()
                    .copied()
                    .find(|&nbr| positions[nbr].is_some())?;
                let is_hydrogen = tmpl.atoms[i].element_number == 1;
                Some((is_hydrogen, i, anchor))
            })
            .min_by_key(|&(is_h, i, _)| (is_h, i));

        let Some((_, missing_idx, anchor_idx)) = next_target else {
            break;
        };

        let placed = place_atom_from_local_anchors(tmpl, &adj, positions, missing_idx, anchor_idx);
        positions[missing_idx] = Some(placed);
    }

    // Fallback for any disconnected components with zero known atoms.
    for i in 0..n {
        if positions[i].is_none() {
            positions[i] = Some(tmpl.positions[i]);
        }
    }
}

/// Place `missing_idx` (bonded to known atom `anchor_idx`) by rigidly aligning
/// the template's local neighborhood around `anchor_idx` onto its known coordinates.
fn place_atom_from_local_anchors(
    tmpl: &ResidueTemplate,
    adj: &[Vec<usize>],
    positions: &[Option<[f64; 3]>],
    missing_idx: usize,
    anchor_idx: usize,
) -> [f64; 3] {
    let anchors = collect_local_anchors(tmpl, adj, positions, anchor_idx);
    let anchor_actual = positions[anchor_idx].unwrap();
    let anchor_ref = tmpl.positions[anchor_idx];
    let delta_ref = sub(tmpl.positions[missing_idx], anchor_ref);

    if anchors.len() >= 3 {
        let ref_pts: Vec<[f64; 3]> = anchors.iter().map(|&i| tmpl.positions[i]).collect();
        let act_pts: Vec<[f64; 3]> = anchors.iter().map(|&i| positions[i].unwrap()).collect();
        let rot = kabsch_rotation(&ref_pts, &act_pts);
        add(anchor_actual, mat_vec(&rot, delta_ref))
    } else if anchors.len() == 2 {
        let b = anchors[1];
        let v_ref = sub(tmpl.positions[b], anchor_ref);
        let v_act = sub(positions[b].unwrap(), anchor_actual);
        let rot = rotation_between_vectors(v_ref, v_act);
        add(anchor_actual, mat_vec(&rot, delta_ref))
    } else {
        add(anchor_actual, delta_ref)
    }
}

/// BFS outward from `anchor_idx` collecting known atoms until we have at least
/// 3 non-collinear atoms (stopping as soon as the current shell provides them,
/// so distant rotamer differences do not distort local placement).
fn collect_local_anchors(
    tmpl: &ResidueTemplate,
    adj: &[Vec<usize>],
    positions: &[Option<[f64; 3]>],
    anchor_idx: usize,
) -> Vec<usize> {
    let n = adj.len();
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    visited[anchor_idx] = true;
    queue.push_back((anchor_idx, 0usize));

    let mut anchors = vec![anchor_idx];
    let mut current_depth = 0usize;

    while let Some((u, depth)) = queue.pop_front() {
        if depth > current_depth {
            if has_non_collinear_triple(&anchors, &tmpl.positions, positions) {
                break;
            }
            current_depth = depth;
        }
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                if positions[v].is_some() {
                    anchors.push(v);
                }
                queue.push_back((v, depth + 1));
            }
        }
    }

    anchors
}

fn has_non_collinear_triple(
    anchors: &[usize],
    ref_positions: &[[f64; 3]],
    actual_positions: &[Option<[f64; 3]>],
) -> bool {
    if anchors.len() < 3 {
        return false;
    }
    let a0 = anchors[0];
    let r0 = ref_positions[a0];
    let p0 = actual_positions[a0].unwrap();
    for i in 1..anchors.len() {
        let r1 = sub(ref_positions[anchors[i]], r0);
        let p1 = sub(actual_positions[anchors[i]].unwrap(), p0);
        for j in (i + 1)..anchors.len() {
            let r2 = sub(ref_positions[anchors[j]], r0);
            let p2 = sub(actual_positions[anchors[j]].unwrap(), p0);
            if norm(cross(r1, r2)) > 1e-3 && norm(cross(p1, p2)) > 1e-3 {
                return true;
            }
        }
    }
    false
}

// ===========================================================================
// 3D rigid-body math (Horn's quaternion Kabsch + Rodrigues)
// ===========================================================================

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm(sub(a, b))
}

fn normalize(a: [f64; 3]) -> [f64; 3] {
    let n = norm(a);
    if n > 1e-12 {
        scale(a, 1.0 / n)
    } else {
        [1.0, 0.0, 0.0]
    }
}

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn identity_mat() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

/// Optimal proper rotation `R` (`det(R) = +1`) minimizing `sum_i |R * ref_i - act_i|^2`,
/// delegating to [`rst_core::kabsch::compute_kabsch_rotation`].
fn kabsch_rotation(ref_pts: &[[f64; 3]], act_pts: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let ref_centroid = compute_centroid(ref_pts);
    let act_centroid = compute_centroid(act_pts);
    let act_centered: Vec<[f64; 3]> = act_pts.iter().map(|&p| sub(p, act_centroid)).collect();
    compute_kabsch_rotation(ref_pts, &ref_centroid, &act_centered)
        .unwrap_or_else(|_| identity_mat())
}

fn quaternion_to_rotation(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Proper rotation aligning vector `from` to vector `to`.
fn rotation_between_vectors(from: [f64; 3], to: [f64; 3]) -> [[f64; 3]; 3] {
    if norm(from) < 1e-12 || norm(to) < 1e-12 {
        return identity_mat();
    }
    let u = normalize(from);
    let v = normalize(to);
    let c = dot(u, v).clamp(-1.0, 1.0);
    if c > 1.0 - 1e-12 {
        return identity_mat();
    }
    if c < -1.0 + 1e-12 {
        // 180-degree rotation around any axis perpendicular to u.
        let perp = if u[0].abs() < 0.9 {
            normalize(cross(u, [1.0, 0.0, 0.0]))
        } else {
            normalize(cross(u, [0.0, 1.0, 0.0]))
        };
        return quaternion_to_rotation([0.0, perp[0], perp[1], perp[2]]);
    }
    let axis = cross(u, v);
    let w = 1.0 + c;
    let q_norm = (w * w + dot(axis, axis)).sqrt();
    quaternion_to_rotation([
        w / q_norm,
        axis[0] / q_norm,
        axis[1] / q_norm,
        axis[2] / q_norm,
    ])
}
