//! Heavy-atom molecular contact detection for ipSAE2.
//!
//! Matches `DunbrackLab/IPSAE2` (`contacts.py`): inclusive `<= cutoff` heavy-atom
//! distance test with axis-aligned bounding-box rejection.

use std::collections::{HashMap, HashSet};

use super::structure_reader::AtomRecord;
use super::tokens::UnitKey;

/// Heavy-atom geometry for one chain or virtual molecule.
#[derive(Debug, Clone)]
pub struct MoleculeGeometry {
    pub coords: Vec<[f64; 3]>,
    pub unit_ids: Vec<UnitKey>,
    pub lo: [f64; 3],
    pub hi: [f64; 3],
}

impl MoleculeGeometry {
    /// Construct geometry from heavy-atom coordinates and matching unit keys.
    pub fn from_coords(coords: Vec<[f64; 3]>, unit_ids: Vec<UnitKey>) -> Result<Self, String> {
        if coords.is_empty() {
            return Err("Molecule has no finite heavy-atom coordinates".to_string());
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for c in &coords {
            for k in 0..3 {
                if c[k] < lo[k] {
                    lo[k] = c[k];
                }
                if c[k] > hi[k] {
                    hi[k] = c[k];
                }
            }
        }
        Ok(Self {
            coords,
            unit_ids,
            lo,
            hi,
        })
    }
}

/// Build per-chain heavy-atom geometry from parsed atoms (with `unit_key` assigned).
pub fn prepare_geometry(atoms: &[AtomRecord]) -> Result<HashMap<String, MoleculeGeometry>, String> {
    let mut grouped: HashMap<String, (Vec<[f64; 3]>, Vec<UnitKey>)> = HashMap::new();

    for atom in atoms {
        let elem = atom.element.trim().to_ascii_uppercase();
        if elem == "H" || elem == "D" {
            continue;
        }
        if !atom.coords.iter().all(|v| v.is_finite()) {
            continue;
        }
        let entry = grouped
            .entry(atom.chain.clone())
            .or_insert_with(|| (Vec::new(), Vec::new()));
        entry.0.push(atom.coords);
        entry.1.push(atom.unit_key.clone());
    }

    let mut out = HashMap::with_capacity(grouped.len());
    for (chain, (coords, unit_ids)) in grouped {
        let geom = MoleculeGeometry::from_coords(coords, unit_ids)
            .map_err(|_| format!("Molecule {} has no finite heavy-atom coordinates", chain))?;
        out.insert(chain, geom);
    }
    Ok(out)
}

/// Product threshold `|A| * |B|` above which `contact_units` switches to a 3D cell grid.
const CONTACT_CELL_GRID_THRESHOLD: usize = 50_000;
/// Maximum flat CSR cell count before falling back to a sparse hash grid.
const MAX_FLAT_CELLS: usize = 262_144;

/// Compact internal heavy-atom geometry using `u32` unit identifiers.
#[derive(Debug, Clone)]
pub(crate) struct CompactGeometry {
    pub coords: Vec<[f64; 3]>,
    pub unit_ids: Vec<u32>,
    pub lo: [f64; 3],
    pub hi: [f64; 3],
}

impl CompactGeometry {
    pub(crate) fn from_coords(coords: Vec<[f64; 3]>, unit_ids: Vec<u32>) -> Result<Self, String> {
        if coords.is_empty() {
            return Err("Molecule has no finite heavy-atom coordinates".to_string());
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for c in &coords {
            for k in 0..3 {
                if c[k] < lo[k] {
                    lo[k] = c[k];
                }
                if c[k] > hi[k] {
                    hi[k] = c[k];
                }
            }
        }
        Ok(Self {
            coords,
            unit_ids,
            lo,
            hi,
        })
    }
}

/// Borrowed coordinate slice with its axis-aligned bounding box.
#[derive(Clone, Copy)]
struct CoordBox<'a> {
    coords: &'a [[f64; 3]],
    lo: [f64; 3],
    hi: [f64; 3],
}

/// Find contacting atom indices between two coordinate sets with inclusive `d <= cutoff`.
/// Returns `None` if no atoms are within `cutoff`.
fn find_contact_hits(
    a: CoordBox<'_>,
    b: CoordBox<'_>,
    cutoff: f64,
) -> Option<(Vec<bool>, Vec<bool>)> {
    for k in 0..3 {
        if a.hi[k] + cutoff < b.lo[k] || b.hi[k] + cutoff < a.lo[k] {
            return None;
        }
    }

    let cutoff_sq = cutoff * cutoff;
    let mut a_hits = vec![false; a.coords.len()];
    let mut b_hits = vec![false; b.coords.len()];
    let mut any_hit = false;

    if a.coords.len().saturating_mul(b.coords.len()) > CONTACT_CELL_GRID_THRESHOLD && cutoff > 0.0 {
        any_hit = find_contacts_cell_grid(a, b, cutoff, cutoff_sq, &mut a_hits, &mut b_hits);
    } else {
        for (i, ca) in a.coords.iter().enumerate() {
            let mut hit_i = false;
            for (j, cb) in b.coords.iter().enumerate() {
                let dx = ca[0] - cb[0];
                let dy = ca[1] - cb[1];
                let dz = ca[2] - cb[2];
                if dx * dx + dy * dy + dz * dz <= cutoff_sq {
                    hit_i = true;
                    b_hits[j] = true;
                    any_hit = true;
                }
            }
            if hit_i {
                a_hits[i] = true;
            }
        }
    }

    if any_hit {
        Some((a_hits, b_hits))
    } else {
        None
    }
}

fn find_contacts_cell_grid(
    a: CoordBox<'_>,
    b: CoordBox<'_>,
    cutoff: f64,
    cutoff_sq: f64,
    a_hits: &mut [bool],
    b_hits: &mut [bool],
) -> bool {
    let a_coords = a.coords;
    let a_lo = a.lo;
    let a_hi = a.hi;
    let b_coords = b.coords;
    let b_lo = b.lo;
    let b_hi = b.hi;
    // Filter to atoms inside the expanded AABB intersection.
    let mut b_filtered: Vec<usize> = Vec::new();
    let mut b_box_lo = [f64::INFINITY; 3];
    let mut b_box_hi = [f64::NEG_INFINITY; 3];
    for (j, c) in b_coords.iter().enumerate() {
        if c[0] >= a_lo[0] - cutoff
            && c[0] <= a_hi[0] + cutoff
            && c[1] >= a_lo[1] - cutoff
            && c[1] <= a_hi[1] + cutoff
            && c[2] >= a_lo[2] - cutoff
            && c[2] <= a_hi[2] + cutoff
        {
            b_filtered.push(j);
            for k in 0..3 {
                if c[k] < b_box_lo[k] {
                    b_box_lo[k] = c[k];
                }
                if c[k] > b_box_hi[k] {
                    b_box_hi[k] = c[k];
                }
            }
        }
    }
    if b_filtered.is_empty() {
        return false;
    }

    let inv_cell = 1.0 / cutoff;
    let nx = (((b_box_hi[0] - b_box_lo[0]) * inv_cell).floor() as isize + 1).max(1) as usize;
    let ny = (((b_box_hi[1] - b_box_lo[1]) * inv_cell).floor() as isize + 1).max(1) as usize;
    let nz = (((b_box_hi[2] - b_box_lo[2]) * inv_cell).floor() as isize + 1).max(1) as usize;
    let n_cells = nx.saturating_mul(ny).saturating_mul(nz);

    let mut any_hit = false;

    if n_cells <= MAX_FLAT_CELLS {
        // Flat CSR 3D cell grid over b_filtered.
        let mut counts = vec![0u32; n_cells + 1];
        for &j in &b_filtered {
            let c = b_coords[j];
            let cx = (((c[0] - b_box_lo[0]) * inv_cell).floor() as isize).clamp(0, nx as isize - 1)
                as usize;
            let cy = (((c[1] - b_box_lo[1]) * inv_cell).floor() as isize).clamp(0, ny as isize - 1)
                as usize;
            let cz = (((c[2] - b_box_lo[2]) * inv_cell).floor() as isize).clamp(0, nz as isize - 1)
                as usize;
            counts[(cx * ny + cy) * nz + cz + 1] += 1;
        }
        for idx in 1..=n_cells {
            counts[idx] += counts[idx - 1];
        }
        let mut entries = vec![0usize; b_filtered.len()];
        let mut cursor = counts[..n_cells].to_vec();
        for &j in &b_filtered {
            let c = b_coords[j];
            let cx = (((c[0] - b_box_lo[0]) * inv_cell).floor() as isize).clamp(0, nx as isize - 1)
                as usize;
            let cy = (((c[1] - b_box_lo[1]) * inv_cell).floor() as isize).clamp(0, ny as isize - 1)
                as usize;
            let cz = (((c[2] - b_box_lo[2]) * inv_cell).floor() as isize).clamp(0, nz as isize - 1)
                as usize;
            let cell = (cx * ny + cy) * nz + cz;
            let pos = cursor[cell] as usize;
            entries[pos] = j;
            cursor[cell] += 1;
        }

        let nxi = nx as isize;
        let nyi = ny as isize;
        let nzi = nz as isize;
        for (i, ca) in a_coords.iter().enumerate() {
            if ca[0] < b_lo[0] - cutoff
                || ca[0] > b_hi[0] + cutoff
                || ca[1] < b_lo[1] - cutoff
                || ca[1] > b_hi[1] + cutoff
                || ca[2] < b_lo[2] - cutoff
                || ca[2] > b_hi[2] + cutoff
            {
                continue;
            }
            let cx = (((ca[0] - b_box_lo[0]) * inv_cell).floor() as isize).clamp(0, nxi - 1);
            let cy = (((ca[1] - b_box_lo[1]) * inv_cell).floor() as isize).clamp(0, nyi - 1);
            let cz = (((ca[2] - b_box_lo[2]) * inv_cell).floor() as isize).clamp(0, nzi - 1);

            let x0 = (cx - 1).max(0);
            let x1 = (cx + 1).min(nxi - 1);
            let y0 = (cy - 1).max(0);
            let y1 = (cy + 1).min(nyi - 1);
            let z0 = (cz - 1).max(0);
            let z1 = (cz + 1).min(nzi - 1);

            let mut hit_i = false;
            for gx in x0..=x1 {
                let gx_base = (gx as usize) * ny;
                for gy in y0..=y1 {
                    let gxy_base = (gx_base + gy as usize) * nz;
                    let start = counts[gxy_base + z0 as usize] as usize;
                    let end = counts[gxy_base + z1 as usize + 1] as usize;
                    for &j in &entries[start..end] {
                        let cb = b_coords[j];
                        let dx = ca[0] - cb[0];
                        let dy = ca[1] - cb[1];
                        let dz = ca[2] - cb[2];
                        if dx * dx + dy * dy + dz * dz <= cutoff_sq {
                            hit_i = true;
                            b_hits[j] = true;
                            any_hit = true;
                        }
                    }
                }
            }
            if hit_i {
                a_hits[i] = true;
            }
        }
    } else {
        // Sparse hash grid fallback for very large coordinate spans.
        let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
        for &j in &b_filtered {
            let c = b_coords[j];
            let key = (
                (c[0] * inv_cell).floor() as i32,
                (c[1] * inv_cell).floor() as i32,
                (c[2] * inv_cell).floor() as i32,
            );
            grid.entry(key).or_default().push(j);
        }

        for (i, ca) in a_coords.iter().enumerate() {
            if ca[0] < b_lo[0] - cutoff
                || ca[0] > b_hi[0] + cutoff
                || ca[1] < b_lo[1] - cutoff
                || ca[1] > b_hi[1] + cutoff
                || ca[2] < b_lo[2] - cutoff
                || ca[2] > b_hi[2] + cutoff
            {
                continue;
            }
            let cx = (ca[0] * inv_cell).floor() as i32;
            let cy = (ca[1] * inv_cell).floor() as i32;
            let cz = (ca[2] * inv_cell).floor() as i32;
            let mut hit_i = false;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &j in bucket {
                                let cb = b_coords[j];
                                let ddx = ca[0] - cb[0];
                                let ddy = ca[1] - cb[1];
                                let ddz = ca[2] - cb[2];
                                if ddx * ddx + ddy * ddy + ddz * ddz <= cutoff_sq {
                                    hit_i = true;
                                    b_hits[j] = true;
                                    any_hit = true;
                                }
                            }
                        }
                    }
                }
            }
            if hit_i {
                a_hits[i] = true;
            }
        }
    }

    any_hit
}

/// Mark contacting compact `unit_id`s in `a_out` and `b_out`; returns `true` if any contact exists.
pub(crate) fn mark_contact_unit_ids(
    a: &CompactGeometry,
    b: &CompactGeometry,
    cutoff: f64,
    a_out: &mut [bool],
    b_out: &mut [bool],
) -> bool {
    let Some((a_hits, b_hits)) = find_contact_hits(
        CoordBox {
            coords: &a.coords,
            lo: a.lo,
            hi: a.hi,
        },
        CoordBox {
            coords: &b.coords,
            lo: b.lo,
            hi: b.hi,
        },
        cutoff,
    ) else {
        return false;
    };
    for (i, &hit) in a_hits.iter().enumerate() {
        if hit {
            a_out[a.unit_ids[i] as usize] = true;
        }
    }
    for (j, &hit) in b_hits.iter().enumerate() {
        if hit {
            b_out[b.unit_ids[j] as usize] = true;
        }
    }
    true
}

/// Return `(units in A touching B, units in B touching A)` with inclusive `d <= cutoff`.
pub fn contact_units(
    a: &MoleculeGeometry,
    b: &MoleculeGeometry,
    cutoff: f64,
) -> (HashSet<UnitKey>, HashSet<UnitKey>) {
    let Some((a_hits, b_hits)) = find_contact_hits(
        CoordBox {
            coords: &a.coords,
            lo: a.lo,
            hi: a.hi,
        },
        CoordBox {
            coords: &b.coords,
            lo: b.lo,
            hi: b.hi,
        },
        cutoff,
    ) else {
        return (HashSet::new(), HashSet::new());
    };

    let set_a: HashSet<UnitKey> = a_hits
        .iter()
        .enumerate()
        .filter(|(_, &hit)| hit)
        .map(|(i, _)| a.unit_ids[i].clone())
        .collect();
    let set_b: HashSet<UnitKey> = b_hits
        .iter()
        .enumerate()
        .filter(|(_, &hit)| hit)
        .map(|(j, _)| b.unit_ids[j].clone())
        .collect();

    (set_a, set_b)
}

/// Contact unit sets between two disjoint virtual molecules (lists of member chains).
pub fn virtual_molecule_contacts(
    geometries: &HashMap<String, MoleculeGeometry>,
    left: &[String],
    right: &[String],
    cutoff: f64,
) -> (HashSet<UnitKey>, HashSet<UnitKey>) {
    let mut set_a = HashSet::new();
    let mut set_b = HashSet::new();
    for c1 in left {
        let Some(g1) = geometries.get(c1) else {
            continue;
        };
        for c2 in right {
            let Some(g2) = geometries.get(c2) else {
                continue;
            };
            let (ca, cb) = contact_units(g1, g2, cutoff);
            set_a.extend(ca);
            set_b.extend(cb);
        }
    }
    (set_a, set_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_5a_inclusive_contact() {
        let ka = UnitKey::AtomToken {
            chain: "A".into(),
            token_id: 1,
        };
        let kb = UnitKey::AtomToken {
            chain: "B".into(),
            token_id: 2,
        };
        let a = MoleculeGeometry::from_coords(vec![[0.0, 0.0, 0.0]], vec![ka.clone()]).unwrap();
        let b_in = MoleculeGeometry::from_coords(vec![[5.0, 0.0, 0.0]], vec![kb.clone()]).unwrap();
        let b_out =
            MoleculeGeometry::from_coords(vec![[5.01, 0.0, 0.0]], vec![kb.clone()]).unwrap();

        let (ca, cb) = contact_units(&a, &b_in, 5.0);
        assert!(ca.contains(&ka) && cb.contains(&kb));

        let (ca2, cb2) = contact_units(&a, &b_out, 5.0);
        assert!(ca2.is_empty() && cb2.is_empty());
    }
}
