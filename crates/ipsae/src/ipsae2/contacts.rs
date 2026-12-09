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

/// Return `(units in A touching B, units in B touching A)` with inclusive `d <= cutoff`.
pub fn contact_units(
    a: &MoleculeGeometry,
    b: &MoleculeGeometry,
    cutoff: f64,
) -> (HashSet<UnitKey>, HashSet<UnitKey>) {
    for k in 0..3 {
        if a.hi[k] + cutoff < b.lo[k] || b.hi[k] + cutoff < a.lo[k] {
            return (HashSet::new(), HashSet::new());
        }
    }

    let cutoff_sq = cutoff * cutoff;
    let mut a_hits = vec![false; a.coords.len()];
    let mut b_hits = vec![false; b.coords.len()];
    let mut any_hit = false;

    for (i, ca) in a.coords.iter().enumerate() {
        for (j, cb) in b.coords.iter().enumerate() {
            let dx = ca[0] - cb[0];
            let dy = ca[1] - cb[1];
            let dz = ca[2] - cb[2];
            if dx * dx + dy * dy + dz * dz <= cutoff_sq {
                a_hits[i] = true;
                b_hits[j] = true;
                any_hit = true;
            }
        }
    }

    if !any_hit {
        return (HashSet::new(), HashSet::new());
    }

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
