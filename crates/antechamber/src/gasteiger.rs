//! Gasteiger electronegativity equalization charges.
//!
//! Iterative charge equalization based on electronegativity parameters.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::data;
use crate::molecule::AcMolecule;

/// Gasteiger parameters for one atom type.
#[derive(Debug, Clone, Copy)]
struct GasParam {
    /// Electronegativity coefficient a.
    a: f64,
    /// Electronegativity coefficient b.
    b: f64,
    /// Electronegativity coefficient c.
    c: f64,
    /// Total electronegativity d = a + b + c.
    d: f64,
    /// Formal charge for this type.
    formal_charge: f64,
}

struct GasParamTable {
    by_type: HashMap<String, GasParam>,
    fallback: GasParam,
}

/// Cached `GASPARM.DAT` parameters.
fn gasteiger_params() -> &'static GasParamTable {
    static TABLE: OnceLock<GasParamTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut by_type = HashMap::new();
        let mut first: Option<GasParam> = None;

        for line in data::GASPARM.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let (Some(tag), Some(name), Some(sa), Some(sb), Some(sc), Some(sd), Some(sf)) = (
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
            ) else {
                continue;
            };
            if tag != "GASPARM" {
                continue;
            }
            let param = GasParam {
                a: sa.parse().unwrap_or(0.0),
                b: sb.parse().unwrap_or(0.0),
                c: sc.parse().unwrap_or(0.0),
                d: sd.parse().unwrap_or(0.0),
                formal_charge: sf.parse().unwrap_or(0.0),
            };
            if first.is_none() {
                first = Some(param);
            }
            by_type.entry(name.to_string()).or_insert(param);
        }

        let fallback = by_type
            .get("h")
            .copied()
            .or(first)
            .expect("embedded GASPARM.DAT must contain at least one entry");
        GasParamTable { by_type, fallback }
    })
}

/// Map a GAFF2 type to a static Gasteiger parameter type key.
fn gaff2_to_gasteiger(_gaff2_type: &str, atomic_number: u8, degree: usize) -> &'static str {
    match atomic_number {
        1 => "h",
        6 => match degree {
            4 => "c3",
            3 => "c2",
            2 => "c1",
            _ => "c3",
        },
        7 => match degree {
            4 => "n4",
            3 => "n3",
            2 => "n2",
            1 => "n1",
            _ => "n3",
        },
        8 => match degree {
            1 => "o2",
            _ => "o3",
        },
        9 => "f",
        15 => "p",
        16 => match degree {
            1 => "s2",
            _ => "s3",
        },
        17 => "cl",
        35 => "br",
        53 => "i",
        _ => "c3",
    }
}

/// Compute Gasteiger charges for all atoms.
///
/// Iterative electronegativity equalization:
/// 1. chi_i = a_i + b_i * q_i + c_i * q_i^2
/// 2. Transfer charge along bonds based on electronegativity differences
/// 3. Dampen by factor 0.5^iteration
pub fn compute_gasteiger_charges(mol: &mut AcMolecule) -> Result<(), String> {
    let table = gasteiger_params();
    let n = mol.atoms.len();

    // Resolve parameters for each atom without String allocations.
    let atom_params: Vec<GasParam> = mol
        .atoms
        .iter()
        .map(|a| {
            let key = gaff2_to_gasteiger(&a.gaff2_type, a.atomic_number, a.degree);
            table.by_type.get(key).copied().unwrap_or(table.fallback)
        })
        .collect();

    // Initialize charges
    let mut charges: Vec<f64> = atom_params.iter().map(|p| p.formal_charge).collect();
    let mut chi = vec![0.0_f64; n];

    // Iterate
    let max_iter = 6;
    for iter in 0..max_iter {
        let damping = 0.5_f64.powi(iter + 1);

        // Compute electronegativity for each atom
        for i in 0..n {
            let p = atom_params[i];
            let q = charges[i];
            chi[i] = p.a + p.b * q + p.c * q * q;
        }

        // Transfer charge along each bond
        for bond in &mol.bonds {
            let a1 = bond.atom1;
            let a2 = bond.atom2;

            // Charge flows from lower electronegativity to higher
            let chi_diff = chi[a1] - chi[a2];

            // The denominator uses the maximum of the two total electronegativities
            let denom = if chi_diff > 0.0 {
                atom_params[a2].d
            } else {
                atom_params[a1].d
            };

            if denom.abs() < 1.0e-10 {
                continue;
            }

            let transfer = chi_diff / denom * damping;
            charges[a1] -= transfer;
            charges[a2] += transfer;
        }
    }

    // Store charges
    for i in 0..n {
        mol.atoms[i].charge = charges[i];
    }

    Ok(())
}
