//! AM1-BCC charge correction.
//!
//! Computes AM1 Mulliken charges, then applies bond charge corrections
//! from BCCPARM.DAT to get AM1-BCC charges.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::data;
use crate::molecule::{AcMolecule, BondOrder};

/// Cached `BCCPARM.DAT` lookup table keyed by `(type1, type2, bond_order)`.
fn bcc_param_table() -> &'static HashMap<(u32, u32, u8), f64> {
    static TABLE: OnceLock<HashMap<(u32, u32, u8), f64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut map = HashMap::new();
        for line in data::BCCPARM.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let (Some(_idx), Some(t1), Some(t2), Some(bo), Some(corr)) = (
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
            ) else {
                continue;
            };
            let (Ok(type1), Ok(type2), Ok(bond_order), Ok(correction)) = (
                t1.parse::<u32>(),
                t2.parse::<u32>(),
                bo.parse::<u8>(),
                corr.parse::<f64>(),
            ) else {
                continue;
            };
            // Preserve first-entry-wins semantics of the original linear scan.
            map.entry((type1, type2, bond_order)).or_insert(correction);
        }
        map
    })
}

/// Look up BCC correction for a bond in O(1).
fn lookup_correction(
    table: &HashMap<(u32, u32, u8), f64>,
    type1: u32,
    type2: u32,
    bond_order: u8,
) -> f64 {
    if let Some(&corr) = table.get(&(type1, type2, bond_order)) {
        return corr;
    }
    if let Some(&corr) = table.get(&(type2, type1, bond_order)) {
        return -corr;
    }
    0.0
}

/// Bond order to BCC bond order code.
fn bond_order_to_code(order: &BondOrder) -> u8 {
    match order {
        BondOrder::Single => 1,
        BondOrder::Double => 2,
        BondOrder::Triple => 3,
        BondOrder::Aromatic => 7,
        BondOrder::Amide => 1,
        BondOrder::Deloc => 9,
    }
}

/// Compute AM1-BCC charges.
///
/// 1. Compute AM1 Mulliken charges using rst-am1 (with L-BFGS geometry
///    optimization when `optimize_geometry` is `true`, matching `sqm`, while
///    preserving `mol.atoms[*].position`).
/// 2. Apply bond charge corrections from BCCPARM.DAT.
pub fn compute_am1bcc_charges(
    mol: &mut AcMolecule,
    net_charge: i32,
    optimize_geometry: bool,
) -> Result<(), String> {
    // Gather atomic numbers and coordinates
    let atomic_numbers: Vec<u8> = mol.atoms.iter().map(|a| a.atomic_number).collect();
    let coords: Vec<[f64; 3]> = mol.atoms.iter().map(|a| a.position).collect();

    // Compute AM1 Mulliken charges (optionally after AM1 geometry optimization)
    let am1_charges = if optimize_geometry {
        let opt = rst_am1::optimize_am1_geometry(&atomic_numbers, &coords, net_charge, None)?;
        opt.scf.charges
    } else {
        rst_am1::compute_am1_charges(&atomic_numbers, &coords, net_charge)?
    };

    // Apply charges
    for (i, &q) in am1_charges.iter().enumerate() {
        mol.atoms[i].charge = q;
    }

    // Look up cached BCC correction parameters
    let bcc_table = bcc_param_table();

    // Apply bond charge corrections
    for bond in &mol.bonds {
        let type1 = mol.atoms[bond.atom1].bcc_type;
        let type2 = mol.atoms[bond.atom2].bcc_type;
        let bo_code = bond_order_to_code(&bond.order);

        let correction = lookup_correction(bcc_table, type1, type2, bo_code);

        if correction.abs() > 1.0e-10 {
            mol.atoms[bond.atom1].charge += correction;
            mol.atoms[bond.atom2].charge -= correction;
        }
    }

    Ok(())
}
