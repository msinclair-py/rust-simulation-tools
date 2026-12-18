//! Molecular mechanics energy evaluation for a [`Topology`] or subset selection.

use crate::subsystem::{extract_single_subsystem, CovalentCutWarning, SubsystemError};
use rayon::prelude::*;
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;
use rst_mm::{bonded, nonbonded, MmEnergy, MmModel};

/// Evaluate vacuum molecular mechanics energy for `topology` and `coords`.
pub fn compute_mm_energy(topology: &Topology, coords: &[[f64; 3]]) -> MmEnergy {
    MmModel::new(topology).energy(topology, coords)
}

/// Evaluate molecular mechanics energy on `topology` or an optional subset `selection`,
/// returning `(energy, warnings)`.
pub fn compute_mm_energy_subset(
    topology: &Topology,
    coords: &[[f64; 3]],
    selection: Option<&SubsetSelection>,
) -> Result<(MmEnergy, Vec<CovalentCutWarning>), SubsystemError> {
    let sub = extract_single_subsystem(topology, coords, selection)?;
    Ok((compute_mm_energy(&sub.topology, &sub.coords), sub.warnings))
}

/// Partitioned 1-trajectory MM energies (kcal/mol) computed in a single pass
/// over the complex topology.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PartitionedMmEnergy {
    pub complex: f64,
    pub receptor: f64,
    pub ligand: f64,
    pub delta: f64,
}

#[inline]
fn sub3(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Partition complex bonded (bonds, angles, dihedrals) and 1-4 nonbonded terms
/// into `(receptor, ligand)` in a single pass.
///
/// Precondition: no covalent bonds or 1-2/1-3/1-4 exclusions cross between
/// receptor and ligand (`!has_partner_covalent_cuts`).
fn partitioned_bonded_and_14(
    topology: &Topology,
    model: &MmModel,
    coords: &[[f64; 3]],
    is_receptor: &[bool],
    skip_rec: bool,
    skip_lig: bool,
) -> (f64, f64) {
    let mut rec = 0.0;
    let mut lig = 0.0;

    if skip_rec && skip_lig {
        return (0.0, 0.0);
    }

    // Bonds
    let bond_types = topology.bond_types();
    for b in topology.bonds() {
        let in_rec = is_receptor[b.i];
        if (in_rec && skip_rec) || (!in_rec && skip_lig) {
            continue;
        }
        let t = bond_types[b.ty];
        let rij = sub3(&coords[b.i], &coords[b.j]);
        let r = dot3(&rij, &rij).sqrt();
        let dr = r - t.r0;
        let e = t.k * dr * dr;
        if in_rec {
            rec += e;
        } else {
            lig += e;
        }
    }

    // Angles
    let angle_types = topology.angle_types();
    for a in topology.angles() {
        let in_rec = is_receptor[a.i];
        if (in_rec && skip_rec) || (!in_rec && skip_lig) {
            continue;
        }
        let t = angle_types[a.ty];
        let rji = sub3(&coords[a.i], &coords[a.j]);
        let rjk = sub3(&coords[a.k], &coords[a.j]);
        let rji_sq = dot3(&rji, &rji);
        let rjk_sq = dot3(&rjk, &rjk);
        let inv_len = 1.0 / (rji_sq * rjk_sq).sqrt();
        let cos_theta = (dot3(&rji, &rjk) * inv_len).clamp(-1.0, 1.0);
        let dtheta = cos_theta.acos() - t.theta0;
        let e = t.k * dtheta * dtheta;
        if in_rec {
            rec += e;
        } else {
            lig += e;
        }
    }

    // Dihedrals (proper & improper)
    let dih_types = topology.dihedral_types();
    for d in topology.dihedrals() {
        let in_rec = is_receptor[d.i];
        if (in_rec && skip_rec) || (!in_rec && skip_lig) {
            continue;
        }
        let t = dih_types[d.ty];
        let b1 = sub3(&coords[d.j], &coords[d.i]);
        let b2 = sub3(&coords[d.k], &coords[d.j]);
        let b3 = sub3(&coords[d.l], &coords[d.k]);
        let m = cross3(&b1, &b2);
        let n = cross3(&b2, &b3);
        let b2_len = dot3(&b2, &b2).sqrt();
        let y = if b2_len > 0.0 {
            dot3(&cross3(&m, &n), &b2) / b2_len
        } else {
            0.0
        };
        let phi = y.atan2(dot3(&m, &n));
        let e = t.k * (1.0 + (t.periodicity * phi - t.phase).cos());
        if in_rec {
            rec += e;
        } else {
            lig += e;
        }
    }

    // 1-4 pairs
    let q = model.scaled_charges();
    for p in topology.pairs_14() {
        let in_rec = is_receptor[p.i];
        if (in_rec && skip_rec) || (!in_rec && skip_lig) {
            continue;
        }
        let d = nonbonded::delta(&coords[p.i], &coords[p.j], None);
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 < nonbonded::MIN_R2 {
            continue;
        }
        let (a, b) = topology.lj_ab(p.i, p.j);
        let inv_r2 = 1.0 / r2;
        let inv_r6 = inv_r2 * inv_r2 * inv_r2;
        let e_lj = (a * inv_r6 * inv_r6 - b * inv_r6) / p.scnb;
        let e_el = (q[p.i] * q[p.j] / r2.sqrt()) / p.scee;
        if in_rec {
            rec += e_lj + e_el;
        } else {
            lig += e_lj + e_el;
        }
    }

    (rec, lig)
}

/// Per-subsystem inputs needed only when both receptor and ligand contain CMAP terms.
pub(crate) struct SubsystemCmapInput<'a> {
    pub topology: &'a Topology,
    pub model: &'a MmModel,
    pub coords: &'a [[f64; 3]],
}

/// Receptor and ligand CMAP inputs for partitioned single-pass MM evaluation.
pub(crate) struct PartnerCmapInputs<'a> {
    pub receptor: SubsystemCmapInput<'a>,
    pub ligand: SubsystemCmapInput<'a>,
}

/// Evaluate 1-trajectory vacuum MM energy partitioned into receptor, ligand,
/// and receptor–ligand interaction in a single pass over `complex_top`.
///
/// Precondition: no covalent bonds or 1-2/1-3/1-4 exclusions cross between
/// receptor and ligand (`!has_partner_covalent_cuts`).
///
/// When `cached_receptor_mm` (or `cached_ligand_mm`) is `Some(e)`, all
/// intra-receptor (or intra-ligand) bonded, 1-4, and nonbonded terms are
/// skipped and `e` is reused directly.
pub(crate) fn compute_partitioned_mm_energy(
    complex_top: &Topology,
    complex_mm: &MmModel,
    coords: &[[f64; 3]],
    is_receptor: &[bool],
    cached_receptor_mm: Option<f64>,
    cached_ligand_mm: Option<f64>,
    partner_cmap: Option<PartnerCmapInputs<'_>>,
) -> PartitionedMmEnergy {
    let skip_rec = cached_receptor_mm.is_some();
    let skip_lig = cached_ligand_mm.is_some();

    let (mut rec_e, mut lig_e) = partitioned_bonded_and_14(
        complex_top,
        complex_mm,
        coords,
        is_receptor,
        skip_rec,
        skip_lig,
    );

    // CMAP terms (ff19SB): only present when cmaps() is non-empty.
    if !complex_top.cmaps().is_empty() {
        let any_rec_cmap = complex_top.cmaps().iter().any(|c| is_receptor[c.atoms[0]]);
        let any_lig_cmap = complex_top.cmaps().iter().any(|c| !is_receptor[c.atoms[0]]);
        match (any_rec_cmap, any_lig_cmap) {
            (true, false) => {
                if !skip_rec {
                    rec_e += bonded::cmaps(complex_top, complex_mm, coords, None);
                }
            }
            (false, true) => {
                if !skip_lig {
                    lig_e += bonded::cmaps(complex_top, complex_mm, coords, None);
                }
            }
            (true, true) => {
                if let Some(PartnerCmapInputs { receptor, ligand }) = partner_cmap {
                    if !skip_rec {
                        rec_e +=
                            bonded::cmaps(receptor.topology, receptor.model, receptor.coords, None);
                    }
                    if !skip_lig {
                        lig_e += bonded::cmaps(ligand.topology, ligand.model, ligand.coords, None);
                    }
                }
            }
            (false, false) => {}
        }
    }

    // Single-pass nonbonded all-pairs partitioned into (rec, lig, inter).
    let n = coords.len();
    let q = complex_mm.scaled_charges();
    let excluded = complex_mm.excluded();

    let rows: Vec<(f64, f64, f64)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut r_sum = 0.0;
            let mut l_sum = 0.0;
            let mut inter_sum = 0.0;
            let ci = coords[i];
            let qi = q[i];
            let i_rec = is_receptor[i];
            for j in (i + 1)..n {
                let j_rec = is_receptor[j];
                let same = i_rec == j_rec;
                if same {
                    if (i_rec && skip_rec) || (!i_rec && skip_lig) {
                        continue;
                    }
                    if excluded.contains(i, j) {
                        continue;
                    }
                }
                let cj = coords[j];
                let dx = ci[0] - cj[0];
                let dy = ci[1] - cj[1];
                let dz = ci[2] - cj[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < nonbonded::MIN_R2 {
                    continue;
                }
                let (a, b) = complex_top.lj_ab(i, j);
                let inv_r2 = 1.0 / r2;
                let inv_r6 = inv_r2 * inv_r2 * inv_r2;
                let e = (a * inv_r6 * inv_r6 - b * inv_r6) + qi * q[j] / r2.sqrt();
                if !same {
                    inter_sum += e;
                } else if i_rec {
                    r_sum += e;
                } else {
                    l_sum += e;
                }
            }
            (r_sum, l_sum, inter_sum)
        })
        .collect();

    let (rec_nb, lig_nb, inter_nb) = rows
        .iter()
        .fold((0.0, 0.0, 0.0), |(r, l, x), &(rr, rl, rx)| {
            (r + rr, l + rl, x + rx)
        });

    let receptor = cached_receptor_mm.unwrap_or(rec_e + rec_nb);
    let ligand = cached_ligand_mm.unwrap_or(lig_e + lig_nb);
    let delta = inter_nb;
    let complex = receptor + ligand + delta;

    PartitionedMmEnergy {
        complex,
        receptor,
        ligand,
        delta,
    }
}
