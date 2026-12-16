//! Integration tests for opt-in `MinimizeMethod::Lbfgs { history: 20 }` covering
//! vacuum, GB `igb=2`, severe steric clashes, positional restraints, and PBC+PME
//! with OPC 4-point water extra points.

use std::path::PathBuf;

use rst_core::amber::inpcrd::parse_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::pdb::parse_pdb_file;
use rst_core::selection::SubsetSelection;
use rst_core::topology::Topology;
use rst_minimize::{minimize, MinimizeConfig, MinimizeMethod};
use rst_mm::gb::{GbModel, GbParams};

fn fixture_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn load_complex_fixture() -> (Topology, Vec<[f64; 3]>) {
    let top = parse_prmtop(fixture_path(
        "../mmpbsa/tests/fixtures/complexes/protein_protein/complex.prmtop",
    ))
    .unwrap();
    let inpcrd = parse_inpcrd(fixture_path(
        "../mmpbsa/tests/fixtures/complexes/protein_protein/complex.inpcrd",
    ))
    .unwrap();
    (top, inpcrd.positions)
}

#[test]
fn lbfgs_vacuum_converges() {
    let (top, coords) = load_complex_fixture();
    let init = minimize(
        &top,
        &coords,
        None,
        &MinimizeConfig {
            max_cycles: 0,
            sd_cycles: 0,
            ..MinimizeConfig::default()
        },
    )
    .unwrap();

    let res = minimize(
        &top,
        &coords,
        None,
        &MinimizeConfig {
            max_cycles: 1000,
            sd_cycles: 20,
            convergence_rms: 0.1,
            method: MinimizeMethod::Lbfgs { history: 20 },
            ..MinimizeConfig::default()
        },
    )
    .unwrap();

    assert!(res.final_energy.is_finite());
    assert!(
        res.final_energy < init.final_energy - 10.0,
        "expected substantial energy drop: {} -> {}",
        init.final_energy,
        res.final_energy
    );
    assert!(
        res.converged,
        "expected L-BFGS vacuum convergence (rms <= 0.1), got rms={} after {} cycles",
        res.final_rms, res.cycles
    );
}

#[test]
fn lbfgs_gb_igb2_converges() {
    let (top, coords) = load_complex_fixture();
    let gb = GbParams::for_model(GbModel::ObcI);
    let init = minimize(
        &top,
        &coords,
        None,
        &MinimizeConfig {
            max_cycles: 0,
            sd_cycles: 0,
            gb_params: Some(gb.clone()),
            ..MinimizeConfig::default()
        },
    )
    .unwrap();

    let res = minimize(
        &top,
        &coords,
        None,
        &MinimizeConfig {
            max_cycles: 400,
            sd_cycles: 20,
            convergence_rms: 0.2,
            gb_params: Some(gb),
            method: MinimizeMethod::Lbfgs { history: 20 },
            ..MinimizeConfig::default()
        },
    )
    .unwrap();

    assert!(res.final_energy.is_finite());
    assert!(res.energy_components.gb != 0.0);
    assert!(
        res.final_energy < init.final_energy - 10.0,
        "expected substantial GB energy drop: {} -> {}",
        init.final_energy,
        res.final_energy
    );
    assert!(
        res.converged,
        "expected L-BFGS GB igb=2 convergence (rms <= 0.2), got rms={} after {} cycles",
        res.final_rms, res.cycles
    );
}

#[test]
fn lbfgs_severe_steric_clash_is_stable() {
    let (top, coords) = load_complex_fixture();
    // Apply deterministic ±0.25 Å jitter to induce severe bond/steric clashes.
    let mut jittered = coords.clone();
    let mut seed: u64 = 0x517c_c1b7_2722_0a95;
    for pos in &mut jittered {
        for coord in pos.iter_mut() {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 11) as f64) / ((1u64 << 53) as f64); // [0, 1)
            *coord += (u * 2.0 - 1.0) * 0.25;
        }
    }

    let init = minimize(
        &top,
        &jittered,
        None,
        &MinimizeConfig {
            max_cycles: 0,
            sd_cycles: 0,
            ..MinimizeConfig::default()
        },
    )
    .unwrap();

    let res = minimize(
        &top,
        &jittered,
        None,
        &MinimizeConfig {
            max_cycles: 300,
            sd_cycles: 30,
            convergence_rms: 0.5,
            method: MinimizeMethod::Lbfgs { history: 20 },
            ..MinimizeConfig::default()
        },
    )
    .unwrap();

    assert!(res.final_energy.is_finite());
    assert!(res.final_rms.is_finite());
    assert!(
        res.final_energy < init.final_energy - 100.0,
        "expected severe clash relaxation: {} -> {}",
        init.final_energy,
        res.final_energy
    );
    assert!(
        res.final_rms < init.final_rms * 0.1,
        "expected large RMS drop: {} -> {}",
        init.final_rms,
        res.final_rms
    );
}

#[test]
fn lbfgs_respects_positional_restraints() {
    let (top, coords) = load_complex_fixture();
    let restrained_atoms: Vec<usize> = (0..20).collect();

    let res = minimize(
        &top,
        &coords,
        None,
        &MinimizeConfig {
            max_cycles: 150,
            sd_cycles: 15,
            convergence_rms: 0.1,
            restraints: Some(SubsetSelection::Atoms(restrained_atoms.clone())),
            restraint_weight: 50.0,
            method: MinimizeMethod::Lbfgs { history: 20 },
            ..MinimizeConfig::default()
        },
    )
    .unwrap();

    assert!(res.final_energy.is_finite());
    assert!(res.energy_components.restraint >= 0.0);

    let max_disp = restrained_atoms
        .iter()
        .map(|&i| {
            let dx = res.positions[i][0] - coords[i][0];
            let dy = res.positions[i][1] - coords[i][1];
            let dz = res.positions[i][2] - coords[i][2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        })
        .fold(0.0_f64, f64::max);

    assert!(
        max_disp < 0.25,
        "strongly restrained atoms displaced too far: max_disp={max_disp:.4} Å"
    );
}

#[test]
fn lbfgs_pbc_pme_opc_water_stays_stable_and_preserves_extra_points() {
    let top = parse_prmtop(fixture_path(
        "../tleap/tests/fixtures/solvated_peptide/reference.prmtop",
    ))
    .unwrap();
    let pdb = parse_pdb_file(&fixture_path(
        "../tleap/tests/fixtures/solvated_peptide/solvated.pdb",
    ))
    .unwrap();
    let coords: Vec<[f64; 3]> = pdb.atoms.iter().map(|a| a.position).collect();
    assert_eq!(coords.len(), top.n_atoms());

    // Confirm this fixture actually has 4-point OPC water extra points.
    let z = top.atomic_numbers();
    let masses = top.masses();
    let n_ep = (0..top.n_atoms())
        .filter(|&i| z[i] == 0 && masses[i] == 0.0)
        .count();
    assert!(n_ep > 0, "expected OPC extra points in solvated_peptide");

    let (mut min_c, mut max_c) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &coords {
        for k in 0..3 {
            min_c[k] = min_c[k].min(p[k]);
            max_c[k] = max_c[k].max(p[k]);
        }
    }
    let box_dims = [
        (max_c[0] - min_c[0]).max(22.0) + 2.0,
        (max_c[1] - min_c[1]).max(22.0) + 2.0,
        (max_c[2] - min_c[2]).max(22.0) + 2.0,
    ];

    let init = minimize(
        &top,
        &coords,
        Some(box_dims),
        &MinimizeConfig {
            max_cycles: 0,
            sd_cycles: 0,
            cutoff: 8.0,
            ..MinimizeConfig::default()
        },
    )
    .unwrap();

    let res = minimize(
        &top,
        &coords,
        Some(box_dims),
        &MinimizeConfig {
            max_cycles: 40,
            sd_cycles: 10,
            convergence_rms: 1e-4,
            cutoff: 8.0,
            method: MinimizeMethod::Lbfgs { history: 20 },
            ..MinimizeConfig::default()
        },
    )
    .unwrap();

    assert!(res.final_energy.is_finite());
    assert!(res.final_rms.is_finite());
    assert!(
        res.final_energy < init.final_energy,
        "L-BFGS on OPC PBC+PME should lower energy without diverging: {} -> {}",
        init.final_energy,
        res.final_energy
    );

    // Verify every 4-point water extra point stayed locked to its O-H1-H2 bisector frame.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); top.n_atoms()];
    for b in top.bonds() {
        adj[b.i].push(b.j);
        adj[b.j].push(b.i);
    }
    let bond_types = top.bond_types();
    let mut max_ep_drift = 0.0_f64;
    for b in top.bonds() {
        let (o, ep) = if z[b.j] == 0 && masses[b.j] == 0.0 {
            (b.i, b.j)
        } else if z[b.i] == 0 && masses[b.i] == 0.0 {
            (b.j, b.i)
        } else {
            continue;
        };
        let r0 = bond_types[b.ty].r0;
        let hs: Vec<usize> = adj[o]
            .iter()
            .copied()
            .filter(|&nb| nb != ep && z[nb] == 1)
            .collect();
        if hs.len() == 2 && r0 > 0.0 {
            let po = res.positions[o];
            let ph1 = res.positions[hs[0]];
            let ph2 = res.positions[hs[1]];
            let bx = (ph1[0] - po[0]) + (ph2[0] - po[0]);
            let by = (ph1[1] - po[1]) + (ph2[1] - po[1]);
            let bz = (ph1[2] - po[2]) + (ph2[2] - po[2]);
            let norm = (bx * bx + by * by + bz * bz).sqrt();
            let s = r0 / norm;
            let expected = [po[0] + bx * s, po[1] + by * s, po[2] + bz * s];
            let actual = res.positions[ep];
            let drift = ((actual[0] - expected[0]).powi(2)
                + (actual[1] - expected[1]).powi(2)
                + (actual[2] - expected[2]).powi(2))
            .sqrt();
            max_ep_drift = max_ep_drift.max(drift);
        }
    }
    assert!(
        max_ep_drift < 1e-12,
        "OPC extra point drifted from bisector frame by {max_ep_drift:.3e} Å"
    );
}
