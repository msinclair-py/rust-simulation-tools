use rst_core::amber::inpcrd::parse_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::selection::SubsetSelection;
use rst_core::topology::{Atom, Bond, BondType, LjTable, Topology, TopologyBuilder};
use rst_core::trajectory::FrameRange;
use rst_mmpbsa::alanine_scan::{
    compute_alanine_scan, compute_alanine_scan_single_frame, mutate_residue_to_alanine,
    AlanineScanOptions,
};
use rst_mmpbsa::binding::{BindingSpec, TrajectoryFormat, TrajectoryOptions};
use rst_mmpbsa::MmpbsaError;
use std::fmt::Write;
use std::path::{Path, PathBuf};

fn protein_protein_fixture() -> (Topology, Vec<[f64; 3]>) {
    let dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/complexes/protein_protein");
    let top = parse_prmtop(dir.join("complex.prmtop")).expect("parse complex.prmtop");
    let inpcrd = parse_inpcrd(dir.join("complex.inpcrd")).expect("parse complex.inpcrd");
    (top, inpcrd.positions)
}

fn minimal_residue_topology(res_name: &str) -> Topology {
    let mut b = TopologyBuilder::new("minimal");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.9, 0.1)]));
    b.add_bond_type(BondType { k: 300.0, r0: 1.5 });
    b.add_residue(res_name);
    b.add_atom(Atom {
        name: "N".into(),
        amber_type: "N".into(),
        lj_type: 0,
        charge: -0.4,
        atomic_number: 7,
        mass: 14.01,
        radius: 1.55,
        screen: 0.79,
    });
    b.add_atom(Atom {
        name: "CA".into(),
        amber_type: "CX".into(),
        lj_type: 0,
        charge: 0.4,
        atomic_number: 6,
        mass: 12.01,
        radius: 1.70,
        screen: 0.72,
    });
    b.add_bond(Bond { i: 0, j: 1, ty: 0 });
    b.build().unwrap()
}

fn write_mdcrd(path: &Path, frames: &[Vec<[f64; 3]>]) {
    let mut out = String::from("alanine scan test mdcrd\n");
    for frame in frames {
        let flat: Vec<f64> = frame.iter().flat_map(|c| c.iter().copied()).collect();
        for (idx, val) in flat.iter().enumerate() {
            write!(out, "{val:8.3}").unwrap();
            if (idx + 1) % 10 == 0 || idx + 1 == flat.len() {
                out.push('\n');
            }
        }
    }
    std::fs::write(path, out).unwrap();
}

#[test]
fn alanine_scan_rejects_gly_pro_and_ala_cleanly() {
    for label in ["GLY", "PRO", "ALA"] {
        let top = minimal_residue_topology(label);
        let err = mutate_residue_to_alanine(&top, 0)
            .expect_err(&format!("{label} must be rejected by alanine scanning"));
        assert!(
            matches!(err, MmpbsaError::UnsupportedAlanineMutation { .. }),
            "expected UnsupportedAlanineMutation for {label}, got {err:?}"
        );
    }
}

#[test]
fn mutate_residue_to_alanine_truncates_sidechain_and_scales_hb3_to_1_09() {
    let (wt_top, wt_coords) = protein_protein_fixture();
    // Residue 2 is GLU in protein_protein fixture (0=ACE, 1=ALA, 2=GLU, 3=LEU, 4=ASP, 5=PHE, 6=NME, ...)
    let target_res = 2;
    assert_eq!(wt_top.residue_labels()[target_res].trim(), "GLU");

    let mutation =
        mutate_residue_to_alanine(&wt_top, target_res).expect("mutate GLU to ALA should succeed");
    assert_eq!(mutation.topology.residue_labels()[target_res].trim(), "ALA");

    let mut_range = mutation.topology.residue_range(target_res);
    assert_eq!(mut_range.len(), 10, "internal ALA should have 10 atoms");

    // Net charge of neutral ALA residue should be ~0.0
    let ala_charge: f64 = mut_range
        .clone()
        .map(|i| mutation.topology.charges()[i])
        .sum();
    assert!(
        ala_charge.abs() < 1e-4,
        "ALA net charge should be ~0, got {ala_charge}"
    );

    // Coordinate truncation: HB3 must lie along WT CB -> CG unit vector at 1.09 Å
    let mut_coords = mutation
        .transform_coords(&wt_coords)
        .expect("transform_coords");
    assert_eq!(mut_coords.len(), mutation.topology.n_atoms());

    let wt_range = wt_top.residue_range(target_res);
    let wt_cb = wt_range
        .clone()
        .find(|&i| wt_top.atom_names()[i].trim() == "CB")
        .unwrap();
    let wt_cg = wt_range
        .clone()
        .find(|&i| wt_top.atom_names()[i].trim() == "CG")
        .unwrap();
    let mut_cb = mut_range
        .clone()
        .find(|&i| mutation.topology.atom_names()[i].trim() == "CB")
        .unwrap();
    let mut_hb3 = mut_range
        .clone()
        .find(|&i| mutation.topology.atom_names()[i].trim() == "HB3")
        .unwrap();

    let cb = wt_coords[wt_cb];
    let cg = wt_coords[wt_cg];
    let dir = [cg[0] - cb[0], cg[1] - cb[1], cg[2] - cb[2]];
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let expected_hb3 = [
        cb[0] + 1.09 * dir[0] / len,
        cb[1] + 1.09 * dir[1] / len,
        cb[2] + 1.09 * dir[2] / len,
    ];

    for d in 0..3 {
        assert!((mut_coords[mut_cb][d] - cb[d]).abs() < 1e-12);
        assert!(
            (mut_coords[mut_hb3][d] - expected_hb3[d]).abs() < 1e-10,
            "HB3 coord[{d}] = {}, expected {}",
            mut_coords[mut_hb3][d],
            expected_hb3[d]
        );
    }
}

#[test]
fn alanine_scan_single_frame_and_mutant_topology_override() {
    let (wt_top, wt_coords) = protein_protein_fixture();
    let rec_res: Vec<usize> = (0..7).collect();
    let lig_res: Vec<usize> = (7..wt_top.n_residues()).collect();
    let spec = BindingSpec::from_residues(rec_res, lig_res);

    // Mutate GLU (res 2) using automatic template derivation (bare residue index)
    let auto_res = compute_alanine_scan_single_frame(
        &wt_top,
        &wt_coords,
        2usize,
        &spec,
        &AlanineScanOptions::default(),
    )
    .expect("auto alanine scan failed");

    assert_eq!(auto_res.residue_index, 2);
    assert_eq!(auto_res.original_residue, "GLU");
    assert_eq!(auto_res.mutant_residue, "ALA");
    assert!(auto_res.delta_delta_total.is_finite());
    assert!(
        (auto_res.delta_delta_total
            - (auto_res.mutant.mean_delta_total - auto_res.wild_type.mean_delta_total))
            .abs()
            < 1e-12
    );
    // GLU -> ALA removes a charged sidechain interacting with a positively charged ligand,
    // so ΔΔG should be non-trivial.
    assert!(auto_res.delta_delta_total.abs() > 0.1);

    // Explicit mutant_topology override produces identical results
    let derived = mutate_residue_to_alanine(&wt_top, 2).unwrap();
    let override_opts = AlanineScanOptions {
        mutant_topology: Some(&derived.topology),
    };
    let override_res = compute_alanine_scan_single_frame(
        &wt_top,
        &wt_coords,
        SubsetSelection::Residues(vec![2]),
        &spec,
        &override_opts,
    )
    .expect("override alanine scan failed");

    assert!((auto_res.delta_delta_total - override_res.delta_delta_total).abs() < 1e-12);
}

#[test]
fn alanine_scan_trajectory_computes_ddg_over_frames() {
    let (wt_top, wt_coords) = protein_protein_fixture();
    let rec_res: Vec<usize> = (0..7).collect();
    let lig_res: Vec<usize> = (7..wt_top.n_residues()).collect();
    let spec = BindingSpec::from_residues(rec_res, lig_res);

    let frame2: Vec<[f64; 3]> = wt_coords
        .iter()
        .enumerate()
        .map(|(i, c)| {
            if i >= wt_top.residue_range(7).start {
                [c[0] + 0.25, c[1], c[2]]
            } else {
                *c
            }
        })
        .collect();

    let tmp = std::env::temp_dir().join(format!("rst_mmpbsa_alascan_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let mdcrd_path = tmp.join("complex.mdcrd");
    write_mdcrd(&mdcrd_path, &[wt_coords, frame2]);

    let traj = TrajectoryOptions {
        format: TrajectoryFormat::Mdcrd { has_box: false },
        range: FrameRange::default(),
    };

    let res = compute_alanine_scan(
        &wt_top,
        &mdcrd_path,
        SubsetSelection::Residues(vec![2]),
        &spec,
        &traj,
        &AlanineScanOptions::default(),
    )
    .expect("trajectory alanine scan failed");

    let _ = std::fs::remove_dir_all(&tmp);

    assert_eq!(res.wild_type.frames.len(), 2);
    assert_eq!(res.mutant.frames.len(), 2);
    assert!(
        (res.delta_delta_total - (res.mutant.mean_delta_total - res.wild_type.mean_delta_total))
            .abs()
            < 1e-12
    );
    assert!(res.std_delta_delta_total >= 0.0);
    assert!(res.sem_delta_delta_total >= 0.0);
}

#[test]
fn alanine_scan_partner_reuse_matches_full_recomputation_for_receptor_and_ligand() {
    use rst_mmpbsa::binding::BindingModel;

    let (wt_top, wt_coords) = protein_protein_fixture();
    let rec_res: Vec<usize> = (0..7).collect();
    let lig_res: Vec<usize> = (7..wt_top.n_residues()).collect();
    let spec = BindingSpec::from_residues(rec_res, lig_res);

    // Find a mutable ligand residue (not GLY, PRO, ALA, ACE, NME).
    let lig_target = (7..wt_top.n_residues())
        .find(|&r| {
            let lbl = wt_top.residue_labels()[r].trim();
            !matches!(lbl, "GLY" | "PRO" | "ALA" | "ACE" | "NME")
        })
        .expect("protein_protein fixture should have a mutable ligand residue");

    for target_res in [2usize, lig_target] {
        let scan = compute_alanine_scan_single_frame(
            &wt_top,
            &wt_coords,
            target_res,
            &spec,
            &AlanineScanOptions::default(),
        )
        .expect("compute_alanine_scan_single_frame failed");

        let mutation = mutate_residue_to_alanine(&wt_top, target_res).unwrap();
        let mut_coords = mutation.transform_coords(&wt_coords).unwrap();

        let wt_model = BindingModel::new(&wt_top, &spec, Some(&wt_coords)).unwrap();
        let mut_model = BindingModel::new(&mutation.topology, &spec, Some(&mut_coords)).unwrap();
        let ref_wt = wt_model.evaluate_frame(&wt_coords).unwrap();
        let ref_mut = mut_model.evaluate_frame(&mut_coords).unwrap();

        let got_wt = &scan.wild_type.frames[0];
        let got_mut = &scan.mutant.frames[0];

        assert!((got_wt.delta_total - ref_wt.delta_total).abs() < 1e-10);
        assert!((got_mut.complex.mm - ref_mut.complex.mm).abs() < 1e-10);
        assert!((got_mut.receptor.mm - ref_mut.receptor.mm).abs() < 1e-10);
        assert!((got_mut.ligand.mm - ref_mut.ligand.mm).abs() < 1e-10);
        assert!((got_mut.delta_mm - ref_mut.delta_mm).abs() < 1e-10);
        assert!((got_mut.delta_polar - ref_mut.delta_polar).abs() < 1e-10);
        assert!((got_mut.delta_sa - ref_mut.delta_sa).abs() < 1e-10);
        assert!((got_mut.delta_total - ref_mut.delta_total).abs() < 1e-10);
        assert!(
            (scan.delta_delta_total - (ref_mut.delta_total - ref_wt.delta_total)).abs() < 1e-10
        );
    }
}
