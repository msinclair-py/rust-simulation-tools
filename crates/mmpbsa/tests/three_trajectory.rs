use rst_core::topology::{Atom, Bond, BondType, LjTable, Topology, TopologyBuilder};
use rst_core::trajectory::FrameRange;
use rst_mmpbsa::binding::{
    compute_binding_energy, compute_binding_energy_three_trajectory, BindingSpec, SolvationMethod,
    SubsystemTrajectoryInput, ThreeTrajectorySpec, TrajectoryFormat, TrajectoryOptions,
};
use rst_mmpbsa::gb_energy::GbParams;
use rst_mmpbsa::sa_energy::SaParams;
use std::fmt::Write;
use std::path::Path;

fn dimer_topologies() -> (Topology, Topology, Topology) {
    let build_one = |title: &str, atoms: &[(&str, f64, f64, usize)], has_second_res: bool| {
        let mut b = TopologyBuilder::new(title);
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[
            (1.90, 0.10),
            (1.50, 0.15),
        ]));
        b.add_bond_type(BondType { k: 300.0, r0: 1.5 });
        b.add_residue("REC");
        for (idx, &(name, charge, radius, lj_type)) in atoms.iter().enumerate() {
            if has_second_res && idx == 2 {
                b.add_residue("LIG");
            }
            b.add_atom(Atom {
                name: name.into(),
                amber_type: name.into(),
                lj_type,
                charge,
                atomic_number: 6,
                mass: 12.01,
                radius,
                screen: 0.8,
            });
        }
        b.add_bond(Bond { i: 0, j: 1, ty: 0 });
        if has_second_res {
            b.add_bond(Bond { i: 2, j: 3, ty: 0 });
        }
        b.build().unwrap()
    };

    let rec_atoms = [("CA", 0.30, 1.70, 0), ("O", -0.30, 1.50, 1)];
    let lig_atoms = [("C1", 0.40, 1.70, 0), ("O1", -0.40, 1.50, 1)];
    let mut com_atoms = Vec::new();
    com_atoms.extend_from_slice(&rec_atoms);
    com_atoms.extend_from_slice(&lig_atoms);

    (
        build_one("complex", &com_atoms, true),
        build_one("receptor", &rec_atoms, false),
        build_one("ligand", &lig_atoms, false),
    )
}

fn write_mdcrd(path: &Path, frames: &[Vec<[f64; 3]>]) {
    let mut out = String::from("three-trajectory test mdcrd\n");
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
fn three_trajectory_supports_differing_frame_counts_and_propagates_variance() {
    let (com_top, rec_top, lig_top) = dimer_topologies();

    // 4 complex frames, 3 receptor frames (with slightly stretched bond so bonded MM does not cancel),
    // 2 ligand frames.
    let com_frames = vec![
        vec![
            [0.0, 0.0, 0.0],
            [1.50, 0.0, 0.0],
            [4.2, 0.0, 0.0],
            [5.70, 0.0, 0.0],
        ],
        vec![
            [0.0, 0.0, 0.0],
            [1.55, 0.0, 0.0],
            [4.3, 0.0, 0.0],
            [5.80, 0.0, 0.0],
        ],
        vec![
            [0.0, 0.0, 0.0],
            [1.48, 0.0, 0.0],
            [4.1, 0.0, 0.0],
            [5.62, 0.0, 0.0],
        ],
        vec![
            [0.0, 0.0, 0.0],
            [1.52, 0.0, 0.0],
            [4.4, 0.0, 0.0],
            [5.91, 0.0, 0.0],
        ],
    ];
    let rec_frames = vec![
        vec![[0.0, 0.0, 0.0], [1.65, 0.0, 0.0]],
        vec![[0.0, 0.0, 0.0], [1.70, 0.0, 0.0]],
        vec![[0.0, 0.0, 0.0], [1.60, 0.0, 0.0]],
    ];
    let lig_frames = vec![
        vec![[0.0, 0.0, 0.0], [1.45, 0.0, 0.0]],
        vec![[0.0, 0.0, 0.0], [1.55, 0.0, 0.0]],
    ];

    let tmp = std::env::temp_dir().join(format!("rst_mmpbsa_3traj_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let com_path = tmp.join("complex.mdcrd");
    let rec_path = tmp.join("receptor.mdcrd");
    let lig_path = tmp.join("ligand.mdcrd");
    write_mdcrd(&com_path, &com_frames);
    write_mdcrd(&rec_path, &rec_frames);
    write_mdcrd(&lig_path, &lig_frames);

    let traj = TrajectoryOptions {
        format: TrajectoryFormat::Mdcrd { has_box: false },
        range: FrameRange::default(),
    };
    let spec = ThreeTrajectorySpec {
        solvation_method: SolvationMethod::GB(GbParams::default()),
        sa_params: SaParams::default(),
    };

    let result = compute_binding_energy_three_trajectory(
        &SubsystemTrajectoryInput::new(&com_top, &com_path, traj.clone()),
        &SubsystemTrajectoryInput::new(&rec_top, &rec_path, traj.clone()),
        &SubsystemTrajectoryInput::new(&lig_top, &lig_path, traj),
        &spec,
    )
    .expect("3-trajectory calculation failed");

    let _ = std::fs::remove_dir_all(&tmp);

    assert_eq!(result.complex.frames.len(), 4);
    assert_eq!(result.receptor.frames.len(), 3);
    assert_eq!(result.ligand.frames.len(), 2);

    // Ensemble-mean differences
    assert!(
        (result.mean_delta_mm
            - (result.complex.mean_mm - result.receptor.mean_mm - result.ligand.mean_mm))
            .abs()
            < 1e-12
    );
    assert!(
        (result.mean_delta_polar
            - (result.complex.mean_polar - result.receptor.mean_polar - result.ligand.mean_polar))
            .abs()
            < 1e-12
    );
    assert!(
        (result.mean_delta_sa
            - (result.complex.mean_sa - result.receptor.mean_sa - result.ligand.mean_sa))
            .abs()
            < 1e-12
    );
    assert!(
        (result.mean_delta_total
            - (result.complex.mean_total - result.receptor.mean_total - result.ligand.mean_total))
            .abs()
            < 1e-12
    );

    // Independent variance propagation: sigma_delta^2 = sigma_c^2 + sigma_r^2 + sigma_l^2
    let expected_std_total = (result.complex.std_total.powi(2)
        + result.receptor.std_total.powi(2)
        + result.ligand.std_total.powi(2))
    .sqrt();
    let expected_sem_total = (result.complex.sem_total.powi(2)
        + result.receptor.sem_total.powi(2)
        + result.ligand.sem_total.powi(2))
    .sqrt();

    assert!(result.std_delta_total > 0.0);
    assert!((result.std_delta_total - expected_std_total).abs() < 1e-12);
    assert!((result.sem_delta_total - expected_sem_total).abs() < 1e-12);
}

#[test]
fn three_trajectory_matches_one_trajectory_means_when_given_identical_sliced_frames() {
    let (com_top, rec_top, lig_top) = dimer_topologies();

    let com_frames = vec![
        vec![
            [0.0, 0.0, 0.0],
            [1.50, 0.0, 0.0],
            [4.2, 0.0, 0.0],
            [5.70, 0.0, 0.0],
        ],
        vec![
            [0.0, 0.0, 0.0],
            [1.52, 0.0, 0.0],
            [4.5, 0.0, 0.0],
            [6.01, 0.0, 0.0],
        ],
        vec![
            [0.0, 0.0, 0.0],
            [1.49, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [5.50, 0.0, 0.0],
        ],
    ];
    let rec_frames: Vec<Vec<[f64; 3]>> = com_frames.iter().map(|f| f[0..2].to_vec()).collect();
    let lig_frames: Vec<Vec<[f64; 3]>> = com_frames.iter().map(|f| f[2..4].to_vec()).collect();

    let tmp = std::env::temp_dir().join(format!("rst_mmpbsa_3traj_eq_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let com_path = tmp.join("complex.mdcrd");
    let rec_path = tmp.join("receptor.mdcrd");
    let lig_path = tmp.join("ligand.mdcrd");
    write_mdcrd(&com_path, &com_frames);
    write_mdcrd(&rec_path, &rec_frames);
    write_mdcrd(&lig_path, &lig_frames);

    let traj = TrajectoryOptions {
        format: TrajectoryFormat::Mdcrd { has_box: false },
        range: FrameRange::default(),
    };

    let one_traj = compute_binding_energy(
        &com_top,
        &com_path,
        &BindingSpec::from_residues(vec![0], vec![1]),
        &traj,
    )
    .expect("1-trajectory failed");

    let three_traj = compute_binding_energy_three_trajectory(
        &SubsystemTrajectoryInput::new(&com_top, &com_path, traj.clone()),
        &SubsystemTrajectoryInput::new(&rec_top, &rec_path, traj.clone()),
        &SubsystemTrajectoryInput::new(&lig_top, &lig_path, traj),
        &ThreeTrajectorySpec::default(),
    )
    .expect("3-trajectory failed");

    let _ = std::fs::remove_dir_all(&tmp);

    assert!((three_traj.mean_delta_mm - one_traj.mean_delta_mm).abs() < 1e-10);
    assert!((three_traj.mean_delta_polar - one_traj.mean_delta_polar).abs() < 1e-10);
    assert!((three_traj.mean_delta_sa - one_traj.mean_delta_sa).abs() < 1e-10);
    assert!((three_traj.mean_delta_total - one_traj.mean_delta_total).abs() < 1e-10);
}
