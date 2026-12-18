use rst_core::selection::SubsetSelection;
use rst_core::topology::{Atom, Bond, BondType, LjTable, Topology, TopologyBuilder};
use rst_core::trajectory::FrameRange;
use rst_mmpbsa::binding::{
    compute_binding_energy, compute_binding_energy_single_frame, BindingModel, BindingSpec,
    SolvationMethod, TrajectoryFormat, TrajectoryOptions,
};
use rst_mmpbsa::decomposition::decompose_binding_energy_selections;
use rst_mmpbsa::gb_energy::GbParams;
use rst_mmpbsa::pb_energy::PbParams;
use rst_mmpbsa::sa_energy::SaParams;

/// Small solvated complex fixture:
/// - Res 0: "ALA" (2 atoms) — receptor
/// - Res 1: "LIG" (2 atoms) — ligand
/// - Res 2: "WAT" (3 atoms) — explicit water (stripped)
fn solvated_dimer_fixture() -> (Topology, Vec<[f64; 3]>) {
    let mut b = TopologyBuilder::new("solvated dimer");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[
        (1.90, 0.10), // 0: heavy atom
        (1.20, 0.02), // 1: hydrogen
    ]));
    b.add_bond_type(BondType { k: 300.0, r0: 1.5 });
    b.add_bond_type(BondType {
        k: 553.0,
        r0: 0.9572,
    });

    let mut coords = Vec::new();
    let mut add = |b: &mut TopologyBuilder,
                   name: &str,
                   lj_type: usize,
                   charge: f64,
                   z: i32,
                   mass: f64,
                   radius: f64,
                   pos: [f64; 3]| {
        b.add_atom(Atom {
            name: name.into(),
            amber_type: name.into(),
            lj_type,
            charge,
            atomic_number: z,
            mass,
            radius,
            screen: 0.8,
        });
        coords.push(pos);
    };

    // Res 0: ALA (atoms 0, 1)
    b.add_residue("ALA");
    add(&mut b, "CA", 0, 0.30, 6, 12.01, 1.70, [0.0, 0.0, 0.0]);
    add(&mut b, "O", 0, -0.30, 8, 16.00, 1.50, [1.5, 0.0, 0.0]);
    b.add_bond(Bond { i: 0, j: 1, ty: 0 });

    // Res 1: LIG (atoms 2, 3)
    b.add_residue("LIG");
    add(&mut b, "C1", 0, 0.40, 6, 12.01, 1.70, [4.2, 0.0, 0.0]);
    add(&mut b, "O1", 0, -0.40, 8, 16.00, 1.50, [5.7, 0.0, 0.0]);
    b.add_bond(Bond { i: 2, j: 3, ty: 0 });

    // Res 2: WAT (atoms 4, 5, 6)
    b.add_residue("WAT");
    add(&mut b, "O", 0, -0.834, 8, 16.00, 1.50, [2.8, 0.0, 2.5]);
    add(&mut b, "H1", 1, 0.417, 1, 1.008, 1.20, [3.4, 0.6, 2.5]);
    add(&mut b, "H2", 1, 0.417, 1, 1.008, 1.20, [2.2, 0.6, 2.5]);
    b.add_bond(Bond { i: 4, j: 5, ty: 1 });
    b.add_bond(Bond { i: 4, j: 6, ty: 1 });

    (b.build().unwrap(), coords)
}

#[test]
fn binding_model_owns_stripped_topologies_and_evaluates_single_frame() {
    let (top, coords) = solvated_dimer_fixture();
    let spec = BindingSpec {
        receptor: SubsetSelection::Residues(vec![0, 2]),
        ligand: SubsetSelection::Residues(vec![1]),
        allow_covalent_cuts: false,
        solvation_method: SolvationMethod::GB(GbParams::default()),
        sa_params: SaParams::default(),
    };

    let model = BindingModel::new(&top, &spec, Some(&coords)).expect("BindingModel::new failed");

    // Stripped complex owns only solute atoms (ALA + LIG = 4 atoms)
    assert_eq!(model.complex_topology().n_atoms(), 4);
    assert_eq!(model.receptor_topology().n_atoms(), 2);
    assert_eq!(model.ligand_topology().n_atoms(), 2);
    assert!(model.warnings().is_empty());

    let frame = model
        .evaluate_frame(&coords)
        .expect("evaluate_frame failed");
    let via_free_fn = compute_binding_energy_single_frame(&top, &coords, &spec)
        .expect("compute_binding_energy_single_frame failed");

    assert!((frame.delta_mm - via_free_fn.delta_mm).abs() < 1e-12);
    assert!((frame.delta_polar - via_free_fn.delta_polar).abs() < 1e-12);
    assert!((frame.delta_sa - via_free_fn.delta_sa).abs() < 1e-12);
    assert!((frame.delta_total - via_free_fn.delta_total).abs() < 1e-12);

    // Pre-sliced complex coordinates (4 atoms) are also accepted directly
    let complex_coords = &coords[..4];
    let frame_presliced = model
        .evaluate_frame(complex_coords)
        .expect("evaluate_frame on pre-sliced coords failed");
    assert!((frame_presliced.delta_total - frame.delta_total).abs() < 1e-12);
}

fn write_multi_frame_mdcrd(path: &std::path::Path, frames: &[Vec<[f64; 3]>]) {
    use std::fmt::Write;
    let mut out = String::from("synthetic multi-frame mdcrd\n");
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
fn binding_model_evaluates_trajectory_matching_per_frame_results() {
    let (top, base_coords) = solvated_dimer_fixture();
    let frame0 = base_coords.clone();
    let mut frame1 = base_coords.clone();
    frame1[2][0] += 0.25;
    frame1[3][0] += 0.25;
    let mut frame2 = base_coords.clone();
    frame2[2][0] += 0.50;
    frame2[3][0] += 0.50;
    let all_frames = vec![frame0, frame1, frame2];

    let traj_path = std::env::temp_dir().join(format!(
        "rst_mmpbsa_binding_model_traj_{}.mdcrd",
        std::process::id()
    ));
    write_multi_frame_mdcrd(&traj_path, &all_frames);

    let spec = BindingSpec {
        receptor: SubsetSelection::Residues(vec![0, 2]),
        ligand: SubsetSelection::Residues(vec![1]),
        allow_covalent_cuts: false,
        solvation_method: SolvationMethod::GB(GbParams::default()),
        sa_params: SaParams::default(),
    };
    let traj_opts = TrajectoryOptions {
        format: TrajectoryFormat::Mdcrd { has_box: false },
        range: FrameRange::default(),
    };

    let model = BindingModel::new(&top, &spec, None).expect("BindingModel::new failed");
    let traj_res = model
        .evaluate_trajectory(&traj_path, &traj_opts)
        .expect("evaluate_trajectory failed");
    let free_res = compute_binding_energy(&top, &traj_path, &spec, &traj_opts)
        .expect("compute_binding_energy failed");
    let _ = std::fs::remove_file(&traj_path);

    assert_eq!(traj_res.frames.len(), 3);
    assert_eq!(
        traj_res.last_frame_coords.len(),
        model.complex_topology().n_atoms()
    );

    for (i, coords) in all_frames.iter().enumerate() {
        let single = model.evaluate_frame(coords).unwrap();
        assert!((traj_res.frames[i].delta_total - single.delta_total).abs() < 1e-12);
        assert!((traj_res.frames[i].delta_sa - single.delta_sa).abs() < 1e-12);
    }
    assert!((traj_res.mean_delta_total - free_res.mean_delta_total).abs() < 1e-12);
    assert!((traj_res.std_delta_total - free_res.std_delta_total).abs() < 1e-12);
}

#[test]
fn binding_model_decomposes_gb_frame_and_matches_free_function() {
    let (top, coords) = solvated_dimer_fixture();
    let gb_params = GbParams::default();
    let sa_params = SaParams::default();
    let spec = BindingSpec {
        receptor: SubsetSelection::Residues(vec![0, 2]),
        ligand: SubsetSelection::Residues(vec![1]),
        allow_covalent_cuts: false,
        solvation_method: SolvationMethod::GB(gb_params.clone()),
        sa_params: sa_params.clone(),
    };

    let model = BindingModel::new(&top, &spec, Some(&coords)).expect("BindingModel::new failed");
    let frame = model
        .evaluate_frame(&coords)
        .expect("evaluate_frame failed");
    let decomp = model
        .decompose_frame(&coords)
        .expect("decompose_frame failed");
    let via_free = decompose_binding_energy_selections(
        &top,
        &coords,
        &spec.receptor,
        &spec.ligand,
        &gb_params,
        &sa_params,
        false,
    )
    .expect("decompose_binding_energy_selections failed");

    assert_eq!(decomp.receptor_residues.len(), 1);
    assert_eq!(decomp.receptor_residues[0].residue_index, 0);
    assert_eq!(decomp.receptor_residues[0].residue_label, "ALA");
    assert_eq!(decomp.ligand_residues.len(), 1);
    assert_eq!(decomp.ligand_residues[0].residue_index, 1);
    assert_eq!(decomp.ligand_residues[0].residue_label, "LIG");

    let all: Vec<_> = decomp
        .receptor_residues
        .iter()
        .chain(decomp.ligand_residues.iter())
        .collect();
    let sum_mm: f64 = all.iter().map(|r| r.vdw + r.elec).sum();
    let sum_polar: f64 = all.iter().map(|r| r.polar).sum();
    let sum_sa: f64 = all.iter().map(|r| r.sa).sum();

    assert!((sum_mm - frame.delta_mm).abs() < 1e-10);
    assert!((sum_polar - frame.delta_polar).abs() < 1e-10);
    assert!((sum_sa - frame.delta_sa).abs() < 1e-10);

    assert!(
        (decomp.receptor_residues[0].total() - via_free.receptor_residues[0].total()).abs() < 1e-12
    );
    assert!(
        (decomp.ligand_residues[0].total() - via_free.ligand_residues[0].total()).abs() < 1e-12
    );

    // Pre-sliced complex coordinates also work
    let decomp_presliced = model
        .decompose_frame(&coords[..4])
        .expect("decompose_frame on pre-sliced coords failed");
    assert!(
        (decomp_presliced.receptor_residues[0].total() - decomp.receptor_residues[0].total()).abs()
            < 1e-12
    );
}

#[test]
fn binding_model_decompose_frame_supports_pb_and_conserves_total_energy() {
    let (top, coords) = solvated_dimer_fixture();
    let pb_params = PbParams {
        grid_spacing: 0.5,
        grid_buffer: 6.0,
        fillratio: 0.0,
        tolerance: 1e-6,
        ..PbParams::default()
    };
    let spec = BindingSpec {
        receptor: SubsetSelection::Residues(vec![0]),
        ligand: SubsetSelection::Residues(vec![1]),
        allow_covalent_cuts: false,
        solvation_method: SolvationMethod::PB(pb_params.clone()),
        sa_params: SaParams::default(),
    };

    let model = BindingModel::new(&top, &spec, Some(&coords)).expect("BindingModel::new failed");
    let frame = model
        .evaluate_frame(&coords)
        .expect("PB evaluate_frame failed");
    let decomp = model
        .decompose_frame(&coords)
        .expect("PB BindingModel::decompose_frame should succeed");

    assert_eq!(decomp.receptor_residues.len(), 1);
    assert_eq!(decomp.ligand_residues.len(), 1);

    let all_res: Vec<_> = decomp
        .receptor_residues
        .iter()
        .chain(decomp.ligand_residues.iter())
        .collect();
    let sum_polar: f64 = all_res.iter().map(|r| r.polar).sum();
    let sum_sa: f64 = all_res.iter().map(|r| r.sa).sum();
    let sum_mm: f64 = all_res.iter().map(|r| r.vdw + r.elec).sum();
    let sum_total: f64 = all_res.iter().map(|r| r.total()).sum();

    assert!(
        (sum_polar - frame.delta_polar).abs() < 1e-10,
        "PB polar decomp sum ({sum_polar}) != delta_polar ({})",
        frame.delta_polar
    );
    assert!(
        (sum_sa - frame.delta_sa).abs() < 1e-10,
        "PB sa decomp sum ({sum_sa}) != delta_sa ({})",
        frame.delta_sa
    );
    assert!(
        (sum_mm - frame.delta_mm).abs() < 1e-10,
        "PB mm decomp sum ({sum_mm}) != delta_mm ({})",
        frame.delta_mm
    );
    assert!(
        (sum_total - frame.delta_total).abs() < 1e-10,
        "PB total decomp sum ({sum_total}) != delta_total ({})",
        frame.delta_total
    );

    let via_free = decompose_binding_energy_selections(
        &top,
        &coords,
        &spec.receptor,
        &spec.ligand,
        &pb_params,
        &spec.sa_params,
        false,
    )
    .expect("PB decompose_binding_energy_selections failed");
    assert!(
        (decomp.receptor_residues[0].polar - via_free.receptor_residues[0].polar).abs() < 1e-12
    );
    assert!((decomp.ligand_residues[0].polar - via_free.ligand_residues[0].polar).abs() < 1e-12);
}

#[test]
fn single_pass_1traj_mm_matches_separate_subsystem_evaluations() {
    use rst_core::amber::inpcrd::parse_inpcrd;
    use rst_core::amber::prmtop::parse_prmtop;
    use rst_mmpbsa::mm_energy::compute_mm_energy;
    use std::path::PathBuf;

    let dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/complexes/protein_protein");
    let top = parse_prmtop(dir.join("complex.prmtop")).expect("parse complex.prmtop");
    let coords = parse_inpcrd(dir.join("complex.inpcrd"))
        .expect("parse complex.inpcrd")
        .positions;

    let rec_res: Vec<usize> = (0..7).collect();
    let lig_res: Vec<usize> = (7..top.n_residues()).collect();
    let spec = BindingSpec::from_residues(rec_res, lig_res);
    let model = BindingModel::new(&top, &spec, Some(&coords)).expect("BindingModel::new");
    let frame = model.evaluate_frame(&coords).expect("evaluate_frame");

    let rec_atoms: Vec<usize> = (0..model.receptor_topology().n_atoms()).collect();
    let lig_atoms: Vec<usize> = (model.receptor_topology().n_atoms()..top.n_atoms()).collect();
    let rec_coords: Vec<[f64; 3]> = rec_atoms.iter().map(|&i| coords[i]).collect();
    let lig_coords: Vec<[f64; 3]> = lig_atoms.iter().map(|&i| coords[i]).collect();

    let ref_complex_mm = compute_mm_energy(model.complex_topology(), &coords).total();
    let ref_receptor_mm = compute_mm_energy(model.receptor_topology(), &rec_coords).total();
    let ref_ligand_mm = compute_mm_energy(model.ligand_topology(), &lig_coords).total();
    let ref_delta_mm = ref_complex_mm - ref_receptor_mm - ref_ligand_mm;

    assert!(
        (frame.complex.mm - ref_complex_mm).abs() < 1e-10,
        "complex MM mismatch: {} vs {}",
        frame.complex.mm,
        ref_complex_mm
    );
    assert!(
        (frame.receptor.mm - ref_receptor_mm).abs() < 1e-10,
        "receptor MM mismatch: {} vs {}",
        frame.receptor.mm,
        ref_receptor_mm
    );
    assert!(
        (frame.ligand.mm - ref_ligand_mm).abs() < 1e-10,
        "ligand MM mismatch: {} vs {}",
        frame.ligand.mm,
        ref_ligand_mm
    );
    assert!(
        (frame.delta_mm - ref_delta_mm).abs() < 1e-10,
        "delta MM mismatch: {} vs {}",
        frame.delta_mm,
        ref_delta_mm
    );
}

#[test]
fn evaluate_and_decompose_frame_matches_separate_gb_and_pb_calls() {
    let (top, coords) = solvated_dimer_fixture();
    let pb_params = PbParams {
        grid_spacing: 0.5,
        grid_buffer: 6.0,
        fillratio: 0.0,
        tolerance: 1e-6,
        ..PbParams::default()
    };

    for method in [
        SolvationMethod::GB(GbParams::default()),
        SolvationMethod::PB(pb_params),
    ] {
        let spec = BindingSpec {
            receptor: SubsetSelection::Residues(vec![0, 2]),
            ligand: SubsetSelection::Residues(vec![1]),
            allow_covalent_cuts: false,
            solvation_method: method,
            sa_params: SaParams::default(),
        };
        let model = BindingModel::new(&top, &spec, Some(&coords)).expect("BindingModel::new");

        let ref_frame = model.evaluate_frame(&coords).expect("evaluate_frame");
        let ref_decomp = model.decompose_frame(&coords).expect("decompose_frame");
        let (comb_frame, comb_decomp) = model
            .evaluate_and_decompose_frame(&coords)
            .expect("evaluate_and_decompose_frame");

        assert!((comb_frame.complex.mm - ref_frame.complex.mm).abs() < 1e-10);
        assert!((comb_frame.receptor.mm - ref_frame.receptor.mm).abs() < 1e-10);
        assert!((comb_frame.ligand.mm - ref_frame.ligand.mm).abs() < 1e-10);
        assert!((comb_frame.delta_mm - ref_frame.delta_mm).abs() < 1e-10);
        assert!((comb_frame.delta_polar - ref_frame.delta_polar).abs() < 1e-10);
        assert!((comb_frame.delta_sa - ref_frame.delta_sa).abs() < 1e-10);
        assert!((comb_frame.delta_total - ref_frame.delta_total).abs() < 1e-10);

        assert_eq!(
            comb_decomp.receptor_residues.len(),
            ref_decomp.receptor_residues.len()
        );
        assert_eq!(
            comb_decomp.ligand_residues.len(),
            ref_decomp.ligand_residues.len()
        );
        for (c, r) in comb_decomp
            .receptor_residues
            .iter()
            .chain(comb_decomp.ligand_residues.iter())
            .zip(
                ref_decomp
                    .receptor_residues
                    .iter()
                    .chain(ref_decomp.ligand_residues.iter()),
            )
        {
            assert_eq!(c.residue_index, r.residue_index);
            assert_eq!(c.residue_label, r.residue_label);
            assert!((c.vdw - r.vdw).abs() < 1e-12);
            assert!((c.elec - r.elec).abs() < 1e-12);
            assert!((c.polar - r.polar).abs() < 1e-12);
            assert!((c.sa - r.sa).abs() < 1e-12);
        }
    }
}
