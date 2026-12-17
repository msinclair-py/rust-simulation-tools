use rst_core::amber::inpcrd::parse_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::topology::{Atom, LjTable, Topology, TopologyBuilder};
use rst_mmpbsa::binding::{BindingModel, BindingSpec};
use rst_mmpbsa::sa_energy::{compute_sa_energy, NonpolarModel, SaParams};
use std::f64::consts::PI;
use std::path::PathBuf;

fn single_lj_atom_topology(radius: f64, rmin_half: f64, eps: f64) -> Topology {
    let mut b = TopologyBuilder::new("single_lj");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(rmin_half, eps)]));
    b.add_residue("ATM");
    b.add_atom(Atom {
        name: "C".into(),
        amber_type: "CT".into(),
        lj_type: 0,
        charge: 0.0,
        atomic_number: 6,
        mass: 12.01,
        radius,
        screen: 0.72,
    });
    b.build().unwrap()
}

#[test]
fn linear_sasa_is_default_and_has_zero_dispersion() {
    let params = SaParams::default();
    assert_eq!(params.nonpolar_model, NonpolarModel::LinearSasa);

    let top = single_lj_atom_topology(1.70, 1.908, 0.086);
    let coords = [[0.0, 0.0, 0.0]];
    let sa = compute_sa_energy(&top, &coords, &params);

    assert_eq!(sa.dispersion, 0.0);
    assert!((sa.cavity - sa.total).abs() < 1e-12);
    assert!(sa.per_atom_dispersion.iter().all(|&v| v == 0.0));
}

#[test]
fn inp2_single_atom_dispersion_matches_analytical_wca_integral() {
    let radius = 1.70;
    let rmin_half = 1.908;
    let eps = 0.086;
    let top = single_lj_atom_topology(radius, rmin_half, eps);
    let coords = [[0.0, 0.0, 0.0]];

    let params = SaParams::cavity_dispersion();
    assert_eq!(params.nonpolar_model, NonpolarModel::CavityDispersion);

    let sa = compute_sa_energy(&top, &coords, &params);
    assert!(sa.cavity > 0.0, "cavity term should be positive");
    assert!(
        sa.dispersion < 0.0,
        "WCA dispersion term should be negative"
    );
    assert!((sa.total - (sa.cavity + sa.dispersion)).abs() < 1e-12);
    assert!((sa.per_atom_dispersion[0] - sa.dispersion).abs() < 1e-12);

    // Analytical WCA integral outside sphere R_eff = radius + 0.557 Å (AMBER sprob)
    let rho_w = 0.033428;
    let rmin_half_w = 1.7683;
    let eps_w = 0.1520;
    let rmin_iw = rmin_half + rmin_half_w;
    let eps_iw = (eps * eps_w).sqrt();
    let r_eff = radius + 0.557;
    assert!(r_eff < rmin_iw);
    let analytical_disp = rho_w
        * (-32.0 * PI / 9.0 * eps_iw * rmin_iw.powi(3) + 4.0 * PI / 3.0 * eps_iw * r_eff.powi(3));

    let rel_err = (sa.dispersion - analytical_disp).abs() / analytical_disp.abs();
    assert!(
        rel_err < 0.05,
        "inp=2 single-atom dispersion = {:.4}, analytical = {:.4} (rel_err = {:.3})",
        sa.dispersion,
        analytical_disp,
        rel_err
    );
}

#[test]
fn inp2_binding_and_decomposition_conserve_nonpolar_energy() {
    let dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/complexes/protein_protein");
    let top = parse_prmtop(dir.join("complex.prmtop")).expect("parse complex.prmtop");
    let inpcrd = parse_inpcrd(dir.join("complex.inpcrd")).expect("parse complex.inpcrd");
    let coords = &inpcrd.positions;

    let rec_res: Vec<usize> = (0..7).collect();
    let lig_res: Vec<usize> = (7..top.n_residues()).collect();
    let mut spec = BindingSpec::from_residues(rec_res, lig_res);
    spec.sa_params = SaParams::cavity_dispersion();

    let model = BindingModel::new(&top, &spec, Some(coords)).expect("BindingModel::new");
    let frame = model.evaluate_frame(coords).expect("evaluate_frame");
    let decomp = model.decompose_frame(coords).expect("decompose_frame");

    // Note: offset β cancels in ΔSA = SA(com) - SA(rec) - SA(lig) as -β, while
    // decomposition distributes per-atom cavity (γ·ΔSASA) + Δdispersion.
    // With offset = 0.0, sum_r(sa_r) == frame.delta_sa identically!
    let mut spec_zero_offset = spec.clone();
    spec_zero_offset.sa_params.offset = 0.0;
    let model0 = BindingModel::new(&top, &spec_zero_offset, Some(coords)).unwrap();
    let frame0 = model0.evaluate_frame(coords).unwrap();
    let decomp0 = model0.decompose_frame(coords).unwrap();

    let sum_sa: f64 = decomp0
        .receptor_residues
        .iter()
        .chain(decomp0.ligand_residues.iter())
        .map(|r| r.sa)
        .sum();
    assert!(
        (sum_sa - frame0.delta_sa).abs() < 1e-10,
        "inp=2 decomp SA sum ({sum_sa}) != delta_sa ({})",
        frame0.delta_sa
    );
    assert!(frame.delta_sa.is_finite());
    assert!(decomp.receptor_residues.len() == 7);
}

#[test]
fn inp2_cutoff_preserves_accuracy_on_extended_system_beyond_12a() {
    // Two identical carbon atoms separated by 18 Å (> 12 Å spatial cutoff).
    // Each atom's solvent-excluded sphere is radius + 0.557 = 2.257 Å, so the
    // distant atom's sphere sits at ~18 Å where (σ/r)^6 < 1e-4; total dispersion
    // must match 2× the isolated single-atom analytical integral within 0.5%.
    let mut b = TopologyBuilder::new("extended_pair");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.908, 0.086)]));
    b.add_residue("ATM");
    for name in ["C1", "C2"] {
        b.add_atom(Atom {
            name: name.into(),
            amber_type: "CT".into(),
            lj_type: 0,
            charge: 0.0,
            atomic_number: 6,
            mass: 12.01,
            radius: 1.70,
            screen: 0.72,
        });
    }
    let top = b.build().unwrap();
    let coords = [[0.0, 0.0, 0.0], [18.0, 0.0, 0.0]];

    let params = SaParams::cavity_dispersion();
    let pair_sa = compute_sa_energy(&top, &coords, &params);
    let single_sa = compute_sa_energy(
        &single_lj_atom_topology(1.70, 1.908, 0.086),
        &[[0.0; 3]],
        &params,
    );

    let expected = 2.0 * single_sa.dispersion;
    let rel_err = (pair_sa.dispersion - expected).abs() / expected.abs();
    assert!(
        rel_err < 0.005,
        "18 Å pair dispersion = {:.6}, 2×single = {:.6} (rel_err = {:.4})",
        pair_sa.dispersion,
        expected,
        rel_err
    );
}
