use rst_core::selection::{select_full, SubsetSelection};
use rst_core::topology::{Atom, Bond, BondType, LjTable, Topology, TopologyBuilder};
use rst_mmpbsa::binding::{
    compute_binding_energy, compute_binding_energy_single_frame, BindingConfig, SolvationMethod,
    TrajectoryFormat,
};
use rst_mmpbsa::decomposition::decompose_binding_energy_selections;
use rst_mmpbsa::gb_energy::{compute_gb_energy_subset, GbParams};
use rst_mmpbsa::mm_energy::compute_mm_energy_subset;
use rst_mmpbsa::sa_energy::{compute_sa_energy_subset, SaParams};

/// Multi-residue topology with outer protein residues, a binding-pocket residue,
/// a ligand residue, and explicit water:
/// - Res 0: GLY (distant N-term, x = -30 Å)
/// - Res 1: ALA (distant, x = -20 Å)
/// - Res 2: LEU (binding pocket near ligand, x = 0..1.5 Å)
/// - Res 3: VAL (distant C-term, x = 25 Å)
/// - Res 4: LIG (non-covalent ligand near Res 2, x = 4.0..5.5 Å)
/// - Res 5: WAT (solvent near pocket, x = 2.8, y = 3.0 Å — stripped)
fn pocket_complex_fixture() -> (Topology, Vec<[f64; 3]>) {
    let mut b = TopologyBuilder::new("pocket_complex");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.85, 0.12)]));
    let bt = b.add_bond_type(BondType { k: 300.0, r0: 1.5 });

    let mut coords = Vec::new();
    let mut add = |b: &mut TopologyBuilder, name: &str, q: f64, r: f64, pos: [f64; 3]| {
        b.add_atom(Atom {
            name: name.into(),
            amber_type: "C".into(),
            lj_type: 0,
            charge: q,
            atomic_number: 6,
            mass: 12.01,
            radius: r,
            screen: 0.75,
        });
        coords.push(pos);
    };

    // Res 0: GLY (atoms 0, 1)
    b.add_residue("GLY");
    add(&mut b, "N", -0.2, 1.55, [-30.0, 0.0, 0.0]);
    add(&mut b, "CA", 0.2, 1.70, [-28.5, 0.0, 0.0]);
    b.add_bond(Bond { i: 0, j: 1, ty: bt });

    // Res 1: ALA (atoms 2, 3)
    b.add_residue("ALA");
    add(&mut b, "N", -0.2, 1.55, [-20.0, 0.0, 0.0]);
    add(&mut b, "CA", 0.2, 1.70, [-18.5, 0.0, 0.0]);
    b.add_bond(Bond { i: 2, j: 3, ty: bt });

    // Res 2: LEU pocket residue (atoms 4, 5)
    b.add_residue("LEU");
    add(&mut b, "CA", 0.3, 1.70, [0.0, 0.0, 0.0]);
    add(&mut b, "CB", -0.3, 1.70, [1.5, 0.0, 0.0]);
    b.add_bond(Bond { i: 4, j: 5, ty: bt });

    // Res 3: VAL (atoms 6, 7)
    b.add_residue("VAL");
    add(&mut b, "N", -0.2, 1.55, [25.0, 0.0, 0.0]);
    add(&mut b, "CA", 0.2, 1.70, [26.5, 0.0, 0.0]);
    b.add_bond(Bond { i: 6, j: 7, ty: bt });

    // Res 4: LIG (atoms 8, 9)
    b.add_residue("LIG");
    add(&mut b, "C1", 0.4, 1.70, [4.0, 0.0, 0.0]);
    add(&mut b, "O1", -0.4, 1.50, [5.5, 0.0, 0.0]);
    b.add_bond(Bond { i: 8, j: 9, ty: bt });

    // Res 5: WAT (atoms 10, 11)
    b.add_residue("WAT");
    add(&mut b, "O", -0.8, 1.52, [2.8, 3.0, 0.0]);
    add(&mut b, "H1", 0.8, 1.20, [3.5, 3.6, 0.0]);
    b.add_bond(Bond {
        i: 10,
        j: 11,
        ty: bt,
    });

    (b.build().unwrap(), coords)
}

#[test]
fn binding_and_decomposition_accept_selections_and_preserve_original_residue_indices() {
    let (top, coords) = pocket_complex_fixture();

    let baseline_cfg = BindingConfig {
        receptor_residues: vec![2],
        ligand_residues: vec![4],
        solvation_method: SolvationMethod::GB(GbParams::default()),
        ..BindingConfig::default()
    };
    let expected = compute_binding_energy_single_frame(&top, &coords, &baseline_cfg).unwrap();

    // Pocket shell via coordinate-dependent VMD `within` expression (also matches WAT, which gets stripped!)
    let pocket_expr = SubsetSelection::Expr("not resname LIG and within 6.0 of resname LIG".into());
    let lig_sel = SubsetSelection::from(select_full(&top, "resname LIG").unwrap());

    let expr_cfg = BindingConfig::with_selections(pocket_expr.clone(), lig_sel.clone());
    let got_single = compute_binding_energy_single_frame(&top, &coords, &expr_cfg).unwrap();
    assert!((got_single.delta_total - expected.delta_total).abs() < 1e-10);

    // Trajectory path with coordinate-dependent `within` expression
    let mdcrd_path =
        std::env::temp_dir().join(format!("rst_mmpbsa_frag_sel_{}.mdcrd", std::process::id()));
    {
        use std::fmt::Write;
        let mut out = String::from("pocket mdcrd\n");
        let flat: Vec<f64> = coords.iter().flat_map(|c| c.iter().copied()).collect();
        for (idx, val) in flat.iter().enumerate() {
            write!(out, "{val:8.3}").unwrap();
            if (idx + 1) % 10 == 0 || idx + 1 == flat.len() {
                out.push('\n');
            }
        }
        std::fs::write(&mdcrd_path, out).unwrap();
    }
    let got_traj = compute_binding_energy(&top, &mdcrd_path, &expr_cfg).unwrap();
    let _ = std::fs::remove_file(&mdcrd_path);
    assert!((got_traj.mean_delta_total - expected.delta_total).abs() < 1e-6);

    // PBC-wrapped trajectory frame 0: shift LIG +50 Å across a 50 Å box boundary so raw distance > 50 Å,
    // verifying `prepare_pipeline` reimages frame 0 BEFORE evaluating `within 6.0 of resname LIG`!
    let pbc_mdcrd_path = std::env::temp_dir().join(format!(
        "rst_mmpbsa_pbc_within_{}.mdcrd",
        std::process::id()
    ));
    {
        use std::fmt::Write;
        let mut pbc_coords = coords.clone();
        pbc_coords[8][0] += 50.0;
        pbc_coords[9][0] += 50.0;
        let mut out = String::from("pbc pocket mdcrd\n");
        let flat: Vec<f64> = pbc_coords.iter().flat_map(|c| c.iter().copied()).collect();
        for (idx, val) in flat.iter().enumerate() {
            write!(out, "{val:8.3}").unwrap();
            if (idx + 1) % 10 == 0 || idx + 1 == flat.len() {
                out.push('\n');
            }
        }
        writeln!(out, "{:8.3}{:8.3}{:8.3}", 50.0, 50.0, 50.0).unwrap();
        std::fs::write(&pbc_mdcrd_path, out).unwrap();
    }
    let pbc_cfg = BindingConfig {
        trajectory_format: TrajectoryFormat::Mdcrd { has_box: true },
        ..expr_cfg.clone()
    };
    let got_pbc_traj = compute_binding_energy(&top, &pbc_mdcrd_path, &pbc_cfg).unwrap();
    let _ = std::fs::remove_file(&pbc_mdcrd_path);
    assert!((got_pbc_traj.mean_delta_total - expected.delta_total).abs() < 1e-6);

    // Decomposition preserves original non-zero-based residue indices (LEU = 2, LIG = 4, NOT 0 and 1!)
    let decomp = decompose_binding_energy_selections(
        &top,
        &coords,
        &pocket_expr,
        &lig_sel,
        &GbParams::default(),
        &SaParams::default(),
        false,
    )
    .unwrap();
    assert_eq!(decomp.receptor_residues.len(), 1);
    assert_eq!(decomp.receptor_residues[0].residue_index, 2);
    assert_eq!(decomp.receptor_residues[0].residue_label, "LEU");
    assert_eq!(decomp.ligand_residues.len(), 1);
    assert_eq!(decomp.ligand_residues[0].residue_index, 4);
    assert_eq!(decomp.ligand_residues[0].residue_label, "LIG");
}

#[test]
fn covalent_cut_policy_allows_pocket_excision_and_guards_partner_cuts_and_overlaps() {
    use rst_core::topology::{Angle, AngleType, Dihedral, DihedralType};

    // Build a covalently linked 4-residue chain (0-1-2-3) plus non-covalent LIG (4).
    let mut b = TopologyBuilder::new("covalent_chain_complex");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.80, 0.10)]));
    let bt = b.add_bond_type(BondType { k: 400.0, r0: 1.5 });
    let at = b.add_angle_type(AngleType {
        k: 60.0,
        theta0: 1.9,
    });
    let dt = b.add_dihedral_type(DihedralType {
        k: 2.5,
        periodicity: 3.0,
        phase: 0.0,
        scee: 1.2,
        scnb: 2.0,
    });

    let mut coords = Vec::new();
    for (res_idx, res_name) in ["GLY", "ALA", "LEU", "VAL"].into_iter().enumerate() {
        b.add_residue(res_name);
        let x0 = (res_idx as f64) * 3.2;
        for (k, aname) in ["N", "CA"].into_iter().enumerate() {
            b.add_atom(Atom {
                name: aname.into(),
                amber_type: "C".into(),
                lj_type: 0,
                charge: if k == 0 { -0.25 } else { 0.25 },
                atomic_number: 6,
                mass: 12.01,
                radius: 1.70,
                screen: 0.75,
            });
            // Intentionally strained bond length (1.85 Å vs r0 = 1.5 Å) to verify ΔE_internal == 0!
            coords.push([x0 + (k as f64) * 1.85, (k as f64) * 0.2, 0.0]);
        }
    }
    // Bond all consecutive atoms 0..8 along the peptide chain, with angles and dihedrals crossing 1-2 and 2-3.
    for a in 1..8 {
        b.add_bond(Bond {
            i: a - 1,
            j: a,
            ty: bt,
        });
    }
    for a in 2..8 {
        b.add_angle(Angle {
            i: a - 2,
            j: a - 1,
            k: a,
            ty: at,
        });
    }
    for a in 3..8 {
        b.add_dihedral(Dihedral {
            i: a - 3,
            j: a - 2,
            k: a - 1,
            l: a,
            ty: dt,
            improper: false,
            calc_14: true,
        });
    }

    // Res 4: non-covalent LIG near Res 2 (atoms 8, 9)
    b.add_residue("LIG");
    for (k, aname) in ["C1", "O1"].into_iter().enumerate() {
        b.add_atom(Atom {
            name: aname.into(),
            amber_type: "C".into(),
            lj_type: 0,
            charge: if k == 0 { 0.35 } else { -0.35 },
            atomic_number: 6,
            mass: 12.01,
            radius: 1.65,
            screen: 0.75,
        });
        coords.push([6.4 + (k as f64) * 1.6, 4.2, 0.0]);
    }
    b.add_bond(Bond { i: 8, j: 9, ty: bt });
    let top = b.build().unwrap();

    // 1. Overlapping receptor and ligand must fail.
    let overlap_cfg = BindingConfig {
        receptor_residues: vec![1, 2],
        ligand_residues: vec![2, 4],
        ..BindingConfig::default()
    };
    assert!(compute_binding_energy_single_frame(&top, &coords, &overlap_cfg).is_err());

    // 2. Pocket excision (Res 2 severed from Res 1 and Res 3, paired with non-covalent Res 4)
    // succeeds by default, emits a covalent-cut warning, AND internal strained bond energy inside Res 2 cancels!
    let pocket_cfg = BindingConfig {
        receptor_residues: vec![2],
        ligand_residues: vec![4],
        ..BindingConfig::default()
    };
    let pocket_e = compute_binding_energy_single_frame(&top, &coords, &pocket_cfg).unwrap();
    assert_eq!(
        pocket_e.warnings,
        vec![rst_mmpbsa::CovalentCutWarning::ExcisedComplexBoundary { severed_bonds: 2 }]
    );

    let decomp_pocket = decompose_binding_energy_selections(
        &top,
        &coords,
        &SubsetSelection::Residues(vec![2]),
        &SubsetSelection::Residues(vec![4]),
        &GbParams::default(),
        &SaParams::default(),
        false,
    )
    .unwrap();
    assert_eq!(decomp_pocket.warnings.len(), 1);
    let pairwise_nonbonded: f64 = decomp_pocket
        .receptor_residues
        .iter()
        .chain(&decomp_pocket.ligand_residues)
        .map(|r| r.vdw + r.elec)
        .sum();
    // Internal bond strain cancels to 0, so delta_mm equals exact intermolecular vdW + elec!
    assert!((pocket_e.delta_mm - pairwise_nonbonded).abs() < 1e-10);

    // 3. Direct covalent bond (or 1-3/1-4 excluded pair across an omitted linker atom) between
    // receptor and ligand is rejected by default, and allowed with a warning when allow_covalent_cuts = true.
    let partner_cut_default = BindingConfig {
        receptor_residues: vec![0, 1],
        ligand_residues: vec![2, 3],
        ..BindingConfig::default()
    };
    let cut_err = compute_binding_energy_single_frame(&top, &coords, &partner_cut_default)
        .expect_err("receptor-ligand covalent cut should error by default");
    assert!(
        cut_err.to_string().to_lowercase().contains("covalent"),
        "got: {cut_err}"
    );

    // Omitting 1 linker atom (atom 3) between atom 2 (Res 1) and atom 4 (Res 2) leaves a 1-3 covalent pair:
    // must ALSO be rejected by default!
    let one_three_cut = BindingConfig::with_selections(
        SubsetSelection::Atoms(vec![2]),
        SubsetSelection::Atoms(vec![4]),
    );
    assert!(compute_binding_energy_single_frame(&top, &coords, &one_three_cut).is_err());

    assert!(decompose_binding_energy_selections(
        &top,
        &coords,
        &SubsetSelection::Residues(vec![0, 1]),
        &SubsetSelection::Residues(vec![2, 3]),
        &GbParams::default(),
        &SaParams::default(),
        false,
    )
    .is_err());

    let partner_cut_allowed = BindingConfig {
        allow_covalent_cuts: true,
        ..partner_cut_default
    };
    let allowed_e =
        compute_binding_energy_single_frame(&top, &coords, &partner_cut_allowed).unwrap();
    assert!(allowed_e.delta_total.is_finite());
    assert_eq!(allowed_e.warnings.len(), 1);

    let allowed_decomp = decompose_binding_energy_selections(
        &top,
        &coords,
        &SubsetSelection::Residues(vec![0, 1]),
        &SubsetSelection::Residues(vec![2, 3]),
        &GbParams::default(),
        &SaParams::default(),
        true,
    )
    .unwrap();
    assert_eq!(allowed_decomp.receptor_residues.len(), 2);
    assert_eq!(allowed_decomp.ligand_residues.len(), 2);
    assert_eq!(allowed_decomp.warnings.len(), 1);

    // 4. Intra-residue atom split under allow_covalent_cuts=true never double-counts per-residue terms.
    let intra_res = decompose_binding_energy_selections(
        &top,
        &coords,
        &SubsetSelection::Atoms(vec![0, 8]),
        &SubsetSelection::Atoms(vec![9]),
        &GbParams::default(),
        &SaParams::default(),
        true,
    )
    .unwrap();
    let intra_frame = compute_binding_energy_single_frame(
        &top,
        &coords,
        &BindingConfig {
            allow_covalent_cuts: true,
            ..BindingConfig::with_selections(
                SubsetSelection::Atoms(vec![0, 8]),
                SubsetSelection::Atoms(vec![9]),
            )
        },
    )
    .unwrap();
    let sum_sa: f64 = intra_res
        .receptor_residues
        .iter()
        .chain(&intra_res.ligand_residues)
        .map(|r| r.sa)
        .sum();
    let sum_polar: f64 = intra_res
        .receptor_residues
        .iter()
        .chain(&intra_res.ligand_residues)
        .map(|r| r.polar)
        .sum();
    assert!((sum_sa - intra_frame.delta_sa).abs() < 1e-10);
    assert!((sum_polar - intra_frame.delta_polar).abs() < 1e-10);

    // 5. Single-state subset evaluators warn when severing covalent bonds and stay silent on intact molecules.
    let (_, mm_warn) =
        compute_mm_energy_subset(&top, &coords, Some(&SubsetSelection::Residues(vec![2]))).unwrap();
    assert_eq!(
        mm_warn,
        vec![rst_mmpbsa::CovalentCutWarning::SingleStateBoundary { severed_bonds: 2 }]
    );
    let (_, gb_warn) = compute_gb_energy_subset(
        &top,
        &coords,
        &GbParams::default(),
        Some(&SubsetSelection::Residues(vec![2])),
    )
    .unwrap();
    assert_eq!(gb_warn.len(), 1);
    let (_, sa_warn) = compute_sa_energy_subset(
        &top,
        &coords,
        &SaParams::default(),
        Some(&SubsetSelection::Residues(vec![4])),
    )
    .unwrap();
    assert!(sa_warn.is_empty());
}
