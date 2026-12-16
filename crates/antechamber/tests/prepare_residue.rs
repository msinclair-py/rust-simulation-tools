//! Integration tests for programmatic custom/covalent residue template
//! preparation (`prepare_residue`).

use rst_antechamber::{
    prepare_residue, AcAtom, AcBond, AcMolecule, AromaticType, BondOrder, PrepareResidueConfig,
};

fn make_capped_molecule() -> AcMolecule {
    // Minimal ACE-like cap (C_CAP, O_CAP) -- N -- CA -- C -- NME-like cap (N_CAP, H_CAP)
    let atom = |name: &str, elem: &str, z: u8, ty: &str, q: f64, pos: [f64; 3]| AcAtom {
        name: name.into(),
        element: elem.into(),
        atomic_number: z,
        position: pos,
        neighbors: vec![],
        incident_bonds: vec![],
        ring_sizes: vec![],
        aromatic_type: AromaticType::None,
        gaff2_type: ty.into(),
        bcc_type: 0,
        charge: q,
        formal_charge: 0,
        n_hydrogens: 0,
        degree: 0,
    };
    let bond = |a: usize, b: usize| AcBond {
        atom1: a,
        atom2: b,
        order: BondOrder::Single,
        in_ring: false,
        original_type: 1,
    };

    AcMolecule {
        name: "CAPPED".into(),
        atoms: vec![
            atom("C_CAP", "C", 6, "c", 0.50, [0.0, 0.0, 0.0]), // 0 (omit)
            atom("O_CAP", "O", 8, "o", -0.40, [0.0, 1.2, 0.0]), // 1 (omit)
            atom("N", "N", 7, "n", -0.40, [1.3, 0.0, 0.0]),    // 2 -> 0 (head)
            atom("CA", "C", 6, "c3", 0.10, [2.7, 0.0, 0.0]),   // 3 -> 1
            atom("C", "C", 6, "c", 0.50, [3.5, 1.3, 0.0]),     // 4 -> 2 (tail)
            atom("N_CAP", "N", 7, "n", -0.50, [4.8, 1.3, 0.0]), // 5 (omit)
            atom("H_CAP", "H", 1, "hn", 0.20, [5.3, 2.1, 0.0]), // 6 (omit)
        ],
        bonds: vec![
            bond(0, 1),
            bond(0, 2),
            bond(2, 3),
            bond(3, 4),
            bond(4, 5),
            bond(5, 6),
        ],
    }
}

#[test]
fn prepare_residue_omits_caps_remaps_connectivity_and_enforces_net_charge() {
    let mol = make_capped_molecule();
    let cfg = PrepareResidueConfig {
        residue_name: "COV".into(),
        head_atom: Some("N".into()),
        tail_atom: Some("C".into()),
        omit_atoms: vec![
            "C_CAP".into(),
            "O_CAP".into(),
            "N_CAP".into(),
            "H_CAP".into(),
        ],
        net_charge: 0.0,
    };

    let tmpl = prepare_residue(&mol, &cfg).expect("prepare_residue");
    assert_eq!(tmpl.name, "COV");
    assert_eq!(tmpl.atoms.len(), 3);
    assert_eq!(
        tmpl.atoms
            .iter()
            .map(|a| a.name.as_str())
            .collect::<Vec<_>>(),
        vec!["N", "CA", "C"]
    );
    assert_eq!(tmpl.head_atom, Some(0));
    assert_eq!(tmpl.tail_atom, Some(2));
    assert_eq!(tmpl.bonds.len(), 2);
    assert_eq!((tmpl.bonds[0].atom1, tmpl.bonds[0].atom2), (0, 1));
    assert_eq!((tmpl.bonds[1].atom1, tmpl.bonds[1].atom2), (1, 2));

    // Retained raw sum was -0.40 + 0.10 + 0.50 = +0.20.
    // Delta = (0.0 - 0.20) / 3 = -0.066666666... added uniformly to each retained atom.
    let total_q: f64 = tmpl.atoms.iter().map(|a| a.charge).sum();
    assert!(
        (total_q - 0.0).abs() < 1e-12,
        "expected exact 0.0 net charge, got {total_q}"
    );
    assert!((tmpl.atoms[0].charge - (-0.40 - 0.20 / 3.0)).abs() < 1e-12);
    assert!((tmpl.atoms[1].charge - (0.10 - 0.20 / 3.0)).abs() < 1e-12);
    assert!((tmpl.atoms[2].charge - (0.50 - 0.20 / 3.0)).abs() < 1e-12);
    assert_eq!(tmpl.residues.len(), 1);
    assert_eq!(tmpl.residues[0].name, "COV");
    assert_eq!(tmpl.residues[0].res_type, 'p');
}

#[test]
fn prepare_residue_rejects_unknown_or_omitted_head_tail_atoms() {
    let mol = make_capped_molecule();

    let bad_omit = PrepareResidueConfig {
        residue_name: "COV".into(),
        head_atom: Some("N".into()),
        tail_atom: Some("C".into()),
        omit_atoms: vec!["NO_SUCH_ATOM".into()],
        net_charge: 0.0,
    };
    assert!(prepare_residue(&mol, &bad_omit).is_err());

    let head_omitted = PrepareResidueConfig {
        residue_name: "COV".into(),
        head_atom: Some("C_CAP".into()),
        tail_atom: Some("C".into()),
        omit_atoms: vec!["C_CAP".into()],
        net_charge: 0.0,
    };
    assert!(prepare_residue(&mol, &head_omitted).is_err());
}
