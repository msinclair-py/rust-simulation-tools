use rst_core::selection::{
    select, select_full_with_coordinates, select_with_coordinates, Selection, SubsetSelection,
};
use rst_core::topology::{Atom, AtomSelection, LjTable, Topology, TopologyBuilder};

fn typed_topology() -> Topology {
    let mut b = TopologyBuilder::new("typed topology");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.8, 0.10)]));

    let add = |b: &mut TopologyBuilder, name: &str, amber_type: &str, mass: f64| {
        b.add_atom(Atom {
            name: name.into(),
            amber_type: amber_type.into(),
            lj_type: 0,
            charge: 0.0,
            atomic_number: 6,
            mass,
            radius: 1.5,
            screen: 0.72,
        });
    };

    b.add_residue("ALA");
    add(&mut b, "N", "N", 14.01); // 0
    add(&mut b, "CA", "CX", 12.01); // 1: name CA, AMBER type CX
    add(&mut b, "CB", "2C", 12.01); // 2: digit-leading ff19SB AMBER type 2C
    add(&mut b, "O", "O", 16.00); // 3: peptide carbonyl O

    b.add_residue("WAT");
    add(&mut b, "O", "OW", 16.00); // 4: water oxygen named O, AMBER type OW
    add(&mut b, "H1", "HW", 1.008); // 5

    b.add_residue("Na+");
    add(&mut b, "Na+", "Na+", 22.99); // 6

    b.add_residue("Cl-");
    add(&mut b, "Cl-", "Cl-", 35.45); // 7

    b.add_residue("TRP");
    add(&mut b, "CG", "C*", 12.01); // 8: ff19SB tryptophan CG has literal AMBER type C*

    b.build().unwrap()
}

#[test]
fn vmd_type_expression_matches_topology_amber_types_not_atom_names() {
    let top = typed_topology();

    assert_eq!(select(&top, "type CX").unwrap(), vec![1]);
    assert!(select(&top, "type CA").unwrap().is_empty());
    assert_eq!(select(&top, "type O").unwrap(), vec![3]);
    assert_eq!(select(&top, "type OW").unwrap(), vec![4]);
    assert_eq!(select(&top, "type O*").unwrap(), vec![3, 4]);
    assert_eq!(select(&top, "type 2C").unwrap(), vec![2]);
    assert_eq!(select(&top, "type Na+").unwrap(), vec![6]);
    assert_eq!(select(&top, "type Cl-").unwrap(), vec![7]);
    assert_eq!(select(&top, "type 'C*'").unwrap(), vec![8]);
    assert_eq!(select(&top, "type \"C*\"").unwrap(), vec![8]);
    assert_eq!(select(&top, r"type C\*").unwrap(), vec![8]);
    assert_eq!(select(&top, "type C*").unwrap(), vec![1, 7, 8]);
    // Multi-byte UTF-8 after backslash or as unexpected token must not panic on char boundaries
    assert!(select(&top, r"type \α").unwrap().is_empty());
    assert!(select(&top, "α").is_err());
}

#[test]
fn selection_constructors_and_set_positions_reject_out_of_range_indices_and_mismatched_coordinates()
{
    let top = typed_topology(); // 9 atoms
    let valid_coords = vec![[0.0, 0.0, 0.0]; top.n_atoms()];
    let short_coords = vec![[0.0, 0.0, 0.0]; 3];
    let long_coords = vec![[0.0, 0.0, 0.0]; 12];

    assert!(Selection::from_indices(&top, vec![0, 9]).is_err());
    assert!(Selection::from_indices_with_coordinates(&top, vec![0, 9], &valid_coords).is_err());
    assert!(Selection::from_indices_with_coordinates(&top, vec![0, 1], &short_coords).is_err());
    assert!(Selection::from_indices_with_coordinates(&top, vec![0, 1], &long_coords).is_err());

    assert!(select_with_coordinates(&top, "protein", &short_coords).is_err());
    assert!(select_full_with_coordinates(&top, "protein", &long_coords).is_err());

    let mut sel = Selection::from_indices(&top, vec![0, 1]).unwrap();
    assert!(sel.set_positions(&short_coords).is_err());
    assert!(sel.set_positions(&long_coords).is_err());
    assert!(!sel.has_positions());

    sel.set_positions(&valid_coords).unwrap();
    assert_eq!(sel.positions().unwrap().len(), 2);
}

#[test]
fn subset_selection_resolves_canonical_atoms_and_validated_residue_groups_without_manual_contiguity(
) {
    let top = typed_topology(); // Res 0 ALA (0..4), Res 1 WAT (4..6), Res 2 Na+ (6..7), Res 3 Cl- (7..8)

    // Interleaved across residues + duplicate atom 2
    let interleaved = SubsetSelection::Atoms(vec![5, 2, 4, 0, 2]);
    assert_eq!(
        interleaved.resolve_canonical(&top, None).unwrap(),
        vec![0, 2, 4, 5]
    );
    assert_eq!(
        interleaved.resolve_residue_grouped(&top, None).unwrap(),
        AtomSelection {
            atom_indices: vec![0, 2, 4, 5],
            residue_offsets: vec![0, 2, 4],
            residue_indices: vec![0, 1],
            residue_labels: vec!["ALA".into(), "WAT".into()],
        }
    );

    // Selection object with non-contiguous order also groups contiguously by residue
    let non_contig_sel = Selection::from_indices(&top, vec![4, 1, 5, 0]).unwrap();
    let grouped_sel = SubsetSelection::from(non_contig_sel)
        .resolve_residue_grouped(&top, None)
        .unwrap();
    assert_eq!(grouped_sel.atom_indices, vec![0, 1, 4, 5]);
    assert_eq!(grouped_sel.residue_offsets, vec![0, 2, 4]);
    assert_eq!(grouped_sel.residue_indices, vec![0, 1]);

    // Explicit residue list deduplicates repeated residues while preserving explicit residue order
    let res_grouped = SubsetSelection::Residues(vec![2, 0, 2])
        .resolve_residue_grouped(&top, None)
        .unwrap();
    assert_eq!(res_grouped.atom_indices, vec![6, 0, 1, 2, 3]);
    assert_eq!(res_grouped.residue_offsets, vec![0, 1, 5]);
    assert_eq!(res_grouped.residue_indices, vec![2, 0]);
    assert_eq!(res_grouped.residue_labels, vec!["Na+", "ALA"]);

    // Direct Topology::atom_selection_from_atoms validates bounds and canonicalizes contiguity
    assert!(top.atom_selection_from_atoms(vec![0, 99]).is_err());
    assert!(SubsetSelection::Atoms(vec![99])
        .resolve_residue_grouped(&top, None)
        .is_err());
    assert!(SubsetSelection::Residues(vec![99])
        .resolve_residue_grouped(&top, None)
        .is_err());
}
