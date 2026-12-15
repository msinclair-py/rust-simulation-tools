//! A Topology written to a prmtop and read back is the same Topology.

use std::path::Path;

use rst_core::amber::prmtop::{parse_prmtop, parse_prmtop_str};
use rst_core::amber::prmtop_writer::write_prmtop_string;
use rst_core::forcefield::CmapGrid;
use rst_core::topology::*;

fn atom(name: &str, z: i32, lj_type: usize, charge: f64) -> Atom {
    Atom {
        name: name.into(),
        amber_type: if z == 1 { "HC" } else { "CT" }.into(),
        lj_type,
        charge,
        atomic_number: z,
        mass: if z == 1 { 1.008 } else { 12.01 },
        radius: if z == 1 { 1.2 } else { 1.7 },
        screen: if z == 1 { 0.85 } else { 0.72 },
    }
}

fn dtype(k: f64, n: f64, scee: f64, scnb: f64) -> DihedralType {
    DihedralType {
        k,
        periodicity: n,
        phase: std::f64::consts::PI,
        scee,
        scnb,
    }
}

fn dih(
    i: usize,
    j: usize,
    k: usize,
    l: usize,
    ty: usize,
    improper: bool,
    calc_14: bool,
) -> Dihedral {
    Dihedral {
        i,
        j,
        k,
        l,
        ty,
        improper,
        calc_14,
    }
}

/// Butane-like chain H0-C1-C2-C3-C4 plus C5 on C2 (for an improper), in two
/// residues, with torsions that put atom 0 where the prmtop sign flags go,
/// mixed SCEE/SCNB, a CMAP term and a box.
fn mixed_scee_topology() -> Topology {
    let mut b = TopologyBuilder::new("mixed scee");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[
        (1.908, 0.1094),
        (1.487, 0.0157),
    ]));
    b.add_residue("RA");
    b.add_atom(atom("H0", 1, 1, 0.1));
    b.add_atom(atom("C1", 6, 0, -0.3));
    b.add_atom(atom("C2", 6, 0, 0.25));
    b.add_residue("RB");
    b.add_atom(atom("C3", 6, 0, -0.05));
    b.add_atom(atom("C4", 6, 0, 0.0));
    b.add_atom(atom("C5", 6, 0, 0.0));
    let bt = b.add_bond_type(BondType {
        k: 310.0,
        r0: 1.526,
    });
    let bh = b.add_bond_type(BondType { k: 340.0, r0: 1.09 });
    b.add_bond(Bond { i: 0, j: 1, ty: bh });
    for (i, j) in [(1, 2), (2, 3), (3, 4), (2, 5)] {
        b.add_bond(Bond { i, j, ty: bt });
    }
    let at = b.add_angle_type(AngleType {
        k: 40.0,
        theta0: 1.911,
    });
    for (i, j, k) in [(0, 1, 2), (1, 2, 3), (2, 3, 4), (1, 2, 5), (3, 2, 5)] {
        b.add_angle(Angle { i, j, k, ty: at });
    }
    let amber = b.add_dihedral_type(dtype(0.16, 3.0, 1.2, 2.0));
    let amber2 = b.add_dihedral_type(dtype(0.25, 1.0, 1.2, 2.0));
    let glycam = b.add_dihedral_type(dtype(0.1, 2.0, 1.0, 1.0));
    let imp = b.add_dihedral_type(dtype(1.1, 2.0, 1.2, 2.0));
    // Atom 0 last: must be flipped to carry the 1-4 flag on atom k.
    b.add_dihedral(dih(3, 2, 1, 0, amber, false, true));
    b.add_dihedral(dih(3, 2, 1, 0, amber2, false, false));
    b.add_dihedral(dih(1, 2, 3, 4, glycam, false, true));
    b.add_dihedral(dih(5, 2, 3, 4, amber, false, true));
    // Improper with atom 0 last: must swap outer atoms.
    b.add_dihedral(dih(5, 3, 2, 0, imp, true, false));
    let grid = b.add_cmap_grid(CmapGrid {
        title: "TEST".into(),
        resolution: 2,
        values: vec![0.5, -0.25, 1.0, 0.0],
    });
    b.add_cmap(CmapTerm {
        atoms: [0, 1, 2, 3, 4],
        grid,
    });
    b.set_box(Some(BoxInfo {
        beta: 90.0,
        dimensions: [31.5, 32.0, 33.25],
        last_solute_residue: 2,
        atoms_per_molecule: vec![6],
        first_solvent_molecule: 2,
        num_extra_points: 0,
    }));
    b.build().unwrap()
}

fn sorted<T: Ord>(mut v: Vec<T>) -> Vec<T> {
    v.sort();
    v
}

/// Torsions with their parameters, in a canonical orientation.
fn torsions(t: &Topology) -> Vec<(bool, [usize; 4], [i64; 5], bool)> {
    let r = |x: f64| (x * 1e6).round() as i64;
    sorted(
        t.dihedrals()
            .iter()
            .map(|d| {
                let atoms = if d.improper {
                    let mut outer = [d.i, d.j, d.l];
                    outer.sort();
                    [outer[0], outer[1], outer[2], d.k]
                } else if (d.i, d.j) > (d.l, d.k) {
                    [d.l, d.k, d.j, d.i]
                } else {
                    [d.i, d.j, d.k, d.l]
                };
                let p = t.dihedral_types()[d.ty];
                let params = [r(p.k), r(p.periodicity), r(p.phase), r(p.scee), r(p.scnb)];
                (d.improper, atoms, params, d.calc_14)
            })
            .collect(),
    )
}

fn assert_same(a: &Topology, b: &Topology) {
    let close = |x: &[f64], y: &[f64], what: &str| {
        assert_eq!(x.len(), y.len(), "{what} length");
        for (p, q) in x.iter().zip(y) {
            assert!(
                (p - q).abs() <= 1e-6 * p.abs().max(1.0),
                "{what}: {p} vs {q}"
            );
        }
    };
    assert_eq!(a.title().trim(), b.title().trim());
    assert_eq!(a.atom_names(), b.atom_names());
    assert_eq!(a.amber_types(), b.amber_types());
    assert_eq!(a.atomic_numbers(), b.atomic_numbers());
    assert_eq!(a.lj_types(), b.lj_types());
    close(a.charges(), b.charges(), "charges");
    close(a.masses(), b.masses(), "masses");
    close(a.radii(), b.radii(), "radii");
    close(a.screen(), b.screen(), "screen");
    assert_eq!(a.residue_labels(), b.residue_labels());
    assert_eq!(a.residue_starts(), b.residue_starts());
    assert_eq!(a.lj_table().pair_index(), b.lj_table().pair_index());
    close(a.lj_table().acoef(), b.lj_table().acoef(), "LJ A");
    close(a.lj_table().bcoef(), b.lj_table().bcoef(), "LJ B");

    let bonds = |t: &Topology| {
        sorted(
            t.bonds()
                .iter()
                .map(|x| {
                    let p = t.bond_types()[x.ty];
                    (
                        x.i.min(x.j),
                        x.i.max(x.j),
                        (p.k * 1e6).round() as i64,
                        (p.r0 * 1e6).round() as i64,
                    )
                })
                .collect(),
        )
    };
    assert_eq!(bonds(a), bonds(b));
    let angles = |t: &Topology| {
        sorted(
            t.angles()
                .iter()
                .map(|x| {
                    let p = t.angle_types()[x.ty];
                    (
                        x.i.min(x.k),
                        x.j,
                        x.i.max(x.k),
                        (p.k * 1e6).round() as i64,
                        (p.theta0 * 1e6).round() as i64,
                    )
                })
                .collect(),
        )
    };
    assert_eq!(angles(a), angles(b));
    assert_eq!(torsions(a), torsions(b));

    let pairs = |t: &Topology| {
        sorted(
            t.pairs_14()
                .iter()
                .map(|p| (p.i, p.j, (p.scee * 1e6) as i64, (p.scnb * 1e6) as i64))
                .collect(),
        )
    };
    assert_eq!(pairs(a), pairs(b));
    assert_eq!(
        a.excluded_pairs().collect::<Vec<_>>(),
        b.excluded_pairs().collect::<Vec<_>>()
    );

    assert_eq!(a.cmaps(), b.cmaps());
    assert_eq!(a.cmap_grids().len(), b.cmap_grids().len());
    for (g, h) in a.cmap_grids().iter().zip(b.cmap_grids()) {
        assert_eq!(g.title, h.title);
        assert_eq!(g.resolution, h.resolution);
        close(&g.values, &h.values, "CMAP");
    }
    assert_eq!(a.box_info(), b.box_info());
}

#[test]
fn built_topology_with_mixed_scee_survives_write_and_parse() {
    let top = mixed_scee_topology();
    let text = write_prmtop_string(&top).unwrap();
    let back = parse_prmtop_str(&text).unwrap();
    assert_same(&top, &back);
    // Mixed SCEE reaches the 1-4 pairs: the C1-C4 pair is GLYCAM-scaled.
    let c1_c4 = back
        .pairs_14()
        .iter()
        .find(|p| (p.i, p.j) == (1, 4))
        .unwrap();
    assert_eq!((c1_c4.scee, c1_c4.scnb), (1.0, 1.0));
}

#[test]
fn tleap_reference_prmtops_survive_parse_write_parse() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tleap/tests/fixtures");
    for name in ["ff19sb_peptide", "solvated_peptide"] {
        let top = parse_prmtop(fixtures.join(name).join("reference.prmtop")).unwrap();
        let back = parse_prmtop_str(&write_prmtop_string(&top).unwrap()).unwrap();
        assert_same(&top, &back);
    }
}

#[test]
fn improper_on_atom_0_is_refused_when_swapping_would_flip_its_energy() {
    let build = |phase: f64| {
        let mut b = TopologyBuilder::new("improper");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.9, 0.1)]));
        b.add_residue("R");
        for a in 0..4 {
            b.add_atom(atom(&format!("C{a}"), 6, 0, 0.0));
        }
        let ty = b.add_dihedral_type(DihedralType {
            phase,
            ..dtype(1.0, 2.0, 1.2, 2.0)
        });
        b.add_dihedral(dih(1, 2, 3, 0, ty, true, false));
        b.build().unwrap()
    };
    assert!(write_prmtop_string(&build(std::f64::consts::PI)).is_ok());
    assert!(write_prmtop_string(&build(std::f64::consts::FRAC_PI_2)).is_err());
}

#[test]
fn into_topology_and_cached_residue_indices_match_build_and_subset() {
    let mut b = TopologyBuilder::new("into_topology_test");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[
        (1.908, 0.1094),
        (1.487, 0.0157),
    ]));
    b.add_residue("RA");
    b.add_atom(atom("H0", 1, 1, 0.1));
    b.add_atom(atom("C1", 6, 0, -0.3));
    b.add_atom(atom("C2", 6, 0, 0.25));
    b.add_residue("RB");
    b.add_atom(atom("C3", 6, 0, -0.05));
    b.add_atom(atom("C4", 6, 0, 0.0));
    b.add_atom(atom("C5", 6, 0, 0.0));
    let bt = b.add_bond_type(BondType {
        k: 310.0,
        r0: 1.526,
    });
    for (i, j) in [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)] {
        b.add_bond(Bond { i, j, ty: bt });
    }
    let built = b.build().unwrap();
    let owned = b.into_topology().unwrap();
    assert_same(&built, &owned);

    assert_eq!(owned.atom_residue_indices_slice(), &[0, 0, 0, 1, 1, 1]);
    assert_eq!(
        owned.atom_residue_indices_slice(),
        owned.atom_residue_indices().as_slice()
    );
    for i in 0..owned.n_atoms() {
        assert_eq!(owned.excluded_partners(i), built.excluded_partners(i));
    }

    let sub = owned.subset(&[2, 3, 4, 5]).unwrap();
    assert_eq!(sub.atom_residue_indices_slice(), &[0, 1, 1, 1]);
    assert_eq!(
        sub.atom_residue_indices_slice(),
        sub.atom_residue_indices().as_slice()
    );
    assert_eq!(sub.excluded_partners(0), &[1, 2, 3]);
    assert_eq!(sub.excluded_partners(1), &[2, 3]);
    assert_eq!(sub.excluded_partners(2), &[3]);
    assert_eq!(sub.excluded_partners(3), &[] as &[usize]);
}

#[test]
fn apply_born_radii_in_place_matches_with_born_radii() {
    let base = mixed_scee_topology();
    for set in [
        BornRadiiSet::Bondi,
        BornRadiiSet::Mbondi,
        BornRadiiSet::Mbondi2,
        BornRadiiSet::Mbondi3,
    ] {
        let expected = base.with_born_radii(set);
        let mut actual = base.clone();
        actual.apply_born_radii(set);
        assert_same(&expected, &actual);
    }
}
