//! The validating builder every [`Topology`] is made by.

use super::*;

/// Collects atoms, residues and terms, then [`build`](Self::build)s a
/// checked [`Topology`] with its exclusions and 1-4 pairs derived.
///
/// Residues are opened with [`add_residue`](Self::add_residue): every atom
/// added afterwards belongs to the most recently opened residue.
#[derive(Debug, Clone, Default)]
pub struct TopologyBuilder {
    title: String,
    atoms: Vec<Atom>,
    residue_labels: Vec<String>,
    residue_starts: Vec<usize>,
    lj: Option<LjTable>,
    bond_types: Vec<BondType>,
    bonds: Vec<Bond>,
    angle_types: Vec<AngleType>,
    angles: Vec<Angle>,
    dihedral_types: Vec<DihedralType>,
    dihedrals: Vec<Dihedral>,
    cmap_grids: Vec<CmapGrid>,
    cmaps: Vec<CmapTerm>,
    box_info: Option<BoxInfo>,
    radius_set_label: Option<String>,
}

impl TopologyBuilder {
    pub fn new(title: &str) -> Self {
        Self {
            title: title.to_owned(),
            ..Self::default()
        }
    }

    /// Open a residue; atoms added from now on belong to it.
    pub fn add_residue(&mut self, label: &str) -> &mut Self {
        self.residue_labels.push(label.to_owned());
        self.residue_starts.push(self.atoms.len());
        self
    }

    /// Add an atom to the current residue; returns its index.
    pub fn add_atom(&mut self, atom: Atom) -> usize {
        self.atoms.push(atom);
        self.atoms.len() - 1
    }

    pub fn set_lj_table(&mut self, lj: LjTable) -> &mut Self {
        self.lj = Some(lj);
        self
    }

    pub fn add_bond_type(&mut self, t: BondType) -> usize {
        self.bond_types.push(t);
        self.bond_types.len() - 1
    }

    pub fn add_bond(&mut self, b: Bond) -> &mut Self {
        self.bonds.push(b);
        self
    }

    pub fn add_angle_type(&mut self, t: AngleType) -> usize {
        self.angle_types.push(t);
        self.angle_types.len() - 1
    }

    pub fn add_angle(&mut self, a: Angle) -> &mut Self {
        self.angles.push(a);
        self
    }

    pub fn add_dihedral_type(&mut self, t: DihedralType) -> usize {
        self.dihedral_types.push(t);
        self.dihedral_types.len() - 1
    }

    pub fn add_dihedral(&mut self, d: Dihedral) -> &mut Self {
        self.dihedrals.push(d);
        self
    }

    pub fn add_cmap_grid(&mut self, g: CmapGrid) -> usize {
        self.cmap_grids.push(g);
        self.cmap_grids.len() - 1
    }

    pub fn add_cmap(&mut self, c: CmapTerm) -> &mut Self {
        self.cmaps.push(c);
        self
    }

    pub fn set_box(&mut self, b: Option<BoxInfo>) -> &mut Self {
        self.box_info = b;
        self
    }

    pub fn set_radius_set_label(&mut self, label: impl Into<String>) -> &mut Self {
        self.radius_set_label = Some(label.into());
        self
    }

    /// Check every index and length, derive exclusions and 1-4 pairs, and
    /// produce the Topology.
    pub fn build(&self) -> Result<Topology, String> {
        let n = self.atoms.len();
        self.validate()?;
        let lj = self
            .lj
            .clone()
            .unwrap_or_else(|| LjTable::new(0, Vec::new(), Vec::new(), Vec::new()));
        Ok(Topology {
            title: self.title.clone(),
            atom_names: self.atoms.iter().map(|a| a.name.clone()).collect(),
            amber_types: self.atoms.iter().map(|a| a.amber_type.clone()).collect(),
            lj_types: self.atoms.iter().map(|a| a.lj_type).collect(),
            charges: self.atoms.iter().map(|a| a.charge).collect(),
            atomic_numbers: self.atoms.iter().map(|a| a.atomic_number).collect(),
            masses: self.atoms.iter().map(|a| a.mass).collect(),
            radii: self.atoms.iter().map(|a| a.radius).collect(),
            screen: self.atoms.iter().map(|a| a.screen).collect(),
            radius_set_label: self
                .radius_set_label
                .clone()
                .unwrap_or_else(|| BornRadiiSet::Mbondi.prmtop_label().to_owned()),
            residue_labels: self.residue_labels.clone(),
            residue_starts: self.residue_starts.clone(),
            lj,
            bond_types: self.bond_types.clone(),
            bonds: self.bonds.clone(),
            angle_types: self.angle_types.clone(),
            angles: self.angles.clone(),
            dihedral_types: self.dihedral_types.clone(),
            dihedrals: self.dihedrals.clone(),
            cmap_grids: self.cmap_grids.clone(),
            cmaps: self.cmaps.clone(),
            box_info: self.box_info.clone(),
            exclusions: self.derive_exclusions(n),
            pairs_14: self.derive_pairs_14(),
        })
    }

    /// For each atom, the higher-indexed atoms within three bonds (AMBER's
    /// exclusion rule: 1-2, 1-3 and 1-4 pairs).
    fn derive_exclusions(&self, n: usize) -> Vec<Vec<usize>> {
        let mut adj = vec![Vec::new(); n];
        for b in &self.bonds {
            adj[b.i].push(b.j);
            adj[b.j].push(b.i);
        }
        (0..n)
            .map(|i| {
                let mut seen = vec![i];
                let mut frontier = vec![i];
                for _ in 0..3 {
                    let mut next = Vec::new();
                    for &f in &frontier {
                        for &m in &adj[f] {
                            if !seen.contains(&m) {
                                seen.push(m);
                                next.push(m);
                            }
                        }
                    }
                    frontier = next;
                }
                let mut higher: Vec<usize> = seen.into_iter().filter(|&j| j > i).collect();
                higher.sort_unstable();
                higher
            })
            .collect()
    }

    /// One pair per `(i, l)` of the dihedrals that set `calc_14`, in
    /// dihedral order, scaled by the first such term.
    fn derive_pairs_14(&self) -> Vec<Pair14> {
        let mut seen = std::collections::HashSet::new();
        self.dihedrals
            .iter()
            .filter(|d| d.calc_14)
            .filter_map(|d| {
                let (i, j) = (d.i.min(d.l), d.i.max(d.l));
                let t = self.dihedral_types[d.ty];
                seen.insert((i, j)).then_some(Pair14 {
                    i,
                    j,
                    scee: t.scee,
                    scnb: t.scnb,
                })
            })
            .collect()
    }

    fn validate(&self) -> Result<(), String> {
        let n = self.atoms.len();
        let atoms_ok = |what: &str, atoms: &[usize]| -> Result<(), String> {
            if let Some(&a) = atoms.iter().find(|&&a| a >= n) {
                return Err(format!(
                    "{what} {atoms:?}: atom {a} out of range ({n} atoms)"
                ));
            }
            for (x, &a) in atoms.iter().enumerate() {
                if atoms[..x].contains(&a) {
                    return Err(format!("{what} {atoms:?}: atom {a} repeated"));
                }
            }
            Ok(())
        };
        let type_ok = |what: &str, ty: usize, len: usize| -> Result<(), String> {
            if ty >= len {
                return Err(format!("{what} type {ty} out of range ({len} types)"));
            }
            Ok(())
        };

        // Residues partition the atoms.
        if n > 0 && self.residue_starts.first() != Some(&0) {
            return Err("every atom must belong to a residue".into());
        }
        if self.residue_starts.windows(2).any(|w| w[0] >= w[1])
            || self.residue_starts.last().is_some_and(|&s| s >= n)
        {
            return Err("residues must be non-empty".into());
        }

        // Nonbonded table.
        let n_types = self.lj.as_ref().map_or(0, |lj| lj.n_types);
        if let Some(lj) = &self.lj {
            if lj.pair_index.len() != n_types * n_types {
                return Err(format!(
                    "LJ pair index has {} entries, expected {}",
                    lj.pair_index.len(),
                    n_types * n_types
                ));
            }
            if lj.acoef.len() != lj.bcoef.len() {
                return Err("LJ A and B coefficient counts differ".into());
            }
            if lj.pair_index.iter().any(|&p| p >= lj.acoef.len()) {
                return Err("LJ pair index out of range".into());
            }
        }
        for (i, a) in self.atoms.iter().enumerate() {
            if a.lj_type >= n_types {
                return Err(format!(
                    "atom {i} ({}) has LJ type {} of {n_types}",
                    a.name, a.lj_type
                ));
            }
        }

        // Bonded terms.
        for b in &self.bonds {
            atoms_ok("bond", &[b.i, b.j])?;
            type_ok("bond", b.ty, self.bond_types.len())?;
        }
        for a in &self.angles {
            atoms_ok("angle", &[a.i, a.j, a.k])?;
            type_ok("angle", a.ty, self.angle_types.len())?;
        }
        for d in &self.dihedrals {
            atoms_ok("dihedral", &[d.i, d.j, d.k, d.l])?;
            type_ok("dihedral", d.ty, self.dihedral_types.len())?;
            if d.improper && d.calc_14 {
                return Err(format!("improper {d:?} cannot carry a 1-4 pair"));
            }
        }
        for g in &self.cmap_grids {
            if g.values.len() != g.resolution * g.resolution {
                return Err(format!("CMAP grid '{}' has the wrong size", g.title));
            }
        }
        for c in &self.cmaps {
            atoms_ok("CMAP", &c.atoms)?;
            type_ok("CMAP grid", c.grid, self.cmap_grids.len())?;
        }

        if let Some(b) = &self.box_info {
            let total: usize = b.atoms_per_molecule.iter().sum();
            if total != n {
                return Err(format!(
                    "box molecules hold {total} atoms, topology has {n}"
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(name: &str) -> Atom {
        Atom {
            name: name.into(),
            amber_type: "CT".into(),
            lj_type: 0,
            charge: 0.0,
            atomic_number: 6,
            mass: 12.01,
            radius: 1.7,
            screen: 0.72,
        }
    }

    fn proper(i: usize, j: usize, k: usize, l: usize, ty: usize, calc_14: bool) -> Dihedral {
        Dihedral {
            i,
            j,
            k,
            l,
            ty,
            improper: false,
            calc_14,
        }
    }

    /// A linear chain of `n` carbons in one residue, bonded in order.
    fn chain(n: usize) -> TopologyBuilder {
        let mut b = TopologyBuilder::new("chain");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.9, 0.1)]));
        b.add_residue("CHN");
        for a in 0..n {
            b.add_atom(atom(&format!("C{a}")));
        }
        let ty = b.add_bond_type(BondType { k: 300.0, r0: 1.5 });
        for a in 1..n {
            b.add_bond(Bond { i: a - 1, j: a, ty });
        }
        b
    }

    #[test]
    fn exclusions_cover_atoms_within_three_bonds() {
        let top = chain(6).build().unwrap();
        // 0-1-2-3-4-5: atom 0 excludes 1, 2 and 3 (1-4) but not 4.
        assert_eq!(top.excluded_partners(0), &[1, 2, 3]);
        assert_eq!(top.excluded_partners(2), &[3, 4, 5]);
        assert_eq!(top.excluded_partners(5), &[] as &[usize]);
        assert_eq!(top.excluded_pairs().count(), 3 + 3 + 3 + 2 + 1);
    }

    #[test]
    fn each_14_pair_carries_its_own_dihedrals_scaling() {
        let mut b = chain(5);
        let amber = b.add_dihedral_type(DihedralType {
            k: 1.0,
            periodicity: 3.0,
            phase: 0.0,
            scee: 1.2,
            scnb: 2.0,
        });
        let glycam = b.add_dihedral_type(DihedralType {
            k: 0.5,
            periodicity: 1.0,
            phase: 0.0,
            scee: 1.0,
            scnb: 1.0,
        });
        b.add_dihedral(proper(0, 1, 2, 3, amber, true));
        // A second term on the same torsion does not add the pair again.
        b.add_dihedral(proper(0, 1, 2, 3, glycam, false));
        b.add_dihedral(proper(4, 3, 2, 1, glycam, true));
        let top = b.build().unwrap();
        assert_eq!(
            top.pairs_14(),
            &[
                Pair14 {
                    i: 0,
                    j: 3,
                    scee: 1.2,
                    scnb: 2.0
                },
                Pair14 {
                    i: 1,
                    j: 4,
                    scee: 1.0,
                    scnb: 1.0
                },
            ]
        );
    }

    #[test]
    fn rejects_out_of_range_and_inconsistent_terms() {
        let cases: Vec<(&str, Box<dyn Fn(&mut TopologyBuilder)>)> = vec![
            (
                "bond atom",
                Box::new(|b| {
                    b.add_bond(Bond { i: 0, j: 9, ty: 0 });
                }),
            ),
            (
                "bond type",
                Box::new(|b| {
                    b.add_bond(Bond { i: 0, j: 1, ty: 7 });
                }),
            ),
            (
                "angle type",
                Box::new(|b| {
                    b.add_angle(Angle {
                        i: 0,
                        j: 1,
                        k: 2,
                        ty: 0,
                    });
                }),
            ),
            (
                "dihedral type",
                Box::new(|b| {
                    b.add_dihedral(proper(0, 1, 2, 3, 0, true));
                }),
            ),
            (
                "improper with 1-4",
                Box::new(|b| {
                    let ty = b.add_dihedral_type(DihedralType {
                        k: 1.0,
                        periodicity: 2.0,
                        phase: 0.0,
                        scee: 1.2,
                        scnb: 2.0,
                    });
                    b.add_dihedral(Dihedral {
                        improper: true,
                        ..proper(0, 1, 2, 3, ty, true)
                    });
                }),
            ),
            (
                "LJ type",
                Box::new(|b| {
                    b.add_atom(Atom {
                        lj_type: 3,
                        ..atom("X")
                    });
                }),
            ),
            (
                "CMAP grid",
                Box::new(|b| {
                    b.add_cmap(CmapTerm {
                        atoms: [0, 1, 2, 3, 4],
                        grid: 0,
                    });
                }),
            ),
            (
                "box molecules",
                Box::new(|b| {
                    b.set_box(Some(BoxInfo {
                        beta: 90.0,
                        dimensions: [30.0; 3],
                        last_solute_residue: 1,
                        atoms_per_molecule: vec![2],
                        first_solvent_molecule: 2,
                        num_extra_points: 0,
                    }));
                }),
            ),
        ];
        for (what, break_it) in cases {
            let mut b = chain(5);
            break_it(&mut b);
            assert!(b.build().is_err(), "{what}: expected an error");
        }
        let mut no_residue = TopologyBuilder::new("x");
        no_residue.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.9, 0.1)]));
        no_residue.add_atom(atom("C"));
        assert!(no_residue.build().is_err(), "atom outside any residue");
    }

    #[test]
    fn subset_renumbers_atoms_and_keeps_only_terms_inside_it() {
        let mut b = TopologyBuilder::new("two residues");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.9, 0.1), (1.0, 0.02)]));
        b.add_residue("AAA");
        for a in 0..3 {
            b.add_atom(atom(&format!("A{a}")));
        }
        b.add_residue("BBB");
        for a in 0..3 {
            b.add_atom(Atom {
                lj_type: 1,
                charge: 0.5,
                ..atom(&format!("B{a}"))
            });
        }
        let bt = b.add_bond_type(BondType { k: 300.0, r0: 1.5 });
        for a in 1..6 {
            b.add_bond(Bond {
                i: a - 1,
                j: a,
                ty: bt,
            });
        }
        let at = b.add_angle_type(AngleType {
            k: 50.0,
            theta0: 1.9,
        });
        b.add_angle(Angle {
            i: 1,
            j: 2,
            k: 3,
            ty: at,
        });
        b.add_angle(Angle {
            i: 3,
            j: 4,
            k: 5,
            ty: at,
        });
        let dt = b.add_dihedral_type(DihedralType {
            k: 1.0,
            periodicity: 3.0,
            phase: 0.0,
            scee: 1.2,
            scnb: 2.0,
        });
        b.add_dihedral(proper(0, 1, 2, 3, dt, true));
        b.add_dihedral(proper(5, 4, 3, 2, dt, true));
        let full = b.build().unwrap();

        let sub = full.subset(&[2, 3, 4, 5]).unwrap();
        assert_eq!(sub.atom_names(), &["A2", "B0", "B1", "B2"]);
        assert_eq!(sub.residue_labels(), &["AAA", "BBB"]);
        assert_eq!(sub.residue_starts(), &[0, 1]);
        assert_eq!(sub.charges(), &[0.0, 0.5, 0.5, 0.5]);
        assert_eq!(sub.lj_ab(1, 2), full.lj_ab(3, 4));
        assert_eq!(sub.bonds().len(), 3);
        assert_eq!(
            sub.angles(),
            &[Angle {
                i: 1,
                j: 2,
                k: 3,
                ty: at
            }]
        );
        assert_eq!(sub.dihedrals(), &[proper(3, 2, 1, 0, dt, true)]);
        assert_eq!(
            sub.pairs_14(),
            &[Pair14 {
                i: 0,
                j: 3,
                scee: 1.2,
                scnb: 2.0
            }]
        );
        assert_eq!(sub.excluded_partners(0), &[1, 2, 3]);

        assert!(full.subset(&[3, 3]).is_err(), "repeated");
        assert!(full.subset(&[6]).is_err(), "out of range");
    }

    #[test]
    fn subset_rejects_interleaved_residue_atoms_but_allows_contiguous_residue_blocks() {
        let mut b = TopologyBuilder::new("two residues");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.9, 0.1)]));
        b.add_residue("AAA");
        b.add_atom(atom("A0"));
        b.add_atom(atom("A1"));
        b.add_residue("BBB");
        b.add_atom(atom("B0"));
        b.add_atom(atom("B1"));
        let full = b.build().unwrap();

        // Interleaved residue 0 -> residue 1 -> residue 0 must error instead of splitting AAA.
        assert!(full.subset(&[0, 2, 1]).is_err());

        // Intra-residue permutation and swapped contiguous residue blocks remain valid 2-residue subsets.
        let swapped = full.subset(&[3, 2, 1, 0]).unwrap();
        assert_eq!(swapped.n_residues(), 2);
        assert_eq!(swapped.residue_labels(), &["BBB", "AAA"]);
        assert_eq!(swapped.atom_names(), &["B1", "B0", "A1", "A0"]);
    }
}
