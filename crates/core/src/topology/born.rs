//! Born radii sets (`bondi`, `mbondi`, `mbondi2`, `mbondi3`) for implicit solvent
//! (Generalized Born / Poisson-Boltzmann) calculations, matching AMBER `tleap`
//! (`unitio.c`) and ParmEd (`changeRadii`).

use super::Topology;

/// Named Born radii parameterization assigning intrinsic atomic radii (Å) and
/// Generalized Born screening factors per AMBER conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BornRadiiSet {
    /// Standard Bondi radii (`bondi`).
    Bondi,
    /// Modified Bondi radii (`mbondi`), AMBER `tleap`'s default.
    #[default]
    Mbondi,
    /// H(N)-modified Bondi radii (`mbondi2`), standard for GB-OBC (`igb=2`, `igb=5`).
    Mbondi2,
    /// Arg-H and Asp/Glu/C-term O modified Bondi2 radii (`mbondi3`), standard for GB-Neck2 (`igb=8`).
    Mbondi3,
}

impl BornRadiiSet {
    /// The `RADIUS_SET` header label written to AMBER prmtop files.
    pub fn prmtop_label(self) -> &'static str {
        match self {
            BornRadiiSet::Bondi => "Bondi radii (bondi)",
            BornRadiiSet::Mbondi => "modified Bondi radii (mbondi)",
            BornRadiiSet::Mbondi2 => "H(N)-modified Bondi radii (mbondi2)",
            BornRadiiSet::Mbondi3 => "ArgH and AspGluO modified Bondi2 radii (mbondi3)",
        }
    }
}

impl Topology {
    /// Return a new [`Topology`] with intrinsic Born radii, GB screening factors,
    /// and `RADIUS_SET` label assigned according to `set`.
    pub fn with_born_radii(&self, set: BornRadiiSet) -> Topology {
        let mut out = self.clone();
        out.apply_born_radii(set);
        out
    }

    /// Assign intrinsic Born radii, GB screening factors, and `RADIUS_SET` label
    /// in place according to `set`.
    pub fn apply_born_radii(&mut self, set: BornRadiiSet) {
        let n = self.n_atoms();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in &self.bonds {
            adj[b.i].push(b.j);
            adj[b.j].push(b.i);
        }

        self.radii.resize(n, 0.0);
        self.screen.resize(n, 0.0);
        for i in 0..n {
            self.radii[i] = self.assign_base_radius(i, set, &adj[i]);
            self.screen[i] = assign_screen(self.atomic_numbers[i]);
        }

        if set == BornRadiiSet::Mbondi3 {
            let res_of = &self.atom_residue_indices;
            for i in 0..n {
                let res_name = self.residue_labels[res_of[i]].trim();
                let atom_name = self.atom_names[i].trim();
                if matches!(
                    res_name,
                    "GLU" | "ASP" | "GL4" | "AS4" | "CGLU" | "NGLU" | "CASP" | "NASP"
                ) && (atom_name.starts_with("OE") || atom_name.starts_with("OD"))
                {
                    self.radii[i] = 1.40;
                } else if matches!(res_name, "ARG" | "CARG" | "NARG")
                    && (atom_name.starts_with("HH") || atom_name.starts_with("HE"))
                {
                    self.radii[i] = 1.17;
                }

                // C-terminal carboxylate oxygens (OXT and its sibling carboxylate O).
                if atom_name == "OXT" {
                    self.radii[i] = 1.40;
                    let mut found_sibling = false;
                    for &c in &adj[i] {
                        for &nb in &adj[c] {
                            if nb != i && self.atomic_numbers[nb] == 8 {
                                self.radii[nb] = 1.40;
                                found_sibling = true;
                            }
                        }
                    }
                    if !found_sibling
                        && i > 0
                        && res_of[i - 1] == res_of[i]
                        && self.atomic_numbers[i - 1] == 8
                    {
                        self.radii[i - 1] = 1.40;
                    }
                }
            }
        }

        self.radius_set_label = set.prmtop_label().to_owned();
    }

    /// Assign the intrinsic Born radius (Å) for atom `i` before `mbondi3` residue overrides.
    fn assign_base_radius(&self, i: usize, set: BornRadiiSet, neighbors: &[usize]) -> f64 {
        match self.atomic_numbers[i] {
            1 => match set {
                BornRadiiSet::Bondi => 1.20,
                BornRadiiSet::Mbondi => {
                    for &nb in neighbors {
                        match self.atomic_numbers[nb] {
                            6 | 7 => return 1.30,
                            8 | 16 => return 0.80,
                            _ => {}
                        }
                    }
                    1.20
                }
                BornRadiiSet::Mbondi2 | BornRadiiSet::Mbondi3 => {
                    for &nb in neighbors {
                        if self.atomic_numbers[nb] == 7 {
                            return 1.30;
                        }
                    }
                    1.20
                }
            },
            6 => {
                let amber_type = self.amber_types[i].as_str();
                if amber_type.starts_with("C1")
                    || amber_type.starts_with("C2")
                    || amber_type.starts_with("C3")
                {
                    2.20
                } else {
                    1.70
                }
            }
            7 => 1.55,
            8 => 1.50,
            9 => 1.50,
            14 => 2.10,
            15 => 1.85,
            16 => 1.80,
            17 => 1.70,
            35 => 1.85,
            53 => 1.98,
            _ => 1.50,
        }
    }
}

/// Assign the AMBER Generalized Born screening factor for an element (`unitio.c`).
fn assign_screen(atomic_number: i32) -> f64 {
    match atomic_number {
        1 => 0.85,
        6 => 0.72,
        7 => 0.79,
        8 => 0.85,
        9 => 0.88,
        15 => 0.86,
        16 => 0.96,
        _ => 0.80,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::{Atom, Bond, BondType, LjTable, TopologyBuilder};

    fn make_atom(name: &str, amber_type: &str, atomic_number: i32) -> Atom {
        Atom {
            name: name.into(),
            amber_type: amber_type.into(),
            lj_type: 0,
            charge: 0.0,
            atomic_number,
            mass: 1.0,
            radius: 0.0,
            screen: 0.0,
        }
    }

    fn test_topology() -> Topology {
        let mut b = TopologyBuilder::new("born_test");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.9, 0.1)]));
        let bt = b.add_bond_type(BondType { k: 300.0, r0: 1.0 });

        // Residue 0: TST with C-HC, N-HN, O-HO, S-HS, P, F, Cl, Br, I, Si, Na+
        b.add_residue("TST");
        let c = b.add_atom(make_atom("C1", "CT", 6));
        let hc = b.add_atom(make_atom("HC", "HC", 1));
        let n = b.add_atom(make_atom("N1", "N", 7));
        let hn = b.add_atom(make_atom("HN", "H", 1));
        let o = b.add_atom(make_atom("O1", "OH", 8));
        let ho = b.add_atom(make_atom("HO", "HO", 1));
        let s = b.add_atom(make_atom("S1", "SH", 16));
        let hs = b.add_atom(make_atom("HS", "HS", 1));
        let _p = b.add_atom(make_atom("P1", "P", 15));
        let _f = b.add_atom(make_atom("F1", "F", 9));
        let _cl = b.add_atom(make_atom("CL", "Cl-", 17));
        let _br = b.add_atom(make_atom("BR", "Br-", 35));
        let _i = b.add_atom(make_atom("I1", "I-", 53));
        let _si = b.add_atom(make_atom("SI", "Si", 14));
        let _na = b.add_atom(make_atom("NA", "Na+", 11));
        for (i, j) in [(c, hc), (n, hn), (o, ho), (s, hs)] {
            b.add_bond(Bond { i, j, ty: bt });
        }

        // Residue 1: GLU with OE1, OE2
        b.add_residue("GLU");
        let _oe1 = b.add_atom(make_atom("OE1", "O2", 8));
        let _oe2 = b.add_atom(make_atom("OE2", "O2", 8));

        // Residue 2: ASP with OD1, OD2
        b.add_residue("ASP");
        let _od1 = b.add_atom(make_atom("OD1", "O2", 8));
        let _od2 = b.add_atom(make_atom("OD2", "O2", 8));

        // Residue 3: ARG with NE-HE, NH1-HH11, and C-terminal O + OXT
        b.add_residue("ARG");
        let ne = b.add_atom(make_atom("NE", "N2", 7));
        let he = b.add_atom(make_atom("HE", "H", 1));
        let nh1 = b.add_atom(make_atom("NH1", "N2", 7));
        let hh11 = b.add_atom(make_atom("HH11", "H", 1));
        let _cterm_o = b.add_atom(make_atom("O", "O2", 8));
        let _cterm_oxt = b.add_atom(make_atom("OXT", "O2", 8));
        b.add_bond(Bond {
            i: ne,
            j: he,
            ty: bt,
        });
        b.add_bond(Bond {
            i: nh1,
            j: hh11,
            ty: bt,
        });

        b.build().unwrap()
    }

    #[test]
    fn with_born_radii_assigns_bondi_mbondi_mbondi2_mbondi3_and_preserves_original() {
        let orig = test_topology();
        assert_eq!(orig.radii()[0], 0.0);

        let bondi = orig.with_born_radii(BornRadiiSet::Bondi);
        // Original topology is untouched (immutable).
        assert_eq!(orig.radii()[0], 0.0);
        assert_eq!(bondi.radius_set_label(), "Bondi radii (bondi)");
        // Bondi: all H = 1.20
        assert_eq!(bondi.radii()[1], 1.20, "bondi HC");
        assert_eq!(bondi.radii()[3], 1.20, "bondi HN");
        assert_eq!(bondi.radii()[5], 1.20, "bondi HO");
        assert_eq!(bondi.radii()[7], 1.20, "bondi HS");
        // Heavy atoms
        assert_eq!(bondi.radii()[0], 1.70, "C");
        assert_eq!(bondi.radii()[2], 1.55, "N");
        assert_eq!(bondi.radii()[4], 1.50, "O");
        assert_eq!(bondi.radii()[6], 1.80, "S");
        assert_eq!(bondi.radii()[8], 1.85, "P");
        assert_eq!(bondi.radii()[9], 1.50, "F");
        assert_eq!(bondi.radii()[10], 1.70, "Cl");
        assert_eq!(bondi.radii()[11], 1.85, "Br");
        assert_eq!(bondi.radii()[12], 1.98, "I");
        assert_eq!(bondi.radii()[13], 2.10, "Si");
        assert_eq!(bondi.radii()[14], 1.50, "Na+ default");
        // Screening factors
        assert_eq!(bondi.screen()[0], 0.72, "C screen");
        assert_eq!(bondi.screen()[1], 0.85, "H screen");
        assert_eq!(bondi.screen()[2], 0.79, "N screen");
        assert_eq!(bondi.screen()[4], 0.85, "O screen");
        assert_eq!(bondi.screen()[6], 0.96, "S screen");
        assert_eq!(bondi.screen()[8], 0.86, "P screen");
        assert_eq!(bondi.screen()[9], 0.88, "F screen");
        assert_eq!(bondi.screen()[14], 0.80, "other screen");

        // mbondi: H-C/N = 1.30, H-O/S = 0.80
        let mbondi = orig.with_born_radii(BornRadiiSet::Mbondi);
        assert_eq!(mbondi.radius_set_label(), "modified Bondi radii (mbondi)");
        assert_eq!(mbondi.radii()[1], 1.30, "mbondi HC");
        assert_eq!(mbondi.radii()[3], 1.30, "mbondi HN");
        assert_eq!(mbondi.radii()[5], 0.80, "mbondi HO");
        assert_eq!(mbondi.radii()[7], 0.80, "mbondi HS");

        // mbondi2: H-N = 1.30, all other H = 1.20
        let mbondi2 = orig.with_born_radii(BornRadiiSet::Mbondi2);
        assert_eq!(
            mbondi2.radius_set_label(),
            "H(N)-modified Bondi radii (mbondi2)"
        );
        assert_eq!(mbondi2.radii()[1], 1.20, "mbondi2 HC");
        assert_eq!(mbondi2.radii()[3], 1.30, "mbondi2 HN");
        assert_eq!(mbondi2.radii()[5], 1.20, "mbondi2 HO");
        assert_eq!(mbondi2.radii()[7], 1.20, "mbondi2 HS");
        assert_eq!(mbondi2.radii()[15], 1.50, "mbondi2 GLU OE1");
        assert_eq!(mbondi2.radii()[20], 1.30, "mbondi2 ARG HE");
        assert_eq!(mbondi2.radii()[22], 1.30, "mbondi2 ARG HH11");
        assert_eq!(mbondi2.radii()[23], 1.50, "mbondi2 C-term O");
        assert_eq!(mbondi2.radii()[24], 1.50, "mbondi2 C-term OXT");

        // mbondi3: mbondi2 + GLU OE*/ASP OD*/C-term O,OXT = 1.40, ARG HH*/HE = 1.17
        let mbondi3 = orig.with_born_radii(BornRadiiSet::Mbondi3);
        assert_eq!(
            mbondi3.radius_set_label(),
            "ArgH and AspGluO modified Bondi2 radii (mbondi3)"
        );
        assert_eq!(mbondi3.radii()[1], 1.20, "mbondi3 HC");
        assert_eq!(mbondi3.radii()[3], 1.30, "mbondi3 HN");
        assert_eq!(mbondi3.radii()[15], 1.40, "mbondi3 GLU OE1");
        assert_eq!(mbondi3.radii()[16], 1.40, "mbondi3 GLU OE2");
        assert_eq!(mbondi3.radii()[17], 1.40, "mbondi3 ASP OD1");
        assert_eq!(mbondi3.radii()[18], 1.40, "mbondi3 ASP OD2");
        assert_eq!(mbondi3.radii()[20], 1.17, "mbondi3 ARG HE");
        assert_eq!(mbondi3.radii()[22], 1.17, "mbondi3 ARG HH11");
        assert_eq!(mbondi3.radii()[23], 1.40, "mbondi3 C-term O");
        assert_eq!(mbondi3.radii()[24], 1.40, "mbondi3 C-term OXT");
    }
}
