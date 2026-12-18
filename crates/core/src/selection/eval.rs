//! Evaluator for selection expressions against an Topology.

use crate::selection::ast::*;
use crate::selection::error::{check_coordinate_count, SelectionError};
use crate::selection::keywords;
use crate::topology::Topology;

/// Context for evaluating selection expressions.
pub struct SelectionContext<'a> {
    pub topology: &'a Topology,
    pub coordinates: Option<&'a [[f64; 3]]>,
}

impl<'a> SelectionContext<'a> {
    pub fn new(topology: &'a Topology) -> Self {
        Self {
            topology,
            coordinates: None,
        }
    }

    pub fn with_coordinates(topology: &'a Topology, coordinates: &'a [[f64; 3]]) -> Self {
        Self {
            topology,
            coordinates: Some(coordinates),
        }
    }

    /// Parse and evaluate a selection expression string, returning sorted atom indices.
    pub fn eval_str(&self, expr: &str) -> Result<Vec<usize>, SelectionError> {
        let ast = crate::selection::parser::parse_selection(expr)?;
        self.eval(&ast)
    }

    /// Evaluate an AST expression, returning sorted atom indices.
    pub fn eval(&self, expr: &Expr) -> Result<Vec<usize>, SelectionError> {
        if let Some(coords) = self.coordinates {
            check_coordinate_count(coords, self.topology.n_atoms())?;
        }
        let mask = self.eval_mask(expr)?;
        Ok(mask_to_indices(&mask))
    }

    fn eval_mask(&self, expr: &Expr) -> Result<Vec<bool>, SelectionError> {
        let n = self.topology.n_atoms();
        match expr {
            Expr::And(lhs, rhs) => {
                let mut a = self.eval_mask(lhs)?;
                let b = self.eval_mask(rhs)?;
                for (x, y) in a.iter_mut().zip(b) {
                    *x &= y;
                }
                Ok(a)
            }
            Expr::Or(lhs, rhs) => {
                let mut a = self.eval_mask(lhs)?;
                let b = self.eval_mask(rhs)?;
                for (x, y) in a.iter_mut().zip(b) {
                    *x |= y;
                }
                Ok(a)
            }
            Expr::Not(inner) => {
                let mut a = self.eval_mask(inner)?;
                for x in &mut a {
                    *x = !*x;
                }
                Ok(a)
            }
            Expr::NameMatch { field, pattern } => {
                let mut mask = vec![false; n];
                match field {
                    StringField::Name => {
                        let names = self.topology.atom_names();
                        for (m, name) in mask.iter_mut().zip(names.iter()) {
                            *m = pattern.matches(name.trim());
                        }
                    }
                    StringField::Resname => {
                        let labels = self.topology.residue_labels();
                        for (r, label) in labels.iter().enumerate() {
                            if pattern.matches(label.trim()) {
                                mask[self.topology.residue_range(r)].fill(true);
                            }
                        }
                    }
                    StringField::Type => {
                        let types = self.topology.amber_types();
                        for (m, ty) in mask.iter_mut().zip(types.iter()) {
                            *m = pattern.matches(ty.trim());
                        }
                    }
                }
                Ok(mask)
            }
            Expr::NumericCmp { field, op, value } => {
                let mut mask = vec![false; n];
                let rhs = *value;
                match field {
                    NumericField::Mass => {
                        for (m, &lhs) in mask.iter_mut().zip(self.topology.masses().iter()) {
                            *m = op.compare(lhs, rhs);
                        }
                    }
                    NumericField::Charge => {
                        for (m, &lhs) in mask.iter_mut().zip(self.topology.charges().iter()) {
                            *m = op.compare(lhs, rhs);
                        }
                    }
                    NumericField::Radius => {
                        for (m, &lhs) in mask.iter_mut().zip(self.topology.radii().iter()) {
                            *m = op.compare(lhs, rhs);
                        }
                    }
                    NumericField::Sigma => {
                        for (i, m) in mask.iter_mut().enumerate() {
                            *m = op.compare(self.topology.lj_sigma_epsilon(i).0, rhs);
                        }
                    }
                    NumericField::Epsilon => {
                        for (i, m) in mask.iter_mut().enumerate() {
                            *m = op.compare(self.topology.lj_sigma_epsilon(i).1, rhs);
                        }
                    }
                }
                Ok(mask)
            }
            Expr::RangeSelect { field, ranges } => {
                let mut mask = vec![false; n];
                match field {
                    RangeField::Resid => {
                        for r in 0..self.topology.n_residues() {
                            let val = (r as i64) + 1;
                            if ranges.iter().any(|rng| rng.contains(val)) {
                                mask[self.topology.residue_range(r)].fill(true);
                            }
                        }
                    }
                    RangeField::Resindex => {
                        for r in 0..self.topology.n_residues() {
                            let val = r as i64;
                            if ranges.iter().any(|rng| rng.contains(val)) {
                                mask[self.topology.residue_range(r)].fill(true);
                            }
                        }
                    }
                    RangeField::Index => {
                        for (i, m) in mask.iter_mut().enumerate() {
                            let val = i as i64;
                            *m = ranges.iter().any(|rng| rng.contains(val));
                        }
                    }
                }
                Ok(mask)
            }
            Expr::Within { distance, inner } => {
                let coords = self.coordinates.ok_or_else(|| {
                    SelectionError::new("'within' selection requires coordinates")
                })?;
                let inner_mask = self.eval_mask(inner)?;
                let inner_indices: Vec<usize> = mask_to_indices(&inner_mask);
                let cutoff_sq = distance * distance;
                let mask = within_cell_list(coords, &inner_indices, cutoff_sq, n);
                Ok(mask)
            }
            Expr::Convenience(kw) => self.eval_convenience(*kw),
        }
    }

    fn eval_convenience(&self, kw: ConvenienceKeyword) -> Result<Vec<bool>, SelectionError> {
        let n = self.topology.n_atoms();
        match kw {
            ConvenienceKeyword::All => Ok(vec![true; n]),
            ConvenienceKeyword::None => Ok(vec![false; n]),
            ConvenienceKeyword::Protein => {
                let mut mask = vec![false; n];
                let labels = self.topology.residue_labels();
                for (r, resname) in labels.iter().enumerate() {
                    if keywords::is_protein_selection_residue(resname) {
                        mask[self.topology.residue_range(r)].fill(true);
                    }
                }
                Ok(mask)
            }
            ConvenienceKeyword::Water => {
                let mut mask = vec![false; n];
                let labels = self.topology.residue_labels();
                for (r, resname) in labels.iter().enumerate() {
                    if keywords::is_water_residue(resname) {
                        mask[self.topology.residue_range(r)].fill(true);
                    }
                }
                Ok(mask)
            }
            ConvenienceKeyword::Backbone => {
                let mut mask = vec![false; n];
                let labels = self.topology.residue_labels();
                let atom_names = self.topology.atom_names();
                for (r, resname) in labels.iter().enumerate() {
                    if keywords::is_protein_selection_residue(resname) {
                        for i in self.topology.residue_range(r) {
                            mask[i] = keywords::is_backbone_atom(&atom_names[i]);
                        }
                    }
                }
                Ok(mask)
            }
            ConvenienceKeyword::Sidechain => {
                let mut mask = vec![false; n];
                let labels = self.topology.residue_labels();
                let atom_names = self.topology.atom_names();
                for (r, resname) in labels.iter().enumerate() {
                    if keywords::is_protein_selection_residue(resname) {
                        for i in self.topology.residue_range(r) {
                            mask[i] = !keywords::is_backbone_atom(&atom_names[i]);
                        }
                    }
                }
                Ok(mask)
            }
            ConvenienceKeyword::Hydrogen => {
                let mut mask = vec![false; n];
                for (m, &mass) in mask.iter_mut().zip(self.topology.masses().iter()) {
                    *m = mass < 1.1;
                }
                Ok(mask)
            }
        }
    }
}

fn mask_to_indices(mask: &[bool]) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &b)| if b { Some(i) } else { None })
        .collect()
}

const MAX_WITHIN_CELLS: usize = 262_144;

/// Bounded flat CSR cell-list spatial query for "within" selections.
/// Builds a flat CSR cell list strictly over `source_indices` and probes only atoms
/// inside `[source_lo - cutoff, source_hi + cutoff]`, stopping on the first hit per atom.
fn within_cell_list(
    coords: &[[f64; 3]],
    source_indices: &[usize],
    cutoff_sq: f64,
    n_atoms: usize,
) -> Vec<bool> {
    let mut mask = vec![false; n_atoms];
    if source_indices.is_empty() {
        return mask;
    }

    let cutoff = cutoff_sq.sqrt();
    let first = coords[source_indices[0]];
    let mut src_lo = first;
    let mut src_hi = first;
    for &si in &source_indices[1..] {
        let c = coords[si];
        for d in 0..3 {
            if c[d] < src_lo[d] {
                src_lo[d] = c[d];
            }
            if c[d] > src_hi[d] {
                src_hi[d] = c[d];
            }
        }
    }

    let box_lo = [src_lo[0] - cutoff, src_lo[1] - cutoff, src_lo[2] - cutoff];
    let box_hi = [src_hi[0] + cutoff, src_hi[1] + cutoff, src_hi[2] + cutoff];

    let cell_size = cutoff.max(0.1);
    let inv_cell = 1.0 / cell_size;
    let nx = (((src_hi[0] - src_lo[0]) * inv_cell).floor() as usize + 1).max(1);
    let ny = (((src_hi[1] - src_lo[1]) * inv_cell).floor() as usize + 1).max(1);
    let nz = (((src_hi[2] - src_lo[2]) * inv_cell).floor() as usize + 1).max(1);
    let total_cells = nx.saturating_mul(ny).saturating_mul(nz);

    if total_cells > MAX_WITHIN_CELLS {
        // Fallback for extremely sparse/small-cutoff queries: AABB-filtered direct scan.
        for (j, c) in coords.iter().enumerate() {
            if c[0] < box_lo[0]
                || c[0] > box_hi[0]
                || c[1] < box_lo[1]
                || c[1] > box_hi[1]
                || c[2] < box_lo[2]
                || c[2] > box_hi[2]
            {
                continue;
            }
            for &si in source_indices {
                let s = coords[si];
                let dx = c[0] - s[0];
                let dy = c[1] - s[1];
                let dz = c[2] - s[2];
                if dx * dx + dy * dy + dz * dz <= cutoff_sq {
                    mask[j] = true;
                    break;
                }
            }
        }
        return mask;
    }

    // Build flat CSR cell list over `source_indices`.
    let mut offsets = vec![0u32; total_cells + 1];
    for &si in source_indices {
        let c = coords[si];
        let cx = (((c[0] - src_lo[0]) * inv_cell) as usize).min(nx - 1);
        let cy = (((c[1] - src_lo[1]) * inv_cell) as usize).min(ny - 1);
        let cz = (((c[2] - src_lo[2]) * inv_cell) as usize).min(nz - 1);
        offsets[(cx * ny + cy) * nz + cz + 1] += 1;
    }
    for i in 1..=total_cells {
        offsets[i] += offsets[i - 1];
    }
    let mut entries = vec![0usize; source_indices.len()];
    let mut cursor = offsets[..total_cells].to_vec();
    for &si in source_indices {
        let c = coords[si];
        let cx = (((c[0] - src_lo[0]) * inv_cell) as usize).min(nx - 1);
        let cy = (((c[1] - src_lo[1]) * inv_cell) as usize).min(ny - 1);
        let cz = (((c[2] - src_lo[2]) * inv_cell) as usize).min(nz - 1);
        let cell = (cx * ny + cy) * nz + cz;
        let dst = cursor[cell] as usize;
        entries[dst] = si;
        cursor[cell] += 1;
    }

    let nxi = nx as isize;
    let nyi = ny as isize;
    let nzi = nz as isize;

    for (j, c) in coords.iter().enumerate() {
        if c[0] < box_lo[0]
            || c[0] > box_hi[0]
            || c[1] < box_lo[1]
            || c[1] > box_hi[1]
            || c[2] < box_lo[2]
            || c[2] > box_hi[2]
        {
            continue;
        }
        let cx = (((c[0] - src_lo[0]) * inv_cell).floor() as isize).clamp(0, nxi - 1);
        let cy = (((c[1] - src_lo[1]) * inv_cell).floor() as isize).clamp(0, nyi - 1);
        let cz = (((c[2] - src_lo[2]) * inv_cell).floor() as isize).clamp(0, nzi - 1);

        let x0 = (cx - 1).max(0);
        let x1 = (cx + 1).min(nxi - 1);
        let y0 = (cy - 1).max(0);
        let y1 = (cy + 1).min(nyi - 1);
        let z0 = (cz - 1).max(0);
        let z1 = (cz + 1).min(nzi - 1);

        'probe: for ix in x0..=x1 {
            let x_base = (ix as usize) * ny;
            for iy in y0..=y1 {
                let xy_base = (x_base + iy as usize) * nz;
                let start = offsets[xy_base + z0 as usize] as usize;
                let end = offsets[xy_base + z1 as usize + 1] as usize;
                for &si in &entries[start..end] {
                    let s = coords[si];
                    let dx = c[0] - s[0];
                    let dy = c[1] - s[1];
                    let dz = c[2] - s[2];
                    if dx * dx + dy * dy + dz * dz <= cutoff_sq {
                        mask[j] = true;
                        break 'probe;
                    }
                }
            }
        }
    }

    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_topology() -> Topology {
        crate::selection::test_topology()
    }

    #[test]
    fn test_select_name() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("name CA").unwrap();
        assert_eq!(result, vec![1]);
    }

    #[test]
    fn test_select_name_glob() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("name H*").unwrap();
        assert_eq!(result, vec![4, 5]);
    }

    #[test]
    fn test_select_resname() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("resname ALA").unwrap();
        assert_eq!(result, vec![0, 1, 2]);
    }

    #[test]
    fn test_select_resid() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        // resid is 1-based, so resid 1 = residue index 0 = ALA
        let result = ctx.eval_str("resid 1").unwrap();
        assert_eq!(result, vec![0, 1, 2]);
    }

    #[test]
    fn test_select_resid_range() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("resid 1-2").unwrap();
        assert_eq!(result, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_select_index() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("index 0").unwrap();
        assert_eq!(result, vec![0]);
    }

    #[test]
    fn test_select_mass() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("mass > 13.0").unwrap();
        assert_eq!(result, vec![0, 3]); // N=14, O=16
    }

    #[test]
    fn test_select_and() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("resname ALA and name CA").unwrap();
        assert_eq!(result, vec![1]);
    }

    #[test]
    fn test_select_or() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("name N or name O").unwrap();
        assert_eq!(result, vec![0, 3]);
    }

    #[test]
    fn test_select_not() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("not resname WAT").unwrap();
        assert_eq!(result, vec![0, 1, 2]);
    }

    #[test]
    fn test_select_protein() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("protein").unwrap();
        assert_eq!(result, vec![0, 1, 2]);
    }

    #[test]
    fn test_select_water() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("water").unwrap();
        assert_eq!(result, vec![3, 4, 5]);
    }

    #[test]
    fn test_select_hydrogen() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("hydrogen").unwrap();
        assert_eq!(result, vec![4, 5]);
    }

    #[test]
    fn test_select_backbone() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("backbone").unwrap();
        assert_eq!(result, vec![0, 1, 2]); // N, CA, C are all backbone in ALA
    }

    #[test]
    fn test_select_sidechain() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("sidechain").unwrap();
        // ALA atoms: N, CA, C — all backbone, so sidechain is empty for this mini topology
        assert!(result.is_empty());
    }

    #[test]
    fn test_select_all() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("all").unwrap();
        assert_eq!(result, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_select_none() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("none").unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_select_negative_charge() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("charge < -0.1").unwrap();
        assert_eq!(result, vec![1, 3]); // charges -0.2 and -0.4
    }

    #[test]
    fn test_select_within() {
        let top = make_test_topology();
        let coords: Vec<[f64; 3]> = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.5, 0.0, 0.0],
            [11.0, 0.0, 0.0],
        ];
        let ctx = SelectionContext::with_coordinates(&top, &coords);
        // Select atoms within 1.5 of resname WAT (atoms 3,4,5 at x=10,10.5,11)
        let result = ctx.eval_str("within 1.5 of resname ALA").unwrap();
        // ALA atoms at 0,1,2. Within 1.5: atoms 0,1,2 (self) — all within 1.5 of each other
        assert_eq!(result, vec![0, 1, 2]);

        // Now test from WAT side
        let result = ctx.eval_str("within 1.5 of resname WAT").unwrap();
        assert_eq!(result, vec![3, 4, 5]);
    }

    #[test]
    fn test_within_requires_coordinates() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("within 5.0 of resname ALA");
        assert!(result.is_err());
    }

    #[test]
    fn test_complex_expression() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        let result = ctx.eval_str("(protein or water) and not hydrogen").unwrap();
        assert_eq!(result, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_select_resindex() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        // resindex is 0-based, so resindex 0 = first residue = ALA
        let result = ctx.eval_str("resindex 0").unwrap();
        assert_eq!(result, vec![0, 1, 2]);
    }

    #[test]
    fn test_select_resindex_range() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        // resindex 0-1 is inclusive [0, 1], selecting both residues
        let result = ctx.eval_str("resindex 0-1").unwrap();
        assert_eq!(result, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_select_resindex_half_open() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        // resindex 0:1 is half-open [0, 1), selecting only residue 0
        let result = ctx.eval_str("resindex 0:1").unwrap();
        assert_eq!(result, vec![0, 1, 2]);

        // resindex 0:2 is half-open [0, 2), selecting residues 0 and 1
        let result = ctx.eval_str("resindex 0:2").unwrap();
        assert_eq!(result, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_select_resid_half_open() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        // resid 1:2 is half-open [1, 2) in 1-based terms, selecting only resid 1
        let result = ctx.eval_str("resid 1:2").unwrap();
        assert_eq!(result, vec![0, 1, 2]);

        // resid 1:3 is half-open [1, 3), selecting resids 1 and 2 (all atoms)
        let result = ctx.eval_str("resid 1:3").unwrap();
        assert_eq!(result, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_resid_vs_resindex_equivalence() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        // These should be equivalent: resindex 0:2 and resid 1:3
        // Both select residues 0 and 1 (resids 1 and 2)
        let resindex_result = ctx.eval_str("resindex 0:2").unwrap();
        let resid_result = ctx.eval_str("resid 1:3").unwrap();
        assert_eq!(resindex_result, resid_result);
    }

    #[test]
    fn test_select_lj_in_angstrom_and_kcal() {
        let top = make_test_topology();
        let ctx = SelectionContext::new(&top);
        // Type 0: Rmin/2 1.9 Å → σ = 3.8 / 2^(1/6) ≈ 3.39 Å, ε 0.12 kcal/mol.
        // Type 1: Rmin/2 1.5 Å → σ ≈ 2.67 Å, ε 0.07 kcal/mol.
        assert_eq!(ctx.eval_str("sigma > 3.0").unwrap(), vec![0, 2, 4, 5]);
        assert_eq!(ctx.eval_str("epsilon < 0.1").unwrap(), vec![1, 3]);
    }
}
