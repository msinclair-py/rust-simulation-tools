//! Rectangular box solvation with OPC water.
//!
//! Implements the solvation algorithm based on AMBER's `zToolSolvateAndShell`:
//!
//! 1. Center the solute at the origin.
//! 2. Compute the solute bounding box.
//! 3. Determine target box dimensions: `bbox_size + 2 * buffer`.
//! 4. Tile pre-equilibrated water box replicas to fill the volume.
//! 5. Remove water molecules that clash with the solute (cell-list
//!    accelerated): as in tleap, a water is rejected when any of its atoms is
//!    closer to a solute atom than `closeness` times the sum of their van der
//!    Waals radii.
//! 6. Remove water molecules whose oxygen falls outside the target box.
//! 7. Remove water molecules that clash with a periodic image of another
//!    (the box is not a whole number of template periods, so the cut faces
//!    do not match up across the boundary).
//! 8. Add surviving waters as WAT residues and set periodic box dimensions.

use rst_core::element;
use rst_core::forcefield::atom_types::element_from_type;
use rst_core::forcefield::residue_lib::ResidueTemplate;

use crate::system::{Atom, Bond, Residue, System};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for solvation.
pub struct SolvateConfig {
    /// Buffer distance in Angstroms on each side of the solute.
    pub buffer: f64,
    /// Scale factor on the sum of solute and solvent van der Waals radii
    /// below which a water is rejected (tleap's `closeness`, default 1.0).
    pub closeness: f64,
}

impl Default for SolvateConfig {
    fn default() -> Self {
        Self {
            buffer: 12.0,
            closeness: 1.0,
        }
    }
}

/// Closest allowed oxygen-oxygen distance between a water and a periodic
/// image of another (Å). Liquid water's first O-O peak is about 2.8 Å.
const MIN_PERIODIC_OO: f64 = 2.5;

/// Return up to 3 distinct periodic neighbor cell coordinates along one axis.
#[inline]
fn periodic_axis_neighbors(c: usize, n: usize) -> ([usize; 3], usize) {
    if n == 1 {
        ([0, 0, 0], 1)
    } else if n == 2 {
        ([0, 1, 0], 2)
    } else {
        let prev = if c == 0 { n - 1 } else { c - 1 };
        let next = if c + 1 == n { 0 } else { c + 1 };
        ([prev, c, next], 3)
    }
}

/// Drop waters whose oxygen is within `min_oo` of the periodic image of an
/// oxygen already kept. Only contacts across a box face count: waters inside
/// the box come from a pre-equilibrated template and never clash.
/// `box_dims` is centred at the origin.
///
/// Returns the indices of surviving waters into the flat `waters` buffer
/// (where water `w` occupies `w * atoms_per_water .. (w + 1) * atoms_per_water`).
fn drop_periodic_clashes(
    waters: &[[f64; 3]],
    atoms_per_water: usize,
    oxygen_idx: usize,
    box_dims: [f64; 3],
    min_oo: f64,
) -> Vec<usize> {
    let n_waters = waters.len() / atoms_per_water;
    let half_box = [box_dims[0] * 0.5, box_dims[1] * 0.5, box_dims[2] * 0.5];
    let interior_limit = [
        half_box[0] - min_oo - 1e-9,
        half_box[1] - min_oo - 1e-9,
        half_box[2] - min_oo - 1e-9,
    ];
    let min_oo_sq = min_oo * min_oo;
    let inv_box = [1.0 / box_dims[0], 1.0 / box_dims[1], 1.0 / box_dims[2]];

    let n_cells = box_dims.map(|b| ((b / min_oo).floor() as usize).max(1));
    let ny = n_cells[1];
    let nz = n_cells[2];
    let total_cells = n_cells[0] * ny * nz;

    let cell_of = |o: &[f64; 3]| -> [usize; 3] {
        let mut c = [0usize; 3];
        for d in 0..3 {
            let frac = (o[d] + half_box[d]) * inv_box[d];
            c[d] = ((frac * n_cells[d] as f64).floor() as isize).rem_euclid(n_cells[d] as isize)
                as usize;
        }
        c
    };

    // Intrusive linked list over the dense 3D periodic cell grid, storing only
    // boundary waters (interior waters cannot clash across any periodic face).
    let mut head: Vec<u32> = vec![u32::MAX; total_cells];
    let mut next: Vec<u32> = Vec::new();
    let mut boundary_oxygens: Vec<[f64; 3]> = Vec::new();
    let mut kept: Vec<usize> = Vec::with_capacity(n_waters);

    for w in 0..n_waters {
        let o = waters[w * atoms_per_water + oxygen_idx];
        if o[0].abs() < interior_limit[0]
            && o[1].abs() < interior_limit[1]
            && o[2].abs() < interior_limit[2]
        {
            kept.push(w);
            continue;
        }

        let c = cell_of(&o);
        let (xs, nx_len) = periodic_axis_neighbors(c[0], n_cells[0]);
        let (ys, ny_len) = periodic_axis_neighbors(c[1], n_cells[1]);
        let (zs, nz_len) = periodic_axis_neighbors(c[2], n_cells[2]);

        let mut clashes = false;
        'search: for &cx in &xs[..nx_len] {
            for &cy in &ys[..ny_len] {
                let row = (cx * ny + cy) * nz;
                for &cz in &zs[..nz_len] {
                    let mut entry = head[row + cz];
                    while entry != u32::MAX {
                        let other = boundary_oxygens[entry as usize];
                        let mut wrapped = false;
                        let mut r2 = 0.0;
                        for d in 0..3 {
                            let delta = o[d] - other[d];
                            let shift = (delta * inv_box[d]).round();
                            wrapped |= shift != 0.0;
                            let m = delta - shift * box_dims[d];
                            r2 += m * m;
                        }
                        if wrapped && r2 < min_oo_sq {
                            clashes = true;
                            break 'search;
                        }
                        entry = next[entry as usize];
                    }
                }
            }
        }

        if !clashes {
            let cell_idx = (c[0] * ny + c[1]) * nz + c[2];
            let entry_idx = boundary_oxygens.len() as u32;
            boundary_oxygens.push(o);
            next.push(head[cell_idx]);
            head[cell_idx] = entry_idx;
            kept.push(w);
        }
    }

    kept
}

// ---------------------------------------------------------------------------
// Dense 3D CSR cell list for solute proximity queries
// ---------------------------------------------------------------------------

/// A dense 3D spatial grid (CSR layout) for fast proximity queries against
/// solute atoms.
struct CellList {
    origin: [f64; 3],
    inv_cell_size: f64,
    dims: [usize; 3],
    offsets: Vec<usize>,
    atom_indices: Vec<usize>,
}

impl CellList {
    /// Build a dense 3D CSR cell list over `positions` bounded by `[bbox_min, bbox_max]`.
    fn build(
        positions: &[[f64; 3]],
        bbox_min: [f64; 3],
        bbox_max: [f64; 3],
        cell_size: f64,
    ) -> Self {
        let inv_cell_size = 1.0 / cell_size;
        let dims = [
            (((bbox_max[0] - bbox_min[0]) * inv_cell_size).floor() as usize) + 1,
            (((bbox_max[1] - bbox_min[1]) * inv_cell_size).floor() as usize) + 1,
            (((bbox_max[2] - bbox_min[2]) * inv_cell_size).floor() as usize) + 1,
        ];
        let [nx, ny, nz] = dims;
        let n_cells = nx * ny * nz;
        let mut counts = vec![0usize; n_cells];

        let cell_of = |pos: &[f64; 3]| -> usize {
            let ix = (((pos[0] - bbox_min[0]) * inv_cell_size).floor() as isize)
                .clamp(0, nx as isize - 1) as usize;
            let iy = (((pos[1] - bbox_min[1]) * inv_cell_size).floor() as isize)
                .clamp(0, ny as isize - 1) as usize;
            let iz = (((pos[2] - bbox_min[2]) * inv_cell_size).floor() as isize)
                .clamp(0, nz as isize - 1) as usize;
            (ix * ny + iy) * nz + iz
        };

        for pos in positions {
            counts[cell_of(pos)] += 1;
        }

        let mut offsets = Vec::with_capacity(n_cells + 1);
        let mut sum = 0usize;
        offsets.push(0);
        for c in counts {
            sum += c;
            offsets.push(sum);
        }

        let mut cursor = offsets[..n_cells].to_vec();
        let mut atom_indices = vec![0usize; positions.len()];
        for (i, pos) in positions.iter().enumerate() {
            let cell = cell_of(pos);
            atom_indices[cursor[cell]] = i;
            cursor[cell] += 1;
        }

        Self {
            origin: bbox_min,
            inv_cell_size,
            dims,
            offsets,
            atom_indices,
        }
    }

    /// Whether any query atom is closer to an indexed atom than `closeness`
    /// times the sum of their radii. The cell size must be at least the
    /// largest such cutoff.
    ///
    /// Returns `true` at the first collision found (short-circuits).
    fn any_overlap(
        &self,
        query_positions: &[[f64; 3]],
        query_radii: &[f64],
        all_positions: &[[f64; 3]],
        all_radii: &[f64],
        closeness: f64,
    ) -> bool {
        let [nx, ny, nz] = self.dims;
        let nx_i = nx as isize;
        let ny_i = ny as isize;
        let nz_i = nz as isize;

        for (qpos, &qr) in query_positions.iter().zip(query_radii) {
            let cx = ((qpos[0] - self.origin[0]) * self.inv_cell_size).floor() as isize;
            let cy = ((qpos[1] - self.origin[1]) * self.inv_cell_size).floor() as isize;
            let cz = ((qpos[2] - self.origin[2]) * self.inv_cell_size).floor() as isize;

            if cx + 1 < 0 || cx > nx_i || cy + 1 < 0 || cy > ny_i || cz + 1 < 0 || cz > nz_i {
                continue;
            }

            let x0 = (cx - 1).max(0) as usize;
            let x1 = (cx + 1).min(nx_i - 1) as usize;
            let y0 = (cy - 1).max(0) as usize;
            let y1 = (cy + 1).min(ny_i - 1) as usize;
            let z0 = (cz - 1).max(0) as usize;
            let z1 = (cz + 1).min(nz_i - 1) as usize;

            for ix in x0..=x1 {
                for iy in y0..=y1 {
                    let row = (ix * ny + iy) * nz;
                    for iz in z0..=z1 {
                        let cell = row + iz;
                        let start = self.offsets[cell];
                        let end = self.offsets[cell + 1];
                        for &idx in &self.atom_indices[start..end] {
                            let sp = &all_positions[idx];
                            let dx = qpos[0] - sp[0];
                            let dy = qpos[1] - sp[1];
                            let dz = qpos[2] - sp[2];
                            let dist_sq = dx * dx + dy * dy + dz * dz;
                            let cutoff = closeness * (qr + all_radii[idx]);
                            if dist_sq < cutoff * cutoff {
                                return true;
                            }
                        }
                    }
                }
            }
        }

        false
    }
}

// ---------------------------------------------------------------------------
// Water molecule extraction from the solvent box template
// ---------------------------------------------------------------------------

/// Per-atom properties of a single water molecule derived from the loaded
/// water box template.
struct WaterAtomProto {
    name: String,
    atom_type: String,
    element: String,
    charge: f64,
    mass: f64,
    atomic_number: i32,
}

/// Template-derived prototype for one water molecule (3-point, 4-point, etc.).
struct WaterPrototype {
    residue_name: String,
    atoms: Vec<WaterAtomProto>,
    bonds: Vec<(usize, usize)>,
    oxygen_idx: usize,
}

/// Extract the water prototype (atom names, types, charges, masses, atomic
/// numbers, bonds) and all water molecule positions (in a flat buffer of
/// `n_waters * atoms_per_water` entries) from `template`.
fn extract_water_template(
    template: &ResidueTemplate,
) -> Result<(WaterPrototype, Vec<[f64; 3]>, f64), String> {
    let first_res = template
        .residues
        .first()
        .ok_or("Water template has no sub-residues")?;
    let atoms_per_water = first_res.atom_count;
    if atoms_per_water == 0 {
        return Err("Water template sub-residue has 0 atoms".to_string());
    }
    let first_start = first_res.start_atom;
    let first_end = first_start + atoms_per_water;
    if first_end > template.atoms.len() || first_end > template.positions.len() {
        return Err(format!(
            "Water template '{}' sub-residue range {}..{} exceeds atom/position count",
            template.name, first_start, first_end
        ));
    }

    let mut proto_atoms = Vec::with_capacity(atoms_per_water);
    for ta in &template.atoms[first_start..first_end] {
        let (atomic_number, elem_str) = if ta.element_number == 0 {
            (0, "")
        } else if ta.element_number > 0 {
            let sym = element::from_atomic_number(ta.element_number as u8)
                .map(|e| e.symbol)
                .or_else(|| element_from_type(&ta.atom_type))
                .unwrap_or("");
            (ta.element_number, sym)
        } else {
            let sym = element_from_type(&ta.atom_type).unwrap_or("");
            (element::atomic_number(sym) as i32, sym)
        };
        let mass = if atomic_number == 0 {
            0.0
        } else {
            element::mass(elem_str)
        };

        proto_atoms.push(WaterAtomProto {
            name: ta.name.clone(),
            atom_type: ta.atom_type.clone(),
            element: elem_str.to_string(),
            charge: ta.charge,
            mass,
            atomic_number,
        });
    }

    let oxygen_idx = proto_atoms
        .iter()
        .position(|a| a.atomic_number == 8 || a.element == "O" || a.name.starts_with('O'))
        .unwrap_or(0);

    let bonds: Vec<(usize, usize)> = template
        .bonds
        .iter()
        .filter(|b| {
            b.atom1 >= first_start
                && b.atom1 < first_end
                && b.atom2 >= first_start
                && b.atom2 < first_end
        })
        .map(|b| (b.atom1 - first_start, b.atom2 - first_start))
        .collect();

    let residue_name = if first_res.name.trim().is_empty() {
        "WAT".to_string()
    } else {
        first_res.name.clone()
    };

    let prototype = WaterPrototype {
        residue_name,
        atoms: proto_atoms,
        bonds,
        oxygen_idx,
    };

    let mut waters = Vec::with_capacity(template.residues.len() * atoms_per_water);
    let mut max_offset_sq = 0.0_f64;
    for sub_res in &template.residues {
        if sub_res.atom_count != atoms_per_water {
            return Err(format!(
                "Inconsistent water atom count in template '{}': expected {}, found {} \
                 in sub-residue '{}'",
                template.name, atoms_per_water, sub_res.atom_count, sub_res.name
            ));
        }
        let start = sub_res.start_atom;
        let end = start + atoms_per_water;
        if end > template.positions.len() {
            return Err(format!(
                "Water template '{}' sub-residue range {}..{} exceeds position count {}",
                template.name,
                start,
                end,
                template.positions.len()
            ));
        }
        let slice = &template.positions[start..end];
        let o_pos = slice[oxygen_idx];
        for p in slice {
            let dx = p[0] - o_pos[0];
            let dy = p[1] - o_pos[1];
            let dz = p[2] - o_pos[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > max_offset_sq {
                max_offset_sq = d2;
            }
        }
        waters.extend_from_slice(slice);
    }

    Ok((prototype, waters, max_offset_sq.sqrt()))
}

// ---------------------------------------------------------------------------
// Public solvation entry point
// ---------------------------------------------------------------------------

/// Solvate the system in a rectangular box of OPC water.
///
/// Uses the pre-equilibrated water box template (OPCBOX from solvents.lib)
/// to fill a rectangular box around the solute with a specified buffer distance.
///
/// # Algorithm
///
/// 1. Center solute at origin.
/// 2. Calculate solute bounding box.
/// 3. Compute target box: `box_dim = bbox_size + 2 * buffer`.
/// 4. Determine how many template replicas are needed in each dimension.
/// 5. Tile water molecules, offsetting by replica vectors.
/// 6. Remove any water molecule that has an atom within `closeness` of any
///    solute atom (cell-list accelerated).
/// 7. Remove any water molecule whose oxygen is outside the target box.
/// 8. Add surviving water molecules to the system and set box dimensions.
///
/// # Arguments
///
/// * `system` - The solute system to solvate (modified in place).
/// * `water_template` - The OPCBOX residue template from the force field library.
/// * `config` - Solvation parameters (buffer, closeness).
///
/// # Errors
///
/// Returns `Err` if the template lacks box dimensions, contains malformed
/// sub-residues, or the system has no atoms.
pub fn solvate_box(
    system: &mut System,
    water_template: &ResidueTemplate,
    config: &SolvateConfig,
    vdw_radius: &dyn Fn(&str) -> Option<f64>,
) -> Result<(), String> {
    // -----------------------------------------------------------------------
    // Validate inputs
    // -----------------------------------------------------------------------
    if system.atoms.is_empty() {
        return Err("Cannot solvate an empty system".to_string());
    }

    let template_box = water_template
        .box_dimensions
        .ok_or("Water template has no box_dimensions")?;

    if template_box[0] <= 0.0 || template_box[1] <= 0.0 || template_box[2] <= 0.0 {
        return Err(format!(
            "Invalid template box dimensions: [{}, {}, {}]",
            template_box[0], template_box[1], template_box[2]
        ));
    }

    // -----------------------------------------------------------------------
    // Step 1: Center solute at origin
    // -----------------------------------------------------------------------
    system.center_at_origin();

    // -----------------------------------------------------------------------
    // Step 2: Compute solute bounding box
    // -----------------------------------------------------------------------
    let (bbox_min, bbox_max) = system.bounding_box();
    let bbox_size = [
        bbox_max[0] - bbox_min[0],
        bbox_max[1] - bbox_min[1],
        bbox_max[2] - bbox_min[2],
    ];

    // -----------------------------------------------------------------------
    // Step 3: Target box dimensions
    // -----------------------------------------------------------------------
    let box_x = bbox_size[0] + 2.0 * config.buffer;
    let box_y = bbox_size[1] + 2.0 * config.buffer;
    let box_z = bbox_size[2] + 2.0 * config.buffer;

    let half_box = [box_x / 2.0, box_y / 2.0, box_z / 2.0];

    // -----------------------------------------------------------------------
    // Step 4: Number of template replicas in each dimension
    // -----------------------------------------------------------------------
    let n_x = (box_x / template_box[0]).ceil() as i32;
    let n_y = (box_y / template_box[1]).ceil() as i32;
    let n_z = (box_z / template_box[2]).ceil() as i32;

    // Total replicated box size (before trimming).
    let total_x = n_x as f64 * template_box[0];
    let total_y = n_y as f64 * template_box[1];
    let total_z = n_z as f64 * template_box[2];

    let half_total = [total_x / 2.0, total_y / 2.0, total_z / 2.0];

    // -----------------------------------------------------------------------
    // Step 5: Extract template water prototype and molecules
    // -----------------------------------------------------------------------
    let (water_proto, template_waters, water_max_offset) = extract_water_template(water_template)?;
    let atoms_per_water = water_proto.atoms.len();
    let n_template_waters = template_waters.len() / atoms_per_water;
    let oxygen_idx = water_proto.oxygen_idx;

    // -----------------------------------------------------------------------
    // Step 6: Build dense 3D CSR cell list for the solute
    // -----------------------------------------------------------------------
    let radius_of = |atom_type: &str| {
        vdw_radius(atom_type).ok_or_else(|| {
            format!("No van der Waals radius for atom type '{atom_type}' (needed to solvate)")
        })
    };
    let solute_radii = system
        .atoms
        .iter()
        .map(|a| radius_of(&a.atom_type))
        .collect::<Result<Vec<f64>, String>>()?;
    let water_radii: Vec<f64> = water_proto
        .atoms
        .iter()
        .map(|a| {
            if a.atomic_number == 0 {
                Ok(vdw_radius(&a.atom_type).unwrap_or(0.0))
            } else {
                radius_of(&a.atom_type)
            }
        })
        .collect::<Result<Vec<f64>, String>>()?;
    let max_cutoff = config.closeness
        * (solute_radii.iter().copied().fold(0.0, f64::max)
            + water_radii.iter().copied().fold(0.0, f64::max));
    let cell_size = max_cutoff.max(1.0);

    // Collect solute positions into a contiguous array for cache efficiency.
    let solute_positions: Vec<[f64; 3]> = system.atoms.iter().map(|a| a.position).collect();
    let cell_list = CellList::build(&solute_positions, bbox_min, bbox_max, cell_size);

    // Solute AABB padded by max_cutoff + water_max_offset for O(1) fast-reject
    // of waters whose oxygen is too far from the solute to possibly clash.
    let aabb_pad = max_cutoff + water_max_offset;
    let solute_aabb_min = [
        bbox_min[0] - aabb_pad,
        bbox_min[1] - aabb_pad,
        bbox_min[2] - aabb_pad,
    ];
    let solute_aabb_max = [
        bbox_max[0] + aabb_pad,
        bbox_max[1] + aabb_pad,
        bbox_max[2] + aabb_pad,
    ];

    // -----------------------------------------------------------------------
    // Step 7: Tile water molecules into a flat Vec<[f64; 3]>, rejecting
    //         out-of-box and solute-clashing waters
    // -----------------------------------------------------------------------
    let estimated_total = (n_x as usize) * (n_y as usize) * (n_z as usize) * n_template_waters;
    let mut candidate_waters: Vec<[f64; 3]> =
        Vec::with_capacity((estimated_total / 4) * atoms_per_water);
    let mut scratch = vec![[0.0_f64; 3]; atoms_per_water];

    for ix in 0..n_x {
        for iy in 0..n_y {
            for iz in 0..n_z {
                let offset = [
                    ix as f64 * template_box[0] - half_total[0],
                    iy as f64 * template_box[1] - half_total[1],
                    iz as f64 * template_box[2] - half_total[2],
                ];

                for tw in 0..n_template_waters {
                    let base = tw * atoms_per_water;
                    let o_template = template_waters[base + oxygen_idx];
                    let o_pos = [
                        o_template[0] + offset[0],
                        o_template[1] + offset[1],
                        o_template[2] + offset[2],
                    ];
                    // --- Boundary check: oxygen center must be inside the target box ---
                    if o_pos[0] < -half_box[0]
                        || o_pos[0] > half_box[0]
                        || o_pos[1] < -half_box[1]
                        || o_pos[1] > half_box[1]
                        || o_pos[2] < -half_box[2]
                        || o_pos[2] > half_box[2]
                    {
                        continue;
                    }

                    // --- Solute AABB fast-reject: skip cell-list query if outside solute AABB ---
                    let near_solute = o_pos[0] >= solute_aabb_min[0]
                        && o_pos[0] <= solute_aabb_max[0]
                        && o_pos[1] >= solute_aabb_min[1]
                        && o_pos[1] <= solute_aabb_max[1]
                        && o_pos[2] >= solute_aabb_min[2]
                        && o_pos[2] <= solute_aabb_max[2];

                    if near_solute {
                        for (dst, src) in scratch
                            .iter_mut()
                            .zip(&template_waters[base..base + atoms_per_water])
                        {
                            *dst = [src[0] + offset[0], src[1] + offset[1], src[2] + offset[2]];
                        }
                        if cell_list.any_overlap(
                            &scratch,
                            &water_radii,
                            &solute_positions,
                            &solute_radii,
                            config.closeness,
                        ) {
                            continue;
                        }
                        candidate_waters.extend_from_slice(&scratch);
                    } else {
                        for src in &template_waters[base..base + atoms_per_water] {
                            candidate_waters.push([
                                src[0] + offset[0],
                                src[1] + offset[1],
                                src[2] + offset[2],
                            ]);
                        }
                    }
                }
            }
        }
    }

    let mut surviving_indices = drop_periodic_clashes(
        &candidate_waters,
        atoms_per_water,
        oxygen_idx,
        [box_x, box_y, box_z],
        MIN_PERIODIC_OO,
    );

    // -----------------------------------------------------------------------
    // Step 8: Sort surviving waters for cache-friendly insertion
    // -----------------------------------------------------------------------
    // Sort by oxygen Z, then Y, then X (space-filling order).
    surviving_indices.sort_unstable_by(|&a, &b| {
        let oa = candidate_waters[a * atoms_per_water + oxygen_idx];
        let ob = candidate_waters[b * atoms_per_water + oxygen_idx];
        let cmp_z = oa[2]
            .partial_cmp(&ob[2])
            .unwrap_or(std::cmp::Ordering::Equal);
        if cmp_z != std::cmp::Ordering::Equal {
            return cmp_z;
        }
        let cmp_y = oa[1]
            .partial_cmp(&ob[1])
            .unwrap_or(std::cmp::Ordering::Equal);
        if cmp_y != std::cmp::Ordering::Equal {
            return cmp_y;
        }
        oa[0]
            .partial_cmp(&ob[0])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // -----------------------------------------------------------------------
    // Step 9: Push surviving water molecules directly into System
    // -----------------------------------------------------------------------
    let n_waters = surviving_indices.len();

    system.atoms.reserve(n_waters * atoms_per_water);
    system.bonds.reserve(n_waters * water_proto.bonds.len());
    system.residues.reserve(n_waters);

    for (wat_idx, &w) in surviving_indices.iter().enumerate() {
        let residue_idx = system.residues.len();
        let atom_base = system.atoms.len();
        let pos_base = w * atoms_per_water;

        for (proto, &pos) in water_proto
            .atoms
            .iter()
            .zip(&candidate_waters[pos_base..pos_base + atoms_per_water])
        {
            system.atoms.push(Atom {
                name: proto.name.clone(),
                atom_type: proto.atom_type.clone(),
                element: proto.element.clone(),
                charge: proto.charge,
                mass: proto.mass,
                atomic_number: proto.atomic_number,
                position: pos,
                residue_idx,
            });
        }

        let seq_num = (residue_idx as i32) + 1;
        system.residues.push(Residue {
            name: water_proto.residue_name.clone(),
            chain_id: 'W',
            seq_num,
            atom_range: atom_base..atom_base + atoms_per_water,
        });

        for &(a, b) in &water_proto.bonds {
            system.bonds.push(Bond {
                atom1: atom_base + a,
                atom2: atom_base + b,
            });
        }

        if (wat_idx + 1) % 5000 == 0 {
            log::debug!("Added {}/{} water molecules", wat_idx + 1, n_waters);
        }
    }

    // -----------------------------------------------------------------------
    // Step 10: Set periodic box dimensions
    // -----------------------------------------------------------------------
    system.box_dimensions = Some([box_x, box_y, box_z]);
    system.box_angles = Some([90.0, 90.0, 90.0]);

    log::info!(
        "Solvation complete: added {} water molecules ({} atoms). \
         Box dimensions: [{:.3}, {:.3}, {:.3}] A",
        n_waters,
        n_waters * atoms_per_water,
        box_x,
        box_y,
        box_z,
    );

    Ok(())
}
