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

use std::collections::HashMap;

use rst_core::element;
use rst_core::forcefield::atom_types::element_from_type;
use rst_core::forcefield::residue_lib::ResidueTemplate;

use crate::system::{Atom, System};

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

/// Drop waters whose oxygen is within `min_oo` of the periodic image of an
/// oxygen already kept. Only contacts across a box face count: waters inside
/// the box come from a pre-equilibrated template and never clash.
/// `box_dims` is centred at the origin.
fn drop_periodic_clashes(
    waters: Vec<Vec<[f64; 3]>>,
    oxygen_idx: usize,
    box_dims: [f64; 3],
    min_oo: f64,
) -> Vec<Vec<[f64; 3]>> {
    let n_cells = box_dims.map(|b| ((b / min_oo).floor() as i64).max(1));
    let cell_of = |o: &[f64; 3]| -> [i64; 3] {
        let mut c = [0i64; 3];
        for d in 0..3 {
            let frac = (o[d] + box_dims[d] / 2.0) / box_dims[d];
            c[d] = ((frac * n_cells[d] as f64).floor() as i64).rem_euclid(n_cells[d]);
        }
        c
    };
    let mut cells: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    let mut kept: Vec<Vec<[f64; 3]>> = Vec::with_capacity(waters.len());
    for water in waters {
        let o = water[oxygen_idx];
        let c = cell_of(&o);
        let mut neighbours = std::collections::HashSet::new();
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let d = [dx, dy, dz];
                    neighbours.insert([0, 1, 2].map(|k| (c[k] + d[k]).rem_euclid(n_cells[k])));
                }
            }
        }
        let clashes = neighbours
            .iter()
            .filter_map(|k| cells.get(k))
            .flatten()
            .any(|&j| {
                let other = kept[j][oxygen_idx];
                let mut wrapped = false;
                let mut r2 = 0.0;
                for d in 0..3 {
                    let delta = o[d] - other[d];
                    let shift = (delta / box_dims[d]).round();
                    wrapped |= shift != 0.0;
                    let m = delta - shift * box_dims[d];
                    r2 += m * m;
                }
                wrapped && r2 < min_oo * min_oo
            });
        if !clashes {
            cells.entry(c).or_default().push(kept.len());
            kept.push(water);
        }
    }
    kept
}

// ---------------------------------------------------------------------------
// Cell list for spatial hashing
// ---------------------------------------------------------------------------

/// A spatial hash grid for fast proximity queries.
///
/// Solute atom indices are inserted into grid cells of side length `cell_size`.
/// Proximity checks against query positions visit only the 27 neighboring cells
/// (the target cell plus 26 Moore neighbors), ensuring worst-case O(1) lookups
/// for uniform distributions.
struct CellList {
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
    cell_size: f64,
}

impl CellList {
    /// Create an empty cell list with the given cell side length.
    fn new(cell_size: f64) -> Self {
        Self {
            cells: HashMap::new(),
            cell_size,
        }
    }

    /// Map a position to its cell key.
    fn cell_key(&self, pos: &[f64; 3]) -> (i32, i32, i32) {
        (
            (pos[0] / self.cell_size).floor() as i32,
            (pos[1] / self.cell_size).floor() as i32,
            (pos[2] / self.cell_size).floor() as i32,
        )
    }

    /// Insert an atom index at the given position.
    fn insert(&mut self, idx: usize, pos: &[f64; 3]) {
        let key = self.cell_key(pos);
        self.cells.entry(key).or_default().push(idx);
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
        for (qpos, &qr) in query_positions.iter().zip(query_radii) {
            let (cx, cy, cz) = self.cell_key(qpos);

            // Check the 3x3x3 neighborhood (27 cells).
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let neighbor_key = (cx + dx, cy + dy, cz + dz);
                        if let Some(indices) = self.cells.get(&neighbor_key) {
                            for &idx in indices {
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

/// Positions for one water molecule.
struct WaterMol {
    positions: Vec<[f64; 3]>,
}

/// Extract the water prototype (atom names, types, charges, masses, atomic
/// numbers, bonds) and all water molecule positions from `template`.
fn extract_water_template(
    template: &ResidueTemplate,
) -> Result<(WaterPrototype, Vec<WaterMol>), String> {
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

    let mut waters = Vec::with_capacity(template.residues.len());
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
        waters.push(WaterMol {
            positions: template.positions[start..end].to_vec(),
        });
    }

    Ok((prototype, waters))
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
    let (water_proto, template_waters) = extract_water_template(water_template)?;
    let atoms_per_water = water_proto.atoms.len();
    let oxygen_idx = water_proto.oxygen_idx;

    // -----------------------------------------------------------------------
    // Step 6: Build cell list for the solute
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

    let mut cell_list = CellList::new(cell_size);
    for (i, pos) in solute_positions.iter().enumerate() {
        cell_list.insert(i, pos);
    }

    // -----------------------------------------------------------------------
    // Step 7: Tile water molecules, reject clashing / out-of-box ones
    // -----------------------------------------------------------------------

    // Collect surviving water molecule positions.
    let mut surviving_waters: Vec<Vec<[f64; 3]>> = Vec::new();

    // Pre-estimate capacity: total waters = n_x * n_y * n_z * template_waters.len()
    // A large fraction will be removed, but reserving avoids many reallocations.
    let estimated_total = (n_x as usize) * (n_y as usize) * (n_z as usize) * template_waters.len();
    surviving_waters.reserve(estimated_total / 4); // rough guess

    for ix in 0..n_x {
        for iy in 0..n_y {
            for iz in 0..n_z {
                // Offset for this replica, centered at origin.
                let offset = [
                    ix as f64 * template_box[0] - half_total[0],
                    iy as f64 * template_box[1] - half_total[1],
                    iz as f64 * template_box[2] - half_total[2],
                ];

                for water in &template_waters {
                    // --- Boundary check: oxygen center must be inside the target box ---
                    let o_template = water.positions[oxygen_idx];
                    let o_pos = [
                        o_template[0] + offset[0],
                        o_template[1] + offset[1],
                        o_template[2] + offset[2],
                    ];
                    if o_pos[0] < -half_box[0]
                        || o_pos[0] > half_box[0]
                        || o_pos[1] < -half_box[1]
                        || o_pos[1] > half_box[1]
                        || o_pos[2] < -half_box[2]
                        || o_pos[2] > half_box[2]
                    {
                        continue;
                    }

                    // Compute offset positions for all atoms in this water.
                    let positions: Vec<[f64; 3]> = water
                        .positions
                        .iter()
                        .map(|p| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]])
                        .collect();

                    // --- Collision check: any water atom within closeness of solute ---
                    if cell_list.any_overlap(
                        &positions,
                        &water_radii,
                        &solute_positions,
                        &solute_radii,
                        config.closeness,
                    ) {
                        continue;
                    }

                    surviving_waters.push(positions);
                }
            }
        }
    }

    let mut surviving_waters = drop_periodic_clashes(
        surviving_waters,
        oxygen_idx,
        [box_x, box_y, box_z],
        MIN_PERIODIC_OO,
    );

    // -----------------------------------------------------------------------
    // Step 8: Sort surviving waters for cache-friendly insertion
    // -----------------------------------------------------------------------
    // Sort by oxygen Z, then Y, then X (space-filling order).
    surviving_waters.sort_unstable_by(|a, b| {
        let cmp_z = a[oxygen_idx][2]
            .partial_cmp(&b[oxygen_idx][2])
            .unwrap_or(std::cmp::Ordering::Equal);
        if cmp_z != std::cmp::Ordering::Equal {
            return cmp_z;
        }
        let cmp_y = a[oxygen_idx][1]
            .partial_cmp(&b[oxygen_idx][1])
            .unwrap_or(std::cmp::Ordering::Equal);
        if cmp_y != std::cmp::Ordering::Equal {
            return cmp_y;
        }
        a[oxygen_idx][0]
            .partial_cmp(&b[oxygen_idx][0])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // -----------------------------------------------------------------------
    // Step 9: Add surviving water molecules to the system
    // -----------------------------------------------------------------------
    let n_waters = surviving_waters.len();

    // Pre-allocate capacity in the system vectors.
    system.atoms.reserve(n_waters * atoms_per_water);
    system.bonds.reserve(n_waters * water_proto.bonds.len());
    system.residues.reserve(n_waters);

    for (wat_idx, positions) in surviving_waters.iter().enumerate() {
        let mut atoms = Vec::with_capacity(atoms_per_water);
        for (proto, &pos) in water_proto.atoms.iter().zip(positions.iter()) {
            atoms.push(Atom {
                name: proto.name.clone(),
                atom_type: proto.atom_type.clone(),
                element: proto.element.clone(),
                charge: proto.charge,
                mass: proto.mass,
                atomic_number: proto.atomic_number,
                position: pos,
                residue_idx: 0, // will be overwritten by add_residue
            });
        }

        // Sequential sequence numbers starting after existing residues.
        let seq_num = (system.n_residues() as i32) + 1;
        let bonds: Vec<(usize, usize)> = water_proto.bonds.clone();
        system.add_residue(&water_proto.residue_name, 'W', seq_num, atoms, bonds);

        // Log progress periodically for large solvation runs.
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
