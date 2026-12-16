//! Grid infrastructure for finite-difference Poisson-Boltzmann solver.
//!
//! Provides a 3D grid, charge mapping via trilinear interpolation,
//! dielectric map assignment using molecular surface tests, and
//! ionic strength (kappa²) map assignment.

use rayon::prelude::*;
use std::collections::VecDeque;

/// A regular 3D grid for finite-difference PB calculations.
#[derive(Debug, Clone)]
pub struct PbGrid {
    /// Number of grid points in each dimension (nx, ny, nz).
    pub dims: [usize; 3],
    /// Grid spacing in Angstroms (hx, hy, hz).
    pub spacing: [f64; 3],
    /// Origin (minimum corner) in Angstroms.
    pub origin: [f64; 3],
    /// Flat storage: data[ix + nx*(iy + ny*iz)].
    #[allow(dead_code)]
    pub data: Vec<f64>,
}

impl PbGrid {
    /// Create a new grid initialized to zero.
    #[cfg(test)]
    pub fn new(dims: [usize; 3], spacing: [f64; 3], origin: [f64; 3]) -> Self {
        let n = dims[0] * dims[1] * dims[2];
        Self {
            dims,
            spacing,
            origin,
            data: vec![0.0; n],
        }
    }

    /// Create a lightweight grid descriptor without allocating data storage.
    ///
    /// Useful when the grid is used only for its geometry (dims, spacing, origin)
    /// and indexing methods, not for storing per-point data (e.g. multigrid level
    /// descriptors, coarse grids used only as stencil geometry).
    pub fn descriptor(dims: [usize; 3], spacing: [f64; 3], origin: [f64; 3]) -> Self {
        Self {
            dims,
            spacing,
            origin,
            data: Vec::new(),
        }
    }

    /// Total number of grid points.
    #[inline]
    pub fn len(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// Flat index from 3D indices.
    #[inline]
    pub fn index(&self, ix: usize, iy: usize, iz: usize) -> usize {
        ix + self.dims[0] * (iy + self.dims[1] * iz)
    }

    /// Cartesian point for grid indices.
    #[inline]
    pub fn point(&self, ix: usize, iy: usize, iz: usize) -> [f64; 3] {
        [
            self.origin[0] + ix as f64 * self.spacing[0],
            self.origin[1] + iy as f64 * self.spacing[1],
            self.origin[2] + iz as f64 * self.spacing[2],
        ]
    }

    /// Fractional grid coordinates for a Cartesian point.
    #[inline]
    pub fn frac_coords(&self, point: &[f64; 3]) -> [f64; 3] {
        [
            (point[0] - self.origin[0]) / self.spacing[0],
            (point[1] - self.origin[1]) / self.spacing[1],
            (point[2] - self.origin[2]) / self.spacing[2],
        ]
    }

    /// Trilinear interpolation of grid data at a Cartesian point.
    #[cfg(test)]
    pub fn interpolate(&self, point: &[f64; 3]) -> f64 {
        self.interpolate_with_data(point, &self.data)
    }

    /// Trilinear interpolation using an external data array instead of `self.data`.
    ///
    /// This avoids cloning the data into a temporary `PbGrid` when the caller
    /// already has the values in a separate buffer (e.g. the potential array
    /// from the PB solver).
    pub fn interpolate_with_data(&self, point: &[f64; 3], data: &[f64]) -> f64 {
        let fc = self.frac_coords(point);
        let ix = fc[0].floor() as isize;
        let iy = fc[1].floor() as isize;
        let iz = fc[2].floor() as isize;

        let nx = self.dims[0] as isize;
        let ny = self.dims[1] as isize;
        let nz = self.dims[2] as isize;

        if ix < 0 || ix >= nx - 1 || iy < 0 || iy >= ny - 1 || iz < 0 || iz >= nz - 1 {
            return 0.0;
        }

        let ix = ix as usize;
        let iy = iy as usize;
        let iz = iz as usize;

        let dx = fc[0] - ix as f64;
        let dy = fc[1] - iy as f64;
        let dz = fc[2] - iz as f64;

        let c000 = data[self.index(ix, iy, iz)];
        let c100 = data[self.index(ix + 1, iy, iz)];
        let c010 = data[self.index(ix, iy + 1, iz)];
        let c110 = data[self.index(ix + 1, iy + 1, iz)];
        let c001 = data[self.index(ix, iy, iz + 1)];
        let c101 = data[self.index(ix + 1, iy, iz + 1)];
        let c011 = data[self.index(ix, iy + 1, iz + 1)];
        let c111 = data[self.index(ix + 1, iy + 1, iz + 1)];

        let c00 = c000 * (1.0 - dx) + c100 * dx;
        let c10 = c010 * (1.0 - dx) + c110 * dx;
        let c01 = c001 * (1.0 - dx) + c101 * dx;
        let c11 = c011 * (1.0 - dx) + c111 * dx;

        let c0 = c00 * (1.0 - dy) + c10 * dy;
        let c1 = c01 * (1.0 - dy) + c11 * dy;

        c0 * (1.0 - dz) + c1 * dz
    }
}

/// Auto-size a grid from molecular coordinates.
///
/// Ensures odd dimensions so that there is a well-defined center point.
pub fn auto_grid(coords: &[[f64; 3]], spacing: f64, buffer: f64) -> PbGrid {
    let mut min = [f64::MAX; 3];
    let mut max = [f64::MIN; 3];
    for c in coords {
        for d in 0..3 {
            if c[d] < min[d] {
                min[d] = c[d];
            }
            if c[d] > max[d] {
                max[d] = c[d];
            }
        }
    }

    let mut dims = [0usize; 3];
    let mut origin = [0.0f64; 3];
    for d in 0..3 {
        let extent = max[d] - min[d] + 2.0 * buffer;
        let n = (extent / spacing).ceil() as usize + 1;
        // Ensure odd
        dims[d] = if n.is_multiple_of(2) { n + 1 } else { n };
        let grid_extent = (dims[d] - 1) as f64 * spacing;
        let center = 0.5 * (min[d] + max[d]);
        origin[d] = center - 0.5 * grid_extent;
    }

    PbGrid::descriptor(dims, [spacing; 3], origin)
}

/// Map atomic charges onto a grid using trilinear interpolation.
///
/// Returns the charge density map (charges spread to grid points).
pub fn map_charges(grid: &PbGrid, coords: &[[f64; 3]], charges: &[f64]) -> Vec<f64> {
    let n = grid.len();
    let nx = grid.dims[0];
    let ny = grid.dims[1];
    let nz = grid.dims[2];
    let mut result = vec![0.0f64; n];
    if coords.is_empty() {
        return result;
    }

    let inv_vol = 1.0 / (grid.spacing[0] * grid.spacing[1] * grid.spacing[2]);
    for (c, &q) in coords.iter().zip(charges.iter()) {
        if q == 0.0 {
            continue;
        }
        let fc = grid.frac_coords(c);
        let ix = fc[0].floor() as isize;
        let iy = fc[1].floor() as isize;
        let iz = fc[2].floor() as isize;

        if ix < 0
            || ix >= nx as isize - 1
            || iy < 0
            || iy >= ny as isize - 1
            || iz < 0
            || iz >= nz as isize - 1
        {
            continue;
        }

        let ix = ix as usize;
        let iy = iy as usize;
        let iz = iz as usize;

        let dx = fc[0] - ix as f64;
        let dy = fc[1] - iy as f64;
        let dz = fc[2] - iz as f64;
        let q_density = q * inv_vol;
        for (dix, wx) in [(0, 1.0 - dx), (1, dx)] {
            for (diy, wy) in [(0, 1.0 - dy), (1, dy)] {
                let wxy = q_density * wx * wy;
                for (diz, wz) in [(0, 1.0 - dz), (1, dz)] {
                    let idx = grid.index(ix + dix, iy + diy, iz + diz);
                    result[idx] += wxy * wz;
                }
            }
        }
    }
    result
}

/// Face-centered dielectric maps for the three grid dimensions.
#[derive(Debug, Clone)]
pub struct DielectricMaps {
    /// ε at x-faces: eps_x[i,j,k] = ε at midpoint between (i,j,k) and (i+1,j,k).
    pub eps_x: Vec<f64>,
    /// ε at y-faces.
    pub eps_y: Vec<f64>,
    /// ε at z-faces.
    pub eps_z: Vec<f64>,
    /// Grid dimensions (same as PbGrid).
    #[allow(dead_code)]
    pub dims: [usize; 3],
}

/// Cell-based spatial hash for fast proximity queries against atom spheres.
///
/// Bins atoms into a uniform grid of cells, enabling O(1) amortized
/// `point_inside_molecule` queries instead of the O(N_atoms) linear scan.
struct AtomSpatialHash {
    #[allow(dead_code)]
    cell_size: f64,
    inv_cell_size: f64,
    origin: [f64; 3],
    grid_dims: [usize; 3],
    /// For each cell, the indices of atoms whose inflated sphere may overlap it.
    cells: Vec<Vec<usize>>,
}

impl AtomSpatialHash {
    /// Build a spatial hash from atom positions and the maximum effective radius.
    ///
    /// `max_effective_radius` should be `max(radii) + max(probe_radii_used)`.
    fn new(coords: &[[f64; 3]], max_effective_radius: f64) -> Self {
        if coords.is_empty() {
            return Self {
                cell_size: 1.0,
                inv_cell_size: 1.0,
                origin: [0.0; 3],
                grid_dims: [0; 3],
                cells: Vec::new(),
            };
        }

        let cell_size = max_effective_radius.max(0.1);
        let inv_cell_size = 1.0 / cell_size;

        // Compute bounding box of atoms expanded by max_effective_radius
        let mut min = [f64::MAX; 3];
        let mut max = [f64::MIN; 3];
        for c in coords {
            for d in 0..3 {
                if c[d] < min[d] {
                    min[d] = c[d];
                }
                if c[d] > max[d] {
                    max[d] = c[d];
                }
            }
        }

        let origin = [
            min[0] - max_effective_radius,
            min[1] - max_effective_radius,
            min[2] - max_effective_radius,
        ];
        let grid_dims = [
            ((max[0] - origin[0]) * inv_cell_size).ceil() as usize + 1,
            ((max[1] - origin[1]) * inv_cell_size).ceil() as usize + 1,
            ((max[2] - origin[2]) * inv_cell_size).ceil() as usize + 1,
        ];
        let n_cells = grid_dims[0] * grid_dims[1] * grid_dims[2];
        let mut cells = vec![Vec::new(); n_cells];

        for (i, c) in coords.iter().enumerate() {
            let cx = ((c[0] - origin[0]) * inv_cell_size) as usize;
            let cy = ((c[1] - origin[1]) * inv_cell_size) as usize;
            let cz = ((c[2] - origin[2]) * inv_cell_size) as usize;
            let cell_idx = cx + grid_dims[0] * (cy + grid_dims[1] * cz);
            cells[cell_idx].push(i);
        }

        Self {
            cell_size,
            inv_cell_size,
            origin,
            grid_dims,
            cells,
        }
    }

    /// Visit candidate atom indices in the 3x3x3 cell neighborhood of `point`,
    /// stopping early if `pred` returns `true`.
    #[inline]
    fn any_candidate(&self, point: &[f64; 3], mut pred: impl FnMut(usize) -> bool) -> bool {
        if self.cells.is_empty() {
            return false;
        }

        let cx = ((point[0] - self.origin[0]) * self.inv_cell_size).floor() as isize;
        let cy = ((point[1] - self.origin[1]) * self.inv_cell_size).floor() as isize;
        let cz = ((point[2] - self.origin[2]) * self.inv_cell_size).floor() as isize;

        let gnx = self.grid_dims[0] as isize;
        let gny = self.grid_dims[1] as isize;
        let gnz = self.grid_dims[2] as isize;

        for dz in -1..=1 {
            let jz = cz + dz;
            if jz < 0 || jz >= gnz {
                continue;
            }
            for dy in -1..=1 {
                let jy = cy + dy;
                if jy < 0 || jy >= gny {
                    continue;
                }
                for dx in -1..=1 {
                    let jx = cx + dx;
                    if jx < 0 || jx >= gnx {
                        continue;
                    }

                    let cell_idx = jx as usize
                        + self.grid_dims[0] * (jy as usize + self.grid_dims[1] * jz as usize);
                    for &atom_i in &self.cells[cell_idx] {
                        if pred(atom_i) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Visit all candidate atom indices in the 3x3x3 cell neighborhood of `point`.
    #[inline]
    fn for_each_candidate(&self, point: &[f64; 3], mut f: impl FnMut(usize)) {
        self.any_candidate(point, |atom_i| {
            f(atom_i);
            false
        });
    }

    /// Test whether a point is inside any atom's inflated sphere.
    ///
    /// Only checks atoms in the local 3x3x3 cell neighborhood.
    #[inline]
    fn point_inside(
        &self,
        point: &[f64; 3],
        coords: &[[f64; 3]],
        radii: &[f64],
        probe_radius: f64,
    ) -> bool {
        self.any_candidate(point, |atom_i| {
            let c = &coords[atom_i];
            let ddx = point[0] - c[0];
            let ddy = point[1] - c[1];
            let ddz = point[2] - c[2];
            let dist_sq = ddx * ddx + ddy * ddy + ddz * ddz;
            let threshold = radii[atom_i] + probe_radius;
            dist_sq < threshold * threshold
        })
    }
}

/// 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher).
///
/// Transforms `f` in-place: on input, `f[i] = 0` for set members and `f64::MAX/2`
/// for non-members. On output, `f[i]` is the squared distance (in grid-index
/// units) to the nearest set member along this 1D slice.
fn edt_1d(f: &mut [f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        // Single element: distance is 0 if set member, stays unchanged otherwise
        return;
    }

    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        loop {
            let vk = v[k];
            let s = (f[q] + (q * q) as f64 - f[vk] - (vk * vk) as f64) / (2 * (q - vk)) as f64;
            if s > z[k] {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
            if k == 0 {
                // Replace the only parabola
                v[0] = q;
                z[0] = f64::NEG_INFINITY;
                z[1] = f64::INFINITY;
                break;
            }
            k -= 1;
        }
    }

    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let diff = q as f64 - v[k] as f64;
        d[q] = diff * diff + f[v[k]];
    }

    f.copy_from_slice(&d[..n]);
}

/// Wrapper for safe parallel raw-pointer writes to disjoint columns in `edt_3d` pass 3.
struct UnsafeDistPtr(*mut f64);
unsafe impl Send for UnsafeDistPtr {}
unsafe impl Sync for UnsafeDistPtr {}
impl UnsafeDistPtr {
    #[inline(always)]
    fn as_ptr(&self) -> *mut f64 {
        self.0
    }
}

/// 3D squared Euclidean distance transform via separable 1D passes.
///
/// On input, `dist[idx] = 0.0` for "seed" points (connected exterior) and
/// `f64::MAX/2` for others. On output, `dist[idx]` is the squared Euclidean
/// distance in grid-index units to the nearest seed point.
///
/// The distance in Angstroms² is `dist[idx] * h²` (for uniform spacing `h`).
fn edt_3d(dist: &mut [f64], dims: [usize; 3]) {
    let nx = dims[0];
    let ny = dims[1];
    let nz = dims[2];
    if nx == 0 || ny == 0 || nz == 0 {
        return;
    }

    // Pass 1: along x (contiguous rows of length nx)
    dist.par_chunks_mut(nx).for_each_init(
        || (vec![0.0f64; nx], vec![0usize; nx], vec![0.0f64; nx + 1]),
        |(d_buf, v_buf, z_buf), row| {
            edt_1d(row, d_buf, v_buf, z_buf);
        },
    );

    // Pass 2: along y (within each z-plane of length nx * ny)
    let plane = nx * ny;
    dist.par_chunks_mut(plane).for_each_init(
        || {
            (
                vec![0.0f64; ny],
                vec![0.0f64; ny],
                vec![0usize; ny],
                vec![0.0f64; ny + 1],
            )
        },
        |(col, d_buf, v_buf, z_buf), z_plane| {
            for ix in 0..nx {
                for iy in 0..ny {
                    col[iy] = z_plane[ix + nx * iy];
                }
                edt_1d(col, d_buf, v_buf, z_buf);
                for iy in 0..ny {
                    z_plane[ix + nx * iy] = col[iy];
                }
            }
        },
    );

    // Pass 3: along z (strided by nx * ny; each iy owns disjoint columns across all z)
    let dist_ptr = UnsafeDistPtr(dist.as_mut_ptr());
    (0..ny).into_par_iter().for_each_init(
        || {
            (
                vec![0.0f64; nz],
                vec![0.0f64; nz],
                vec![0usize; nz],
                vec![0.0f64; nz + 1],
            )
        },
        |(col_z, d_buf, v_buf, z_buf), iy| {
            // Safety: each iy accesses only offsets `ix + nx * iy + iz * plane`,
            // which are strictly disjoint across different iy values. Using raw
            // pointer reads/writes avoids creating overlapping `&mut [f64]` slices.
            let p = dist_ptr.as_ptr();
            for ix in 0..nx {
                let base = ix + nx * iy;
                for iz in 0..nz {
                    col_z[iz] = unsafe { *p.add(base + plane * iz) };
                }
                edt_1d(col_z, d_buf, v_buf, z_buf);
                for iz in 0..nz {
                    unsafe { *p.add(base + plane * iz) = col_z[iz] };
                }
            }
        },
    );
}

/// Compute Solvent-Excluded Surface (SES) inside/outside classification.
///
/// The SES (molecular surface) is the boundary between regions accessible
/// to a probe sphere of the given radius and regions that are not. This is
/// tighter than the SAS (Solvent-Accessible Surface) because crevices and
/// grooves between atoms are classified as interior even though they are
/// outside the union of inflated spheres.
///
/// Algorithm:
/// 1. Restrict work to a tight solute bounding box expanded by `max_r + probe_radius`
///    plus 1 grid cell of guaranteed-exterior padding on each side. Every point outside
///    this sub-box is guaranteed to be outside SAS and connected to the bulk exterior.
/// 2. Flood-fill from the sub-box boundary through outside-SAS points to find the
///    connected exterior (probe centers reachable from bulk).
/// 3. Run parallel 3D Euclidean distance transform (`edt_3d`) on the sub-box to dilate
///    connected exterior points by `probe_radius`.
fn compute_inside_ses(
    grid: &PbGrid,
    coords: &[[f64; 3]],
    radii: &[f64],
    probe_radius: f64,
) -> Vec<bool> {
    let nx = grid.dims[0];
    let ny = grid.dims[1];
    let nz = grid.dims[2];
    let n = nx * ny * nz;
    if coords.is_empty() || n == 0 {
        return vec![false; n];
    }

    // Compute tight solute bounding box
    let mut min = [f64::MAX; 3];
    let mut max = [f64::MIN; 3];
    for c in coords {
        for d in 0..3 {
            if c[d] < min[d] {
                min[d] = c[d];
            }
            if c[d] > max[d] {
                max[d] = c[d];
            }
        }
    }

    let max_r = radii.iter().cloned().fold(0.0f64, f64::max);
    let max_effective_r = max_r + probe_radius.max(0.0);

    // Sub-box bounds with 1 cell of guaranteed-exterior padding on each side
    let bx0 = (((min[0] - max_effective_r - grid.origin[0]) / grid.spacing[0]).floor() as isize - 1)
        .max(0) as usize;
    let bx1 = (((max[0] + max_effective_r - grid.origin[0]) / grid.spacing[0]).ceil() as isize + 1)
        .min(nx as isize - 1);
    let by0 = (((min[1] - max_effective_r - grid.origin[1]) / grid.spacing[1]).floor() as isize - 1)
        .max(0) as usize;
    let by1 = (((max[1] + max_effective_r - grid.origin[1]) / grid.spacing[1]).ceil() as isize + 1)
        .min(ny as isize - 1);
    let bz0 = (((min[2] - max_effective_r - grid.origin[2]) / grid.spacing[2]).floor() as isize - 1)
        .max(0) as usize;
    let bz1 = (((max[2] + max_effective_r - grid.origin[2]) / grid.spacing[2]).ceil() as isize + 1)
        .min(nz as isize - 1);

    if bx1 < bx0 as isize || by1 < by0 as isize || bz1 < bz0 as isize {
        return vec![false; n];
    }

    let bnx = bx1 as usize - bx0 + 1;
    let bny = by1 as usize - by0 + 1;
    let bnz = bz1 as usize - bz0 + 1;
    let bn = bnx * bny * bnz;
    let bplane = bnx * bny;
    let bindex = |lx: usize, ly: usize, lz: usize| lx + bnx * (ly + bny * lz);

    let spatial_hash = AtomSpatialHash::new(coords, max_effective_r);

    if probe_radius <= 0.0 {
        // No probe: SES = VDW surface (evaluated only within the solute sub-box)
        let sub_inside: Vec<bool> = (0..bn)
            .into_par_iter()
            .map(|bidx| {
                let lz = bidx / bplane;
                let ly = (bidx % bplane) / bnx;
                let lx = bidx % bnx;
                let pt = grid.point(bx0 + lx, by0 + ly, bz0 + lz);
                spatial_hash.point_inside(&pt, coords, radii, 0.0)
            })
            .collect();

        let mut inside = vec![false; n];
        for lz in 0..bnz {
            let iz = bz0 + lz;
            for ly in 0..bny {
                let iy = by0 + ly;
                let dst_start = grid.index(bx0, iy, iz);
                let src_start = bindex(0, ly, lz);
                inside[dst_start..dst_start + bnx]
                    .copy_from_slice(&sub_inside[src_start..src_start + bnx]);
            }
        }
        return inside;
    }

    // Step 1: Compute inside_sas within the solute sub-box.
    // Outside SAS = valid probe-center positions (probe fits without overlap).
    let inside_sas: Vec<bool> = (0..bn)
        .into_par_iter()
        .map(|bidx| {
            let lz = bidx / bplane;
            let ly = (bidx % bplane) / bnx;
            let lx = bidx % bnx;
            let pt = grid.point(bx0 + lx, by0 + ly, bz0 + lz);
            spatial_hash.point_inside(&pt, coords, radii, probe_radius)
        })
        .collect();

    // Step 2: Flood-fill from the 6 faces of the sub-box through outside_sas.
    let mut connected_exterior = vec![false; bn];
    let mut queue = VecDeque::new();

    let mut seed_if_outside = |bidx: usize| {
        if !connected_exterior[bidx] && !inside_sas[bidx] {
            connected_exterior[bidx] = true;
            queue.push_back(bidx);
        }
    };

    // z = 0 and z = bnz - 1 faces
    for &lz in &[0, bnz - 1] {
        for ly in 0..bny {
            for lx in 0..bnx {
                seed_if_outside(bindex(lx, ly, lz));
            }
        }
    }
    // y = 0 and y = bny - 1 faces
    for lz in 1..bnz.saturating_sub(1) {
        for &ly in &[0, bny - 1] {
            for lx in 0..bnx {
                seed_if_outside(bindex(lx, ly, lz));
            }
        }
    }
    // x = 0 and x = bnx - 1 faces
    for lz in 1..bnz.saturating_sub(1) {
        for ly in 1..bny.saturating_sub(1) {
            for &lx in &[0, bnx - 1] {
                seed_if_outside(bindex(lx, ly, lz));
            }
        }
    }

    while let Some(bidx) = queue.pop_front() {
        let lz = bidx / bplane;
        let rem = bidx - lz * bplane;
        let ly = rem / bnx;
        let lx = rem - ly * bnx;

        let mut visit = |ni: usize| {
            if !connected_exterior[ni] && !inside_sas[ni] {
                connected_exterior[ni] = true;
                queue.push_back(ni);
            }
        };

        if lx > 0 {
            visit(bidx - 1);
        }
        if lx + 1 < bnx {
            visit(bidx + 1);
        }
        if ly > 0 {
            visit(bidx - bnx);
        }
        if ly + 1 < bny {
            visit(bidx + bnx);
        }
        if lz > 0 {
            visit(bidx - bplane);
        }
        if lz + 1 < bnz {
            visit(bidx + bplane);
        }
    }

    // Step 3: Parallel 3D Euclidean distance transform on the sub-box.
    // Because any sub-box face strictly inside the global grid is guaranteed
    // outside SAS (and therefore seeded as connected_exterior), the nearest
    // connected_exterior point to any interior sub-box point lies within the sub-box.
    let h = grid.spacing[0]; // uniform spacing
    let threshold_sq = (probe_radius / h) * (probe_radius / h);
    let big = (bn as f64) * 2.0;

    let mut dist: Vec<f64> = connected_exterior
        .par_iter()
        .map(|&ext| if ext { 0.0 } else { big })
        .collect();

    edt_3d(&mut dist, [bnx, bny, bnz]);

    let mut inside = vec![false; n];
    for lz in 0..bnz {
        let iz = bz0 + lz;
        for ly in 0..bny {
            let iy = by0 + ly;
            let dst_base = grid.index(bx0, iy, iz);
            let src_base = bindex(0, ly, lz);
            for lx in 0..bnx {
                inside[dst_base + lx] = dist[src_base + lx] > threshold_sq;
            }
        }
    }
    inside
}

/// Compute the fraction of an axis-aligned edge segment that lies inside the
/// molecular surface (union of atom spheres inflated by probe radius).
///
/// The edge runs from `lo` to `hi` along `axis` (0=x, 1=y, 2=z), at fixed
/// perpendicular coordinates `perp1` and `perp2`.
/// Uses `spatial_hash` (built with `max_r + probe_radius + 0.5 * max_h`) to
/// query only nearby atoms instead of scanning all atoms.
///
/// Returns a value in [0, 1].
fn fraction_inside_along_axis(
    lo: f64,
    hi: f64,
    perp1: f64,
    perp2: f64,
    axis: usize,
    coords: &[[f64; 3]],
    radii: &[f64],
    probe_radius: f64,
    spatial_hash: &AtomSpatialHash,
) -> f64 {
    let edge_len = hi - lo;
    if edge_len <= 0.0 {
        return 0.0;
    }

    // Perpendicular axis indices
    let (a1, a2) = match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };

    let mut mid = [0.0f64; 3];
    mid[axis] = 0.5 * (lo + hi);
    mid[a1] = perp1;
    mid[a2] = perp2;

    // Collect intervals along the edge that lie inside each nearby atom's sphere.
    // Use a stack buffer for the common case (few overlapping atoms per edge)
    // to avoid heap allocation. Falls back to Vec if the buffer overflows.
    const STACK_CAP: usize = 16;
    let mut stack_buf: [(f64, f64); STACK_CAP] = [(0.0, 0.0); STACK_CAP];
    let mut stack_len = 0usize;
    let mut heap_buf: Vec<(f64, f64)> = Vec::new();

    spatial_hash.for_each_candidate(&mid, |atom_i| {
        let c = &coords[atom_i];
        let big_r = radii[atom_i] + probe_radius;
        let d1 = perp1 - c[a1];
        let d2 = perp2 - c[a2];
        let rho_sq = big_r * big_r - d1 * d1 - d2 * d2;
        if rho_sq <= 0.0 {
            return;
        }
        let rho = rho_sq.sqrt();
        let ilo = (c[axis] - rho).max(lo);
        let ihi = (c[axis] + rho).min(hi);
        if ilo < ihi {
            if stack_len < STACK_CAP {
                stack_buf[stack_len] = (ilo, ihi);
                stack_len += 1;
            } else {
                // Spill to heap on first overflow
                if heap_buf.is_empty() {
                    heap_buf.extend_from_slice(&stack_buf[..stack_len]);
                }
                heap_buf.push((ilo, ihi));
            }
        }
    });

    let intervals: &mut [(f64, f64)] = if heap_buf.is_empty() {
        &mut stack_buf[..stack_len]
    } else {
        &mut heap_buf[..]
    };

    if intervals.is_empty() {
        return 0.0;
    }

    // Sort by interval start
    intervals.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    // Merge overlapping intervals and sum total inside length
    let mut total = 0.0;
    let mut cur_lo = intervals[0].0;
    let mut cur_hi = intervals[0].1;
    for &(ilo, ihi) in &intervals[1..] {
        if ilo <= cur_hi {
            cur_hi = cur_hi.max(ihi);
        } else {
            total += cur_hi - cur_lo;
            cur_lo = ilo;
            cur_hi = ihi;
        }
    }
    total += cur_hi - cur_lo;

    (total / edge_len).clamp(0.0, 1.0)
}

/// Weighted harmonic mean of dielectrics.
///
/// `1/ε = f/ε_in + (1-f)/ε_out` where `f` is the fraction inside.
/// This is the standard approach used by AMBER and other PB solvers
/// for face-centered dielectrics at boundary edges.
#[inline]
fn weighted_harmonic_eps(f: f64, eps_in: f64, eps_out: f64) -> f64 {
    if f <= 0.0 {
        return eps_out;
    }
    if f >= 1.0 {
        return eps_in;
    }
    1.0 / (f / eps_in + (1.0 - f) / eps_out)
}

/// Assign face-centered dielectric values based on the Solvent-Excluded Surface.
///
/// Uses the SES (molecular surface) to classify grid points as inside or
/// outside, then assigns edge dielectrics:
/// - Both endpoints inside → ε_in
/// - Both endpoints outside → ε_out
/// - Mixed → weighted harmonic mean using the fraction of the edge inside
///   the molecular surface (computed analytically from sphere geometry).
pub fn assign_dielectrics(
    grid: &PbGrid,
    coords: &[[f64; 3]],
    radii: &[f64],
    probe_radius: f64,
    eps_in: f64,
    eps_out: f64,
) -> DielectricMaps {
    let nx = grid.dims[0];
    let ny = grid.dims[1];
    let nz = grid.dims[2];
    let n = nx * ny * nz;

    // Short-circuit: when eps_in == eps_out (e.g. reference solve), the
    // dielectric is uniform everywhere. Skip the expensive SES computation.
    if (eps_in - eps_out).abs() < f64::EPSILON {
        return DielectricMaps {
            eps_x: vec![eps_in; n],
            eps_y: vec![eps_in; n],
            eps_z: vec![eps_in; n],
            dims: grid.dims,
        };
    }

    // Use the Solvent-Excluded Surface for inside/outside classification.
    // This handles re-entrant regions correctly, unlike the simpler SAS
    // (union of inflated spheres) which over-estimates the cavity size.
    let inside = compute_inside_ses(grid, coords, radii, probe_radius);

    // Spatial hash for O(1) amortized atom lookup on surface-crossing edges.
    // Adding 0.5 * max_h ensures any VDW sphere intersecting an edge is in the
    // 3x3x3 cell neighborhood of the edge midpoint.
    let max_r = radii.iter().cloned().fold(0.0f64, f64::max);
    let max_h = grid.spacing[0].max(grid.spacing[1]).max(grid.spacing[2]);
    let vdw_hash = AtomSpatialHash::new(coords, max_r + 0.5 * max_h);

    let mut eps_x = vec![eps_out; n];
    let mut eps_y = vec![eps_out; n];
    let mut eps_z = vec![eps_out; n];
    let plane = nx * ny;

    eps_x
        .par_chunks_mut(plane)
        .zip(eps_y.par_chunks_mut(plane))
        .zip(eps_z.par_chunks_mut(plane))
        .enumerate()
        .for_each(|(iz, ((ex_p, ey_p), ez_p))| {
            for iy in 0..ny {
                let row = iy * nx;
                for ix in 0..nx {
                    let idx = iz * plane + row + ix;
                    let a = inside[idx];

                    // X-edge: (ix,iy,iz) → (ix+1,iy,iz)
                    if ix + 1 < nx {
                        let b = inside[idx + 1];
                        if a == b {
                            ex_p[row + ix] = if a { eps_in } else { eps_out };
                        } else {
                            // Use VDW sphere geometry (probe=0) for the fraction
                            // since the SES contact surface is at the VDW boundary.
                            let pt = grid.point(ix, iy, iz);
                            let f = fraction_inside_along_axis(
                                pt[0],
                                pt[0] + grid.spacing[0],
                                pt[1],
                                pt[2],
                                0,
                                coords,
                                radii,
                                0.0,
                                &vdw_hash,
                            );
                            ex_p[row + ix] = weighted_harmonic_eps(f, eps_in, eps_out);
                        }
                    }

                    // Y-edge: (ix,iy,iz) → (ix,iy+1,iz)
                    if iy + 1 < ny {
                        let b = inside[idx + nx];
                        if a == b {
                            ey_p[row + ix] = if a { eps_in } else { eps_out };
                        } else {
                            let pt = grid.point(ix, iy, iz);
                            let f = fraction_inside_along_axis(
                                pt[1],
                                pt[1] + grid.spacing[1],
                                pt[0],
                                pt[2],
                                1,
                                coords,
                                radii,
                                0.0,
                                &vdw_hash,
                            );
                            ey_p[row + ix] = weighted_harmonic_eps(f, eps_in, eps_out);
                        }
                    }

                    // Z-edge: (ix,iy,iz) → (ix,iy,iz+1)
                    if iz + 1 < nz {
                        let b = inside[idx + plane];
                        if a == b {
                            ez_p[row + ix] = if a { eps_in } else { eps_out };
                        } else {
                            let pt = grid.point(ix, iy, iz);
                            let f = fraction_inside_along_axis(
                                pt[2],
                                pt[2] + grid.spacing[2],
                                pt[0],
                                pt[1],
                                2,
                                coords,
                                radii,
                                0.0,
                                &vdw_hash,
                            );
                            ez_p[row + ix] = weighted_harmonic_eps(f, eps_in, eps_out);
                        }
                    }
                }
            }
        });

    DielectricMaps {
        eps_x,
        eps_y,
        eps_z,
        dims: grid.dims,
    }
}

/// Assign κ̄² map: zero inside ion-exclusion surface, ε_s·κ² outside.
///
/// The linearized PBE is: ∇·[ε∇φ] - κ̄²φ = -4π·ec·ρ
/// where κ̄² = ε_s · κ² (the Debye-Hückel κ² multiplied by the solvent
/// dielectric). The factor of ε_s arises because the mobile ion charge
/// density is -2c₀·φ/(kBT) (no ε_s), while κ² = 8π·ec·c₀·N_A/(ε_s·kBT)
/// already has 1/ε_s from the Debye-Hückel derivation.
///
/// The ion-exclusion surface is the molecular surface inflated by the ion radius.
pub fn assign_kappa(
    grid: &PbGrid,
    coords: &[[f64; 3]],
    radii: &[f64],
    ion_radius: f64,
    kappa_bulk: f64,
    solvent_dielectric: f64,
) -> Vec<f64> {
    let nx = grid.dims[0];
    let ny = grid.dims[1];
    let nz = grid.dims[2];
    let n = nx * ny * nz;
    // κ̄² = ε_s · κ² is the coefficient in the linearized PBE
    let kappa_bar_sq = solvent_dielectric * kappa_bulk * kappa_bulk;
    if kappa_bar_sq == 0.0 {
        return vec![0.0; n];
    }

    // Sphere rasterization: initialize to kappa_bar_sq, zero interior of each atom sphere
    let mut kappa = vec![kappa_bar_sq; n];
    let inv_hx = 1.0 / grid.spacing[0];
    let inv_hy = 1.0 / grid.spacing[1];
    let inv_hz = 1.0 / grid.spacing[2];
    for (c, &rad) in coords.iter().zip(radii.iter()) {
        let r = rad + ion_radius;
        let r2 = r * r;
        let ix0 = (((c[0] - r - grid.origin[0]) * inv_hx).floor() as isize).max(0) as usize;
        let ix1 = (((c[0] + r - grid.origin[0]) * inv_hx).ceil() as isize).min(nx as isize - 1);
        let iy0 = (((c[1] - r - grid.origin[1]) * inv_hy).floor() as isize).max(0) as usize;
        let iy1 = (((c[1] + r - grid.origin[1]) * inv_hy).ceil() as isize).min(ny as isize - 1);
        let iz0 = (((c[2] - r - grid.origin[2]) * inv_hz).floor() as isize).max(0) as usize;
        let iz1 = (((c[2] + r - grid.origin[2]) * inv_hz).ceil() as isize).min(nz as isize - 1);
        if ix1 < ix0 as isize || iy1 < iy0 as isize || iz1 < iz0 as isize {
            continue;
        }
        for iz in iz0..=(iz1 as usize) {
            let dz = grid.origin[2] + iz as f64 * grid.spacing[2] - c[2];
            let dz2 = dz * dz;
            for iy in iy0..=(iy1 as usize) {
                let dy = grid.origin[1] + iy as f64 * grid.spacing[1] - c[1];
                let dyz2 = dy * dy + dz2;
                if dyz2 >= r2 {
                    continue;
                }
                let base = (iz * ny + iy) * nx;
                for ix in ix0..=(ix1 as usize) {
                    let dx = grid.origin[0] + ix as f64 * grid.spacing[0] - c[0];
                    if dx * dx + dyz2 < r2 {
                        kappa[base + ix] = 0.0;
                    }
                }
            }
        }
    }
    kappa
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_auto_grid_odd_dims() {
        let coords = vec![[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]];
        let grid = auto_grid(&coords, 0.5, 5.0);
        assert!(grid.dims[0] % 2 == 1);
        assert!(grid.dims[1] % 2 == 1);
        assert!(grid.dims[2] % 2 == 1);
    }

    #[test]
    fn test_auto_grid_is_descriptor_without_data_allocation() {
        let coords = vec![[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]];
        let grid = auto_grid(&coords, 0.5, 5.0);
        assert!(
            grid.data.is_empty(),
            "auto_grid should return a lightweight descriptor without allocating grid.data"
        );
        assert_eq!(grid.len(), grid.dims[0] * grid.dims[1] * grid.dims[2]);
    }

    #[test]
    fn test_charge_conservation() {
        let coords = vec![[5.0, 5.0, 5.0]];
        let grid = auto_grid(&coords, 1.0, 5.0);
        let charges = vec![1.0];
        let charge_map = map_charges(&grid, &coords, &charges);
        let total: f64 =
            charge_map.iter().sum::<f64>() * grid.spacing[0] * grid.spacing[1] * grid.spacing[2];
        assert!(
            (total - 1.0).abs() < 1e-10,
            "Charge not conserved: total = {}",
            total
        );
    }

    #[test]
    fn test_interpolation_at_grid_point() {
        let mut g = PbGrid::new([3, 3, 3], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]);
        let idx = g.index(1, 1, 1);
        g.data[idx] = 1.0;
        let val = g.interpolate(&[1.0, 1.0, 1.0]);
        assert!((val - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_map_charges_multi_atom_conservation_and_zero_charge() {
        let coords = vec![
            [0.25, 0.5, 0.75],
            [2.1, -1.3, 0.4],
            [1.0, 1.0, 1.0],   // zero charge
            [100.0, 0.0, 0.0], // out of bounds
        ];
        let charges = vec![0.75, -0.25, 0.0, 1.0];
        let grid = auto_grid(&coords[..2], 0.5, 4.0);
        let charge_map = map_charges(&grid, &coords, &charges);
        let vol = grid.spacing[0] * grid.spacing[1] * grid.spacing[2];
        let total: f64 = charge_map.iter().sum::<f64>() * vol;
        assert!(
            (total - 0.5).abs() < 1e-12,
            "Expected net in-bounds charge 0.5, got {}",
            total
        );
    }

    #[test]
    fn test_assign_dielectrics_crevice_and_boundary_fraction() {
        // Two spheres of radius 1.8 A at x = -2.0 and x = +2.0.
        // Gap at origin is 0.4 A wide, so a 1.4 A probe cannot enter:
        // origin must be classified inside SES (eps_in).
        let coords = vec![[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let radii = vec![1.8, 1.8];
        let grid = auto_grid(&coords, 0.5, 4.0);
        let eps_in = 1.0;
        let eps_out = 80.0;
        let diel = assign_dielectrics(&grid, &coords, &radii, 1.4, eps_in, eps_out);

        let cx = grid.dims[0] / 2;
        let cy = grid.dims[1] / 2;
        let cz = grid.dims[2] / 2;
        // Center point (0, 0, 0) is inside the re-entrant SES crevice
        let center_idx = grid.index(cx, cy, cz);
        assert_eq!(diel.eps_x[center_idx], eps_in);
        assert_eq!(diel.eps_y[center_idx], eps_in);
        assert_eq!(diel.eps_z[center_idx], eps_in);

        // Far corner is in bulk solvent
        assert_eq!(diel.eps_x[0], eps_out);
        assert_eq!(diel.eps_y[0], eps_out);
        assert_eq!(diel.eps_z[0], eps_out);

        // Verify at least some boundary edges have harmonic-mean values strictly between eps_in and eps_out
        let has_boundary_edge = diel
            .eps_x
            .iter()
            .any(|&e| e > eps_in + 1e-6 && e < eps_out - 1e-6);
        assert!(has_boundary_edge, "Expected harmonic-mean boundary x-edges");
    }

    #[test]
    fn test_assign_kappa_zero_and_nonzero_salt() {
        let coords = vec![[-1.5, 0.0, 0.0], [1.5, 0.5, -0.5]];
        let radii = vec![1.7, 1.4];
        let ion_radius = 2.0;
        let eps_s = 80.0;
        let grid = auto_grid(&coords, 0.5, 5.0);

        // Zero-salt fast path
        let zero_map = assign_kappa(&grid, &coords, &radii, ion_radius, 0.0, eps_s);
        assert_eq!(zero_map.len(), grid.len());
        assert!(zero_map.iter().all(|&v| v == 0.0));

        // Nonzero salt: compare every grid point against direct Euclidean check
        let kappa_bulk = 0.125;
        let expected_bulk = eps_s * kappa_bulk * kappa_bulk;
        let kappa_map = assign_kappa(&grid, &coords, &radii, ion_radius, kappa_bulk, eps_s);
        assert_eq!(kappa_map.len(), grid.len());

        let [nx, ny, nz] = grid.dims;
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let pt = grid.point(ix, iy, iz);
                    let inside = coords.iter().zip(radii.iter()).any(|(c, &r)| {
                        let dx = pt[0] - c[0];
                        let dy = pt[1] - c[1];
                        let dz = pt[2] - c[2];
                        let thresh = r + ion_radius;
                        dx * dx + dy * dy + dz * dz < thresh * thresh
                    });
                    let expected = if inside { 0.0 } else { expected_bulk };
                    let got = kappa_map[grid.index(ix, iy, iz)];
                    assert!(
                        (got - expected).abs() < 1e-12,
                        "Mismatch at ({ix},{iy},{iz}): got {got}, expected {expected}"
                    );
                }
            }
        }
    }
}
