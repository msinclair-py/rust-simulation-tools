//! Generalized Born (GB) polar solvation energy and analytical forces.
//!
//! Supports AMBER `igb=1` (HCT), `igb=2` (OBC-I), `igb=5` (OBC-II), and
//! `igb=8` (GB-Neck2, Nguyen, Roe & Simmerling 2013).
//!
//! Units: Å, kcal/mol, kcal/(mol·Å), elementary charges `e`.
//! Forces are `-dE_GB/dx` and are always **added** to the caller's array.

use std::sync::Mutex;

use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;
use rst_core::topology::Topology;
use rst_core::units::COULOMB_KCAL_ANGSTROM;

use crate::gb_neck_tables::{NECK_MAX_POS, NECK_MAX_VAL};

/// AMBER Debye-Hückel scaling factor (Srinivasan et al.).
pub(crate) const KSCALE: f64 = 0.73;

/// Atom-count threshold at which GB passes engage Rayon parallelism.
///
/// GB pairs evaluate transcendental functions (`ln`, `exp`, `sqrt`), so per-pair
/// work is ~15× heavier than vacuum MM nonbonded; parallelism pays off by `N = 128`.
const GB_RAYON_THRESHOLD: usize = 128;

/// Atom-count threshold at which GB Pass 1 & Pass 4 use an exact 3D cell list.
const GB_CELL_LIST_THRESHOLD: usize = 1_000;

/// Atom-count threshold at which GB Pass 2 engages `pulp` SoA `f64` SIMD.
const GB_SIMD_THRESHOLD: usize = 2_000;

/// Threshold above which `exp(-x) < f64::EPSILON / 2` and can be skipped exactly.
const EXP_SKIP_CUTOFF: f64 = 40.0;

/// Guard against allocating a huge sparse cell grid for outlier coordinates.
const MAX_CELL_LIST_CELLS: usize = 4_000_000;

/// Default dielectric offset for `igb=1, 2, 5` (Å).
pub const DEFAULT_GB_OFFSET: f64 = 0.09;

/// Default dielectric offset for `igb=8` GB-Neck2 (Å).
pub const GBNECK2_DEFAULT_OFFSET: f64 = 0.195141;

/// GB-Neck2 (`igb=8`) neck scaling factor (`gbneckscale` in AMBER `mdread2.F90`).
const GBNECK2_NECK_SCALE: f64 = 0.826836;

/// GB-Neck2 (`igb=8`) neck distance margin beyond `a_i + a_j` in Å (`neckcut`).
const GBNECK2_NECK_CUT: f64 = 6.8;

/// GB model variant corresponding to AMBER's `igb` parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GbModel {
    /// `igb=1`: HCT (Hawkins–Cramer–Truhlar, no OBC correction).
    Hct,
    /// `igb=2`: OBC-I (α=0.8, β=0.0, γ=2.909125).
    ObcI,
    /// `igb=5`: OBC-II (α=1.0, β=0.8, γ=4.85).
    ObcII,
    /// `igb=8`: GB-Neck2 (element-specific α/β/γ, screening, and neck correction).
    GbNeck2,
}

impl GbModel {
    /// Default dielectric offset (Å) for this GB model (`0.195141` for `GbNeck2`, `0.09` otherwise).
    pub fn default_offset(self) -> f64 {
        match self {
            GbModel::GbNeck2 => GBNECK2_DEFAULT_OFFSET,
            GbModel::Hct | GbModel::ObcI | GbModel::ObcII => DEFAULT_GB_OFFSET,
        }
    }
}

/// Parameters controlling the GB calculation.
#[derive(Debug, Clone)]
pub struct GbParams {
    /// GB model variant.
    pub model: GbModel,
    /// Interior (solute) dielectric constant. Default: 1.0.
    pub solute_dielectric: f64,
    /// Exterior (solvent) dielectric constant. Default: 78.3.
    pub solvent_dielectric: f64,
    /// Salt concentration in mol/L for Debye-Hückel screening. Default: 0.15.
    pub salt_concentration: f64,
    /// Temperature in Kelvin for Debye-Hückel screening. Default: 300.0.
    pub temperature: f64,
    /// Offset subtracted from intrinsic Born radii (Å). Default: 0.09 (0.195141 for `GbNeck2`).
    pub offset: f64,
    /// Maximum allowed effective Born radius (Å). Default: 25.0.
    pub rgbmax: f64,
    /// Distance cutoff for pairwise interactions (Å). Default: 9999.0.
    pub cutoff: f64,
}

impl GbParams {
    /// Create parameters for a specific [`GbModel`], using its model-appropriate
    /// default dielectric offset (`0.195141` Å for [`GbModel::GbNeck2`], `0.09` Å otherwise).
    pub fn for_model(model: GbModel) -> Self {
        Self {
            model,
            offset: model.default_offset(),
            ..Self::default()
        }
    }
}

impl Default for GbParams {
    fn default() -> Self {
        Self {
            model: GbModel::ObcI,
            solute_dielectric: 1.0,
            solvent_dielectric: 78.3,
            salt_concentration: 0.15,
            temperature: 300.0,
            offset: DEFAULT_GB_OFFSET,
            rgbmax: 25.0,
            cutoff: 9999.0,
        }
    }
}

/// Result of a GB energy calculation.
#[derive(Debug, Clone)]
pub struct GbEnergy {
    /// Total GB solvation energy in kcal/mol.
    pub total: f64,
    /// Per-atom effective Born radii in Å.
    pub born_radii: Vec<f64>,
}

/// Compute the Debye-Hückel screening parameter κ in Å⁻¹.
///
/// Uses `κ = sqrt(8π · l_B · N_A · c · 10⁻²⁷)` where the Bjerrum length is
/// `l_B = COULOMB_KCAL_ANGSTROM / (ε_r · k_B · T)` in Å.
pub fn debye_huckel_kappa(salt_conc: f64, solvent_dielectric: f64, temperature: f64) -> f64 {
    if salt_conc <= 0.0 {
        return 0.0;
    }
    const KB_KCAL_MOL_K: f64 = 0.00198688;
    const NA_ANGSTROM3_PER_L: f64 = 6.022e-4; // N_A * 1e-27
    let factor = 8.0 * std::f64::consts::PI * COULOMB_KCAL_ANGSTROM * NA_ANGSTROM3_PER_L;
    (factor * salt_conc / (solvent_dielectric * KB_KCAL_MOL_K * temperature)).sqrt()
}

/// Whether `res_name` is a standard AMBER DNA/RNA residue using nucleic GB-Neck2 parameters.
fn is_nucleic_residue(res_name: &str) -> bool {
    matches!(
        res_name.trim(),
        "A" | "A5"
            | "A3"
            | "AN"
            | "RA"
            | "RA5"
            | "RA3"
            | "RAN"
            | "C"
            | "C5"
            | "C3"
            | "CN"
            | "RC"
            | "RC5"
            | "RC3"
            | "RCN"
            | "G"
            | "G5"
            | "G3"
            | "GN"
            | "RG"
            | "RG5"
            | "RG3"
            | "RGN"
            | "U"
            | "U5"
            | "U3"
            | "UN"
            | "RU"
            | "RU5"
            | "RU3"
            | "RUN"
            | "DA"
            | "DA5"
            | "DA3"
            | "DAN"
            | "DC"
            | "DC5"
            | "DC3"
            | "DCN"
            | "DG"
            | "DG5"
            | "DG3"
            | "DGN"
            | "DT"
            | "DT5"
            | "DT3"
            | "DTN"
    )
}

/// GB-Neck2 (`igb=8`) element-specific screening factor `S_x` (`mdread2.F90`).
fn gbneck2_screen(atomic_number: i32, nucleic: bool) -> f64 {
    if nucleic {
        match atomic_number {
            1 => 1.696538,
            6 => 1.268902,
            7 => 1.4259728,
            8 => 0.1840098,
            15 => 1.5450597,
            16 => 0.05,
            _ => 0.5,
        }
    } else {
        match atomic_number {
            1 => 1.425952,
            6 => 1.058554,
            7 => 0.733599,
            8 => 1.061039,
            16 => -0.703469,
            _ => 0.5,
        }
    }
}

/// Per-atom OBC polynomial coefficients `(alpha, beta, gamma)`.
#[derive(Debug, Clone, Copy)]
struct ObcCoeffs {
    alpha: f64,
    beta: f64,
    gamma: f64,
}

impl ObcCoeffs {
    /// Evaluate `(tanh(p), d(tanh(p))/d(psi_rho))` for `p = alpha*x - beta*x^2 + gamma*x^3`.
    #[inline]
    fn tanh_and_deriv(self, psi_rho: f64) -> (f64, f64) {
        let psi2 = psi_rho * psi_rho;
        let psi3 = psi2 * psi_rho;
        let t = (self.alpha * psi_rho - self.beta * psi2 + self.gamma * psi3).tanh();
        let dt = (1.0 - t * t) * (self.alpha - 2.0 * self.beta * psi_rho + 3.0 * self.gamma * psi2);
        (t, dt)
    }
}

/// GB-Neck2 (`igb=8`) element-specific `(alpha, beta, gamma)` parameters (`mdread2.F90`).
fn gbneck2_obc_params(atomic_number: i32, nucleic: bool) -> ObcCoeffs {
    let (alpha, beta, gamma) = if nucleic {
        match atomic_number {
            1 => (0.537050, 0.362861, 0.116704),
            6 => (0.331670, 0.196842, 0.093422),
            7 => (0.686311, 0.463189, 0.138722),
            8 | 16 => (0.606344, 0.463006, 0.142262),
            15 => (0.418365, 0.290054, 0.1064245),
            _ => (1.0, 0.8, 4.851),
        }
    } else {
        match atomic_number {
            1 => (0.788440, 0.798699, 0.437334),
            6 => (0.733756, 0.506378, 0.205844),
            7 => (0.503364, 0.316828, 0.192915),
            8 | 16 => (0.867814, 0.876635, 0.387882),
            _ => (1.0, 0.8, 4.851),
        }
    };
    ObcCoeffs { alpha, beta, gamma }
}

/// Bilinear interpolation weights along one axis of the 21×21 neck lookup table.
#[derive(Debug, Clone, Copy)]
struct NeckAxisInterp {
    idx1: usize,
    idx2: usize,
    w1: f64,
    w2: f64,
}

impl NeckAxisInterp {
    fn from_radius(radius: f64) -> Self {
        let p = (radius - 1.0) * 20.0;
        if p <= 0.0 {
            Self {
                idx1: 0,
                idx2: 0,
                w1: 1.0,
                w2: 0.0,
            }
        } else if p >= 20.0 {
            Self {
                idx1: 20,
                idx2: 20,
                w1: 1.0,
                w2: 0.0,
            }
        } else {
            let idx1 = p.floor() as usize;
            let idx2 = idx1 + 1;
            let w1 = idx2 as f64 - p;
            Self {
                idx1,
                idx2,
                w1,
                w2: 1.0 - w1,
            }
        }
    }
}

/// Bilinear lookup of `(d0, m0)` for target atom `i` and descreening partner `j`.
#[inline]
fn lookup_neck(ai: NeckAxisInterp, aj: NeckAxisInterp) -> (f64, f64) {
    let i00 = aj.idx1 * 21 + ai.idx1;
    let i01 = aj.idx1 * 21 + ai.idx2;
    let i10 = aj.idx2 * 21 + ai.idx1;
    let i11 = aj.idx2 * 21 + ai.idx2;

    let w00 = aj.w1 * ai.w1;
    let w01 = aj.w1 * ai.w2;
    let w10 = aj.w2 * ai.w1;
    let w11 = aj.w2 * ai.w2;

    let d0 = w00 * NECK_MAX_POS[i00]
        + w01 * NECK_MAX_POS[i01]
        + w10 * NECK_MAX_POS[i10]
        + w11 * NECK_MAX_POS[i11];
    let m0 = w00 * NECK_MAX_VAL[i00]
        + w01 * NECK_MAX_VAL[i01]
        + w10 * NECK_MAX_VAL[i10]
        + w11 * NECK_MAX_VAL[i11];
    (d0, m0)
}

/// Precomputed `K × K` neck lookup table over the `K` unique intrinsic atomic radii
/// present in a `GbNeck2` (`igb=8`) topology.
#[derive(Debug, Clone)]
struct NeckTable {
    n_unique: usize,
    rad_idx: Vec<u16>,
    d0: Vec<f64>,
    m0: Vec<f64>,
}

impl NeckTable {
    fn from_radii(radii: &[f64]) -> Self {
        let mut unique_radii: Vec<f64> = Vec::new();
        let mut rad_idx = Vec::with_capacity(radii.len());
        for &rad in radii {
            let rad_bits = rad.to_bits();
            let idx = match unique_radii.iter().position(|r| r.to_bits() == rad_bits) {
                Some(pos) => pos,
                None => {
                    let pos = unique_radii.len();
                    unique_radii.push(rad);
                    pos
                }
            };
            rad_idx.push(idx as u16);
        }
        let k = unique_radii.len();
        let interps: Vec<NeckAxisInterp> = unique_radii
            .iter()
            .map(|&r| NeckAxisInterp::from_radius(r))
            .collect();
        let mut d0 = vec![0.0; k * k];
        let mut m0 = vec![0.0; k * k];
        for ri in 0..k {
            for rj in 0..k {
                let (d, m) = lookup_neck(interps[ri], interps[rj]);
                d0[ri * k + rj] = d;
                m0[ri * k + rj] = m;
            }
        }
        Self {
            n_unique: k,
            rad_idx,
            d0,
            m0,
        }
    }

    #[inline]
    fn d0_m0(&self, i: usize, j: usize) -> (f64, f64) {
        let idx = self.rad_idx[i] as usize * self.n_unique + self.rad_idx[j] as usize;
        (self.d0[idx], self.m0[idx])
    }
}

/// Per-atom precomputed GB parameters for a topology and `GbParams`.
#[derive(Debug, Clone)]
struct PreparedGbAtoms {
    /// Whether OBC `tanh` rescaling is applied (`false` only for `GbModel::Hct`).
    use_obc: bool,
    /// Intrinsic radii `a_i` (Å).
    radii: Vec<f64>,
    /// Offset radii `ρ_i = a_i - offset` (Å).
    rho: Vec<f64>,
    /// Scaled offset radii `s_j = screen_j * ρ_j` (Å).
    scaled_rho: Vec<f64>,
    /// Per-atom OBC polynomial coefficients.
    obc: Vec<ObcCoeffs>,
    /// Maximum positive `scaled_rho` across all atoms (exact HCT cutoff margin).
    max_sj_pos: f64,
    /// Maximum intrinsic radius across all atoms (exact neck cutoff margin).
    max_radius: f64,
    /// Precomputed `K × K` neck lookup table (`Some` only for `GbNeck2`).
    neck: Option<NeckTable>,
}

impl PreparedGbAtoms {
    fn new(topology: &Topology, params: &GbParams) -> Self {
        let n = topology.n_atoms();
        let radii = topology.radii().to_vec();
        let rho: Vec<f64> = radii.iter().map(|&r| r - params.offset).collect();
        let max_radius = radii.iter().copied().fold(0.0f64, f64::max);

        let (use_obc, scaled_rho, obc, neck) = match params.model {
            GbModel::GbNeck2 => {
                let res_of = topology.atom_residue_indices();
                let res_labels = topology.residue_labels();
                let atomic_nums = topology.atomic_numbers();
                let mut scaled_rho = Vec::with_capacity(n);
                let mut obc = Vec::with_capacity(n);

                for i in 0..n {
                    let nucleic = is_nucleic_residue(&res_labels[res_of[i]]);
                    let z = atomic_nums[i];
                    scaled_rho.push(gbneck2_screen(z, nucleic) * rho[i]);
                    obc.push(gbneck2_obc_params(z, nucleic));
                }

                (true, scaled_rho, obc, Some(NeckTable::from_radii(&radii)))
            }
            GbModel::Hct | GbModel::ObcI | GbModel::ObcII => {
                let (use_obc, coeffs) = match params.model {
                    GbModel::Hct => (
                        false,
                        ObcCoeffs {
                            alpha: 1.0,
                            beta: 0.0,
                            gamma: 0.0,
                        },
                    ),
                    GbModel::ObcI => (
                        true,
                        ObcCoeffs {
                            alpha: 0.8,
                            beta: 0.0,
                            gamma: 2.909125,
                        },
                    ),
                    GbModel::ObcII => (
                        true,
                        ObcCoeffs {
                            alpha: 1.0,
                            beta: 0.8,
                            gamma: 4.85,
                        },
                    ),
                    GbModel::GbNeck2 => unreachable!(),
                };
                let screen = topology.screen();
                let scaled_rho = (0..n).map(|i| screen[i] * rho[i]).collect();
                (use_obc, scaled_rho, vec![coeffs; n], None)
            }
        };

        let max_sj_pos = scaled_rho.iter().copied().fold(0.0f64, f64::max);

        Self {
            use_obc,
            radii,
            rho,
            scaled_rho,
            obc,
            max_sj_pos,
            max_radius,
            neck,
        }
    }

    /// Exact interaction distance beyond which both HCT and GB-Neck2 descreening
    /// integrals and their derivatives vanish identically.
    #[inline]
    fn born_cutoff(&self, params: &GbParams) -> f64 {
        let hct_max = params.rgbmax + self.max_sj_pos;
        let max_cut = if self.neck.is_some() {
            hct_max.max(2.0 * self.max_radius + GBNECK2_NECK_CUT)
        } else {
            hct_max
        };
        max_cut.min(params.cutoff)
    }
}

/// Integration bounds `(l, u)` for HCT pairwise descreening, or `None` when skipped.
#[inline]
fn hct_bounds(rho_i: f64, sj: f64, r: f64, rgbmax: f64) -> Option<(f64, f64)> {
    if r >= rgbmax + sj.max(0.0) || rho_i >= r + sj {
        return None;
    }
    let u = (r + sj).min(rgbmax);
    let l = rho_i.max((r - sj).abs());
    if (sj >= 0.0 && l >= u) || l <= 0.0 || u <= 0.0 {
        return None;
    }
    Some((l, u))
}

/// Compute pairwise HCT descreening contribution `I_HCT(i, j)` of partner `j` on atom `i`.
#[inline]
fn hct_descreening(rho_i: f64, sj: f64, r: f64, rgbmax: f64) -> f64 {
    let Some((l, u)) = hct_bounds(rho_i, sj, r, rgbmax) else {
        return 0.0;
    };
    let l_inv = 1.0 / l;
    let u_inv = 1.0 / u;

    let contrib = 0.5
        * (l_inv - u_inv
            + 0.25 * (u_inv * u_inv - l_inv * l_inv) * (r - sj * sj / r)
            + (l / u).ln() / (2.0 * r));

    if rho_i < sj - r {
        contrib + (1.0 / rho_i - l_inv)
    } else {
        contrib
    }
}

/// Exact radial derivative `dI_HCT(i, j) / dr` of [`hct_descreening`].
///
/// The `dI/dL * dL/dr` and `dI/dU * dU/dr` boundary terms vanish identically
/// in all regimes (at `L = |r - sj|` and `U = r + sj` the integrand is zero,
/// at `L = rho_i` and `U = rgbmax` the limit is constant, and when `rho_i < sj - r`
/// the inner-sphere shell derivative cancels `dI/dL * dL/dr` identically).
#[inline]
fn hct_descreening_deriv(rho_i: f64, sj: f64, r: f64, rgbmax: f64) -> f64 {
    let Some((l, u)) = hct_bounds(rho_i, sj, r, rgbmax) else {
        return 0.0;
    };
    let l_inv = 1.0 / l;
    let u_inv = 1.0 / u;
    let inv_r2 = 1.0 / (r * r);

    0.125 * (u_inv * u_inv - l_inv * l_inv) * (1.0 + sj * sj * inv_r2)
        - 0.25 * (l / u).ln() * inv_r2
}

/// Pairwise GB-Neck2 neck descreening contribution `S_neck * I_neck(i, j)` using precomputed `(d0, m0)`.
#[inline]
fn neck_descreening_table(rad_i: f64, rad_j: f64, d0: f64, m0: f64, r: f64) -> f64 {
    if r >= rad_i + rad_j + GBNECK2_NECK_CUT {
        return 0.0;
    }
    let diff = r - d0;
    let diff2 = diff * diff;
    let diff6 = diff2 * diff2 * diff2;
    let denom = 1.0 + diff2 + 0.3 * diff6;
    GBNECK2_NECK_SCALE * m0 / denom
}

/// Radial derivative `d(S_neck * I_neck(i, j)) / dr` using precomputed `(d0, m0)`.
#[inline]
fn neck_descreening_deriv_table(rad_i: f64, rad_j: f64, d0: f64, m0: f64, r: f64) -> f64 {
    if r >= rad_i + rad_j + GBNECK2_NECK_CUT {
        return 0.0;
    }
    let diff = r - d0;
    let diff2 = diff * diff;
    let diff6 = diff2 * diff2 * diff2;
    let denom = 1.0 + diff2 + 0.3 * diff6;
    let diff5 = diff2 * diff2 * diff;
    -GBNECK2_NECK_SCALE * m0 * (2.0 * diff + 1.8 * diff5) / (denom * denom)
}

#[cfg(test)]
#[inline]
fn neck_descreening(
    rad_i: f64,
    rad_j: f64,
    interp_i: NeckAxisInterp,
    interp_j: NeckAxisInterp,
    r: f64,
) -> f64 {
    let (d0, m0) = lookup_neck(interp_i, interp_j);
    neck_descreening_table(rad_i, rad_j, d0, m0, r)
}

/// Flat CSR 3D spatial cell list for exact `O(N)` neighbor iteration within `cutoff`.
#[derive(Debug, Default)]
struct CellList3D {
    nx: usize,
    ny: usize,
    nz: usize,
    offsets: Vec<usize>,
    atoms: Vec<usize>,
    atom_cell: Vec<[usize; 3]>,
    active: bool,
}

impl CellList3D {
    /// Populate the cell list for `coords` and `cutoff`. Sets `self.active = true`
    /// only when the grid is beneficial and within memory bounds.
    fn build(&mut self, coords: &[[f64; 3]], cutoff: f64) {
        self.active = false;
        let n = coords.len();
        if n < GB_CELL_LIST_THRESHOLD || !cutoff.is_finite() || cutoff <= 0.0 {
            return;
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for c in coords {
            if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
                return;
            }
            min_x = min_x.min(c[0]);
            min_y = min_y.min(c[1]);
            min_z = min_z.min(c[2]);
            max_x = max_x.max(c[0]);
            max_y = max_y.max(c[1]);
            max_z = max_z.max(c[2]);
        }

        let inv_cell = 1.0 / cutoff.max(1e-3);
        let nx = ((max_x - min_x) * inv_cell).floor() as usize + 1;
        let ny = ((max_y - min_y) * inv_cell).floor() as usize + 1;
        let nz = ((max_z - min_z) * inv_cell).floor() as usize + 1;

        if nx <= 2 && ny <= 2 && nz <= 2 {
            // Every cell is a neighbor of every other cell; direct scan has less overhead.
            return;
        }
        let Some(n_cells) = nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)) else {
            return;
        };
        if n_cells > MAX_CELL_LIST_CELLS {
            return;
        }

        self.nx = nx;
        self.ny = ny;
        self.nz = nz;
        self.offsets.clear();
        self.offsets.resize(n_cells + 1, 0);
        self.atom_cell.clear();
        self.atom_cell.reserve(n);

        for c in coords {
            let cx = (((c[0] - min_x) * inv_cell).floor() as usize).min(nx - 1);
            let cy = (((c[1] - min_y) * inv_cell).floor() as usize).min(ny - 1);
            let cz = (((c[2] - min_z) * inv_cell).floor() as usize).min(nz - 1);
            self.atom_cell.push([cx, cy, cz]);
            let cell_id = (cx * ny + cy) * nz + cz;
            self.offsets[cell_id + 1] += 1;
        }

        for c in 0..n_cells {
            self.offsets[c + 1] += self.offsets[c];
        }

        self.atoms.resize(n, 0);
        let mut cursor = self.offsets[..n_cells].to_vec();
        for (i, &[cx, cy, cz]) in self.atom_cell.iter().enumerate() {
            let cell_id = (cx * ny + cy) * nz + cz;
            let dst = cursor[cell_id];
            self.atoms[dst] = i;
            cursor[cell_id] = dst + 1;
        }
        self.active = true;
    }

    /// Invoke `f(j)` for every atom `j` in the 27 neighboring cells of atom `i`.
    #[inline]
    fn for_each_neighbor_atom(&self, i: usize, mut f: impl FnMut(usize)) {
        let [cx, cy, cz] = self.atom_cell[i];
        let x0 = cx.saturating_sub(1);
        let x1 = (cx + 1).min(self.nx - 1);
        let y0 = cy.saturating_sub(1);
        let y1 = (cy + 1).min(self.ny - 1);
        let z0 = cz.saturating_sub(1);
        let z1 = (cz + 1).min(self.nz - 1);

        for x in x0..=x1 {
            let x_off = x * self.ny;
            for y in y0..=y1 {
                let xy_off = (x_off + y) * self.nz;
                let start = self.offsets[xy_off + z0];
                let end = self.offsets[xy_off + z1 + 1];
                for &j in &self.atoms[start..end] {
                    f(j);
                }
            }
        }
    }
}

/// Reusable scratch buffers held inside [`GbEvaluator`] (under a non-blocking `Mutex`).
#[derive(Debug, Default)]
struct GbScratch {
    cell_list: CellList3D,
    psi: Vec<f64>,
    dt: Vec<f64>,
    clamped: Vec<bool>,
    de_dr: Vec<f64>,
    de_dpsi: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

impl GbScratch {
    fn pack_soa(&mut self, coords: &[[f64; 3]]) {
        let n = coords.len();
        self.x.clear();
        self.y.clear();
        self.z.clear();
        self.x.reserve(n);
        self.y.reserve(n);
        self.z.reserve(n);
        for c in coords {
            self.x.push(c[0]);
            self.y.push(c[1]);
            self.z.push(c[2]);
        }
    }
}

/// Pairwise descreening contribution of atom `j` onto atom `i`.
#[inline]
fn psi_pair_contrib(
    prepared: &PreparedGbAtoms,
    coords: &[[f64; 3]],
    i: usize,
    j: usize,
    r_cut_born_sq: f64,
    rgbmax: f64,
) -> f64 {
    if i == j {
        return 0.0;
    }
    let dx = coords[i][0] - coords[j][0];
    let dy = coords[i][1] - coords[j][1];
    let dz = coords[i][2] - coords[j][2];
    let r2 = dx * dx + dy * dy + dz * dz;
    if r2 > r_cut_born_sq || r2 == 0.0 {
        return 0.0;
    }
    let r = r2.sqrt();
    let mut contrib = hct_descreening(prepared.rho[i], prepared.scaled_rho[j], r, rgbmax);
    if let Some(ref neck) = prepared.neck {
        let (d0, m0) = neck.d0_m0(i, j);
        contrib += neck_descreening_table(prepared.radii[i], prepared.radii[j], d0, m0, r);
    }
    contrib
}

/// Compute descreening sum `psi_i` for atom `i`, using `cell_list` when active.
#[inline]
fn psi_atom(
    prepared: &PreparedGbAtoms,
    coords: &[[f64; 3]],
    cell_list: Option<&CellList3D>,
    i: usize,
    r_cut_born_sq: f64,
    rgbmax: f64,
) -> f64 {
    let mut psi_i = 0.0;
    match cell_list {
        Some(cl) => {
            cl.for_each_neighbor_atom(i, |j| {
                psi_i += psi_pair_contrib(prepared, coords, i, j, r_cut_born_sq, rgbmax);
            });
        }
        None => {
            for j in 0..coords.len() {
                psi_i += psi_pair_contrib(prepared, coords, i, j, r_cut_born_sq, rgbmax);
            }
        }
    }
    psi_i
}

/// Compute effective Born radii into a freshly returned `Vec<f64>`, reusing `scratch`
/// for `cell_list`, `psi`, `dt`, and `clamped`.
fn compute_born_radii_with_scratch(
    prepared: &PreparedGbAtoms,
    coords: &[[f64; 3]],
    params: &GbParams,
    scratch: &mut GbScratch,
    compute_dt: bool,
) -> Vec<f64> {
    let n = prepared.rho.len();
    let r_cut_born = prepared.born_cutoff(params);
    let r_cut_born_sq = r_cut_born * r_cut_born;

    scratch.cell_list.build(coords, r_cut_born);
    scratch.psi.resize(n, 0.0);

    let cell_list = scratch.cell_list.active.then_some(&scratch.cell_list);
    if n >= GB_RAYON_THRESHOLD {
        scratch.psi.par_iter_mut().enumerate().for_each(|(i, p)| {
            *p = psi_atom(prepared, coords, cell_list, i, r_cut_born_sq, params.rgbmax);
        });
    } else {
        for (i, p) in scratch.psi.iter_mut().enumerate() {
            *p = psi_atom(prepared, coords, cell_list, i, r_cut_born_sq, params.rgbmax);
        }
    }

    let mut born_radii = vec![0.0f64; n];
    if compute_dt {
        scratch.dt.resize(n, 0.0);
        scratch.clamped.resize(n, false);
    }

    for i in 0..n {
        let rho_i = prepared.rho[i];
        let inv_r = if prepared.use_obc {
            let (tanh_val, dt_val) = prepared.obc[i].tanh_and_deriv(scratch.psi[i] * rho_i);
            if compute_dt {
                scratch.dt[i] = dt_val;
            }
            1.0 / rho_i - tanh_val / prepared.radii[i]
        } else {
            1.0 / rho_i - scratch.psi[i]
        };

        if inv_r > 0.0 {
            let r_eff = 1.0 / inv_r;
            if r_eff >= params.rgbmax {
                born_radii[i] = params.rgbmax;
                if compute_dt {
                    scratch.clamped[i] = true;
                }
            } else {
                born_radii[i] = r_eff;
                if compute_dt {
                    scratch.clamped[i] = false;
                }
            }
        } else {
            born_radii[i] = params.rgbmax;
            if compute_dt {
                scratch.clamped[i] = true;
            }
        }
    }

    born_radii
}

/// Precomputed constants and pairwise kernel for GB polar solvation energy.
#[derive(Debug, Clone)]
struct GbKernel {
    kappa: f64,
    kscale_kappa: f64,
    cutoff_sq: f64,
    inv_ein: f64,
    inv_eout: f64,
    dielectric_no_salt: f64,
}

impl GbKernel {
    fn new(params: &GbParams) -> Self {
        let kappa = debye_huckel_kappa(
            params.salt_concentration,
            params.solvent_dielectric,
            params.temperature,
        );
        let inv_ein = 1.0 / params.solute_dielectric;
        let inv_eout = 1.0 / params.solvent_dielectric;
        Self {
            kappa,
            kscale_kappa: KSCALE * kappa,
            cutoff_sq: params.cutoff * params.cutoff,
            inv_ein,
            inv_eout,
            dielectric_no_salt: -0.5 * (inv_ein - inv_eout),
        }
    }

    /// Half of a pairwise GB interaction (or full self-energy when `qi == qj` and `f_gb == R_i`),
    /// before multiplying by `COULOMB_KCAL_ANGSTROM`.
    #[inline]
    fn half_energy(&self, qi: f64, qj: f64, f_gb: f64) -> f64 {
        if self.kappa <= 0.0 {
            self.dielectric_no_salt * qi * qj / f_gb
        } else {
            -0.5 * qi * qj * (self.inv_ein - (-self.kscale_kappa * f_gb).exp() * self.inv_eout)
                / f_gb
        }
    }

    /// Derivative `∂(half_energy) / ∂f_gb`, before multiplying by `COULOMB_KCAL_ANGSTROM`.
    #[inline]
    fn d_half_energy_df(&self, qi: f64, qj: f64, f_gb: f64) -> f64 {
        let inv_f2 = 1.0 / (f_gb * f_gb);
        if self.kappa <= 0.0 {
            -self.dielectric_no_salt * qi * qj * inv_f2
        } else {
            let kf = self.kscale_kappa * f_gb;
            0.5 * qi * qj * inv_f2 * (self.inv_ein - (-kf).exp() * (1.0 + kf) * self.inv_eout)
        }
    }

    /// Self-energy term for an atom, before multiplying by `COULOMB_KCAL_ANGSTROM`.
    #[inline]
    fn self_energy(&self, qi: f64, ri: f64) -> f64 {
        self.half_energy(qi, qi, ri)
    }

    #[cfg(test)]
    #[inline]
    fn half_pair_energy(
        &self,
        qi: f64,
        qj: f64,
        ri: f64,
        rj: f64,
        pos_i: [f64; 3],
        pos_j: [f64; 3],
    ) -> f64 {
        let dx = pos_i[0] - pos_j[0];
        let dy = pos_i[1] - pos_j[1];
        let dz = pos_i[2] - pos_j[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 > self.cutoff_sq {
            return 0.0;
        }
        let ri_rj = ri * rj;
        let f_gb = (r2 + ri_rj * (-r2 / (4.0 * ri_rj)).exp()).sqrt();
        self.half_energy(qi, qj, f_gb)
    }
}

/// Scalar Pass 2 row energy (`i < j`), zero-salt fast path (`kappa <= 0`).
#[inline]
fn pass2_row_energy_nosalt_scalar(
    coords: &[[f64; 3]],
    q: &[f64],
    born_radii: &[f64],
    cutoff_sq: f64,
    factor: f64,
    i: usize,
) -> f64 {
    let n = coords.len();
    let pos_i = coords[i];
    let qi = q[i] * factor;
    let ri = born_radii[i];
    let inv_4ri = 0.25 / ri;
    let mut sum = 0.0;
    for j in (i + 1)..n {
        let dx = pos_i[0] - coords[j][0];
        let dy = pos_i[1] - coords[j][1];
        let dz = pos_i[2] - coords[j][2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 > cutoff_sq {
            continue;
        }
        let rj = born_radii[j];
        let d_ij = r2 * inv_4ri / rj;
        let f_gb_sq = if d_ij > EXP_SKIP_CUTOFF {
            r2
        } else {
            r2 + ri * rj * (-d_ij).exp()
        };
        sum += qi * q[j] / f_gb_sq.sqrt();
    }
    sum
}

/// Scalar Pass 2 row energy (`i < j`), nonzero-salt path (`kappa > 0`).
#[inline]
fn pass2_row_energy_salt_scalar(
    coords: &[[f64; 3]],
    q: &[f64],
    born_radii: &[f64],
    kernel: &GbKernel,
    i: usize,
) -> f64 {
    let n = coords.len();
    let pos_i = coords[i];
    let qi = -q[i]; // 2.0 * (-0.5) * q[i]
    let ri = born_radii[i];
    let inv_4ri = 0.25 / ri;
    let inv_ein = kernel.inv_ein;
    let inv_eout = kernel.inv_eout;
    let kscale_kappa = kernel.kscale_kappa;
    let cutoff_sq = kernel.cutoff_sq;
    let mut sum = 0.0;
    for j in (i + 1)..n {
        let dx = pos_i[0] - coords[j][0];
        let dy = pos_i[1] - coords[j][1];
        let dz = pos_i[2] - coords[j][2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 > cutoff_sq {
            continue;
        }
        let rj = born_radii[j];
        let d_ij = r2 * inv_4ri / rj;
        let f_gb = if d_ij > EXP_SKIP_CUTOFF {
            r2.sqrt()
        } else {
            (r2 + ri * rj * (-d_ij).exp()).sqrt()
        };
        let kf = kscale_kappa * f_gb;
        let eps_term = if kf > EXP_SKIP_CUTOFF {
            inv_ein
        } else {
            inv_ein - (-kf).exp() * inv_eout
        };
        sum += qi * q[j] * eps_term / f_gb;
    }
    sum
}

/// Borrowed SoA coordinate slices for `pulp` SIMD kernels.
#[derive(Clone, Copy)]
struct SoaCoordsRef<'a> {
    x: &'a [f64],
    y: &'a [f64],
    z: &'a [f64],
}

/// Owned SoA force accumulator for `pulp` SIMD force kernels.
struct SoaForceBuf {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

impl SoaForceBuf {
    fn new(n: usize) -> Self {
        Self {
            x: vec![0.0; n],
            y: vec![0.0; n],
            z: vec![0.0; n],
        }
    }

    fn add_into(&self, forces: &mut [[f64; 3]]) {
        for i in 0..forces.len() {
            forces[i][0] += self.x[i];
            forces[i][1] += self.y[i];
            forces[i][2] += self.z[i];
        }
    }
}

/// Evaluate `exp(-vals)` per lane, returning `0.0` where `vals > EXP_SKIP_CUTOFF`.
#[inline(always)]
fn eval_exp_neg_masked<S: Simd>(
    _simd: S,
    vals: S::f64s,
    d_buf: &mut [f64; 8],
    e_buf: &mut [f64; 8],
) -> S::f64s {
    let lanes = core::mem::size_of::<S::f64s>() / 8;
    S::as_mut_simd_f64s(&mut d_buf[..lanes]).0[0] = vals;
    for l in 0..lanes {
        e_buf[l] = if d_buf[l] > EXP_SKIP_CUTOFF {
            0.0
        } else {
            (-d_buf[l]).exp()
        };
    }
    S::as_simd_f64s(&e_buf[..lanes]).0[0]
}

/// `pulp` SoA `f64` SIMD Pass 2 row energy (`i < j`), zero-salt fast path (`N >= 2,000`).
#[inline]
fn pass2_row_energy_nosalt_simd(
    soa: SoaCoordsRef<'_>,
    q: &[f64],
    born_radii: &[f64],
    cutoff_sq: f64,
    factor: f64,
    arch: Arch,
    i: usize,
) -> f64 {
    struct Kernel<'a> {
        xi: f64,
        yi: f64,
        zi: f64,
        qi: f64,
        ri: f64,
        inv_4ri: f64,
        cutoff_sq: f64,
        xs: &'a [f64],
        ys: &'a [f64],
        zs: &'a [f64],
        qs: &'a [f64],
        rbs: &'a [f64],
    }

    impl<'a> WithSimd for Kernel<'a> {
        type Output = f64;

        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> f64 {
            let lanes = core::mem::size_of::<S::f64s>() / 8;
            let xi = simd.splat_f64s(self.xi);
            let yi = simd.splat_f64s(self.yi);
            let zi = simd.splat_f64s(self.zi);
            let qi = simd.splat_f64s(self.qi);
            let ri = simd.splat_f64s(self.ri);
            let inv_4ri = simd.splat_f64s(self.inv_4ri);
            let c40 = simd.splat_f64s(EXP_SKIP_CUTOFF);
            let cut2 = simd.splat_f64s(self.cutoff_sq);
            let zeros = simd.splat_f64s(0.0);
            let mut sum_v = zeros;

            let (xv, xt) = S::as_simd_f64s(self.xs);
            let (yv, yt) = S::as_simd_f64s(self.ys);
            let (zv, zt) = S::as_simd_f64s(self.zs);
            let (qv, qt) = S::as_simd_f64s(self.qs);
            let (rv, rt) = S::as_simd_f64s(self.rbs);

            let mut d_buf = [0.0f64; 8];
            let mut e_buf = [0.0f64; 8];

            for ((((&xj, &yj), &zj), &qj), &rj) in xv
                .iter()
                .zip(yv.iter())
                .zip(zv.iter())
                .zip(qv.iter())
                .zip(rv.iter())
            {
                let dx = simd.sub_f64s(xi, xj);
                let dy = simd.sub_f64s(yi, yj);
                let dz = simd.sub_f64s(zi, zj);
                let r2 =
                    simd.mul_add_f64s(dx, dx, simd.mul_add_f64s(dy, dy, simd.mul_f64s(dz, dz)));
                let in_cut = simd.less_than_or_equal_f64s(r2, cut2);
                if simd.first_true_m64s(in_cut) == lanes {
                    continue;
                }
                let rirj = simd.mul_f64s(ri, rj);
                let d_ij = simd.div_f64s(simd.mul_f64s(r2, inv_4ri), rj);
                let need_exp = simd.less_than_or_equal_f64s(d_ij, c40);
                let f_gb_sq = if simd.first_true_m64s(need_exp) == lanes {
                    r2
                } else {
                    let ev = eval_exp_neg_masked(simd, d_ij, &mut d_buf, &mut e_buf);
                    simd.mul_add_f64s(rirj, ev, r2)
                };
                let f_gb = simd.sqrt_f64s(f_gb_sq);
                let contrib = simd.div_f64s(simd.mul_f64s(qi, qj), f_gb);
                sum_v = simd.add_f64s(sum_v, simd.select_f64s(in_cut, contrib, zeros));
            }

            let mut s = simd.reduce_sum_f64s(sum_v);
            for ((((&xj, &yj), &zj), &qj), &rj) in xt
                .iter()
                .zip(yt.iter())
                .zip(zt.iter())
                .zip(qt.iter())
                .zip(rt.iter())
            {
                let dx = self.xi - xj;
                let dy = self.yi - yj;
                let dz = self.zi - zj;
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > self.cutoff_sq {
                    continue;
                }
                let d_ij = r2 * self.inv_4ri / rj;
                let f_gb_sq = if d_ij > EXP_SKIP_CUTOFF {
                    r2
                } else {
                    r2 + self.ri * rj * (-d_ij).exp()
                };
                s += self.qi * qj / f_gb_sq.sqrt();
            }
            s
        }
    }

    let start = i + 1;
    arch.dispatch(Kernel {
        xi: soa.x[i],
        yi: soa.y[i],
        zi: soa.z[i],
        qi: q[i] * factor,
        ri: born_radii[i],
        inv_4ri: 0.25 / born_radii[i],
        cutoff_sq,
        xs: &soa.x[start..],
        ys: &soa.y[start..],
        zs: &soa.z[start..],
        qs: &q[start..],
        rbs: &born_radii[start..],
    })
}

/// `pulp` SoA `f64` SIMD Pass 2 row energy (`i < j`), nonzero-salt path (`N >= 2,000`).
#[inline]
fn pass2_row_energy_salt_simd(
    soa: SoaCoordsRef<'_>,
    q: &[f64],
    born_radii: &[f64],
    kernel: &GbKernel,
    arch: Arch,
    i: usize,
) -> f64 {
    struct Kernel<'a> {
        xi: f64,
        yi: f64,
        zi: f64,
        qi: f64,
        ri: f64,
        inv_4ri: f64,
        cutoff_sq: f64,
        inv_ein: f64,
        inv_eout: f64,
        kscale_kappa: f64,
        xs: &'a [f64],
        ys: &'a [f64],
        zs: &'a [f64],
        qs: &'a [f64],
        rbs: &'a [f64],
    }

    impl<'a> WithSimd for Kernel<'a> {
        type Output = f64;

        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> f64 {
            let lanes = core::mem::size_of::<S::f64s>() / 8;
            let xi = simd.splat_f64s(self.xi);
            let yi = simd.splat_f64s(self.yi);
            let zi = simd.splat_f64s(self.zi);
            let qi = simd.splat_f64s(self.qi);
            let ri = simd.splat_f64s(self.ri);
            let inv_4ri = simd.splat_f64s(self.inv_4ri);
            let c40 = simd.splat_f64s(EXP_SKIP_CUTOFF);
            let cut2 = simd.splat_f64s(self.cutoff_sq);
            let inv_ein = simd.splat_f64s(self.inv_ein);
            let inv_eout = simd.splat_f64s(self.inv_eout);
            let ksk = simd.splat_f64s(self.kscale_kappa);
            let zeros = simd.splat_f64s(0.0);
            let mut sum_v = zeros;

            let (xv, xt) = S::as_simd_f64s(self.xs);
            let (yv, yt) = S::as_simd_f64s(self.ys);
            let (zv, zt) = S::as_simd_f64s(self.zs);
            let (qv, qt) = S::as_simd_f64s(self.qs);
            let (rv, rt) = S::as_simd_f64s(self.rbs);

            let mut d_buf = [0.0f64; 8];
            let mut e_buf = [0.0f64; 8];

            for ((((&xj, &yj), &zj), &qj), &rj) in xv
                .iter()
                .zip(yv.iter())
                .zip(zv.iter())
                .zip(qv.iter())
                .zip(rv.iter())
            {
                let dx = simd.sub_f64s(xi, xj);
                let dy = simd.sub_f64s(yi, yj);
                let dz = simd.sub_f64s(zi, zj);
                let r2 =
                    simd.mul_add_f64s(dx, dx, simd.mul_add_f64s(dy, dy, simd.mul_f64s(dz, dz)));
                let in_cut = simd.less_than_or_equal_f64s(r2, cut2);
                if simd.first_true_m64s(in_cut) == lanes {
                    continue;
                }
                let rirj = simd.mul_f64s(ri, rj);
                let d_ij = simd.div_f64s(simd.mul_f64s(r2, inv_4ri), rj);
                let need_exp = simd.less_than_or_equal_f64s(d_ij, c40);
                let f_gb_sq = if simd.first_true_m64s(need_exp) == lanes {
                    r2
                } else {
                    let ev = eval_exp_neg_masked(simd, d_ij, &mut d_buf, &mut e_buf);
                    simd.mul_add_f64s(rirj, ev, r2)
                };
                let f_gb = simd.sqrt_f64s(f_gb_sq);
                let kf = simd.mul_f64s(ksk, f_gb);
                let need_kf_exp = simd.less_than_or_equal_f64s(kf, c40);
                let eps_term = if simd.first_true_m64s(need_kf_exp) == lanes {
                    inv_ein
                } else {
                    let ev = eval_exp_neg_masked(simd, kf, &mut d_buf, &mut e_buf);
                    simd.sub_f64s(inv_ein, simd.mul_f64s(ev, inv_eout))
                };
                let contrib = simd.div_f64s(simd.mul_f64s(simd.mul_f64s(qi, qj), eps_term), f_gb);
                sum_v = simd.add_f64s(sum_v, simd.select_f64s(in_cut, contrib, zeros));
            }

            let mut s = simd.reduce_sum_f64s(sum_v);
            for ((((&xj, &yj), &zj), &qj), &rj) in xt
                .iter()
                .zip(yt.iter())
                .zip(zt.iter())
                .zip(qt.iter())
                .zip(rt.iter())
            {
                let dx = self.xi - xj;
                let dy = self.yi - yj;
                let dz = self.zi - zj;
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > self.cutoff_sq {
                    continue;
                }
                let d_ij = r2 * self.inv_4ri / rj;
                let f_gb = if d_ij > EXP_SKIP_CUTOFF {
                    r2.sqrt()
                } else {
                    (r2 + self.ri * rj * (-d_ij).exp()).sqrt()
                };
                let kf = self.kscale_kappa * f_gb;
                let eps_term = if kf > EXP_SKIP_CUTOFF {
                    self.inv_ein
                } else {
                    self.inv_ein - (-kf).exp() * self.inv_eout
                };
                s += self.qi * qj * eps_term / f_gb;
            }
            s
        }
    }

    let start = i + 1;
    arch.dispatch(Kernel {
        xi: soa.x[i],
        yi: soa.y[i],
        zi: soa.z[i],
        qi: -q[i],
        ri: born_radii[i],
        inv_4ri: 0.25 / born_radii[i],
        cutoff_sq: kernel.cutoff_sq,
        inv_ein: kernel.inv_ein,
        inv_eout: kernel.inv_eout,
        kscale_kappa: kernel.kscale_kappa,
        xs: &soa.x[start..],
        ys: &soa.y[start..],
        zs: &soa.z[start..],
        qs: &q[start..],
        rbs: &born_radii[start..],
    })
}

/// Compute GB energy given pre-computed Born radii, charges, kernel, and scratch.
fn compute_gb_energy_from_radii_inner(
    coords: &[[f64; 3]],
    q: &[f64],
    kernel: &GbKernel,
    born_radii: &[f64],
    scratch: &mut GbScratch,
) -> f64 {
    let n = coords.len();
    let self_energy: f64 = (0..n)
        .map(|i| kernel.self_energy(q[i], born_radii[i]))
        .sum();

    let no_salt = kernel.kappa <= 0.0;
    let factor = 2.0 * kernel.dielectric_no_salt;

    let cross_energy: f64 = if n >= GB_SIMD_THRESHOLD {
        scratch.pack_soa(coords);
        let arch = Arch::new();
        let soa = SoaCoordsRef {
            x: &scratch.x,
            y: &scratch.y,
            z: &scratch.z,
        };
        if no_salt {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    pass2_row_energy_nosalt_simd(
                        soa,
                        q,
                        born_radii,
                        kernel.cutoff_sq,
                        factor,
                        arch,
                        i,
                    )
                })
                .sum()
        } else {
            (0..n)
                .into_par_iter()
                .map(|i| pass2_row_energy_salt_simd(soa, q, born_radii, kernel, arch, i))
                .sum()
        }
    } else if n >= GB_RAYON_THRESHOLD {
        if no_salt {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    pass2_row_energy_nosalt_scalar(
                        coords,
                        q,
                        born_radii,
                        kernel.cutoff_sq,
                        factor,
                        i,
                    )
                })
                .sum()
        } else {
            (0..n)
                .into_par_iter()
                .map(|i| pass2_row_energy_salt_scalar(coords, q, born_radii, kernel, i))
                .sum()
        }
    } else if no_salt {
        (0..n)
            .map(|i| {
                pass2_row_energy_nosalt_scalar(coords, q, born_radii, kernel.cutoff_sq, factor, i)
            })
            .sum()
    } else {
        (0..n)
            .map(|i| pass2_row_energy_salt_scalar(coords, q, born_radii, kernel, i))
            .sum()
    };

    COULOMB_KCAL_ANGSTROM * (self_energy + cross_energy)
}

/// Accumulate symmetric `i < j` half-pair GB energies into `per_atom`.
#[inline]
fn per_atom_row_accum(
    coords: &[[f64; 3]],
    q: &[f64],
    born_radii: &[f64],
    kernel: &GbKernel,
    i: usize,
    per_atom: &mut [f64],
) {
    let n = coords.len();
    let pos_i = coords[i];
    let qi = q[i];
    let ri = born_radii[i];
    let inv_4ri = 0.25 / ri;
    let cutoff_sq = kernel.cutoff_sq;
    let mut sum_i = 0.0;

    if kernel.kappa <= 0.0 {
        let pref = kernel.dielectric_no_salt * qi;
        for j in (i + 1)..n {
            let dx = pos_i[0] - coords[j][0];
            let dy = pos_i[1] - coords[j][1];
            let dz = pos_i[2] - coords[j][2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 > cutoff_sq {
                continue;
            }
            let rj = born_radii[j];
            let d_ij = r2 * inv_4ri / rj;
            let f_gb = if d_ij > EXP_SKIP_CUTOFF {
                r2.sqrt()
            } else {
                (r2 + ri * rj * (-d_ij).exp()).sqrt()
            };
            let half_e = pref * q[j] / f_gb;
            sum_i += half_e;
            per_atom[j] += half_e;
        }
    } else {
        let pref = -0.5 * qi;
        let inv_ein = kernel.inv_ein;
        let inv_eout = kernel.inv_eout;
        let ksk = kernel.kscale_kappa;
        for j in (i + 1)..n {
            let dx = pos_i[0] - coords[j][0];
            let dy = pos_i[1] - coords[j][1];
            let dz = pos_i[2] - coords[j][2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 > cutoff_sq {
                continue;
            }
            let rj = born_radii[j];
            let d_ij = r2 * inv_4ri / rj;
            let f_gb = if d_ij > EXP_SKIP_CUTOFF {
                r2.sqrt()
            } else {
                (r2 + ri * rj * (-d_ij).exp()).sqrt()
            };
            let kf = ksk * f_gb;
            let eps_term = if kf > EXP_SKIP_CUTOFF {
                inv_ein
            } else {
                inv_ein - (-kf).exp() * inv_eout
            };
            let half_e = pref * q[j] * eps_term / f_gb;
            sum_i += half_e;
            per_atom[j] += half_e;
        }
    }
    per_atom[i] += sum_i;
}

/// Compute per-atom GB polar solvation energies (kcal/mol) using `i < j` symmetry.
fn compute_gb_per_atom_from_radii_inner(
    coords: &[[f64; 3]],
    q: &[f64],
    kernel: &GbKernel,
    born_radii: &[f64],
) -> Vec<f64> {
    let n = coords.len();
    let mut per_atom: Vec<f64> = (0..n)
        .map(|i| kernel.self_energy(q[i], born_radii[i]))
        .collect();

    if n < GB_RAYON_THRESHOLD {
        for i in 0..n {
            per_atom_row_accum(coords, q, born_radii, kernel, i, &mut per_atom);
        }
    } else {
        let n_threads = rayon::current_num_threads().clamp(1, n);
        let partials: Vec<Vec<f64>> = (0..n_threads)
            .into_par_iter()
            .map(|tid| {
                let mut local = vec![0.0; n];
                let mut i = tid;
                while i < n {
                    per_atom_row_accum(coords, q, born_radii, kernel, i, &mut local);
                    i += n_threads;
                }
                local
            })
            .collect();
        for p in partials {
            for i in 0..n {
                per_atom[i] += p[i];
            }
        }
    }

    for v in &mut per_atom {
        *v *= COULOMB_KCAL_ANGSTROM;
    }
    per_atom
}

/// Scalar fused Pass 2 energy + direct forces + `de_dr` row kernel for atom `i`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn pass2_row_forces_scalar(
    coords: &[[f64; 3]],
    q: &[f64],
    born_radii: &[f64],
    kernel: &GbKernel,
    i: usize,
    de_dr: &mut [f64],
    forces: &mut [[f64; 3]],
) -> f64 {
    let n = coords.len();
    let pos_i = coords[i];
    let qi = q[i];
    let ri = born_radii[i];
    let inv_4ri = 0.25 / ri;
    let cutoff_sq = kernel.cutoff_sq;

    let mut e_acc = 0.0;
    let mut dedr_i = 0.0;
    let (mut fix, mut fiy, mut fiz) = (0.0, 0.0, 0.0);

    if kernel.kappa <= 0.0 {
        let c_no_salt = kernel.dielectric_no_salt * qi;
        let c_no_salt_coul = COULOMB_KCAL_ANGSTROM * c_no_salt;
        for j in (i + 1)..n {
            let dx = pos_i[0] - coords[j][0];
            let dy = pos_i[1] - coords[j][1];
            let dz = pos_i[2] - coords[j][2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 > cutoff_sq {
                continue;
            }
            let qj = q[j];
            let rj = born_radii[j];
            let d_ij = r2 * inv_4ri / rj;
            if d_ij > EXP_SKIP_CUTOFF {
                let inv_fgb = 1.0 / r2.sqrt();
                let inv_fgb2 = inv_fgb * inv_fgb;
                e_acc += 2.0 * c_no_salt * qj * inv_fgb;
                let f_dir = 2.0 * c_no_salt_coul * qj * inv_fgb2 * inv_fgb;
                let dfx = f_dir * dx;
                let dfy = f_dir * dy;
                let dfz = f_dir * dz;
                fix += dfx;
                fiy += dfy;
                fiz += dfz;
                forces[j][0] -= dfx;
                forces[j][1] -= dfy;
                forces[j][2] -= dfz;
            } else {
                let ri_rj = ri * rj;
                let exp_d = (-d_ij).exp();
                let inv_fgb = 1.0 / (r2 + ri_rj * exp_d).sqrt();
                let inv_fgb2 = inv_fgb * inv_fgb;
                e_acc += 2.0 * c_no_salt * qj * inv_fgb;
                let d_half_df = -c_no_salt_coul * qj * inv_fgb2;
                let f_dir = -2.0 * d_half_df * (1.0 - 0.25 * exp_d) * inv_fgb;
                let dfx = f_dir * dx;
                let dfy = f_dir * dy;
                let dfz = f_dir * dz;
                fix += dfx;
                fiy += dfy;
                fiz += dfz;
                forces[j][0] -= dfx;
                forces[j][1] -= dfy;
                forces[j][2] -= dfz;

                let r_common = d_half_df * exp_d * (1.0 + d_ij) * inv_fgb;
                dedr_i += r_common * rj;
                de_dr[j] += r_common * ri;
            }
        }
    } else {
        let inv_ein = kernel.inv_ein;
        let inv_eout = kernel.inv_eout;
        let ksk = kernel.kscale_kappa;
        let half_qi = 0.5 * qi;
        let half_qi_coul = COULOMB_KCAL_ANGSTROM * half_qi;
        for j in (i + 1)..n {
            let dx = pos_i[0] - coords[j][0];
            let dy = pos_i[1] - coords[j][1];
            let dz = pos_i[2] - coords[j][2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 > cutoff_sq {
                continue;
            }
            let qj = q[j];
            let rj = born_radii[j];
            let d_ij = r2 * inv_4ri / rj;
            let (exp_d, f_gb) = if d_ij > EXP_SKIP_CUTOFF {
                (0.0, r2.sqrt())
            } else {
                let exp_d = (-d_ij).exp();
                (exp_d, (r2 + ri * rj * exp_d).sqrt())
            };
            let inv_fgb = 1.0 / f_gb;
            let inv_fgb2 = inv_fgb * inv_fgb;
            let kf = ksk * f_gb;
            let exp_kf_eout = if kf > EXP_SKIP_CUTOFF {
                0.0
            } else {
                (-kf).exp() * inv_eout
            };

            // Fused half_energy and d_half_energy_df using a single exp(-kf) and 1/f_gb.
            e_acc += -2.0 * half_qi * qj * (inv_ein - exp_kf_eout) * inv_fgb;
            let d_half_df = half_qi_coul * qj * inv_fgb2 * (inv_ein - exp_kf_eout * (1.0 + kf));

            let f_dir = -2.0 * d_half_df * (1.0 - 0.25 * exp_d) * inv_fgb;
            let dfx = f_dir * dx;
            let dfy = f_dir * dy;
            let dfz = f_dir * dz;
            fix += dfx;
            fiy += dfy;
            fiz += dfz;
            forces[j][0] -= dfx;
            forces[j][1] -= dfy;
            forces[j][2] -= dfz;

            if exp_d != 0.0 {
                let r_common = d_half_df * exp_d * (1.0 + d_ij) * inv_fgb;
                dedr_i += r_common * rj;
                de_dr[j] += r_common * ri;
            }
        }
    }

    de_dr[i] += dedr_i;
    forces[i][0] += fix;
    forces[i][1] += fiy;
    forces[i][2] += fiz;
    e_acc
}

/// `pulp` SoA `f64` SIMD fused Pass 2 energy + direct forces + `de_dr` row kernel (`kappa <= 0`, `N >= 2,000`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn pass2_row_forces_nosalt_simd(
    soa: SoaCoordsRef<'_>,
    q: &[f64],
    born_radii: &[f64],
    kernel: &GbKernel,
    arch: Arch,
    i: usize,
    de_dr: &mut [f64],
    fbuf: &mut SoaForceBuf,
) -> f64 {
    struct Kernel<'a> {
        xi: f64,
        yi: f64,
        zi: f64,
        ri: f64,
        inv_4ri: f64,
        cutoff_sq: f64,
        c_no_salt: f64,
        c_no_salt_coul: f64,
        xs: &'a [f64],
        ys: &'a [f64],
        zs: &'a [f64],
        qs: &'a [f64],
        rbs: &'a [f64],
        dedrs: &'a mut [f64],
        fxs: &'a mut [f64],
        fys: &'a mut [f64],
        fzs: &'a mut [f64],
    }

    impl<'a> WithSimd for Kernel<'a> {
        type Output = (f64, f64, f64, f64, f64);

        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> (f64, f64, f64, f64, f64) {
            let lanes = core::mem::size_of::<S::f64s>() / 8;
            let xi = simd.splat_f64s(self.xi);
            let yi = simd.splat_f64s(self.yi);
            let zi = simd.splat_f64s(self.zi);
            let ri = simd.splat_f64s(self.ri);
            let inv_4ri = simd.splat_f64s(self.inv_4ri);
            let c40 = simd.splat_f64s(EXP_SKIP_CUTOFF);
            let cut2 = simd.splat_f64s(self.cutoff_sq);
            let c_e = simd.splat_f64s(2.0 * self.c_no_salt);
            let c_f = simd.splat_f64s(2.0 * self.c_no_salt_coul);
            let neg_c_coul = simd.splat_f64s(-self.c_no_salt_coul);
            let ones = simd.splat_f64s(1.0);
            let c025 = simd.splat_f64s(0.25);
            let cneg2 = simd.splat_f64s(-2.0);
            let zeros = simd.splat_f64s(0.0);

            let mut e_v = zeros;
            let mut dedr_i_v = zeros;
            let mut fix_v = zeros;
            let mut fiy_v = zeros;
            let mut fiz_v = zeros;

            let (xv, xt) = S::as_simd_f64s(self.xs);
            let (yv, yt) = S::as_simd_f64s(self.ys);
            let (zv, zt) = S::as_simd_f64s(self.zs);
            let (qv, qt) = S::as_simd_f64s(self.qs);
            let (rv, rt) = S::as_simd_f64s(self.rbs);
            let (drv, drt) = S::as_mut_simd_f64s(self.dedrs);
            let (fxv, fxt) = S::as_mut_simd_f64s(self.fxs);
            let (fyv, fyt) = S::as_mut_simd_f64s(self.fys);
            let (fzv, fzt) = S::as_mut_simd_f64s(self.fzs);

            let mut d_buf = [0.0f64; 8];
            let mut e_buf = [0.0f64; 8];

            for ((((((((&xj, &yj), &zj), &qj), &rj), drj), fxj), fyj), fzj) in xv
                .iter()
                .zip(yv.iter())
                .zip(zv.iter())
                .zip(qv.iter())
                .zip(rv.iter())
                .zip(drv.iter_mut())
                .zip(fxv.iter_mut())
                .zip(fyv.iter_mut())
                .zip(fzv.iter_mut())
            {
                let dx = simd.sub_f64s(xi, xj);
                let dy = simd.sub_f64s(yi, yj);
                let dz = simd.sub_f64s(zi, zj);
                let r2 =
                    simd.mul_add_f64s(dx, dx, simd.mul_add_f64s(dy, dy, simd.mul_f64s(dz, dz)));
                let in_cut = simd.less_than_or_equal_f64s(r2, cut2);
                if simd.first_true_m64s(in_cut) == lanes {
                    continue;
                }
                let rirj = simd.mul_f64s(ri, rj);
                let d_ij = simd.div_f64s(simd.mul_f64s(r2, inv_4ri), rj);
                let need_exp = simd.less_than_or_equal_f64s(d_ij, c40);

                if simd.first_true_m64s(need_exp) == lanes {
                    let inv_fgb = simd.div_f64s(ones, simd.sqrt_f64s(r2));
                    let inv_fgb2 = simd.mul_f64s(inv_fgb, inv_fgb);
                    let e_pair = simd.mul_f64s(simd.mul_f64s(c_e, qj), inv_fgb);
                    let f_dir = simd.select_f64s(
                        in_cut,
                        simd.mul_f64s(simd.mul_f64s(c_f, qj), simd.mul_f64s(inv_fgb2, inv_fgb)),
                        zeros,
                    );
                    e_v = simd.add_f64s(e_v, simd.select_f64s(in_cut, e_pair, zeros));
                    let dfx = simd.mul_f64s(f_dir, dx);
                    let dfy = simd.mul_f64s(f_dir, dy);
                    let dfz = simd.mul_f64s(f_dir, dz);
                    fix_v = simd.add_f64s(fix_v, dfx);
                    fiy_v = simd.add_f64s(fiy_v, dfy);
                    fiz_v = simd.add_f64s(fiz_v, dfz);
                    *fxj = simd.sub_f64s(*fxj, dfx);
                    *fyj = simd.sub_f64s(*fyj, dfy);
                    *fzj = simd.sub_f64s(*fzj, dfz);
                } else {
                    let exp_d = eval_exp_neg_masked(simd, d_ij, &mut d_buf, &mut e_buf);
                    let f_gb_sq = simd.mul_add_f64s(rirj, exp_d, r2);
                    let inv_fgb = simd.div_f64s(ones, simd.sqrt_f64s(f_gb_sq));
                    let inv_fgb2 = simd.mul_f64s(inv_fgb, inv_fgb);

                    let e_pair = simd.mul_f64s(simd.mul_f64s(c_e, qj), inv_fgb);
                    e_v = simd.add_f64s(e_v, simd.select_f64s(in_cut, e_pair, zeros));

                    let d_half_df = simd.select_f64s(
                        in_cut,
                        simd.mul_f64s(simd.mul_f64s(neg_c_coul, qj), inv_fgb2),
                        zeros,
                    );
                    let f_dir = simd.mul_f64s(
                        simd.mul_f64s(cneg2, d_half_df),
                        simd.mul_f64s(simd.sub_f64s(ones, simd.mul_f64s(c025, exp_d)), inv_fgb),
                    );
                    let dfx = simd.mul_f64s(f_dir, dx);
                    let dfy = simd.mul_f64s(f_dir, dy);
                    let dfz = simd.mul_f64s(f_dir, dz);
                    fix_v = simd.add_f64s(fix_v, dfx);
                    fiy_v = simd.add_f64s(fiy_v, dfy);
                    fiz_v = simd.add_f64s(fiz_v, dfz);
                    *fxj = simd.sub_f64s(*fxj, dfx);
                    *fyj = simd.sub_f64s(*fyj, dfy);
                    *fzj = simd.sub_f64s(*fzj, dfz);

                    let r_common = simd.mul_f64s(
                        simd.mul_f64s(d_half_df, exp_d),
                        simd.mul_f64s(simd.add_f64s(ones, d_ij), inv_fgb),
                    );
                    dedr_i_v = simd.mul_add_f64s(r_common, rj, dedr_i_v);
                    *drj = simd.mul_add_f64s(r_common, ri, *drj);
                }
            }

            let mut e_acc = simd.reduce_sum_f64s(e_v);
            let mut dedr_i = simd.reduce_sum_f64s(dedr_i_v);
            let mut fix = simd.reduce_sum_f64s(fix_v);
            let mut fiy = simd.reduce_sum_f64s(fiy_v);
            let mut fiz = simd.reduce_sum_f64s(fiz_v);

            for ((((((((&xj, &yj), &zj), &qj), &rj), drj), fxj), fyj), fzj) in xt
                .iter()
                .zip(yt.iter())
                .zip(zt.iter())
                .zip(qt.iter())
                .zip(rt.iter())
                .zip(drt.iter_mut())
                .zip(fxt.iter_mut())
                .zip(fyt.iter_mut())
                .zip(fzt.iter_mut())
            {
                let dx = self.xi - xj;
                let dy = self.yi - yj;
                let dz = self.zi - zj;
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > self.cutoff_sq {
                    continue;
                }
                let d_ij = r2 * self.inv_4ri / rj;
                if d_ij > EXP_SKIP_CUTOFF {
                    let inv_fgb = 1.0 / r2.sqrt();
                    let inv_fgb2 = inv_fgb * inv_fgb;
                    e_acc += 2.0 * self.c_no_salt * qj * inv_fgb;
                    let f_dir = 2.0 * self.c_no_salt_coul * qj * inv_fgb2 * inv_fgb;
                    let dfx = f_dir * dx;
                    let dfy = f_dir * dy;
                    let dfz = f_dir * dz;
                    fix += dfx;
                    fiy += dfy;
                    fiz += dfz;
                    *fxj -= dfx;
                    *fyj -= dfy;
                    *fzj -= dfz;
                } else {
                    let exp_d = (-d_ij).exp();
                    let inv_fgb = 1.0 / (r2 + self.ri * rj * exp_d).sqrt();
                    let inv_fgb2 = inv_fgb * inv_fgb;
                    e_acc += 2.0 * self.c_no_salt * qj * inv_fgb;
                    let d_half_df = -self.c_no_salt_coul * qj * inv_fgb2;
                    let f_dir = -2.0 * d_half_df * (1.0 - 0.25 * exp_d) * inv_fgb;
                    let dfx = f_dir * dx;
                    let dfy = f_dir * dy;
                    let dfz = f_dir * dz;
                    fix += dfx;
                    fiy += dfy;
                    fiz += dfz;
                    *fxj -= dfx;
                    *fyj -= dfy;
                    *fzj -= dfz;

                    let r_common = d_half_df * exp_d * (1.0 + d_ij) * inv_fgb;
                    dedr_i += r_common * rj;
                    *drj += r_common * self.ri;
                }
            }

            (e_acc, dedr_i, fix, fiy, fiz)
        }
    }

    let start = i + 1;
    let c_no_salt = kernel.dielectric_no_salt * q[i];
    let (e_acc, dedr_i, dfx, dfy, dfz) = arch.dispatch(Kernel {
        xi: soa.x[i],
        yi: soa.y[i],
        zi: soa.z[i],
        ri: born_radii[i],
        inv_4ri: 0.25 / born_radii[i],
        cutoff_sq: kernel.cutoff_sq,
        c_no_salt,
        c_no_salt_coul: COULOMB_KCAL_ANGSTROM * c_no_salt,
        xs: &soa.x[start..],
        ys: &soa.y[start..],
        zs: &soa.z[start..],
        qs: &q[start..],
        rbs: &born_radii[start..],
        dedrs: &mut de_dr[start..],
        fxs: &mut fbuf.x[start..],
        fys: &mut fbuf.y[start..],
        fzs: &mut fbuf.z[start..],
    });
    de_dr[i] += dedr_i;
    fbuf.x[i] += dfx;
    fbuf.y[i] += dfy;
    fbuf.z[i] += dfz;
    e_acc
}

/// `pulp` SoA `f64` SIMD fused Pass 2 energy + direct forces + `de_dr` row kernel (`kappa > 0`, `N >= 2,000`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn pass2_row_forces_salt_simd(
    soa: SoaCoordsRef<'_>,
    q: &[f64],
    born_radii: &[f64],
    kernel: &GbKernel,
    arch: Arch,
    i: usize,
    de_dr: &mut [f64],
    fbuf: &mut SoaForceBuf,
) -> f64 {
    struct Kernel<'a> {
        xi: f64,
        yi: f64,
        zi: f64,
        ri: f64,
        inv_4ri: f64,
        cutoff_sq: f64,
        inv_ein: f64,
        inv_eout: f64,
        kscale_kappa: f64,
        half_qi: f64,
        half_qi_coul: f64,
        xs: &'a [f64],
        ys: &'a [f64],
        zs: &'a [f64],
        qs: &'a [f64],
        rbs: &'a [f64],
        dedrs: &'a mut [f64],
        fxs: &'a mut [f64],
        fys: &'a mut [f64],
        fzs: &'a mut [f64],
    }

    impl<'a> WithSimd for Kernel<'a> {
        type Output = (f64, f64, f64, f64, f64);

        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> (f64, f64, f64, f64, f64) {
            let lanes = core::mem::size_of::<S::f64s>() / 8;
            let xi = simd.splat_f64s(self.xi);
            let yi = simd.splat_f64s(self.yi);
            let zi = simd.splat_f64s(self.zi);
            let ri = simd.splat_f64s(self.ri);
            let inv_4ri = simd.splat_f64s(self.inv_4ri);
            let c40 = simd.splat_f64s(EXP_SKIP_CUTOFF);
            let cut2 = simd.splat_f64s(self.cutoff_sq);
            let inv_ein = simd.splat_f64s(self.inv_ein);
            let inv_eout = simd.splat_f64s(self.inv_eout);
            let ksk = simd.splat_f64s(self.kscale_kappa);
            let neg_2_half_qi = simd.splat_f64s(-2.0 * self.half_qi);
            let half_qi_coul = simd.splat_f64s(self.half_qi_coul);
            let ones = simd.splat_f64s(1.0);
            let c025 = simd.splat_f64s(0.25);
            let cneg2 = simd.splat_f64s(-2.0);
            let zeros = simd.splat_f64s(0.0);

            let mut e_v = zeros;
            let mut dedr_i_v = zeros;
            let mut fix_v = zeros;
            let mut fiy_v = zeros;
            let mut fiz_v = zeros;

            let (xv, xt) = S::as_simd_f64s(self.xs);
            let (yv, yt) = S::as_simd_f64s(self.ys);
            let (zv, zt) = S::as_simd_f64s(self.zs);
            let (qv, qt) = S::as_simd_f64s(self.qs);
            let (rv, rt) = S::as_simd_f64s(self.rbs);
            let (drv, drt) = S::as_mut_simd_f64s(self.dedrs);
            let (fxv, fxt) = S::as_mut_simd_f64s(self.fxs);
            let (fyv, fyt) = S::as_mut_simd_f64s(self.fys);
            let (fzv, fzt) = S::as_mut_simd_f64s(self.fzs);

            let mut d_buf = [0.0f64; 8];
            let mut e_buf = [0.0f64; 8];

            for ((((((((&xj, &yj), &zj), &qj), &rj), drj), fxj), fyj), fzj) in xv
                .iter()
                .zip(yv.iter())
                .zip(zv.iter())
                .zip(qv.iter())
                .zip(rv.iter())
                .zip(drv.iter_mut())
                .zip(fxv.iter_mut())
                .zip(fyv.iter_mut())
                .zip(fzv.iter_mut())
            {
                let dx = simd.sub_f64s(xi, xj);
                let dy = simd.sub_f64s(yi, yj);
                let dz = simd.sub_f64s(zi, zj);
                let r2 =
                    simd.mul_add_f64s(dx, dx, simd.mul_add_f64s(dy, dy, simd.mul_f64s(dz, dz)));
                let in_cut = simd.less_than_or_equal_f64s(r2, cut2);
                if simd.first_true_m64s(in_cut) == lanes {
                    continue;
                }
                let rirj = simd.mul_f64s(ri, rj);
                let d_ij = simd.div_f64s(simd.mul_f64s(r2, inv_4ri), rj);
                let need_exp = simd.less_than_or_equal_f64s(d_ij, c40);
                let all_skip_d = simd.first_true_m64s(need_exp) == lanes;

                let (exp_d, f_gb) = if all_skip_d {
                    (zeros, simd.sqrt_f64s(r2))
                } else {
                    let exp_d = eval_exp_neg_masked(simd, d_ij, &mut d_buf, &mut e_buf);
                    (exp_d, simd.sqrt_f64s(simd.mul_add_f64s(rirj, exp_d, r2)))
                };
                let inv_fgb = simd.div_f64s(ones, f_gb);
                let inv_fgb2 = simd.mul_f64s(inv_fgb, inv_fgb);

                let kf = simd.mul_f64s(ksk, f_gb);
                let need_kf = simd.less_than_or_equal_f64s(kf, c40);
                let exp_kf_eout = if simd.first_true_m64s(need_kf) == lanes {
                    zeros
                } else {
                    simd.mul_f64s(
                        eval_exp_neg_masked(simd, kf, &mut d_buf, &mut e_buf),
                        inv_eout,
                    )
                };

                let eps_e = simd.sub_f64s(inv_ein, exp_kf_eout);
                let e_pair = simd.mul_f64s(
                    simd.mul_f64s(simd.mul_f64s(neg_2_half_qi, qj), eps_e),
                    inv_fgb,
                );
                e_v = simd.add_f64s(e_v, simd.select_f64s(in_cut, e_pair, zeros));

                let eps_df =
                    simd.sub_f64s(inv_ein, simd.mul_f64s(exp_kf_eout, simd.add_f64s(ones, kf)));
                let d_half_df = simd.select_f64s(
                    in_cut,
                    simd.mul_f64s(
                        simd.mul_f64s(simd.mul_f64s(half_qi_coul, qj), inv_fgb2),
                        eps_df,
                    ),
                    zeros,
                );
                let f_dir = if all_skip_d {
                    simd.mul_f64s(simd.mul_f64s(cneg2, d_half_df), inv_fgb)
                } else {
                    simd.mul_f64s(
                        simd.mul_f64s(cneg2, d_half_df),
                        simd.mul_f64s(simd.sub_f64s(ones, simd.mul_f64s(c025, exp_d)), inv_fgb),
                    )
                };
                let dfx = simd.mul_f64s(f_dir, dx);
                let dfy = simd.mul_f64s(f_dir, dy);
                let dfz = simd.mul_f64s(f_dir, dz);
                fix_v = simd.add_f64s(fix_v, dfx);
                fiy_v = simd.add_f64s(fiy_v, dfy);
                fiz_v = simd.add_f64s(fiz_v, dfz);
                *fxj = simd.sub_f64s(*fxj, dfx);
                *fyj = simd.sub_f64s(*fyj, dfy);
                *fzj = simd.sub_f64s(*fzj, dfz);

                if !all_skip_d {
                    let r_common = simd.mul_f64s(
                        simd.mul_f64s(d_half_df, exp_d),
                        simd.mul_f64s(simd.add_f64s(ones, d_ij), inv_fgb),
                    );
                    dedr_i_v = simd.mul_add_f64s(r_common, rj, dedr_i_v);
                    *drj = simd.mul_add_f64s(r_common, ri, *drj);
                }
            }

            let mut e_acc = simd.reduce_sum_f64s(e_v);
            let mut dedr_i = simd.reduce_sum_f64s(dedr_i_v);
            let mut fix = simd.reduce_sum_f64s(fix_v);
            let mut fiy = simd.reduce_sum_f64s(fiy_v);
            let mut fiz = simd.reduce_sum_f64s(fiz_v);

            for ((((((((&xj, &yj), &zj), &qj), &rj), drj), fxj), fyj), fzj) in xt
                .iter()
                .zip(yt.iter())
                .zip(zt.iter())
                .zip(qt.iter())
                .zip(rt.iter())
                .zip(drt.iter_mut())
                .zip(fxt.iter_mut())
                .zip(fyt.iter_mut())
                .zip(fzt.iter_mut())
            {
                let dx = self.xi - xj;
                let dy = self.yi - yj;
                let dz = self.zi - zj;
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > self.cutoff_sq {
                    continue;
                }
                let d_ij = r2 * self.inv_4ri / rj;
                let (exp_d, f_gb) = if d_ij > EXP_SKIP_CUTOFF {
                    (0.0, r2.sqrt())
                } else {
                    let exp_d = (-d_ij).exp();
                    (exp_d, (r2 + self.ri * rj * exp_d).sqrt())
                };
                let inv_fgb = 1.0 / f_gb;
                let inv_fgb2 = inv_fgb * inv_fgb;
                let kf = self.kscale_kappa * f_gb;
                let exp_kf_eout = if kf > EXP_SKIP_CUTOFF {
                    0.0
                } else {
                    (-kf).exp() * self.inv_eout
                };

                e_acc += -2.0 * self.half_qi * qj * (self.inv_ein - exp_kf_eout) * inv_fgb;
                let d_half_df =
                    self.half_qi_coul * qj * inv_fgb2 * (self.inv_ein - exp_kf_eout * (1.0 + kf));
                let f_dir = -2.0 * d_half_df * (1.0 - 0.25 * exp_d) * inv_fgb;
                let dfx = f_dir * dx;
                let dfy = f_dir * dy;
                let dfz = f_dir * dz;
                fix += dfx;
                fiy += dfy;
                fiz += dfz;
                *fxj -= dfx;
                *fyj -= dfy;
                *fzj -= dfz;

                if exp_d != 0.0 {
                    let r_common = d_half_df * exp_d * (1.0 + d_ij) * inv_fgb;
                    dedr_i += r_common * rj;
                    *drj += r_common * self.ri;
                }
            }

            (e_acc, dedr_i, fix, fiy, fiz)
        }
    }

    let start = i + 1;
    let half_qi = 0.5 * q[i];
    let (e_acc, dedr_i, dfx, dfy, dfz) = arch.dispatch(Kernel {
        xi: soa.x[i],
        yi: soa.y[i],
        zi: soa.z[i],
        ri: born_radii[i],
        inv_4ri: 0.25 / born_radii[i],
        cutoff_sq: kernel.cutoff_sq,
        inv_ein: kernel.inv_ein,
        inv_eout: kernel.inv_eout,
        kscale_kappa: kernel.kscale_kappa,
        half_qi,
        half_qi_coul: COULOMB_KCAL_ANGSTROM * half_qi,
        xs: &soa.x[start..],
        ys: &soa.y[start..],
        zs: &soa.z[start..],
        qs: &q[start..],
        rbs: &born_radii[start..],
        dedrs: &mut de_dr[start..],
        fxs: &mut fbuf.x[start..],
        fys: &mut fbuf.y[start..],
        fzs: &mut fbuf.z[start..],
    });
    de_dr[i] += dedr_i;
    fbuf.x[i] += dfx;
    fbuf.y[i] += dfy;
    fbuf.z[i] += dfz;
    e_acc
}

/// Shared read-only context for Pass 4 Born-radius chain-rule forces.
struct Pass4Ctx<'a> {
    prepared: &'a PreparedGbAtoms,
    coords: &'a [[f64; 3]],
    de_dpsi: &'a [f64],
    r_cut_born_sq: f64,
    rgbmax: f64,
}

impl Pass4Ctx<'_> {
    /// Accumulate chain-rule force pair `(i, j)` (`i < j`) into `fi` and `forces[j]`.
    #[inline]
    fn pair_force(&self, i: usize, j: usize, fi: &mut [f64; 3], forces: &mut [[f64; 3]]) {
        let dx = self.coords[i][0] - self.coords[j][0];
        let dy = self.coords[i][1] - self.coords[j][1];
        let dz = self.coords[i][2] - self.coords[j][2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 > self.r_cut_born_sq || r2 == 0.0 {
            return;
        }
        let r = r2.sqrt();
        let rho_i = self.prepared.rho[i];
        let si = self.prepared.scaled_rho[i];
        let rho_j = self.prepared.rho[j];
        let sj = self.prepared.scaled_rho[j];

        let mut di_ij_dr = hct_descreening_deriv(rho_i, sj, r, self.rgbmax);
        let mut di_ji_dr = hct_descreening_deriv(rho_j, si, r, self.rgbmax);

        if let Some(ref neck) = self.prepared.neck {
            let rad_i = self.prepared.radii[i];
            let rad_j = self.prepared.radii[j];
            let (d0_ij, m0_ij) = neck.d0_m0(i, j);
            let (d0_ji, m0_ji) = neck.d0_m0(j, i);
            di_ij_dr += neck_descreening_deriv_table(rad_i, rad_j, d0_ij, m0_ij, r);
            di_ji_dr += neck_descreening_deriv_table(rad_j, rad_i, d0_ji, m0_ji, r);
        }

        let f_chain = -(self.de_dpsi[i] * di_ij_dr + self.de_dpsi[j] * di_ji_dr) / r;
        let dfx = f_chain * dx;
        let dfy = f_chain * dy;
        let dfz = f_chain * dz;
        fi[0] += dfx;
        fi[1] += dfy;
        fi[2] += dfz;
        forces[j][0] -= dfx;
        forces[j][1] -= dfy;
        forces[j][2] -= dfz;
    }

    /// Accumulate Pass 4 chain-rule forces for atom `i` over all later partners `j > i`.
    #[inline]
    fn row_forces(&self, i: usize, cell_list: Option<&CellList3D>, forces: &mut [[f64; 3]]) {
        let mut fi = [0.0; 3];
        match cell_list {
            Some(cl) => {
                cl.for_each_neighbor_atom(i, |j| {
                    if j > i {
                        self.pair_force(i, j, &mut fi, forces);
                    }
                });
            }
            None => {
                for j in (i + 1)..self.coords.len() {
                    self.pair_force(i, j, &mut fi, forces);
                }
            }
        }
        forces[i][0] += fi[0];
        forces[i][1] += fi[1];
        forces[i][2] += fi[2];
    }
}

/// Reusable Generalized Born evaluator holding precomputed per-atom parameters,
/// the `K × K` neck lookup table (`GbNeck2`), charges, and scratch buffers.
///
/// Safe to share across threads (`Send + Sync`): sequential callers reuse the
/// internal scratch buffers with zero per-frame allocations, while concurrent
/// callers fall back to a temporary scratch buffer without blocking each other.
#[derive(Debug)]
pub struct GbEvaluator {
    params: GbParams,
    prepared: PreparedGbAtoms,
    kernel: GbKernel,
    charges: Vec<f64>,
    scratch: Mutex<GbScratch>,
}

impl Clone for GbEvaluator {
    fn clone(&self) -> Self {
        Self {
            params: self.params.clone(),
            prepared: self.prepared.clone(),
            kernel: self.kernel.clone(),
            charges: self.charges.clone(),
            scratch: Mutex::new(GbScratch::default()),
        }
    }
}

impl GbEvaluator {
    /// Build a reusable GB evaluator for `topology` and `params`.
    pub fn new(topology: &Topology, params: GbParams) -> Self {
        let prepared = PreparedGbAtoms::new(topology, &params);
        let kernel = GbKernel::new(&params);
        let charges = topology.charges().to_vec();
        Self {
            params,
            prepared,
            kernel,
            charges,
            scratch: Mutex::new(GbScratch::default()),
        }
    }

    /// Number of atoms this evaluator was built for.
    pub fn n_atoms(&self) -> usize {
        self.charges.len()
    }

    /// Active [`GbParams`] configuration.
    pub fn params(&self) -> &GbParams {
        &self.params
    }

    fn with_scratch<R>(&self, f: impl FnOnce(&mut GbScratch) -> R) -> R {
        if let Ok(mut guard) = self.scratch.try_lock() {
            f(&mut guard)
        } else {
            let mut tmp = GbScratch::default();
            f(&mut tmp)
        }
    }

    /// Compute effective Born radii in Å for one coordinate frame.
    pub fn born_radii(&self, coords: &[[f64; 3]]) -> Vec<f64> {
        assert_eq!(coords.len(), self.n_atoms(), "coordinate count mismatch");
        self.with_scratch(|scratch| {
            compute_born_radii_with_scratch(&self.prepared, coords, &self.params, scratch, false)
        })
    }

    fn energy_with_scratch(&self, coords: &[[f64; 3]], scratch: &mut GbScratch) -> GbEnergy {
        let born_radii =
            compute_born_radii_with_scratch(&self.prepared, coords, &self.params, scratch, false);
        let total = compute_gb_energy_from_radii_inner(
            coords,
            &self.charges,
            &self.kernel,
            &born_radii,
            scratch,
        );
        GbEnergy { total, born_radii }
    }

    /// Compute GB polar solvation energy (kcal/mol) and effective Born radii (Å).
    pub fn energy(&self, coords: &[[f64; 3]]) -> GbEnergy {
        assert_eq!(coords.len(), self.n_atoms(), "coordinate count mismatch");
        self.with_scratch(|scratch| self.energy_with_scratch(coords, scratch))
    }

    /// Compute per-atom GB polar solvation energies (kcal/mol) given pre-computed Born radii.
    pub fn per_atom_energy_from_radii(&self, coords: &[[f64; 3]], born_radii: &[f64]) -> Vec<f64> {
        assert_eq!(coords.len(), self.n_atoms(), "coordinate count mismatch");
        assert_eq!(
            born_radii.len(),
            self.n_atoms(),
            "Born radii count mismatch"
        );
        compute_gb_per_atom_from_radii_inner(coords, &self.charges, &self.kernel, born_radii)
    }

    /// Evaluate GB energy across a flat trajectory (`n_frames * n_atoms` coordinates).
    pub fn energy_trajectory(&self, frames: &[[f64; 3]]) -> Vec<GbEnergy> {
        let n_atoms = self.n_atoms();
        if frames.is_empty() {
            return Vec::new();
        }
        assert!(
            n_atoms > 0 && frames.len().is_multiple_of(n_atoms),
            "trajectory length ({}) is not a multiple of atom count ({})",
            frames.len(),
            n_atoms
        );
        self.with_scratch(|scratch| {
            frames
                .chunks_exact(n_atoms)
                .map(|frame| self.energy_with_scratch(frame, scratch))
                .collect()
        })
    }

    /// Compute GB polar solvation energy (kcal/mol), effective Born radii (Å),
    /// and accumulate analytical forces `-dE_GB/dx` in kcal/(mol·Å) into `forces`.
    pub fn energy_forces(&self, coords: &[[f64; 3]], forces: &mut [[f64; 3]]) -> GbEnergy {
        let n = self.n_atoms();
        assert_eq!(coords.len(), n, "coordinate count mismatch");
        assert_eq!(forces.len(), n, "force array length mismatch");

        self.with_scratch(|scratch| {
            let born_radii = compute_born_radii_with_scratch(
                &self.prepared,
                coords,
                &self.params,
                scratch,
                true,
            );

            // 1. Self-energy and self-energy contribution to dE/dR_i.
            scratch.de_dr.resize(n, 0.0);
            let mut self_energy = 0.0;
            for i in 0..n {
                let qi = self.charges[i];
                let ri = born_radii[i];
                self_energy += self.kernel.self_energy(qi, ri);
                scratch.de_dr[i] = COULOMB_KCAL_ANGSTROM * self.kernel.d_half_energy_df(qi, qi, ri);
            }

            // Pass 2: Pairwise GB energy, direct pairwise forces, and pairwise dE/dR.
            let cross_energy = if n < GB_RAYON_THRESHOLD {
                let mut e_acc = 0.0;
                for i in 0..n {
                    e_acc += pass2_row_forces_scalar(
                        coords,
                        &self.charges,
                        &born_radii,
                        &self.kernel,
                        i,
                        &mut scratch.de_dr,
                        forces,
                    );
                }
                e_acc
            } else if n >= GB_SIMD_THRESHOLD {
                scratch.pack_soa(coords);
                let arch = Arch::new();
                let soa = SoaCoordsRef {
                    x: &scratch.x,
                    y: &scratch.y,
                    z: &scratch.z,
                };
                let no_salt = self.kernel.kappa <= 0.0;
                let n_threads = rayon::current_num_threads().clamp(1, n);
                let partials: Vec<_> = (0..n_threads)
                    .into_par_iter()
                    .map(|tid| {
                        let mut dedr = vec![0.0; n];
                        let mut fbuf = SoaForceBuf::new(n);
                        let mut e_acc = 0.0;
                        let mut i = tid;
                        while i < n {
                            e_acc += if no_salt {
                                pass2_row_forces_nosalt_simd(
                                    soa,
                                    &self.charges,
                                    &born_radii,
                                    &self.kernel,
                                    arch,
                                    i,
                                    &mut dedr,
                                    &mut fbuf,
                                )
                            } else {
                                pass2_row_forces_salt_simd(
                                    soa,
                                    &self.charges,
                                    &born_radii,
                                    &self.kernel,
                                    arch,
                                    i,
                                    &mut dedr,
                                    &mut fbuf,
                                )
                            };
                            i += n_threads;
                        }
                        (e_acc, dedr, fbuf)
                    })
                    .collect();
                let mut e_total = 0.0;
                for (pe, pdr, fbuf) in partials {
                    e_total += pe;
                    for i in 0..n {
                        scratch.de_dr[i] += pdr[i];
                    }
                    fbuf.add_into(forces);
                }
                e_total
            } else {
                let n_threads = rayon::current_num_threads().clamp(1, n);
                let partials: Vec<(f64, Vec<f64>, Vec<[f64; 3]>)> = (0..n_threads)
                    .into_par_iter()
                    .map(|tid| {
                        let mut dedr = vec![0.0; n];
                        let mut f_acc = vec![[0.0; 3]; n];
                        let mut e_acc = 0.0;
                        let mut i = tid;
                        while i < n {
                            e_acc += pass2_row_forces_scalar(
                                coords,
                                &self.charges,
                                &born_radii,
                                &self.kernel,
                                i,
                                &mut dedr,
                                &mut f_acc,
                            );
                            i += n_threads;
                        }
                        (e_acc, dedr, f_acc)
                    })
                    .collect();
                let mut e_total = 0.0;
                for (pe, pdr, pf) in partials {
                    e_total += pe;
                    for i in 0..n {
                        scratch.de_dr[i] += pdr[i];
                        forces[i][0] += pf[i][0];
                        forces[i][1] += pf[i][1];
                        forces[i][2] += pf[i][2];
                    }
                }
                e_total
            };

            // Pass 3: Convert dE/dR_i to dE/dPsi_i using cached dt from Pass 1.
            scratch.de_dpsi.resize(n, 0.0);
            for i in 0..n {
                if scratch.clamped[i] {
                    scratch.de_dpsi[i] = 0.0;
                    continue;
                }
                let ri = born_radii[i];
                if self.prepared.use_obc {
                    let rho_i = self.prepared.rho[i];
                    scratch.de_dpsi[i] = scratch.de_dr[i]
                        * ri
                        * ri
                        * (rho_i / self.prepared.radii[i])
                        * scratch.dt[i];
                } else {
                    scratch.de_dpsi[i] = scratch.de_dr[i] * ri * ri;
                }
            }

            // Pass 4: Born-radius chain-rule forces from dPsi_i/dr_ij and dPsi_j/dr_ij.
            let r_cut_born = self.prepared.born_cutoff(&self.params);
            let pass4 = Pass4Ctx {
                prepared: &self.prepared,
                coords,
                de_dpsi: &scratch.de_dpsi,
                r_cut_born_sq: r_cut_born * r_cut_born,
                rgbmax: self.params.rgbmax,
            };
            let cell_list = scratch.cell_list.active.then_some(&scratch.cell_list);

            if n < GB_RAYON_THRESHOLD {
                for i in 0..n {
                    pass4.row_forces(i, cell_list, forces);
                }
            } else {
                let n_threads = rayon::current_num_threads().clamp(1, n);
                let partials: Vec<Vec<[f64; 3]>> = (0..n_threads)
                    .into_par_iter()
                    .map(|tid| {
                        let mut f_acc = vec![[0.0; 3]; n];
                        let mut i = tid;
                        while i < n {
                            pass4.row_forces(i, cell_list, &mut f_acc);
                            i += n_threads;
                        }
                        f_acc
                    })
                    .collect();
                for pf in partials {
                    for i in 0..n {
                        forces[i][0] += pf[i][0];
                        forces[i][1] += pf[i][1];
                        forces[i][2] += pf[i][2];
                    }
                }
            }

            let total = COULOMB_KCAL_ANGSTROM * (self_energy + cross_energy);
            GbEnergy { total, born_radii }
        })
    }
}

/// Compute effective Born radii in Å for `igb=1, 2, 5, 8`.
///
/// Coordinates must be in Angstroms. Returns Born radii in Angstroms.
pub fn compute_born_radii(topology: &Topology, coords: &[[f64; 3]], params: &GbParams) -> Vec<f64> {
    GbEvaluator::new(topology, params.clone()).born_radii(coords)
}

/// Compute per-atom GB polar solvation energies (kcal/mol) given pre-computed Born radii.
///
/// Each atom `i` receives its full self-energy plus half of every pairwise GB
/// interaction `(i, j)`, matching AMBER's `idecomp=1/2` GB decomposition. The
/// sum of the returned vector equals [`compute_gb_energy`] identically.
pub fn compute_gb_per_atom_from_radii(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &GbParams,
    born_radii: &[f64],
) -> Vec<f64> {
    let kernel = GbKernel::new(params);
    compute_gb_per_atom_from_radii_inner(coords, topology.charges(), &kernel, born_radii)
}

/// Compute the Generalized Born polar solvation energy (kcal/mol) and effective Born radii (Å).
pub fn compute_gb_energy(topology: &Topology, coords: &[[f64; 3]], params: &GbParams) -> GbEnergy {
    GbEvaluator::new(topology, params.clone()).energy(coords)
}

/// Compute the Generalized Born polar solvation energy (kcal/mol), effective Born radii (Å),
/// and accumulate analytical forces `-dE_GB/dx` in kcal/(mol·Å) into `forces`.
///
/// Forces are **added** to `forces`, never overwritten (matching [`crate::MmModel::energy_forces`]).
pub fn compute_gb_energy_forces(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &GbParams,
    forces: &mut [[f64; 3]],
) -> GbEnergy {
    GbEvaluator::new(topology, params.clone()).energy_forces(coords, forces)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rst_core::topology::{Atom, LjTable, TopologyBuilder};

    fn single_ion_topology(radius: f64, atomic_number: i32) -> Topology {
        let mut b = TopologyBuilder::new("single ion");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(0.0, 0.0)]));
        b.add_residue("ION");
        b.add_atom(Atom {
            name: "NA".into(),
            amber_type: "Na+".into(),
            lj_type: 0,
            charge: 1.0,
            atomic_number,
            mass: 23.0,
            radius,
            screen: 0.8,
        });
        b.build().unwrap()
    }

    fn multi_element_system() -> (Topology, Vec<[f64; 3]>) {
        let mut b = TopologyBuilder::new("multi-element gb test");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(0.0, 0.0)]));
        b.add_residue("CYS");
        let specs = [
            ("N", "N", 7, -0.4157, 1.55, 0.79),
            ("H", "H", 1, 0.2719, 1.30, 0.85),
            ("CA", "CX", 6, 0.0213, 1.70, 0.72),
            ("O", "O", 8, -0.5679, 1.50, 0.85),
            ("SG", "SH", 16, 0.6904, 1.80, 0.96),
        ];
        for (name, atype, z, q, rad, scr) in specs {
            b.add_atom(Atom {
                name: name.into(),
                amber_type: atype.into(),
                lj_type: 0,
                charge: q,
                atomic_number: z,
                mass: 12.0,
                radius: rad,
                screen: scr,
            });
        }
        let coords = vec![
            [0.0, 0.0, 0.0],
            [0.98, 0.22, -0.15],
            [1.42, -0.35, 0.45],
            [2.15, 1.10, -0.60],
            [2.60, -1.25, 1.35],
        ];
        (b.build().unwrap(), coords)
    }

    #[test]
    fn single_ion_energy_matches_born_formula_for_all_models() {
        let top = single_ion_topology(1.5, 11);
        let coords = [[0.0, 0.0, 0.0]];

        for model in [
            GbModel::Hct,
            GbModel::ObcI,
            GbModel::ObcII,
            GbModel::GbNeck2,
        ] {
            let mut params = GbParams::for_model(model);
            params.salt_concentration = 0.0;
            let gb = compute_gb_energy(&top, &coords, &params);
            let rho = 1.5 - params.offset;
            assert!(
                (gb.born_radii[0] - rho).abs() < 1e-12,
                "{model:?}: R = {}, expected {rho}",
                gb.born_radii[0]
            );
            let expected = -0.5 * (1.0 - 1.0 / 78.3) * rst_core::units::COULOMB_KCAL_ANGSTROM / rho;
            assert!(
                (gb.total - expected).abs() < 1e-10,
                "{model:?}: E = {}, expected {expected}",
                gb.total
            );
        }
    }

    #[test]
    fn gbneck2_uses_model_offset_and_produces_finite_effective_radii() {
        let (top, coords) = multi_element_system();
        let params = GbParams::for_model(GbModel::GbNeck2);
        assert!((params.offset - GBNECK2_DEFAULT_OFFSET).abs() < 1e-12);

        let gb = compute_gb_energy(&top, &coords, &params);
        assert!(gb.total.is_finite() && gb.total < 0.0);
        for (i, &r) in gb.born_radii.iter().enumerate() {
            let rho = top.radii()[i] - params.offset;
            assert!(
                r.is_finite() && r >= rho && r <= params.rgbmax,
                "atom {i}: R = {r}, rho = {rho}"
            );
        }

        // Per-atom energies sum to total for GbNeck2 with and without salt.
        for salt in [0.0, 0.15] {
            let mut p = GbParams::for_model(GbModel::GbNeck2);
            p.salt_concentration = salt;
            let gb = compute_gb_energy(&top, &coords, &p);
            let per_atom = compute_gb_per_atom_from_radii(&top, &coords, &p, &gb.born_radii);
            let sum: f64 = per_atom.iter().sum();
            assert!((sum - gb.total).abs() < 1e-10);
        }
    }

    #[test]
    fn analytical_gb_forces_match_finite_differences_all_models_zero_and_nonzero_salt() {
        let (top, coords) = multi_element_system();

        for model in [
            GbModel::Hct,
            GbModel::ObcI,
            GbModel::ObcII,
            GbModel::GbNeck2,
        ] {
            for salt in [0.0, 0.15] {
                let mut params = GbParams::for_model(model);
                params.salt_concentration = salt;

                let e_only = compute_gb_energy(&top, &coords, &params);
                let mut forces = vec![[0.0; 3]; coords.len()];
                let e_with_f = compute_gb_energy_forces(&top, &coords, &params, &mut forces);

                assert!(
                    (e_only.total - e_with_f.total).abs() < 1e-12,
                    "{model:?} salt={salt}: energy mismatch {} vs {}",
                    e_only.total,
                    e_with_f.total
                );
                assert_eq!(e_only.born_radii, e_with_f.born_radii);

                crate::test_support::assert_forces_match_gradient(
                    &top,
                    &coords,
                    |t, c| compute_gb_energy(t, c, &params).total,
                    &forces,
                    1e-6,
                );

                // Forces accumulate rather than overwrite.
                let mut seeded = vec![[1.5, -2.5, 3.5]; coords.len()];
                compute_gb_energy_forces(&top, &coords, &params, &mut seeded);
                for (s, f) in seeded.iter().zip(&forces) {
                    assert!((s[0] - (f[0] + 1.5)).abs() < 1e-12);
                    assert!((s[1] - (f[1] - 2.5)).abs() < 1e-12);
                    assert!((s[2] - (f[2] + 3.5)).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn analytical_gb_forces_nucleic_gbneck2_and_inner_sphere_overlap() {
        let mut b = TopologyBuilder::new("nucleic gbneck2 test");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(0.0, 0.0)]));
        b.add_residue("DA");
        let specs = [
            ("P", "P", 15, 1.1659, 1.85, 0.86),
            ("OP1", "OP", 8, -0.7761, 1.50, 0.85),
            ("C5'", "CI", 6, -0.0069, 1.70, 0.72),
            ("N9", "N*", 7, -0.0251, 1.55, 0.79),
            ("H8", "H5", 1, -0.3578, 1.20, 0.85),
        ];
        for (name, atype, z, q, rad, scr) in specs {
            b.add_atom(Atom {
                name: name.into(),
                amber_type: atype.into(),
                lj_type: 0,
                charge: q,
                atomic_number: z,
                mass: 12.0,
                radius: rad,
                screen: scr,
            });
        }
        let top = b.build().unwrap();
        // Place H8 close to P so rho_H < s_P - r triggers the inner-sphere shell branch.
        let coords = vec![
            [0.0, 0.0, 0.0],
            [1.48, 0.25, -0.10],
            [2.40, -0.70, 0.65],
            [3.80, 0.40, -0.50],
            [0.75, -0.30, 0.20],
        ];
        let mut params = GbParams::for_model(GbModel::GbNeck2);
        params.salt_concentration = 0.15;

        let mut forces = vec![[0.0; 3]; coords.len()];
        compute_gb_energy_forces(&top, &coords, &params, &mut forces);
        crate::test_support::assert_forces_match_gradient(
            &top,
            &coords,
            |t, c| compute_gb_energy(t, c, &params).total,
            &forces,
            1e-6,
        );
    }

    fn synthetic_gb_system(n: usize) -> (Topology, Vec<[f64; 3]>) {
        let mut b = TopologyBuilder::new("synthetic gb");
        b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(0.0, 0.0)]));
        b.add_residue("ALA");
        let specs = [
            ("N", "N", 7, -0.4157, 1.55, 0.79),
            ("H", "H", 1, 0.2719, 1.30, 0.85),
            ("CA", "CX", 6, 0.0213, 1.70, 0.72),
            ("O", "O", 8, -0.5679, 1.50, 0.85),
            ("SG", "SH", 16, 0.6904, 1.80, 0.96),
        ];
        let side = (n as f64).cbrt().ceil() as usize;
        let mut coords = Vec::with_capacity(n);
        for idx in 0..n {
            let (name, atype, z, q, rad, scr) = specs[idx % specs.len()];
            let ix = idx % side;
            let iy = (idx / side) % side;
            let iz = idx / (side * side);
            coords.push([
                ix as f64 * 4.5 + ((idx % 7) as f64) * 0.21,
                iy as f64 * 4.5 + ((idx % 5) as f64) * 0.17,
                iz as f64 * 4.5 + ((idx % 11) as f64) * 0.13,
            ]);
            b.add_atom(Atom {
                name: format!("{name}{idx}"),
                amber_type: atype.into(),
                lj_type: 0,
                charge: q,
                atomic_number: z,
                mass: 12.0,
                radius: rad,
                screen: scr,
            });
        }
        (b.build().unwrap(), coords)
    }

    /// Independent naive O(N²) scalar reference for GB Born radii and energy.
    fn naive_gb_energy(top: &Topology, coords: &[[f64; 3]], params: &GbParams) -> GbEnergy {
        let n = top.n_atoms();
        let radii = top.radii();
        let rho: Vec<f64> = radii.iter().map(|&r| r - params.offset).collect();
        let res_of = top.atom_residue_indices();
        let res_labels = top.residue_labels();
        let z = top.atomic_numbers();
        let screen = top.screen();
        let scaled_rho: Vec<f64> = (0..n)
            .map(|i| match params.model {
                GbModel::GbNeck2 => {
                    gbneck2_screen(z[i], is_nucleic_residue(&res_labels[res_of[i]])) * rho[i]
                }
                _ => screen[i] * rho[i],
            })
            .collect();
        let neck_interp: Vec<NeckAxisInterp> = if params.model == GbModel::GbNeck2 {
            radii
                .iter()
                .map(|&r| NeckAxisInterp::from_radius(r))
                .collect()
        } else {
            Vec::new()
        };
        let cutoff_sq = params.cutoff * params.cutoff;
        let mut born_radii = vec![0.0; n];
        for i in 0..n {
            let mut psi = 0.0;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let dx = coords[i][0] - coords[j][0];
                let dy = coords[i][1] - coords[j][1];
                let dz = coords[i][2] - coords[j][2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > cutoff_sq || r2 == 0.0 {
                    continue;
                }
                let r = r2.sqrt();
                psi += hct_descreening(rho[i], scaled_rho[j], r, params.rgbmax);
                if params.model == GbModel::GbNeck2 {
                    psi += neck_descreening(radii[i], radii[j], neck_interp[i], neck_interp[j], r);
                }
            }
            let inv_r = match params.model {
                GbModel::Hct => 1.0 / rho[i] - psi,
                GbModel::ObcI => {
                    let c = ObcCoeffs {
                        alpha: 0.8,
                        beta: 0.0,
                        gamma: 2.909125,
                    };
                    1.0 / rho[i] - c.tanh_and_deriv(psi * rho[i]).0 / radii[i]
                }
                GbModel::ObcII => {
                    let c = ObcCoeffs {
                        alpha: 1.0,
                        beta: 0.8,
                        gamma: 4.85,
                    };
                    1.0 / rho[i] - c.tanh_and_deriv(psi * rho[i]).0 / radii[i]
                }
                GbModel::GbNeck2 => {
                    let c = gbneck2_obc_params(z[i], is_nucleic_residue(&res_labels[res_of[i]]));
                    1.0 / rho[i] - c.tanh_and_deriv(psi * rho[i]).0 / radii[i]
                }
            };
            born_radii[i] = if inv_r > 0.0 {
                (1.0 / inv_r).min(params.rgbmax)
            } else {
                params.rgbmax
            };
        }
        let q = top.charges();
        let kernel = GbKernel::new(params);
        let mut total = 0.0;
        for i in 0..n {
            total += kernel.self_energy(q[i], born_radii[i]);
            for j in (i + 1)..n {
                total += 2.0
                    * kernel.half_pair_energy(
                        q[i],
                        q[j],
                        born_radii[i],
                        born_radii[j],
                        coords[i],
                        coords[j],
                    );
            }
        }
        GbEnergy {
            total: COULOMB_KCAL_ANGSTROM * total,
            born_radii,
        }
    }

    #[test]
    fn gb_evaluator_matches_free_functions_across_repeated_frames() {
        let (top, coords0) = multi_element_system();
        let coords1: Vec<[f64; 3]> = coords0
            .iter()
            .map(|c| [c[0] + 0.12, c[1] - 0.08, c[2] + 0.19])
            .collect();
        let mut flat = Vec::new();
        flat.extend_from_slice(&coords0);
        flat.extend_from_slice(&coords1);

        for model in [
            GbModel::Hct,
            GbModel::ObcI,
            GbModel::ObcII,
            GbModel::GbNeck2,
        ] {
            for salt in [0.0, 0.15] {
                let mut params = GbParams::for_model(model);
                params.salt_concentration = salt;
                let eval = GbEvaluator::new(&top, params.clone());
                assert_eq!(eval.n_atoms(), top.n_atoms());

                for coords in [&coords0, &coords1] {
                    let free_r = compute_born_radii(&top, coords, &params);
                    let eval_r = eval.born_radii(coords);
                    assert_eq!(free_r, eval_r);

                    let free_e = compute_gb_energy(&top, coords, &params);
                    let eval_e = eval.energy(coords);
                    assert!(
                        (free_e.total - eval_e.total).abs() <= 1e-12 * free_e.total.abs().max(1.0)
                    );
                    assert_eq!(free_e.born_radii, eval_e.born_radii);

                    let mut free_f = vec![[0.0; 3]; coords.len()];
                    let mut eval_f = vec![[0.0; 3]; coords.len()];
                    let free_ef = compute_gb_energy_forces(&top, coords, &params, &mut free_f);
                    let eval_ef = eval.energy_forces(coords, &mut eval_f);
                    assert!(
                        (free_ef.total - eval_ef.total).abs()
                            <= 1e-12 * free_ef.total.abs().max(1.0)
                    );
                    for i in 0..coords.len() {
                        for d in 0..3 {
                            assert!(
                                (free_f[i][d] - eval_f[i][d]).abs()
                                    <= 1e-11 * free_f[i][d].abs().max(1.0)
                            );
                        }
                    }

                    let free_pa =
                        compute_gb_per_atom_from_radii(&top, coords, &params, &free_e.born_radii);
                    let eval_pa = eval.per_atom_energy_from_radii(coords, &eval_e.born_radii);
                    for (a, b) in free_pa.iter().zip(&eval_pa) {
                        assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0));
                    }
                }

                let traj = eval.energy_trajectory(&flat);
                assert_eq!(traj.len(), 2);
                assert!((traj[0].total - eval.energy(&coords0).total).abs() <= 1e-12);
                assert!((traj[1].total - eval.energy(&coords1).total).abs() <= 1e-12);
                assert!(eval.energy_trajectory(&[]).is_empty());
            }
        }
    }

    #[test]
    fn gb_matches_naive_reference_across_cell_list_and_simd_thresholds() {
        // N=172 and N=512 exercise Rayon (>= 128) without cell list.
        // N=1050 exercises the exact 3D cell list (>= 1000) and Rayon.
        // N=2050 additionally exercises the pulp SoA SIMD Pass 2 path (>= 2000).
        for &(n, models) in &[
            (172, &[GbModel::ObcI, GbModel::GbNeck2][..]),
            (512, &[GbModel::Hct, GbModel::ObcII][..]),
            (
                1050,
                &[
                    GbModel::Hct,
                    GbModel::ObcI,
                    GbModel::ObcII,
                    GbModel::GbNeck2,
                ][..],
            ),
            (2050, &[GbModel::ObcI, GbModel::GbNeck2][..]),
        ] {
            let (top, coords) = synthetic_gb_system(n);
            for &model in models {
                for salt in [0.0, 0.15] {
                    let mut params = GbParams::for_model(model);
                    params.salt_concentration = salt;

                    let naive = naive_gb_energy(&top, &coords, &params);
                    let eval = GbEvaluator::new(&top, params.clone());
                    let got = eval.energy(&coords);

                    assert!(
                        (got.total - naive.total).abs() <= 1e-11 * naive.total.abs().max(1.0),
                        "n={n} {model:?} salt={salt}: total {} vs naive {}",
                        got.total,
                        naive.total
                    );
                    for i in 0..n {
                        assert!(
                            (got.born_radii[i] - naive.born_radii[i]).abs()
                                <= 1e-11 * naive.born_radii[i].abs().max(1.0),
                            "n={n} {model:?} salt={salt} atom {i}: R {} vs naive {}",
                            got.born_radii[i],
                            naive.born_radii[i]
                        );
                    }

                    // Per-atom energy sum must equal total energy.
                    let per_atom = eval.per_atom_energy_from_radii(&coords, &got.born_radii);
                    let pa_sum: f64 = per_atom.iter().sum();
                    assert!(
                        (pa_sum - got.total).abs() <= 1e-11 * got.total.abs().max(1.0),
                        "n={n} {model:?} salt={salt}: per_atom sum {pa_sum} vs total {}",
                        got.total
                    );

                    // Energy+forces must match energy and pass spot-checked central FD.
                    let mut forces = vec![[0.0; 3]; n];
                    let got_ef = eval.energy_forces(&coords, &mut forces);
                    assert!(
                        (got_ef.total - got.total).abs() <= 1e-11 * got.total.abs().max(1.0),
                        "n={n} {model:?} salt={salt}: energy_forces {} vs energy {}",
                        got_ef.total,
                        got.total
                    );

                    // Spot-check analytical forces vs central FD on 3 atoms.
                    // Use h=1e-5 so catastrophic cancellation in |E| ~ 1e4..1e5 stays < 1e-6.
                    let h = 1e-5;
                    for &atom in &[0, n / 2, n - 1] {
                        for dim in 0..3 {
                            let mut plus = coords.clone();
                            let mut minus = coords.clone();
                            plus[atom][dim] += h;
                            minus[atom][dim] -= h;
                            let numeric =
                                -(eval.energy(&plus).total - eval.energy(&minus).total) / (2.0 * h);
                            let analytic = forces[atom][dim];
                            assert!(
                                (numeric - analytic).abs() <= 1e-5 * numeric.abs().max(1.0),
                                "n={n} {model:?} salt={salt} atom {atom} dim {dim}: analytic {analytic} vs numeric {numeric}"
                            );
                        }
                    }
                }
            }
        }
    }
}
