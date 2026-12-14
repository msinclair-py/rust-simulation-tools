//! Generalized Born (GB) polar solvation energy and analytical forces.
//!
//! Supports AMBER `igb=1` (HCT), `igb=2` (OBC-I), `igb=5` (OBC-II), and
//! `igb=8` (GB-Neck2, Nguyen, Roe & Simmerling 2013).
//!
//! Units: Å, kcal/mol, kcal/(mol·Å), elementary charges `e`.
//! Forces are `-dE_GB/dx` and are always **added** to the caller's array.

use rayon::prelude::*;
use rst_core::topology::Topology;
use rst_core::units::COULOMB_KCAL_ANGSTROM;

use crate::gb_neck_tables::{NECK_MAX_POS, NECK_MAX_VAL};

/// AMBER Debye-Hückel scaling factor (Srinivasan et al.).
pub(crate) const KSCALE: f64 = 0.73;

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

/// GB-Neck2 (`igb=8`) element-specific `(alpha, beta, gamma)` parameters (`mdread2.F90`).
fn gbneck2_obc_params(atomic_number: i32, nucleic: bool) -> (f64, f64, f64) {
    if nucleic {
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
    }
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

/// Per-atom precomputed GB parameters for a topology and `GbParams`.
struct PreparedGbAtoms {
    /// Intrinsic radii `a_i` (Å).
    radii: Vec<f64>,
    /// Offset radii `ρ_i = a_i - offset` (Å).
    rho: Vec<f64>,
    /// Scaled offset radii `s_j = screen_j * ρ_j` (Å).
    scaled_rho: Vec<f64>,
    /// Per-atom `(alpha, beta, gamma)` OBC parameters.
    obc: Vec<(f64, f64, f64)>,
    /// Precomputed neck table axis interpolation (populated only for `GbNeck2`).
    neck_interp: Vec<NeckAxisInterp>,
}

impl PreparedGbAtoms {
    fn new(topology: &Topology, params: &GbParams) -> Self {
        let n = topology.n_atoms();
        let radii = topology.radii().to_vec();
        let rho: Vec<f64> = radii.iter().map(|&r| r - params.offset).collect();

        match params.model {
            GbModel::GbNeck2 => {
                let res_of = topology.atom_residue_indices();
                let res_labels = topology.residue_labels();
                let atomic_nums = topology.atomic_numbers();
                let mut scaled_rho = Vec::with_capacity(n);
                let mut obc = Vec::with_capacity(n);
                let mut neck_interp = Vec::with_capacity(n);
                for i in 0..n {
                    let nucleic = is_nucleic_residue(&res_labels[res_of[i]]);
                    let z = atomic_nums[i];
                    scaled_rho.push(gbneck2_screen(z, nucleic) * rho[i]);
                    obc.push(gbneck2_obc_params(z, nucleic));
                    neck_interp.push(NeckAxisInterp::from_radius(radii[i]));
                }
                Self {
                    radii,
                    rho,
                    scaled_rho,
                    obc,
                    neck_interp,
                }
            }
            GbModel::Hct | GbModel::ObcI | GbModel::ObcII => {
                let (alpha, beta, gamma) = match params.model {
                    GbModel::Hct => (1.0, 0.0, 0.0),
                    GbModel::ObcI => (0.8, 0.0, 2.909125),
                    GbModel::ObcII => (1.0, 0.8, 4.85),
                    GbModel::GbNeck2 => unreachable!(),
                };
                let screen = topology.screen();
                let scaled_rho = (0..n).map(|i| screen[i] * rho[i]).collect();
                let obc = vec![(alpha, beta, gamma); n];
                Self {
                    radii,
                    rho,
                    scaled_rho,
                    obc,
                    neck_interp: Vec::new(),
                }
            }
        }
    }
}

/// Compute pairwise HCT descreening contribution `I_HCT(i, j)` of partner `j` on atom `i`.
#[inline]
fn hct_descreening(rho_i: f64, sj: f64, r: f64, rgbmax: f64) -> f64 {
    if r >= rgbmax + sj.max(0.0) || rho_i >= r + sj {
        return 0.0;
    }

    let u = (r + sj).min(rgbmax);
    let l = rho_i.max((r - sj).abs());
    if sj >= 0.0 && l >= u {
        return 0.0;
    }
    if l <= 0.0 || u <= 0.0 {
        return 0.0;
    }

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
    if r >= rgbmax + sj.max(0.0) || rho_i >= r + sj {
        return 0.0;
    }

    let u = (r + sj).min(rgbmax);
    let l = rho_i.max((r - sj).abs());
    if sj >= 0.0 && l >= u {
        return 0.0;
    }
    if l <= 0.0 || u <= 0.0 {
        return 0.0;
    }

    let l_inv = 1.0 / l;
    let u_inv = 1.0 / u;
    let inv_r2 = 1.0 / (r * r);

    0.125 * (u_inv * u_inv - l_inv * l_inv) * (1.0 + sj * sj * inv_r2)
        - 0.25 * (l / u).ln() * inv_r2
}

/// Radial derivative `d(S_neck * I_neck(i, j)) / dr` for `GbModel::GbNeck2`.
#[inline]
fn neck_descreening_deriv(
    rad_i: f64,
    rad_j: f64,
    interp_i: NeckAxisInterp,
    interp_j: NeckAxisInterp,
    r: f64,
) -> f64 {
    if r >= rad_i + rad_j + GBNECK2_NECK_CUT {
        return 0.0;
    }
    let (d0, m0) = lookup_neck(interp_i, interp_j);
    let diff = r - d0;
    let diff2 = diff * diff;
    let diff5 = diff2 * diff2 * diff;
    let diff6 = diff5 * diff;
    let denom = 1.0 + diff2 + 0.3 * diff6;
    -GBNECK2_NECK_SCALE * m0 * (2.0 * diff + 1.8 * diff5) / (denom * denom)
}

/// Compute effective Born radii, descreening sums `psi`, and `clamped` flags.
fn compute_born_radii_internal(
    prepared: &PreparedGbAtoms,
    coords: &[[f64; 3]],
    params: &GbParams,
) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let n = prepared.rho.len();
    let cutoff_sq = params.cutoff * params.cutoff;
    let is_neck2 = matches!(params.model, GbModel::GbNeck2);

    let psi: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            let rho_i = prepared.rho[i];
            let rad_i = prepared.radii[i];
            let pos_i = coords[i];
            let mut psi_i = 0.0;

            for j in 0..n {
                if i == j {
                    continue;
                }

                let dx = pos_i[0] - coords[j][0];
                let dy = pos_i[1] - coords[j][1];
                let dz = pos_i[2] - coords[j][2];
                let r2 = dx * dx + dy * dy + dz * dz;

                if r2 > cutoff_sq || r2 == 0.0 {
                    continue;
                }

                let r = r2.sqrt();
                let sj = prepared.scaled_rho[j];

                psi_i += hct_descreening(rho_i, sj, r, params.rgbmax);

                if is_neck2 && r < rad_i + prepared.radii[j] + GBNECK2_NECK_CUT {
                    let (d0, m0) = lookup_neck(prepared.neck_interp[i], prepared.neck_interp[j]);
                    let diff = r - d0;
                    let diff2 = diff * diff;
                    let diff6 = diff2 * diff2 * diff2;
                    let ineck = m0 / (1.0 + diff2 + 0.3 * diff6);
                    psi_i += GBNECK2_NECK_SCALE * ineck;
                }
            }

            psi_i
        })
        .collect();

    let mut born_radii = vec![0.0f64; n];
    let mut clamped = vec![false; n];
    for i in 0..n {
        let rho_i = prepared.rho[i];

        let inv_r = if matches!(params.model, GbModel::Hct) {
            1.0 / rho_i - psi[i]
        } else {
            let (alpha, beta, gamma) = prepared.obc[i];
            let psi_rho = psi[i] * rho_i;
            let psi2 = psi_rho * psi_rho;
            let psi3 = psi2 * psi_rho;
            let tanh_val = (alpha * psi_rho - beta * psi2 + gamma * psi3).tanh();
            1.0 / rho_i - tanh_val / prepared.radii[i]
        };

        if inv_r > 0.0 {
            let r_eff = 1.0 / inv_r;
            if r_eff >= params.rgbmax {
                born_radii[i] = params.rgbmax;
                clamped[i] = true;
            } else {
                born_radii[i] = r_eff;
            }
        } else {
            born_radii[i] = params.rgbmax;
            clamped[i] = true;
        }
    }

    (born_radii, psi, clamped)
}

/// Compute effective Born radii in Å for `igb=1, 2, 5, 8`.
///
/// Coordinates must be in Angstroms. Returns Born radii in Angstroms.
pub fn compute_born_radii(topology: &Topology, coords: &[[f64; 3]], params: &GbParams) -> Vec<f64> {
    let prepared = PreparedGbAtoms::new(topology, params);
    let (born_radii, _, _) = compute_born_radii_internal(&prepared, coords, params);
    born_radii
}

/// Precomputed constants and pairwise kernel for GB polar solvation energy.
struct GbKernel {
    kappa: f64,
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
            -0.5 * qi * qj * (self.inv_ein - (-KSCALE * self.kappa * f_gb).exp() * self.inv_eout)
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
            let kf = KSCALE * self.kappa * f_gb;
            0.5 * qi * qj * inv_f2 * (self.inv_ein - (-kf).exp() * (1.0 + kf) * self.inv_eout)
        }
    }

    /// Self-energy term for an atom, before multiplying by `COULOMB_KCAL_ANGSTROM`.
    #[inline]
    fn self_energy(&self, qi: f64, ri: f64) -> f64 {
        self.half_energy(qi, qi, ri)
    }

    /// Half of the pairwise GB energy between atoms `i` and `j`, returning `0.0` when
    /// their squared distance exceeds `cutoff²`. Before multiplying by `COULOMB_KCAL_ANGSTROM`.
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

/// Compute GB energy given pre-computed Born radii.
fn compute_gb_energy_from_radii(
    topology: &Topology,
    coords: &[[f64; 3]],
    params: &GbParams,
    born_radii: &[f64],
) -> f64 {
    let n = topology.n_atoms();
    let q = topology.charges();
    let kernel = GbKernel::new(params);

    let mut energy: f64 = (0..n)
        .map(|i| kernel.self_energy(q[i], born_radii[i]))
        .sum();

    let cross_energy: f64 = (0..n)
        .into_par_iter()
        .map(|i| {
            let qi = q[i];
            let ri = born_radii[i];
            let pos_i = coords[i];
            let mut sum = 0.0;
            for j in (i + 1)..n {
                sum += 2.0 * kernel.half_pair_energy(qi, q[j], ri, born_radii[j], pos_i, coords[j]);
            }
            sum
        })
        .sum();
    energy += cross_energy;
    COULOMB_KCAL_ANGSTROM * energy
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
    let n = topology.n_atoms();
    let q = topology.charges();
    let kernel = GbKernel::new(params);

    (0..n)
        .into_par_iter()
        .map(|i| {
            let qi = q[i];
            let ri = born_radii[i];
            let pos_i = coords[i];
            let mut sum = kernel.self_energy(qi, ri);

            for j in 0..n {
                if i == j {
                    continue;
                }
                sum += kernel.half_pair_energy(qi, q[j], ri, born_radii[j], pos_i, coords[j]);
            }

            COULOMB_KCAL_ANGSTROM * sum
        })
        .collect()
}

/// Compute the Generalized Born polar solvation energy (kcal/mol) and effective Born radii (Å).
pub fn compute_gb_energy(topology: &Topology, coords: &[[f64; 3]], params: &GbParams) -> GbEnergy {
    let born_radii = compute_born_radii(topology, coords, params);
    let total = compute_gb_energy_from_radii(topology, coords, params, &born_radii);
    GbEnergy { total, born_radii }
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
    let n = topology.n_atoms();
    assert_eq!(coords.len(), n, "coordinate count mismatch");
    assert_eq!(forces.len(), n, "force array length mismatch");

    let prepared = PreparedGbAtoms::new(topology, params);
    let (born_radii, psi, clamped) = compute_born_radii_internal(&prepared, coords, params);

    let q = topology.charges();
    let kernel = GbKernel::new(params);
    let cutoff_sq = params.cutoff * params.cutoff;

    // 1. Self-energy and self-energy contribution to dE/dR_i.
    let mut self_energy = 0.0;
    let mut de_dr = vec![0.0f64; n];
    for i in 0..n {
        let qi = q[i];
        let ri = born_radii[i];
        self_energy += kernel.self_energy(qi, ri);
        de_dr[i] = COULOMB_KCAL_ANGSTROM * kernel.d_half_energy_df(qi, qi, ri);
    }

    // 2. Pairwise GB energy, direct pairwise forces, and pairwise dE/dR contributions.
    let (cross_energy, pair_de_dr, direct_forces) = (0..n)
        .into_par_iter()
        .fold(
            || (0.0f64, vec![0.0f64; n], vec![[0.0f64; 3]; n]),
            |(mut e_acc, mut dedr_acc, mut f_acc), i| {
                let qi = q[i];
                let ri = born_radii[i];
                let pos_i = coords[i];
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
                    let ri_rj = ri * rj;
                    let d_ij = r2 / (4.0 * ri_rj);
                    let exp_d = (-d_ij).exp();
                    let f_gb = (r2 + ri_rj * exp_d).sqrt();

                    e_acc += 2.0 * kernel.half_energy(qi, qj, f_gb);

                    let d_half_df = COULOMB_KCAL_ANGSTROM * kernel.d_half_energy_df(qi, qj, f_gb);
                    let inv_fgb = 1.0 / f_gb;

                    // Direct force: F_i += -2 * d_half_df * (1 - 0.25 * exp_d) / f_gb * (r_i - r_j)
                    let f_dir = -2.0 * d_half_df * (1.0 - 0.25 * exp_d) * inv_fgb;
                    f_acc[i][0] += f_dir * dx;
                    f_acc[i][1] += f_dir * dy;
                    f_acc[i][2] += f_dir * dz;
                    f_acc[j][0] -= f_dir * dx;
                    f_acc[j][1] -= f_dir * dy;
                    f_acc[j][2] -= f_dir * dz;

                    // Born radius chain-rule factor: dE/dR_i += d_half_df * R_j * exp_d * (1 + d_ij) / f_gb
                    let r_common = d_half_df * exp_d * (1.0 + d_ij) * inv_fgb;
                    dedr_acc[i] += r_common * rj;
                    dedr_acc[j] += r_common * ri;
                }
                (e_acc, dedr_acc, f_acc)
            },
        )
        .reduce(
            || (0.0f64, vec![0.0f64; n], vec![[0.0f64; 3]; n]),
            |(e1, mut dr1, mut f1), (e2, dr2, f2)| {
                for k in 0..n {
                    dr1[k] += dr2[k];
                    f1[k][0] += f2[k][0];
                    f1[k][1] += f2[k][1];
                    f1[k][2] += f2[k][2];
                }
                (e1 + e2, dr1, f1)
            },
        );

    for i in 0..n {
        de_dr[i] += pair_de_dr[i];
        forces[i][0] += direct_forces[i][0];
        forces[i][1] += direct_forces[i][1];
        forces[i][2] += direct_forces[i][2];
    }

    // 3. Convert dE/dR_i to dE/dPsi_i.
    let is_hct = matches!(params.model, GbModel::Hct);
    let mut de_dpsi = vec![0.0f64; n];
    for i in 0..n {
        if clamped[i] {
            continue;
        }
        let ri = born_radii[i];
        if is_hct {
            de_dpsi[i] = de_dr[i] * ri * ri;
        } else {
            let rho_i = prepared.rho[i];
            let (alpha, beta, gamma) = prepared.obc[i];
            let psi_rho = psi[i] * rho_i;
            let psi2 = psi_rho * psi_rho;
            let psi3 = psi2 * psi_rho;
            let t = (alpha * psi_rho - beta * psi2 + gamma * psi3).tanh();
            let dt_dpsi = (1.0 - t * t) * (alpha - 2.0 * beta * psi_rho + 3.0 * gamma * psi2);
            de_dpsi[i] = de_dr[i] * ri * ri * (rho_i / prepared.radii[i]) * dt_dpsi;
        }
    }

    // 4. Born-radius chain-rule forces from dPsi_i/dr_ij and dPsi_j/dr_ij.
    let is_neck2 = matches!(params.model, GbModel::GbNeck2);
    let chain_forces = (0..n)
        .into_par_iter()
        .fold(
            || vec![[0.0f64; 3]; n],
            |mut f_acc, i| {
                let pos_i = coords[i];
                let rho_i = prepared.rho[i];
                let si = prepared.scaled_rho[i];
                let rad_i = prepared.radii[i];
                let dedpsi_i = de_dpsi[i];

                for j in (i + 1)..n {
                    let dx = pos_i[0] - coords[j][0];
                    let dy = pos_i[1] - coords[j][1];
                    let dz = pos_i[2] - coords[j][2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 > cutoff_sq || r2 == 0.0 {
                        continue;
                    }
                    let r = r2.sqrt();
                    let rho_j = prepared.rho[j];
                    let sj = prepared.scaled_rho[j];
                    let dedpsi_j = de_dpsi[j];

                    let mut di_ij_dr = hct_descreening_deriv(rho_i, sj, r, params.rgbmax);
                    let mut di_ji_dr = hct_descreening_deriv(rho_j, si, r, params.rgbmax);

                    if is_neck2 {
                        let rad_j = prepared.radii[j];
                        di_ij_dr += neck_descreening_deriv(
                            rad_i,
                            rad_j,
                            prepared.neck_interp[i],
                            prepared.neck_interp[j],
                            r,
                        );
                        di_ji_dr += neck_descreening_deriv(
                            rad_j,
                            rad_i,
                            prepared.neck_interp[j],
                            prepared.neck_interp[i],
                            r,
                        );
                    }

                    let f_chain = -(dedpsi_i * di_ij_dr + dedpsi_j * di_ji_dr) / r;
                    f_acc[i][0] += f_chain * dx;
                    f_acc[i][1] += f_chain * dy;
                    f_acc[i][2] += f_chain * dz;
                    f_acc[j][0] -= f_chain * dx;
                    f_acc[j][1] -= f_chain * dy;
                    f_acc[j][2] -= f_chain * dz;
                }
                f_acc
            },
        )
        .reduce(
            || vec![[0.0f64; 3]; n],
            |mut f1, f2| {
                for k in 0..n {
                    f1[k][0] += f2[k][0];
                    f1[k][1] += f2[k][1];
                    f1[k][2] += f2[k][2];
                }
                f1
            },
        );

    for i in 0..n {
        forces[i][0] += chain_forces[i][0];
        forces[i][1] += chain_forces[i][1];
        forces[i][2] += chain_forces[i][2];
    }

    let total = COULOMB_KCAL_ANGSTROM * (self_energy + cross_energy);
    GbEnergy { total, born_radii }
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
}
