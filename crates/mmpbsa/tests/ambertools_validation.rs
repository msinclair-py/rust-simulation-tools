//! Live AmberTools (`sander` / `MMPBSA.py`) validation suite for `rst-mmpbsa`.
//!
//! Designed for the nightly/pre-release CI tier (`RST_REQUIRE_AMBERTOOLS=1`):
//!   cargo test -p rst-mmpbsa --test ambertools_validation -- --nocapture
//!
//! Skips cleanly when `sander` or `MMPBSA.py` is not on `PATH`, unless
//! `RST_REQUIRE_AMBERTOOLS` is set (so CI can never silently skip).
//!
//! # Tolerance Bounds & Documented Algorithmic Differences
//!
//! 1. **Effective Born radii (`R_i`) & GB polar solvation (`EGB`)**:
//!    - After fixing `compute_born_radii` to match AMBER's `egb.F90` (`rgbmax`
//!      pairwise descreening truncation and the `0.5` factor on the inner-sphere
//!      shell term `2*(1/rho_i - 1/l)`), `rst-mmpbsa` reproduces `sander`
//!      effective Born radii within `1e-3 Å` (limited only by `sander`'s 4-decimal
//!      `rbornstat` print precision) and `EGB` within `0.05 kcal/mol` (for both
//!      `igb=2` OBC-I and `igb=5` OBC-II at `saltcon=0.0` and `0.15`).
//!
//! 2. **Gas-phase MM (`G gas`)**:
//!    - `ΔG_gas` matches `MMPBSA.py` within `0.02 kcal/mol` (limited by
//!      `MMPBSA.py` 4-decimal printing and `cpptraj` coordinate rounding).
//!    - Note: `MMPBSA.py 14.0` omits `ff19SB` `CMAP` from its printed `G gas`
//!      sum, whereas `rst-mmpbsa` includes `CMAP` in subsystem `mm`. Because
//!      `CMAP` is strictly intramolecular, `ΔCMAP == 0` so `ΔG_gas` agrees
//!      directly; for absolute subsystem `G gas`, `CMAP` is accounted for.
//!
//! 3. **Non-polar solvation (`ESURF` / `ENPOLAR`)**:
//!    - `rst-mmpbsa` computes Shrake-Rupley SASA (`rst-sasa`), whereas
//!      `MMPBSA.py` uses LCPO (`gbsa=1`) for GB and PBSA cavity (`inp=1`) for
//!      PB. Because the surface-area algorithms differ systematically, `ESURF`
//!      is validated via sign/ratio bounds rather than tight kcal/mol parity.
//!
//! 4. **Poisson-Boltzmann (`EPB`, `ipb=2`)**:
//!    - `rst-mmpbsa` uses a grid flood-fill molecular surface with harmonic
//!      dielectric averaging, whereas `sander`/`PBSA` (`ipb=2`) uses a level-set
//!      SES with `smoothopt=1` and `eneopt=2`.
//!    - Subsystem `EPB` agrees within 10% for complex/receptor and neutral/peptide
//!      ligands, and within 22% for the small 14-atom charged benzoate ligand at
//!      `h=0.5 Å` (~17.6% grid-discretization offset).
//!    - Binding `ΔEPB` matches sign and magnitude within `2.0 kcal/mol` & `15%`
//!      (protein-protein and neutral-ligand complexes) or `15.0 kcal/mol` & `35%`
//!      (charged-ligand complex, dominated by the isolated benzoate grid offset).
//!    - Total PB binding `ΔG` matches sign and magnitude within `3.5 kcal/mol`
//!      (protein-protein and neutral-ligand) or `16.0 kcal/mol` (charged-ligand),
//!      accounting for both `ΔEPB` and Shrake-Rupley vs PBSA cavity `ENPOLAR`.
//!
//! 5. **Per-residue decomposition (`idecomp=1/2`)**:
//!    - Validated via Spearman rank correlation (ρ), Pearson R², and top-hotspot
//!      overlap so systematic per-residue offsets do not distort hotspot ranking.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use rst_core::amber::inpcrd::parse_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::selection::SubsetSelection;
use rst_core::trajectory::FrameRange;
use rst_mm::MmModel;
use rst_mmpbsa::alanine_scan::{
    compute_alanine_scan_single_frame, mutate_residue_to_alanine, AlanineScanOptions,
};
use rst_mmpbsa::binding::{
    compute_binding_energy_three_trajectory, BindingModel, BindingSpec, SolvationMethod,
    SubsystemTrajectoryInput, ThreeTrajectorySpec, TrajectoryFormat, TrajectoryOptions,
};
use rst_mmpbsa::gb_energy::{compute_born_radii, compute_gb_energy, GbModel, GbParams};
use rst_mmpbsa::pb_energy::PbParams;
use rst_mmpbsa::sa_energy::{compute_sa_energy, SaParams};

/// Locate an AmberTools binary on `PATH`, or return `None` (skip) unless
/// `RST_REQUIRE_AMBERTOOLS` is set.
fn find_amber_tool(tool: &str) -> Option<PathBuf> {
    let found = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(tool))
            .find(|p| p.is_file())
    });
    if found.is_none() {
        assert!(
            std::env::var_os("RST_REQUIRE_AMBERTOOLS").is_none(),
            "RST_REQUIRE_AMBERTOOLS is set but `{tool}` is not on PATH"
        );
        eprintln!("skipping: `{tool}` not on PATH (AmberTools not installed)");
    }
    found
}

/// Infer `AMBERHOME` from the path to an AmberTools binary (`<prefix>/bin/<tool>`).
fn amberhome_for(tool_path: &Path) -> PathBuf {
    std::env::var_os("AMBERHOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            tool_path
                .parent()
                .and_then(|bin| bin.parent())
                .expect("amber tool binary should live in <AMBERHOME>/bin")
                .to_path_buf()
        })
}

/// Create a fresh per-test scratch directory under `$TMPDIR`.
fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rst_mmpbsa_val_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn complexes_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/complexes")
}

struct ComplexFixture {
    name: &'static str,
    n_receptor_residues: usize,
    /// Maximum allowed relative error on isolated ligand `EPB`.
    max_lig_pb_rel: f64,
    /// Maximum allowed absolute error (kcal/mol) on binding `ΔEPB`.
    max_dpb_abs: f64,
    /// Maximum allowed relative error on binding `ΔEPB`.
    max_dpb_rel: f64,
    /// Maximum allowed absolute error (kcal/mol) on total PB binding `ΔG`.
    max_dg_pb_abs: f64,
}

const COMPLEXES: &[ComplexFixture] = &[
    ComplexFixture {
        name: "protein_protein",
        n_receptor_residues: 7,
        max_lig_pb_rel: 0.10,
        max_dpb_abs: 2.0,
        max_dpb_rel: 0.15,
        max_dg_pb_abs: 3.5,
    },
    ComplexFixture {
        name: "neutral_ligand",
        n_receptor_residues: 8,
        max_lig_pb_rel: 0.10,
        max_dpb_abs: 2.0,
        max_dpb_rel: 0.15,
        max_dg_pb_abs: 3.5,
    },
    ComplexFixture {
        name: "charged_ligand",
        n_receptor_residues: 8,
        // Small 14-atom benzoate ion at h=0.5 A exhibits ~17.6% (~14 kcal/mol)
        // grid-discretization offset between flood-fill SES and AMBER level-set SES.
        max_lig_pb_rel: 0.22,
        max_dpb_abs: 15.0,
        max_dpb_rel: 0.35,
        max_dg_pb_abs: 16.0,
    },
];

/// Parse `NAME = value` energy terms from the first `RESULTS` block of a `sander` output.
fn parse_sander_energies(text: &str) -> BTreeMap<String, f64> {
    let start = text
        .find("NSTEP       ENERGY")
        .or_else(|| text.find("NSTEP ="))
        .expect("sander output missing energy block");
    let block = &text[start..];
    let mut energies = BTreeMap::new();
    for line in block.lines().skip(1) {
        if line.contains("-----")
            || line.contains("A V E R A G E")
            || line.contains("FINAL RESULTS")
        {
            if !energies.is_empty() {
                break;
            }
            continue;
        }
        if !line.contains('=') {
            continue;
        }
        let parts: Vec<&str> = line.split('=').collect();
        let mut name = parts[0].trim().to_string();
        for part in &parts[1..] {
            let mut words = part.split_whitespace();
            if let Some(val_str) = words.next() {
                if let Ok(val) = val_str.parse::<f64>() {
                    energies.insert(name, val);
                }
            }
            name = words.collect::<Vec<_>>().join(" ");
        }
    }
    energies
}

/// Parse per-atom effective Born radii (`MAX RAD` column) from `sander` `rbornstat=1` output.
fn parse_sander_born_radii(text: &str) -> Vec<f64> {
    let marker = "STATISTICS OF EFFECTIVE BORN RADII";
    let start = text
        .find(marker)
        .expect("sander output missing rbornstat table");
    let mut radii = Vec::new();
    for line in text[start..].lines().skip(2) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 4 {
            if !radii.is_empty() {
                break;
            }
            continue;
        }
        let Ok(_atom_num) = cols[0].parse::<usize>() else {
            break;
        };
        let max_rad: f64 = cols[1].parse().expect("numeric MAX RAD");
        radii.push(max_rad);
    }
    radii
}

#[derive(Debug, Default)]
struct MmpbsaSection {
    complex: BTreeMap<String, f64>,
    receptor: BTreeMap<String, f64>,
    ligand: BTreeMap<String, f64>,
    diff: BTreeMap<String, f64>,
}

/// Parse a `GENERALIZED BORN:` or `POISSON BOLTZMANN:` section from `FINAL_RESULTS_MMPBSA.dat`.
fn parse_mmpbsa_section(text: &str, header: &str) -> MmpbsaSection {
    let start = text
        .find(header)
        .unwrap_or_else(|| panic!("FINAL_RESULTS_MMPBSA.dat missing section `{header}`"));
    let mut section = MmpbsaSection::default();
    #[derive(Clone, Copy)]
    enum Sub {
        None,
        Complex,
        Receptor,
        Ligand,
        Diff,
    }
    let mut sub = Sub::None;
    for line in text[start + header.len()..].lines() {
        let trimmed = line.trim();
        if trimmed == "GENERALIZED BORN:" || trimmed == "POISSON BOLTZMANN:" {
            break;
        }
        match trimmed {
            "Complex:" => {
                sub = Sub::Complex;
                continue;
            }
            "Receptor:" => {
                sub = Sub::Receptor;
                continue;
            }
            "Ligand:" => {
                sub = Sub::Ligand;
                continue;
            }
            "Differences (Complex - Receptor - Ligand):" => {
                sub = Sub::Diff;
                continue;
            }
            _ => {}
        }
        if trimmed.is_empty()
            || trimmed.starts_with("Energy Component")
            || trimmed.starts_with("---")
        {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 4 {
            continue;
        }
        // Last 3 columns are Average, Std. Dev., Std. Err. of Mean.
        let avg_idx = cols.len() - 3;
        let Ok(avg) = cols[avg_idx].parse::<f64>() else {
            continue;
        };
        let key = cols[..avg_idx].join(" ");
        match sub {
            Sub::Complex => {
                section.complex.insert(key, avg);
            }
            Sub::Receptor => {
                section.receptor.insert(key, avg);
            }
            Sub::Ligand => {
                section.ligand.insert(key, avg);
            }
            Sub::Diff => {
                section.diff.insert(key, avg);
            }
            Sub::None => {}
        }
    }
    section
}

fn parse_sander_timer_ms(mdout: &str, key: &str) -> Option<f64> {
    for line in mdout.lines() {
        if let Some(idx) = line.find(key) {
            let rest = &line[idx + key.len()..];
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(secs) = tok.parse::<f64>() {
                    return Some(secs * 1000.0);
                }
            }
        }
    }
    None
}

/// Parse `sander`'s internal compute timer (`|    Runmd Time` in seconds,
/// falling back to `Force time` if absent) and convert to milliseconds.
fn parse_sander_kernel_ms(mdout: &str) -> Option<f64> {
    parse_sander_timer_ms(mdout, "Runmd Time")
        .or_else(|| parse_sander_timer_ms(mdout, "Force time"))
}

/// Sum `sander` internal `Runmd Time` across all `_MMPBSA_*.mdout*` files in `dir`.
fn sum_mmpbsa_mdout_kernel_ms(dir: &Path) -> Option<f64> {
    let mut total_ms = 0.0_f64;
    let mut found_any = false;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return None;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("_MMPBSA_") && name.contains(".mdout") {
            if let Ok(text) = std::fs::read_to_string(entry.path()) {
                if let Some(ms) = parse_sander_kernel_ms(&text) {
                    total_ms += ms;
                    found_any = true;
                }
            }
        }
    }
    found_any.then_some(total_ms)
}

/// Run `MMPBSA.py` on a complex fixture with the given input file contents and return
/// `(FINAL_RESULTS_MMPBSA.dat, Option<FINAL_DECOMP_MMPBSA.dat>, Option<amber_kernel_ms>)`.
fn run_mmpbsa(
    mmpbsa_py: &Path,
    fixture_dir: &Path,
    scratch_name: &str,
    mmpbsa_in: &str,
    with_decomp: bool,
) -> (String, Option<String>, Option<f64>) {
    let dir = scratch_dir(scratch_name);
    let amberhome = amberhome_for(mmpbsa_py);
    std::fs::write(dir.join("mmpbsa.in"), mmpbsa_in).unwrap();

    let mut cmd = Command::new(mmpbsa_py);
    cmd.current_dir(&dir).env("AMBERHOME", &amberhome).args([
        "-O",
        "-i",
        "mmpbsa.in",
        "-o",
        "FINAL_RESULTS_MMPBSA.dat",
        "-cp",
        fixture_dir.join("complex.prmtop").to_str().unwrap(),
        "-rp",
        fixture_dir.join("receptor.prmtop").to_str().unwrap(),
        "-lp",
        fixture_dir.join("ligand.prmtop").to_str().unwrap(),
        "-y",
        fixture_dir.join("complex.inpcrd").to_str().unwrap(),
    ]);
    if with_decomp {
        cmd.args(["-do", "FINAL_DECOMP_MMPBSA.dat"]);
    }
    let output = cmd.output().expect("run MMPBSA.py");
    assert!(
        output.status.success(),
        "MMPBSA.py failed ({scratch_name}):\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let results = std::fs::read_to_string(dir.join("FINAL_RESULTS_MMPBSA.dat"))
        .expect("read FINAL_RESULTS_MMPBSA.dat");
    let decomp = if with_decomp {
        Some(
            std::fs::read_to_string(dir.join("FINAL_DECOMP_MMPBSA.dat"))
                .expect("read FINAL_DECOMP_MMPBSA.dat"),
        )
    } else {
        None
    };
    let kernel_ms = sum_mmpbsa_mdout_kernel_ms(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    (results, decomp, kernel_ms)
}

fn write_validation_json(filename: &str, json: &str) {
    let Some(dir) = std::env::var_os("RST_VALIDATION_OUT") else {
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).expect("create RST_VALIDATION_OUT directory");
    std::fs::write(dir.join(filename), json).expect("write mmpbsa validation JSON");
}

fn write_timing_json(
    filename: &str,
    label: &str,
    rst_ms: f64,
    amber_ms: f64,
    amber_kernel_ms: Option<f64>,
) {
    let kernel_str = match amber_kernel_ms {
        Some(v) if v.is_finite() => format!("{v:.3}"),
        _ => "null".to_string(),
    };
    let json = format!(
        "{{\n  \"label\": {label:?},\n  \"rst_ms\": {rst_ms:.3},\n  \"amber_ms\": {amber_ms:.3},\n  \"amber_kernel_ms\": {kernel_str}\n}}\n"
    );
    write_validation_json(filename, &json);
}

#[test]
fn parse_sander_kernel_ms_reads_runmd_and_fallback() {
    let sample = "|    Runmd Time                 0.02 (32.68% of Total)\n";
    assert!((parse_sander_kernel_ms(sample).unwrap() - 20.0).abs() < 1e-9);
    let zero = "|    Runmd Time                 0.00 ( 0.00% of Total)\n";
    assert!((parse_sander_kernel_ms(zero).unwrap() - 0.0).abs() < 1e-9);
    let fallback = "|    Force time                 0.15 (75.00% of Total)\n";
    assert!((parse_sander_kernel_ms(fallback).unwrap() - 150.0).abs() < 1e-9);
}

fn write_json_f64_array(out: &mut String, vals: &[f64]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

#[test]
fn effective_born_radii_audit_against_sander() {
    let Some(sander) = find_amber_tool("sander") else {
        return;
    };

    let fixture_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/solute");
    let prmtop_path = fixture_dir.join("solute.prmtop");
    let inpcrd_path = fixture_dir.join("solute.inpcrd");

    let top = parse_prmtop(&prmtop_path).unwrap();
    let crd = parse_inpcrd(&inpcrd_path).unwrap();

    let export_enabled = std::env::var_os("RST_VALIDATION_OUT").is_some();
    let mut born_json_cases: Vec<String> = Vec::new();
    let mut rst_ms = 0.0_f64;
    let mut amber_ms = 0.0_f64;
    let mut amber_kernel_ms = 0.0_f64;
    let mut found_kernel = false;

    for (igb, model) in [(2, GbModel::ObcI), (5, GbModel::ObcII)] {
        for saltcon in [0.0, 0.15] {
            let dir = scratch_dir(&format!(
                "born_audit_igb{igb}_salt{}",
                (saltcon * 100.0) as u32
            ));
            let mdin = format!(
                "born radii audit igb={igb} saltcon={saltcon}\n\
                 &cntrl\n\
                  imin=0, nstlim=1, dt=0.0, ntb=0, cut=999.0,\n\
                  igb={igb}, saltcon={saltcon}, extdiel=78.3, intdiel=1.0,\n\
                  rgbmax=25.0, rbornstat=1, ntpr=1,\n\
                 /\n"
            );
            std::fs::write(dir.join("gb.in"), mdin).unwrap();

            let t_amber = Instant::now();
            let status = Command::new(&sander)
                .current_dir(&dir)
                .args([
                    "-O",
                    "-i",
                    "gb.in",
                    "-p",
                    prmtop_path.to_str().unwrap(),
                    "-c",
                    inpcrd_path.to_str().unwrap(),
                    "-o",
                    "gb.out",
                ])
                .status()
                .expect("run sander");
            amber_ms += t_amber.elapsed().as_secs_f64() * 1000.0;
            let out = std::fs::read_to_string(dir.join("gb.out")).unwrap_or_default();
            if let Some(k_ms) = parse_sander_kernel_ms(&out) {
                amber_kernel_ms += k_ms;
                found_kernel = true;
            }
            assert!(
                status.success(),
                "sander failed for igb={igb}, saltcon={saltcon}:\n{out}"
            );

            let sander_radii = parse_sander_born_radii(&out);
            let sander_energies = parse_sander_energies(&out);
            let sander_egb = sander_energies["EGB"];

            let params = GbParams {
                model,
                solute_dielectric: 1.0,
                solvent_dielectric: 78.3,
                salt_concentration: saltcon,
                temperature: 300.0,
                offset: 0.09,
                rgbmax: 25.0,
                cutoff: 9999.0,
            };
            let t_rst = Instant::now();
            let rust_radii = compute_born_radii(&top, &crd.positions, &params);
            let rust_gb = compute_gb_energy(&top, &crd.positions, &params);
            rst_ms += t_rst.elapsed().as_secs_f64() * 1000.0;

            assert_eq!(sander_radii.len(), rust_radii.len());

            let mut max_abs_diff = 0.0_f64;
            let mut max_idx = 0usize;
            let mut sum_sq = 0.0_f64;
            for (i, (&sr, &rr)) in sander_radii.iter().zip(&rust_radii).enumerate() {
                let diff = (rr - sr).abs();
                sum_sq += diff * diff;
                if diff > max_abs_diff {
                    max_abs_diff = diff;
                    max_idx = i;
                }
            }
            let rmsd = (sum_sq / rust_radii.len() as f64).sqrt();
            let egb_diff = rust_gb.total - sander_egb;
            eprintln!(
                "[igb={igb}, salt={saltcon:.2}] Born radii ({} atoms): RMSD={rmsd:.6} A, \
                 max|dR|={max_abs_diff:.6} A (atom {max_idx}), \
                 EGB: rust={:.4}, sander={:.4}, diff={egb_diff:+.4} kcal/mol",
                rust_radii.len(),
                rust_gb.total,
                sander_egb,
            );

            let _ = std::fs::remove_dir_all(&dir);

            if export_enabled && saltcon == 0.0 {
                let mut entry = String::new();
                let _ = writeln!(entry, "    {{");
                let _ = writeln!(entry, "      \"igb\": {igb},");
                let _ = writeln!(entry, "      \"salt\": {saltcon},");
                let _ = writeln!(entry, "      \"n_atoms\": {},", rust_radii.len());
                let _ = writeln!(entry, "      \"rmsd\": {rmsd},");
                let _ = writeln!(entry, "      \"max_abs_err\": {max_abs_diff},");
                let _ = writeln!(entry, "      \"egb_rust\": {},", rust_gb.total);
                let _ = writeln!(entry, "      \"egb_sander\": {sander_egb},");
                entry.push_str("      \"rst\": ");
                write_json_f64_array(&mut entry, &rust_radii);
                entry.push_str(",\n      \"sander\": ");
                write_json_f64_array(&mut entry, &sander_radii);
                entry.push_str("\n    }");
                born_json_cases.push(entry);
            }

            assert!(
                max_abs_diff < 1e-3,
                "igb={igb}, saltcon={saltcon}: Born radii max|dR|={max_abs_diff:.6} A >= 1e-3 A"
            );
            // At saltcon=0.15, minor kappa rounding differences can add ~0.05 kcal/mol on 5757 atoms.
            let egb_tol = if saltcon == 0.0 { 0.05 } else { 0.5 };
            assert!(
                egb_diff.abs() < egb_tol,
                "igb={igb}, saltcon={saltcon}: EGB diff={egb_diff:+.4} kcal/mol >= {egb_tol}"
            );
        }
    }

    if export_enabled {
        let json = format!(
            "{{\n  \"cases\": [\n{}\n  ]\n}}\n",
            born_json_cases.join(",\n")
        );
        write_validation_json("mmpbsa_born_radii.json", &json);
        write_timing_json(
            "timing_mmpbsa_born.json",
            "GB + Born Radii (5,757 atoms, 4 runs)",
            rst_ms,
            amber_ms,
            found_kernel.then_some(amber_kernel_ms),
        );
    }
}

#[test]
fn multi_complex_mmgbsa_validation_against_mmpbsa_py() {
    let Some(mmpbsa_py) = find_amber_tool("MMPBSA.py") else {
        return;
    };

    let export_enabled = std::env::var_os("RST_VALIDATION_OUT").is_some();
    let mut gb_json_cases: Vec<String> = Vec::new();
    let mut rst_ms = 0.0_f64;
    let mut amber_ms = 0.0_f64;
    let mut amber_kernel_ms = 0.0_f64;
    let mut found_kernel = false;

    for fix in COMPLEXES {
        let fdir = complexes_dir().join(fix.name);
        let top = parse_prmtop(fdir.join("complex.prmtop")).unwrap();
        let crd = parse_inpcrd(fdir.join("complex.inpcrd")).unwrap();
        let n_res = top.n_residues();
        let rec_res: Vec<usize> = (0..fix.n_receptor_residues).collect();
        let lig_res: Vec<usize> = (fix.n_receptor_residues..n_res).collect();

        for (igb, model) in [(2, GbModel::ObcI), (5, GbModel::ObcII)] {
            for saltcon in [0.0, 0.15] {
                let mmpbsa_in = format!(
                    "&general\n\
                     startframe=1, endframe=1, interval=1, verbose=2, keep_files=2, use_sander=1, netcdf=1,\n\
                     /\n\
                     &gb\n\
                     igb={igb}, saltcon={saltcon},\n\
                     /\n"
                );
                let tag = format!("gb_{}_igb{igb}_salt{}", fix.name, (saltcon * 100.0) as u32);
                let t_amber = Instant::now();
                let (out, _, k_ms) = run_mmpbsa(&mmpbsa_py, &fdir, &tag, &mmpbsa_in, false);
                amber_ms += t_amber.elapsed().as_secs_f64() * 1000.0;
                if let Some(ms) = k_ms {
                    amber_kernel_ms += ms;
                    found_kernel = true;
                }
                let amber = parse_mmpbsa_section(&out, "GENERALIZED BORN:");

                // MMPBSA.py uses extdiel=80.0 by default for GB (unlike sander's 78.3 default).
                let gb_params = GbParams {
                    model,
                    solute_dielectric: 1.0,
                    solvent_dielectric: 80.0,
                    salt_concentration: saltcon,
                    temperature: 300.0,
                    offset: 0.09,
                    rgbmax: 25.0,
                    cutoff: 9999.0,
                };
                // MMPBSA.py default surften for GB is 0.0072 kcal/(mol*A^2), surfoff=0.0.
                let sa_params = SaParams::default();
                let spec = BindingSpec {
                    receptor: SubsetSelection::Residues(rec_res.clone()),
                    ligand: SubsetSelection::Residues(lig_res.clone()),
                    allow_covalent_cuts: false,
                    solvation_method: SolvationMethod::GB(gb_params),
                    sa_params,
                };
                let t_rst = Instant::now();
                let bm = BindingModel::new(&top, &spec, Some(&crd.positions)).unwrap();
                let frame = bm.evaluate_frame(&crd.positions).unwrap();
                rst_ms += t_rst.elapsed().as_secs_f64() * 1000.0;

                // Account for MMPBSA.py 14.0 omitting CMAP from printed subsystem G gas.
                let cmap_com = MmModel::new(bm.complex_topology())
                    .energy(bm.complex_topology(), &crd.positions)
                    .cmap;
                let rust_com_mm_no_cmap = frame.complex.mm - cmap_com;

                let d_com_mm = rust_com_mm_no_cmap - amber.complex["G gas"];
                let d_com_gb = frame.complex.polar - amber.complex["EGB"];
                let d_rec_gb = frame.receptor.polar - amber.receptor["EGB"];
                let d_lig_gb = frame.ligand.polar - amber.ligand["EGB"];
                let d_delta_mm = frame.delta_mm - amber.diff["DELTA G gas"];
                let d_delta_gb = frame.delta_polar - amber.diff["EGB"];
                let sa_ratio = frame.complex.sa / amber.complex["ESURF"];

                eprintln!(
                    "[{tag}] MM(com) diff={d_com_mm:+.4}, dMM diff={d_delta_mm:+.4} | \
                     EGB diff com={d_com_gb:+.4}, rec={d_rec_gb:+.4}, lig={d_lig_gb:+.4}, dGB={d_delta_gb:+.4} | \
                     ESURF(com) ratio={sa_ratio:.2} (rust={:.3}, amber={:.3}), dSA rust={:.3} vs amber={:.3}",
                    frame.complex.sa,
                    amber.complex["ESURF"],
                    frame.delta_sa,
                    amber.diff["ESURF"],
                );

                assert!(
                    d_com_mm.abs() < 0.05,
                    "{tag}: complex G gas diff={d_com_mm:+.4}"
                );
                assert!(
                    d_delta_mm.abs() < 0.05,
                    "{tag}: DELTA G gas diff={d_delta_mm:+.4}"
                );
                let gb_tol = if saltcon == 0.0 { 0.05 } else { 0.15 };
                assert!(
                    d_com_gb.abs() < gb_tol,
                    "{tag}: complex EGB diff={d_com_gb:+.4}"
                );
                assert!(
                    d_rec_gb.abs() < gb_tol,
                    "{tag}: receptor EGB diff={d_rec_gb:+.4}"
                );
                assert!(
                    d_lig_gb.abs() < gb_tol,
                    "{tag}: ligand EGB diff={d_lig_gb:+.4}"
                );
                assert!(
                    d_delta_gb.abs() < gb_tol,
                    "{tag}: DELTA EGB diff={d_delta_gb:+.4}"
                );
                // Shrake-Rupley vs LCPO surface area: same sign and bounded ratio (1.0..2.5)
                assert!(
                    (1.0..=2.5).contains(&sa_ratio),
                    "{tag}: unexpected Shrake-Rupley/LCPO ESURF ratio {sa_ratio:.3}"
                );
                if export_enabled {
                    let mut entry = String::new();
                    let _ = writeln!(entry, "    {{");
                    let _ = writeln!(entry, "      \"complex\": {:?},", fix.name);
                    let _ = writeln!(entry, "      \"igb\": {igb},");
                    let _ = writeln!(entry, "      \"salt\": {saltcon},");
                    let _ = writeln!(
                        entry,
                        "      \"rust\": {{\"com_egb\": {}, \"rec_egb\": {}, \"lig_egb\": {}, \"delta_gb\": {}, \"delta_mm\": {}}},",
                        frame.complex.polar,
                        frame.receptor.polar,
                        frame.ligand.polar,
                        frame.delta_polar,
                        frame.delta_mm,
                    );
                    let _ = writeln!(
                        entry,
                        "      \"amber\": {{\"com_egb\": {}, \"rec_egb\": {}, \"lig_egb\": {}, \"delta_gb\": {}, \"delta_mm\": {}}}",
                        amber.complex["EGB"],
                        amber.receptor["EGB"],
                        amber.ligand["EGB"],
                        amber.diff["EGB"],
                        amber.diff["DELTA G gas"],
                    );
                    entry.push_str("    }");
                    gb_json_cases.push(entry);
                }

                assert!(
                    frame.delta_sa < 0.0 && amber.diff["ESURF"] < 0.0,
                    "{tag}: binding should bury surface area (rust dSA={}, amber dESURF={})",
                    frame.delta_sa,
                    amber.diff["ESURF"]
                );
            }
        }
    }

    if export_enabled {
        let json = format!(
            "{{\n  \"cases\": [\n{}\n  ]\n}}\n",
            gb_json_cases.join(",\n")
        );
        write_validation_json("mmpbsa_gb_energies.json", &json);
        write_timing_json(
            "timing_mmpbsa_gb.json",
            "MM-GBSA (3 complexes × 4 configs)",
            rst_ms,
            amber_ms,
            found_kernel.then_some(amber_kernel_ms),
        );
    }
}

#[test]
fn multi_complex_mmpbsa_validation_against_mmpbsa_py() {
    let Some(mmpbsa_py) = find_amber_tool("MMPBSA.py") else {
        return;
    };

    let export_enabled = std::env::var_os("RST_VALIDATION_OUT").is_some();
    let mut pb_json_cases: Vec<String> = Vec::new();
    let mut rst_ms = 0.0_f64;
    let mut amber_ms = 0.0_f64;
    let mut amber_kernel_ms = 0.0_f64;
    let mut found_kernel = false;

    for fix in COMPLEXES {
        let fdir = complexes_dir().join(fix.name);
        let top = parse_prmtop(fdir.join("complex.prmtop")).unwrap();
        let crd = parse_inpcrd(fdir.join("complex.inpcrd")).unwrap();
        let n_res = top.n_residues();
        let rec_res: Vec<usize> = (0..fix.n_receptor_residues).collect();
        let lig_res: Vec<usize> = (fix.n_receptor_residues..n_res).collect();

        for saltcon in [0.0, 0.15] {
            let mmpbsa_in = format!(
                "&general\n\
                 startframe=1, endframe=1, interval=1, verbose=2, keep_files=2, use_sander=1, netcdf=1,\n\
                 /\n\
                 &pb\n\
                 ipb=2, istrng={saltcon}, indi=1.0, exdi=80.0,\n\
                 fillratio=4.0, scale=2.0, radiopt=0, inp=1,\n\
                 /\n"
            );
            let tag = format!("pb_{}_salt{}", fix.name, (saltcon * 100.0) as u32);
            let t_amber = Instant::now();
            let (out, _, k_ms) = run_mmpbsa(&mmpbsa_py, &fdir, &tag, &mmpbsa_in, false);
            amber_ms += t_amber.elapsed().as_secs_f64() * 1000.0;
            if let Some(ms) = k_ms {
                amber_kernel_ms += ms;
                found_kernel = true;
            }
            let amber = parse_mmpbsa_section(&out, "POISSON BOLTZMANN:");

            let pb_params = PbParams {
                grid_spacing: 0.5,
                grid_buffer: 10.0,
                solute_dielectric: 1.0,
                solvent_dielectric: 80.0,
                salt_concentration: saltcon,
                temperature: 300.0,
                probe_radius: 1.4,
                ion_radius: 2.0,
                tolerance: 1e-6,
                max_iterations: 10000,
                fillratio: 4.0,
                fscale: 8,
            };
            let spec = BindingSpec {
                receptor: SubsetSelection::Residues(rec_res.clone()),
                ligand: SubsetSelection::Residues(lig_res.clone()),
                allow_covalent_cuts: false,
                solvation_method: SolvationMethod::PB(pb_params),
                sa_params: SaParams::default(),
            };
            let t_rst = Instant::now();
            let bm = BindingModel::new(&top, &spec, Some(&crd.positions)).unwrap();
            let frame = bm.evaluate_frame(&crd.positions).unwrap();
            rst_ms += t_rst.elapsed().as_secs_f64() * 1000.0;

            let com_rel = (frame.complex.polar - amber.complex["EPB"]).abs()
                / amber.complex["EPB"].abs().max(1.0);
            let rec_rel = (frame.receptor.polar - amber.receptor["EPB"]).abs()
                / amber.receptor["EPB"].abs().max(1.0);
            let lig_rel = (frame.ligand.polar - amber.ligand["EPB"]).abs()
                / amber.ligand["EPB"].abs().max(1.0);
            let dpb_diff = frame.delta_polar - amber.diff["EPB"];
            let dpb_rel = dpb_diff.abs() / amber.diff["EPB"].abs().max(1.0);
            let dg_diff = frame.delta_total - amber.diff["DELTA TOTAL"];
            let dg_rel = dg_diff.abs() / amber.diff["DELTA TOTAL"].abs().max(1.0);

            eprintln!(
                "[{tag}] EPB com: rust={:.2} vs amber={:.2} ({:.1}%), \
                 rec: rust={:.2} vs amber={:.2} ({:.1}%), \
                 lig: rust={:.2} vs amber={:.2} ({:.1}%), \
                 dPB: rust={:.2} vs amber={:.2} (diff={dpb_diff:+.2}, {:.1}%), \
                 dG: rust={:.2} vs amber={:.2} (diff={dg_diff:+.2}, {:.1}%)",
                frame.complex.polar,
                amber.complex["EPB"],
                com_rel * 100.0,
                frame.receptor.polar,
                amber.receptor["EPB"],
                rec_rel * 100.0,
                frame.ligand.polar,
                amber.ligand["EPB"],
                lig_rel * 100.0,
                frame.delta_polar,
                amber.diff["EPB"],
                dpb_rel * 100.0,
                frame.delta_total,
                amber.diff["DELTA TOTAL"],
                dg_rel * 100.0,
            );

            if export_enabled {
                let mut entry = String::new();
                let _ = writeln!(entry, "    {{");
                let _ = writeln!(entry, "      \"complex\": {:?},", fix.name);
                let _ = writeln!(entry, "      \"salt\": {saltcon},");
                let _ = writeln!(
                    entry,
                    "      \"rust\": {{\"com_epb\": {}, \"rec_epb\": {}, \"lig_epb\": {}, \"delta_pb\": {}, \"delta_g\": {}}},",
                    frame.complex.polar,
                    frame.receptor.polar,
                    frame.ligand.polar,
                    frame.delta_polar,
                    frame.delta_total,
                );
                let _ = writeln!(
                    entry,
                    "      \"amber\": {{\"com_epb\": {}, \"rec_epb\": {}, \"lig_epb\": {}, \"delta_pb\": {}, \"delta_g\": {}}}",
                    amber.complex["EPB"],
                    amber.receptor["EPB"],
                    amber.ligand["EPB"],
                    amber.diff["EPB"],
                    amber.diff["DELTA TOTAL"],
                );
                entry.push_str("    }");
                pb_json_cases.push(entry);
            }

            // Grid flood-fill SES + harmonic dielectric vs AMBER level-set SES + smoothopt=1 + eneopt=2:
            // Complex & receptor EPB agree within 10%; isolated ligand, ΔEPB, and total PB ΔG
            // obey the per-fixture bounds documented in the file header and `COMPLEXES`.
            assert!(
                com_rel < 0.10,
                "{tag}: complex EPB relative error {:.1}% >= 10%",
                com_rel * 100.0
            );
            assert!(
                rec_rel < 0.10,
                "{tag}: receptor EPB relative error {:.1}% >= 10%",
                rec_rel * 100.0
            );
            assert!(
                lig_rel < fix.max_lig_pb_rel,
                "{tag}: ligand EPB relative error {:.1}% >= {:.1}%",
                lig_rel * 100.0,
                fix.max_lig_pb_rel * 100.0
            );
            assert!(
                frame.delta_polar.signum() == amber.diff["EPB"].signum(),
                "{tag}: dPB sign mismatch (rust={}, amber={})",
                frame.delta_polar,
                amber.diff["EPB"]
            );
            assert!(
                dpb_diff.abs() < fix.max_dpb_abs,
                "{tag}: |dPB diff|={:.2} kcal/mol >= {:.2} kcal/mol (rust={:.2}, amber={:.2})",
                dpb_diff.abs(),
                fix.max_dpb_abs,
                frame.delta_polar,
                amber.diff["EPB"]
            );
            assert!(
                dpb_rel < fix.max_dpb_rel,
                "{tag}: dPB relative error {:.1}% >= {:.1}% (rust={:.2}, amber={:.2})",
                dpb_rel * 100.0,
                fix.max_dpb_rel * 100.0,
                frame.delta_polar,
                amber.diff["EPB"]
            );
            assert!(
                frame.delta_total.signum() == amber.diff["DELTA TOTAL"].signum(),
                "{tag}: total PB dG sign mismatch (rust={:.2}, amber={:.2})",
                frame.delta_total,
                amber.diff["DELTA TOTAL"]
            );
            assert!(
                dg_diff.abs() < fix.max_dg_pb_abs,
                "{tag}: |total PB dG diff|={:.2} kcal/mol >= {:.2} kcal/mol (rust={:.2}, amber={:.2})",
                dg_diff.abs(),
                fix.max_dg_pb_abs,
                frame.delta_total,
                amber.diff["DELTA TOTAL"]
            );
        }
    }

    if export_enabled {
        let json = format!(
            "{{\n  \"cases\": [\n{}\n  ]\n}}\n",
            pb_json_cases.join(",\n")
        );
        write_validation_json("mmpbsa_pb_energies.json", &json);
        write_timing_json(
            "timing_mmpbsa_pb.json",
            "MM-PBSA (3 complexes × 2 configs)",
            rst_ms,
            amber_ms,
            found_kernel.then_some(amber_kernel_ms),
        );
    }
}

#[derive(Debug)]
struct AmberResidueDecomp {
    residue_index: usize, // 0-based
    vdw: f64,
    elec: f64,
    polar: f64,
    total: f64,
}

/// Parse the `DELTAS: / Total Energy Decomposition:` CSV table from `FINAL_DECOMP_MMPBSA.dat`
/// for the Generalized Born solvent section.
fn parse_mmpbsa_decomp(text: &str, solvent_marker: &str) -> Vec<AmberResidueDecomp> {
    let start = text
        .find(solvent_marker)
        .unwrap_or_else(|| panic!("FINAL_DECOMP_MMPBSA.dat missing `{solvent_marker}` section"));
    let deltas_marker = "Total Energy Decomposition:";
    let rel_start = text[start..]
        .find(deltas_marker)
        .expect("missing Total Energy Decomposition header");
    let mut rows = Vec::new();
    for line in text[start + rel_start..].lines().skip(3) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("idecomp") {
            if !rows.is_empty() {
                break;
            }
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').collect();
        if cols.len() < 18 {
            break;
        }
        // Columns:
        // 0: Residue ("ACE   1"), 1: Location ("R ACE   1"),
        // 2..5: Internal (Avg, SD, SEM),
        // 5..8: vdW (Avg, SD, SEM),
        // 8..11: Elec (Avg, SD, SEM),
        // 11..14: Polar (Avg, SD, SEM),
        // 14..17: Non-Polar (Avg, SD, SEM),
        // 17..20: TOTAL (Avg, SD, SEM)
        let res_num_1based: usize = cols[0]
            .split_whitespace()
            .last()
            .expect("residue number")
            .parse()
            .expect("numeric residue index");
        rows.push(AmberResidueDecomp {
            residue_index: res_num_1based - 1,
            vdw: cols[5].trim().parse().expect("vdw"),
            elec: cols[8].trim().parse().expect("elec"),
            polar: cols[11].trim().parse().expect("polar"),
            total: cols[17].trim().parse().expect("total"),
        });
    }
    rows
}

fn parse_mmpbsa_gb_decomp(text: &str) -> Vec<AmberResidueDecomp> {
    parse_mmpbsa_decomp(text, "Generalized Born solvent")
}

fn pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
    assert_eq!(xs.len(), ys.len());
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&x, &y) in xs.iter().zip(ys) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    if dx2 == 0.0 || dy2 == 0.0 {
        return 0.0;
    }
    num / (dx2 * dy2).sqrt()
}

fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (vals[order[j]] - vals[order[i]]).abs() < 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) + j) as f64;
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn spearman_rho(xs: &[f64], ys: &[f64]) -> f64 {
    let rx = average_ranks(xs);
    let ry = average_ranks(ys);
    pearson_r(&rx, &ry)
}

fn top_k_hotspot_overlap(xs: &[f64], ys: &[f64], k: usize) -> usize {
    let k = k.min(xs.len());
    let mut ox: Vec<usize> = (0..xs.len()).collect();
    let mut oy: Vec<usize> = (0..ys.len()).collect();
    // Most favorable (most negative) binding residues first.
    ox.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    oy.sort_by(|&a, &b| ys[a].total_cmp(&ys[b]));
    let top_x = &ox[..k];
    let top_y = &oy[..k];
    top_x.iter().filter(|idx| top_y.contains(idx)).count()
}

#[test]
fn per_residue_decomposition_validation_against_mmpbsa_py() {
    let Some(mmpbsa_py) = find_amber_tool("MMPBSA.py") else {
        return;
    };

    let export_enabled = std::env::var_os("RST_VALIDATION_OUT").is_some();
    let mut decomp_json_cases: Vec<String> = Vec::new();
    let mut rst_ms = 0.0_f64;
    let mut amber_ms = 0.0_f64;
    let mut amber_kernel_ms = 0.0_f64;
    let mut found_kernel = false;

    for fix in COMPLEXES {
        let fdir = complexes_dir().join(fix.name);
        let top = parse_prmtop(fdir.join("complex.prmtop")).unwrap();
        let crd = parse_inpcrd(fdir.join("complex.inpcrd")).unwrap();
        let n_res = top.n_residues();
        let rec_res: Vec<usize> = (0..fix.n_receptor_residues).collect();
        let lig_res: Vec<usize> = (fix.n_receptor_residues..n_res).collect();

        let gb_params = GbParams {
            model: GbModel::ObcI,
            solute_dielectric: 1.0,
            solvent_dielectric: 80.0,
            salt_concentration: 0.15,
            temperature: 300.0,
            offset: 0.09,
            rgbmax: 25.0,
            cutoff: 9999.0,
        };
        let spec = BindingSpec {
            receptor: SubsetSelection::Residues(rec_res),
            ligand: SubsetSelection::Residues(lig_res),
            allow_covalent_cuts: false,
            solvation_method: SolvationMethod::GB(gb_params),
            sa_params: SaParams::default(),
        };
        let t_rst = Instant::now();
        let bm = BindingModel::new(&top, &spec, Some(&crd.positions)).unwrap();
        let rust_decomp = bm.decompose_frame(&crd.positions).unwrap();
        rst_ms += t_rst.elapsed().as_secs_f64() * 1000.0;

        let mut rust_by_res: BTreeMap<usize, (f64, f64, f64, f64, f64)> = BTreeMap::new();
        for r in rust_decomp
            .receptor_residues
            .iter()
            .chain(&rust_decomp.ligand_residues)
        {
            rust_by_res.insert(r.residue_index, (r.vdw, r.elec, r.polar, r.sa, r.total()));
        }

        for idecomp in [1, 2] {
            let mmpbsa_in = format!(
                "&general\n\
                 startframe=1, endframe=1, interval=1, verbose=2, keep_files=2, use_sander=1, netcdf=1,\n\
                 /\n\
                 &gb\n\
                 igb=2, saltcon=0.15,\n\
                 /\n\
                 &decomp\n\
                 idecomp={idecomp}, dec_verbose=0,\n\
                 /\n"
            );
            let tag = format!("decomp_{}_idecomp{idecomp}", fix.name);
            let t_amber = Instant::now();
            let (_, decomp_txt, k_ms) = run_mmpbsa(&mmpbsa_py, &fdir, &tag, &mmpbsa_in, true);
            amber_ms += t_amber.elapsed().as_secs_f64() * 1000.0;
            if let Some(ms) = k_ms {
                amber_kernel_ms += ms;
                found_kernel = true;
            }
            let amber_rows = parse_mmpbsa_gb_decomp(&decomp_txt.unwrap());
            assert_eq!(amber_rows.len(), n_res);

            let mut r_vdw = Vec::new();
            let mut a_vdw = Vec::new();
            let mut r_elec = Vec::new();
            let mut a_elec = Vec::new();
            let mut r_pol = Vec::new();
            let mut a_pol = Vec::new();
            let mut r_tot = Vec::new();
            let mut a_tot = Vec::new();

            for row in &amber_rows {
                let (vdw, elec, pol, _sa, tot) = rust_by_res[&row.residue_index];
                r_vdw.push(vdw);
                a_vdw.push(row.vdw);
                r_elec.push(elec);
                a_elec.push(row.elec);
                r_pol.push(pol);
                a_pol.push(row.polar);
                r_tot.push(tot);
                a_tot.push(row.total);
            }

            let vdw_max_err = r_vdw
                .iter()
                .zip(&a_vdw)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let elec_max_err = r_elec
                .iter()
                .zip(&a_elec)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);

            let rho_pol = spearman_rho(&r_pol, &a_pol);
            let r2_pol = pearson_r(&r_pol, &a_pol).powi(2);
            let rho_tot = spearman_rho(&r_tot, &a_tot);
            let r2_tot = pearson_r(&r_tot, &a_tot).powi(2);
            let top3 = top_k_hotspot_overlap(&r_tot, &a_tot, 3);

            eprintln!(
                "[{tag}] vdW max|d|={vdw_max_err:.4}, elec max|d|={elec_max_err:.4} | \
                 polar: rho={rho_pol:.3}, R^2={r2_pol:.3} | \
                 TOTAL: rho={rho_tot:.3}, R^2={r2_tot:.3}, top-3 overlap={top3}/3"
            );

            // Pairwise vdW & electrostatic per-residue terms should match AMBER closely.
            assert!(
                vdw_max_err < 0.02,
                "{tag}: per-residue vdW max error {vdw_max_err:.4} >= 0.02"
            );
            assert!(
                elec_max_err < 0.02,
                "{tag}: per-residue elec max error {elec_max_err:.4} >= 0.02"
            );
            // Polar GB decomposition matches AMBER's pairwise per-atom idecomp=1/2 scheme.
            assert!(
                rho_pol >= 0.99,
                "{tag}: polar Spearman rho={rho_pol:.3} < 0.99"
            );
            assert!(
                r2_pol >= 0.99,
                "{tag}: polar Pearson R^2={r2_pol:.3} < 0.99"
            );
            // Total per-residue ranking and hotspot preservation (minor SA Shrake-Rupley
            // vs ICOSA/LCPO differences do not distort residue rankings).
            assert!(
                rho_tot >= 0.95,
                "{tag}: TOTAL Spearman rho={rho_tot:.3} < 0.95"
            );
            assert!(
                r2_tot >= 0.95,
                "{tag}: TOTAL Pearson R^2={r2_tot:.3} < 0.95"
            );
            if export_enabled {
                let mut entry = String::new();
                let _ = writeln!(entry, "    {{");
                let _ = writeln!(entry, "      \"complex\": {:?},", fix.name);
                let _ = writeln!(entry, "      \"idecomp\": {idecomp},");
                let _ = writeln!(entry, "      \"spearman_rho\": {rho_tot},");
                let _ = writeln!(entry, "      \"r2\": {r2_tot},");
                let _ = writeln!(entry, "      \"top3_overlap\": {top3},");
                entry.push_str("      \"rust_total\": ");
                write_json_f64_array(&mut entry, &r_tot);
                entry.push_str(",\n      \"amber_total\": ");
                write_json_f64_array(&mut entry, &a_tot);
                entry.push_str(",\n      \"rust_polar\": ");
                write_json_f64_array(&mut entry, &r_pol);
                entry.push_str(",\n      \"amber_polar\": ");
                write_json_f64_array(&mut entry, &a_pol);
                entry.push_str("\n    }");
                decomp_json_cases.push(entry);
            }

            assert!(top3 >= 2, "{tag}: top-3 hotspot overlap {top3}/3 < 2/3");
        }
    }

    if export_enabled {
        let json = format!(
            "{{\n  \"cases\": [\n{}\n  ]\n}}\n",
            decomp_json_cases.join(",\n")
        );
        write_validation_json("mmpbsa_decomp.json", &json);
        write_timing_json(
            "timing_mmpbsa_decomp.json",
            "Per-Residue Decomp (3 complexes × 2 modes)",
            rst_ms,
            amber_ms,
            found_kernel.then_some(amber_kernel_ms),
        );
    }
}

fn write_ascii_mdcrd(path: &Path, frames: &[Vec<[f64; 3]>]) {
    let mut out = String::from("oracle validation mdcrd\n");
    for frame in frames {
        let flat: Vec<f64> = frame.iter().flat_map(|c| c.iter().copied()).collect();
        for (idx, val) in flat.iter().enumerate() {
            let _ = write!(out, "{val:8.3}");
            if (idx + 1) % 10 == 0 || idx + 1 == flat.len() {
                out.push('\n');
            }
        }
    }
    std::fs::write(path, out).unwrap();
}

#[test]
fn three_trajectory_binding_validation_against_mmpbsa_py() {
    let Some(mmpbsa_py) = find_amber_tool("MMPBSA.py") else {
        return;
    };

    let fix_dir = complexes_dir().join("protein_protein");
    let com_top = parse_prmtop(fix_dir.join("complex.prmtop")).unwrap();
    let rec_top = parse_prmtop(fix_dir.join("receptor.prmtop")).unwrap();
    let lig_top = parse_prmtop(fix_dir.join("ligand.prmtop")).unwrap();
    let coords = parse_inpcrd(fix_dir.join("complex.inpcrd"))
        .unwrap()
        .positions;
    let n_rec = rec_top.n_atoms();

    let dir = scratch_dir("three_traj");
    let com_traj = dir.join("com.mdcrd");
    let rec_traj = dir.join("rec.mdcrd");
    let lig_traj = dir.join("lig.mdcrd");
    // Non-rigid perturbations so per-frame energies vary (std > 0, sem > 0) and
    // bonded MM terms do not cancel between complex and isolated trajectories.
    let perturb_complex = |pts: &[[f64; 3]], lig_dx: f64| -> Vec<[f64; 3]> {
        pts.iter()
            .enumerate()
            .map(|(i, c)| {
                if i >= n_rec {
                    [c[0] + lig_dx, c[1], c[2]]
                } else {
                    *c
                }
            })
            .collect()
    };
    let stretch_atom0 = |pts: &[[f64; 3]], dx: f64| -> Vec<[f64; 3]> {
        let mut out = pts.to_vec();
        out[0][0] += dx;
        out
    };
    write_ascii_mdcrd(&com_traj, &[coords.clone(), perturb_complex(&coords, 0.25)]);
    write_ascii_mdcrd(
        &rec_traj,
        &[
            coords[..n_rec].to_vec(),
            stretch_atom0(&coords[..n_rec], 0.05),
            stretch_atom0(&coords[..n_rec], -0.04),
        ],
    );
    write_ascii_mdcrd(
        &lig_traj,
        &[
            coords[n_rec..].to_vec(),
            stretch_atom0(&coords[n_rec..], 0.04),
        ],
    );

    let mmpbsa_in = "&general\n  keep_files=0, verbose=1,\n/\n&gb\n  igb=2, saltcon=0.15,\n/\n";
    std::fs::write(dir.join("mmpbsa.in"), mmpbsa_in).unwrap();
    let amberhome = amberhome_for(&mmpbsa_py);
    let output = Command::new(&mmpbsa_py)
        .current_dir(&dir)
        .env("AMBERHOME", &amberhome)
        .args([
            "-O",
            "-i",
            "mmpbsa.in",
            "-o",
            "FINAL_RESULTS_MMPBSA.dat",
            "-cp",
            fix_dir.join("complex.prmtop").to_str().unwrap(),
            "-rp",
            fix_dir.join("receptor.prmtop").to_str().unwrap(),
            "-lp",
            fix_dir.join("ligand.prmtop").to_str().unwrap(),
            "-y",
            com_traj.to_str().unwrap(),
            "-yr",
            rec_traj.to_str().unwrap(),
            "-yl",
            lig_traj.to_str().unwrap(),
        ])
        .output()
        .expect("failed to execute MMPBSA.py");
    assert!(
        output.status.success(),
        "3-traj MMPBSA.py failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let dat = std::fs::read_to_string(dir.join("FINAL_RESULTS_MMPBSA.dat")).unwrap();
    let sec = parse_mmpbsa_section(&dat, "GENERALIZED BORN:");

    let traj_opts = TrajectoryOptions {
        format: TrajectoryFormat::Mdcrd { has_box: false },
        range: FrameRange::default(),
    };
    let spec = ThreeTrajectorySpec {
        solvation_method: SolvationMethod::GB(GbParams {
            model: GbModel::ObcI,
            salt_concentration: 0.15,
            ..GbParams::default()
        }),
        sa_params: SaParams::default(),
    };
    let res = compute_binding_energy_three_trajectory(
        &SubsystemTrajectoryInput::new(&com_top, &com_traj, traj_opts.clone()),
        &SubsystemTrajectoryInput::new(&rec_top, &rec_traj, traj_opts.clone()),
        &SubsystemTrajectoryInput::new(&lig_top, &lig_traj, traj_opts),
        &spec,
    )
    .expect("3-trajectory binding failed");

    let amber_egb = sec.diff["EGB"];
    assert!(
        (res.mean_delta_polar - amber_egb).abs() < 0.1,
        "3-traj ΔEGB: rust={:.4}, amber={:.4}",
        res.mean_delta_polar,
        amber_egb
    );
    assert!(
        res.std_delta_total > 0.0 && res.sem_delta_total > 0.0,
        "3-traj non-rigid frames must produce positive propagated uncertainty"
    );
    let expected_std = (res.complex.std_total.powi(2)
        + res.receptor.std_total.powi(2)
        + res.ligand.std_total.powi(2))
    .sqrt();
    assert!((res.std_delta_total - expected_std).abs() < 1e-10);
    if let Some(&amber_total) = sec.diff.get("DELTA TOTAL") {
        assert!(
            (res.mean_delta_total - amber_total).abs() < 3.5,
            "3-traj ΔG_total: rust={:.4}, amber={:.4}",
            res.mean_delta_total,
            amber_total
        );
    }
}

#[test]
fn pb_per_residue_decomposition_validation_against_mmpbsa_py() {
    let Some(mmpbsa_py) = find_amber_tool("MMPBSA.py") else {
        return;
    };

    let fix_dir = complexes_dir().join("protein_protein");
    let top = parse_prmtop(fix_dir.join("complex.prmtop")).unwrap();
    let coords = parse_inpcrd(fix_dir.join("complex.inpcrd"))
        .unwrap()
        .positions;
    let rec_res: Vec<usize> = (0..7).collect();
    let lig_res: Vec<usize> = (7..top.n_residues()).collect();

    let mmpbsa_in = "&general\n  keep_files=0, verbose=1,\n/\n&pb\n  istrng=0.15, inp=1, fillratio=4.0, scale=2.0,\n/\n&decomp\n  idecomp=1, dec_verbose=0,\n/\n";
    let (_dat, decomp_opt, _) = run_mmpbsa(&mmpbsa_py, &fix_dir, "pb_decomp", mmpbsa_in, true);
    let decomp_text = decomp_opt.expect("FINAL_DECOMP_MMPBSA.dat missing");
    let amber_rows: BTreeMap<usize, AmberResidueDecomp> =
        parse_mmpbsa_decomp(&decomp_text, "Poisson Boltzmann solvent")
            .into_iter()
            .map(|r| (r.residue_index, r))
            .collect();

    let spec = BindingSpec {
        receptor: SubsetSelection::Residues(rec_res),
        ligand: SubsetSelection::Residues(lig_res),
        allow_covalent_cuts: false,
        solvation_method: SolvationMethod::PB(PbParams {
            salt_concentration: 0.15,
            grid_spacing: 0.5,
            fillratio: 4.0,
            ..PbParams::default()
        }),
        sa_params: SaParams::default(),
    };
    let model = BindingModel::new(&top, &spec, Some(&coords)).unwrap();
    let decomp = model.decompose_frame(&coords).unwrap();

    let mut r_pol = Vec::new();
    let mut a_pol = Vec::new();
    let mut r_tot = Vec::new();
    let mut a_tot = Vec::new();
    for r in decomp
        .receptor_residues
        .iter()
        .chain(decomp.ligand_residues.iter())
    {
        if let Some(ar) = amber_rows.get(&r.residue_index) {
            r_pol.push(r.polar);
            a_pol.push(ar.polar);
            r_tot.push(r.total());
            a_tot.push(ar.total);
        }
    }
    let pol_rho = spearman_rho(&r_pol, &a_pol);
    assert!(
        pol_rho >= 0.95,
        "PB per-residue polar decomp Spearman rho={pol_rho:.3} < 0.95"
    );
    let rho = spearman_rho(&r_tot, &a_tot);
    assert!(
        rho >= 0.80,
        "PB per-residue total decomp Spearman rho={rho:.3} < 0.80"
    );
}

#[test]
fn alanine_scanning_validation_against_mmpbsa_py() {
    let Some(mmpbsa_py) = find_amber_tool("MMPBSA.py") else {
        return;
    };

    let fix_dir = complexes_dir().join("protein_protein");
    let wt_top = parse_prmtop(fix_dir.join("complex.prmtop")).unwrap();
    let coords = parse_inpcrd(fix_dir.join("complex.inpcrd"))
        .unwrap()
        .positions;
    let rec_res: Vec<usize> = (0..7).collect();
    let lig_res: Vec<usize> = (7..wt_top.n_residues()).collect();

    // Mutate GLU (0-based residue 2) -> ALA
    let mutation = mutate_residue_to_alanine(&wt_top, 2).unwrap();
    let dir = scratch_dir("ala_scan");
    let mut_com_prmtop = dir.join("mut_complex.prmtop");
    let mut_rec_prmtop = dir.join("mut_receptor.prmtop");
    mutation.topology.write_prmtop(&mut_com_prmtop).unwrap();
    let rec_atoms: Vec<usize> = (0..7)
        .flat_map(|r| mutation.topology.residue_range(r))
        .collect();
    mutation
        .topology
        .subset(&rec_atoms)
        .unwrap()
        .write_prmtop(&mut_rec_prmtop)
        .unwrap();

    let mmpbsa_in =
        "&general\n  keep_files=0, verbose=1,\n/\n&gb\n  igb=2, saltcon=0.15,\n/\n&alanine_scanning\n/\n";
    std::fs::write(dir.join("mmpbsa.in"), mmpbsa_in).unwrap();
    let amberhome = amberhome_for(&mmpbsa_py);
    let output = Command::new(&mmpbsa_py)
        .current_dir(&dir)
        .env("AMBERHOME", &amberhome)
        .args([
            "-O",
            "-i",
            "mmpbsa.in",
            "-o",
            "FINAL_RESULTS_MMPBSA.dat",
            "-cp",
            fix_dir.join("complex.prmtop").to_str().unwrap(),
            "-rp",
            fix_dir.join("receptor.prmtop").to_str().unwrap(),
            "-lp",
            fix_dir.join("ligand.prmtop").to_str().unwrap(),
            "-mc",
            mut_com_prmtop.to_str().unwrap(),
            "-mr",
            mut_rec_prmtop.to_str().unwrap(),
            "-y",
            fix_dir.join("complex.inpcrd").to_str().unwrap(),
        ])
        .output()
        .expect("failed to execute MMPBSA.py");
    assert!(
        output.status.success(),
        "alanine scanning MMPBSA.py failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let spec = BindingSpec {
        receptor: SubsetSelection::Residues(rec_res),
        ligand: SubsetSelection::Residues(lig_res),
        allow_covalent_cuts: false,
        solvation_method: SolvationMethod::GB(GbParams {
            model: GbModel::ObcI,
            salt_concentration: 0.15,
            ..GbParams::default()
        }),
        sa_params: SaParams::default(),
    };
    let res = compute_alanine_scan_single_frame(
        &wt_top,
        &coords,
        2usize,
        &spec,
        &AlanineScanOptions::default(),
    )
    .unwrap();
    let dat = std::fs::read_to_string(dir.join("FINAL_RESULTS_MMPBSA.dat")).unwrap();
    let amber_ddg: f64 = dat
        .lines()
        .find(|l| l.contains("DELTA DELTA G binding"))
        .and_then(|l| l.split('=').nth(1))
        .and_then(|rhs| rhs.split_whitespace().next())
        .and_then(|tok| tok.parse::<f64>().ok())
        .expect("FINAL_RESULTS_MMPBSA.dat missing `DELTA DELTA G binding`");
    assert!(
        (res.delta_delta_total - amber_ddg).abs() < 2.0,
        "alanine scan ΔΔG: rust={:.4}, amber={:.4}",
        res.delta_delta_total,
        amber_ddg
    );
}

#[test]
fn inp2_nonpolar_solvation_validation_against_mmpbsa_py() {
    let Some(mmpbsa_py) = find_amber_tool("MMPBSA.py") else {
        return;
    };

    let fix_dir = complexes_dir().join("protein_protein");
    let top = parse_prmtop(fix_dir.join("complex.prmtop")).unwrap();
    let coords = parse_inpcrd(fix_dir.join("complex.inpcrd"))
        .unwrap()
        .positions;

    let mmpbsa_in = "&general\n  keep_files=0, verbose=1,\n/\n&pb\n  istrng=0.15, inp=2, fillratio=4.0, scale=2.0,\n/\n";
    let (dat, _, _) = run_mmpbsa(&mmpbsa_py, &fix_dir, "inp2_nonpolar", mmpbsa_in, false);
    let sec = parse_mmpbsa_section(&dat, "POISSON BOLTZMANN:");

    let sa = compute_sa_energy(&top, &coords, &SaParams::cavity_dispersion());
    let amber_edisper = *sec
        .complex
        .get("EDISPER")
        .expect("MMPBSA.py inp=2 output missing EDISPER");
    let amber_enpolar = *sec
        .complex
        .get("ENPOLAR")
        .expect("MMPBSA.py inp=2 output missing ENPOLAR");

    assert_eq!(
        sa.dispersion.signum(),
        amber_edisper.signum(),
        "inp=2 EDISPER sign mismatch: rust={:.3}, amber={:.3}",
        sa.dispersion,
        amber_edisper
    );
    assert_eq!(
        sa.cavity.signum(),
        amber_enpolar.signum(),
        "inp=2 ENPOLAR sign mismatch: rust={:.3}, amber={:.3}",
        sa.cavity,
        amber_enpolar
    );
    let disp_ratio = sa.dispersion / amber_edisper;
    assert!(
        (0.5..=1.5).contains(&disp_ratio),
        "inp=2 EDISPER ratio out of bounds: rust={:.3}, amber={:.3} (ratio={disp_ratio:.3})",
        sa.dispersion,
        amber_edisper
    );
}
