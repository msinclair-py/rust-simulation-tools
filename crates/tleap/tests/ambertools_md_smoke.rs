//! Nightly / pre-release AmberTools MD stability smoke tests.
//!
//! Builds a solvated ff19SB peptide in OPC water + 0.15 M NaCl with
//! `rst-tleap`, minimizes it with `rst-minimize`, and runs short NVE and NPT
//! molecular dynamics in `sander` (`ntc=2, ntf=2`, plus `ntp=1` for NPT).
//!
//! Verifies:
//! - Zero SHAKE or barostat failures (clean `sander` exit, finite energies).
//! - Energy conservation during NVE MD.
//! - Physical density equilibration during NPT MD.
//!
//! Skips when `sander` is not on PATH, unless `RST_REQUIRE_AMBERTOOLS` is set.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use rst_core::amber::inpcrd::{write_inpcrd, Inpcrd};
use rst_core::amber::prmtop_writer::write_prmtop;
use rst_minimize::config::MinimizeConfig;
use rst_minimize::minimizer::minimize;
use rst_tleap::SystemBuilder;

fn sander() -> Option<PathBuf> {
    let found = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join("sander"))
            .find(|p| p.is_file())
    });
    if found.is_none() {
        assert!(
            std::env::var_os("RST_REQUIRE_AMBERTOOLS").is_none(),
            "RST_REQUIRE_AMBERTOOLS is set but sander is not on PATH"
        );
        eprintln!("skipping: sander not on PATH (AmberTools not installed)");
    }
    found
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rst_md_smoke_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Build, solvate, salt, and minimize a solvated peptide, writing
/// `system.prmtop` and `min.inpcrd` into `dir`. Returns `n_atoms`.
fn prepare_minimized_solvated_peptide(dir: &Path) -> usize {
    let pdb =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ff19sb_peptide/peptide.pdb");
    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb().unwrap();
    builder.load_water_opc().unwrap();
    let mut system = builder.load_pdb(&pdb).unwrap();
    // 9 Å buffer ensures box edges stay well above 2 * (cut + 2 Å skin) = 18 Å
    // even as the box compresses slightly during NPT equilibration.
    builder.solvate_box(&mut system, 9.0, 1.0).unwrap();
    builder.add_salt(&mut system, "Na+", "Cl-", 0.15).unwrap();

    let topology = builder.parameterize(&system, "md_smoke").unwrap();
    let box_dims = system.box_dimensions.expect("solvated system has a box");
    let config = MinimizeConfig {
        max_cycles: 100,
        cutoff: 7.0,
        ..MinimizeConfig::default()
    };
    let min = minimize(&topology, &system.positions(), Some(box_dims), &config)
        .expect("rst-minimize succeeds on solvated peptide");
    assert!(
        min.final_energy.is_finite(),
        "minimized energy is not finite: {}",
        min.final_energy
    );

    write_prmtop(&topology, &dir.join("system.prmtop")).unwrap();
    let inpcrd = Inpcrd {
        title: "minimized solvated peptide".into(),
        positions: min.positions,
        box_dimensions: Some(box_dims),
        box_angles: system.box_angles,
    };
    write_inpcrd(&inpcrd, dir.join("min.inpcrd")).unwrap();
    topology.n_atoms()
}

fn run_sander_md(
    sander: &Path,
    dir: &Path,
    mdin_name: &str,
    mdin_body: &str,
    inpcrd: &str,
    mdout: &str,
    restrt: &str,
) -> String {
    std::fs::write(dir.join(mdin_name), mdin_body).unwrap();
    let status = Command::new(sander)
        .current_dir(dir)
        .args([
            "-O",
            "-i",
            mdin_name,
            "-p",
            "system.prmtop",
            "-c",
            inpcrd,
            "-o",
            mdout,
            "-r",
            restrt,
        ])
        .status()
        .expect("run sander");
    let out = std::fs::read_to_string(dir.join(mdout)).unwrap_or_default();
    assert!(
        status.success(),
        "sander failed for {mdin_name}:\n{}",
        tail_lines(&out, 60)
    );
    assert!(
        !out.contains("SHAKE failure") && !out.contains("Coordinate resetting (SHAKE) cannot be"),
        "SHAKE failure in {mdout}:\n{}",
        tail_lines(&out, 60)
    );
    assert!(
        !out.contains("NaN") && !out.contains("*****"),
        "numerical overflow/NaN in {mdout}:\n{}",
        tail_lines(&out, 60)
    );
    out
}

fn tail_lines(text: &str, n: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(n);
    lines[start..].join("\n")
}

/// Extract per-step values of a named field (e.g., `"Etot"`, `"Density"`) from
/// the MD step blocks of a `sander` output file (stopping before the final
/// `A V E R A G E S` summary section).
fn parse_md_series(mdout: &str, field: &str) -> Vec<f64> {
    let body = mdout.split("A V E R A G E S").next().unwrap_or(mdout);
    let mut values = Vec::new();
    for line in body.lines() {
        if let Some((_, rest)) = line.split_once(field) {
            if let Some((_, after_eq)) = rest.split_once('=') {
                if let Some(tok) = after_eq.split_whitespace().next() {
                    if let Ok(val) = tok.parse::<f64>() {
                        values.push(val);
                    }
                }
            }
        }
    }
    values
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

fn write_validation_json(filename: &str, json: &str) {
    let Some(dir) = std::env::var_os("RST_VALIDATION_OUT") else {
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).expect("create RST_VALIDATION_OUT directory");
    std::fs::write(dir.join(filename), json).expect("write md validation JSON");
}

const HEAT_MDIN: &str = "\
brief NVT heating
 &cntrl
  imin=0, ntx=1, irest=0,
  nstlim=100, dt=0.001,
  ntc=2, ntf=2,
  ntb=1, cut=7.0,
  ntt=3, gamma_ln=2.0, tempi=100.0, temp0=300.0, ig=42,
  ntpr=50, ntwr=100,
 /
";

#[test]
fn sander_nve_md_smoke_conserves_energy() {
    let Some(sander) = sander() else { return };
    let dir = scratch("nve");
    let n_atoms = prepare_minimized_solvated_peptide(&dir);

    run_sander_md(
        &sander,
        &dir,
        "heat.in",
        HEAT_MDIN,
        "min.inpcrd",
        "heat.out",
        "heat.rst7",
    );

    let nve_in = "\
NVE energy conservation smoke test
 &cntrl
  imin=0, ntx=5, irest=1,
  nstlim=500, dt=0.001,
  ntc=2, ntf=2,
  ntb=1, ntp=0, ntt=0,
  cut=7.0,
  ntpr=50, ntwr=500,
 /
";
    let nve_out = run_sander_md(
        &sander,
        &dir,
        "nve.in",
        nve_in,
        "heat.rst7",
        "nve.out",
        "nve.rst7",
    );

    let etot = parse_md_series(&nve_out, "Etot");
    assert!(
        etot.len() >= 5,
        "expected >= 5 Etot samples in NVE output, got {}",
        etot.len()
    );
    assert!(
        etot.iter().all(|v| v.is_finite()),
        "non-finite Etot in NVE output: {etot:?}"
    );
    let drift_per_atom = (etot.last().unwrap() - etot.first().unwrap()).abs() / n_atoms as f64;

    if std::env::var_os("RST_VALIDATION_OUT").is_some() {
        let time_ps = parse_md_series(&nve_out, "TIME(PS)");
        let eptot = parse_md_series(&nve_out, "EPtot");
        let ektot = parse_md_series(&nve_out, "EKtot");
        let temp = parse_md_series(&nve_out, "TEMP(K)");
        let mut json = String::from("{\n");
        let _ = writeln!(json, "  \"n_atoms\": {n_atoms},");
        let _ = writeln!(json, "  \"drift_per_atom\": {drift_per_atom},");
        json.push_str("  \"time_ps\": ");
        write_json_f64_array(&mut json, &time_ps);
        json.push_str(",\n  \"etot\": ");
        write_json_f64_array(&mut json, &etot);
        json.push_str(",\n  \"eptot\": ");
        write_json_f64_array(&mut json, &eptot);
        json.push_str(",\n  \"ektot\": ");
        write_json_f64_array(&mut json, &ektot);
        json.push_str(",\n  \"temp\": ");
        write_json_f64_array(&mut json, &temp);
        json.push_str("\n}\n");
        write_validation_json("md_nve.json", &json);
    }

    assert!(
        drift_per_atom < 0.05,
        "excessive NVE energy drift: {:.6} kcal/(mol*atom) (first={}, last={}, n_atoms={})",
        drift_per_atom,
        etot.first().unwrap(),
        etot.last().unwrap(),
        n_atoms
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sander_npt_md_smoke_equilibrates_density() {
    let Some(sander) = sander() else { return };
    let dir = scratch("npt");
    let _n_atoms = prepare_minimized_solvated_peptide(&dir);

    run_sander_md(
        &sander,
        &dir,
        "heat.in",
        HEAT_MDIN,
        "min.inpcrd",
        "heat.out",
        "heat.rst7",
    );

    let npt_in = "\
NPT density equilibration smoke test
 &cntrl
  imin=0, ntx=5, irest=1,
  nstlim=500, dt=0.002,
  ntc=2, ntf=2,
  ntb=2, ntp=1, barostat=1, pres0=1.0, taup=1.0,
  ntt=3, gamma_ln=2.0, temp0=300.0, ig=43,
  cut=7.0,
  ntpr=50, ntwr=500,
 /
";
    let npt_out = run_sander_md(
        &sander,
        &dir,
        "npt.in",
        npt_in,
        "heat.rst7",
        "npt.out",
        "npt.rst7",
    );

    let etot = parse_md_series(&npt_out, "Etot");
    assert!(
        etot.len() >= 5 && etot.iter().all(|v| v.is_finite()),
        "unexpected NPT Etot series: {etot:?}"
    );
    let densities = parse_md_series(&npt_out, "Density");
    assert!(
        densities.len() >= 5,
        "expected >= 5 Density samples in NPT output, got {}",
        densities.len()
    );
    let final_density = *densities.last().unwrap();

    if std::env::var_os("RST_VALIDATION_OUT").is_some() {
        let time_ps = parse_md_series(&npt_out, "TIME(PS)");
        let temp = parse_md_series(&npt_out, "TEMP(K)");
        let mut json = String::from("{\n");
        json.push_str("  \"time_ps\": ");
        write_json_f64_array(&mut json, &time_ps);
        json.push_str(",\n  \"density\": ");
        write_json_f64_array(&mut json, &densities);
        json.push_str(",\n  \"temp\": ");
        write_json_f64_array(&mut json, &temp);
        json.push_str(",\n  \"etot\": ");
        write_json_f64_array(&mut json, &etot);
        json.push_str("\n}\n");
        write_validation_json("md_npt.json", &json);
    }

    assert!(
        (0.80..=1.20).contains(&final_density),
        "NPT density out of physical range: {final_density:.4} g/cm^3 (series: {densities:?})"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn parse_md_series_extracts_time_energy_temp_and_density() {
    let sample = "\
 NSTEP =       50   TIME(PS) =       0.150  TEMP(K) =   288.45  PRESS =    -12.3
 Etot   =     -5123.4567  EKtot   =       612.3456  EPtot      =     -5735.8023
 Density    =       0.9854
 NSTEP =      100   TIME(PS) =       0.200  TEMP(K) =   295.10  PRESS =      4.1
 Etot   =     -5123.5000  EKtot   =       620.0000  EPtot      =     -5743.5000
 Density    =       1.0012
      A V E R A G E S   O V E R      100 S T E P S
 NSTEP =      100   TIME(PS) =       0.175  TEMP(K) =   291.77  PRESS =     -4.1
 Etot   =     -5123.4783  EKtot   =       616.1728  EPtot      =     -5739.6511
 Density    =       0.9933
";
    assert_eq!(parse_md_series(sample, "TIME(PS)"), vec![0.15, 0.20]);
    assert_eq!(parse_md_series(sample, "TEMP(K)"), vec![288.45, 295.10]);
    assert_eq!(
        parse_md_series(sample, "Etot"),
        vec![-5123.4567, -5123.5000]
    );
    assert_eq!(parse_md_series(sample, "EKtot"), vec![612.3456, 620.0000]);
    assert_eq!(
        parse_md_series(sample, "EPtot"),
        vec![-5735.8023, -5743.5000]
    );
    assert_eq!(parse_md_series(sample, "Density"), vec![0.9854, 1.0012]);
}
