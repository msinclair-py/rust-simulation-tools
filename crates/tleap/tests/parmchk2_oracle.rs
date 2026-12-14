//! Differential validation of GAFF2 parameter assignment and `.frcmod`
//! interoperability against AmberTools `parmchk2` (`-s 2` / GAFF2) + `tleap`
//! via `sander` single-point energies.
//!
//! For each ligand, we parameterize the SDF with `rst-antechamber` to a GAFF2 `.mol2`,
//! then build two topologies from that exact `.mol2`:
//! 1. **Oracle**: `parmchk2 -i lig.mol2 -f mol2 -o lig.frcmod -s 2` + `tleap`
//!    (`source leaprc.gaff2; loadamberparams lig.frcmod; loadmol2 lig.mol2`).
//! 2. **Rust**: `rst_tleap::SystemBuilder` (`load_gaff2()` + `load_mol2()`), with an
//!    explicit per-ligand [`ParameterizationMode`] expectation:
//!    - [`ParameterizationMode::NativeGaff2`]: must parameterize natively via
//!      `rst-tleap`'s embedded `gaff2.dat` + wildcard matching WITHOUT loading
//!      `parmchk2`'s `.frcmod`. Any regression in native `gaff2.dat` coverage fails
//!      immediately rather than silently falling back to `.frcmod`.
//!    - [`ParameterizationMode::FrcmodFallback`]: genuinely requires `parmchk2`'s
//!      empirical `.frcmod` via `load_custom_frcmod` (specific bond/angle/dihedral
//!      parameters absent from `gaff2.dat`). If a future `rst-tleap` change enables
//!      native parameterization for such a ligand, the test fails with a prompt to
//!      promote it to `NativeGaff2`.
//!
//! Both prmtops are evaluated with `sander` (`imin=1, maxcyc=0, ntb=0, cut=999.0, igb=0`)
//! and every energy term (`BOND`, `ANGLE`, `DIHED`, `VDWAALS`, `EEL`, `1-4 NB`, `1-4 EEL`)
//! must match within `1e-3 + 1e-6 * |E|` kcal/mol.
//!
//! Skips when `parmchk2`, `tleap`, or `sander` are not on `PATH`, unless
//! `RST_REQUIRE_AMBERTOOLS=1` is set.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use rst_antechamber::{parameterize_file_to_mol2, AntechamberConfig, ChargeMethod};
use rst_core::amber::inpcrd::write_inpcrd;
use rst_core::amber::prmtop_writer::write_prmtop;
use rst_tleap::SystemBuilder;

type Energies = BTreeMap<String, f64>;

fn antechamber_fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../antechamber/tests/fixtures/ligands")
        .join(format!("{name}.sdf"))
}

fn find_on_path(bin: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(bin))
            .find(|p| p.is_file())
    })
}

fn ambertools_parmchk_bins() -> Option<(PathBuf, PathBuf, PathBuf)> {
    let parmchk2 = find_on_path("parmchk2");
    let tleap = find_on_path("tleap");
    let sander = find_on_path("sander");
    match (parmchk2, tleap, sander) {
        (Some(p), Some(t), Some(s)) => Some((p, t, s)),
        (p, t, s) => {
            let missing: Vec<&str> = [
                p.is_none().then_some("parmchk2"),
                t.is_none().then_some("tleap"),
                s.is_none().then_some("sander"),
            ]
            .into_iter()
            .flatten()
            .collect();
            assert!(
                std::env::var_os("RST_REQUIRE_AMBERTOOLS").is_none(),
                "RST_REQUIRE_AMBERTOOLS is set but {} not found on PATH",
                missing.join(", ")
            );
            eprintln!(
                "skipping: {} not on PATH (AmberTools not installed)",
                missing.join(", ")
            );
            None
        }
    }
}

fn scratch_dir(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rst_parmchk2_{}_{n}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn parse_sander_energies(text: &str) -> Energies {
    let start = text
        .find("NSTEP       ENERGY")
        .expect("sander output missing energy block");
    let lines: Vec<&str> = text[start..]
        .lines()
        .skip(3)
        .take_while(|l| !l.trim().is_empty())
        .collect();
    let mut energies = Energies::new();
    for line in lines {
        let parts: Vec<&str> = line.split('=').collect();
        let mut name = parts[0].trim().to_string();
        for part in &parts[1..] {
            let mut words = part.split_whitespace();
            let value = words.next().expect("value after '='");
            energies.insert(name, value.parse().expect("numeric energy"));
            name = words.collect::<Vec<_>>().join(" ");
        }
    }
    energies
}

fn run_sander_sp(
    sander: &Path,
    dir: &Path,
    prmtop: &str,
    inpcrd: &str,
    out: &str,
) -> Result<Energies, String> {
    std::fs::write(
        dir.join("sp.in"),
        "single point\n &cntrl\n  imin=1, maxcyc=0, ntb=0, cut=999.0, igb=0, ntpr=1,\n /\n",
    )
    .map_err(|e| format!("write sp.in: {e}"))?;

    let status = Command::new(sander)
        .current_dir(dir)
        .args(["-O", "-i", "sp.in", "-p", prmtop, "-c", inpcrd, "-o", out])
        .status()
        .map_err(|e| format!("spawn sander: {e}"))?;
    let text = std::fs::read_to_string(dir.join(out)).unwrap_or_default();
    if !status.success() {
        return Err(format!("sander failed for {prmtop}:\n{text}"));
    }
    Ok(parse_sander_energies(&text))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParameterizationMode {
    /// Parameterizes natively via `rst-tleap`'s embedded `gaff2.dat` + wildcard
    /// matching without needing Empirical parameter fallback.
    NativeGaff2,
    /// Parameterizes natively via `rst-tleap` + `rst-antechamber`'s native
    /// Empirical parameter fallback (`parmchk2`), without loading AmberTools's
    /// `.frcmod`.
    NativeEmpiricalFallback,
}

impl ParameterizationMode {
    fn label(self) -> &'static str {
        match self {
            Self::NativeGaff2 => "gaff2-wildcards",
            Self::NativeEmpiricalFallback => "native-empirical-fallback",
        }
    }
}

struct ParmchkCase {
    name: &'static str,
    net_charge: i32,
    expected_mode: ParameterizationMode,
}

fn run_parmchk2_parity(cases: &[ParmchkCase], tier_label: &str) {
    let Some((parmchk2, tleap, sander)) = ambertools_parmchk_bins() else {
        return;
    };

    let mut failures = Vec::new();

    eprintln!(
        "\n=== parmchk2 (-s 2 / GAFF2) + tleap vs rst-tleap ({tier_label}: {} ligands) ===",
        cases.len()
    );

    for case in cases {
        let dir = scratch_dir(case.name);
        let sdf_path = antechamber_fixture(case.name);
        let mol2_path = dir.join("lig.mol2");

        let cfg = AntechamberConfig {
            net_charge: case.net_charge,
            charge_method: ChargeMethod::Am1Bcc,
            ..Default::default()
        };
        if let Err(e) = parameterize_file_to_mol2(&sdf_path, &mol2_path, &cfg) {
            failures.push(format!("[{}] rst-antechamber failed: {e}", case.name));
            let _ = std::fs::remove_dir_all(&dir);
            continue;
        }

        // 1. Run parmchk2 -s 2 (GAFF2)
        let pchk_out = Command::new(&parmchk2)
            .current_dir(&dir)
            .args([
                "-i",
                "lig.mol2",
                "-f",
                "mol2",
                "-o",
                "lig.frcmod",
                "-s",
                "2",
            ])
            .output()
            .expect("spawn parmchk2");
        if !pchk_out.status.success() {
            failures.push(format!(
                "[{}] parmchk2 failed:\n{}",
                case.name,
                String::from_utf8_lossy(&pchk_out.stderr)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            continue;
        }

        let frcmod_text = std::fs::read_to_string(dir.join("lig.frcmod")).unwrap_or_default();
        let has_attn = frcmod_text.contains("ATTN, need revision");

        // 2. Run tleap with leaprc.gaff2 + lig.frcmod
        let leap_in = "source leaprc.gaff2\nloadamberparams lig.frcmod\nm = loadmol2 lig.mol2\nsaveamberparm m ref.prmtop ref.inpcrd\nquit\n";
        std::fs::write(dir.join("leap.in"), leap_in).unwrap();
        let tleap_out = Command::new(&tleap)
            .current_dir(&dir)
            .args(["-f", "leap.in"])
            .output()
            .expect("spawn tleap");
        if !tleap_out.status.success() || !dir.join("ref.prmtop").is_file() {
            failures.push(format!(
                "[{}] tleap failed:\n{}",
                case.name,
                String::from_utf8_lossy(&tleap_out.stdout)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            continue;
        }

        let ref_energies = match run_sander_sp(&sander, &dir, "ref.prmtop", "ref.inpcrd", "ref.out")
        {
            Ok(e) => e,
            Err(e) => {
                failures.push(format!("[{}] reference sander failed: {e}", case.name));
                let _ = std::fs::remove_dir_all(&dir);
                continue;
            }
        };

        // 3. Build with rst-tleap and strictly enforce the expected parameterization mode so
        //    regressions in native gaff2.dat coverage cannot silently fall back to .frcmod.
        let mut builder_pure = SystemBuilder::new();
        builder_pure.load_gaff2().unwrap();
        let sys_pure = builder_pure.load_mol2(&mol2_path).unwrap();

        let pure_res = builder_pure.parameterize(&sys_pure, case.name);
        let (topology, inpcrd) = match (case.expected_mode, pure_res) {
            (ParameterizationMode::NativeGaff2, Ok(top)) => {
                (top, builder_pure.generate_inpcrd(&sys_pure, case.name))
            }
            (ParameterizationMode::NativeGaff2, Err(pure_err)) => {
                failures.push(format!(
                    "[{}] expected NativeGaff2 parameterization (without .frcmod), \
                     but rst-tleap failed: {pure_err}",
                    case.name
                ));
                let _ = std::fs::remove_dir_all(&dir);
                continue;
            }
            (ParameterizationMode::NativeEmpiricalFallback, Ok(_)) => {
                failures.push(format!(
                    "[{}] expected NativeEmpiricalFallback, but rst-tleap parameterized purely \
                     via gaff2.dat — promote expected_mode to ParameterizationMode::NativeGaff2",
                    case.name
                ));
                let _ = std::fs::remove_dir_all(&dir);
                continue;
            }
            (ParameterizationMode::NativeEmpiricalFallback, Err(pure_err)) => {
                let mut builder_fc = SystemBuilder::new();
                builder_fc.load_gaff2().unwrap();
                let mol = rst_antechamber::read_ligand(&mol2_path).unwrap();
                if let Err(fb_err) = builder_fc.apply_empirical_fallback(&mol, has_attn) {
                    failures.push(format!(
                        "[{}] native empirical parameter fallback failed (pure: {pure_err}; fallback: {fb_err})",
                        case.name
                    ));
                    let _ = std::fs::remove_dir_all(&dir);
                    continue;
                }
                let sys_fc = builder_fc.load_mol2(&mol2_path).unwrap();
                match builder_fc.parameterize(&sys_fc, case.name) {
                    Ok(top) => (top, builder_fc.generate_inpcrd(&sys_fc, case.name)),
                    Err(fc_err) => {
                        failures.push(format!(
                            "[{}] rst-tleap failed after native empirical fallback (pure: {pure_err}; fallback: {fc_err})",
                            case.name
                        ));
                        let _ = std::fs::remove_dir_all(&dir);
                        continue;
                    }
                }
            }
        };

        write_prmtop(&topology, &dir.join("ours.prmtop")).unwrap();
        write_inpcrd(&inpcrd, dir.join("ours.inpcrd")).unwrap();

        let ours_energies =
            match run_sander_sp(&sander, &dir, "ours.prmtop", "ours.inpcrd", "ours.out") {
                Ok(e) => e,
                Err(e) => {
                    failures.push(format!("[{}] ours sander failed: {e}", case.name));
                    let _ = std::fs::remove_dir_all(&dir);
                    continue;
                }
            };

        let mut term_diffs = Vec::new();
        for (term, &want) in &ref_energies {
            match ours_energies.get(term) {
                Some(&got) if (got - want).abs() <= 1e-3 + 1e-6 * want.abs() => {}
                got => term_diffs.push(format!("{term}: ours={got:?}, parmchk2+tleap={want:.4}")),
            }
        }

        let mode = case.expected_mode.label();
        eprintln!(
            "  {:<26} mode={:<15} attn={:<5} {}",
            case.name,
            mode,
            has_attn,
            if term_diffs.is_empty() { "OK" } else { "FAIL" }
        );

        if !term_diffs.is_empty() {
            failures.push(format!(
                "[{}] ({mode}) sander energy mismatch:\n  {}\n  frcmod:\n{}",
                case.name,
                term_diffs.join("\n  "),
                frcmod_text.trim()
            ));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    assert!(
        failures.is_empty(),
        "{}/{} ligands failed parmchk2+tleap energy parity ({tier_label}):\n\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n\n")
    );
}

/// Fast PR-tier fallback parameter parity check (6 diverse ligands: 5 native
/// `gaff2.dat` + wildcards, 1 empirical `.frcmod` fallback).
#[test]
fn parmchk2_fallback_parity_smoke() {
    use ParameterizationMode::{NativeEmpiricalFallback, NativeGaff2};
    let cases = [
        ParmchkCase {
            name: "aspirin",
            net_charge: 0,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "nitrobenzene",
            net_charge: 0,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "pyridine",
            net_charge: 0,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "thiophene",
            net_charge: 0,
            expected_mode: NativeEmpiricalFallback,
        },
        ParmchkCase {
            name: "dmso",
            net_charge: 0,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "acetate",
            net_charge: -1,
            expected_mode: NativeGaff2,
        },
    ];
    run_parmchk2_parity(&cases, "PR smoke");
}

/// Expanded nightly fallback parameter parity check (15 ligands: 9 native
/// `gaff2.dat` + wildcards, 6 native Empirical parameter fallback including
/// sulfonamides, fused heterocycles, pyridone tautomer, and guanidinium).
#[test]
#[ignore = "nightly parmchk2 parity suite; run with `cargo test -p rst-tleap --test parmchk2_oracle -- --ignored`"]
fn parmchk2_fallback_parity_nightly() {
    use ParameterizationMode::{NativeEmpiricalFallback, NativeGaff2};
    let cases = [
        ParmchkCase {
            name: "aspirin",
            net_charge: 0,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "acetaminophen",
            net_charge: 0,
            expected_mode: NativeEmpiricalFallback,
        },
        ParmchkCase {
            name: "nitrobenzene",
            net_charge: 0,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "benzenesulfonamide",
            net_charge: 0,
            expected_mode: NativeEmpiricalFallback,
        },
        ParmchkCase {
            name: "methanesulfonamide",
            net_charge: 0,
            expected_mode: NativeEmpiricalFallback,
        },
        ParmchkCase {
            name: "trimethyl_phosphate",
            net_charge: 0,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "dimethyl_methylphosphonate",
            net_charge: 0,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "dmso",
            net_charge: 0,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "indole",
            net_charge: 0,
            expected_mode: NativeEmpiricalFallback,
        },
        ParmchkCase {
            name: "benzimidazole",
            net_charge: 0,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "benzotrifluoride",
            net_charge: 0,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "pyridone_2",
            net_charge: 0,
            expected_mode: NativeEmpiricalFallback,
        },
        ParmchkCase {
            name: "oxalate",
            net_charge: -2,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "methanesulfonate",
            net_charge: -1,
            expected_mode: NativeGaff2,
        },
        ParmchkCase {
            name: "guanidinium",
            net_charge: 1,
            expected_mode: NativeEmpiricalFallback,
        },
    ];
    run_parmchk2_parity(&cases, "nightly");
}
