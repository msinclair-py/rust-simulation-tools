//! Live differential validation suite against AmberTools `antechamber` and `sqm`.
//!
//! Covers two CI tiers defined in `tests/fixtures/manifest.tsv`:
//! - **PR smoke tier** (`pr_smoke_corpus_matches_ambertools`): ~10 diverse ligands
//!   run on every PR in the `ambertools-oracle` job.
//! - **Nightly / pre-release tier** (`nightly_corpus_matches_ambertools`, `#[ignore]`):
//!   full 66-ligand corpus covering aromatic heterocycles, fused/bridged rings,
//!   halogens (F, Cl, Br, I), S/P functional groups, nitro groups, charged species
//!   (-2 to +2), and tautomer/drug-like scaffolds.
//!
//! Skips live AmberTools checks when `antechamber`/`sqm` are not on `PATH`, unless
//! `RST_REQUIRE_AMBERTOOLS=1` is set (CI sets it so checks can never silently skip).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use rst_antechamber::{parameterize_file, read_ligand, AntechamberConfig, BondOrder, ChargeMethod};

/// A single entry in `tests/fixtures/manifest.tsv`.
#[derive(Debug, Clone)]
struct LigandEntry {
    name: String,
    tier: String,
    net_charge: i32,
    category: String,
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn load_manifest() -> Vec<LigandEntry> {
    let path = fixtures_dir().join("manifest.tsv");
    let content = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let mut entries = Vec::new();
    for (lineno, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        assert!(
            cols.len() >= 5,
            "manifest.tsv line {}: expected 5 tab-separated columns, got {}",
            lineno + 1,
            cols.len()
        );
        entries.push(LigandEntry {
            name: cols[0].to_string(),
            tier: cols[1].to_string(),
            net_charge: cols[2]
                .parse()
                .unwrap_or_else(|e| panic!("invalid net_charge on line {}: {e}", lineno + 1)),
            category: cols[3].to_string(),
        });
    }
    entries
}

fn ligand_sdf_path(name: &str) -> PathBuf {
    fixtures_dir().join("ligands").join(format!("{name}.sdf"))
}

/// Find a binary on `PATH`.
fn find_on_path(bin: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(bin))
            .find(|p| p.is_file())
    })
}

/// Locate both `antechamber` and `sqm` on `PATH`, or return `None` to skip
/// unless `RST_REQUIRE_AMBERTOOLS` is set.
fn ambertools_bins() -> Option<(PathBuf, PathBuf)> {
    let antechamber = find_on_path("antechamber");
    let sqm = find_on_path("sqm");
    match (antechamber, sqm) {
        (Some(ac), Some(s)) => Some((ac, s)),
        (ac, s) => {
            let missing: Vec<&str> = [
                ac.is_none().then_some("antechamber"),
                s.is_none().then_some("sqm"),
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
    let dir = std::env::temp_dir().join(format!("rst_ac_oracle_{}_{n}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// Run `sqm` single-point (`maxcyc=0`) on exact input coordinates and return
/// `(mulliken_charges, sqm_elapsed_ms)`.
fn run_sqm_single_point(
    sqm: &Path,
    dir: &Path,
    atomic_numbers: &[u8],
    elements: &[String],
    coords: &[[f64; 3]],
    net_charge: i32,
) -> Result<(Vec<f64>, f64), String> {
    let mut input = format!(
        "Single-point AM1 Mulliken charges\n &qmmm\n  qm_theory='AM1', maxcyc=0,\n  scfconv=1.d-10, ndiis_attempts=700, qmcharge={net_charge},\n /\n"
    );
    for (i, ((&z, elem), &[x, y, zc])) in atomic_numbers
        .iter()
        .zip(elements.iter())
        .zip(coords.iter())
        .enumerate()
    {
        let label = format!("{elem}{}", i + 1);
        input.push_str(&format!("{z:4}  {label:<6} {x:12.6} {y:12.6} {zc:12.6}\n"));
    }
    let in_path = dir.join("sqm_sp.in");
    let out_path = dir.join("sqm_sp.out");
    std::fs::write(&in_path, input).map_err(|e| format!("write sqm_sp.in: {e}"))?;

    let t_sqm = Instant::now();
    let output = Command::new(sqm)
        .current_dir(dir)
        .args(["-O", "-i", "sqm_sp.in", "-o", "sqm_sp.out"])
        .output()
        .map_err(|e| format!("spawn sqm: {e}"))?;
    let sqm_ms = t_sqm.elapsed().as_secs_f64() * 1000.0;

    let out_text = std::fs::read_to_string(&out_path).unwrap_or_default();
    if !output.status.success() {
        return Err(format!(
            "sqm failed (status {}):\nstderr: {}\nstdout: {}\nsqm.out tail:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
            String::from_utf8_lossy(&output.stdout),
            out_text
                .lines()
                .rev()
                .take(20)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("\n")
        ));
    }

    let charges = parse_sqm_mulliken_charges(&out_text, atomic_numbers.len())?;
    Ok((charges, sqm_ms))
}

fn parse_sqm_mulliken_charges(text: &str, expected_atoms: usize) -> Result<Vec<f64>, String> {
    let mut charges = Vec::with_capacity(expected_atoms);
    let mut in_table = false;
    for line in text.lines() {
        if line.contains("Mulliken Charge") && line.contains("Element") {
            in_table = true;
            charges.clear();
            continue;
        }
        if in_table {
            if line.contains("Total Mulliken Charge") || line.trim().is_empty() {
                if !charges.is_empty() {
                    break;
                }
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 3 {
                if let Ok(q) = parts[2].parse::<f64>() {
                    charges.push(q);
                }
            }
        }
    }
    if charges.len() != expected_atoms {
        return Err(format!(
            "parsed {} Mulliken charges from sqm.out, expected {expected_atoms}",
            charges.len()
        ));
    }
    Ok(charges)
}

#[derive(Debug)]
struct AmberAcParsed {
    gaff2_types: Vec<String>,
    bcc_types: Vec<u32>,
    /// Map from canonical `(min(a1, a2), max(a1, a2))` (0-based) to BCC bond code.
    bcc_bonds: BTreeMap<(usize, usize), u8>,
    charges: Vec<f64>,
}

struct AcFileData {
    types: Vec<String>,
    bonds: BTreeMap<(usize, usize), u8>,
}

/// Parse an AmberTools `.AC` file (`ANTECHAMBER_AM1BCC_PRE.AC` or `ANTECHAMBER_AM1BCC.AC`).
fn parse_ac_file(path: &Path) -> Result<AcFileData, String> {
    let text =
        std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut types = Vec::new();
    let mut bonds = BTreeMap::new();

    for line in text.lines() {
        if line.starts_with("ATOM") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 10 {
                return Err(format!("short ATOM line in {}: {line}", path.display()));
            }
            types.push(parts[9].to_string());
        } else if line.starts_with("BOND") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 5 {
                continue;
            }
            let a1: usize = parts[2]
                .parse::<usize>()
                .map_err(|e| format!("bad bond a1: {line} ({e})"))?
                .saturating_sub(1);
            let a2: usize = parts[3]
                .parse::<usize>()
                .map_err(|e| format!("bad bond a2: {line} ({e})"))?
                .saturating_sub(1);
            let code: u8 = parts[4]
                .parse()
                .map_err(|e| format!("bad bond code: {line} ({e})"))?;
            let key = if a1 < a2 { (a1, a2) } else { (a2, a1) };
            bonds.insert(key, code);
        }
    }

    Ok(AcFileData { types, bonds })
}

/// Run `antechamber -c bcc -at gaff2` in `dir`. If `single_point` is true, pass
/// `maxcyc=0` via `-ek` so SQM evaluates AM1 on the exact input coordinates.
fn run_antechamber_oracle(
    antechamber: &Path,
    dir: &Path,
    sdf_path: &Path,
    net_charge: i32,
    single_point: bool,
) -> Result<AmberAcParsed, String> {
    let mut cmd = Command::new(antechamber);
    cmd.current_dir(dir).args([
        "-i",
        sdf_path.to_str().unwrap(),
        "-fi",
        "sdf",
        "-o",
        "out.mol2",
        "-fo",
        "mol2",
        "-c",
        "bcc",
        "-nc",
        &net_charge.to_string(),
        "-at",
        "gaff2",
        "-pf",
        "n",
        "-s",
        "0",
    ]);
    if single_point {
        cmd.args([
            "-ek",
            "qm_theory='AM1', maxcyc=0, scfconv=1.d-10, ndiis_attempts=700",
        ]);
    }
    let output = cmd
        .output()
        .map_err(|e| format!("spawn antechamber: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "antechamber failed (status {}):\nstdout: {}\nstderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        ));
    }

    let pre = parse_ac_file(&dir.join("ANTECHAMBER_AM1BCC_PRE.AC"))?;
    let bcc = parse_ac_file(&dir.join("ANTECHAMBER_AM1BCC.AC"))?;
    let gaff2_types = pre.types;
    let bcc_bonds = bcc.bonds;
    let bcc_types: Vec<u32> = bcc
        .types
        .iter()
        .map(|s| {
            s.parse::<u32>()
                .map_err(|e| format!("bad BCC type '{s}': {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Read final equivalence-averaged AM1-BCC charges from out.mol2
    let mol2_text =
        std::fs::read_to_string(dir.join("out.mol2")).map_err(|e| format!("read out.mol2: {e}"))?;
    let mol2 =
        rst_core::mol2::parse_mol2(&mol2_text).map_err(|e| format!("parse out.mol2: {e}"))?;
    let charges: Vec<f64> = mol2.atoms.iter().map(|a| a.charge).collect();

    Ok(AmberAcParsed {
        gaff2_types,
        bcc_types,
        bcc_bonds,
        charges,
    })
}

/// Normalize AmberTools BCC bond codes (`7`/`8` are Kekulé aromatic single/double)
/// to match `rst_antechamber::BondOrder`.
fn normalize_amber_bcc_bond(code: u8) -> u8 {
    match code {
        7 | 8 => 7, // aromatic
        other => other,
    }
}

fn rst_bond_order_code(order: BondOrder) -> u8 {
    match order {
        BondOrder::Single => 1,
        BondOrder::Double => 2,
        BondOrder::Triple => 3,
        BondOrder::Aromatic => 7,
        BondOrder::Amide => 1,
        BondOrder::Deloc => 9,
    }
}

fn charge_stats(a: &[f64], b: &[f64]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_sq += d * d;
    }
    let rmsd = (sum_sq / a.len().max(1) as f64).sqrt();
    (max_abs, rmsd)
}

#[derive(Debug)]
struct LigandReport {
    name: String,
    category: String,
    net_charge: i32,
    n_atoms: usize,
    gaff2_mismatches: Vec<String>,
    bcc_atom_mismatches: Vec<String>,
    bcc_bond_mismatches: Vec<String>,
    mulliken_max_err: f64,
    mulliken_rmsd: f64,
    bcc_sp_max_err: f64,
    bcc_sp_rmsd: f64,
    bcc_opt_drift_max: f64,
    bcc_opt_drift_rmsd: f64,
    rst_mulliken: Vec<f64>,
    sqm_mulliken: Vec<f64>,
    rst_bcc: Vec<f64>,
    amber_bcc_sp: Vec<f64>,
    amber_bcc_opt: Vec<f64>,
    rst_ms: f64,
    amber_sqm_ms: f64,
    amber_sp_ms: f64,
    amber_opt_ms: f64,
    fatal_error: Option<String>,
}

impl LigandReport {
    fn passed(&self, mulliken_tol: f64, bcc_sp_tol: f64, opt_drift_rmsd_tol: f64) -> bool {
        self.fatal_error.is_none()
            && self.gaff2_mismatches.is_empty()
            && self.bcc_atom_mismatches.is_empty()
            && self.bcc_bond_mismatches.is_empty()
            && self.mulliken_max_err <= mulliken_tol
            && self.bcc_sp_max_err <= bcc_sp_tol
            && self.bcc_opt_drift_rmsd <= opt_drift_rmsd_tol
    }
}

fn evaluate_ligand(entry: &LigandEntry, antechamber: &Path, sqm: &Path) -> LigandReport {
    let sdf_path = ligand_sdf_path(&entry.name);
    let mut report = LigandReport {
        name: entry.name.clone(),
        category: entry.category.clone(),
        net_charge: entry.net_charge,
        n_atoms: 0,
        gaff2_mismatches: Vec::new(),
        bcc_atom_mismatches: Vec::new(),
        bcc_bond_mismatches: Vec::new(),
        mulliken_max_err: f64::NAN,
        mulliken_rmsd: f64::NAN,
        bcc_sp_max_err: f64::NAN,
        bcc_sp_rmsd: f64::NAN,
        bcc_opt_drift_max: f64::NAN,
        bcc_opt_drift_rmsd: f64::NAN,
        rst_mulliken: Vec::new(),
        sqm_mulliken: Vec::new(),
        rst_bcc: Vec::new(),
        amber_bcc_sp: Vec::new(),
        amber_bcc_opt: Vec::new(),
        rst_ms: f64::NAN,
        amber_sqm_ms: f64::NAN,
        amber_sp_ms: f64::NAN,
        amber_opt_ms: f64::NAN,
        fatal_error: None,
    };

    let raw_mol = match read_ligand(&sdf_path) {
        Ok(m) => m,
        Err(e) => {
            report.fatal_error = Some(format!("read_ligand failed: {e}"));
            return report;
        }
    };
    report.n_atoms = raw_mol.atoms.len();

    let atomic_numbers: Vec<u8> = raw_mol.atoms.iter().map(|a| a.atomic_number).collect();
    let elements: Vec<String> = raw_mol.atoms.iter().map(|a| a.element.clone()).collect();
    let coords: Vec<[f64; 3]> = raw_mol.atoms.iter().map(|a| a.position).collect();

    // 1. Rust AM1 Mulliken charges (single-point)
    let rst_mulliken =
        match rst_am1::compute_am1_charges(&atomic_numbers, &coords, entry.net_charge) {
            Ok(q) => q,
            Err(e) => {
                report.fatal_error = Some(format!("rst_am1 failed: {e}"));
                return report;
            }
        };

    // 2a. Rust antechamber pipeline (single-point, optimize_geometry=false) for maxcyc=0 parity
    let cfg_sp = AntechamberConfig {
        net_charge: entry.net_charge,
        charge_method: ChargeMethod::Am1Bcc,
        optimize_geometry: false,
    };
    let t_rst = Instant::now();
    let rst_res = match parameterize_file(&sdf_path, &cfg_sp) {
        Ok(r) => {
            report.rst_ms = t_rst.elapsed().as_secs_f64() * 1000.0;
            r
        }
        Err(e) => {
            report.fatal_error = Some(format!("rst_antechamber failed: {e}"));
            return report;
        }
    };
    let rst_mol = &rst_res.molecule;
    let rst_bcc_charges: Vec<f64> = rst_mol.atoms.iter().map(|a| a.charge).collect();

    // 2b. Rust antechamber pipeline (default optimize_geometry=true) for optimized-geometry parity
    let cfg_opt = AntechamberConfig {
        net_charge: entry.net_charge,
        charge_method: ChargeMethod::Am1Bcc,
        optimize_geometry: true,
    };
    let rst_bcc_opt_charges: Vec<f64> = match parameterize_file(&sdf_path, &cfg_opt) {
        Ok(r) => r.molecule.atoms.iter().map(|a| a.charge).collect(),
        Err(e) => {
            report.fatal_error = Some(format!("rst_antechamber(opt) failed: {e}"));
            return report;
        }
    };

    // 3. SQM single-point Mulliken charges (maxcyc=0)
    let dir_sqm = scratch_dir(&format!("sqm_{}", entry.name));
    let sqm_mulliken = match run_sqm_single_point(
        sqm,
        &dir_sqm,
        &atomic_numbers,
        &elements,
        &coords,
        entry.net_charge,
    ) {
        Ok((q, sqm_ms)) => {
            report.amber_sqm_ms = sqm_ms;
            q
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(&dir_sqm);
            report.fatal_error = Some(format!("sqm single-point failed: {e}"));
            return report;
        }
    };
    let _ = std::fs::remove_dir_all(&dir_sqm);

    let (m_max, m_rmsd) = charge_stats(&rst_mulliken, &sqm_mulliken);
    report.mulliken_max_err = m_max;
    report.mulliken_rmsd = m_rmsd;
    report.rst_mulliken = rst_mulliken;
    report.sqm_mulliken = sqm_mulliken;

    // 4. AmberTools antechamber single-point (maxcyc=0)
    let dir_sp = scratch_dir(&format!("ac_sp_{}", entry.name));
    let t_sp = Instant::now();
    let amber_sp =
        match run_antechamber_oracle(antechamber, &dir_sp, &sdf_path, entry.net_charge, true) {
            Ok(a) => {
                report.amber_sp_ms = t_sp.elapsed().as_secs_f64() * 1000.0;
                a
            }
            Err(e) => {
                let _ = std::fs::remove_dir_all(&dir_sp);
                report.fatal_error = Some(format!("antechamber(maxcyc=0) failed: {e}"));
                return report;
            }
        };
    let _ = std::fs::remove_dir_all(&dir_sp);

    // Compare GAFF2 atom types
    for (i, (atom, want)) in rst_mol
        .atoms
        .iter()
        .zip(amber_sp.gaff2_types.iter())
        .enumerate()
    {
        if &atom.gaff2_type != want {
            report.gaff2_mismatches.push(format!(
                "atom {} ({}): rst='{}' vs amber='{}'",
                i + 1,
                atom.element,
                atom.gaff2_type,
                want
            ));
        }
    }

    // Compare BCC atom types
    for (i, (atom, &want)) in rst_mol
        .atoms
        .iter()
        .zip(amber_sp.bcc_types.iter())
        .enumerate()
    {
        if atom.bcc_type != want {
            report.bcc_atom_mismatches.push(format!(
                "atom {} ({}): rst={} vs amber={}",
                i + 1,
                atom.element,
                atom.bcc_type,
                want
            ));
        }
    }

    // Compare BCC bond types
    for bond in &rst_mol.bonds {
        let key = if bond.atom1 < bond.atom2 {
            (bond.atom1, bond.atom2)
        } else {
            (bond.atom2, bond.atom1)
        };
        let got = rst_bond_order_code(bond.order);
        match amber_sp.bcc_bonds.get(&key) {
            Some(&raw_want) => {
                let want = normalize_amber_bcc_bond(raw_want);
                if got != want {
                    report.bcc_bond_mismatches.push(format!(
                        "bond {}-{} ({}-{}): rst={} vs amber={} (raw={})",
                        key.0 + 1,
                        key.1 + 1,
                        rst_mol.atoms[key.0].element,
                        rst_mol.atoms[key.1].element,
                        got,
                        want,
                        raw_want
                    ));
                }
            }
            None => {
                report.bcc_bond_mismatches.push(format!(
                    "bond {}-{}: missing in amber ANTECHAMBER_AM1BCC.AC",
                    key.0 + 1,
                    key.1 + 1
                ));
            }
        }
    }

    let (sp_max, sp_rmsd) = charge_stats(&rst_bcc_charges, &amber_sp.charges);
    report.bcc_sp_max_err = sp_max;
    report.bcc_sp_rmsd = sp_rmsd;
    report.rst_bcc = rst_bcc_charges.clone();
    report.amber_bcc_sp = amber_sp.charges;

    // 5. AmberTools default antechamber (SQM geometry optimization enabled)
    let dir_opt = scratch_dir(&format!("ac_opt_{}", entry.name));
    let t_opt = Instant::now();
    match run_antechamber_oracle(antechamber, &dir_opt, &sdf_path, entry.net_charge, false) {
        Ok(amber_opt) => {
            report.amber_opt_ms = t_opt.elapsed().as_secs_f64() * 1000.0;
            let (opt_max, opt_rmsd) = charge_stats(&rst_bcc_opt_charges, &amber_opt.charges);
            report.bcc_opt_drift_max = opt_max;
            report.bcc_opt_drift_rmsd = opt_rmsd;
            report.amber_bcc_opt = amber_opt.charges;
        }
        Err(e) => {
            report.fatal_error = Some(format!("antechamber(default) failed: {e}"));
        }
    }
    let _ = std::fs::remove_dir_all(&dir_opt);

    report
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_json_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        out.push_str("null");
    }
}

fn write_json_f64_array(out: &mut String, vals: &[f64]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_f64(out, v);
    }
    out.push(']');
}

fn export_am1bcc_json(filename: &str, reports: &[LigandReport]) {
    let Some(dir) = std::env::var_os("RST_VALIDATION_OUT") else {
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).expect("create RST_VALIDATION_OUT directory");

    let mut out = String::from("{\n  \"ligands\": [\n");
    for (i, r) in reports.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"name\": {},", json_escape(&r.name));
        let _ = writeln!(out, "      \"category\": {},", json_escape(&r.category));
        let _ = writeln!(out, "      \"net_charge\": {},", r.net_charge);
        let _ = writeln!(out, "      \"n_atoms\": {},", r.n_atoms);
        let _ = writeln!(
            out,
            "      \"gaff2_mismatches\": {},",
            r.gaff2_mismatches.len()
        );
        let _ = writeln!(
            out,
            "      \"bcc_atom_mismatches\": {},",
            r.bcc_atom_mismatches.len()
        );
        let _ = writeln!(
            out,
            "      \"bcc_bond_mismatches\": {},",
            r.bcc_bond_mismatches.len()
        );
        out.push_str("      \"mul_max_err\": ");
        write_json_f64(&mut out, r.mulliken_max_err);
        out.push_str(",\n      \"bcc_sp_max_err\": ");
        write_json_f64(&mut out, r.bcc_sp_max_err);
        out.push_str(",\n      \"opt_rmsd\": ");
        write_json_f64(&mut out, r.bcc_opt_drift_rmsd);
        out.push_str(",\n      \"rst_mulliken\": ");
        write_json_f64_array(&mut out, &r.rst_mulliken);
        out.push_str(",\n      \"sqm_mulliken\": ");
        write_json_f64_array(&mut out, &r.sqm_mulliken);
        out.push_str(",\n      \"rst_bcc\": ");
        write_json_f64_array(&mut out, &r.rst_bcc);
        out.push_str(",\n      \"amber_bcc_sp\": ");
        write_json_f64_array(&mut out, &r.amber_bcc_sp);
        out.push_str(",\n      \"amber_bcc_opt\": ");
        write_json_f64_array(&mut out, &r.amber_bcc_opt);
        out.push_str("\n    }");
    }
    out.push_str("\n  ]\n}\n");
    std::fs::write(dir.join(filename), out).expect("write am1bcc validation JSON");
}

fn export_am1bcc_timing_json(filename: &str, reports: &[LigandReport]) {
    let Some(dir) = std::env::var_os("RST_VALIDATION_OUT") else {
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).expect("create RST_VALIDATION_OUT directory");

    let total_rst_ms: f64 = reports
        .iter()
        .filter(|r| r.rst_ms.is_finite())
        .map(|r| r.rst_ms)
        .sum();
    let total_amber_sqm_ms: f64 = reports
        .iter()
        .filter(|r| r.amber_sqm_ms.is_finite())
        .map(|r| r.amber_sqm_ms)
        .sum();
    let total_amber_sp_ms: f64 = reports
        .iter()
        .filter(|r| r.amber_sp_ms.is_finite())
        .map(|r| r.amber_sp_ms)
        .sum();
    let total_amber_opt_ms: f64 = reports
        .iter()
        .filter(|r| r.amber_opt_ms.is_finite())
        .map(|r| r.amber_opt_ms)
        .sum();

    let mut out = String::from("{\n");
    let _ = writeln!(
        out,
        "  \"label\": \"AM1-BCC Parameterization ({} ligands)\",",
        reports.len()
    );
    let _ = writeln!(out, "  \"rst_ms\": {total_rst_ms:.3},");
    let _ = writeln!(out, "  \"total_amber_sqm_ms\": {total_amber_sqm_ms:.3},");
    let _ = writeln!(out, "  \"amber_sp_ms\": {total_amber_sp_ms:.3},");
    let _ = writeln!(out, "  \"amber_opt_ms\": {total_amber_opt_ms:.3},");
    out.push_str("  \"ligands\": [\n");
    for (i, r) in reports.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        out.push_str("    {");
        let _ = write!(
            out,
            "\"name\": {}, \"n_atoms\": {}, \"rst_ms\": ",
            json_escape(&r.name),
            r.n_atoms
        );
        write_json_f64(&mut out, r.rst_ms);
        out.push_str(", \"amber_sqm_ms\": ");
        write_json_f64(&mut out, r.amber_sqm_ms);
        out.push_str(", \"amber_sp_ms\": ");
        write_json_f64(&mut out, r.amber_sp_ms);
        out.push_str(", \"amber_opt_ms\": ");
        write_json_f64(&mut out, r.amber_opt_ms);
        out.push('}');
    }
    out.push_str("\n  ]\n}\n");
    std::fs::write(dir.join(filename), out).expect("write am1bcc timing JSON");
}

fn run_corpus_against_ambertools(
    entries: &[LigandEntry],
    tier_label: &str,
    export_filename: Option<&str>,
) {
    let Some((antechamber, sqm)) = ambertools_bins() else {
        return;
    };

    // Tolerances:
    // - AM1 Mulliken vs sqm(maxcyc=0): sqm prints to 0.001 e, allow 0.005 e max abs diff.
    // - AM1-BCC single-point vs antechamber(maxcyc=0): allow 0.015 e max abs diff
    //   (typically <= 0.001 e; up to ~0.010 e on resonance-averaged cations like guanidinium).
    // - AM1-BCC drift vs default geometry-optimized antechamber: quantify and bound RMSD <= 0.15 e.
    const MULLIKEN_TOL: f64 = 0.005;
    const BCC_SP_TOL: f64 = 0.015;
    // With native AM1 geometry optimization enabled, optimized-geometry AM1-BCC
    // charges should agree closely with AmberTools `antechamber -c bcc` (`sqm`).
    const OPT_DRIFT_RMSD_TOL: f64 = 0.05;

    let mut reports = Vec::with_capacity(entries.len());
    for entry in entries {
        reports.push(evaluate_ligand(entry, &antechamber, &sqm));
    }

    eprintln!(
        "\n=== AmberTools Differential Report ({tier_label}: {} ligands) ===",
        reports.len()
    );
    eprintln!(
        "{:<26} {:<12} {:>3} {:>5} {:>6} {:>6} {:>6} {:>9} {:>9} {:>10} {:>10}",
        "ligand",
        "category",
        "chg",
        "atoms",
        "gaff2",
        "bccA",
        "bccB",
        "mul_max",
        "bcc_sp",
        "opt_max",
        "opt_rmsd"
    );

    let mut failures = Vec::new();
    for r in &reports {
        let ok = r.passed(MULLIKEN_TOL, BCC_SP_TOL, OPT_DRIFT_RMSD_TOL);
        eprintln!(
            "{:<26} {:<12} {:>3} {:>5} {:>6} {:>6} {:>6} {:>9.4} {:>9.4} {:>10.4} {:>10.4} {}",
            r.name,
            r.category,
            r.net_charge,
            r.n_atoms,
            r.gaff2_mismatches.len(),
            r.bcc_atom_mismatches.len(),
            r.bcc_bond_mismatches.len(),
            r.mulliken_max_err,
            r.bcc_sp_max_err,
            r.bcc_opt_drift_max,
            r.bcc_opt_drift_rmsd,
            if ok { "OK" } else { "FAIL" }
        );
        if !ok {
            let mut details = vec![format!(
                "[{}] (category={}, net_charge={})",
                r.name, r.category, r.net_charge
            )];
            if let Some(err) = &r.fatal_error {
                details.push(format!("  fatal: {err}"));
            }
            if !r.gaff2_mismatches.is_empty() {
                details.push(format!(
                    "  GAFF2 mismatches ({}): {}",
                    r.gaff2_mismatches.len(),
                    r.gaff2_mismatches.join("; ")
                ));
            }
            if !r.bcc_atom_mismatches.is_empty() {
                details.push(format!(
                    "  BCC atom mismatches ({}): {}",
                    r.bcc_atom_mismatches.len(),
                    r.bcc_atom_mismatches.join("; ")
                ));
            }
            if !r.bcc_bond_mismatches.is_empty() {
                details.push(format!(
                    "  BCC bond mismatches ({}): {}",
                    r.bcc_bond_mismatches.len(),
                    r.bcc_bond_mismatches.join("; ")
                ));
            }
            if r.mulliken_max_err > MULLIKEN_TOL {
                details.push(format!(
                    "  AM1 Mulliken max_err={:.5} (rmsd={:.5}) > tol {:.4}",
                    r.mulliken_max_err, r.mulliken_rmsd, MULLIKEN_TOL
                ));
            }
            if r.bcc_sp_max_err > BCC_SP_TOL {
                details.push(format!(
                    "  AM1-BCC(maxcyc=0) max_err={:.5} (rmsd={:.5}) > tol {:.4}",
                    r.bcc_sp_max_err, r.bcc_sp_rmsd, BCC_SP_TOL
                ));
            }
            if r.bcc_opt_drift_rmsd > OPT_DRIFT_RMSD_TOL {
                details.push(format!(
                    "  AM1-BCC(opt) drift rmsd={:.5} (max={:.5}) > tol {:.4}",
                    r.bcc_opt_drift_rmsd, r.bcc_opt_drift_max, OPT_DRIFT_RMSD_TOL
                ));
            }
            failures.push(details.join("\n"));
        }
    }

    if let Some(filename) = export_filename {
        export_am1bcc_json(filename, &reports);
        export_am1bcc_timing_json("timing_am1bcc.json", &reports);
    }

    assert!(
        failures.is_empty(),
        "{}/{} ligands failed AmberTools differential parity in {tier_label}:\n\n{}",
        failures.len(),
        reports.len(),
        failures.join("\n\n")
    );
}

/// Offline sanity check: every ligand in the corpus parses and parameterizes cleanly
/// in pure Rust (`rst-am1` + `rst-antechamber`) with charge conservation and non-empty types.
#[test]
fn corpus_all_ligands_parameterize_in_rst() {
    let entries = load_manifest();
    assert!(
        entries.len() >= 50,
        "nightly corpus must contain at least 50 ligands, found {}",
        entries.len()
    );
    let smoke_count = entries.iter().filter(|e| e.tier == "smoke").count();
    assert!(
        (8..=15).contains(&smoke_count),
        "PR smoke tier should have ~10 ligands, found {smoke_count}"
    );

    let mut errors = Vec::new();
    for entry in &entries {
        let path = ligand_sdf_path(&entry.name);
        let cfg = AntechamberConfig {
            net_charge: entry.net_charge,
            charge_method: ChargeMethod::Am1Bcc,
            // Run geometry optimization on the smoke tier in debug builds to keep
            // `cargo test --workspace` fast; full 66-ligand optimization runs in
            // `--release` nightly oracle tests.
            optimize_geometry: entry.tier == "smoke",
        };
        match parameterize_file(&path, &cfg) {
            Ok(res) => {
                let mol = &res.molecule;
                let q_sum: f64 = mol.atoms.iter().map(|a| a.charge).sum();
                if (q_sum - entry.net_charge as f64).abs() > 1e-2 {
                    errors.push(format!(
                        "{}: charge sum {:.5} != expected {}",
                        entry.name, q_sum, entry.net_charge
                    ));
                }
                for (i, a) in mol.atoms.iter().enumerate() {
                    if a.gaff2_type.is_empty() || a.bcc_type == 0 {
                        errors.push(format!(
                            "{}: atom {} ({}) missing type (gaff2='{}', bcc={})",
                            entry.name,
                            i + 1,
                            a.element,
                            a.gaff2_type,
                            a.bcc_type
                        ));
                    }
                }
            }
            Err(e) => {
                errors.push(format!("{}: parameterize_file failed: {e}", entry.name));
            }
        }
    }
    assert!(
        errors.is_empty(),
        "Pure-Rust parameterization failures ({}/{}):\n{}",
        errors.len(),
        entries.len(),
        errors.join("\n")
    );
}

/// PR tier (~10 ligands): live differential validation against AmberTools `antechamber` + `sqm`.
#[test]
fn pr_smoke_corpus_matches_ambertools() {
    let smoke: Vec<LigandEntry> = load_manifest()
        .into_iter()
        .filter(|e| e.tier == "smoke")
        .collect();
    assert!(!smoke.is_empty(), "smoke tier must not be empty");
    run_corpus_against_ambertools(&smoke, "PR smoke", None);
}

/// Nightly / pre-release tier (66 ligands): full differential corpus against AmberTools `antechamber` + `sqm`.
#[test]
#[ignore = "nightly corpus (66 ligands); run with `cargo test -p rst-antechamber --test ambertools_oracle -- --ignored`"]
fn nightly_corpus_matches_ambertools() {
    let all = load_manifest();
    run_corpus_against_ambertools(&all, "nightly corpus", Some("am1bcc_charges.json"));
}
